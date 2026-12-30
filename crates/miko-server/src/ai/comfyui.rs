//! MA-14 (MA-14.1–MA-14.5): Optional local ComfyUI adapter.
//!
//! - Disabled by default (`comfyui_enabled=false`); without ComfyUI the local Fast/Smart branch stays 100% functional.
//! - Strictly loopback-pinned HTTP & WS (`transport.rs`), zero redirects, zero arbitrary proxies, zero network nodes.
//! - Single built-in pinned API graph `sdxl_inpaint_v1` (`graph.rs`), validated independently in Rust, never accepting LLM graphs.
//! - Pre-transfer disclosure preview (`preview`) with 0 uploads & 0 disk writes before user confirmation.
//! - Durable FULL-synchronous intent ledger (`miko_studio.comfyui.db`) persisted BEFORE any `/upload/image` or `/prompt`.
//! - MA-01 admission integration: waits on foreign `/queue` without holding `DeviceLease`, checks GPU/RAM/commit calibration
//!   under `DeviceLease`, releases ONLY managed idle studio resources (`llama-server`, idle ONNX) when needed, never calls `/free`.
//! - Targeted `/interrupt` ONLY when proven supported and prompt ownership verified; otherwise discards result locally and
//!   tracks occupancy until completion. Lost response (X06) locks MA-01 admission across restarts until explicit `reconcile`.
//! - Rollback flag `--no-ai-comfyui` disables ComfyUI sends (`503`) while preserving all accepted MA-10 layers and local modes.

pub(crate) mod graph;
pub(crate) mod transport;

use self::{
    graph::{
        build_sdxl_inpaint_graph, compose_comfy_output, prepare_comfy_inputs, validate_comfy_graph,
        ComfyCropTransform, ComfyInpaintParams, EXPECTED_OUTPUT_NODE_ID, FORBIDDEN_NETWORK_NODES,
        PROFILE_SDXL_INPAINT_V1, REQUIRED_GRAPH_NODES,
    },
    transport::{resolve_loopback_endpoint, ComfyClient, ComfyWsEvent, SubmitPromptOutcome},
};
use super::{
    actions::{
        own_tab_session, parse_strict_body, resolve_authorized_chapter, ActionError, ActionResult,
    },
    redraw::no_store_json,
};
use crate::{chapter_book, page_store as store, redraw_store, AppState};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{GrayImage, ImageFormat, Luma, Rgb, RgbImage};
use miko_cleaner::{preview_redraw_mask_a, CleanOptions, RedrawMaskInput, RedrawStrokeInput};
use miko_core::{
    atomic::StagedFile,
    storage::operations::{ComfyIntentInput, ComfyIntentRecord, ComfyIntentStage},
    validate_comfyui_checkpoint_id, validate_comfyui_endpoint, StorageError, TextBlock,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Cursor,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

const PROPOSAL_TTL: Duration = Duration::from_secs(600);
const MAX_PENDING_PROPOSALS: usize = 8;
const MAX_ACTIVE_JOBS_HISTORY: usize = 16;
const CALIBRATION_FILE: &str = "comfyui_calibration.json";
pub(super) const MIN_FREE_VRAM_MIB: u64 = 2048;
pub(super) const MIN_FREE_RAM_MIB: u64 = 2048;
pub(super) const SDXL_UNLOAD_IDLE_THRESHOLD_MIB: u64 = 8192;
pub(super) const SAFETY_HEADROOM_MIB: u64 = 1024;
const FOREIGN_QUEUE_WAIT_MAX_SECS: u64 = 90;

/// Formats a 32-hex-char studio ID into a strictly valid RFC 4122 UUID v4
/// (`xxxxxxxx-xxxx-4xxx-8xxx-xxxxxxxxxxxx`), required by ComfyUI v0.50+.
pub(super) fn hex32_to_uuid_v4(hex32: &str) -> String {
    let mut b = [0u8; 16];
    if let Ok(decoded) = hex::decode(hex32) {
        if decoded.len() == 16 {
            b.copy_from_slice(&decoded);
        }
    }
    b[6] = (b[6] & 0x0f) | 0x40; // version 4
    b[8] = (b[8] & 0x3f) | 0x80; // RFC 4122 variant
    let h = hex::encode(b);
    format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    )
}

#[derive(Clone)]
struct PendingComfyProposal {
    proposal_id: String,
    request_digest: String,
    folder: String,
    lang: String,
    page: String,
    expected_revision: u64,
    source_sha256: String,
    params: ComfyInpaintParams,
    transform: ComfyCropTransform,
    crop_rgb_png: Vec<u8>,
    comfy_mask_rgba_png: Vec<u8>,
    mask_a_full: Arc<GrayImage>,
    base_full: Arc<RgbImage>,
    expires: Instant,
}

#[derive(Default)]
pub(super) struct ComfySession {
    proposals: HashMap<String, PendingComfyProposal>,
}

impl ComfySession {
    pub(super) fn clear(&mut self) {
        self.proposals.clear();
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ComfyCalibrationEntry {
    pub profile_id: String,
    pub checkpoint: String,
    pub device_id: Option<String>,
    pub sample_dims: [u32; 2],
    pub peak_delta_vram_mib: u64,
    pub peak_delta_ram_mib: u64,
    pub peak_delta_commit_mib: u64,
    pub duration_ms: u64,
    pub changed_outside_a: usize,
    pub measured_at_unix: i64,
}

#[derive(Debug, Clone)]
pub(crate) struct LiveComfyJob {
    pub page: String,
    pub expected_revision: u64,
    pub stage: String,
    pub stage_label: String,
    pub prompt_id: String,
    pub progress_value: u64,
    pub progress_max: u64,
    pub waiting_foreign_queue: bool,
    pub foreign_queue_count: usize,
    pub targeted_interrupt_supported: bool,
    pub cancel_discard_only: bool,
    pub cancel_requested: bool,
    pub changed_outside_a: usize,
    pub changed_inside_a: usize,
    pub result_sha256: String,
    pub result_preview_b64: Option<String>,
    pub clean_png_bytes: Option<Vec<u8>>,
    pub composed_full_png_bytes: Option<Vec<u8>>,
    pub metrics: Option<Value>,
    pub mem_before: Option<Value>,
    pub mem_after: Option<Value>,
    pub duration_ms: u64,
    pub error: Option<String>,
    pub reconcile_required: bool,
    pub updated_at: Instant,
}

#[derive(Default)]
pub(crate) struct ComfyRuntime {
    jobs: Mutex<HashMap<String, LiveComfyJob>>,
    active_ids: Mutex<HashSet<String>>,
    cancel_flags: Mutex<HashMap<String, Arc<AtomicBool>>>,
    /// Tracks `(endpoint, checkpoint, resident_vram_mib)` left warm in ComfyUI VRAM cache
    /// so subsequent runs of the same checkpoint do not double-count ComfyUI's own weights.
    warm_checkpoint: Mutex<Option<(String, String, u64)>>,
    /// Short-lived cache (90 s) for `/object_info` + `/models/checkpoints` probe per endpoint.
    probe_cache: Mutex<HashMap<String, (Instant, transport::ComfyProbeReport)>>,
    /// LRU-bounded cache (max 32 entries) for WD14 Tagger results per `(page, source_sha256, wd14_rect, model)`
    /// so repeated retries on the same panel do not evict SDXL from VRAM!
    wd14_cache: Mutex<HashMap<String, (Instant, String, String)>>,
    /// Tracks the last Artist run `(signature, base_seed)` so identical retry clicks automatically
    /// bump seed instead of burning 35 s on bit-identical SHA-256 duplicates.
    last_artist_sig: Mutex<Option<(String, u64)>>,
}

impl ComfyRuntime {
    pub(crate) fn cached_probe(&self, endpoint: &str) -> Option<transport::ComfyProbeReport> {
        let now = Instant::now();
        self.probe_cache.lock().ok().and_then(|g| {
            g.get(endpoint)
                .filter(|(ts, rep)| rep.reachable && now.duration_since(*ts) < Duration::from_secs(90))
                .map(|(_, rep)| rep.clone())
        })
    }

    pub(crate) fn store_probe(&self, endpoint: &str, report: &transport::ComfyProbeReport) {
        if let Ok(mut g) = self.probe_cache.lock() {
            if report.reachable {
                g.insert(endpoint.to_string(), (Instant::now(), report.clone()));
            } else {
                g.remove(endpoint);
            }
        }
    }

    pub(crate) fn invalidate_probe(&self, endpoint: &str) {
        if let Ok(mut g) = self.probe_cache.lock() {
            g.remove(endpoint);
        }
    }

    pub(crate) fn cached_wd14(&self, key: &str) -> Option<(String, String)> {
        self.wd14_cache
            .lock()
            .ok()
            .and_then(|g| g.get(key).map(|(_, raw, cleaned)| (raw.clone(), cleaned.clone())))
    }

    pub(crate) fn store_wd14(&self, key: String, raw_tags: String, cleaned_tags: String) {
        if let Ok(mut g) = self.wd14_cache.lock() {
            if g.len() >= 32 && !g.contains_key(&key) {
                if let Some(oldest) = g
                    .iter()
                    .min_by_key(|(_, (ts, _, _))| *ts)
                    .map(|(k, _)| k.clone())
                {
                    g.remove(&oldest);
                }
            }
            g.insert(key, (Instant::now(), raw_tags, cleaned_tags));
        }
    }

    pub(crate) fn dedup_or_bump_seed(&self, sig: &str, seed: u64) -> (u64, bool) {
        if let Ok(mut g) = self.last_artist_sig.lock() {
            if let Some((prev_sig, prev_seed)) = g.as_ref() {
                if prev_sig == sig && *prev_seed == seed {
                    let bumped = seed.wrapping_add(1009).max(1);
                    *g = Some((sig.to_string(), bumped));
                    return (bumped, true);
                }
            }
            *g = Some((sig.to_string(), seed));
        }
        (seed, false)
    }
    pub(crate) fn record_warm_checkpoint(
        &self,
        endpoint: &str,
        checkpoint: &str,
        resident_vram_mib: u64,
    ) {
        if let Ok(mut g) = self.warm_checkpoint.lock() {
            *g = Some((
                endpoint.to_string(),
                checkpoint.to_string(),
                resident_vram_mib,
            ));
        }
    }

    pub(crate) fn warm_resident_vram(&self, endpoint: &str, checkpoint: &str) -> u64 {
        self.warm_checkpoint
            .lock()
            .ok()
            .and_then(|g| {
                g.as_ref()
                    .filter(|(ep, ck, _)| ep == endpoint && ck == checkpoint)
                    .map(|(_, _, v)| *v)
            })
            .unwrap_or(0)
    }

    pub(crate) fn is_active(&self, id: &str) -> bool {
        self.active_ids.lock().is_ok_and(|g| g.contains(id))
    }

    pub(crate) fn has_any_active(&self) -> bool {
        self.active_ids.lock().is_ok_and(|g| !g.is_empty())
    }

    fn register_active(&self, id: &str, job: LiveComfyJob) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut g) = self.active_ids.lock() {
            g.insert(id.to_string());
        }
        if let Ok(mut g) = self.cancel_flags.lock() {
            g.insert(id.to_string(), flag.clone());
        }
        if let Ok(mut g) = self.jobs.lock() {
            if g.len() >= MAX_ACTIVE_JOBS_HISTORY {
                if let Some(oldest) = g
                    .iter()
                    .filter(|(k, _)| !self.is_active(k))
                    .min_by_key(|(_, v)| v.updated_at)
                    .map(|(k, _)| k.clone())
                {
                    g.remove(&oldest);
                }
            }
            g.insert(id.to_string(), job);
        }
        flag
    }

    fn finish_active(&self, id: &str) {
        if let Ok(mut g) = self.active_ids.lock() {
            g.remove(id);
        }
        if let Ok(mut g) = self.cancel_flags.lock() {
            g.remove(id);
        }
    }

    fn update_job(&self, id: &str, f: impl FnOnce(&mut LiveComfyJob)) {
        if let Ok(mut g) = self.jobs.lock() {
            if let Some(j) = g.get_mut(id) {
                f(j);
                j.updated_at = Instant::now();
            }
        }
    }

    fn get_job(&self, id: &str) -> Option<LiveComfyJob> {
        self.jobs.lock().ok().and_then(|g| g.get(id).cloned())
    }

    fn trigger_cancel(&self, id: &str) -> bool {
        let hit = if let Ok(g) = self.cancel_flags.lock() {
            if let Some(f) = g.get(id) {
                f.store(true, Ordering::Release);
                true
            } else {
                false
            }
        } else {
            false
        };
        if hit {
            self.update_job(id, |j| j.cancel_requested = true);
        }
        hit
    }
}

pub(super) fn load_calibrations(base_dir: &Path) -> Vec<ComfyCalibrationEntry> {
    let p = base_dir.join(".miko").join(CALIBRATION_FILE);
    let Ok(raw) = fs::read_to_string(p) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

fn save_calibration(
    base_dir: &Path,
    entry: ComfyCalibrationEntry,
) -> Result<Vec<ComfyCalibrationEntry>, String> {
    let mut list = load_calibrations(base_dir);
    list.retain(|e| {
        !(e.profile_id == entry.profile_id
            && e.checkpoint == entry.checkpoint
            && e.device_id == entry.device_id)
    });
    list.push(entry);
    let dir = base_dir.join(".miko");
    fs::create_dir_all(&dir).map_err(|e| format!("Не удалось создать .miko: {e}"))?;
    let target = dir.join(CALIBRATION_FILE);
    let bytes = serde_json::to_vec_pretty(&list).map_err(|e| e.to_string())?;
    let staged =
        StagedFile::new(&target, &bytes).map_err(|e| format!("Ошибка staging калибровки: {e}"))?;
    staged
        .commit()
        .map_err(|e| format!("Ошибка записи калибровки: {e}"))?;
    Ok(list)
}

fn stage_label_ru(stage: &str) -> &'static str {
    match stage {
        "reserved" => "зарезервировано",
        "waiting_foreign_queue" => "ждёт чужую очередь ComfyUI (без GPU-слота)",
        "uploading" => "передача фрагмента и маски",
        "submitting" => "отправка графа /prompt",
        "submitted" => "принято в ComfyUI",
        "running" => "генерация в ComfyUI",
        "downloading" => "получение и очистка выхода",
        "done" => "готово (вариант не применён)",
        "cancelled" => "отменено",
        "failed" => "ошибка",
        "unknown" => "исход неизвестен — требуется сверка",
        _ => "неизвестно",
    }
}

fn format_intent_json(rec: &ComfyIntentRecord, live: Option<&LiveComfyJob>) -> Value {
    let stage = live.map(|j| j.stage.as_str()).unwrap_or(rec.stage.code());
    let label = live
        .map(|j| j.stage_label.as_str())
        .unwrap_or_else(|| stage_label_ru(rec.stage.code()));
    json!({
        "intent_id": rec.id,
        "operation_key": rec.operation_key,
        "endpoint": rec.endpoint,
        "profile_id": rec.profile_id,
        "stage": stage,
        "stage_label": label,
        "prompt_id": if !rec.prompt_id.is_empty() { rec.prompt_id.as_str() } else { live.map_or("", |j| j.prompt_id.as_str()) },
        "targeted_interrupt_supported": live.map_or(rec.targeted_interrupt_supported, |j| j.targeted_interrupt_supported),
        "cancel_discard_only": live.is_some_and(|j| j.cancel_discard_only),
        "cancel_requested": live.is_some_and(|j| j.cancel_requested),
        "waiting_foreign_queue": live.is_some_and(|j| j.waiting_foreign_queue),
        "foreign_queue_count": live.map_or(0, |j| j.foreign_queue_count),
        "progress_value": live.map_or(0, |j| j.progress_value),
        "progress_max": live.map_or(0, |j| j.progress_max),
        "changed_outside_a": live.map_or(0, |j| j.changed_outside_a),
        "changed_inside_a": live.map_or(0, |j| j.changed_inside_a),
        "result_sha256": if !rec.result_sha256.is_empty() { rec.result_sha256.as_str() } else { live.map_or("", |j| j.result_sha256.as_str()) },
        "result_preview_b64": live.and_then(|j| j.result_preview_b64.clone()),
        "metrics": live.and_then(|j| j.metrics.clone()),
        "mem_before": live.and_then(|j| j.mem_before.clone()),
        "mem_after": live.and_then(|j| j.mem_after.clone()),
        "duration_ms": live.map_or(0, |j| j.duration_ms),
        "error": live.and_then(|j| j.error.clone()).or_else(|| (!rec.error_text.is_empty()).then(|| rec.error_text.clone())),
        "reconcile_required": rec.stage.blocks_device_admission() || live.is_some_and(|j| j.reconcile_required),
        "page": live.map(|j| j.page.clone()),
        "expected_revision": live.map(|j| j.expected_revision),
    })
}

fn gpu_sample_json(s: &miko_translator::gpu::Sample) -> Value {
    json!({
        "device_id": s.device_id,
        "free_vram_mib": s.free_mib,
        "total_vram_mib": s.total_mib,
        "free_ram_mib": s.host_free(),
        "commit_free_mib": s.commit_free_mib,
    })
}

pub(super) fn release_idle_onnx_engines(state: &AppState) {
    let ocr = state.ocr_engine.try_lock().ok().and_then(|mut g| g.take());
    let cleaner = state
        .cleaner_engine
        .try_lock()
        .ok()
        .and_then(|mut g| g.take());
    let censor = state
        .censor_detector
        .try_lock()
        .ok()
        .and_then(|mut g| g.take());
    if ocr.is_some() || cleaner.is_some() || censor.is_some() {
        miko_ort::drop_on_onnx_thread((ocr, cleaner, censor));
    }
}

pub(super) fn read_comfy_cfg(state: &AppState) -> (bool, String, u16, String, String) {
    let cfg = state.config.read().unwrap_or_else(|e| e.into_inner());
    (
        cfg.comfyui_enabled,
        cfg.comfyui_host.clone(),
        cfg.comfyui_port,
        cfg.comfyui_checkpoint.clone(),
        cfg.comfyui_profile_id.clone(),
    )
}

// ---------------------------------------------------------------------------
// 1. POST /ai/comfyui/config (Read or update disabled-by-default loopback settings)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyConfigRequest {
    conversation_id: String,
    #[serde(default)]
    update: bool,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    port: Option<u16>,
    #[serde(default)]
    checkpoint: Option<String>,
    #[serde(default)]
    profile_id: Option<String>,
    #[serde(default)]
    persist: bool,
}

pub(crate) async fn config(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: ComfyConfigRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let adapter_allowed = state.comfyui_adapter_enabled();

    if req.update {
        if !adapter_allowed {
            return Err(ActionError::msg(
                StatusCode::SERVICE_UNAVAILABLE,
                "Адаптер ComfyUI отключён при запуске (--no-ai-comfyui); принятые слои и локальные режимы сохранены",
            ));
        }
        let (cur_en, cur_h, cur_p, cur_ck, cur_pr) = read_comfy_cfg(&state);
        let next_en = req.enabled.unwrap_or(cur_en);
        let next_h_raw = req.host.as_deref().unwrap_or(&cur_h);
        let next_p_raw = req.port.unwrap_or(cur_p);
        let (norm_h, norm_p) = validate_comfyui_endpoint(next_h_raw, next_p_raw)
            .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
        let next_ck = match req.checkpoint.as_deref() {
            Some(c) => validate_comfyui_checkpoint_id(c)
                .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?,
            None => cur_ck,
        };
        let next_pr = match req.profile_id.as_deref() {
            Some(pr) if pr.trim() == PROFILE_SDXL_INPAINT_V1 => PROFILE_SDXL_INPAINT_V1.to_string(),
            Some(pr) => {
                return Err(ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    format!("Неизвестный профиль графа '{pr}' (разрешён только '{PROFILE_SDXL_INPAINT_V1}')"),
                ));
            }
            None => cur_pr,
        };
        let snap = {
            let mut cfg = state.config.write().unwrap_or_else(|e| e.into_inner());
            cfg.comfyui_enabled = next_en;
            cfg.comfyui_host = norm_h;
            cfg.comfyui_port = norm_p;
            cfg.comfyui_checkpoint = next_ck;
            cfg.comfyui_profile_id = next_pr;
            cfg.clone()
        };
        if req.persist {
            snap.save_to_config_json(&state.base_dir).map_err(|e| {
                ActionError::msg(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Не удалось сохранить настройки ComfyUI: {e}"),
                )
            })?;
        }
    }

    let (enabled, host, port, checkpoint, profile_id) = read_comfy_cfg(&state);
    let unresolved = state.db.operations.unresolved_comfy_intent().ok().flatten();
    let calibrations = load_calibrations(&state.base_dir);
    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "adapter_allowed": adapter_allowed,
            "rollback_note": if !adapter_allowed {
                json!("Адаптер ComfyUI отключён флагом --no-ai-comfyui. Все принятые слои MA-10 и локальные режимы Fast/Smart полностью доступны.")
            } else {
                Value::Null
            },
            "config": {
                "enabled": enabled && adapter_allowed,
                "configured_enabled": enabled,
                "host": host,
                "port": port,
                "checkpoint": checkpoint,
                "profile_id": profile_id,
            },
            "calibrations": calibrations,
            "unresolved_intent": unresolved.as_ref().map(|u| format_intent_json(u, None)),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 2. POST /ai/comfyui/check (MA-14.1 connection, version, nodes, models, queue)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyCheckRequest {
    conversation_id: String,
    #[serde(default)]
    host: Option<String>,
    #[serde(default)]
    port: Option<u16>,
}

pub(crate) async fn check(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.comfyui_adapter_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Адаптер ComfyUI отключён при запуске (--no-ai-comfyui)",
        ));
    }
    let req: ComfyCheckRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let (enabled, cfg_h, cfg_p, checkpoint, profile_id) = read_comfy_cfg(&state);
    let host = req.host.as_deref().unwrap_or(&cfg_h);
    let port = req.port.unwrap_or(cfg_p);
    let endpoint = resolve_loopback_endpoint(host, port)
        .await
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
    let endpoint_key = endpoint.endpoint_key();
    state.ai_sessions.comfy.invalidate_probe(&endpoint_key);
    let client = ComfyClient::new(endpoint)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let report = client
        .probe(REQUIRED_GRAPH_NODES, FORBIDDEN_NETWORK_NODES)
        .await;
    state.ai_sessions.comfy.store_probe(&endpoint_key, &report);
    let unresolved = state.db.operations.unresolved_comfy_intent().ok().flatten();
    let calibrations = load_calibrations(&state.base_dir);
    let checkpoint_found =
        !checkpoint.is_empty() && report.checkpoints.iter().any(|c| c == &checkpoint);

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "configured_enabled": enabled,
            "profile_id": profile_id,
            "selected_checkpoint": checkpoint,
            "selected_checkpoint_found": checkpoint_found,
            "probe": report,
            "calibrations": calibrations,
            "unresolved_intent": unresolved.as_ref().map(|u| format_intent_json(u, None)),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 3. POST /ai/comfyui/preview (MA-14.3 pre-transfer disclosure, 0 uploads, 0 disk writes)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyPreviewRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    #[serde(default)]
    mask_rect: Option<[u32; 4]>,
    #[serde(default)]
    strokes: Vec<RedrawStrokeInput>,
    #[serde(default)]
    expand_px: u8,
    #[serde(default)]
    params: Option<ComfyInpaintParams>,
}

pub(crate) async fn preview(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.comfyui_adapter_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Адаптер ComfyUI отключён при запуске (--no-ai-comfyui)",
        ));
    }
    let req: ComfyPreviewRequest = parse_strict_body(&body)?;
    let scope = own_tab_session(&state, &h, &req.conversation_id, false, |s| {
        resolve_authorized_chapter(s).ok_or_else(|| {
            ActionError::msg(
                StatusCode::CONFLICT,
                "Сначала откройте главу в области чтения Мико",
            )
        })
    })?;
    if !scope.pages.is_empty() && !scope.pages.iter().any(|p| p == &req.page) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Страница вне выбранной области главы (X18)",
        ));
    }

    let (enabled, host, port, cfg_ckpt, cfg_prof) = read_comfy_cfg(&state);
    if !enabled {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Локальный ComfyUI выключен в настройках — включите его и проверьте соединение, либо используйте Fast/Smart",
        ));
    }
    let mut params = req.params.unwrap_or_default();
    if params.checkpoint.trim().is_empty() {
        params.checkpoint = cfg_ckpt;
    }
    if params.profile_id.trim().is_empty() {
        params.profile_id = cfg_prof;
    }
    params
        .validate()
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;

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

    let page_name = req.page.clone();
    let exp_rev = req.expected_revision;
    let mask_rect = req.mask_rect;
    let strokes = req.strokes.clone();
    let expand_px = req.expand_px.min(32);
    let feather_px = params.feather_px;
    let sd = src_dir.clone();
    let od = out_dir.clone();
    let st_p = state.clone();

    let (src_sha, base_full, mask_a_full, prep) = tokio::task::spawn_blocking(move || {
        let src_p = sd.join(&page_name);
        if !src_p.is_file() {
            return Err((
                StatusCode::NOT_FOUND,
                "Исходник страницы не найден".to_string(),
            ));
        }
        let manifest = store::read(&od).unwrap_or_else(|_| json!({"pages":{}}));
        let entry = manifest.get("pages").and_then(|p| p.get(&page_name));
        let live_rev = entry.and_then(|v| v["revision"].as_u64()).unwrap_or(0);
        if live_rev != exp_rev {
            return Err((
                StatusCode::CONFLICT,
                format!("Ревизия страницы изменилась (ожидалась {exp_rev}, актуальная {live_rev})"),
            ));
        }
        let src_bytes = fs::read(&src_p).map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Чтение исходника: {e}"),
            )
        })?;
        let src_sha = hex::encode(Sha256::digest(&src_bytes));
        let orig_rgb = image::load_from_memory(&src_bytes)
            .map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    format!("Декодирование исходника: {e}"),
                )
            })?
            .to_rgb8();

        // Build clean base B via unified MA-10 canvas (falls back cleanly to orig_rgb on preview)
        let blocks: Vec<TextBlock> = entry
            .and_then(|e| serde_json::from_value(e["blocks"].clone()).ok())
            .unwrap_or_default();
        let base_rgb: RgbImage = match redraw_store::prepare_page_canvas(
            &st_p,
            "ComfyUI · предпросмотр основы",
            Some(&src_p),
            Some(&od),
            entry,
            &orig_rgb,
            &blocks,
            CleanOptions::default(),
        ) {
            Ok(prep_c) => (*prep_c.canvas).clone(),
            Err(_) => orig_rgb.clone(),
        };

        let (w, h) = base_rgb.dimensions();
        let mask_a: GrayImage = if !strokes.is_empty() {
            let mask_in = RedrawMaskInput::Strokes(strokes);
            let pm = preview_redraw_mask_a(w, h, &mask_in, expand_px, None)
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            let rect_i = pm.visible_rect;
            let mut full = GrayImage::new(w, h);
            let rw = (rect_i[2] - rect_i[0]).max(0) as u32;
            let rh = (rect_i[3] - rect_i[1]).max(0) as u32;
            for ry in 0..rh {
                for rx in 0..rw {
                    let gx = rect_i[0] as u32 + rx;
                    let gy = rect_i[1] as u32 + ry;
                    if gx < w && gy < h {
                        full.put_pixel(gx, gy, Luma([pm.mask_a[(ry * rw + rx) as usize]]));
                    }
                }
            }
            full
        } else if let Some([x1, y1, x2, y2]) = mask_rect {
            let mut full = GrayImage::new(w, h);
            let rx1 = x1.min(w);
            let ry1 = y1.min(h);
            let rx2 = x2.min(w);
            let ry2 = y2.min(h);
            if rx1 >= rx2 || ry1 >= ry2 {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "Пустой прямоугольник маски A".into(),
                ));
            }
            for y in ry1..ry2 {
                for x in rx1..rx2 {
                    full.put_pixel(x, y, Luma([255]));
                }
            }
            full
        } else {
            return Err((
                StatusCode::BAD_REQUEST,
                "Укажите strokes или mask_rect для формирования маски A".into(),
            ));
        };

        let prep = prepare_comfy_inputs(&base_rgb, &mask_a, feather_px)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        Ok((src_sha, base_rgb, mask_a, prep))
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|(code, msg)| ActionError::msg(code, msg))?;

    // Compute deterministic request digest over all transmitted data & parameters
    let mut hasher = Sha256::new();
    hasher.update(scope.folder.as_bytes());
    hasher.update(scope.lang.as_bytes());
    hasher.update(req.page.as_bytes());
    hasher.update(exp_rev.to_le_bytes());
    hasher.update(src_sha.as_bytes());
    hasher.update(&prep.crop_rgb_png);
    hasher.update(&prep.comfy_mask_rgba_png);
    hasher.update(serde_json::to_vec(&params).unwrap_or_default());
    let request_digest = hex::encode(hasher.finalize());

    let proposal_id = format!(
        "cfp_{}",
        &super::chat::id().map_err(ActionError::status)?[..18]
    );
    let crop_b64 = BASE64.encode(&prep.crop_rgb_png);
    let mask_b64 = BASE64.encode(&prep.comfy_mask_rgba_png);

    let pending = PendingComfyProposal {
        proposal_id: proposal_id.clone(),
        request_digest: request_digest.clone(),
        folder: scope.folder.clone(),
        lang: scope.lang.clone(),
        page: req.page.clone(),
        expected_revision: exp_rev,
        source_sha256: src_sha,
        params: params.clone(),
        transform: prep.transform.clone(),
        crop_rgb_png: prep.crop_rgb_png,
        comfy_mask_rgba_png: prep.comfy_mask_rgba_png,
        mask_a_full: Arc::new(mask_a_full),
        base_full: Arc::new(base_full),
        expires: Instant::now() + PROPOSAL_TTL,
    };

    own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let now = Instant::now();
        session.comfy.proposals.retain(|_, p| p.expires > now);
        if session.comfy.proposals.len() >= MAX_PENDING_PROPOSALS {
            if let Some(old) = session
                .comfy
                .proposals
                .iter()
                .min_by_key(|(_, p)| p.expires)
                .map(|(k, _)| k.clone())
            {
                session.comfy.proposals.remove(&old);
            }
        }
        session.comfy.proposals.insert(proposal_id.clone(), pending);
        Ok(())
    })?;

    let calibrations = load_calibrations(&state.base_dir);
    let matching_cal = calibrations
        .iter()
        .find(|c| c.profile_id == params.profile_id && c.checkpoint == params.checkpoint);

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "proposal_id": proposal_id,
            "request_digest": request_digest,
            "endpoint": format!("{host}:{port}"),
            "page": req.page,
            "expected_revision": exp_rev,
            "transform": prep.transform,
            "active_a_pixels": prep.active_a_pixels,
            "crop_preview_b64": crop_b64,
            "mask_preview_b64": mask_b64,
            "params": params,
            "graph_summary": {
                "profile_id": PROFILE_SDXL_INPAINT_V1,
                "nodes_count": 9,
                "output_node": EXPECTED_OUTPUT_NODE_ID,
                "network_nodes": 0,
                "llm_authored_graph_allowed": false,
            },
            "disclosure": {
                "sent_to_comfyui": [
                    format!("Кадрированный фрагмент страницы {}×{} (дополненный до кратности 8)", prep.transform.padded_w, prep.transform.padded_h),
                    "RGBA-маска (полярность LoadImage: 1 − alpha) с новым внутренним именем файла",
                    format!("Параметры встроенного графа {} и текстовое задание", params.profile_id),
                ],
                "remains_on_comfyui_service": [
                    "Загруженные кроп и маска в папке input/ локального ComfyUI",
                    "Сгенерированное изображение в папке output/ локального ComfyUI",
                    "Временные превью и запись в истории/очереди (/history) ComfyUI с метаданными графа",
                ],
                "studio_does_not_clean_comfyui": true,
            },
            "calibration": matching_cal,
            "calibration_recommended": matching_cal.is_none(),
            "disk_writes_during_preview": 0,
            "uploads_during_preview": 0,
        }),
    ))
}

// ---------------------------------------------------------------------------
// 4. POST /ai/comfyui/start (MA-14.3 & MA-14.4 confirm, durable intent, admission, run)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyStartRequest {
    conversation_id: String,
    proposal_id: String,
    #[serde(default)]
    expected_request_digest: Option<String>,
    #[serde(default)]
    operation_key: Option<String>,
    /// Optional legacy field kept for backward-compatible JSON parsing (Rule 26).
    #[serde(default, rename = "consent_disclosure")]
    _consent_disclosure: bool,
}

pub(crate) async fn start(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.comfyui_adapter_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Адаптер ComfyUI отключён при запуске (--no-ai-comfyui)",
        ));
    }
    let req: ComfyStartRequest = parse_strict_body(&body)?;

    // X13 idempotency check in FULL SQLite BEFORE consuming in-memory proposal!
    if let Some(op_key) = req
        .operation_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
        if let Some(existing) = state
            .db
            .operations
            .get_comfy_intent_by_operation_key(op_key)
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        {
            if let Some(ref exp_d) = req.expected_request_digest {
                if exp_d.trim() != existing.params_hash {
                    return Err(ActionError::msg(
                        StatusCode::CONFLICT,
                        "Ключ operation_key уже использован с другими параметрами ComfyUI (X13)",
                    ));
                }
            }
            let live = state.ai_sessions.comfy.get_job(&existing.id);
            return Ok(no_store_json(
                StatusCode::OK,
                json!({
                    "status": "replayed",
                    "replayed": true,
                    "intent": format_intent_json(&existing, live.as_ref()),
                }),
            ));
        }
    }

    let (enabled, host, port, _, _) = read_comfy_cfg(&state);
    if !enabled {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Локальный ComfyUI выключен в настройках",
        ));
    }

    // Block immediately if MA-01 device slot OR an unresolved ComfyUI operation is waiting for reconcile!
    if let Some(unfin) = state
        .db
        .operations
        .unresolved_comfy_intent()
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            format!(
                "Новые отправки в ComfyUI заблокированы: есть неразрешённая операция {} ({}). Сначала выполните сверку.",
                unfin.id,
                stage_label_ru(unfin.stage.code())
            ),
        ));
    }
    let dev_q = state.translator.llamacpp().device_status();
    if let Some(dev_op) = state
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
                "Допуск GPU заблокирован из-за неопределённого исхода ({}): сначала выполните сверку устройства",
                dev_op.id
            ),
        ));
    }

    let proposal = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let now = Instant::now();
        session.comfy.proposals.retain(|_, p| p.expires > now);
        session
            .comfy
            .proposals
            .get(&req.proposal_id)
            .cloned()
            .ok_or_else(|| {
                ActionError::msg(
                    StatusCode::CONFLICT,
                    "Предпросмотр передачи ComfyUI истёк или не найден — выполните предпросмотр заново",
                )
            })
    })?;

    if let Some(ref exp_d) = req.expected_request_digest {
        if exp_d.trim() != proposal.request_digest {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Параметры или маска изменились после предпросмотра (request_digest mismatch)",
            ));
        }
    }

    // Re-verify live page revision and source SHA-256 (X01 / X03) before persisting intent
    let (src_dir, out_dir) = chapter_book::paths(&state, &proposal.folder, &proposal.lang)
        .map_err(|(code, axum::Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        })?;
    let sd = src_dir.clone();
    let od = out_dir.clone();
    let pg = proposal.page.clone();
    let exp_rev = proposal.expected_revision;
    let exp_sha = proposal.source_sha256.clone();
    tokio::task::spawn_blocking(move || -> Result<(), String> {
        let manifest = store::read(&od).unwrap_or_else(|_| json!({"pages":{}}));
        let live_rev = manifest
            .get("pages")
            .and_then(|p| p.get(&pg))
            .and_then(|v| v["revision"].as_u64())
            .unwrap_or(0);
        if live_rev != exp_rev {
            return Err("Ревизия страницы изменилась после предпросмотра (X01)".into());
        }
        let raw = fs::read(sd.join(&pg)).map_err(|_| "Исходник страницы недоступен".to_string())?;
        let live_sha = hex::encode(Sha256::digest(&raw));
        if live_sha != exp_sha {
            return Err("Исходный файл страницы изменился после предпросмотра (X03)".into());
        }
        Ok(())
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;

    let endpoint = resolve_loopback_endpoint(&host, port)
        .await
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;

    let op_key = req
        .operation_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("cf_{}", proposal.proposal_id));

    let (intent_rec, replayed) = state
        .db
        .operations
        .begin_comfy_intent(&ComfyIntentInput {
            operation_key: op_key.clone(),
            params_hash: proposal.request_digest.clone(),
            endpoint: endpoint.endpoint_key(),
            profile_id: proposal.params.profile_id.clone(),
            targeted_interrupt_supported: false,
        })
        .map_err(|e| match e {
            StorageError::Conflict => ActionError::msg(
                StatusCode::CONFLICT,
                "Ключ operation_key уже использован с другими параметрами ComfyUI (X13)",
            ),
            other => ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, other.to_string()),
        })?;

    if !replayed {
        let _ = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
            session.comfy.proposals.remove(&req.proposal_id);
            Ok(())
        });

        let live_job = LiveComfyJob {
            page: proposal.page.clone(),
            expected_revision: proposal.expected_revision,
            stage: "reserved".into(),
            stage_label: stage_label_ru("reserved").into(),
            prompt_id: String::new(),
            progress_value: 0,
            progress_max: proposal.params.steps as u64,
            waiting_foreign_queue: false,
            foreign_queue_count: 0,
            targeted_interrupt_supported: false,
            cancel_discard_only: false,
            cancel_requested: false,
            changed_outside_a: 0,
            changed_inside_a: 0,
            result_sha256: String::new(),
            result_preview_b64: None,
            clean_png_bytes: None,
            composed_full_png_bytes: None,
            metrics: None,
            mem_before: None,
            mem_after: None,
            duration_ms: 0,
            error: None,
            reconcile_required: false,
            updated_at: Instant::now(),
        };
        let cancel_flag = state
            .ai_sessions
            .comfy
            .register_active(&intent_rec.id, live_job);

        let st_clone = state.clone();
        let id_clone = intent_rec.id.clone();
        tokio::spawn(async move {
            run_comfy_job(
                st_clone.clone(),
                id_clone.clone(),
                endpoint,
                proposal,
                cancel_flag,
            )
            .await;
            st_clone.ai_sessions.comfy.finish_active(&id_clone);
        });
    }

    let live = state.ai_sessions.comfy.get_job(&intent_rec.id);
    Ok(no_store_json(
        if replayed {
            StatusCode::OK
        } else {
            StatusCode::ACCEPTED
        },
        json!({
            "status": if replayed { "replayed" } else { "accepted" },
            "replayed": replayed,
            "intent": format_intent_json(&intent_rec, live.as_ref()),
        }),
    ))
}

async fn run_comfy_job(
    state: Arc<AppState>,
    intent_id: String,
    endpoint: transport::ResolvedComfyEndpoint,
    proposal: PendingComfyProposal,
    cancel_flag: Arc<AtomicBool>,
) {
    let started_inst = Instant::now();
    let fail_before_submit = |state: &AppState, id: &str, msg: String| {
        let _ = state.db.operations.update_comfy_stage(
            id,
            ComfyIntentStage::Failed,
            None,
            None,
            None,
            Some(&msg),
        );
        state.ai_sessions.comfy.update_job(id, |j| {
            j.stage = "failed".into();
            j.stage_label = stage_label_ru("failed").into();
            j.error = Some(msg);
            j.waiting_foreign_queue = false;
        });
    };

    let ep_key = endpoint.ws_host_header.clone();
    let client = match ComfyClient::new(endpoint) {
        Ok(c) => c,
        Err(e) => {
            fail_before_submit(&state, &intent_id, e);
            return;
        }
    };

    // ---- MA-14.4 Phase A: Wait on foreign ComfyUI queue WITHOUT holding DeviceLease (X04)! ----
    let wait_deadline = Instant::now() + Duration::from_secs(FOREIGN_QUEUE_WAIT_MAX_SECS);
    loop {
        if cancel_flag.load(Ordering::Acquire) {
            let _ = state.db.operations.update_comfy_stage(
                &intent_id,
                ComfyIntentStage::Cancelled,
                None,
                None,
                None,
                Some("Отменено до захвата устройства"),
            );
            state.ai_sessions.comfy.update_job(&intent_id, |j| {
                j.stage = "cancelled".into();
                j.stage_label = stage_label_ru("cancelled").into();
                j.waiting_foreign_queue = false;
            });
            return;
        }
        match client.get_queue().await {
            Ok(q) => {
                let foreign = q.foreign_count(None);
                if foreign == 0 {
                    state.ai_sessions.comfy.update_job(&intent_id, |j| {
                        j.waiting_foreign_queue = false;
                        j.foreign_queue_count = 0;
                    });
                    break;
                }
                if Instant::now() >= wait_deadline {
                    fail_before_submit(
                        &state,
                        &intent_id,
                        format!("Чужая очередь ComfyUI ({foreign} задач) не освободилась за {FOREIGN_QUEUE_WAIT_MAX_SECS} с (X04)"),
                    );
                    return;
                }
                state.ai_sessions.comfy.update_job(&intent_id, |j| {
                    j.stage = "waiting_foreign_queue".into();
                    j.stage_label = stage_label_ru("waiting_foreign_queue").into();
                    j.waiting_foreign_queue = true;
                    j.foreign_queue_count = foreign;
                });
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
            Err(e) => {
                fail_before_submit(&state, &intent_id, e);
                return;
            }
        }
    }

    // ---- MA-14.4 Phase B: Acquire MA-01 DeviceLease & verify headroom + foreign queue ----
    let mgr = state.translator.llamacpp();
    let lease = mgr.acquire_device("ComfyUI inpainting").await;
    if let Err(err) = lease.check_ready() {
        drop(lease);
        fail_before_submit(&state, &intent_id, err);
        return;
    }

    // Re-check foreign queue UNDER lease (X04 race guard: never touch foreign queue!)
    match client.get_queue().await {
        Ok(q) if q.foreign_count(None) > 0 => {
            let n = q.foreign_count(None);
            drop(lease);
            fail_before_submit(
                &state,
                &intent_id,
                format!("Появилась чужая задача в очереди ComfyUI ({n}) — запуск отложен без изменения чужих заданий (X04)"),
            );
            return;
        }
        Err(e) => {
            drop(lease);
            fail_before_submit(&state, &intent_id, e);
            return;
        }
        Ok(_) => {}
    }

    // Check GPU / RAM / commit headroom; unload ONLY managed idle studio resources if needed!
    let mut mem_before = miko_translator::gpu::sample();
    let calibrations = load_calibrations(&state.base_dir);
    let cal = calibrations.iter().find(|c| {
        c.profile_id == proposal.params.profile_id && c.checkpoint == proposal.params.checkpoint
    });
    let warm_resident = state
        .ai_sessions
        .comfy
        .warm_resident_vram(&ep_key, &proposal.params.checkpoint);
    let req_vram = cal
        .map(|c| {
            c.peak_delta_vram_mib
                .saturating_sub(warm_resident)
                .saturating_add(SAFETY_HEADROOM_MIB)
                .max(MIN_FREE_VRAM_MIB)
        })
        .unwrap_or(MIN_FREE_VRAM_MIB);
    let req_ram = cal
        .map(|c| c.peak_delta_ram_mib.saturating_add(SAFETY_HEADROOM_MIB))
        .unwrap_or(MIN_FREE_RAM_MIB);

    let low_vram = mem_before.free_mib.is_some_and(|f| f < req_vram);
    let tight_for_sdxl = warm_resident == 0
        && mem_before
            .free_mib
            .is_some_and(|f| f < req_vram.max(SDXL_UNLOAD_IDLE_THRESHOLD_MIB));
    let low_ram = mem_before.host_free().is_some_and(|f| f < req_ram);
    if low_vram || tight_for_sdxl || low_ram {
        // Release ONLY studio-managed idle GGUF & ONNX engines (never external Ollama or ComfyUI /free!)
        mgr.stop_locked(&lease).await;
        release_idle_onnx_engines(&state);
        tokio::time::sleep(Duration::from_millis(450)).await;
        mem_before = miko_translator::gpu::sample();
        if mem_before.free_mib.is_some_and(|f| f < req_vram)
            || mem_before.host_free().is_some_and(|f| f < req_ram)
        {
            drop(lease);
            fail_before_submit(
                &state,
                &intent_id,
                format!(
                    "Недостаточно свободной памяти для ComfyUI (X16): нужно ≥{req_vram} МиБ VRAM и ≥{req_ram} МиБ RAM; уменьшите кроп или используйте Fast/Smart"
                ),
            );
            return;
        }
    }
    state.ai_sessions.comfy.update_job(&intent_id, |j| {
        j.mem_before = Some(gpu_sample_json(&mem_before));
    });

    // Live probe right before upload: confirm required nodes, allowed checkpoints & targeted interrupt support!
    let probe = client
        .probe(REQUIRED_GRAPH_NODES, FORBIDDEN_NETWORK_NODES)
        .await;
    if !probe.reachable {
        drop(lease);
        fail_before_submit(
            &state,
            &intent_id,
            probe
                .error
                .unwrap_or_else(|| "ComfyUI недоступен (X05)".into()),
        );
        return;
    }
    if !probe.required_nodes_missing.is_empty() {
        drop(lease);
        fail_before_submit(
            &state,
            &intent_id,
            format!(
                "В ComfyUI отсутствуют обязательные узлы графа: {} (X05)",
                probe.required_nodes_missing.join(", ")
            ),
        );
        return;
    }

    let targeted_supported = probe.targeted_interrupt_supported;
    let _ = state.db.operations.update_comfy_stage(
        &intent_id,
        ComfyIntentStage::Uploading,
        None,
        Some(targeted_supported),
        None,
        None,
    );
    state.ai_sessions.comfy.update_job(&intent_id, |j| {
        j.stage = "uploading".into();
        j.stage_label = stage_label_ru("uploading").into();
        j.targeted_interrupt_supported = targeted_supported;
    });

    // ---- MA-14.3: Upload crop & RGBA mask under studio-generated internal filenames ----
    let in_name = format!("miko_in_{}.png", &intent_id[..16]);
    let mask_name = format!("miko_mask_{}.png", &intent_id[..16]);
    let out_prefix = format!("miko_out_{}", &intent_id[..16]);

    let uploaded_in = match client
        .upload_image(&in_name, proposal.crop_rgb_png.clone())
        .await
    {
        Ok(n) => n,
        Err(e) => {
            drop(lease);
            fail_before_submit(&state, &intent_id, e);
            return;
        }
    };
    let uploaded_mask = match client
        .upload_image(&mask_name, proposal.comfy_mask_rgba_png.clone())
        .await
    {
        Ok(n) => n,
        Err(e) => {
            drop(lease);
            fail_before_submit(&state, &intent_id, e);
            return;
        }
    };

    // Build AND independently validate the pinned API graph before POST /prompt!
    let graph =
        match build_sdxl_inpaint_graph(&proposal.params, &uploaded_in, &uploaded_mask, &out_prefix)
        {
            Ok(g) => g,
            Err(e) => {
                drop(lease);
                fail_before_submit(&state, &intent_id, e);
                return;
            }
        };
    if let Err(e) = validate_comfy_graph(&graph, &probe.checkpoints) {
        drop(lease);
        fail_before_submit(&state, &intent_id, e);
        return;
    }

    if cancel_flag.load(Ordering::Acquire) {
        drop(lease);
        let _ = state.db.operations.update_comfy_stage(
            &intent_id,
            ComfyIntentStage::Cancelled,
            None,
            None,
            None,
            Some("Отменено до отправки /prompt"),
        );
        state.ai_sessions.comfy.update_job(&intent_id, |j| {
            j.stage = "cancelled".into();
            j.stage_label = stage_label_ru("cancelled").into();
        });
        return;
    }

    // Best-effort loopback WS connection before submitting /prompt
    let client_uuid = format!("miko_{intent_id}");
    let mut ws_opt = client.connect_ws(&client_uuid).await.ok();

    // Persist `Submitting` durably (FULL sync) BEFORE POST /prompt!
    if let Err(e) = state.db.operations.update_comfy_stage(
        &intent_id,
        ComfyIntentStage::Submitting,
        None,
        Some(targeted_supported),
        None,
        None,
    ) {
        drop(lease);
        fail_before_submit(
            &state,
            &intent_id,
            format!("Сбой FULL-журнала ComfyUI: {e}"),
        );
        return;
    }
    state.ai_sessions.comfy.update_job(&intent_id, |j| {
        j.stage = "submitting".into();
        j.stage_label = stage_label_ru("submitting").into();
    });

    // ---- MA-14.3: Single POST /prompt (NEVER retry on ambiguous network loss — X06!) ----
    let local_prompt_uuid = hex32_to_uuid_v4(&intent_id);
    let prompt_id = match client
        .submit_prompt_once(&graph, &client_uuid, &local_prompt_uuid)
        .await
    {
        SubmitPromptOutcome::Accepted { prompt_id } => prompt_id,
        SubmitPromptOutcome::Rejected { detail } => {
            drop(lease);
            fail_before_submit(&state, &intent_id, detail);
            return;
        }
        SubmitPromptOutcome::AmbiguousLost { detail } => {
            // X06: lost response before prompt_id -> MUST lock MA-01 admission until explicit reconcile!
            let _ = state.db.operations.update_comfy_stage(
                &intent_id,
                ComfyIntentStage::Unknown,
                None,
                Some(targeted_supported),
                None,
                Some(&detail),
            );
            state.ai_sessions.comfy.update_job(&intent_id, |j| {
                j.stage = "unknown".into();
                j.stage_label = stage_label_ru("unknown").into();
                j.error = Some(detail);
                j.reconcile_required = true;
            });
            drop(lease);
            return;
        }
    };

    // Bind confirmed prompt_id immediately in FULL SQLite
    let _ = state.db.operations.update_comfy_stage(
        &intent_id,
        ComfyIntentStage::Submitted,
        Some(&prompt_id),
        Some(targeted_supported),
        None,
        None,
    );
    state.ai_sessions.comfy.update_job(&intent_id, |j| {
        j.stage = "submitted".into();
        j.stage_label = stage_label_ru("submitted").into();
        j.prompt_id = prompt_id.clone();
    });

    // ---- Observe execution via WS + /queue + /history/{prompt_id} + MA-14.5 cancel ----
    let mut interrupt_sent = false;
    let mut discard_result = false;
    let mut consecutive_poll_errors = 0u32;
    let history_entry: Value;

    loop {
        // Handle user cancel request (MA-14.5)
        if cancel_flag.load(Ordering::Acquire) && !interrupt_sent && !discard_result {
            if let Ok(q) = client.get_queue().await {
                if q.contains_pending(&prompt_id) {
                    // Pending in queue: safe to delete OUR own prompt_id only!
                    if client.delete_own_pending_prompt(&prompt_id).await.is_ok() {
                        let _ = state.db.operations.update_comfy_stage(
                            &intent_id,
                            ComfyIntentStage::Cancelled,
                            Some(&prompt_id),
                            None,
                            None,
                            Some("Снято из очереди до старта генерации"),
                        );
                        state.ai_sessions.comfy.update_job(&intent_id, |j| {
                            j.stage = "cancelled".into();
                            j.stage_label = stage_label_ru("cancelled").into();
                        });
                        drop(lease);
                        return;
                    }
                } else if q.contains_running(&prompt_id) && targeted_supported {
                    // Proven targeted interrupt AND confirmed ownership in queue_running!
                    let _ = client.send_targeted_interrupt(&prompt_id).await;
                    interrupt_sent = true;
                    discard_result = true;
                } else {
                    // Legacy server without proven targeted interrupt (or unknown running ownership):
                    // NEVER call global /interrupt or /free! Reject result locally and wait out occupancy!
                    discard_result = true;
                    state.ai_sessions.comfy.update_job(&intent_id, |j| {
                        j.cancel_discard_only = true;
                    });
                }
            } else {
                discard_result = true;
                state.ai_sessions.comfy.update_job(&intent_id, |j| {
                    j.cancel_discard_only = true;
                });
            }
        }

        // Drain WS events (best-effort; WS drop never re-submits!)
        if let Some(ref mut ws) = ws_opt {
            match ws.next_event(Duration::from_millis(180)).await {
                Ok(Some(ComfyWsEvent::Progress {
                    value,
                    max,
                    prompt_id: ev_pid,
                })) => {
                    if ev_pid.is_none() || ev_pid.as_deref() == Some(prompt_id.as_str()) {
                        state.ai_sessions.comfy.update_job(&intent_id, |j| {
                            j.stage = "running".into();
                            j.stage_label = stage_label_ru("running").into();
                            j.progress_value = value;
                            j.progress_max = max;
                        });
                    }
                }
                Ok(Some(ComfyWsEvent::Executing {
                    node: Some(_),
                    prompt_id: ev_pid,
                })) => {
                    if ev_pid.is_none() || ev_pid.as_deref() == Some(prompt_id.as_str()) {
                        let _ = state.db.operations.update_comfy_stage(
                            &intent_id,
                            ComfyIntentStage::Running,
                            Some(&prompt_id),
                            None,
                            None,
                            None,
                        );
                        state.ai_sessions.comfy.update_job(&intent_id, |j| {
                            j.stage = "running".into();
                            j.stage_label = stage_label_ru("running").into();
                        });
                    }
                }
                Ok(Some(ComfyWsEvent::ExecutionInterrupted { prompt_id: ev_pid }))
                    if ev_pid == prompt_id =>
                {
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Cancelled,
                        Some(&prompt_id),
                        None,
                        None,
                        Some("Прервано адресно в ComfyUI"),
                    );
                    state.ai_sessions.comfy.update_job(&intent_id, |j| {
                        j.stage = "cancelled".into();
                        j.stage_label = stage_label_ru("cancelled").into();
                    });
                    drop(lease);
                    return;
                }
                Ok(Some(ComfyWsEvent::ExecutionError {
                    prompt_id: ev_pid,
                    message,
                })) if ev_pid == prompt_id => {
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Failed,
                        Some(&prompt_id),
                        None,
                        None,
                        Some(&message),
                    );
                    state.ai_sessions.comfy.update_job(&intent_id, |j| {
                        j.stage = "failed".into();
                        j.stage_label = stage_label_ru("failed").into();
                        j.error = Some(message);
                    });
                    drop(lease);
                    return;
                }
                Err(_) => {
                    // WS disconnected -> continue reconciling via /queue & /history without re-submitting!
                    ws_opt = None;
                }
                _ => {}
            }
        } else {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        // Authoritative reconciliation via /history/{prompt_id} and /queue
        match client.get_history(&prompt_id).await {
            Ok(Some(hist)) => {
                history_entry = hist;
                break;
            }
            Ok(None) => {
                consecutive_poll_errors = 0;
                // Check /queue to see if prompt disappeared (interrupted/evicted)
                if let Ok(q) = client.get_queue().await {
                    if !q.contains_running(&prompt_id) && !q.contains_pending(&prompt_id) {
                        // Double-check /history once more to avoid race between queue pop & history write
                        if let Ok(Some(hist2)) = client.get_history(&prompt_id).await {
                            history_entry = hist2;
                            break;
                        }
                        if discard_result || interrupt_sent {
                            let _ = state.db.operations.update_comfy_stage(
                                &intent_id,
                                ComfyIntentStage::Cancelled,
                                Some(&prompt_id),
                                None,
                                None,
                                Some("Задание завершено/прервано; результат отброшен"),
                            );
                            state.ai_sessions.comfy.update_job(&intent_id, |j| {
                                j.stage = "cancelled".into();
                                j.stage_label = stage_label_ru("cancelled").into();
                            });
                            drop(lease);
                            return;
                        }
                    }
                }
            }
            Err(e) => {
                consecutive_poll_errors += 1;
                if consecutive_poll_errors >= 3 {
                    // X06: lost contact after prompt_id -> lock MA-01 admission until explicit reconcile!
                    let msg = format!(
                        "Потеряна связь с ComfyUI после получения prompt_id={prompt_id} ({e}); требуется сверка (X06)"
                    );
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Unknown,
                        Some(&prompt_id),
                        None,
                        None,
                        Some(&msg),
                    );
                    state.ai_sessions.comfy.update_job(&intent_id, |j| {
                        j.stage = "unknown".into();
                        j.stage_label = stage_label_ru("unknown").into();
                        j.error = Some(msg);
                        j.reconcile_required = true;
                    });
                    drop(lease);
                    return;
                }
            }
        }
    }

    // If cancelled while ComfyUI ran (e.g. legacy server without targeted interrupt), discard result cleanly!
    if discard_result || cancel_flag.load(Ordering::Acquire) {
        let mem_after = miko_translator::gpu::sample();
        let _ = state.db.operations.update_comfy_stage(
            &intent_id,
            ComfyIntentStage::Cancelled,
            Some(&prompt_id),
            None,
            None,
            Some("Отменено пользователем: результат отброшен, занятость учтена до завершения"),
        );
        state.ai_sessions.comfy.update_job(&intent_id, |j| {
            j.stage = "cancelled".into();
            j.stage_label = stage_label_ru("cancelled").into();
            j.mem_after = Some(gpu_sample_json(&mem_after));
            j.duration_ms = started_inst.elapsed().as_millis() as u64;
        });
        drop(lease);
        return;
    }

    // Check execution status in history_entry
    if let Some(msg) =
        transport::extract_comfy_history_error(&history_entry, &proposal.params.checkpoint)
    {
        let _ = state.db.operations.update_comfy_stage(
            &intent_id,
            ComfyIntentStage::Failed,
            Some(&prompt_id),
            None,
            None,
            Some(&msg),
        );
        state.ai_sessions.comfy.update_job(&intent_id, |j| {
            j.stage = "failed".into();
            j.stage_label = stage_label_ru("failed").into();
            j.error = Some(msg);
        });
        drop(lease);
        return;
    }

    // ---- MA-14.3 / X18: Fetch ONLY the single expected output from EXPECTED_OUTPUT_NODE_ID ("9") ----
    let outputs_obj = match history_entry["outputs"].as_object() {
        Some(m) => m,
        None => {
            let msg = "История ComfyUI не содержит outputs (X18)".to_string();
            fail_before_submit(&state, &intent_id, msg);
            drop(lease);
            return;
        }
    };
    if outputs_obj.len() != 1 || !outputs_obj.contains_key(EXPECTED_OUTPUT_NODE_ID) {
        let msg = format!(
            "Неожиданный состав выходных узлов ComfyUI (ожидался только узел {EXPECTED_OUTPUT_NODE_ID}, X18)"
        );
        fail_before_submit(&state, &intent_id, msg);
        drop(lease);
        return;
    }
    let images_arr = match outputs_obj[EXPECTED_OUTPUT_NODE_ID]["images"].as_array() {
        Some(a) if a.len() == 1 => a,
        _ => {
            let msg = "Выходной узел ComfyUI должен вернуть ровно 1 изображение (X18)".to_string();
            fail_before_submit(&state, &intent_id, msg);
            drop(lease);
            return;
        }
    };
    let img_meta = &images_arr[0];
    let out_fname = img_meta["filename"].as_str().unwrap_or("");
    let out_sub = img_meta["subfolder"].as_str().unwrap_or("");
    let out_type = img_meta["type"].as_str().unwrap_or("");

    // Verify returned filename starts with our unique studio prefix (reject foreign/substituted outputs!)
    if !out_fname.starts_with(&out_prefix) {
        let msg = format!(
            "Подмена выходного файла ComfyUI: получено '{out_fname}', ожидался префикс '{out_prefix}' (X18)"
        );
        fail_before_submit(&state, &intent_id, msg);
        drop(lease);
        return;
    }

    let _ = state.db.operations.update_comfy_stage(
        &intent_id,
        ComfyIntentStage::Downloading,
        Some(&prompt_id),
        None,
        None,
        None,
    );
    state.ai_sessions.comfy.update_job(&intent_id, |j| {
        j.stage = "downloading".into();
        j.stage_label = stage_label_ru("downloading").into();
    });

    let (exp_w, exp_h) = proposal.transform.expected_comfy_dims();
    let sanitized = match client
        .download_and_sanitize_output(out_fname, out_sub, out_type, exp_w, exp_h)
        .await
    {
        Ok(s) => s,
        Err(e) => {
            fail_before_submit(&state, &intent_id, e);
            drop(lease);
            return;
        }
    };

    // Inverse transform + strict A-mask blend (`changed_outside_a == 0`) on blocking thread
    let base_full = proposal.base_full.clone();
    let mask_a_full = proposal.mask_a_full.clone();
    let xform = proposal.transform.clone();
    let feather = proposal.params.feather_px;
    let returned_rgb = sanitized.rgb;
    let compose_res = tokio::task::spawn_blocking(move || {
        let c = compose_comfy_output(&base_full, &mask_a_full, &xform, &returned_rgb, feather)?;
        let mut full_png = Vec::new();
        c.composed_full
            .write_to(&mut Cursor::new(&mut full_png), ImageFormat::Png)
            .map_err(|e| format!("Кодирование итогового варианта PNG: {e}"))?;
        let sha = hex::encode(Sha256::digest(&full_png));
        Ok::<_, String>((
            c.changed_outside_a,
            c.changed_inside_a,
            c.metrics,
            full_png,
            sha,
        ))
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|r| r);

    let mem_after = miko_translator::gpu::sample();
    let elapsed_ms = started_inst.elapsed().as_millis() as u64;
    if let (Some(b), Some(a)) = (mem_before.free_mib, mem_after.free_mib) {
        let prev_warm = state
            .ai_sessions
            .comfy
            .warm_resident_vram(&ep_key, &proposal.params.checkpoint);
        let resident = prev_warm.max(b.saturating_sub(a));
        if resident > 0 {
            state.ai_sessions.comfy.record_warm_checkpoint(
                &ep_key,
                &proposal.params.checkpoint,
                resident,
            );
        }
    }

    match compose_res {
        Ok((out_a, in_a, metrics, full_png, res_sha)) => {
            let preview_b64 = BASE64.encode(&sanitized.clean_png_bytes);
            let _ = state.db.operations.update_comfy_stage(
                &intent_id,
                ComfyIntentStage::Done,
                Some(&prompt_id),
                None,
                Some(&res_sha),
                Some(""),
            );
            state.ai_sessions.comfy.update_job(&intent_id, |j| {
                j.stage = "done".into();
                j.stage_label = stage_label_ru("done").into();
                j.changed_outside_a = out_a;
                j.changed_inside_a = in_a;
                j.result_sha256 = res_sha;
                j.result_preview_b64 = Some(preview_b64);
                j.clean_png_bytes = Some(sanitized.clean_png_bytes);
                j.composed_full_png_bytes = Some(full_png);
                j.metrics = serde_json::to_value(metrics).ok();
                j.mem_after = Some(gpu_sample_json(&mem_after));
                j.duration_ms = elapsed_ms;
            });
        }
        Err(e) => {
            fail_before_submit(&state, &intent_id, e);
        }
    }

    // Release DeviceLease cleanly — GGUF is NOT reloaded eagerly (returned lazily on next request!)
    drop(lease);
}

// ---------------------------------------------------------------------------
// 5. POST /ai/comfyui/status
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyIntentIdRequest {
    conversation_id: String,
    intent_id: String,
}

pub(crate) async fn status(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: ComfyIntentIdRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let Some(rec) = state
        .db
        .operations
        .get_comfy_intent(&req.intent_id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Операция ComfyUI не найдена",
        ));
    };
    let live = state.ai_sessions.comfy.get_job(&rec.id);
    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "adapter_allowed": state.comfyui_adapter_enabled(),
            "active_in_memory": state.ai_sessions.comfy.is_active(&rec.id),
            "intent": format_intent_json(&rec, live.as_ref()),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 6. POST /ai/comfyui/cancel (MA-14.5 targeted cancel only when proven supported!)
// ---------------------------------------------------------------------------

pub(crate) async fn cancel(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: ComfyIntentIdRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let Some(rec) = state
        .db
        .operations
        .get_comfy_intent(&req.intent_id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Операция ComfyUI не найдена",
        ));
    };

    let signalled = state.ai_sessions.comfy.trigger_cancel(&rec.id);
    let live = state.ai_sessions.comfy.get_job(&rec.id);
    let targeted = live.as_ref().map_or(rec.targeted_interrupt_supported, |j| {
        j.targeted_interrupt_supported
    });
    let mode = if !signalled && !rec.stage.blocks_device_admission() {
        "already_terminal"
    } else if targeted {
        "targeted_interrupt_or_queue_delete"
    } else {
        "discard_result_wait_occupancy"
    };

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "signalled": signalled,
            "cancel_mode": mode,
            "global_interrupt_never_called": true,
            "free_never_called": true,
            "intent": format_intent_json(&rec, live.as_ref()),
        }),
    ))
}

// ---------------------------------------------------------------------------
// 7. POST /ai/comfyui/calibrate (MA-14.4 conscious calibration on a small 256×256 grid)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyCalibrateRequest {
    conversation_id: String,
    #[serde(default)]
    checkpoint: Option<String>,
}

pub(crate) async fn calibrate(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.comfyui_adapter_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Адаптер ComfyUI отключён при запуске (--no-ai-comfyui)",
        ));
    }
    let req: ComfyCalibrateRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let (enabled, host, port, cfg_ckpt, cfg_prof) = read_comfy_cfg(&state);
    if !enabled {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Включите локальный ComfyUI перед калибровкой",
        ));
    }
    let ckpt = req
        .checkpoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or(cfg_ckpt);
    let params = ComfyInpaintParams {
        profile_id: cfg_prof,
        checkpoint: ckpt.clone(),
        steps: 8,
        ..Default::default()
    };
    params
        .validate()
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;

    let endpoint = resolve_loopback_endpoint(&host, port)
        .await
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
    let client = ComfyClient::new(endpoint.clone())
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let q_pre = client
        .get_queue()
        .await
        .map_err(|e| ActionError::msg(StatusCode::BAD_GATEWAY, e))?;
    if q_pre.foreign_count(None) > 0 {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "В ComfyUI выполняется чужая очередь — калибровка отложена без захвата GPU (X04)",
        ));
    }

    let mgr = state.translator.llamacpp();
    let lease = mgr.acquire_device("Калибровка ComfyUI").await;
    lease
        .check_ready()
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;

    let probe = client
        .probe(REQUIRED_GRAPH_NODES, FORBIDDEN_NETWORK_NODES)
        .await;
    if !probe.reachable || !probe.compatible_for_sdxl_inpaint {
        drop(lease);
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "ComfyUI недоступен или не поддерживает встроенный граф sdxl_inpaint_v1",
        ));
    }

    // Small 256×256 asymmetric calibration grid with interior hole!
    let mut base = RgbImage::from_pixel(256, 256, Rgb([232, 230, 226]));
    base.put_pixel(4, 4, Rgb([12, 240, 24]));
    let mut mask_a = GrayImage::new(256, 256);
    for y in 88..168 {
        for x in 88..168 {
            if (116..140).contains(&x) && (116..140).contains(&y) {
                continue; // hole
            }
            mask_a.put_pixel(x, y, Luma([255]));
        }
    }
    let prep = prepare_comfy_inputs(&base, &mask_a, 2)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    // Free managed idle studio resources (GGUF / ONNX) if VRAM/RAM is tight before calibration
    let pre_cal = miko_translator::gpu::sample();
    if pre_cal
        .free_mib
        .is_some_and(|f| f < SDXL_UNLOAD_IDLE_THRESHOLD_MIB)
        || pre_cal.host_free().is_some_and(|f| f < MIN_FREE_RAM_MIB)
    {
        mgr.stop_locked(&lease).await;
        release_idle_onnx_engines(&state);
        tokio::time::sleep(Duration::from_millis(450)).await;
    }

    let before = miko_translator::gpu::sample();
    let t0 = Instant::now();
    let cal_hex = super::chat::id().map_err(ActionError::status)?;
    let cal_id = &cal_hex[..16];
    let cal_prompt_uuid = hex32_to_uuid_v4(&cal_hex);
    let up_in = client
        .upload_image(&format!("miko_cal_in_{cal_id}.png"), prep.crop_rgb_png)
        .await
        .map_err(|e| ActionError::msg(StatusCode::BAD_GATEWAY, e))?;
    let up_mask = client
        .upload_image(
            &format!("miko_cal_mask_{cal_id}.png"),
            prep.comfy_mask_rgba_png,
        )
        .await
        .map_err(|e| ActionError::msg(StatusCode::BAD_GATEWAY, e))?;
    let out_prefix = format!("miko_cal_out_{cal_id}");
    let graph = build_sdxl_inpaint_graph(&params, &up_in, &up_mask, &out_prefix)
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
    validate_comfy_graph(&graph, &probe.checkpoints)
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;

    let pid = match client
        .submit_prompt_once(&graph, &format!("miko_cal_{cal_id}"), &cal_prompt_uuid)
        .await
    {
        SubmitPromptOutcome::Accepted { prompt_id } => prompt_id,
        SubmitPromptOutcome::Rejected { detail } => {
            drop(lease);
            return Err(ActionError::msg(StatusCode::BAD_GATEWAY, detail));
        }
        SubmitPromptOutcome::AmbiguousLost { detail } => {
            drop(lease);
            return Err(ActionError::msg(StatusCode::GATEWAY_TIMEOUT, detail));
        }
    };

    let mut min_free_vram = before.free_mib;
    let mut min_free_ram = before.host_free();
    let mut min_free_commit = before.commit_free_mib;
    let mut hist_entry = None;
    for _ in 0..240 {
        let s = miko_translator::gpu::sample();
        if let (Some(a), Some(b)) = (min_free_vram, s.free_mib) {
            min_free_vram = Some(a.min(b));
        }
        if let (Some(a), Some(b)) = (min_free_ram, s.host_free()) {
            min_free_ram = Some(a.min(b));
        }
        if let (Some(a), Some(b)) = (min_free_commit, s.commit_free_mib) {
            min_free_commit = Some(a.min(b));
        }
        if let Ok(Some(h)) = client.get_history(&pid).await {
            hist_entry = Some(h);
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let Some(hist) = hist_entry else {
        drop(lease);
        return Err(ActionError::msg(
            StatusCode::GATEWAY_TIMEOUT,
            "Калибровка ComfyUI не завершилась в отведённое время",
        ));
    };
    let img_meta = hist["outputs"][EXPECTED_OUTPUT_NODE_ID]["images"][0].clone();
    let out_fname = img_meta["filename"].as_str().unwrap_or("");
    let out_sub = img_meta["subfolder"].as_str().unwrap_or("");
    let out_type = img_meta["type"].as_str().unwrap_or("");
    let (cal_exp_w, cal_exp_h) = prep.transform.expected_comfy_dims();
    let sanitized = client
        .download_and_sanitize_output(out_fname, out_sub, out_type, cal_exp_w, cal_exp_h)
        .await
        .map_err(|e| ActionError::msg(StatusCode::BAD_GATEWAY, e))?;
    let composed = compose_comfy_output(&base, &mask_a, &prep.transform, &sanitized.rgb, 2)
        .map_err(|e| ActionError::msg(StatusCode::BAD_GATEWAY, e))?;

    let after_cal = miko_translator::gpu::sample();
    let duration_ms = t0.elapsed().as_millis() as u64;
    drop(lease);

    let peak_delta_vram_mib = match (before.free_mib, min_free_vram) {
        (Some(b), Some(m)) => b.saturating_sub(m),
        _ => 0,
    };
    if let (Some(b), Some(a)) = (before.free_mib, after_cal.free_mib) {
        let resident = b.saturating_sub(a);
        if resident > 0 {
            state.ai_sessions.comfy.record_warm_checkpoint(
                &format!("{host}:{port}"),
                &ckpt,
                resident,
            );
        }
    }
    let peak_delta_ram_mib = match (before.host_free(), min_free_ram) {
        (Some(b), Some(m)) => b.saturating_sub(m),
        _ => 0,
    };
    let peak_delta_commit_mib = match (before.commit_free_mib, min_free_commit) {
        (Some(b), Some(m)) => b.saturating_sub(m),
        _ => 0,
    };
    let now_unix = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);

    let entry = ComfyCalibrationEntry {
        profile_id: params.profile_id,
        checkpoint: ckpt,
        device_id: before.device_id,
        sample_dims: [prep.transform.padded_w, prep.transform.padded_h],
        peak_delta_vram_mib,
        peak_delta_ram_mib,
        peak_delta_commit_mib,
        duration_ms,
        changed_outside_a: composed.changed_outside_a,
        measured_at_unix: now_unix,
    };
    let all = save_calibration(&state.base_dir, entry.clone())
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "calibration": entry,
            "all_calibrations": all,
        }),
    ))
}

// ---------------------------------------------------------------------------
// 8. POST /ai/comfyui/reconcile (MA-14.5 / X06 / X08 / X09 explicit reconciliation!)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComfyReconcileRequest {
    conversation_id: String,
    #[serde(default)]
    intent_id: Option<String>,
}

pub(crate) async fn reconcile(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: ComfyReconcileRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;

    let target = match req
        .intent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => state
            .db
            .operations
            .get_comfy_intent(id)
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
        None => state
            .db
            .operations
            .unresolved_comfy_intent()
            .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?,
    };
    let Some(rec) = target else {
        return Ok(no_store_json(
            StatusCode::OK,
            json!({
                "status": "ok",
                "resolved": true,
                "message": "Неразрешённых операций ComfyUI нет",
            }),
        ));
    };

    if state.ai_sessions.comfy.is_active(&rec.id) {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Операция ComfyUI ещё выполняется в этом процессе — дождитесь завершения или нажмите «Отменить»",
        ));
    }
    if !rec.stage.blocks_device_admission() {
        return Ok(no_store_json(
            StatusCode::OK,
            json!({
                "status": "ok",
                "resolved": true,
                "intent": format_intent_json(&rec, None),
            }),
        ));
    }

    // Parse endpoint recorded in intent (never trusting arbitrary new host!)
    let (ep_host, ep_port) = parse_recorded_endpoint(&rec.endpoint).ok_or_else(|| {
        ActionError::msg(
            StatusCode::CONFLICT,
            "Повреждённый endpoint в журнале ComfyUI",
        )
    })?;
    let endpoint = resolve_loopback_endpoint(&ep_host, ep_port)
        .await
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
    let client = ComfyClient::new(endpoint)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    // Check actual ComfyUI state: NEVER clear lock while our prompt is still running OR while
    // prompt_id was lost before receipt AND ComfyUI queue is still non-empty!
    let resolution_note: String;
    let mut resolved_stage = ComfyIntentStage::Cancelled;

    if client.is_service_stopped().await {
        resolution_note = "Служба ComfyUI остановлена — занятость GPU снята после сверки".into();
    } else if !rec.prompt_id.is_empty() {
        let q = client.get_queue().await.map_err(|e| {
            ActionError::msg(
                StatusCode::CONFLICT,
                format!("Не удалось сверить очередь ComfyUI ({e}): запрет MA-01 сохранён"),
            )
        })?;
        if q.contains_running(&rec.prompt_id) || q.contains_pending(&rec.prompt_id) {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                format!(
                    "Задание {} всё ещё находится в очереди/выполнении ComfyUI — запрет MA-01 сохранён до окончания",
                    rec.prompt_id
                ),
            ));
        }
        let hist = client.get_history(&rec.prompt_id).await.ok().flatten();
        if hist.is_some() {
            resolution_note = format!(
                "Задание {} завершено в ComfyUI (непринятый результат не применяется автоматически)",
                rec.prompt_id
            );
            resolved_stage = ComfyIntentStage::Cancelled;
        } else {
            resolution_note = format!(
                "Задание {} отсутствует в очереди ComfyUI — занятость снята после сверки",
                rec.prompt_id
            );
        }
    } else {
        // Lost response BEFORE receiving prompt_id (X06): require ComfyUI queue completely empty!
        let q = client.get_queue().await.map_err(|e| {
            ActionError::msg(
                StatusCode::CONFLICT,
                format!("Связь с ComfyUI не восстановлена и служба не остановлена ({e}): запрет MA-01 сохранён"),
            )
        })?;
        if !q.running_ids.is_empty() || !q.pending_ids.is_empty() {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Ответ /prompt был потерян до получения prompt_id, а очередь ComfyUI ещё занята — дождитесь завершения или остановите ComfyUI",
            ));
        }
        resolution_note = "Очередь ComfyUI пуста после обрыва до prompt_id — запрет MA-01 снят, повтор не отправляется".into();
    }

    // Re-measure GPU/RAM memory after verifying ComfyUI idle/stopped
    tokio::time::sleep(Duration::from_millis(200)).await;
    let mem_now = miko_translator::gpu::sample();

    state
        .db
        .operations
        .update_comfy_stage(
            &rec.id,
            resolved_stage,
            None,
            None,
            None,
            Some(&resolution_note),
        )
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let updated = state
        .db
        .operations
        .get_comfy_intent(&rec.id)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .unwrap_or(rec);

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "resolved": true,
            "message": resolution_note,
            "memory_after": gpu_sample_json(&mem_now),
            "intent": format_intent_json(&updated, None),
        }),
    ))
}

fn parse_recorded_endpoint(ep: &str) -> Option<(String, u16)> {
    if let Some(rest) = ep.strip_prefix('[') {
        let (h, p) = rest.split_once("]:")?;
        return Some((h.to_string(), p.parse().ok()?));
    }
    let (h, p) = ep.rsplit_once(':')?;
    Some((h.to_string(), p.parse().ok()?))
}
