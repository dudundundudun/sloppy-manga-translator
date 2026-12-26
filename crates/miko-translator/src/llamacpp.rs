use crate::local_models::{
    assess_hardware_fit_for_model, extract_gguf_quant, inference_profile_for_model,
    is_auxiliary_mmproj, is_auxiliary_mtp, is_auxiliary_non_model, parse_split_gguf_part,
    recommended_n_cpu_moe,
};
pub mod admission;
use miko_core::storage::operations::{Journal, Outcome, Resource};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Mutex;

/// Время простоя (в секундах), после которого фоновый `llama-server` автоматически выгружается из VRAM/ОЗУ.
pub const LLAMA_IDLE_UNLOAD_SECS: u64 = 600;

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Информация о локальном GGUF-файле (или наборе split-частей) в `models/gguf/`.
#[derive(Debug, Clone, Serialize)]
pub struct LocalGgufEntry {
    pub id: String,
    pub rel_path: String,
    pub filename: String,
    pub quant: String,
    pub family: String,
    pub size_bytes: u64,
    pub size_gb: f64,
    pub is_moe: bool,
    pub recommended_n_cpu_moe: u32,
    pub fit_tier: String,
    pub fit_badge: String,
    pub shard_count: usize,
    pub shard_rel_paths: Vec<String>,
}

/// Запрос на подключение мультимодального проектора `mmproj` при запуске `llama-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionDemand {
    /// Обычный текстовый запрос: проектор не требуется (но уже загруженный процесс переиспользуется).
    Off,
    /// Текстовый запрос или прогрев перед планируемой визуальной вычиткой:
    /// загружаем `mmproj` сразу, чтобы избежать лишнего перезапуска модели позже;
    /// если именно этот проектор уже не смог загрузиться на текущем процессе, не зацикливаем рестарты.
    Prefer,
    /// Запрос с реальным изображением (`image_url`): проектор обязателен.
    Required,
}

/// Состояние проверки мультимодальной пары GGUF + mmproj (MA-07.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VisionState {
    Available,
    NotLoaded,
    Incompatible,
}

impl VisionState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Available => "Доступно",
            Self::NotLoaded => "Не загружено",
            Self::Incompatible => "Несовместимо",
        }
    }
}

/// Детальный статус пары GGUF + mmproj для UI и шлюза `/ai/vision/*` (MA-07.1).
#[derive(Debug, Clone, Serialize)]
pub struct VisionPairInfo {
    pub state: VisionState,
    pub label: &'static str,
    pub model_supported: bool,
    pub projector_file: Option<String>,
    pub mismatched_projectors: Vec<String>,
    pub verified: bool,
    pub probe_error: Option<String>,
    pub loaded_with_projector: bool,
}

#[derive(Clone, PartialEq, Eq)]
struct VisionProbeCache {
    model_id: String,
    model_stamp: (u64, u128),
    projector_stamp: (u64, u128),
    passed: bool,
    error: Option<String>,
}

/// Текущее состояние встроенного турбо-движка `llama-server`.
#[derive(Debug, Clone, Serialize)]
pub struct LlamaCppStatus {
    pub device: DeviceStatus,
    pub projector_active: bool,
    pub projector_on_cpu: bool,
    pub mtp_active: bool,
    pub installed: bool,
    pub binary_path: Option<String>,
    pub running: bool,
    pub active_model: Option<String>,
    pub port: Option<u16>,
    pub num_ctx: Option<u32>,
    pub n_cpu_moe: Option<u32>,
    pub active_reserve_mib: Option<u32>,
}

struct RunningLlamaProcess {
    kv: &'static str,
    child: Child,
    #[cfg(windows)]
    _job: Option<win_job::WinJobHandle>,
    model_path: PathBuf,
    projector: Option<PathBuf>,
    projector_on_cpu: bool,
    failed_projector: Option<PathBuf>,
    mtp_drafter: Option<PathBuf>,
    rel_model_name: String,
    port: u16,
    num_ctx: u32,
    n_cpu_moe: u32,
    requested_reserve_mib: u32,
    effective_reserve_mib: u32,
    used_fit: bool,
    planned_moe: u32,
    automatic_moe: bool,
}

impl Drop for RunningLlamaProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(windows)]
mod win_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: i32 = 9;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;

    #[repr(C)]
    struct JobObjectBasicLimitInformation {
        per_process_user_time_limit: i64,
        per_job_user_time_limit: i64,
        limit_flags: u32,
        minimum_working_set_size: usize,
        maximum_working_set_size: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }

    #[repr(C)]
    struct IoCounters {
        read_operation_count: u64,
        write_operation_count: u64,
        other_operation_count: u64,
        read_transfer_count: u64,
        write_transfer_count: u64,
        other_transfer_count: u64,
    }

    #[repr(C)]
    pub(crate) struct JobObjectExtendedLimitInformation {
        basic_limit_information: JobObjectBasicLimitInformation,
        io_info: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            h_job: *mut c_void,
            job_object_information_class: i32,
            lp_job_object_info: *const c_void,
            cb_job_object_info_length: u32,
        ) -> i32;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    /// Хэндл Win32 Job Object с флагом `KILL_ON_JOB_CLOSE` для авто-уборки дочернего `llama-server`.
    pub(crate) struct WinJobHandle(*mut c_void);

    unsafe impl Send for WinJobHandle {}
    unsafe impl Sync for WinJobHandle {}

    impl Drop for WinJobHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    CloseHandle(self.0);
                }
            }
        }
    }

    pub(crate) fn create_kill_on_close_job() -> Option<WinJobHandle> {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JobObjectExtendedLimitInformation = zeroed();
            info.basic_limit_information.limit_flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                (&raw const info).cast::<c_void>(),
                size_of::<JobObjectExtendedLimitInformation>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(WinJobHandle(job))
        }
    }

    pub(crate) fn attach_child_kill_on_close(child: &Child) -> Option<WinJobHandle> {
        let job = create_kill_on_close_job()?;
        let ok = unsafe { AssignProcessToJobObject(job.0, child.as_raw_handle()) };
        if ok == 0 {
            tracing::warn!("Не удалось привязать llama-server к Win32 Job Object");
            return None;
        }
        Some(job)
    }
}

/// RAII-защитник активного запроса к `llama-server`: не даёт автовыгрузке убить процесс посреди долгой генерации.
pub struct LlamaRequestGuard {
    in_flight: Arc<AtomicUsize>,
    last_activity_ts: Arc<AtomicU64>,
}

impl Drop for LlamaRequestGuard {
    fn drop(&mut self) {
        self.last_activity_ts
            .store(now_unix_secs(), Ordering::SeqCst);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Default, Clone, Debug, Serialize)]
pub struct DeviceStatus {
    pub owner: Option<String>,
    pub queued: Vec<String>,
}

#[derive(Default)]
struct Activity {
    owner: Option<String>,
    waiting: Vec<(u64, String)>,
    next: u64,
}

struct Ticket<'a> {
    manager: &'a LlamaCppManager,
    id: u64,
}

impl Drop for Ticket<'_> {
    fn drop(&mut self) {
        self.manager
            .activity
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .waiting
            .retain(|(id, _)| *id != self.id);
    }
}

/// The permit covers model selection, startup, retries and reading the final response.
pub struct DeviceLease<'a> {
    manager: &'a LlamaCppManager,
    _lock: tokio::sync::MutexGuard<'a, ()>,
}

impl Drop for DeviceLease<'_> {
    fn drop(&mut self) {
        self.manager
            .activity
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .owner = None;
    }
}

impl<'a> Ticket<'a> {
    fn activate(self, lock: tokio::sync::MutexGuard<'a, ()>) -> DeviceLease<'a> {
        let mut a = self
            .manager
            .activity
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let index = a.waiting.iter().position(|(id, _)| *id == self.id).unwrap();
        a.owner = Some(a.waiting.remove(index).1);
        drop(a);
        DeviceLease {
            manager: self.manager,
            _lock: lock,
        }
    }
}

#[derive(Default, Clone, Serialize)]
pub struct LoadStats {
    pub starts: u64,
    ready: u64,
    pub adjustments: u64,
    last_pid: u32,
    last_ms: u64,
    target_mib: u32,
    free_after_mib: Option<u64>,
    cpu_moe: u32,
    fit_rejected: bool,
}

fn available_ram(s: &crate::gpu::Sample) -> Option<u64> {
    Some(s.ram_total_mib?.saturating_sub(s.ram_used_mib?))
}

// Reserve headroom for Windows as well. Estimate conservatively and remeasure
// after the single permitted adjustment; never walk through all layer counts.
// A 256 MiB tolerance avoids restarting a healthy `moe=19` launch for a ~138 MiB
// boot-margin dip (e.g. 1910 MiB free vs 2048 MiB target) while still bumping
// whenever free VRAM falls to <= 1792 MiB at a 2048 MiB target.
fn extra_layers(target: u32, free: Option<u64>, ram: Option<u64>) -> u32 {
    let (Some(free), Some(ram)) = (free, ram) else {
        return 0;
    };
    let deficit = u64::from(target).saturating_sub(free);
    if deficit < 256 {
        return 0;
    }
    deficit
        .div_ceil(640)
        .min(4)
        .min(ram.saturating_sub(2048) / 1024) as u32
}

/// Подбирает повышенный запас `-fitt` (шагом 512 МиБ) для плотных моделей с `-fit on`,
/// если после загрузки осталось меньше 1024 МиБ свободной видеопамяти.
fn next_dense_reserve_mib(
    current_reserve: u32,
    requested_reserve: u32,
    free_mib: Option<u64>,
) -> Option<u32> {
    let free = free_mib?;
    if free >= 1024 {
        return None;
    }
    let cap = requested_reserve.saturating_add(2048).min(6144);
    if current_reserve >= cap {
        return None;
    }
    // Целимся минимум в ~1280 МиБ свободной VRAM, чтобы небольшой шум Windows/DWM не бил в порог 1024 МиБ.
    let deficit = 1280u64.saturating_sub(free);
    let step = (deficit.div_ceil(512) * 512).max(512) as u32;
    let next = current_reserve.saturating_add(step).min(cap);
    (next > current_reserve).then_some(next)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryLimit {
    Vram { free_mib: u64, wait_secs: u64 },
    Ram { free_mib: u64 },
}
impl MemoryLimit {
    pub fn wait_secs(self) -> u64 {
        match self {
            Self::Vram { wait_secs, .. } => wait_secs,
            Self::Ram { .. } => 10,
        }
    }
}
impl std::fmt::Display for MemoryLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vram { free_mib, .. } => write!(
                f,
                "При проверке было свободно {free_mib} МиБ видеопамяти при минимуме 1024 МиБ"
            ),
            Self::Ram { free_mib } => {
                write!(
                    f,
                    "При проверке было свободно {free_mib} МиБ ОЗУ при минимуме 1536 МиБ"
                )
            }
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LaunchError {
    #[error("{0}")]
    Memory(MemoryLimit),
    #[error("{0}")]
    Other(String),
}
impl From<String> for LaunchError {
    fn from(s: String) -> Self {
        Self::Other(s)
    }
}

// On 16 GiB GPUs the CPU-offloaded MoE auto profile keeps `--moe-cache-mib` at 0 by default:
// empirical RTX 5070 Ti telemetry showed `moe_cache_mib=0` frees ~2.1 GiB VRAM for GPU `mmproj`
// (avoiding ~15 s/image CPU vision encoding) while maintaining 44.8–46.2 tok/s decode.
fn moe_cache_mib(reserve_mib: u32, automatic: bool, pressure_retry: bool) -> u32 {
    if automatic || pressure_retry {
        0
    } else {
        4096u32.saturating_sub(reserve_mib).min(2048)
    }
}

fn cooldown_remaining(elapsed: Duration) -> u64 {
    60u64.saturating_sub(elapsed.as_secs())
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct TunedMoeKey {
    model_path: PathBuf,
    eff_ctx: u32,
    has_projector: bool,
    projector_on_cpu: bool,
    reserve_mib: u32,
    planned_moe: u32,
}

fn tuned_moe_key(
    model_path: &Path,
    eff_ctx: u32,
    has_projector: bool,
    projector_on_cpu: bool,
    reserve_mib: u32,
    planned_moe: u32,
) -> TunedMoeKey {
    TunedMoeKey {
        model_path: model_path.to_path_buf(),
        eff_ctx,
        has_projector,
        projector_on_cpu: has_projector && projector_on_cpu,
        reserve_mib,
        planned_moe,
    }
}

#[derive(Clone, Copy)]
struct RunningServerMeta<'a> {
    model_path: &'a Path,
    projector: Option<&'a Path>,
    projector_on_cpu: bool,
    failed_projector: Option<&'a Path>,
    mtp_drafter: Option<&'a Path>,
    num_ctx: u32,
    requested_reserve_mib: u32,
    planned_moe: u32,
    automatic_moe: bool,
}

#[derive(Clone, Copy)]
struct ReuseRequest<'a> {
    model_path: &'a Path,
    eff_ctx: u32,
    want_vision: bool,
    projector: Option<&'a Path>,
    expected_mtp: Option<&'a Path>,
    is_moe: bool,
    base_moe: u32,
    n_cpu_moe_override: u32,
    auto_moe: bool,
    reserve_mib: u32,
}

/// Checks whether an already-running `llama-server` can serve the next request without
/// recomputing `should_offload_mmproj_to_cpu` against RAM already occupied by that process.
fn can_reuse_running_meta(existing: &RunningServerMeta<'_>, req: &ReuseRequest<'_>) -> bool {
    let projector_failed_already = req.projector.is_some()
        && existing.projector.is_none()
        && existing.failed_projector == req.projector;
    let projector_compatible =
        !req.want_vision || existing.projector == req.projector || projector_failed_already;
    let expected_moe_for_existing = effective_n_cpu_moe_for_launch(
        req.is_moe,
        req.base_moe,
        req.n_cpu_moe_override,
        existing.projector.is_some() && !existing.projector_on_cpu,
        moe_cache_mib(req.reserve_mib, req.auto_moe, false),
    );
    let moe_compatible = existing.planned_moe == expected_moe_for_existing
        || (!req.want_vision
            && existing.projector.is_some()
            && req.n_cpu_moe_override == 0
            && existing.planned_moe >= req.base_moe
            && existing.planned_moe <= req.base_moe.saturating_add(3))
        || (projector_failed_already && req.n_cpu_moe_override == 0);

    existing.automatic_moe == req.auto_moe
        && existing.requested_reserve_mib == req.reserve_mib
        && existing.model_path == req.model_path
        && projector_compatible
        && existing.mtp_drafter == req.expected_mtp
        && existing.num_ctx == req.eff_ctx
        && moe_compatible
}

impl RunningLlamaProcess {
    fn reuse_meta(&self) -> RunningServerMeta<'_> {
        RunningServerMeta {
            model_path: &self.model_path,
            projector: self.projector.as_deref(),
            projector_on_cpu: self.projector_on_cpu,
            failed_projector: self.failed_projector.as_deref(),
            mtp_drafter: self.mtp_drafter.as_deref(),
            num_ctx: self.num_ctx,
            requested_reserve_mib: self.requested_reserve_mib,
            planned_moe: self.planned_moe,
            automatic_moe: self.automatic_moe,
        }
    }
}

#[derive(Default)]
struct LoadHistory {
    stats: LoadStats,
    pressure_backoff: Option<(PathBuf, u32, bool, Instant, u64)>,
    tuned: BTreeMap<TunedMoeKey, u32>,
    tuned_reserve: BTreeMap<(PathBuf, u32, bool, u32), u32>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LlamaInferenceStats {
    pub requests: u64,
    pub cache_tokens: u64,
    pub prompt_tokens: u64,
    pub prompt_ms: f64,
    pub predicted_tokens: u64,
    pub predicted_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LlamaInferenceSummary {
    pub requests: u64,
    pub cache_tokens: u64,
    pub prompt_tokens: u64,
    pub cache_hit_pct: f64,
    pub prompt_tok_s: f64,
    pub predicted_tokens: u64,
    pub decode_tok_s: f64,
    pub prompt_ms: u64,
    pub predicted_ms: u64,
}

impl LlamaInferenceStats {
    pub fn delta_since(&self, baseline: &Self) -> LlamaInferenceSummary {
        let requests = self.requests.saturating_sub(baseline.requests);
        let cache_tokens = self.cache_tokens.saturating_sub(baseline.cache_tokens);
        let prompt_tokens = self.prompt_tokens.saturating_sub(baseline.prompt_tokens);
        let predicted_tokens = self
            .predicted_tokens
            .saturating_sub(baseline.predicted_tokens);
        let prompt_ms_f = (self.prompt_ms - baseline.prompt_ms).max(0.0);
        let predicted_ms_f = (self.predicted_ms - baseline.predicted_ms).max(0.0);
        let total_in = cache_tokens.saturating_add(prompt_tokens);
        let round1 = |v: f64| (v * 10.0).round() / 10.0;
        let cache_hit_pct = if total_in > 0 {
            round1((cache_tokens as f64) * 100.0 / (total_in as f64))
        } else {
            0.0
        };
        let prompt_tok_s = if prompt_ms_f > 0.0 && prompt_tokens > 0 {
            round1((prompt_tokens as f64) * 1000.0 / prompt_ms_f)
        } else {
            0.0
        };
        let decode_tok_s = if predicted_ms_f > 0.0 && predicted_tokens > 0 {
            round1((predicted_tokens as f64) * 1000.0 / predicted_ms_f)
        } else {
            0.0
        };
        LlamaInferenceSummary {
            requests,
            cache_tokens,
            prompt_tokens,
            cache_hit_pct,
            prompt_tok_s,
            predicted_tokens,
            decode_tok_s,
            prompt_ms: prompt_ms_f.round() as u64,
            predicted_ms: predicted_ms_f.round() as u64,
        }
    }
}

/// Управляет локальными GGUF-моделями и жизненным циклом фонового `llama-server`.
pub struct LlamaCppManager {
    journal: std::sync::OnceLock<Arc<Journal>>,
    rejected: std::sync::Mutex<Option<admission::Footprint>>,
    base_dir: Option<PathBuf>,
    running: Arc<Mutex<Option<RunningLlamaProcess>>>,
    http: reqwest::Client,
    last_activity_ts: Arc<AtomicU64>,
    in_flight_requests: Arc<AtomicUsize>,
    reserve_mib: AtomicU32,
    watchdog_spawned: AtomicBool,
    device: Mutex<()>,
    activity: std::sync::Mutex<Activity>,
    loads: std::sync::Mutex<LoadHistory>,
    inference: std::sync::Mutex<LlamaInferenceStats>,
    vision_probe: std::sync::Mutex<Option<VisionProbeCache>>,
    release_onnx: std::sync::OnceLock<Box<dyn Fn() -> bool + Send + Sync>>,
}

impl LlamaCppManager {
    /// Always called under the device lease. Use a weak reference to the owner.
    pub fn set_onnx_release(&self, release: impl Fn() -> bool + Send + Sync + 'static) {
        let _ = self.release_onnx.set(Box::new(release));
    }

    pub fn release_onnx_locked(&self, lease: &DeviceLease<'_>) -> bool {
        assert!(std::ptr::eq(self, lease.manager));
        self.release_onnx.get().is_some_and(|release| release())
    }

    pub fn load_stats(&self) -> LoadStats {
        self.loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .clone()
    }

    /// Returns `(free_after_mib, cpu_moe, projector_on_cpu)` for concise memory summary logs.
    pub fn runtime_memory_summary(&self) -> (Option<u64>, u32, bool) {
        let stats = self.load_stats();
        let projector_on_cpu = self
            .running
            .try_lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|p| p.projector_on_cpu))
            .unwrap_or(false);
        (stats.free_after_mib, stats.cpu_moe, projector_on_cpu)
    }

    pub fn inference_stats(&self) -> LlamaInferenceStats {
        self.inference
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Фиксирует счётчики `timings` (и fallback `usage`) из ответа `llama-server /v1/chat/completions`
    /// для оценки скорости генерации и доли попаданий Prefix-кэша за главу.
    pub fn record_inference_response(&self, val: &serde_json::Value) {
        let timings = val.get("timings");
        let usage = val.get("usage");
        let cache_n = timings
            .and_then(|t| t.get("cache_n"))
            .and_then(|v| v.as_u64())
            .or_else(|| {
                usage
                    .and_then(|u| u.get("prompt_tokens_details"))
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
            })
            .unwrap_or(0);
        let prompt_n = timings
            .and_then(|t| t.get("prompt_n"))
            .and_then(|v| v.as_u64())
            .or_else(|| {
                usage
                    .and_then(|u| u.get("prompt_tokens"))
                    .and_then(|v| v.as_u64())
                    .map(|total| total.saturating_sub(cache_n))
            })
            .unwrap_or(0);
        let prompt_ms = timings
            .and_then(|t| t.get("prompt_ms"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        let predicted_n = timings
            .and_then(|t| t.get("predicted_n"))
            .and_then(|v| v.as_u64())
            .or_else(|| {
                usage
                    .and_then(|u| u.get("completion_tokens"))
                    .and_then(|v| v.as_u64())
            })
            .unwrap_or(0);
        let predicted_ms = timings
            .and_then(|t| t.get("predicted_ms"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);

        let mut stats = self.inference.lock().unwrap_or_else(|e| e.into_inner());
        stats.requests += 1;
        stats.cache_tokens = stats.cache_tokens.saturating_add(cache_n);
        stats.prompt_tokens = stats.prompt_tokens.saturating_add(prompt_n);
        stats.prompt_ms += prompt_ms;
        stats.predicted_tokens = stats.predicted_tokens.saturating_add(predicted_n);
        stats.predicted_ms += predicted_ms;
    }

    pub fn new(base_dir: Option<PathBuf>) -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(3))
            .build()
            .expect("loopback manager client");
        Self {
            journal: Default::default(),
            rejected: Default::default(),
            base_dir,
            running: Arc::new(Mutex::new(None)),
            http,
            last_activity_ts: Arc::new(AtomicU64::new(now_unix_secs())),
            in_flight_requests: Arc::new(AtomicUsize::new(0)),
            reserve_mib: AtomicU32::new(2048),
            watchdog_spawned: AtomicBool::new(false),
            device: Mutex::new(()),
            activity: Default::default(),
            loads: Default::default(),
            inference: Default::default(),
            vision_probe: Default::default(),
            release_onnx: Default::default(),
        }
    }

    fn file_stamp_pair(path: &Path) -> Option<(u64, u128)> {
        let meta = fs::metadata(path).ok()?;
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Some((meta.len(), mtime))
    }

    /// Проверяет совместимость пары GGUF + mmproj и кэшированный результат пробы на различимых изображениях (MA-07.1).
    pub fn inspect_vision_pair(&self, model_id: &str) -> VisionPairInfo {
        let loaded_with_projector = self
            .runtime_profile()
            .is_some_and(|(m, _, _, proj)| proj && model_id.ends_with(&m));
        let Ok((resolved, _, _)) = self.resolve_gguf_path(model_id) else {
            return VisionPairInfo {
                state: VisionState::Incompatible,
                label: VisionState::Incompatible.label(),
                model_supported: false,
                projector_file: None,
                mismatched_projectors: Vec::new(),
                verified: false,
                probe_error: Some("Выбранная локальная GGUF-модель не найдена".into()),
                loaded_with_projector: false,
            };
        };
        let leaf_lower = resolved
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let subfamily = classify_vision_subfamily(&leaf_lower);

        let mut mismatched = Vec::new();
        for (_, dir) in self.candidate_gguf_dirs(&resolved) {
            if let Ok(rd) = fs::read_dir(&dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if !p.is_file() {
                        continue;
                    }
                    let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    let low = name.to_ascii_lowercase();
                    if is_auxiliary_mmproj(&low)
                        && (subfamily.is_none() || classify_vision_subfamily(&low) != subfamily)
                        && !mismatched.iter().any(|x: &String| x == name)
                    {
                        mismatched.push(name.to_string());
                    }
                }
            }
        }
        mismatched.sort();

        if subfamily.is_none() {
            return VisionPairInfo {
                state: VisionState::Incompatible,
                label: VisionState::Incompatible.label(),
                model_supported: false,
                projector_file: None,
                mismatched_projectors: mismatched,
                verified: false,
                probe_error: Some(
                    "Выбранная GGUF-модель не относится к поддерживаемым Vision-семействам".into(),
                ),
                loaded_with_projector: false,
            };
        }

        let Some(proj_path) = self.projector_for(&resolved, true) else {
            let reason = if !mismatched.is_empty() {
                "Найден неподходящий проектор mmproj от другого семейства моделей".to_string()
            } else {
                "Для выбранной модели отсутствует совместимый проектор mmproj".to_string()
            };
            return VisionPairInfo {
                state: VisionState::Incompatible,
                label: VisionState::Incompatible.label(),
                model_supported: true,
                projector_file: None,
                mismatched_projectors: mismatched,
                verified: false,
                probe_error: Some(reason),
                loaded_with_projector: false,
            };
        };

        let projector_file = proj_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(str::to_string);
        let model_stamp = Self::file_stamp_pair(&resolved).unwrap_or((0, 0));
        let proj_stamp = Self::file_stamp_pair(&proj_path).unwrap_or((0, 0));

        let cached = self
            .vision_probe
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(c) = cached {
            if c.model_id == model_id
                && c.model_stamp == model_stamp
                && c.projector_stamp == proj_stamp
            {
                let st = if c.passed {
                    VisionState::Available
                } else {
                    VisionState::Incompatible
                };
                return VisionPairInfo {
                    state: st,
                    label: st.label(),
                    model_supported: true,
                    projector_file,
                    mismatched_projectors: mismatched,
                    verified: c.passed,
                    probe_error: c.error,
                    loaded_with_projector,
                };
            }
        }

        VisionPairInfo {
            state: VisionState::NotLoaded,
            label: VisionState::NotLoaded.label(),
            model_supported: true,
            projector_file,
            mismatched_projectors: mismatched,
            verified: false,
            probe_error: None,
            loaded_with_projector,
        }
    }

    /// Сохраняет результат проверки Vision (привязан к точным меткам файлов GGUF и mmproj).
    pub fn record_vision_probe(&self, model_id: &str, passed: bool, error: Option<String>) {
        let Ok((resolved, _, _)) = self.resolve_gguf_path(model_id) else {
            return;
        };
        let Some(proj_path) = self.projector_for(&resolved, true) else {
            return;
        };
        let model_stamp = Self::file_stamp_pair(&resolved).unwrap_or((0, 0));
        let projector_stamp = Self::file_stamp_pair(&proj_path).unwrap_or((0, 0));
        *self.vision_probe.lock().unwrap_or_else(|e| e.into_inner()) = Some(VisionProbeCache {
            model_id: model_id.to_string(),
            model_stamp,
            projector_stamp,
            passed,
            error,
        });
    }

    /// Сбрасывает кэш проверки Vision (например, при смене профиля или в тестах).
    pub fn clear_vision_probe(&self) {
        *self.vision_probe.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    pub fn set_reserve_mib(&self, mib: u32) {
        self.reserve_mib
            .store(mib.clamp(1024, 8192), Ordering::Relaxed);
    }

    pub fn reserve_mib(&self) -> u32 {
        self.reserve_mib.load(Ordering::Relaxed)
    }

    /// Called by a blocking ONNX worker only after acquiring the shared lease.
    pub fn unload_for_onnx(&self, lease: &DeviceLease<'_>) -> bool {
        assert!(std::ptr::eq(self, lease.manager));
        self.running.blocking_lock().take().is_some()
    }

    /// Best effort only. Never queue a cleanup behind someone else's request.
    pub fn try_unload_idle(&self) -> bool {
        let Ok(_lease) = self.device.try_lock() else {
            return false;
        };
        if self.in_flight_requests.load(Ordering::SeqCst) > 0 {
            return false;
        }
        self.running
            .try_lock()
            .is_ok_and(|mut running| running.take().is_some())
    }

    pub fn loaded_model(&self) -> Option<(String, Option<u32>)> {
        let guard = self.running.try_lock().ok()?;
        let p = guard.as_ref()?;
        Some((
            p.rel_model_name.clone(),
            p.used_fit.then_some(p.effective_reserve_mib),
        ))
    }

    fn enqueue(&self, label: String, bounded: bool) -> Result<Ticket<'_>, String> {
        let mut a = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        if bounded && a.waiting.len() >= 32 {
            return Err("Очередь устройства заполнена. Повторите позже.".into());
        }
        a.next += 1;
        let id = a.next;
        a.waiting.push((id, label));
        Ok(Ticket { manager: self, id })
    }

    fn ticket(&self, label: String) -> Ticket<'_> {
        self.enqueue(label, false).expect("unbounded cleanup")
    }

    pub async fn admit(&self, label: impl Into<String>) -> Result<DeviceLease<'_>, String> {
        let ticket = self.enqueue(label.into(), true)?;
        let lock = tokio::time::timeout(Duration::from_secs(900), self.device.lock())
            .await
            .map_err(|_| "Истекло время ожидания устройства".to_owned())?;
        let lease = ticket.activate(lock);
        lease.check_ready()?;
        Ok(lease)
    }

    pub fn admit_blocking(&self, label: &str) -> Result<DeviceLease<'_>, String> {
        let lease = self
            .enqueue(label.into(), true)?
            .activate(self.device.blocking_lock());
        lease.check_ready()?;
        Ok(lease)
    }

    pub async fn acquire_device(&self, label: impl Into<String>) -> DeviceLease<'_> {
        let ticket = self.ticket(label.into());
        ticket.activate(self.device.lock().await)
    }

    /// For the synchronous ONNX workers running inside spawn_blocking.
    pub fn acquire_device_blocking(&self, label: &str) -> DeviceLease<'_> {
        self.ticket(label.to_owned())
            .activate(self.device.blocking_lock())
    }

    pub fn device_status(&self) -> DeviceStatus {
        let a = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        DeviceStatus {
            owner: a.owner.clone(),
            queued: a.waiting.iter().map(|(_, s)| s.clone()).collect(),
        }
    }

    /// Фиксирует активность `llama-server`, откладывая таймер автовыгрузки.
    pub fn touch_activity(&self) {
        self.last_activity_ts
            .store(now_unix_secs(), Ordering::SeqCst);
    }

    /// Возвращает RAII-гарду на время активного HTTP-запроса к `llama-server`.
    pub fn begin_request_guard(&self) -> LlamaRequestGuard {
        self.in_flight_requests.fetch_add(1, Ordering::SeqCst);
        self.touch_activity();
        LlamaRequestGuard {
            in_flight: Arc::clone(&self.in_flight_requests),
            last_activity_ts: Arc::clone(&self.last_activity_ts),
        }
    }

    fn ensure_idle_watchdog(&self) {
        if self.watchdog_spawned.swap(true, Ordering::SeqCst) {
            return;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            self.watchdog_spawned.store(false, Ordering::SeqCst);
            return;
        }
        let running = Arc::clone(&self.running);
        let in_flight = Arc::clone(&self.in_flight_requests);
        let last_activity = Arc::clone(&self.last_activity_ts);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(60));
            interval.tick().await; // пропускаем мгновенный первый тик
            loop {
                interval.tick().await;
                if in_flight.load(Ordering::SeqCst) > 0 {
                    continue;
                }
                let idle_secs =
                    now_unix_secs().saturating_sub(last_activity.load(Ordering::SeqCst));
                if idle_secs < LLAMA_IDLE_UNLOAD_SECS {
                    continue;
                }
                let mut guard = running.lock().await;
                if in_flight.load(Ordering::SeqCst) > 0 {
                    continue;
                }
                let idle_recheck =
                    now_unix_secs().saturating_sub(last_activity.load(Ordering::SeqCst));
                if idle_recheck >= LLAMA_IDLE_UNLOAD_SECS {
                    if let Some(proc_info) = guard.take() {
                        tracing::info!(
                            "Автовыгрузка llama-server ({}) после {} мин простоя — VRAM и ОЗУ освобождены",
                            proc_info.rel_model_name,
                            idle_recheck / 60
                        );
                        drop(proc_info);
                    }
                }
            }
        });
    }

    pub fn base_dir(&self) -> Option<&Path> {
        self.base_dir.as_deref()
    }

    pub fn gguf_dir(&self) -> Option<PathBuf> {
        self.base_dir
            .as_ref()
            .map(|b| b.join("models").join("gguf"))
    }

    pub fn tools_dir(&self) -> Option<PathBuf> {
        self.base_dir
            .as_ref()
            .map(|b| b.join("tools").join("llama_cpp"))
    }

    /// Ищет `llama-server.exe` в `tools/llama_cpp/` или в системном `PATH`.
    pub fn find_binary(&self) -> Option<PathBuf> {
        let exe_name = if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        };
        if let Some(tdir) = self.tools_dir() {
            let local_bin = tdir.join(exe_name);
            if local_bin.is_file() {
                return Some(local_bin);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            if let Ok(out) = Command::new("where")
                .arg("llama-server")
                .creation_flags(CREATE_NO_WINDOW)
                .output()
            {
                if out.status.success() {
                    if let Some(first) = String::from_utf8_lossy(&out.stdout).lines().next() {
                        let p = PathBuf::from(first.trim());
                        if p.is_file() {
                            return Some(p);
                        }
                    }
                }
            }
        }
        #[cfg(not(windows))]
        {
            if let Ok(out) = Command::new("which").arg("llama-server").output() {
                if out.status.success() {
                    if let Some(first) = String::from_utf8_lossy(&out.stdout).lines().next() {
                        let p = PathBuf::from(first.trim());
                        if p.is_file() {
                            return Some(p);
                        }
                    }
                }
            }
        }
        None
    }

    pub fn is_installed(&self) -> bool {
        self.find_binary().is_some()
    }

    /// Сканирует `models/gguf/` (включая вложенные папки для split-GGUF) и группирует многотомные модели.
    pub fn list_local_gguf_models(&self) -> Vec<LocalGgufEntry> {
        let Some(gguf_root) = self.gguf_dir() else {
            return Vec::new();
        };
        if !gguf_root.is_dir() {
            return Vec::new();
        }

        let mut raw_files: Vec<(String, u64)> = Vec::new();
        collect_gguf_files_depth2(&gguf_root, &gguf_root, 0, &mut raw_files);

        struct GroupAccum {
            primary_rel: String,
            primary_leaf: String,
            total_bytes: u64,
            shards: Vec<(u32, String)>,
        }

        let mut groups: BTreeMap<String, GroupAccum> = BTreeMap::new();
        for (rel, sz) in raw_files {
            let leaf = Path::new(&rel)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&rel)
                .to_string();
            if is_auxiliary_mmproj(&leaf)
                || is_auxiliary_mtp(&leaf)
                || is_auxiliary_non_model(&leaf)
            {
                continue;
            }
            if let Some((stem, part, _total)) = parse_split_gguf_part(&leaf) {
                let parent_rel = Path::new(&rel)
                    .parent()
                    .and_then(|p| p.to_str())
                    .unwrap_or("")
                    .replace('\\', "/");
                let group_key = if parent_rel.is_empty() {
                    format!("split:{stem}")
                } else {
                    format!("split:{parent_rel}/{stem}")
                };
                let entry = groups.entry(group_key).or_insert_with(|| GroupAccum {
                    primary_rel: rel.clone(),
                    primary_leaf: leaf.clone(),
                    total_bytes: 0,
                    shards: Vec::new(),
                });
                entry.total_bytes = entry.total_bytes.saturating_add(sz);
                if part == 1 {
                    entry.primary_rel = rel.clone();
                    entry.primary_leaf = leaf.clone();
                }
                entry.shards.push((part, rel));
            } else {
                groups.insert(
                    format!("single:{rel}"),
                    GroupAccum {
                        primary_rel: rel.clone(),
                        primary_leaf: leaf,
                        total_bytes: sz,
                        shards: vec![(1, rel)],
                    },
                );
            }
        }

        let mut out: Vec<LocalGgufEntry> = groups
            .into_values()
            .filter(|g| g.total_bytes > 50 * 1024 * 1024)
            .map(|mut g| {
                g.shards.sort_by_key(|(p, _)| *p);
                let shard_rel_paths: Vec<String> = g.shards.into_iter().map(|(_, r)| r).collect();
                let quant = extract_gguf_quant(&g.primary_leaf);
                let prof = inference_profile_for_model(&g.primary_rel, None);
                let fit =
                    assess_hardware_fit_for_model(&g.primary_rel, g.total_bytes, &quant, true);
                let n_moe = recommended_n_cpu_moe(&g.primary_rel, g.total_bytes, 0);
                let size_gb =
                    ((g.total_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
                LocalGgufEntry {
                    id: format!("llamacpp::{}", g.primary_rel),
                    rel_path: g.primary_rel,
                    filename: g.primary_leaf,
                    quant,
                    family: prof.family.as_str().to_string(),
                    size_bytes: g.total_bytes,
                    size_gb,
                    is_moe: prof.is_moe,
                    recommended_n_cpu_moe: n_moe,
                    fit_tier: fit.tier.to_string(),
                    fit_badge: fit.badge.to_string(),
                    shard_count: shard_rel_paths.len(),
                    shard_rel_paths,
                }
            })
            .collect();
        out.sort_by_key(|a| a.filename.to_lowercase());
        out
    }

    /// Проверяет и разрешает относительный путь к GGUF внутри `models/gguf/` (включая подсчёт split-шардов).
    pub fn resolve_gguf_path(
        &self,
        model_ref: &str,
    ) -> Result<(PathBuf, u64, Vec<PathBuf>), String> {
        let gguf_root = self
            .gguf_dir()
            .ok_or_else(|| "Папка models/gguf не настроена".to_string())?;
        let clean = model_ref
            .trim()
            .strip_prefix("llamacpp::")
            .unwrap_or(model_ref.trim())
            .replace('\\', "/");
        if clean.is_empty()
            || clean.contains("..")
            || clean.starts_with('/')
            || clean.contains(':')
            || clean.contains('\0')
            || !clean.to_ascii_lowercase().ends_with(".gguf")
        {
            return Err(format!(
                "Недопустимый путь к локальной GGUF-модели: '{model_ref}'"
            ));
        }

        let candidate = gguf_root.join(&clean);
        if !candidate.is_file() {
            return Err(format!("GGUF-файл не найден: {}", candidate.display()));
        }
        let canon_root = fs::canonicalize(&gguf_root).unwrap_or(gguf_root.clone());
        let canon_file =
            fs::canonicalize(&candidate).map_err(|e| format!("Ошибка пути к GGUF: {e}"))?;
        if !canon_file.starts_with(&canon_root) {
            return Err("Доступ к GGUF вне папки models/gguf запрещён".to_string());
        }

        let mut shards = vec![canon_file.clone()];
        let mut total_bytes = fs::metadata(&canon_file).map(|m| m.len()).unwrap_or(0);
        if let Some(leaf) = canon_file.file_name().and_then(|s| s.to_str()) {
            if let Some((stem, _, _)) = parse_split_gguf_part(leaf) {
                if let Some(parent) = canon_file.parent() {
                    if let Ok(rd) = fs::read_dir(parent) {
                        for ent in rd.flatten() {
                            let p = ent.path();
                            if p == canon_file || !p.is_file() {
                                continue;
                            }
                            if let Some(other_leaf) = p.file_name().and_then(|s| s.to_str()) {
                                if let Some((other_stem, _, _)) = parse_split_gguf_part(other_leaf)
                                {
                                    if other_stem.eq_ignore_ascii_case(&stem) {
                                        total_bytes = total_bytes.saturating_add(
                                            ent.metadata().map(|m| m.len()).unwrap_or(0),
                                        );
                                        shards.push(p);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok((canon_file, total_bytes, shards))
    }

    pub async fn status(&self) -> LlamaCppStatus {
        let bin = self.find_binary();
        let mut guard = self.running.lock().await;
        if let Some(ref mut proc_info) = *guard {
            if let Ok(Some(_)) = proc_info.child.try_wait() {
                *guard = None;
            }
        }
        if let Some(ref proc_info) = *guard {
            LlamaCppStatus {
                installed: bin.is_some(),
                binary_path: bin.map(|p| {
                    let s = p.to_string_lossy();
                    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
                }),
                device: self.device_status(),
                projector_active: proc_info.projector.is_some(),
                projector_on_cpu: proc_info.projector_on_cpu,
                mtp_active: proc_info.mtp_drafter.is_some(),
                running: true,
                active_model: Some(proc_info.rel_model_name.clone()),
                port: Some(proc_info.port),
                num_ctx: Some(proc_info.num_ctx),
                active_reserve_mib: proc_info
                    .used_fit
                    .then_some(proc_info.effective_reserve_mib),
                n_cpu_moe: Some(proc_info.n_cpu_moe),
            }
        } else {
            LlamaCppStatus {
                installed: bin.is_some(),
                binary_path: bin.map(|p| {
                    let s = p.to_string_lossy();
                    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
                }),
                device: self.device_status(),
                projector_active: false,
                projector_on_cpu: false,
                mtp_active: false,
                running: false,
                active_model: None,
                port: None,
                num_ctx: None,
                active_reserve_mib: None,
                n_cpu_moe: None,
            }
        }
    }

    /// Останавливает запущенный `llama-server` и освобождает VRAM/RAM.
    pub async fn stop(&self) -> bool {
        let lease = self.acquire_device("Выгрузка llama.cpp").await;
        self.stop_locked(&lease).await
    }

    pub async fn stop_locked(&self, lease: &DeviceLease<'_>) -> bool {
        assert!(std::ptr::eq(self, lease.manager));
        let mut guard = self.running.lock().await;
        if let Some(proc_info) = guard.take() {
            drop(proc_info);
            return true;
        }
        false
    }

    pub async fn vision_loaded(&self) -> bool {
        self.running
            .lock()
            .await
            .as_ref()
            .is_some_and(|p| p.projector.is_some())
    }

    fn candidate_gguf_dirs(&self, model: &Path) -> Vec<(bool, PathBuf)> {
        let mut dirs = Vec::new();
        let Some(gguf_root) = self.gguf_dir() else {
            return dirs;
        };
        let canon_root = fs::canonicalize(&gguf_root).unwrap_or(gguf_root);
        if let Some(parent) = model.parent() {
            if let Ok(canon_parent) = fs::canonicalize(parent) {
                if canon_parent.starts_with(&canon_root) && canon_parent != canon_root {
                    dirs.push((true, canon_parent));
                }
            }
        }
        if canon_root.is_dir() {
            dirs.push((false, canon_root));
        }
        dirs
    }

    // Never guess from an unrelated mmproj in a shared models directory.
    fn projector_for(&self, model: &Path, vision: bool) -> Option<PathBuf> {
        if !vision {
            return None;
        }
        let leaf_lower = model.file_name()?.to_str()?.to_ascii_lowercase();
        let subfamily = classify_vision_subfamily(&leaf_lower)?;
        let model_variant = detect_model_variant_tag(&leaf_lower);
        let gguf_root = self.gguf_dir().and_then(|d| fs::canonicalize(d).ok())?;

        let mut matches: Vec<((bool, u8, u8, String), PathBuf)> = Vec::new();
        for (same_dir, dir) in self.candidate_gguf_dirs(model) {
            let Ok(rd) = fs::read_dir(&dir) else {
                continue;
            };
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_file() {
                    continue;
                }
                let Some(cand_leaf) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let cand_low = cand_leaf.to_ascii_lowercase();
                if !is_auxiliary_mmproj(&cand_low) {
                    continue;
                }
                if classify_vision_subfamily(&cand_low) != Some(subfamily) {
                    continue;
                }
                let Ok(rel) = p.strip_prefix(&gguf_root) else {
                    continue;
                };
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                let Ok((resolved, _, _)) = self.resolve_gguf_path(&rel_str) else {
                    continue;
                };
                let cand_variant = detect_model_variant_tag(&cand_low);
                let variant_score = match (model_variant, cand_variant) {
                    (Some(mv), Some(cv)) if mv == cv => 2,
                    (_, None) => 1,
                    _ => 0,
                };
                let quant_score = if cand_low.contains("q8_0") {
                    3
                } else if cand_low.contains("bf16") {
                    2
                } else if cand_low.contains("f16") {
                    1
                } else {
                    0
                };
                matches.push(((same_dir, variant_score, quant_score, cand_low), resolved));
            }
        }
        matches.sort_by(|a, b| {
            b.0 .0
                .cmp(&a.0 .0)
                .then_with(|| b.0 .1.cmp(&a.0 .1))
                .then_with(|| b.0 .2.cmp(&a.0 .2))
                .then_with(|| a.0 .3.cmp(&b.0 .3))
        });
        matches.into_iter().next().map(|(_, path)| path)
    }

    /// Подбирает совместимый по подсемейству файл ускорителя `MTP` (`-md ... --spec-type draft-mtp`).
    /// По замерам на RTX 5070 Ti 16 ГБ при CPU-оффлоаде MoE (`eff_moe > 0`) `draft-mtp` замедляет
    /// генерацию на 24–29% из-за верификации 4 токенов на CPU-экспертах, поэтому автоматически
    /// включается только когда MoE-слои не вынесены в ОЗУ (`eff_moe == 0`).
    fn mtp_drafter_for(&self, model: &Path, is_moe: bool, eff_moe: u32) -> Option<PathBuf> {
        if is_moe && eff_moe > 0 {
            return None;
        }
        let leaf_lower = model.file_name()?.to_str()?.to_ascii_lowercase();
        let subfamily = classify_vision_subfamily(&leaf_lower)?;
        if !matches!(
            subfamily,
            VisionSubfamily::Gemma4_26BA4B | VisionSubfamily::Qwen4_35BA3B
        ) {
            return None;
        }
        let gguf_root = self.gguf_dir().and_then(|d| fs::canonicalize(d).ok())?;
        let mut matches: Vec<((bool, String), PathBuf)> = Vec::new();
        for (same_dir, dir) in self.candidate_gguf_dirs(model) {
            let Ok(rd) = fs::read_dir(&dir) else {
                continue;
            };
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_file() {
                    continue;
                }
                let Some(cand_leaf) = p.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                let cand_low = cand_leaf.to_ascii_lowercase();
                if !is_auxiliary_mtp(&cand_low) {
                    continue;
                }
                if classify_vision_subfamily(&cand_low) != Some(subfamily) {
                    continue;
                }
                let Ok(rel) = p.strip_prefix(&gguf_root) else {
                    continue;
                };
                let rel_str = rel.to_string_lossy().replace('\\', "/");
                if let Ok((resolved, _, _)) = self.resolve_gguf_path(&rel_str) {
                    matches.push(((same_dir, cand_low), resolved));
                }
            }
        }
        matches.sort_by(|a, b| b.0 .0.cmp(&a.0 .0).then_with(|| a.0 .1.cmp(&b.0 .1)));
        matches.into_iter().next().map(|(_, path)| path)
    }

    /// Starts or reuses a local server with the requested model and runtime options.
    pub async fn ensure_running(
        &self,
        model_ref: &str,
        num_ctx_override: u32,
        n_cpu_moe_override: u32,
    ) -> Result<String, String> {
        self.ensure_running_with_vision(model_ref, num_ctx_override, n_cpu_moe_override, false)
            .await
    }

    /// Starts or reuses a local server, optionally requesting vision (`mmproj`) upfront
    /// so subsequent VLM proofreading does not trigger a full model reload.
    pub async fn ensure_running_with_vision(
        &self,
        model_ref: &str,
        num_ctx_override: u32,
        n_cpu_moe_override: u32,
        prefer_vision: bool,
    ) -> Result<String, String> {
        let lease = self.admit(format!("Загрузка · {model_ref}")).await?;
        let vision = if prefer_vision {
            VisionDemand::Prefer
        } else {
            VisionDemand::Off
        };
        self.ensure_running_locked(
            &lease,
            model_ref,
            num_ctx_override,
            n_cpu_moe_override,
            vision,
        )
        .await
        .map_err(|e| e.to_string())
    }

    pub async fn ensure_running_locked(
        &self,
        lease: &DeviceLease<'_>,
        model_ref: &str,
        num_ctx_override: u32,
        n_cpu_moe_override: u32,
        vision: VisionDemand,
    ) -> Result<String, LaunchError> {
        assert!(std::ptr::eq(self, lease.manager));
        lease.check_ready()?;
        let bin_path = self.find_binary().ok_or_else(|| {
            "Турбо-движок llama-server.exe не установлен. Нажмите «Установить llama.cpp» в настройках.".to_string()
        })?;
        let (model_path, total_bytes, _) = self.resolve_gguf_path(model_ref)?;
        self.launch_model(
            lease,
            bin_path,
            model_ref,
            model_path,
            total_bytes,
            num_ctx_override,
            n_cpu_moe_override,
            vision,
        )
        .await
    }

    /// The caller holds the compute lease through prompt sizing and stream drain.
    /// A text request may share a resident Vision model without using its projector.
    pub(crate) async fn chat_runtime(
        &self,
        lease: &DeviceLease<'_>,
        model: &str,
        ctx: u32,
        moe: u32,
        reserve: u32,
    ) -> Result<(String, u32), LaunchError> {
        if reserve != self.reserve_mib() {
            return Err("Изменён резерв памяти".to_string().into());
        }
        let url = self
            .ensure_running_locked(lease, model, ctx, moe, VisionDemand::Off)
            .await?;
        let mut guard = self.running.lock().await;
        let proc = guard
            .as_mut()
            .ok_or_else(|| "Движок остановлен".to_string())?;
        if proc.rel_model_name != model
            || proc.num_ctx != ctx
            || proc.requested_reserve_mib != reserve
            || !matches!(proc.child.try_wait(), Ok(None))
            || url != format!("http://127.0.0.1:{}", proc.port)
        {
            return Err("Профиль запущенной модели изменился".to_string().into());
        }
        Ok((url, proc.child.id()))
    }

    /// Probe the complete candidate set under the same lease as the final switch.
    pub async fn probe_candidate(
        &self,
        lease: &DeviceLease<'_>,
        name: &str,
        paths: &[PathBuf],
        context: u32,
    ) -> Result<(), String> {
        assert!(std::ptr::eq(self, lease.manager));
        lease.check_ready()?;
        let bin = self
            .find_binary()
            .ok_or("Для пробного запуска установите llama.cpp или выберите «Только скачать»")?;
        let primary = paths.first().ok_or("Нет кандидата GGUF")?.clone();
        let total = paths
            .iter()
            .try_fold(0u64, |n, p| p.metadata().map(|m| n.saturating_add(m.len())))
            .map_err(|e| e.to_string())?;
        let _request = self.begin_request_guard();
        self.release_onnx_locked(lease);
        self.launch_model(
            lease,
            bin,
            name,
            primary,
            total,
            context,
            0,
            VisionDemand::Off,
        )
        .await
        .map_err(|e| e.to_string())?;
        self.stop_locked(lease).await;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn launch_model(
        &self,
        lease: &DeviceLease<'_>,
        bin_path: PathBuf,
        model_ref: &str,
        model_path: PathBuf,
        total_bytes: u64,
        num_ctx_override: u32,
        n_cpu_moe_override: u32,
        vision: VisionDemand,
    ) -> Result<String, LaunchError> {
        let footprint = admission::Footprint::gguf(
            model_ref,
            num_ctx_override,
            n_cpu_moe_override,
            vision != VisionDemand::Off,
            self.reserve_mib(),
        );
        self.check_profile(&footprint)?;
        let work = lease.start(Resource::Load, std::process::id())?;
        let result = self
            .launch_inner(
                lease,
                &work,
                bin_path,
                model_ref,
                model_path,
                total_bytes,
                num_ctx_override,
                n_cpu_moe_override,
                vision,
            )
            .await;
        if matches!(&result, Err(LaunchError::Other(msg)) if msg == admission::SMALLER) {
            self.reject_profile(footprint);
            self.recheck_after_oom().await;
        }
        work.finish(match &result {
            Ok(_) => Outcome::Done,
            Err(LaunchError::Memory(_)) => Outcome::Oom,
            Err(LaunchError::Other(msg)) if msg == admission::SMALLER => Outcome::Oom,
            Err(_) => Outcome::Failed,
        })?;
        result
    }

    #[allow(clippy::too_many_arguments)]
    async fn launch_inner(
        &self,
        lease: &DeviceLease<'_>,
        work: &admission::Work<'_>,
        bin_path: PathBuf,
        model_ref: &str,
        model_path: PathBuf,
        total_bytes: u64,
        num_ctx_override: u32,
        n_cpu_moe_override: u32,
        vision: VisionDemand,
    ) -> Result<String, LaunchError> {
        let target = crate::gpu::sample();
        let heavy = self.tracked() && total_bytes > 8 * 1024 * 1024 * 1024;
        if heavy
            && (target.device_id.is_none()
                || target.free_mib.is_none()
                || target.host_free().is_none()
                || target.commit_free_mib.is_none())
        {
            // Refuse before evicting a working model when the device cannot be identified.
            return Err(admission::NO_SENSOR.to_string().into());
        }
        let prof = inference_profile_for_model(
            model_ref,
            if num_ctx_override >= 1024 {
                Some(num_ctx_override)
            } else {
                None
            },
        );
        let want_vision = vision != VisionDemand::Off;
        let mut projector = self.projector_for(&model_path, want_vision);
        let eff_ctx = prof.default_num_ctx;
        let base_moe = recommended_n_cpu_moe(model_ref, total_bytes, n_cpu_moe_override);
        let mut mtp_drafter = self.mtp_drafter_for(&model_path, prof.is_moe, base_moe);
        self.touch_activity();

        let mut guard = self.running.lock().await;
        let reserve_mib = self.reserve_mib();
        let auto_moe = prof.is_moe && base_moe > 0 && n_cpu_moe_override == 0;
        let max_offload = match prof.family {
            crate::local_models::ModelFamily::Gemma4 => 30,
            crate::local_models::ModelFamily::Qwen4 => 40,
            _ => base_moe.saturating_add(5).min(128),
        };
        if let Some(ref mut existing) = *guard {
            let still_alive = matches!(existing.child.try_wait(), Ok(None));
            let reuse_req = ReuseRequest {
                model_path: &model_path,
                eff_ctx,
                want_vision,
                projector: projector.as_deref(),
                expected_mtp: mtp_drafter.as_deref(),
                is_moe: prof.is_moe,
                base_moe,
                n_cpu_moe_override,
                auto_moe,
                reserve_mib,
            };
            if still_alive && can_reuse_running_meta(&existing.reuse_meta(), &reuse_req) {
                let base_url = format!("http://127.0.0.1:{}", existing.port);
                if self.ping_health(&base_url).await {
                    // When a compatible server is already resident and >= 4 GiB VRAM is free,
                    // keep ONNX engines loaded to avoid unnecessary reloads. Evict ONNX only
                    // under memory pressure (or when GPU telemetry is unavailable).
                    if should_release_onnx_for_reused_server(crate::gpu::free_mib())
                        && self.release_onnx_locked(lease)
                    {
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                    // Don't tear down a healthy 25 GB model on transient sub-second VRAM dips.
                    if crate::gpu::pressure(crate::gpu::free_mib())
                        == crate::gpu::Pressure::Critical
                    {
                        let mut persisted_free = None;
                        for _ in 0..3 {
                            tokio::time::sleep(Duration::from_millis(500)).await;
                            match crate::gpu::free_mib() {
                                Some(free_mib @ 0..=1023) => persisted_free = Some(free_mib),
                                _ => {
                                    persisted_free = None;
                                    break;
                                }
                            }
                        }
                        if let Some(free_mib) = persisted_free {
                            return Err(LaunchError::Memory(MemoryLimit::Vram {
                                free_mib,
                                wait_secs: 5,
                            }));
                        }
                    }
                    if heavy
                        && !crate::gpu::sample().permits_transition(target.device_id.as_deref())
                    {
                        return Err(admission::NO_SENSOR.to_string().into());
                    }
                    self.touch_activity();
                    self.ensure_idle_watchdog();
                    return Ok(base_url);
                }
            }
            // Смена модели или умерший процесс: сначала полностью освобождаем память
            *guard = None;
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        // Перед запуском/перезапуском llama-server освобождаем ONNX-движки,
        // чтобы новая модель получила максимум чистой VRAM.
        if self.release_onnx_locked(lease) {
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        let pressure_retry = {
            let loads = self.loads.lock().unwrap_or_else(|e| e.into_inner());
            match &loads.pressure_backoff {
                Some((model, target, backoff_vision, when, free_mib))
                    if model == &model_path
                        && *target == reserve_mib
                        && *backoff_vision == projector.is_some() =>
                {
                    let wait_secs = cooldown_remaining(when.elapsed());
                    if wait_secs > 0 {
                        return Err(LaunchError::Memory(MemoryLimit::Vram {
                            free_mib: *free_mib,
                            wait_secs,
                        }));
                    }
                    true
                }
                _ => false,
            }
        };
        // A model switch may release most of VRAM. Recheck after teardown.
        for attempt in 0..=12 {
            let Some(free_mib @ 0..=1023) = crate::gpu::free_mib() else {
                break;
            };
            if attempt == 12 {
                return Err(LaunchError::Memory(MemoryLimit::Vram {
                    free_mib,
                    wait_secs: 10,
                }));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        // Sample RAM/VRAM after teardown so an evicted model does not depress available RAM
        // on the replacement launch.
        let boot_mem = crate::gpu::sample();
        let cache_mib = moe_cache_mib(reserve_mib, auto_moe, pressure_retry);
        let prefer_cpu_mmproj = should_offload_mmproj_to_cpu(
            prof.is_moe,
            total_bytes,
            projector.is_some(),
            boot_mem.total_mib,
            available_ram(&boot_mem),
        );
        let planned_moe = effective_n_cpu_moe_for_launch(
            prof.is_moe,
            base_moe,
            n_cpu_moe_override,
            projector.is_some() && !prefer_cpu_mmproj,
            cache_mib,
        );
        let mut eff_moe = planned_moe;
        let key = tuned_moe_key(
            &model_path,
            eff_ctx,
            projector.is_some(),
            prefer_cpu_mmproj,
            reserve_mib,
            planned_moe,
        );
        let reserve_key = (
            model_path.clone(),
            eff_ctx,
            projector.is_some(),
            reserve_mib,
        );
        let mut effective_reserve_mib = reserve_mib;
        if auto_moe {
            if let Some(tuned) = self
                .loads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .tuned
                .get(&key)
            {
                eff_moe = *tuned;
            }
        } else if let Some(tuned_res) = self
            .loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .tuned_reserve
            .get(&reserve_key)
        {
            effective_reserve_mib = (*tuned_res).max(reserve_mib);
        }

        let rel_name = model_ref
            .trim()
            .strip_prefix("llamacpp::")
            .unwrap_or(model_ref.trim())
            .replace('\\', "/");

        let log_path = self.base_dir.as_ref().map(|b| {
            let logs = b.join("logs");
            let _ = fs::create_dir_all(&logs);
            logs.join("llama_server.log")
        });
        let stderr_log_path = self.base_dir.as_ref().map(|b| {
            let logs = b.join("logs");
            let _ = fs::create_dir_all(&logs);
            logs.join("llama_server_stderr.log")
        });

        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(4, 8))
            .unwrap_or(6);

        if auto_moe && pressure_retry && reserve_mib < 4096 {
            tracing::warn!(
                reserve_mib,
                "Повторный запуск автоматического MoE-профиля после нехватки видеопамяти (--moe-cache-mib 0)"
            );
        }
        let (default_cache_ram_mib, default_ctx_checkpoints) = recommended_cache_budget(
            total_bytes,
            boot_mem.ram_total_mib,
            available_ram(&boot_mem),
        );
        let use_load_mode_none =
            should_use_load_mode_none(prof.is_moe, eff_moe, available_ram(&boot_mem))
                || (self.tracked()
                    && std::env::var_os("LLAMA_ARG_LOAD_MODE").is_none()
                    && dense_vision_without_mmap(
                        &rel_name,
                        projector.is_some(),
                        eff_ctx,
                        &boot_mem,
                    ));
        let mut caps = LlamaSpawnCapabilities {
            reserve_mib: effective_reserve_mib,
            use_fit_flags: true,
            use_reasoning_flag: true,
            moe_cache_mib: (prof.is_moe && eff_moe > 0).then_some(cache_mib),
            use_kv_quant: true,
            cache_ram_mib: Some(default_cache_ram_mib),
            ctx_checkpoints: Some(default_ctx_checkpoints),
            use_batch_flags: true,
            has_projector: projector.is_some(),
            image_max_tokens: projector.is_some().then_some(560),
            no_mmproj_offload: prefer_cpu_mmproj,
            use_load_mode_none,
            use_log_file: log_path.is_some(),
        };
        let mut tried_extra_moe_offload = false;
        let mut tried_cpu_mmproj = prefer_cpu_mmproj;
        let mut failed_projector: Option<PathBuf> = None;
        let mut adjusted = false;
        let mut dense_adjustments = 0u32;
        for attempt in 0..8 {
            caps.reserve_mib = effective_reserve_mib;
            caps.has_projector = projector.is_some();
            if projector.is_none() {
                caps.image_max_tokens = None;
                caps.no_mmproj_offload = false;
            }
            let memory = crate::gpu::sample();
            if heavy && !memory.permits_transition(target.device_id.as_deref()) {
                return Err(admission::NO_SENSOR.to_string().into());
            }
            if let Some(free_mib @ 0..=1535) = available_ram(&memory) {
                return Err(LaunchError::Memory(MemoryLimit::Ram { free_mib }));
            }
            let port = pick_free_local_port()?;
            let mut cmd = Command::new(&bin_path);
            if let Some(bin_dir) = bin_path.parent() {
                cmd.current_dir(bin_dir);
            }
            let args = build_llama_server_args(
                &model_path,
                total_bytes,
                eff_ctx,
                threads,
                port,
                prof.is_moe,
                eff_moe,
                if caps.use_log_file {
                    log_path.as_deref()
                } else {
                    None
                },
                caps,
            );
            cmd.args(&args);
            if let Some(ref path) = projector {
                cmd.arg("--mmproj").arg(path);
            }
            if let Some(ref mtp) = mtp_drafter {
                cmd.arg("-md").arg(mtp).arg("--spec-type").arg("draft-mtp");
            }
            cmd.stdin(Stdio::null());
            if caps.use_log_file {
                // Основной лог пишется самим llama-server через --log-file (с немедленной записью),
                // а stderr сохраняем отдельно на случай ранних ошибок аргументов CLI.
                cmd.stdout(Stdio::null());
                if let Some(ref ep) = stderr_log_path {
                    if let Ok(ef) = File::create(ep) {
                        cmd.stderr(Stdio::from(ef));
                    } else {
                        cmd.stderr(Stdio::null());
                    }
                } else {
                    cmd.stderr(Stdio::null());
                }
            } else if let Some(ref lp) = log_path {
                if let Ok(lf) = File::create(lp) {
                    let lf2 = lf.try_clone().ok();
                    cmd.stdout(Stdio::from(lf));
                    if let Some(lf_err) = lf2 {
                        cmd.stderr(Stdio::from(lf_err));
                    } else {
                        cmd.stderr(Stdio::null());
                    }
                } else {
                    cmd.stdout(Stdio::null()).stderr(Stdio::null());
                }
            } else {
                cmd.stdout(Stdio::null()).stderr(Stdio::null());
            }
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                cmd.creation_flags(CREATE_NO_WINDOW);
            }

            let child = cmd
                .spawn()
                .map_err(|e| format!("Не удалось запустить llama-server: {e}"))?;
            #[cfg(windows)]
            let child_job = win_job::attach_child_kill_on_close(&child);
            // A cancelled startup must reap its process even when no Windows Job is available.
            let mut started_process = RunningLlamaProcess {
                kv: if caps.use_kv_quant { "q8_0" } else { "default" },
                child,
                #[cfg(windows)]
                _job: child_job,
                model_path: model_path.clone(),
                projector: projector.clone(),
                projector_on_cpu: projector.is_some() && caps.no_mmproj_offload,
                failed_projector: failed_projector.clone(),
                mtp_drafter: mtp_drafter.clone(),
                rel_model_name: rel_name.clone(),
                port,
                num_ctx: eff_ctx,
                n_cpu_moe: eff_moe,
                requested_reserve_mib: reserve_mib,
                effective_reserve_mib,
                used_fit: caps.use_fit_flags && !(prof.is_moe && eff_moe > 0),
                planned_moe,
                automatic_moe: auto_moe,
            };

            work.pid(started_process.child.id())?;
            {
                let mut history = self.loads.lock().unwrap_or_else(|e| e.into_inner());
                let stats = &mut history.stats;
                stats.starts += 1;
                stats.last_pid = started_process.child.id();
                stats.target_mib = effective_reserve_mib;
                stats.cpu_moe = eff_moe;
                stats.free_after_mib = None;
                stats.last_ms = 0;
                stats.fit_rejected = false;
            }
            let base_url = format!("http://127.0.0.1:{port}");
            let started = Instant::now();
            let mut ready = false;
            let mut retry_with_adjusted_caps = false;

            while started.elapsed() < Duration::from_secs(120) {
                if let Ok(Some(exit_st)) = started_process.child.try_wait() {
                    let main_log = log_path
                        .as_deref()
                        .and_then(|p| fs::read_to_string(p).ok())
                        .unwrap_or_default();
                    let err_log = stderr_log_path
                        .as_deref()
                        .and_then(|p| fs::read_to_string(p).ok())
                        .unwrap_or_default();
                    let log_tail = if err_log.trim().is_empty() {
                        main_log
                    } else if main_log.trim().is_empty() {
                        err_log
                    } else {
                        format!("{main_log}\n{err_log}")
                    };
                    let low_log = log_tail.to_ascii_lowercase();
                    let is_arg_err = low_log.contains("unknown argument")
                        || low_log.contains("invalid argument")
                        || low_log.contains("unrecognized")
                        || low_log.contains("error while handling argument");
                    if attempt < 7 && is_arg_err {
                        if caps.ctx_checkpoints.is_some()
                            && (low_log.contains("ctx-checkpoints")
                                || low_log.contains("swa-checkpoints")
                                || low_log.contains("ctxcp"))
                        {
                            caps.ctx_checkpoints = None;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.image_max_tokens.is_some() && low_log.contains("image-max-tokens") {
                            caps.image_max_tokens = None;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.no_mmproj_offload && low_log.contains("mmproj-offload") {
                            caps.no_mmproj_offload = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_batch_flags
                            && (low_log.contains("ubatch") || low_log.contains("batch-size"))
                        {
                            caps.use_batch_flags = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_kv_quant
                            && (low_log.contains("ctk")
                                || low_log.contains("ctv")
                                || low_log.contains("cache-type"))
                        {
                            caps.use_kv_quant = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.cache_ram_mib.is_some()
                            && (low_log.contains("cache-ram") || low_log.contains("-cram"))
                        {
                            caps.cache_ram_mib = None;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_load_mode_none
                            && (low_log.contains("load-mode") || low_log.contains("-lm"))
                        {
                            caps.use_load_mode_none = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_log_file && low_log.contains("log-file") {
                            caps.use_log_file = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.moe_cache_mib.is_some() && low_log.contains("moe-cache-mib") {
                            caps.moe_cache_mib = None;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_reasoning_flag && low_log.contains("reasoning") {
                            caps.use_reasoning_flag = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_fit_flags
                            && (low_log.contains("fit")
                                || low_log.contains("fitt")
                                || low_log.contains("n-gpu-layers"))
                        {
                            caps.use_fit_flags = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                    }
                    if admission::is_oom(&low_log) {
                        return Err(admission::SMALLER.to_string().into());
                    }
                    if attempt < 7 && mtp_drafter.take().is_some() {
                        tracing::warn!(
                            "Не удалось запустить llama-server с ускорителем MTP (draft-mtp), повторный запуск без -md"
                        );
                        retry_with_adjusted_caps = true;
                        break;
                    }
                    if attempt < 7
                        && projector.is_some()
                        && prof.is_moe
                        && n_cpu_moe_override == 0
                        && eff_moe > 0
                        && !tried_extra_moe_offload
                    {
                        tried_extra_moe_offload = true;
                        eff_moe = eff_moe.saturating_add(2).min(max_offload);
                        tracing::warn!(
                            eff_moe,
                            "Не удалось загрузить mmproj при текущем MoE-оффлоаде, повторный запуск с увеличенным --n-cpu-moe"
                        );
                        retry_with_adjusted_caps = true;
                        break;
                    }
                    if attempt < 7
                        && projector.is_some()
                        && !caps.no_mmproj_offload
                        && !tried_cpu_mmproj
                        && available_ram(&memory).is_none_or(|r| r >= 4096)
                    {
                        tried_cpu_mmproj = true;
                        caps.no_mmproj_offload = true;
                        eff_moe = base_moe;
                        tracing::warn!(
                            "Не удалось загрузить mmproj в VRAM, повторный запуск с --no-mmproj-offload (проектор в ОЗУ)"
                        );
                        retry_with_adjusted_caps = true;
                        break;
                    }
                    if attempt < 7 && projector.is_some() {
                        failed_projector = projector.take();
                        caps.no_mmproj_offload = false;
                        caps.image_max_tokens = None;
                        eff_moe = base_moe;
                        tracing::warn!(
                            "Не удалось загрузить mmproj, повторный запуск в текстовом режиме"
                        );
                        retry_with_adjusted_caps = true;
                        break;
                    }
                    return Err(format!("llama-server завершился при запуске ({exit_st})").into());
                }
                if self.ping_health(&base_url).await {
                    ready = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(400)).await;
            }

            if retry_with_adjusted_caps {
                continue;
            }
            if !ready {
                return Err("Таймаут ожидания готовности llama-server (120 сек)"
                    .to_string()
                    .into());
            }

            let mut measured = crate::gpu::sample();
            if heavy {
                // Windows may still be reclaiming mapped pages just after /health.
                // Never start inference, adjust the model or retry a POST while waiting.
                for sample in 0..=12 {
                    let Some(free_mib) = measured.host_free() else {
                        return Err(admission::NO_SENSOR.to_string().into());
                    };
                    if measured.device_id != target.device_id
                        || measured.free_mib.is_none()
                        || measured.commit_free_mib.is_none_or(|m| m < 1536)
                    {
                        return Err(admission::NO_SENSOR.to_string().into());
                    }
                    if free_mib >= 1536 {
                        break;
                    }
                    if sample == 12 {
                        return Err(LaunchError::Memory(MemoryLimit::Ram { free_mib }));
                    }
                    tokio::time::sleep(Duration::from_millis(250)).await;
                    measured = crate::gpu::sample();
                }
            }
            let rejected = started_process.used_fit
                && [&log_path, &stderr_log_path]
                    .into_iter()
                    .flatten()
                    .any(|p| {
                        fs::read_to_string(p).is_ok_and(|s| s.contains("failed to fit params"))
                    });
            started_process.used_fit &= !rejected;
            let increase =
                if auto_moe && !adjusted && attempt < 7 && projector.is_some() == key.has_projector
                {
                    extra_layers(reserve_mib, measured.free_mib, available_ram(&measured))
                        .min(max_offload.saturating_sub(eff_moe))
                } else {
                    0
                };
            let next_dense_reserve = if !auto_moe
                && started_process.used_fit
                && dense_adjustments < 2
                && attempt < 7
                && projector.is_some() == key.has_projector
            {
                next_dense_reserve_mib(effective_reserve_mib, reserve_mib, measured.free_mib)
            } else {
                None
            };
            let offload_mmproj_to_cpu = matches!(measured.free_mib, Some(0..=1023))
                && increase == 0
                && next_dense_reserve.is_none()
                && projector.is_some()
                && !caps.no_mmproj_offload
                && !tried_cpu_mmproj
                && attempt < 7
                && available_ram(&measured).is_none_or(|r| r >= 4096);
            {
                let mut history = self.loads.lock().unwrap_or_else(|e| e.into_inner());
                let stats = &mut history.stats;
                stats.ready += 1;
                stats.last_ms = started.elapsed().as_millis() as u64;
                stats.free_after_mib = measured.free_mib;
                stats.fit_rejected = rejected;
                if increase > 0 || next_dense_reserve.is_some() || offload_mmproj_to_cpu {
                    stats.adjustments += 1;
                } else if auto_moe
                    && projector.is_some() == key.has_projector
                    && measured.free_mib.is_some_and(|m| m >= 1024)
                {
                    let save_on_cpu = projector.is_some() && caps.no_mmproj_offload;
                    let save_planned_moe = effective_n_cpu_moe_for_launch(
                        prof.is_moe,
                        base_moe,
                        n_cpu_moe_override,
                        projector.is_some() && !save_on_cpu,
                        cache_mib,
                    );
                    let save_key = tuned_moe_key(
                        &model_path,
                        eff_ctx,
                        projector.is_some(),
                        save_on_cpu,
                        reserve_mib,
                        save_planned_moe,
                    );
                    history.tuned.insert(save_key, eff_moe);
                } else if !auto_moe
                    && started_process.used_fit
                    && projector.is_some() == key.has_projector
                    && !caps.no_mmproj_offload
                    && effective_reserve_mib > reserve_mib
                    && measured.free_mib.is_some_and(|m| m >= 1024)
                {
                    history
                        .tuned_reserve
                        .insert(reserve_key.clone(), effective_reserve_mib);
                }
            }
            if increase > 0 {
                adjusted = true;
                eff_moe += increase;
                tracing::warn!(eff_moe, reserve_mib, free_mib=?measured.free_mib, "Коррекция переноса MoE в ОЗУ");
                drop(started_process);
                tokio::time::sleep(Duration::from_millis(500)).await;
                continue;
            }
            if let Some(bumped_reserve) = next_dense_reserve {
                dense_adjustments += 1;
                effective_reserve_mib = bumped_reserve;
                tracing::warn!(
                    effective_reserve_mib,
                    requested_reserve_mib = reserve_mib,
                    free_mib = ?measured.free_mib,
                    "Коррекция запаса VRAM (-fitt) для плотной модели"
                );
                drop(started_process);
                tokio::time::sleep(Duration::from_millis(500)).await;
                continue;
            }
            if offload_mmproj_to_cpu {
                tried_cpu_mmproj = true;
                caps.no_mmproj_offload = true;
                eff_moe = base_moe;
                tracing::warn!(
                    free_mib = ?measured.free_mib,
                    "Мало свободной VRAM с GPU-проектором mmproj — переношу проектор в ОЗУ (--no-mmproj-offload)"
                );
                drop(started_process);
                tokio::time::sleep(Duration::from_millis(500)).await;
                continue;
            }
            if let Some(free_mib @ 0..=1023) = measured.free_mib {
                self.loads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pressure_backoff = Some((
                    model_path.clone(),
                    reserve_mib,
                    projector.is_some(),
                    Instant::now(),
                    free_mib,
                ));
                return Err(LaunchError::Memory(MemoryLimit::Vram {
                    free_mib,
                    wait_secs: 60,
                }));
            }
            // Fit may shrink n_ctx. Do not announce the requested value as the
            // effective value, or reuse a different model already occupying a port.
            let mut response = self
                .http
                .get(format!("{base_url}/props"))
                .send()
                .await
                .and_then(reqwest::Response::error_for_status)
                .map_err(|_| "Недоступны параметры llama.cpp".to_string())?;
            let mut bytes = Vec::new();
            while let Some(part) = response
                .chunk()
                .await
                .map_err(|_| "Обрыв чтения параметров llama.cpp".to_string())?
            {
                if bytes.len().saturating_add(part.len()) > 2 * 1024 * 1024 {
                    return Err("Превышен размер параметров llama.cpp".to_string().into());
                }
                bytes.extend_from_slice(&part);
            }
            let props = serde_json::from_slice::<serde_json::Value>(&bytes)
                .map_err(|_| "Некорректные параметры llama.cpp".to_string())?;
            let expected =
                fs::canonicalize(&model_path).map_err(|_| "Недоступен файл GGUF".to_string())?;
            if !matches!(started_process.child.try_wait(), Ok(None))
                || props["model_path"]
                    .as_str()
                    .and_then(|path| fs::canonicalize(path).ok())
                    .as_ref()
                    != Some(&expected)
            {
                return Err("Загружена другая модель".to_string().into());
            }
            started_process.num_ctx = props["default_generation_settings"]["n_ctx"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| "Не подтверждён контекст llama.cpp".to_string())?;
            *guard = Some(started_process);
            self.touch_activity();
            self.ensure_idle_watchdog();
            return Ok(base_url);
        }

        Err("Не удалось запустить llama-server".to_string().into())
    }

    async fn ping_health(&self, base_url: &str) -> bool {
        let url = format!("{base_url}/health");
        matches!(self.http.get(&url).send().await, Ok(resp) if resp.status().is_success())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisionSubfamily {
    Gemma4_31B,
    Gemma4_26BA4B,
    Qwen4_35BA3B,
}

fn classify_vision_subfamily(leaf_lower: &str) -> Option<VisionSubfamily> {
    let norm = leaf_lower.replace('_', "-");
    if (norm.contains("gemma-4-31b") || norm.contains("gemma4-31b")) && !norm.contains("26b") {
        return Some(VisionSubfamily::Gemma4_31B);
    }
    if norm.contains("26b-a4b")
        && (norm.contains("gemma-4") || norm.contains("gemma4") || norm.contains("g4-"))
    {
        return Some(VisionSubfamily::Gemma4_26BA4B);
    }
    if norm.contains("35b-a3b") && (norm.contains("qwen4") || norm.contains("qwen-4")) {
        return Some(VisionSubfamily::Qwen4_35BA3B);
    }
    None
}

fn detect_model_variant_tag(leaf_lower: &str) -> Option<&'static str> {
    let norm = leaf_lower.replace('_', "-");
    if norm.contains("heretic-stable") {
        Some("heretic-stable")
    } else if norm.contains("hauhaucs") {
        Some("hauhaucs")
    } else if norm.contains("ara-v2") {
        Some("ara-v2")
    } else if norm.contains("heretic-ara") {
        Some("ara-v1")
    } else if norm.contains("ja-clean") {
        Some("ja-clean")
    } else if norm.contains("heretic-v3") {
        Some("heretic-v3")
    } else {
        None
    }
}

/// Возвращает `true`, если перед запросом к уже запущенному и здоровому `llama-server`
/// нужно выгрузить простаивающие ONNX-движки. При комфортном запасе VRAM (`>= 4 GiB`,
/// `Pressure::Normal`) ONNX остаётся резидентным рядом с лёгкой моделью.
pub(crate) fn should_release_onnx_for_reused_server(free_mib: Option<u64>) -> bool {
    crate::gpu::pressure(free_mib) != crate::gpu::Pressure::Normal
}

/// Добавляет +1 слой CPU-оффлоада для MoE-модели при подключении GPU-`mmproj`,
/// только когда также включён ненулевой GPU-кэш экспертов (`moe_cache_mib > 0`).
/// При `moe_cache_mib == 0` освободившихся ~2.1 ГБ VRAM достаточно под `mmproj` без лишнего CPU-слоя.
pub(crate) fn effective_n_cpu_moe_for_launch(
    is_moe: bool,
    base_moe: u32,
    override_n: u32,
    has_projector: bool,
    moe_cache_mib: u32,
) -> u32 {
    if has_projector && is_moe && base_moe > 0 && override_n == 0 && moe_cache_mib > 0 {
        base_moe.saturating_add(1).min(128)
    } else {
        base_moe
    }
}

/// По умолчанию держим `mmproj` на GPU: на RTX 5070 Ti при `--moe-cache-mib 0` проектор помещается
/// в VRAM (~1.9–2.3 ГБ запаса), тогда как `--no-mmproj-offload` замедляет обработку каждой страницы
/// на CPU до ~15–16 с (~99 tok/s ввод вместо ~1000 tok/s). Откат на CPU-`mmproj` остаётся
/// в цикле автоподбора запуска только если фактической VRAM не хватило (< 1024 МиБ).
pub(crate) fn should_offload_mmproj_to_cpu(
    _is_moe: bool,
    _total_bytes: u64,
    _has_projector: bool,
    _vram_total_mib: Option<u64>,
    _ram_free_mib: Option<u64>,
) -> bool {
    false
}

/// Подбирает объём `--cache-ram` и число `--ctx-checkpoints` по размеру модели, общему и свободному ОЗУ,
/// чтобы чекпоинты конца страницы не стирали кэш общей системной инструкции (`pos_max ~ 1941`).
/// При здоровом свободном ОЗУ (`>= 18 ГиБ` до загрузки) поднимает `--cache-ram` до `1536 МиБ`,
/// снижая вытеснение prompt-кэша на вычитке без давления на 32 ГБ хост.
pub(crate) fn recommended_cache_budget(
    total_bytes: u64,
    ram_total_mib: Option<u64>,
    ram_free_mib: Option<u64>,
) -> (u32, u32) {
    let tight_ram = ram_total_mib.is_none_or(|t| t <= 36_864) && total_bytes > 21_500_000_000;
    if tight_ram {
        let cache_ram = if ram_free_mib.is_some_and(|f| f >= 18_432) {
            1536
        } else {
            1024
        };
        (cache_ram, 3)
    } else {
        (2048, 4)
    }
}

// The measured 31B Q6 Vision profile maps nearly the entire model into
// physical RAM on Windows, including weights also resident in VRAM. Choose
// the loading method before startup. Never retry an OOM with other settings.
fn dense_vision_without_mmap(
    model: &str,
    projector: bool,
    ctx: u32,
    memory: &crate::gpu::Sample,
) -> bool {
    let name = model.to_ascii_lowercase();
    projector
        && ctx <= 8192
        && classify_vision_subfamily(&name) == Some(VisionSubfamily::Gemma4_31B)
        && name.ends_with("q6_k.gguf")
        && memory.device_id.is_some()
        && memory
            .total_mib
            .is_some_and(|m| (15_360..=16_384).contains(&m))
        && memory.free_mib.is_some_and(|m| m >= 14_000)
        && memory.ram_total_mib.is_some_and(|m| m <= 32_768)
        && memory.host_free().is_some_and(|m| m >= 20_480)
        && memory.commit_free_mib.is_some_and(|m| m >= 20_480)
}

/// Включает `--load-mode none` для MoE-моделей с CPU-оффлоадом при большом запасе свободного ОЗУ
/// (`>= 20 ГиБ` до загрузки), чтобы убрать предупреждение `mmap`+CPU overrides и холодный page-in на 1-м запросе,
/// не рискуя свопом при запущенном браузере / нехватке ОЗУ.
pub(crate) fn should_use_load_mode_none(
    is_moe: bool,
    eff_moe: u32,
    ram_free_mib: Option<u64>,
) -> bool {
    is_moe && eff_moe > 0 && ram_free_mib.is_some_and(|f| f >= 20_480)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LlamaSpawnCapabilities {
    pub reserve_mib: u32,
    pub use_fit_flags: bool,
    pub use_reasoning_flag: bool,
    pub moe_cache_mib: Option<u32>,
    pub use_kv_quant: bool,
    pub cache_ram_mib: Option<u32>,
    pub ctx_checkpoints: Option<u32>,
    pub use_batch_flags: bool,
    pub has_projector: bool,
    pub image_max_tokens: Option<u32>,
    pub no_mmproj_offload: bool,
    pub use_load_mode_none: bool,
    pub use_log_file: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_llama_server_args(
    model_path: &Path,
    total_bytes: u64,
    eff_ctx: u32,
    threads: usize,
    port: u16,
    is_moe: bool,
    eff_moe: u32,
    log_file: Option<&Path>,
    caps: LlamaSpawnCapabilities,
) -> Vec<std::ffi::OsString> {
    use std::ffi::OsString;
    let mut args: Vec<OsString> = Vec::with_capacity(38);
    args.push(OsString::from("-m"));
    args.push(model_path.as_os_str().to_os_string());

    if caps.use_fit_flags && is_moe && eff_moe > 0 {
        // --n-cpu-moe installs tensor overrides, incompatible with llama.cpp auto-fit.
        args.extend(
            ["-ngl", "99", "-fit", "off"]
                .into_iter()
                .map(OsString::from),
        );
    } else if caps.use_fit_flags {
        // Оставляем -ngl auto + -fit on с заданным запасом VRAM под Windows и ONNX-движки студии.
        // При KV-квантовании q8_0 контекст до 8192 занимает примерно столько же VRAM, сколько 4096 в f16.
        let fit_ctx = eff_ctx.clamp(2048, 8192);
        args.extend(
            [
                "-ngl",
                "auto",
                "-fit",
                "on",
                "-fitt",
                &caps.reserve_mib.to_string(),
                "--fit-ctx",
                &fit_ctx.to_string(),
            ]
            .into_iter()
            .map(OsString::from),
        );
    } else {
        // Запасной режим для старых версий llama-server без --fit:
        // плотные модели >13.5 ГБ НЕ пихаем целиком в 16 ГБ VRAM.
        let safe_ngl = if is_moe || total_bytes <= 13_500_000_000 {
            99
        } else {
            ((11_500_000_000_f64 / (total_bytes.max(1) as f64)) * 48.0)
                .round()
                .clamp(12.0, 44.0) as u32
        };
        args.push(OsString::from("-ngl"));
        args.push(OsString::from(safe_ngl.to_string()));
    }

    args.extend(
        [
            "-fa",
            "on",
            "-np",
            "1",
            "--jinja",
            "-c",
            &eff_ctx.to_string(),
            "--threads",
            &threads.to_string(),
            "--threads-batch",
            &threads.to_string(),
        ]
        .into_iter()
        .map(OsString::from),
    );

    if caps.use_kv_quant {
        // 8-битный KV-кэш уменьшает расход VRAM на контекст ~в 2 раза практически без потери качества,
        // позволяя держать ctx=8192 для больших однозапросных пачек манги.
        args.extend(
            ["-ctk", "q8_0", "-ctv", "q8_0"]
                .into_iter()
                .map(OsString::from),
        );
    }

    if let Some(cache_ram_mib) = caps.cache_ram_mib {
        // Ограничиваем RAM-кэш чекпоинтов (1–2 ГБ вместо дефолтных 8 ГБ), чтобы не душить ОЗУ на 32 ГБ ПК.
        args.extend(
            ["--cache-ram", &cache_ram_mib.to_string()]
                .into_iter()
                .map(OsString::from),
        );
    }

    if let Some(ctx_checkpoints) = caps.ctx_checkpoints {
        // Храним 3–4 чекпоинта вместо дефолтных 32 и вместо 1:
        // это экономит гигабайты памяти, но НЕ даёт чекпоинту конца страницы стирать кэш системного промпта.
        args.extend(
            ["--ctx-checkpoints", &ctx_checkpoints.to_string()]
                .into_iter()
                .map(OsString::from),
        );
    }

    if caps.use_batch_flags {
        // -ub 512 в текстовом режиме не раздувает SWA-буфер Gemma 4;
        // при активном проекторе mmproj держим -ub 1024, чтобы 560 vision-токенов не обрезались микробатчем.
        let ubatch = if caps.has_projector { "1024" } else { "512" };
        args.extend(
            ["-b", "2048", "-ub", ubatch]
                .into_iter()
                .map(OsString::from),
        );
    }

    if caps.has_projector {
        if let Some(max_tok) = caps.image_max_tokens {
            args.push(OsString::from("--image-max-tokens"));
            args.push(OsString::from(max_tok.to_string()));
        }
        if caps.no_mmproj_offload {
            args.push(OsString::from("--no-mmproj-offload"));
        }
    }

    if caps.use_reasoning_flag {
        args.push(OsString::from("--reasoning"));
        args.push(OsString::from("off"));
    } else {
        args.push(OsString::from("--chat-template-kwargs"));
        args.push(OsString::from(r#"{"enable_thinking":false}"#));
    }

    if caps.use_log_file {
        if let Some(lp) = log_file {
            args.push(OsString::from("--log-file"));
            args.push(lp.as_os_str().to_os_string());
        }
    }

    args.extend(
        ["--host", "127.0.0.1", "--port", &port.to_string()]
            .into_iter()
            .map(OsString::from),
    );

    if caps.use_load_mode_none {
        args.extend(["--load-mode", "none"].into_iter().map(OsString::from));
    }
    if is_moe && eff_moe > 0 {
        args.push(OsString::from("--n-cpu-moe"));
        args.push(OsString::from(eff_moe.to_string()));
        if let Some(cache_mib) = caps.moe_cache_mib {
            args.push(OsString::from("--moe-cache-mib"));
            args.push(OsString::from(cache_mib.to_string()));
        }
    }

    args
}

fn pick_free_local_port() -> Result<u16, String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Не удалось выбрать локальный порт для llama-server: {e}"))?;
    let port = listener
        .local_addr()
        .map_err(|e| format!("Ошибка получения порта: {e}"))?
        .port();
    Ok(port)
}

fn collect_gguf_files_depth2(root: &Path, dir: &Path, depth: usize, out: &mut Vec<(String, u64)>) {
    if depth > 2 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if !ent.file_type().is_ok_and(|ty| ty.is_dir() || ty.is_file()) {
            continue;
        }
        if p.is_dir() {
            collect_gguf_files_depth2(root, &p, depth + 1, out);
        } else if p.is_file() {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.ends_with(".gguf") {
                if let Ok(rel) = p.strip_prefix(root) {
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    out.push((rel_str, sz));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_vision_loading_is_limited_to_the_measured_profile() {
        let mut mem = crate::gpu::Sample {
            device_id: Some("synthetic".into()),
            total_mib: Some(15996),
            free_mib: Some(14100),
            ram_total_mib: Some(31863),
            ram_used_mib: Some(7300),
            commit_free_mib: Some(32768),
            ..Default::default()
        };
        let name = "gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf";
        assert!(dense_vision_without_mmap(name, true, 8192, &mem));
        assert!(!dense_vision_without_mmap(name, false, 8192, &mem));
        assert!(!dense_vision_without_mmap(name, true, 16384, &mem));
        assert!(!dense_vision_without_mmap(
            "other-Q6_K.gguf",
            true,
            8192,
            &mem
        ));
        mem.ram_used_mib = Some(15000);
        assert!(!dense_vision_without_mmap(name, true, 8192, &mem));
        mem.ram_used_mib = Some(7300);
        mem.commit_free_mib = None;
        assert!(!dense_vision_without_mmap(name, true, 8192, &mem));
    }

    #[test]
    fn queue_limit_reclaims_space_when_a_waiter_is_cancelled() {
        let manager = LlamaCppManager::new(None);
        let mut tickets = (0..32)
            .map(|_| manager.enqueue("test".into(), true).unwrap())
            .collect::<Vec<_>>();
        assert!(manager.enqueue("full".into(), true).is_err());
        tickets.pop();
        assert!(manager.enqueue("retry".into(), true).is_ok());
        drop(tickets);
        assert!(manager.device_status().queued.is_empty());
    }

    #[tokio::test]
    async fn chapter_holds_device_until_response_and_cancel_removes_waiter() {
        let mgr = LlamaCppManager::new(None);
        let chapter = mgr.acquire_device("Глава · A · ctx 8192").await;
        let mut page = std::pin::pin!(mgr.ensure_running("B.gguf", 4096, 0));
        let mut stop = std::pin::pin!(mgr.stop());
        let wait = Duration::from_millis(10);
        assert!(tokio::time::timeout(wait, &mut page).await.is_err());
        assert!(tokio::time::timeout(wait, &mut stop).await.is_err());
        assert!(tokio::time::timeout(wait, mgr.acquire_device("Отмена"))
            .await
            .is_err());
        let snapshot = mgr.device_status();
        assert_eq!(snapshot.owner.as_deref(), Some("Глава · A · ctx 8192"));
        assert_eq!(snapshot.queued, ["Загрузка · B.gguf", "Выгрузка llama.cpp"]);
        drop(chapter);
        assert!(tokio::time::timeout(wait, &mut stop).await.is_err());
        assert!(page.await.is_err()); // no GGUF in this fixture
        assert!(!stop.await);
        assert!(mgr.device_status().owner.is_none());
        assert!(mgr.device_status().queued.is_empty());
    }

    #[test]
    fn auto_moe_disables_expert_cache_and_keeps_mmproj_on_gpu() {
        assert_eq!(moe_cache_mib(2048, true, false), 0);
        assert_eq!(moe_cache_mib(3072, true, false), 0);
        assert_eq!(moe_cache_mib(4096, true, false), 0);
        assert_eq!(moe_cache_mib(2048, true, true), 0);
        // Manual (non-automatic) profiles keep 4096 - reserve_mib unless pressure retry zeroes it
        assert_eq!(moe_cache_mib(2048, false, false), 2048);
        assert_eq!(moe_cache_mib(3072, false, false), 1024);
        assert_eq!(moe_cache_mib(2048, false, true), 0);
        // Never default mmproj to CPU (runtime fallback still handles <1024 MiB VRAM)
        assert!(!should_offload_mmproj_to_cpu(
            true,
            22_640_000_000,
            true,
            Some(16_303),
            Some(18_000)
        ));
    }

    #[tokio::test]
    async fn cooldown_keeps_draft_and_does_not_trip_failure_breaker() {
        use crate::{RustTranslator, TranslateBatchRequest, TranslateRunControl};
        use miko_core::TextBlock;
        let dir = std::env::temp_dir().join(format!(
            "miko_cooldown_{}_{}",
            std::process::id(),
            now_unix_secs()
        ));
        let client = RustTranslator::with_base_dir(None, Some(dir.clone()));
        let manager = client.llamacpp();
        let bin = manager.tools_dir().unwrap();
        fs::create_dir_all(&bin).unwrap();
        let stub = bin.join(if cfg!(windows) {
            "llama-server.exe"
        } else {
            "llama-server"
        });
        File::create(&stub).unwrap();
        let model = "memory-check.gguf";
        let gguf = dir.join("models/gguf").join(model);
        fs::create_dir_all(gguf.parent().unwrap()).unwrap();
        File::create(&gguf)
            .unwrap()
            .set_len(32 * 1024 * 1024)
            .unwrap();
        let path = manager.resolve_gguf_path(model).unwrap().0;
        manager.loads.lock().unwrap().pressure_backoff =
            Some((path, manager.reserve_mib(), false, Instant::now(), 726));
        let id = format!("llamacpp::{model}");
        for _ in 0..5 {
            let req = TranslateBatchRequest {
                blocks: vec![TextBlock {
                    id: 1,
                    original_text: "次の列車は何時ですか".into(),
                    bbox: [0, 0, 150, 160],
                    ..Default::default()
                }],
                target_lang: "en".into(),
                model: id.clone(),
                fast_dict_enabled: false,
                ..Default::default()
            };
            let result = client
                .translate_blocks_with_control(
                    req,
                    None,
                    None,
                    Some(TranslateRunControl::default()),
                )
                .await
                .unwrap();
            let (name, limit) = result
                .memory_retry
                .expect("memory backoff must reach chapter");
            assert_eq!(name, id);
            assert!(matches!(limit, MemoryLimit::Vram { free_mib: 726, .. }));
            assert_eq!(result.untranslated_count, 1);
            assert_eq!(result.api_calls, 1);
            assert_eq!(manager.load_stats().starts, 0);
            assert!(manager.device_status().owner.is_none());
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn test_list_and_resolve_gguf_splits_excluding_auxiliary() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("miko_llamacpp_test_{nonce}"));
        let repo_dir = tmp.join("models").join("gguf").join("test_repo");
        fs::create_dir_all(&repo_dir).unwrap();

        let p1 = repo_dir.join("gemma-4-26B-A4B-Q6_K-00001-of-00002.gguf");
        let p2 = repo_dir.join("gemma-4-26B-A4B-Q6_K-00002-of-00002.gguf");
        let ps = tmp.join("models").join("gguf").join("shisa-v2.1-Q6_K.gguf");
        for (p, sz) in [
            (&p1, 35 * 1024 * 1024_u64),
            (&p2, 30 * 1024 * 1024_u64),
            (&ps, 55 * 1024 * 1024_u64),
        ] {
            let f = File::create(p).unwrap();
            f.set_len(sz).unwrap();
        }
        fs::write(repo_dir.join("mmproj-model-f16.gguf"), vec![0u8; 64]).unwrap();
        fs::write(repo_dir.join("model-mtp.gguf"), vec![0u8; 64]).unwrap();

        let mgr = LlamaCppManager::new(Some(tmp.clone()));
        let entries = mgr.list_local_gguf_models();
        assert_eq!(
            entries.len(),
            2,
            "expected 2 grouped entries, got: {entries:?}"
        );

        let split = entries
            .iter()
            .find(|e| e.shard_count == 2)
            .expect("split entry");
        assert_eq!(split.size_bytes, 65 * 1024 * 1024);
        assert_eq!(split.quant, "Q6_K");
        assert!(split.is_moe);
        assert_eq!(
            split.rel_path,
            "test_repo/gemma-4-26B-A4B-Q6_K-00001-of-00002.gguf"
        );

        let (primary, total_bytes, all_shards) = mgr
            .resolve_gguf_path(&split.rel_path)
            .expect("resolve split");
        assert_eq!(total_bytes, 65 * 1024 * 1024);
        assert_eq!(all_shards.len(), 2);
        assert!(primary.is_file());

        assert!(mgr.resolve_gguf_path("../outside.gguf").is_err());
        let model = Path::new("gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf");
        fs::write(
            tmp.join("models/gguf/mmproj-gemma-4-31B-it-Q8_0.gguf"),
            [0; 64],
        )
        .unwrap();
        assert!(mgr.projector_for(model, false).is_none());
        assert!(mgr.projector_for(model, true).is_some());
        assert!(mgr.projector_for(&primary, true).is_none());

        // 26B-A4B must match its own mmproj and never cross-match 31B's mmproj
        let model_26b = Path::new("gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf");
        assert!(mgr.projector_for(model_26b, true).is_none());
        let mmproj_26b = tmp.join("models/gguf/gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf");
        fs::write(&mmproj_26b, [0; 64]).unwrap();
        assert!(mgr.projector_for(model_26b, false).is_none());
        let resolved_26b = mgr
            .projector_for(model_26b, true)
            .expect("26B-A4B must resolve its own mmproj");
        assert_eq!(
            resolved_26b.file_name().and_then(|s| s.to_str()),
            Some("gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf")
        );
        // 31B still resolves 31B mmproj, never 26B-A4B mmproj
        let resolved_31b = mgr
            .projector_for(model, true)
            .expect("31B must still resolve 31B mmproj");
        assert_eq!(
            resolved_31b.file_name().and_then(|s| s.to_str()),
            Some("mmproj-gemma-4-31B-it-Q8_0.gguf")
        );
        // Split 26B-A4B in repo_dir also resolves the 26B-A4B mmproj (not generic mmproj-model-f16)
        let resolved_split = mgr
            .projector_for(&primary, true)
            .expect("26B-A4B split model resolves 26B-A4B mmproj");
        assert_eq!(
            resolved_split.file_name().and_then(|s| s.to_str()),
            Some("gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf")
        );
        // Effective MoE offload avoids wasting +1 CPU layer when moe_cache_mib == 0,
        // and only reserves +1 layer when an explicit GPU expert cache is also active.
        assert_eq!(effective_n_cpu_moe_for_launch(true, 20, 0, false, 0), 20);
        assert_eq!(effective_n_cpu_moe_for_launch(true, 20, 0, true, 0), 20);
        assert_eq!(effective_n_cpu_moe_for_launch(true, 20, 0, true, 1024), 21);
        assert_eq!(effective_n_cpu_moe_for_launch(true, 20, 18, true, 1024), 20);
        assert_eq!(effective_n_cpu_moe_for_launch(false, 0, 0, true, 1024), 0);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_subfamily_projector_and_mtp_isolation_for_hauhaucs_ara_v2_and_qwen4() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!("miko_llamacpp_subfam_{nonce}"));
        let root = tmp.join("models").join("gguf");
        let qwen_sub = root.join("OS-Software_Qwen4");
        fs::create_dir_all(&qwen_sub).unwrap();

        for name in [
            "mmproj-gemma-4-31B-it-Q8_0.gguf",
            "gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf",
            "mmproj-Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-f16.gguf",
            "gemma-4-26B-A4B-it-heretic-ara-v2.mmproj-Q8_0.gguf",
            "gemma-4-26B-A4B-it-heretic-ara.mmproj-Q8_0.gguf",
            "Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.mmproj-Q8_0.gguf",
            "mtp-gemma-4-26B-A4B-it.gguf",
            "model-mtp.gguf",
            "Qwen4-35B-A3B.imatrix.gguf",
        ] {
            fs::write(root.join(name), [0u8; 64]).unwrap();
        }
        fs::write(qwen_sub.join("mmproj-Qwen4-35B-A3B-BF16.gguf"), [0u8; 64]).unwrap();
        let qwen_v3_shard =
            qwen_sub.join("Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf");
        fs::write(&qwen_v3_shard, [0u8; 64]).unwrap();

        let mgr = LlamaCppManager::new(Some(tmp.clone()));

        // HauhauCS-Balanced (Gemma4 without hyphen) picks its own f16 projector over Heretic-Stable q8_0
        let hauhau_mm = mgr
            .projector_for(
                Path::new("Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-Q6_K_P.gguf"),
                true,
            )
            .expect("HauhauCS projector");
        assert_eq!(
            hauhau_mm.file_name().and_then(|s| s.to_str()),
            Some("mmproj-Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-f16.gguf")
        );

        // ARA v2 picks ARA v2 projector over ARA v1
        let ara_v2_mm = mgr
            .projector_for(
                Path::new("gemma-4-26B-A4B-it-heretic-ara-v2.i1-Q6_K.gguf"),
                true,
            )
            .expect("ARA v2 projector");
        assert_eq!(
            ara_v2_mm.file_name().and_then(|s| s.to_str()),
            Some("gemma-4-26B-A4B-it-heretic-ara-v2.mmproj-Q8_0.gguf")
        );

        // G4-MeroMero-26B-A4B resolves a 26B-A4B projector, never 31B or Qwen4
        let mero_mm = mgr
            .projector_for(Path::new("G4-MeroMero-26B-A4B-Q6_K.gguf"), true)
            .expect("MeroMero 26B-A4B projector");
        let mero_name = mero_mm.file_name().and_then(|s| s.to_str()).unwrap();
        assert!(mero_name.to_ascii_lowercase().contains("26b-a4b"));

        // Qwen4 ja-clean picks its own Qwen4 Q8_0 projector, never Gemma4
        let qwen_ja_mm = mgr
            .projector_for(
                Path::new("Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.i1-IQ4_XS.gguf"),
                true,
            )
            .expect("Qwen4 ja-clean projector");
        assert_eq!(
            qwen_ja_mm.file_name().and_then(|s| s.to_str()),
            Some("Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.mmproj-Q8_0.gguf")
        );

        // Split Qwen4 Heretic v3 in subdirectory prefers its same-dir mmproj
        let qwen_v3_mm = mgr
            .projector_for(&qwen_v3_shard, true)
            .expect("Qwen4 v3 same-dir projector");
        assert_eq!(
            qwen_v3_mm.file_name().and_then(|s| s.to_str()),
            Some("mmproj-Qwen4-35B-A3B-BF16.gguf")
        );

        // MTP drafter: disabled when CPU MoE offload > 0, enabled when eff_moe == 0, isolated by subfamily
        let hauhau_model = Path::new("Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-Q6_K_P.gguf");
        assert!(
            mgr.mtp_drafter_for(hauhau_model, true, 16).is_none(),
            "MTP must stay off when MoE layers are offloaded to CPU"
        );
        let mtp_gpu = mgr
            .mtp_drafter_for(hauhau_model, true, 0)
            .expect("MTP must resolve when model runs 100% on GPU");
        assert_eq!(
            mtp_gpu.file_name().and_then(|s| s.to_str()),
            Some("mtp-gemma-4-26B-A4B-it.gguf")
        );
        assert!(
            mgr.mtp_drafter_for(
                Path::new("Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.i1-IQ4_XS.gguf"),
                true,
                0
            )
            .is_none(),
            "Qwen4 must never pick Gemma4 MTP or generic model-mtp.gguf"
        );

        // Auxiliary files (including .imatrix.gguf) must not appear in local models list
        assert!(mgr.list_local_gguf_models().is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_build_llama_server_args_uses_fit_auto_and_safe_fallback() {
        let log_p = Path::new(r"C:\logs\llama_server.log");
        let dense_args: Vec<String> = build_llama_server_args(
            Path::new(r"C:\models\gguf\gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf"),
            25_200_000_000,
            8192,
            6,
            8123,
            false,
            0,
            Some(log_p),
            LlamaSpawnCapabilities {
                reserve_mib: 2048,
                use_fit_flags: true,
                use_reasoning_flag: true,
                moe_cache_mib: None,
                use_kv_quant: true,
                cache_ram_mib: Some(1024),
                ctx_checkpoints: Some(3),
                use_batch_flags: true,
                has_projector: false,
                image_max_tokens: None,
                no_mmproj_offload: false,
                use_load_mode_none: false,
                use_log_file: true,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().to_string())
        .collect();

        assert!(dense_args.windows(2).any(|w| w == ["-ngl", "auto"]));
        assert!(dense_args.windows(2).any(|w| w == ["-fit", "on"]));
        assert!(dense_args.windows(2).any(|w| w == ["-fitt", "2048"]));
        assert!(dense_args.windows(2).any(|w| w == ["--fit-ctx", "8192"]));
        assert!(dense_args.windows(2).any(|w| w == ["-ctk", "q8_0"]));
        assert!(dense_args.windows(2).any(|w| w == ["-ctv", "q8_0"]));
        assert!(dense_args.windows(2).any(|w| w == ["--cache-ram", "1024"]));
        assert!(dense_args
            .windows(2)
            .any(|w| w == ["--ctx-checkpoints", "3"]));
        assert!(!dense_args.iter().any(|s| s == "--spec-type"));
        assert!(!dense_args.iter().any(|s| s == "--load-mode"));
        assert!(dense_args.windows(2).any(|w| w == ["-b", "2048"]));
        assert!(dense_args.windows(2).any(|w| w == ["-ub", "512"]));
        assert!(!dense_args
            .iter()
            .any(|s| s == "--image-max-tokens" || s == "--no-mmproj-offload"));
        assert!(dense_args
            .windows(2)
            .any(|w| w == ["--log-file", r"C:\logs\llama_server.log"]));
        assert!(dense_args.windows(2).any(|w| w == ["-np", "1"]));
        assert!(dense_args.windows(2).any(|w| w == ["--reasoning", "off"]));
        assert!(!dense_args.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(!dense_args.iter().any(|s| s == "--n-cpu-moe"));

        let moe_args: Vec<String> = build_llama_server_args(
            Path::new(r"C:\models\gguf\gemma-4-26B-A4B-it-heretic-ara.i1-Q6_K.gguf"),
            24_200_000_000,
            6144,
            6,
            8124,
            true,
            16,
            None,
            LlamaSpawnCapabilities {
                reserve_mib: 4096,
                use_fit_flags: true,
                use_reasoning_flag: true,
                moe_cache_mib: Some(moe_cache_mib(4096, true, false)),
                use_kv_quant: true,
                cache_ram_mib: Some(2048),
                ctx_checkpoints: Some(4),
                use_batch_flags: true,
                has_projector: true,
                image_max_tokens: Some(560),
                no_mmproj_offload: true,
                use_load_mode_none: true,
                use_log_file: false,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().to_string())
        .collect();

        assert!(moe_args.windows(2).any(|w| w == ["-fit", "off"]));
        assert!(!moe_args.iter().any(|w| w == "-fitt" || w == "--fit-ctx"));
        assert!(!moe_args.iter().any(|w| w == "--spec-type"));
        assert!(moe_args.windows(2).any(|w| w == ["--load-mode", "none"]));
        assert!(moe_args.windows(2).any(|w| w == ["--cache-ram", "2048"]));
        assert!(moe_args.windows(2).any(|w| w == ["--ctx-checkpoints", "4"]));
        assert_eq!(
            recommended_cache_budget(25_200_000_000, Some(31_863), Some(14_000)),
            (1024, 3)
        );
        assert_eq!(
            recommended_cache_budget(25_200_000_000, Some(31_863), None),
            (1024, 3)
        );
        assert_eq!(
            recommended_cache_budget(22_640_000_000, Some(31_863), Some(18_432)),
            (1536, 3)
        );
        assert_eq!(
            recommended_cache_budget(22_640_000_000, Some(31_863), Some(20_848)),
            (1536, 3)
        );
        assert_eq!(
            recommended_cache_budget(18_000_000_000, Some(31_863), Some(14_000)),
            (2048, 4)
        );
        assert_eq!(
            recommended_cache_budget(25_200_000_000, Some(65_536), Some(40_000)),
            (2048, 4)
        );
        assert!(should_use_load_mode_none(true, 19, Some(20_480)));
        assert!(should_use_load_mode_none(true, 19, Some(22_000)));
        assert!(!should_use_load_mode_none(true, 19, Some(20_479)));
        assert!(!should_use_load_mode_none(true, 19, Some(14_000)));
        assert!(!should_use_load_mode_none(true, 19, None));
        assert!(!should_use_load_mode_none(true, 0, Some(24_000)));
        assert!(!should_use_load_mode_none(false, 19, Some(24_000)));
        assert!(!should_offload_mmproj_to_cpu(
            true,
            22_640_000_000,
            true,
            Some(16_303),
            Some(18_000)
        ));
        assert!(!should_offload_mmproj_to_cpu(
            false,
            25_200_000_000,
            true,
            Some(16_303),
            Some(18_000)
        ));
        assert!(!should_offload_mmproj_to_cpu(
            true,
            12_000_000_000,
            true,
            Some(16_303),
            Some(18_000)
        ));
        assert!(!should_offload_mmproj_to_cpu(
            true,
            22_640_000_000,
            true,
            Some(24_576),
            Some(18_000)
        ));
        assert!(!should_offload_mmproj_to_cpu(
            true,
            22_640_000_000,
            true,
            Some(16_303),
            Some(2_048)
        ));
        assert_eq!(extra_layers(2048, Some(1910), Some(10_981)), 0);
        assert_eq!(extra_layers(2048, Some(1793), Some(10_981)), 0);
        assert_eq!(extra_layers(2048, Some(1792), Some(10_981)), 1);
        assert_eq!(extra_layers(2048, Some(900), Some(8192)), 2);
        assert_eq!(extra_layers(4096, Some(900), Some(8192)), 4);
        assert_eq!(extra_layers(4096, Some(900), Some(3100)), 1);
        assert_eq!(extra_layers(4096, Some(900), Some(1200)), 0);
        assert_eq!(extra_layers(2048, None, Some(3200)), 0);
        assert!(moe_args.windows(2).any(|w| w == ["--n-cpu-moe", "16"]));
        assert!(moe_args.windows(2).any(|w| w == ["--moe-cache-mib", "0"]));
        assert!(moe_args.windows(2).any(|w| w == ["-ub", "1024"]));
        assert!(moe_args
            .windows(2)
            .any(|w| w == ["--image-max-tokens", "560"]));
        assert!(moe_args.iter().any(|w| w == "--no-mmproj-offload"));

        // Fallback mode without --fit must NOT pass -ngl 99 for a 25.2 GB dense model
        let fallback_dense: Vec<String> = build_llama_server_args(
            Path::new("dense-31b.gguf"),
            25_200_000_000,
            4096,
            6,
            8125,
            false,
            0,
            None,
            LlamaSpawnCapabilities {
                reserve_mib: 2048,
                use_fit_flags: false,
                use_reasoning_flag: false,
                moe_cache_mib: None,
                use_kv_quant: false,
                cache_ram_mib: None,
                ctx_checkpoints: None,
                use_batch_flags: false,
                has_projector: false,
                image_max_tokens: None,
                no_mmproj_offload: false,
                use_load_mode_none: false,
                use_log_file: false,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().to_string())
        .collect();
        assert!(!fallback_dense.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(fallback_dense.iter().any(|s| s == "--chat-template-kwargs"));
        assert!(!fallback_dense.iter().any(|s| s == "-ctk"));
        assert!(!fallback_dense.iter().any(|s| s == "--ctx-checkpoints"));
        assert!(!fallback_dense.iter().any(|s| s == "-ub"));
    }

    #[test]
    fn tuned_moe_key_isolates_cpu_and_gpu_mmproj_profiles() {
        let model = Path::new("gemma-4-26B-A4B-it-heretic-ara-v2.i1-Q6_K.gguf");
        let cpu_key = tuned_moe_key(model, 8192, true, true, 2048, 19);
        let gpu_key_same_moe = tuned_moe_key(model, 8192, true, false, 2048, 19);
        let gpu_key_plus_one = tuned_moe_key(model, 8192, true, false, 2048, 20);
        let text_key = tuned_moe_key(model, 8192, false, true, 2048, 19);

        assert_ne!(cpu_key, gpu_key_same_moe);
        assert_ne!(cpu_key, gpu_key_plus_one);
        assert!(!text_key.projector_on_cpu);

        let mut history = LoadHistory::default();
        history.tuned.insert(cpu_key.clone(), 19);
        history.tuned.insert(gpu_key_plus_one.clone(), 21);
        assert_eq!(history.tuned.get(&cpu_key), Some(&19));
        assert_eq!(history.tuned.get(&gpu_key_plus_one), Some(&21));
        assert_eq!(history.tuned.get(&gpu_key_same_moe), None);
    }

    #[test]
    fn reuse_keeps_prewarmed_cpu_mmproj_and_gpu_mmproj_servers() {
        let model = Path::new("gemma-4-26B-A4B-it-heretic-ara-v2.i1-Q6_K.gguf");
        let mmproj = Path::new("gemma-4-26B-A4B-it-heretic-ara-v2.mmproj-Q8_0.gguf");
        let prewarmed_cpu = RunningServerMeta {
            model_path: model,
            projector: Some(mmproj),
            projector_on_cpu: true,
            failed_projector: None,
            mtp_drafter: None,
            num_ctx: 8192,
            requested_reserve_mib: 2048,
            planned_moe: 19,
            automatic_moe: true,
        };
        let req_vision = ReuseRequest {
            model_path: model,
            eff_ctx: 8192,
            want_vision: true,
            projector: Some(mmproj),
            expected_mtp: None,
            is_moe: true,
            base_moe: 19,
            n_cpu_moe_override: 0,
            auto_moe: true,
            reserve_mib: 2048,
        };
        assert!(can_reuse_running_meta(&prewarmed_cpu, &req_vision));

        // GPU-mmproj server stays at base_moe (19) when moe_cache_mib == 0 and is reused without restart
        let resident_gpu = RunningServerMeta {
            projector_on_cpu: false,
            planned_moe: 19,
            ..prewarmed_cpu
        };
        assert!(can_reuse_running_meta(&resident_gpu, &req_vision));

        // Mismatched planned_moe for GPU-mmproj (e.g. old 20) or CPU-mmproj must still restart
        let mismatched_gpu = RunningServerMeta {
            projector_on_cpu: false,
            planned_moe: 20,
            ..prewarmed_cpu
        };
        assert!(!can_reuse_running_meta(&mismatched_gpu, &req_vision));
        let mismatched_cpu = RunningServerMeta {
            projector_on_cpu: true,
            planned_moe: 20,
            ..prewarmed_cpu
        };
        assert!(!can_reuse_running_meta(&mismatched_cpu, &req_vision));

        // Text-only server without projector must restart when vision is requested
        let text_only = RunningServerMeta {
            projector: None,
            projector_on_cpu: false,
            planned_moe: 19,
            ..prewarmed_cpu
        };
        assert!(!can_reuse_running_meta(&text_only, &req_vision));

        // Text-only request reuses prewarmed CPU-mmproj and GPU-mmproj servers
        let req_text = ReuseRequest {
            want_vision: false,
            projector: None,
            ..req_vision
        };
        assert!(can_reuse_running_meta(&prewarmed_cpu, &req_text));
        assert!(can_reuse_running_meta(&resident_gpu, &req_text));

        // Manual override or changed reserve target forces restart
        let req_manual = ReuseRequest {
            base_moe: 16,
            n_cpu_moe_override: 16,
            auto_moe: false,
            ..req_vision
        };
        assert!(!can_reuse_running_meta(&prewarmed_cpu, &req_manual));
        let req_new_reserve = ReuseRequest {
            reserve_mib: 3072,
            ..req_vision
        };
        assert!(!can_reuse_running_meta(&prewarmed_cpu, &req_new_reserve));

        // Previously failed projector stays in text mode without looping restarts
        let failed_proj = RunningServerMeta {
            projector: None,
            projector_on_cpu: false,
            failed_projector: Some(mmproj),
            planned_moe: 19,
            ..prewarmed_cpu
        };
        assert!(can_reuse_running_meta(&failed_proj, &req_vision));
    }

    #[cfg(windows)]
    #[test]
    fn test_win_job_object_creation_and_kill_on_close_layout() {
        assert_eq!(
            std::mem::size_of::<win_job::JobObjectExtendedLimitInformation>(),
            if cfg!(target_pointer_width = "64") {
                144
            } else {
                112
            }
        );
        let job = win_job::create_kill_on_close_job();
        assert!(
            job.is_some(),
            "CreateJobObjectW + SetInformationJobObject must succeed"
        );
    }
}

#[test]
fn cooldown_uses_remaining_time_instead_of_resetting() {
    assert_eq!(cooldown_remaining(Duration::from_secs(0)), 60);
    assert_eq!(cooldown_remaining(Duration::from_millis(59001)), 1);
    assert_eq!(cooldown_remaining(Duration::from_secs(68)), 0);
}

#[test]
fn dense_reserve_auto_tuning_bumps_below_1024_and_respects_cap() {
    assert_eq!(next_dense_reserve_mib(2048, 2048, Some(1024)), None);
    assert_eq!(next_dense_reserve_mib(2048, 2048, Some(1400)), None);
    assert_eq!(next_dense_reserve_mib(2048, 2048, None), None);
    // 1017 MiB free -> deficit 263 -> +512 step -> 2560
    assert_eq!(next_dense_reserve_mib(2048, 2048, Some(1017)), Some(2560));
    // 646 MiB free -> deficit 634 -> +1024 step -> 3072
    assert_eq!(next_dense_reserve_mib(2048, 2048, Some(646)), Some(3072));
    // Respects +2048 cap over requested reserve and 6144 global cap
    assert_eq!(next_dense_reserve_mib(4096, 2048, Some(500)), None);
    assert_eq!(next_dense_reserve_mib(5632, 4096, Some(500)), Some(6144));
    assert_eq!(next_dense_reserve_mib(6144, 4096, Some(500)), None);
}

#[test]
fn reused_server_keeps_onnx_when_vram_is_normal_and_evicts_under_pressure() {
    assert!(!should_release_onnx_for_reused_server(Some(4096)));
    assert!(!should_release_onnx_for_reused_server(Some(6500)));
    assert!(should_release_onnx_for_reused_server(Some(4095)));
    assert!(should_release_onnx_for_reused_server(Some(2000)));
    assert!(should_release_onnx_for_reused_server(Some(800)));
    assert!(should_release_onnx_for_reused_server(None));
}

#[test]
fn inference_telemetry_tracks_prefix_cache_and_token_speeds_safely() {
    let mgr = LlamaCppManager::new(None);
    let baseline = mgr.inference_stats();
    let empty = mgr.inference_stats().delta_since(&baseline);
    assert_eq!(empty.requests, 0);
    assert_eq!(empty.cache_hit_pct, 0.0);
    assert_eq!(empty.decode_tok_s, 0.0);

    mgr.record_inference_response(&serde_json::json!({
        "timings": {
            "cache_n": 900,
            "prompt_n": 300,
            "prompt_ms": 250.0,
            "predicted_n": 200,
            "predicted_ms": 4000.0
        }
    }));
    // Fallback на OpenAI `usage`, если `timings` отсутствует
    mgr.record_inference_response(&serde_json::json!({
        "usage": {
            "prompt_tokens": 800,
            "completion_tokens": 100,
            "prompt_tokens_details": { "cached_tokens": 600 }
        }
    }));

    let summary = mgr.inference_stats().delta_since(&baseline);
    assert_eq!(summary.requests, 2);
    assert_eq!(summary.cache_tokens, 1500);
    assert_eq!(summary.prompt_tokens, 500);
    assert_eq!(summary.cache_hit_pct, 75.0);
    assert_eq!(summary.prompt_tok_s, 2000.0);
    assert_eq!(summary.predicted_tokens, 300);
    assert_eq!(summary.decode_tok_s, 75.0);
}
