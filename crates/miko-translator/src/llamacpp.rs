use crate::local_models::{
    assess_hardware_fit_for_model, extract_gguf_quant, inference_profile_for_model,
    is_auxiliary_mmproj, is_auxiliary_mtp, is_auxiliary_non_model, parse_split_gguf_part,
    recommended_n_cpu_moe,
};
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

/// Текущее состояние встроенного турбо-движка `llama-server`.
#[derive(Debug, Clone, Serialize)]
pub struct LlamaCppStatus {
    pub device: DeviceStatus,
    pub projector_active: bool,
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
    child: Child,
    #[cfg(windows)]
    _job: Option<win_job::WinJobHandle>,
    model_path: PathBuf,
    projector: Option<PathBuf>,
    mtp_drafter: Option<PathBuf>,
    rel_model_name: String,
    port: u16,
    num_ctx: u32,
    n_cpu_moe: u32,
    requested_reserve_mib: u32,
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
        self.last_activity_ts.store(now_unix_secs(), Ordering::SeqCst);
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
fn extra_layers(target: u32, free: Option<u64>, ram: Option<u64>) -> u32 {
    let (Some(free), Some(ram)) = (free, ram) else {
        return 0;
    };
    let deficit = u64::from(target).saturating_sub(free);
    if deficit < 128 {
        return 0;
    }
    deficit
        .div_ceil(640)
        .min(4)
        .min(ram.saturating_sub(2048) / 1024) as u32
}

#[derive(Default)]
struct LoadHistory {
    stats: LoadStats,
    pressure_backoff: Option<(PathBuf, u32, Instant)>,
    tuned: BTreeMap<(PathBuf, u32, bool, u32, u32), u32>,
}

/// Управляет локальными GGUF-моделями и жизненным циклом фонового `llama-server`.
pub struct LlamaCppManager {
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
}

impl LlamaCppManager {
    pub fn load_stats(&self) -> LoadStats {
        self.loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .clone()
    }

    pub fn new(base_dir: Option<PathBuf>) -> Self {
        let http = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(3))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        Self {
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
        }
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
            p.used_fit.then_some(p.requested_reserve_mib),
        ))
    }

    fn ticket(&self, label: String) -> Ticket<'_> {
        let mut a = self.activity.lock().unwrap_or_else(|e| e.into_inner());
        a.next += 1;
        let id = a.next;
        a.waiting.push((id, label));
        Ticket { manager: self, id }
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
        self.last_activity_ts.store(now_unix_secs(), Ordering::SeqCst);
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
                let idle_secs = now_unix_secs().saturating_sub(last_activity.load(Ordering::SeqCst));
                if idle_secs < LLAMA_IDLE_UNLOAD_SECS {
                    continue;
                }
                let mut guard = running.lock().await;
                if in_flight.load(Ordering::SeqCst) > 0 {
                    continue;
                }
                let idle_recheck = now_unix_secs().saturating_sub(last_activity.load(Ordering::SeqCst));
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
            if is_auxiliary_mmproj(&leaf) || is_auxiliary_mtp(&leaf) || is_auxiliary_non_model(&leaf) {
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
                let shard_rel_paths: Vec<String> =
                    g.shards.into_iter().map(|(_, r)| r).collect();
                let quant = extract_gguf_quant(&g.primary_leaf);
                let prof = inference_profile_for_model(&g.primary_rel, None);
                let fit = assess_hardware_fit_for_model(&g.primary_rel, g.total_bytes, &quant, true);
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
    pub fn resolve_gguf_path(&self, model_ref: &str) -> Result<(PathBuf, u64, Vec<PathBuf>), String> {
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
            return Err(format!("Недопустимый путь к локальной GGUF-модели: '{model_ref}'"));
        }

        let candidate = gguf_root.join(&clean);
        if !candidate.is_file() {
            return Err(format!("GGUF-файл не найден: {}", candidate.display()));
        }
        let canon_root = fs::canonicalize(&gguf_root).unwrap_or(gguf_root.clone());
        let canon_file = fs::canonicalize(&candidate)
            .map_err(|e| format!("Ошибка пути к GGUF: {e}"))?;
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
                                        total_bytes = total_bytes
                                            .saturating_add(ent.metadata().map(|m| m.len()).unwrap_or(0));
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
                mtp_active: proc_info.mtp_drafter.is_some(),
                running: true,
                active_model: Some(proc_info.rel_model_name.clone()),
                port: Some(proc_info.port),
                num_ctx: Some(proc_info.num_ctx),
                active_reserve_mib: proc_info
                    .used_fit
                    .then_some(proc_info.requested_reserve_mib),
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
        let lease = self.acquire_device(format!("Загрузка · {model_ref}")).await;
        self.ensure_running_locked(
            &lease,
            model_ref,
            num_ctx_override,
            n_cpu_moe_override,
            false,
        )
        .await
    }

    pub async fn ensure_running_locked(
        &self,
        lease: &DeviceLease<'_>,
        model_ref: &str,
        num_ctx_override: u32,
        n_cpu_moe_override: u32,
        vision: bool,
    ) -> Result<String, String> {
        assert!(std::ptr::eq(self, lease.manager));
        let bin_path = self.find_binary().ok_or_else(|| {
            "Турбо-движок llama-server.exe не установлен. Нажмите «Установить llama.cpp» в настройках.".to_string()
        })?;
        let (model_path, total_bytes, _) = self.resolve_gguf_path(model_ref)?;
        self.launch_model(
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

    /// Probe the complete candidate set under the same lease as the final switch.
    pub async fn probe_candidate(
        &self,
        lease: &DeviceLease<'_>,
        name: &str,
        paths: &[PathBuf],
        context: u32,
    ) -> Result<(), String> {
        assert!(std::ptr::eq(self, lease.manager));
        let bin = self
            .find_binary()
            .ok_or("Для пробного запуска установите llama.cpp или выберите «Только скачать»")?;
        let primary = paths.first().ok_or("Нет кандидата GGUF")?.clone();
        let total = paths
            .iter()
            .try_fold(0u64, |n, p| p.metadata().map(|m| n.saturating_add(m.len())))
            .map_err(|e| e.to_string())?;
        let _request = self.begin_request_guard();
        self.launch_model(bin, name, primary, total, context, 0, false)
            .await?;
        self.stop_locked(lease).await;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn launch_model(
        &self,
        bin_path: PathBuf,
        model_ref: &str,
        model_path: PathBuf,
        total_bytes: u64,
        num_ctx_override: u32,
        n_cpu_moe_override: u32,
        vision: bool,
    ) -> Result<String, String> {
        let prof = inference_profile_for_model(
            model_ref,
            if num_ctx_override >= 1024 {
                Some(num_ctx_override)
            } else {
                None
            },
        );
        let mut projector = self.projector_for(&model_path, vision);
        let eff_ctx = prof.default_num_ctx;
        let base_moe = recommended_n_cpu_moe(model_ref, total_bytes, n_cpu_moe_override);
        let mut eff_moe = effective_n_cpu_moe_for_launch(
            prof.is_moe,
            base_moe,
            n_cpu_moe_override,
            projector.is_some(),
        );
        let mut mtp_drafter = self.mtp_drafter_for(&model_path, prof.is_moe, eff_moe);
        self.touch_activity();

        let mut guard = self.running.lock().await;
        let reserve_mib = self.reserve_mib();
        let planned_moe = eff_moe;
        let key = (
            model_path.clone(),
            eff_ctx,
            projector.is_some(),
            reserve_mib,
            planned_moe,
        );
        let auto_moe = prof.is_moe && planned_moe > 0 && n_cpu_moe_override == 0;
        let max_offload = match prof.family {
            crate::local_models::ModelFamily::Gemma4 => 30,
            crate::local_models::ModelFamily::Qwen4 => 40,
            _ => planned_moe.saturating_add(4).min(128),
        };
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
        }
        if let Some(ref mut existing) = *guard {
            let still_alive = matches!(existing.child.try_wait(), Ok(None));
            let moe_compatible = existing.planned_moe == planned_moe
                || (!vision
                    && existing.projector.is_some()
                    && n_cpu_moe_override == 0
                    && existing.planned_moe >= planned_moe
                    && existing.planned_moe <= planned_moe.saturating_add(3));
            if still_alive
                && existing.automatic_moe == auto_moe
                && existing.requested_reserve_mib == reserve_mib
                && existing.model_path == model_path
                && (!vision || existing.projector == projector)
                && existing.mtp_drafter == mtp_drafter
                && existing.num_ctx == eff_ctx
                && moe_compatible
            {
                let base_url = format!("http://127.0.0.1:{}", existing.port);
                if self.ping_health(&base_url).await {
                    // Don't tear down a healthy 25 GB model on every low-memory request.
                    if crate::gpu::pressure(crate::gpu::free_mib())
                        == crate::gpu::Pressure::Critical
                    {
                        tokio::time::sleep(Duration::from_millis(400)).await;
                        if crate::gpu::pressure(crate::gpu::free_mib())
                            == crate::gpu::Pressure::Critical
                        {
                            return Err(crate::gpu::LOW_MEMORY.into());
                        }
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

        {
            let loads = self.loads.lock().unwrap_or_else(|e| e.into_inner());
            if loads
                .pressure_backoff
                .as_ref()
                .is_some_and(|(model, target, when)| {
                    model == &model_path
                        && *target == reserve_mib
                        && when.elapsed() < Duration::from_secs(60)
                })
            {
                return Err(
                    "Повторная загрузка отложена на минуту после нехватки видеопамяти".into(),
                );
            }
        }
        // A model switch may release most of VRAM. Recheck after teardown.
        for attempt in 0..=12 {
            if crate::gpu::pressure(crate::gpu::free_mib()) != crate::gpu::Pressure::Critical {
                break;
            }
            if attempt == 12 {
                return Err(crate::gpu::LOW_MEMORY.into());
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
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

        let mut caps = LlamaSpawnCapabilities {
            reserve_mib,
            use_fit_flags: true,
            use_reasoning_flag: true,
            use_moe_cache: prof.is_moe && eff_moe > 0,
            use_kv_quant: true,
            use_cache_ram_cap: true,
            use_log_file: log_path.is_some(),
        };
        let mut tried_extra_moe_offload = false;
        let mut adjusted = false;
        for attempt in 0..6 {
            let memory = crate::gpu::sample();
            if available_ram(&memory).is_some_and(|m| m < 1536) {
                return Err("Недостаточно свободной ОЗУ для запуска модели (менее 1,5 ГиБ)".into());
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
                child,
                #[cfg(windows)]
                _job: child_job,
                model_path: model_path.clone(),
                projector: projector.clone(),
                mtp_drafter: mtp_drafter.clone(),
                rel_model_name: rel_name.clone(),
                port,
                num_ctx: eff_ctx,
                n_cpu_moe: eff_moe,
                requested_reserve_mib: reserve_mib,
                used_fit: caps.use_fit_flags && !(prof.is_moe && eff_moe > 0),
                planned_moe,
                automatic_moe: auto_moe,
            };

            {
                let mut history = self.loads.lock().unwrap_or_else(|e| e.into_inner());
                let stats = &mut history.stats;
                stats.starts += 1;
                stats.last_pid = started_process.child.id();
                stats.target_mib = reserve_mib;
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
                    if attempt < 5 && is_arg_err {
                        if caps.use_kv_quant
                            && (low_log.contains("ctk")
                                || low_log.contains("ctv")
                                || low_log.contains("cache-type"))
                        {
                            caps.use_kv_quant = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_cache_ram_cap
                            && (low_log.contains("cache-ram") || low_log.contains("-cram"))
                        {
                            caps.use_cache_ram_cap = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_log_file && low_log.contains("log-file") {
                            caps.use_log_file = false;
                            retry_with_adjusted_caps = true;
                            break;
                        }
                        if caps.use_moe_cache && low_log.contains("moe-cache-mib") {
                            caps.use_moe_cache = false;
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
                    if attempt < 5 && mtp_drafter.take().is_some() {
                        tracing::warn!(
                            "Не удалось запустить llama-server с ускорителем MTP (draft-mtp), повторный запуск без -md"
                        );
                        retry_with_adjusted_caps = true;
                        break;
                    }
                    if attempt < 5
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
                    if attempt < 5 && projector.take().is_some() {
                        eff_moe = base_moe;
                        tracing::warn!(
                            "Не удалось загрузить mmproj, повторный запуск в текстовом режиме"
                        );
                        retry_with_adjusted_caps = true;
                        break;
                    }
                    let tail_snippet: String = log_tail
                        .lines()
                        .rev()
                        .take(10)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>()
                        .join(" | ");
                    return Err(format!(
                        "llama-server завершился при запуске ({exit_st}): {tail_snippet}"
                    ));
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
                return Err("Таймаут ожидания готовности llama-server (120 сек)".to_string());
            }

            let measured = crate::gpu::sample();
            let rejected = started_process.used_fit
                && [&log_path, &stderr_log_path]
                    .into_iter()
                    .flatten()
                    .any(|p| {
                        fs::read_to_string(p).is_ok_and(|s| s.contains("failed to fit params"))
                    });
            started_process.used_fit &= !rejected;
            let increase = if auto_moe && !adjusted && attempt < 5 && projector.is_some() == key.2 {
                extra_layers(reserve_mib, measured.free_mib, available_ram(&measured))
                    .min(max_offload.saturating_sub(eff_moe))
            } else {
                0
            };
            {
                let mut history = self.loads.lock().unwrap_or_else(|e| e.into_inner());
                let stats = &mut history.stats;
                stats.ready += 1;
                stats.last_ms = started.elapsed().as_millis() as u64;
                stats.free_after_mib = measured.free_mib;
                stats.fit_rejected = rejected;
                if increase > 0 {
                    stats.adjustments += 1;
                } else if auto_moe
                    && projector.is_some() == key.2
                    && measured.free_mib.is_some_and(|m| m >= 1024)
                {
                    history.tuned.insert(key.clone(), eff_moe);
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
            if crate::gpu::pressure(measured.free_mib) == crate::gpu::Pressure::Critical {
                self.loads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pressure_backoff = Some((model_path.clone(), reserve_mib, Instant::now()));
                return Err(crate::gpu::LOW_MEMORY.into());
            }
            *guard = Some(started_process);
            self.touch_activity();
            self.ensure_idle_watchdog();
            return Ok(base_url);
        }

        Err("Не удалось запустить llama-server".to_string())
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

/// Добавляет +1 слой CPU-оффлоада для MoE-модели при подключении `mmproj`,
/// чтобы на 16 ГБ VRAM оставался запас под проектор зрения и буфер картинки.
pub(crate) fn effective_n_cpu_moe_for_launch(
    is_moe: bool,
    base_moe: u32,
    override_n: u32,
    has_projector: bool,
) -> u32 {
    if has_projector && is_moe && base_moe > 0 && override_n == 0 {
        base_moe.saturating_add(1).min(128)
    } else {
        base_moe
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct LlamaSpawnCapabilities {
    pub reserve_mib: u32,
    pub use_fit_flags: bool,
    pub use_reasoning_flag: bool,
    pub use_moe_cache: bool,
    pub use_kv_quant: bool,
    pub use_cache_ram_cap: bool,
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
        args.extend(["-ctk", "q8_0", "-ctv", "q8_0"].into_iter().map(OsString::from));
    }

    if caps.use_cache_ram_cap {
        // Ограничиваем RAM-кэш чекпоинтов до 1 ГБ (вместо дефолтных 8 ГБ), чтобы не душить ОЗУ на 32 ГБ ПК.
        args.extend(["--cache-ram", "1024"].into_iter().map(OsString::from));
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

    if is_moe && eff_moe > 0 {
        args.push(OsString::from("--n-cpu-moe"));
        args.push(OsString::from(eff_moe.to_string()));
        if caps.use_moe_cache {
            args.push(OsString::from("--moe-cache-mib"));
            // This cache also lives on the GPU. Do not let it consume the
            // extra headroom requested on top of the original 2 GiB preset.
            let cache_mib = 4096u32.saturating_sub(caps.reserve_mib).min(2048);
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

fn collect_gguf_files_depth2(
    root: &Path,
    dir: &Path,
    depth: usize,
    out: &mut Vec<(String, u64)>,
) {
    if depth > 2 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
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
        for (p, sz) in [(&p1, 35 * 1024 * 1024_u64), (&p2, 30 * 1024 * 1024_u64), (&ps, 55 * 1024 * 1024_u64)] {
            let f = File::create(p).unwrap();
            f.set_len(sz).unwrap();
        }
        fs::write(repo_dir.join("mmproj-model-f16.gguf"), vec![0u8; 64]).unwrap();
        fs::write(repo_dir.join("model-mtp.gguf"), vec![0u8; 64]).unwrap();

        let mgr = LlamaCppManager::new(Some(tmp.clone()));
        let entries = mgr.list_local_gguf_models();
        assert_eq!(entries.len(), 2, "expected 2 grouped entries, got: {entries:?}");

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
        // Effective MoE offload reserves headroom for mmproj only when auto-managed
        assert_eq!(effective_n_cpu_moe_for_launch(true, 20, 0, false), 20);
        assert_eq!(effective_n_cpu_moe_for_launch(true, 20, 0, true), 21);
        assert_eq!(effective_n_cpu_moe_for_launch(true, 20, 18, true), 20);
        assert_eq!(effective_n_cpu_moe_for_launch(false, 0, 0, true), 0);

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
        let qwen_v3_shard = qwen_sub.join("Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf");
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
                use_moe_cache: false,
                use_kv_quant: true,
                use_cache_ram_cap: true,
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
        assert!(dense_args.windows(2).any(|w| w == ["--log-file", r"C:\logs\llama_server.log"]));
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
                use_moe_cache: true,
                use_kv_quant: true,
                use_cache_ram_cap: true,
                use_log_file: false,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().to_string())
        .collect();

        assert!(moe_args.windows(2).any(|w| w == ["-fit", "off"]));
        assert!(!moe_args.iter().any(|w| w == "-fitt" || w == "--fit-ctx"));
        assert_eq!(extra_layers(4096, Some(900), Some(8192)), 4);
        assert_eq!(extra_layers(4096, Some(900), Some(3100)), 1);
        assert_eq!(extra_layers(4096, Some(900), Some(1200)), 0);
        assert_eq!(extra_layers(2048, None, Some(3200)), 0);
        assert!(moe_args.windows(2).any(|w| w == ["--n-cpu-moe", "16"]));
        assert!(moe_args.windows(2).any(|w| w == ["--moe-cache-mib", "0"]));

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
                use_moe_cache: false,
                use_kv_quant: false,
                use_cache_ram_cap: false,
                use_log_file: false,
            },
        )
        .into_iter()
        .map(|s| s.to_string_lossy().to_string())
        .collect();
        assert!(!fallback_dense.windows(2).any(|w| w == ["-ngl", "99"]));
        assert!(fallback_dense
            .iter()
            .any(|s| s == "--chat-template-kwargs"));
        assert!(!fallback_dense.iter().any(|s| s == "-ctk"));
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
        assert!(job.is_some(), "CreateJobObjectW + SetInformationJobObject must succeed");
    }
}
