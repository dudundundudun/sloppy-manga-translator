use super::{DeviceLease, LlamaCppManager};
use miko_core::storage::operations::{Journal, Outcome, Resource};
use std::{sync::Arc, time::Duration};

pub const BLOCKED: &str = "Занятость устройства не подтверждена. Откройте Мико для сверки.";
pub const UNAVAILABLE: &str = "Не удалось записать операцию устройства. Проверьте хранилище.";
pub const NO_SENSOR: &str =
    "Нет свежих данных об устройстве или запаса памяти. Автоматическая смена остановлена.";
pub const SMALLER: &str =
    "Не удалось выделить память. Выберите меньшую модель или контекст и подтвердите новый запуск.";

/// Dropping the HTTP future cannot be taken as a receipt from the executor.
/// A failure to record the final state leaves the original intent in place.
pub struct Work<'a> {
    entry: Option<(&'a Journal, String)>,
    default: Outcome,
}
impl Work<'_> {
    pub fn pid(&self, pid: u32) -> Result<(), String> {
        if let Some((j, id)) = &self.entry {
            j.set_pid(id, pid).map_err(|_| UNAVAILABLE.to_string())?;
        }
        Ok(())
    }
    pub fn finish(mut self, result: Outcome) -> Result<(), String> {
        if let Some((j, id)) = self.entry.take() {
            j.finish(&id, result).map_err(|_| UNAVAILABLE.to_string())?;
        }
        Ok(())
    }
}
impl Drop for Work<'_> {
    fn drop(&mut self) {
        if let Some((j, id)) = self.entry.take() {
            let _ = j.finish(&id, self.default);
        }
    }
}

impl DeviceLease<'_> {
    pub fn check_ready(&self) -> Result<(), String> {
        if let Some(j) = self.manager.journal.get() {
            if j.current().map_err(|_| UNAVAILABLE.to_string())?.is_some() {
                return Err(BLOCKED.into());
            }
            if j.unresolved_comfy_intent()
                .map_err(|_| UNAVAILABLE.to_string())?
                .is_some()
            {
                return Err(BLOCKED.into());
            }
        }
        Ok(())
    }
    pub fn start(&self, kind: Resource, pid: u32) -> Result<Work<'_>, String> {
        self.check_ready()?;
        let entry = if let Some(j) = self.manager.journal.get() {
            Some((
                j.as_ref(),
                j.begin(kind, pid).map_err(|_| UNAVAILABLE.to_string())?,
            ))
        } else {
            None
        };
        let default = if matches!(kind, Resource::Onnx | Resource::Load) {
            Outcome::Failed
        } else {
            Outcome::Unknown
        };
        Ok(Work { entry, default })
    }
}

// In-memory only. Do not retry the same failed allocation as a smaller
// batch, or silently change user-selected settings after an OOM.
#[derive(PartialEq)]
pub(crate) enum Footprint {
    Gguf(String, u32, u32, bool, u32),
    Ollama(String, u64),
}
impl Footprint {
    pub(crate) fn gguf(name: &str, ctx: u32, moe: u32, vision: bool, reserve: u32) -> Self {
        let model = name
            .trim()
            .trim_start_matches("llamacpp::")
            .replace('\\', "/");
        let size = crate::inference_profile_for_model(&model, (ctx >= 1024).then_some(ctx))
            .default_num_ctx;
        Self::Gguf(model, size, moe, vision, reserve)
    }
}

impl LlamaCppManager {
    pub(crate) async fn recheck_after_oom(&self) {
        tokio::time::sleep(Duration::from_millis(350)).await;
        let sample = crate::gpu::sample();
        self.loads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .free_after_mib = sample.free_mib;
    }

    pub(crate) fn reject_profile(&self, key: Footprint) {
        *self.rejected.lock().unwrap_or_else(|e| e.into_inner()) = Some(key);
    }
    pub(crate) fn check_profile(&self, key: &Footprint) -> Result<(), String> {
        if self
            .rejected
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            == Some(key)
        {
            return Err(SMALLER.to_owned());
        }
        Ok(())
    }
    pub fn tracked(&self) -> bool {
        self.journal.get().is_some()
    }
    pub fn bind_journal(&self, db: Arc<Journal>) {
        assert!(self.journal.set(db).is_ok());
    }
    pub fn active_pid(&self) -> Option<u32> {
        self.running.try_lock().ok()?.as_ref().map(|r| r.child.id())
    }
    pub fn runtime_profile(&self) -> Option<(String, u32, &'static str, bool)> {
        let mut guard = self.running.try_lock().ok()?;
        let p = guard.as_mut()?;
        if !matches!(p.child.try_wait(), Ok(None)) {
            return None;
        }
        Some((
            p.rel_model_name.clone(),
            p.num_ctx,
            p.kv,
            p.projector.is_some(),
        ))
    }

    // Reconciliation never sends a new work request and never kills an unowned PID.
    pub async fn reconcile(&self, expected_id: &str) -> Result<(), String> {
        let lock = self.device.try_lock().map_err(|_| BLOCKED.to_string())?;
        let lease = self.ticket("Сверка устройства".into()).activate(lock);
        let journal = self.journal.get().ok_or(UNAVAILABLE)?;
        let record = journal.current().map_err(|_| UNAVAILABLE)?.ok_or(BLOCKED)?;
        if record.id != expected_id {
            return Err(BLOCKED.into());
        }
        let before = crate::gpu::sample();
        if record.kind == "ollama" {
            // /api/ps being empty is not evidence of completion. Require the
            // fixed studio endpoint to be stopped, not a timeout or HTTP error.
            if !ollama_stopped().await {
                return Err(BLOCKED.into());
            }
        } else {
            if self.active_pid() == Some(record.pid) {
                self.stop_locked(&lease).await;
            }
            if !process_gone(record.pid) {
                return Err(BLOCKED.into());
            }
        }
        tokio::time::sleep(Duration::from_millis(350)).await;
        if record.kind == "ollama" && !ollama_stopped().await {
            return Err(BLOCKED.into());
        }
        let after = crate::gpu::sample();
        if !after.permits_transition(before.device_id.as_deref()) {
            return Err(NO_SENSOR.into());
        }
        journal
            .finish(&record.id, Outcome::Stopped)
            .map_err(|_| UNAVAILABLE.into())
    }
}
async fn ollama_stopped() -> bool {
    matches!(tokio::time::timeout(Duration::from_secs(2),tokio::net::TcpStream::connect("127.0.0.1:11434")).await,
        Ok(Err(e)) if e.kind()==std::io::ErrorKind::ConnectionRefused)
}

#[cfg(windows)]
fn process_gone(pid: u32) -> bool {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(rights: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }
    if pid == 0 {
        return false;
    }
    unsafe {
        let handle = OpenProcess(0x00100000, 0, pid);
        if handle.is_null() {
            return GetLastError() == 87;
        }
        let signaled = WaitForSingleObject(handle, 0) == 0;
        CloseHandle(handle);
        signaled
    }
}
#[cfg(not(windows))]
fn process_gone(pid: u32) -> bool {
    pid != 0
        && std::path::Path::new("/proc/self").exists()
        && matches!(std::fs::metadata(format!("/proc/{pid}")),Err(e) if e.kind()==std::io::ErrorKind::NotFound)
}

pub fn is_oom(message: &str) -> bool {
    let low = message.to_ascii_lowercase();
    [
        "out of memory",
        "cuda_error_out_of_memory",
        "cudaerrormemoryallocation",
        "std::bad_alloc",
        "cannot allocate memory",
        "failed to allocate cuda",
        "failed to allocate buffer",
    ]
    .iter()
    .any(|s| low.contains(s))
}
