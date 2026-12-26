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
            if j.current().map_err(|_| UNAVAILABLE.to_string())?.is_some()
                && !self.manager.try_auto_reconcile_owned_sync()
            {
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
        // Если от прошлого запуска остался старый уже мёртвый PID собственного процесса
        // (llama-server/ONNX) и датчики памяти в норме — безопасно снимаем устаревший замок.
        let _ = self.try_auto_reconcile_owned_sync();
    }

    /// Безопасная автоматическая сверка ТОЛЬКО для собственных управляемых процессов студии
    /// (GGUF / ONNX / Load / Verify), когда:
    /// 1) процесс уже гарантированно завершён на уровне ОС (`process_gone(pid) == true`), ИЛИ
    /// 2) это наш собственный дочерний `llama-server` (`self.active_pid() == Some(pid)`), который
    ///    мы сами аккуратно останавливаем и проверяем его выход + свободную память.
    ///
    /// Живые чужие PID, внешняя Ollama (`kind == "ollama"`) и незавершённые операции ComfyUI
    /// никогда не сбрасываются автоматически — для них сохраняется строгая ручная сверка MA-01/MA-14.
    pub fn try_auto_reconcile_owned_sync(&self) -> bool {
        let Some(journal) = self.journal.get() else {
            return false;
        };
        let Ok(Some(record)) = journal.current() else {
            return false;
        };
        if record.kind == "ollama" || record.pid == 0 {
            return false;
        }
        let mut stopped_own = false;
        if self.active_pid() == Some(record.pid) {
            if let Ok(mut guard) = self.running.try_lock() {
                if guard.as_ref().is_some_and(|r| r.child.id() == record.pid) {
                    let _ = guard.take();
                    stopped_own = true;
                }
            }
        }
        if !process_gone(record.pid) {
            return false;
        }
        if stopped_own {
            std::thread::sleep(Duration::from_millis(250));
        }
        let sample = crate::gpu::sample();
        let mem_ok = if sample.device_id.is_some() {
            sample.permits_transition(sample.device_id.as_deref())
        } else {
            sample.host_free().is_none_or(|m| m >= 1536)
        };
        if !mem_ok {
            return false;
        }
        if journal.finish(&record.id, Outcome::Stopped).is_ok() {
            tracing::info!(
                "[Авто-сверка] Устаревшая блокировка устройства ({}, PID {}) снята автоматически: процесс завершён, память в норме.",
                record.kind,
                record.pid
            );
            return true;
        }
        false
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_reconcile_clears_dead_owned_pid_but_keeps_live_and_ollama_locked() {
        // 1. Dead PID of owned GGUF process -> auto-cleared cleanly on bind_journal.
        let j_dead = Arc::new(Journal::memory().unwrap());
        let dead_pid = 0x7fff_fff0u32;
        assert!(process_gone(dead_pid));
        let id = j_dead.begin(Resource::Gguf, dead_pid).unwrap();
        j_dead.finish(&id, Outcome::Unknown).unwrap();
        assert!(j_dead.current().unwrap().is_some());

        let mgr = LlamaCppManager::new(Some(std::env::temp_dir()));
        mgr.bind_journal(j_dead.clone());
        assert!(
            j_dead.current().unwrap().is_none(),
            "dead owned GGUF PID must be auto-reconciled"
        );

        // 2. Live foreign PID -> MUST stay locked!
        let j_live = Arc::new(Journal::memory().unwrap());
        let live_id = j_live.begin(Resource::Gguf, std::process::id()).unwrap();
        j_live.finish(&live_id, Outcome::Unknown).unwrap();
        let mgr_live = LlamaCppManager::new(Some(std::env::temp_dir()));
        mgr_live.bind_journal(j_live.clone());
        assert_eq!(
            j_live.current().unwrap().map(|r| r.id),
            Some(live_id),
            "live foreign PID must remain locked"
        );

        // 3. External Ollama (pid=0) -> MUST stay locked!
        let j_ol = Arc::new(Journal::memory().unwrap());
        let ol_id = j_ol.begin(Resource::Ollama, 0).unwrap();
        j_ol.finish(&ol_id, Outcome::Unknown).unwrap();
        let mgr_ol = LlamaCppManager::new(Some(std::env::temp_dir()));
        mgr_ol.bind_journal(j_ol.clone());
        assert_eq!(
            j_ol.current().unwrap().map(|r| r.id),
            Some(ol_id),
            "external Ollama must remain locked until explicit reconcile"
        );
    }
}
