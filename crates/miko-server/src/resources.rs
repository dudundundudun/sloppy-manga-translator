//! Read-only telemetry and memory admission for the existing single-device queue.
use crate::{AppState, Json, State};
use miko_translator::{
    gpu::{self, Pressure},
    llamacpp::DeviceLease,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, Write},
    path::Path,
    sync::Arc,
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const SEGMENT_BYTES: u64 = 25 * 1024 * 1024;

fn append(dir: &Path, sample: &Value, limit: u64) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    let path = dir.join("gpu.jsonl");
    let mut line = serde_json::to_vec(sample)?;
    line.push(b'\n');
    if fs::metadata(&path).is_ok_and(|m| m.len() + line.len() as u64 > limit) {
        fs::rename(&path, dir.join("gpu.previous.jsonl"))?;
    }
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?
        .write_all(&line)
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn classify_error(line: &str) -> Option<&'static str> {
    let lower = line.to_ascii_lowercase();
    if lower.contains("out of memory")
        || lower.contains("cudaerrormemoryallocation")
        || lower.contains("менее 1 гиб")
    {
        Some("memory")
    } else if lower.contains("cuda error") || lower.contains("cuda failure") {
        Some("cuda")
    } else {
        None
    }
}

fn record(state: &AppState) -> Value {
    let gpu = gpu::sample();
    let manager = state.translator.llamacpp();
    let device = manager.device_status();
    let model = manager.loaded_model();
    let job = state.folder_job.read().unwrap_or_else(|e| e.into_inner());
    let active = matches!(job.status.as_str(), "starting" | "running" | "stopping");
    // Do not log pages, request bodies, paths, error text, prompts or credentials.
    let error = job
        .logs
        .iter()
        .rev()
        .take(5)
        .find_map(|l| classify_error(l));
    let stage = active.then(|| job.live["stage"].as_str()).flatten();
    json!({
        "ts":now(),"pressure":gpu::pressure(gpu.free_mib),"gpu":gpu,
        "operation":device.owner.as_deref().map(|s|s.split(" · ").filter(|part|!part.contains(['/', '\\'])).take(2).collect::<Vec<_>>().join(" · ")),
        "queue":device.queued.len(),"stage":stage,"status":job.status,"done":job.done,
        "error":error,"reserve_mib":manager.reserve_mib(),
        "model":model.as_ref().map(|(name,_)|name.rsplit(['/', '\\']).next().unwrap_or("")),
        "active_reserve_mib":model.as_ref().and_then(|(_,r)|*r),
        "ocr_loaded":state.ocr_engine.try_lock().ok().map(|g|g.is_some()),
        "cleaner_loaded":state.cleaner_engine.try_lock().ok().map(|g|g.is_some()),
        "action":state.memory_event.lock().unwrap_or_else(|e|e.into_inner()).take()
    })
}

pub fn start(state: &Arc<AppState>) {
    let weak = Arc::downgrade(state);
    let dir = state.base_dir.join("logs");
    let result = thread::Builder::new()
        .name("gpu-monitor".into())
        .spawn(move || {
            while let Some(st) = weak.upgrade() {
                let mut sample = record(&st);
                sample["logging"] = json!(append(&dir, &sample, SEGMENT_BYTES).is_ok());
                *st.resources.write().unwrap_or_else(|e| e.into_inner()) = sample;
                drop(st);
                thread::sleep(Duration::from_secs(2));
            }
        });
    if let Err(e) = result {
        tracing::warn!("Монитор GPU недоступен: {e}");
    }
}

pub async fn status(State(st): State<Arc<AppState>>) -> Json<Value> {
    Json(
        st.resources
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
    )
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Engine {
    Ocr,
    Cleaner,
    Verify,
}

impl AppState {
    pub(crate) fn note_pressure(&self, message: &'static str) {
        tracing::warn!("{message}");
        *self.memory_event.lock().unwrap_or_else(|e| e.into_inner()) = Some(message);
    }

    /// Never evict a model while a request is in flight. All workers take this
    /// lease before engine locks, including verification and manual edits.
    pub(crate) fn admit_onnx(
        &self,
        label: &str,
        engine: Engine,
    ) -> Result<DeviceLease<'_>, String> {
        self.admit_with_sensor(label, engine, gpu::free_mib, Duration::from_millis(250))
    }

    fn admit_with_sensor(
        &self,
        label: &str,
        engine: Engine,
        mut read: impl FnMut() -> Option<u64>,
        delay: Duration,
    ) -> Result<DeviceLease<'_>, String> {
        let manager = self.translator.llamacpp();
        let lease = manager.acquire_device_blocking(label);
        let mut pressure = gpu::pressure(read());
        if matches!(
            pressure,
            Pressure::Limited | Pressure::Low | Pressure::Critical
        ) {
            let mut dropped = false;
            if engine != Engine::Ocr {
                dropped |= self
                    .ocr_engine
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .is_some();
            }
            if engine != Engine::Cleaner {
                dropped |= self
                    .cleaner_engine
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
                    .is_some();
            }
            if dropped {
                self.note_pressure("Освобождена память неактивного движка ONNX");
                pressure = gpu::pressure(read());
            }
        }
        if matches!(pressure, Pressure::Low | Pressure::Critical) && manager.unload_for_onnx(&lease)
        {
            self.note_pressure("Перед обработкой изображения выгружена локальная модель");
            pressure = gpu::pressure(read());
        }
        if pressure == Pressure::Critical {
            self.note_pressure("Ожидание свободной видеопамяти");
            for _ in 0..12 {
                thread::sleep(delay);
                if gpu::pressure(read()) != Pressure::Critical {
                    return Ok(lease);
                }
            }
            self.note_pressure(gpu::LOW_MEMORY);
            return Err(gpu::LOW_MEMORY.into());
        }
        Ok(lease)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_releases_resources_and_bounds_low_memory_waits() {
        let state = AppState::init_in_memory(std::env::temp_dir()).unwrap();
        *state.cleaner_engine.lock().unwrap() = Some(miko_cleaner::RustCleanerEngine::new_cv_only(
            state.base_dir.clone(),
        ));
        drop(
            state
                .admit_with_sensor("OCR", Engine::Ocr, || None, Duration::ZERO)
                .unwrap(),
        );
        assert!(state.cleaner_engine.lock().unwrap().is_some());
        let mut free = [3000, 4200].into_iter();
        drop(
            state
                .admit_with_sensor("OCR", Engine::Ocr, || free.next(), Duration::ZERO)
                .unwrap(),
        );
        assert!(state.cleaner_engine.lock().unwrap().is_none());
        let mut reads = 0;
        let result = state.admit_with_sensor(
            "OCR",
            Engine::Ocr,
            || {
                reads += 1;
                Some(200)
            },
            Duration::ZERO,
        );
        assert_eq!(result.err().as_deref(), Some(gpu::LOW_MEMORY));
        assert_eq!(reads, 13);
        assert!(state.translator.llamacpp().device_status().owner.is_none());
        let mut recovering = [900, 1000, 1800].into_iter();
        assert!(state
            .admit_with_sensor("OCR", Engine::Ocr, || recovering.next(), Duration::ZERO)
            .is_ok());
    }

    #[test]
    fn rotation_keeps_last_two_segments() {
        let dir =
            std::env::temp_dir().join(format!("miko-rotation-{}-{}", std::process::id(), now()));
        for i in 1..=3 {
            append(&dir, &json!(i), 2).unwrap();
        }
        assert_eq!(fs::read_to_string(dir.join("gpu.jsonl")).unwrap(), "3\n");
        assert_eq!(
            fs::read_to_string(dir.join("gpu.previous.jsonl")).unwrap(),
            "2\n"
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
