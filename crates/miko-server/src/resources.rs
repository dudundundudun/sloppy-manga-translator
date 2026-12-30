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
    // The in-memory panel can show the model and operation. Keep paths,
    // display names and free-form labels out of persistent telemetry.
    let mut counters = sample.clone();
    if let Some(object) = counters.as_object_mut() {
        object.remove("model");
        object.remove("operation");
        object.remove("action");
    }
    let mut line = serde_json::to_vec(&counters)?;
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

pub(crate) fn classify_error(line: &str) -> Option<&'static str> {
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

#[derive(Default, serde::Serialize)]
pub(crate) struct ChapterMemory {
    min_vram_mib: Option<u64>,
    min_ram_mib: Option<u64>,
    samples: u64,
    critical_samples: u64,
    below_target: u64,
    starts: u64,
    adjustments: u64,
}

impl ChapterMemory {
    fn observe(&mut self, s: &gpu::Sample, target: u32) {
        if let Some(m) = s.free_mib {
            self.samples += 1;
            self.min_vram_mib = Some(m.min(self.min_vram_mib.unwrap_or(m)));
            self.critical_samples += u64::from(m < 1024);
            self.below_target += u64::from(m < u64::from(target));
        }
        if let Some((total, used)) = s.ram_total_mib.zip(s.ram_used_mib) {
            let m = total.saturating_sub(used);
            self.min_ram_mib = Some(m.min(self.min_ram_mib.unwrap_or(m)));
        }
    }
}
impl AppState {
    pub(crate) fn begin_memory_report(&self) {
        let loads = self.translator.llamacpp().load_stats();
        *self
            .chapter_memory
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = ChapterMemory {
            starts: loads.starts,
            adjustments: loads.adjustments,
            ..Default::default()
        };
    }

    pub(crate) fn finish_memory_report(&self) -> Value {
        let loads = self.translator.llamacpp().load_stats();
        let mut result = std::mem::take(
            &mut *self
                .chapter_memory
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        result.starts = loads.starts.saturating_sub(result.starts);
        result.adjustments = loads.adjustments.saturating_sub(result.adjustments);
        json!(result)
    }
}

fn record(state: &AppState) -> Value {
    let gpu = gpu::sample();
    let manager = state.translator.llamacpp();
    let device = manager.device_status();
    let model = manager.loaded_model();
    let job = state.folder_job.read().unwrap_or_else(|e| e.into_inner());
    let active = matches!(job.status.as_str(), "starting" | "running" | "stopping");
    if active {
        state
            .chapter_memory
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .observe(&gpu, manager.reserve_mib());
    }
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
        "error":error,"reserve_mib":manager.reserve_mib(), "loads":manager.load_stats(),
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
    pub(crate) fn bind_onnx_release(&self) {
        self.translator
            .llamacpp()
            .bind_journal(self.db.operations.clone());
        // Capture the engines weakly. Never retain AppState through its translator.
        let ocr = Arc::downgrade(&self.ocr_engine);
        let cleaner = Arc::downgrade(&self.cleaner_engine);
        let censor = Arc::downgrade(&self.censor_detector);
        let event = self.memory_event.clone();
        self.translator.llamacpp().set_onnx_release(move || {
            let ocr = ocr
                .upgrade()
                .and_then(|g| g.lock().unwrap_or_else(|e| e.into_inner()).take());
            let cleaner = cleaner
                .upgrade()
                .and_then(|g| g.lock().unwrap_or_else(|e| e.into_inner()).take());
            let censor = censor
                .upgrade()
                .and_then(|g| g.lock().unwrap_or_else(|e| e.into_inner()).take());
            if ocr.is_none() && cleaner.is_none() && censor.is_none() {
                return false;
            }
            miko_ort::drop_on_onnx_thread((ocr, cleaner, censor));
            *event.lock().unwrap_or_else(|e| e.into_inner()) =
                Some("Перед запуском llama.cpp освобождена память OCR и очистки");
            true
        });
    }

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
        let lease = manager.admit_blocking(label)?;
        let switching = manager.loaded_model().is_some();
        let mut host_tight = false;
        if switching {
            let sample = gpu::sample();
            if sample.device_id.is_none()
                || sample.free_mib.is_none()
                || sample.host_free().is_none()
                || sample.commit_free_mib.is_none()
            {
                return Err(miko_translator::llamacpp::admission::NO_SENSOR.into());
            }
            host_tight = sample.host_free().is_some_and(|m| m < 1536)
                || sample.commit_free_mib.is_some_and(|m| m < 1536);
        }
        let mut pressure = gpu::pressure(read());
        if host_tight
            || matches!(
                pressure,
                Pressure::Limited | Pressure::Low | Pressure::Critical
            )
        {
            let dropped_ocr = if engine != Engine::Ocr {
                self.ocr_engine
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
            } else {
                None
            };
            let dropped_cleaner = if engine != Engine::Cleaner {
                self.cleaner_engine
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
            } else {
                None
            };
            let dropped_censor = if engine != Engine::Cleaner {
                self.censor_detector
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .take()
            } else {
                None
            };
            if dropped_ocr.is_some() || dropped_cleaner.is_some() || dropped_censor.is_some() {
                miko_ort::drop_on_onnx_thread((dropped_ocr, dropped_cleaner, dropped_censor));
                self.note_pressure("Освобождена память неактивного движка ONNX");
                pressure = gpu::pressure(read());
            }
        }
        if (host_tight || matches!(pressure, Pressure::Low | Pressure::Critical))
            && manager.unload_for_onnx(&lease)
        {
            self.note_pressure("Перед обработкой изображения выгружена локальная модель");
            if !delay.is_zero() {
                thread::sleep(delay);
            }
            pressure = gpu::pressure(read());
        }
        if switching {
            let after = gpu::sample();
            if after.device_id.is_none()
                || after.commit_free_mib.is_none_or(|m| m < 1536)
                || after.host_free().is_none_or(|m| m < 1536)
                || pressure == Pressure::Unknown
            {
                return Err(miko_translator::llamacpp::admission::NO_SENSOR.into());
            }
        }
        if pressure == Pressure::Critical {
            self.note_pressure("Ожидание свободной видеопамяти");
            for _ in 0..12 {
                thread::sleep(delay);
                if matches!(read(), Some(1024..)) {
                    return Ok(lease);
                }
            }
            self.note_pressure(gpu::LOW_MEMORY);
            return Err(gpu::LOW_MEMORY.into());
        }
        Ok(lease)
    }

    /// Выполняет операцию с OCR-движком под общей блокировкой устройства `admit_onnx`
    /// и строго на едином постоянном потоке `miko-onnx-worker` (без утечек cuDNN-хендлов).
    pub(crate) fn with_ocr_engine<T, F>(&self, label: &str, f: F) -> Result<T, String>
    where
        F: FnOnce(&mut miko_ocr::RustOcrEngine) -> Result<T, String> + Send + 'static,
        T: Send + 'static,
    {
        let device = self.admit_onnx(label, Engine::Ocr)?;
        let work = device.start(
            miko_core::storage::operations::Resource::Onnx,
            std::process::id(),
        )?;
        let ocr_mutex = self.ocr_engine.clone();
        let base_dir = self.base_dir.clone();
        let result = miko_ort::run_on_onnx_thread(move || {
            let mut guard = ocr_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let eng =
                    miko_ocr::RustOcrEngine::load(&base_dir, true).map_err(|e| e.to_string())?;
                *guard = Some(eng);
            }
            f(guard.as_mut().expect("ocr engine initialized"))
        });
        if result
            .as_ref()
            .is_err_and(|msg| miko_translator::llamacpp::admission::is_oom(msg))
        {
            self.release_after_oom(&device);
        }
        finish_onnx(work, result)
    }

    /// Выполняет операцию с движком очистки под общей блокировкой устройства `admit_onnx`
    /// и строго на едином постоянном потоке `miko-onnx-worker`.
    pub(crate) fn with_cleaner_engine<T, F>(&self, label: &str, f: F) -> Result<T, String>
    where
        F: FnOnce(&mut miko_cleaner::RustCleanerEngine) -> Result<T, String> + Send + 'static,
        T: Send + 'static,
    {
        let device = self.admit_onnx(label, Engine::Cleaner)?;
        let work = device.start(
            miko_core::storage::operations::Resource::Onnx,
            std::process::id(),
        )?;
        let cleaner_mutex = self.cleaner_engine.clone();
        let base_dir = self.base_dir.clone();
        let result = miko_ort::run_on_onnx_thread(move || {
            let mut guard = cleaner_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(miko_cleaner::RustCleanerEngine::load(&base_dir, true));
            }
            f(guard.as_mut().expect("cleaner engine initialized"))
        });
        if result
            .as_ref()
            .is_err_and(|msg| miko_translator::llamacpp::admission::is_oom(msg))
        {
            self.release_after_oom(&device);
        }
        finish_onnx(work, result)
    }

    pub(crate) fn has_neural_censor_detector(&self) -> bool {
        let model_path = self.base_dir.join("models/onnx/censor_seg_yolo11m.onnx");
        model_path.is_file() && self.get_ort_inventory().ort_dylib_path.is_some()
    }

    pub(crate) fn censor_detector_ep(&self) -> Option<String> {
        self.censor_detector
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|d| format!("{:?}", d.ep)))
    }

    /// Runs optional YOLOv11m-seg 2D censorship detector under `admit_onnx` on `miko-onnx-worker`.
    pub(crate) fn detect_neural_censors(
        &self,
        img: image::RgbImage,
    ) -> Result<Vec<miko_cleaner::CensorSegRegion>, String> {
        let model_path = self.base_dir.join("models/onnx/censor_seg_yolo11m.onnx");
        if !model_path.is_file() || self.get_ort_inventory().ort_dylib_path.is_none() {
            return Err("Детектор цензуры недоступен".to_string());
        }
        let device = self.admit_onnx("Поиск цензуры (YOLO11-seg)", Engine::Cleaner)?;
        let work = device.start(
            miko_core::storage::operations::Resource::Onnx,
            std::process::id(),
        )?;
        let det_mutex = self.censor_detector.clone();
        let result = miko_ort::run_on_onnx_thread(move || {
            let mut guard = det_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let det = miko_cleaner::CensorSegDetector::load(&model_path, true)
                    .map_err(|e| e.to_string())?;
                *guard = Some(det);
            }
            guard
                .as_mut()
                .expect("censor detector initialized")
                .detect(&img)
                .map_err(|e| e.to_string())
        });
        if result
            .as_ref()
            .is_err_and(|msg| miko_translator::llamacpp::admission::is_oom(msg))
        {
            self.release_after_oom(&device);
        }
        finish_onnx(work, result)
    }

    fn release_after_oom(&self, device: &DeviceLease<'_>) {
        self.translator.llamacpp().release_onnx_locked(device);
        thread::sleep(Duration::from_millis(250));
        self.note_pressure(if gpu::pressure(gpu::free_mib()) == Pressure::Critical {
            gpu::LOW_MEMORY
        } else {
            "Освобождены движки ONNX. Уменьшите размер изображения перед повтором."
        });
    }
}

pub(crate) fn finish_onnx<T>(
    work: miko_translator::llamacpp::admission::Work<'_>,
    result: Result<T, String>,
) -> Result<T, String> {
    use miko_core::storage::operations::Outcome;
    work.finish(match &result {
        Ok(_) => Outcome::Done,
        Err(msg) if miko_translator::llamacpp::admission::is_oom(msg) => Outcome::Oom,
        Err(_) => Outcome::Failed,
    })?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn hybrid_second_batch_releases_cleaner_even_before_pressure() {
        let state = AppState::init_in_memory(std::env::temp_dir()).unwrap();
        let manager = state.translator.llamacpp().clone();
        let lease = manager.acquire_device("Глава · перевод").await;
        *state.cleaner_engine.lock().unwrap() = Some(miko_cleaner::RustCleanerEngine::new_cv_only(
            state.base_dir.clone(),
        ));
        assert!(manager.release_onnx_locked(&lease));
        assert!(state.cleaner_engine.lock().unwrap().is_none());
        assert!(!manager.release_onnx_locked(&lease));
        let weak = Arc::downgrade(&state);
        drop(state);
        assert!(weak.upgrade().is_none());
        assert!(!manager.release_onnx_locked(&lease));
    }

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
        let sample = json!({"operation":"PRIVATE_TASK","model":"PRIVATE_FILE","action":"PRIVATE_LABEL","queue":1});
        append(&dir, &sample, SEGMENT_BYTES).unwrap();
        let saved = fs::read_to_string(dir.join("gpu.jsonl")).unwrap();
        assert!(!saved.contains("PRIVATE"));
        assert!(saved.contains("queue"));
        assert_eq!(sample["model"], "PRIVATE_FILE");
        fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn memory_report_counts_only_available_sensors() {
    let mut report = ChapterMemory::default();
    report.observe(&gpu::Sample::default(), 2048);
    for free in [4096, 1024, 523] {
        report.observe(
            &gpu::Sample {
                free_mib: Some(free),
                ram_total_mib: Some(8192),
                ram_used_mib: Some(7647),
                ..Default::default()
            },
            2048,
        );
    }
    assert_eq!(
        (report.min_vram_mib, report.min_ram_mib),
        (Some(523), Some(545))
    );
    assert_eq!(
        (report.samples, report.below_target, report.critical_samples),
        (3, 2, 1)
    );
}
