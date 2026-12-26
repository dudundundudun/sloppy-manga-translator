//! Job state and bounded event history shared by SSE and polling.
use crate::AppState;
use miko_core::FolderJobState;
use serde_json::{json, Value};
use std::{sync::atomic::Ordering as AtomicOrd, time::UNIX_EPOCH};

#[cfg(not(windows))]
use crate::folder_job::unix_ts_now;
const MAX_JOB_LOGS: usize = 80;

pub(crate) fn reset_flags(state: &AppState) {
    state.folder_stop_flag.store(false, AtomicOrd::SeqCst);
    state.folder_pause_flag.store(false, AtomicOrd::SeqCst);
    state
        .folder_pause_after_page
        .store(false, AtomicOrd::SeqCst);
}
pub(crate) fn next_run_id() -> String {
    format!(
        "rs_{}",
        std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    )
}

pub fn push_folder_state(state: &AppState, mutator: impl FnOnce(&mut FolderJobState)) {
    let progress;
    let mut new_log_entries: Vec<String> = Vec::new();
    {
        let mut job = state.folder_job.write().unwrap_or_else(|e| e.into_inner());
        let prev_len = job.logs.len();
        let before = job.done;
        mutator(&mut job);
        progress = if job.done > before {
            job.live["run_id"]
                .as_str()
                .map(|id| (id.to_owned(), job.done))
        } else {
            None
        };
        job.sequence = job.sequence.wrapping_add(1);
        if job.logs.len() > prev_len {
            new_log_entries.extend(job.logs[prev_len..].iter().cloned());
        }
        job.current = job.done;
        if job.source_dir.is_empty() && !job.folder_path.is_empty() {
            job.source_dir = job.folder_path.clone();
        }
        if job.logs.len() > MAX_JOB_LOGS {
            let drain_n = job.logs.len() - MAX_JOB_LOGS;
            job.logs.drain(0..drain_n);
        }
    }
    if let Some((id, done)) = progress {
        if let Err(e) = state.db.update_folder_progress(&id, done) {
            tracing::warn!("Не сохранён счётчик главы: {e}");
        }
    }
    for entry in new_log_entries {
        state.append_file_log(&entry);
    }
    state
        .folder_tx
        .send_modify(|seq| *seq = seq.wrapping_add(1));
}

fn time_hms_str() -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTime {
            w_year: u16,
            w_month: u16,
            w_day_of_week: u16,
            w_day: u16,
            w_hour: u16,
            w_minute: u16,
            w_second: u16,
            w_milliseconds: u16,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLocalTime(lp_system_time: *mut SystemTime);
        }
        let mut st = std::mem::MaybeUninit::<SystemTime>::uninit();
        unsafe { GetLocalTime(st.as_mut_ptr()) };
        let st = unsafe { st.assume_init() };
        format!("{:02}:{:02}:{:02}", st.w_hour, st.w_minute, st.w_second)
    }
    #[cfg(not(windows))]
    {
        let s = unix_ts_now().rem_euclid(86_400);
        let h = s / 3600;
        let m = (s % 3600) / 60;
        let sec = s % 60;
        format!("{h:02}:{m:02}:{sec:02}")
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_live_event_obj(
    live: &mut Value,
    run_id: &str,
    stage: &str,
    stage_label: &str,
    model: &str,
    step_elapsed_sec: u64,
    expected_keys: usize,
    received_keys: usize,
    cloud_only: bool,
    event_text: Option<&str>,
) {
    let prev_batch_index = live.get("batch_index").cloned();
    let prev_batches_total = live.get("batches_total").cloned();
    let prev_analysis = live.get("analysis_summary").cloned();
    let prev_pause_batch = live.get("pause_after_batch").cloned();
    let prev_nsfw_mode = live.get("nsfw_mode").cloned();
    let prev_local_locked = live.get("local_only_locked").cloned();
    let prev_pause_req = live.get("pause_requested").cloned();
    let prev_stop_req = live.get("stop_requested").cloned();

    let mut events = live
        .get("events")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if let Some(txt) = event_text {
        events.push(json!({
            "time_str": time_hms_str(),
            "text": txt,
        }));
        if events.len() > 60 {
            let d = events.len() - 60;
            events.drain(0..d);
        }
    }
    *live = json!({
        "run_id": run_id,
        "stage": stage,
        "stage_label": stage_label,
        "model": model,
        "batch_index": prev_batch_index.unwrap_or_else(|| json!(1)),
        "batches_total": prev_batches_total.unwrap_or_else(|| json!(1)),
        "step_elapsed_sec": step_elapsed_sec,
        "expected_keys": expected_keys,
        "received_keys": received_keys,
        "cloud_only": cloud_only,
        "events": events,
    });
    if let Some(obj) = live.as_object_mut() {
        if let Some(v) = prev_analysis {
            obj.insert("analysis_summary".into(), v);
        }
        if let Some(v) = prev_pause_batch {
            obj.insert("pause_after_batch".into(), v);
        }
        if let Some(v) = prev_nsfw_mode {
            obj.insert("nsfw_mode".into(), v);
        }
        if let Some(v) = prev_local_locked {
            obj.insert("local_only_locked".into(), v);
        }
        if let Some(v) = prev_pause_req {
            obj.insert("pause_requested".into(), v);
        }
        if let Some(v) = prev_stop_req {
            obj.insert("stop_requested".into(), v);
        }
    }
}

pub(crate) fn push_live_event_only(state: &AppState, run_id: &str, ev_txt: &str) {
    push_folder_state(state, |j| {
        let same_run = matches!(j.status.as_str(), "running" | "stopping")
            && j.live.get("run_id").and_then(|v| v.as_str()) == Some(run_id);
        if same_run {
            if let Some(arr) = j.live.get_mut("events").and_then(|v| v.as_array_mut()) {
                arr.push(json!({
                    "time_str": time_hms_str(),
                    "text": ev_txt,
                }));
                if arr.len() > 60 {
                    let d = arr.len() - 60;
                    arr.drain(0..d);
                }
            }
        }
    });
}
