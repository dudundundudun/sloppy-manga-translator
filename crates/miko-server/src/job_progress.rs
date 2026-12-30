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
    let prev_ch_phrases_total = live.get("chapter_phrases_total").cloned();
    let prev_ch_phrases_done = live.get("chapter_phrases_done").cloned();
    let prev_drafted_pages = live.get("drafted_pages").cloned();
    let prev_drafted_files = live.get("drafted_files").cloned();
    let prev_render_deferred = live.get("render_deferred").cloned();
    let prev_progress_pct = live.get("progress_pct").cloned();
    let prev_eta_sec = live.get("eta_sec").cloned();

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
        if let Some(v) = prev_ch_phrases_total {
            obj.insert("chapter_phrases_total".into(), v);
        }
        if let Some(v) = prev_ch_phrases_done {
            obj.insert("chapter_phrases_done".into(), v);
        }
        if let Some(v) = prev_drafted_pages {
            obj.insert("drafted_pages".into(), v);
        }
        if let Some(v) = prev_drafted_files {
            obj.insert("drafted_files".into(), v);
        }
        if let Some(v) = prev_render_deferred {
            obj.insert("render_deferred".into(), v);
        }
        if let Some(v) = prev_progress_pct {
            obj.insert("progress_pct".into(), v);
        }
        if let Some(v) = prev_eta_sec {
            obj.insert("eta_sec".into(), v);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrackerStage {
    Prepass,
    Pass0,
    Llm,
    Render,
    Done,
}

/// Tracks chapter-wide progress across prepass OCR, batched LLM translation
/// (including deferred rendering), and final page rendering to compute honest
/// overall percentage and remaining-time (ETA) estimates.
#[derive(Debug, Clone)]
pub(crate) struct ChapterProgressTracker {
    pub total_pages: usize,
    pub skipped_pages: usize,
    pub ocr_done: usize,
    pub chapter_phrases_total: usize,
    pub prev_batches_phrases_done: usize,
    pub cur_batch_phrases_total: usize,
    pub cur_batch_phrases_done: usize,
    pub measured_llm_phrases: usize,
    pub measured_llm_ms: u64,
    pub last_llm_checkpoint_ms: Option<u64>,
    pub drafted_files: Vec<String>,
    pub render_pass_total: usize,
    pub render_pass_done: usize,
    pub render_pass_started_ms: Option<u64>,
    pub stage: TrackerStage,
    pub two_phase: bool,
    pub batches_total: usize,
    pub batches_completed: usize,
}

impl ChapterProgressTracker {
    pub(crate) fn new(total_pages: usize, two_phase: bool) -> Self {
        Self {
            total_pages,
            skipped_pages: 0,
            ocr_done: 0,
            chapter_phrases_total: 0,
            prev_batches_phrases_done: 0,
            cur_batch_phrases_total: 0,
            cur_batch_phrases_done: 0,
            measured_llm_phrases: 0,
            measured_llm_ms: 0,
            last_llm_checkpoint_ms: None,
            drafted_files: Vec::new(),
            render_pass_total: 0,
            render_pass_done: 0,
            render_pass_started_ms: None,
            stage: if two_phase {
                TrackerStage::Prepass
            } else {
                TrackerStage::Llm
            },
            two_phase,
            batches_total: 1,
            batches_completed: 0,
        }
    }

    pub(crate) fn record_skipped_page(&mut self) {
        self.skipped_pages += 1;
        self.ocr_done += 1;
    }

    pub(crate) fn record_prepass_page(&mut self, translatable_phrases: usize) {
        self.ocr_done += 1;
        self.chapter_phrases_total += translatable_phrases;
    }

    pub(crate) fn enter_pass0(&mut self) {
        self.stage = TrackerStage::Pass0;
    }

    pub(crate) fn set_batches_total(&mut self, batches_total: usize) {
        self.batches_total = batches_total.max(1);
    }

    pub(crate) fn start_llm_batch(
        &mut self,
        uncached_phrases: usize,
        cached_phrases: usize,
        now_ms: u64,
    ) {
        self.stage = TrackerStage::Llm;
        if !self.two_phase {
            self.chapter_phrases_total += uncached_phrases + cached_phrases;
        }
        self.prev_batches_phrases_done += cached_phrases;
        self.cur_batch_phrases_total = uncached_phrases;
        self.cur_batch_phrases_done = 0;
        let min_total = self.prev_batches_phrases_done + uncached_phrases;
        if self.chapter_phrases_total < min_total {
            self.chapter_phrases_total = min_total;
        }
        self.last_llm_checkpoint_ms = if uncached_phrases > 0 {
            Some(now_ms)
        } else {
            None
        };
    }

    pub(crate) fn on_llm_progress(
        &mut self,
        completed_phrases: usize,
        total_phrases: usize,
        now_ms: u64,
    ) {
        self.stage = TrackerStage::Llm;
        let cap = total_phrases.max(self.cur_batch_phrases_total);
        let clamped = completed_phrases.min(cap);
        if clamped > self.cur_batch_phrases_done {
            let delta = clamped - self.cur_batch_phrases_done;
            if let Some(prev_ms) = self.last_llm_checkpoint_ms {
                self.measured_llm_ms += now_ms.saturating_sub(prev_ms);
            }
            self.measured_llm_phrases += delta;
            self.cur_batch_phrases_done = clamped;
            self.last_llm_checkpoint_ms = Some(now_ms);
        }
    }

    pub(crate) fn finish_llm_batch(&mut self, now_ms: u64) {
        let tail = self
            .cur_batch_phrases_total
            .saturating_sub(self.cur_batch_phrases_done);
        if tail > 0 {
            if let Some(prev_ms) = self.last_llm_checkpoint_ms {
                self.measured_llm_ms += now_ms.saturating_sub(prev_ms);
            }
            self.measured_llm_phrases += tail;
        }
        self.prev_batches_phrases_done += self.cur_batch_phrases_total;
        self.cur_batch_phrases_total = 0;
        self.cur_batch_phrases_done = 0;
        self.last_llm_checkpoint_ms = None;
        self.batches_completed += 1;
    }

    pub(crate) fn add_drafted_pages<I>(&mut self, files: I)
    where
        I: IntoIterator<Item = String>,
    {
        for f in files {
            if !self.drafted_files.contains(&f) {
                self.drafted_files.push(f);
            }
        }
    }

    pub(crate) fn start_render_pass(&mut self, pages_in_pass: usize, now_ms: u64) {
        self.stage = TrackerStage::Render;
        self.render_pass_total = pages_in_pass;
        self.render_pass_done = 0;
        self.render_pass_started_ms = Some(now_ms);
    }

    pub(crate) fn record_rendered_page(&mut self, fname: &str, now_ms: u64) {
        self.drafted_files.retain(|f| f != fname);
        self.render_pass_done += 1;
        if self.render_pass_started_ms.is_none() {
            self.render_pass_started_ms = Some(now_ms);
        }
    }

    pub(crate) fn mark_done(&mut self) {
        self.stage = TrackerStage::Done;
        self.drafted_files.clear();
        self.last_llm_checkpoint_ms = None;
    }

    pub(crate) fn chapter_phrases_done(&self) -> usize {
        (self.prev_batches_phrases_done + self.cur_batch_phrases_done)
            .min(self.chapter_phrases_total)
    }

    pub(crate) fn progress_pct(&self, done_pages: usize) -> u8 {
        if self.stage == TrackerStage::Done
            || (self.total_pages > 0 && done_pages >= self.total_pages)
        {
            return 100;
        }
        let total_p = self.total_pages.max(1) as f64;
        let done_ratio = (done_pages as f64 / total_p).clamp(0.0, 1.0);
        if self.two_phase {
            match self.stage {
                TrackerStage::Prepass => {
                    ((self.ocr_done as f64 / total_p).clamp(0.0, 1.0) * 12.0).round() as u8
                }
                TrackerStage::Pass0 => 13,
                TrackerStage::Llm => {
                    let phrase_frac = if self.chapter_phrases_total > 0 {
                        self.chapter_phrases_done() as f64 / self.chapter_phrases_total as f64
                    } else if self.batches_total > 0 {
                        self.batches_completed as f64 / self.batches_total as f64
                    } else {
                        0.0
                    };
                    (15.0 + phrase_frac.clamp(0.0, 1.0) * 70.0).round() as u8
                }
                TrackerStage::Render => {
                    let r_frac = if self.render_pass_total > 0 {
                        (self.render_pass_done as f64 / self.render_pass_total as f64)
                            .clamp(0.0, 1.0)
                    } else {
                        done_ratio
                    };
                    (85.0 + r_frac * 15.0).round().min(99.0) as u8
                }
                TrackerStage::Done => 100,
            }
        } else {
            let b_tot = self.batches_total.max(1) as f64;
            let within_b = if self.cur_batch_phrases_total > 0 {
                self.cur_batch_phrases_done as f64 / self.cur_batch_phrases_total as f64
            } else {
                0.0
            };
            let frac = ((self.batches_completed as f64 + within_b * 0.85) / b_tot)
                .max(done_ratio)
                .clamp(0.0, 0.99);
            (frac * 100.0).round() as u8
        }
    }

    pub(crate) fn eta_sec(&self, done_pages: usize, now_ms: u64) -> Option<u64> {
        match self.stage {
            TrackerStage::Done | TrackerStage::Prepass | TrackerStage::Pass0 => None,
            TrackerStage::Render => {
                let rem_pages = self
                    .render_pass_total
                    .saturating_sub(self.render_pass_done);
                if rem_pages == 0 {
                    return Some(0);
                }
                if self.render_pass_done > 0 {
                    if let Some(start_ms) = self.render_pass_started_ms {
                        let el_ms = now_ms.saturating_sub(start_ms).max(200);
                        let ms_per_page = el_ms as f64 / self.render_pass_done as f64;
                        return Some(((rem_pages as f64 * ms_per_page) / 1000.0).ceil() as u64);
                    }
                }
                Some(((rem_pages as f64) * 1.5).ceil() as u64)
            }
            TrackerStage::Llm => {
                if self.measured_llm_phrases == 0 || self.measured_llm_ms == 0 {
                    return None;
                }
                let ms_per_phrase = self.measured_llm_ms as f64 / self.measured_llm_phrases as f64;
                let rem_phrases = self
                    .chapter_phrases_total
                    .saturating_sub(self.chapter_phrases_done());
                let est_llm_ms = (rem_phrases as f64) * ms_per_phrase;
                let in_flight_ms = self
                    .last_llm_checkpoint_ms
                    .map(|s| now_ms.saturating_sub(s))
                    .unwrap_or(0) as f64;
                let adj_llm_ms = if rem_phrases > 0 {
                    (est_llm_ms - in_flight_ms).max((est_llm_ms * 0.12).max(10_000.0))
                } else {
                    0.0
                };
                let rem_render_pages = self.total_pages.saturating_sub(done_pages);
                let est_render_ms = (rem_render_pages as f64) * 1500.0;
                Some(((adj_llm_ms + est_render_ms) / 1000.0).ceil() as u64)
            }
        }
    }

    pub(crate) fn apply_to_live(&self, live: &mut Value, done_pages: usize, now_ms: u64) {
        if let Some(obj) = live.as_object_mut() {
            obj.insert(
                "chapter_phrases_total".into(),
                json!(self.chapter_phrases_total),
            );
            obj.insert(
                "chapter_phrases_done".into(),
                json!(self.chapter_phrases_done()),
            );
            obj.insert("drafted_pages".into(), json!(self.drafted_files.len()));
            obj.insert("drafted_files".into(), json!(self.drafted_files));
            obj.insert("render_deferred".into(), json!(!self.drafted_files.is_empty()));
            obj.insert("progress_pct".into(), json!(self.progress_pct(done_pages)));
            obj.insert("eta_sec".into(), json!(self.eta_sec(done_pages, now_ms)));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_reports_honest_progress_and_eta_for_deferred_batches() {
        let mut t = ChapterProgressTracker::new(50, true);
        for _ in 0..50 {
            t.record_prepass_page(12);
        }
        assert_eq!(t.chapter_phrases_total, 600);
        assert_eq!(t.progress_pct(0), 12);
        assert_eq!(t.eta_sec(0, 30_000), None);

        t.set_batches_total(3);
        t.start_llm_batch(200, 0, 60_000);
        assert_eq!(t.eta_sec(0, 120_000), None);

        // Chunk 1 of batch 1 finishes: 100 phrases in 500s -> 5s/phrase
        t.on_llm_progress(100, 200, 560_000);
        assert_eq!(t.chapter_phrases_done(), 100);
        assert!(t.progress_pct(0) >= 26 && t.progress_pct(0) <= 27);
        // 500 remaining phrases * 5s = 2500s + 50 pages * 1.5s = 75s -> 2575s
        assert_eq!(t.eta_sec(0, 560_000), Some(2575));

        // 100s into next chunk -> ETA smoothly ticks down by 100s
        assert_eq!(t.eta_sec(0, 660_000), Some(2475));

        t.finish_llm_batch(1_060_000);
        t.add_drafted_pages((1..=20).map(|i| format!("{i:02}.webp")));
        assert_eq!(t.drafted_files.len(), 20);
        assert_eq!(t.chapter_phrases_done(), 200);
        assert!(t.progress_pct(0) >= 38);

        t.start_render_pass(50, 3_000_000);
        assert_eq!(t.eta_sec(0, 3_000_000), Some(75));
        t.record_rendered_page("01.webp", 3_002_000);
        assert_eq!(t.drafted_files.len(), 19);
        assert_eq!(t.eta_sec(1, 3_002_000), Some(98));
    }
}
