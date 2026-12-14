use crate::page_store as store;
pub use crate::page_store::save_manifest;
use crate::AppState;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use miko_cleaner::{CleanOptions, RustCleanerEngine};
use miko_core::models::normalize_clean_bbox;
use miko_core::security::reject_unc_path;
use miko_core::{FolderJobState, TextBlock};
use miko_ocr::{OcrOptions, RustOcrEngine};
use miko_renderer::RenderOptions;
use miko_translator::{
    builtin_canon_en, builtin_fandom_db, extract_series_hint_from_path, is_explicit_nsfw_line,
    kana_to_romaji, merge_glossaries, merge_overrides, strip_model_prefix, ChapterAnalysis, QaMode,
    TranslateBatchRequest, TranslateRunControl,
};
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrd};
use std::sync::Arc;
use std::time::{Instant, UNIX_EPOCH};

const MAX_JOB_LOGS: usize = 80;

#[derive(Clone)]
struct PrePage {
    revision: u64,
    source_stamp: Value,
    global_idx: usize,
    fname: String,
    img_path: PathBuf,
    dest_path: PathBuf,
    blocks: Vec<TextBlock>,
    t_page: Instant,
    from_saved_manifest: bool,
}

pub(crate) fn local_review_enabled(cfg: &miko_core::AppConfig, model: &str, lang: &str) -> bool {
    matches!(
        cfg.pipeline_mode.as_str(),
        "ultra" | "accuracy" | "hq" | "max" | "high"
    ) && matches!(cfg.ultra_proofread_mode.as_str(), "full" | "selective")
        && matches!(strip_model_prefix(model).0, Some("llamacpp" | "ollama"))
        && matches!(lang, "en" | "ru")
}

pub(crate) fn review_candidate(block: &TextBlock, full: bool) -> bool {
    let draft = block.translated_text.trim();
    let src = block.original_text.trim();
    !block.is_deleted
        && !draft.is_empty()
        && !src.is_empty()
        && (full
            || src.chars().count() <= 8
            || src.chars().count() >= 30
            || draft.chars().count() > 64
            || draft.split_whitespace().any(|word| {
                matches!(
                    word.trim_matches(|c: char| !c.is_alphabetic())
                        .to_lowercase()
                        .as_str(),
                    "he" | "she" | "her" | "him" | "they" | "он" | "она" | "его" | "её"
                )
            }))
}

pub(crate) fn page_thumbnail(rgb: &image::RgbImage) -> Option<String> {
    use base64::{engine::general_purpose::STANDARD, Engine};
    let scale = (896.0 / rgb.width() as f64)
        .min(1152.0 / rgb.height() as f64)
        .min(1.0);
    let image = image::imageops::thumbnail(
        rgb,
        ((rgb.width() as f64 * scale) as u32).max(1),
        ((rgb.height() as f64 * scale) as u32).max(1),
    );
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 82)
        .encode_image(&image)
        .ok()?;
    Some(STANDARD.encode(jpeg))
}

#[allow(clippy::too_many_arguments)]
async fn review_batch(
    state: &AppState,
    run_id: &str,
    cfg: &miko_core::AppConfig,
    mut req: TranslateBatchRequest,
    pages: &[PrePage],
    slices: &[(usize, usize)],
    blocks: &mut [TextBlock],
    translated: &[usize],
    step_timer: (&AtomicU64, Instant),
) {
    let mut visual = cfg.use_image_context && req.model.starts_with("llamacpp::");
    let mut changed = 0;
    let mut reviewed = 0;
    let mut failed = 0;
    let mut images = 0;
    let mut skipped = false;
    let upcoming = std::mem::take(&mut req.lookahead_lines);
    let ctrl = TranslateRunControl::new(
        state.folder_stop_flag.clone(),
        state.folder_stop_notify.clone(),
    );
    let abort = state.folder_abort_step.notified();
    tokio::pin!(abort);
    abort.as_mut().enable();
    'pages: for (n, (page, &(start, len))) in pages.iter().zip(slices).enumerate() {
        if ctrl.is_cancelled() {
            break;
        }
        let mut thumbnail = None;
        let max_turns = (req.local_num_ctx as usize / 320).clamp(4, 24);
        for first in (start..start + len).step_by(max_turns) {
            let end = (first + max_turns).min(start + len);
            let editable: Vec<_> = (first..end)
                .map(|i| {
                    translated.binary_search(&i).is_ok()
                        && review_candidate(&blocks[i], cfg.ultra_proofread_mode == "full")
                })
                .collect();
            if editable.contains(&true) {
                step_timer
                    .0
                    .store(step_timer.1.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
                let label = format!(
                    "Вычитка · стр. {} · {}/{}",
                    page.global_idx + 1,
                    n + 1,
                    pages.len()
                );
                push_folder_state(state, |j| {
                    j.phase = "proofread".into();
                    j.message = label.clone();
                    j.current_file = page.fname.clone();
                    push_live_event_obj(
                        &mut j.live,
                        run_id,
                        "proofread",
                        &label,
                        &req.model,
                        0,
                        pages.len(),
                        n,
                        false,
                        Some(&label),
                    );
                });
                if visual && thumbnail.is_none() {
                    let path = page.img_path.clone();
                    thumbnail = tokio::task::spawn_blocking(move || {
                        page_thumbnail(&image::open(path).ok()?.into_rgb8())
                    })
                    .await
                    .ok()
                    .flatten();
                }
                req.lookahead_lines = blocks[end..]
                    .iter()
                    .filter(|b| !b.is_deleted && !b.original_text.trim().is_empty())
                    .map(|b| &b.original_text)
                    .chain(upcoming.iter())
                    .take(cfg.lookahead_lines.min(8) as usize)
                    .cloned()
                    .collect();
                let review = async {
                    let part = &mut blocks[first..end];
                    if let Some(jpeg) = thumbnail.as_deref().filter(|_| visual) {
                        match state
                            .translator
                            .proofread_local_page(&req, part, &editable, Some(jpeg))
                            .await
                        {
                            Ok(count) => {
                                images += 1;
                                return Ok(count);
                            }
                            Err(_) => {
                                visual = false;
                                push_folder_state(state, |j| {
                                    j.logs.push(
                                    "[Вычитка] Изображение недоступно. Проверьте mmproj. Продолжаю по тексту.".into())
                                });
                            }
                        }
                    }
                    state
                        .translator
                        .proofread_local_page(&req, part, &editable, None)
                        .await
                };
                tokio::select! {
                    _ = &mut abort => { skipped = true; break 'pages; }
                    result = ctrl.await_or_cancel(review) => match result {
                        Some(Ok(count)) => { reviewed += 1; changed += count; }
                        Some(Err(_)) => { failed += 1; }
                        None => break 'pages,
                    }
                }
            }
            for b in &blocks[first..end] {
                if !b.is_deleted && !b.translated_text.trim().is_empty() {
                    req.context_lines
                        .push(format!("{} => {}", b.original_text, b.translated_text));
                }
            }
            req.context_lines
                .drain(..req.context_lines.len().saturating_sub(12));
        }
    }
    let suffix = if skipped {
        " · остановлено пользователем"
    } else {
        ""
    };
    push_folder_state(state, |j| {
        j.logs.push(format!(
        "[Вычитка] Проверено фрагментов: {reviewed}, с изображением: {images}, исправлено реплик: {changed}, ошибок: {failed}{suffix}"
    ))
    });
}

struct TickerStopGuard(Arc<AtomicBool>);

impl Drop for TickerStopGuard {
    fn drop(&mut self) {
        self.0.store(false, AtomicOrd::SeqCst);
    }
}

#[inline]
fn is_supported_img(p: &Path) -> bool {
    p.extension().and_then(|s| s.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "bmp"
        )
    })
}

pub(crate) fn file_stamp_ns(p: &Path) -> i64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

fn unix_ts_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Естественное сравнение имён файлов (`2.png < 10.png`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let ba = a.as_bytes();
    let bb = b.as_bytes();
    let (mut ia, mut ib) = (0usize, 0usize);

    while ia < ba.len() && ib < bb.len() {
        let da = ba[ia].is_ascii_digit();
        let db = bb[ib].is_ascii_digit();
        if da && db {
            let za = ia;
            let zb = ib;
            while ia < ba.len() && ba[ia].is_ascii_digit() {
                ia += 1;
            }
            while ib < bb.len() && bb[ib].is_ascii_digit() {
                ib += 1;
            }
            let sa = std::str::from_utf8(&ba[za..ia])
                .unwrap_or("")
                .trim_start_matches('0');
            let sb = std::str::from_utf8(&bb[zb..ib])
                .unwrap_or("")
                .trim_start_matches('0');
            let cmp = sa.len().cmp(&sb.len()).then_with(|| sa.cmp(sb));
            if cmp != Ordering::Equal {
                return cmp;
            }
            // Если числовые значения равны (`02` vs `2`), короче = меньше по количеству ведущих нулей
            let raw_cmp = (ia - za).cmp(&(ib - zb));
            if raw_cmp != Ordering::Equal {
                return raw_cmp;
            }
        } else {
            let ca = ba[ia].to_ascii_lowercase();
            let cb = bb[ib].to_ascii_lowercase();
            if ca != cb {
                return ca.cmp(&cb);
            }
            ia += 1;
            ib += 1;
        }
    }
    ba.len().cmp(&bb.len())
}

pub fn collect_folder_images(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && is_supported_img(p)
                && !matches!(
                    p.file_name().and_then(|s| s.to_str()),
                    Some("mascot.png" | "mascot_fox.png" | "mascot_fox_sprites.png")
                )
        })
        .collect();
    files.sort_by(|a, b| {
        let na = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let nb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(na, nb)
    });
    files
}

/// Убирает суффикс вывода (`_RU`/`_EN`/`_ROMAJI`), если пользователь передал уже переведённую папку.
pub fn unwrap_source_folder(dir: &Path) -> PathBuf {
    let Some(name) = dir.file_name().and_then(|s| s.to_str()) else {
        return dir.to_path_buf();
    };
    for sfx in ["_ROMAJI", "_romaji", "_RU", "_ru", "_EN", "_en"] {
        if name.ends_with(sfx) && name.len() > sfx.len() {
            let stem = &name[..name.len() - sfx.len()];
            return dir.parent().unwrap_or(dir).join(stem);
        }
    }
    dir.to_path_buf()
}

pub fn output_dir_for_folder(source_dir: &Path, target_lang: &str) -> PathBuf {
    let base = unwrap_source_folder(source_dir);
    let name = base.file_name().and_then(|s| s.to_str()).unwrap_or("manga");
    let lang_up = match target_lang.trim().to_ascii_lowercase().as_str() {
        "en" => "EN",
        "romaji" => "ROMAJI",
        _ => "RU",
    };
    base.parent()
        .unwrap_or(&base)
        .join(format!("{name}_{lang_up}"))
}

pub fn manifest_path(output_dir: &Path) -> PathBuf {
    output_dir.join(".translation_state.json")
}

pub fn load_manifest(output_dir: &Path) -> Value {
    store::read(output_dir).unwrap_or_else(|e| {
        tracing::error!("{e}");
        json!({"load_error":e.to_string()})
    })
}

pub(crate) fn is_page_fully_translated_in_manifest(
    manifest: &Value,
    fname: &str,
    dest_path: &Path,
    target_lang: &str,
) -> bool {
    let page = &manifest["pages"][fname];
    if !dest_path.is_file()
        || page["needs_render"] == true
        || (!page["output_stamp"].is_null() && page["output_stamp"] != store::stamp(dest_path))
        || page["target_lang"]
            .as_str()
            .is_some_and(|l| !l.eq_ignore_ascii_case(target_lang))
        || (page["output_stamp"].is_null() && image::image_dimensions(dest_path).is_err())
    {
        return false;
    }
    let Some(blocks_arr) = manifest
        .get("pages")
        .and_then(|p| p.get(fname))
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("blocks"))
        .and_then(|v| v.as_array())
    else {
        return false;
    };
    let is_romaji = target_lang.trim().eq_ignore_ascii_case("romaji");
    for item in blocks_arr {
        if item.get("is_deleted").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        let orig = item
            .get("original_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if orig.is_empty()
            || is_romaji
            || miko_core::is_text_already_in_target_lang(orig, target_lang)
        {
            continue;
        }
        let tr = item
            .get("translated_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if tr.is_empty() {
            return false;
        }
    }
    true
}

fn compute_ocr_opts_sig(opts: &OcrOptions) -> String {
    let raw = format!(
        "free={}|mode={}|min={}|sfx={}|sighs={}|rtl={}",
        opts.detect_free_text,
        opts.text_filter_mode.trim().to_ascii_lowercase(),
        opts.min_text_length,
        opts.skip_sfx,
        opts.skip_sighs,
        opts.rtl
    );
    let digest = Sha256::digest(raw.as_bytes());
    hex::encode(digest)[..16].to_string()
}

pub(crate) fn needs_translation(b: &TextBlock, lang: &str) -> bool {
    !b.is_deleted
        && !b.original_text.trim().is_empty()
        && b.translated_text.trim().is_empty()
        && !lang.eq_ignore_ascii_case("romaji")
        && !miko_core::is_text_already_in_target_lang(b.original_text.trim(), lang)
}
fn reset_flags(state: &AppState) {
    state.folder_stop_flag.store(false, AtomicOrd::SeqCst);
    state.folder_pause_flag.store(false, AtomicOrd::SeqCst);
    state
        .folder_pause_after_page
        .store(false, AtomicOrd::SeqCst);
}
fn next_run_id() -> String {
    format!(
        "rs_{}",
        std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    )
}

pub fn push_folder_state(state: &AppState, mutator: impl FnOnce(&mut FolderJobState)) {
    let mut new_log_entries: Vec<String> = Vec::new();
    {
        let mut job = state.folder_job.write().unwrap_or_else(|e| e.into_inner());
        let prev_len = job.logs.len();
        mutator(&mut job);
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
    for entry in new_log_entries {
        state.append_file_log(&entry);
    }
    let next_seq = state.folder_tx.borrow().wrapping_add(1);
    let _ = state.folder_tx.send(next_seq);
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
fn push_live_event_obj(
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
    }
}

fn push_live_event_only(state: &AppState, run_id: &str, ev_txt: &str) {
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

/// Формирует диапазоны страниц для пачек так, чтобы не оставался крошечный «хвост»
/// на 1–5 страниц (например, 136 стр. при пачке 15 → 8×15 + 16, а не 9×15 + 1).
pub(crate) fn build_page_batch_ranges(total_len: usize, batch_sz: usize) -> Vec<(usize, usize)> {
    let sz = batch_sz.max(1);
    if total_len == 0 {
        return Vec::new();
    }
    if total_len <= sz {
        return vec![(0, total_len)];
    }
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < total_len {
        let end = (start + sz).min(total_len);
        ranges.push((start, end));
        start = end;
    }
    if ranges.len() >= 2 {
        let last_len = ranges[ranges.len() - 1].1 - ranges[ranges.len() - 1].0;
        let merge_threshold = (sz / 3).clamp(2, 6);
        let balance_threshold = (sz * 2) / 3;
        if last_len <= merge_threshold {
            let total_end = ranges.pop().unwrap().1;
            if let Some(prev) = ranges.last_mut() {
                prev.1 = total_end;
            }
        } else if last_len < balance_threshold {
            let last_end = ranges.pop().unwrap().1;
            let prev_start = ranges.pop().unwrap().0;
            let combined = last_end - prev_start;
            let mid = prev_start + combined.div_ceil(2);
            ranges.push((prev_start, mid));
            ranges.push((mid, last_end));
        }
    }
    ranges
}

#[derive(Debug, Clone)]
pub struct BatchFolderOptions {
    pub source_dir: PathBuf,
    pub output_dir: PathBuf,
    pub images: Vec<PathBuf>,
    pub target_lang: String,
    pub model_override: Option<String>,
    pub detect_free_text: bool,
    pub text_filter_mode: String,
    pub skip_existing: bool,
    pub force_retranslate: bool,
    pub uppercase: bool,
    pub min_font_size: i32,
    pub max_font_size: i32,
    pub mock_text: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchFolderReport {
    pub status: String,
    pub total: usize,
    pub processed: usize,
    pub skipped: usize,
    pub failed_files: Vec<String>,
    pub incomplete_files: Vec<String>,
    pub missing_blocks: usize,
    pub total_ms: u128,
    pub output_dir: String,
}

/// Полный пакетный проход по главе: `OCR -> Translator -> Cleaner -> Renderer -> .translation_state.json + SQLite`.
pub async fn process_chapter_folder_sync(
    state: Arc<AppState>,
    opts: BatchFolderOptions,
) -> Result<BatchFolderReport, String> {
    let _slot = state
        .folder_slot
        .clone()
        .try_lock_owned()
        .map_err(|_| "Перевод уже выполняется")?;
    reset_flags(&state);
    run_chapter(state, opts, next_run_id()).await
}

async fn run_chapter(
    state: Arc<AppState>,
    opts: BatchFolderOptions,
    run_id: String,
) -> Result<BatchFolderReport, String> {
    let t_batch = Instant::now();
    std::fs::create_dir_all(&opts.output_dir).map_err(|e| e.to_string())?;
    let _ = state.allowed_roots.register_root(&opts.source_dir);
    let _ = state.allowed_roots.register_root(&opts.output_dir);

    state.translator.reset_censorship_bypass();
    if let Ok(mut dyn_m) = state.folder_dynamic_model.write() {
        *dyn_m = opts
            .model_override
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
            .map(str::to_string);
    }

    let total = opts.images.len();
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let mut manifest = store::read(&opts.output_dir).map_err(|e| e.to_string())?;
    if opts.source_dir.canonicalize().ok() == opts.output_dir.canonicalize().ok() {
        return Err("Папка вывода совпадает с оригиналом".to_owned());
    }
    if manifest["target_lang"]
        .as_str()
        .is_some_and(|l| !l.eq_ignore_ascii_case(&opts.target_lang))
    {
        return Err("У папки результата другой язык перевода".to_owned());
    }
    manifest["source_dir"] = json!(opts.source_dir.to_string_lossy());
    manifest["target_lang"] = json!(opts.target_lang);

    let init_model = opts
        .model_override
        .clone()
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());
    let init_cloud_only = cfg.cloud_only_no_local_fallback;
    state.translator.llamacpp().set_vision_enabled(
        cfg.use_image_context && local_review_enabled(&cfg, &init_model, &opts.target_lang),
    );

    push_folder_state(&state, |j| {
        if state.folder_stop_flag.load(AtomicOrd::SeqCst) {
            return;
        }
        j.status = "running".to_string();
        j.total = total;
        j.done = 0;
        j.failed_files.clear();
        j.incomplete_files.clear();
        j.missing_blocks = 0;
        j.elapsed_sec = 0;
        j.current_file.clear();
        j.phase = "ocr".to_string();
        j.active_model = init_model.clone();
        j.folder_path = opts.source_dir.to_string_lossy().to_string();
        j.source_dir = opts.source_dir.to_string_lossy().to_string();
        j.output_dir = opts.output_dir.to_string_lossy().to_string();
        j.target_lang = opts.target_lang.clone();
        j.message = format!("Запуск перевода главы ({total} стр.)");
        if j.logs.is_empty() {
            j.logs.push(format!("Старт главы: {total} изображений"));
        }
        push_live_event_obj(
            &mut j.live,
            &run_id,
            "ocr",
            &format!("Старт главы ({total} стр.)"),
            &init_model,
            0,
            0,
            0,
            init_cloud_only,
            Some(&format!("Старт Rust-конвейера ({total} стр.)")),
        );
    });

    // Живой 1-секундный пульс времени, чтобы во время ожидания ИИ (15–35с) таймер в интерфейсе тикал каждую секунду
    let step_started_ms = Arc::new(AtomicU64::new(0));
    let ticker_alive = Arc::new(AtomicBool::new(true));
    let _ticker_guard = TickerStopGuard(ticker_alive.clone());
    {
        let st_tick = state.clone();
        let step_ms_tick = step_started_ms.clone();
        let alive_tick = ticker_alive.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(std::time::Duration::from_secs(1));
            iv.tick().await;
            while alive_tick.load(AtomicOrd::SeqCst) {
                iv.tick().await;
                if !alive_tick.load(AtomicOrd::SeqCst) {
                    break;
                }
                let is_run = st_tick.folder_job.read().is_ok_and(|j| {
                    matches!(j.status.as_str(), "starting" | "running" | "stopping")
                });
                if !is_run {
                    continue;
                }
                let total_ms_now = t_batch.elapsed().as_millis() as u64;
                let step_start = step_ms_tick.load(AtomicOrd::SeqCst);
                let step_sec = total_ms_now.saturating_sub(step_start) / 1000;
                let total_sec = total_ms_now / 1000;
                push_folder_state(&st_tick, |j| {
                    j.elapsed_sec = total_sec;
                    if let Some(obj) = j.live.as_object_mut() {
                        obj.insert("step_elapsed_sec".to_string(), json!(step_sec));
                    }
                });
            }
        });
    }

    let scope = format!(
        "folder:{}",
        opts.source_dir
            .to_string_lossy()
            .trim()
            .to_ascii_lowercase()
    );
    let global_g = state
        .db
        .load_glossary("global")
        .unwrap_or(cfg.glossary.clone());
    let folder_g = state.db.load_glossary(&scope).unwrap_or_default();
    let user_merged_glossary = merge_glossaries(&global_g, &folder_g);
    let mut effective_glossary = user_merged_glossary.clone();
    let canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();

    let mut processed = 0usize;
    let mut skipped = 0usize;
    let mut failed_files = Vec::new();
    let mut incomplete_files = Vec::new();
    let mut missing_blocks = 0usize;
    let mut stopped_early = false;
    let mut rolling_context: Vec<String> = Vec::new();
    let mut chapter_brief_str = String::new();
    let mut preflight_force_local = false;
    let mut logged_fallback_warn = false;

    type PrefetchedTurn = ((usize, usize), String, String);
    struct PendingCloudPrefetch {
        model_used: String,
        triggered: Arc<AtomicBool>,
        trigger: Arc<tokio::sync::Notify>,
        abort_untriggered: Arc<AtomicBool>,
        abort_notify: Arc<tokio::sync::Notify>,
        handle: tokio::task::JoinHandle<Vec<PrefetchedTurn>>,
    }
    let mut pending_prefetch: Option<PendingCloudPrefetch> = None;

    let batch_sz = (cfg.batch_pages.clamp(1, 100) as usize).max(1);
    let use_two_phase = cfg.chapter_prepass;

    // Вспомогательный шаг OCR одной страницы БЕЗ удержания RgbImage в памяти между фазами
    let ocr_single_page = |idx: usize,
                           img_path: &PathBuf,
                           stage_code: &'static str,
                           b_num_opt: Option<(usize, usize)>,
                           manifest_ref: &mut Value| {
        let state = state.clone();
        let opts = opts.clone();
        let run_id = run_id.clone();
        let step_started_ms = step_started_ms.clone();
        let img_path = img_path.clone();
        let key = img_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("page.png");
        let old = &manifest_ref["pages"][key];
        let revision = store::revision(old);
        let no_page = old.is_null();
        let source_stamp = store::stamp(&img_path);
        let m_pages_blocks = if !opts.force_retranslate && store::current(old, &img_path) {
            manifest_ref["pages"]
                .get(
                    img_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("page.png"),
                )
                .and_then(|p| p.get("blocks"))
                .and_then(|v| v.as_array())
                .cloned()
        } else {
            None
        };
        let m_prepass_entry = if !opts.force_retranslate {
            manifest_ref["ocr_prepass"]
                .get(
                    img_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("page.png"),
                )
                .cloned()
        } else {
            None
        };

        async move {
            let fname = img_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("page.png")
                .to_string();
            let dest_path = opts.output_dir.join(&fname);
            if no_page
                && !opts.force_retranslate
                && dest_path.is_file()
                && image::image_dimensions(&dest_path).is_ok()
            {
                return Err(format!("Не перезаписан файл без данных перевода {fname}. Для замены выберите перевод заново."));
            }
            let cur_cfg = state
                .config
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let cloud_only = cur_cfg.cloud_only_no_local_fallback;
            let t_page = Instant::now();

            if !img_path.is_file() {
                return Err(format!(
                    "[ОШИБКА ЧТЕНИЯ] {fname}: файл не найден — страница пропущена"
                ));
            }

            let ocr_opts = OcrOptions {
                detect_free_text: opts.detect_free_text,
                text_filter_mode: opts.text_filter_mode.clone(),
                min_text_length: (cur_cfg.min_text_length as usize).max(1),
                skip_sfx: cur_cfg.skip_sfx,
                skip_sighs: cur_cfg.skip_sighs,
                ..Default::default()
            };
            let ocr_sig = compute_ocr_opts_sig(&ocr_opts);
            let mtime = file_stamp_ns(&img_path);

            if let Some(raw_arr) = m_pages_blocks {
                if let Ok(mut saved_blocks) =
                    serde_json::from_value::<Vec<TextBlock>>(Value::Array(raw_arr))
                {
                    for b in &mut saved_blocks {
                        normalize_clean_bbox(b);
                    }
                    return Ok((
                        PrePage {
                            revision,
                            source_stamp,
                            global_idx: idx,
                            fname,
                            img_path,
                            dest_path,
                            blocks: saved_blocks,
                            t_page,
                            from_saved_manifest: true,
                        },
                        None,
                    ));
                }
            }

            if let Some(pre_val) = m_prepass_entry {
                let same_mtime = pre_val.get("mtime").and_then(|v| v.as_i64()) == Some(mtime);
                let same_sig =
                    pre_val.get("ocr_opts_sig").and_then(|v| v.as_str()) == Some(ocr_sig.as_str());
                if same_mtime && same_sig && pre_val["source_stamp"] == source_stamp {
                    if let Some(raw_arr) = pre_val.get("blocks").and_then(|v| v.as_array()) {
                        if let Ok(mut pre_blocks) =
                            serde_json::from_value::<Vec<TextBlock>>(Value::Array(raw_arr.clone()))
                        {
                            for b in &mut pre_blocks {
                                normalize_clean_bbox(b);
                            }
                            return Ok((
                                PrePage {
                                    revision,
                                    source_stamp,
                                    global_idx: idx,
                                    fname,
                                    img_path,
                                    dest_path,
                                    blocks: pre_blocks,
                                    t_page,
                                    from_saved_manifest: false,
                                },
                                None,
                            ));
                        }
                    }
                }
            }

            step_started_ms.store(t_batch.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
            let el_ocr = t_batch.elapsed().as_secs();
            let (msg_lbl, live_lbl) = if stage_code == "prepass" {
                (
                    format!("🔍 OCR всей главы {}/{total}: {fname}", idx + 1),
                    format!("🔍 OCR всей главы {}/{total}: {fname}", idx + 1),
                )
            } else if let Some((b_num, b_tot)) = b_num_opt {
                (
                    format!(
                        "Пачка {b_num}/{b_tot} · 🔍 OCR ({}/{total}): {fname}",
                        idx + 1
                    ),
                    format!("🔍 OCR стр. {}/{total}: {fname}", idx + 1),
                )
            } else {
                (
                    format!("🔍 OCR ({}/{total}): {fname}", idx + 1),
                    format!("🔍 OCR стр. {}/{total}: {fname}", idx + 1),
                )
            };

            push_folder_state(&state, |j| {
                j.elapsed_sec = el_ocr;
                j.current_file = fname.clone();
                j.phase = "ocr".to_string();
                j.message = msg_lbl.clone();
                push_live_event_obj(
                    &mut j.live,
                    &run_id,
                    stage_code,
                    &live_lbl,
                    &j.active_model.clone(),
                    0,
                    0,
                    0,
                    cloud_only,
                    None,
                );
                if let Some((b_num, b_tot)) = b_num_opt {
                    if let Some(obj) = j.live.as_object_mut() {
                        obj.insert("batch_index".into(), json!(b_num));
                        obj.insert("batches_total".into(), json!(b_tot));
                    }
                }
            });

            let st_ocr = state.clone();
            let img_for_ocr = img_path.clone();
            let is_mock = opts.mock_text.is_some();
            let ocr_opts_clone = ocr_opts.clone();
            let ocr_task_res =
                tokio::task::spawn_blocking(move || -> Result<Vec<TextBlock>, String> {
                    let rgb = image::open(&img_for_ocr)
                        .map_err(|e| format!("ошибка чтения изображения: {e}"))?
                        .to_rgb8();
                    let rtdetr_file = st_ocr
                        .base_dir
                        .join("models")
                        .join("onnx")
                        .join("rtdetr_v2_comic.onnx");
                    if is_mock && !rtdetr_file.is_file() {
                        let (w, h) = rgb.dimensions();
                        let x2 = (w as i32 - 16).max(24);
                        let y2 = (h as i32 - 16).max(24);
                        let mut blk = TextBlock {
                            id: 1,
                            bbox: [16, 16, x2, y2],
                            clean_bbox: Some([16, 16, x2, y2]),
                            bubble_polygon: Some(vec![[16, 16], [x2, 16], [x2, y2], [16, y2]]),
                            original_text: "勇者ヒンメルとフリーレン".to_string(),
                            ..Default::default()
                        };
                        normalize_clean_bbox(&mut blk);
                        return Ok(vec![blk]);
                    }
                    let mut g = st_ocr.ocr_engine.lock().unwrap_or_else(|e| e.into_inner());
                    if g.is_none() {
                        let eng = RustOcrEngine::load(&st_ocr.base_dir, true)
                            .map_err(|e| e.to_string())?;
                        *g = Some(eng);
                    }
                    let res = g
                        .as_mut()
                        .expect("ocr init")
                        .process_rgb_image(&rgb, &ocr_opts_clone)
                        .map_err(|e| e.to_string())?;
                    Ok(res.blocks)
                })
                .await;

            let blocks = match ocr_task_res {
                Ok(Ok(b)) => b,
                Ok(Err(err)) => {
                    return Err(format!("[ОШИБКА OCR] {fname}: {err} — страница пропущена"));
                }
                Err(join_err) => {
                    return Err(format!(
                        "[ПАНИКА OCR] {fname}: {join_err} — страница пропущена"
                    ));
                }
            };

            let prepass_val = json!({
                "blocks": blocks,
                "source_stamp":source_stamp,
                "mtime": mtime,
                "ocr_opts_sig": ocr_sig,
            });
            Ok((
                PrePage {
                    revision,
                    source_stamp,
                    global_idx: idx,
                    fname,
                    img_path,
                    dest_path,
                    blocks,
                    t_page,
                    from_saved_manifest: false,
                },
                Some(prepass_val),
            ))
        }
    };

    // Если включён двухфазный конвейер (`chapter_prepass = true`):
    // Фаза 1: OCR всех страниц главы -> `manifest["ocr_prepass"]` (без удержания RgbImage в ОЗУ!)
    // Фаза 2: `ChapterAnalysis` -> `NameLock` + плотность 18+ + повторы
    let mut prepass_pages_all: Vec<PrePage> = Vec::new();
    if use_two_phase {
        let mut dirty_prepass = 0usize;
        'prepass_loop: for (idx, img_path) in opts.images.iter().enumerate() {
            while state.folder_pause_flag.load(AtomicOrd::SeqCst)
                && !state.folder_stop_flag.load(AtomicOrd::SeqCst)
            {
                push_folder_state(&state, |j| {
                    j.phase = "paused".to_string();
                    j.message = format!("Пауза на прескане страницы {}/{total}", idx + 1);
                });
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
            if state.folder_stop_flag.load(AtomicOrd::SeqCst) {
                stopped_early = true;
                break 'prepass_loop;
            }

            let fname = img_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("page.png")
                .to_string();
            let dest_path = opts.output_dir.join(&fname);
            let cur_cfg = state
                .config
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let cloud_only = cur_cfg.cloud_only_no_local_fallback;

            if opts.skip_existing
                && !opts.force_retranslate
                && store::current(&manifest["pages"][&fname], img_path)
                && is_page_fully_translated_in_manifest(
                    &manifest,
                    &fname,
                    &dest_path,
                    &opts.target_lang,
                )
            {
                skipped += 1;
                let el = t_batch.elapsed().as_secs();
                push_folder_state(&state, |j| {
                    j.done = processed + skipped - incomplete_files.len();
                    j.elapsed_sec = el;
                    j.current_file = fname.clone();
                    j.phase = "skipped".to_string();
                    j.message = format!("Пропущена (уже готова): {fname}");
                    push_live_event_obj(
                        &mut j.live,
                        &run_id,
                        "prepass",
                        &format!("Пропущена {}/{total}: {fname}", idx + 1),
                        &j.active_model.clone(),
                        0,
                        0,
                        0,
                        cloud_only,
                        None,
                    );
                });
                continue;
            }

            match ocr_single_page(idx, img_path, "prepass", None, &mut manifest).await {
                Ok((pre_page, maybe_prepass_json)) => {
                    if let Some(p_json) = maybe_prepass_json {
                        manifest["ocr_prepass"][&pre_page.fname] = p_json;
                        dirty_prepass += 1;
                        if dirty_prepass.is_multiple_of(8) {
                            store::metadata(&opts.output_dir, &manifest)?;
                        }
                    }
                    prepass_pages_all.push(pre_page);
                }
                Err(err_msg) => {
                    failed_files.push(fname.clone());
                    tracing::error!("{}", err_msg);
                    let el_err = t_batch.elapsed().as_secs();
                    push_folder_state(&state, |j| {
                        j.elapsed_sec = el_err;
                        j.current_file = fname.clone();
                        j.phase = "page_error".to_string();
                        j.message = err_msg.clone();
                        j.logs.push(err_msg.clone());
                        push_live_event_obj(
                            &mut j.live,
                            &run_id,
                            "prepass",
                            &err_msg,
                            &j.active_model.clone(),
                            0,
                            0,
                            0,
                            cloud_only,
                            Some(&err_msg),
                        );
                    });
                }
            }
        }

        if dirty_prepass > 0 {
            store::metadata(&opts.output_dir, &manifest)?;
        }

        if !stopped_early && !prepass_pages_all.is_empty() {
            let by_idx: HashMap<_, _> = prepass_pages_all
                .iter()
                .map(|p| (p.global_idx, p))
                .collect();
            let mut all_blocks = Vec::new();
            for (idx, path) in opts.images.iter().enumerate() {
                if let Some(p) = by_idx.get(&idx) {
                    all_blocks.extend(p.blocks.iter().cloned());
                } else if let Ok(k) = store::key(path) {
                    let page = &manifest["pages"][k];
                    if store::current(page, path) {
                        if let Ok(b) =
                            serde_json::from_value::<Vec<TextBlock>>(page["blocks"].clone())
                        {
                            all_blocks.extend(b);
                        }
                    }
                }
            }
            let series_hint = extract_series_hint_from_path(&opts.source_dir);
            let merged_canon = merge_overrides(builtin_canon_en(), &canon_overrides);
            let analysis = ChapterAnalysis::build(
                &all_blocks,
                series_hint.as_deref(),
                &merged_canon,
                builtin_fandom_db(),
            );

            let cur_cfg = state
                .config
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if cur_cfg.name_lock {
                // Приоритет: folder glossary > global glossary > auto name-lock (+ fandom terms)
                let with_global = merge_glossaries(&analysis.name_lock, &global_g);
                effective_glossary = merge_glossaries(&with_global, &folder_g);
                manifest["name_lock"] = json!(analysis.name_lock);
            } else {
                manifest["name_lock"] = json!([]);
            }
            manifest["chapter_analysis"] = json!(analysis);
            store::metadata(&opts.output_dir, &manifest)?;

            chapter_brief_str = analysis.chapter_brief(600);
            let selected = state
                .folder_dynamic_model
                .read()
                .ok()
                .and_then(|v| v.clone())
                .unwrap_or_else(|| cur_cfg.selected_model.clone());
            let is_local_selected =
                matches!(strip_model_prefix(&selected).0, Some("ollama" | "llamacpp"));
            let use_phrase_split = cur_cfg.preflight_nsfw_split
                && !cur_cfg.cloud_only_no_local_fallback
                && !is_local_selected;
            // При включённом раздельном режиме НЕ переводим всю главу на локальную модель целиком:
            // обычные реплики идут в Облако, а в локальную 18+ модель — только явные 18+ фразы и отказы.
            preflight_force_local = false;

            let char_names_list: Vec<&str> = analysis
                .name_lock
                .iter()
                .filter(|g| !g.note.starts_with("auto-lock:fandom-term:"))
                .map(|g| g.dst.as_str())
                .collect();
            let names_preview = if char_names_list.is_empty() {
                "нет".to_string()
            } else if char_names_list.len() <= 4 {
                char_names_list.join(", ")
            } else {
                format!("{}…", char_names_list[..4].join(", "))
            };
            let analysis_log = format!(
                "[Анализ] имён: {} ({names_preview}), 18+ терминов: {}, повторов: {}, NSFW-плотность: {:.2}",
                char_names_list.len(),
                analysis.canon_hit_ids.len(),
                analysis.repeated_lines.len(),
                analysis.nsfw_line_ratio
            );
            let bypass_log_opt = if use_phrase_split && analysis.nsfw_explicit_lines > 0 {
                Some(format!(
                    "[Анализ] Раздельный режим 18+: явных 18+ фраз ({} из {}) → локальная модель, остальные → Облако",
                    analysis.nsfw_explicit_lines, analysis.total_lines
                ))
            } else if preflight_force_local {
                Some(format!(
                    "[Анализ] Высокая 18+ плотность ({:.0}%) — прямое включение локальной 18+ модели без холостых отказов облака",
                    analysis.nsfw_line_ratio * 100.0
                ))
            } else {
                None
            };
            let el_an = t_batch.elapsed().as_secs();
            let cloud_only_now = cur_cfg.cloud_only_no_local_fallback;
            let names_cnt = char_names_list.len();
            let canon_cnt = analysis.canon_hit_ids.len();
            push_folder_state(&state, |j| {
                j.elapsed_sec = el_an;
                j.phase = "analysis".to_string();
                j.message = format!(
                    "🧠 Анализ главы: {} имён, {} 18+ терминов",
                    names_cnt, canon_cnt
                );
                j.logs.push(analysis_log.clone());
                if let Some(ref b_log) = bypass_log_opt {
                    j.logs.push(b_log.clone());
                }
                push_live_event_obj(
                    &mut j.live,
                    &run_id,
                    "prepass",
                    &format!("🧠 Анализ главы: {names_cnt} имён, {canon_cnt} 18+ терминов"),
                    &j.active_model.clone(),
                    0,
                    0,
                    0,
                    cloud_only_now,
                    Some(&analysis_log),
                );
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert(
                        "analysis_summary".into(),
                        json!({
                            "names_count": names_cnt,
                            "canon_count": canon_cnt,
                            "nsfw_ratio": analysis.nsfw_line_ratio,
                        }),
                    );
                    if preflight_force_local {
                        obj.insert("nsfw_mode".into(), json!(true));
                    }
                }
            });

            // После завершения OCR всей главы освобождаем VRAM от ONNX-движка OCR,
            // чтобы локальная LLM (`llama-server -fit on`) получила на ~0.8–1.5 ГБ больше видеопамяти.
            let will_use_local_llm = is_local_selected
                || (!cloud_only_now
                    && ((use_phrase_split && analysis.nsfw_explicit_lines > 0)
                        || preflight_force_local));
            if will_use_local_llm && opts.mock_text.is_none() {
                if let Ok(mut g) = state.ocr_engine.lock() {
                    if g.take().is_some() {
                        tracing::info!(
                            "Освободили VRAM от OCR-движка после prepass перед локальной LLM"
                        );
                    }
                }
                if is_local_selected {
                    if let Ok(mut g) = state.cleaner_engine.lock() {
                        if g.take().is_some() {
                            tracing::info!(
                                "Освободили VRAM от cleaner-движка перед запуском локальной LLM"
                            );
                        }
                    }
                }
            }

            if opts.mock_text.is_none()
                && (is_local_selected
                    || (!cloud_only_now
                        && ((use_phrase_split && analysis.nsfw_explicit_lines > 0)
                            || preflight_force_local)))
                && state.translator.llamacpp().is_installed()
                && !state.folder_stop_flag.load(AtomicOrd::SeqCst)
            {
                let st_warm = state.clone();
                let run_id_warm = run_id.clone();
                let req_m_warm = selected;
                let fb_m_warm = cur_cfg.local_fallback_model_multilang.clone();
                let n_ctx_warm = cur_cfg.local_num_ctx;
                let n_moe_warm = cur_cfg.llamacpp_n_cpu_moe;
                tokio::spawn(async move {
                    if st_warm.folder_stop_flag.load(AtomicOrd::SeqCst) {
                        return;
                    }
                    if let Some(warmed_m) = st_warm
                        .translator
                        .prewarm_local_target(&req_m_warm, &fb_m_warm, n_ctx_warm, n_moe_warm)
                        .await
                    {
                        let short_w = miko_translator::strip_model_prefix(&warmed_m).1;
                        let ev_txt = format!("🔥 Локальная ИИ прогрета в фоне: {short_w}");
                        push_live_event_only(&st_warm, &run_id_warm, &ev_txt);
                    }
                });
            }
        }
    }

    let batch_ranges: Vec<(usize, usize)> = if stopped_early {
        Vec::new()
    } else if use_two_phase {
        build_page_batch_ranges(prepass_pages_all.len(), batch_sz)
    } else {
        build_page_batch_ranges(opts.images.len(), batch_sz)
    };
    let batches_total = batch_ranges.len().max(1);
    let num_batches_iter = batch_ranges.len();

    let collect_lookahead = |tail: &[PrePage], cap: usize| -> Vec<String> {
        let mut out = Vec::new();
        if cap == 0 {
            return out;
        }
        'look_outer: for next_p in tail {
            for b in &next_p.blocks {
                let txt = b.original_text.trim();
                if !b.is_deleted && !txt.is_empty() {
                    out.push(txt.to_string());
                    if out.len() >= cap {
                        break 'look_outer;
                    }
                }
            }
        }
        out
    };

    'batch_loop: for batch_idx in 0..num_batches_iter {
        let mut prefetched = HashMap::new();
        if let Some(pf) = pending_prefetch.take() {
            if !pf.triggered.load(AtomicOrd::SeqCst) {
                pf.abort_untriggered.store(true, AtomicOrd::SeqCst);
                pf.abort_notify.notify_waiters();
            } else if !pf.handle.is_finished() && !state.folder_stop_flag.load(AtomicOrd::SeqCst) {
                push_folder_state(&state, |j| {
                    j.message = format!(
                        "Пачка {}/{batches_total} · ⏳ Завершение предперевода облака...",
                        batch_idx + 1
                    );
                });
            }
            if let Ok(pairs) = pf.handle.await {
                let cur_model_now = state
                    .folder_dynamic_model
                    .read()
                    .ok()
                    .and_then(|g| g.clone())
                    .unwrap_or_else(|| {
                        state
                            .config
                            .read()
                            .map(|c| c.selected_model.clone())
                            .unwrap_or_default()
                    });
                if cur_model_now == pf.model_used {
                    for (position, orig, tr) in pairs {
                        if !orig.trim().is_empty() && !tr.trim().is_empty() {
                            prefetched.insert(position, (orig, tr));
                        }
                    }
                }
            }
        }

        let b_num = batch_idx + 1;
        let mut prepared_pages: Vec<PrePage> = Vec::new();
        let mut batch_lookahead: Vec<String> = Vec::new();

        let (range_start, range_end) = batch_ranges[batch_idx];
        if use_two_phase {
            prepared_pages.extend_from_slice(&prepass_pages_all[range_start..range_end]);

            let look_cap = state
                .config
                .read()
                .map(|c| c.lookahead_lines.clamp(0, 8) as usize)
                .unwrap_or(4);
            batch_lookahead = collect_lookahead(&prepass_pages_all[range_end..], look_cap);
        } else {
            let base_idx = range_start;
            let batch_slice = &opts.images[range_start..range_end];
            let mut dirty_legacy_prepass = false;

            for (local_i, img_path) in batch_slice.iter().enumerate() {
                let idx = base_idx + local_i;
                while state.folder_pause_flag.load(AtomicOrd::SeqCst)
                    && !state.folder_stop_flag.load(AtomicOrd::SeqCst)
                {
                    push_folder_state(&state, |j| {
                        j.phase = "paused".to_string();
                        j.message = format!("Пауза на странице {}/{total}", idx + 1);
                    });
                    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                }
                if state.folder_stop_flag.load(AtomicOrd::SeqCst) {
                    stopped_early = true;
                    break 'batch_loop;
                }

                let fname = img_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("page.png")
                    .to_string();
                let dest_path = opts.output_dir.join(&fname);
                let cur_cfg = state
                    .config
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let cloud_only = cur_cfg.cloud_only_no_local_fallback;

                if opts.skip_existing
                    && !opts.force_retranslate
                    && store::current(&manifest["pages"][&fname], img_path)
                    && is_page_fully_translated_in_manifest(
                        &manifest,
                        &fname,
                        &dest_path,
                        &opts.target_lang,
                    )
                {
                    skipped += 1;
                    let el = t_batch.elapsed().as_secs();
                    push_folder_state(&state, |j| {
                        j.done = processed + skipped - incomplete_files.len();
                        j.elapsed_sec = el;
                        j.current_file = fname.clone();
                        j.phase = "skipped".to_string();
                        j.message = format!("Пропущена (уже готова): {fname}");
                        push_live_event_obj(
                            &mut j.live,
                            &run_id,
                            "render",
                            &format!("Пропущена {}/{total}: {fname}", idx + 1),
                            &j.active_model.clone(),
                            0,
                            0,
                            0,
                            cloud_only,
                            None,
                        );
                        if let Some(obj) = j.live.as_object_mut() {
                            obj.insert("batch_index".into(), json!(b_num));
                            obj.insert("batches_total".into(), json!(batches_total));
                        }
                    });
                    continue;
                }

                match ocr_single_page(
                    idx,
                    img_path,
                    "ocr",
                    Some((b_num, batches_total)),
                    &mut manifest,
                )
                .await
                {
                    Ok((pre_page, maybe_prepass_json)) => {
                        if let Some(p_json) = maybe_prepass_json {
                            manifest["ocr_prepass"][&pre_page.fname] = p_json;
                            dirty_legacy_prepass = true;
                        }
                        prepared_pages.push(pre_page);
                    }
                    Err(err_msg) => {
                        failed_files.push(fname.clone());
                        tracing::error!("{}", err_msg);
                        let el_err = t_batch.elapsed().as_secs();
                        push_folder_state(&state, |j| {
                            j.elapsed_sec = el_err;
                            j.current_file = fname.clone();
                            j.phase = "page_error".to_string();
                            j.message = err_msg.clone();
                            j.logs.push(err_msg.clone());
                            push_live_event_obj(
                                &mut j.live,
                                &run_id,
                                "ocr",
                                &err_msg,
                                &j.active_model.clone(),
                                0,
                                0,
                                0,
                                cloud_only,
                                Some(&err_msg),
                            );
                        });
                    }
                }
            }
            if dirty_legacy_prepass {
                store::metadata(&opts.output_dir, &manifest)?;
            }
        }

        while state.folder_pause_flag.load(AtomicOrd::SeqCst)
            && !state.folder_stop_flag.load(AtomicOrd::SeqCst)
        {
            push_folder_state(&state, |j| {
                j.phase = "paused".to_string();
                j.message = format!("Пауза перед переводом пачки {b_num}/{batches_total}");
            });
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        }
        if prepared_pages.is_empty() {
            continue;
        }
        if state.folder_stop_flag.load(AtomicOrd::SeqCst) {
            stopped_early = true;
            break 'batch_loop;
        }

        // --- ЭТАП 3: Пакетный перевод реплик пачки с `NameLock`, `Canon` и `lookahead` ---
        if rolling_context.is_empty() && !opts.force_retranslate {
            if let Some(first) = prepared_pages.first() {
                for src in opts.images[..first.global_idx].iter().rev() {
                    let Ok(k) = store::key(src) else { continue };
                    let saved = &manifest["pages"][k];
                    if !store::current(saved, src) {
                        continue;
                    }
                    if let Some(arr) = saved["blocks"].as_array() {
                        for b in arr.iter().rev() {
                            let (o, t) = (
                                b["original_text"].as_str().unwrap_or("").trim(),
                                b["translated_text"].as_str().unwrap_or("").trim(),
                            );
                            let local_only = cfg.preflight_nsfw_split
                                && (is_explicit_nsfw_line(builtin_canon_en(), o)
                                    || is_explicit_nsfw_line(builtin_canon_en(), t));
                            if !local_only
                                && b["is_deleted"] != true
                                && !o.is_empty()
                                && !t.is_empty()
                            {
                                rolling_context.push(format!("{o} => {t}"))
                            }
                            if rolling_context.len() == 16 {
                                break;
                            }
                        }
                    }
                    if rolling_context.len() == 16 {
                        break;
                    }
                }
                rolling_context.reverse();
            }
        }
        let cur_cfg = state
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let cloud_only = cur_cfg.cloud_only_no_local_fallback;
        let mut active_model = state
            .folder_dynamic_model
            .read()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_else(|| cur_cfg.selected_model.clone());
        let mut detected_lang = "ja".to_string();
        let mut batch_llm_ms: u128 = 0;
        let mut nsfw_local_used = false;

        let mut combined_blocks: Vec<TextBlock> = Vec::new();
        let mut page_slices: Vec<(usize, usize)> = Vec::with_capacity(prepared_pages.len());
        for p in &prepared_pages {
            let start = combined_blocks.len();
            let len = p.blocks.len();
            combined_blocks.extend(p.blocks.iter().cloned());
            page_slices.push((start, len));
        }

        if opts.force_retranslate && opts.mock_text.is_none() {
            for b in &mut combined_blocks {
                if !b.is_deleted {
                    b.translated_text.clear();
                }
            }
        }

        // A prefetch result belongs only to its own page and bubble, even when
        // another speaker says the same thing later in the chapter.
        let mut prefetch_hits = 0;
        for (p, &(start, len)) in prepared_pages.iter().zip(&page_slices) {
            for (i, b) in combined_blocks[start..start + len].iter_mut().enumerate() {
                if b.is_deleted || !b.translated_text.trim().is_empty() {
                    continue;
                }
                if let Some((src, tr)) = prefetched.remove(&(p.global_idx, i)) {
                    if src == b.original_text.trim() {
                        b.translated_text = tr;
                        if b.romaji_text.trim().is_empty() {
                            b.romaji_text = kana_to_romaji(&src);
                        }
                        prefetch_hits += 1;
                    }
                }
            }
        }

        let to_translate_indices: Vec<usize> = combined_blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                !b.is_deleted
                    && !b.original_text.trim().is_empty()
                    && b.translated_text.trim().is_empty()
                    && (opts.target_lang.eq_ignore_ascii_case("romaji")
                        || needs_translation(b, &opts.target_lang))
            })
            .map(|(i, _)| i)
            .collect();

        if !combined_blocks.is_empty() && (!to_translate_indices.is_empty() || prefetch_hits > 0) {
            let b_cnt = to_translate_indices.len();
            let first_pg = prepared_pages
                .first()
                .map(|p| p.global_idx + 1)
                .unwrap_or(1);
            let last_pg = prepared_pages
                .last()
                .map(|p| p.global_idx + 1)
                .unwrap_or(first_pg);
            let range_lbl = if first_pg == last_pg {
                format!("стр. {first_pg}/{total}")
            } else {
                format!("стр. {first_pg}–{last_pg}/{total}")
            };
            let first_fname = prepared_pages[0].fname.clone();

            if let Some(ref mock) = opts.mock_text {
                for &i in &to_translate_indices {
                    let b = &mut combined_blocks[i];
                    if !b.is_deleted && !b.original_text.trim().is_empty() {
                        b.translated_text = mock.clone();
                        if b.romaji_text.trim().is_empty() {
                            b.romaji_text = kana_to_romaji(&b.original_text);
                        }
                    }
                }
                active_model = "mock-rust".to_string();
            } else if !to_translate_indices.is_empty() {
                step_started_ms.store(t_batch.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
                let el_tr = t_batch.elapsed().as_secs();
                push_folder_state(&state, |j| {
                    j.elapsed_sec = el_tr;
                    j.current_file = first_fname.clone();
                    j.phase = "llm".to_string();
                    j.active_model = active_model.clone();
                    j.message = format!(
                        "Пачка {b_num}/{batches_total} · 🤖 ИИ перевод ({b_cnt} фраз, {range_lbl})"
                    );
                    push_live_event_obj(
                        &mut j.live,
                        &run_id,
                        "llm",
                        &format!("🤖 ИИ ({b_cnt} фраз, {range_lbl})"),
                        &active_model,
                        0,
                        b_cnt,
                        0,
                        cloud_only,
                        Some(&format!(
                            "Пачка {b_num}/{batches_total}: отправка {b_cnt} фраз ({range_lbl})"
                        )),
                    );
                    if let Some(obj) = j.live.as_object_mut() {
                        obj.insert("batch_index".into(), json!(b_num));
                        obj.insert("batches_total".into(), json!(batches_total));
                    }
                });

                let req_blocks: Vec<TextBlock> = to_translate_indices
                    .iter()
                    .map(|&i| combined_blocks[i].clone())
                    .collect();
                let qa_mode = QaMode::from_str_lossy(&cur_cfg.qa_linter_mode);
                let abort_fut = state.folder_abort_step.notified();

                let next_pf_setup = if use_two_phase
                    && (batch_idx + 1) < num_batches_iter
                    && opts.mock_text.is_none()
                    && !cloud_only
                    && !active_model.starts_with("ollama::")
                    && !active_model.starts_with("llamacpp::")
                    && !cur_cfg.unsloth_url.trim().is_empty()
                {
                    let (next_start, next_end) = batch_ranges[batch_idx + 1];
                    let next_look_cap = cur_cfg.lookahead_lines.clamp(0, 8) as usize;
                    let next_lookahead =
                        collect_lookahead(&prepass_pages_all[next_end..], next_look_cap);
                    let merged_canon_pf = if !canon_overrides.is_empty() {
                        Some(merge_overrides(builtin_canon_en(), &canon_overrides))
                    } else {
                        None
                    };
                    let canon_ref = merged_canon_pf
                        .as_ref()
                        .unwrap_or_else(|| builtin_canon_en());
                    let mut pf_positions = Vec::new();
                    let mut pf_blocks: Vec<TextBlock> = Vec::new();
                    for np in &prepass_pages_all[next_start..next_end] {
                        if opts.skip_existing
                            && !opts.force_retranslate
                            && store::current(&manifest["pages"][&np.fname], &np.img_path)
                            && is_page_fully_translated_in_manifest(
                                &manifest,
                                &np.fname,
                                &np.dest_path,
                                &opts.target_lang,
                            )
                        {
                            continue;
                        }
                        for (i, b) in np.blocks.iter().enumerate() {
                            if !needs_translation(b, &opts.target_lang) {
                                continue;
                            }
                            let src = b.original_text.trim();
                            if src.is_empty()
                                || miko_core::is_text_already_in_target_lang(src, &opts.target_lang)
                                || is_explicit_nsfw_line(canon_ref, src)
                            {
                                continue;
                            }
                            pf_positions.push((np.global_idx, i));
                            pf_blocks.push(b.clone());
                        }
                    }
                    if !pf_blocks.is_empty() {
                        let triggered = Arc::new(AtomicBool::new(false));
                        let trigger = Arc::new(tokio::sync::Notify::new());
                        let abort_untriggered = Arc::new(AtomicBool::new(false));
                        let abort_notify = Arc::new(tokio::sync::Notify::new());

                        let st_pf = state.clone();
                        let run_id_pf = run_id.clone();
                        let trig_w = trigger.clone();
                        let abort_flag_w = abort_untriggered.clone();
                        let abort_not_w = abort_notify.clone();
                        let pf_model = active_model.clone();
                        let pf_b_num = batch_idx + 2;
                        let pf_b_tot = batches_total;
                        let pf_t_lang = opts.target_lang.clone();
                        let pf_glossary = effective_glossary.clone();
                        let pf_ctx_custom = miko_translator::compose_context_with_series_hint(
                            &cur_cfg.custom_context_prompt,
                            Some(&opts.source_dir),
                        );
                        let pf_brief = chapter_brief_str.clone();
                        let pf_overrides = canon_overrides.clone();
                        let pf_use_cache = !opts.force_retranslate;
                        let pf_cfg_snap = cur_cfg.clone();

                        let handle = tokio::spawn(async move {
                            tokio::select! {
                                biased;
                                _ = st_pf.folder_stop_notify.notified() => return Vec::new(),
                                _ = abort_not_w.notified() => return Vec::new(),
                                _ = trig_w.notified() => {}
                            }
                            if abort_flag_w.load(AtomicOrd::SeqCst)
                                || st_pf.folder_stop_flag.load(AtomicOrd::SeqCst)
                            {
                                return Vec::new();
                            }
                            let live_cfg = st_pf
                                .config
                                .read()
                                .unwrap_or_else(|e| e.into_inner())
                                .clone();
                            let live_model = st_pf
                                .folder_dynamic_model
                                .read()
                                .ok()
                                .and_then(|g| g.clone())
                                .unwrap_or_else(|| live_cfg.selected_model.clone());
                            if live_cfg.cloud_only_no_local_fallback
                                || live_model.starts_with("ollama::")
                                || live_model.starts_with("llamacpp::")
                                || strip_model_prefix(&live_model).1
                                    != strip_model_prefix(&pf_model).1
                            {
                                return Vec::new();
                            }

                            let pf_cnt = pf_blocks.len();
                            push_live_event_only(
                                &st_pf,
                                &run_id_pf,
                                &format!(
                                    "⚡ Конвейер: облако в фоне переводит пачку {pf_b_num}/{pf_b_tot} ({pf_cnt} фраз), пока работает локальная ИИ"
                                ),
                            );
                            let pf_req = TranslateBatchRequest {
                                blocks: pf_blocks,
                                target_lang: pf_t_lang,
                                model: live_model,
                                fallback_model: pf_cfg_snap.local_fallback_model_multilang,
                                cloud_only_no_local_fallback: true,
                                cloud_url: live_cfg.unsloth_url,
                                cloud_api_key: live_cfg.unsloth_api_key,
                                glossary: pf_glossary,
                                context_lines: Vec::new(),
                                anti_censorship: pf_cfg_snap.anti_censorship_prompt,
                                anti_censorship_custom_prompt: pf_cfg_snap
                                    .anti_censorship_custom_prompt,
                                custom_system_prompt: pf_cfg_snap.custom_system_prompt,
                                custom_context_prompt: pf_ctx_custom,
                                use_cache: pf_use_cache,
                                adult_canon_en: pf_cfg_snap.adult_canon_en,
                                chapter_brief: pf_brief,
                                lookahead_lines: next_lookahead,
                                qa_linter_mode: qa_mode,
                                canon_overrides: pf_overrides,
                                force_local_nsfw_bypass: false,
                                split_nsfw_phrases_to_local: false,
                                bypass_target_lang_skip: false,
                                local_num_ctx: pf_cfg_snap.local_num_ctx,
                                llamacpp_n_cpu_moe: pf_cfg_snap.llamacpp_n_cpu_moe,
                            };
                            let pf_ctrl = TranslateRunControl::new(
                                st_pf.folder_stop_flag.clone(),
                                st_pf.folder_stop_notify.clone(),
                            );
                            match st_pf
                                .translator
                                .translate_blocks_with_control(
                                    pf_req,
                                    Some(&st_pf.db),
                                    None,
                                    Some(pf_ctrl),
                                )
                                .await
                            {
                                Ok(res) => {
                                    let out: Vec<_> = res
                                        .blocks
                                        .into_iter()
                                        .zip(pf_positions)
                                        .filter_map(|(b, position)| {
                                            let o = b.original_text.trim().to_string();
                                            let t = b.translated_text.trim().to_string();
                                            if !o.is_empty() && !t.is_empty() {
                                                Some((position, o, t))
                                            } else {
                                                None
                                            }
                                        })
                                        .collect();
                                    if !out.is_empty() {
                                        push_live_event_only(
                                            &st_pf,
                                            &run_id_pf,
                                            &format!(
                                                "✓ Конвейер: облако в фоне завершило пачку {pf_b_num}/{pf_b_tot} (+{} фраз)",
                                                out.len()
                                            ),
                                        );
                                    }
                                    out
                                }
                                Err(_) => Vec::new(),
                            }
                        });
                        Some(PendingCloudPrefetch {
                            model_used: active_model.clone(),
                            triggered,
                            trigger,
                            abort_untriggered,
                            abort_notify,
                            handle,
                        })
                    } else {
                        None
                    }
                } else {
                    None
                };

                let pf_signal = next_pf_setup
                    .as_ref()
                    .map(|p| (p.triggered.clone(), p.trigger.clone()));
                let st_prog = state.clone();
                let run_id_prog = run_id.clone();
                let range_lbl_prog = range_lbl.clone();
                let t_batch_prog = t_batch;
                let step_ms_prog = step_started_ms.clone();
                let progress_cb: miko_translator::TranslateProgressCallback =
                    Arc::new(move |ev: miko_translator::TranslateProgressEvent| {
                        if let Some((ref pf_flag, ref pf_trig)) = pf_signal {
                            if (ev.nsfw_local_active || ev.stage == "micro_retry")
                                && !pf_flag.swap(true, AtomicOrd::SeqCst)
                            {
                                pf_trig.notify_one();
                            }
                        }
                        let now_ms = t_batch_prog.elapsed().as_millis() as u64;
                        if ev.reset_step_timer {
                            step_ms_prog.store(now_ms, AtomicOrd::SeqCst);
                        }
                        let st_ref_ms = step_ms_prog.load(AtomicOrd::SeqCst);
                        let step_el_sec = now_ms.saturating_sub(st_ref_ms) / 1000;
                        let el_now = t_batch_prog.elapsed().as_secs();
                        let cur_cloud_only = st_prog
                            .config
                            .read()
                            .map(|c| c.cloud_only_no_local_fallback)
                            .unwrap_or(cloud_only);
                        let stage_lbl_full = if range_lbl_prog.is_empty() {
                            ev.stage_label.clone()
                        } else {
                            format!("{} ({})", ev.stage_label, range_lbl_prog)
                        };
                        push_folder_state(&st_prog, |j| {
                            j.elapsed_sec = el_now;
                            if !matches!(j.status.as_str(), "stopping") {
                                j.phase = ev.stage.to_string();
                                j.message = format!(
                                    "Пачка {b_num}/{batches_total} · {} ({}/{})",
                                    ev.stage_label, ev.completed_phrases, ev.total_phrases
                                );
                            }
                            j.active_model = ev.model.clone();
                            push_live_event_obj(
                                &mut j.live,
                                &run_id_prog,
                                ev.stage,
                                &stage_lbl_full,
                                &ev.model,
                                step_el_sec,
                                ev.total_phrases,
                                ev.completed_phrases,
                                cur_cloud_only,
                                ev.event_text.as_deref(),
                            );
                            if let Some(obj) = j.live.as_object_mut() {
                                obj.insert("batch_index".into(), json!(b_num));
                                obj.insert("batches_total".into(), json!(batches_total));
                                obj.insert(
                                    "nsfw_mode".into(),
                                    json!(ev.nsfw_local_active || preflight_force_local),
                                );
                            }
                        });
                    });
                let batch_ctrl = TranslateRunControl::new(
                    state.folder_stop_flag.clone(),
                    state.folder_stop_notify.clone(),
                );
                let review_enabled =
                    local_review_enabled(&cur_cfg, &active_model, &opts.target_lang);
                let template = TranslateBatchRequest {
                    blocks: Vec::new(),
                    target_lang: opts.target_lang.clone(),
                    model: active_model.clone(),
                    fallback_model: cur_cfg.local_fallback_model_multilang.clone(),
                    cloud_only_no_local_fallback: cloud_only,
                    cloud_url: cur_cfg.unsloth_url.clone(),
                    cloud_api_key: cur_cfg.unsloth_api_key.clone(),
                    glossary: effective_glossary.clone(),
                    context_lines: rolling_context.clone(),
                    anti_censorship: cur_cfg.anti_censorship_prompt,
                    anti_censorship_custom_prompt: cur_cfg.anti_censorship_custom_prompt.clone(),
                    custom_system_prompt: cur_cfg.custom_system_prompt.clone(),
                    custom_context_prompt: miko_translator::compose_context_with_series_hint(
                        &cur_cfg.custom_context_prompt,
                        Some(&opts.source_dir),
                    ),
                    use_cache: !opts.force_retranslate,
                    adult_canon_en: cur_cfg.adult_canon_en,
                    chapter_brief: chapter_brief_str.clone(),
                    lookahead_lines: batch_lookahead,
                    qa_linter_mode: qa_mode,
                    canon_overrides: canon_overrides.clone(),
                    force_local_nsfw_bypass: preflight_force_local,
                    split_nsfw_phrases_to_local: cur_cfg.preflight_nsfw_split,
                    bypass_target_lang_skip: false,
                    local_num_ctx: cur_cfg.local_num_ctx,
                    llamacpp_n_cpu_moe: cur_cfg.llamacpp_n_cpu_moe,
                };
                let request = TranslateBatchRequest {
                    blocks: req_blocks,
                    ..template.clone()
                };
                let tr_fut = state.translator.translate_blocks_with_control(
                    request,
                    Some(&state.db),
                    Some(progress_cb),
                    Some(batch_ctrl),
                );
                let tr_outcome = tokio::select! {
                    res = tr_fut => Some(res),
                    _ = abort_fut => None,
                };
                if let Some(pf) = next_pf_setup {
                    if !pf.triggered.load(AtomicOrd::SeqCst)
                        || state.folder_stop_flag.load(AtomicOrd::SeqCst)
                    {
                        pf.abort_untriggered.store(true, AtomicOrd::SeqCst);
                        pf.abort_notify.notify_waiters();
                    } else {
                        pending_prefetch = Some(pf);
                    }
                }
                match tr_outcome {
                    Some(Ok(tr_res)) => {
                        batch_llm_ms = tr_res.elapsed_ms;
                        nsfw_local_used = tr_res.censored_fallback;
                        let was_cancelled = tr_res.cancelled;
                        let tr_done_cnt = tr_res
                            .blocks
                            .iter()
                            .filter(|b| !b.translated_text.trim().is_empty())
                            .count();
                        for (&orig_i, tr_blk) in to_translate_indices.iter().zip(tr_res.blocks) {
                            combined_blocks[orig_i] = tr_blk;
                        }
                        active_model = tr_res.active_model;
                        detected_lang = tr_res.detected_lang;
                        if was_cancelled {
                            let pause_log = format!(
                                "[ПАУЗА] Пачка {b_num}/{batches_total}: переведено {tr_done_cnt}/{b_cnt} фраз (сохранено в кэш)"
                            );
                            push_folder_state(&state, |j| {
                                j.logs.push(pause_log.clone());
                            });
                        } else {
                            if review_enabled {
                                let start_review = Instant::now();
                                review_batch(
                                    &state,
                                    &run_id,
                                    &cur_cfg,
                                    template,
                                    &prepared_pages,
                                    &page_slices,
                                    &mut combined_blocks,
                                    &to_translate_indices,
                                    (&step_started_ms, t_batch),
                                )
                                .await;
                                batch_llm_ms += start_review.elapsed().as_millis();
                            }
                            let nsfw_tag = if nsfw_local_used {
                                " [18+ фоллбэк]"
                            } else {
                                ""
                            };
                            let miss_tag = if tr_res.untranslated_count > 0 {
                                format!(" · ⚠️ пропущено фраз: {}", tr_res.untranslated_count)
                            } else {
                                String::new()
                            };
                            let qa_tag = if opts.target_lang.eq_ignore_ascii_case("en")
                                && cur_cfg.adult_canon_en
                                && qa_mode != QaMode::Off
                            {
                                format!(
                                    " · QA: исправлено {}, переперевод {}",
                                    tr_res.qa_fixed, tr_res.qa_retried
                                )
                            } else {
                                String::new()
                            };
                            let llm_log = format!(
                            "[ИИ] Пачка {b_num}/{batches_total}: модель={active_model}, фраз={b_cnt}, кэш={}, запросов={}, время={:.1}с{nsfw_tag}{qa_tag}{miss_tag}",
                            tr_res.cache_hits + prefetch_hits,
                            tr_res.api_calls,
                            batch_llm_ms as f32 / 1000.0,
                        );
                            let fb_warn_to_log = if !logged_fallback_warn {
                                if tr_res.fallback_warning.is_some() {
                                    logged_fallback_warn = true;
                                }
                                tr_res.fallback_warning.clone()
                            } else {
                                None
                            };
                            push_folder_state(&state, |j| {
                                if let Some(ref w) = fb_warn_to_log {
                                    j.logs.push(format!("[Модели] {w}"));
                                }
                                j.logs.push(llm_log.clone());
                            });
                        }
                    }
                    Some(Err(err)) => {
                        failed_files.extend(prepared_pages.iter().map(|p| p.fname.clone()));
                        let warn_msg = format!(
                            "[ОШИБКА LLM] Пачка {b_num}/{batches_total} ({range_lbl}): не удалось перевести ({err})"
                        );
                        tracing::warn!("{}", warn_msg);
                        let el_err = t_batch.elapsed().as_secs();
                        push_folder_state(&state, |j| {
                            j.elapsed_sec = el_err;
                            j.phase = "llm_error".to_string();
                            j.message = warn_msg.clone();
                            j.logs.push(warn_msg.clone());
                            push_live_event_obj(
                                &mut j.live,
                                &run_id,
                                "llm",
                                &warn_msg,
                                &active_model,
                                0,
                                b_cnt,
                                0,
                                cloud_only,
                                Some(&warn_msg),
                            );
                        });
                        continue 'batch_loop;
                    }
                    None => {
                        failed_files.extend(prepared_pages.iter().map(|p| p.fname.clone()));
                        let warn_msg = format!(
                            "[ПРЕРВАНО] Пачка {b_num}/{batches_total} ({range_lbl}): запрос ИИ прерван пользователем"
                        );
                        let el_err = t_batch.elapsed().as_secs();
                        push_folder_state(&state, |j| {
                            j.elapsed_sec = el_err;
                            j.phase = "llm_aborted".to_string();
                            j.message = warn_msg.clone();
                            j.logs.push(warn_msg.clone());
                            push_live_event_obj(
                                &mut j.live,
                                &run_id,
                                "llm",
                                &warn_msg,
                                &active_model,
                                0,
                                b_cnt,
                                0,
                                cloud_only,
                                Some(&warn_msg),
                            );
                        });
                        continue 'batch_loop;
                    }
                }
            }

            for b in &combined_blocks {
                let o = b.original_text.trim();
                let t = b.translated_text.trim();
                if !b.is_deleted && !o.is_empty() && !t.is_empty() {
                    rolling_context.push(format!("{o} => {t}"));
                }
            }
            if rolling_context.len() > 16 {
                let drain_n = rolling_context.len() - 16;
                rolling_context.drain(0..drain_n);
            }

            // Save translated blocks before starting any potentially expensive render.
            let mut drafts = Vec::new();
            for (p, &(start, len)) in prepared_pages.iter_mut().zip(&page_slices) {
                let next = &combined_blocks[start..start + len];
                if next.iter().zip(&p.blocks).any(|(a, b)| {
                    a.translated_text != b.translated_text || a.romaji_text != b.romaji_text
                }) {
                    let mut page = store::page_data(next);
                    page["source_stamp"] = p.source_stamp.clone();
                    page["model"] = json!(active_model);
                    page["target_lang"] = json!(opts.target_lang);
                    page["uppercase"] = json!(opts.uppercase);
                    page["min_font_size"] = json!(opts.min_font_size);
                    page["max_font_size"] = json!(opts.max_font_size);
                    page["font_scale_pct"] = json!(cur_cfg.font_scale_pct);
                    page["default_font"] = json!(cur_cfg.default_font);
                    page["overflow_mode"] = json!(cur_cfg.overflow_mode);
                    page["detected_lang"] = json!(detected_lang);
                    drafts.push((p.fname.clone(), p.revision, page));
                    p.revision += 1;
                }
                p.blocks = next.to_vec();
            }
            if !drafts.is_empty() {
                let conflicts = store::checkpoint(&opts.output_dir, drafts)?;
                for name in &conflicts {
                    push_folder_state(&state, |j| {
                        j.logs
                            .push(format!("Конфликт версий {name}. Сохранена ручная правка."))
                    });
                }
                prepared_pages.retain(|p| !conflicts.contains(&p.fname));
                failed_files.extend(conflicts);
            }
        }

        if nsfw_local_used && !state.folder_stop_flag.load(AtomicOrd::SeqCst) {
            let note = format!(
                "🔞 Пачка {b_num}/{batches_total}: цензура облака → перевод через {active_model}"
            );
            push_folder_state(&state, |j| {
                push_live_event_obj(
                    &mut j.live,
                    &run_id,
                    "render",
                    &note,
                    &active_model,
                    0,
                    0,
                    0,
                    cloud_only,
                    Some(&note),
                );
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("nsfw_mode".into(), json!(true));
                    obj.insert("batch_index".into(), json!(b_num));
                    obj.insert("batches_total".into(), json!(batches_total));
                }
            });
        }

        // --- ЭТАП 3 ПАЧКИ: Очистка + Рендер + Запись каждой страницы пачки ---
        let pages_in_batch = prepared_pages.len().max(1) as u128;
        let avg_llm_ms_per_page = batch_llm_ms / pages_in_batch;
        let stop_requested_before_render = state.folder_stop_flag.load(AtomicOrd::SeqCst);

        for p in prepared_pages {
            if state.folder_stop_flag.load(AtomicOrd::SeqCst) {
                let page_all_translated = !p
                    .blocks
                    .iter()
                    .any(|b| needs_translation(b, &opts.target_lang));
                if !page_all_translated {
                    stopped_early = true;
                    break 'batch_loop;
                }
            }
            let idx = p.global_idx;
            let fname = p.fname;
            let mut blocks = p.blocks;
            let tr_cnt = blocks.len();

            step_started_ms.store(t_batch.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
            let el_cl = t_batch.elapsed().as_secs();
            push_folder_state(&state, |j| {
                j.elapsed_sec = el_cl;
                j.current_file = fname.clone();
                j.phase = "render".to_string();
                j.active_model = active_model.clone();
                j.message = format!(
                    "Пачка {b_num}/{batches_total} · 🎨 Вёрстка ({}/{total}): {fname}",
                    idx + 1
                );
                push_live_event_obj(
                    &mut j.live,
                    &run_id,
                    "render",
                    &format!("🎨 Вёрстка стр. {}/{total}: {fname}", idx + 1),
                    &active_model,
                    0,
                    tr_cnt,
                    tr_cnt,
                    cloud_only,
                    None,
                );
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("batch_index".into(), json!(b_num));
                    obj.insert("batches_total".into(), json!(batches_total));
                    if nsfw_local_used {
                        obj.insert("nsfw_mode".into(), json!(true));
                    }
                }
            });

            let render_cfg = state
                .config
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let st_cr = state.clone();
            let src_p_clone = p.img_path.clone();
            let dest_p_clone = p.dest_path.clone();
            let up = opts.uppercase;
            let min_fs = opts.min_font_size;
            let max_fs = opts.max_font_size;
            let scale_pct = render_cfg.font_scale_pct;
            let overflow_mode = render_cfg.overflow_mode.clone();
            let def_font_path = render_cfg.resolve_default_font_path(&state.base_dir);
            let mtime = file_stamp_ns(&p.img_path);

            let clean_render_task = tokio::task::spawn_blocking(
                move || -> Result<(Vec<TextBlock>, u128, Vec<u8>), String> {
                    let t_p = Instant::now();
                    if blocks.is_empty() {
                        let bytes = std::fs::read(&src_p_clone).map_err(|e| e.to_string())?;
                        image::load_from_memory(&bytes).map_err(|e| e.to_string())?;
                        return Ok((blocks, t_p.elapsed().as_millis(), bytes));
                    }
                    let rgb = image::open(&src_p_clone)
                        .map_err(|e| format!("Ошибка чтения {src_p_clone:?}: {e}"))?
                        .to_rgb8();
                    let mut cguard = st_cr
                        .cleaner_engine
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    if cguard.is_none() {
                        *cguard = Some(RustCleanerEngine::load(&st_cr.base_dir, true));
                    }
                    let src_str = src_p_clone.to_string_lossy().to_string();
                    let clean_res = cguard
                        .as_mut()
                        .expect("cleaner init")
                        .clean_image(
                            &rgb,
                            &blocks,
                            &CleanOptions {
                                skip_untranslated: true,
                                ..Default::default()
                            },
                            Some(&src_str),
                            mtime,
                        )
                        .map_err(|e| e.to_string())?;

                    let render_res = st_cr
                        .renderer
                        .render_page(
                            &clean_res.cleaned,
                            &mut blocks,
                            &RenderOptions {
                                min_font_size: min_fs,
                                max_font_size: max_fs,
                                font_scale_pct: scale_pct,
                                uppercase: up,
                                overflow_mode,
                                default_font_path: def_font_path,
                            },
                        )
                        .map_err(|e| e.to_string())?;

                    drop(cguard);
                    let bytes = store::encode(&dest_p_clone, &render_res.rendered)?;
                    Ok((blocks, t_p.elapsed().as_millis(), bytes))
                },
            )
            .await;

            let (blocks_after, page_ms, bytes) = match clean_render_task {
                Ok(Ok(pair)) => pair,
                Ok(Err(err)) => {
                    failed_files.push(fname.clone());
                    let err_msg = format!("[ОШИБКА РЕНДЕРА] {fname}: {err} — страница пропущена");
                    tracing::error!("{}", err_msg);
                    let el_err = t_batch.elapsed().as_secs();
                    push_folder_state(&state, |j| {
                        j.elapsed_sec = el_err;
                        j.current_file = fname.clone();
                        j.phase = "page_error".to_string();
                        j.message = err_msg.clone();
                        j.logs.push(err_msg.clone());
                        push_live_event_obj(
                            &mut j.live,
                            &run_id,
                            "render",
                            &err_msg,
                            &active_model,
                            0,
                            tr_cnt,
                            0,
                            cloud_only,
                            Some(&err_msg),
                        );
                    });
                    continue;
                }
                Err(join_err) => {
                    failed_files.push(fname.clone());
                    let err_msg = format!(
                        "[ПАНИКА КЛИНЕРА/РЕНДЕРА] {fname}: {join_err} — страница пропущена"
                    );
                    tracing::error!("{}", err_msg);
                    let el_err = t_batch.elapsed().as_secs();
                    push_folder_state(&state, |j| {
                        j.elapsed_sec = el_err;
                        j.current_file = fname.clone();
                        j.phase = "page_error".to_string();
                        j.message = err_msg.clone();
                        j.logs.push(err_msg.clone());
                        push_live_event_obj(
                            &mut j.live,
                            &run_id,
                            "render",
                            &err_msg,
                            &active_model,
                            0,
                            tr_cnt,
                            0,
                            cloud_only,
                            Some(&err_msg),
                        );
                    });
                    continue;
                }
            };

            let mut page = store::page_data(&blocks_after);
            page["model"] = json!(active_model);
            page["target_lang"] = json!(opts.target_lang);
            page["detected_lang"] = json!(detected_lang);
            page["uppercase"] = json!(opts.uppercase);
            page["min_font_size"] = json!(opts.min_font_size);
            page["max_font_size"] = json!(opts.max_font_size);
            page["font_scale_pct"] = json!(scale_pct);
            page["default_font"] = json!(render_cfg.default_font);
            page["overflow_mode"] = json!(render_cfg.overflow_mode);
            if let Err(err) = store::publish(
                &p.img_path,
                &p.dest_path,
                p.revision,
                &p.source_stamp,
                page,
                &bytes,
            ) {
                failed_files.push(fname.clone());
                push_folder_state(&state, |j| {
                    j.logs.push(format!("[Ошибка записи] {fname}: {err}"))
                });
                continue;
            }

            store::mirror(
                &state,
                &p.img_path,
                &opts.target_lang,
                &p.source_stamp,
                &blocks_after,
            );
            processed += 1;
            step_started_ms.store(t_batch.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
            let el_done = t_batch.elapsed().as_secs();
            let total_step_s = p.t_page.elapsed().as_secs_f32();
            let untranslated_cnt = blocks_after
                .iter()
                .filter(|b| needs_translation(b, &opts.target_lang))
                .count();
            if untranslated_cnt > 0 {
                incomplete_files.push(fname.clone());
                missing_blocks += untranslated_cnt;
            }
            let mut ev_msg = if avg_llm_ms_per_page > 0 {
                format!(
                    "[OK] #{}/{total} {fname}: {} бл. · ИИ ~{:.1}с · вёрстка {page_ms}мс",
                    idx + 1,
                    blocks_after.len(),
                    avg_llm_ms_per_page as f32 / 1000.0,
                )
            } else if p.from_saved_manifest {
                format!(
                    "[OK] #{}/{total} {fname}: {} бл. · быстрая перерисовка {page_ms}мс",
                    idx + 1,
                    blocks_after.len(),
                )
            } else {
                format!(
                    "[OK] #{}/{total} {fname}: {} бл. · вёрстка {page_ms}мс (всего {:.1}с)",
                    idx + 1,
                    blocks_after.len(),
                    total_step_s
                )
            };
            if untranslated_cnt > 0 {
                ev_msg = ev_msg.replacen("[OK]", "[Пропуски]", 1);
                ev_msg.push_str(&format!(
                    " · ⚠️ недопереведено {untranslated_cnt} бл. (оригинал сохранён)"
                ));
            }
            let pause_after = state.folder_pause_after_page.load(AtomicOrd::SeqCst);
            push_folder_state(&state, |j| {
                j.done = processed + skipped - incomplete_files.len();
                j.elapsed_sec = el_done;
                j.current_file = fname.clone();
                j.phase = "render".to_string();
                j.message = ev_msg.clone();
                j.logs.push(ev_msg.clone());
                push_live_event_obj(
                    &mut j.live,
                    &run_id,
                    "render",
                    &ev_msg,
                    &active_model,
                    0,
                    blocks_after.len(),
                    blocks_after.len(),
                    cloud_only,
                    Some(&ev_msg),
                );
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("batch_index".into(), json!(b_num));
                    obj.insert("batches_total".into(), json!(batches_total));
                    if pause_after {
                        obj.insert("pause_after_batch".into(), json!(true));
                    }
                    if nsfw_local_used {
                        obj.insert("nsfw_mode".into(), json!(true));
                    }
                }
            });
        }
        if stop_requested_before_render
            || state.folder_stop_flag.load(AtomicOrd::SeqCst)
            || (state.folder_pause_after_page.load(AtomicOrd::SeqCst)
                && batch_idx + 1 < batches_total)
        {
            stopped_early = true;
            break 'batch_loop;
        }
    }

    if let Some(pf) = pending_prefetch.take() {
        pf.abort_untriggered.store(true, AtomicOrd::SeqCst);
        pf.abort_notify.notify_waiters();
    }

    ticker_alive.store(false, AtomicOrd::SeqCst);

    let failed_pages = failed_files.len();
    let ready = processed + skipped - incomplete_files.len();
    let final_status = if stopped_early {
        "stopped"
    } else if ready == total && failed_pages == 0 {
        "completed"
    } else if processed + skipped == 0 {
        "error"
    } else {
        "partial"
    }
    .to_owned();
    let total_ms = t_batch.elapsed().as_millis();
    let total_el = t_batch.elapsed().as_secs();
    let mut final_logs_snapshot: Vec<String> = Vec::new();
    push_folder_state(&state, |j| {
        j.status = final_status.clone();
        j.elapsed_sec = total_el;
        j.done = ready;
        j.failed_files = failed_files.clone();
        j.incomplete_files = incomplete_files.clone();
        j.missing_blocks = missing_blocks;
        j.phase = final_status.clone();
        j.message=format!("{} · готово {ready}/{total}, ошибок {failed_pages}, без перевода {missing_blocks} реплик. Время {total_el} с",
            match final_status.as_str(){"completed"=>"Глава завершена","partial"=>"Есть пропуски","stopped"=>"Остановлено",_=>"Ошибка перевода"});
        let msg_clone = j.message.clone();
        j.logs.push(msg_clone.clone());
        final_logs_snapshot = j.logs.clone();
        let stg = final_status.as_str();
        push_live_event_obj(
            &mut j.live,
            &run_id,
            stg,
            &msg_clone,
            &j.active_model.clone(),
            0,
            0,
            0,
            init_cloud_only,
            Some(&msg_clone),
        );
    });

    let report_body = format!(
        "Miko-chan Manga Studio (Rust) — TRANSLATION REPORT\nSource: {}\nOutput: {}\nTarget Lang: {}\nStatus: {}\nTotal: {} | Processed: {} | Skipped: {} | Failed: {} | Elapsed: {} ms\n\n--- LOGS ---\n{}\n",
        opts.source_dir.display(),
        opts.output_dir.display(),
        opts.target_lang,
        final_status,
        total,
        processed,
        skipped,
        failed_pages,
        total_ms,
        final_logs_snapshot.join("\n")
    );
    let report_body=format!("{report_body}\nReady: {ready}\nMissing blocks: {missing_blocks}\nFailed files:\n{}\nIncomplete files:\n{}\n",failed_files.join("\n"),incomplete_files.join("\n"));
    if let Err(e) = miko_core::atomic::atomic_write(
        &opts.output_dir.join("TRANSLATION_REPORT.txt"),
        report_body.as_bytes(),
    ) {
        push_folder_state(&state, |j| {
            j.message.push_str(&format!(" Отчёт не записан ({e})"));
            j.logs.push(j.message.clone());
        });
    }
    state.append_file_log(&format!(
        "CHAPTER SUMMARY | status={} | src={} | processed={}/{} | skipped={} | failed={} | {} ms",
        final_status,
        opts.source_dir.display(),
        processed,
        total,
        skipped,
        failed_pages,
        total_ms
    ));

    Ok(BatchFolderReport {
        status: final_status,
        total,
        processed,
        skipped,
        failed_files,
        incomplete_files,
        missing_blocks,
        total_ms,
        output_dir: opts.output_dir.to_string_lossy().to_string(),
    })
}

#[derive(Debug, Deserialize)]
pub struct TranslateFolderPayload {
    pub folder_path: String,
    pub target_lang: Option<String>,
    pub model: Option<String>,
    pub ollama_model: Option<String>,
    pub selected_files: Option<Vec<String>>,
    pub skip_existing: Option<bool>,
    pub force_retranslate: Option<bool>,
    pub detect_free_text: Option<bool>,
    pub text_filter_mode: Option<String>,
    pub skip_sfx: Option<bool>,
    pub skip_sighs: Option<bool>,
    pub min_text_length: Option<u32>,
    pub uppercase: Option<bool>,
    pub min_font_size: Option<u32>,
    pub max_font_size: Option<u32>,
    pub overflow_mode: Option<String>,
    pub font_scale_pct: Option<u32>,
    pub default_font: Option<String>,
    pub batch_pages: Option<u32>,
    pub anti_censorship_prompt: Option<bool>,
    pub translation_profile: Option<String>,
    pub pipeline_mode: Option<String>,
    pub use_image_context: Option<bool>,
}

pub async fn translate_folder(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslateFolderPayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.folder_path), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let Ok(slot) = state.folder_slot.clone().try_lock_owned() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({"detail": "Перевод папки уже выполняется"})),
        )
            .into_response();
    };

    let source_dir = unwrap_source_folder(Path::new(payload.folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Папка вне разрешённых директорий"})),
        )
            .into_response();
    }
    if !source_dir.is_dir() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Папка главы не найдена"})),
        )
            .into_response();
    }

    let mut images = collect_folder_images(&source_dir);
    if let Some(ref sel) = payload.selected_files {
        let wanted: std::collections::HashSet<String> =
            sel.iter().map(|s| s.trim().to_string()).collect();
        images.retain(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| wanted.contains(n))
        });
    }
    if images.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "В папке не найдено подходящих изображений"})),
        )
            .into_response();
    }

    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .trim()
        .to_ascii_lowercase();
    let output_dir = output_dir_for_folder(&source_dir, &t_lang);
    let _ = state.allowed_roots.register_root(&source_dir);
    let _ = state.allowed_roots.register_root(&output_dir);

    let skip_existing = payload.skip_existing.unwrap_or(true);
    let force_retranslate = payload.force_retranslate.unwrap_or(false);
    let init_manifest = if skip_existing && !force_retranslate {
        match store::read(&output_dir) {
            Ok(m) => m,
            Err(e) => return store::failure(e),
        }
    } else {
        Value::Null
    };
    let already_done = if skip_existing && !force_retranslate {
        images
            .iter()
            .filter(|p| {
                p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                    store::current(&init_manifest["pages"][n], p)
                        && is_page_fully_translated_in_manifest(
                            &init_manifest,
                            n,
                            &output_dir.join(n),
                            &t_lang,
                        )
                })
            })
            .count()
    } else {
        0
    };

    if payload.batch_pages.is_some()
        || payload.font_scale_pct.is_some()
        || payload.default_font.is_some()
        || payload.skip_sfx.is_some()
        || payload.skip_sighs.is_some()
        || payload.min_text_length.is_some()
        || payload.overflow_mode.is_some()
        || payload.anti_censorship_prompt.is_some()
        || payload.translation_profile.is_some()
        || payload.pipeline_mode.is_some()
        || payload.use_image_context.is_some()
    {
        let mut wcfg = state.config.write().unwrap_or_else(|e| e.into_inner());
        if let Some(bp) = payload.batch_pages {
            wcfg.batch_pages = bp.clamp(1, 50);
        }
        if let Some(sc) = payload.font_scale_pct {
            wcfg.font_scale_pct = sc.clamp(65, 160);
        }
        if let Some(ref df) = payload.default_font {
            wcfg.default_font = df.trim().to_string();
        }
        if let Some(v) = payload.skip_sfx {
            wcfg.skip_sfx = v;
        }
        if let Some(v) = payload.skip_sighs {
            wcfg.skip_sighs = v;
        }
        if let Some(v) = payload.min_text_length {
            wcfg.min_text_length = v.clamp(1, 50);
        }
        if let Some(ref v) = payload.overflow_mode {
            if !v.trim().is_empty() {
                wcfg.overflow_mode = v.trim().to_string();
            }
        }
        if let Some(v) = payload.anti_censorship_prompt {
            wcfg.anti_censorship_prompt = v;
        }
        if let Some(ref v) = payload.translation_profile {
            if !v.trim().is_empty() {
                wcfg.translation_profile = v.trim().to_string();
            }
        }
        if let Some(enabled) = payload.use_image_context {
            wcfg.use_image_context = enabled;
        }
        if let Some(ref v) = payload.pipeline_mode {
            if !v.trim().is_empty() {
                wcfg.pipeline_mode = v.trim().to_string();
            }
        }
        state.persist_config_if_enabled(&wcfg);
    }
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let total_images = images.len();
    let req_model = payload.ollama_model.or(payload.model);
    let init_model = req_model
        .clone()
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());
    reset_flags(&state);
    let init_run_id = next_run_id();
    let init_cloud_only = cfg.cloud_only_no_local_fallback;

    // КРИТИЧНО: выставляем статус `running` СИНХРОННО ДО возврата HTTP 200,
    // чтобы мгновенное подключение браузера к `/folder_stream` и `/folder_status` не увидела старый `idle`/`completed`!
    push_folder_state(&state, |j| {
        j.status = "running".to_string();
        j.total = total_images;
        j.done = 0;
        j.elapsed_sec = 0;
        j.failed_files.clear();
        j.incomplete_files.clear();
        j.missing_blocks = 0;
        j.current_file.clear();
        j.phase = "ocr".to_string();
        j.active_model = init_model.clone();
        j.folder_path = source_dir.to_string_lossy().to_string();
        j.source_dir = source_dir.to_string_lossy().to_string();
        j.output_dir = output_dir.to_string_lossy().to_string();
        j.target_lang = t_lang.clone();
        j.message = format!("🚀 Запуск перевода главы ({total_images} стр.)");
        j.logs.clear();
        j.logs
            .push(format!("Старт главы: {total_images} изображений"));
        j.live = json!({});
        push_live_event_obj(
            &mut j.live,
            &init_run_id,
            "ocr",
            &format!("🚀 Запуск перевода главы ({total_images} стр.)"),
            &init_model,
            0,
            0,
            0,
            init_cloud_only,
            Some(&format!("Старт главы: {total_images} стр.")),
        );
    });

    let batch_opts = BatchFolderOptions {
        source_dir: source_dir.clone(),
        output_dir: output_dir.clone(),
        images,
        target_lang: t_lang.clone(),
        model_override: req_model,
        detect_free_text: payload.detect_free_text.unwrap_or(cfg.detect_free_text),
        text_filter_mode: payload.text_filter_mode.unwrap_or(cfg.text_filter_mode),
        skip_existing,
        force_retranslate,
        uppercase: payload.uppercase.unwrap_or(cfg.uppercase),
        min_font_size: payload.min_font_size.unwrap_or(cfg.min_font_size) as i32,
        max_font_size: payload.max_font_size.unwrap_or(cfg.max_font_size) as i32,
        mock_text: None,
    };

    let st_bg = state.clone();
    let run_id = init_run_id.clone();
    tokio::spawn(async move {
        let _slot = slot;
        if let Err(err) = run_chapter(st_bg.clone(), batch_opts, run_id).await {
            tracing::error!("Ошибка фонового перевода папки: {}", err);
            push_folder_state(&st_bg, |j| {
                j.status = "error".to_string();
                j.phase = "error".to_string();
                j.message = err.clone();
                j.logs.push(format!("[ERR] {err}"));
            });
        }
    });

    Json(json!({
        "status": "started",
        "run_id":init_run_id,
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "total_images": total_images,
        "already_translated": already_done,
        "remaining_images": total_images.saturating_sub(already_done),
        "target_lang": t_lang,
    }))
    .into_response()
}

pub async fn folder_stop(State(state): State<Arc<AppState>>) -> Json<Value> {
    let active = state
        .folder_job
        .read()
        .is_ok_and(|j| matches!(j.status.as_str(), "running" | "starting" | "stopping"));
    if !active {
        return Json(json!({
            "status": "idle",
            "message": "Пакетный перевод сейчас не выполняется."
        }));
    }
    push_folder_state(&state, |j| {
        if !matches!(j.status.as_str(), "running" | "starting" | "stopping") {
            return;
        }
        state.folder_stop_flag.store(true, AtomicOrd::SeqCst);
        state.folder_pause_flag.store(false, AtomicOrd::SeqCst);
        state.folder_stop_notify.notify_waiters();
        j.status = "stopping".to_string();
        j.phase = "stopping".to_string();
        j.message = "Остановка и сохранение прогресса...".to_string();
        let run_id_now = j
            .live
            .get("run_id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let model_now = j.active_model.clone();
        let cloud_only_now = j
            .live
            .get("cloud_only")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        push_live_event_obj(
            &mut j.live,
            &run_id_now,
            "stopping",
            "⏸ Остановка: прерываю текущий запрос и сохраняю готовое...",
            &model_now,
            0,
            0,
            0,
            cloud_only_now,
            Some("⏸ Нажата пауза: сохраняю переведённые фразы в кэш и готовые страницы"),
        );
    });
    Json(json!({
        "status": "stopping",
        "message": "Запрос на остановку отправлен."
    }))
}

#[derive(Debug, Deserialize)]
pub struct FolderControlPayload {
    pub action: String,
    pub model: Option<String>,
    pub cloud_only: Option<bool>,
}

pub async fn folder_control(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<FolderControlPayload>,
) -> Response {
    let act = payload.action.trim().to_ascii_lowercase();
    match act.as_str() {
        "pause" => {
            state.folder_pause_flag.store(true, AtomicOrd::SeqCst);
            push_folder_state(&state, |j| {
                j.phase = "paused".to_string();
                j.message = "Пауза после текущей страницы".to_string();
            });
            Json(json!({"status": "ok", "action": act})).into_response()
        }
        "resume" => {
            state.folder_pause_flag.store(false, AtomicOrd::SeqCst);
            push_folder_state(&state, |j| {
                j.phase = "running".to_string();
                j.message = "Возобновление пакетного перевода".to_string();
            });
            Json(json!({"status": "ok", "action": act, "message": "Перевод возобновлён"}))
                .into_response()
        }
        "pause_after_batch" => {
            let prev = state.folder_pause_after_page.load(AtomicOrd::SeqCst);
            let next = !prev;
            state.folder_pause_after_page.store(next, AtomicOrd::SeqCst);
            push_folder_state(&state, |j| {
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("pause_after_batch".to_string(), json!(next));
                }
                j.logs.push(format!(
                    "Остановка после текущей пачки -> {}",
                    if next { "ВКЛ" } else { "ВЫКЛ" }
                ));
            });
            Json(json!({
                "status": "ok",
                "action": act,
                "pause_after_batch": next,
                "message": if next {
                    "Остановлю перевод после завершения текущей пачки"
                } else {
                    "Отложенная пауза отменена"
                }
            }))
            .into_response()
        }
        "abort_request" => {
            state.folder_abort_step.notify_waiters();
            push_folder_state(&state, |j| {
                j.logs
                    .push("⏭ Прерывание текущего запроса ИИ...".to_string());
            });
            Json(json!({
                "status": "ok",
                "action": act,
                "message": "Текущий запрос ИИ прерван"
            }))
            .into_response()
        }
        "skip_stage" => {
            let reviewing = state
                .folder_job
                .read()
                .is_ok_and(|job| job.phase == "proofread");
            if reviewing {
                state.folder_abort_step.notify_waiters();
            }
            Json(json!({
                "status": "ok",
                "action": act,
                "message": if reviewing { "Вычитка пачки пропущена" } else { "Этот этап нельзя пропустить" }
            })).into_response()
        }
        "toggle_cloud_only" => {
            let new_val = {
                let mut cfg = state.config.write().unwrap_or_else(|e| e.into_inner());
                let v = payload
                    .cloud_only
                    .unwrap_or(!cfg.cloud_only_no_local_fallback);
                cfg.cloud_only_no_local_fallback = v;
                state.persist_config_if_enabled(&cfg);
                v
            };
            push_folder_state(&state, |j| {
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("cloud_only".to_string(), json!(new_val));
                }
                j.logs.push(format!(
                    "Только облако -> {}",
                    if new_val { "ВКЛ" } else { "ВЫКЛ" }
                ));
            });
            Json(json!({
                "status": "ok",
                "action": act,
                "cloud_only": new_val,
                "message": if new_val {
                    "Режим «Только облако» включён (без локальной Ollama)"
                } else {
                    "Локальный резерв ИИ снова разрешён"
                }
            }))
            .into_response()
        }
        "switch_model" => {
            let Some(m) = payload
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"detail": "Не указана модель для переключения"})),
                )
                    .into_response();
            };
            if let Ok(mut cfg) = state.config.write() {
                cfg.selected_model = m.to_string();
                state.persist_config_if_enabled(&cfg);
            }
            if let Ok(mut dyn_m) = state.folder_dynamic_model.write() {
                *dyn_m = Some(m.to_string());
            }
            state.translator.reset_censorship_bypass();
            push_folder_state(&state, |j| {
                j.active_model = m.to_string();
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("model".to_string(), json!(m));
                }
                j.logs.push(format!("Смена модели -> {m}"));
            });
            Json(json!({
                "status": "ok",
                "action": act,
                "active_model": m,
                "message": format!("Модель на лету переключена на {m}")
            }))
            .into_response()
        }
        _ => (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": format!("Неизвестное действие: {act}")})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct PageBlocksPayload {
    pub source_path: String,
    pub source_dir: Option<String>,
    pub target_lang: Option<String>,
    pub expected_revision: Option<u64>,
    pub force_rescan: Option<bool>,
    pub detect_free_text: Option<bool>,
    pub text_filter_mode: Option<String>,
    pub skip_sighs: Option<bool>,
    pub skip_sfx: Option<bool>,
    pub min_text_length: Option<u32>,
}

pub async fn page_blocks(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<PageBlocksPayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.source_path), "source_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    if let Some(ref sd) = payload.source_dir {
        if let Err(err) = reject_unc_path(Some(sd), "source_dir") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let src_p = PathBuf::from(payload.source_path.trim());
    if !src_p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Файл страницы не найден"})),
        )
            .into_response();
    }
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь вне разрешённых директорий"})),
        )
            .into_response();
    }

    let source_dir = payload
        .source_dir
        .as_deref()
        .map(|s| unwrap_source_folder(Path::new(s.trim())))
        .unwrap_or_else(|| unwrap_source_folder(src_p.parent().unwrap_or(Path::new("."))));
    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .trim()
        .to_ascii_lowercase();
    let output_dir = output_dir_for_folder(&source_dir, &t_lang);
    let fname = src_p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("page.png")
        .to_string();

    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail":"Папка вне разрешённых директорий"})),
        )
            .into_response();
    }
    let manifest = match store::read(&output_dir) {
        Ok(m) => m,
        Err(e) => return store::failure(e),
    };
    let page = &manifest["pages"][&fname];
    let stamp = store::stamp(&src_p);
    let version = store::info(&manifest, &fname);
    let force_rescan = payload.force_rescan.unwrap_or(false);
    if force_rescan
        && payload
            .expected_revision
            .is_some_and(|r| r != store::revision(page))
    {
        return store::failure("Конфликт версий при повторном распознавании");
    }

    if !force_rescan
        && store::current(page, &src_p)
        && manifest["target_lang"]
            .as_str()
            .is_none_or(|l| l.eq_ignore_ascii_case(&t_lang))
    {
        if let Some(raw_blocks) = manifest["pages"][&fname]["blocks"].as_array() {
            if let Ok(mut blocks) =
                serde_json::from_value::<Vec<TextBlock>>(Value::Array(raw_blocks.clone()))
            {
                for b in &mut blocks {
                    normalize_clean_bbox(b);
                    if b.romaji_text.trim().is_empty() && !b.original_text.trim().is_empty() {
                        b.romaji_text = kana_to_romaji(b.original_text.trim());
                    }
                }
                return Json(json!({
                    "status": "ok",
                    "version":version,
                    "cached": true,
                    "source_path": src_p.to_string_lossy(),
                    "blocks_count": blocks.len(),
                    "detected_lang": manifest["pages"][&fname]["detected_lang"].as_str().unwrap_or("ja"),
                    "blocks": blocks,
                }))
                .into_response();
            }
        }
    }

    // OCR скан исходника
    let st_ocr = state.clone();
    let src_clone = src_p.clone();
    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let det_free = payload.detect_free_text.unwrap_or(cfg.detect_free_text);
    let tf_mode = payload.text_filter_mode.unwrap_or(cfg.text_filter_mode);
    let skip_sfx = payload.skip_sfx.unwrap_or(cfg.skip_sfx);
    let skip_sighs = payload.skip_sighs.unwrap_or(cfg.skip_sighs);
    let min_tlen = (payload.min_text_length.unwrap_or(cfg.min_text_length) as usize).max(1);

    let ocr_res = tokio::task::spawn_blocking(move || -> Result<Vec<TextBlock>, String> {
        let rgb = image::open(&src_clone)
            .map_err(|e| format!("Ошибка чтения изображения: {e}"))?
            .to_rgb8();
        let mut g = st_ocr.ocr_engine.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            let eng = RustOcrEngine::load(&st_ocr.base_dir, true).map_err(|e| e.to_string())?;
            *g = Some(eng);
        }
        let res = g
            .as_mut()
            .expect("ocr init")
            .process_rgb_image(
                &rgb,
                &OcrOptions {
                    detect_free_text: det_free,
                    text_filter_mode: tf_mode,
                    min_text_length: min_tlen,
                    skip_sfx,
                    skip_sighs,
                    ..Default::default()
                },
            )
            .map_err(|e| e.to_string())?;
        Ok(res.blocks)
    })
    .await;

    match ocr_res {
        Ok(Ok(mut blocks)) => {
            for b in &mut blocks {
                normalize_clean_bbox(b);
                if b.romaji_text.trim().is_empty() && !b.original_text.trim().is_empty() {
                    b.romaji_text = kana_to_romaji(b.original_text.trim());
                }
            }
            let new_page = json!({
                "source_stamp":stamp,"target_lang":t_lang,
                "blocks_count": blocks.len(),
                "free_text_count": blocks.iter().filter(|b| b.is_free_text).count(),
                "detected_lang": "ja",
                "updated_at": unix_ts_now(),
                "blocks": blocks,
            });
            if store::stamp(&src_p) != stamp {
                return store::failure("Конфликт версий исходника");
            }
            let rev = store::revision(page);
            match store::checkpoint(&output_dir, vec![(fname.clone(), rev, new_page)]) {
                Ok(conflicts) if conflicts.is_empty() => {}
                Ok(_) => return store::failure("Конфликт версий при распознавании"),
                Err(e) => return store::failure(e),
            }
            let version = store::info(&load_manifest(&output_dir), &fname);
            if version["revision"] != rev + 1 {
                return store::failure("Конфликт версий после распознавания");
            }
            Json(json!({
                "status": "ok",
                "version":version,
                "cached": false,
                "source_path": src_p.to_string_lossy(),
                "blocks_count": blocks.len(),
                "detected_lang": "ja",
                "blocks": blocks,
            }))
            .into_response()
        }
        Ok(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct PageRomajiPayload {
    pub blocks: Vec<TextBlock>,
}

pub async fn page_romaji(Json(payload): Json<PageRomajiPayload>) -> Json<Value> {
    let mut blocks = payload.blocks;
    for b in &mut blocks {
        if !b.original_text.trim().is_empty() {
            b.romaji_text = kana_to_romaji(b.original_text.trim());
        }
    }
    Json(json!({
        "status": "ok",
        "blocks": blocks,
    }))
}

#[derive(Debug, Deserialize)]
pub struct TranslateManualRegionPayload {
    pub source_path: String,
    pub expected_revision: Option<u64>,
    pub dest_path: Option<String>,
    pub source_dir: Option<String>,
    pub bbox: [i32; 4],
    pub lang: Option<String>,
    pub target_lang: Option<String>,
    pub text: Option<String>,
    pub model: Option<String>,
    pub ollama_model: Option<String>,
    pub use_vlm_ocr: Option<bool>,
    pub uppercase: Option<bool>,
    pub min_font_size: Option<u32>,
    pub max_font_size: Option<u32>,
    pub overflow_mode: Option<String>,
    pub return_image: Option<bool>,
    pub image_format: Option<String>,
    #[serde(default)]
    pub blocks: Vec<TextBlock>,
}

pub async fn translate_manual_region(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslateManualRegionPayload>,
) -> Response {
    let _ = (&payload.lang, payload.use_vlm_ocr);
    if let Err(err) = reject_unc_path(Some(&payload.source_path), "source_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    if let Some(ref dp) = payload.dest_path {
        if let Err(err) = reject_unc_path(Some(dp), "dest_path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    if let Some(ref sd) = payload.source_dir {
        if let Err(err) = reject_unc_path(Some(sd), "source_dir") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
    }
    let src_p = PathBuf::from(payload.source_path.trim());
    if !src_p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Файл изображения не найден"})),
        )
            .into_response();
    }
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь вне разрешённых директорий"})),
        )
            .into_response();
    }
    if let Some(ref sd) = payload
        .source_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let sd_path = unwrap_source_folder(Path::new(sd));
        if !state.allowed_roots.is_within_allowed_roots(&sd_path) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail": "Папка source_dir вне разрешённых директорий"})),
            )
                .into_response();
        }
    }

    let supplied_text = payload
        .text
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_string();

    let st_ocr = state.clone();
    let src_c = src_p.clone();
    let bb = payload.bbox;
    let supplied_clone = supplied_text.clone();
    let ocr_out =
        tokio::task::spawn_blocking(move || -> Result<(String, [i32; 4], bool), String> {
            let rgb = image::open(&src_c).map_err(|e| e.to_string())?.to_rgb8();
            let (iw, ih) = (rgb.width() as i32, rgb.height() as i32);
            if iw <= 1 || ih <= 1 {
                return Err("Некорректные размеры изображения".to_string());
            }
            let x1 = bb[0].clamp(0, iw - 2);
            let y1 = bb[1].clamp(0, ih - 2);
            let x2 = bb[2].clamp(x1 + 1, iw);
            let y2 = bb[3].clamp(y1 + 1, ih);
            let clamped = [x1, y1, x2, y2];
            let is_closed_bubble = miko_ocr::verify_closed_bubble_cavity(&rgb, clamped);
            if !supplied_clone.is_empty() {
                return Ok((supplied_clone, clamped, is_closed_bubble));
            }
            let mut g = st_ocr.ocr_engine.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                let eng = RustOcrEngine::load(&st_ocr.base_dir, true).map_err(|e| e.to_string())?;
                *g = Some(eng);
            }
            let txt = g
                .as_mut()
                .expect("ocr init")
                .recognize_manual_region(&rgb, clamped)
                .map_err(|e| e.to_string())?;
            Ok((txt, clamped, is_closed_bubble))
        })
        .await;

    let (orig_text, clamped_bbox, is_closed_bubble) = match ocr_out {
        Ok(Ok(res)) => res,
        Ok(Err(e)) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": e})),
            )
                .into_response()
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": e.to_string()})),
            )
                .into_response()
        }
    };

    let cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let eff_folder = payload
        .source_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .trim()
        .to_ascii_lowercase();
    let model = payload
        .ollama_model
        .or(payload.model)
        .filter(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());

    let mut prompt_cfg = crate::prompt_config_from_app(&cfg);
    prompt_cfg.custom_context_prompt = miko_translator::compose_context_with_series_hint(
        &cfg.custom_context_prompt,
        eff_folder.as_deref().map(Path::new),
    );
    prompt_cfg.canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();

    let global_g = state
        .db
        .load_glossary("global")
        .unwrap_or_else(|_| cfg.glossary.clone());
    let folder_g = eff_folder
        .as_deref()
        .map(|fp| {
            let src_dir = unwrap_source_folder(Path::new(fp));
            state
                .db
                .load_glossary(&format!(
                    "folder:{}",
                    src_dir.to_string_lossy().trim().to_ascii_lowercase()
                ))
                .unwrap_or_default()
        })
        .unwrap_or_default();
    let merged_user_g = merge_glossaries(&global_g, &folder_g);
    let auto_lock_g: Vec<miko_core::GlossaryEntry> = if cfg.name_lock {
        eff_folder
            .as_deref()
            .and_then(|fp| {
                let src_dir = unwrap_source_folder(Path::new(fp));
                let out_dir = output_dir_for_folder(&src_dir, &t_lang);
                let man = load_manifest(&out_dir);
                man.get("name_lock")
                    .cloned()
                    .and_then(|v| serde_json::from_value(v).ok())
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let merged_glossary = merge_glossaries(&auto_lock_g, &merged_user_g);

    let (translated_text, active_model) = if orig_text.trim().is_empty() {
        (String::new(), model.clone())
    } else {
        match state
            .translator
            .translate_single_text_with_prompts(
                &orig_text,
                &t_lang,
                &model,
                &cfg.local_fallback_model_multilang,
                cfg.cloud_only_no_local_fallback,
                &cfg.unsloth_url,
                &cfg.unsloth_api_key,
                &merged_glossary,
                &prompt_cfg,
                false,
                Some(&state.db),
            )
            .await
        {
            Ok((tr, res)) => (tr, res.active_model),
            Err(err) => {
                tracing::warn!("translate_manual_region fallback to editable empty block: {err}");
                (String::new(), model.clone())
            }
        }
    };

    let dest_p = payload
        .dest_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let base_dir = eff_folder
                .as_deref()
                .map(|s| unwrap_source_folder(Path::new(s)))
                .unwrap_or_else(|| unwrap_source_folder(src_p.parent().unwrap_or(Path::new("."))));
            let out_dir = output_dir_for_folder(&base_dir, &t_lang);
            let _ = state.allowed_roots.register_root(&out_dir);
            let fname = src_p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("page.png");
            out_dir.join(fname)
        });
    let dest_parent = dest_p
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(&dest_p);
    if !state.allowed_roots.is_within_allowed_roots(dest_parent) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Путь dest_path вне разрешённых директорий"})),
        )
            .into_response();
    }

    let source_stamp = store::stamp(&src_p);
    let expected = match store::edit_snapshot(&src_p, &dest_p, payload.expected_revision) {
        Ok(r) => r,
        Err(e) => return store::failure(e),
    };
    let mut blocks = payload.blocks;
    for b in &mut blocks {
        normalize_clean_bbox(b);
    }

    let romaji_val = kana_to_romaji(&orig_text);
    let existing_match_idx = blocks.iter().position(|b| {
        miko_ocr::box_iou(b.bbox, clamped_bbox) >= 0.60
            && (b.is_deleted || b.translated_text.trim().is_empty())
    });

    let target_block_id = if let Some(idx) = existing_match_idx {
        let blk = &mut blocks[idx];
        blk.bbox = clamped_bbox;
        blk.clean_bbox = Some(clamped_bbox);
        blk.text_bbox = None;
        blk.original_text = orig_text.clone();
        blk.romaji_text = romaji_val;
        blk.translated_text = translated_text.clone();
        blk.is_deleted = false;
        blk.skip_reason = None;
        blk.is_free_text = !is_closed_bubble;
        blk.confidence = blk.confidence.max(1.0);
        normalize_clean_bbox(blk);
        blk.id
    } else {
        let new_id = blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
        let mut blk = TextBlock {
            id: new_id,
            bbox: clamped_bbox,
            clean_bbox: Some(clamped_bbox),
            original_text: orig_text.clone(),
            romaji_text: romaji_val,
            translated_text: translated_text.clone(),
            is_free_text: !is_closed_bubble,
            confidence: 1.0,
            ..Default::default()
        };
        normalize_clean_bbox(&mut blk);
        blocks.push(blk);
        new_id
    };

    let st_clone = state.clone();
    let uppercase = payload.uppercase.unwrap_or(cfg.uppercase);
    let min_fs = payload.min_font_size.unwrap_or(cfg.min_font_size) as i32;
    let max_fs = payload.max_font_size.unwrap_or(cfg.max_font_size) as i32;
    let overflow_mode = payload
        .overflow_mode
        .unwrap_or_else(|| cfg.overflow_mode.clone());
    let ret_img = payload.return_image.unwrap_or(true);
    let img_fmt = payload.image_format.unwrap_or_else(|| "webp".to_string());
    let t_lang_for_cache = t_lang.clone();

    let render_out = tokio::task::spawn_blocking(move || -> Result<_, String> {
        let rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования изображения: {e}"))?
            .to_rgb8();
        let src_str = src_p.to_string_lossy().to_string();
        let mtime = file_stamp_ns(&src_p);
        let mut cguard = st_clone
            .cleaner_engine
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cguard.is_none() {
            *cguard = Some(RustCleanerEngine::load(&st_clone.base_dir, true));
        }
        let clean_res = cguard
            .as_mut()
            .expect("cleaner init")
            .clean_image(
                &rgb,
                &blocks,
                &CleanOptions {
                    skip_untranslated: true,
                    ..Default::default()
                },
                Some(&src_str),
                mtime,
            )
            .map_err(|e| e.to_string())?;
        let default_font_path = cfg.resolve_default_font_path(&st_clone.base_dir);
        let render_res = st_clone
            .renderer
            .render_page(
                &clean_res.cleaned,
                &mut blocks,
                &RenderOptions {
                    min_font_size: min_fs,
                    max_font_size: max_fs,
                    font_scale_pct: cfg.font_scale_pct,
                    uppercase,
                    overflow_mode,
                    default_font_path,
                },
            )
            .map_err(|e| e.to_string())?;
        let mut page = store::page_data(&blocks);
        page["target_lang"] = json!(t_lang_for_cache);
        let version = store::publish(
            &src_p,
            &dest_p,
            expected,
            &source_stamp,
            page,
            &store::encode(&dest_p, &render_res.rendered)?,
        )?;
        let b64_opt = if ret_img {
            Some(crate::studio::encode_rgb_to_data_url(
                &render_res.rendered,
                &img_fmt,
            )?)
        } else {
            None
        };
        Ok((blocks, b64_opt, dest_p, version))
    })
    .await;

    match render_out {
        Ok(Ok((blocks_done, b64_opt, dp, version))) => {
            let updated_or_new_blk = blocks_done
                .iter()
                .find(|b| b.id == target_block_id)
                .cloned()
                .or_else(|| blocks_done.last().cloned());
            Json(json!({
                "status": "ok",
                "version":version,
                "block": updated_or_new_blk,
                "new_block": updated_or_new_blk,
                "blocks": blocks_done,
                "saved_output_path": dp.to_string_lossy(),
                "translated_image": b64_opt,
                "original_text": orig_text,
                "translated_text": translated_text,
                "active_model": active_model,
            }))
            .into_response()
        }
        Ok(Err(e)) => store::failure(e),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct FolderFindReplacePayload {
    pub folder_path: String,
    pub target_lang: Option<String>,
    pub find_text: String,
    pub replace_text: Option<String>,
    pub match_case: Option<bool>,
    pub search_in: Option<String>,
    pub dry_run: Option<bool>,
}

pub async fn folder_find_replace(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<FolderFindReplacePayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.folder_path), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let find_q = payload.find_text.trim();
    if find_q.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Поле 'find_text' не может быть пустым"})),
        )
            .into_response();
    }
    let source_dir = unwrap_source_folder(Path::new(payload.folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Папка вне разрешённых директорий"})),
        )
            .into_response();
    }

    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".to_string())
        .trim()
        .to_ascii_lowercase();
    let output_dir = output_dir_for_folder(&source_dir, &t_lang);
    let mut manifest = match store::read(&output_dir) {
        Ok(m) => m,
        Err(e) => return store::failure(e),
    };
    let dry_run = payload.dry_run.unwrap_or(true);
    let match_case = payload.match_case.unwrap_or(false);
    let search_orig = payload
        .search_in
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("original"));
    let repl = payload.replace_text.as_deref().unwrap_or("");

    let Ok(re) = RegexBuilder::new(&regex::escape(find_q))
        .case_insensitive(!match_case)
        .build()
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Некорректный шаблон поиска"})),
        )
            .into_response();
    };

    let t0 = Instant::now();
    let mut matches = Vec::new();
    let mut affected_pages: Vec<String> = Vec::new();

    if let Some(pages_obj) = manifest.get_mut("pages").and_then(|v| v.as_object_mut()) {
        let mut page_keys: Vec<String> = pages_obj.keys().cloned().collect();
        page_keys.sort_by(|a, b| natural_cmp(a, b));

        for key in page_keys {
            let Some(page_val) = pages_obj.get_mut(&key) else {
                continue;
            };
            let Some(blocks_val) = page_val.get("blocks").cloned() else {
                continue;
            };
            let Ok(mut blocks) = serde_json::from_value::<Vec<TextBlock>>(blocks_val) else {
                continue;
            };
            let mut page_changed = false;
            for blk in &mut blocks {
                let target_field = if search_orig {
                    &blk.original_text
                } else {
                    &blk.translated_text
                };
                if re.is_match(target_field) {
                    let preview_after = re.replace_all(target_field, repl).to_string();
                    matches.push(json!({
                        "page": key,
                        "block_id": blk.id,
                        "before": target_field,
                        "after": preview_after,
                    }));
                    if !dry_run {
                        if search_orig {
                            blk.original_text = preview_after;
                        } else {
                            blk.translated_text = preview_after;
                        }
                        page_changed = true;
                    }
                }
            }
            if !dry_run && page_changed {
                page_val["blocks"] = json!(blocks);
                page_val["updated_at"] = json!(unix_ts_now());
                affected_pages.push(key);
            }
        }
    }

    let mut rerendered_count = 0usize;
    if !dry_run && !affected_pages.is_empty() {
        let cfg = state
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for rel_key in &affected_pages {
            let src_p = source_dir.join(rel_key);
            if !src_p.is_file()
                || !state.allowed_roots.is_within_allowed_roots(&src_p)
                || src_p.file_name().and_then(|n| n.to_str()) != Some(rel_key.as_str())
            {
                return store::failure("Недоступен исходник для замены");
            }
            if !store::current(&manifest["pages"][rel_key], &src_p) {
                return store::failure("Конфликт версий исходника");
            }
            let expected = store::revision(&manifest["pages"][rel_key]);
            let source_stamp = store::stamp(&src_p);
            let Ok(mut blocks) = serde_json::from_value::<Vec<TextBlock>>(
                manifest["pages"][rel_key]["blocks"].clone(),
            ) else {
                continue;
            };
            let dest_p = output_dir.join(rel_key);
            let st_cr = state.clone();
            let src_c = src_p.clone();
            let dest_c = dest_p.clone();
            let up = cfg.uppercase;
            let min_fs = cfg.min_font_size as i32;
            let max_fs = cfg.max_font_size as i32;
            let scale_pct = cfg.font_scale_pct;
            let def_font = cfg.resolve_default_font_path(&state.base_dir);
            let ov = cfg.overflow_mode.clone();

            let rr = tokio::task::spawn_blocking(move || -> Result<(), String> {
                let rgb = image::open(&src_c).map_err(|e| e.to_string())?.to_rgb8();
                let src_str = src_c.to_string_lossy().to_string();
                let mtime = file_stamp_ns(&src_c);
                let mut cg = st_cr
                    .cleaner_engine
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if cg.is_none() {
                    *cg = Some(RustCleanerEngine::load(&st_cr.base_dir, true));
                }
                let clean_res = cg
                    .as_mut()
                    .expect("cleaner init")
                    .clean_image(
                        &rgb,
                        &blocks,
                        &CleanOptions {
                            skip_untranslated: true,
                            ..Default::default()
                        },
                        Some(&src_str),
                        mtime,
                    )
                    .map_err(|e| e.to_string())?;
                let render_res = st_cr
                    .renderer
                    .render_page(
                        &clean_res.cleaned,
                        &mut blocks,
                        &RenderOptions {
                            min_font_size: min_fs,
                            max_font_size: max_fs,
                            font_scale_pct: scale_pct,
                            uppercase: up,
                            overflow_mode: ov,
                            default_font_path: def_font,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                if let Some(par) = dest_c.parent() {
                    let _ = std::fs::create_dir_all(par);
                }
                store::publish(
                    &src_c,
                    &dest_c,
                    expected,
                    &source_stamp,
                    store::page_data(&blocks),
                    &store::encode(&dest_c, &render_res.rendered)?,
                )?;
                Ok(())
            })
            .await;

            match rr {
                Ok(Ok(())) => rerendered_count += 1,
                Ok(Err(e)) => return store::failure(e),
                Err(e) => return store::failure(e),
            }
        }
    }

    Json(json!({
        "status": "ok",
        "dry_run": dry_run,
        "matches_count": matches.len(),
        "affected_pages_count": affected_pages.len(),
        "rerendered_pages_count": rerendered_count,
        "processing_time_sec": (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
        "matches": matches,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
pub struct FolderQuery {
    pub folder_path: String,
    pub target_lang: Option<String>,
}

pub async fn folder_report(
    State(state): State<Arc<AppState>>,
    Query(q): Query<FolderQuery>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&q.folder_path), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let source_dir = unwrap_source_folder(Path::new(q.folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Папка вне разрешённых директорий"})),
        )
            .into_response();
    }
    let t_lang = q.target_lang.unwrap_or_else(|| "ru".to_string());
    let output_dir = output_dir_for_folder(&source_dir, &t_lang);
    let manifest = match store::read(&output_dir) {
        Ok(m) => m,
        Err(e) => return store::failure(e),
    };
    let mut ready = 0;

    let mut total_blocks = 0usize;
    let mut free_blocks = 0usize;
    let mut pages_summary = Vec::new();
    for src in collect_folder_images(&source_dir) {
        let Ok(k) = store::key(&src) else { continue };
        let p = &manifest["pages"][k];
        let done = store::current(p, &src)
            && is_page_fully_translated_in_manifest(&manifest, k, &output_dir.join(k), &t_lang);
        if done {
            ready += 1;
        }
        let bc = p["blocks_count"].as_u64().unwrap_or(0) as usize;
        let fc = p["free_text_count"].as_u64().unwrap_or(0) as usize;
        total_blocks += bc;
        free_blocks += fc;
        pages_summary.push(json!({
            "page": k,
            "is_translated":done,
            "missing_blocks":store::info(&manifest,k)["missing_blocks"],
            "blocks_count": bc,
            "free_text_count": fc,
            "model": p["model"],
        }));
    }

    Json(json!({
        "status": "ok",
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "translated_pages":ready,
        "total_pages":pages_summary.len(),
        "total_blocks": total_blocks,
        "free_text_blocks": free_blocks,
        "pages": pages_summary,
    }))
    .into_response()
}

pub async fn chapter_book(
    State(state): State<Arc<AppState>>,
    Query(q): Query<FolderQuery>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&q.folder_path), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let source_dir = unwrap_source_folder(Path::new(q.folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Папка вне разрешённых директорий"})),
        )
            .into_response();
    }
    let t_lang = q.target_lang.unwrap_or_else(|| "ru".to_string());
    let output_dir = output_dir_for_folder(&source_dir, &t_lang);
    let manifest = load_manifest(&output_dir);

    let mut book_pages = Vec::new();
    let mut script_lines = Vec::new();
    if let Some(pages) = manifest["pages"].as_object() {
        let mut keys: Vec<&String> = pages.keys().collect();
        keys.sort_by(|a, b| natural_cmp(a, b));
        for k in keys {
            script_lines.push(format!("=== {k} ==="));
            let blocks = pages[k]["blocks"].clone();
            if let Some(arr) = blocks.as_array() {
                for b in arr {
                    let tr = b["translated_text"].as_str().unwrap_or("").trim();
                    let orig = b["original_text"].as_str().unwrap_or("").trim();
                    if !tr.is_empty() || !orig.is_empty() {
                        script_lines.push(format!("[{}] {} || {}", b["id"], orig, tr));
                    }
                }
            }
            book_pages.push(json!({
                "page": k,
                "blocks": blocks,
            }));
        }
    }

    Json(json!({
        "status": "ok",
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "pages": book_pages,
        "script_text": script_lines.join("\n"),
    }))
    .into_response()
}

/// Возвращает полный совместимый с `web_studio.html` список страниц главы и кэшированных блоков.
pub fn inspect_folder_pages_json(state: &AppState, raw_dir: &Path, target_lang: &str) -> Value {
    let t_lang = match target_lang.trim().to_ascii_lowercase().as_str() {
        "ru" => "ru",
        "romaji" => "romaji",
        _ => "en",
    };
    let _ = state.allowed_roots.register_root(raw_dir);
    let source_dir = unwrap_source_folder(raw_dir);
    let output_dir = output_dir_for_folder(&source_dir, t_lang);
    let _ = state.allowed_roots.register_root(&source_dir);
    let _ = state.allowed_roots.register_root(&output_dir);

    let images = collect_folder_images(&source_dir);
    let manifest = load_manifest(&output_dir);
    if manifest.get("load_error").is_some() {
        return json!({"status":"error","detail":manifest["load_error"]});
    }
    let pages_meta = manifest.get("pages").and_then(|v| v.as_object());
    let phrase_cache = manifest.get("phrase_cache").and_then(|v| v.as_object());

    let mut pages_info = Vec::with_capacity(images.len());
    let mut translated_count = 0usize;

    for (idx, img_path) in images.iter().enumerate() {
        let filename = img_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("page.png")
            .to_string();
        let dest_path = output_dir.join(&filename);
        let dest_exists = dest_path.is_file();
        let saved = &manifest["pages"][&filename];
        let current = store::current(saved, img_path)
            && manifest["target_lang"]
                .as_str()
                .is_none_or(|l| l.eq_ignore_ascii_case(t_lang));

        let meta_opt = pages_meta
            .and_then(|m| m.get(&filename))
            .filter(|_| current)
            .and_then(|v| v.as_object());
        let has_saved_blocks = meta_opt
            .and_then(|m| m.get("blocks"))
            .is_some_and(|v| v.is_array());

        let mut enriched_blocks: Vec<TextBlock> = Vec::new();
        if let Some(raw_arr) = meta_opt
            .and_then(|m| m.get("blocks"))
            .and_then(|v| v.as_array())
        {
            if let Ok(mut parsed) =
                serde_json::from_value::<Vec<TextBlock>>(Value::Array(raw_arr.clone()))
            {
                for b in &mut parsed {
                    normalize_clean_bbox(b);
                    let orig_s = b.original_text.trim().to_string();
                    if !orig_s.is_empty() && b.romaji_text.trim().is_empty() {
                        let cached_rom = phrase_cache
                            .and_then(|pc| pc.get(&format!("romaji||{orig_s}")))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                        b.romaji_text = cached_rom.unwrap_or_else(|| kana_to_romaji(&orig_s));
                    }
                }
                enriched_blocks = parsed;
            }
        }

        let is_translated = current
            && is_page_fully_translated_in_manifest(&manifest, &filename, &dest_path, t_lang);
        if is_translated {
            translated_count += 1;
        }
        let fallback_cnt = if enriched_blocks.is_empty() {
            None
        } else {
            Some(enriched_blocks.len())
        };
        let blocks_count = meta_opt
            .and_then(|m| m.get("blocks_count"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .or(fallback_cnt);
        let free_text_count = meta_opt
            .and_then(|m| m.get("free_text_count"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        pages_info.push(json!({
            "index": idx + 1,
            "rel_path": &filename,
            "filename": &filename,
            "source_path": img_path.to_string_lossy(),
            "dest_path": dest_path.to_string_lossy(),
            "dest_exists": dest_exists,
            "version":store::info(&manifest,&filename),
            "source_changed":!current,"unverified":dest_exists && saved.is_null(),
            "missing_blocks":enriched_blocks.iter().filter(|b|needs_translation(b,t_lang)).count(),
            "is_translated": is_translated,
            "blocks_count": blocks_count,
            "free_text_count": free_text_count,
            "detected_lang": meta_opt.and_then(|m| m.get("detected_lang")).cloned().unwrap_or(Value::Null),
            "updated_at": meta_opt.and_then(|m| m.get("updated_at")).cloned().unwrap_or(Value::Null),
            "has_saved_blocks": has_saved_blocks,
            "blocks": enriched_blocks,
        }));
    }

    let folder_glossary = state
        .db
        .load_glossary(&format!(
            "folder:{}",
            source_dir.to_string_lossy().trim().to_ascii_lowercase()
        ))
        .unwrap_or_default();

    json!({
        "status": "ok",
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "target_lang": t_lang,
        "total_pages": images.len(),
        "translated_pages": translated_count,
        "remaining_pages": images.len().saturating_sub(translated_count),
        "folder_glossary": folder_glossary,
        "pages": pages_info,
    })
}

struct PickerBusyGuard(Arc<std::sync::atomic::AtomicBool>);

impl Drop for PickerBusyGuard {
    fn drop(&mut self) {
        self.0.store(false, AtomicOrd::SeqCst);
    }
}

use crate::win_dialog::{
    focus_or_check_active_picker, spawn_picker_subprocess, ActivePickerCheck, DialogMode,
    NativePickOutcome,
};

const PICKER_TIMEOUT_SEC: u64 = 180;

fn default_picker_initial_dir(state: &AppState) -> Option<PathBuf> {
    if let Ok(job) = state.folder_job.read() {
        let s = job.source_dir.trim();
        if !s.is_empty() {
            let p = Path::new(s);
            if let Some(parent) = p.parent().filter(|d| d.is_dir()) {
                return Some(parent.to_path_buf());
            }
            if p.is_dir() {
                return Some(p.to_path_buf());
            }
        }
    }
    None
}

fn open_in_explorer(target: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        std::process::Command::new("explorer.exe")
            .arg(target)
            .spawn()
            .map_err(|e| e.to_string())?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = target;
        Err("Открытие проводника поддерживается только в Windows".to_string())
    }
}

#[derive(Debug, Deserialize)]
pub struct FolderInspectPayload {
    pub folder_path: String,
    pub target_lang: Option<String>,
}

pub async fn folder_inspect(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<FolderInspectPayload>,
) -> Response {
    if let Err(err) = reject_unc_path(Some(&payload.folder_path), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let raw_dir = PathBuf::from(payload.folder_path.trim());
    let src_dir = unwrap_source_folder(&raw_dir);
    if !src_dir.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": format!("Папка не найдена: {}", src_dir.display())})),
        )
            .into_response();
    }
    if !state.allowed_roots.is_within_allowed_roots(&raw_dir)
        && !state.allowed_roots.is_within_allowed_roots(&src_dir)
    {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Сначала выберите папку через системный диалог выбора папки или кнопку «Путь»."})),
        )
            .into_response();
    }
    let t_lang = payload.target_lang.unwrap_or_else(|| "en".to_string());
    Json(inspect_folder_pages_json(&state, &raw_dir, &t_lang)).into_response()
}

pub async fn open_folder_path(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<FolderInspectPayload>,
) -> Response {
    let cleaned = payload
        .folder_path
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim();
    if cleaned.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Введите путь к папке с мангой"})),
        )
            .into_response();
    }
    if let Err(err) = reject_unc_path(Some(cleaned), "folder_path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let mut raw_dir = PathBuf::from(cleaned);
    if raw_dir.is_file() {
        if let Some(parent) = raw_dir.parent() {
            raw_dir = parent.to_path_buf();
        }
    }
    let src_dir = unwrap_source_folder(&raw_dir);
    if !src_dir.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": format!("Папка не найдена: {}", src_dir.display())})),
        )
            .into_response();
    }
    if let Err(err) = state.allowed_roots.register_root(&src_dir) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    if raw_dir != src_dir && raw_dir.is_dir() {
        let _ = state.allowed_roots.register_root(&raw_dir);
    }
    let t_lang = payload.target_lang.unwrap_or_else(|| "en".to_string());
    Json(inspect_folder_pages_json(&state, &raw_dir, &t_lang)).into_response()
}

#[derive(Debug, Deserialize, Default)]
pub struct PickFolderQuery {
    pub target_lang: Option<String>,
    pub focus: Option<String>,
    pub reset: Option<String>,
    pub initial_dir: Option<String>,
}

fn is_truthy_query(val: Option<&str>) -> bool {
    matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

pub async fn pick_folder(
    State(state): State<Arc<AppState>>,
    Query(q): Query<PickFolderQuery>,
) -> Response {
    let want_focus = is_truthy_query(q.focus.as_deref());
    let want_reset = is_truthy_query(q.reset.as_deref());
    if state.picker_busy.load(AtomicOrd::SeqCst) {
        match focus_or_check_active_picker(&state.picker_child_pid, want_reset) {
            ActivePickerCheck::Focused => {
                return Json(json!({
                    "status": if want_focus { "focused" } else { "busy" },
                    "focused": true,
                    "message": "Окно проводника Windows выведено на передний план!",
                }))
                .into_response();
            }
            ActivePickerCheck::ResetKilled | ActivePickerCheck::StaleCleared => {
                for _ in 0..10 {
                    if !state.picker_busy.load(AtomicOrd::SeqCst) {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                }
                state.picker_busy.store(false, AtomicOrd::SeqCst);
                if want_focus {
                    return Json(json!({
                        "status": "not_open",
                        "message": "Предыдущее окно выбора закрыто — нажмите кнопку еще раз",
                    }))
                    .into_response();
                }
            }
            ActivePickerCheck::NotRunning => {
                if want_focus {
                    return Json(json!({
                        "status": "busy",
                        "message": "Окно выбора папки открывается...",
                    }))
                    .into_response();
                }
                return Json(json!({
                    "status": "busy",
                    "message": "Окно выбора папки уже открыто — проверьте панель задач Windows",
                }))
                .into_response();
            }
        }
    } else if want_focus {
        return Json(json!({
            "status": "not_open",
            "message": "Окно выбора сейчас не открыто",
        }))
        .into_response();
    }

    if state.picker_busy.swap(true, AtomicOrd::SeqCst) {
        return Json(json!({
            "status": "busy",
            "message": "Окно выбора папки уже открыто — проверьте панель задач Windows",
        }))
        .into_response();
    }
    let init_dir = q
        .initial_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| {
            reject_unc_path(Some(s), "initial_dir")
                .ok()
                .map(|_| PathBuf::from(s))
        })
        .filter(|p| p.is_dir())
        .or_else(|| default_picker_initial_dir(&state));

    let guard = PickerBusyGuard(state.picker_busy.clone());
    let state_bg = state.clone();
    let res = tokio::task::spawn_blocking(move || {
        let _g = guard;
        spawn_picker_subprocess(
            DialogMode::Folder,
            init_dir.as_deref(),
            &state_bg.picker_child_pid,
            std::time::Duration::from_secs(PICKER_TIMEOUT_SEC),
        )
    })
    .await;

    match res {
        Ok(NativePickOutcome::Selected(dir_p)) => {
            if !dir_p.is_dir() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"detail": format!("Папка не найдена: {}", dir_p.display())})),
                )
                    .into_response();
            }
            let t_lang = q.target_lang.unwrap_or_else(|| "en".to_string());
            Json(inspect_folder_pages_json(&state, &dir_p, &t_lang)).into_response()
        }
        Ok(NativePickOutcome::Cancelled) => Json(json!({"status": "cancelled"})).into_response(),
        Ok(NativePickOutcome::Timeout) => Json(json!({
            "status": "timeout",
            "message": "Время ожидания выбора папки истекло (3 мин). Нажмите «Выбрать папку» или вставьте путь вручную.",
        }))
        .into_response(),
        Ok(NativePickOutcome::Error(msg)) => {
            Json(json!({"status": "error", "message": msg})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

pub async fn pick_file(State(state): State<Arc<AppState>>) -> Response {
    if state.picker_busy.load(AtomicOrd::SeqCst) {
        if let ActivePickerCheck::Focused =
            focus_or_check_active_picker(&state.picker_child_pid, false)
        {
            return Json(json!({
                "status": "busy",
                "focused": true,
                "message": "Окно выбора файла выведено на передний план!",
            }))
            .into_response();
        }
        state.picker_busy.store(false, AtomicOrd::SeqCst);
    }
    if state.picker_busy.swap(true, AtomicOrd::SeqCst) {
        return Json(json!({
            "status": "busy",
            "message": "Окно выбора файла уже открыто — проверьте панель задач Windows",
        }))
        .into_response();
    }
    let init_dir = default_picker_initial_dir(&state);
    let guard = PickerBusyGuard(state.picker_busy.clone());
    let state_bg = state.clone();
    let res = tokio::task::spawn_blocking(move || {
        let _g = guard;
        spawn_picker_subprocess(
            DialogMode::ImageFile,
            init_dir.as_deref(),
            &state_bg.picker_child_pid,
            std::time::Duration::from_secs(PICKER_TIMEOUT_SEC),
        )
    })
    .await;

    match res {
        Ok(NativePickOutcome::Selected(file_p)) => {
            if !file_p.is_file() {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"detail": format!("Файл не найден: {}", file_p.display())})),
                )
                    .into_response();
            }
            let parent = file_p.parent().unwrap_or(Path::new("."));
            let _ = state.allowed_roots.register_root(parent);
            let fname = file_p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            Json(json!({
                "status": "ok",
                "file_path": file_p.to_string_lossy(),
                "filename": fname,
                "parent_dir": parent.to_string_lossy(),
            }))
            .into_response()
        }
        Ok(NativePickOutcome::Cancelled) => Json(json!({"status": "cancelled"})).into_response(),
        Ok(NativePickOutcome::Timeout) => Json(json!({
            "status": "timeout",
            "message": "Время ожидания выбора файла истекло.",
        }))
        .into_response(),
        Ok(NativePickOutcome::Error(msg)) => {
            Json(json!({"status": "error", "message": msg})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

pub async fn pick_web_save_folder(State(state): State<Arc<AppState>>) -> Response {
    let current_dir = state
        .config
        .read()
        .map(|c| c.web_save_dir.clone())
        .unwrap_or_default();
    if state.picker_busy.load(AtomicOrd::SeqCst) {
        if let ActivePickerCheck::Focused =
            focus_or_check_active_picker(&state.picker_child_pid, false)
        {
            return Json(json!({
                "status": "busy",
                "focused": true,
                "message": "Окно выбора папки сохранения выведено на передний план!",
                "web_save_dir": current_dir,
            }))
            .into_response();
        }
        state.picker_busy.store(false, AtomicOrd::SeqCst);
    }
    if state.picker_busy.swap(true, AtomicOrd::SeqCst) {
        return Json(json!({
            "status": "busy",
            "message": "Окно выбора папки уже открыто — проверьте панель задач Windows",
            "web_save_dir": current_dir,
        }))
        .into_response();
    }
    let init_save = PathBuf::from(&current_dir);
    let init_opt = if init_save.is_dir() {
        Some(init_save)
    } else {
        init_save
            .parent()
            .filter(|p| p.is_dir())
            .map(Path::to_path_buf)
    };
    let guard = PickerBusyGuard(state.picker_busy.clone());
    let state_bg = state.clone();
    let res = tokio::task::spawn_blocking(move || {
        let _g = guard;
        spawn_picker_subprocess(
            DialogMode::SaveFolder,
            init_opt.as_deref(),
            &state_bg.picker_child_pid,
            std::time::Duration::from_secs(PICKER_TIMEOUT_SEC),
        )
    })
    .await;

    match res {
        Ok(NativePickOutcome::Selected(dir_p)) => {
            let _ = std::fs::create_dir_all(&dir_p);
            let _ = state.allowed_roots.register_root(&dir_p);
            let dir_str = dir_p.to_string_lossy().to_string();
            let auto_save = {
                let mut cfg = state.config.write().unwrap_or_else(|e| e.into_inner());
                cfg.web_save_dir = dir_str.clone();
                state.persist_config_if_enabled(&cfg);
                cfg.auto_save_web_pages
            };
            Json(json!({
                "status": "ok",
                "web_save_dir": dir_str,
                "auto_save_web_pages": auto_save,
            }))
            .into_response()
        }
        Ok(NativePickOutcome::Cancelled) => {
            Json(json!({"status": "cancelled", "web_save_dir": current_dir})).into_response()
        }
        Ok(NativePickOutcome::Timeout) => Json(json!({
            "status": "timeout",
            "message": "Время ожидания выбора папки истекло.",
            "web_save_dir": current_dir,
        }))
        .into_response(),
        Ok(NativePickOutcome::Error(msg)) => {
            Json(json!({"status": "error", "message": msg, "web_save_dir": current_dir}))
                .into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e.to_string()})),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
pub struct OpenFolderQuery {
    pub path: Option<String>,
}

pub async fn open_folder(
    State(state): State<Arc<AppState>>,
    Query(q): Query<OpenFolderQuery>,
) -> Response {
    let raw = q.path.as_deref().unwrap_or("").trim();
    if raw.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Путь к папке не указан"})),
        )
            .into_response();
    }
    if let Err(err) = reject_unc_path(Some(raw), "path") {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": err.to_string()})),
        )
            .into_response();
    }
    let p = Path::new(raw);
    if !state.allowed_roots.is_within_allowed_roots(p) {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({"detail": "Открытие директории вне разрешённых корней запрещено."})),
        )
            .into_response();
    }
    if !p.exists() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Папка еще не создана"})),
        )
            .into_response();
    }
    if !p.is_dir() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Разрешено открывать только папки, а не файлы"})),
        )
            .into_response();
    }
    match open_in_explorer(p) {
        Ok(()) => Json(json!({"status": "ok"})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e})),
        )
            .into_response(),
    }
}

pub async fn open_web_save_folder(
    State(state): State<Arc<AppState>>,
    Query(q): Query<OpenFolderQuery>,
) -> Response {
    let default_dir = state
        .config
        .read()
        .map(|c| PathBuf::from(&c.web_save_dir))
        .unwrap_or_else(|_| state.base_dir.join("Saved_Manga"));

    let target = if let Some(raw) = q.path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        if let Err(err) = reject_unc_path(Some(raw), "path") {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": err.to_string()})),
            )
                .into_response();
        }
        let p = PathBuf::from(raw);
        if !state.allowed_roots.is_within_allowed_roots(&p) && !p.starts_with(&default_dir) {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({"detail": "Доступ к директории вне разрешённых корней запрещён."})),
            )
                .into_response();
        }
        p
    } else {
        default_dir
    };

    let _ = std::fs::create_dir_all(&target);
    let _ = state.allowed_roots.register_root(&target);
    match open_in_explorer(&target) {
        Ok(()) => {
            Json(json!({"status": "ok", "web_save_dir": target.to_string_lossy()})).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": e})),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_only_runs_on_local_translations_in_quality_mode() {
        let mut cfg = miko_core::AppConfig {
            pipeline_mode: "ultra".into(),
            ultra_proofread_mode: "full".into(),
            ..miko_core::AppConfig::default_with_base(Path::new("."))
        };
        assert!(local_review_enabled(&cfg, "llamacpp::test.gguf", "en"));
        assert!(local_review_enabled(&cfg, "ollama::local", "ru"));
        assert!(!local_review_enabled(&cfg, "llamacpp::test.gguf", "romaji"));
        assert!(!local_review_enabled(&cfg, "cloud::test", "en"));
        cfg.ultra_proofread_mode = "off".into();
        assert!(!local_review_enabled(&cfg, "llamacpp::test.gguf", "en"));
        cfg.pipeline_mode = "balanced".into();
        cfg.ultra_proofread_mode = "selective".into();
        assert!(!local_review_enabled(&cfg, "llamacpp::test.gguf", "en"));
    }

    #[test]
    fn review_skips_deleted_and_empty_drafts() {
        let mut b = TextBlock {
            original_text: "はい".into(),
            ..Default::default()
        };
        assert!(!review_candidate(&b, true));
        b.translated_text = "Yes".into();
        assert!(review_candidate(&b, false));
        b.is_deleted = true;
        assert!(!review_candidate(&b, true));
    }

    #[test]
    fn test_natural_sort_and_output_dir_unwrap() {
        let mut names = vec!["10.png", "2.png", "1.png", "ch1_p12.png", "ch1_p2.png"];
        names.sort_by(|a, b| natural_cmp(a, b));
        assert_eq!(
            names,
            vec!["1.png", "2.png", "10.png", "ch1_p2.png", "ch1_p12.png"]
        );

        let out = output_dir_for_folder(Path::new("/manga/ch1_RU"), "en");
        assert_eq!(out, PathBuf::from("/manga/ch1_EN"));
    }

    #[test]
    fn test_is_page_fully_translated_in_manifest_handles_untranslated_blocks() {
        let tmp = std::env::temp_dir().join(format!(
            "miko_skip_test_{}",
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(1)
        ));
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let dest = tmp.join("001.webp");
        image::RgbImage::new(10, 10).save(&dest).unwrap();

        let all_untr = json!({
            "pages": {
                "001.webp": {
                    "blocks": [
                        {"id": 1, "original_text": "時をかけるロリコン", "translated_text": "", "is_deleted": false}
                    ]
                }
            }
        });
        assert!(!is_page_fully_translated_in_manifest(
            &all_untr, "001.webp", &dest, "en"
        ));

        let partial = json!({
            "pages": {
                "001.webp": {
                    "blocks": [
                        {"id": 1, "original_text": "よし", "translated_text": "All right", "is_deleted": false},
                        {"id": 2, "original_text": "ひゃくとおばん!!", "translated_text": "", "is_deleted": false}
                    ]
                }
            }
        });
        assert!(!is_page_fully_translated_in_manifest(
            &partial, "001.webp", &dest, "en"
        ));

        let complete = json!({
            "pages": {
                "001.webp": {
                    "blocks": [
                        {"id": 1, "original_text": "よし", "translated_text": "All right", "is_deleted": false},
                        {"id": 2, "original_text": "SFX", "translated_text": "", "is_deleted": true}
                    ]
                }
            }
        });
        assert!(is_page_fully_translated_in_manifest(
            &complete, "001.webp", &dest, "en"
        ));

        let legacy_no_manifest = json!({"pages": {}});
        assert!(!is_page_fully_translated_in_manifest(
            &legacy_no_manifest,
            "001.webp",
            &dest,
            "en"
        ));

        let same_lang = json!({
            "pages": {
                "001.webp": {
                    "blocks": [
                        {"id": 1, "original_text": "Family Restaurant", "translated_text": "", "is_deleted": false}
                    ]
                }
            }
        });
        assert!(is_page_fully_translated_in_manifest(
            &same_lang, "001.webp", &dest, "en"
        ));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_build_page_batch_ranges_merges_and_balances_tails() {
        // 136 стр. по 15 → 8×15 + 16 = 9 пачек (без хвоста из 1 стр.)
        let r15 = build_page_batch_ranges(136, 15);
        assert_eq!(r15.len(), 9);
        assert_eq!(r15[0], (0, 15));
        assert_eq!(r15[8], (120, 136));

        // 136 стр. по 12 → 10×12 + 16 = 11 пачек (без хвоста из 4 стр.)
        let r12 = build_page_batch_ranges(136, 12);
        assert_eq!(r12.len(), 11);
        assert_eq!(r12[10], (120, 136));

        // 36 стр. по 15 → 15 + 11 + 10 (балансировка среднего хвоста из 6 стр.)
        let r36 = build_page_batch_ranges(36, 15);
        assert_eq!(r36, vec![(0, 15), (15, 26), (26, 36)]);

        // Ровные и малые случаи
        assert_eq!(build_page_batch_ranges(15, 15), vec![(0, 15)]);
        assert_eq!(build_page_batch_ranges(3, 15), vec![(0, 3)]);
        assert_eq!(build_page_batch_ranges(0, 15), Vec::<(usize, usize)>::new());
    }
}
