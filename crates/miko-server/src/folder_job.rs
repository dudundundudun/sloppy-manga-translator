use crate::page_store as store;
pub use crate::page_store::save_manifest;
use crate::AppState;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use miko_core::models::normalize_clean_bbox;
use miko_core::security::reject_unc_path;
use miko_core::TextBlock;
use miko_ocr::OcrOptions;
use miko_renderer::RenderOptions;
use miko_translator::{
    builtin_canon_en, builtin_fandom_db, extract_series_hint_from_path, is_explicit_nsfw_line,
    kana_to_romaji, merge_overrides, strip_model_prefix, ChapterAnalysis, QaMode,
    TranslateBatchRequest, TranslateRunControl,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrd};
use std::sync::{Arc, Mutex};
use std::time::{Instant, UNIX_EPOCH};

use crate::batch_plan::build_page_batch_ranges;
pub(crate) use crate::folder_index::is_page_fully_translated_in_manifest;
pub use crate::folder_index::{
    collect_folder_images, inspect_folder, inspect_folder_pages_json, load_manifest, manifest_path,
    natural_cmp, output_dir_for_folder, unwrap_source_folder,
};
pub use crate::job_progress::push_folder_state;
use crate::job_progress::{
    next_run_id, push_live_event_obj, push_live_event_only, reset_flags, ChapterProgressTracker,
};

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

/// Chapter-local cache positions are independent of the request size.
type Neighbors = HashMap<String, (Option<String>, Option<String>)>;
fn turn_scope(
    dir: &Path,
    page: &PrePage,
    i: usize,
    cfg: &miko_core::AppConfig,
    neighbors: &Neighbors,
) -> String {
    use sha2::{Digest, Sha256};
    let b = &page.blocks[i];
    let pair = neighbors.get(&page.fname);
    let before = page.blocks[..i]
        .iter()
        .rev()
        .find(|v| !v.is_deleted)
        .map(|v| v.original_text.as_str())
        .or_else(|| pair?.0.as_deref());
    let after = page.blocks[i + 1..]
        .iter()
        .find(|v| !v.is_deleted)
        .map(|v| v.original_text.as_str())
        .or_else(|| pair?.1.as_deref());
    let identity = json!([
        dir,
        page.fname,
        page.source_stamp,
        b.id,
        b.bbox,
        before,
        after,
        cfg.translation_profile,
        cfg.prompt_preset_id,
        cfg.pipeline_mode,
        cfg.cloud_only_no_local_fallback,
        cfg.ultra_proofread_mode,
        cfg.use_image_context
    ]);
    hex::encode(Sha256::digest(identity.to_string().as_bytes()))
}

fn review_requested(cfg: &miko_core::AppConfig, lang: &str) -> bool {
    matches!(
        cfg.pipeline_mode.as_str(),
        "ultra" | "accuracy" | "hq" | "max" | "high"
    ) && matches!(cfg.ultra_proofread_mode.as_str(), "full" | "selective")
        && matches!(lang, "en" | "ru")
}

pub(crate) fn local_review_enabled(cfg: &miko_core::AppConfig, model: &str, lang: &str) -> bool {
    review_requested(cfg, lang)
        && matches!(strip_model_prefix(model).0, Some("llamacpp" | "ollama"))
}

pub(crate) fn uncertain_subject(src: &str, draft: &str) -> bool {
    let second = draft.split(|c: char| !c.is_alphabetic()).any(|w| {
        matches!(
            w.to_lowercase().as_str(),
            "you" | "your" | "ты" | "вы" | "тебя" | "вам"
        )
    });
    second
        && [
            "邪魔",
            "よろしく",
            "っていうか",
            "というか",
            "頼む",
            "預か",
            "任せ",
        ]
        .iter()
        .any(|t| src.contains(t))
        && !["君", "お前", "あなた", "あんた"]
            .iter()
            .any(|t| src.contains(t))
}

pub(crate) fn review_candidate(block: &TextBlock, full: bool) -> bool {
    let draft = block.translated_text.trim();
    let src = block.original_text.trim();
    !block.is_deleted
        && !draft.is_empty()
        && !src.is_empty()
        && (full
            || block.furigana.is_some()
            || block.recovered_text
            || uncertain_subject(src, draft)
            || block.confidence < 0.60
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

#[derive(Default)]
struct ReviewState {
    pending: std::collections::BTreeSet<usize>,
    checked: usize,
    corrected: usize,
    errors: usize,
    visual: std::collections::HashSet<usize>,
    saved_pending: std::collections::HashSet<usize>,
}

#[derive(Debug, PartialEq, Eq)]
struct PlannedReviewChunk {
    start: usize,
    end: usize,
    page_indices: Vec<usize>,
    block_pages: Vec<usize>,
    next_page: usize,
    next_offset: usize,
}

fn count_active_review_turns(blocks: &[TextBlock]) -> usize {
    blocks
        .iter()
        .filter(|b| {
            !b.is_deleted
                && !b.original_text.trim().is_empty()
                && !b.translated_text.trim().is_empty()
        })
        .count()
}

fn has_editable_in_range(
    range: std::ops::Range<usize>,
    blocks: &[TextBlock],
    pending: &std::collections::BTreeSet<usize>,
    full_mode: bool,
) -> bool {
    range
        .into_iter()
        .any(|i| pending.contains(&i) && review_candidate(&blocks[i], full_mode))
}

fn plan_review_chunk(
    slices: &[(usize, usize)],
    blocks: &[TextBlock],
    pending: &std::collections::BTreeSet<usize>,
    cursor: (usize, usize),
    local_num_ctx: u32,
    visual: bool,
    full_mode: bool,
) -> PlannedReviewChunk {
    let (start_page, offset) = cursor;
    let max_turns = (local_num_ctx as usize / 320).clamp(4, 24);
    let (p_start, p_len) = slices[start_page];
    if offset > 0 || p_len > max_turns {
        let start = p_start + offset;
        let end = (start + max_turns).min(p_start + p_len);
        let finished_page = end == p_start + p_len;
        return PlannedReviewChunk {
            start,
            end,
            page_indices: vec![start_page],
            block_pages: vec![1; end - start],
            next_page: if finished_page {
                start_page + 1
            } else {
                start_page
            },
            next_offset: if finished_page {
                0
            } else {
                offset + (end - start)
            },
        };
    }

    let (max_pages, max_grouped_active, max_grouped_raw) = if visual {
        if local_num_ctx >= 8192 {
            (2usize, 28usize, 32usize)
        } else if local_num_ctx >= 6144 {
            (2usize, 16usize, max_turns.min(20))
        } else {
            (1usize, 16usize, max_turns.min(20))
        }
    } else {
        (4usize, max_turns.min(18), max_turns)
    };

    let group_start = p_start;
    let mut group_end = p_start + p_len;
    let mut group_active = count_active_review_turns(&blocks[group_start..group_end]);
    let mut page_indices = vec![start_page];
    let mut block_pages = vec![1; p_len];
    let mut next_page = start_page + 1;

    while page_indices.len() < max_pages && next_page < slices.len() {
        let (q_start, q_len) = slices[next_page];
        if q_start != group_end || q_len > max_turns {
            break;
        }
        if !has_editable_in_range(q_start..q_start + q_len, blocks, pending, full_mode) {
            break;
        }
        let q_active = count_active_review_turns(&blocks[q_start..q_start + q_len]);
        if group_active + q_active > max_grouped_active
            || (group_end - group_start) + q_len > max_grouped_raw
        {
            break;
        }
        let page_no = page_indices.len() + 1;
        page_indices.push(next_page);
        block_pages.resize(block_pages.len() + q_len, page_no);
        group_end += q_len;
        group_active += q_active;
        next_page += 1;
    }

    PlannedReviewChunk {
        start: group_start,
        end: group_end,
        page_indices,
        block_pages,
        next_page,
        next_offset: 0,
    }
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
    progress: &mut ReviewState,
    step_timer: (&AtomicU64, Instant),
) {
    let mut visual = cfg.use_image_context && req.model.starts_with("llamacpp::");
    let full_mode = cfg.ultra_proofread_mode == "full";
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
    let mut page_cursor = 0usize;
    let mut offset = 0usize;
    let mut cached_thumbs: std::collections::HashMap<usize, Option<String>> =
        std::collections::HashMap::new();
    'pages: while page_cursor < pages.len().min(slices.len()) {
        if ctrl.is_cancelled() {
            break;
        }
        let (p_start, p_len) = slices[page_cursor];
        let rem_range = (p_start + offset)..(p_start + p_len);
        if !has_editable_in_range(rem_range.clone(), blocks, &progress.pending, full_mode) {
            for b in &blocks[rem_range] {
                if !b.is_deleted && !b.translated_text.trim().is_empty() {
                    req.context_lines
                        .push(format!("{} => {}", b.original_text, b.translated_text));
                }
            }
            req.context_lines
                .drain(..req.context_lines.len().saturating_sub(12));
            page_cursor += 1;
            offset = 0;
            continue;
        }

        let chunk = plan_review_chunk(
            slices,
            blocks,
            &progress.pending,
            (page_cursor, offset),
            req.local_num_ctx,
            visual,
            full_mode,
        );
        let editable: Vec<_> = (chunk.start..chunk.end)
            .map(|i| progress.pending.contains(&i) && review_candidate(&blocks[i], full_mode))
            .collect();
        step_timer
            .0
            .store(step_timer.1.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
        let first_p = chunk.page_indices[0];
        let last_p = *chunk.page_indices.last().unwrap_or(&first_p);
        let label = if first_p == last_p {
            format!(
                "Вычитка · стр. {} · {}/{}",
                pages[first_p].global_idx + 1,
                first_p + 1,
                pages.len()
            )
        } else {
            format!(
                "Вычитка · стр. {}–{} · {}/{}",
                pages[first_p].global_idx + 1,
                pages[last_p].global_idx + 1,
                last_p + 1,
                pages.len()
            )
        };
        push_folder_state(state, |j| {
            j.phase = "proofread".into();
            j.message = label.clone();
            j.current_file = pages[first_p].fname.clone();
            push_live_event_obj(
                &mut j.live,
                run_id,
                "proofread",
                &label,
                &req.model,
                0,
                pages.len(),
                last_p,
                false,
                Some(&label),
            );
        });
        if visual {
            let missing_pages: Vec<usize> = chunk
                .page_indices
                .iter()
                .copied()
                .filter(|p_idx| !cached_thumbs.contains_key(p_idx))
                .collect();
            for p_idx in missing_pages {
                let path = pages[p_idx].img_path.clone();
                let thumb = tokio::task::spawn_blocking(move || {
                    page_thumbnail(&image::open(path).ok()?.into_rgb8())
                })
                .await
                .ok()
                .flatten();
                cached_thumbs.insert(p_idx, thumb);
            }
        }
        let thumbs_for_chunk: Vec<&str> = if visual {
            let collected: Vec<&str> = chunk
                .page_indices
                .iter()
                .filter_map(|p_idx| cached_thumbs.get(p_idx).and_then(|o| o.as_deref()))
                .collect();
            if collected.len() == chunk.page_indices.len() {
                collected
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        req.lookahead_lines = blocks[chunk.end..]
            .iter()
            .filter(|b| !b.is_deleted && !b.original_text.trim().is_empty())
            .map(|b| &b.original_text)
            .chain(upcoming.iter())
            .take(cfg.lookahead_lines.min(8) as usize)
            .cloned()
            .collect();
        let review = async {
            let part = &mut blocks[chunk.start..chunk.end];
            if !thumbs_for_chunk.is_empty() {
                match state
                    .translator
                    .proofread_local_pages(
                        &req,
                        part,
                        &editable,
                        Some(&chunk.block_pages),
                        &thumbs_for_chunk,
                    )
                    .await
                {
                    Ok(count) => {
                        return Ok((count, true));
                    }
                    Err(miko_translator::TranslatorError::Memory(limit)) => {
                        // Brief VRAM dips (e.g. ~930–980 MiB for 2–4s) settle without restarting a 23 GB model.
                        let wait_s = limit.wait_secs().clamp(2, 5);
                        tokio::time::sleep(std::time::Duration::from_secs(wait_s)).await;
                        match state
                            .translator
                            .proofread_local_pages(
                                &req,
                                part,
                                &editable,
                                Some(&chunk.block_pages),
                                &thumbs_for_chunk,
                            )
                            .await
                        {
                            Ok(count) => return Ok((count, true)),
                            Err(miko_translator::TranslatorError::Memory(limit2)) => {
                                // Still short on VRAM after settle: free the vision projector before text alone.
                                visual = false;
                                state.translator.llamacpp().try_unload_idle();
                                push_folder_state(state, |j| {
                                    j.logs.push(format!(
                                        "[Вычитка] {limit2}. Продолжаю по тексту без изображения."
                                    ))
                                });
                            }
                            Err(
                                miko_translator::TranslatorError::VisionUnavailable
                                | miko_translator::TranslatorError::ApiStatus { .. },
                            ) => {
                                visual = false;
                                push_folder_state(state, |j| {
                                    j.logs.push(
                                        "[Вычитка] Изображение недоступно. Проверьте mmproj. Продолжаю по тексту.".into(),
                                    )
                                });
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    Err(
                        miko_translator::TranslatorError::VisionUnavailable
                        | miko_translator::TranslatorError::ApiStatus { .. },
                    ) => {
                        visual = false;
                        push_folder_state(state, |j| {
                            j.logs.push(
                            "[Вычитка] Изображение недоступно. Проверьте mmproj. Продолжаю по тексту.".into())
                        });
                    }
                    Err(err) => return Err(err),
                }
            }
            state
                .translator
                .proofread_local_pages(&req, part, &editable, Some(&chunk.block_pages), &[])
                .await
                .map(|count| (count, false))
        };
        tokio::select! {
            _ = &mut abort => { skipped = true; break 'pages; }
            result = ctrl.await_or_cancel(review) => match result {
                Some(Ok((count, used_images))) => {
                    if used_images {
                        images += 1;
                        for &p_idx in &chunk.page_indices {
                            progress.visual.insert(pages[p_idx].global_idx);
                        }
                    }
                    progress.checked += editable.iter().filter(|&&v| v).count();
                    reviewed += 1;
                    changed += count;
                    progress.pending.retain(|i| *i < chunk.start || *i >= chunk.end);
                }
                Some(Err(miko_translator::TranslatorError::Memory(limit))) => {
                    failed+=1;
                    push_folder_state(state,|j|j.logs.push(format!(
                        "[Вычитка] {limit}. Сохранены переводы без оставшейся вычитки пачки ({} реплик).",progress.pending.len())));
                    break 'pages;
                }
                Some(Err(_)) => { failed += 1; }
                None => break 'pages,
            }
        }
        for b in &blocks[chunk.start..chunk.end] {
            if !b.is_deleted && !b.translated_text.trim().is_empty() {
                req.context_lines
                    .push(format!("{} => {}", b.original_text, b.translated_text));
            }
        }
        req.context_lines
            .drain(..req.context_lines.len().saturating_sub(12));
        if offset == 0 && chunk.next_page > page_cursor {
            for &p_idx in &chunk.page_indices {
                cached_thumbs.remove(&p_idx);
            }
        } else if chunk.next_page > page_cursor {
            cached_thumbs.remove(&page_cursor);
        }
        page_cursor = chunk.next_page;
        offset = chunk.next_offset;
    }
    progress.corrected = changed;
    progress.errors = failed;
    if !ctrl.is_cancelled() {
        progress.pending.clear();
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

pub(crate) fn file_stamp_ns(p: &Path) -> i64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

pub(crate) fn unix_ts_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn compute_ocr_opts_sig(opts: &OcrOptions, lang: &str) -> String {
    let raw = format!(
        "strips-ruby-v2|lang={lang}|free={}|mode={}|min={}|sfx={}|sighs={}|rtl={}",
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
    let tr = b.translated_text.trim();
    !b.is_deleted
        && !b.original_text.trim().is_empty()
        && (tr.is_empty()
            || miko_translator::is_refusal_response(tr)
            || (lang.eq_ignore_ascii_case("romaji") && !miko_core::complete_romaji(tr)))
        && !miko_core::is_text_already_in_target_lang(b.original_text.trim(), lang)
}

pub(crate) fn is_skipped_target_lang(b: &TextBlock, lang: &str) -> bool {
    let src = b.original_text.trim();
    !b.is_deleted
        && !src.is_empty()
        && b.translated_text.trim().is_empty()
        && miko_core::is_text_already_in_target_lang(src, lang)
}

fn count_manifest_skipped_target_lang(page: &Value, lang: &str) -> usize {
    page["blocks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|b| {
            let src = b["original_text"].as_str().unwrap_or("").trim();
            let tr = b["translated_text"].as_str().unwrap_or("").trim();
            b["is_deleted"] != true
                && !src.is_empty()
                && tr.is_empty()
                && miko_core::is_text_already_in_target_lang(src, lang)
        })
        .count()
}

fn sync_target_lang_skip_reason(blocks: &mut [TextBlock], lang: &str) {
    for block in blocks {
        if needs_translation(block, lang) {
            if !block.translated_text.trim().is_empty() {
                block.translated_text.clear();
            }
            if block.skip_reason.as_deref() == Some("already_target_lang") {
                block.skip_reason = None;
            }
        } else if is_skipped_target_lang(block, lang) {
            block.skip_reason = Some("already_target_lang".to_string());
        }
    }
}

#[derive(Debug, Clone)]
pub struct BatchFolderOptions {
    pub ocr: miko_ocr::OcrPlan,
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

/// Wall time spent in each operation, aggregated across completed calls.
#[derive(Default, Debug, Clone, Serialize)]
pub struct BatchTimings {
    pub translation_ms: u128,
    pub review_ms: u128,
    pub checkpoint_us: u128,
    pub clean_us: u128,
    pub clean_cache_hits: usize,
    pub render_us: u128,
    pub encode_us: u128,
    pub stage_us: u128,
    pub publish_us: u128,
}

struct RenderedPage {
    blocks: Vec<TextBlock>,
    bytes: Vec<u8>,
    page_ms: u128,
    clean_us: u128,
    cache_hit: bool,
    render_us: u128,
    encode_us: u128,
}

struct RenderBatchJob {
    b_num: usize,
    prepared_pages: Vec<PrePage>,
    active_model: String,
    detected_lang: String,
    batch_llm_ms: u128,
    nsfw_local_used: bool,
    cloud_only: bool,
    cur_cfg: miko_core::AppConfig,
    template: TranslateBatchRequest,
    had_new_translations: bool,
    visual_pages: std::collections::HashSet<usize>,
}

struct RenderBatchAcc<'a> {
    manifest: &'a mut Value,
    timings: &'a mut BatchTimings,
    processed: &'a mut usize,
    skipped: usize,
    failed_files: &'a mut Vec<String>,
    incomplete_files: &'a mut Vec<String>,
    missing_blocks: &'a mut usize,
    skipped_target_lang: &'a mut usize,
    stopped_early: &'a mut bool,
    progress_tracker: &'a Arc<Mutex<ChapterProgressTracker>>,
}

/// Определяет, нужно ли отложить очистку (ONNX) и вёрстку текущей пачки до конца фазы перевода,
/// чтобы локальная LLM не выгружалась и не перезагружалась между пачками одной главы.
pub(crate) fn should_defer_batch_render(
    use_two_phase: bool,
    has_more_batches: bool,
    remaining_need_llm: bool,
    local_llm_involved: bool,
    mock_mode: bool,
    stop_or_pause: bool,
) -> bool {
    use_two_phase
        && has_more_batches
        && remaining_need_llm
        && local_llm_involved
        && !mock_mode
        && !stop_or_pause
}

fn remaining_pages_need_llm(
    pages: &[PrePage],
    manifest: &Value,
    target_lang: &str,
    force_retranslate: bool,
    review_enabled: bool,
) -> bool {
    if force_retranslate {
        return pages.iter().any(|p| {
            p.blocks
                .iter()
                .any(|b| !b.is_deleted && !b.original_text.trim().is_empty())
        });
    }
    pages.iter().any(|p| {
        if p.blocks.iter().any(|b| needs_translation(b, target_lang)) {
            return true;
        }
        review_enabled
            && p.from_saved_manifest
            && manifest["pages"][&p.fname]["pending_review_ids"]
                .as_array()
                .is_some_and(|arr| !arr.is_empty())
    })
}

/// Обновляет в in-memory манифесте блоки и `source_stamp` отложенной пачки,
/// чтобы следующая пачка в фазовом режиме получила актуальный `rolling_context` (16 реплик).
fn sync_deferred_manifest_context(manifest: &mut Value, pages: &[PrePage]) {
    for p in pages {
        manifest["pages"][&p.fname]["blocks"] = json!(p.blocks);
        manifest["pages"][&p.fname]["source_stamp"] = p.source_stamp.clone();
    }
}

#[allow(clippy::too_many_arguments)]
async fn render_and_publish_batch(
    state: &Arc<AppState>,
    opts: &BatchFolderOptions,
    overrides: Option<&TranslateFolderPayload>,
    run_id: &str,
    total: usize,
    batches_total: usize,
    t_batch: Instant,
    step_started_ms: &Arc<AtomicU64>,
    job: RenderBatchJob,
    shrink_last_page: bool,
    finish_translated: bool,
    acc: &mut RenderBatchAcc<'_>,
) -> bool {
    let b_num = job.b_num;
    let active_model = job.active_model;
    let detected_lang = job.detected_lang;
    let nsfw_local_used = job.nsfw_local_used;
    let cloud_only = job.cloud_only;
    let cur_cfg = job.cur_cfg;
    let template = job.template;
    let had_new_translations = job.had_new_translations;
    let visual_pages = job.visual_pages;

    let pages_in_batch = job.prepared_pages.len().max(1) as u128;
    let avg_llm_ms_per_page = job.batch_llm_ms / pages_in_batch;

    let mut pages = job.prepared_pages.into_iter().peekable();
    while pages.peek().is_some() {
        let mut staged = Vec::new();
        let mut rendered = Vec::new();
        let mut interrupted = false;
        let group_start = Instant::now();
        for _ in 0..8 {
            let Some(mut p) = pages.next() else {
                break;
            };
            let is_final_page = shrink_last_page && pages.peek().is_none();
            if !finish_translated
                && state.folder_stop_flag.load(AtomicOrd::SeqCst)
                && p.blocks
                    .iter()
                    .any(|b| needs_translation(b, &opts.target_lang))
            {
                interrupted = true;
                *acc.stopped_early = true;
                break;
            }
            let idx = p.global_idx;
            let fname = p.fname.clone();
            let mut blocks = std::mem::take(&mut p.blocks);
            let tr_cnt = blocks.len();

            step_started_ms.store(t_batch.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
            let el_cl = t_batch.elapsed().as_secs();
            push_folder_state(state, |j| {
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
                    run_id,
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

            let render_cfg = {
                let mut cfg = state
                    .config
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if let Some(run) = overrides {
                    run.apply(&mut cfg);
                }
                cfg.translation_snapshot()
            };
            let mut clean_options =
                crate::translation::clean_options(&render_cfg.pipeline_mode, true);
            clean_options.shrink_cuda_arena = is_final_page;
            let st_cr = state.clone();
            let src_p_clone = p.img_path.clone();
            let dest_p_clone = p.dest_path.clone();
            let up = opts.uppercase;
            let min_fs = opts.min_font_size;
            let max_fs = opts.max_font_size;
            let scale_pct = render_cfg.font_scale_pct;
            let overflow_mode = render_cfg.overflow_mode.clone();
            let def_font_path = render_cfg.resolve_default_font_path(&state.base_dir);
            let old_page_meta = acc.manifest["pages"][&fname].clone();
            let out_dir_clone = opts.output_dir.clone();
            let default_font_name = render_cfg.default_font.clone();

            let clean_render_task =
                tokio::task::spawn_blocking(move || -> Result<RenderedPage, String> {
                    let t_p = Instant::now();
                    let sfx_layers = crate::redraw_store::parse_page_sfx_layers(&old_page_meta);
                    let has_pinned_or_layers = crate::redraw_store::page_has_layers(&old_page_meta)
                        || old_page_meta["clean_base"].is_object()
                        || !sfx_layers.is_empty();
                    if blocks.is_empty() && !has_pinned_or_layers {
                        let bytes = std::fs::read(&src_p_clone).map_err(|e| e.to_string())?;
                        image::load_from_memory(&bytes).map_err(|e| e.to_string())?;
                        return Ok(RenderedPage {
                            blocks,
                            bytes,
                            page_ms: t_p.elapsed().as_millis(),
                            clean_us: 0,
                            cache_hit: false,
                            render_us: 0,
                            encode_us: 0,
                        });
                    }
                    let rgb = image::open(&src_p_clone)
                        .map_err(|e| format!("Ошибка чтения {src_p_clone:?}: {e}"))?
                        .into_rgb8();
                    // MA-12.1: Protect suggested/marked SFX regions BEFORE standard cleaning
                    if clean_options.sfx_exclusions.is_empty() {
                        let page_cands =
                            crate::redraw_store::parse_page_redraw_candidates(&old_page_meta);
                        let mut auto_excl = miko_core::suggested_sfx_exclusions(&page_cands, true);
                        let saved_excl: Vec<miko_core::SfxExclusionRect> =
                            serde_json::from_value(old_page_meta["sfx_exclusions"].clone())
                                .unwrap_or_default();
                        for se in saved_excl {
                            if !auto_excl.iter().any(|e| e.rect == se.rect) {
                                auto_excl.push(se);
                            }
                        }
                        clean_options.sfx_exclusions = auto_excl;
                    }
                    let clean_start = Instant::now();
                    let prepared = crate::redraw_store::prepare_page_canvas(
                        &st_cr,
                        "Глава · очистка",
                        Some(&src_p_clone),
                        Some(&out_dir_clone),
                        Some(&old_page_meta),
                        &rgb,
                        &blocks,
                        clean_options,
                    )?;
                    let clean_us = clean_start.elapsed().as_micros();
                    let render_start = Instant::now();
                    let (render_res, _) = st_cr
                        .renderer
                        .render_page_with_sfx(
                            &prepared.canvas,
                            &mut blocks,
                            &sfx_layers,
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
                    let rendered_img = render_res.rendered;
                    let _ = default_font_name;

                    let render_us = render_start.elapsed().as_micros();
                    let encode_start = Instant::now();
                    let bytes = store::encode(&dest_p_clone, &rendered_img)?;
                    Ok(RenderedPage {
                        blocks,
                        bytes,
                        page_ms: t_p.elapsed().as_millis(),
                        clean_us,
                        cache_hit: prepared.clean_timings.cache_hit,
                        render_us,
                        encode_us: encode_start.elapsed().as_micros(),
                    })
                })
                .await;

            let (blocks_after, page_ms, bytes) = match clean_render_task {
                Ok(Ok(output)) => {
                    acc.timings.clean_us += output.clean_us;
                    acc.timings.clean_cache_hits += usize::from(output.cache_hit);
                    acc.timings.render_us += output.render_us;
                    acc.timings.encode_us += output.encode_us;
                    (output.blocks, output.page_ms, output.bytes)
                }
                Ok(Err(err)) => {
                    acc.failed_files.push(fname.clone());
                    let err_msg = format!("[ОШИБКА РЕНДЕРА] {fname}: {err} — страница пропущена");
                    tracing::error!("{}", err_msg);
                    let el_err = t_batch.elapsed().as_secs();
                    push_folder_state(state, |j| {
                        j.elapsed_sec = el_err;
                        j.current_file = fname.clone();
                        j.phase = "page_error".to_string();
                        j.message = err_msg.clone();
                        j.logs.push(err_msg.clone());
                        push_live_event_obj(
                            &mut j.live,
                            run_id,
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
                    acc.failed_files.push(fname.clone());
                    let err_msg = format!(
                        "[ПАНИКА КЛИНЕРА/РЕНДЕРА] {fname}: {join_err} — страница пропущена"
                    );
                    tracing::error!("{}", err_msg);
                    let el_err = t_batch.elapsed().as_secs();
                    push_folder_state(state, |j| {
                        j.elapsed_sec = el_err;
                        j.current_file = fname.clone();
                        j.phase = "page_error".to_string();
                        j.message = err_msg.clone();
                        j.logs.push(err_msg.clone());
                        push_live_event_obj(
                            &mut j.live,
                            run_id,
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
            let old = &acc.manifest["pages"][&fname];
            if !had_new_translations && !visual_pages.contains(&idx) && old["applied"].is_object() {
                page["applied"] = old["applied"].clone();
            } else {
                page["applied"] = crate::translation::details(
                    &template,
                    &cur_cfg,
                    &active_model,
                    visual_pages.contains(&idx),
                );
            }
            page["model"] = json!(active_model);
            page["ocr"] = if p.from_saved_manifest {
                old["ocr"].clone()
            } else {
                json!(opts.ocr)
            };
            page["target_lang"] = json!(opts.target_lang);
            page["detected_lang"] = json!(detected_lang);
            page["uppercase"] = json!(opts.uppercase);
            page["min_font_size"] = json!(opts.min_font_size);
            page["max_font_size"] = json!(opts.max_font_size);
            page["font_scale_pct"] = json!(scale_pct);
            page["default_font"] = json!(render_cfg.default_font);
            page["overflow_mode"] = json!(render_cfg.overflow_mode);
            let start = Instant::now();
            match store::stage_page(
                &p.img_path,
                &p.dest_path,
                p.revision,
                &p.source_stamp,
                page,
                &bytes,
            ) {
                Ok(item) => {
                    p.blocks = blocks_after;
                    staged.push(item);
                    rendered.push((p, page_ms));
                }
                Err(err) => {
                    acc.failed_files.push(fname.clone());
                    push_folder_state(state, |j| {
                        j.logs.push(format!("[Ошибка записи] {fname}: {err}"))
                    });
                }
            }
            acc.timings.stage_us += start.elapsed().as_micros();
            if group_start.elapsed() >= std::time::Duration::from_secs(2) {
                break;
            }
        }
        if !staged.is_empty() {
            push_folder_state(state, |j| {
                j.phase = "saving".into();
                j.live["stage"] = json!("saving");
                j.live["activity"] = json!("saving");
                j.live["stage_label"] = json!("Сохраняем страницы");
                j.message = format!("Сохранение страниц · {}", staged.len());
            });
        }
        let publish_start = Instant::now();
        let results = store::publish_group(&opts.output_dir, staged)
            .unwrap_or_else(|e| vec![Err(e); rendered.len()]);
        acc.timings.publish_us += publish_start.elapsed().as_micros();
        for ((p, page_ms), result) in rendered.into_iter().zip(results) {
            let fname = p.fname;
            let idx = p.global_idx;
            let blocks_after = p.blocks;
            let version = match result {
                Ok(v) => v,
                Err(err) => {
                    acc.failed_files.push(fname.clone());
                    push_folder_state(state, |j| {
                        j.logs.push(format!("[Ошибка записи] {fname}: {err}"))
                    });
                    continue;
                }
            };
            acc.manifest["pages"][&fname]["blocks"] = json!(blocks_after);
            acc.manifest["pages"][&fname]["source_stamp"] = p.source_stamp.clone();
            store::mirror(
                state,
                &p.img_path,
                &opts.target_lang,
                &p.source_stamp,
                &blocks_after,
            );
            *acc.processed += 1;
            step_started_ms.store(t_batch.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
            let el_done = t_batch.elapsed().as_secs();
            let total_step_s = p.t_page.elapsed().as_secs_f32();
            let untranslated_cnt = blocks_after
                .iter()
                .filter(|b| needs_translation(b, &opts.target_lang))
                .count();
            let skipped_target_lang_cnt = blocks_after
                .iter()
                .filter(|b| is_skipped_target_lang(b, &opts.target_lang))
                .count();
            if skipped_target_lang_cnt > 0 {
                *acc.skipped_target_lang += skipped_target_lang_cnt;
            }
            if untranslated_cnt > 0 {
                acc.incomplete_files.push(fname.clone());
                *acc.missing_blocks += untranslated_cnt;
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
            if skipped_target_lang_cnt > 0 {
                ev_msg.push_str(&format!(
                    " · пропущено (уже на целевом): {skipped_target_lang_cnt}"
                ));
            }
            let pause_after = state.folder_pause_after_page.load(AtomicOrd::SeqCst);
            let done_now = *acc.processed + acc.skipped - acc.incomplete_files.len();
            let now_ms_done = t_batch.elapsed().as_millis() as u64;
            if let Ok(mut tr) = acc.progress_tracker.lock() {
                tr.record_rendered_page(&fname, now_ms_done);
            }
            push_folder_state(state, |j| {
                j.done = done_now;
                j.elapsed_sec = el_done;
                j.current_file = fname.clone();
                j.phase = "saved".to_string();
                j.published.push(miko_core::models::PublishedPage {
                    filename: fname.clone(),
                    revision: store::revision(&version),
                    missing_blocks: untranslated_cnt,
                });
                if j.published.len() > 32 {
                    j.published.remove(0);
                }
                j.message = ev_msg.clone();
                j.logs.push(ev_msg.clone());
                push_live_event_obj(
                    &mut j.live,
                    run_id,
                    "saved",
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
                if let Ok(tr) = acc.progress_tracker.lock() {
                    tr.apply_to_live(&mut j.live, done_now, now_ms_done);
                }
            });
        }
        if interrupted {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Serialize)]
pub struct BatchFolderReport {
    pub timings: BatchTimings,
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

/// Persist accepted turns, including prefetch hits, before a wait or render.
/// The caller stops on any intermediate conflict: slice offsets still belong
/// to the original batch, so filtering individual pages here would be unsafe.
#[allow(clippy::too_many_arguments)]
fn checkpoint_drafts(
    state: &AppState,
    opts: &BatchFolderOptions,
    manifest: &Value,
    cur_cfg: &miko_core::AppConfig,
    template: &TranslateBatchRequest,
    active_model: &str,
    detected_lang: &str,
    prepared_pages: &mut [PrePage],
    page_slices: &[(usize, usize)],
    combined_blocks: &[TextBlock],
    progress: &mut ReviewState,
    timings: &mut BatchTimings,
    intermediate: bool,
) -> Result<Vec<String>, String> {
    // Save translated blocks before starting any potentially expensive render.
    let mut drafts = Vec::new();
    for (p, &(start, len)) in prepared_pages.iter_mut().zip(page_slices) {
        let next = &combined_blocks[start..start + len];
        let pending: Vec<i64> = progress
            .pending
            .range(start..start + len)
            .map(|&i| combined_blocks[i].id)
            .collect();
        if (!intermediate
            && (manifest["pages"][&p.fname]["pending_review_ids"].is_array()
                || progress.saved_pending.contains(&p.global_idx)))
            || next.iter().zip(&p.blocks).any(|(a, b)| {
                a.translated_text != b.translated_text
                    || a.romaji_text != b.romaji_text
                    || a.translation_local != b.translation_local
            })
        {
            if intermediate && !pending.is_empty() {
                progress.saved_pending.insert(p.global_idx);
            }
            let mut page = store::page_data(next);
            page["pending_review_ids"] = json!(pending);
            page["applied"] = crate::translation::details(
                template,
                cur_cfg,
                active_model,
                progress.visual.contains(&p.global_idx),
            );
            page["source_stamp"] = p.source_stamp.clone();
            page["model"] = json!(active_model);
            page["ocr"] = if p.from_saved_manifest {
                manifest["pages"][&p.fname]["ocr"].clone()
            } else {
                json!(opts.ocr)
            };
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
        let start = Instant::now();
        let conflicts = store::checkpoint(&opts.output_dir, drafts)?;
        timings.checkpoint_us += start.elapsed().as_micros();
        for name in &conflicts {
            push_folder_state(state, |j| {
                j.logs
                    .push(format!("Конфликт версий {name}. Сохранена ручная правка."))
            });
        }
        return Ok(conflicts);
    }
    Ok(Vec::new())
}

const MAX_MEMORY_RETRIES: usize = 2;

/// Retry only the failed local turns. Keep chapter cache scope aligned even
/// when different pages reuse a block ID or repeat the same source phrase.
fn local_retry_request(
    template: &TranslateBatchRequest,
    model: &str,
    blocks: &[TextBlock],
    original_indices: &[usize],
    scopes: &[String],
) -> (Vec<usize>, TranslateBatchRequest) {
    debug_assert!(model.starts_with("llamacpp::"));
    let mut req = template.clone();
    req.model = model.to_owned();
    req.cloud_api_key.clear();
    req.cloud_url.clear();
    req.blocks.clear();
    req.turn_scopes.clear();
    req.force_local_indices.clear();
    let mut indices = Vec::new();
    for (pos, &i) in original_indices.iter().enumerate() {
        let block = &blocks[i];
        if needs_translation(block, &req.target_lang) {
            indices.push(i);
            req.blocks.push(block.clone());
            req.turn_scopes.push(scopes[pos].clone());
        }
    }
    (indices, req)
}

async fn wait_for_memory(
    state: &AppState,
    limit: miko_translator::llamacpp::MemoryLimit,
    attempt: usize,
    remaining: usize,
    range: &str,
    ctrl: &TranslateRunControl,
) -> bool {
    let seconds = limit.wait_secs();
    let abort = state.folder_abort_step.notified();
    tokio::pin!(abort);
    abort.as_mut().enable();
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(seconds);
    let mut first = true;
    loop {
        if ctrl.is_cancelled() {
            return false;
        }
        let left = deadline
            .saturating_duration_since(tokio::time::Instant::now())
            .as_millis()
            .div_ceil(1000);
        let paused = state.folder_pause_flag.load(AtomicOrd::SeqCst);
        let message = if paused {
            "Пауза перед повтором перевода".to_string()
        } else if left > 0 {
            format!("{limit}. Повтор {attempt}/{MAX_MEMORY_RETRIES} через {left} с · {range} · осталось {remaining} реплик")
        } else {
            format!("Повтор {attempt}/{MAX_MEMORY_RETRIES} · {range} · осталось {remaining} реплик")
        };
        push_folder_state(state, |j| {
            if j.status != "running" {
                return;
            }
            j.phase = if paused {
                "paused"
            } else if left > 0 {
                "memory_wait"
            } else {
                "llm"
            }
            .into();
            j.message = message.clone();
            j.live["stage"] = json!(j.phase);
            j.live["activity"] = json!(j.phase);
            j.live["stage_label"] = json!(message);
            j.live["memory_wait_secs"] = json!(left);
            if first {
                j.logs.push(format!("[Память] {limit}. Готовые реплики сохранены. Повтор {attempt}/{MAX_MEMORY_RETRIES} через {seconds} с · {range}"));
            }
        });
        first = false;
        if !paused && left == 0 {
            return !ctrl.is_cancelled();
        }
        tokio::select! {
            _=ctrl.wait_cancelled()=>return false,
            _=&mut abort=>return false,
            _=tokio::time::sleep(std::time::Duration::from_secs(1))=>{}
        }
    }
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
    run_chapter(state, opts, next_run_id(), None).await
}

async fn run_chapter(
    state: Arc<AppState>,
    opts: BatchFolderOptions,
    run_id: String,
    overrides: Option<TranslateFolderPayload>,
) -> Result<BatchFolderReport, String> {
    let progress = state.clone();
    let id = run_id.clone();
    miko_translator::client::with_local_activity(
        move |stage| {
            push_folder_state(&progress, |j| {
                if j.live["run_id"] == id && j.status == "running" {
                    j.live["activity"] = json!(stage);
                }
            });
        },
        process_batches(state, opts, run_id, overrides),
    )
    .await
}

async fn process_batches(
    state: Arc<AppState>,
    opts: BatchFolderOptions,
    run_id: String,
    overrides: Option<TranslateFolderPayload>,
) -> Result<BatchFolderReport, String> {
    let t_batch = Instant::now();
    state.begin_memory_report();
    let llm_stats_start = state.translator.llamacpp().inference_stats();
    let (mut checked, mut corrected, mut review_errors) = (0, 0, 0);
    let mut hybrid_reviewer: Option<(String, Option<String>)> = None;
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

    let pinned_local = overrides
        .as_ref()
        .filter(|o| o.enforce_local_only)
        .and_then(|o| o.pinned_local_model.clone());
    let local_only_locked = overrides.as_ref().is_some_and(|o| o.enforce_local_only);
    let total = opts.images.len();
    let job_config = || {
        let mut cfg = state
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(ref run) = overrides {
            run.apply(&mut cfg);
        }
        cfg.translation_snapshot()
    };
    let cfg = job_config();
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

    let init_model = pinned_local
        .clone()
        .or_else(|| {
            opts.model_override
                .clone()
                .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"))
        })
        .unwrap_or_else(|| cfg.selected_model.clone());
    let init_cloud_only = if local_only_locked {
        false
    } else {
        cfg.cloud_only_no_local_fallback
    };

    push_folder_state(&state, |j| {
        if state.folder_stop_flag.load(AtomicOrd::SeqCst) {
            return;
        }
        j.status = "running".to_string();
        j.total = total;
        j.done = 0;
        j.published.clear();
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
        if let Some(warning) = opts.ocr.warning {
            j.logs.push(warning.to_owned());
        }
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
    let progress_tracker = Arc::new(Mutex::new(ChapterProgressTracker::new(
        total,
        cfg.chapter_prepass,
    )));
    let ticker_alive = Arc::new(AtomicBool::new(true));
    let _ticker_guard = TickerStopGuard(ticker_alive.clone());
    {
        let st_tick = state.clone();
        let step_ms_tick = step_started_ms.clone();
        let alive_tick = ticker_alive.clone();
        let tracker_tick = progress_tracker.clone();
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
                    if let Ok(tr) = tracker_tick.lock() {
                        tr.apply_to_live(&mut j.live, j.done, total_ms_now);
                    }
                });
            }
        });
    }

    let saved_names: Vec<miko_core::GlossaryEntry> = if cfg.name_lock {
        serde_json::from_value(manifest["name_lock"].clone()).unwrap_or_default()
    } else {
        Vec::new()
    };
    let (file_gloss_entries, file_gloss_sources) =
        crate::translation::load_folder_glossary_files(&state, &opts.source_dir);
    if !file_gloss_sources.is_empty() {
        let glog = format!(
            "[Словарь папки] Подхвачены внешние файлы: {} (всего {} записей)",
            file_gloss_sources.join(", "),
            file_gloss_entries.len()
        );
        push_folder_state(&state, |j| {
            j.logs.push(glog.clone());
        });
    }
    let mut effective_glossary =
        crate::translation::glossary(&state, &cfg, Some(&opts.source_dir), &saved_names);
    let canon_overrides = state.db.load_canon_overrides("en").unwrap_or_default();

    let mut timings = BatchTimings::default();
    let mut processed = 0usize;
    let mut skipped = 0usize;
    let mut failed_files = Vec::new();
    let mut incomplete_files = Vec::new();
    let mut missing_blocks = 0usize;
    let mut skipped_target_lang = 0usize;
    let mut stopped_early = false;
    let mut memory_pause: Option<String> = None;
    let mut memory_retries = 0usize;
    // Preserve provenance per occurrence, even when the same text repeats.
    let mut chapter_brief_str =
        serde_json::from_value::<ChapterAnalysis>(manifest["chapter_analysis"].clone())
            .map(|a| a.chapter_brief_with_name_lock(600, cfg.name_lock))
            .unwrap_or_default();
    let mut neighbors = Neighbors::new();
    let mut preflight_force_local = false;
    let mut logged_fallback_warn = false;

    type PrefetchedTurn = ((usize, usize), String, String);
    #[derive(Default)]
    struct PrefetchOutput {
        translated: Vec<PrefetchedTurn>,
        refused: std::collections::HashSet<(usize, usize)>,
    }
    struct PendingCloudPrefetch {
        model_used: String,
        triggered: Arc<AtomicBool>,
        trigger: Arc<tokio::sync::Notify>,
        abort_untriggered: Arc<AtomicBool>,
        abort_notify: Arc<tokio::sync::Notify>,
        handle: tokio::task::JoinHandle<PrefetchOutput>,
    }
    let mut pending_prefetch: Option<PendingCloudPrefetch> = None;

    let batch_sz = miko_core::AppConfig::batch_size(cfg.batch_pages) as usize;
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
        let cur_cfg = job_config();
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
            let cloud_only = cur_cfg.cloud_only_no_local_fallback;
            let t_page = Instant::now();

            if !img_path.is_file() {
                return Err(format!(
                    "[ОШИБКА ЧТЕНИЯ] {fname}: файл не найден — страница пропущена"
                ));
            }

            let ocr_opts = OcrOptions {
                rtl: opts.ocr.rtl,
                detect_free_text: opts.detect_free_text,
                text_filter_mode: opts.text_filter_mode.clone(),
                min_text_length: (cur_cfg.min_text_length as usize).max(1),
                skip_sfx: cur_cfg.skip_sfx,
                skip_sighs: cur_cfg.skip_sighs,
                ..Default::default()
            };
            let ocr_sig = compute_ocr_opts_sig(&ocr_opts, opts.ocr.lang);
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
                        .into_rgb8();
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
                    st_ocr.with_ocr_engine("Глава · OCR", move |eng| {
                        eng.process_rgb_image(&rgb, &ocr_opts_clone)
                            .map(|res| res.blocks)
                            .map_err(|e| e.to_string())
                    })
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
    let mut chapter_uses_local_llm = false;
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
            let cur_cfg = job_config();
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
                skipped_target_lang += count_manifest_skipped_target_lang(
                    &manifest["pages"][&fname],
                    &opts.target_lang,
                );
                let el = t_batch.elapsed().as_secs();
                let now_ms_skip = t_batch.elapsed().as_millis() as u64;
                if let Ok(mut tr) = progress_tracker.lock() {
                    tr.record_skipped_page();
                }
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
                    if let Ok(tr) = progress_tracker.lock() {
                        tr.apply_to_live(&mut j.live, j.done, now_ms_skip);
                    }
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
                    let page_phrases = pre_page
                        .blocks
                        .iter()
                        .filter(|b| !b.is_deleted && !b.original_text.trim().is_empty())
                        .count();
                    if let Ok(mut tr) = progress_tracker.lock() {
                        tr.record_prepass_page(page_phrases);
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
            if let Ok(mut tr) = progress_tracker.lock() {
                tr.enter_pass0();
            }
            // Build the chapter from the source list even on a selected-files retry.
            let by_name: HashMap<_, _> = prepass_pages_all
                .iter()
                .map(|p| (p.fname.as_str(), p))
                .collect();
            let mut all_blocks = Vec::new();
            let mut boundaries = Vec::new();
            for path in collect_folder_images(&opts.source_dir) {
                let Ok(k) = store::key(&path) else { continue };
                if let Some(p) = by_name.get(k) {
                    boundaries.push((k.to_owned(), all_blocks.len()));
                    all_blocks.extend_from_slice(&p.blocks);
                    continue;
                }
                let saved = &manifest["pages"][k];
                let ocr = &manifest["ocr_prepass"][k];
                let source = if store::current(saved, &path) && saved["blocks"].is_array() {
                    saved
                } else if ocr["source_stamp"] == store::stamp(&path) {
                    ocr
                } else {
                    continue;
                };
                if let Ok(b) = serde_json::from_value::<Vec<TextBlock>>(source["blocks"].clone()) {
                    boundaries.push((k.to_owned(), all_blocks.len()));
                    all_blocks.extend(b);
                }
            }
            for (j, (name, start)) in boundaries.iter().enumerate() {
                let end = boundaries
                    .get(j + 1)
                    .map(|p| p.1)
                    .unwrap_or(all_blocks.len());
                let prev = all_blocks[..*start]
                    .iter()
                    .rev()
                    .find(|b| !b.is_deleted)
                    .map(|b| b.original_text.clone());
                let next = all_blocks[end..]
                    .iter()
                    .find(|b| !b.is_deleted)
                    .map(|b| b.original_text.clone());
                neighbors.insert(name.clone(), (prev, next));
            }
            let cur_cfg = job_config();
            let series_hint = extract_series_hint_from_path(&opts.source_dir);
            let merged_canon = merge_overrides(builtin_canon_en(), &canon_overrides);
            let analysis = ChapterAnalysis::build_with_options(
                &all_blocks,
                series_hint.as_deref(),
                &merged_canon,
                builtin_fandom_db(),
                cur_cfg.jmnedict_enabled,
            );
            if cur_cfg.name_lock {
                // Приоритет: folder glossary > global glossary > auto name-lock (+ fandom terms)
                effective_glossary = crate::translation::glossary(
                    &state,
                    &cur_cfg,
                    Some(&opts.source_dir),
                    &analysis.name_lock,
                );
                manifest["name_lock"] = json!(analysis.name_lock);
            } else {
                effective_glossary =
                    crate::translation::glossary(&state, &cur_cfg, Some(&opts.source_dir), &[]);
                manifest["name_lock"] = json!([]);
            }
            manifest["chapter_analysis"] = json!(analysis);
            store::metadata(&opts.output_dir, &manifest)?;

            chapter_brief_str = analysis.chapter_brief_with_name_lock(600, cur_cfg.name_lock);
            let selected = pinned_local.clone().unwrap_or_else(|| {
                state
                    .folder_dynamic_model
                    .read()
                    .ok()
                    .and_then(|v| v.clone())
                    .unwrap_or_else(|| cur_cfg.selected_model.clone())
            });
            let is_local_selected =
                matches!(strip_model_prefix(&selected).0, Some("ollama" | "llamacpp"));
            let use_phrase_split = cur_cfg.preflight_nsfw_split
                && !cur_cfg.cloud_only_no_local_fallback
                && !is_local_selected;
            // При включённом раздельном режиме НЕ переводим всю главу на локальную модель целиком:
            // обычные реплики идут в Облако, а в локальную 18+ модель — только явные 18+ фразы и отказы.
            preflight_force_local = false;

            let names_cnt = analysis
                .name_lock
                .iter()
                .filter(|g| !g.note.starts_with("auto-lock:fandom-term:"))
                .count();
            let analysis_log = format!(
                "[Анализ] имён: {names_cnt}, 18+ терминов: {}, повторов: {}, NSFW-плотность: {:.2}",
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
                        || preflight_force_local
                        || review_requested(&cur_cfg, &opts.target_lang)));
            chapter_uses_local_llm = will_use_local_llm;
            if will_use_local_llm && opts.mock_text.is_none() {
                let _device = state
                    .translator
                    .llamacpp()
                    .acquire_device("Глава · освобождение ONNX")
                    .await;
                let dropped_ocr = state.ocr_engine.lock().ok().and_then(|mut g| g.take());
                if dropped_ocr.is_some() {
                    tracing::info!(
                        "Освободили VRAM от OCR-движка после prepass перед локальной LLM"
                    );
                }
                let dropped_cleaner = if is_local_selected {
                    let c = state.cleaner_engine.lock().ok().and_then(|mut g| g.take());
                    if c.is_some() {
                        tracing::info!(
                            "Освободили VRAM от cleaner-движка перед запуском локальной LLM"
                        );
                    }
                    c
                } else {
                    None
                };
                if dropped_ocr.is_some() || dropped_cleaner.is_some() {
                    miko_ort::drop_on_onnx_thread((dropped_ocr, dropped_cleaner));
                }
            }

            if opts.mock_text.is_none()
                && will_use_local_llm
                && state.translator.llamacpp().is_installed()
                && !state.folder_stop_flag.load(AtomicOrd::SeqCst)
            {
                let st_warm = state.clone();
                let run_id_warm = run_id.clone();
                let req_m_warm = selected;
                let fb_m_warm = cur_cfg.local_fallback_model_multilang.clone();
                let n_ctx_warm = cur_cfg.local_num_ctx;
                let n_moe_warm = cur_cfg.llamacpp_n_cpu_moe;
                let want_vision_warm =
                    cur_cfg.use_image_context && review_requested(&cur_cfg, &opts.target_lang);
                tokio::spawn(async move {
                    if st_warm.folder_stop_flag.load(AtomicOrd::SeqCst) {
                        return;
                    }
                    if let Some(warmed_m) = st_warm
                        .translator
                        .prewarm_local_target_with_vision(
                            &req_m_warm,
                            &fb_m_warm,
                            n_ctx_warm,
                            n_moe_warm,
                            want_vision_warm,
                        )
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
    if let Ok(mut tr) = progress_tracker.lock() {
        tr.set_batches_total(batches_total);
    }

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

    let mut deferred_render_batches: Vec<RenderBatchJob> = Vec::new();

    'batch_loop: for batch_idx in 0..num_batches_iter {
        let mut prefetched = HashMap::new();
        let mut prefetched_refused = std::collections::HashSet::new();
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
            if let Ok(pf_out) = pf.handle.await {
                let cur_model_now = pinned_local.clone().unwrap_or_else(|| {
                    state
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
                        })
                });
                if cur_model_now == pf.model_used {
                    for (position, orig, tr) in pf_out.translated {
                        if !orig.trim().is_empty()
                            && !tr.trim().is_empty()
                            && !miko_translator::is_refusal_response(&tr)
                        {
                            prefetched.insert(position, (orig, tr));
                        }
                    }
                    prefetched_refused = pf_out.refused;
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
                let cur_cfg = job_config();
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
                    skipped_target_lang += count_manifest_skipped_target_lang(
                        &manifest["pages"][&fname],
                        &opts.target_lang,
                    );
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
        let mut rolling_context =
            crate::translation::previous(&manifest, &opts.source_dir, &prepared_pages[0].fname);
        let cur_cfg = job_config();
        let cloud_only = cur_cfg.cloud_only_no_local_fallback;
        let mut active_model = pinned_local.clone().unwrap_or_else(|| {
            state
                .folder_dynamic_model
                .read()
                .ok()
                .and_then(|g| g.clone())
                .unwrap_or_else(|| cur_cfg.selected_model.clone())
        });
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
        let mut prefetched_indices = Vec::new();
        for (p, &(start, len)) in prepared_pages.iter().zip(&page_slices) {
            for (i, b) in combined_blocks[start..start + len].iter_mut().enumerate() {
                if b.is_deleted || !b.translated_text.trim().is_empty() {
                    continue;
                }
                if let Some((src, tr)) = prefetched.remove(&(p.global_idx, i)) {
                    if src == b.original_text.trim() {
                        b.translated_text = tr;
                        b.translation_local = false;
                        if b.romaji_text.trim().is_empty() {
                            b.romaji_text = kana_to_romaji(&src);
                        }
                        prefetch_hits += 1;
                        prefetched_indices.push(start + i);
                    }
                }
            }
        }

        // Older manifests may have stored unconverted kanji or refusal placeholders like `[Translation unavailable]`.
        // Also tag empty blocks already in the target language so reports match reviewed turn counts.
        sync_target_lang_skip_reason(&mut combined_blocks, &opts.target_lang);
        let to_translate_indices: Vec<usize> = combined_blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| needs_translation(b, &opts.target_lang))
            .map(|(i, _)| i)
            .collect();

        // Restore the accepted prefix of a partially completed page as well.
        for b in combined_blocks
            .iter()
            .take(to_translate_indices.first().copied().unwrap_or(0))
        {
            if !b.is_deleted
                && !b.translated_text.trim().is_empty()
                && !miko_translator::is_refusal_response(&b.translated_text)
                && !b.original_text.trim().is_empty()
            {
                rolling_context.push((
                    format!("{} => {}", b.original_text.trim(), b.translated_text.trim()),
                    b.translation_local,
                ));
            }
        }
        rolling_context.drain(..rolling_context.len().saturating_sub(16));
        let mut progress = ReviewState::default();
        let mut reviewer = None;
        if opts.mock_text.is_none()
            && local_review_enabled(&cur_cfg, &active_model, &opts.target_lang)
        {
            reviewer = Some(active_model.clone());
        } else if opts.mock_text.is_none()
            && !cloud_only
            && review_requested(&cur_cfg, &opts.target_lang)
        {
            let pref = &cur_cfg.local_fallback_model_multilang;
            if hybrid_reviewer.as_ref().is_none_or(|(key, _)| key != pref) {
                let found = state.translator.review_target(pref).await;
                if found.is_none() {
                    push_folder_state(&state, |j| {
                        j.logs.push(
                            "[Вычитка] Локальная модель недоступна. Сохраняю исходный перевод."
                                .into(),
                        )
                    });
                }
                hybrid_reviewer = Some((pref.clone(), found));
            }
            reviewer = hybrid_reviewer.as_ref().and_then(|(_, m)| m.clone());
        }
        let review_enabled = reviewer.is_some();
        if review_enabled && !opts.force_retranslate {
            for (p, &(start, len)) in prepared_pages.iter().zip(&page_slices) {
                if !p.from_saved_manifest {
                    continue;
                }
                let old = &manifest["pages"][&p.fname];
                if let Some(ids) = old["pending_review_ids"].as_array() {
                    for (i, block) in combined_blocks.iter().enumerate().skip(start).take(len) {
                        if ids.iter().any(|v| v.as_i64() == Some(block.id)) {
                            progress.pending.insert(i);
                        }
                    }
                }
            }
        }
        let mut template = crate::translation::template(
            &cur_cfg,
            Some(&opts.source_dir),
            &opts.target_lang,
            active_model.clone(),
            false,
        );
        template.glossary = effective_glossary.clone();
        template.chapter_brief = chapter_brief_str.clone();
        template.canon_overrides = canon_overrides.clone();
        template.lookahead_lines = batch_lookahead;
        template.force_local_nsfw_bypass = preflight_force_local;
        template.use_cache = !opts.force_retranslate;
        template.prefer_vision_session = review_enabled
            && cur_cfg.use_image_context
            && reviewer
                .as_deref()
                .is_some_and(|m| m.starts_with("llamacpp::"));
        crate::translation::set_history(&mut template, &rolling_context);
        // MA-09.4: Opt-in local-only series memory injection with R07 signature.
        let want_memory = overrides
            .as_ref()
            .and_then(|o| o.use_series_memory)
            .unwrap_or(false);
        let is_local_route = local_only_locked
            || cur_cfg.translation_profile == "local_only"
            || matches!(
                strip_model_prefix(&active_model).0,
                Some("ollama" | "llamacpp")
            );
        if want_memory && is_local_route {
            let sid = overrides.as_ref().and_then(|o| o.series_id.as_deref());
            if let Some(mem) = crate::ai::memory::resolve_translation_memory(
                &state,
                &opts.source_dir,
                &opts.target_lang,
                sid,
                cur_cfg.name_lock,
            ) {
                template.series_memory_prompt = mem.prompt;
                template.series_memory_signature = mem.signature;
                template.series_memory_ambiguous_terms = mem.ambiguous_terms;
            }
        }
        if !combined_blocks.is_empty()
            && (!to_translate_indices.is_empty()
                || prefetch_hits > 0
                || !progress.pending.is_empty())
        {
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
                let now_ms_tr = t_batch.elapsed().as_millis() as u64;
                step_started_ms.store(now_ms_tr, AtomicOrd::SeqCst);
                let batch_translatable_total = combined_blocks
                    .iter()
                    .filter(|b| !b.is_deleted && !b.original_text.trim().is_empty())
                    .count();
                let batch_cached_cnt = batch_translatable_total.saturating_sub(b_cnt);
                if let Ok(mut tr) = progress_tracker.lock() {
                    tr.start_llm_batch(b_cnt, batch_cached_cnt, now_ms_tr);
                }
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
                    if let Ok(tr) = progress_tracker.lock() {
                        tr.apply_to_live(&mut j.live, j.done, now_ms_tr);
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
                    && !matches!(
                        strip_model_prefix(&active_model).0,
                        Some("ollama" | "llamacpp")
                    )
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
                    let mut pf_scopes = Vec::new();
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
                            pf_scopes.push(turn_scope(
                                &opts.source_dir,
                                np,
                                i,
                                &cur_cfg,
                                &neighbors,
                            ));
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
                        let pf_template = template.clone();

                        let handle = tokio::spawn(async move {
                            tokio::select! {
                                biased;
                                _ = st_pf.folder_stop_notify.notified() => return PrefetchOutput::default(),
                                _ = abort_not_w.notified() => return PrefetchOutput::default(),
                                _ = trig_w.notified() => {}
                            }
                            if abort_flag_w.load(AtomicOrd::SeqCst)
                                || st_pf.folder_stop_flag.load(AtomicOrd::SeqCst)
                            {
                                return PrefetchOutput::default();
                            }
                            let live_cfg = st_pf
                                .config
                                .read()
                                .unwrap_or_else(|e| e.into_inner())
                                .translation_snapshot();
                            let live_model = st_pf
                                .folder_dynamic_model
                                .read()
                                .ok()
                                .and_then(|g| g.clone())
                                .unwrap_or_else(|| live_cfg.selected_model.clone());
                            if live_cfg.cloud_only_no_local_fallback
                                || live_cfg.unsloth_url.is_empty()
                                || live_cfg.unsloth_url != pf_template.cloud_url
                                || matches!(
                                    strip_model_prefix(&live_model).0,
                                    Some("ollama" | "llamacpp")
                                )
                                || strip_model_prefix(&live_model).1
                                    != strip_model_prefix(&pf_model).1
                            {
                                return PrefetchOutput::default();
                            }

                            let pf_cnt = pf_blocks.len();
                            push_live_event_only(
                                &st_pf,
                                &run_id_pf,
                                &format!(
                                    "⚡ Конвейер: облако в фоне переводит пачку {pf_b_num}/{pf_b_tot} ({pf_cnt} фраз), пока работает локальная ИИ"
                                ),
                            );
                            // Use the same dialogue history, chapter brief, glossary and prompt
                            // as the foreground batch, retaining the cloud context filter.
                            let pf_req = TranslateBatchRequest {
                                blocks: pf_blocks,
                                turn_scopes: pf_scopes,
                                model: live_model,
                                cloud_only_no_local_fallback: true,
                                prefetch_cloud_only: true,
                                cloud_url: live_cfg.unsloth_url,
                                cloud_api_key: live_cfg.unsloth_api_key,
                                lookahead_lines: next_lookahead,
                                force_local_nsfw_bypass: false,
                                split_nsfw_phrases_to_local: true,
                                series_memory_prompt: String::new(),
                                series_memory_signature: String::new(),
                                series_memory_ambiguous_terms: Vec::new(),
                                ..pf_template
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
                                    let mut refused = std::collections::HashSet::new();
                                    for idx in res.cloud_refused_indices {
                                        if let Some(&pos) = pf_positions.get(idx) {
                                            refused.insert(pos);
                                        }
                                    }
                                    let mut translated = Vec::new();
                                    for (b, position) in res.blocks.into_iter().zip(pf_positions) {
                                        let o = b.original_text.trim().to_string();
                                        let t = b.translated_text.trim().to_string();
                                        if !o.is_empty() && !t.is_empty() {
                                            if miko_translator::is_refusal_response(&t) {
                                                refused.insert(position);
                                            } else {
                                                translated.push((position, o, t));
                                            }
                                        }
                                    }
                                    if !translated.is_empty() || !refused.is_empty() {
                                        let refused_note = if !refused.is_empty() {
                                            format!(
                                                ", отказов облака: {} → локальная ИИ",
                                                refused.len()
                                            )
                                        } else {
                                            String::new()
                                        };
                                        push_live_event_only(
                                            &st_pf,
                                            &run_id_pf,
                                            &format!(
                                                "✓ Конвейер: облако в фоне завершило пачку {pf_b_num}/{pf_b_tot} (+{} фраз{refused_note})",
                                                translated.len()
                                            ),
                                        );
                                    }
                                    PrefetchOutput {
                                        translated,
                                        refused,
                                    }
                                }
                                Err(_) => PrefetchOutput::default(),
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
                let tracker_prog = progress_tracker.clone();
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
                        if ev.stage == "llm" {
                            if let Ok(mut tr) = tracker_prog.lock() {
                                tr.on_llm_progress(ev.completed_phrases, ev.total_phrases, now_ms);
                            }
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
                            if let Ok(tr) = tracker_prog.lock() {
                                tr.apply_to_live(&mut j.live, j.done, now_ms);
                            }
                        });
                    });
                let batch_ctrl = TranslateRunControl::new(
                    state.folder_stop_flag.clone(),
                    state.folder_stop_notify.clone(),
                );
                let mut scopes = Vec::with_capacity(req_blocks.len());
                let mut force_local_indices = std::collections::HashSet::new();
                for (p, &(start, len)) in prepared_pages.iter().zip(&page_slices) {
                    for i in 0..len {
                        if let Ok(req_pos) = to_translate_indices.binary_search(&(start + i)) {
                            scopes.push(turn_scope(&opts.source_dir, p, i, &cur_cfg, &neighbors));
                            if prefetched_refused.contains(&(p.global_idx, i)) {
                                force_local_indices.insert(req_pos);
                            }
                        }
                    }
                }
                let request = TranslateBatchRequest {
                    blocks: req_blocks,
                    turn_scopes: scopes.clone(),
                    force_local_indices,
                    ..template.clone()
                };
                let tr_fut = state.translator.translate_blocks_with_control(
                    request,
                    Some(&state.db),
                    Some(progress_cb.clone()),
                    Some(batch_ctrl.clone()),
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
                if !matches!(tr_outcome, Some(Ok(_))) && prefetch_hits > 0 {
                    if review_enabled {
                        progress.pending.extend(prefetched_indices.iter().copied());
                    }
                    checkpoint_drafts(
                        &state,
                        &opts,
                        &manifest,
                        &cur_cfg,
                        &template,
                        &active_model,
                        &detected_lang,
                        &mut prepared_pages,
                        &page_slices,
                        &combined_blocks,
                        &mut progress,
                        &mut timings,
                        true,
                    )?;
                }
                match tr_outcome {
                    Some(Ok(tr_res)) => {
                        push_folder_state(&state, |j| {
                            j.live["activity"] = json!("received");
                            j.message = "Ответ получен, проверяем реплики".into();
                        });
                        batch_llm_ms = tr_res.elapsed_ms;
                        timings.translation_ms += tr_res.elapsed_ms;
                        nsfw_local_used = tr_res.censored_fallback;
                        let mut was_cancelled = tr_res.cancelled;

                        for (&orig_i, tr_blk) in to_translate_indices.iter().zip(tr_res.blocks) {
                            combined_blocks[orig_i] = tr_blk;
                        }
                        active_model = tr_res.active_model;
                        detected_lang = tr_res.detected_lang;
                        let mut retry = tr_res.memory_retry;
                        let mut attempts = 0;
                        let mut missed = tr_res.untranslated_count;
                        let mut calls = tr_res.api_calls;
                        while let Some((model, limit)) = retry.take() {
                            let (pending, req) = local_retry_request(
                                &template,
                                &model,
                                &combined_blocks,
                                &to_translate_indices,
                                &scopes,
                            );
                            if pending.is_empty() {
                                break;
                            }
                            if review_enabled {
                                progress.pending.extend(
                                    to_translate_indices
                                        .iter()
                                        .chain(&prefetched_indices)
                                        .copied()
                                        .filter(|&i| {
                                            review_candidate(
                                                &combined_blocks[i],
                                                cur_cfg.ultra_proofread_mode == "full",
                                            )
                                        }),
                                );
                            }
                            let conflicts = checkpoint_drafts(
                                &state,
                                &opts,
                                &manifest,
                                &cur_cfg,
                                &template,
                                &active_model,
                                &detected_lang,
                                &mut prepared_pages,
                                &page_slices,
                                &combined_blocks,
                                &mut progress,
                                &mut timings,
                                true,
                            )?;
                            if !conflicts.is_empty() {
                                failed_files.extend(conflicts);
                                stopped_early = true;
                                break 'batch_loop;
                            }
                            if attempts >= MAX_MEMORY_RETRIES
                                || was_cancelled
                                || batch_ctrl.is_cancelled()
                            {
                                memory_pause = Some(format!(
                                    "{limit} · {range_lbl} · осталось {} реплик",
                                    pending.len()
                                ));
                                missing_blocks += pending.len();
                                stopped_early = true;
                                break 'batch_loop;
                            }
                            attempts += 1;
                            if !wait_for_memory(
                                &state,
                                limit,
                                attempts,
                                pending.len(),
                                &range_lbl,
                                &batch_ctrl,
                            )
                            .await
                            {
                                stopped_early = true;
                                break 'batch_loop;
                            }
                            memory_retries += 1;
                            step_started_ms
                                .store(t_batch.elapsed().as_millis() as u64, AtomicOrd::SeqCst);
                            let retry_fut = state.translator.translate_blocks_with_control(
                                req,
                                Some(&state.db),
                                Some(progress_cb.clone()),
                                Some(batch_ctrl.clone()),
                            );
                            let retried = tokio::select! {
                                value=retry_fut=>value,
                                _=state.folder_abort_step.notified()=>{stopped_early=true;break 'batch_loop;}
                            };
                            match retried {
                                Ok(result) => {
                                    calls += result.api_calls;
                                    batch_llm_ms += result.elapsed_ms;
                                    timings.translation_ms += result.elapsed_ms;
                                    missed = result.untranslated_count;
                                    for (&idx, block) in pending.iter().zip(result.blocks) {
                                        combined_blocks[idx] = block;
                                    }
                                    was_cancelled |= result.cancelled;
                                    retry = result.memory_retry;
                                    if retry.is_none() && !result.cancelled {
                                        push_folder_state(&state, |j| {
                                            j.logs.push(format!("[Повтор] {range_lbl} · допереведено {} из {} реплик",pending.len().saturating_sub(missed),pending.len()))
                                        });
                                    }
                                }
                                Err(err) => {
                                    memory_pause=Some(format!("Повтор после нехватки памяти не удался · {range_lbl} · {err}"));
                                    missing_blocks += pending.len();
                                    stopped_early = true;
                                    break 'batch_loop;
                                }
                            }
                        }
                        if was_cancelled {
                            let tr_done_cnt = b_cnt.saturating_sub(missed);
                            let pause_log = format!(
                                "[ПАУЗА] Пачка {b_num}/{batches_total}: переведено {tr_done_cnt}/{b_cnt} фраз (сохранено в кэш)"
                            );
                            push_folder_state(&state, |j| {
                                j.logs.push(pause_log.clone());
                            });
                        } else {
                            let nsfw_tag = if nsfw_local_used {
                                " [18+ фоллбэк]"
                            } else {
                                ""
                            };
                            let miss_tag = if missed > 0 {
                                format!(" · ⚠️ пропущено фраз: {missed}")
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
                            let fast_tag = if tr_res.fast_dict_hits > 0 {
                                format!(" · словарь {}", tr_res.fast_dict_hits)
                            } else {
                                String::new()
                            };
                            let llm_log = format!(
                            "[ИИ] Пачка {b_num}/{batches_total}: модель={active_model}, фраз={b_cnt}, кэш={}, запросов={}, время={:.1}с{fast_tag}{nsfw_tag}{qa_tag}{miss_tag}",
                            tr_res.cache_hits + prefetch_hits,
                            calls,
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

            let fallback_local_review = !review_enabled
                && !cloud_only
                && opts.mock_text.is_none()
                && local_review_enabled(&cur_cfg, &active_model, &opts.target_lang);
            if review_enabled || fallback_local_review {
                template.model = reviewer.unwrap_or_else(|| active_model.clone());
                progress.pending.extend(
                    to_translate_indices
                        .iter()
                        .chain(&prefetched_indices)
                        .copied()
                        .filter(|&i| {
                            review_candidate(
                                &combined_blocks[i],
                                cur_cfg.ultra_proofread_mode == "full",
                            )
                        }),
                );
                if !progress.pending.is_empty() && !state.folder_stop_flag.load(AtomicOrd::SeqCst) {
                    let start_review = Instant::now();
                    review_batch(
                        &state,
                        &run_id,
                        &cur_cfg,
                        template.clone(),
                        &prepared_pages,
                        &page_slices,
                        &mut combined_blocks,
                        &mut progress,
                        (&step_started_ms, t_batch),
                    )
                    .await;
                    let review_ms = start_review.elapsed().as_millis();
                    checked += progress.checked;
                    corrected += progress.corrected;
                    review_errors += progress.errors;
                    timings.review_ms += review_ms;
                    batch_llm_ms += review_ms;
                }
            }
            let conflicts = checkpoint_drafts(
                &state,
                &opts,
                &manifest,
                &cur_cfg,
                &template,
                &active_model,
                &detected_lang,
                &mut prepared_pages,
                &page_slices,
                &combined_blocks,
                &mut progress,
                &mut timings,
                false,
            )?;
            prepared_pages.retain(|p| !conflicts.contains(&p.fname));
            failed_files.extend(conflicts);
        }

        if !progress.pending.is_empty() {
            stopped_early = true;
            break 'batch_loop;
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

        // --- ЭТАП 3 ПАЧКИ: Фазовый отложенный рендер (для локальной LLM) или немедленный рендер ---
        let stop_requested_before_render = state.folder_stop_flag.load(AtomicOrd::SeqCst);
        let has_more_batches = batch_idx + 1 < num_batches_iter;
        let pause_after_this =
            state.folder_pause_after_page.load(AtomicOrd::SeqCst) && has_more_batches;
        let local_llm_involved = chapter_uses_local_llm
            || nsfw_local_used
            || review_enabled
            || matches!(
                strip_model_prefix(&active_model).0,
                Some("llamacpp" | "ollama")
            );
        let remaining_need_llm = if use_two_phase && has_more_batches {
            let next_start = batch_ranges[batch_idx + 1].0;
            remaining_pages_need_llm(
                &prepass_pages_all[next_start..],
                &manifest,
                &opts.target_lang,
                opts.force_retranslate,
                review_enabled,
            )
        } else {
            false
        };
        let defer_this_batch = should_defer_batch_render(
            use_two_phase,
            has_more_batches,
            remaining_need_llm,
            local_llm_involved,
            opts.mock_text.is_some(),
            stop_requested_before_render || pause_after_this,
        );

        let now_ms_batch_done = t_batch.elapsed().as_millis() as u64;
        if let Ok(mut tr) = progress_tracker.lock() {
            if to_translate_indices.is_empty() {
                let cached_batch_phrases = prepared_pages
                    .iter()
                    .flat_map(|p| p.blocks.iter())
                    .filter(|b| !b.is_deleted && !b.original_text.trim().is_empty())
                    .count();
                tr.start_llm_batch(0, cached_batch_phrases, now_ms_batch_done);
            }
            tr.finish_llm_batch(now_ms_batch_done);
        }

        let deferred_pages_cnt = prepared_pages.len();
        let render_job = RenderBatchJob {
            b_num,
            prepared_pages,
            active_model: active_model.clone(),
            detected_lang: detected_lang.clone(),
            batch_llm_ms,
            nsfw_local_used,
            cloud_only,
            cur_cfg: cur_cfg.clone(),
            template,
            had_new_translations: !to_translate_indices.is_empty() || prefetch_hits > 0,
            visual_pages: progress.visual,
        };

        if defer_this_batch {
            sync_deferred_manifest_context(&mut manifest, &render_job.prepared_pages);
            let drafted_batch_names: Vec<String> = render_job
                .prepared_pages
                .iter()
                .map(|p| p.fname.clone())
                .collect();
            deferred_render_batches.push(render_job);
            let now_ms_def = t_batch.elapsed().as_millis() as u64;
            if let Ok(mut tr) = progress_tracker.lock() {
                tr.add_drafted_pages(drafted_batch_names);
            }
            let el_def = t_batch.elapsed().as_secs();
            let def_msg = format!(
                "📦 Пачка {b_num}/{batches_total} переведена ({deferred_pages_cnt} стр., черновик сохранён) · очистка и вёрстка пойдут после перевода всей главы"
            );
            push_folder_state(&state, |j| {
                j.elapsed_sec = el_def;
                j.phase = "llm".to_string();
                j.message = def_msg.clone();
                j.logs.push(def_msg.clone());
                push_live_event_obj(
                    &mut j.live,
                    &run_id,
                    "llm",
                    &def_msg,
                    &active_model,
                    0,
                    0,
                    0,
                    cloud_only,
                    Some(&def_msg),
                );
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("batch_index".into(), json!(b_num));
                    obj.insert("batches_total".into(), json!(batches_total));
                }
                if let Ok(tr) = progress_tracker.lock() {
                    tr.apply_to_live(&mut j.live, j.done, now_ms_def);
                }
            });
            continue 'batch_loop;
        }

        deferred_render_batches.push(render_job);
        let phased_drain = deferred_render_batches.len() > 1;
        let pages_queued: usize = deferred_render_batches
            .iter()
            .map(|b| b.prepared_pages.len())
            .sum();
        let now_ms_render_start = t_batch.elapsed().as_millis() as u64;
        if let Ok(mut tr) = progress_tracker.lock() {
            tr.start_render_pass(pages_queued, now_ms_render_start);
        }
        if phased_drain {
            let phase3_msg = format!(
                "🎨 Фаза 3: очистка и вёрстка всех переведённых страниц ({pages_queued} стр. за один проход)"
            );
            push_folder_state(&state, |j| {
                j.phase = "render".to_string();
                j.message = phase3_msg.clone();
                j.logs.push(phase3_msg.clone());
                if let Ok(tr) = progress_tracker.lock() {
                    tr.apply_to_live(&mut j.live, j.done, now_ms_render_start);
                }
            });
        }
        let jobs_to_render = std::mem::take(&mut deferred_render_batches);
        let jobs_count = jobs_to_render.len();
        for (job_pos, job) in jobs_to_render.into_iter().enumerate() {
            let shrink_last = job_pos + 1 == jobs_count;
            let mut acc = RenderBatchAcc {
                manifest: &mut manifest,
                timings: &mut timings,
                processed: &mut processed,
                skipped,
                failed_files: &mut failed_files,
                incomplete_files: &mut incomplete_files,
                missing_blocks: &mut missing_blocks,
                skipped_target_lang: &mut skipped_target_lang,
                stopped_early: &mut stopped_early,
                progress_tracker: &progress_tracker,
            };
            if render_and_publish_batch(
                &state,
                &opts,
                overrides.as_ref(),
                &run_id,
                total,
                batches_total,
                t_batch,
                &step_started_ms,
                job,
                shrink_last,
                false,
                &mut acc,
            )
            .await
            {
                break 'batch_loop;
            }
        }
        if stop_requested_before_render
            || state.folder_stop_flag.load(AtomicOrd::SeqCst)
            || pause_after_this
        {
            stopped_early = true;
            break 'batch_loop;
        }
    }

    if let Some(pf) = pending_prefetch.take() {
        pf.abort_untriggered.store(true, AtomicOrd::SeqCst);
        pf.abort_notify.notify_waiters();
    }

    // Если цикл перевода завершился досрочно (пауза по памяти, стоп или ошибка на поздней пачке),
    // всё равно очищаем и сохраняем все ранее полностью переведённые пачки из очереди Фазы 3.
    if !deferred_render_batches.is_empty() {
        let pages_queued: usize = deferred_render_batches
            .iter()
            .map(|b| b.prepared_pages.len())
            .sum();
        let now_ms_tail = t_batch.elapsed().as_millis() as u64;
        if let Ok(mut tr) = progress_tracker.lock() {
            tr.start_render_pass(pages_queued, now_ms_tail);
        }
        let phase3_msg =
            format!("🎨 Фаза 3: дорисовываю уже переведённые страницы ({pages_queued} стр.)");
        push_folder_state(&state, |j| {
            j.phase = "render".to_string();
            j.message = phase3_msg.clone();
            j.logs.push(phase3_msg.clone());
            if let Ok(tr) = progress_tracker.lock() {
                tr.apply_to_live(&mut j.live, j.done, now_ms_tail);
            }
        });
        let tail_jobs = std::mem::take(&mut deferred_render_batches);
        let tail_count = tail_jobs.len();
        for (job_pos, job) in tail_jobs.into_iter().enumerate() {
            let shrink_last = job_pos + 1 == tail_count;
            let mut acc = RenderBatchAcc {
                manifest: &mut manifest,
                timings: &mut timings,
                processed: &mut processed,
                skipped,
                failed_files: &mut failed_files,
                incomplete_files: &mut incomplete_files,
                missing_blocks: &mut missing_blocks,
                skipped_target_lang: &mut skipped_target_lang,
                stopped_early: &mut stopped_early,
                progress_tracker: &progress_tracker,
            };
            if render_and_publish_batch(
                &state,
                &opts,
                overrides.as_ref(),
                &run_id,
                total,
                batches_total,
                t_batch,
                &step_started_ms,
                job,
                shrink_last,
                true,
                &mut acc,
            )
            .await
            {
                break;
            }
        }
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
    // Снимаем итоговые параметры загрузки до возможной выгрузки при < 1 GiB VRAM,
    // чтобы `projector_on_cpu` отражал состояние, в котором отработала глава.
    let (free_after_mib, cpu_moe, projector_on_cpu) =
        state.translator.llamacpp().runtime_memory_summary();
    // Выгружаем локальную модель в конце главы только при критическом дефиците VRAM (< 1 GiB),
    // чтобы не сбрасывать горячую модель перед редактором или следующей главой (обычный простой
    // 10 мин и выгрузка по потребности в `admit_onnx` остаются активными).
    if opts.mock_text.is_none() && matches!(miko_translator::gpu::free_mib(), Some(0..=1023)) {
        let manager = state.translator.llamacpp();
        if manager.try_unload_idle() {
            state.note_pressure(
                "После обработки главы выгружена локальная модель (критически мало VRAM)",
            );
        }
    }
    let total_ms = t_batch.elapsed().as_millis();
    let total_el = t_batch.elapsed().as_secs();
    let mut memory = state.finish_memory_report();
    if let Some(obj) = memory.as_object_mut() {
        obj.insert("free_after_mib".into(), json!(free_after_mib));
        obj.insert("cpu_moe".into(), json!(cpu_moe));
        obj.insert("projector_on_cpu".into(), json!(projector_on_cpu));
    }
    let llm_perf = state
        .translator
        .llamacpp()
        .inference_stats()
        .delta_since(&llm_stats_start);
    let llm_perf_log = (llm_perf.requests > 0).then(|| {
        let total_in = llm_perf.cache_tokens.saturating_add(llm_perf.prompt_tokens);
        format!(
            "[ИИ-скорость] запросов: {} · генерация: {:.1} ток/с ({} ток.) · ввод: {:.1} ток/с · кэш промпта: {:.1}% ({}/{total_in} ток.)",
            llm_perf.requests,
            llm_perf.decode_tok_s,
            llm_perf.predicted_tokens,
            llm_perf.prompt_tok_s,
            llm_perf.cache_hit_pct,
            llm_perf.cache_tokens,
        )
    });
    let report = json!({"memory":memory,"llm_perf":llm_perf,"memory_pause":memory_pause,"memory_retries":memory_retries,"checked":checked,"corrected":corrected,"review_errors":review_errors,
        "skipped_target_lang":skipped_target_lang,"review_ms":timings.review_ms,"elapsed_ms":total_ms,"status":final_status,"timestamp":unix_ts_now()});
    let report_saved = store::metadata(&opts.output_dir, &json!({"quality_run":report})).is_ok();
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
        j.message.push_str(&format!(
            " · вычитано {checked}, правок {corrected}, ошибок вычитки {review_errors}"
        ));
        if skipped_target_lang > 0 {
            j.message
                .push_str(&format!(", пропущено (целевой яз.) {skipped_target_lang}"));
        }
        if let Some(reason) = &memory_pause {
            j.message=format!("Пауза · {reason}. Готовые реплики сохранены. Освободите память и нажмите «Продолжить перевод».");
        }
        if !report_saved {
            j.logs.push("Не удалось сохранить сводку запуска".into());
        }
        if let Some(ref perf_line) = llm_perf_log {
            j.logs.push(perf_line.clone());
        }
        j.logs.push(format!("[Память] {memory}"));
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
        j.live["memory_paused"] = json!(memory_pause.is_some());
        j.live["memory_retries"] = json!(memory_retries);
        if let Ok(mut tr) = progress_tracker.lock() {
            if final_status == "completed" {
                tr.mark_done();
            } else {
                tr.drafted_files.clear();
            }
            tr.apply_to_live(&mut j.live, ready, total_ms as u64);
        }
        j.live["eta_sec"] = Value::Null;
        if final_status == "completed" {
            j.live["progress_pct"] = json!(100);
        }
    });

    let report_body = format!(
        "Miko-chan Manga Studio (Rust) — TRANSLATION REPORT\nRun: {run_id}\nSource: {}\nOutput: {}\nTarget Lang: {}\nStatus: {}\nTotal: {} | Processed: {} | Skipped: {} | Failed: {} | Elapsed: {} ms\n\n--- LOGS ---\n{}\n",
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
    let report_body=format!("{report_body}\nReady: {ready}\nMissing blocks: {missing_blocks}\nSkipped target-lang blocks: {skipped_target_lang}\nFailed files:\n{}\nIncomplete files:\n{}\n",failed_files.join("\n"),incomplete_files.join("\n"));
    if let Err(e) = miko_core::atomic::atomic_write(
        &opts.output_dir.join("TRANSLATION_REPORT.txt"),
        report_body.as_bytes(),
    ) {
        push_folder_state(&state, |j| {
            j.message.push_str(&format!(" Отчёт не записан ({e})"));
            j.logs.push(j.message.clone());
        });
    }
    if cfg.auto_export_chapter_book && final_status == "completed" {
        if let Err((_, Json(err))) =
            crate::chapter_book::auto_export(&state, &opts.source_dir, &opts.target_lang)
        {
            push_folder_state(&state, |j| {
                j.message
                    .push_str(&format!(" Книга не записана ({})", err["detail"]));
                j.logs.push(j.message.clone());
            });
        }
    }
    if cfg.auto_story_after_translation && final_status == "completed" {
        if let Some(note) = crate::ai::after_translation(
            state.clone(),
            opts.source_dir.to_string_lossy().to_string(),
            opts.target_lang.clone(),
            run_id,
            overrides.is_some(),
        )
        .await
        {
            push_folder_state(&state, |j| {
                j.message.push_str(note);
                j.logs.push(note.trim().to_owned());
            });
        }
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
        timings,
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

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct TranslateFolderPayload {
    #[serde(skip_serializing)]
    pub recovery_id: Option<String>,
    #[serde(flatten)]
    pub source: miko_ocr::SourceOptions,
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
    #[serde(flatten)]
    pub options: crate::translation::Options,
    #[serde(skip)]
    pub enforce_local_only: bool,
    #[serde(skip)]
    pub pinned_local_model: Option<String>,
    #[serde(default)]
    pub use_series_memory: Option<bool>,
    #[serde(default)]
    pub series_id: Option<String>,
}

impl TranslateFolderPayload {
    pub fn apply(&self, wcfg: &mut miko_core::AppConfig) {
        if let Some(bp) = self.batch_pages {
            wcfg.batch_pages = miko_core::AppConfig::batch_size(bp);
        }
        if let Some(sc) = self.font_scale_pct {
            wcfg.font_scale_pct = sc.clamp(65, 160);
        }
        if let Some(ref df) = self.default_font {
            wcfg.default_font = df.trim().to_string();
        }
        if let Some(v) = self.skip_sfx {
            wcfg.skip_sfx = v;
        }
        if let Some(v) = self.skip_sighs {
            wcfg.skip_sighs = v;
        }
        if let Some(v) = self.min_text_length {
            wcfg.min_text_length = v.clamp(1, 50);
        }
        if let Some(ref v) = self.overflow_mode {
            if !v.trim().is_empty() {
                wcfg.overflow_mode = v.trim().to_string();
            }
        }
        if let Some(v) = self.anti_censorship_prompt {
            wcfg.anti_censorship_prompt = v;
        }
        self.options.apply(wcfg);
        if let Some(v) = self.uppercase {
            wcfg.uppercase = v;
        }
        if let Some(v) = self.min_font_size {
            wcfg.min_font_size = v.clamp(8, 120);
        }
        if let Some(v) = self.max_font_size {
            wcfg.max_font_size = v.clamp(8, 200);
        }
        if self.enforce_local_only {
            if let Some(ref pinned) = self.pinned_local_model {
                wcfg.selected_model = pinned.clone();
                wcfg.local_fallback_model_multilang = pinned.clone();
            }
            wcfg.unsloth_api_key.clear();
            wcfg.cloud_only_no_local_fallback = false;
            wcfg.cloud_fallback_model = "none".to_string();
            wcfg.preflight_nsfw_split = false;
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct FolderPlanPreview {
    pub source_dir: String,
    pub output_dir_name: String,
    pub target_lang: String,
    pub total_images: usize,
    pub already_translated: usize,
    pub remaining_images: usize,
    pub planned_files: Vec<String>,
    pub batch_pages: u32,
}

pub(crate) fn plan_folder_run(
    state: &AppState,
    folder_path: &str,
    target_lang: &str,
    selected_files: Option<&[String]>,
    skip_existing: bool,
    force_retranslate: bool,
) -> Result<FolderPlanPreview, (StatusCode, &'static str)> {
    if reject_unc_path(Some(folder_path), "folder_path").is_err() {
        return Err((StatusCode::BAD_REQUEST, "Недопустимый путь главы"));
    }
    let source_dir = unwrap_source_folder(Path::new(folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return Err((StatusCode::FORBIDDEN, "Папка вне разрешённых директорий"));
    }
    if !source_dir.is_dir() {
        return Err((StatusCode::NOT_FOUND, "Папка главы не найдена"));
    }
    let mut images = collect_folder_images(&source_dir);
    if let Some(sel) = selected_files {
        let wanted: std::collections::HashSet<&str> = sel.iter().map(|s| s.trim()).collect();
        images.retain(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| wanted.contains(n))
        });
    }
    if images.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "В папке не найдено подходящих изображений",
        ));
    }
    let t_lang = target_lang.trim().to_ascii_lowercase();
    let output_dir = output_dir_for_folder(&source_dir, &t_lang);
    let init_manifest = if skip_existing && !force_retranslate {
        store::read(&output_dir).map_err(|_| {
            (
                StatusCode::CONFLICT,
                "Манифест главы повреждён или недоступен",
            )
        })?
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
    let batch_pages = state.config.read().map(|c| c.batch_pages).unwrap_or(15);
    let planned_files = images
        .iter()
        .filter_map(|p| p.file_name()?.to_str().map(str::to_owned))
        .collect::<Vec<_>>();
    let total_images = planned_files.len();
    let output_dir_name = output_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output")
        .to_owned();
    Ok(FolderPlanPreview {
        source_dir: source_dir.to_string_lossy().to_string(),
        output_dir_name,
        target_lang: t_lang,
        total_images,
        already_translated: already_done,
        remaining_images: total_images.saturating_sub(already_done),
        planned_files,
        batch_pages,
    })
}

pub async fn folder_recovery(State(state): State<Arc<AppState>>) -> Response {
    let Ok(_slot) = state.folder_slot.try_lock() else {
        return Json(Value::Null).into_response();
    };
    match state.db.folder_recovery() {
        Ok(job) => Json(job).into_response(),
        Err(e) => store::failure(e.to_string()),
    }
}

#[derive(Deserialize)]
pub struct DismissRecovery {
    run_id: String,
}

pub async fn dismiss_recovery(
    State(state): State<Arc<AppState>>,
    Json(request): Json<DismissRecovery>,
) -> Response {
    let Ok(_slot) = state.folder_slot.try_lock() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({"detail":"Задание ещё выполняется"})),
        )
            .into_response();
    };
    match state.db.finish_folder(&request.run_id) {
        Ok(()) => Json(json!({"status":"ok"})).into_response(),
        Err(e) => store::failure(e.to_string()),
    }
}

pub async fn translate_folder(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslateFolderPayload>,
) -> Response {
    match start_folder_job(state, payload) {
        Ok(val) => Json(val).into_response(),
        Err((code, body)) => (code, Json(body)).into_response(),
    }
}

pub(crate) fn start_folder_job(
    state: Arc<AppState>,
    payload: TranslateFolderPayload,
) -> Result<Value, (StatusCode, Value)> {
    if let Err(err) = reject_unc_path(Some(&payload.folder_path), "folder_path") {
        return Err((StatusCode::BAD_REQUEST, json!({"detail": err.to_string()})));
    }
    let Ok(slot) = state.folder_slot.clone().try_lock_owned() else {
        return Err((
            StatusCode::CONFLICT,
            json!({"detail": "Перевод папки уже выполняется"}),
        ));
    };

    if let Some(id) = &payload.recovery_id {
        if !matches!(state.db.folder_recovery(),Ok(Some(row)) if row["run_id"]==*id) {
            return Err((
                StatusCode::CONFLICT,
                json!({"detail":"Задание уже изменилось. Обновите страницу."}),
            ));
        }
    }
    let source_dir = unwrap_source_folder(Path::new(payload.folder_path.trim()));
    if !state.allowed_roots.is_within_allowed_roots(&source_dir) {
        return Err((
            StatusCode::FORBIDDEN,
            json!({"detail": "Папка вне разрешённых директорий"}),
        ));
    }
    if !source_dir.is_dir() {
        return Err((
            StatusCode::NOT_FOUND,
            json!({"detail": "Папка главы не найдена"}),
        ));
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
        return Err((
            StatusCode::BAD_REQUEST,
            json!({"detail": "В папке не найдено подходящих изображений"}),
        ));
    }

    let t_lang = payload
        .target_lang
        .clone()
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
            Err(e) => return Err((StatusCode::CONFLICT, json!({"detail": e.to_string()}))),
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

    let mut cfg = state
        .config
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    payload.apply(&mut cfg);
    let cfg = cfg.translation_snapshot();
    let total_images = images.len();
    let req_model = if payload.enforce_local_only {
        payload.pinned_local_model.clone()
    } else {
        payload
            .ollama_model
            .clone()
            .or_else(|| payload.model.clone())
    };
    let init_model = req_model
        .clone()
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());
    reset_flags(&state);
    let init_run_id = next_run_id();
    let init_cloud_only = if payload.enforce_local_only {
        false
    } else {
        cfg.cloud_only_no_local_fallback
    };
    let local_only_locked = payload.enforce_local_only;
    // Persist only typed request fields. Never store AppConfig (it contains credentials).
    let mut recovery = json!(payload);
    recovery["folder_path"] = json!(source_dir);
    recovery["target_lang"] = json!(t_lang);
    recovery["ollama_model"] = json!(init_model);
    recovery["translation_profile"] = json!(cfg.translation_profile);
    recovery["selected_files"] = json!(images
        .iter()
        .filter_map(|p| p.file_name()?.to_str())
        .collect::<Vec<_>>());
    if let Err(e) = state.db.begin_folder(&init_run_id, &recovery, total_images) {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": format!("Не удалось сохранить параметры восстановления: {e}")}),
        ));
    }

    // КРИТИЧНО: выставляем статус `running` СИНХРОННО ДО возврата HTTP 200,
    // чтобы мгновенное подключение браузера к `/folder_stream` и `/folder_status` не увидела старый `idle`/`completed`!
    push_folder_state(&state, |j| {
        j.status = "running".to_string();
        j.total = total_images;
        j.done = 0;
        j.elapsed_sec = 0;
        j.published.clear();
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
        if let Some(obj) = j.live.as_object_mut() {
            obj.insert("local_only_locked".into(), json!(local_only_locked));
            obj.insert("pause_requested".into(), json!(false));
            obj.insert("stop_requested".into(), json!(false));
        }
    });

    let ocr = payload.source.resolve();
    let batch_opts = BatchFolderOptions {
        ocr,
        source_dir: source_dir.clone(),
        output_dir: output_dir.clone(),
        images,
        target_lang: t_lang.clone(),
        model_override: req_model,
        detect_free_text: payload.detect_free_text.unwrap_or(cfg.detect_free_text),
        text_filter_mode: payload
            .text_filter_mode
            .clone()
            .unwrap_or(cfg.text_filter_mode),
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
        if let Err(err) =
            run_chapter(st_bg.clone(), batch_opts, run_id.clone(), Some(payload)).await
        {
            tracing::error!("Ошибка фонового перевода папки: {}", err);
            push_folder_state(&st_bg, |j| {
                j.status = "error".to_string();
                j.phase = "error".to_string();
                j.message = err.clone();
                j.logs.push(format!("[ERR] {err}"));
            });
        }
        if st_bg
            .folder_job
            .read()
            .is_ok_and(|job| job.live["memory_paused"] == true)
        {
            return;
        }
        if let Err(e) = st_bg.db.finish_folder(&run_id) {
            tracing::warn!("Не удалена запись восстановления: {e}");
        }
    });

    Ok(json!({
        "status": "started",
        "run_id":init_run_id,
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "total_images": total_images,
        "already_translated": already_done,
        "remaining_images": total_images.saturating_sub(already_done),
        "batch_pages":cfg.batch_pages,"ocr":ocr,
        "pipeline_mode":cfg.pipeline_mode,
        "target_lang": t_lang,
        "local_only_locked": local_only_locked,
    }))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FolderControlCmd {
    SetPaused(bool),
    SetPauseAfterBatch(bool),
    Stop,
}

/// Serialize lifecycle commands against start/finish using the shared `folder_job`
/// write lock and verify `target_run_id` when supplied so stale actions never alter
/// a newer run. Commands set desired state idempotently instead of toggling.
pub(crate) fn control_folder_run(
    state: &AppState,
    target_run_id: Option<&str>,
    cmd: FolderControlCmd,
) -> Result<Value, (StatusCode, &'static str)> {
    let result = {
        let mut j = state.folder_job.write().unwrap_or_else(|e| e.into_inner());
        let current_run_id = j
            .live
            .get("run_id")
            .and_then(|v| v.as_str())
            .map(str::to_owned);
        if let Some(expected) = target_run_id {
            if current_run_id.as_deref() != Some(expected) {
                return Err((
                    StatusCode::CONFLICT,
                    "Целевой запуск устарел или уже сменился",
                ));
            }
        }
        let active = matches!(j.status.as_str(), "starting" | "running" | "stopping");
        let run_label = current_run_id.clone().unwrap_or_default();
        let value = match cmd {
            FolderControlCmd::SetPaused(true) => {
                if !active || j.status == "stopping" {
                    return Err((
                        StatusCode::CONFLICT,
                        if j.status == "stopped" {
                            "Задание уже остановлено. Для продолжения нужен новый запуск"
                        } else {
                            "Нет активного запуска для паузы"
                        },
                    ));
                }
                let already = state.folder_pause_flag.swap(true, AtomicOrd::SeqCst);
                if j.phase != "paused" {
                    j.phase = "pause_requested".to_string();
                }
                j.message = if j.phase == "paused" {
                    "На паузе у безопасной границы".to_string()
                } else {
                    "Запрошена пауза после текущей страницы".to_string()
                };
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("pause_requested".into(), json!(true));
                }
                json!({
                    "status": "ok",
                    "action": "pause",
                    "run_id": run_label,
                    "paused": true,
                    "phase": j.phase,
                    "already_applied": already,
                    "message": j.message,
                })
            }
            FolderControlCmd::SetPaused(false) => {
                if j.status == "stopped" {
                    return Err((
                        StatusCode::CONFLICT,
                        "Задание остановлено. Для продолжения нужен новый запуск",
                    ));
                }
                if !active || j.status == "stopping" {
                    return Err((
                        StatusCode::CONFLICT,
                        "Нет приостановленного запуска для возобновления",
                    ));
                }
                let was_paused = state.folder_pause_flag.swap(false, AtomicOrd::SeqCst);
                if matches!(j.phase.as_str(), "paused" | "pause_requested") {
                    j.phase = "running".to_string();
                }
                j.message = "Возобновление пакетного перевода".to_string();
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("pause_requested".into(), json!(false));
                }
                json!({
                    "status": "ok",
                    "action": "resume",
                    "run_id": run_label,
                    "paused": false,
                    "phase": j.phase,
                    "already_applied": !was_paused,
                    "message": "Перевод возобновлён",
                })
            }
            FolderControlCmd::SetPauseAfterBatch(desired) => {
                if target_run_id.is_some() && (!active || j.status == "stopping") {
                    return Err((
                        StatusCode::CONFLICT,
                        "Нет активного запуска для паузы после пачки",
                    ));
                }
                let prev = state
                    .folder_pause_after_page
                    .swap(desired, AtomicOrd::SeqCst);
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("pause_after_batch".into(), json!(desired));
                }
                if prev != desired {
                    j.logs.push(format!(
                        "Остановка после текущей пачки -> {}",
                        if desired { "ВКЛ" } else { "ВЫКЛ" }
                    ));
                }
                json!({
                    "status": "ok",
                    "action": "pause_after_batch",
                    "run_id": run_label,
                    "pause_after_batch": desired,
                    "already_applied": prev == desired,
                    "message": if desired {
                        "Остановлю перевод после завершения текущей пачки"
                    } else {
                        "Отложенная пауза отменена"
                    },
                })
            }
            FolderControlCmd::Stop => {
                if j.status == "stopped" {
                    return Ok(json!({
                        "status": "stopped",
                        "action": "stop",
                        "run_id": run_label,
                        "already_stopped": true,
                        "message": "Задание уже остановлено.",
                    }));
                }
                if !active {
                    return Err((StatusCode::CONFLICT, "Активный запуск уже завершён"));
                }
                let already = state.folder_stop_flag.swap(true, AtomicOrd::SeqCst);
                state.folder_pause_flag.store(false, AtomicOrd::SeqCst);
                state.folder_stop_notify.notify_waiters();
                j.status = "stopping".to_string();
                j.phase = "stopping".to_string();
                j.message =
                    "Останавливается: завершение согласованных пачек и сохранение прогресса..."
                        .to_string();
                let model_now = j.active_model.clone();
                let cloud_only_now = j
                    .live
                    .get("cloud_only")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if !already {
                    push_live_event_obj(
                        &mut j.live,
                        &run_label,
                        "stopping",
                        "⏸ Остановка: прерываю текущий запрос и сохраняю готовые пачки...",
                        &model_now,
                        0,
                        0,
                        0,
                        cloud_only_now,
                        Some("⏸ Запрошена остановка: сохраняю переведённые фразы и согласованные пачки"),
                    );
                }
                if let Some(obj) = j.live.as_object_mut() {
                    obj.insert("stop_requested".into(), json!(true));
                    obj.insert("pause_requested".into(), json!(false));
                }
                json!({
                    "status": "stopping",
                    "action": "stop",
                    "run_id": run_label,
                    "already_applied": already,
                    "message": "Запрос на остановку отправлен.",
                })
            }
        };
        j.sequence = j.sequence.wrapping_add(1);
        j.current = j.done;
        Ok(value)
    };
    state
        .folder_tx
        .send_modify(|seq| *seq = seq.wrapping_add(1));
    result
}

pub async fn folder_stop(State(state): State<Arc<AppState>>) -> Json<Value> {
    match control_folder_run(&state, None, FolderControlCmd::Stop) {
        Ok(val) => Json(val),
        Err(_) => Json(json!({
            "status": "idle",
            "message": "Пакетный перевод сейчас не выполняется."
        })),
    }
}

#[derive(Debug, Deserialize)]
pub struct FolderControlPayload {
    pub action: String,
    pub run_id: Option<String>,
    pub enabled: Option<bool>,
    pub model: Option<String>,
    pub cloud_only: Option<bool>,
}

pub async fn folder_control(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<FolderControlPayload>,
) -> Response {
    let act = payload.action.trim().to_ascii_lowercase();
    let target = payload
        .run_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let local_locked = state.folder_job.read().is_ok_and(|j| {
        matches!(j.status.as_str(), "starting" | "running" | "stopping")
            && j.live.get("local_only_locked").and_then(|v| v.as_bool()) == Some(true)
    });
    match act.as_str() {
        "pause" => match control_folder_run(&state, target, FolderControlCmd::SetPaused(true)) {
            Ok(v) => Json(v).into_response(),
            Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
        },
        "resume" => match control_folder_run(&state, target, FolderControlCmd::SetPaused(false)) {
            Ok(v) => Json(v).into_response(),
            Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
        },
        "pause_after_batch" => {
            let desired = payload
                .enabled
                .unwrap_or_else(|| !state.folder_pause_after_page.load(AtomicOrd::SeqCst));
            match control_folder_run(
                &state,
                target,
                FolderControlCmd::SetPauseAfterBatch(desired),
            ) {
                Ok(v) => Json(v).into_response(),
                Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
            }
        }
        "stop" => match control_folder_run(&state, target, FolderControlCmd::Stop) {
            Ok(v) => Json(v).into_response(),
            Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
        },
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
            if local_locked {
                return (
                    StatusCode::CONFLICT,
                    Json(json!({"detail": "Локальная политика запуска зафиксирована и не может быть изменена"})),
                )
                    .into_response();
            }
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
            if local_locked {
                return (
                    StatusCode::CONFLICT,
                    Json(json!({"detail": "Локальная модель запуска зафиксирована и не может быть изменена"})),
                )
                    .into_response();
            }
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
    #[serde(default)]
    pub saved_only: bool,
    #[serde(flatten)]
    pub source: miko_ocr::SourceOptions,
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
                        let orig = b.original_text.trim();
                        b.romaji_text = manifest["phrase_cache"][format!("romaji||{orig}")]
                            .as_str()
                            .map(str::trim)
                            .filter(|v| !v.is_empty())
                            .map(str::to_owned)
                            .unwrap_or_else(|| kana_to_romaji(orig));
                    }
                }
                return Json(json!({
                    "status": "ok",
                    "version":version,
                    "cached": true,
                    "applied":page["applied"],
                    "ocr":page["ocr"],
                    "source_path": src_p.to_string_lossy(),
                    "blocks_count": blocks.len(),
                    "detected_lang": manifest["pages"][&fname]["detected_lang"].as_str().unwrap_or("ja"),
                    "blocks": blocks,
                }))
                .into_response();
            }
        }
    }

    if payload.saved_only {
        return (StatusCode::CONFLICT, Json(json!({"detail":"Блоки недоступны или исходник изменился. Обновите список страниц."}))).into_response();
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

    let ocr = payload.source.resolve();
    let ocr_res = tokio::task::spawn_blocking(
        move || -> Result<(Vec<TextBlock>, Vec<miko_core::RedrawCandidate>), String> {
            let rgb = image::open(&src_clone)
                .map_err(|e| format!("Ошибка чтения изображения: {e}"))?
                .into_rgb8();
            let ocr_opts = OcrOptions {
                rtl: ocr.rtl,
                detect_free_text: det_free,
                text_filter_mode: tf_mode,
                min_text_length: min_tlen,
                skip_sfx,
                skip_sighs,
                ..Default::default()
            };
            st_ocr.with_ocr_engine("Глава · OCR", move |eng| {
                eng.process_rgb_image(&rgb, &ocr_opts)
                    .map(|res| {
                        let cands = miko_ocr::ocr_candidates_to_redraw(
                            &res.candidates,
                            res.width,
                            res.height,
                        );
                        (res.blocks, cands)
                    })
                    .map_err(|e| e.to_string())
            })
        },
    )
    .await;

    match ocr_res {
        Ok(Ok((mut blocks, ocr_candidates))) => {
            for b in &mut blocks {
                normalize_clean_bbox(b);
                if b.romaji_text.trim().is_empty() && !b.original_text.trim().is_empty() {
                    b.romaji_text = kana_to_romaji(b.original_text.trim());
                }
            }
            let sfx_prot = miko_core::suggested_sfx_exclusions(&ocr_candidates, true);
            let mut new_page = json!({
                "source_stamp":stamp,"target_lang":t_lang,
                "blocks_count": blocks.len(),
                "free_text_count": blocks.iter().filter(|b| b.is_free_text).count(),
                "ocr":ocr,
                "detected_lang": "ja",
                "updated_at": unix_ts_now(),
                "blocks": blocks,
            });
            if !ocr_candidates.is_empty() {
                new_page["redraw_candidates"] = json!(ocr_candidates);
            }
            if !sfx_prot.is_empty() {
                new_page["sfx_exclusions"] = json!(sfx_prot);
            }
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
                "ocr":ocr,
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
pub struct TranslateManualRegionPayload {
    #[serde(flatten)]
    pub options: crate::translation::Options,
    pub source_path: String,
    pub expected_revision: Option<u64>,
    pub dest_path: Option<String>,
    pub source_dir: Option<String>,
    pub bbox: [i32; 4],
    #[serde(flatten)]
    pub source: miko_ocr::SourceOptions,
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

fn box_coverage_of_existing(existing: [i32; 4], manual: [i32; 4]) -> f32 {
    let ix1 = existing[0].max(manual[0]);
    let iy1 = existing[1].max(manual[1]);
    let ix2 = existing[2].min(manual[2]);
    let iy2 = existing[3].min(manual[3]);
    let inter = ((ix2 - ix1).max(0) as f32) * ((iy2 - iy1).max(0) as f32);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_e =
        ((existing[2] - existing[0]).max(1) as f32) * ((existing[3] - existing[1]).max(1) as f32);
    inter / area_e
}

/// Применяет обведённую пользователем область (`➕ Обвести`), мягко заменяя перекрытые
/// активные блоки (`coverage >= 70%` или `IoU >= 0.55`), чтобы не оставлять конфликтующие дубликаты.
fn apply_manual_region_block(
    blocks: &mut Vec<TextBlock>,
    clamped_bbox: [i32; 4],
    orig_text: &str,
    romaji_val: String,
    translated_text: &str,
    translation_local: bool,
    is_closed_bubble: bool,
) -> (i64, Vec<i64>) {
    let existing_match_idx = blocks.iter().position(|b| {
        miko_ocr::box_iou(b.bbox, clamped_bbox) >= 0.60
            && (b.is_deleted || b.translated_text.trim().is_empty())
    });

    let mut replaced_ids = Vec::new();
    for (idx, b) in blocks.iter_mut().enumerate() {
        if existing_match_idx == Some(idx) || b.is_deleted {
            continue;
        }
        let cov = box_coverage_of_existing(b.bbox, clamped_bbox);
        let iou = miko_ocr::box_iou(b.bbox, clamped_bbox);
        if cov >= 0.70 || iou >= 0.55 {
            b.is_deleted = true;
            b.skip_reason = Some("replaced_by_manual_region".to_string());
            replaced_ids.push(b.id);
        }
    }

    let target_block_id = if let Some(idx) = existing_match_idx {
        let blk = &mut blocks[idx];
        blk.bbox = clamped_bbox;
        blk.clean_bbox = Some(clamped_bbox);
        blk.text_bbox = None;
        blk.bubble_polygon = None;
        blk.original_text = orig_text.to_string();
        blk.romaji_text = romaji_val;
        blk.translated_text = translated_text.to_string();
        blk.translation_local = translation_local;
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
            original_text: orig_text.to_string(),
            romaji_text: romaji_val,
            translated_text: translated_text.to_string(),
            translation_local,
            is_free_text: !is_closed_bubble,
            confidence: 1.0,
            ..Default::default()
        };
        normalize_clean_bbox(&mut blk);
        blocks.push(blk);
        new_id
    };

    (target_block_id, replaced_ids)
}

pub async fn translate_manual_region(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslateManualRegionPayload>,
) -> Response {
    let ocr = payload.source.resolve();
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

    let cfg = payload.options.effective(&state);
    let model = payload
        .ollama_model
        .or(payload.model)
        .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("auto"))
        .unwrap_or_else(|| cfg.selected_model.clone());
    let use_vlm = payload.use_vlm_ocr.unwrap_or(false);
    let supplied_text = if use_vlm {
        match crate::translation::read_region(&state, &cfg, &model, &src_p, payload.bbox).await {
            Ok(text) => text,
            Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"detail":e}))).into_response(),
        }
    } else {
        payload.text.as_deref().unwrap_or("").trim().to_owned()
    };

    let st_ocr = state.clone();
    let src_c = src_p.clone();
    let bb = payload.bbox;
    let supplied_clone = supplied_text.clone();
    let ocr_out =
        tokio::task::spawn_blocking(move || -> Result<(String, [i32; 4], bool), String> {
            let rgb = image::open(&src_c).map_err(|e| e.to_string())?.into_rgb8();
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
            let txt = st_ocr.with_ocr_engine("Глава · OCR", move |eng| {
                eng.recognize_manual_region(&rgb, clamped, ocr.rtl)
                    .map_err(|e| e.to_string())
            })?;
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

    let t_lang = payload
        .target_lang
        .unwrap_or_else(|| "ru".into())
        .trim()
        .to_ascii_lowercase();
    let req = crate::translation::for_page(
        &state,
        &cfg,
        Some(&src_p),
        None,
        &t_lang,
        model.clone(),
        true,
    );
    let (translated_text, active_model, translation_local) = if orig_text.trim().is_empty() {
        (String::new(), model.clone(), false)
    } else {
        match crate::translation::manual(&state, req.clone(), &orig_text).await {
            Ok((tr, res)) => (tr, res.active_model, res.blocks[0].translation_local),
            Err(err) => {
                tracing::warn!("translate_manual_region fallback to editable empty block: {err}");
                (String::new(), model.clone(), false)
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
            let base_dir = payload
                .source_dir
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
    let (target_block_id, replaced_block_ids) = apply_manual_region_block(
        &mut blocks,
        clamped_bbox,
        &orig_text,
        romaji_val,
        &translated_text,
        translation_local,
        is_closed_bubble,
    );

    let st_clone = state.clone();
    let applied = crate::translation::details(&req, &cfg, &active_model, use_vlm);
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
            .into_rgb8();
        let page_meta = dest_p
            .parent()
            .and_then(|dir| store::read(dir).ok())
            .and_then(|m| store::key(&src_p).ok().map(|k| m["pages"][k].clone()))
            .filter(Value::is_object);
        let mut clean_opts = crate::translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        let prepared = crate::redraw_store::prepare_page_canvas(
            &st_clone,
            "Глава · очистка",
            Some(&src_p),
            dest_p.parent(),
            page_meta.as_ref(),
            &rgb,
            &blocks,
            clean_opts,
        )?;
        let default_font_path = cfg.resolve_default_font_path(&st_clone.base_dir);
        let typo_sig = json!({
            "font": cfg.default_font,
            "min": min_fs,
            "max": max_fs,
            "scale": cfg.font_scale_pct,
            "upper": uppercase,
            "ovf": overflow_mode,
        });
        let page_sfx_layers = page_meta
            .as_ref()
            .map(crate::redraw_store::parse_page_sfx_layers)
            .unwrap_or_default();
        let page_sfx_excl: Vec<miko_core::SfxExclusionRect> = page_meta
            .as_ref()
            .and_then(|pm| serde_json::from_value(pm["sfx_exclusions"].clone()).ok())
            .unwrap_or_default();
        let (render_res, _) = st_clone
            .renderer
            .render_page_with_sfx(
                &prepared.canvas,
                &mut blocks,
                &page_sfx_layers,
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
        page["source_sha256"] = json!(prepared.source_sha256);
        page["composite_hash"] = json!(prepared.composite_hash);
        page["final_render_key"] = json!(crate::redraw_store::compute_final_render_key_with_sfx(
            &prepared.composite_hash,
            &blocks,
            &typo_sig,
            &page_sfx_excl,
            &page_sfx_layers,
        ));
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
                "replaced_block_ids": replaced_block_ids,
                "blocks": blocks_done,
                "saved_output_path": dp.to_string_lossy(),
                "translated_image": b64_opt,
                "original_text": orig_text,
                "applied":applied,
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
pub struct FolderQuery {
    pub folder_path: String,
    pub target_lang: Option<String>,
}

pub(crate) fn folder_report_summary(
    state: &AppState,
    folder_path: &str,
    target_lang: &str,
) -> Result<Value, (StatusCode, Value)> {
    let (source_dir, output_dir) = crate::chapter_book::paths(state, folder_path, target_lang)
        .map_err(|(code, Json(v))| (code, v))?;
    let report = output_dir.join("TRANSLATION_REPORT.txt");
    let report_text = if report.is_file() && state.allowed_roots.is_within_allowed_roots(&report) {
        match std::fs::read_to_string(&report) {
            Ok(text) => Some(text).filter(|s| !s.trim().is_empty()),
            Err(e) => {
                return Err((
                    StatusCode::INTERNAL_SERVER_ERROR,
                    json!({"detail": e.to_string()}),
                ))
            }
        }
    } else {
        None
    };
    let manifest = store::read(&output_dir).map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({"detail": e.to_string()}),
        )
    })?;
    let mut ready = 0;

    let mut total_blocks = 0usize;
    let mut free_blocks = 0usize;
    let mut pages_summary = Vec::new();
    for src in collect_folder_images(&source_dir) {
        let Ok(k) = store::key(&src) else { continue };
        let p = &manifest["pages"][k];
        let done = store::current(p, &src)
            && is_page_fully_translated_in_manifest(&manifest, k, &output_dir.join(k), target_lang);
        if done {
            ready += 1;
        }
        let bc = p["blocks_count"].as_u64().unwrap_or(0) as usize;
        let fc = p["free_text_count"].as_u64().unwrap_or(0) as usize;
        total_blocks += bc;
        free_blocks += fc;
        pages_summary.push(json!({
            "page": k,
            "is_translated": done,
            "missing_blocks": store::info(&manifest, k)["missing_blocks"],
            "blocks_count": bc,
            "free_text_count": fc,
            "model": p["model"],
        }));
    }

    Ok(json!({
        "status": "ok",
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "report_path": report_text.as_ref().map(|_| &report),
        "report_text": report_text,
        "translated_pages": ready,
        "total_pages": pages_summary.len(),
        "total_blocks": total_blocks,
        "free_text_blocks": free_blocks,
        "quality_run": manifest["quality_run"],
        "pages": pages_summary,
    }))
}

pub async fn folder_report(
    State(state): State<Arc<AppState>>,
    Query(q): Query<FolderQuery>,
) -> Response {
    let t_lang = q.target_lang.unwrap_or_else(|| "ru".to_owned());
    match folder_report_summary(&state, &q.folder_path, &t_lang) {
        Ok(val) => Json(val).into_response(),
        Err((code, body)) => (code, Json(body)).into_response(),
    }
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
    #[serde(default)]
    pub summary_only: bool,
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
    Json(inspect_folder(
        &state,
        &raw_dir,
        &t_lang,
        payload.summary_only,
    ))
    .into_response()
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
    Json(inspect_folder(
        &state,
        &raw_dir,
        &t_lang,
        payload.summary_only,
    ))
    .into_response()
}

#[derive(Debug, Deserialize, Default)]
pub struct PickFolderQuery {
    #[serde(default)]
    pub summary_only: bool,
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
            Json(inspect_folder(&state, &dir_p, &t_lang, q.summary_only)).into_response()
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
    fn memory_retry_preserves_alignment_and_never_routes_back_to_cloud() {
        let block = |id, src: &str, dst: &str| TextBlock {
            id,
            original_text: src.into(),
            translated_text: dst.into(),
            ..Default::default()
        };
        let blocks = [
            block(1, "前", "Manual"),
            block(2, "駅はどこですか", "Station?"),
            block(1, "駅はどこですか", ""),
            block(2, "待って", "Prefetched"),
            block(3, "切符", ""),
        ];
        let req = TranslateBatchRequest {
            target_lang: "en".into(),
            model: "cloud::example".into(),
            cloud_url: "https://example.invalid".into(),
            cloud_api_key: "fake".into(),
            ..Default::default()
        };
        let (indices, retry) = local_retry_request(
            &req,
            "llamacpp::dummy.gguf",
            &blocks,
            &[1, 2, 4],
            &["a2".into(), "b1".into(), "b3".into()],
        );
        assert_eq!(indices, [2, 4]);
        assert_eq!(retry.turn_scopes, ["b1", "b3"]);
        assert_eq!(retry.blocks.len(), 2);
        assert_eq!(retry.model, "llamacpp::dummy.gguf");
        assert!(retry.cloud_url.is_empty() && retry.cloud_api_key.is_empty());
        assert_eq!(blocks[1].translated_text, "Station?");
    }

    #[tokio::test]
    async fn memory_countdown_reports_reason_and_is_interruptible() {
        let state = AppState::init_in_memory(std::env::temp_dir()).unwrap();
        {
            let mut j = state.folder_job.write().unwrap();
            j.status = "running".into();
            j.live = json!({"batch_index":2,"batches_total":4});
        }
        let ctrl = TranslateRunControl::new(
            state.folder_stop_flag.clone(),
            state.folder_stop_notify.clone(),
        );
        let wait = wait_for_memory(
            &state,
            miko_translator::llamacpp::MemoryLimit::Vram {
                free_mib: 726,
                wait_secs: 60,
            },
            1,
            18,
            "26–50",
            &ctrl,
        );
        tokio::pin!(wait);
        tokio::select! {
            _=&mut wait=>panic!("unexpected early retry"),
            _=tokio::time::sleep(std::time::Duration::from_millis(20))=>{}
        }
        {
            let j = state.folder_job.read().unwrap();
            assert_eq!(j.phase, "memory_wait");
            assert_eq!(j.live["batch_index"], 2);
            assert!(j.live["memory_wait_secs"]
                .as_u64()
                .is_some_and(|s| s > 0 && s <= 60));
            assert!(j.message.contains("726"));
            assert!(j.failed_files.is_empty());
        }
        assert!(state.translator.llamacpp().device_status().owner.is_none());
        state.folder_stop_flag.store(true, AtomicOrd::SeqCst);
        state.folder_stop_notify.notify_waiters();
        assert!(
            !tokio::time::timeout(std::time::Duration::from_secs(1), wait)
                .await
                .unwrap()
        );
    }

    #[test]
    fn intermediate_save_keeps_cloud_turns_and_respects_editor_revisions() {
        let root = std::env::temp_dir().join(format!(
            "miko-retry-{}-{}",
            std::process::id(),
            unix_ts_now()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let state = AppState::init_in_memory(root.clone()).unwrap();
        let opts = BatchFolderOptions {
            ocr: Default::default(),
            source_dir: root.clone(),
            output_dir: root.clone(),
            images: vec![],
            target_lang: "en".into(),
            model_override: None,
            detect_free_text: false,
            text_filter_mode: "dialogue_only".into(),
            skip_existing: true,
            force_retranslate: false,
            uppercase: false,
            min_font_size: 12,
            max_font_size: 28,
            mock_text: None,
        };
        let name = "26.png";
        let block = |id| TextBlock {
            id,
            original_text: "次の列車".into(),
            ..Default::default()
        };
        let mut blocks = vec![block(1), block(2)];
        let mut pages = vec![PrePage {
            revision: 0,
            source_stamp: Value::Null,
            global_idx: 25,
            fname: name.into(),
            img_path: root.join(name),
            dest_path: root.join(name),
            blocks: blocks.clone(),
            t_page: Instant::now(),
            from_saved_manifest: false,
        }];
        let mut progress = ReviewState::default();
        progress.pending.insert(0);
        let save = |pages: &mut [PrePage], blocks: &[TextBlock], progress: &mut ReviewState| {
            checkpoint_drafts(
                &state,
                &opts,
                &json!({}),
                &miko_core::AppConfig::default_with_base(&root),
                &Default::default(),
                "demo",
                "ja",
                pages,
                &[(0, 2)],
                blocks,
                progress,
                &mut BatchTimings::default(),
                true,
            )
            .unwrap()
        };
        blocks[0].translated_text = "Next train".into();
        assert!(save(&mut pages, &blocks, &mut progress).is_empty());
        let m = load_manifest(&root);
        let draft = &m["pages"][name];
        assert_eq!(draft["needs_render"], true);
        assert_eq!(draft["blocks"][0]["translated_text"], "Next train");
        assert_eq!(draft["blocks"][1]["translated_text"], "");
        assert_eq!(draft["pending_review_ids"], json!([1]));
        assert_eq!(pages[0].revision, 1);
        assert!(save(&mut pages, &blocks, &mut progress).is_empty());
        assert_eq!(pages[0].revision, 1);
        let mut manual = draft.clone();
        manual["blocks"][0]["translated_text"] = json!("User edit");
        assert!(
            store::checkpoint(&root, vec![(name.to_string(), 1, manual)])
                .unwrap()
                .is_empty()
        );
        blocks[1].translated_text = "Recovered".into();
        assert_eq!(save(&mut pages, &blocks, &mut progress), [name]);
        assert_eq!(
            load_manifest(&root)["pages"][name]["blocks"][0]["translated_text"],
            "User edit"
        );
        drop(state);
        let _ = std::fs::remove_dir_all(root);
    }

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
    fn plan_review_chunk_groups_adjacent_pages_within_visual_and_text_budgets() {
        let mk = |src: &str, dst: &str| TextBlock {
            original_text: src.into(),
            translated_text: dst.into(),
            ..Default::default()
        };
        // Pages: 5 + 5 + 6 + 4 blocks (total 20 contiguous blocks across 4 pages)
        let mut blocks = Vec::new();
        for _ in 0..5 {
            blocks.push(mk("待って", "Wait"));
        }
        for _ in 0..5 {
            blocks.push(mk("本当に？", "Really?"));
        }
        for _ in 0..6 {
            blocks.push(mk("大丈夫？", "Are you okay?"));
        }
        for _ in 0..4 {
            blocks.push(mk("うん", "Yeah"));
        }
        let slices = vec![(0, 5), (5, 5), (10, 6), (16, 4)];
        let pending: std::collections::BTreeSet<usize> = (0..20).collect();

        // Visual with ctx=8192 groups pages 0+1 (5+5=10 <= 12 active, max 2 images)
        let vis_chunk = plan_review_chunk(&slices, &blocks, &pending, (0, 0), 8192, true, true);
        assert_eq!(vis_chunk.start, 0);
        assert_eq!(vis_chunk.end, 10);
        assert_eq!(vis_chunk.page_indices, vec![0, 1]);
        assert_eq!(vis_chunk.block_pages, vec![1, 1, 1, 1, 1, 2, 2, 2, 2, 2]);
        assert_eq!(vis_chunk.next_page, 2);
        assert_eq!(vis_chunk.next_offset, 0);

        // Next visual group at page 2 (6+4=10 <= 12) groups pages 2+3
        let vis_chunk_2 = plan_review_chunk(
            &slices,
            &blocks,
            &pending,
            (vis_chunk.next_page, vis_chunk.next_offset),
            8192,
            true,
            true,
        );
        assert_eq!(vis_chunk_2.page_indices, vec![2, 3]);
        assert_eq!(vis_chunk_2.start, 10);
        assert_eq!(vis_chunk_2.end, 20);

        // Low ctx=4096 never groups >1 visual page
        let low_ctx_vis = plan_review_chunk(&slices, &blocks, &pending, (0, 0), 4096, true, true);
        assert_eq!(low_ctx_vis.page_indices, vec![0]);

        // Text-only groups pages 0+1+2 (5+5+6=16 <= 18 active), leaving page 3 (would be 20 > 18)
        let txt_chunk = plan_review_chunk(&slices, &blocks, &pending, (0, 0), 8192, false, true);
        assert_eq!(txt_chunk.page_indices, vec![0, 1, 2]);
        assert_eq!(txt_chunk.start, 0);
        assert_eq!(txt_chunk.end, 16);
        assert_eq!(txt_chunk.next_page, 3);

        // Stops before a page without editable blocks so empty-edit pages aren't bundled with images
        let partial_pending: std::collections::BTreeSet<usize> = (0..5).chain(10..16).collect();
        let skip_chunk =
            plan_review_chunk(&slices, &blocks, &partial_pending, (0, 0), 8192, true, true);
        assert_eq!(skip_chunk.page_indices, vec![0]);
        assert_eq!(skip_chunk.next_page, 1);

        // Non-contiguous slices are never grouped into a single block span
        let gapped_slices = vec![(0, 4), (6, 4)];
        let gapped_chunk =
            plan_review_chunk(&gapped_slices, &blocks, &pending, (0, 0), 8192, true, true);
        assert_eq!(gapped_chunk.page_indices, vec![0]);
        assert_eq!(gapped_chunk.end, 4);

        // Visual budget at ctx=6144 stays at 16 active turns: 8+7=15 groups, 10+8=18 stops
        let mut dense_blocks = Vec::new();
        for _ in 0..33 {
            dense_blocks.push(mk("待って", "Wait"));
        }
        let dense_slices = vec![(0, 8), (8, 7), (15, 10), (25, 8)];
        let dense_pending: std::collections::BTreeSet<usize> = (0..33).collect();
        let spread = plan_review_chunk(
            &dense_slices,
            &dense_blocks,
            &dense_pending,
            (0, 0),
            6144,
            true,
            true,
        );
        assert_eq!(spread.page_indices, vec![0, 1]);
        assert_eq!(spread.end, 15);
        let heavy_single = plan_review_chunk(
            &dense_slices,
            &dense_blocks,
            &dense_pending,
            (2, 0),
            6144,
            true,
            true,
        );
        assert_eq!(heavy_single.page_indices, vec![2]);
        assert_eq!(heavy_single.end, 25);

        // Visual budget at ctx=8192 allows up to 28 active / 32 raw across 2 images:
        // 14+14=28 groups, 15+14=29 stops, and 28 active + 5 deleted (33 raw) stops.
        let spread_8k_blocks: Vec<TextBlock> = (0..29).map(|_| mk("待って", "Wait")).collect();
        let spread_8k_pending: std::collections::BTreeSet<usize> = (0..29).collect();
        let ok_28 = plan_review_chunk(
            &[(0, 14), (14, 14)],
            &spread_8k_blocks,
            &spread_8k_pending,
            (0, 0),
            8192,
            true,
            true,
        );
        assert_eq!(ok_28.page_indices, vec![0, 1]);
        assert_eq!(ok_28.end, 28);
        assert_eq!(ok_28.block_pages.len(), 28);
        let stop_29 = plan_review_chunk(
            &[(0, 15), (15, 14)],
            &spread_8k_blocks,
            &spread_8k_pending,
            (0, 0),
            8192,
            true,
            true,
        );
        assert_eq!(stop_29.page_indices, vec![0]);
        assert_eq!(stop_29.end, 15);

        let mut raw_cap_blocks: Vec<TextBlock> = (0..33).map(|_| mk("待って", "Wait")).collect();
        for idx in [14usize, 15, 16, 31, 32] {
            raw_cap_blocks[idx].is_deleted = true;
        }
        let raw_cap_pending: std::collections::BTreeSet<usize> = (0..33).collect();
        let stop_raw_33 = plan_review_chunk(
            &[(0, 17), (17, 16)],
            &raw_cap_blocks,
            &raw_cap_pending,
            (0, 0),
            8192,
            true,
            true,
        );
        assert_eq!(stop_raw_33.page_indices, vec![0]);
        assert_eq!(stop_raw_33.end, 17);
    }

    #[test]
    fn target_lang_skip_sync_tags_and_counts_without_marking_missing() {
        let mut blocks = vec![
            TextBlock {
                id: 9,
                original_text: "Before".into(),
                translated_text: String::new(),
                ..Default::default()
            },
            TextBlock {
                id: 10,
                original_text: "待って".into(),
                translated_text: "[Translation unavailable]".into(),
                ..Default::default()
            },
            TextBlock {
                id: 11,
                original_text: "待って".into(),
                translated_text: "Wait".into(),
                ..Default::default()
            },
            TextBlock {
                id: 12,
                original_text: "After".into(),
                translated_text: String::new(),
                is_deleted: true,
                skip_reason: Some("replaced_by_manual_region".into()),
                ..Default::default()
            },
        ];

        assert!(!needs_translation(&blocks[0], "en"));
        assert!(is_skipped_target_lang(&blocks[0], "en"));
        sync_target_lang_skip_reason(&mut blocks, "en");
        assert!(!blocks[0].is_deleted);
        assert_eq!(
            blocks[0].skip_reason.as_deref(),
            Some("already_target_lang")
        );
        assert_eq!(blocks[1].translated_text, "");
        assert_eq!(blocks[1].skip_reason, None);
        assert_eq!(blocks[2].translated_text, "Wait");
        assert_eq!(
            blocks[3].skip_reason.as_deref(),
            Some("replaced_by_manual_region")
        );

        // Switching target language back to "ru" clears already_target_lang so the block translates.
        sync_target_lang_skip_reason(&mut blocks, "ru");
        assert_eq!(blocks[0].skip_reason, None);
        assert!(needs_translation(&blocks[0], "ru"));

        let page_json = json!({
            "blocks": [
                {"original_text": "Before", "translated_text": "", "is_deleted": false},
                {"original_text": "待って", "translated_text": "Wait", "is_deleted": false},
                {"original_text": "After", "translated_text": "", "is_deleted": true}
            ]
        });
        assert_eq!(count_manifest_skipped_target_lang(&page_json, "en"), 1);
        assert_eq!(count_manifest_skipped_target_lang(&page_json, "ru"), 0);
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

        let refusal_placeholder = json!({
            "pages": {
                "001.webp": {
                    "blocks": [
                        {"id": 1, "original_text": "え?", "translated_text": "Huh?", "is_deleted": false},
                        {"id": 2, "original_text": "でるっ", "translated_text": "[Translation unavailable]", "is_deleted": false}
                    ]
                }
            }
        });
        assert!(
            !is_page_fully_translated_in_manifest(&refusal_placeholder, "001.webp", &dest, "en"),
            "page with [Translation unavailable] must not be treated as fully translated"
        );
        let refused_blk = TextBlock {
            id: 2,
            original_text: "でるっ".into(),
            translated_text: "[Translation unavailable]".into(),
            ..Default::default()
        };
        assert!(needs_translation(&refused_blk, "en"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_build_page_batch_ranges_merges_and_balances_tails() {
        // 136 стр. по 15 → 8×15 + 16 = 9 пачек (без хвоста из 1 стр.)
        assert!(build_page_batch_ranges(101, 100)
            .iter()
            .all(|(start, end)| end - start <= 100));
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

    #[test]
    fn test_apply_manual_region_block_replaces_enclosed_active_blocks_and_preserves_neighbors() {
        let mut blocks = vec![
            TextBlock {
                id: 3,
                bbox: [398, 151, 468, 275],
                original_text: "なほっ…".into(),
                translated_text: "Naho…".into(),
                ..Default::default()
            },
            TextBlock {
                id: 4,
                bbox: [200, 56, 361, 356],
                original_text: "俺はまだ正常だ大丈夫大丈夫王常王常".into(),
                translated_text: "I'm still normal.".into(),
                ..Default::default()
            },
            TextBlock {
                id: 5,
                bbox: [103, 161, 290, 509],
                original_text: "(夫大丈夫正常正常正常…".into(),
                translated_text: "(Husband… normal…".into(),
                ..Default::default()
            },
        ];

        // Обводим большой прямоугольник поверх сдвоенного баббла #4 + #5
        let (new_id, replaced) = apply_manual_region_block(
            &mut blocks,
            [93, 55, 380, 546],
            "俺はまだ正常だ大丈夫大丈夫正常正常正常…",
            "orehamadaseijoudadaijoubudaijoubuseijouseijouseijou…".into(),
            "I'm still normal. It's okay, okay. Normal, normal, normal…",
            false,
            true,
        );
        assert_eq!(new_id, 6);
        assert_eq!(replaced, vec![4, 5]);
        assert!(
            !blocks[0].is_deleted,
            "non-overlapping neighbor #3 must stay active"
        );
        assert!(blocks[1].is_deleted, "enclosed #4 must be soft-deleted");
        assert!(blocks[2].is_deleted, "enclosed #5 must be soft-deleted");
        assert_eq!(
            blocks[1].skip_reason.as_deref(),
            Some("replaced_by_manual_region")
        );
        assert_eq!(blocks.len(), 4);
        assert!(!blocks[3].is_deleted);

        // Маленькая ручная область внутри крупного блока #6 НЕ должна удалять крупный блок
        let (nested_id, nested_replaced) = apply_manual_region_block(
            &mut blocks,
            [110, 80, 170, 140],
            "あっ",
            "a".into(),
            "Ah",
            false,
            false,
        );
        assert_eq!(nested_id, 7);
        assert!(nested_replaced.is_empty());
        assert!(
            !blocks[3].is_deleted,
            "large block must not be deleted by tiny nested box"
        );
    }

    #[test]
    fn phased_batch_render_defers_only_when_more_local_llm_batches_remain() {
        // 3 пачки локальной LLM: пачки 1 и 2 откладывают рендер, последняя пачка запускает Фазу 3
        assert!(should_defer_batch_render(
            true, true, true, true, false, false
        ));
        assert!(!should_defer_batch_render(
            true, false, true, true, false, false
        ));
        // Чисто облачная глава без локальной модели рендерится сразу по пачкам
        assert!(!should_defer_batch_render(
            true, true, true, false, false, false
        ));
        // Быстрая перерисовка готовой главы (дальше LLM не нужна) рендерится сразу
        assert!(!should_defer_batch_render(
            true, true, false, true, false, false
        ));
        // Пауза «После пачки» или стоп сразу рендерят завершённую пачку
        assert!(!should_defer_batch_render(
            true, true, true, true, false, true
        ));
        // Legacy без prepass и мок-тесты не откладывают
        assert!(!should_defer_batch_render(
            false, true, true, true, false, false
        ));
        assert!(!should_defer_batch_render(
            true, true, true, true, true, false
        ));
    }

    #[test]
    fn deferred_batch_manifest_sync_feeds_rolling_context_to_next_batch() {
        let tmp = std::env::temp_dir().join(format!("miko_deferred_ctx_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let p1_path = tmp.join("001.png");
        std::fs::write(&p1_path, b"img1").unwrap();
        let stamp1 = store::stamp(&p1_path);
        let p1 = PrePage {
            revision: 1,
            source_stamp: stamp1,
            global_idx: 0,
            fname: "001.png".into(),
            img_path: p1_path.clone(),
            dest_path: tmp.join("out_001.png"),
            blocks: vec![TextBlock {
                id: 0,
                original_text: "ミク、行こう！".into(),
                translated_text: "Let's go, Miku!".into(),
                translation_local: true,
                ..Default::default()
            }],
            t_page: Instant::now(),
            from_saved_manifest: false,
        };
        let mut manifest = json!({"pages": {}});
        sync_deferred_manifest_context(&mut manifest, &[p1]);
        let prev = crate::translation::previous(&manifest, &tmp, "002.png");
        assert_eq!(
            prev,
            vec![("ミク、行こう！ => Let's go, Miku!".to_string(), true)]
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
