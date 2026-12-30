//! MA-11.3 & MA-11.4: Server-side manual mask AI Redraw jobs (Fast: Anime-LaMa / CV),
//! lazy on-demand comparison previews, strict stale/cancel guards, and MA-10 layer publication.
use super::actions::{
    own_tab_session, parse_strict_body, resolve_authorized_chapter, ActionError, ActionResult,
};
use super::{one, TAB};
use crate::{
    chapter_book,
    folder_job::file_stamp_ns,
    page_store as store,
    redraw_store::{
        check_storage_quotas, file_sha256, inspect_page_layers, load_verified_clean_base,
        parse_page_layer_meta, pin_clean_base, predict_clean_base_filename,
        predict_layer_artifact_names, prepare_page_canvas, stage_and_commit_layer, NewLayerInput,
    },
    studio::encode_rgb_to_data_url,
    translation, AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{imageops::FilterType, GrayImage, ImageFormat, Rgb, RgbImage};
use miko_cleaner::{
    preview_redraw_mask_a, ArtRingAnalysis, CleanerError, R035Metrics, RedrawCandidateRequest,
    RedrawExecutor, RedrawMaskInput, RedrawMethod, RedrawStrokeInput, RedrawTransform,
    RustCleanerEngine, SmartAutoDecision, CLEAN_ALGO_VERSION,
};
use miko_core::{
    compute_l8_pixels_sha256, compute_predecessor_chain_sha256, compute_rgb_pixels_sha256,
    compute_sfx_exclusion_hash, CleanBaseRef, RedrawCandidateKind, RedrawLayerRef, SfxExclusionRect,
    TextBlock,
};
use miko_renderer::RenderOptions;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    io::Cursor,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

const MAX_JOBS_PER_TAB: usize = 4;
const JOB_TTL: Duration = Duration::from_secs(600);
const MAX_VARIANTS: u8 = 4;
const MAX_STROKES: usize = 512;
const MAX_TOTAL_POINTS: usize = 65_536;
const MAX_MASK_AREA_PIXELS: usize = 4_194_304; // 2048×2048
const MAX_MASK_RUNS: usize = 20_000;
const MAX_IMAGE_PIXELS: u64 = 67_108_864; // 64 MP
const MAX_IMAGE_DIM: u32 = 16_384;
const MAX_PROMPT_CHARS: usize = 500;
const COMPARE_PAD_PX: i32 = 32;
const DEFAULT_THUMB_DIM: u32 = 240;
const MAX_PREVIEW_DIM: u32 = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum RedrawJobPhase {
    Queued,
    Running,
    Done,
    Cancelled,
    Stale,
    Failed,
}

#[derive(Clone)]
pub(crate) struct RedrawVariantRecord {
    pub variant_id: String,
    pub index: u8,
    pub rect: [i32; 4],
    pub patch_rgb: Vec<u8>,
    pub mask_a: Vec<u8>,
    pub mask_a_nonzero: usize,
    pub mask_g_nonzero: usize,
    pub executor: RedrawExecutor,
    pub executor_ep: String,
    pub resolved_method: String,
    pub fallback_reason: Option<String>,
    pub transform: RedrawTransform,
    pub effective_context_pad_px: u16,
    pub effective_generator_dilate_px: u8,
    pub effective_feather_px: u8,
    pub changed_outside_a: usize,
    pub art_analysis: ArtRingAnalysis,
    pub auto_decision: Option<SmartAutoDecision>,
    pub metrics: R035Metrics,
    pub speculative_reconstruction: bool,
    pub speculative_label: Option<String>,
    pub elapsed_ms: u128,
}

pub(crate) struct RedrawJobInner {
    pub phase: RedrawJobPhase,
    pub stale_reason: Option<String>,
    pub error: Option<String>,
    pub variants: Vec<RedrawVariantRecord>,
    /// Cached full-page RGB buffers for same-scale comparison and clean base pinning on confirm.
    /// Dropped automatically when evicted from tab or cancelled (never written to disk before confirm).
    pub original_rgb: Option<Arc<RgbImage>>,
    pub clean_base_rgb: Option<Arc<RgbImage>>,
    pub work_canvas_rgb: Option<Arc<RgbImage>>,
    pub clean_base_pixels_sha256: String,
    pub work_canvas_pixels_sha256: String,
    pub existing_clean_base: Option<CleanBaseRef>,
    pub existing_layers: Vec<RedrawLayerRef>,
    pub sfx_exclusions: Vec<SfxExclusionRect>,
    pub algo_version: String,
    pub clean_state_hash: String,
    pub visible_rect: [i32; 4],
    pub mask_a_preview: Vec<u8>,
    pub has_holes: bool,
    pub page_width: u32,
    pub page_height: u32,
    pub auto_prompt_used: Option<String>,
    pub fooocus_inpaint_used: bool,
    pub effective_denoise: Option<f32>,
    pub prep_mode: Option<String>,
    pub context_crop_rect: Option<[u32; 4]>,
    pub vpred_used: bool,
    pub lanpaint_used: bool,
    pub controlnet_used: Option<String>,
    pub loras_used: Vec<String>,
}

pub(crate) struct RedrawJob {
    pub id: String,
    pub conversation_id: String,
    pub folder: String,
    pub lang: String,
    pub page: String,
    pub page_revision: u64,
    pub mask_version: u64,
    pub expand_px: u8,
    pub feather_px: u8,
    pub method: RedrawMethod,
    pub variants_requested: u8,
    pub source_sha256: String,
    pub speculative_confirmed: bool,
    pub candidate_id: Option<String>,
    pub created_at: Instant,
    pub cancel_flag: Arc<AtomicBool>,
    pub inner: Mutex<RedrawJobInner>,
}

impl RedrawJob {
    pub(crate) fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Ok(mut g) = self.inner.lock() {
            if matches!(g.phase, RedrawJobPhase::Queued | RedrawJobPhase::Running) {
                g.phase = RedrawJobPhase::Cancelled;
            }
            g.original_rgb = None;
            g.clean_base_rgb = None;
            g.work_canvas_rgb = None;
            g.variants.clear();
        }
    }

    pub(crate) fn mark_stale(&self, reason: impl Into<String>) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Ok(mut g) = self.inner.lock() {
            if g.phase != RedrawJobPhase::Cancelled {
                g.phase = RedrawJobPhase::Stale;
                g.stale_reason = Some(reason.into());
            }
            g.variants.clear();
        }
    }

    fn strip_heavy_buffers(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.original_rgb = None;
            g.clean_base_rgb = None;
            g.work_canvas_rgb = None;
        }
    }
}

#[derive(Default)]
pub(super) struct RedrawSession {
    jobs: HashMap<String, Arc<RedrawJob>>,
    order: VecDeque<String>,
}

impl RedrawSession {
    pub(super) fn clear(&mut self) {
        for job in self.jobs.values() {
            job.cancel();
        }
        self.jobs.clear();
        self.order.clear();
    }

    fn prune_expired(&mut self) {
        let now = Instant::now();
        let expired: Vec<String> = self
            .jobs
            .iter()
            .filter(|(_, j)| now.saturating_duration_since(j.created_at) > JOB_TTL)
            .map(|(k, _)| k.clone())
            .collect();
        for id in expired {
            if let Some(job) = self.jobs.remove(&id) {
                job.cancel();
            }
            self.order.retain(|x| x != &id);
        }
    }

    fn insert_job(&mut self, job: Arc<RedrawJob>) {
        self.prune_expired();
        // Cancel any still-running older jobs on this tab and strip heavy full-page buffers
        // from older finished jobs to keep per-tab memory strictly bounded (X15/X16).
        for old in self.jobs.values() {
            let running = old
                .inner
                .lock()
                .map(|g| matches!(g.phase, RedrawJobPhase::Queued | RedrawJobPhase::Running))
                .unwrap_or(false);
            if running {
                old.cancel();
            } else {
                old.strip_heavy_buffers();
            }
        }
        while self.order.len() >= MAX_JOBS_PER_TAB {
            if let Some(evict_id) = self.order.pop_front() {
                if let Some(ev) = self.jobs.remove(&evict_id) {
                    ev.cancel();
                }
            }
        }
        let id = job.id.clone();
        self.jobs.insert(id.clone(), job);
        self.order.push_back(id);
    }

    pub(super) fn get_job(&mut self, job_id: &str) -> Option<Arc<RedrawJob>> {
        self.prune_expired();
        self.jobs.get(job_id).cloned()
    }

    fn remove_job(&mut self, job_id: &str) -> Option<Arc<RedrawJob>> {
        self.order.retain(|x| x != job_id);
        self.jobs.remove(job_id)
    }
}

impl Drop for RedrawSession {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Snapshot captured at MA-05 `propose(apply_redraw_layer)` and re-verified at `confirm`.
#[derive(Clone)]
pub(crate) struct RedrawCommitPayload {
    pub folder: String,
    pub lang: String,
    pub page: String,
    pub expected_revision: u64,
    pub mask_version: u64,
    pub source_sha256: String,
    pub clean_base_pixels_sha256: String,
    pub existing_layers: Vec<RedrawLayerRef>,
    pub clean_base_rgb: Arc<RgbImage>,
    pub sfx_exclusions: Vec<SfxExclusionRect>,
    pub algo_version: String,
    pub clean_state_hash: String,
    pub variant: RedrawVariantRecord,
    pub expand_px: u8,
}

/// RAII guard that pins `.miko/redraw/` filenames in `AppState::pending_redraw_artifacts`
/// before staging to disk and automatically unpins them on drop.
pub(super) struct PendingArtifactsGuard<'a> {
    state: &'a AppState,
    names: Vec<String>,
}

impl<'a> PendingArtifactsGuard<'a> {
    pub(super) fn new(state: &'a AppState) -> Self {
        Self {
            state,
            names: Vec::new(),
        }
    }

    pub(super) fn pin(&mut self, name: String) {
        self.state.pin_pending_redraw_artifact(&name);
        self.names.push(name);
    }
}

impl Drop for PendingArtifactsGuard<'_> {
    fn drop(&mut self) {
        for name in &self.names {
            self.state.unpin_pending_redraw_artifact(name);
        }
    }
}

pub(super) fn no_store_json(code: StatusCode, val: Value) -> Response {
    let mut resp = (code, Json(val)).into_response();
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store, max-age=0"),
    );
    resp
}

pub(super) fn safe_page_key(name: &str) -> ActionResult<&str> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.contains(['/', '\\', ':', '*', '?', '"', '|', '<', '>', '\0'])
        || trimmed.starts_with('.')
        || trimmed.contains("..")
    {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Некорректное имя страницы",
        ));
    }
    Ok(trimmed)
}

pub(super) struct AuthorizedRedrawScope {
    pub folder: String,
    pub src_dir: PathBuf,
    pub out_dir: PathBuf,
    pub lang: String,
    pub pages: Vec<String>,
}

pub(super) fn resolve_scope(
    state: &AppState,
    h: &HeaderMap,
    conversation_id: &str,
) -> ActionResult<AuthorizedRedrawScope> {
    let scope = own_tab_session(state, h, conversation_id, false, |s| {
        resolve_authorized_chapter(s).ok_or_else(|| {
            ActionError::msg(
                StatusCode::CONFLICT,
                "Сначала откройте главу в области чтения Мико",
            )
        })
    })?;
    let (src_dir, out_dir) =
        chapter_book::paths(state, &scope.folder, &scope.lang).map_err(|(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        })?;
    Ok(AuthorizedRedrawScope {
        folder: scope.folder,
        src_dir,
        out_dir,
        lang: scope.lang,
        pages: scope.pages,
    })
}

pub(super) fn ensure_page_in_scope(scope: &AuthorizedRedrawScope, page: &str) -> ActionResult<()> {
    if !scope.pages.is_empty() && !scope.pages.iter().any(|p| p == page) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Страница выходит за пределы выбранной области чтения",
        ));
    }
    Ok(())
}

pub(super) fn detect_lama_capability(state: &AppState) -> (bool, Option<String>) {
    if let Ok(guard) = state.cleaner_engine.try_lock() {
        if let Some(ref eng) = *guard {
            return (eng.has_lama(), eng.lama_ep());
        }
    }
    let lama_path = state.base_dir.join("models/onnx/anime_lama.onnx");
    let inv = state.get_ort_inventory();
    if lama_path.is_file() && inv.ort_dylib_path.is_some() {
        let ep = if inv.cuda_ep_compiled {
            "CUDA (ONNX)".to_string()
        } else if inv.directml_ep_compiled {
            "DirectML (ONNX)".to_string()
        } else {
            "CPU (ONNX)".to_string()
        };
        (true, Some(ep))
    } else {
        (false, None)
    }
}

fn explicit_mask_area(rect: [i32; 4]) -> ActionResult<usize> {
    let rw = rect[2].saturating_sub(rect[0]).max(0) as usize;
    let rh = rect[3].saturating_sub(rect[1]).max(0) as usize;
    let area = rw.saturating_mul(rh);
    if area == 0 || area > MAX_MASK_AREA_PIXELS {
        return Err(ActionError::with(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Размер явной маски A некорректен или превышает лимит",
        ));
    }
    Ok(area)
}

/// Sparse transport for /start and /artist/vision_hint. Offsets are relative to
/// the original row-major rectangle, including any empty rows between strips.
pub(super) fn validate_mask_with_runs(
    page: (u32, u32),
    strokes: &[RedrawStrokeInput],
    explicit_rect: Option<[i32; 4]>,
    explicit_b64: Option<&str>,
    explicit_runs: Option<&[[u32; 2]]>,
) -> ActionResult<RedrawMaskInput> {
    if (explicit_runs.is_some() && explicit_b64.is_some())
        || (!strokes.is_empty() && (explicit_runs.is_some() || explicit_b64.is_some()))
    {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Укажите только один способ передачи маски: мазки, base64 или отрезки.",
        ));
    }
    let Some(runs) = explicit_runs else {
        return validate_mask_input(strokes, explicit_rect, explicit_b64);
    };
    let rect = explicit_rect.ok_or_else(|| {
        ActionError::with(
            StatusCode::BAD_REQUEST,
            "Для отрезков нужен explicit_mask_rect",
        )
    })?;
    if rect[0] < 0 || rect[1] < 0 || rect[2] > page.0 as i32 || rect[3] > page.1 as i32 {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Область маски выходит за границы страницы.",
        ));
    }
    let area = explicit_mask_area(rect)?;
    if runs.len() > MAX_MASK_RUNS {
        return Err(ActionError::with(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Превышен лимит в 20 000 отрезков маски.",
        ));
    }
    // Validate every interval before allocating the dense raster. Disjoint sorted
    // intervals bounded by area also bound their total length by area.
    let invalid = || ActionError::with(StatusCode::BAD_REQUEST, "Некорректные отрезки маски.");
    if runs.is_empty() {
        return Err(invalid());
    }
    let mut previous_end = 0;
    for &[offset, len] in runs {
        let end = offset.checked_add(len).ok_or_else(invalid)?;
        if len == 0 || offset < previous_end || end as usize > area {
            return Err(invalid());
        }
        previous_end = end;
    }
    let mut mask_a = vec![0; area];
    for &[offset, len] in runs {
        mask_a[offset as usize..(offset + len) as usize].fill(255);
    }
    Ok(RedrawMaskInput::ExplicitMask { rect, mask_a })
}

pub(super) fn validate_mask_input(
    strokes: &[RedrawStrokeInput],
    explicit_rect: Option<[i32; 4]>,
    explicit_b64: Option<&str>,
) -> ActionResult<RedrawMaskInput> {
    if let (Some(rect), Some(b64)) = (explicit_rect, explicit_b64) {
        let area = explicit_mask_area(rect)?;
        let raw = BASE64.decode(b64.trim()).map_err(|_| {
            ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Некорректная base64-кодировка explicit_mask_b64",
            )
        })?;
        if raw.len() != area {
            return Err(ActionError::msg(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Размер явной маски A некорректен или превышает лимит",
            ));
        }
        return Ok(RedrawMaskInput::ExplicitMask { rect, mask_a: raw });
    }
    if strokes.is_empty() {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Пустая разрешённая маска A — выделите непустую область кистью",
        ));
    }
    if strokes.len() > MAX_STROKES {
        return Err(ActionError::msg(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Слишком много мазков (лимит {MAX_STROKES})"),
        ));
    }
    let mut total_pts = 0usize;
    for s in strokes {
        if !s.tool.eq_ignore_ascii_case("brush") && !s.tool.eq_ignore_ascii_case("erase") {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Поддерживаются только инструменты brush и erase",
            ));
        }
        if !(1..=120).contains(&s.radius) {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Радиус кисти должен быть в диапазоне 1..120 px",
            ));
        }
        total_pts = total_pts.saturating_add(s.points.len());
        if total_pts > MAX_TOTAL_POINTS {
            return Err(ActionError::msg(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("Слишком много точек маски (лимит {MAX_TOTAL_POINTS})"),
            ));
        }
    }
    Ok(RedrawMaskInput::Strokes(strokes.to_vec()))
}

pub(super) fn check_image_bounds(src_path: &Path) -> ActionResult<(u32, u32)> {
    let reader = image::ImageReader::open(src_path)
        .map_err(|e| ActionError::msg(StatusCode::NOT_FOUND, format!("Не открыть файл: {e}")))?
        .with_guessed_format()
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, format!("Формат файла: {e}")))?;
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, format!("Размеры файла: {e}")))?;
    if w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM {
        return Err(ActionError::msg(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Размеры страницы {w}×{h} превышают лимит {MAX_IMAGE_DIM} px"),
        ));
    }
    let pixels = (w as u64).saturating_mul(h as u64);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(ActionError::msg(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Площадь страницы ({pixels} пикс.) превышает лимит {MAX_IMAGE_PIXELS}"),
        ));
    }
    Ok((w, h))
}

pub(super) fn validate_live_page_state(
    src_dir: &Path,
    out_dir: &Path,
    page_name: &str,
    expected_revision: u64,
) -> ActionResult<(PathBuf, PathBuf, Value, String)> {
    let src_p = src_dir.join(page_name);
    let dest_p = out_dir.join(page_name);
    if !src_p.is_file() {
        return Err(ActionError::msg(
            StatusCode::NOT_FOUND,
            "Исходный файл страницы не найден",
        ));
    }
    let manifest = store::read(out_dir)
        .map_err(|e| ActionError::msg(StatusCode::CONFLICT, format!("Ошибка манифеста: {e}")))?;
    let page_val = manifest["pages"][page_name].clone();
    let live_rev = if page_val.is_object() {
        store::revision(&page_val)
    } else {
        0
    };
    if live_rev != expected_revision {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            format!(
                "Конфликт ревизий страницы {page_name}: ожидалась rev {expected_revision}, на диске rev {live_rev}"
            ),
        ));
    }
    if page_val.is_object() {
        if !store::current(&page_val, &src_p) {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Конфликт: исходный файл страницы изменился относительно сохранённой ревизии",
            ));
        }
        if let store::OutputIntegrity::TamperedConflict { stamp_matched, .. } =
            store::inspect_output_state(out_dir, &manifest, page_name)
        {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                format!(
                    "Конфликт выходного файла ({page_name}): обнаружена внешняя подмена{}. Поверх повреждённого выхода слой не применяется.",
                    if stamp_matched { " при совпадающих размере и времени" } else { "" }
                ),
            ));
        }
    }
    let live_src_sha = file_sha256(&src_p).map_err(|e| {
        ActionError::msg(
            StatusCode::CONFLICT,
            format!("Ошибка чтения исходника: {e}"),
        )
    })?;
    if page_val.is_object() {
        let verif = inspect_page_layers(out_dir, &page_val, Some(&live_src_sha))
            .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
        match verif.state.as_str() {
            "missing_ref" => {
                return Err(ActionError::msg(
                    StatusCode::CONFLICT,
                    format!("Потеряны файлы слоёв: {}", verif.missing_refs.join("; ")),
                ));
            }
            "blocked_tail" => {
                return Err(ActionError::msg(
                    StatusCode::CONFLICT,
                    format!(
                        "Хвост слоёв заблокирован после изменения раннего слоя: {}",
                        verif.blocked_layer_ids.join(", ")
                    ),
                ));
            }
            "stale_source" => {
                return Err(ActionError::msg(
                    StatusCode::CONFLICT,
                    "Конфликт: оригинал страницы изменился относительно существующих слоёв",
                ));
            }
            _ => {}
        }
    }
    Ok((src_p, dest_p, page_val, live_src_sha))
}

pub(super) fn compute_compare_rect(visible_rect: [i32; 4], page_w: u32, page_h: u32) -> [i32; 4] {
    let pw = page_w as i32;
    let ph = page_h as i32;
    let x0 = visible_rect[0].saturating_sub(COMPARE_PAD_PX).clamp(0, pw);
    let y0 = visible_rect[1].saturating_sub(COMPARE_PAD_PX).clamp(0, ph);
    let x1 = visible_rect[2]
        .saturating_add(COMPARE_PAD_PX)
        .clamp((x0 + 1).min(pw), pw);
    let y1 = visible_rect[3]
        .saturating_add(COMPARE_PAD_PX)
        .clamp((y0 + 1).min(ph), ph);
    [x0, y0, x1, y1]
}

pub(super) fn crop_rgb_image(img: &RgbImage, rect: [i32; 4]) -> RgbImage {
    let x0 = rect[0].max(0) as u32;
    let y0 = rect[1].max(0) as u32;
    let cw = (rect[2] - rect[0]).max(1) as u32;
    let ch = (rect[3] - rect[1]).max(1) as u32;
    let mut out = RgbImage::new(cw, ch);
    for y in 0..ch {
        for x in 0..cw {
            out.put_pixel(x, y, *img.get_pixel(x0 + x, y0 + y));
        }
    }
    out
}

pub(super) fn encode_png_data_url(img: &RgbImage) -> Result<(String, usize), String> {
    let mut buf = Cursor::new(Vec::new());
    img.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| format!("Ошибка PNG: {e}"))?;
    let bytes = buf.into_inner();
    let len = bytes.len();
    Ok((
        format!("data:image/png;base64,{}", BASE64.encode(&bytes)),
        len,
    ))
}

fn maybe_resize_rgb(img: RgbImage, max_dim: Option<u32>) -> RgbImage {
    let Some(limit) = max_dim else {
        return img;
    };
    let (w, h) = img.dimensions();
    let m = w.max(h);
    if m <= limit || limit == 0 {
        return img;
    }
    let nw = ((w as f64 * limit as f64) / m as f64).round().max(1.0) as u32;
    let nh = ((h as f64 * limit as f64) / m as f64).round().max(1.0) as u32;
    image::imageops::resize(&img, nw, nh, FilterType::Triangle)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RedrawMethodsRequest {
    conversation_id: String,
}

/// `POST /ai/redraw/methods` — reports available local Fast & Smart (MA-12.2) methods,
/// real executor (Anime-LaMa / CV / Smart), Artist unavailability until MA-15, and rollback mode.
pub(crate) async fn methods(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    let req: RedrawMethodsRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;
    let editor_enabled = state.layers_editor_enabled();
    let smart_enabled = state.smart_redraw_enabled();
    let (lama_available, lama_ep) = detect_lama_capability(&state);
    let auto_exec = if lama_available {
        "anime_lama"
    } else {
        "cv_laplace"
    };
    let auto_exec_label = if lama_available {
        format!("Anime-LaMa ({})", lama_ep.as_deref().unwrap_or("ONNX"))
    } else {
        "CV Laplace (CPU-CV)".to_string()
    };
    let verified_profiles = super::smart::load_verified_profiles(&state.base_dir);

    let mut method_list = vec![
        json!({
            "id": "fast_auto",
            "group": "fast",
            "label": "Fast · Авто (Anime-LaMa / CV)",
            "available": editor_enabled,
            "unavailable_reason": if editor_enabled { Value::Null } else { json!("Редактор слоёв отключён (--no-ai-layers)") },
            "resolved_executor": auto_exec,
            "resolved_executor_label": auto_exec_label,
            "supports_prompt": false,
            "supported_params": ["variants", "expand_px", "feather_px"],
        }),
        json!({
            "id": "fast_lama",
            "group": "fast",
            "label": "Fast · Anime-LaMa (ONNX)",
            "available": editor_enabled && lama_available,
            "unavailable_reason": if !editor_enabled {
                json!("Редактор слоёв отключён (--no-ai-layers)")
            } else if !lama_available {
                json!("Модель anime_lama.onnx недоступна в текущем профиле")
            } else {
                Value::Null
            },
            "resolved_executor": "anime_lama",
            "resolved_executor_label": if lama_available {
                format!("Anime-LaMa ({})", lama_ep.as_deref().unwrap_or("ONNX"))
            } else {
                "Недоступно".to_string()
            },
            "supports_prompt": false,
            "supported_params": ["variants", "expand_px", "feather_px"],
        }),
        json!({
            "id": "fast_cv",
            "group": "fast",
            "label": "Fast · CV Laplace (без ONNX)",
            "available": editor_enabled,
            "unavailable_reason": if editor_enabled { Value::Null } else { json!("Редактор слоёв отключён (--no-ai-layers)") },
            "resolved_executor": "cv_laplace",
            "resolved_executor_label": "CV Laplace (CPU-CV)",
            "supports_prompt": false,
            "supported_params": ["variants", "expand_px", "feather_px"],
        }),
    ];

    if smart_enabled {
        let smart_exec_label = if lama_available {
            format!(
                "Smart + Anime-LaMa ({})",
                lama_ep.as_deref().unwrap_or("ONNX")
            )
        } else {
            "Smart · Локальный CV-контур и текстура".to_string()
        };
        method_list.extend([
            json!({
                "id": "smart_auto",
                "group": "smart",
                "label": "Smart · Авто (проверенные профили)",
                "available": editor_enabled,
                "unavailable_reason": if editor_enabled { Value::Null } else { json!("Редактор слоёв отключён (--no-ai-layers)") },
                "resolved_executor": if lama_available { "smart_hybrid_lama" } else { "smart_local" },
                "resolved_executor_label": smart_exec_label,
                "supports_prompt": false,
                "supported_params": ["variants", "expand_px", "feather_px"],
                "auto_explains_choice": true,
            }),
            json!({
                "id": "smart_remove_text",
                "group": "smart",
                "label": "Smart · Убрать надпись",
                "available": editor_enabled,
                "unavailable_reason": if editor_enabled { Value::Null } else { json!("Редактор слоёв отключён (--no-ai-layers)") },
                "resolved_executor": if lama_available { "smart_hybrid_lama" } else { "smart_local" },
                "resolved_executor_label": smart_exec_label,
                "supports_prompt": false,
                "supported_params": ["variants", "expand_px", "feather_px"],
            }),
            json!({
                "id": "smart_restore_bg",
                "group": "smart",
                "label": "Smart · Восстановить фон",
                "available": editor_enabled,
                "unavailable_reason": if editor_enabled { Value::Null } else { json!("Редактор слоёв отключён (--no-ai-layers)") },
                "resolved_executor": "smart_local",
                "resolved_executor_label": "Smart · Фаза/период текстуры и фона",
                "supports_prompt": false,
                "supported_params": ["variants", "expand_px", "feather_px"],
            }),
            json!({
                "id": "smart_continue_lines",
                "group": "smart",
                "label": "Smart · Продолжить линии",
                "available": editor_enabled,
                "unavailable_reason": if editor_enabled { Value::Null } else { json!("Редактор слоёв отключён (--no-ai-layers)") },
                "resolved_executor": "smart_local",
                "resolved_executor_label": "Smart · Сплайны Эрмита по контурам",
                "supports_prompt": false,
                "supported_params": ["variants", "expand_px", "feather_px"],
            }),
            json!({
                "id": "smart_reconstruct_occluded",
                "group": "smart",
                "label": "Smart · Реконструировать закрытую область (18+ вручную)",
                "available": editor_enabled,
                "unavailable_reason": if editor_enabled { Value::Null } else { json!("Редактор слоёв отключён (--no-ai-layers)") },
                "resolved_executor": if lama_available { "smart_hybrid_lama" } else { "smart_local" },
                "resolved_executor_label": "Smart · Предположительная дорисовка (только 1 область вручную)",
                "supports_prompt": false,
                "supported_params": ["variants", "expand_px", "feather_px"],
                "requires_adult_manual_confirm": true,
                "speculative_label": "Предположительная дорисовка",
                "folder_wide_forbidden": true,
            }),
        ]);
    }

    // MA-15.1: Live Artist availability over verified local ComfyUI graph `sdxl_inpaint_v1`
    let (artist_avail, artist_unavail_reason, artist_ckpt, artist_ep) =
        super::artist::artist_availability(&state);
    let graph_caps = super::artist::artist_graph_capabilities();
    method_list.push(json!({
        "id": "artist",
        "group": "artist",
        "label": "Artist · Локальный ComfyUI (sdxl_inpaint_v1)",
        "available": artist_avail,
        "unavailable_reason": artist_unavail_reason,
        "resolved_executor": if artist_avail { "artist_comfyui" } else { "unavailable" },
        "resolved_executor_label": if artist_avail {
            format!("ComfyUI ({artist_ep}) · {artist_ckpt}")
        } else {
            "ComfyUI выключен или не настроен".to_string()
        },
        "supports_prompt": artist_avail,
        "supports_vision_hint": artist_avail && state.vision_enabled(),
        "supported_params": if artist_avail {
            json!(["variants", "expand_px", "feather_px", "prompt", "negative_prompt", "denoise", "steps", "cfg", "seed"])
        } else {
            json!([])
        },
        "graph_capabilities": graph_caps,
        "requires_comfyui_disclosure_consent": true,
    }));

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "editor_enabled": editor_enabled,
            "smart_enabled": smart_enabled,
            "artist_available": artist_avail,
            "artist_unavailable_reason": artist_unavail_reason,
            "artist_checkpoint": artist_ckpt,
            "artist_graph_capabilities": graph_caps,
            "rollback_note": if !smart_enabled {
                json!("Режим Smart отключён (--no-ai-smart); активен ручной выбор MA-11 (Fast).")
            } else {
                Value::Null
            },
            "lama_available": lama_available,
            "lama_ep": lama_ep,
            "neural_censor_detector_ready": state.has_neural_censor_detector(),
            "verified_profiles_count": verified_profiles.iter().filter(|p| p.verified && !p.rejected_inferior).count(),
            "limits": {
                "max_variants": MAX_VARIANTS,
                "max_expand_px": 32,
                "max_feather_px": 12,
                "max_strokes": MAX_STROKES,
                "max_total_points": MAX_TOTAL_POINTS,
                "max_mask_pixels": MAX_MASK_AREA_PIXELS,
                "max_image_pixels": MAX_IMAGE_PIXELS,
                "max_prompt_chars": MAX_PROMPT_CHARS,
            },
            "methods": method_list,
        }),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RedrawPreviewMaskRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    mask_version: u64,
    #[serde(default)]
    expand_px: u8,
    #[serde(default)]
    requested_rect: Option<[i32; 4]>,
    /// Optional explicit manga panel context rect `[x0, y0, x1, y1]` for Artist/WD14.
    #[serde(default, rename = "context_rect")]
    _context_rect: Option<[i32; 4]>,
    #[serde(default)]
    strokes: Vec<RedrawStrokeInput>,
    #[serde(default)]
    explicit_mask_rect: Option<[i32; 4]>,
    #[serde(default)]
    explicit_mask_b64: Option<String>,
}

/// `POST /ai/redraw/preview_mask` — computes exact visible allowed mask `A` (with
/// hole protection and `expand_px`) before launching generation. Zero disk writes, zero GPU.
pub(crate) async fn preview_mask(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    let req: RedrawPreviewMaskRequest = parse_strict_body(&body)?;
    if req.expand_px > 32 {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Расширение маски expand_px должно быть в диапазоне 0..32",
        ));
    }
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, _dest_p, _page_val, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Путь страницы вне разрешённых корней",
        ));
    }
    let (pw, ph) = check_image_bounds(&src_p)?;
    let mask_input = validate_mask_input(
        &req.strokes,
        req.explicit_mask_rect,
        req.explicit_mask_b64.as_deref(),
    )?;

    let preview = preview_redraw_mask_a(pw, ph, &mask_input, req.expand_px, req.requested_rect)
        .map_err(|e| match e {
            CleanerError::EmptyMask => ActionError::msg(StatusCode::BAD_REQUEST, e.to_string()),
            other => ActionError::msg(StatusCode::BAD_REQUEST, other.to_string()),
        })?;
    let vw = (preview.visible_rect[2] - preview.visible_rect[0]) as u32;
    let vh = (preview.visible_rect[3] - preview.visible_rect[1]) as u32;
    let area = (vw as usize).saturating_mul(vh as usize);
    if area > MAX_MASK_AREA_PIXELS {
        return Err(ActionError::msg(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "Выделенная область {vw}×{vh} ({area} пикс.) превышает лимит {MAX_MASK_AREA_PIXELS}"
            ),
        ));
    }

    let mask_l8_sha256 = compute_l8_pixels_sha256(&preview.mask_a, vw, vh);
    let mask_img = GrayImage::from_raw(vw, vh, preview.mask_a)
        .ok_or_else(|| ActionError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
    let mut png_buf = Cursor::new(Vec::new());
    mask_img
        .write_to(&mut png_buf, ImageFormat::Png)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mask_data_url = format!(
        "data:image/png;base64,{}",
        BASE64.encode(png_buf.into_inner())
    );

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "page": page_name,
            "page_revision": req.expected_revision,
            "mask_version": req.mask_version,
            "source_sha256": source_sha256,
            "page_width": pw,
            "page_height": ph,
            "visible_rect": preview.visible_rect,
            "mask_a_nonzero": preview.nonzero_a,
            "has_holes": preview.has_holes,
            "mask_l8_sha256": mask_l8_sha256,
            "mask_a_data_url": mask_data_url,
        }),
    ))
}

/// RT-8.1: Optional LoRA slot passed to Artist/ComfyUI (`0..=2` items).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtistLoraInput {
    name: String,
    #[serde(default = "default_lora_strength")]
    strength: f32,
}

fn default_lora_strength() -> f32 {
    0.75
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RedrawStartRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    mask_version: u64,
    #[serde(default = "default_method")]
    method: RedrawMethod,
    #[serde(default = "default_variants")]
    variants: u8,
    #[serde(default)]
    expand_px: u8,
    #[serde(default = "default_feather")]
    feather_px: u8,
    #[serde(default)]
    requested_rect: Option<[i32; 4]>,
    /// Optional explicit manga panel context rect `[x0, y0, x1, y1]` for Artist/WD14.
    #[serde(default)]
    context_rect: Option<[i32; 4]>,
    #[serde(default)]
    strokes: Vec<RedrawStrokeInput>,
    #[serde(default)]
    explicit_mask_rect: Option<[i32; 4]>,
    #[serde(default)]
    explicit_mask_b64: Option<String>,
    #[serde(default)]
    explicit_mask_runs: Option<Vec<[u32; 2]>>,
    #[serde(default)]
    prompt: Option<String>,
    /// MA-15.1: Optional Artist parameters (allowed ONLY when `method == Artist`).
    #[serde(default)]
    negative_prompt: Option<String>,
    #[serde(default)]
    denoise: Option<f32>,
    #[serde(default)]
    steps: Option<u32>,
    #[serde(default)]
    cfg: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    monochrome_mode: Option<bool>,
    #[serde(default)]
    preserve_lines: Option<bool>,
    #[serde(default)]
    preserve_screentone: Option<bool>,
    #[serde(default, rename = "consent_comfyui_disclosure")]
    _consent_comfyui_disclosure: bool,
    /// MA-12.2: Optional candidate ID being edited.
    #[serde(default)]
    candidate_id: Option<String>,
    /// The selection is a search area. Only an explicit pixel mask of the bars may be edited.
    #[serde(default)]
    bars_only: bool,
    /// Manually selected occlusion (e.g. mosaic) without a detector candidate.
    #[serde(default)]
    occluded_region: bool,
    /// RT-4: Optional explicit ComfyUI censor preparation mode (`opaque_bar` | `mosaic` | `translucent`).
    #[serde(default)]
    censor_prep_mode: Option<super::comfyui::graph::CensorPrepMode>,
    /// RT-8.1: Optional LoRA slots (up to 2) for Artist/ComfyUI.
    #[serde(default)]
    loras: Vec<ArtistLoraInput>,
    /// Optional legacy confirmation fields kept for backward-compatible JSON parsing (Rule 26).
    #[serde(default, rename = "adult_content_confirmed")]
    _adult_content_confirmed: bool,
    #[serde(default, rename = "region_manually_verified")]
    _region_manually_verified: bool,
    #[serde(default, rename = "acknowledge_speculative")]
    _acknowledge_speculative: bool,
}

fn default_method() -> RedrawMethod {
    RedrawMethod::FastAuto
}
fn default_variants() -> u8 {
    1
}
fn default_feather() -> u8 {
    2
}

impl RedrawStartRequest {
    fn validate_occlusion(&self, candidate: Option<RedrawCandidateKind>) -> ActionResult<bool> {
        let restricted = self.bars_only
            || self.occluded_region
            || self.method.is_restricted_occluded()
            || candidate.is_some_and(RedrawCandidateKind::is_restricted_occluded);
        // Legacy clients draw brush strokes for a candidate. The new bars-only mode
        // must never fall back to strokes if either part of its pixel mask is absent.
        if self.bars_only
            && (self.explicit_mask_rect.is_none()
                || (self.explicit_mask_b64.is_none() && self.explicit_mask_runs.is_none()))
        {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Для удаления полосок нужна точная пиксельная маска. Уточните выделение.",
            ));
        }
        Ok(restricted)
    }
}

/// Use the tight bounds of the final A, after any expansion and clipping. A single
/// narrow horizontal or vertical bar can legitimately fill its entire bounding box.
/// Use the same 2.4:1 elongation threshold as the visual bar detector.
fn dense_bar_selection(width: usize, height: usize, active: usize) -> bool {
    width.max(height) * 10 < 24 * width.min(height) && active * 5 >= width * height * 4
}

/// `POST /ai/redraw/start` — launches sequential local calculation of 1–4 Fast candidates
/// strictly on an independent in-memory buffer (zero disk writes, releases DeviceLease after
/// each variant, never holds GPU during user comparison).
pub(crate) async fn start(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    let req: RedrawStartRequest = parse_strict_body(&body)?;
    if req.variants == 0 || req.variants > MAX_VARIANTS {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            format!("Число вариантов должно быть от 1 до {MAX_VARIANTS}"),
        ));
    }
    if req.expand_px > 32 || req.feather_px > 12 {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Параметры expand_px (0..32) или feather_px (0..12) вне допустимого диапазона",
        ));
    }
    if !req.method.is_artist() {
        if let Some(ref prompt_text) = req.prompt {
            if !prompt_text.trim().is_empty() {
                return Err(ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    "Локальные методы Fast/Smart не поддерживают текстовое задание (prompt); выберите режим Artist",
                ));
            }
        }
        if req
            .negative_prompt
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
            || req.denoise.is_some()
            || req.steps.is_some()
            || req.cfg.is_some()
            || req.seed.is_some()
            || !req.loras.is_empty()
        {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Параметры генерации (negative_prompt/denoise/steps/cfg/seed) поддерживаются только режимом Artist",
            ));
        }
    }
    if req.monochrome_mode == Some(true)
        || req.preserve_lines == Some(true)
        || req.preserve_screentone == Some(true)
    {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Закреплённый граф sdxl_inpaint_v1 не поддерживает принудительный ч/б режим или ControlNet-фиксацию линий/скринтонов (MA-15.1)",
        ));
    }
    let artist_opts = if req.method.is_artist() {
        if !state.comfyui_adapter_enabled() {
            return Err(ActionError::msg(
                StatusCode::SERVICE_UNAVAILABLE,
                "Адаптер ComfyUI отключён при запуске (--no-ai-comfyui); используйте локальные Fast/Smart",
            ));
        }
        let (art_ok, art_reason, ckpt, _) = super::artist::artist_availability(&state);
        if !art_ok {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                art_reason.unwrap_or_else(|| "Режим Artist недоступен".into()),
            ));
        }
        let (_, host, port, _, prof_id) = super::comfyui::read_comfy_cfg(&state);
        let def_p = super::comfyui::graph::ComfyInpaintParams::default();
        let user_supplied_prompt = req
            .prompt
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let pos = req
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or(def_p.positive_prompt);
        let neg = req
            .negative_prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or(def_p.negative_prompt);
        let denoise = req.denoise.unwrap_or(def_p.denoise);
        let steps = req.steps.unwrap_or(def_p.steps);
        if req.loras.len() > 2 {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Поддерживается не более 2 слотов LoRA в режиме Artist",
            ));
        }
        let mut parsed_loras = Vec::with_capacity(req.loras.len());
        for l in &req.loras {
            let trimmed = l.name.trim();
            if trimmed.is_empty() {
                continue;
            }
            miko_core::validate_comfyui_checkpoint_id(trimmed)
                .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
            if !l.strength.is_finite() || !(0.1..=1.2).contains(&l.strength) {
                return Err(ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    "Сила LoRA должна быть в пределах 0.1..=1.2",
                ));
            }
            parsed_loras.push(super::comfyui::graph::LoraSlot {
                name: trimmed.to_string(),
                strength_model: l.strength,
                strength_clip: l.strength,
            });
        }
        let user_supplied_cfg = req.cfg.is_some();
        let user_supplied_denoise = req.denoise.is_some();
        let cfg_v = req.cfg.unwrap_or(def_p.cfg);
        let seed = req.seed.unwrap_or(def_p.seed);
        let check_p = super::comfyui::graph::ComfyInpaintParams {
            profile_id: prof_id.clone(),
            checkpoint: ckpt.clone(),
            positive_prompt: pos.clone(),
            negative_prompt: neg.clone(),
            steps,
            cfg: cfg_v,
            denoise,
            seed,
            feather_px: req.feather_px as u32,
            ..Default::default()
        };
        check_p
            .validate()
            .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
        Some(super::artist::ArtistRunOptions {
            positive_prompt: pos,
            user_supplied_prompt,
            negative_prompt: neg,
            steps,
            cfg: cfg_v,
            user_supplied_cfg,
            denoise,
            user_supplied_denoise,
            bars_only: req.bars_only,
            base_seed: seed,
            checkpoint: ckpt,
            host,
            port,
            profile_id: prof_id,
            context_rect: None,
            prep_mode: super::comfyui::graph::CensorPrepMode::OpaqueBar,
            loras: parsed_loras,
        })
    } else {
        None
    };
    if req.method.is_smart() && !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Режимы Smart отключены (--no-ai-smart); используйте ручной выбор Fast (MA-11)",
        ));
    }
    if req.method == RedrawMethod::FastLama {
        let (lama_ok, _) = detect_lama_capability(&state);
        if !lama_ok {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Модель Anime-LaMa (ONNX) недоступна в текущем профиле. Выберите Fast · Авто или Fast · CV.",
            ));
        }
    }

    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;

    // MA-12.2 / D05: Check if method or referenced candidate is restricted (censor bar / mosaic / occluded)
    let candidate_kind = if let Some(ref cid) = req.candidate_id {
        own_tab_session(&state, &h, &req.conversation_id, false, |s| {
            Ok(s.smart
                .find_candidate(&scope.folder, &scope.lang, &page_name, cid)
                .map(|c| c.kind))
        })?
    } else {
        None
    };
    let is_restricted_flow = req.validate_occlusion(candidate_kind)?;
    let (src_p, _dest_p, page_val, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Путь страницы вне разрешённых корней",
        ));
    }
    let (pw, ph) = check_image_bounds(&src_p)?;
    let validated_context_rect = if let Some(cr) = req.context_rect {
        if cr[0] < 0
            || cr[1] < 0
            || cr[2] <= cr[0]
            || cr[3] <= cr[1]
            || cr[2] > pw as i32
            || cr[3] > ph as i32
        {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Рамка контекста кадра выходит за границы страницы",
            ));
        }
        if (cr[2] - cr[0]) > 1536 || (cr[3] - cr[1]) > 1536 {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Рамка контекста кадра превышает предел 1536×1536",
            ));
        }
        Some([cr[0] as u32, cr[1] as u32, cr[2] as u32, cr[3] as u32])
    } else {
        None
    };
    let resolved_prep_mode = req.censor_prep_mode.unwrap_or_else(|| {
        if candidate_kind == Some(RedrawCandidateKind::Mosaic)
            || (req.occluded_region && !req.bars_only)
        {
            super::comfyui::graph::CensorPrepMode::Mosaic
        } else {
            super::comfyui::graph::CensorPrepMode::OpaqueBar
        }
    });
    let mut artist_opts = artist_opts;
    if let Some(ref mut ao) = artist_opts {
        ao.context_rect = validated_context_rect;
        ao.prep_mode = resolved_prep_mode;
        if req.denoise.is_none() {
            ao.denoise = match resolved_prep_mode {
                super::comfyui::graph::CensorPrepMode::OpaqueBar => ao.denoise,
                super::comfyui::graph::CensorPrepMode::Mosaic => 0.72,
                super::comfyui::graph::CensorPrepMode::Translucent => 0.62,
            };
        }
    }
    let mask_input = validate_mask_with_runs(
        (pw, ph),
        &req.strokes,
        req.explicit_mask_rect,
        req.explicit_mask_b64.as_deref(),
        req.explicit_mask_runs.as_deref(),
    )?;
    let preview = preview_redraw_mask_a(pw, ph, &mask_input, req.expand_px, req.requested_rect)
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e.to_string()))?;
    let vw = (preview.visible_rect[2] - preview.visible_rect[0]) as usize;
    let vh = (preview.visible_rect[3] - preview.visible_rect[1]) as usize;
    if vw.saturating_mul(vh) > MAX_MASK_AREA_PIXELS {
        return Err(ActionError::msg(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Выделенная область {vw}×{vh} превышает лимит {MAX_MASK_AREA_PIXELS} пикселей"),
        ));
    }

    let tab = one(&h, TAB)
        .ok_or_else(|| ActionError::status(StatusCode::UNAUTHORIZED))?
        .to_string();
    let job_id = format!(
        "rd_{}",
        &super::chat::id().map_err(ActionError::status)?[..20]
    );
    let bar_selection = req.bars_only || candidate_kind == Some(RedrawCandidateKind::CensorBar);
    let blocked = bar_selection && dense_bar_selection(vw, vh, preview.nonzero_a);
    if state.persist_config {
        let source = match &mask_input {
            RedrawMaskInput::ExplicitMask { .. } if req.explicit_mask_runs.is_some() => "runs",
            RedrawMaskInput::ExplicitMask { .. } => "explicit",
            RedrawMaskInput::Strokes(_) => "strokes",
        };
        crate::compat::append_log_to_disk(
            &state.base_dir,
            &format!(
                "[Redraw] MASK job={job_id} source={source} candidate={} bars_only={} occluded_region={} size={vw}x{vh} mask_px={} blocked={blocked}",
                candidate_kind.map_or("none", RedrawCandidateKind::as_str),
                req.bars_only,
                req.occluded_region,
                preview.nonzero_a,
            ),
        );
    }
    if blocked {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Маска закрывает почти всю область. Выделите только полоски и оставьте рисунок между ними открытым.",
        ));
    }
    let job = Arc::new(RedrawJob {
        id: job_id.clone(),
        conversation_id: req.conversation_id.clone(),
        folder: scope.folder.clone(),
        lang: scope.lang.clone(),
        page: page_name.clone(),
        page_revision: req.expected_revision,
        mask_version: req.mask_version,
        expand_px: req.expand_px,
        feather_px: req.feather_px,
        method: req.method,
        variants_requested: req.variants,
        source_sha256: source_sha256.clone(),
        speculative_confirmed: is_restricted_flow,
        candidate_id: req.candidate_id.clone(),
        created_at: Instant::now(),
        cancel_flag: Arc::new(AtomicBool::new(false)),
        inner: Mutex::new(RedrawJobInner {
            phase: RedrawJobPhase::Queued,
            stale_reason: None,
            error: None,
            variants: Vec::new(),
            original_rgb: None,
            clean_base_rgb: None,
            work_canvas_rgb: None,
            clean_base_pixels_sha256: String::new(),
            work_canvas_pixels_sha256: String::new(),
            existing_clean_base: None,
            existing_layers: Vec::new(),
            sfx_exclusions: Vec::new(),
            algo_version: CLEAN_ALGO_VERSION.to_string(),
            clean_state_hash: String::new(),
            visible_rect: preview.visible_rect,
            mask_a_preview: preview.mask_a,
            has_holes: preview.has_holes,
            page_width: pw,
            page_height: ph,
            auto_prompt_used: None,
            fooocus_inpaint_used: false,
            effective_denoise: None,
            prep_mode: None,
            context_crop_rect: None,
            vpred_used: false,
            lanpaint_used: false,
            controlnet_used: None,
            loras_used: Vec::new(),
        }),
    });

    own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        session.redraw.insert_job(job.clone());
        Ok(())
    })?;

    // Run sequential candidate computation in background task (releasing GPU/lease after each variant).
    let st_bg = state.clone();
    let job_bg = job.clone();
    let src_dir_bg = scope.src_dir.clone();
    let out_dir_bg = scope.out_dir.clone();
    let requested_rect = req.requested_rect;
    tokio::spawn(async move {
        if let Some(aopts) = artist_opts {
            super::artist::run_artist_redraw_job(
                st_bg,
                tab,
                job_bg,
                src_dir_bg,
                out_dir_bg,
                page_val,
                mask_input,
                requested_rect,
                aopts,
            )
            .await;
        } else {
            run_redraw_job(
                st_bg,
                tab,
                job_bg,
                src_dir_bg,
                out_dir_bg,
                page_val,
                mask_input,
                requested_rect,
            )
            .await;
        }
    });

    Ok(no_store_json(
        StatusCode::ACCEPTED,
        json!({
            "status": "accepted",
            "job_id": job_id,
            "page": page_name,
            "page_revision": req.expected_revision,
            "mask_version": req.mask_version,
            "method": req.method.as_str(),
            "variants_requested": req.variants,
            "speculative_reconstruction": is_restricted_flow,
            "speculative_label": is_restricted_flow.then_some("Предположительная дорисовка"),
            "visible_rect": preview.visible_rect,
            "has_holes": preview.has_holes,
            "phase": "queued",
        }),
    ))
}

pub(super) fn job_still_active_for_tab(state: &AppState, tab: &str, job: &Arc<RedrawJob>) -> bool {
    if job.cancel_flag.load(Ordering::Acquire) || !state.layers_editor_enabled() {
        return false;
    }
    let Ok(sessions) = state.ai_sessions.tabs.lock() else {
        return false;
    };
    let Some(session) = sessions.get(tab) else {
        return false;
    };
    if session.conversation.id != job.conversation_id {
        return false;
    }
    session
        .redraw
        .jobs
        .get(&job.id)
        .is_some_and(|j| Arc::ptr_eq(j, job))
}

pub(super) fn check_disk_still_matches(
    src_dir: &Path,
    out_dir: &Path,
    job: &RedrawJob,
    expected_clean_base_sha: Option<&str>,
    expected_layer_ids: Option<&[String]>,
) -> Result<(), String> {
    let src_p = src_dir.join(&job.page);
    let live_sha = file_sha256(&src_p).map_err(|_| "Исходник страницы недоступен".to_string())?;
    if live_sha != job.source_sha256 {
        return Err("Исходный файл страницы изменился".into());
    }
    let manifest = store::read(out_dir).map_err(|_| "Манифест недоступен".to_string())?;
    let page_val = &manifest["pages"][&job.page];
    let live_rev = if page_val.is_object() {
        store::revision(page_val)
    } else {
        0
    };
    if live_rev != job.page_revision {
        return Err(format!(
            "Ревизия страницы изменилась (ожидалась rev {}, на диске rev {live_rev})",
            job.page_revision
        ));
    }
    if let (Some(exp_base_sha), Some(exp_lids)) = (expected_clean_base_sha, expected_layer_ids) {
        if page_val.is_object() {
            let (cb, layers, _) = parse_page_layer_meta(page_val)?;
            if let Some(ref base) = cb {
                if base.pixels_sha256 != exp_base_sha {
                    return Err("Закреплённая основа B изменилась".into());
                }
            }
            let cur_ids: Vec<String> = layers.iter().map(|l| l.id.clone()).collect();
            if cur_ids != exp_lids {
                return Err("Список слоёв страницы изменился".into());
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_redraw_job(
    state: Arc<AppState>,
    tab: String,
    job: Arc<RedrawJob>,
    src_dir: PathBuf,
    out_dir: PathBuf,
    page_val: Value,
    mask_input: RedrawMaskInput,
    requested_rect: Option<[i32; 4]>,
) {
    {
        if let Ok(mut g) = job.inner.lock() {
            if g.phase == RedrawJobPhase::Cancelled {
                return;
            }
            g.phase = RedrawJobPhase::Running;
        }
    }

    if !job_still_active_for_tab(&state, &tab, &job) {
        job.cancel();
        return;
    }

    // Phase 1: Prepare original_rgb, clean_base_rgb, and work_canvas_rgb strictly in memory (zero disk writes).
    let st_prep = state.clone();
    let src_p = src_dir.join(&job.page);
    let out_dir_p = out_dir.clone();
    let page_val_p = page_val.clone();
    let prep_res = tokio::task::spawn_blocking(move || -> Result<_, String> {
        let orig_rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования страницы: {e}"))?
            .to_rgb8();
        let orig_arc = Arc::new(orig_rgb);

        let (existing_clean_base, existing_layers, sfx_exclusions) = if page_val_p.is_object() {
            parse_page_layer_meta(&page_val_p)?
        } else {
            (None, Vec::new(), Vec::new())
        };
        let blocks: Vec<TextBlock> = if page_val_p.is_object() {
            serde_json::from_value(page_val_p["blocks"].clone()).unwrap_or_default()
        } else {
            Vec::new()
        };

        let cfg = st_prep
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        clean_opts.sfx_exclusions = sfx_exclusions.clone();

        // Compute clean_base B (before existing layers) and work_canvas (after existing layers).
        let (clean_base_arc, work_canvas_arc, algo_version, clean_state_hash) =
            if let Some(ref base_ref) = existing_clean_base {
                let base_img =
                    load_verified_clean_base(&out_dir_p, base_ref, Some(&base_ref.source_sha256))?;
                let base_arc = Arc::new(base_img);
                let prepared = prepare_page_canvas(
                    &st_prep,
                    "AI Redraw · подготовка основы",
                    Some(&src_p),
                    Some(&out_dir_p),
                    Some(&page_val_p),
                    &orig_arc,
                    &blocks,
                    clean_opts,
                )?;
                (
                    base_arc,
                    prepared.canvas,
                    base_ref.algo_version.clone(),
                    base_ref.clean_state_hash.clone(),
                )
            } else {
                let prepared = prepare_page_canvas(
                    &st_prep,
                    "AI Redraw · подготовка основы",
                    Some(&src_p),
                    Some(&out_dir_p),
                    page_val_p.is_object().then_some(&page_val_p),
                    &orig_arc,
                    &blocks,
                    clean_opts,
                )?;
                let algo = if blocks.is_empty() {
                    "original_unmodified".to_string()
                } else {
                    CLEAN_ALGO_VERSION.to_string()
                };
                let c_hash = prepared.composite_hash.clone();
                (prepared.canvas.clone(), prepared.canvas, algo, c_hash)
            };

        let (bw, bh) = clean_base_arc.dimensions();
        let clean_base_sha = compute_rgb_pixels_sha256(clean_base_arc.as_raw(), bw, bh);
        let (ww, wh) = work_canvas_arc.dimensions();
        let work_canvas_sha = compute_rgb_pixels_sha256(work_canvas_arc.as_raw(), ww, wh);
        Ok((
            orig_arc,
            clean_base_arc,
            work_canvas_arc,
            clean_base_sha,
            work_canvas_sha,
            existing_clean_base,
            existing_layers,
            sfx_exclusions,
            algo_version,
            clean_state_hash,
        ))
    })
    .await;

    let (
        orig_arc,
        clean_base_arc,
        work_canvas_arc,
        clean_base_sha,
        work_canvas_sha,
        existing_clean_base,
        existing_layers,
        sfx_exclusions,
        algo_version,
        clean_state_hash,
    ) = match prep_res {
        Ok(Ok(tuple)) => tuple,
        Ok(Err(msg)) => {
            if let Ok(mut g) = job.inner.lock() {
                if g.phase != RedrawJobPhase::Cancelled {
                    g.phase = RedrawJobPhase::Failed;
                    g.error = Some(msg);
                }
            }
            return;
        }
        Err(err) => {
            if let Ok(mut g) = job.inner.lock() {
                if g.phase != RedrawJobPhase::Cancelled {
                    g.phase = RedrawJobPhase::Failed;
                    g.error = Some(err.to_string());
                }
            }
            return;
        }
    };

    if !job_still_active_for_tab(&state, &tab, &job) {
        job.cancel();
        return;
    }
    let layer_ids: Vec<String> = existing_layers.iter().map(|l| l.id.clone()).collect();
    if let Err(reason) = check_disk_still_matches(
        &src_dir,
        &out_dir,
        &job,
        Some(&clean_base_sha),
        Some(&layer_ids),
    ) {
        job.mark_stale(reason);
        return;
    }

    {
        if let Ok(mut g) = job.inner.lock() {
            if g.phase == RedrawJobPhase::Cancelled {
                return;
            }
            g.original_rgb = Some(orig_arc);
            g.clean_base_rgb = Some(clean_base_arc);
            g.work_canvas_rgb = Some(work_canvas_arc.clone());
            g.clean_base_pixels_sha256 = clean_base_sha.clone();
            g.work_canvas_pixels_sha256 = work_canvas_sha.clone();
            g.existing_clean_base = existing_clean_base;
            g.existing_layers = existing_layers;
            g.sfx_exclusions = sfx_exclusions;
            g.algo_version = algo_version;
            g.clean_state_hash = clean_state_hash;
        }
    }

    // Phase 2: Sequential generation of 1..=4 variants. DeviceLease is acquired per variant
    // and released immediately upon completion (never held while waiting for user choice).
    if state.persist_config {
        let (vr, nz) = job
            .inner
            .lock()
            .map(|g| (g.visible_rect, g.mask_a_preview.iter().filter(|&&v| v > 0).count()))
            .unwrap_or(([0; 4], 0));
        let rw = (vr[2] - vr[0]).max(1) as f64;
        let rh = (vr[3] - vr[1]).max(1) as f64;
        crate::compat::append_log_to_disk(
            &state.base_dir,
            &format!(
                "[Redraw] START job={} page={} method={} rect={:?} mask_px={} (fill={:.1}%) variants={}",
                job.id,
                job.page,
                job.method.as_str(),
                vr,
                nz,
                (nz as f64 * 100.0) / (rw * rh),
                job.variants_requested
            ),
        );
    }

    for vi in 0..job.variants_requested {
        if !job_still_active_for_tab(&state, &tab, &job) {
            job.cancel();
            return;
        }
        if let Err(reason) = check_disk_still_matches(
            &src_dir,
            &out_dir,
            &job,
            Some(&clean_base_sha),
            Some(&layer_ids),
        ) {
            job.mark_stale(reason);
            return;
        }

        let verified_profiles = super::smart::load_verified_profiles(&state.base_dir);
        let req_item = RedrawCandidateRequest {
            page: job.page.clone(),
            page_revision: job.page_revision,
            base_pixels_sha256: work_canvas_sha.clone(),
            requested_rect,
            mask_version: job.mask_version,
            mask: mask_input.clone(),
            expand_px: job.expand_px,
            context_pad_px: 64,
            generator_dilate_px: 2,
            feather_px: job.feather_px,
            method: job.method,
            variant_index: vi,
            shrink_cuda_arena: vi + 1 == job.variants_requested,
            verified_profiles,
            speculative_confirmed: job.speculative_confirmed,
        };

        let canvas_for_v = work_canvas_arc.clone();
        let st_v = state.clone();
        let method = job.method;
        let calc_res = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let pure_cpu_method = matches!(
                method,
                RedrawMethod::FastCv
                    | RedrawMethod::SmartRestoreBg
                    | RedrawMethod::SmartContinueLines
            );
            if pure_cpu_method {
                let mut cv_eng =
                    RustCleanerEngine::new_cv_only(st_v.base_dir.join(".miko/clean_cache"));
                cv_eng
                    .compute_redraw_candidate(&canvas_for_v, &req_item)
                    .map_err(|e| e.to_string())
            } else {
                let label = if method.is_smart() {
                    "AI Redraw · Smart"
                } else {
                    "AI Redraw · Fast"
                };
                st_v.with_cleaner_engine(label, move |eng| {
                    eng.compute_redraw_candidate(&canvas_for_v, &req_item)
                        .map_err(|e| e.to_string())
                })
            }
        })
        .await;

        let cand = match calc_res {
            Ok(Ok(c)) => c,
            Ok(Err(msg)) => {
                if let Ok(mut g) = job.inner.lock() {
                    if g.phase != RedrawJobPhase::Cancelled {
                        g.phase = RedrawJobPhase::Failed;
                        g.error = Some(msg);
                    }
                }
                return;
            }
            Err(err) => {
                if let Ok(mut g) = job.inner.lock() {
                    if g.phase != RedrawJobPhase::Cancelled {
                        g.phase = RedrawJobPhase::Failed;
                        g.error = Some(err.to_string());
                    }
                }
                return;
            }
        };

        // Re-check cancellation and staleness BEFORE publishing variant to tab memory (X01/X03/X12).
        if !job_still_active_for_tab(&state, &tab, &job) {
            job.cancel();
            return;
        }
        if let Err(reason) = check_disk_still_matches(
            &src_dir,
            &out_dir,
            &job,
            Some(&clean_base_sha),
            Some(&layer_ids),
        ) {
            job.mark_stale(reason);
            return;
        }

        let variant_id = format!("v{}_{}", vi + 1, &job.id[3..11.min(job.id.len())]);
        let _ = super::smart::record_profile_observation(
            &state.base_dir,
            cand.art_analysis.art_class.as_str(),
            &cand.resolved_method,
            &cand.metrics,
            cand.elapsed_ms,
            &cand.executor_ep,
            None,
        );
        if state.persist_config {
            crate::compat::append_log_to_disk(
                &state.base_dir,
                &format!(
                    "[Redraw] VARIANT job={} v={} method={} exec={} ms={} seam_lum={:.2} breaks={}/{} outside_a={}",
                    job.id,
                    vi + 1,
                    cand.resolved_method,
                    cand.executor_ep,
                    cand.elapsed_ms,
                    cand.metrics.seam_ring_lum_diff,
                    cand.metrics.boundary_stroke_breaks,
                    cand.metrics.boundary_endpoints_total,
                    cand.changed_outside_a
                ),
            );
        }
        let rec = RedrawVariantRecord {
            variant_id,
            index: vi,
            rect: cand.rect,
            patch_rgb: cand.patch_rgb,
            mask_a: cand.mask_a,
            mask_a_nonzero: cand.mask_a_nonzero,
            mask_g_nonzero: cand.mask_g_nonzero,
            executor: cand.executor,
            executor_ep: cand.executor_ep,
            resolved_method: cand.resolved_method,
            fallback_reason: cand.fallback_reason,
            transform: cand.transform,
            effective_context_pad_px: cand.effective_context_pad_px,
            effective_generator_dilate_px: cand.effective_generator_dilate_px,
            effective_feather_px: cand.effective_feather_px,
            changed_outside_a: cand.changed_outside_a,
            art_analysis: cand.art_analysis,
            auto_decision: cand.auto_decision,
            metrics: cand.metrics,
            speculative_reconstruction: cand.speculative_reconstruction,
            speculative_label: cand.speculative_label,
            elapsed_ms: cand.elapsed_ms,
        };

        if let Ok(mut g) = job.inner.lock() {
            if g.phase == RedrawJobPhase::Cancelled || g.phase == RedrawJobPhase::Stale {
                return;
            }
            g.variants.push(rec);
        }
    }

    if let Ok(mut g) = job.inner.lock() {
        if g.phase == RedrawJobPhase::Running {
            g.phase = RedrawJobPhase::Done;
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RedrawStatusRequest {
    conversation_id: String,
    job_id: String,
    #[serde(default)]
    current_page: Option<String>,
    #[serde(default)]
    current_revision: Option<u64>,
    #[serde(default)]
    current_mask_version: Option<u64>,
}

/// `POST /ai/redraw/status` — returns compact metadata of the redraw job and variants
/// (without inline base64 images) and rejects late results on page/revision/mask drift.
pub(crate) async fn status(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    let req: RedrawStatusRequest = parse_strict_body(&body)?;
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    let job = own_tab_session(&state, &h, &req.conversation_id, false, |s| {
        s.redraw
            .get_job(&req.job_id)
            .or_else(|| s.smart.get_gallery_item_job(&req.job_id))
            .ok_or_else(|| ActionError::msg(StatusCode::NOT_FOUND, "Задание ретуши не найдено"))
    })?;
    ensure_page_in_scope(&scope, &job.page)?;

    // Detect UI-side drift (switched page, changed mask_version, or bumped revision)
    let mut drift_reason: Option<String> = None;
    if let Some(ref cur_page) = req.current_page {
        if cur_page != &job.page {
            drift_reason = Some("Пользователь переключился на другую страницу".into());
        }
    }
    if drift_reason.is_none() {
        if let Some(cur_rev) = req.current_revision {
            if cur_rev != job.page_revision {
                drift_reason = Some("Ревизия страницы изменилась".into());
            }
        }
    }
    if drift_reason.is_none() {
        if let Some(cur_mv) = req.current_mask_version {
            if cur_mv != job.mask_version {
                drift_reason = Some("Маска была изменена после запуска расчёта".into());
            }
        }
    }
    if drift_reason.is_none() {
        let (exp_base, exp_lids) = {
            let g = job.inner.lock().unwrap_or_else(|e| e.into_inner());
            let b = (!g.clean_base_pixels_sha256.is_empty())
                .then(|| g.clean_base_pixels_sha256.clone());
            let lids: Vec<String> = g.existing_layers.iter().map(|l| l.id.clone()).collect();
            (b, lids)
        };
        if let Err(reason) = check_disk_still_matches(
            &scope.src_dir,
            &scope.out_dir,
            &job,
            exp_base.as_deref(),
            exp_base.as_ref().map(|_| exp_lids.as_slice()),
        ) {
            drift_reason = Some(reason);
        }
    }
    if let Some(reason) = drift_reason {
        job.mark_stale(reason);
    }

    let g = job.inner.lock().unwrap_or_else(|e| e.into_inner());
    let stale = g.phase == RedrawJobPhase::Stale;
    let variants_json: Vec<Value> = if stale || g.phase == RedrawJobPhase::Cancelled {
        Vec::new()
    } else {
        g.variants
            .iter()
            .map(|v| {
                json!({
                    "variant_id": v.variant_id,
                    "index": v.index,
                    "executor": v.executor.as_str(),
                    "executor_ep": v.executor_ep,
                    "resolved_method": v.resolved_method,
                    "fallback_reason": v.fallback_reason,
                    "rect": v.rect,
                    "mask_a_nonzero": v.mask_a_nonzero,
                    "mask_g_nonzero": v.mask_g_nonzero,
                    "changed_outside_a": v.changed_outside_a,
                    "elapsed_ms": v.elapsed_ms,
                    "transform": v.transform,
                    "art_analysis": v.art_analysis,
                    "auto_decision": v.auto_decision,
                    "metrics": v.metrics,
                    "speculative_reconstruction": v.speculative_reconstruction,
                    "speculative_label": v.speculative_label,
                    "effective_context_pad_px": v.effective_context_pad_px,
                    "effective_generator_dilate_px": v.effective_generator_dilate_px,
                    "effective_feather_px": v.effective_feather_px,
                })
            })
            .collect()
    };

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "job_id": job.id,
            "phase": g.phase,
            "stale": stale,
            "stale_reason": g.stale_reason,
            "error": g.error,
            "acceptable": g.phase == RedrawJobPhase::Done && !variants_json.is_empty(),
            "page": job.page,
            "page_revision": job.page_revision,
            "mask_version": job.mask_version,
            "method": job.method.as_str(),
            "candidate_id": job.candidate_id,
            "source_sha256": job.source_sha256,
            "clean_base_pixels_sha256": g.clean_base_pixels_sha256,
            "work_canvas_pixels_sha256": g.work_canvas_pixels_sha256,
            "visible_rect": g.visible_rect,
            "compare_rect": compute_compare_rect(g.visible_rect, g.page_width, g.page_height),
            "has_holes": g.has_holes,
            "variants_requested": job.variants_requested,
            "completed_variants": variants_json.len(),
            "variants": variants_json,
            "auto_prompt_used": g.auto_prompt_used,
            "fooocus_inpaint_used": g.fooocus_inpaint_used,
            "effective_denoise": g.effective_denoise,
            "prep_mode": g.prep_mode,
            "context_crop_rect": g.context_crop_rect,
            "vpred_used": g.vpred_used,
            "lanpaint_used": g.lanpaint_used,
            "controlnet_used": g.controlnet_used,
            "loras_used": g.loras_used,
        }),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RedrawPreviewRequest {
    conversation_id: String,
    job_id: String,
    /// `"thumbnail"` | `"variant_full"` | `"base_full"` | `"original_full"` | `"mask_a"`
    view: String,
    #[serde(default)]
    variant_id: Option<String>,
    #[serde(default)]
    max_dim: Option<u32>,
}

/// `POST /ai/redraw/preview` — lazy on-demand PNG thumbnail or same-scale comparison crop
/// (Original / Clean Base B / Variant / Mask A) sharing exact `compare_rect` dimensions.
pub(crate) async fn preview(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    let req: RedrawPreviewRequest = parse_strict_body(&body)?;
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    let job = own_tab_session(&state, &h, &req.conversation_id, false, |s| {
        s.redraw
            .get_job(&req.job_id)
            .or_else(|| s.smart.get_gallery_item_job(&req.job_id))
            .ok_or_else(|| ActionError::msg(StatusCode::NOT_FOUND, "Задание ретуши не найдено"))
    })?;
    ensure_page_in_scope(&scope, &job.page)?;

    let view = req.view.trim().to_ascii_lowercase();
    let max_dim = match view.as_str() {
        "thumbnail" => Some(req.max_dim.unwrap_or(DEFAULT_THUMB_DIM).clamp(64, 512)),
        "variant_full" | "base_full" | "original_full" | "mask_a" => {
            req.max_dim.map(|d| d.clamp(128, MAX_PREVIEW_DIM))
        }
        _ => {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "Поддерживаются view: thumbnail, variant_full, base_full, original_full, mask_a",
            ));
        }
    };

    let (compare_rect, img) = {
        let g = job.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.phase == RedrawJobPhase::Stale || g.phase == RedrawJobPhase::Cancelled {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                g.stale_reason
                    .clone()
                    .unwrap_or_else(|| "Задание ретуши устарело или отменено".into()),
            ));
        }
        let cmp_rect = compute_compare_rect(g.visible_rect, g.page_width, g.page_height);
        let work_canvas = g.work_canvas_rgb.as_ref().ok_or_else(|| {
            ActionError::msg(
                StatusCode::CONFLICT,
                "Буфер основы освобождён — запустите расчёт повторно",
            )
        })?;
        let rendered = match view.as_str() {
            "original_full" => {
                let orig = g.original_rgb.as_ref().ok_or_else(|| {
                    ActionError::msg(StatusCode::CONFLICT, "Буфер оригинала недоступен")
                })?;
                crop_rgb_image(orig, cmp_rect)
            }
            "base_full" => crop_rgb_image(work_canvas, cmp_rect),
            "mask_a" => {
                let mut canvas = crop_rgb_image(work_canvas, cmp_rect);
                let vr = g.visible_rect;
                let vw = (vr[2] - vr[0]) as usize;
                let vh = (vr[3] - vr[1]) as usize;
                let ox = (vr[0] - cmp_rect[0]).max(0) as u32;
                let oy = (vr[1] - cmp_rect[1]).max(0) as u32;
                for y in 0..vh {
                    for x in 0..vw {
                        if g.mask_a_preview[y * vw + x] > 0 {
                            let is_edge = x == 0
                                || y == 0
                                || x + 1 == vw
                                || y + 1 == vh
                                || g.mask_a_preview[y * vw + (x - 1)] == 0
                                || g.mask_a_preview[y * vw + (x + 1)] == 0
                                || g.mask_a_preview[(y - 1) * vw + x] == 0
                                || g.mask_a_preview[(y + 1) * vw + x] == 0;
                            let px = canvas.get_pixel_mut(ox + x as u32, oy + y as u32);
                            if is_edge {
                                *px = Rgb([250, 204, 21]); // crisp yellow boundary of A
                            } else {
                                px[0] = ((px[0] as u16 * 55 + 239 * 45) / 100) as u8;
                                px[1] = ((px[1] as u16 * 55 + 68 * 45) / 100) as u8;
                                px[2] = ((px[2] as u16 * 55 + 68 * 45) / 100) as u8;
                            }
                        }
                    }
                }
                canvas
            }
            "thumbnail" | "variant_full" => {
                let wanted_vid = req.variant_id.as_deref().ok_or_else(|| {
                    ActionError::msg(StatusCode::BAD_REQUEST, "Укажите variant_id")
                })?;
                let v = g
                    .variants
                    .iter()
                    .find(|item| item.variant_id == wanted_vid)
                    .ok_or_else(|| {
                        ActionError::msg(StatusCode::NOT_FOUND, "Вариант ретуши не найден")
                    })?;
                let mut canvas = crop_rgb_image(work_canvas, cmp_rect);
                let vr = v.rect;
                let vw = (vr[2] - vr[0]) as usize;
                let vh = (vr[3] - vr[1]) as usize;
                let ox = (vr[0] - cmp_rect[0]).max(0) as u32;
                let oy = (vr[1] - cmp_rect[1]).max(0) as u32;
                for y in 0..vh {
                    for x in 0..vw {
                        let i = y * vw + x;
                        if v.mask_a[i] > 0 {
                            let o = i * 3;
                            canvas.put_pixel(
                                ox + x as u32,
                                oy + y as u32,
                                Rgb([v.patch_rgb[o], v.patch_rgb[o + 1], v.patch_rgb[o + 2]]),
                            );
                        }
                    }
                }
                canvas
            }
            _ => unreachable!(),
        };
        (cmp_rect, maybe_resize_rgb(rendered, max_dim))
    };

    let (w, h) = img.dimensions();
    let (data_url, byte_len) = encode_png_data_url(&img)
        .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "job_id": job.id,
            "view": view,
            "variant_id": req.variant_id,
            "compare_rect": compare_rect,
            "width": w,
            "height": h,
            "bytes": byte_len,
            "image_data_url": data_url,
        }),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RedrawCancelRequest {
    conversation_id: String,
    #[serde(default)]
    job_id: Option<String>,
}

/// `POST /ai/redraw/cancel` — cancels an active redraw job and/or discards unaccepted
/// candidates from tab memory with zero disk writes (X07/X12).
pub(crate) async fn cancel(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    let req: RedrawCancelRequest = parse_strict_body(&body)?;
    let discarded = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        if let Some(ref jid) = req.job_id {
            session.actions.revoke_redraw_job(jid);
            if let Some(job) = session.redraw.remove_job(jid) {
                job.cancel();
                Ok(1usize)
            } else {
                Ok(0usize)
            }
        } else {
            let n = session.redraw.jobs.len();
            session.redraw.clear();
            session.actions.revoke_redraw();
            Ok(n)
        }
    })?;

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "cancelled": true,
            "discarded_jobs": discarded,
            "disk_writes": 0,
        }),
    ))
}

/// RT-6.2: Applies user's "Restore Original" strokes strictly inside `variant.rect`, shrinking
/// `variant.mask_a` (`= 0`) and restoring exact pre-layer pixels from `work_canvas_rgb` into
/// `variant.patch_rgb`. Never adds pixels outside `A`, and rejects if 100% of `mask_a` is erased.
pub(crate) fn apply_restore_strokes_to_variant(
    variant: &mut RedrawVariantRecord,
    work_canvas: &RgbImage,
    strokes: &[super::actions::RestoreStrokeArg],
) -> Result<usize, String> {
    if strokes.is_empty() {
        return Ok(0);
    }
    let [rx0, ry0, rx1, ry1] = variant.rect;
    let rw = (rx1 - rx0).max(0) as usize;
    let rh = (ry1 - ry0).max(0) as usize;
    if rw == 0
        || rh == 0
        || variant.mask_a.len() != rw * rh
        || variant.patch_rgb.len() != rw * rh * 3
    {
        return Err("Некорректные буферы варианта для частичного возврата исходника".into());
    }
    let (pw, ph) = work_canvas.dimensions();
    let mut restored_px = 0usize;

    let mut mark_disk = |cx: f32, cy: f32, r: f32| {
        let r2 = r * r;
        let x0 = ((cx - r).floor() as i32).max(rx0).min(rx1);
        let x1 = ((cx + r).ceil() as i32 + 1).max(rx0).min(rx1);
        let y0 = ((cy - r).floor() as i32).max(ry0).min(ry1);
        let y1 = ((cy + r).ceil() as i32 + 1).max(ry0).min(ry1);
        for gy in y0..y1 {
            let dy = (gy as f32 + 0.5) - cy;
            let dy2 = dy * dy;
            let ly = (gy - ry0) as usize;
            for gx in x0..x1 {
                let dx = (gx as f32 + 0.5) - cx;
                if dx * dx + dy2 <= r2 {
                    let lx = (gx - rx0) as usize;
                    let idx = ly * rw + lx;
                    if variant.mask_a[idx] > 0 {
                        variant.mask_a[idx] = 0;
                        if (gx as u32) < pw && (gy as u32) < ph {
                            let p = work_canvas.get_pixel(gx as u32, gy as u32);
                            let o = idx * 3;
                            variant.patch_rgb[o] = p[0];
                            variant.patch_rgb[o + 1] = p[1];
                            variant.patch_rgb[o + 2] = p[2];
                        }
                        restored_px += 1;
                    }
                }
            }
        }
    };

    for st in strokes {
        let r = st.radius.clamp(1.0, 120.0);
        if st.points.is_empty() {
            continue;
        }
        mark_disk(st.points[0][0], st.points[0][1], r);
        for pair in st.points.windows(2) {
            let [x0, y0] = pair[0];
            let [x1, y1] = pair[1];
            let dist = (x1 - x0).hypot(y1 - y0);
            let step = (r * 0.35).max(1.0);
            let steps = (dist / step).ceil().clamp(1.0, 512.0) as usize;
            for k in 1..=steps {
                let t = k as f32 / steps as f32;
                mark_disk(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, r);
            }
        }
    }

    variant.mask_a_nonzero = variant.mask_a.iter().filter(|&&v| v > 0).count();
    if variant.mask_a_nonzero == 0 {
        return Err(
            "Вы стёрли весь вариант обратно к исходнику — нажмите «Отклонить» или сбросьте правки ластика"
                .into(),
        );
    }
    Ok(restored_px)
}

/// Builds a verified `RedrawCommitPayload` and MA-05 preview for `propose(apply_redraw_layer)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_apply_redraw_proposal(
    state: &AppState,
    session: &mut super::Session,
    folder: &str,
    lang: &str,
    allowed_pages: &[String],
    job_id: &str,
    variant_id: &str,
    page: &str,
    expected_revision: u64,
    mask_version: u64,
    reason: &str,
    restore_strokes: &[super::actions::RestoreStrokeArg],
) -> ActionResult<(Value, RedrawCommitPayload)> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    if !allowed_pages.is_empty() && !allowed_pages.iter().any(|p| p == page) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Страница выходит за пределы выбранной области чтения",
        ));
    }
    let (src_dir, out_dir) =
        chapter_book::paths(state, folder, lang).map_err(|(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        })?;

    let job = session
        .redraw
        .get_job(job_id)
        .or_else(|| session.smart.get_gallery_item_job(job_id))
        .ok_or_else(|| {
            ActionError::msg(
                StatusCode::NOT_FOUND,
                "Задание ретуши не найдено или было отменено",
            )
        })?;
    if job.folder != folder || job.lang != lang || job.page != page {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Задание ретуши относится к другой главе или странице",
        ));
    }
    if job.page_revision != expected_revision || job.mask_version != mask_version {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Ревизия страницы или версия маски не совпадают с рассчитанным вариантом",
        ));
    }

    let (_src_p, _dest_p, page_val, live_src_sha) =
        validate_live_page_state(&src_dir, &out_dir, page, expected_revision)?;
    if live_src_sha != job.source_sha256 {
        job.mark_stale("Исходный файл страницы изменился");
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Конфликт: исходный файл страницы изменился после расчёта варианта",
        ));
    }

    let (
        mut variant,
        clean_base_rgb,
        work_canvas_rgb,
        clean_base_sha,
        existing_clean_base,
        existing_layers,
        sfx_exclusions,
        algo_version,
        clean_state_hash,
    ) = {
        let g = job.inner.lock().unwrap_or_else(|e| e.into_inner());
        if g.phase != RedrawJobPhase::Done {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Задание ретуши ещё не завершено или устарело",
            ));
        }
        let v = g
            .variants
            .iter()
            .find(|x| x.variant_id == variant_id)
            .cloned()
            .ok_or_else(|| {
                ActionError::msg(StatusCode::NOT_FOUND, "Выбранный вариант ретуши не найден")
            })?;
        let cb_rgb = g.clean_base_rgb.clone().ok_or_else(|| {
            ActionError::msg(
                StatusCode::CONFLICT,
                "Буфер основы освобождён — пересчитайте варианты",
            )
        })?;
        let wc_rgb = g.work_canvas_rgb.clone().unwrap_or_else(|| cb_rgb.clone());
        (
            v,
            cb_rgb,
            wc_rgb,
            g.clean_base_pixels_sha256.clone(),
            g.existing_clean_base.clone(),
            g.existing_layers.clone(),
            g.sfx_exclusions.clone(),
            g.algo_version.clone(),
            g.clean_state_hash.clone(),
        )
    };

    if !restore_strokes.is_empty() {
        apply_restore_strokes_to_variant(&mut variant, &work_canvas_rgb, restore_strokes)
            .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e))?;
    }

    // Verify clean base and existing layers didn't change on disk since calculation
    if page_val.is_object() {
        let (live_cb, live_layers, _) = parse_page_layer_meta(&page_val)
            .map_err(|e| ActionError::msg(StatusCode::CONFLICT, e))?;
        if let Some(ref b) = live_cb {
            if b.pixels_sha256 != clean_base_sha {
                return Err(ActionError::msg(
                    StatusCode::CONFLICT,
                    "Конфликт: очищенная основа B была заменена после расчёта варианта",
                ));
            }
        }
        let live_ids: Vec<String> = live_layers.iter().map(|l| l.id.clone()).collect();
        let job_ids: Vec<String> = existing_layers.iter().map(|l| l.id.clone()).collect();
        if live_ids != job_ids {
            return Err(ActionError::msg(
                StatusCode::CONFLICT,
                "Конфликт: слои страницы изменились после расчёта варианта",
            ));
        }
    }

    // Check storage quota before proposing write (estimate upper bound of lossless PNGs).
    let est_bytes = (variant.patch_rgb.len() as u64)
        .saturating_add(variant.mask_a.len() as u64)
        .saturating_add(if existing_clean_base.is_none() {
            clean_base_rgb.as_raw().len() as u64
        } else {
            0
        });
    check_storage_quotas(&out_dir, est_bytes, None, None)
        .map_err(|e| ActionError::msg(StatusCode::PAYLOAD_TOO_LARGE, e))?;

    let payload = RedrawCommitPayload {
        folder: folder.to_string(),
        lang: lang.to_string(),
        page: page.to_string(),
        expected_revision,
        mask_version,
        source_sha256: job.source_sha256.clone(),
        clean_base_pixels_sha256: clean_base_sha,
        existing_layers,
        clean_base_rgb,
        sfx_exclusions,
        algo_version,
        clean_state_hash,
        variant: variant.clone(),
        expand_px: job.expand_px,
    };

    let preview = json!({
        "action": "apply_redraw_layer",
        "category": "mutate",
        "title": "Принять слой ретуши AI Redraw",
        "page": page,
        "expected_revision": expected_revision,
        "mask_version": mask_version,
        "job_id": job_id,
        "variant_id": variant_id,
        "rect": variant.rect,
        "mask_a_nonzero": variant.mask_a_nonzero,
        "changed_outside_a": variant.changed_outside_a,
        "executor": variant.executor.as_str(),
        "executor_ep": variant.executor_ep,
        "resolved_method": variant.resolved_method,
        "speculative_reconstruction": variant.speculative_reconstruction,
        "speculative_label": variant.speculative_label,
        "metrics": variant.metrics,
        "will_pin_clean_base": existing_clean_base.is_none(),
        "reason": if variant.speculative_reconstruction {
            if reason.trim().is_empty() {
                "Предположительная дорисовка (ручная проверка 18+)".to_string()
            } else {
                format!("Предположительная дорисовка · {}", reason.trim())
            }
        } else if reason.trim().is_empty() {
            "manual_redraw_fast".to_string()
        } else {
            reason.trim().to_string()
        },
        "write_bounds": {
            "max_pages": 1,
            "lossless_artifacts_dir": ".miko/redraw/",
            "source_original_modified": false,
            "clean_cache_modified": false,
        },
        "rollback_note": "Публикация создаст новую ревизию страницы; откат к предыдущей ревизии доступен через историю слоёв без модели.",
    });

    Ok((preview, payload))
}

/// Executes confirmed MA-11.4 publication through MA-10 (`redraw_store`) + `page_store::publish`.
pub(super) async fn commit_redraw_layer(
    state: Arc<AppState>,
    payload: RedrawCommitPayload,
    reason: String,
) -> ActionResult<Value> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    let (src_dir, out_dir) = chapter_book::paths(&state, &payload.folder, &payload.lang).map_err(
        |(code, Json(v))| {
            ActionError::msg(code, v["detail"].as_str().unwrap_or("Глава недоступна"))
        },
    )?;

    let st_clone = state.clone();
    let published = tokio::task::spawn_blocking(move || -> Result<Value, String> {
        let (src_p, dest_p, page_val, live_src_sha) =
            validate_live_page_state(&src_dir, &out_dir, &payload.page, payload.expected_revision)
                .map_err(|e| e.detail().to_owned())?;

        if live_src_sha != payload.source_sha256 {
            return Err("Конфликт: исходный файл страницы изменился перед публикацией слоя".into());
        }

        // Re-verify existing clean_base & predecessor layers under live manifest state
        let (live_cb, live_layers, live_sfx) = if page_val.is_object() {
            parse_page_layer_meta(&page_val)?
        } else {
            (None, Vec::new(), Vec::new())
        };
        if let Some(ref b) = live_cb {
            if b.pixels_sha256 != payload.clean_base_pixels_sha256 {
                return Err("Конфликт: очищенная основа B была заменена перед публикацией".into());
            }
        }
        let live_ids: Vec<String> = live_layers.iter().map(|l| l.id.clone()).collect();
        let exp_ids: Vec<String> = payload
            .existing_layers
            .iter()
            .map(|l| l.id.clone())
            .collect();
        if live_ids != exp_ids {
            return Err("Конфликт: список слоёв страницы изменился перед публикацией".into());
        }

        let vr = payload.variant.rect;
        let vw = (vr[2] - vr[0]) as u32;
        let vh = (vr[3] - vr[1]) as u32;
        let rect_u32 = [vr[0] as u32, vr[1] as u32, vr[2] as u32, vr[3] as u32];
        let patch_img = RgbImage::from_raw(vw, vh, payload.variant.patch_rgb.clone())
            .ok_or_else(|| "Некорректный буфер patch_rgb варианта".to_string())?;
        let mask_img = GrayImage::from_raw(vw, vh, payload.variant.mask_a.clone())
            .ok_or_else(|| "Некорректный буфер mask_a варианта".to_string())?;

        let mut pin_guard = PendingArtifactsGuard::new(&st_clone);

        // 1. Pin clean base B (reuses verified artifact if already pinned)
        let sfx_for_base = if !live_sfx.is_empty() {
            live_sfx.clone()
        } else {
            payload.sfx_exclusions.clone()
        };
        let sfx_hash = compute_sfx_exclusion_hash(&sfx_for_base);
        let (_, base_filename) = predict_clean_base_filename(
            &payload.source_sha256,
            &payload.clean_base_pixels_sha256,
            &sfx_hash,
        );
        pin_guard.pin(base_filename);

        let clean_base = if let Some(b) = live_cb {
            load_verified_clean_base(&out_dir, &b, Some(&live_src_sha))?;
            b
        } else {
            pin_clean_base(
                &out_dir,
                &src_p,
                &payload.clean_base_rgb,
                &sfx_for_base,
                &payload.algo_version,
                &payload.clean_state_hash,
            )?
        };

        // 2. Pin predicted layer filenames BEFORE staging to disk (GC race immunity, К20 п. 3)
        let pred_sha = compute_predecessor_chain_sha256(&clean_base.pixels_sha256, &live_layers);
        let px_sha = compute_rgb_pixels_sha256(patch_img.as_raw(), vw, vh);
        let m_sha = compute_l8_pixels_sha256(mask_img.as_raw(), vw, vh);
        let (_, px_file, m_file) = predict_layer_artifact_names(
            &clean_base.id,
            &pred_sha,
            rect_u32,
            &px_sha,
            &m_sha,
            payload.expected_revision,
        );
        pin_guard.pin(px_file);
        pin_guard.pin(m_file);

        let safe_params = json!({
            "executor": payload.variant.executor.as_str(),
            "executor_ep": payload.variant.executor_ep,
            "resolved_method": payload.variant.resolved_method,
            "variant_index": payload.variant.index,
            "expand_px": payload.expand_px,
            "context_pad_px": payload.variant.effective_context_pad_px,
            "generator_dilate_px": payload.variant.effective_generator_dilate_px,
            "feather_px": payload.variant.effective_feather_px,
            "mask_version": payload.mask_version,
            "transform": payload.variant.transform,
            "speculative_reconstruction": payload.variant.speculative_reconstruction,
            "speculative_label": payload.variant.speculative_label,
            "art_class": payload.variant.art_analysis.art_class.as_str(),
        });
        let reason_str = if payload.variant.speculative_reconstruction {
            if reason.trim().is_empty() {
                "Предположительная дорисовка (ручная проверка 18+)".to_string()
            } else if reason.contains("Предположительная дорисовка") {
                reason.trim().to_string()
            } else {
                format!("Предположительная дорисовка · {}", reason.trim())
            }
        } else if reason.trim().is_empty() {
            if payload.variant.resolved_method.starts_with("smart_") {
                "smart_redraw".to_string()
            } else {
                "manual_redraw_fast".to_string()
            }
        } else {
            reason.trim().to_string()
        };
        let is_smart_method = payload.variant.resolved_method.starts_with("smart_");

        let new_layer = stage_and_commit_layer(
            &out_dir,
            &NewLayerInput {
                base: &clean_base,
                basis_revision: payload.expected_revision,
                predecessors: &live_layers,
                rect: rect_u32,
                patch_rgb: &patch_img,
                mask_l8: &mask_img,
                method: &payload.variant.resolved_method,
                method_version: if is_smart_method {
                    "ma12-smart-v1"
                } else {
                    "ma11-fast-v1"
                },
                origin: if payload.variant.speculative_reconstruction {
                    "manual_redraw_speculative_18plus"
                } else if is_smart_method {
                    "smart_redraw"
                } else {
                    "manual_redraw_fast"
                },
                reason: &reason_str,
                params: &safe_params,
            },
        )?;

        // 3. Compose through unified R01 path (`prepare_page_canvas`) + text render + atomic publish
        let mut next_layers = live_layers;
        next_layers.push(new_layer.clone());
        let mut blocks: Vec<TextBlock> = if page_val.is_object() {
            serde_json::from_value(page_val["blocks"].clone()).unwrap_or_default()
        } else {
            Vec::new()
        };

        let next_meta = json!({
            "clean_base": clean_base,
            "redraw_layers": next_layers,
            "sfx_exclusions": sfx_for_base,
        });
        let orig_rgb = image::open(&src_p)
            .map_err(|e| format!("Ошибка декодирования оригинала: {e}"))?
            .to_rgb8();
        let cfg = st_clone
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.sfx_exclusions = sfx_for_base.clone();

        // Uses pinned clean_base + layers -> zero ONNX, exact one-shot composition!
        let prepared = prepare_page_canvas(
            &st_clone,
            "AI Redraw · публикация слоя",
            Some(&src_p),
            Some(&out_dir),
            Some(&next_meta),
            &orig_rgb,
            &blocks,
            clean_opts,
        )?;

        let uppercase = page_val["uppercase"].as_bool().unwrap_or(cfg.uppercase);
        let min_fs = page_val["min_font_size"]
            .as_i64()
            .unwrap_or(cfg.min_font_size as i64) as i32;
        let max_fs = page_val["max_font_size"]
            .as_i64()
            .unwrap_or(cfg.max_font_size as i64) as i32;
        let scale_pct = page_val["font_scale_pct"]
            .as_u64()
            .unwrap_or(cfg.font_scale_pct as u64) as u32;
        let overflow_mode = page_val["overflow_mode"]
            .as_str()
            .unwrap_or(&cfg.overflow_mode)
            .to_owned();
        let font = page_val["default_font"]
            .as_str()
            .unwrap_or(&cfg.default_font)
            .to_owned();
        let mut style_cfg = cfg.clone();
        style_cfg.default_font = font.clone();
        let typo_sig = json!({
            "font": font,
            "min": min_fs,
            "max": max_fs,
            "scale": scale_pct,
            "upper": uppercase,
            "ovf": overflow_mode,
        });

        let existing_sfx_layers = if page_val.is_object() {
            crate::redraw_store::parse_page_sfx_layers(&page_val)
        } else {
            Vec::new()
        };
        let (rr, _) = st_clone
            .renderer
            .render_page_with_sfx(
                &prepared.canvas,
                &mut blocks,
                &existing_sfx_layers,
                &RenderOptions {
                    min_font_size: min_fs,
                    max_font_size: max_fs,
                    font_scale_pct: scale_pct,
                    uppercase,
                    overflow_mode: overflow_mode.clone(),
                    default_font_path: style_cfg.resolve_default_font_path(&st_clone.base_dir),
                },
            )
            .map_err(|e| e.to_string())?;
        let rendered_rgb = rr.rendered;

        let mut page_data = store::page_data(&blocks);
        page_data["target_lang"] = json!(payload.lang);
        page_data["uppercase"] = json!(uppercase);
        page_data["min_font_size"] = json!(min_fs);
        page_data["max_font_size"] = json!(max_fs);
        page_data["font_scale_pct"] = json!(scale_pct);
        page_data["overflow_mode"] = json!(overflow_mode);
        page_data["default_font"] = json!(font);
        page_data["source_sha256"] = json!(prepared.source_sha256);
        page_data["composite_hash"] = json!(prepared.composite_hash);
        page_data["final_render_key"] =
            json!(crate::redraw_store::compute_final_render_key_with_sfx(
                &prepared.composite_hash,
                &blocks,
                &typo_sig,
                &sfx_for_base,
                &existing_sfx_layers,
            ));
        page_data["clean_base"] = next_meta["clean_base"].clone();
        page_data["redraw_layers"] = next_meta["redraw_layers"].clone();
        page_data["sfx_exclusions"] = next_meta["sfx_exclusions"].clone();
        if !existing_sfx_layers.is_empty() {
            page_data["sfx_layers"] = json!(existing_sfx_layers);
        }

        let source_stamp = store::stamp(&src_p);
        let encoded = store::encode(&dest_p, &rendered_rgb)?;
        let version = store::publish(
            &src_p,
            &dest_p,
            payload.expected_revision,
            &source_stamp,
            page_data,
            &encoded,
        )?;
        store::mirror(&st_clone, &src_p, &payload.lang, &source_stamp, &blocks);
        if st_clone.persist_config {
            crate::compat::append_log_to_disk(
                &st_clone.base_dir,
                &format!(
                    "[Redraw] APPLY page={} rev={}->{} layer={} method={} ep={} rect={:?}",
                    payload.page,
                    payload.expected_revision,
                    version["revision"].as_u64().unwrap_or(0),
                    new_layer.id,
                    payload.variant.resolved_method,
                    payload.variant.executor_ep,
                    rect_u32
                ),
            );
        }
        let _ = file_stamp_ns(&src_p);
        let preview = encode_rgb_to_data_url(&rendered_rgb, "png").ok();

        Ok(json!({
            "status": "ok",
            "page": payload.page,
            "previous_revision": payload.expected_revision,
            "revision": version["revision"],
            "version": version,
            "layer_id": new_layer.id,
            "layer": new_layer,
            "used_pinned_base": prepared.used_pinned_base,
            "layers_applied": prepared.layers_applied,
            "changed_outside_a": payload.variant.changed_outside_a,
            "blocks": blocks,
            "preview_data_url": preview,
        }))
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| {
        let code = if e.starts_with("Конфликт") {
            StatusCode::CONFLICT
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        ActionError::msg(code, e)
    })?;

    Ok(published)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_occlusions_need_no_checkboxes_and_bars_need_an_explicit_mask() {
        let mut req: RedrawStartRequest = serde_json::from_value(json!({
            "conversation_id": "test", "page": "grid.png",
            "expected_revision": 1, "mask_version": 1,
            "strokes": [{"tool": "brush", "radius": 3, "points": [[8, 8], [42, 8]]}]
        }))
        .unwrap();
        assert!(!req.validate_occlusion(None).unwrap());
        // Manual single-page occlusion works directly without bureaucratic checkboxes (Rule 26)
        assert!(req
            .validate_occlusion(Some(RedrawCandidateKind::CensorBar))
            .unwrap());
        req.occluded_region = true;
        assert!(req.validate_occlusion(None).unwrap());
        req.occluded_region = false;
        // Bars-only mode still strictly requires an explicit pixel mask (never falls back to strokes)
        req.bars_only = true;
        assert!(req.validate_occlusion(None).is_err());
        req.explicit_mask_rect = Some([2, 2, 42, 8]);
        assert!(req.validate_occlusion(None).is_err());
        req.strokes.clear();
        req.explicit_mask_b64 = Some(BASE64.encode([255; 40 * 6]));
        assert!(req.validate_occlusion(None).unwrap());
        req.explicit_mask_b64 = None;
        req.explicit_mask_runs = Some(vec![[0, 40 * 6]]);
        assert!(req.validate_occlusion(None).unwrap());
    }

    #[test]
    fn sparse_mask_decodes_like_base64_with_nonzero_origin_and_row_crossing() {
        let rect = Some([4, 5, 8, 8]);
        let pixels = [255, 255, 0, 255, 255, 255, 0, 0, 0, 255, 255, 255];
        let b64 = BASE64.encode(pixels);
        let runs = [[0, 2], [3, 3], [9, 3]];
        for input in [
            validate_mask_with_runs((10, 10), &[], rect, Some(&b64), None),
            validate_mask_with_runs((10, 10), &[], rect, None, Some(&runs)),
        ] {
            let mask = preview_redraw_mask_a(10, 10, &input.unwrap(), 0, None).unwrap();
            assert_eq!(Some(mask.visible_rect), rect);
            assert_eq!(mask.mask_a, pixels);
        }
    }

    #[test]
    fn sparse_mask_rejects_invalid_ranges_oversize_and_mixed_sources() {
        let rect = Some([0, 0, 4, 3]);
        let decode = |r, runs: &[[u32; 2]]| {
            validate_mask_with_runs((4096, 4096), &[], r, None, Some(runs))
        };
        let invalid: &[&[[u32; 2]]] = &[
            &[],
            &[[0, 0]],
            &[[11, 2]],
            &[[u32::MAX, 2]],
            &[[5, 2], [2, 1]],
            &[[1, 5], [5, 1]],
        ];
        for runs in invalid {
            assert!(decode(rect, runs).is_err());
        }
        let runs = [[0, 1]];
        assert!(decode(None, &runs).is_err());
        assert!(decode(Some([-1, 0, 4, 3]), &runs).is_err());
        assert!(decode(Some([4095, 0, 4097, 2]), &runs).is_err());
        assert!(decode(Some([0, 0, 2049, 2048]), &runs).is_err());
        let many: Vec<_> = (0..=MAX_MASK_RUNS as u32).map(|i| [i * 2, 1]).collect();
        assert!(decode(Some([0, 0, 256, 256]), &many).is_err());
        let b64 = BASE64.encode([255; 12]);
        let stroke = RedrawStrokeInput {
            tool: "brush".into(),
            radius: 1,
            points: vec![[0, 0]],
        };
        assert!(validate_mask_with_runs((4, 3), &[], rect, Some(&b64), Some(&runs)).is_err());
        assert!(validate_mask_with_runs((4, 3), &[stroke], rect, None, Some(&runs)).is_err());
    }

    #[test]
    fn reject_dense_square_but_allow_a_tight_bar_and_separated_bars() {
        let invalid = [i32::MIN, 0, i32::MAX, 300];
        assert!(validate_mask_input(&[], Some(invalid), Some("AA==")).is_err());
        assert!(dense_bar_selection(300, 300, 90_000));
        assert!(dense_bar_selection(300, 300, 72_000));
        assert!(!dense_bar_selection(48, 20, 960));
        assert!(!dense_bar_selection(200, 12, 2400));
        assert!(!dense_bar_selection(12, 200, 2400));
        assert!(!dense_bar_selection(300, 300, 300 * 8 * 4));
    }

    #[test]
    fn rt6_restore_strokes_shrink_mask_a_and_restore_work_canvas_pixels() {
        use image::Rgb;
        use miko_cleaner::{
            ArtClass, ArtRingAnalysis, R035Metrics, RedrawExecutor, RedrawTransform,
        };
        let work_canvas = RgbImage::from_pixel(100, 100, Rgb([210, 200, 190]));
        let rw = 40usize;
        let rh = 20usize;
        let mut variant = RedrawVariantRecord {
            variant_id: "v1".into(),
            index: 0,
            rect: [20, 30, 60, 50],
            patch_rgb: vec![40u8; rw * rh * 3],
            mask_a: vec![255u8; rw * rh],
            mask_a_nonzero: rw * rh,
            mask_g_nonzero: rw * rh,
            executor: RedrawExecutor::AnimeLama,
            executor_ep: "CPU".into(),
            resolved_method: "fast_auto".into(),
            fallback_reason: None,
            transform: RedrawTransform {
                page_width: 100,
                page_height: 100,
                visible_rect: [20, 30, 60, 50],
                context_rect: [0, 10, 80, 70],
                padding: [0, 0, 0, 0],
                scale_x: 1.0,
                scale_y: 1.0,
            },
            effective_context_pad_px: 20,
            effective_generator_dilate_px: 0,
            effective_feather_px: 0,
            changed_outside_a: 0,
            art_analysis: ArtRingAnalysis {
                art_class: ArtClass::Flat,
                ring_lum_mean: 200.0,
                ring_lum_std: 0.0,
                ring_grad_energy: 0.0,
                dominant_period_x: None,
                dominant_period_y: None,
                periodic_score: 0.0,
                boundary_endpoints: 0,
                explanation_ru: String::new(),
            },
            auto_decision: None,
            metrics: R035Metrics {
                changed_outside_a: 0,
                boundary_stroke_breaks: 0,
                boundary_endpoints_total: 0,
                line_continuity_score: None,
                seam_ring_lum_diff: 0.0,
                seam_ring_grad_energy_diff: 0.0,
                texture_period_px: None,
                texture_phase_match: None,
                residual_ink_ratio: 0.0,
                art_class: ArtClass::Flat,
                doubtful_result: false,
                doubtful_reason: None,
            },
            speculative_reconstruction: false,
            speculative_label: None,
            elapsed_ms: 10,
        };

        // Erase left half (around x=25, y=40, radius=6) back to work_canvas
        let stroke = super::super::actions::RestoreStrokeArg {
            radius: 6.0,
            points: vec![[25.0, 40.0]],
        };
        let restored =
            apply_restore_strokes_to_variant(&mut variant, &work_canvas, &[stroke]).unwrap();
        assert!(restored > 80, "expected disk pixels restored, got {restored}");
        assert_eq!(variant.mask_a[10 * rw + 5], 0, "erased center pixel cleared from mask_a");
        assert_eq!(
            &variant.patch_rgb[(10 * rw + 5) * 3..(10 * rw + 5) * 3 + 3],
            &[210, 200, 190],
            "erased pixel restored from work_canvas"
        );
        // Untouched right side stays masked & keeps generated value [40, 40, 40]
        assert_eq!(variant.mask_a[10 * rw + 35], 255);
        assert_eq!(
            &variant.patch_rgb[(10 * rw + 35) * 3..(10 * rw + 35) * 3 + 3],
            &[40, 40, 40]
        );

        // Erasing 100% of the variant returns Err so empty layer is never committed
        let full_wipe = super::super::actions::RestoreStrokeArg {
            radius: 60.0,
            points: vec![[40.0, 40.0]],
        };
        assert!(apply_restore_strokes_to_variant(&mut variant, &work_canvas, &[full_wipe]).is_err());
    }
}
