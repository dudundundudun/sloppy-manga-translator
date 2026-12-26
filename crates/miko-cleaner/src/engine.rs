use crate::cache::compute_clean_state_hash_v2;
use crate::cv::{
    blend_candidate_strict_a, compute_rgb_median_and_std, connected_components, dilate_ellipse,
    distance_transform_l2, draw_circle, draw_polyline, erode_ellipse, fill_polygon,
    hermite_wall_bridge, inpaint_laplace_sor, rasterize_explicit_mask_a, rasterize_redraw_mask_a,
    RedrawMaskRaster,
};
use crate::disk_cache::CleanDiskCache;
use crate::lama::AnimeLamaInpainter;
use crate::segmenter::NeuralStrokeSegmenter;
use crate::smart::{
    analyze_art_ring, choose_smart_auto_profile, compute_r035_metrics, run_smart_inpaint,
    ArtRingAnalysis, LocalMethodProfile, R035Metrics, SmartAutoDecision, SmartMode,
};
use image::RgbImage;
use miko_core::{clip_polygon_to_rect, is_translation_effectively_unchanged, TextBlock};
use miko_ort::OrtError;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;
use thiserror::Error;

pub const CLEAN_ALGO_VERSION: &str = "rust_lama_v6";

#[derive(Debug, Error)]
pub enum CleanerError {
    #[error("Ошибка ORT при сегментации текста: {0}")]
    Ort(#[from] OrtError),
    #[error("Ошибка дискового кэша WebP: {0}")]
    Io(#[from] std::io::Error),
    #[error("Пустая разрешённая маска A — выделите непустую область кистью")]
    EmptyMask,
    #[error("Некорректные параметры расчёта кандидата: {0}")]
    InvalidInput(String),
}

/// Метод локального расчёта кандидата ретуши (MA-11 Fast + MA-12 Smart).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedrawMethod {
    /// Быстрый автовыбор: Anime-LaMa (ONNX), либо честный откат на CV Laplace SOR.
    FastAuto,
    /// Принудительно Anime-LaMa ONNX (ошибка, если модель недоступна).
    FastLama,
    /// Принудительно алгоритмический CV Laplace SOR без нейросетей.
    FastCv,
    /// MA-12.2: Объяснимый Авто среди проверенных локальных профилей (без Artist).
    SmartAuto,
    /// MA-12.2: «Убрать надпись» — локальное удаление надписи с сохранением контуров и фона.
    SmartRemoveText,
    /// MA-12.2: «Восстановить фон» — выравнивание фона, скринтона и штриховки по фазе/периоду.
    SmartRestoreBg,
    /// MA-12.2: «Продолжить линии» — поиск касательных вне A и соединение непротиворечивых пар.
    SmartContinueLines,
    /// MA-12.2: «Реконструировать закрытую область» — только явно подтверждённые области 18+ с пометкой гипотезы.
    SmartReconstructOccluded,
    /// MA-15.1: Генеративный режим Artist поверх проверенного локального графа ComfyUI (`sdxl_inpaint_v1`).
    Artist,
}

impl RedrawMethod {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::FastAuto => "fast_auto",
            Self::FastLama => "fast_lama",
            Self::FastCv => "fast_cv",
            Self::SmartAuto => "smart_auto",
            Self::SmartRemoveText => "smart_remove_text",
            Self::SmartRestoreBg => "smart_restore_bg",
            Self::SmartContinueLines => "smart_continue_lines",
            Self::SmartReconstructOccluded => "smart_reconstruct_occluded",
            Self::Artist => "artist",
        }
    }

    pub fn is_artist(&self) -> bool {
        matches!(self, Self::Artist)
    }

    pub fn is_smart(&self) -> bool {
        matches!(
            self,
            Self::SmartAuto
                | Self::SmartRemoveText
                | Self::SmartRestoreBg
                | Self::SmartContinueLines
                | Self::SmartReconstructOccluded
        )
    }

    pub fn is_restricted_occluded(&self) -> bool {
        matches!(self, Self::SmartReconstructOccluded)
    }

    pub fn smart_mode(&self) -> Option<SmartMode> {
        match self {
            Self::SmartRemoveText => Some(SmartMode::RemoveText),
            Self::SmartRestoreBg => Some(SmartMode::RestoreBg),
            Self::SmartContinueLines => Some(SmartMode::ContinueLines),
            Self::SmartReconstructOccluded => Some(SmartMode::ReconstructOccluded),
            _ => None,
        }
    }
}

/// Фактический исполнитель, рассчитавший пиксели кандидата.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RedrawExecutor {
    AnimeLama,
    CvLaplace,
    SmartLocal,
    SmartHybridLama,
    ArtistComfyUi,
}

impl RedrawExecutor {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::AnimeLama => "anime_lama",
            Self::CvLaplace => "cv_laplace",
            Self::SmartLocal => "smart_local",
            Self::SmartHybridLama => "smart_hybrid_lama",
            Self::ArtistComfyUi => "artist_comfyui",
        }
    }
}

/// Один векторный мазок ручной маски AI Redraw в координатах оригинала.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedrawStrokeInput {
    pub tool: String,
    pub radius: i32,
    pub points: Vec<[i32; 2]>,
}

/// Входное описание маски `A` (мазки редактора или готовый растр `L8`).
#[derive(Debug, Clone)]
pub enum RedrawMaskInput {
    Strokes(Vec<RedrawStrokeInput>),
    ExplicitMask { rect: [i32; 4], mask_a: Vec<u8> },
}

/// Предпросмотр видимой разрешённой маски `A` до запуска генерации.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedrawMaskPreview {
    pub visible_rect: [i32; 4],
    pub mask_a: Vec<u8>,
    pub nonzero_a: usize,
    pub has_holes: bool,
}

/// Обратное преобразование R03 между координатами страницы и контекстным окном генератора.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RedrawTransform {
    pub page_width: u32,
    pub page_height: u32,
    pub visible_rect: [i32; 4],
    pub context_rect: [i32; 4],
    pub padding: [i32; 4],
    pub scale_x: f64,
    pub scale_y: f64,
}

/// Запрос расчёта одного кандидата ретуши без публикации на диск (MA-11.2 / MA-12.2).
#[derive(Debug, Clone)]
pub struct RedrawCandidateRequest {
    pub page: String,
    pub page_revision: u64,
    pub base_pixels_sha256: String,
    pub requested_rect: Option<[i32; 4]>,
    pub mask_version: u64,
    pub mask: RedrawMaskInput,
    pub expand_px: u8,
    pub context_pad_px: u16,
    pub generator_dilate_px: u8,
    pub feather_px: u8,
    pub method: RedrawMethod,
    pub variant_index: u8,
    pub shrink_cuda_arena: bool,
    /// MA-12.5: Saved verified local profiles consulted by `SmartAuto`.
    pub verified_profiles: Vec<LocalMethodProfile>,
    /// MA-12.2: Mandatory explicit user confirmation for occluded/bar/mosaic speculative reconstruction.
    pub speculative_confirmed: bool,
}

/// Результат расчёта кандидата ретуши на независимом буфере (без записи на диск).
#[derive(Debug, Clone)]
pub struct RedrawCandidateResult {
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

fn rasterize_redraw_input(
    page_w: u32,
    page_h: u32,
    mask: &RedrawMaskInput,
    expand_px: u8,
    requested_rect: Option<[i32; 4]>,
) -> Result<RedrawMaskRaster, CleanerError> {
    if page_w == 0 || page_h == 0 {
        return Err(CleanerError::InvalidInput(
            "Нулевой размер изображения основы".into(),
        ));
    }
    let pw = page_w as i32;
    let ph = page_h as i32;
    if let Some(rr) = requested_rect {
        if rr[0] < 0 || rr[1] < 0 || rr[2] <= rr[0] || rr[3] <= rr[1] || rr[2] > pw || rr[3] > ph {
            return Err(CleanerError::InvalidInput(format!(
                "Прямоугольник области {rr:?} выходит за границы страницы {pw}×{ph}"
            )));
        }
    }
    let exp = (expand_px as usize).min(32);
    let raster = match mask {
        RedrawMaskInput::Strokes(strokes) => {
            if strokes.is_empty() {
                return Err(CleanerError::EmptyMask);
            }
            let refs: Vec<(&str, i32, &[[i32; 2]])> = strokes
                .iter()
                .map(|s| (s.tool.as_str(), s.radius, s.points.as_slice()))
                .collect();
            rasterize_redraw_mask_a(page_w as usize, page_h as usize, &refs, exp, requested_rect)
        }
        RedrawMaskInput::ExplicitMask { rect, mask_a } => {
            let Some(mut r) =
                rasterize_explicit_mask_a(page_w as usize, page_h as usize, *rect, mask_a, exp)
            else {
                return Err(CleanerError::EmptyMask);
            };
            if let Some(rr) = requested_rect {
                let vw = (r.visible_rect[2] - r.visible_rect[0]) as usize;
                let vh = (r.visible_rect[3] - r.visible_rect[1]) as usize;
                let mut clipped = vec![0u8; vw * vh];
                let mut any = false;
                for y in 0..vh {
                    let py = r.visible_rect[1] + y as i32;
                    if py < rr[1] || py >= rr[3] {
                        continue;
                    }
                    for x in 0..vw {
                        let px = r.visible_rect[0] + x as i32;
                        if px >= rr[0] && px < rr[2] && r.mask_a[y * vw + x] > 0 {
                            clipped[y * vw + x] = 255;
                            any = true;
                        }
                    }
                }
                if !any {
                    return Err(CleanerError::EmptyMask);
                }
                r = rasterize_explicit_mask_a(
                    page_w as usize,
                    page_h as usize,
                    r.visible_rect,
                    &clipped,
                    0,
                )
                .ok_or(CleanerError::EmptyMask)?;
            }
            Some(r)
        }
    };
    raster.ok_or(CleanerError::EmptyMask)
}

/// Строит видимую разрешённую маску `A` до запуска генератора (для показа пользователю).
pub fn preview_redraw_mask_a(
    page_w: u32,
    page_h: u32,
    mask: &RedrawMaskInput,
    expand_px: u8,
    requested_rect: Option<[i32; 4]>,
) -> Result<RedrawMaskPreview, CleanerError> {
    let r = rasterize_redraw_input(page_w, page_h, mask, expand_px, requested_rect)?;
    Ok(RedrawMaskPreview {
        visible_rect: r.visible_rect,
        mask_a: r.mask_a,
        nonzero_a: r.nonzero_a,
        has_holes: r.has_holes,
    })
}

#[derive(Debug, Clone)]
pub struct CleanOptions {
    pub dilate_size: u8,
    pub pipeline_mode: String,
    pub use_neural_segmenter: bool,
    pub use_cache: bool,
    pub neural_conf: f32,
    pub skip_untranslated: bool,
    /// Сжать CUDA-арену памяти (`memory.enable_memory_arena_shrinkage`) на завершающем
    /// прогоне этой страницы (используется на последней странице фазы и в одиночных правках).
    pub shrink_cuda_arena: bool,
    /// MA-10.2: SHA-256 байтов оригинального файла для ключей RAM/дискового кэша очистки.
    pub source_sha256: Option<String>,
    /// MA-10.2: Защищённые от очистки прямоугольники SFX (`[x0, y0, x1, y1]`).
    pub sfx_exclusions: Vec<miko_core::SfxExclusionRect>,
}

impl Default for CleanOptions {
    fn default() -> Self {
        Self {
            dilate_size: 9,
            pipeline_mode: "balanced".to_string(),
            use_neural_segmenter: true,
            use_cache: true,
            neural_conf: 0.25,
            skip_untranslated: false,
            shrink_cuda_arena: false,
            source_sha256: None,
            sfx_exclusions: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CleanTimings {
    pub ep: String,
    pub seg_ms: u128,
    pub mask_ms: u128,
    pub inpaint_ms: u128,
    pub total_ms: u128,
    pub cache_hit: bool,
}

pub struct CleanPageResult {
    pub cleaned: std::sync::Arc<RgbImage>,
    pub mask_nonzero: usize,
    pub blocks_cleaned: usize,
    pub timings: CleanTimings,
}

pub struct RustCleanerEngine {
    pub warnings: Vec<String>,
    lama_failed: bool,
    segmenter: Option<NeuralStrokeSegmenter>,
    lama: Option<AnimeLamaInpainter>,
    cache: CleanDiskCache,
    model_stamp: String,
    pub ep: String,
}

#[inline]
fn rgb_lum(r: u8, g: u8, b: u8) -> u8 {
    (((77u32 * r as u32) + (150u32 * g as u32) + (29u32 * b as u32)) >> 8) as u8
}

#[inline]
fn rgb_chroma(r: u8, g: u8, b: u8) -> u8 {
    r.max(g).max(b) - r.min(g).min(b)
}

#[inline]
fn rgb_l1_dist(r: u8, g: u8, b: u8, bg: [u8; 3]) -> i32 {
    (r as i32 - bg[0] as i32).abs()
        + (g as i32 - bg[1] as i32).abs()
        + (b as i32 - bg[2] as i32).abs()
}

fn is_block_skipped(blk: &TextBlock, skip_untranslated: bool) -> bool {
    if blk.is_deleted
        || (blk.translated_text.trim().is_empty() && blk.original_text.trim().is_empty())
    {
        return true;
    }
    let has_strokes = blk
        .custom_mask_strokes
        .as_ref()
        .is_some_and(|s| !s.is_empty());
    if !has_strokes && is_translation_effectively_unchanged(blk) {
        return true;
    }
    if skip_untranslated && blk.translated_text.trim().is_empty() && !has_strokes {
        return true;
    }
    false
}

fn effective_clean_bbox(blk: &TextBlock) -> [i32; 4] {
    let mut cb = blk.clean_bbox.unwrap_or(blk.bbox);
    if !blk.clean_bbox_modified {
        if let Some(tb) = blk.text_bbox {
            if (tb[2] - tb[0]) >= 8 && (tb[3] - tb[1]) >= 8 {
                cb[0] = cb[0].min(tb[0]);
                cb[1] = cb[1].min(tb[1]);
                cb[2] = cb[2].max(tb[2]);
                cb[3] = cb[3].max(tb[3]);
            }
        }
    }
    cb
}

fn clipped_block_polygon(blk: &TextBlock, img_w: i32, img_h: i32) -> Option<Vec<[i32; 2]>> {
    if blk.is_free_text || blk.clean_bbox_modified {
        return None;
    }
    let poly = blk.bubble_polygon.as_ref()?;
    if poly.len() < 3 {
        return None;
    }
    let eb = effective_clean_bbox(blk);
    let clip_rect = [
        (eb[0] - 8).clamp(0, (img_w - 1).max(0)),
        (eb[1] - 8).clamp(0, (img_h - 1).max(0)),
        (eb[2] + 8).clamp(1, img_w.max(1)),
        (eb[3] + 8).clamp(1, img_h.max(1)),
    ];
    let clipped = clip_polygon_to_rect(poly, clip_rect);
    if clipped.len() >= 3 {
        Some(clipped)
    } else {
        None
    }
}

fn block_crop_rect(
    blk: &TextBlock,
    clipped_poly: Option<&[[i32; 2]]>,
    img_w: i32,
    img_h: i32,
    pad: i32,
) -> [i32; 4] {
    let mut b = effective_clean_bbox(blk);
    if let Some(tb) = blk.text_bbox {
        b[0] = b[0].min(tb[0]);
        b[1] = b[1].min(tb[1]);
        b[2] = b[2].max(tb[2]);
        b[3] = b[3].max(tb[3]);
    }
    if let Some(poly) = clipped_poly {
        for &[px, py] in poly {
            b[0] = b[0].min(px);
            b[1] = b[1].min(py);
            b[2] = b[2].max(px);
            b[3] = b[3].max(py);
        }
    }
    let x1 = (b[0] - pad).clamp(0, (img_w - 1).max(0));
    let y1 = (b[1] - pad).clamp(0, (img_h - 1).max(0));
    let x2 = (b[2] + pad).clamp(x1 + 1, img_w.max(1));
    let y2 = (b[3] + pad).clamp(y1 + 1, img_h.max(1));
    [x1, y1, x2, y2]
}

fn copy_crop_rgb(img: &RgbImage, rect: [i32; 4]) -> Vec<u8> {
    let iw = img.width() as usize;
    let raw = img.as_raw();
    let x0 = rect[0] as usize;
    let y0 = rect[1] as usize;
    let cw = (rect[2] - rect[0]) as usize;
    let ch = (rect[3] - rect[1]) as usize;
    let mut out = Vec::with_capacity(cw * ch * 3);
    for ry in 0..ch {
        let src_start = ((y0 + ry) * iw + x0) * 3;
        out.extend_from_slice(&raw[src_start..src_start + cw * 3]);
    }
    out
}

fn copy_crop_u8(plane: &[u8], full_w: usize, rect: [i32; 4]) -> Vec<u8> {
    let x0 = rect[0] as usize;
    let y0 = rect[1] as usize;
    let cw = (rect[2] - rect[0]) as usize;
    let ch = (rect[3] - rect[1]) as usize;
    let mut out = Vec::with_capacity(cw * ch);
    for ry in 0..ch {
        let src_start = (y0 + ry) * full_w + x0;
        out.extend_from_slice(&plane[src_start..src_start + cw]);
    }
    out
}

/// Вычисляет перцентиль `pct` (`0..=100`) яркости по пикселям, где `selector > 0`.
fn selector_lum_percentile(crop_rgb: &[u8], selector: &[u8], pct: usize) -> Option<u8> {
    let mut hist = [0u32; 256];
    let mut total = 0u32;
    for (i, &sel) in selector.iter().enumerate() {
        if sel == 0 {
            continue;
        }
        let lum = rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
        hist[lum as usize] += 1;
        total += 1;
    }
    if total == 0 {
        return None;
    }
    let target = ((total as u64 * pct.min(100) as u64) / 100).max(1) as u32;
    let mut acc = 0u32;
    for (val, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc >= target {
            return Some(val as u8);
        }
    }
    Some(255)
}

/// Строит попиксельно точную маску внутренней полости баббла (`true_cavity`),
/// отсекая внешние ложбинки сдвоенных бабблов (`011.webp`), чёрные контуры и волосы (`004.webp`, `005.webp`),
/// но доращивая усечённые хвосты (`002.webp`) и белые перешейки строго до реальной тёмной стенки.
fn build_effective_poly_mask(
    crop_rgb: &[u8],
    cw: usize,
    ch: usize,
    x0: i32,
    y0: i32,
    blk: &TextBlock,
    local_poly: &[[i32; 2]],
) -> Vec<u8> {
    let raw_poly_mask = fill_polygon(local_poly, cw, ch);
    let n = cw * ch;
    if n == 0 {
        return raw_poly_mask;
    }

    let mut eb = effective_clean_bbox(blk);
    if let Some(tb) = blk.text_bbox {
        eb[0] = eb[0].min(tb[0]);
        eb[1] = eb[1].min(tb[1]);
        eb[2] = eb[2].max(tb[2]);
        eb[3] = eb[3].max(tb[3]);
    }
    let bx1 = (eb[0] - x0 - 2).clamp(0, cw as i32) as usize;
    let by1 = (eb[1] - y0 - 2).clamp(0, ch as i32) as usize;
    let bx2 = (eb[2] - x0 + 2).clamp(bx1 as i32, cw as i32) as usize;
    let by2 = (eb[3] - y0 + 2).clamp(by1 as i32, ch as i32) as usize;
    if bx2 <= bx1 + 6 || by2 <= by1 + 6 {
        return raw_poly_mask;
    }

    let seed_eroded = erode_ellipse(&raw_poly_mask, cw, ch, 4);
    let seed_ref = if seed_eroded.iter().any(|&v| v > 0) {
        &seed_eroded
    } else {
        &raw_poly_mask
    };
    let Some(p80_lum) = selector_lum_percentile(crop_rgb, seed_ref, 80) else {
        return raw_poly_mask;
    };
    // Для тёмных/инверсных бабблов оставляем геометрический полигон без светлого flood-fill
    if p80_lum < 195 {
        return raw_poly_mask;
    }

    let mut bright_sel = vec![0u8; n];
    for (i, &s) in seed_ref.iter().enumerate() {
        if s > 0 {
            let lum = rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
            if lum >= p80_lum.saturating_sub(24) {
                bright_sel[i] = 255;
            }
        }
    }
    let (mut bg_rgb, _) =
        compute_rgb_median_and_std(crop_rgb, &bright_sel).unwrap_or(([255, 255, 255], 0.0));
    if bg_rgb[0] >= 240 && bg_rgb[1] >= 240 && bg_rgb[2] >= 240 {
        bg_rgb = [255, 255, 255];
    }
    let lum_floor = p80_lum.saturating_sub(42).max(192);

    // Разрешённая зона поиска полости: полигон (+2px) ∪ effective_clean_bbox
    let poly_dil2 = dilate_ellipse(&raw_poly_mask, cw, ch, 2);
    let mut allow_zone = vec![false; n];
    for ry in 0..ch {
        let row = ry * cw;
        let in_eb_y = ry >= by1 && ry < by2;
        for rx in 0..cw {
            let i = row + rx;
            if poly_dil2[i] > 0 || (in_eb_y && rx >= bx1 && rx < bx2) {
                allow_zone[i] = true;
            }
        }
    }

    let mut walkable = vec![false; n];
    for i in 0..n {
        if !allow_zone[i] {
            continue;
        }
        let r = crop_rgb[i * 3];
        let g = crop_rgb[i * 3 + 1];
        let b = crop_rgb[i * 3 + 2];
        let lum = rgb_lum(r, g, b);
        if lum >= lum_floor && rgb_l1_dist(r, g, b, bg_rgb) <= 56 {
            walkable[i] = true;
        }
    }

    // Стартуем BFS строго из центрального ядра текстового бокса / глубокой эрозии полигона,
    // чтобы никогда не засеять внешнюю ложбинку сдвоенного баббла (011.webp) снаружи чёрной стенки!
    let anchor = blk.text_bbox.unwrap_or(eb);
    let ax1 = (anchor[0] - x0).clamp(0, cw as i32) as usize;
    let ay1 = (anchor[1] - y0).clamp(0, ch as i32) as usize;
    let ax2 = (anchor[2] - x0).clamp(ax1 as i32, cw as i32) as usize;
    let ay2 = (anchor[3] - y0).clamp(ay1 as i32, ch as i32) as usize;
    let pad_ax = ((ax2 - ax1) / 6).min(14);
    let pad_ay = ((ay2 - ay1) / 6).min(14);
    let sx1 = (ax1 + pad_ax).min(ax2.saturating_sub(1));
    let sy1 = (ay1 + pad_ay).min(ay2.saturating_sub(1));
    let sx2 = ax2.saturating_sub(pad_ax).max(sx1 + 1);
    let sy2 = ay2.saturating_sub(pad_ay).max(sy1 + 1);

    let mut cav_flood = vec![0u8; n];
    let mut q: VecDeque<(usize, usize)> = VecDeque::new();
    for ry in sy1..sy2 {
        let row = ry * cw;
        for rx in sx1..sx2 {
            let i = row + rx;
            if walkable[i] && (raw_poly_mask[i] > 0 || blk.text_bbox.is_some()) {
                cav_flood[i] = 255;
                q.push_back((rx, ry));
            }
        }
    }
    if q.is_empty() {
        let deep = erode_ellipse(&raw_poly_mask, cw, ch, 5);
        let fallback_seed = if deep.iter().any(|&v| v > 0) {
            &deep
        } else {
            seed_ref
        };
        for ry in 0..ch {
            let row = ry * cw;
            for rx in 0..cw {
                let i = row + rx;
                if fallback_seed[i] > 0 && walkable[i] {
                    cav_flood[i] = 255;
                    q.push_back((rx, ry));
                }
            }
        }
    }
    if q.is_empty() {
        return raw_poly_mask;
    }

    while let Some((x, y)) = q.pop_front() {
        let nbrs = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < cw),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < ch),
        ];
        for (nx, ny, ok) in nbrs {
            if !ok {
                continue;
            }
            let ni = ny * cw + nx;
            if cav_flood[ni] == 0 && walkable[ni] {
                cav_flood[ni] = 255;
                q.push_back((nx, ny));
            }
        }
    }

    // Если баббл открытый/облачный без рамки и `cav_flood` вытек за `raw_poly_mask` на широком периметре `eb`,
    // ограничиваем выход за пределы `poly_dil2`, но внутри полигона всё равно отсекаем любые тёмные внешние углы!
    let mut perim_leak = 0usize;
    for rx in bx1..bx2 {
        let i_top = by1 * cw + rx;
        let i_bot = (by2 - 1) * cw + rx;
        if cav_flood[i_top] > 0 && poly_dil2[i_top] == 0 {
            perim_leak += 1;
        }
        if cav_flood[i_bot] > 0 && poly_dil2[i_bot] == 0 {
            perim_leak += 1;
        }
    }
    for ry in by1..by2 {
        let i_l = ry * cw + bx1;
        let i_r = ry * cw + (bx2 - 1);
        if cav_flood[i_l] > 0 && poly_dil2[i_l] == 0 {
            perim_leak += 1;
        }
        if cav_flood[i_r] > 0 && poly_dil2[i_r] == 0 {
            perim_leak += 1;
        }
    }
    let perim_total = 2 * ((bx2 - bx1) + (by2 - by1)).max(1);
    if perim_leak * 100 > perim_total * 18 {
        for i in 0..n {
            if poly_dil2[i] == 0 {
                cav_flood[i] = 0;
            }
        }
    }

    // Мягкое замыкание штрихов текста (толщиной до 8px), коснувшихся или пересёкших стенку баббла:
    // `safe_from_notch` гарантирует, что тёмная галочка V-седловины сдвоенного баббла (`011.webp`)
    // на границе с внешним карманом `closed_cand == 0` никогда не будет поглощена полостью!
    let inner_guard = erode_ellipse(&raw_poly_mask, cw, ch, 3);
    let closed_cand = erode_ellipse(&dilate_ellipse(&cav_flood, cw, ch, 4), cw, ch, 4);
    let safe_from_notch = erode_ellipse(&closed_cand, cw, ch, 3);
    for i in 0..n {
        if inner_guard[i] > 0 && closed_cand[i] > 0 {
            let lum = rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
            if safe_from_notch[i] > 0 || lum >= 95 {
                cav_flood[i] = 255;
            }
        }
    }

    // Заполняем внутренние дырки внутри `cav_flood` (сами чёрные/цветные буквы внутри белой полости)
    let mut ext_vis = vec![false; n];
    let mut eq: VecDeque<(usize, usize)> = VecDeque::new();
    for x in 0..cw {
        for &y in &[0usize, ch.saturating_sub(1)] {
            let i = y * cw + x;
            if cav_flood[i] == 0 && !ext_vis[i] {
                ext_vis[i] = true;
                eq.push_back((x, y));
            }
        }
    }
    for y in 0..ch {
        for &x in &[0usize, cw.saturating_sub(1)] {
            let i = y * cw + x;
            if cav_flood[i] == 0 && !ext_vis[i] {
                ext_vis[i] = true;
                eq.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = eq.pop_front() {
        let nbrs = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < cw),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < ch),
        ];
        for (nx, ny, ok) in nbrs {
            if !ok {
                continue;
            }
            let ni = ny * cw + nx;
            if !ext_vis[ni] && cav_flood[ni] == 0 {
                ext_vis[ni] = true;
                eq.push_back((nx, ny));
            }
        }
    }

    let mut cav_filled = vec![0u8; n];
    let mut filled_area = 0usize;
    for i in 0..n {
        if !ext_vis[i] {
            cav_filled[i] = 255;
            filled_area += 1;
        }
    }

    let raw_area = raw_poly_mask.iter().filter(|&&v| v > 0).count().max(1);
    if filled_area * 100 < raw_area * 22 {
        return raw_poly_mask;
    }

    // Расширяем чистую полость на 1px (строго не заходя на тёмный контур `lum < 135`),
    // чтобы последующая эрозия отступала ровно от внутренней грани чёрной стенки!
    let cav_pad1 = dilate_ellipse(&cav_filled, cw, ch, 1);
    let mut out = vec![0u8; n];
    for i in 0..n {
        if cav_filled[i] > 0 {
            out[i] = 255;
        } else if cav_pad1[i] > 0 {
            let lum = rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
            if lum >= 145 {
                out[i] = 255;
            }
        }
    }
    out
}

/// Вычисляет робастный цвет и признак однородности плоского баббла по стандарту PanelCleaner
/// (нормализация околобелого >= 240 -> 255 и отбрасывание краевых тёмных выбросов),
/// чтобы чистые белые/однотонные бабблы никогда не проваливались в размытие Лапласа (`inpaint_laplace_sor`).
fn evaluate_flat_bubble_bg(crop_rgb: &[u8], selector: &[u8]) -> ([u8; 3], bool) {
    let Some(p75_lum) = selector_lum_percentile(crop_rgb, selector, 75) else {
        return ([255, 255, 255], true);
    };

    // Если 75-й перцентиль полости околобелый (>= 236) — проверяем однородность светлого фона,
    // полностью игнорируя случайные тёмные пиксели у рамки или остатков штрихов (`lum < 165`)!
    if p75_lum >= 236 {
        let mut bright_total = 0usize;
        let mut white_inliers = 0usize;
        for (i, &sel) in selector.iter().enumerate() {
            if sel == 0 {
                continue;
            }
            let r = crop_rgb[i * 3];
            let g = crop_rgb[i * 3 + 1];
            let b = crop_rgb[i * 3 + 2];
            let lum = rgb_lum(r, g, b);
            if lum >= 165 {
                bright_total += 1;
                if lum >= 232 && rgb_chroma(r, g, b) <= 24 {
                    white_inliers += 1;
                }
            }
        }
        if bright_total == 0 || white_inliers * 100 >= bright_total * 62 {
            return ([255, 255, 255], true);
        }
    }

    let Some((mut bg_rgb, bg_std)) = compute_rgb_median_and_std(crop_rgb, selector) else {
        return ([255, 255, 255], true);
    };
    let mut total = 0usize;
    let mut inliers = 0usize;
    let mut sum_lum = 0.0f64;
    let mut sum_lum_sq = 0.0f64;
    for (i, &sel) in selector.iter().enumerate() {
        if sel == 0 {
            continue;
        }
        let r = crop_rgb[i * 3];
        let g = crop_rgb[i * 3 + 1];
        let b = crop_rgb[i * 3 + 2];
        let lum = rgb_lum(r, g, b);
        if p75_lum >= 190 && lum < 110 {
            continue;
        }
        total += 1;
        if rgb_l1_dist(r, g, b, bg_rgb) <= 40 {
            inliers += 1;
            let lf = lum as f64;
            sum_lum += lf;
            sum_lum_sq += lf * lf;
        }
    }
    let inlier_ratio = if total > 0 {
        (inliers as f32) / (total as f32)
    } else {
        1.0
    };
    let inlier_std = if inliers > 1 {
        let m = sum_lum / (inliers as f64);
        ((sum_lum_sq / (inliers as f64) - m * m).max(0.0)).sqrt() as f32
    } else {
        0.0
    };
    if bg_rgb[0] >= 240 && bg_rgb[1] >= 240 && bg_rgb[2] >= 240 {
        bg_rgb = [255, 255, 255];
    }
    let is_flat = bg_std <= 12.0 || (inlier_ratio >= 0.70 && inlier_std <= 8.0);
    (bg_rgb, is_flat)
}

#[allow(clippy::too_many_arguments)]
fn build_tract_a_crop_mask(
    crop_rgb: &[u8],
    cw: usize,
    ch: usize,
    x0: i32,
    y0: i32,
    blk: &TextBlock,
    poly: &[[i32; 2]],
    neural_crop: Option<&[u8]>,
    default_dilate: u8,
) -> (Vec<u8>, Vec<u8>) {
    let local_poly: Vec<[i32; 2]> = poly.iter().map(|&[px, py]| [px - x0, py - y0]).collect();
    let poly_mask = build_effective_poly_mask(crop_rgb, cw, ch, x0, y0, blk, &local_poly);

    let mut min_px = cw as i32;
    let mut max_px = 0i32;
    let mut min_py = ch as i32;
    let mut max_py = 0i32;
    for ry in 0..ch {
        let row = ry * cw;
        for rx in 0..cw {
            if poly_mask[row + rx] > 0 {
                min_px = min_px.min(rx as i32);
                max_px = max_px.max(rx as i32 + 1);
                min_py = min_py.min(ry as i32);
                max_py = max_py.max(ry as i32 + 1);
            }
        }
    }
    if max_px <= min_px {
        min_px = 0;
        max_px = cw as i32;
        min_py = 0;
        max_py = ch as i32;
    }
    let min_dim = (max_px - min_px).min(max_py - min_py).max(1);
    let poly_w = (max_px - min_px).max(1) as usize;
    let poly_h = (max_py - min_py).max(1) as usize;
    let erode_r = if min_dim < 120 {
        3usize
    } else if min_dim < 260 {
        4usize
    } else {
        5usize
    };
    let mut shrunk_poly = erode_ellipse(&poly_mask, cw, ch, erode_r);
    if !shrunk_poly.iter().any(|&v| v > 0) {
        shrunk_poly = poly_mask.clone();
    }

    let poly_area = shrunk_poly.iter().filter(|&&v| v > 0).count().max(1);
    let (bg_rgb, _) =
        compute_rgb_median_and_std(crop_rgb, &shrunk_poly).unwrap_or(([255, 255, 255], 0.0));
    let bg_lum = rgb_lum(bg_rgb[0], bg_rgb[1], bg_rgb[2]);
    let is_dark_bubble = bg_lum < 110;

    // Если есть явный `text_bbox`, чистый CV-контраст без нейроподтверждения работает строго в окрестности текста (+18px),
    // чтобы не стирать линии рамок, хвостики бабблов и волосы на периферии полигона!
    let cv_roi_local: Option<[usize; 4]> = blk.text_bbox.and_then(|tb| {
        if (tb[2] - tb[0]) >= 6 && (tb[3] - tb[1]) >= 6 {
            let rx1 = (tb[0] - x0 - 18).clamp(0, cw as i32) as usize;
            let ry1 = (tb[1] - y0 - 18).clamp(0, ch as i32) as usize;
            let rx2 = (tb[2] - x0 + 18).clamp(rx1 as i32, cw as i32) as usize;
            let ry2 = (tb[3] - y0 + 18).clamp(ry1 as i32, ch as i32) as usize;
            Some([rx1, ry1, rx2, ry2])
        } else {
            None
        }
    });
    let tb_core_local: Option<[usize; 4]> = blk.text_bbox.and_then(|tb| {
        if (tb[2] - tb[0]) >= 6 && (tb[3] - tb[1]) >= 6 {
            let rx1 = (tb[0] - x0 + 2).clamp(0, cw as i32) as usize;
            let ry1 = (tb[1] - y0 + 2).clamp(0, ch as i32) as usize;
            let rx2 = (tb[2] - x0 - 2).clamp(rx1 as i32, cw as i32) as usize;
            let ry2 = (tb[3] - y0 - 2).clamp(ry1 as i32, ch as i32) as usize;
            Some([rx1, ry1, rx2, ry2])
        } else {
            None
        }
    });

    let n = cw * ch;
    let mut cand_ink = vec![0u8; n];
    for ry in 0..ch {
        let row = ry * cw;
        for rx in 0..cw {
            let i = row + rx;
            if shrunk_poly[i] == 0 {
                continue;
            }
            let in_cv_roi =
                cv_roi_local.is_none_or(|b| rx >= b[0] && rx < b[2] && ry >= b[1] && ry < b[3]);
            let nn_hit = neural_crop.is_some_and(|nm| nm[i] >= 100);
            if !in_cv_roi && !nn_hit {
                continue;
            }

            let r = crop_rgb[i * 3];
            let g = crop_rgb[i * 3 + 1];
            let b = crop_rgb[i * 3 + 2];
            let lum = rgb_lum(r, g, b);
            let chroma = rgb_chroma(r, g, b);
            let l1 = rgb_l1_dist(r, g, b, bg_rgb);

            let contrast_hit = if is_dark_bubble {
                lum > bg_lum.saturating_add(36)
            } else {
                lum.saturating_add(36) < bg_lum
            };
            let color_hit = chroma >= 42 && l1 >= 60;
            if nn_hit || (in_cv_roi && (contrast_hit || color_hit)) {
                cand_ink[i] = 255;
            }
        }
    }

    // Защита чиби-арта, волос и толстого контура баббла внутри shrunk_poly
    let cc = connected_components(&cand_ink, cw, ch);
    if !cc.stats.is_empty() {
        let dt = distance_transform_l2(&cand_ink, cw, ch);
        let rim_inner = erode_ellipse(&shrunk_poly, cw, ch, 2);
        let mut max_dt = vec![0.0f32; cc.stats.len()];
        let mut nn_hits = vec![0usize; cc.stats.len()];
        let mut rim_hits = vec![0usize; cc.stats.len()];
        for (i, &lbl) in cc.labels.iter().enumerate() {
            if lbl == 0 {
                continue;
            }
            let idx = (lbl - 1) as usize;
            if dt[i] > max_dt[idx] {
                max_dt[idx] = dt[i];
            }
            if neural_crop.is_some_and(|nm| nm[i] >= 90) {
                nn_hits[idx] += 1;
            }
            if rim_inner[i] == 0 {
                rim_hits[idx] += 1;
            }
        }
        let mut reject_lbl = vec![false; cc.stats.len() + 1];
        let mut any_rejected = false;
        for st in &cc.stats {
            let idx = (st.label - 1) as usize;
            let nn_ratio = (nn_hits[idx] as f32) / (st.area.max(1) as f32);
            let rim_ratio = (rim_hits[idx] as f32) / (st.area.max(1) as f32);
            let strictly_in_tb = tb_core_local.is_some_and(|tb| {
                st.left >= tb[0]
                    && (st.left + st.width) <= tb[2]
                    && st.top >= tb[1]
                    && (st.top + st.height) <= tb[3]
            });

            let is_wall_rim = rim_ratio >= 0.65
                && (st.width * 100 >= poly_w * 60 || st.height * 100 >= poly_h * 60)
                && (neural_crop.is_none() || nn_ratio < 0.30);
            let is_hair_or_panel_intrusion = !strictly_in_tb
                && rim_hits[idx] >= 3
                && st.area >= 95
                && max_dt[idx] >= 4.2
                && (neural_crop.is_none() || nn_ratio < 0.35);

            if is_wall_rim || is_hair_or_panel_intrusion {
                reject_lbl[st.label as usize] = true;
                any_rejected = true;
            } else if st.area >= 450 && max_dt[idx] >= 11.5 {
                let reject = if neural_crop.is_some() {
                    nn_ratio < 0.35
                } else {
                    max_dt[idx] >= 16.0 && (st.area * 100) > (poly_area * 40)
                };
                if reject {
                    reject_lbl[st.label as usize] = true;
                    any_rejected = true;
                }
            }
        }
        if any_rejected {
            for (i, &lbl) in cc.labels.iter().enumerate() {
                if lbl > 0 && reject_lbl[lbl as usize] {
                    cand_ink[i] = 0;
                }
            }
        }
    }

    // Нависающие штрихи текста за пределами контура баббла (только при явном text_bbox или нейро-маске)
    let mut outside_raw = vec![0u8; n];
    let mut has_outside = false;
    let overhang_box = if blk.text_bbox.is_some() || neural_crop.is_some() {
        Some(blk.text_bbox.unwrap_or_else(|| effective_clean_bbox(blk)))
    } else {
        None
    };

    if let Some(tb) = overhang_box {
        let tx1 = (tb[0] - x0 - 4).clamp(0, cw as i32) as usize;
        let ty1 = (tb[1] - y0 - 4).clamp(0, ch as i32) as usize;
        let tx2 = (tb[2] - x0 + 4).clamp(tx1 as i32, cw as i32) as usize;
        let ty2 = (tb[3] - y0 + 4).clamp(ty1 as i32, ch as i32) as usize;

        // Внешний фон вокруг баббла (всегда вычисляем, чтобы в нейро-режиме тоже отсекать ложные нависания)
        let ext_ring = dilate_ellipse(&poly_mask, cw, ch, 12);
        let mut ext_sel = vec![0u8; n];
        for i in 0..n {
            if ext_ring[i] > 0 && poly_mask[i] == 0 {
                ext_sel[i] = 255;
            }
        }
        let ext_bg_rgb = compute_rgb_median_and_std(crop_rgb, &ext_sel)
            .map(|(c, _)| c)
            .unwrap_or(bg_rgb);
        let ext_lum = rgb_lum(ext_bg_rgb[0], ext_bg_rgb[1], ext_bg_rgb[2]);

        for ry in ty1..ty2 {
            let row = ry * cw;
            for rx in tx1..tx2 {
                let i = row + rx;
                if poly_mask[i] > 0 {
                    continue;
                }
                let r = crop_rgb[i * 3];
                let g = crop_rgb[i * 3 + 1];
                let b = crop_rgb[i * 3 + 2];
                let lum = rgb_lum(r, g, b);
                let chroma = rgb_chroma(r, g, b);
                let l1_ext = rgb_l1_dist(r, g, b, ext_bg_rgb);
                let high_contrast =
                    (lum as i32 - ext_lum as i32).abs() > 42 || (chroma >= 45 && l1_ext >= 60);

                // Грубая 160×160 маска segmenter не должна слепо помечать ровный фон или рамку за стеной баббла
                let nn_over = neural_crop.is_some_and(|nm| nm[i] >= 150) && high_contrast;
                let cv_over = neural_crop.is_none() && blk.text_bbox.is_some() && high_contrast;
                if nn_over || cv_over {
                    outside_raw[i] = 255;
                    has_outside = true;
                }
            }
        }

        if has_outside {
            // Отсекаем собственную чёрную рамку баббла и край панели (`006.webp #2`, V-седловину `011.webp`):
            // настоящий нависающий штрих текста обязан выходить за оболочку стенки (`poly_wall_shell == 0`)
            // И соединяться с внутренними чернилами `cand_ink`!
            let poly_wall_shell = dilate_ellipse(&poly_mask, cw, ch, 5);
            let in_bridge_check = dilate_ellipse(&cand_ink, cw, ch, 6);
            let occ = connected_components(&outside_raw, cw, ch);
            has_outside = false;
            if !occ.stats.is_empty() {
                let mut beyond_cnt = vec![0usize; occ.stats.len()];
                let mut touches_in = vec![false; occ.stats.len()];
                for (i, &lbl) in occ.labels.iter().enumerate() {
                    if lbl == 0 {
                        continue;
                    }
                    let idx = (lbl - 1) as usize;
                    if poly_wall_shell[i] == 0 {
                        beyond_cnt[idx] += 1;
                    }
                    if in_bridge_check[i] > 0 {
                        touches_in[idx] = true;
                    }
                }
                for (i, &lbl) in occ.labels.iter().enumerate() {
                    if lbl == 0 {
                        continue;
                    }
                    let idx = (lbl - 1) as usize;
                    if beyond_cnt[idx] >= 3 && touches_in[idx] {
                        has_outside = true;
                    } else {
                        outside_raw[i] = 0;
                    }
                }
            }
        }

        if has_outside {
            let d = dilate_ellipse(&outside_raw, cw, ch, 2);
            let d_out_bridge = dilate_ellipse(&outside_raw, cw, ch, 4);
            let d_in_bridge = dilate_ellipse(&cand_ink, cw, ch, 5);
            let mut clamped = vec![0u8; n];
            for ry in ty1..ty2 {
                let row = ry * cw;
                for rx in tx1..tx2 {
                    let i = row + rx;
                    if (d[i] > 0 && poly_mask[i] == 0)
                        || (poly_mask[i] > 0 && d_out_bridge[i] > 0 && d_in_bridge[i] > 0)
                    {
                        clamped[i] = 255;
                    }
                }
            }
            outside_raw = clamped;
        }
    }
    let outside_dil = outside_raw;

    // Честный учет ползунка `mask_dilate`: при `> 10` ослабляем зажим до `poly_mask`
    let eff_dil = blk.mask_dilate.unwrap_or(default_dilate).clamp(1, 28) as usize;
    let dil_r = (eff_dil / 2).max(1);
    let dil_in = dilate_ellipse(&cand_ink, cw, ch, dil_r);
    let clamp_region = if eff_dil > 10 {
        &poly_mask
    } else {
        &shrunk_poly
    };

    let mut out_mask = vec![0u8; n];
    for i in 0..n {
        if (dil_in[i] > 0 && clamp_region[i] > 0) || outside_dil[i] > 0 {
            out_mask[i] = 255;
        }
    }

    (out_mask, poly_mask)
}

/// Восстанавливает попиксельную замкнутую светлую полость для блоков без полигона (Tract B),
/// чтобы не закрашивать белым квадратом шипы баббла и фон вокруг (`013.webp #14`).
fn extract_tract_b_white_cavity(
    crop_rgb: &[u8],
    cw: usize,
    ch: usize,
    bx1: usize,
    by1: usize,
    bx2: usize,
    by2: usize,
) -> Option<Vec<u8>> {
    if cw < 12 || ch < 12 || bx2 <= bx1 + 8 || by2 <= by1 + 8 {
        return None;
    }
    let n = cw * ch;
    let bw = bx2 - bx1;
    let bh = by2 - by1;
    let cx = (bx1 + bx2) / 2;
    let cy = (by1 + by2) / 2;
    let rx = (bw * 18 / 100).max(4);
    let ry = (bh * 18 / 100).max(4);

    let mut vis = vec![0u8; n];
    let mut q = VecDeque::new();
    for y in cy.saturating_sub(ry)..=(cy + ry).min(ch - 1) {
        for x in cx.saturating_sub(rx)..=(cx + rx).min(cw - 1) {
            let i = y * cw + x;
            let lum = rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
            let chr = rgb_chroma(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
            if lum >= 200 && chr <= 26 && vis[i] == 0 {
                vis[i] = 255;
                q.push_back((x, y));
            }
        }
    }
    if q.is_empty() {
        return None;
    }

    while let Some((x, y)) = q.pop_front() {
        let nbrs = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < cw),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < ch),
        ];
        for (nx, ny, ok) in nbrs {
            if !ok {
                continue;
            }
            let ni = ny * cw + nx;
            if vis[ni] == 0 {
                let lum = rgb_lum(crop_rgb[ni * 3], crop_rgb[ni * 3 + 1], crop_rgb[ni * 3 + 2]);
                if lum >= 195 {
                    vis[ni] = 255;
                    q.push_back((nx, ny));
                }
            }
        }
    }

    let mut leaked = 0usize;
    let perim_total = 2 * cw + 2 * ch;
    for x in 0..cw {
        if vis[x] > 0 {
            leaked += 1;
        }
        if vis[(ch - 1) * cw + x] > 0 {
            leaked += 1;
        }
    }
    for y in 0..ch {
        if vis[y * cw] > 0 {
            leaked += 1;
        }
        if vis[y * cw + (cw - 1)] > 0 {
            leaked += 1;
        }
    }
    if perim_total > 0 && leaked * 100 > perim_total * 16 {
        return None;
    }

    let mut inside_bbox_cnt = 0usize;
    for y in by1..by2 {
        let row = y * cw;
        for x in bx1..bx2 {
            if vis[row + x] > 0 {
                inside_bbox_cnt += 1;
            }
        }
    }
    let bbox_area = (bw * bh).max(1);
    if inside_bbox_cnt * 100 < bbox_area * 18 {
        return None;
    }

    // Заполняем внутренние «дыры» (тёмные буквы внутри белой полости) внешним обходом по краям кропа,
    // чтобы тёмные штрихи текста тоже попадали в `safe_cav`, сохраняя стенки и фон снаружи.
    let mut ext_vis = vec![false; n];
    let mut eq = VecDeque::new();
    for x in 0..cw {
        for y in [0usize, ch - 1] {
            let i = y * cw + x;
            if vis[i] == 0 && !ext_vis[i] {
                ext_vis[i] = true;
                eq.push_back((x, y));
            }
        }
    }
    for y in 0..ch {
        for x in [0usize, cw - 1] {
            let i = y * cw + x;
            if vis[i] == 0 && !ext_vis[i] {
                ext_vis[i] = true;
                eq.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = eq.pop_front() {
        let nbrs = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < cw),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < ch),
        ];
        for (nx, ny, ok) in nbrs {
            if !ok {
                continue;
            }
            let ni = ny * cw + nx;
            if !ext_vis[ni] && vis[ni] == 0 {
                ext_vis[ni] = true;
                eq.push_back((nx, ny));
            }
        }
    }

    let mut cav_filled = vec![0u8; n];
    for i in 0..n {
        if !ext_vis[i] {
            cav_filled[i] = 255;
        }
    }

    let safe_cav = erode_ellipse(&cav_filled, cw, ch, 2);
    if !safe_cav.iter().any(|&v| v > 0) {
        return None;
    }
    Some(safe_cav)
}

#[allow(clippy::too_many_arguments)]
fn build_tract_b_crop_mask(
    crop_rgb: &[u8],
    cw: usize,
    ch: usize,
    x0: i32,
    y0: i32,
    blk: &TextBlock,
    neural_crop: Option<&[u8]>,
    default_dilate: u8,
) -> (Vec<u8>, Option<Vec<u8>>) {
    let eb = effective_clean_bbox(blk);
    let bx1 = (eb[0] - x0).clamp(0, cw as i32) as usize;
    let by1 = (eb[1] - y0).clamp(0, ch as i32) as usize;
    let bx2 = (eb[2] - x0).clamp(bx1 as i32, cw as i32) as usize;
    let by2 = (eb[3] - y0).clamp(by1 as i32, ch as i32) as usize;
    let n = cw * ch;
    let mut cand = vec![0u8; n];
    if bx1 >= bx2 || by1 >= by2 {
        return (cand, None);
    }

    // Путь B1: закрытый светлый баббл без YOLO-полигона (`!blk.is_free_text`) —
    // восстанавливаем реальную полость и чистим СТРОГО внутри неё (без белых квадратов!)
    if !blk.is_free_text {
        if let Some(safe_cav) = extract_tract_b_white_cavity(crop_rgb, cw, ch, bx1, by1, bx2, by2) {
            for ry in by1..by2 {
                let row = ry * cw;
                for rx in bx1..bx2 {
                    let i = row + rx;
                    if safe_cav[i] == 0 {
                        continue;
                    }
                    let r = crop_rgb[i * 3];
                    let g = crop_rgb[i * 3 + 1];
                    let b = crop_rgb[i * 3 + 2];
                    let lum = rgb_lum(r, g, b);
                    let chroma = rgb_chroma(r, g, b);
                    let nn_hit = neural_crop.is_some_and(|nm| nm[i] >= 110);
                    if nn_hit || lum < 195 || chroma >= 45 {
                        cand[i] = 255;
                    }
                }
            }
            let dil_r =
                (blk.mask_dilate.unwrap_or(default_dilate).clamp(1, 28) as usize / 2).max(1);
            let dil = dilate_ellipse(&cand, cw, ch, dil_r);
            let mut out = vec![0u8; n];
            for i in 0..n {
                if dil[i] > 0 && safe_cav[i] > 0 {
                    out[i] = 255;
                }
            }
            return (out, Some(safe_cav));
        }
    }

    // Путь B2 (`blk.is_free_text` или безрамочный баббл без замкнутой полости):
    // раздельная фильтрация тёмных и светлых штрихов (чтобы белая обводка не склеивала колонки иероглифов в один сплошной блок!)
    // + захват белой обводки (`白フチ`) на тёмных/серых скринтонах для бесшовного LaMa-инпейнтинга!
    let iw = cw + 1;
    let mut integ = vec![0u64; iw * (ch + 1)];
    for y in 0..ch {
        let mut r_acc = 0u64;
        for x in 0..cw {
            let i = y * cw + x;
            r_acc += rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]) as u64;
            integ[(y + 1) * iw + (x + 1)] = integ[y * iw + (x + 1)] + r_acc;
        }
    }

    let mut dark_cand = vec![0u8; n];
    let mut bright_cand = vec![0u8; n];
    let win_r = 8usize;
    for ry in by1..by2 {
        let row = ry * cw;
        let wy0 = ry.saturating_sub(win_r);
        let wy1 = (ry + win_r + 1).min(ch);
        for rx in bx1..bx2 {
            let wx0 = rx.saturating_sub(win_r);
            let wx1 = (rx + win_r + 1).min(cw);
            let area_w = ((wx1 - wx0) * (wy1 - wy0)).max(1) as u64;
            let sum_w = integ[wy1 * iw + wx1] + integ[wy0 * iw + wx0]
                - integ[wy0 * iw + wx1]
                - integ[wy1 * iw + wx0];
            let loc_mean = (sum_w / area_w) as i32;

            let i = row + rx;
            let r = crop_rgb[i * 3];
            let g = crop_rgb[i * 3 + 1];
            let b = crop_rgb[i * 3 + 2];
            let lum = rgb_lum(r, g, b) as i32;
            let chroma = rgb_chroma(r, g, b);

            let dark_stroke = lum < 105 && loc_mean - lum >= 26;
            let bright_stroke = lum > 220 && lum - loc_mean >= 42;
            let nn_hit = neural_crop.is_some_and(|nm| nm[i] >= 125)
                && ((loc_mean - lum).abs() >= 24 || !(95..=225).contains(&lum) || chroma >= 45);
            if dark_stroke || (lum < 115 && nn_hit) {
                dark_cand[i] = 255;
            } else if bright_stroke || chroma >= 48 || (lum >= 115 && nn_hit) {
                bright_cand[i] = 255;
            }
        }
    }

    let bw = (bx2 - bx1).max(1);
    let bh = (by2 - by1).max(1);
    let box_area = bw * bh;
    let filter_polarity = |plane: &mut [u8], max_dt_limit: f32, max_area_pct: usize| {
        let cc = connected_components(plane, cw, ch);
        if cc.stats.is_empty() {
            return;
        }
        let dt = distance_transform_l2(plane, cw, ch);
        let mut max_dt = vec![0.0f32; cc.stats.len()];
        for (i, &lbl) in cc.labels.iter().enumerate() {
            if lbl > 0 {
                let idx = (lbl - 1) as usize;
                if dt[i] > max_dt[idx] {
                    max_dt[idx] = dt[i];
                }
            }
        }
        let mut reject = vec![false; cc.stats.len() + 1];
        for st in &cc.stats {
            let idx = (st.label - 1) as usize;
            let touches_edge = st.left <= bx1 + 1
                || (st.left + st.width) + 1 >= bx2
                || st.top <= by1 + 1
                || (st.top + st.height) + 1 >= by2;
            let too_tiny_dot = st.area < 6;
            let too_thick_blob =
                max_dt[idx] > max_dt_limit || st.area * 100 > box_area * max_area_pct;
            let spans_frame = touches_edge
                && max_dt[idx] <= 3.5
                && ((st.width <= 4 && st.height * 100 > bh * 90)
                    || (st.height <= 4 && st.width * 100 > bw * 90));
            if too_tiny_dot || too_thick_blob || spans_frame {
                reject[st.label as usize] = true;
            }
        }
        for (i, &lbl) in cc.labels.iter().enumerate() {
            if lbl > 0 && reject[lbl as usize] {
                plane[i] = 0;
            }
        }
    };

    filter_polarity(&mut dark_cand, 9.0, 42);
    filter_polarity(&mut bright_cand, 9.5, 42);

    let has_dark_strokes = dark_cand.iter().filter(|&&v| v > 0).count() >= 16;
    for i in 0..n {
        if dark_cand[i] > 0 || (!has_dark_strokes && bright_cand[i] > 0) {
            cand[i] = 255;
        }
    }

    // Захват белой обводки (`白フチ`) вокруг тёмного текста на серых скринтонах (`bg_lum < 220`)
    let mut ring_sel = vec![0u8; n];
    let rx0 = bx1.saturating_sub(10);
    let ry0 = by1.saturating_sub(10);
    let rx1 = (bx2 + 10).min(cw);
    let ry1 = (by2 + 10).min(ch);
    for ry in ry0..ry1 {
        let row = ry * cw;
        for rx in rx0..rx1 {
            if rx < bx1 || rx >= bx2 || ry < by1 || ry >= by2 {
                ring_sel[row + rx] = 255;
            }
        }
    }
    let bg_lum = compute_rgb_median_and_std(crop_rgb, &ring_sel)
        .map(|(c, _)| rgb_lum(c[0], c[1], c[2]))
        .unwrap_or(245);
    if bg_lum < 220 && has_dark_strokes {
        let halo_zone = dilate_ellipse(&dark_cand, cw, ch, 5);
        let hx0 = bx1.saturating_sub(4);
        let hy0 = by1.saturating_sub(4);
        let hx1 = (bx2 + 4).min(cw);
        let hy1 = (by2 + 4).min(ch);
        for ry in hy0..hy1 {
            let row = ry * cw;
            for rx in hx0..hx1 {
                let i = row + rx;
                if halo_zone[i] > 0 && cand[i] == 0 {
                    let lum = rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
                    if lum >= 195 && lum >= bg_lum.saturating_add(35) {
                        cand[i] = 255;
                    }
                }
            }
        }
    }

    let eff_r = if (blk.is_free_text || neural_crop.is_none()) && blk.mask_dilate.is_none() {
        2usize
    } else {
        (blk.mask_dilate.unwrap_or(default_dilate).clamp(1, 28) as usize / 2).max(1)
    };
    let dil = dilate_ellipse(&cand, cw, ch, eff_r);

    let cx1 = bx1.saturating_sub(5);
    let cy1 = by1.saturating_sub(5);
    let cx2 = (bx2 + 5).min(cw);
    let cy2 = (by2 + 5).min(ch);
    let mut out = vec![0u8; n];
    for ry in cy1..cy2 {
        let row = ry * cw;
        for rx in cx1..cx2 {
            let i = row + rx;
            if dil[i] > 0 {
                out[i] = 255;
            }
        }
    }
    (out, None)
}

/// Detect dark lettering with a printed white border. A segmentation polygon
/// can be the outline of the lettering itself. In that case filling its inside
/// with white leaves the Japanese silhouette on the artwork.
fn outlined_text_mask(
    rgb: &[u8],
    w: usize,
    h: usize,
    rect: [i32; 4],
    b: &TextBlock,
) -> Option<Vec<u8>> {
    if (!b.is_free_text && b.bubble_polygon.is_none())
        || b.clean_bbox_modified
        || b.mask_dilate.is_some()
        || w < 16
        || h < 16
        || w * h > 1_000_000
    {
        return None;
    }
    let [x, y, r, d] = b.text_bbox.unwrap_or(b.bbox);
    let x0 = (x - rect[0]).clamp(0, w as i32) as usize;
    let x1 = (r - rect[0]).clamp(0, w as i32) as usize;
    let y0 = (y - rect[1]).clamp(0, h as i32) as usize;
    let y1 = (d - rect[1]).clamp(0, h as i32) as usize;
    if x1 <= x0 + 8 || y1 <= y0 + 12 {
        return None;
    }
    let gray: Vec<_> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| rgb_lum(c[0], c[1], c[2]))
        .collect();
    let area = (x1 - x0) * (y1 - y0);
    let mut gray_bg = 0;
    let mut bright = 0;
    for y in y0..y1 {
        for x in x0..x1 {
            let v = gray[y * w + x];
            gray_bg += usize::from((115..218).contains(&v));
            bright += usize::from(v > 232);
        }
    }
    // White cavities stay on their geometry-protected path.
    if bright * 12 < area || (!b.is_free_text && (gray_bg * 6 < area || bright * 10 > area * 7)) {
        return None;
    }
    let dark: Vec<_> = gray
        .iter()
        .map(|&v| if v < 125 { 255 } else { 0 })
        .collect();
    let cc = connected_components(&dark, w, h);
    let scale = ((x1 - x0).min(y1 - y0) / 10).clamp(7, 11);
    let mut allowed = vec![false; cc.stats.len() + 1];
    for c in &cc.stats {
        if c.left + 2 >= x0
            && c.top + 2 >= y0
            && c.left + c.width <= x1 + 2
            && c.top + c.height <= y1 + 2
            && c.area >= 3
            && c.area * 10 < area
            && c.width.max(c.height) <= scale * 9
        {
            allowed[c.label as usize] = true;
        }
    }
    let strokes: Vec<u8> = cc
        .labels
        .iter()
        .map(|&l| if allowed[l as usize] { 255 } else { 0 })
        .collect();
    if strokes.iter().filter(|&&v| v > 0).count() < 32 {
        return None;
    }
    let near = dilate_ellipse(&strokes, w, h, 3);
    let mut white = 0;
    let mut ring = 0;
    for i in 0..w * h {
        if near[i] > 0 && strokes[i] == 0 {
            ring += 1;
            white += usize::from(gray[i] > 225);
        }
    }
    if white < 40 || white * 10 < ring * 6 {
        return None;
    }
    let zone = dilate_ellipse(&strokes, w, h, scale);
    let mut mask = strokes;
    // Only grow through light pixels. Require a darker background just
    // beyond the outline so an adjoining white face remains untouched.
    let mut halo = 0;
    for i in 0..w * h {
        if zone[i] == 0 || mask[i] > 0 || gray[i] < 190 {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let edge = [
            i.saturating_sub(scale.min(x)),
            i + scale.min(w - x - 1),
            i - w * scale.min(y),
            i + w * scale.min(h - y - 1),
        ];
        if edge.iter().any(|&j| gray[j] < 210 && zone[j] == 0) || near[i] > 0 {
            mask[i] = 255;
            if near[i] == 0 {
                halo += 1;
            }
        }
    }
    if halo < area / 100 || halo < 20 {
        return None;
    }
    // Complete isolated white islands only when they surround detected
    // strokes. Never flood out into the white page or the face behind them.
    let white_plane: Vec<_> = gray
        .iter()
        .map(|&v| if v >= 215 { 255 } else { 0 })
        .collect();
    let whites = connected_components(&white_plane, w, h);
    let mut hits = vec![0usize; whites.stats.len() + 1];
    for (i, &label) in whites.labels.iter().enumerate() {
        if label > 0 && mask[i] > 0 {
            hits[label as usize] += 1;
        }
    }
    let mut fill = vec![false; hits.len()];
    for c in &whites.stats {
        if c.left > 1
            && c.top > 1
            && c.left + c.width < w - 1
            && c.top + c.height < h - 1
            && c.area < area / 2
            && hits[c.label as usize] * 3 >= c.area
        {
            fill[c.label as usize] = true;
        }
    }
    for (i, &label) in whites.labels.iter().enumerate() {
        if fill[label as usize] {
            mask[i] = 255;
        }
    }
    Some(dilate_ellipse(&mask, w, h, 2))
}

fn fill_masked_with_rgb(rgb: &mut [u8], mask: &[u8], color: [u8; 3]) {
    for (i, &m) in mask.iter().enumerate() {
        if m > 0 {
            rgb[i * 3] = color[0];
            rgb[i * 3 + 1] = color[1];
            rgb[i * 3 + 2] = color[2];
        }
    }
}

/// Замыкает разрывы контура баббла (если нависший текст пересёк стенку) кубическим сплайном Эрмита.
fn repair_broken_bubble_walls(
    crop_rgb: &mut [u8],
    cw: usize,
    ch: usize,
    crop_mask: &[u8],
    poly_mask: &[u8],
    local_poly: &[[i32; 2]],
) {
    if local_poly.len() < 3 || cw == 0 || ch == 0 {
        return;
    }
    let eroded = erode_ellipse(poly_mask, cw, ch, 3);
    let mut wall_ring = vec![0u8; cw * ch];
    let mut wall_broken = false;
    for i in 0..cw * ch {
        if poly_mask[i] > 0 && eroded[i] == 0 {
            wall_ring[i] = 255;
            if crop_mask[i] > 0 {
                wall_broken = true;
            }
        }
    }
    if !wall_broken {
        return;
    }

    // Берём цвет стенки из неповреждённых тёмных пикселей контура
    let mut dark_wall_sel = vec![0u8; cw * ch];
    for i in 0..cw * ch {
        if wall_ring[i] > 0 && crop_mask[i] == 0 {
            let lum = rgb_lum(crop_rgb[i * 3], crop_rgb[i * 3 + 1], crop_rgb[i * 3 + 2]);
            if lum < 115 {
                dark_wall_sel[i] = 255;
            }
        }
    }
    let wall_rgb = compute_rgb_median_and_std(crop_rgb, &dark_wall_sel)
        .map(|(c, _)| c)
        .unwrap_or([24, 24, 24]);

    // Уплотняем полигон до ~1.5px шага вдоль сторон
    let mut contour: Vec<[f32; 2]> = Vec::new();
    let m = local_poly.len();
    for i in 0..m {
        let a = local_poly[i];
        let b = local_poly[(i + 1) % m];
        let dx = (b[0] - a[0]) as f32;
        let dy = (b[1] - a[1]) as f32;
        let dist = (dx * dx + dy * dy).sqrt();
        let steps = (dist / 1.5).ceil().max(1.0) as usize;
        for s in 0..steps {
            let t = (s as f32) / (steps as f32);
            contour.push([a[0] as f32 + t * dx, a[1] as f32 + t * dy]);
        }
    }
    if contour.len() < 8 {
        return;
    }

    let is_pt_masked = |p: [f32; 2]| -> bool {
        let cx = p[0].round() as i32;
        let cy = p[1].round() as i32;
        for dy in -2..=2 {
            for dx in -2..=2 {
                let x = cx + dx;
                let y = cy + dy;
                if x >= 0
                    && y >= 0
                    && (x as usize) < cw
                    && (y as usize) < ch
                    && crop_mask[(y as usize) * cw + (x as usize)] > 0
                {
                    return true;
                }
            }
        }
        false
    };

    let masked_flags: Vec<bool> = contour.iter().map(|&p| is_pt_masked(p)).collect();
    let Some(first_unmasked) = masked_flags.iter().position(|&f| !f) else {
        return;
    };

    let clen = contour.len();
    let norm_tan = |p_from: [f32; 2], p_to: [f32; 2]| -> [f32; 2] {
        let dx = p_to[0] - p_from[0];
        let dy = p_to[1] - p_from[1];
        let d = (dx * dx + dy * dy).sqrt();
        if d > 1e-4 {
            [dx / d, dy / d]
        } else {
            [1.0, 0.0]
        }
    };

    let mut bridge_mask = vec![0u8; cw * ch];
    let mut idx = 0usize;
    while idx < clen {
        let cur = (first_unmasked + idx) % clen;
        if !masked_flags[cur] {
            idx += 1;
            continue;
        }
        let gap_start_offset = idx;
        while idx < clen && masked_flags[(first_unmasked + idx) % clen] {
            idx += 1;
        }
        let gap_len = idx - gap_start_offset;
        if gap_len < 2 {
            continue;
        }
        let a_idx = (first_unmasked + gap_start_offset + clen - 1) % clen;
        let b_idx = (first_unmasked + idx) % clen;
        let a_prev = (a_idx + clen - 6.min(clen - 1)) % clen;
        let b_next = (b_idx + 6.min(clen - 1)) % clen;

        let p_a = contour[a_idx];
        let p_b = contour[b_idx];
        // Строим мост Эрмита ТОЛЬКО если оба конца разрыва реально лежат на тёмной стенке баббла,
        // а не на искусственном срезе полигона в белом перешейке сдвоенного баббла (005.webp)!
        let has_dark_anchor = |pt: [f32; 2]| -> bool {
            let cx = pt[0].round() as i32;
            let cy = pt[1].round() as i32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let x = cx + dx;
                    let y = cy + dy;
                    if x >= 0 && y >= 0 && (x as usize) < cw && (y as usize) < ch {
                        let k = (y as usize) * cw + (x as usize);
                        if crop_mask[k] == 0
                            && rgb_lum(crop_rgb[k * 3], crop_rgb[k * 3 + 1], crop_rgb[k * 3 + 2])
                                < 135
                        {
                            return true;
                        }
                    }
                }
            }
            false
        };
        if !has_dark_anchor(p_a) || !has_dark_anchor(p_b) {
            continue;
        }
        let t_a = norm_tan(contour[a_prev], p_a);
        let t_b = norm_tan(p_b, contour[b_next]);
        let bridge_pts = hermite_wall_bridge(p_a, t_a, p_b, t_b, (gap_len * 2).max(10));
        draw_polyline(&mut bridge_mask, cw, ch, &bridge_pts, 1, 255);
    }

    for (i, &bm) in bridge_mask.iter().enumerate() {
        if bm > 0 && crop_mask[i] > 0 {
            crop_rgb[i * 3] = wall_rgb[0];
            crop_rgb[i * 3 + 1] = wall_rgb[1];
            crop_rgb[i * 3 + 2] = wall_rgb[2];
        }
    }
}

impl RustCleanerEngine {
    fn lama_result<T>(&mut self, result: Result<T, miko_ort::OrtError>) -> Option<T> {
        match result {
            Ok(value) => Some(value),
            Err(e) => {
                self.lama_failed = true;
                let prefix = "Заполнение без нейросети после сбоя LaMa";
                self.warnings.retain(|s| !s.starts_with(prefix));
                self.warnings.push(format!("{prefix} — {e}"));
                None
            }
        }
    }
    pub fn load(base_dir: &Path, prefer_gpu: bool) -> Self {
        let cache_dir = base_dir.join(".miko").join("clean_cache");
        let cache = CleanDiskCache::new(cache_dir, 48, 240);
        let onnx_dir = base_dir.join("models").join("onnx");
        let seg_path = onnx_dir.join("comic_text_segmenter.onnx");
        let lama_path = onnx_dir.join("anime_lama.onnx");

        let mut warnings = Vec::new();
        if !seg_path.is_file() {
            warnings.push("Контуры без нейросети — нет comic_text_segmenter.onnx".into());
        }
        if !lama_path.is_file() {
            warnings.push("Заполнение без нейросети — нет anime_lama.onnx".into());
        }
        let segmenter = if seg_path.is_file() {
            match NeuralStrokeSegmenter::load(&seg_path, prefer_gpu) {
                Ok(seg) => {
                    tracing::info!(
                        "RustCleanerEngine загрузил comic_text_segmenter.onnx на {}",
                        seg.ep
                    );
                    Some(seg)
                }
                Err(err) => {
                    warnings.push(format!(
                        "Контуры без нейросети — comic_text_segmenter: {err}"
                    ));
                    tracing::warn!(
                        "Не удалось загрузить comic_text_segmenter.onnx ({}); работаем в CV-режиме",
                        err
                    );
                    None
                }
            }
        } else {
            None
        };

        let lama = if lama_path.is_file() {
            match AnimeLamaInpainter::load(&lama_path, prefer_gpu) {
                Ok(inp) => {
                    tracing::info!("RustCleanerEngine загрузил anime_lama.onnx на {}", inp.ep);
                    Some(inp)
                }
                Err(err) => {
                    warnings.push(format!("Заполнение без нейросети — anime_lama: {err}"));
                    tracing::warn!(
                        "Не удалось загрузить anime_lama.onnx ({}); фоллбэк на Laplace SOR",
                        err
                    );
                    None
                }
            }
        } else {
            None
        };

        let base_ep = segmenter
            .as_ref()
            .map(|s| s.ep.to_string())
            .or_else(|| lama.as_ref().map(|l| l.ep.to_string()))
            .unwrap_or_else(|| "CPU-CV".to_string());
        let ep = if lama.is_some() {
            format!("{base_ep}+LaMa")
        } else {
            base_ep
        };

        let stamp = |p: &Path| {
            std::fs::metadata(p)
                .ok()
                .map(|m| (m.len(), m.modified().ok()))
        };
        let model_stamp = format!("{:?}/{:?}", stamp(&seg_path), stamp(&lama_path));
        Self {
            warnings,
            lama_failed: false,
            model_stamp,
            segmenter,
            lama,
            cache,
            ep,
        }
    }

    pub fn new_cv_only(cache_dir: PathBuf) -> Self {
        Self {
            warnings: vec!["Очистка без нейросетей (режим CV)".into()],
            lama_failed: false,
            model_stamp: String::new(),
            segmenter: None,
            lama: None,
            cache: CleanDiskCache::new(cache_dir, 48, 240),
            ep: "CPU-CV".to_string(),
        }
    }

    pub fn cache_mut(&mut self) -> &mut CleanDiskCache {
        &mut self.cache
    }

    pub fn has_lama(&self) -> bool {
        self.lama.is_some()
    }

    pub fn lama_ep(&self) -> Option<String> {
        self.lama.as_ref().map(|l| l.ep.to_string())
    }

    /// MA-11.2: Расчёт кандидата ретуши на независимом буфере без публикации и без обращения к кэшу.
    ///
    /// - Разделяет видимую разрешённую маску `A` и рабочую маску `G` (с контекстными полями).
    /// - Защищает отверстия и края страницы; пустую `A` отклоняет с `CleanerError::EmptyMask`.
    /// - Проверяет совпадение `base_pixels_sha256` (если передан непустой хеш).
    /// - Гарантирует 0 изменённых каналов вне `A` относительно `base_rgb`.
    pub fn compute_redraw_candidate(
        &mut self,
        base_rgb: &RgbImage,
        req: &RedrawCandidateRequest,
    ) -> Result<RedrawCandidateResult, CleanerError> {
        let t0 = Instant::now();
        let (pw, ph) = base_rgb.dimensions();
        if pw == 0 || ph == 0 {
            return Err(CleanerError::InvalidInput(
                "Пустое базовое изображение".into(),
            ));
        }
        if !req.base_pixels_sha256.trim().is_empty() {
            let actual_sha = miko_core::compute_rgb_pixels_sha256(base_rgb.as_raw(), pw, ph);
            if actual_sha != req.base_pixels_sha256 {
                return Err(CleanerError::InvalidInput(
                    "Несовпадение хеша пикселей основы B (base_pixels_sha256)".into(),
                ));
            }
        }

        let raster = rasterize_redraw_input(pw, ph, &req.mask, req.expand_px, req.requested_rect)?;
        let vr = raster.visible_rect;
        let vw = (vr[2] - vr[0]) as usize;
        let vh = (vr[3] - vr[1]) as usize;

        let base_pad = req.context_pad_px.clamp(16, 192);
        let base_gen_dilate = req.generator_dilate_px.min(8);
        let base_feather = req.feather_px.min(12);
        let (eff_pad, eff_gen_dilate, eff_feather, cv_iters, cv_omega) = match req.variant_index % 4
        {
            0 => (base_pad, base_gen_dilate, base_feather, 200usize, 1.78f32),
            1 => (
                base_pad.saturating_add(32).min(192),
                0u8,
                base_feather.min(1),
                240usize,
                1.82f32,
            ),
            2 => (
                base_pad.saturating_add(64).min(192),
                base_gen_dilate.saturating_add(2).min(8),
                base_feather.saturating_add(1).min(12),
                280usize,
                1.72f32,
            ),
            _ => (
                base_pad.saturating_sub(24).max(24),
                base_gen_dilate.saturating_add(1).min(8),
                base_feather.saturating_add(2).min(12),
                170usize,
                1.85f32,
            ),
        };

        let pwi = pw as i32;
        let phi = ph as i32;
        let cx0 = vr[0].saturating_sub(eff_pad as i32).clamp(0, pwi);
        let cy0 = vr[1].saturating_sub(eff_pad as i32).clamp(0, phi);
        let cx1 = vr[2].saturating_add(eff_pad as i32).clamp(cx0 + 1, pwi);
        let cy1 = vr[3].saturating_add(eff_pad as i32).clamp(cy0 + 1, phi);
        let context_rect = [cx0, cy0, cx1, cy1];
        let cw = (cx1 - cx0) as usize;
        let ch = (cy1 - cy0) as usize;
        let ox = (vr[0] - cx0) as usize;
        let oy = (vr[1] - cy0) as usize;

        // Строим рабочую маску генератора G в context_rect, не затрагивая защищённые отверстия
        let mut mask_a_in_ctx = vec![0u8; cw * ch];
        let mut protect_in_ctx = vec![0u8; cw * ch];
        for y in 0..vh {
            let dst = (oy + y) * cw + ox;
            let src = y * vw;
            mask_a_in_ctx[dst..dst + vw].copy_from_slice(&raster.mask_a[src..src + vw]);
            protect_in_ctx[dst..dst + vw].copy_from_slice(&raster.hole_protect[src..src + vw]);
        }
        let mut mask_g = if eff_gen_dilate > 0 {
            let mut dilated = dilate_ellipse(&mask_a_in_ctx, cw, ch, eff_gen_dilate as usize);
            for i in 0..(cw * ch) {
                if protect_in_ctx[i] > 0 {
                    dilated[i] = 0;
                }
            }
            dilated
        } else {
            mask_a_in_ctx.clone()
        };
        // Гарантируем, что вся видимая маска A целиком входит в G
        for y in 0..vh {
            let dst = (oy + y) * cw + ox;
            let src = y * vw;
            for x in 0..vw {
                if raster.mask_a[src + x] > 0 {
                    mask_g[dst + x] = 255;
                }
            }
        }
        let mask_g_nonzero = mask_g.iter().filter(|&&v| v > 0).count();

        // MA-12.2: Enforce explicit confirmation for occluded/bar/mosaic speculative reconstruction
        if req.method.is_restricted_occluded() && !req.speculative_confirmed {
            return Err(CleanerError::InvalidInput(
                "Режим «Реконструировать закрытую область» требует явного ручного подтверждения области 18+ и пометки «предположительная дорисовка»".into(),
            ));
        }

        let src_ctx_orig = copy_crop_rgb(base_rgb, context_rect);
        let art_analysis = analyze_art_ring(&src_ctx_orig, &mask_a_in_ctx, cw, ch);

        let (effective_method, auto_decision) = if req.method == RedrawMethod::SmartAuto {
            let decision = choose_smart_auto_profile(
                &art_analysis,
                self.lama.is_some(),
                &req.verified_profiles,
            );
            let resolved = match decision.chosen_method.as_str() {
                "fast_auto" => RedrawMethod::FastAuto,
                "fast_lama" => RedrawMethod::FastLama,
                "fast_cv" => RedrawMethod::FastCv,
                "smart_restore_bg" => RedrawMethod::SmartRestoreBg,
                "smart_continue_lines" => RedrawMethod::SmartContinueLines,
                _ => RedrawMethod::SmartRemoveText,
            };
            (resolved, Some(decision))
        } else {
            (req.method, None)
        };

        let (ctx_inpainted, executor, executor_ep, fallback_reason, scale_x, scale_y) =
            match effective_method {
                RedrawMethod::FastLama => {
                    let Some(ref mut lama) = self.lama else {
                        return Err(CleanerError::InvalidInput(
                            "Модель Anime-LaMa ONNX недоступна в текущем профиле".into(),
                        ));
                    };
                    let ep_str = lama.ep.to_string();
                    lama.set_shrink_cuda_arena(req.shrink_cuda_arena);
                    let res = lama.inpaint_candidate_crop(base_rgb, context_rect, &mask_g);
                    lama.set_shrink_cuda_arena(false);
                    let (buf, sx, sy) = res?;
                    (buf, RedrawExecutor::AnimeLama, ep_str, None, sx, sy)
                }
                RedrawMethod::FastAuto => {
                    if let Some(ref mut lama) = self.lama {
                        let ep_str = lama.ep.to_string();
                        lama.set_shrink_cuda_arena(req.shrink_cuda_arena);
                        let res = lama.inpaint_candidate_crop(base_rgb, context_rect, &mask_g);
                        lama.set_shrink_cuda_arena(false);
                        match res {
                            Ok((buf, sx, sy)) => {
                                (buf, RedrawExecutor::AnimeLama, ep_str, None, sx, sy)
                            }
                            Err(err) => {
                                let mut buf = src_ctx_orig.clone();
                                inpaint_laplace_sor(&mut buf, &mask_g, cw, ch, cv_iters, cv_omega);
                                (
                                    buf,
                                    RedrawExecutor::CvLaplace,
                                    "CPU-CV".to_string(),
                                    Some(format!("Откат на CV после сбоя Anime-LaMa: {err}")),
                                    1.0,
                                    1.0,
                                )
                            }
                        }
                    } else {
                        let mut buf = src_ctx_orig.clone();
                        inpaint_laplace_sor(&mut buf, &mask_g, cw, ch, cv_iters, cv_omega);
                        (
                            buf,
                            RedrawExecutor::CvLaplace,
                            "CPU-CV".to_string(),
                            Some("Модель Anime-LaMa не загружена; использован CV Laplace".into()),
                            1.0,
                            1.0,
                        )
                    }
                }
                RedrawMethod::FastCv => {
                    let mut buf = src_ctx_orig.clone();
                    inpaint_laplace_sor(&mut buf, &mask_g, cw, ch, cv_iters, cv_omega);
                    (
                        buf,
                        RedrawExecutor::CvLaplace,
                        "CPU-CV".to_string(),
                        None,
                        1.0,
                        1.0,
                    )
                }
                RedrawMethod::Artist => {
                    return Err(CleanerError::InvalidInput(
                        "Режим Artist выполняется через локальный адаптер ComfyUI (miko-server)"
                            .into(),
                    ));
                }
                smart_m => {
                    let mode = smart_m.smart_mode().unwrap_or(SmartMode::RemoveText);
                    let wants_lama_seed =
                        matches!(mode, SmartMode::RemoveText | SmartMode::ReconstructOccluded);
                    let (lama_seed, exec_kind, ep_str, fb, sx, sy) = if wants_lama_seed {
                        if let Some(ref mut lama) = self.lama {
                            let ep_s = lama.ep.to_string();
                            lama.set_shrink_cuda_arena(req.shrink_cuda_arena);
                            let r = lama.inpaint_candidate_crop(base_rgb, context_rect, &mask_g);
                            lama.set_shrink_cuda_arena(false);
                            match r {
                                Ok((buf, sx, sy)) => (
                                    Some(buf),
                                    RedrawExecutor::SmartHybridLama,
                                    format!("Smart+{ep_s}"),
                                    None,
                                    sx,
                                    sy,
                                ),
                                Err(err) => (
                                    None,
                                    RedrawExecutor::SmartLocal,
                                    "Smart-CPU".to_string(),
                                    Some(format!(
                                    "Smart перешёл на локальный CV-контур после сбоя LaMa: {err}"
                                )),
                                    1.0,
                                    1.0,
                                ),
                            }
                        } else {
                            (
                                None,
                                RedrawExecutor::SmartLocal,
                                "Smart-CPU".to_string(),
                                None,
                                1.0,
                                1.0,
                            )
                        }
                    } else {
                        (
                            None,
                            RedrawExecutor::SmartLocal,
                            "Smart-CPU".to_string(),
                            None,
                            1.0,
                            1.0,
                        )
                    };

                    let buf = run_smart_inpaint(
                        &src_ctx_orig,
                        lama_seed.as_deref(),
                        &mask_a_in_ctx,
                        &mask_g,
                        cw,
                        ch,
                        mode,
                        req.variant_index,
                        &art_analysis,
                    );
                    (buf, exec_kind, ep_str, fb, sx, sy)
                }
            };

        // Извлекаем candidate_crop для visible_rect и смешиваем строго внутри A на независимом буфере
        let base_crop = copy_crop_rgb(base_rgb, vr);
        let mut candidate_crop = vec![0u8; vw * vh * 3];
        for y in 0..vh {
            let src = ((oy + y) * cw + ox) * 3;
            let dst = y * vw * 3;
            candidate_crop[dst..dst + vw * 3].copy_from_slice(&ctx_inpainted[src..src + vw * 3]);
        }

        let (patch_rgb, changed_outside_a) = blend_candidate_strict_a(
            &base_crop,
            &candidate_crop,
            &raster.mask_a,
            vr,
            pw as usize,
            ph as usize,
            eff_feather,
        );

        // Build post-blend context crop for exact R03.5 metrics before JPEG & text rendering
        let mut ctx_after = src_ctx_orig;
        for y in 0..vh {
            let dst = ((oy + y) * cw + ox) * 3;
            let src = y * vw * 3;
            ctx_after[dst..dst + vw * 3].copy_from_slice(&patch_rgb[src..src + vw * 3]);
        }
        let metrics = compute_r035_metrics(
            &ctx_after,
            &mask_a_in_ctx,
            cw,
            ch,
            changed_outside_a,
            &art_analysis,
        );
        let speculative_reconstruction =
            req.method.is_restricted_occluded() || req.speculative_confirmed;
        let speculative_label =
            speculative_reconstruction.then(|| "Предположительная дорисовка".to_string());

        let transform = RedrawTransform {
            page_width: pw,
            page_height: ph,
            visible_rect: vr,
            context_rect,
            padding: [vr[0] - cx0, vr[1] - cy0, cx1 - vr[2], cy1 - vr[3]],
            scale_x,
            scale_y,
        };

        Ok(RedrawCandidateResult {
            rect: vr,
            patch_rgb,
            mask_a: raster.mask_a,
            mask_a_nonzero: raster.nonzero_a,
            mask_g_nonzero,
            executor,
            executor_ep,
            resolved_method: effective_method.as_str().to_string(),
            fallback_reason,
            transform,
            effective_context_pad_px: eff_pad,
            effective_generator_dilate_px: eff_gen_dilate,
            effective_feather_px: eff_feather,
            changed_outside_a,
            art_analysis,
            auto_decision,
            metrics,
            speculative_reconstruction,
            speculative_label,
            elapsed_ms: t0.elapsed().as_millis(),
        })
    }

    /// Строит бинарную маску текста (`0`/`255`) по всем активным блокам страницы.
    pub fn build_text_mask(
        &self,
        img: &RgbImage,
        blocks: &[TextBlock],
        neural_mask: Option<&[u8]>,
        opts: &CleanOptions,
    ) -> Vec<u8> {
        let (w, h) = img.dimensions();
        let wu = w as usize;
        let hu = h as usize;
        let mut full_mask = vec![0u8; wu * hu];
        if wu == 0 || hu == 0 {
            return full_mask;
        }
        let nn_slice = neural_mask.filter(|nm| nm.len() >= wu * hu);

        for blk in blocks {
            if is_block_skipped(blk, opts.skip_untranslated) {
                continue;
            }
            let cpoly = clipped_block_polygon(blk, w as i32, h as i32);
            let rect = block_crop_rect(blk, cpoly.as_deref(), w as i32, h as i32, 24);
            let x0 = rect[0] as usize;
            let y0 = rect[1] as usize;
            let cw = (rect[2] - rect[0]) as usize;
            let ch = (rect[3] - rect[1]) as usize;
            let crop_rgb = copy_crop_rgb(img, rect);
            let nn_crop = nn_slice.map(|nm| copy_crop_u8(nm, wu, rect));

            let crop_mask = if let Some(mask) = outlined_text_mask(&crop_rgb, cw, ch, rect, blk) {
                mask
            } else if let Some(ref poly) = cpoly {
                let (m, _) = build_tract_a_crop_mask(
                    &crop_rgb,
                    cw,
                    ch,
                    rect[0],
                    rect[1],
                    blk,
                    poly,
                    nn_crop.as_deref(),
                    opts.dilate_size,
                );
                m
            } else {
                let (m, _) = build_tract_b_crop_mask(
                    &crop_rgb,
                    cw,
                    ch,
                    rect[0],
                    rect[1],
                    blk,
                    nn_crop.as_deref(),
                    opts.dilate_size,
                );
                m
            };

            for ry in 0..ch {
                let dst_row = (y0 + ry) * wu + x0;
                let src_row = ry * cw;
                for rx in 0..cw {
                    if crop_mask[src_row + rx] > 0 {
                        full_mask[dst_row + rx] = 255;
                    }
                }
            }
        }

        // Ручная кисть пользователя (add / erase) имеет абсолютный приоритет поверх авто-маски
        for blk in blocks {
            if is_block_skipped(blk, opts.skip_untranslated) {
                continue;
            }
            if let Some(ref strokes) = blk.custom_mask_strokes {
                for s in strokes {
                    let val = if s.mode.eq_ignore_ascii_case("erase") {
                        0
                    } else {
                        255
                    };
                    draw_circle(&mut full_mask, wu, hu, s.x, s.y, s.r.clamp(1, 80), val);
                }
            }
        }

        // MA-10.2: защищённые области SFX исключаются из маски очистки до инпейнтинга
        for excl in &opts.sfx_exclusions {
            let x0 = (excl.rect[0] as usize).min(wu);
            let y0 = (excl.rect[1] as usize).min(hu);
            let x1 = (excl.rect[2] as usize).min(wu);
            let y1 = (excl.rect[3] as usize).min(hu);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            for ry in y0..y1 {
                let row = ry * wu;
                for rx in x0..x1 {
                    full_mask[row + rx] = 0;
                }
            }
        }

        full_mask
    }

    pub fn clean_image(
        &mut self,
        img: &RgbImage,
        blocks: &[TextBlock],
        opts: &CleanOptions,
        src_file: Option<&str>,
        src_mtime: i64,
    ) -> Result<CleanPageResult, CleanerError> {
        let t_total = Instant::now();
        let active_blocks = blocks
            .iter()
            .filter(|b| !is_block_skipped(b, opts.skip_untranslated))
            .count();

        let cache_key = if opts.use_cache {
            src_file.map(|sf| {
                let backend = format!(
                    "{CLEAN_ALGO_VERSION}/{}/{}/{}/{}/{}/{:?}",
                    self.ep,
                    self.model_stamp,
                    opts.use_neural_segmenter && self.segmenter.is_some(),
                    opts.neural_conf.to_bits(),
                    self.lama.is_some(),
                    img.dimensions()
                );
                let eff_source_sha = opts.source_sha256.clone().unwrap_or_else(|| {
                    miko_core::compute_rgb_pixels_sha256(img.as_raw(), img.width(), img.height())
                });
                let eff_sfx_hash = miko_core::compute_sfx_exclusion_hash(&opts.sfx_exclusions);
                compute_clean_state_hash_v2(
                    blocks,
                    sf,
                    src_mtime,
                    opts.dilate_size,
                    &backend,
                    &opts.pipeline_mode,
                    opts.skip_untranslated,
                    &eff_source_sha,
                    &eff_sfx_hash,
                )
            })
        } else {
            None
        };

        if let Some(ref key) = cache_key {
            if let Some(cached_img) = self
                .cache
                .get(key)
                .filter(|c| c.dimensions() == img.dimensions())
            {
                return Ok(CleanPageResult {
                    cleaned: cached_img,
                    mask_nonzero: 0,
                    blocks_cleaned: active_blocks,
                    timings: CleanTimings {
                        ep: self.ep.clone(),
                        seg_ms: 0,
                        mask_ms: 0,
                        inpaint_ms: 0,
                        total_ms: t_total.elapsed().as_millis(),
                        cache_hit: true,
                    },
                });
            }
        }

        let t_seg = Instant::now();
        let neural_mask = if opts.use_neural_segmenter {
            if let Some(ref mut seg) = self.segmenter {
                Some(seg.segment_page_with_shrink(img, opts.neural_conf, opts.shrink_cuda_arena)?)
            } else {
                None
            }
        } else {
            None
        };
        let seg_ms = t_seg.elapsed().as_millis();

        if let Some(ref mut lama) = self.lama {
            lama.set_shrink_cuda_arena(opts.shrink_cuda_arena);
        }
        self.lama_failed = false;
        let mut res = self.clean_image_with_neural_mask(img, blocks, neural_mask.as_deref(), opts);
        if let Some(ref mut lama) = self.lama {
            lama.set_shrink_cuda_arena(false);
        }
        res.timings.seg_ms = seg_ms;
        res.timings.total_ms = t_total.elapsed().as_millis();

        if let Some(key) = cache_key.as_ref().filter(|_| !self.lama_failed) {
            if let Err(e) = self.cache.put_shared(key, res.cleaned.clone()) {
                tracing::warn!("Пропущена запись кэша очистки: {e}");
            }
        }

        Ok(res)
    }

    /// Детерминированная очистка страницы с переданной (опционально синтетической в тестах) нейро-маской.
    pub fn clean_image_with_neural_mask(
        &mut self,
        img: &RgbImage,
        blocks: &[TextBlock],
        neural_mask: Option<&[u8]>,
        opts: &CleanOptions,
    ) -> CleanPageResult {
        let t_total = Instant::now();
        let (w, h) = img.dimensions();
        let wu = w as usize;

        let t_mask = Instant::now();
        let full_mask = self.build_text_mask(img, blocks, neural_mask, opts);
        let mask_ms = t_mask.elapsed().as_millis();
        let mask_nonzero = full_mask.iter().filter(|&&v| v > 0).count();

        let t_inpaint = Instant::now();
        let mut cleaned = img.clone();
        let orig_raw = img.as_raw();
        let nn_slice = neural_mask.filter(|nm| nm.len() >= wu * (h as usize));
        let mut blocks_cleaned = 0usize;

        for blk in blocks {
            if is_block_skipped(blk, opts.skip_untranslated) {
                continue;
            }
            blocks_cleaned += 1;

            let cpoly = clipped_block_polygon(blk, w as i32, h as i32);
            let rect = block_crop_rect(blk, cpoly.as_deref(), w as i32, h as i32, 24);
            let x0 = rect[0] as usize;
            let y0 = rect[1] as usize;
            let cw = (rect[2] - rect[0]) as usize;
            let ch = (rect[3] - rect[1]) as usize;
            let n = cw * ch;

            // Строим СОБСТВЕННУЮ маску текущего блока (чтобы `pad=24` никогда не захватывал чужую `full_mask`
            // соседнего сдвоенного баббла как мнимую `outside_mask` — именно это давало серый след `224` на `005.webp`!),
            // с наложением ручных кистей `add` / `erase` текущего блока и глобального `full_mask` (для учёта ластика).
            let orig_crop_rgb = copy_crop_rgb(img, rect);
            let nn_crop = nn_slice.map(|nm| copy_crop_u8(nm, wu, rect));
            let mut tract_b_safe_cav: Option<Vec<u8>> = None;
            let outlined = outlined_text_mask(&orig_crop_rgb, cw, ch, rect, blk);
            let cpoly = cpoly.filter(|_| outlined.is_none());
            let mut crop_mask = if let Some(mask) = outlined {
                mask
            } else if let Some(ref poly) = cpoly {
                let (m, _) = build_tract_a_crop_mask(
                    &orig_crop_rgb,
                    cw,
                    ch,
                    rect[0],
                    rect[1],
                    blk,
                    poly,
                    nn_crop.as_deref(),
                    opts.dilate_size,
                );
                m
            } else {
                let (m, cav) = build_tract_b_crop_mask(
                    &orig_crop_rgb,
                    cw,
                    ch,
                    rect[0],
                    rect[1],
                    blk,
                    nn_crop.as_deref(),
                    opts.dilate_size,
                );
                tract_b_safe_cav = cav;
                m
            };
            if let Some(ref strokes) = blk.custom_mask_strokes {
                for s in strokes {
                    let val = if s.mode.eq_ignore_ascii_case("erase") {
                        0
                    } else {
                        255
                    };
                    draw_circle(
                        &mut crop_mask,
                        cw,
                        ch,
                        s.x - rect[0],
                        s.y - rect[1],
                        s.r.clamp(1, 80),
                        val,
                    );
                }
            }
            let global_crop_mask = copy_crop_u8(&full_mask, wu, rect);
            for i in 0..n {
                if global_crop_mask[i] == 0 {
                    crop_mask[i] = 0;
                }
            }
            if !crop_mask.iter().any(|&v| v > 0) {
                continue;
            }

            let mut crop_rgb = copy_crop_rgb(&cleaned, rect);
            if let Some(ref poly) = cpoly {
                let local_poly: Vec<[i32; 2]> = poly
                    .iter()
                    .map(|&[px, py]| [px - rect[0], py - rect[1]])
                    .collect();
                let raw_poly_mask = fill_polygon(&local_poly, cw, ch);
                let mut poly_mask = build_effective_poly_mask(
                    &crop_rgb,
                    cw,
                    ch,
                    rect[0],
                    rect[1],
                    blk,
                    &local_poly,
                );

                let mut inside_mask = vec![0u8; n];
                let mut outside_mask = vec![0u8; n];
                let mut has_inside = false;
                let mut has_outside = false;
                for i in 0..n {
                    if crop_mask[i] == 0 {
                        continue;
                    }
                    if poly_mask[i] > 0 {
                        inside_mask[i] = 255;
                        has_inside = true;
                    } else {
                        outside_mask[i] = 255;
                        has_outside = true;
                    }
                }

                // Если компонента `outside_mask` примыкает к светлой полости или сама окружена светлым перешейком
                // сдвоенного баббла (как `005.webp #3 "Huh?"` рядом с тёмными волосами), переводим её в `inside_mask`,
                // чтобы серый внешний фон с волос/рубашки НИКОГДА не затекал Лапласом внутрь белого баббла!
                if has_outside {
                    let probe_inner = erode_ellipse(&poly_mask, cw, ch, 2);
                    let probe_ref = if probe_inner.iter().any(|&v| v > 0) {
                        &probe_inner
                    } else {
                        &poly_mask
                    };
                    let probe_p75 =
                        selector_lum_percentile(&crop_rgb, probe_ref, 75).unwrap_or(255);
                    if probe_p75 >= 225 {
                        let out_cc = connected_components(&outside_mask, cw, ch);
                        if !out_cc.stats.is_empty() {
                            let mut promote_lbl = vec![false; out_cc.stats.len() + 1];
                            for st in &out_cc.stats {
                                let x_a = st.left.saturating_sub(4);
                                let y_a = st.top.saturating_sub(4);
                                let x_b = (st.left + st.width + 4).min(cw);
                                let y_b = (st.top + st.height + 4).min(ch);
                                let mut ext_non_wall_cnt = 0usize;
                                let mut ext_white_cnt = 0usize;
                                for ry in y_a..y_b {
                                    let row = ry * cw;
                                    for rx in x_a..x_b {
                                        let k = row + rx;
                                        // Оцениваем СТРОГО внешний контекст за пределами `poly_mask` (`poly_mask[k] == 0`),
                                        // чтобы не перепутать нависающий наружу на тёмный фон штрих с белым перешейком баббла!
                                        if poly_mask[k] > 0 || crop_mask[k] != 0 {
                                            continue;
                                        }
                                        let lum = rgb_lum(
                                            crop_rgb[k * 3],
                                            crop_rgb[k * 3 + 1],
                                            crop_rgb[k * 3 + 2],
                                        );
                                        if lum >= 75 {
                                            ext_non_wall_cnt += 1;
                                            if lum >= 230 {
                                                ext_white_cnt += 1;
                                            }
                                        }
                                    }
                                }
                                if ext_non_wall_cnt >= 6
                                    && ext_white_cnt * 100 >= ext_non_wall_cnt * 60
                                {
                                    promote_lbl[st.label as usize] = true;
                                }
                            }
                            has_outside = false;
                            for (i, &lbl) in out_cc.labels.iter().enumerate() {
                                if lbl > 0 {
                                    if promote_lbl[lbl as usize] {
                                        outside_mask[i] = 0;
                                        inside_mask[i] = 255;
                                        poly_mask[i] = 255;
                                        has_inside = true;
                                    } else {
                                        has_outside = true;
                                    }
                                }
                            }
                        }
                    }
                }

                // 1. Очистка текста ВНУТРИ баббла: чистая плоская заливка для белых/однотонных бабблов (PanelCleaner),
                //    а для реальных градиентов — экранированный Лаплас SOR с Anti-Stain Guard!
                if has_inside {
                    let interior_only = erode_ellipse(&poly_mask, cw, ch, 2);
                    let mut clean_interior_sel = vec![0u8; n];
                    let mut interior_cnt = 0usize;
                    for i in 0..n {
                        if interior_only[i] > 0 && crop_mask[i] == 0 {
                            clean_interior_sel[i] = 255;
                            interior_cnt += 1;
                        }
                    }
                    if interior_cnt == 0 {
                        for i in 0..n {
                            if poly_mask[i] > 0 && crop_mask[i] == 0 {
                                clean_interior_sel[i] = 255;
                            }
                        }
                    }
                    let (bg_rgb, is_flat_bubble) =
                        evaluate_flat_bubble_bg(&crop_rgb, &clean_interior_sel);
                    let bg_lum = rgb_lum(bg_rgb[0], bg_rgb[1], bg_rgb[2]);

                    if is_flat_bubble {
                        fill_masked_with_rgb(&mut crop_rgb, &inside_mask, bg_rgb);
                    } else {
                        let mut work_in = crop_rgb.clone();
                        // Экранируем И внешность, И любые тёмные пиксели контура/волос/чиби внутри `poly_mask`,
                        // чтобы чёрный цвет (0..30) никогда не диффундировал серым туманом в светлый баббл!
                        for i in 0..n {
                            let r = work_in[i * 3];
                            let g = work_in[i * 3 + 1];
                            let b = work_in[i * 3 + 2];
                            let lum = rgb_lum(r, g, b);
                            let dark_stain_on_light_bg =
                                bg_lum >= 175 && lum < bg_lum.saturating_sub(34);
                            if poly_mask[i] == 0 || (inside_mask[i] == 0 && dark_stain_on_light_bg)
                            {
                                work_in[i * 3] = bg_rgb[0];
                                work_in[i * 3 + 1] = bg_rgb[1];
                                work_in[i * 3 + 2] = bg_rgb[2];
                            }
                        }
                        let used_lama = if let Some(ref mut lama) = self.lama {
                            let result = lama.inpaint_crop_rgb(&mut work_in, &inside_mask, cw, ch);
                            self.lama_result(result).is_some()
                        } else {
                            false
                        };
                        if !used_lama {
                            inpaint_laplace_sor(&mut work_in, &inside_mask, cw, ch, 180, 1.75);
                        }
                        let min_floor = if bg_lum >= 195 {
                            bg_lum.saturating_sub(24)
                        } else {
                            0
                        };
                        for i in 0..n {
                            if inside_mask[i] > 0 {
                                let mut r = work_in[i * 3];
                                let mut g = work_in[i * 3 + 1];
                                let mut b = work_in[i * 3 + 2];
                                if min_floor > 0 && rgb_lum(r, g, b) < min_floor {
                                    r = r.max(min_floor);
                                    g = g.max(min_floor);
                                    b = b.max(min_floor);
                                }
                                crop_rgb[i * 3] = r;
                                crop_rgb[i * 3 + 1] = g;
                                crop_rgb[i * 3 + 2] = b;
                            }
                        }
                    }
                }

                // 2. Zero-Bleed Context Shielding + Hermite Wall Bridge для нависающих штрихов СНАРУЖИ
                if has_outside {
                    let mut shield_bubble = poly_mask.clone();
                    for i in 0..n {
                        if raw_poly_mask[i] > 0 {
                            shield_bubble[i] = 255;
                        }
                    }
                    let ext_ring = dilate_ellipse(&shield_bubble, cw, ch, 16);
                    let mut ext_sel = vec![0u8; n];
                    for i in 0..n {
                        if ext_ring[i] > 0 && shield_bubble[i] == 0 && crop_mask[i] == 0 {
                            ext_sel[i] = 255;
                        }
                    }
                    let ext_bg = compute_rgb_median_and_std(&crop_rgb, &ext_sel)
                        .map(|(c, _)| c)
                        .unwrap_or([245, 245, 245]);

                    let mut work_out = crop_rgb.clone();
                    // Забиваем внутренность баббла внешним цветом, чтобы белый цвет не вытекал наружу!
                    fill_masked_with_rgb(&mut work_out, &shield_bubble, ext_bg);
                    let used_lama = if let Some(ref mut lama) = self.lama {
                        let result = lama.inpaint_crop_rgb(&mut work_out, &outside_mask, cw, ch);
                        self.lama_result(result).is_some()
                    } else {
                        false
                    };
                    if !used_lama {
                        inpaint_laplace_sor(&mut work_out, &outside_mask, cw, ch, 160, 1.75);
                    }
                    for i in 0..n {
                        if outside_mask[i] > 0 {
                            crop_rgb[i * 3] = work_out[i * 3];
                            crop_rgb[i * 3 + 1] = work_out[i * 3 + 1];
                            crop_rgb[i * 3 + 2] = work_out[i * 3 + 2];
                        }
                    }

                    // Замыкаем разорванную стенку баббла сплайном Эрмита
                    repair_broken_bubble_walls(
                        &mut crop_rgb,
                        cw,
                        ch,
                        &crop_mask,
                        &raw_poly_mask,
                        &local_poly,
                    );
                }
            } else {
                // Tract B:
                // Путь B1 (`!is_free_text` с доказанной замкнутой белой полостью `safe_cav`) -> чистая плоская заливка строго внутри полости;
                // Путь B2 (`is_free_text` или безрамочный баббл на фоне/скринтоне) -> ТОЛЬКО нейро-инпейнтинг Anime-LaMa (или Laplace SOR), без белых квадратов!
                let mut did_flat_fill = false;
                if !blk.is_free_text {
                    if let Some(ref safe_cav) = tract_b_safe_cav {
                        let mut cav_sel = vec![0u8; n];
                        let mut cav_cnt = 0usize;
                        for i in 0..n {
                            if safe_cav[i] > 0 && crop_mask[i] == 0 {
                                cav_sel[i] = 255;
                                cav_cnt += 1;
                            }
                        }
                        if cav_cnt >= 12 {
                            let (bg_rgb, is_flat) = evaluate_flat_bubble_bg(&crop_rgb, &cav_sel);
                            if is_flat && rgb_lum(bg_rgb[0], bg_rgb[1], bg_rgb[2]) >= 228 {
                                fill_masked_with_rgb(&mut crop_rgb, &crop_mask, bg_rgb);
                                did_flat_fill = true;
                            }
                        }
                    }
                }
                if !did_flat_fill {
                    let lama_res = if let Some(ref mut lama) = self.lama {
                        let result = lama.inpaint_on_page(&cleaned, rect, &crop_mask);
                        self.lama_result(result)
                    } else {
                        None
                    };
                    if let Some(inpainted) = lama_res {
                        crop_rgb = inpainted;
                    } else {
                        inpaint_laplace_sor(&mut crop_rgb, &crop_mask, cw, ch, 160, 1.75);
                    }
                }
            }

            let dst_raw = cleaned.as_mut();
            for ry in 0..ch {
                let dst_row = ((y0 + ry) * wu + x0) * 3;
                let src_row = ry * cw * 3;
                let m_row = ry * cw;
                for rx in 0..cw {
                    if crop_mask[m_row + rx] > 0 {
                        let d = dst_row + rx * 3;
                        let s = src_row + rx * 3;
                        dst_raw[d] = crop_rgb[s];
                        dst_raw[d + 1] = crop_rgb[s + 1];
                        dst_raw[d + 2] = crop_rgb[s + 2];
                    }
                }
            }
        }

        // Гарантируем, что пиксели вне `full_mask` (в т.ч. после erase-кисти) остаются побайтово оригинальными
        let dst_raw = cleaned.as_mut();
        for (i, &m) in full_mask.iter().enumerate() {
            if m == 0 {
                dst_raw[i * 3] = orig_raw[i * 3];
                dst_raw[i * 3 + 1] = orig_raw[i * 3 + 1];
                dst_raw[i * 3 + 2] = orig_raw[i * 3 + 2];
            }
        }

        let inpaint_ms = t_inpaint.elapsed().as_millis();
        CleanPageResult {
            cleaned: std::sync::Arc::new(cleaned),
            mask_nonzero,
            blocks_cleaned,
            timings: CleanTimings {
                ep: self.ep.clone(),
                seg_ms: 0,
                mask_ms,
                inpaint_ms,
                total_ms: t_total.elapsed().as_millis(),
                cache_hit: false,
            },
        }
    }
}

#[test]
fn outline_on_gray_is_removed_without_touching_neighbor_or_white_balloon() {
    let (w, h) = (92, 140);
    let mut pixels = vec![170; w * h * 3];
    for y in (25..115).step_by(20) {
        for row in y - 5..y + 13 {
            for x in 35..53 {
                let i = 3 * (row * w + x);
                pixels[i..i + 3].fill(if (40..48).contains(&x) && (y..y + 8).contains(&row) {
                    0
                } else {
                    255
                });
            }
        }
    }
    let b = TextBlock {
        bbox: [15, 15, 77, 125],
        bubble_polygon: Some(vec![[15, 15], [77, 15], [77, 125], [15, 125]]),
        ..Default::default()
    };
    let mask = outlined_text_mask(&pixels, w, h, [0, 0, 92, 140], &b).unwrap();
    assert_eq!(mask[25 * w + 35], 255);
    assert_eq!(mask[25 * w + 10], 0);
    for p in &mut pixels {
        if *p == 170 {
            *p = 255;
        }
    }
    assert!(outlined_text_mask(&pixels, w, h, [0, 0, 92, 140], &b).is_none());
}
