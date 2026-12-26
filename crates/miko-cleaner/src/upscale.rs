//! MA-12.4: Separate detail & upscale processor with Lanczos3 baseline comparison,
//! togglable local edge/line correction, overlapping tiles with strict margin cropping,
//! and decoded-size quotas. Never alters base page coordinates.
use image::{imageops::FilterType, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MAX_UPSCALE_SOURCE_PIXELS: u64 = 48_000_000;
pub const MAX_UPSCALE_OUTPUT_PIXELS: u64 = 67_108_864; // 64 MP decoded quota
pub const MAX_UPSCALE_OUTPUT_DIM: u32 = 16_384;
pub const DEFAULT_TILE_SIZE: u32 = 512;
pub const DEFAULT_TILE_OVERLAP: u32 = 32;

#[derive(Debug, Error)]
pub enum UpscaleError {
    #[error("Некорректные размеры для увеличения: {0}")]
    InvalidDimensions(String),
    #[error("Превышена квота декодированного размера: {0}")]
    QuotaExceeded(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscaleMode {
    /// Standard Lanczos3 reference scaling.
    Lanczos,
    /// Lanczos3 + togglable local detail correction (edge-aware line/text enhancement
    /// with flat-area / halftone noise guard).
    DetailEnhance,
}

impl UpscaleMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lanczos => "lanczos",
            Self::DetailEnhance => "detail_enhance",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpscaleConfig {
    pub mode: UpscaleMode,
    /// Target output width/height (`None` uses `scale`).
    pub target_width: Option<u32>,
    pub target_height: Option<u32>,
    /// Uniform scale factor `1.0..=4.0` when explicit target dims are omitted.
    pub scale: f32,
    /// Enable/disable local edge & small-text detail correction (false == pure Lanczos).
    pub local_correction: bool,
    /// Local correction strength `0.0..=1.0` (ignored when `local_correction == false`).
    pub correction_strength: f32,
    /// Source tile dimension (`256..=1024`).
    pub tile_size: u32,
    /// Overlap margin in source pixels (`16..=64`), cropped cleanly after each tile.
    pub tile_overlap: u32,
}

impl Default for UpscaleConfig {
    fn default() -> Self {
        Self {
            mode: UpscaleMode::DetailEnhance,
            target_width: None,
            target_height: None,
            scale: 2.0,
            local_correction: true,
            correction_strength: 0.45,
            tile_size: DEFAULT_TILE_SIZE,
            tile_overlap: DEFAULT_TILE_OVERLAP,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpscaleMetrics {
    pub source_width: u32,
    pub source_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub decoded_output_pixels: u64,
    pub tiles_processed: usize,
    pub tile_size: u32,
    pub tile_overlap: u32,
    pub local_correction_applied: bool,
    /// Mean absolute per-channel difference against pure Lanczos3 baseline (0.0 when disabled).
    pub mean_diff_vs_lanczos: f32,
    /// Edge sharpness metric on output vs pure Lanczos3 baseline (higher = crisper diagonals/text).
    pub sharpness_output: f32,
    pub sharpness_lanczos: f32,
    pub elapsed_ms: u128,
}

pub struct UpscaleResult {
    pub output: RgbImage,
    pub lanczos_baseline: Option<RgbImage>,
    pub metrics: UpscaleMetrics,
}

/// Validates source and target decoded pixel budgets BEFORE allocating any large output buffer.
pub fn resolve_and_validate_upscale_dims(
    src_w: u32,
    src_h: u32,
    cfg: &UpscaleConfig,
) -> Result<(u32, u32), UpscaleError> {
    if src_w == 0 || src_h == 0 {
        return Err(UpscaleError::InvalidDimensions(
            "Исходное изображение пустое".into(),
        ));
    }
    let src_px = (src_w as u64).saturating_mul(src_h as u64);
    if src_px > MAX_UPSCALE_SOURCE_PIXELS {
        return Err(UpscaleError::QuotaExceeded(format!(
            "Исходник {src_w}×{src_h} ({src_px} пикс.) превышает лимит {MAX_UPSCALE_SOURCE_PIXELS}"
        )));
    }
    let (out_w, out_h) = match (cfg.target_width, cfg.target_height) {
        (Some(tw), Some(th)) => (tw, th),
        (Some(tw), None) => {
            let ratio = tw as f64 / src_w as f64;
            (tw, (src_h as f64 * ratio).round().max(1.0) as u32)
        }
        (None, Some(th)) => {
            let ratio = th as f64 / src_h as f64;
            ((src_w as f64 * ratio).round().max(1.0) as u32, th)
        }
        (None, None) => {
            if !cfg.scale.is_finite() || !(1.0..=4.0).contains(&cfg.scale) {
                return Err(UpscaleError::InvalidDimensions(
                    "Масштаб должен быть в диапазоне 1.0..=4.0".into(),
                ));
            }
            (
                (src_w as f64 * cfg.scale as f64).round().max(1.0) as u32,
                (src_h as f64 * cfg.scale as f64).round().max(1.0) as u32,
            )
        }
    };

    if out_w == 0 || out_h == 0 || out_w > MAX_UPSCALE_OUTPUT_DIM || out_h > MAX_UPSCALE_OUTPUT_DIM
    {
        return Err(UpscaleError::QuotaExceeded(format!(
            "Выходной размер {out_w}×{out_h} превышает лимит стороны {MAX_UPSCALE_OUTPUT_DIM} px"
        )));
    }
    let out_px = (out_w as u64).saturating_mul(out_h as u64);
    if out_px > MAX_UPSCALE_OUTPUT_PIXELS {
        return Err(UpscaleError::QuotaExceeded(format!(
            "Выходной буфер {out_w}×{out_h} ({out_px} пикс.) превышает квоту {MAX_UPSCALE_OUTPUT_PIXELS} пикс."
        )));
    }
    Ok((out_w, out_h))
}

#[inline]
fn px_lum(p: &Rgb<u8>) -> f32 {
    (77.0 * p[0] as f32 + 150.0 * p[1] as f32 + 29.0 * p[2] as f32) / 256.0
}

/// Edge-aware local correction on an already-upscaled tile:
/// enhances diagonal line-art and small Cyrillic glyph strokes while suppressing ringing on
/// flat paper/tones and avoiding amplification of fine halftone dot noise.
fn apply_local_detail_correction(img: &mut RgbImage, strength: f32) {
    let s = strength.clamp(0.0, 1.0);
    if s <= 1e-4 {
        return;
    }
    let (w, h) = img.dimensions();
    if w < 3 || h < 3 {
        return;
    }
    let src = img.clone();
    let amount = 0.85 * s;

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let c = *src.get_pixel(x, y);
            let n = *src.get_pixel(x, y - 1);
            let so = *src.get_pixel(x, y + 1);
            let we = *src.get_pixel(x - 1, y);
            let ea = *src.get_pixel(x + 1, y);
            let nw = *src.get_pixel(x - 1, y - 1);
            let ne = *src.get_pixel(x + 1, y - 1);
            let sw = *src.get_pixel(x - 1, y + 1);
            let se = *src.get_pixel(x + 1, y + 1);

            let lc = px_lum(&c);
            let ln = px_lum(&n);
            let ls = px_lum(&so);
            let lw = px_lum(&we);
            let le = px_lum(&ea);
            let lnw = px_lum(&nw);
            let lne = px_lum(&ne);
            let lsw = px_lum(&sw);
            let lse = px_lum(&se);

            // Local neighborhood min/max for anti-ringing clamping (prevents halos around fine Cyrillic!)
            let l_min = lc
                .min(ln)
                .min(ls)
                .min(lw)
                .min(le)
                .min(lnw)
                .min(lne)
                .min(lsw)
                .min(lse);
            let l_max = lc
                .max(ln)
                .max(ls)
                .max(lw)
                .max(le)
                .max(lnw)
                .max(lne)
                .max(lsw)
                .max(lse);
            let local_contrast = l_max - l_min;
            // Skip completely flat paper/tone regions so smooth areas stay noiseless
            if local_contrast < 14.0 {
                continue;
            }

            // 3x3 Gaussian blur reference
            let blur_l = (lc * 4.0 + (ln + ls + lw + le) * 2.0 + (lnw + lne + lsw + lse)) / 16.0;
            let detail = lc - blur_l;
            if detail.abs() < 3.0 {
                continue;
            }

            // Clamp delta strictly so black strokes never overshoot white halo and vice versa
            let boost = (detail * amount).clamp(-26.0, 26.0);
            let target_l = (lc + boost).clamp((l_min - 4.0).max(0.0), (l_max + 4.0).min(255.0));
            let delta = target_l - lc;

            let out = img.get_pixel_mut(x, y);
            for ch in 0..3 {
                out[ch] = (c[ch] as f32 + delta).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Computes total edge-gradient energy per pixel over an image (higher = sharper edges/diagonals/text).
pub fn measure_edge_sharpness(img: &RgbImage) -> f32 {
    let (w, h) = img.dimensions();
    if w < 2 || h < 2 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let total = ((w - 1) as usize) * ((h - 1) as usize);
    for y in 0..(h - 1) {
        for x in 0..(w - 1) {
            let l0 = px_lum(img.get_pixel(x, y)) as f64;
            let lx = px_lum(img.get_pixel(x + 1, y)) as f64;
            let ly = px_lum(img.get_pixel(x, y + 1)) as f64;
            let g = (lx - l0).hypot(ly - l0);
            if g >= 8.0 {
                sum += g;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        (sum / total as f64) as f32
    }
}

fn upscale_tiled_internal(
    src: &RgbImage,
    out_w: u32,
    out_h: u32,
    tile_size: u32,
    tile_overlap: u32,
    apply_correction: bool,
    correction_strength: f32,
) -> (RgbImage, usize) {
    let (src_w, src_h) = src.dimensions();
    let scale_x = out_w as f64 / src_w as f64;
    let scale_y = out_h as f64 / src_h as f64;
    let ts = tile_size.clamp(128, 1024);
    let ov = tile_overlap.clamp(8, 64).min(ts / 3);

    // Output-space tiling guarantees exact coverage of [0..out_w) × [0..out_h) with zero gaps.
    let out_tile_w = ((ts as f64) * scale_x).round().max(64.0) as u32;
    let out_tile_h = ((ts as f64) * scale_y).round().max(64.0) as u32;
    let out_ov_x = ((ov as f64) * scale_x).ceil().max(8.0) as u32;
    let out_ov_y = ((ov as f64) * scale_y).ceil().max(8.0) as u32;

    let mut out = RgbImage::new(out_w, out_h);
    let mut tiles = 0usize;

    let mut oy = 0u32;
    while oy < out_h {
        let oy_end = (oy + out_tile_h).min(out_h);
        let mut ox = 0u32;
        while ox < out_w {
            let ox_end = (ox + out_tile_w).min(out_w);

            // Padded output region
            let pad_ox0 = ox.saturating_sub(out_ov_x);
            let pad_oy0 = oy.saturating_sub(out_ov_y);
            let pad_ox1 = (ox_end + out_ov_x).min(out_w);
            let pad_oy1 = (oy_end + out_ov_y).min(out_h);

            // Corresponding source region (rounded outward)
            let sx0 = ((pad_ox0 as f64) / scale_x).floor().max(0.0) as u32;
            let sy0 = ((pad_oy0 as f64) / scale_y).floor().max(0.0) as u32;
            let sx1 = ((pad_ox1 as f64) / scale_x).ceil().min(src_w as f64) as u32;
            let sy1 = ((pad_oy1 as f64) / scale_y).ceil().min(src_h as f64) as u32;
            let sw = sx1.saturating_sub(sx0).max(1);
            let sh = sy1.saturating_sub(sy0).max(1);

            let src_crop = image::imageops::crop_imm(src, sx0, sy0, sw, sh).to_image();

            // Exact upscaled dimensions matching [sx0..sx1) -> output coordinates
            let target_px0 = (sx0 as f64 * scale_x).floor() as u32;
            let target_py0 = (sy0 as f64 * scale_y).floor() as u32;
            let target_px1 = ((sx1 as f64 * scale_x).ceil() as u32).min(out_w);
            let target_py1 = ((sy1 as f64 * scale_y).ceil() as u32).min(out_h);
            let tw = target_px1.saturating_sub(target_px0).max(1);
            let th = target_py1.saturating_sub(target_py0).max(1);

            let mut up_tile = image::imageops::resize(&src_crop, tw, th, FilterType::Lanczos3);
            if apply_correction {
                apply_local_detail_correction(&mut up_tile, correction_strength);
            }

            // Strictly crop away overlap margins and paste only `[ox..ox_end) × [oy..oy_end)`
            let crop_dx = ox.saturating_sub(target_px0);
            let crop_dy = oy.saturating_sub(target_py0);
            let copy_w = (ox_end - ox).min(tw.saturating_sub(crop_dx));
            let copy_h = (oy_end - oy).min(th.saturating_sub(crop_dy));
            for y in 0..copy_h {
                for x in 0..copy_w {
                    out.put_pixel(ox + x, oy + y, *up_tile.get_pixel(crop_dx + x, crop_dy + y));
                }
            }
            tiles += 1;
            ox = ox_end;
        }
        oy = oy_end;
    }

    (out, tiles)
}

/// Runs MA-12.4 tiled upscale with optional Lanczos3 baseline comparison.
pub fn upscale_image_tiled(
    src: &RgbImage,
    cfg: &UpscaleConfig,
    include_lanczos_baseline: bool,
) -> Result<UpscaleResult, UpscaleError> {
    let t0 = std::time::Instant::now();
    let (src_w, src_h) = src.dimensions();
    let (out_w, out_h) = resolve_and_validate_upscale_dims(src_w, src_h, cfg)?;

    let apply_corr = cfg.mode == UpscaleMode::DetailEnhance && cfg.local_correction;
    let ts = cfg.tile_size.clamp(128, 1024);
    let ov = cfg.tile_overlap.clamp(8, 64).min(ts / 3);

    let (output, tiles) = upscale_tiled_internal(
        src,
        out_w,
        out_h,
        ts,
        ov,
        apply_corr,
        cfg.correction_strength,
    );

    let baseline = if include_lanczos_baseline {
        if !apply_corr {
            Some(output.clone())
        } else {
            let (base_img, _) = upscale_tiled_internal(src, out_w, out_h, ts, ov, false, 0.0);
            Some(base_img)
        }
    } else {
        None
    };

    let sharpness_output = measure_edge_sharpness(&output);
    let (sharpness_lanczos, mean_diff_vs_lanczos) = if let Some(ref b) = baseline {
        let sb = measure_edge_sharpness(b);
        let mut diff_sum = 0u64;
        let a_raw = output.as_raw();
        let b_raw = b.as_raw();
        for (&x, &y) in a_raw.iter().zip(b_raw.iter()) {
            diff_sum += x.abs_diff(y) as u64;
        }
        let mean_d = if a_raw.is_empty() {
            0.0
        } else {
            diff_sum as f32 / a_raw.len() as f32
        };
        (sb, mean_d)
    } else {
        (sharpness_output, 0.0)
    };

    Ok(UpscaleResult {
        output,
        lanczos_baseline: baseline,
        metrics: UpscaleMetrics {
            source_width: src_w,
            source_height: src_h,
            output_width: out_w,
            output_height: out_h,
            decoded_output_pixels: (out_w as u64).saturating_mul(out_h as u64),
            tiles_processed: tiles,
            tile_size: ts,
            tile_overlap: ov,
            local_correction_applied: apply_corr,
            mean_diff_vs_lanczos,
            sharpness_output,
            sharpness_lanczos,
            elapsed_ms: t0.elapsed().as_millis(),
        },
    })
}
