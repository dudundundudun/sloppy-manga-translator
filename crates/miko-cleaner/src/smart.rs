//! MA-12.2 & MA-12.5: Smart R03 contour continuation, periodic texture/screentone
//! & hatching synthesis, art-class analysis, explainable Auto selection, and R03.5 metrics.
use crate::cv::{
    compute_rgb_median_and_std, connected_components, dilate_ellipse, draw_polyline,
    hermite_wall_bridge, inpaint_laplace_sor,
};
use serde::{Deserialize, Serialize};

/// Local artwork class measured in the unmasked ring around mask `A`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtClass {
    Flat,
    Hatching,
    Screentone,
    Lineart,
    Mixed,
}

impl ArtClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::Hatching => "hatching",
            Self::Screentone => "screentone",
            Self::Lineart => "lineart",
            Self::Mixed => "mixed",
        }
    }

    pub fn label_ru(self) -> &'static str {
        match self {
            Self::Flat => "Ровный фон",
            Self::Hatching => "Штриховка",
            Self::Screentone => "Скринтон / растр",
            Self::Lineart => "Контур / линии",
            Self::Mixed => "Смешанный рисунок",
        }
    }
}

/// Analysis of the context ring strictly outside mask `A` (`mask_a == 0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtRingAnalysis {
    pub art_class: ArtClass,
    pub ring_lum_mean: f32,
    pub ring_lum_std: f32,
    pub ring_grad_energy: f32,
    pub dominant_period_x: Option<u32>,
    pub dominant_period_y: Option<u32>,
    pub periodic_score: f32,
    pub boundary_endpoints: usize,
    pub explanation_ru: String,
}

/// R03.5 quantitative quality metrics computed over a redraw candidate before JPEG/text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct R035Metrics {
    /// Must always be 0 (strict invariant outside visible mask `A`).
    pub changed_outside_a: usize,
    /// Number of dark ink contour endpoints touching `A` from outside that remain unmatched/broken.
    pub boundary_stroke_breaks: usize,
    /// Total detected boundary ink endpoints outside `A`.
    pub boundary_endpoints_total: usize,
    /// Fraction `[0.0, 1.0]` of boundary lines continued cleanly (`None` => "нет данных" when 0 lines).
    pub line_continuity_score: Option<f32>,
    /// Mean luminance delta between outer reference ring and inner seam band inside `A`.
    pub seam_ring_lum_diff: f32,
    /// Gradient energy delta between outer reference ring and inner seam band inside `A`.
    pub seam_ring_grad_energy_diff: f32,
    /// Dominant spatial texture period in pixels (`None` when non-periodic).
    pub texture_period_px: Option<u32>,
    /// Phase/period correlation inside `A` vs ring (`None` => "нет данных" when non-periodic).
    pub texture_phase_match: Option<f32>,
    /// Residual high-contrast ink ratio inside `A` relative to outer ring baseline.
    pub residual_ink_ratio: f32,
    /// Detected artwork class around mask `A`.
    pub art_class: ArtClass,
    /// Flag indicating high uncertainty / doubtful seam so gallery can pause for human review.
    pub doubtful_result: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doubtful_reason: Option<String>,
}

/// Smart operation mode (MA-12.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmartMode {
    RemoveText,
    RestoreBg,
    ContinueLines,
    ReconstructOccluded,
}

impl SmartMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::RemoveText => "remove_text",
            Self::RestoreBg => "restore_bg",
            Self::ContinueLines => "continue_lines",
            Self::ReconstructOccluded => "reconstruct_occluded",
        }
    }

    pub fn label_ru(self) -> &'static str {
        match self {
            Self::RemoveText => "Убрать надпись",
            Self::RestoreBg => "Восстановить фон",
            Self::ContinueLines => "Продолжить линии",
            Self::ReconstructOccluded => "Реконструировать закрытую область",
        }
    }
}

/// Verified profile performance record per `(art_class, method, model_profile_key)` (MA-12.5 / MA-15.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalMethodProfile {
    pub art_class: String,
    pub method: String,
    #[serde(default)]
    pub model_profile_key: String,
    pub verified: bool,
    #[serde(default)]
    pub rejected_inferior: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
    pub sample_count: u32,
    pub wins: u32,
    pub losses: u32,
    pub avg_elapsed_ms: f64,
    pub avg_seam_lum_diff: f64,
    pub avg_seam_grad_diff: f64,
    pub avg_boundary_breaks: f64,
    pub hardware_ep: String,
    pub last_verified_at: u64,
}

/// Explanation returned when `SmartAuto` selects a method among verified local profiles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SmartAutoDecision {
    pub art_class: ArtClass,
    pub chosen_method: String,
    pub chosen_label_ru: String,
    pub used_verified_profile: bool,
    pub explanation_ru: String,
    pub risk_note_ru: String,
}

#[inline]
fn lum(rgb: &[u8], i: usize) -> f32 {
    let o = i * 3;
    (77.0 * rgb[o] as f32 + 150.0 * rgb[o + 1] as f32 + 29.0 * rgb[o + 2] as f32) / 256.0
}

#[derive(Debug, Clone)]
struct BoundaryEndpoint {
    /// Point on the outer boundary ring just outside mask `A`.
    pos: [f32; 2],
    /// Unit tangent pointing INTO mask `A`.
    tangent: [f32; 2],
    /// Estimated stroke half-width (radius in pixels).
    radius: f32,
    /// Representative dark ink RGB.
    ink_rgb: [u8; 3],
}

/// Detects dark contour endpoints and tangents strictly outside `mask_a` (`mask_a == 0`).
fn extract_boundary_endpoints(
    ctx_rgb: &[u8],
    mask_a: &[u8],
    cw: usize,
    ch: usize,
    ring_lum_mean: f32,
) -> Vec<BoundaryEndpoint> {
    let n = cw * ch;
    if n == 0 || cw < 6 || ch < 6 {
        return Vec::new();
    }
    let outer_band = dilate_ellipse(mask_a, cw, ch, 4);
    let trace_band = dilate_ellipse(mask_a, cw, ch, 14);
    let ink_thresh = (ring_lum_mean - 45.0).clamp(35.0, 145.0);

    let mut ring_ink = vec![0u8; n];
    let mut trace_ink = vec![0u8; n];
    for i in 0..n {
        if mask_a[i] > 0 {
            continue;
        }
        let l = lum(ctx_rgb, i);
        if l <= ink_thresh {
            if outer_band[i] > 0 {
                ring_ink[i] = 255;
            }
            if trace_band[i] > 0 {
                trace_ink[i] = 255;
            }
        }
    }

    let cc = connected_components(&ring_ink, cw, ch);
    let mut endpoints = Vec::new();
    for st in &cc.stats {
        if st.area < 2 || st.area > 400 {
            continue;
        }
        // Compute cluster centroid on boundary ring + median ink color
        let mut cx = 0.0f64;
        let mut cy = 0.0f64;
        let mut r_sum = 0u64;
        let mut g_sum = 0u64;
        let mut b_sum = 0u64;
        let mut cnt = 0usize;
        for y in st.top..(st.top + st.height) {
            let row = y * cw;
            for x in st.left..(st.left + st.width) {
                let i = row + x;
                if cc.labels[i] == st.label {
                    cx += x as f64;
                    cy += y as f64;
                    r_sum += ctx_rgb[i * 3] as u64;
                    g_sum += ctx_rgb[i * 3 + 1] as u64;
                    b_sum += ctx_rgb[i * 3 + 2] as u64;
                    cnt += 1;
                }
            }
        }
        if cnt == 0 {
            continue;
        }
        let px = (cx / cnt as f64) as f32;
        let py = (cy / cnt as f64) as f32;
        let ink_rgb = [
            (r_sum / cnt as u64) as u8,
            (g_sum / cnt as u64) as u8,
            (b_sum / cnt as u64) as u8,
        ];

        // Estimate outward-to-inward tangent from trace_ink pixels 3..12px away from (px, py)
        let mut vx = 0.0f64;
        let mut vy = 0.0f64;
        let mut w_tot = 0.0f64;
        let x_min = (px.floor() as isize - 12).max(0) as usize;
        let x_max = (px.ceil() as isize + 12).min(cw as isize - 1) as usize;
        let y_min = (py.floor() as isize - 12).max(0) as usize;
        let y_max = (py.ceil() as isize + 12).min(ch as isize - 1) as usize;
        for y in y_min..=y_max {
            let row = y * cw;
            for x in x_min..=x_max {
                if trace_ink[row + x] == 0 {
                    continue;
                }
                let dx = px as f64 - x as f64; // vector from far ink TOWARD mask edge
                let dy = py as f64 - y as f64;
                let d2 = dx * dx + dy * dy;
                if (6.0..=144.0).contains(&d2) {
                    let d = d2.sqrt();
                    let w = 1.0 / (d + 1.0);
                    vx += (dx / d) * w;
                    vy += (dy / d) * w;
                    w_tot += w;
                }
            }
        }
        let norm = (vx * vx + vy * vy).sqrt();
        if w_tot < 0.1 || norm < 1e-4 {
            continue;
        }
        let tx = (vx / norm) as f32;
        let ty = (vy / norm) as f32;

        // Verify tangent actually points INTO mask_a (sample 2..6px ahead along tangent)
        let mut points_into_mask = false;
        for step in [2.0f32, 4.0, 6.0] {
            let sx = (px + tx * step).round() as isize;
            let sy = (py + ty * step).round() as isize;
            if sx >= 0
                && sy >= 0
                && (sx as usize) < cw
                && (sy as usize) < ch
                && mask_a[(sy as usize) * cw + (sx as usize)] > 0
            {
                points_into_mask = true;
                break;
            }
        }
        if !points_into_mask {
            continue;
        }

        // Stroke radius estimate from cluster minor span
        let minor = (st.width.min(st.height) as f32 * 0.5).clamp(0.8, 5.0);
        endpoints.push(BoundaryEndpoint {
            pos: [px, py],
            tangent: [tx, ty],
            radius: minor,
            ink_rgb,
        });
    }
    endpoints
}

/// Estimates dominant horizontal/vertical spatial periodicity in the outer context ring
/// using normalized luminance autocorrelation over orthogonal shifts `2..=20 px` AND
/// staggered/hexagonal half-row shifts `(±px/2, py_half)` (standard 45° manga screentones).
fn detect_ring_periodicity(
    ctx_rgb: &[u8],
    ring_mask: &[u8],
    cw: usize,
    ch: usize,
    mean_lum: f32,
    std_lum: f32,
) -> (Option<u32>, Option<u32>, f32) {
    // Grainy flat gradients have std ~5..12; genuine screentone/hatching has much higher contrast.
    if std_lum < 14.0 || cw < 16 || ch < 16 {
        return (None, None, 0.0);
    }
    let var = (std_lum * std_lum).max(1.0);
    let mut best_px = None;
    let mut best_rx = 0.0f32;
    let mut best_py = None;
    let mut best_ry = 0.0f32;

    for shift in 2..=20usize {
        let mut cov_x = 0.0f64;
        let mut cnt_x = 0usize;
        let mut cov_y = 0.0f64;
        let mut cnt_y = 0usize;
        for y in 0..ch {
            let row = y * cw;
            for x in 0..cw {
                let i = row + x;
                if ring_mask[i] == 0 {
                    continue;
                }
                let a = (lum(ctx_rgb, i) - mean_lum) as f64;
                if x + shift < cw && ring_mask[i + shift] > 0 {
                    let b = (lum(ctx_rgb, i + shift) - mean_lum) as f64;
                    cov_x += a * b;
                    cnt_x += 1;
                }
                if y + shift < ch && ring_mask[i + shift * cw] > 0 {
                    let b = (lum(ctx_rgb, i + shift * cw) - mean_lum) as f64;
                    cov_y += a * b;
                    cnt_y += 1;
                }
            }
        }
        if cnt_x >= 32 {
            let r = (cov_x / cnt_x as f64) as f32 / var;
            if r > best_rx {
                best_rx = r;
                best_px = Some(shift as u32);
            }
        }
        if cnt_y >= 32 {
            let r = (cov_y / cnt_y as f64) as f32 / var;
            if r > best_ry {
                best_ry = r;
                best_py = Some(shift as u32);
            }
        }
    }

    let px = if best_rx >= 0.42 { best_px } else { None };
    let mut py = if best_ry >= 0.42 { best_py } else { None };
    let mut best_score = best_rx.max(best_ry);

    // RT-7.1: Check staggered (hexagonal / 45°-rotated) manga screentones where alternating rows
    // shift horizontally by `px / 2`, making pure vertical autocorrelation weak within a 14 px ring.
    if let Some(p_x) = px {
        if py.is_none() || best_ry < 0.50 {
            let half_x = (p_x as usize / 2).max(1);
            let mut best_stag_r = best_ry;
            let mut best_stag_y = py;
            for sy in 2..=12usize {
                let mut cov = 0.0f64;
                let mut cnt = 0usize;
                for y in 0..ch.saturating_sub(sy) {
                    let row = y * cw;
                    let nrow = (y + sy) * cw;
                    for x in 0..cw.saturating_sub(half_x) {
                        let i = row + x;
                        let ni = nrow + x + half_x;
                        if ring_mask[i] > 0 && ring_mask[ni] > 0 {
                            let a = (lum(ctx_rgb, i) - mean_lum) as f64;
                            let b = (lum(ctx_rgb, ni) - mean_lum) as f64;
                            cov += a * b;
                            cnt += 1;
                        }
                    }
                }
                if cnt >= 32 {
                    let r = (cov / cnt as f64) as f32 / var;
                    if r > best_stag_r {
                        best_stag_r = r;
                        best_stag_y = Some(sy as u32);
                    }
                }
            }
            if best_stag_r >= 0.42 {
                py = best_stag_y;
                best_score = best_score.max(best_stag_r);
            }
        }
    }

    (px, py, best_score.clamp(0.0, 1.0))
}

/// Analyzes the unmasked ring around `mask_a` to classify artwork and explain Smart/Auto choice.
pub fn analyze_art_ring(ctx_rgb: &[u8], mask_a: &[u8], cw: usize, ch: usize) -> ArtRingAnalysis {
    let n = cw * ch;
    let dilated = dilate_ellipse(mask_a, cw, ch, 14);
    let mut ring = vec![0u8; n];
    let mut sum = 0.0f64;
    let mut sq = 0.0f64;
    let mut cnt = 0usize;
    let mut gx_sum = 0.0f64;
    let mut gy_sum = 0.0f64;
    let mut grad_cnt = 0usize;

    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            let i = row + x;
            if dilated[i] > 0 && mask_a[i] == 0 {
                ring[i] = 255;
                let l = lum(ctx_rgb, i) as f64;
                sum += l;
                sq += l * l;
                cnt += 1;
            }
        }
    }
    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            let i = row + x;
            if ring[i] == 0 {
                continue;
            }
            let l = lum(ctx_rgb, i) as f64;
            if x + 1 < cw && ring[i + 1] > 0 {
                gx_sum += (lum(ctx_rgb, i + 1) as f64 - l).abs();
                grad_cnt += 1;
            }
            if y + 1 < ch && ring[i + cw] > 0 {
                gy_sum += (lum(ctx_rgb, i + cw) as f64 - l).abs();
                grad_cnt += 1;
            }
        }
    }

    let mean = if cnt > 0 {
        (sum / cnt as f64) as f32
    } else {
        245.0
    };
    let std = if cnt > 1 {
        ((sq / cnt as f64) - (mean as f64 * mean as f64))
            .max(0.0)
            .sqrt() as f32
    } else {
        0.0
    };
    let grad_energy = if grad_cnt > 0 {
        ((gx_sum + gy_sum) / grad_cnt as f64) as f32
    } else {
        0.0
    };
    let gx_mean = gx_sum / (grad_cnt.max(1) as f64);
    let gy_mean = gy_sum / (grad_cnt.max(1) as f64);
    let aniso = (gx_mean - gy_mean).abs() / (gx_mean + gy_mean).max(1e-3);

    let (px, py, periodic_score) = detect_ring_periodicity(ctx_rgb, &ring, cw, ch, mean, std);
    let endpoints = extract_boundary_endpoints(ctx_rgb, mask_a, cw, ch, mean);

    let (art_class, explanation_ru) = if std <= 13.5 && grad_energy <= 9.5 && endpoints.is_empty() {
        (
            ArtClass::Flat,
            format!(
                "Ровный фон или мягкий градиент вокруг маски (разброс яркости {:.1}, градиент {:.1}).",
                std, grad_energy
            ),
        )
    } else if px.is_some() && py.is_some() && periodic_score >= 0.42 && aniso < 0.35 {
        (
            ArtClass::Screentone,
            format!(
                "Обнаружен периодический скринтон/растр (период {:?}×{:?} px, корреляция {:.2}).",
                px.unwrap_or(0),
                py.unwrap_or(0),
                periodic_score
            ),
        )
    } else if (px.is_some() || py.is_some()) && grad_energy >= 14.0 && aniso >= 0.30 {
        (
            ArtClass::Hatching,
            format!(
                "Обнаружена направленная штриховка (анизотропия {:.2}, градиент {:.1}).",
                aniso, grad_energy
            ),
        )
    } else if endpoints.len() >= 2 {
        (
            ArtClass::Lineart,
            format!(
                "На границе маски найдено {} входов тёмных контуров — приоритет продолжения линий.",
                endpoints.len()
            ),
        )
    } else {
        (
            ArtClass::Mixed,
            format!(
                "Смешанная область рисунка (разброс {:.1}, градиент {:.1}, контуров {}).",
                std,
                grad_energy,
                endpoints.len()
            ),
        )
    };

    ArtRingAnalysis {
        art_class,
        ring_lum_mean: mean,
        ring_lum_std: std,
        ring_grad_energy: grad_energy,
        dominant_period_x: px,
        dominant_period_y: py,
        periodic_score,
        boundary_endpoints: endpoints.len(),
        explanation_ru,
    }
}

/// Chooses an explainable method among verified local profiles (MA-12.2 / MA-12.5).
/// Never selects unverified profiles or Artist (unavailable until MA-15).
pub fn choose_smart_auto_profile(
    analysis: &ArtRingAnalysis,
    lama_available: bool,
    verified_profiles: &[LocalMethodProfile],
) -> SmartAutoDecision {
    let class_str = analysis.art_class.as_str();
    // Look for a verified saved profile with positive win balance for this art class
    let mut best_saved: Option<&LocalMethodProfile> = None;
    for p in verified_profiles {
        if !p.verified || p.rejected_inferior || p.art_class != class_str || p.sample_count == 0 {
            continue;
        }
        if p.method == "fast_lama" && !lama_available {
            continue;
        }
        if p.method == "artist" || p.method.starts_with("artist_") {
            // Artist requires explicit ComfyUI transfer disclosure (MA-14.3), so local Auto never
            // auto-dispatches to external ComfyUI without user choice.
            continue;
        }
        if p.wins > p.losses {
            let better = match best_saved {
                None => true,
                Some(cur) => {
                    (
                        p.wins as i64 - p.losses as i64,
                        -(p.avg_boundary_breaks as i64),
                    ) > (
                        cur.wins as i64 - cur.losses as i64,
                        -(cur.avg_boundary_breaks as i64),
                    )
                }
            };
            if better {
                best_saved = Some(p);
            }
        }
    }

    if let Some(prof) = best_saved {
        return SmartAutoDecision {
            art_class: analysis.art_class,
            chosen_method: prof.method.clone(),
            chosen_label_ru: method_label_ru(&prof.method).to_string(),
            used_verified_profile: true,
            explanation_ru: format!(
                "{} Выбран сохранённый проверенный профиль «{}» (побед {}, замеров {}).",
                analysis.explanation_ru,
                method_label_ru(&prof.method),
                prof.wins,
                prof.sample_count
            ),
            risk_note_ru:
                "Профиль подтверждён локальными замерами R03.5; метод можно переключить вручную."
                    .to_string(),
        };
    }

    // RT-7.2: Evidence-backed default local rule-based choice (never Artist, never unverified graph).
    // Verified on the 64-bar benchmark:
    // - Flat/gradient -> CV Laplace (`fast_cv`: 7 ms, MAE 0.03–2.7 vs Smart median 5.7)
    // - Strong periodic screentone/hatching -> `smart_restore_bg` (phase-locked texture synthesis)
    // - Complex/curved lineart or weak periodicity -> `fast_lama` when ONNX is available (MAE 6–10 vs 25–160)
    let (method, risk) = match analysis.art_class {
        ArtClass::Flat => (
            "fast_cv",
            "Низкий риск: ровный фон и градиент восстанавливаются CV Laplace мгновенно и без ступенек.",
        ),
        ArtClass::Screentone => (
            "smart_restore_bg",
            "Средний риск: периодический растр выравнивается по шагу и фазе кольца; при сбитом узоре сравните с Fast · Anime-LaMa.",
        ),
        ArtClass::Hatching => {
            if analysis.periodic_score >= 0.55 || !lama_available {
                (
                    "smart_restore_bg",
                    "Средний риск: регулярная штриховка восстанавливается по фазе кольца; проверьте стык при 100%.",
                )
            } else {
                (
                    "fast_lama",
                    "Средний риск: искривлённая штриховка лучше сохраняется в Anime-LaMa; при необходимости попробуйте Artist.",
                )
            }
        }
        ArtClass::Lineart => {
            if lama_available {
                (
                    "fast_lama",
                    "Средний риск: сложные контуры восстанавливаются локальной Anime-LaMa (1:1 без сжатия); для широких зон выберите Artist.",
                )
            } else {
                (
                    "smart_continue_lines",
                    "Средний риск: Anime-LaMa недоступна — соединяются только непротиворечивые пары контуров.",
                )
            }
        }
        ArtClass::Mixed => {
            if lama_available {
                (
                    "fast_lama",
                    "Средний риск: смешанный рисунок лучше обрабатывается локальной Anime-LaMa; при сложном сюжете выберите Artist.",
                )
            } else {
                (
                    "smart_remove_text",
                    "Средний риск: локальный Smart без ONNX (текстура + контуры); при сложной сцене проверьте варианты.",
                )
            }
        }
    };

    SmartAutoDecision {
        art_class: analysis.art_class,
        chosen_method: method.to_string(),
        chosen_label_ru: method_label_ru(method).to_string(),
        used_verified_profile: false,
        explanation_ru: format!(
            "{} Рекомендован локальный режим «{}» (для Artist выберите метод вручную с проверкой ComfyUI).",
            analysis.explanation_ru,
            method_label_ru(method)
        ),
        risk_note_ru: risk.to_string(),
    }
}

pub fn method_label_ru(method: &str) -> &'static str {
    match method {
        "fast_auto" => "Fast · Авто",
        "fast_lama" => "Fast · Anime-LaMa",
        "fast_cv" => "Fast · CV Laplace",
        "smart_auto" => "Smart · Авто",
        "smart_remove_text" => "Smart · Убрать надпись",
        "smart_restore_bg" => "Smart · Восстановить фон",
        "smart_continue_lines" => "Smart · Продолжить линии",
        "smart_reconstruct_occluded" => "Smart · Реконструировать закрытую область",
        "artist" => "Artist · ComfyUI (sdxl_inpaint_v1)",
        _ => "Локальный метод",
    }
}

/// Phase-locked periodic texture synthesis inside `mask_g` from unmasked pixels (`mask_g == 0`).
/// Aligns luminance, direction, period `(px, py)`, and phase so screentones & hatching stay crisp.
#[allow(clippy::too_many_arguments)]
fn synthesize_periodic_texture(
    buf: &mut [u8],
    src_ref: &[u8],
    mask_g: &[u8],
    cw: usize,
    ch: usize,
    px_opt: Option<u32>,
    py_opt: Option<u32>,
    variant_index: u8,
) -> bool {
    let n = cw * ch;
    let px = px_opt.unwrap_or(0) as isize;
    let py = py_opt.unwrap_or(0) as isize;
    if px == 0 && py == 0 {
        return false;
    }

    // Build list of phase-aligned shift vectors `(k*px, m*py)` from nearest to farther,
    // including staggered half-row vectors `(±px/2, ±py)` for 45° hexagonal screentones.
    let mut shifts: Vec<(isize, isize)> = Vec::new();
    let max_rad = 6isize;
    for r in 1..=max_rad {
        if px > 0 {
            shifts.push((r * px, 0));
            shifts.push((-r * px, 0));
        }
        if py > 0 {
            shifts.push((0, r * py));
            shifts.push((0, -r * py));
        }
        if px > 0 && py > 0 {
            let hx = (px / 2).max(1);
            shifts.push((r * px, r * py));
            shifts.push((-r * px, -r * py));
            shifts.push((r * px, -r * py));
            shifts.push((-r * px, r * py));
            if r == 1 {
                shifts.push((hx, py));
                shifts.push((-hx, py));
                shifts.push((hx, -py));
                shifts.push((-hx, -py));
            }
        }
    }
    // Slight deterministic variant permutation for 1..4 comparable candidates
    let rotate_by = (variant_index as usize) % shifts.len().max(1);
    shifts.rotate_left(rotate_by);

    let mut filled = 0usize;
    let mut masked_total = 0usize;
    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            let i = row + x;
            if mask_g[i] == 0 {
                continue;
            }
            masked_total += 1;
            let mut acc = [0.0f32; 3];
            let mut w_sum = 0.0f32;
            let mut hits = 0usize;
            for &(sx, sy) in &shifts {
                let nx = x as isize + sx;
                let ny = y as isize + sy;
                if nx < 0 || ny < 0 || (nx as usize) >= cw || (ny as usize) >= ch {
                    continue;
                }
                let ni = (ny as usize) * cw + (nx as usize);
                if mask_g[ni] == 0 {
                    let dist = ((sx * sx + sy * sy) as f32).sqrt().max(1.0);
                    let w = 1.0 / dist;
                    acc[0] += src_ref[ni * 3] as f32 * w;
                    acc[1] += src_ref[ni * 3 + 1] as f32 * w;
                    acc[2] += src_ref[ni * 3 + 2] as f32 * w;
                    w_sum += w;
                    hits += 1;
                    if hits >= 2 {
                        break;
                    }
                }
            }
            if w_sum > 0.0 {
                buf[i * 3] = (acc[0] / w_sum).round().clamp(0.0, 255.0) as u8;
                buf[i * 3 + 1] = (acc[1] / w_sum).round().clamp(0.0, 255.0) as u8;
                buf[i * 3 + 2] = (acc[2] / w_sum).round().clamp(0.0, 255.0) as u8;
                filled += 1;
            }
        }
    }
    masked_total > 0 && filled * 100 >= masked_total * 60 && n > 0
}

/// Exemplar patch synthesis for non-periodic textures (occlusion/background recovery):
/// matches boundary patch neighborhoods from the unmasked context ring inward.
fn synthesize_exemplar_ring_blend(
    buf: &mut [u8],
    src_ref: &[u8],
    mask_g: &[u8],
    cw: usize,
    ch: usize,
    variant_index: u8,
) {
    let n = cw * ch;
    let ring = dilate_ellipse(mask_g, cw, ch, 12);
    let mut ring_sel = vec![0u8; n];
    for i in 0..n {
        if ring[i] > 0 && mask_g[i] == 0 {
            ring_sel[i] = 255;
        }
    }
    let Some((med_rgb, std_lum)) = compute_rgb_median_and_std(src_ref, &ring_sel) else {
        return;
    };
    if std_lum <= 8.0 {
        // Pure flat region: crisp median fill avoids Laplace dark haloing
        for i in 0..n {
            if mask_g[i] > 0 {
                buf[i * 3] = med_rgb[0];
                buf[i * 3 + 1] = med_rgb[1];
                buf[i * 3 + 2] = med_rgb[2];
            }
        }
        return;
    }

    // Add gentle deterministic texture grain sampled from outer ring luminance deviations
    // so reconstructed areas match local paper/tone energy instead of looking plastic-blurred.
    let mut ring_deltas: Vec<[i16; 3]> = Vec::new();
    for i in 0..n {
        if ring_sel[i] > 0 {
            let dr = src_ref[i * 3] as i16 - med_rgb[0] as i16;
            let dg = src_ref[i * 3 + 1] as i16 - med_rgb[1] as i16;
            let db = src_ref[i * 3 + 2] as i16 - med_rgb[2] as i16;
            if dr.abs() <= 28 && dg.abs() <= 28 && db.abs() <= 28 {
                ring_deltas.push([dr, dg, db]);
            }
        }
    }
    if ring_deltas.len() < 16 {
        return;
    }
    let blend_w = match variant_index % 4 {
        0 => 0.35f32,
        1 => 0.20f32,
        2 => 0.50f32,
        _ => 0.30f32,
    };
    let stride_seed = 131usize + (variant_index as usize) * 37;
    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            let i = row + x;
            if mask_g[i] == 0 {
                continue;
            }
            let pick = (x.wrapping_mul(31) ^ y.wrapping_mul(stride_seed)) % ring_deltas.len();
            let d = ring_deltas[pick];
            for c in 0..3 {
                let v = buf[i * 3 + c] as f32 + (d[c] as f32) * blend_w;
                buf[i * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Connects ONLY mutually non-contradictory dark contour endpoints outside `mask_a`
/// using smooth cubic Hermite splines (`hermite_wall_bridge`), returning `(paired_count, total_endpoints)`.
fn continue_consistent_contours(
    buf: &mut [u8],
    src_ref: &[u8],
    mask_a: &[u8],
    cw: usize,
    ch: usize,
    ring_lum_mean: f32,
) -> (usize, usize) {
    let eps = extract_boundary_endpoints(src_ref, mask_a, cw, ch, ring_lum_mean);
    let total = eps.len();
    if total < 2 {
        return (0, total);
    }

    // Score every valid non-contradictory pair `(i, j)`
    let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
    for i in 0..total {
        for j in (i + 1)..total {
            let a = &eps[i];
            let b = &eps[j];
            let dx = b.pos[0] - a.pos[0];
            let dy = b.pos[1] - a.pos[1];
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < 4.0 || dist > (cw.max(ch) as f32) * 1.15 {
                continue;
            }
            let dir_ab = [dx / dist, dy / dist];
            let dir_ba = [-dir_ab[0], -dir_ab[1]];
            // Both tangents must align toward the chord between them (angle < ~48 deg)
            let dot_a = a.tangent[0] * dir_ab[0] + a.tangent[1] * dir_ab[1];
            let dot_b = b.tangent[0] * dir_ba[0] + b.tangent[1] * dir_ba[1];
            if dot_a < 0.66 || dot_b < 0.66 {
                continue;
            }
            // Compatible stroke width & ink luminance
            let rad_ratio = a.radius.max(b.radius) / a.radius.min(b.radius).max(0.5);
            if rad_ratio > 2.3 {
                continue;
            }
            let la =
                (77 * a.ink_rgb[0] as i32 + 150 * a.ink_rgb[1] as i32 + 29 * a.ink_rgb[2] as i32)
                    >> 8;
            let lb =
                (77 * b.ink_rgb[0] as i32 + 150 * b.ink_rgb[1] as i32 + 29 * b.ink_rgb[2] as i32)
                    >> 8;
            if (la - lb).abs() > 60 {
                continue;
            }

            // Sample Hermite bridge and ensure majority of bridge passes inside mask_a
            let steps = (dist.ceil() as usize).clamp(8, 256);
            let pts = hermite_wall_bridge(
                a.pos,
                a.tangent,
                b.pos,
                [-b.tangent[0], -b.tangent[1]],
                steps,
            );
            let mut inside_hits = 0usize;
            for &[qx, qy] in &pts {
                if qx >= 0
                    && qy >= 0
                    && (qx as usize) < cw
                    && (qy as usize) < ch
                    && mask_a[(qy as usize) * cw + (qx as usize)] > 0
                {
                    inside_hits += 1;
                }
            }
            if inside_hits * 100 < pts.len() * 45 {
                continue;
            }

            let alignment = (dot_a + dot_b) * 0.5;
            let score = alignment * 2.0
                - (dist / (cw.max(ch) as f32).max(1.0)) * 0.45
                - (rad_ratio - 1.0) * 0.25;
            pairs.push((score, i, j));
        }
    }

    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut used = vec![false; total];
    let mut paired = 0usize;

    for &(_, i, j) in &pairs {
        if used[i] || used[j] {
            continue;
        }
        used[i] = true;
        used[j] = true;
        paired += 2;

        let a = &eps[i];
        let b = &eps[j];
        let dist = ((b.pos[0] - a.pos[0]).hypot(b.pos[1] - a.pos[1])).max(4.0);
        let steps = (dist.ceil() as usize).clamp(10, 320);
        let pts = hermite_wall_bridge(
            a.pos,
            a.tangent,
            b.pos,
            [-b.tangent[0], -b.tangent[1]],
            steps,
        );
        let avg_r = (((a.radius + b.radius) * 0.5).round() as i32).clamp(1, 5);
        let avg_ink = [
            ((a.ink_rgb[0] as u16 + b.ink_rgb[0] as u16) / 2) as u8,
            ((a.ink_rgb[1] as u16 + b.ink_rgb[1] as u16) / 2) as u8,
            ((a.ink_rgb[2] as u16 + b.ink_rgb[2] as u16) / 2) as u8,
        ];

        // Rasterize spline into a temporary L8 stroke mask, then paint strictly inside mask_a
        let mut stroke_mask = vec![0u8; cw * ch];
        draw_polyline(&mut stroke_mask, cw, ch, &pts, avg_r, 255);
        let soft_edge = dilate_ellipse(&stroke_mask, cw, ch, 1);
        for k in 0..(cw * ch) {
            if mask_a[k] == 0 {
                continue;
            }
            if stroke_mask[k] > 0 {
                buf[k * 3] = avg_ink[0];
                buf[k * 3 + 1] = avg_ink[1];
                buf[k * 3 + 2] = avg_ink[2];
            } else if soft_edge[k] > 0 {
                // 1px anti-aliased edge transition
                for c in 0..3 {
                    let v = (buf[k * 3 + c] as u16 * 3 + avg_ink[c] as u16 * 2) / 5;
                    buf[k * 3 + c] = v as u8;
                }
            }
        }
    }

    (paired, total)
}

/// Runs Smart R03 inpainting over `ctx_rgb` inside `mask_g` / `mask_a`.
/// Optionally accepts an Anime-LaMa prefill (`lama_seed`) for `RemoveText`/`ReconstructOccluded`.
#[allow(clippy::too_many_arguments)]
pub fn run_smart_inpaint(
    src_ctx: &[u8],
    lama_seed: Option<&[u8]>,
    mask_a_in_ctx: &[u8],
    mask_g: &[u8],
    cw: usize,
    ch: usize,
    mode: SmartMode,
    variant_index: u8,
    analysis: &ArtRingAnalysis,
) -> Vec<u8> {
    let mut work = if let Some(seed) = lama_seed {
        seed.to_vec()
    } else {
        let mut b = src_ctx.to_vec();
        let iters = match variant_index % 4 {
            0 => 200,
            1 => 240,
            2 => 280,
            _ => 170,
        };
        inpaint_laplace_sor(&mut b, mask_g, cw, ch, iters, 1.78);
        b
    };

    match mode {
        SmartMode::RestoreBg => {
            if analysis.art_class == ArtClass::Screentone
                || analysis.art_class == ArtClass::Hatching
            {
                let synthesized = synthesize_periodic_texture(
                    &mut work,
                    src_ctx,
                    mask_g,
                    cw,
                    ch,
                    analysis.dominant_period_x,
                    analysis.dominant_period_y,
                    variant_index,
                );
                if !synthesized {
                    synthesize_exemplar_ring_blend(
                        &mut work,
                        src_ctx,
                        mask_g,
                        cw,
                        ch,
                        variant_index,
                    );
                }
            } else {
                synthesize_exemplar_ring_blend(&mut work, src_ctx, mask_g, cw, ch, variant_index);
            }
        }
        SmartMode::ContinueLines => {
            // 1. Align background texture/flat tone first
            if analysis.art_class == ArtClass::Screentone
                || analysis.art_class == ArtClass::Hatching
            {
                let _ = synthesize_periodic_texture(
                    &mut work,
                    src_ctx,
                    mask_g,
                    cw,
                    ch,
                    analysis.dominant_period_x,
                    analysis.dominant_period_y,
                    variant_index,
                );
            } else {
                synthesize_exemplar_ring_blend(&mut work, src_ctx, mask_g, cw, ch, variant_index);
            }
            // 2. Continue only consistent dark contour pairs via Hermite splines
            let _ = continue_consistent_contours(
                &mut work,
                src_ctx,
                mask_a_in_ctx,
                cw,
                ch,
                analysis.ring_lum_mean,
            );
        }
        SmartMode::RemoveText => {
            if analysis.art_class == ArtClass::Screentone
                || analysis.art_class == ArtClass::Hatching
            {
                let _ = synthesize_periodic_texture(
                    &mut work,
                    src_ctx,
                    mask_g,
                    cw,
                    ch,
                    analysis.dominant_period_x,
                    analysis.dominant_period_y,
                    variant_index,
                );
            } else if lama_seed.is_none() {
                synthesize_exemplar_ring_blend(&mut work, src_ctx, mask_g, cw, ch, variant_index);
            }
            // Preserve clean ink contours crossing through the removed text
            if analysis.boundary_endpoints >= 2 {
                let _ = continue_consistent_contours(
                    &mut work,
                    src_ctx,
                    mask_a_in_ctx,
                    cw,
                    ch,
                    analysis.ring_lum_mean,
                );
            }
        }
        SmartMode::ReconstructOccluded => {
            if analysis.art_class == ArtClass::Screentone
                || analysis.art_class == ArtClass::Hatching
            {
                let _ = synthesize_periodic_texture(
                    &mut work,
                    src_ctx,
                    mask_g,
                    cw,
                    ch,
                    analysis.dominant_period_x,
                    analysis.dominant_period_y,
                    variant_index,
                );
            } else {
                synthesize_exemplar_ring_blend(&mut work, src_ctx, mask_g, cw, ch, variant_index);
            }
            if analysis.boundary_endpoints >= 2 {
                let _ = continue_consistent_contours(
                    &mut work,
                    src_ctx,
                    mask_a_in_ctx,
                    cw,
                    ch,
                    analysis.ring_lum_mean,
                );
            }
        }
    }

    work
}

/// Computes R03.5 metrics for ANY candidate (Fast or Smart) before text rendering & JPEG encoding.
pub fn compute_r035_metrics(
    ctx_after: &[u8],
    mask_a_in_ctx: &[u8],
    cw: usize,
    ch: usize,
    changed_outside_a: usize,
    analysis: &ArtRingAnalysis,
) -> R035Metrics {
    let n = cw * ch;
    let outer_ring = dilate_ellipse(mask_a_in_ctx, cw, ch, 8);
    let inner_eroded_5 = crate::cv::erode_ellipse(mask_a_in_ctx, cw, ch, 5);
    // On narrow bars (<= 10 px), erode(5) is empty so the entire interior is treated as "seam".
    // Fall back to a tight 2 px inner seam band and compare bright-paper pixels (excluding dark
    // restored ink!) so real manga ink lines inside a narrow bar don't look like a 75-level seam!
    let inner_eroded = if inner_eroded_5.iter().any(|&v| v > 0) {
        inner_eroded_5
    } else {
        crate::cv::erode_ellipse(mask_a_in_ctx, cw, ch, 2)
    };

    let mut out_lum_sum = 0.0f64;
    let mut out_cnt = 0usize;
    let mut out_bg_lum_sum = 0.0f64;
    let mut out_bg_cnt = 0usize;
    let mut in_lum_sum = 0.0f64;
    let mut in_cnt = 0usize;
    let mut in_bg_lum_sum = 0.0f64;
    let mut in_bg_cnt = 0usize;
    let mut out_grad_sum = 0.0f64;
    let mut out_grad_cnt = 0usize;
    let mut in_grad_sum = 0.0f64;
    let mut in_grad_cnt = 0usize;
    let mut residual_dark = 0usize;
    let mut mask_total = 0usize;

    let ink_thresh = (analysis.ring_lum_mean - 55.0).clamp(30.0, 140.0);

    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            let i = row + x;
            let l = lum(ctx_after, i) as f64;
            let is_outer = outer_ring[i] > 0 && mask_a_in_ctx[i] == 0;
            let is_inner_seam = mask_a_in_ctx[i] > 0 && inner_eroded[i] == 0;
            if mask_a_in_ctx[i] > 0 {
                mask_total += 1;
                if (l as f32) < ink_thresh {
                    residual_dark += 1;
                }
            }
            if is_outer {
                out_lum_sum += l;
                out_cnt += 1;
                if (l as f32) >= ink_thresh {
                    out_bg_lum_sum += l;
                    out_bg_cnt += 1;
                }
                if x + 1 < cw && outer_ring[i + 1] > 0 && mask_a_in_ctx[i + 1] == 0 {
                    out_grad_sum += (lum(ctx_after, i + 1) as f64 - l).abs();
                    out_grad_cnt += 1;
                }
                if y + 1 < ch && outer_ring[i + cw] > 0 && mask_a_in_ctx[i + cw] == 0 {
                    out_grad_sum += (lum(ctx_after, i + cw) as f64 - l).abs();
                    out_grad_cnt += 1;
                }
            } else if is_inner_seam {
                in_lum_sum += l;
                in_cnt += 1;
                if (l as f32) >= ink_thresh {
                    in_bg_lum_sum += l;
                    in_bg_cnt += 1;
                }
                if x + 1 < cw && mask_a_in_ctx[i + 1] > 0 {
                    in_grad_sum += (lum(ctx_after, i + 1) as f64 - l).abs();
                    in_grad_cnt += 1;
                }
                if y + 1 < ch && mask_a_in_ctx[i + cw] > 0 {
                    in_grad_sum += (lum(ctx_after, i + cw) as f64 - l).abs();
                    in_grad_cnt += 1;
                }
            }
        }
    }

    let (out_lum, in_lum) = if out_bg_cnt >= 16 && in_bg_cnt >= 16 {
        (
            (out_bg_lum_sum / out_bg_cnt as f64) as f32,
            (in_bg_lum_sum / in_bg_cnt as f64) as f32,
        )
    } else {
        let ol = if out_cnt > 0 {
            (out_lum_sum / out_cnt as f64) as f32
        } else {
            analysis.ring_lum_mean
        };
        let il = if in_cnt > 0 {
            (in_lum_sum / in_cnt as f64) as f32
        } else {
            ol
        };
        (ol, il)
    };
    let out_grad = if out_grad_cnt > 0 {
        (out_grad_sum / out_grad_cnt as f64) as f32
    } else {
        analysis.ring_grad_energy
    };
    let in_grad = if in_grad_cnt > 0 {
        (in_grad_sum / in_grad_cnt as f64) as f32
    } else {
        out_grad
    };

    let seam_ring_lum_diff = (in_lum - out_lum).abs();
    let seam_ring_grad_energy_diff = (in_grad - out_grad).abs();

    // Measure boundary stroke breaks: for each detected ink endpoint outside A, check whether
    // dark ink continues inside A within 3..7 px along its inward tangent!
    let eps = extract_boundary_endpoints(ctx_after, mask_a_in_ctx, cw, ch, analysis.ring_lum_mean);
    let mut broken = 0usize;
    for ep in &eps {
        let ep_lum = (77.0 * ep.ink_rgb[0] as f32
            + 150.0 * ep.ink_rgb[1] as f32
            + 29.0 * ep.ink_rgb[2] as f32)
            / 256.0;
        let mut continued = false;
        for step in [2.0f32, 3.5, 5.0, 6.5] {
            let sx = (ep.pos[0] + ep.tangent[0] * step).round() as isize;
            let sy = (ep.pos[1] + ep.tangent[1] * step).round() as isize;
            for oy in -1isize..=1 {
                for ox in -1isize..=1 {
                    let qx = sx + ox;
                    let qy = sy + oy;
                    if qx >= 0 && qy >= 0 && (qx as usize) < cw && (qy as usize) < ch {
                        let qi = (qy as usize) * cw + (qx as usize);
                        if mask_a_in_ctx[qi] > 0 {
                            let ql = lum(ctx_after, qi);
                            if ql <= (ep_lum + 55.0).min(ink_thresh + 20.0) {
                                continued = true;
                            }
                        }
                    }
                }
            }
        }
        if !continued {
            broken += 1;
        }
    }

    let line_continuity_score = if eps.is_empty() {
        None
    } else {
        Some(((eps.len() - broken) as f32) / (eps.len() as f32))
    };

    // Texture period & phase match inside A if outer ring is periodic
    let texture_period_px = analysis.dominant_period_x.or(analysis.dominant_period_y);
    let texture_phase_match = if let Some(p) = texture_period_px {
        let ps = p as usize;
        let mut sum_diff = 0.0f64;
        let mut pairs = 0usize;
        for y in 0..ch {
            let row = y * cw;
            for x in 0..cw {
                let i = row + x;
                if mask_a_in_ctx[i] == 0 {
                    continue;
                }
                if x + ps < cw && mask_a_in_ctx[i + ps] > 0 {
                    sum_diff += (lum(ctx_after, i) as f64 - lum(ctx_after, i + ps) as f64).abs();
                    pairs += 1;
                }
                if y + ps < ch && mask_a_in_ctx[i + ps * cw] > 0 {
                    sum_diff +=
                        (lum(ctx_after, i) as f64 - lum(ctx_after, i + ps * cw) as f64).abs();
                    pairs += 1;
                }
            }
        }
        if pairs > 0 {
            let avg_d = (sum_diff / pairs as f64) as f32;
            Some((1.0 - (avg_d / 90.0)).clamp(0.0, 1.0))
        } else {
            None
        }
    } else {
        None
    };

    let residual_ink_ratio = if mask_total > 0 {
        (residual_dark as f32) / (mask_total as f32)
    } else {
        0.0
    };

    let mut doubtful_reason = None;
    if changed_outside_a > 0 {
        doubtful_reason = Some(format!(
            "Нарушение инварианта: изменено {changed_outside_a} каналов вне маски A"
        ));
    } else if seam_ring_lum_diff > 28.0 {
        doubtful_reason = Some(format!(
            "Заметный перепад яркости на шве ({seam_ring_lum_diff:.1})"
        ));
    } else if eps.len() >= 2 && broken * 100 >= eps.len() * 65 {
        doubtful_reason = Some(format!(
            "Разрыв контуров на границе маски ({broken} из {})",
            eps.len()
        ));
    } else if analysis.art_class == ArtClass::Screentone && seam_ring_grad_energy_diff > 24.0 {
        doubtful_reason = Some(format!(
            "Смягчение растра на стыке (Δградиента {seam_ring_grad_energy_diff:.1})"
        ));
    }
    let _ = n;

    R035Metrics {
        changed_outside_a,
        boundary_stroke_breaks: broken,
        boundary_endpoints_total: eps.len(),
        line_continuity_score,
        seam_ring_lum_diff,
        seam_ring_grad_energy_diff,
        texture_period_px,
        texture_phase_match,
        residual_ink_ratio,
        art_class: analysis.art_class,
        doubtful_result: doubtful_reason.is_some(),
        doubtful_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grain_val(x: usize, y: usize) -> i32 {
        let h = ((x as u32 + 7 * y as u32) ^ (y as u32 * 91)).wrapping_mul(1623456811);
        ((h >> 26) % 11) as i32 - 5
    }

    #[test]
    fn rt7_staggered_grainy_screentone_dots_classified_as_screentone_not_lineart() {
        let cw = 220usize;
        let ch = 80usize;
        let mut mask = vec![0u8; cw * ch];
        for y in 36..44 {
            for x in 30..190 {
                mask[y * cw + x] = 255;
            }
        }
        for p in 6..=9usize {
            let mut rgb = vec![0u8; cw * ch * 3];
            for y in 0..ch {
                for x in 0..cw {
                    let row_shift = ((y / p) % 2) * (p / 2);
                    let u = ((x + row_shift) % p) as isize - (p / 2) as isize;
                    let v = (y % p) as isize - (p / 2) as isize;
                    let dot = (u * u + v * v) as f32 <= (p * p) as f32 * 0.09;
                    let g = (if dot { 21 } else { 218 } + grain_val(x, y)).clamp(0, 255) as u8;
                    let o = (y * cw + x) * 3;
                    rgb[o] = g;
                    rgb[o + 1] = g;
                    rgb[o + 2] = g;
                }
            }
            let analysis = analyze_art_ring(&rgb, &mask, cw, ch);
            assert_eq!(
                analysis.art_class,
                ArtClass::Screentone,
                "staggered dots p={p} with grain must classify as Screentone, got {:?} ({})",
                analysis.art_class,
                analysis.explanation_ru
            );
            let decision = choose_smart_auto_profile(&analysis, true, &[]);
            assert_eq!(decision.chosen_method, "smart_restore_bg");
        }
    }

    #[test]
    fn rt7_grainy_gradient_classified_flat_and_routes_to_fast_cv() {
        let cw = 180usize;
        let ch = 80usize;
        let mut mask = vec![0u8; cw * ch];
        for y in 36..44 {
            for x in 30..150 {
                mask[y * cw + x] = 255;
            }
        }
        let mut rgb = vec![0u8; cw * ch * 3];
        for y in 0..ch {
            for x in 0..cw {
                let g = (152 + ((x as i32 - 90) * 12) / 100 + ((y as i32 - 40) * 15) / 100
                    + grain_val(x, y))
                    .clamp(0, 255) as u8;
                let o = (y * cw + x) * 3;
                rgb[o] = g;
                rgb[o + 1] = g;
                rgb[o + 2] = g;
            }
        }
        let analysis = analyze_art_ring(&rgb, &mask, cw, ch);
        assert_eq!(analysis.art_class, ArtClass::Flat, "{}", analysis.explanation_ru);
        let decision = choose_smart_auto_profile(&analysis, true, &[]);
        assert_eq!(decision.chosen_method, "fast_cv");
    }

    #[test]
    fn rt7_lineart_routes_to_fast_lama_when_available_and_smart_lines_when_absent() {
        let analysis = ArtRingAnalysis {
            art_class: ArtClass::Lineart,
            ring_lum_mean: 210.0,
            ring_lum_std: 50.0,
            ring_grad_energy: 20.0,
            dominant_period_x: None,
            dominant_period_y: None,
            periodic_score: 0.1,
            boundary_endpoints: 6,
            explanation_ru: "Найдены контуры".into(),
        };
        assert_eq!(choose_smart_auto_profile(&analysis, true, &[]).chosen_method, "fast_lama");
        assert_eq!(
            choose_smart_auto_profile(&analysis, false, &[]).chosen_method,
            "smart_continue_lines"
        );
    }
}
