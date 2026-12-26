//! MA-14.2: Single pinned inpainting API graph (`sdxl_inpaint_v1`) without weights, secrets,
//! or absolute paths, strict Rust graph validator (rejecting forbidden/network nodes and LLM graphs),
//! ComfyUI `LoadImage` mask polarity (`1 - alpha`), multiple-of-8 padding for `InpaintModelConditioning`,
//! inverse transform, and strict outside-mask-A invariance (`changed_outside_a == 0`).

use image::{GrayImage, ImageFormat, RgbImage, Rgba, RgbaImage};
use miko_cleaner::{analyze_art_ring, blend_candidate_strict_a, compute_r035_metrics, R035Metrics};
use miko_core::validate_comfyui_checkpoint_id;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashSet, io::Cursor};

pub(crate) const PROFILE_SDXL_INPAINT_V1: &str = "sdxl_inpaint_v1";
pub(crate) const EXPECTED_OUTPUT_NODE_ID: &str = "9";
pub(crate) const MAX_COMFY_PADDED_DIM: u32 = 1536;
pub(crate) const CONTEXT_MARGIN_PX: u32 = 64;

/// Required standard ComfyUI nodes for `sdxl_inpaint_v1`.
pub(crate) const REQUIRED_GRAPH_NODES: &[&str] = &[
    "CheckpointLoaderSimple",
    "LoadImage",
    "CLIPTextEncode",
    "InpaintModelConditioning",
    "KSampler",
    "VAEDecode",
    "SaveImage",
];

/// Network / arbitrary-IO nodes strictly forbidden inside any validated graph (R06 / MA-14.1).
pub(crate) const FORBIDDEN_NETWORK_NODES: &[&str] = &[
    "LoadImageFromUrl",
    "LoadImageByUrl",
    "SaveImageWebsocket",
    "HTTPRequest",
    "HttpRequest",
    "WebhookNode",
    "FetchImage",
    "DownloadModel",
    "PythonEval",
    "ShellExec",
];

pub(crate) const ALLOWED_SAMPLERS: &[&str] = &[
    "euler",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_sde",
];

pub(crate) const ALLOWED_SCHEDULERS: &[&str] = &["normal", "karras", "exponential", "sgm_uniform"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ComfyInpaintParams {
    pub profile_id: String,
    pub checkpoint: String,
    pub positive_prompt: String,
    pub negative_prompt: String,
    pub steps: u32,
    pub cfg: f32,
    pub denoise: f32,
    pub seed: u64,
    pub sampler_name: String,
    pub scheduler: String,
    pub feather_px: u32,
}

impl Default for ComfyInpaintParams {
    fn default() -> Self {
        Self {
            profile_id: PROFILE_SDXL_INPAINT_V1.into(),
            checkpoint: String::new(),
            positive_prompt:
                "clean manga background art, consistent ink lines and screentone, no text".into(),
            negative_prompt: "text, letters, kanji, watermark, blurry, distorted lines".into(),
            steps: 24,
            cfg: 6.5,
            denoise: 0.85,
            seed: 42,
            sampler_name: "dpmpp_2m".into(),
            scheduler: "karras".into(),
            feather_px: 3,
        }
    }
}

impl ComfyInpaintParams {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.profile_id != PROFILE_SDXL_INPAINT_V1 {
            return Err(format!(
                "Неподдерживаемый логический профиль графа '{}' (разрешён только '{PROFILE_SDXL_INPAINT_V1}')",
                self.profile_id
            ));
        }
        let ckpt = validate_comfyui_checkpoint_id(&self.checkpoint)?;
        if ckpt.is_empty() {
            return Err("Выберите проверенный чекпоинт ComfyUI перед запуском".into());
        }
        if self.positive_prompt.len() > 1000 || self.negative_prompt.len() > 1000 {
            return Err("Промпт превышает лимит 1000 байт".into());
        }
        if !(8..=50).contains(&self.steps) {
            return Err("Параметр steps должен быть в пределах 8..=50".into());
        }
        if !self.cfg.is_finite() || !(1.0..=12.0).contains(&self.cfg) {
            return Err("Параметр cfg должен быть в пределах 1.0..=12.0".into());
        }
        if !self.denoise.is_finite() || !(0.2..=1.0).contains(&self.denoise) {
            return Err("Параметр denoise должен быть в пределах 0.2..=1.0".into());
        }
        if !ALLOWED_SAMPLERS.contains(&self.sampler_name.as_str()) {
            return Err(format!("Запрещённый sampler_name '{}'", self.sampler_name));
        }
        if !ALLOWED_SCHEDULERS.contains(&self.scheduler.as_str()) {
            return Err(format!("Запрещённый scheduler '{}'", self.scheduler));
        }
        if self.feather_px > 16 {
            return Err("Параметр feather_px должен быть в пределах 0..=16".into());
        }
        Ok(())
    }
}

/// Builds the single built-in pinned `sdxl_inpaint_v1` API graph (MA-14.2).
/// Zero weights, zero secrets, zero absolute paths, zero network nodes.
pub(crate) fn build_sdxl_inpaint_graph(
    params: &ComfyInpaintParams,
    uploaded_image_name: &str,
    uploaded_mask_name: &str,
    output_prefix: &str,
) -> Result<Value, String> {
    params.validate()?;
    if uploaded_image_name.trim().is_empty() || uploaded_mask_name.trim().is_empty() {
        return Err("Имена загруженного фрагмента и маски не могут быть пустыми".into());
    }
    if output_prefix.is_empty()
        || output_prefix.len() > 64
        || !output_prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("Некорректный префикс выходного файла".into());
    }
    Ok(json!({
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": params.checkpoint }
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": { "image": uploaded_image_name }
        },
        "3": {
            "class_type": "LoadImage",
            "inputs": { "image": uploaded_mask_name }
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": params.positive_prompt,
                "clip": ["1", 1]
            }
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": params.negative_prompt,
                "clip": ["1", 1]
            }
        },
        "6": {
            "class_type": "InpaintModelConditioning",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["1", 2],
                "pixels": ["2", 0],
                "mask": ["3", 1],
                "noise_mask": true
            }
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": params.sampler_name,
                "scheduler": params.scheduler,
                "denoise": params.denoise,
                "model": ["1", 0],
                "positive": ["6", 0],
                "negative": ["6", 1],
                "latent_image": ["6", 2]
            }
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["7", 0],
                "vae": ["1", 2]
            }
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": output_prefix,
                "images": ["8", 0]
            }
        }
    }))
}

/// Independent strict Rust validator for ComfyUI API graphs (MA-14.2).
/// Validates exact node set, allowed class types, wiring, single SaveImage output,
/// verified checkpoint membership, parameter bounds, and rejects any forbidden/network nodes
/// or absolute paths. Never accepts untrusted LLM-authored graphs!
pub(crate) fn validate_comfy_graph(
    graph: &Value,
    allowed_checkpoints: &[String],
) -> Result<(), String> {
    let obj = graph
        .as_object()
        .ok_or_else(|| "Граф ComfyUI должен быть JSON-объектом узлов".to_string())?;
    let expected_ids: HashSet<&str> = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
        .into_iter()
        .collect();
    let actual_ids: HashSet<&str> = obj.keys().map(String::as_str).collect();
    if actual_ids != expected_ids {
        return Err(
            "Состав узлов графа не совпадает с единственным разрешённым шаблоном sdxl_inpaint_v1"
                .into(),
        );
    }

    let allowed_types: HashSet<&str> = REQUIRED_GRAPH_NODES.iter().copied().collect();
    let forbidden_types: HashSet<&str> = FORBIDDEN_NETWORK_NODES.iter().copied().collect();

    let expected_node_types = [
        ("1", "CheckpointLoaderSimple"),
        ("2", "LoadImage"),
        ("3", "LoadImage"),
        ("4", "CLIPTextEncode"),
        ("5", "CLIPTextEncode"),
        ("6", "InpaintModelConditioning"),
        ("7", "KSampler"),
        ("8", "VAEDecode"),
        ("9", "SaveImage"),
    ];

    let mut save_count = 0usize;
    for (nid, node_val) in obj {
        let ct = node_val["class_type"]
            .as_str()
            .ok_or_else(|| format!("Узел '{nid}' не имеет class_type"))?;
        if forbidden_types.contains(ct) || !allowed_types.contains(ct) {
            return Err(format!(
                "Запрещённый тип узла '{ct}' в узле '{nid}' (разрешён только встроенный граф sdxl_inpaint_v1)"
            ));
        }
        if ct == "SaveImage" {
            save_count += 1;
        }
        // Reject absolute paths or URLs anywhere in string inputs
        if let Some(inputs) = node_val["inputs"].as_object() {
            for (k, v) in inputs {
                if let Some(s) = v.as_str() {
                    let low = s.to_ascii_lowercase();
                    if low.contains("http://")
                        || low.contains("https://")
                        || low.contains("file://")
                        || low.contains("\\\\")
                        || (k != "text"
                            && (s.starts_with('/')
                                || s.contains("..")
                                || s.as_bytes().get(1) == Some(&b':')))
                    {
                        return Err(format!(
                            "Запрещённый путь или URL в входе '{k}' узла '{nid}'"
                        ));
                    }
                }
            }
        }
    }
    if save_count != 1 {
        return Err("Граф должен содержать ровно один выходной узел SaveImage".into());
    }
    for (nid, exp_ct) in expected_node_types {
        let got = obj[nid]["class_type"].as_str().unwrap_or("");
        if got != exp_ct {
            return Err(format!(
                "Узел '{nid}' должен иметь тип '{exp_ct}', получено '{got}'"
            ));
        }
    }

    // Verify checkpoint is in probed allowed_checkpoints
    let ckpt = obj["1"]["inputs"]["ckpt_name"]
        .as_str()
        .ok_or_else(|| "Отсутствует ckpt_name в узле 1".to_string())?;
    validate_comfyui_checkpoint_id(ckpt)?;
    if !allowed_checkpoints.iter().any(|c| c == ckpt) {
        return Err(format!(
            "Чекпоинт '{ckpt}' отсутствует в проверенном списке моделей ComfyUI"
        ));
    }

    // Verify critical wiring (no swapped mask/image/VAE/SaveImage links!)
    let expect_link = |nid: &str, field: &str, src_id: &str, slot: u64| -> Result<(), String> {
        let arr = obj[nid]["inputs"][field]
            .as_array()
            .ok_or_else(|| format!("Ожидалась связь в узле '{nid}.{field}'"))?;
        if arr.len() != 2 || arr[0].as_str() != Some(src_id) || arr[1].as_u64() != Some(slot) {
            return Err(format!(
                "Неверная связь в узле '{nid}.{field}': ожидалось [{src_id}, {slot}]"
            ));
        }
        Ok(())
    };
    expect_link("4", "clip", "1", 1)?;
    expect_link("5", "clip", "1", 1)?;
    expect_link("6", "positive", "4", 0)?;
    expect_link("6", "negative", "5", 0)?;
    expect_link("6", "vae", "1", 2)?;
    expect_link("6", "pixels", "2", 0)?;
    expect_link("6", "mask", "3", 1)?;
    expect_link("7", "model", "1", 0)?;
    expect_link("7", "positive", "6", 0)?;
    expect_link("7", "negative", "6", 1)?;
    expect_link("7", "latent_image", "6", 2)?;
    expect_link("8", "samples", "7", 0)?;
    expect_link("8", "vae", "1", 2)?;
    expect_link("9", "images", "8", 0)?;

    // Verify KSampler parameter bounds
    let ks = &obj["7"]["inputs"];
    let steps = ks["steps"].as_u64().unwrap_or(0);
    let cfg = ks["cfg"].as_f64().unwrap_or(0.0);
    let denoise = ks["denoise"].as_f64().unwrap_or(0.0);
    let sampler = ks["sampler_name"].as_str().unwrap_or("");
    let scheduler = ks["scheduler"].as_str().unwrap_or("");
    if !(8..=50).contains(&steps) {
        return Err(format!("Параметр steps={steps} вне пределов 8..=50"));
    }
    if !(1.0..=12.0).contains(&cfg) {
        return Err(format!("Параметр cfg={cfg} вне пределов 1.0..=12.0"));
    }
    if !(0.2..=1.0).contains(&denoise) {
        return Err(format!("Параметр denoise={denoise} вне пределов 0.2..=1.0"));
    }
    if !ALLOWED_SAMPLERS.contains(&sampler) {
        return Err(format!("Недопустимый sampler_name '{sampler}'"));
    }
    if !ALLOWED_SCHEDULERS.contains(&scheduler) {
        return Err(format!("Недопустимый scheduler '{scheduler}'"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Mask Polarity (`1 - alpha`), Multiple-of-8 Padding & Inverse Transform
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ComfyCropTransform {
    /// Visible A-mask bounding rect `[x1, y1, x2, y2]` in page coordinates.
    pub mask_rect: [u32; 4],
    /// Context crop rect `[x1, y1, x2, y2]` in page coordinates (before multiple-of-8 padding).
    pub crop_rect: [u32; 4],
    pub crop_w: u32,
    pub crop_h: u32,
    pub pad_left: u32,
    pub pad_top: u32,
    pub pad_right: u32,
    pub pad_bottom: u32,
    /// Exact dimensions sent to ComfyUI (guaranteed divisible by 8 for `InpaintModelConditioning`).
    pub padded_w: u32,
    pub padded_h: u32,
}

pub(crate) struct PreparedComfyInputs {
    pub transform: ComfyCropTransform,
    pub crop_rgb_png: Vec<u8>,
    /// ComfyUI `LoadImage` RGBA mask PNG where `alpha = 255 - mask_g` (`1 - alpha == mask_g`).
    pub comfy_mask_rgba_png: Vec<u8>,
    pub active_a_pixels: usize,
}

/// Computes outward context crop + multiple-of-8 padding + ComfyUI `1 - alpha` RGBA mask PNG.
/// Rejects empty mask `A` or crops exceeding `MAX_COMFY_PADDED_DIM`.
pub(crate) fn prepare_comfy_inputs(
    base_full: &RgbImage,
    mask_a_full: &GrayImage,
    feather_px: u32,
) -> Result<PreparedComfyInputs, String> {
    let (img_w, img_h) = base_full.dimensions();
    if mask_a_full.dimensions() != (img_w, img_h) {
        return Err("Размеры маски A не совпадают с размерами страницы".into());
    }
    // Find tight bounding box of non-zero mask A
    let mut min_x = img_w;
    let mut min_y = img_h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut active = 0usize;
    for y in 0..img_h {
        for x in 0..img_w {
            if mask_a_full.get_pixel(x, y)[0] > 0 {
                active += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if active == 0 || min_x >= max_x || min_y >= max_y {
        return Err("Пустая маска A: нечего передавать в ComfyUI".into());
    }

    // Outward context crop clamped to page bounds
    let cx1 = min_x.saturating_sub(CONTEXT_MARGIN_PX);
    let cy1 = min_y.saturating_sub(CONTEXT_MARGIN_PX);
    let cx2 = (max_x + CONTEXT_MARGIN_PX).min(img_w);
    let cy2 = (max_y + CONTEXT_MARGIN_PX).min(img_h);
    let crop_w = cx2 - cx1;
    let crop_h = cy2 - cy1;

    // Pad outwards to exact multiple of 8 (InpaintModelConditioning crops non-multiple-of-8!)
    let padded_w = crop_w.div_ceil(8).max(8) * 8;
    let padded_h = crop_h.div_ceil(8).max(8) * 8;
    if padded_w > MAX_COMFY_PADDED_DIM || padded_h > MAX_COMFY_PADDED_DIM {
        return Err(format!(
            "Кроп с полями ({padded_w}×{padded_h}) превышает предел {MAX_COMFY_PADDED_DIM}×{MAX_COMFY_PADDED_DIM} — уменьшите область маски"
        ));
    }
    let pad_total_x = padded_w - crop_w;
    let pad_total_y = padded_h - crop_h;
    let pad_left = pad_total_x / 2;
    let pad_right = pad_total_x - pad_left;
    let pad_top = pad_total_y / 2;
    let pad_bottom = pad_total_y - pad_top;

    // Extract base_crop and mask_a_crop
    let mut base_crop = RgbImage::new(crop_w, crop_h);
    let mut mask_a_crop = GrayImage::new(crop_w, crop_h);
    for y in 0..crop_h {
        for x in 0..crop_w {
            base_crop.put_pixel(x, y, *base_full.get_pixel(cx1 + x, cy1 + y));
            mask_a_crop.put_pixel(x, y, *mask_a_full.get_pixel(cx1 + x, cy1 + y));
        }
    }

    // Build edge-replicated padded RGB image + ComfyUI RGBA mask (`alpha = 255 - mask_g`)
    let mut padded_rgb = RgbImage::new(padded_w, padded_h);
    let mut padded_mask_rgba = RgbaImage::new(padded_w, padded_h);
    let g_dilate = feather_px.clamp(0, 8) as i32;

    for py in 0..padded_h {
        let src_y = py.saturating_sub(pad_top).min(crop_h.saturating_sub(1));
        let in_y = py >= pad_top && py < pad_top + crop_h;
        for px in 0..padded_w {
            let src_x = px.saturating_sub(pad_left).min(crop_w.saturating_sub(1));
            let in_x = px >= pad_left && px < pad_left + crop_w;
            let rgb = *base_crop.get_pixel(src_x, src_y);
            padded_rgb.put_pixel(px, py, rgb);

            // Compute generator mask G (preserving exact polarity; padding stays 0 -> alpha=255!)
            let g_val: u8 = if in_x && in_y {
                let mut m = mask_a_crop.get_pixel(src_x, src_y)[0];
                if m == 0 && g_dilate > 0 {
                    // Mild generator context ring around A (final output is STILL hard-clipped to A!)
                    let sx = src_x as i32;
                    let sy = src_y as i32;
                    'ring: for dy in -g_dilate..=g_dilate {
                        for dx in -g_dilate..=g_dilate {
                            if dx * dx + dy * dy > g_dilate * g_dilate {
                                continue;
                            }
                            let nx = sx + dx;
                            let ny = sy + dy;
                            if nx >= 0 && ny >= 0 && (nx as u32) < crop_w && (ny as u32) < crop_h {
                                let nv = mask_a_crop.get_pixel(nx as u32, ny as u32)[0];
                                if nv > 0 {
                                    m = nv;
                                    break 'ring;
                                }
                            }
                        }
                    }
                }
                m
            } else {
                0
            };

            // ComfyUI `LoadImage` computes `mask = 1.0 - alpha`!
            // Therefore: mask=0 (keep untouched) -> alpha=255 (opaque);
            //            mask=255 (inpaint)       -> alpha=0 (transparent);
            //            mask=128 (half weight)   -> alpha=127.
            let alpha = 255u8.saturating_sub(g_val);
            padded_mask_rgba.put_pixel(px, py, Rgba([rgb[0], rgb[1], rgb[2], alpha]));
        }
    }

    let mut crop_rgb_png = Vec::new();
    padded_rgb
        .write_to(&mut Cursor::new(&mut crop_rgb_png), ImageFormat::Png)
        .map_err(|e| format!("Ошибка кодирования кропа PNG: {e}"))?;
    let mut comfy_mask_rgba_png = Vec::new();
    padded_mask_rgba
        .write_to(&mut Cursor::new(&mut comfy_mask_rgba_png), ImageFormat::Png)
        .map_err(|e| format!("Ошибка кодирования RGBA-маски PNG: {e}"))?;

    Ok(PreparedComfyInputs {
        transform: ComfyCropTransform {
            mask_rect: [min_x, min_y, max_x, max_y],
            crop_rect: [cx1, cy1, cx2, cy2],
            crop_w,
            crop_h,
            pad_left,
            pad_top,
            pad_right,
            pad_bottom,
            padded_w,
            padded_h,
        },
        crop_rgb_png,
        comfy_mask_rgba_png,
        active_a_pixels: active,
    })
}

pub(crate) struct ComposedComfyResult {
    pub composed_full: RgbImage,
    pub changed_outside_a: usize,
    pub changed_inside_a: usize,
    pub metrics: R035Metrics,
}

/// Applies inverse transform (strips multiple-of-8 padding) and blends ComfyUI generated pixels
/// strictly inside allowed mask `A` using `blend_candidate_strict_a` (guaranteeing `changed_outside_a == 0`).
pub(crate) fn compose_comfy_output(
    base_full: &RgbImage,
    mask_a_full: &GrayImage,
    transform: &ComfyCropTransform,
    returned_padded: &RgbImage,
    feather_px: u32,
) -> Result<ComposedComfyResult, String> {
    if returned_padded.dimensions() != (transform.padded_w, transform.padded_h) {
        return Err(format!(
            "Размеры выхода ComfyUI {:?} не совпадают с ожидаемыми {}×{}",
            returned_padded.dimensions(),
            transform.padded_w,
            transform.padded_h
        ));
    }
    // 1. Inverse transform: strip multiple-of-8 padding back to exact crop_w × crop_h
    let mut unpadded = RgbImage::new(transform.crop_w, transform.crop_h);
    let mut base_crop = RgbImage::new(transform.crop_w, transform.crop_h);
    let mut mask_a_crop = GrayImage::new(transform.crop_w, transform.crop_h);
    let [cx1, cy1, _, _] = transform.crop_rect;
    for y in 0..transform.crop_h {
        for x in 0..transform.crop_w {
            unpadded.put_pixel(
                x,
                y,
                *returned_padded.get_pixel(transform.pad_left + x, transform.pad_top + y),
            );
            base_crop.put_pixel(x, y, *base_full.get_pixel(cx1 + x, cy1 + y));
            mask_a_crop.put_pixel(x, y, *mask_a_full.get_pixel(cx1 + x, cy1 + y));
        }
    }

    // 2. Strict A-mask blend (zero feather outside A; holes stay byte-identical to base_full!)
    let (fw, fh) = base_full.dimensions();
    let crop_rect_i32 = [
        cx1 as i32,
        cy1 as i32,
        (cx1 + transform.crop_w) as i32,
        (cy1 + transform.crop_h) as i32,
    ];
    let (blended_bytes, outside_crop) = blend_candidate_strict_a(
        base_crop.as_raw(),
        unpadded.as_raw(),
        mask_a_crop.as_raw(),
        crop_rect_i32,
        fw as usize,
        fh as usize,
        feather_px.min(12) as u8,
    );
    if outside_crop != 0 {
        return Err(format!(
            "Нарушение инварианта маски A: {outside_crop} пикселей изменено вне A"
        ));
    }

    // 3. Paste strictly back into an independent copy of base_full and verify full-page invariance
    let mut composed_full = base_full.clone();
    let cw = transform.crop_w as usize;
    let ch = transform.crop_h as usize;
    for y in 0..transform.crop_h {
        for x in 0..transform.crop_w {
            if mask_a_crop.get_pixel(x, y)[0] > 0 {
                let off = (y as usize * cw + x as usize) * 3;
                composed_full.put_pixel(
                    cx1 + x,
                    cy1 + y,
                    image::Rgb([
                        blended_bytes[off],
                        blended_bytes[off + 1],
                        blended_bytes[off + 2],
                    ]),
                );
            }
        }
    }

    let mut changed_outside_a = 0usize;
    let mut changed_inside_a = 0usize;
    for y in 0..fh {
        for x in 0..fw {
            let diff = composed_full.get_pixel(x, y) != base_full.get_pixel(x, y);
            if diff {
                if mask_a_full.get_pixel(x, y)[0] == 0 {
                    changed_outside_a += 1;
                } else {
                    changed_inside_a += 1;
                }
            }
        }
    }
    if changed_outside_a != 0 {
        return Err(format!(
            "Нарушение инварианта полной страницы: {changed_outside_a} изменённых пикселей вне A"
        ));
    }
    let analysis = analyze_art_ring(base_crop.as_raw(), mask_a_crop.as_raw(), cw, ch);
    let metrics = compute_r035_metrics(
        &blended_bytes,
        mask_a_crop.as_raw(),
        cw,
        ch,
        changed_outside_a,
        &analysis,
    );
    Ok(ComposedComfyResult {
        composed_full,
        changed_outside_a,
        changed_inside_a,
        metrics,
    })
}

#[cfg(test)]
fn simulate_comfy_load_image_mask(mask_rgba_png: &[u8]) -> Result<GrayImage, String> {
    let rgba = image::load_from_memory_with_format(mask_rgba_png, ImageFormat::Png)
        .map_err(|e| e.to_string())?
        .to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let alpha = rgba.get_pixel(x, y)[3];
            // Exact ComfyUI LoadImage formula: mask = 1 - alpha
            out.put_pixel(x, y, image::Luma([255u8.saturating_sub(alpha)]));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn ma14_2_grid_mask_polarity_alpha_mult8_and_inverse_transform() {
        // Asymmetric grid with non-multiple-of-8 size (93×61), corner mark at (2,2),
        // interior hole [44..50, 20..28], and 0 / 128 / 255 mask values!
        let mut base = RgbImage::from_pixel(93, 61, Rgb([220, 218, 214]));
        // Unique asymmetric corner marker outside A
        base.put_pixel(2, 2, Rgb([15, 240, 30]));
        // Interior hole marker
        for y in 20..28 {
            for x in 44..50 {
                base.put_pixel(x, y, Rgb([250, 10, 250]));
            }
        }
        let mut mask_a = GrayImage::new(93, 61);
        for y in 12..46 {
            for x in 20..72 {
                if (44..50).contains(&x) && (20..28).contains(&y) {
                    continue; // hole stays 0!
                }
                let val = if x < 30 { 128 } else { 255 };
                mask_a.put_pixel(x, y, Luma([val]));
            }
        }

        let prep = prepare_comfy_inputs(&base, &mask_a, 0).unwrap();
        // Padded dimensions MUST be exact multiples of 8!
        assert_eq!(prep.transform.padded_w % 8, 0);
        assert_eq!(prep.transform.padded_h % 8, 0);

        // Verify ComfyUI LoadImage polarity (`1 - alpha`) recovers 0, 128, 255 at exact coordinates!
        let decoded_mask = simulate_comfy_load_image_mask(&prep.comfy_mask_rgba_png).unwrap();
        let [cx1, cy1, _, _] = prep.transform.crop_rect;
        let to_pad = |px: u32, py: u32| {
            (
                prep.transform.pad_left + (px - cx1),
                prep.transform.pad_top + (py - cy1),
            )
        };
        // Corner outside A -> 0
        let (c_x, c_y) = to_pad(2, 2);
        assert_eq!(decoded_mask.get_pixel(c_x, c_y)[0], 0);
        // Interior hole -> 0
        let (h_x, h_y) = to_pad(46, 23);
        assert_eq!(decoded_mask.get_pixel(h_x, h_y)[0], 0);
        // Half-weight region -> 128
        let (m_x, m_y) = to_pad(25, 30);
        assert_eq!(decoded_mask.get_pixel(m_x, m_y)[0], 128);
        // Full-weight region -> 255
        let (f_x, f_y) = to_pad(60, 30);
        assert_eq!(decoded_mask.get_pixel(f_x, f_y)[0], 255);

        // Simulate aggressive ComfyUI generator repainting EVERY pixel of padded image to [40, 80, 120]
        let fake_comfy_out = RgbImage::from_pixel(
            prep.transform.padded_w,
            prep.transform.padded_h,
            Rgb([40, 80, 120]),
        );
        let composed =
            compose_comfy_output(&base, &mask_a, &prep.transform, &fake_comfy_out, 2).unwrap();
        assert_eq!(composed.changed_outside_a, 0);
        assert!(composed.changed_inside_a > 0);
        // Asymmetric corner mark & hole pixel MUST remain byte-identical!
        assert_eq!(*composed.composed_full.get_pixel(2, 2), Rgb([15, 240, 30]));
        assert_eq!(
            *composed.composed_full.get_pixel(46, 23),
            Rgb([250, 10, 250])
        );
        // Inside A pixel changed
        assert_ne!(
            *composed.composed_full.get_pixel(60, 30),
            *base.get_pixel(60, 30)
        );
    }

    #[test]
    fn ma14_2_validator_rejects_bad_node_unlisted_checkpoint_and_urls() {
        let params = ComfyInpaintParams {
            checkpoint: "sdxl_inpaint_v1.safetensors".into(),
            ..Default::default()
        };
        let mut g = build_sdxl_inpaint_graph(&params, "in.png", "mask.png", "miko_out").unwrap();
        let allowed = vec!["sdxl_inpaint_v1.safetensors".to_string()];
        validate_comfy_graph(&g, &allowed).unwrap();

        // Unlisted checkpoint -> rejected
        assert!(validate_comfy_graph(&g, &["other.safetensors".to_string()]).is_err());

        // Forbidden network node -> rejected
        let mut g_net = g.clone();
        g_net["2"]["class_type"] = json!("LoadImageFromUrl");
        assert!(validate_comfy_graph(&g_net, &allowed).is_err());

        // Absolute path injection -> rejected
        let mut g_path = g.clone();
        g_path["2"]["inputs"]["image"] = json!("C:\\secret\\file.png");
        assert!(validate_comfy_graph(&g_path, &allowed).is_err());

        // Swapped wiring -> rejected
        g["6"]["inputs"]["mask"] = json!(["2", 0]);
        assert!(validate_comfy_graph(&g, &allowed).is_err());
    }
}
