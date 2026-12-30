use crate::cv::connected_components;
use image::RgbImage;
use miko_ort::ort::session::Session;
use miko_ort::ort::value::Tensor;
use miko_ort::{create_session, ExecutionProviderKind, OrtError};
use std::path::Path;

const LAMA_SIZE: usize = 512;
const LAMA_CLUSTER_MAX_SPAN: usize = 384;
const LAMA_CLUSTER_GAP_PX: usize = 64;
const LAMA_MAX_CLUSTERS: usize = 64;
const LAMA_TILE_INNER: usize = 384;
const LAMA_TILE_STEP: usize = 288;
const LAMA_TILE_OVERLAP: f32 = (LAMA_TILE_INNER - LAMA_TILE_STEP) as f32;

/// Нативный GPU-инпейнтер на базе `anime_lama.onnx` (`dreMaz/AnimeMangaInpainting`, 512×512).
pub struct AnimeLamaInpainter {
    session: Session,
    pub ep: ExecutionProviderKind,
    shrink_cuda_arena: bool,
}

#[inline]
fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (len as isize - 1) * 2;
    let mut m = i % period;
    if m < 0 {
        m += period;
    }
    if m >= len as isize {
        (period - m) as usize
    } else {
        m as usize
    }
}

#[inline]
fn sample_chw_bilinear(chw: &[f32], w: usize, h: usize, c: usize, fx: f32, fy: f32) -> f32 {
    let x = fx.clamp(0.0, (w - 1) as f32);
    let y = fy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = x - x0 as f32;
    let dy = y - y0 as f32;
    let plane = w * h;
    let off = c * plane;
    let v00 = chw[off + y0 * w + x0];
    let v01 = chw[off + y0 * w + x1];
    let v10 = chw[off + y1 * w + x0];
    let v11 = chw[off + y1 * w + x1];
    let top = v00 * (1.0 - dx) + v01 * dx;
    let bot = v10 * (1.0 - dx) + v11 * dx;
    top * (1.0 - dy) + bot * dy
}

#[inline]
fn sample_rgb_bilinear_norm(rgb: &[u8], w: usize, h: usize, c: usize, fx: f32, fy: f32) -> f32 {
    let x = fx.clamp(0.0, (w - 1) as f32);
    let y = fy.clamp(0.0, (h - 1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let dx = x - x0 as f32;
    let dy = y - y0 as f32;
    let v00 = rgb[(y0 * w + x0) * 3 + c] as f32;
    let v01 = rgb[(y0 * w + x1) * 3 + c] as f32;
    let v10 = rgb[(y1 * w + x0) * 3 + c] as f32;
    let v11 = rgb[(y1 * w + x1) * 3 + c] as f32;
    let top = v00 * (1.0 - dx) + v01 * dx;
    let bot = v10 * (1.0 - dx) + v11 * dx;
    (top * (1.0 - dy) + bot * dy) / 255.0
}

#[inline]
fn downsample_mask_box_any(mask: &[u8], src_w: usize, src_h: usize, tx: usize, ty: usize) -> f32 {
    let x0 = (tx * src_w) / LAMA_SIZE;
    let x1 = (((tx + 1) * src_w).div_ceil(LAMA_SIZE)).clamp(x0 + 1, src_w);
    let y0 = (ty * src_h) / LAMA_SIZE;
    let y1 = (((ty + 1) * src_h).div_ceil(LAMA_SIZE)).clamp(y0 + 1, src_h);
    for y in y0..y1 {
        let row = y * src_w;
        for x in x0..x1 {
            if mask[row + x] > 0 {
                return 1.0;
            }
        }
    }
    0.0
}

impl AnimeLamaInpainter {
    pub fn load(onnx_path: &Path, prefer_gpu: bool) -> Result<Self, OrtError> {
        let (session, ep) = create_session(onnx_path, prefer_gpu)?;
        Ok(Self {
            session,
            ep,
            shrink_cuda_arena: false,
        })
    }

    /// Включает или отключает сжатие CUDA-арены (`memory.enable_memory_arena_shrinkage`)
    /// после следующего инференса LaMa (для возврата VRAM в конце серии/фазы).
    pub fn set_shrink_cuda_arena(&mut self, enabled: bool) {
        self.shrink_cuda_arena = enabled;
    }

    fn run_512(&mut self, img_chw: Vec<f32>, mask_chw: Vec<f32>) -> Result<Vec<f32>, OrtError> {
        let img_t = Tensor::from_array(([1usize, 3, LAMA_SIZE, LAMA_SIZE], img_chw))?;
        let mask_t = Tensor::from_array(([1usize, 1, LAMA_SIZE, LAMA_SIZE], mask_chw))?;
        let shrink_opts = (self.shrink_cuda_arena && self.ep == ExecutionProviderKind::Cuda)
            .then(miko_ort::cuda_shrink_run_options)
            .transpose()
            .ok()
            .flatten();
        let outputs = if let Some(ref opts) = shrink_opts {
            self.session.run_with_options(
                miko_ort::ort::inputs!["image" => img_t, "mask" => mask_t],
                opts,
            )?
        } else {
            self.session
                .run(miko_ort::ort::inputs!["image" => img_t, "mask" => mask_t])?
        };
        if let Some(v) = outputs.get("inpainted") {
            let (_shape, slice) = v.try_extract_tensor::<f32>()?;
            return Ok(slice.to_vec());
        }
        if let Some((_, v)) = outputs.iter().next() {
            let (_shape, slice) = v.try_extract_tensor::<f32>()?;
            return Ok(slice.to_vec());
        }
        Err(OrtError::UnsupportedInput {
            name: "inpainted".to_string(),
            reason: "Модель anime_lama.onnx не вернула выходной тензор".to_string(),
        })
    }

    /// Инпейнтит кроп `crop_rect` с использованием широкого `512×512` контекста исходной страницы.
    /// Возвращает RGB-буфер размера `(cw * ch * 3)`, изменяя ТОЛЬКО пиксели с `crop_mask[i] > 0`.
    pub fn inpaint_on_page(
        &mut self,
        page: &RgbImage,
        crop_rect: [i32; 4],
        crop_mask: &[u8],
    ) -> Result<Vec<u8>, OrtError> {
        let (pw, ph) = page.dimensions();
        let rx0 = crop_rect[0].clamp(0, pw as i32);
        let ry0 = crop_rect[1].clamp(0, ph as i32);
        let rx1 = crop_rect[2].clamp(rx0, pw as i32);
        let ry1 = crop_rect[3].clamp(ry0, ph as i32);
        let cw = (rx1 - rx0) as usize;
        let ch = (ry1 - ry0) as usize;
        let mut out = vec![0u8; cw * ch * 3];
        if cw == 0 || ch == 0 || crop_mask.len() < cw * ch {
            return Ok(out);
        }

        let pwi = pw as usize;
        let phi = ph as usize;
        let raw_page = page.as_raw();
        for ry in 0..ch {
            let py = (ry0 as usize) + ry;
            let src_off = (py * pwi + (rx0 as usize)) * 3;
            let dst_off = ry * cw * 3;
            out[dst_off..dst_off + cw * 3].copy_from_slice(&raw_page[src_off..src_off + cw * 3]);
        }

        if !crop_mask[..cw * ch].iter().any(|&v| v > 0) {
            return Ok(out);
        }

        let plane = LAMA_SIZE * LAMA_SIZE;
        if cw <= 464 && ch <= 464 {
            let cx = (rx0 + rx1) / 2;
            let cy = (ry0 + ry1) / 2;
            let wx0 = if pw as i32 >= LAMA_SIZE as i32 {
                (cx - LAMA_SIZE as i32 / 2).clamp(0, pw as i32 - LAMA_SIZE as i32)
            } else {
                (pw as i32 - LAMA_SIZE as i32) / 2
            };
            let wy0 = if ph as i32 >= LAMA_SIZE as i32 {
                (cy - LAMA_SIZE as i32 / 2).clamp(0, ph as i32 - LAMA_SIZE as i32)
            } else {
                (ph as i32 - LAMA_SIZE as i32) / 2
            };

            let mut img_chw = vec![0.0f32; 3 * plane];
            let mut mask_chw = vec![0.0f32; plane];
            for ty in 0..LAMA_SIZE {
                let py_i = wy0 + ty as i32;
                let py_ref = reflect_idx(py_i as isize, phi);
                let in_y = py_i >= ry0 && py_i < ry1;
                for tx in 0..LAMA_SIZE {
                    let px_i = wx0 + tx as i32;
                    let px_ref = reflect_idx(px_i as isize, pwi);
                    let src_idx = (py_ref * pwi + px_ref) * 3;
                    let dst_idx = ty * LAMA_SIZE + tx;
                    img_chw[dst_idx] = raw_page[src_idx] as f32 / 255.0;
                    img_chw[plane + dst_idx] = raw_page[src_idx + 1] as f32 / 255.0;
                    img_chw[2 * plane + dst_idx] = raw_page[src_idx + 2] as f32 / 255.0;

                    if in_y && px_i >= rx0 && px_i < rx1 {
                        let mx = (px_i - rx0) as usize;
                        let my = (py_i - ry0) as usize;
                        if crop_mask[my * cw + mx] > 0 {
                            mask_chw[dst_idx] = 1.0;
                        }
                    }
                }
            }

            let pred = self.run_512(img_chw, mask_chw)?;
            if pred.len() >= 3 * plane {
                for ry in 0..ch {
                    let ty = (ry0 + ry as i32 - wy0) as usize;
                    for rx in 0..cw {
                        let ci = ry * cw + rx;
                        if crop_mask[ci] > 0 {
                            let tx = (rx0 + rx as i32 - wx0) as usize;
                            let si = ty * LAMA_SIZE + tx;
                            let di = ci * 3;
                            out[di] = (pred[si].clamp(0.0, 1.0) * 255.0).round() as u8;
                            out[di + 1] = (pred[plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                            out[di + 2] =
                                (pred[2 * plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                        }
                    }
                }
            }
            return Ok(out);
        }

        // Большой блок (> 464px): вырезаем максимально широкое квадратное окно вокруг кропа и масштабируем в 512×512
        let side = (cw.max(ch) + 64).min(pwi.max(phi));
        let win_w = side.min(pwi);
        let win_h = side.min(phi);
        let cx = (rx0 + rx1) / 2;
        let cy = (ry0 + ry1) / 2;
        let wx0 = (cx - win_w as i32 / 2).clamp(0, (pwi - win_w) as i32) as usize;
        let wy0 = (cy - win_h as i32 / 2).clamp(0, (phi - win_h) as i32) as usize;

        let mut win_rgb = vec![0u8; win_w * win_h * 3];
        let mut win_mask = vec![0u8; win_w * win_h];
        for wy in 0..win_h {
            let py = wy0 + wy;
            let src_off = (py * pwi + wx0) * 3;
            let dst_off = wy * win_w * 3;
            win_rgb[dst_off..dst_off + win_w * 3]
                .copy_from_slice(&raw_page[src_off..src_off + win_w * 3]);
        }
        for ry in 0..ch {
            let py = ry0 as usize + ry;
            if py < wy0 || py >= wy0 + win_h {
                continue;
            }
            let wy = py - wy0;
            for rx in 0..cw {
                let px = rx0 as usize + rx;
                if px >= wx0 && px < wx0 + win_w && crop_mask[ry * cw + rx] > 0 {
                    win_mask[wy * win_w + (px - wx0)] = 255;
                }
            }
        }

        self.inpaint_crop_rgb(&mut win_rgb, &win_mask, win_w, win_h)?;
        for ry in 0..ch {
            let py = ry0 as usize + ry;
            if py < wy0 || py >= wy0 + win_h {
                continue;
            }
            let wy = py - wy0;
            for rx in 0..cw {
                let ci = ry * cw + rx;
                let px = rx0 as usize + rx;
                if px >= wx0 && px < wx0 + win_w && crop_mask[ci] > 0 {
                    let si = (wy * win_w + (px - wx0)) * 3;
                    let di = ci * 3;
                    out[di] = win_rgb[si];
                    out[di + 1] = win_rgb[si + 1];
                    out[di + 2] = win_rgb[si + 2];
                }
            }
        }
        Ok(out)
    }

    /// Инпейнтит предварительно подготовленный (экранированный) RGB-кроп `cw × ch` на месте,
    /// модифицируя ТОЛЬКО пиксели с `mask[i] > 0`.
    pub fn inpaint_crop_rgb(
        &mut self,
        crop_rgb: &mut [u8],
        mask: &[u8],
        cw: usize,
        ch: usize,
    ) -> Result<(), OrtError> {
        if cw == 0 || ch == 0 || crop_rgb.len() < cw * ch * 3 || mask.len() < cw * ch {
            return Ok(());
        }
        if !mask[..cw * ch].iter().any(|&v| v > 0) {
            return Ok(());
        }

        let plane = LAMA_SIZE * LAMA_SIZE;
        let mut img_chw = vec![0.0f32; 3 * plane];
        let mut mask_chw = vec![0.0f32; plane];

        if cw <= LAMA_SIZE && ch <= LAMA_SIZE {
            let ox = (LAMA_SIZE - cw) / 2;
            let oy = (LAMA_SIZE - ch) / 2;
            for ty in 0..LAMA_SIZE {
                let sy = reflect_idx(ty as isize - oy as isize, ch);
                let in_y = ty >= oy && ty < oy + ch;
                for tx in 0..LAMA_SIZE {
                    let sx = reflect_idx(tx as isize - ox as isize, cw);
                    let s = (sy * cw + sx) * 3;
                    let d = ty * LAMA_SIZE + tx;
                    img_chw[d] = crop_rgb[s] as f32 / 255.0;
                    img_chw[plane + d] = crop_rgb[s + 1] as f32 / 255.0;
                    img_chw[2 * plane + d] = crop_rgb[s + 2] as f32 / 255.0;

                    if in_y && tx >= ox && tx < ox + cw && mask[(ty - oy) * cw + (tx - ox)] > 0 {
                        mask_chw[d] = 1.0;
                    }
                }
            }

            let pred = self.run_512(img_chw, mask_chw)?;
            if pred.len() >= 3 * plane {
                for ry in 0..ch {
                    let ty = oy + ry;
                    for rx in 0..cw {
                        let ci = ry * cw + rx;
                        if mask[ci] > 0 {
                            let si = ty * LAMA_SIZE + (ox + rx);
                            let di = ci * 3;
                            crop_rgb[di] = (pred[si].clamp(0.0, 1.0) * 255.0).round() as u8;
                            crop_rgb[di + 1] =
                                (pred[plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                            crop_rgb[di + 2] =
                                (pred[2 * plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                        }
                    }
                }
            }
            return Ok(());
        }

        // Кроп крупнее 512px по одной/обеим осям: билинейный ресайз в 512×512 и обратно
        let sx_scale = (cw - 1) as f32 / (LAMA_SIZE - 1) as f32;
        let sy_scale = (ch - 1) as f32 / (LAMA_SIZE - 1) as f32;
        for ty in 0..LAMA_SIZE {
            let fy = ty as f32 * sy_scale;
            for tx in 0..LAMA_SIZE {
                let fx = tx as f32 * sx_scale;
                let d = ty * LAMA_SIZE + tx;
                img_chw[d] = sample_rgb_bilinear_norm(crop_rgb, cw, ch, 0, fx, fy);
                img_chw[plane + d] = sample_rgb_bilinear_norm(crop_rgb, cw, ch, 1, fx, fy);
                img_chw[2 * plane + d] = sample_rgb_bilinear_norm(crop_rgb, cw, ch, 2, fx, fy);
                mask_chw[d] = downsample_mask_box_any(mask, cw, ch, tx, ty);
            }
        }

        let pred = self.run_512(img_chw, mask_chw)?;
        if pred.len() >= 3 * plane {
            let inv_x = (LAMA_SIZE - 1) as f32 / (cw - 1).max(1) as f32;
            let inv_y = (LAMA_SIZE - 1) as f32 / (ch - 1).max(1) as f32;
            for ry in 0..ch {
                let fy = ry as f32 * inv_y;
                for rx in 0..cw {
                    let ci = ry * cw + rx;
                    if mask[ci] > 0 {
                        let fx = rx as f32 * inv_x;
                        let di = ci * 3;
                        crop_rgb[di] = (sample_chw_bilinear(&pred, LAMA_SIZE, LAMA_SIZE, 0, fx, fy)
                            .clamp(0.0, 1.0)
                            * 255.0)
                            .round() as u8;
                        crop_rgb[di + 1] =
                            (sample_chw_bilinear(&pred, LAMA_SIZE, LAMA_SIZE, 1, fx, fy)
                                .clamp(0.0, 1.0)
                                * 255.0)
                                .round() as u8;
                        crop_rgb[di + 2] =
                            (sample_chw_bilinear(&pred, LAMA_SIZE, LAMA_SIZE, 2, fx, fy)
                                .clamp(0.0, 1.0)
                                * 255.0)
                                .round() as u8;
                    }
                }
            }
        }
        Ok(())
    }

    /// Вычисляет кандидат ретуши на независимом буфере для контекстного кропа `context_rect`
    /// с рабочей маской `mask_g` (размера `cw * ch`, `0`/`255`).
    /// Не модифицирует `base`; возвращает `(crop_rgb, scale_x, scale_y)` для обратного преобразования R03.
    ///
    /// RT-3: для разнесённых областей (> 512 px) группирует близкие компоненты маски в кластеры
    /// под родное окно `512×512` (масштаб 1:1 без сжатия), а длинные полосы проходит перекрывающимися
    /// окнами `512×512` с плавным смешиванием на стыках.
    pub fn inpaint_candidate_crop(
        &mut self,
        base: &RgbImage,
        context_rect: [i32; 4],
        mask_g: &[u8],
    ) -> Result<(Vec<u8>, f64, f64), OrtError> {
        let (pw, ph) = base.dimensions();
        let rx0 = context_rect[0].clamp(0, pw as i32);
        let ry0 = context_rect[1].clamp(0, ph as i32);
        let rx1 = context_rect[2].clamp(rx0, pw as i32);
        let ry1 = context_rect[3].clamp(ry0, ph as i32);
        let cw = (rx1 - rx0) as usize;
        let ch = (ry1 - ry0) as usize;
        if cw == 0 || ch == 0 || mask_g.len() < cw * ch {
            return Ok((vec![0u8; cw * ch * 3], 1.0, 1.0));
        }

        let res = inpaint_candidate_with_runner(
            base.as_raw(),
            pw as usize,
            ph as usize,
            [rx0, ry0, rx1, ry1],
            &mask_g[..cw * ch],
            |img_chw, mask_chw| self.run_512(img_chw, mask_chw),
        )?;
        match res {
            CandidateRunOutcome::Native(out) => Ok((out, 1.0, 1.0)),
            CandidateRunOutcome::NeedsScaledFallback(mut out) => {
                self.inpaint_crop_rgb(&mut out, &mask_g[..cw * ch], cw, ch)?;
                let scale_x = (LAMA_SIZE as f64) / (cw as f64);
                let scale_y = (LAMA_SIZE as f64) / (ch as f64);
                Ok((out, scale_x, scale_y))
            }
        }
    }
}

enum CandidateRunOutcome {
    Native(Vec<u8>),
    NeedsScaledFallback(Vec<u8>),
}

#[derive(Debug, Clone)]
struct MaskCluster {
    /// Tight local `[x0, y0, x1, y1]` inside `mask_g` (`cw × ch`).
    bbox: [usize; 4],
    /// Component labels (1-based from `connected_components`) assigned to this cluster.
    labels: Vec<u32>,
    masked_pixels: usize,
}

fn build_lama_clusters(mask_g: &[u8], cw: usize, ch: usize) -> (Vec<u32>, Vec<MaskCluster>) {
    let cc = connected_components(mask_g, cw, ch);
    let n = cc.stats.len();
    if n == 0 {
        return (cc.labels, Vec::new());
    }
    let mut assigned = vec![false; n];
    let mut clusters = Vec::new();

    for i in 0..n {
        if assigned[i] {
            continue;
        }
        assigned[i] = true;
        let s = &cc.stats[i];
        let mut bbox = [s.left, s.top, s.left + s.width, s.top + s.height];
        let mut labels = vec![s.label];
        let mut masked_pixels = s.area;

        loop {
            let mut changed = false;
            for j in 0..n {
                if assigned[j] {
                    continue;
                }
                let t = &cc.stats[j];
                let tb = [t.left, t.top, t.left + t.width, t.top + t.height];
                let near_x = tb[0] <= bbox[2].saturating_add(LAMA_CLUSTER_GAP_PX)
                    && tb[2].saturating_add(LAMA_CLUSTER_GAP_PX) >= bbox[0];
                let near_y = tb[1] <= bbox[3].saturating_add(LAMA_CLUSTER_GAP_PX)
                    && tb[3].saturating_add(LAMA_CLUSTER_GAP_PX) >= bbox[1];
                if !near_x || !near_y {
                    continue;
                }
                let merged = [
                    bbox[0].min(tb[0]),
                    bbox[1].min(tb[1]),
                    bbox[2].max(tb[2]),
                    bbox[3].max(tb[3]),
                ];
                if (merged[2] - merged[0]) <= LAMA_CLUSTER_MAX_SPAN
                    && (merged[3] - merged[1]) <= LAMA_CLUSTER_MAX_SPAN
                {
                    assigned[j] = true;
                    bbox = merged;
                    labels.push(t.label);
                    masked_pixels += t.area;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        clusters.push(MaskCluster {
            bbox,
            labels,
            masked_pixels,
        });
    }
    // Sort deterministically top-to-bottom, left-to-right for strict order independence
    clusters.sort_by_key(|c| (c.bbox[1], c.bbox[0]));
    (cc.labels, clusters)
}

fn cover_axis_intervals(start: usize, end: usize) -> Vec<(usize, usize)> {
    let span = end.saturating_sub(start);
    if span <= LAMA_TILE_INNER {
        return vec![(start, end)];
    }
    let mut intervals = Vec::new();
    let mut cur = start;
    loop {
        let stop = (cur + LAMA_TILE_INNER).min(end);
        let real_start = stop.saturating_sub(LAMA_TILE_INNER).max(start);
        intervals.push((real_start, stop));
        if stop >= end {
            break;
        }
        cur += LAMA_TILE_STEP;
    }
    intervals
}

fn build_512_window_tensors(
    raw_page: &[u8],
    pwi: usize,
    phi: usize,
    rect: [i32; 4],
    mask_g: &[u8],
    wx0: i32,
    wy0: i32,
) -> (Vec<f32>, Vec<f32>) {
    let [rx0, ry0, rx1, ry1] = rect;
    let cw = (rx1 - rx0) as usize;
    let plane = LAMA_SIZE * LAMA_SIZE;
    let mut img_chw = vec![0.0f32; 3 * plane];
    let mut mask_chw = vec![0.0f32; plane];
    for ty in 0..LAMA_SIZE {
        let py_i = wy0 + ty as i32;
        let py_ref = reflect_idx(py_i as isize, phi);
        let in_y = py_i >= ry0 && py_i < ry1;
        for tx in 0..LAMA_SIZE {
            let px_i = wx0 + tx as i32;
            let px_ref = reflect_idx(px_i as isize, pwi);
            let src_idx = (py_ref * pwi + px_ref) * 3;
            let dst_idx = ty * LAMA_SIZE + tx;
            img_chw[dst_idx] = raw_page[src_idx] as f32 / 255.0;
            img_chw[plane + dst_idx] = raw_page[src_idx + 1] as f32 / 255.0;
            img_chw[2 * plane + dst_idx] = raw_page[src_idx + 2] as f32 / 255.0;

            if in_y && px_i >= rx0 && px_i < rx1 {
                let mx = (px_i - rx0) as usize;
                let my = (py_i - ry0) as usize;
                if mask_g[my * cw + mx] > 0 {
                    mask_chw[dst_idx] = 1.0;
                }
            }
        }
    }
    (img_chw, mask_chw)
}

#[allow(clippy::too_many_arguments)]
fn inpaint_candidate_with_runner<F>(
    raw_page: &[u8],
    pwi: usize,
    phi: usize,
    rect: [i32; 4],
    mask_g: &[u8],
    mut runner: F,
) -> Result<CandidateRunOutcome, OrtError>
where
    F: FnMut(Vec<f32>, Vec<f32>) -> Result<Vec<f32>, OrtError>,
{
    let [rx0, ry0, rx1, ry1] = rect;
    let cw = (rx1 - rx0) as usize;
    let ch = (ry1 - ry0) as usize;
    let mut out = vec![0u8; cw * ch * 3];
    for ry in 0..ch {
        let py = (ry0 as usize) + ry;
        let src_off = (py * pwi + (rx0 as usize)) * 3;
        let dst_off = ry * cw * 3;
        out[dst_off..dst_off + cw * 3].copy_from_slice(&raw_page[src_off..src_off + cw * 3]);
    }
    if !mask_g.iter().any(|&v| v > 0) {
        return Ok(CandidateRunOutcome::Native(out));
    }

    let plane = LAMA_SIZE * LAMA_SIZE;
    // Fast path: entire context crop fits inside 512×512 at native 1:1 scale
    if cw <= LAMA_SIZE && ch <= LAMA_SIZE {
        let wx0 = rx0 - ((LAMA_SIZE as i32 - cw as i32) / 2);
        let wy0 = ry0 - ((LAMA_SIZE as i32 - ch as i32) / 2);
        let (img_chw, mask_chw) =
            build_512_window_tensors(raw_page, pwi, phi, rect, mask_g, wx0, wy0);
        let pred = runner(img_chw, mask_chw)?;
        if pred.len() >= 3 * plane {
            for ry in 0..ch {
                let ty = (ry0 + ry as i32 - wy0) as usize;
                for rx in 0..cw {
                    let ci = ry * cw + rx;
                    if mask_g[ci] > 0 {
                        let tx = (rx0 + rx as i32 - wx0) as usize;
                        let si = ty * LAMA_SIZE + tx;
                        let di = ci * 3;
                        out[di] = (pred[si].clamp(0.0, 1.0) * 255.0).round() as u8;
                        out[di + 1] = (pred[plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                        out[di + 2] =
                            (pred[2 * plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
        }
        return Ok(CandidateRunOutcome::Native(out));
    }

    // Large / multi-bar crop (> 512 px): cluster disjoint bars into native 1:1 512×512 windows,
    // and tile long thin bars with smooth overlapping 512×512 windows!
    let (cc_labels, clusters) = build_lama_clusters(mask_g, cw, ch);
    if clusters.is_empty() || clusters.len() > LAMA_MAX_CLUSTERS {
        return Ok(CandidateRunOutcome::NeedsScaledFallback(out));
    }

    // If any single cluster is a massive solid square (>440×440 with >55% fill), interior 512×512
    // tiles would lack surrounding context -> fall back to global scaled pass.
    for c in &clusters {
        let bw = c.bbox[2] - c.bbox[0];
        let bh = c.bbox[3] - c.bbox[1];
        let area = bw.saturating_mul(bh).max(1);
        if bw > 440 && bh > 440 && (c.masked_pixels as f64 / area as f64) > 0.55 {
            return Ok(CandidateRunOutcome::NeedsScaledFallback(out));
        }
    }

    // Build label -> cluster_id lookup for O(1) membership test
    let max_lbl = cc_labels.iter().copied().max().unwrap_or(0) as usize;
    let mut lbl_to_cluster = vec![usize::MAX; max_lbl + 1];
    for (ci, c) in clusters.iter().enumerate() {
        for &l in &c.labels {
            if (l as usize) < lbl_to_cluster.len() {
                lbl_to_cluster[l as usize] = ci;
            }
        }
    }

    for (cl_idx, cl) in clusters.iter().enumerate() {
        let [bx0, by0, bx1, by1] = cl.bbox;
        let x_tiles = cover_axis_intervals(bx0, bx1);
        let y_tiles = cover_axis_intervals(by0, by1);

        if x_tiles.len() == 1 && y_tiles.len() == 1 {
            // Single native 1:1 512×512 window centered directly on this cluster
            let cx_mid = (bx0 + bx1) as i32 / 2;
            let cy_mid = (by0 + by1) as i32 / 2;
            let wx0 = rx0 + cx_mid - (LAMA_SIZE as i32 / 2);
            let wy0 = ry0 + cy_mid - (LAMA_SIZE as i32 / 2);
            let (img_chw, mask_chw) =
                build_512_window_tensors(raw_page, pwi, phi, rect, mask_g, wx0, wy0);
            let pred = runner(img_chw, mask_chw)?;
            if pred.len() >= 3 * plane {
                for ry in by0..by1 {
                    let ty = (ry0 + ry as i32 - wy0) as usize;
                    if ty >= LAMA_SIZE {
                        continue;
                    }
                    for rx in bx0..bx1 {
                        let ci = ry * cw + rx;
                        let lbl = cc_labels[ci] as usize;
                        if lbl == 0 || lbl_to_cluster[lbl] != cl_idx {
                            continue;
                        }
                        let tx = (rx0 + rx as i32 - wx0) as usize;
                        if tx >= LAMA_SIZE {
                            continue;
                        }
                        let si = ty * LAMA_SIZE + tx;
                        let di = ci * 3;
                        out[di] = (pred[si].clamp(0.0, 1.0) * 255.0).round() as u8;
                        out[di + 1] = (pred[plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                        out[di + 2] =
                            (pred[2 * plane + si].clamp(0.0, 1.0) * 255.0).round() as u8;
                    }
                }
            }
            continue;
        }

        // Long cluster (> 384 px along X or Y): overlapping 1:1 512×512 tiles with smooth linear blend
        let bw = bx1 - bx0;
        let bh = by1 - by0;
        let mut acc_rgb = vec![0.0f32; bw * bh * 3];
        let mut acc_w = vec![0.0f32; bw * bh];

        for &(ty0, ty1) in &y_tiles {
            for &(tx0, tx1) in &x_tiles {
                // Check if this tile actually contains pixels of this cluster
                let mut has_any = false;
                'scan: for ry in ty0..ty1 {
                    for rx in tx0..tx1 {
                        let lbl = cc_labels[ry * cw + rx] as usize;
                        if lbl > 0 && lbl_to_cluster[lbl] == cl_idx {
                            has_any = true;
                            break 'scan;
                        }
                    }
                }
                if !has_any {
                    continue;
                }
                let wx0 = rx0 + (tx0 + tx1) as i32 / 2 - (LAMA_SIZE as i32 / 2);
                let wy0 = ry0 + (ty0 + ty1) as i32 / 2 - (LAMA_SIZE as i32 / 2);
                let (img_chw, mask_chw) =
                    build_512_window_tensors(raw_page, pwi, phi, rect, mask_g, wx0, wy0);
                let pred = runner(img_chw, mask_chw)?;
                if pred.len() < 3 * plane {
                    continue;
                }
                let blend_left = tx0 > bx0;
                let blend_right = tx1 < bx1;
                let blend_top = ty0 > by0;
                let blend_bot = ty1 < by1;
                for ry in ty0..ty1 {
                    let wy = (ry0 + ry as i32 - wy0) as usize;
                    if wy >= LAMA_SIZE {
                        continue;
                    }
                    let mut fy = 1.0f32;
                    if blend_top {
                        fy = fy.min(((ry - ty0) as f32 + 1.0) / LAMA_TILE_OVERLAP);
                    }
                    if blend_bot {
                        fy = fy.min(((ty1 - 1 - ry) as f32 + 1.0) / LAMA_TILE_OVERLAP);
                    }
                    let ly = ry - by0;
                    for rx in tx0..tx1 {
                        let ci = ry * cw + rx;
                        let lbl = cc_labels[ci] as usize;
                        if lbl == 0 || lbl_to_cluster[lbl] != cl_idx {
                            continue;
                        }
                        let wx = (rx0 + rx as i32 - wx0) as usize;
                        if wx >= LAMA_SIZE {
                            continue;
                        }
                        let mut fx = 1.0f32;
                        if blend_left {
                            fx = fx.min(((rx - tx0) as f32 + 1.0) / LAMA_TILE_OVERLAP);
                        }
                        if blend_right {
                            fx = fx.min(((tx1 - 1 - rx) as f32 + 1.0) / LAMA_TILE_OVERLAP);
                        }
                        let w = (fx * fy).max(1e-4);
                        let si = wy * LAMA_SIZE + wx;
                        let ai = ly * bw + (rx - bx0);
                        acc_rgb[ai * 3] += pred[si].clamp(0.0, 1.0) * 255.0 * w;
                        acc_rgb[ai * 3 + 1] += pred[plane + si].clamp(0.0, 1.0) * 255.0 * w;
                        acc_rgb[ai * 3 + 2] += pred[2 * plane + si].clamp(0.0, 1.0) * 255.0 * w;
                        acc_w[ai] += w;
                    }
                }
            }
        }

        for ly in 0..bh {
            let ry = by0 + ly;
            for lx in 0..bw {
                let ai = ly * bw + lx;
                if acc_w[ai] > 0.0 {
                    let rx = bx0 + lx;
                    let di = (ry * cw + rx) * 3;
                    out[di] = (acc_rgb[ai * 3] / acc_w[ai]).clamp(0.0, 255.0).round() as u8;
                    out[di + 1] = (acc_rgb[ai * 3 + 1] / acc_w[ai])
                        .clamp(0.0, 255.0)
                        .round() as u8;
                    out[di + 2] = (acc_rgb[ai * 3 + 2] / acc_w[ai])
                        .clamp(0.0, 255.0)
                        .round() as u8;
                }
            }
        }
    }

    Ok(CandidateRunOutcome::Native(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic mock 512×512 LaMa runner: fills masked pixels with the mean color of unmasked
    /// pixels inside the 512×512 window, allowing exact verification of window count, 1:1 scale,
    /// seam continuity, and zero changes outside mask!
    fn mean_unmasked_runner(img_chw: Vec<f32>, mask_chw: Vec<f32>) -> Result<Vec<f32>, OrtError> {
        let plane = LAMA_SIZE * LAMA_SIZE;
        let mut sums = [0.0f64; 3];
        let mut cnt = 0usize;
        for i in 0..plane {
            if mask_chw[i] < 0.5 {
                sums[0] += img_chw[i] as f64;
                sums[1] += img_chw[plane + i] as f64;
                sums[2] += img_chw[2 * plane + i] as f64;
                cnt += 1;
            }
        }
        let means = if cnt > 0 {
            [
                (sums[0] / cnt as f64) as f32,
                (sums[1] / cnt as f64) as f32,
                (sums[2] / cnt as f64) as f32,
            ]
        } else {
            [0.5, 0.5, 0.5]
        };
        let mut out = img_chw;
        for i in 0..plane {
            if mask_chw[i] >= 0.5 {
                out[i] = means[0];
                out[plane + i] = means[1];
                out[2 * plane + i] = means[2];
            }
        }
        Ok(out)
    }

    #[test]
    fn rt3_eight_distant_bars_run_in_eight_native_1_to_1_windows() {
        // Exact 1152×2304 geometry from the 64-bar benchmark: 8 distant bars (4 rows × 2 cols),
        // each on a distinct background luminance so any cross-contamination or scaling shows up!
        let pw = 1152usize;
        let ph = 2304usize;
        let mut page = vec![0u8; pw * ph * 3];
        for row in 0..4 {
            for col in 0..2 {
                let tone = (40 + (row * 2 + col) * 25) as u8;
                for y in (row * 576)..((row + 1) * 576) {
                    for x in (col * 576)..((col + 1) * 576) {
                        let o = (y * pw + x) * 3;
                        page[o] = tone;
                        page[o + 1] = tone;
                        page[o + 2] = tone;
                    }
                }
            }
        }
        let rect = [128i32, 220, 1024, 2088];
        let cw = (rect[2] - rect[0]) as usize;
        let ch = (rect[3] - rect[1]) as usize;
        let mut mask_g = vec![0u8; cw * ch];
        for k in 0..4 {
            for &(bx0, bh) in &[(192usize, 4usize), (768usize, 12usize)] {
                let by0 = 288 + 576 * k - bh / 2;
                for y in by0..(by0 + bh) {
                    for x in bx0..(bx0 + 192) {
                        // Paint black bar on page AND mark mask_g
                        let po = (y * pw + x) * 3;
                        page[po] = 0;
                        page[po + 1] = 0;
                        page[po + 2] = 0;
                        mask_g[(y - rect[1] as usize) * cw + (x - rect[0] as usize)] = 255;
                    }
                }
            }
        }

        let mut calls = 0usize;
        let res = inpaint_candidate_with_runner(&page, pw, ph, rect, &mask_g, |img, m| {
            calls += 1;
            mean_unmasked_runner(img, m)
        })
        .unwrap();

        assert_eq!(calls, 8, "8 distant bars must run in 8 separate 1:1 windows (no 6-group cap!)");
        let CandidateRunOutcome::Native(out) = res else {
            panic!("expected native 1:1 outcome for 8 distant bars");
        };
        // Every bar recovers its own tile's exact background tone, and unmasked pixels are byte-identical!
        for k in 0..4 {
            for (col, &(bx0, bh)) in [(192usize, 4usize), (768usize, 12usize)].iter().enumerate() {
                let expected = (40 + (k * 2 + col) * 25) as u8;
                let cy = 288 + 576 * k - rect[1] as usize;
                let cx = bx0 + 96 - rect[0] as usize;
                let got = out[(cy * cw + cx) * 3];
                assert!(
                    got.abs_diff(expected) <= 1,
                    "bar ({k},{col}): expected tone {expected}, got {got}"
                );
                // Pixel just outside mask remains untouched
                let out_y = 288 + 576 * k - bh / 2 - 2 - rect[1] as usize;
                assert_eq!(out[(out_y * cw + cx) * 3], expected);
            }
        }
    }

    #[test]
    fn rt3_long_single_bar_uses_overlapping_1_to_1_tiles_with_smooth_seam() {
        let pw = 1000usize;
        let ph = 400usize;
        let mut page = vec![0u8; pw * ph * 3];
        // Smooth horizontal gradient across the entire page
        for y in 0..ph {
            for x in 0..pw {
                let g = (40 + (x * 180) / pw) as u8;
                let o = (y * pw + x) * 3;
                page[o] = g;
                page[o + 1] = g;
                page[o + 2] = g;
            }
        }
        let rect = [40i32, 120, 960, 280];
        let cw = (rect[2] - rect[0]) as usize;
        let ch = (rect[3] - rect[1]) as usize;
        let mut mask_g = vec![0u8; cw * ch];
        // Single 760×10 horizontal bar (> 512 px!)
        for y in 195..205 {
            for x in 120..880 {
                let po = (y * pw + x) * 3;
                page[po] = 0;
                page[po + 1] = 0;
                page[po + 2] = 0;
                mask_g[(y - rect[1] as usize) * cw + (x - rect[0] as usize)] = 255;
            }
        }

        let mut calls = 0usize;
        let res = inpaint_candidate_with_runner(&page, pw, ph, rect, &mask_g, |img, m| {
            calls += 1;
            mean_unmasked_runner(img, m)
        })
        .unwrap();

        assert_eq!(calls, 3, "760px bar should split into 3 overlapping 1:1 tiles");
        let CandidateRunOutcome::Native(out) = res else {
            panic!("expected native tiled 1:1 outcome for long bar");
        };
        // Check monotonicity & smooth seam (max 1-pixel step <= 3 levels across entire 760px bar!)
        let row_y = 200 - rect[1] as usize;
        let mut max_step = 0u8;
        for lx in (121 - rect[0] as usize)..(880 - rect[0] as usize) {
            let prev = out[(row_y * cw + lx - 1) * 3];
            let cur = out[(row_y * cw + lx) * 3];
            max_step = max_step.max(cur.abs_diff(prev));
        }
        assert!(max_step <= 3, "tile seam jump too sharp: max_step={max_step}");
    }

    #[test]
    fn rt3_massive_solid_square_falls_back_to_scaled_pass() {
        let pw = 800usize;
        let ph = 800usize;
        let page = vec![180u8; pw * ph * 3];
        let rect = [40i32, 40, 760, 760];
        let cw = (rect[2] - rect[0]) as usize;
        let ch = (rect[3] - rect[1]) as usize;
        let mut mask_g = vec![0u8; cw * ch];
        // Solid 560×560 masked square (>440×440 with 100% fill)
        for y in 80..640 {
            for x in 80..640 {
                mask_g[y * cw + x] = 255;
            }
        }
        let mut calls = 0usize;
        let res = inpaint_candidate_with_runner(&page, pw, ph, rect, &mask_g, |img, m| {
            calls += 1;
            mean_unmasked_runner(img, m)
        })
        .unwrap();
        assert_eq!(calls, 0, "solid massive square should delegate to scaled fallback");
        assert!(matches!(res, CandidateRunOutcome::NeedsScaledFallback(_)));
    }
}
