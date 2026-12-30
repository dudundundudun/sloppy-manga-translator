//! Optional neural 2D manga/anime censorship segmentation detector (`censor_seg_yolo11m.onnx`).
//!
//! Runs Ultralytics YOLOv11m-seg (`kitsumed/yolov11m_seg-2d-censorship-detection`):
//! - Input `"images"`: `[1, 3, 640, 640]` f32 RGB in `[0, 1]` with (114, 114, 114) letterbox.
//! - Output `"output0"`: `[1, 38, anchors]` (4 box + 2 classes + 32 mask coeffs).
//!   Class `0` = `Censor Bar`, Class `1` = `Pixelation` (mosaic).
//! - Output `"output1"`: `[1, 32, 160, 160]` prototype masks.
//!
//! Nearby same-class censor bars (gap <= 40 px) are grouped into one region whose binary
//! `mask_a` is the exact pixel union of the individual bars, keeping all real artwork
//! between bars untouched (`0`).

use crate::cv::{connected_components, dilate_ellipse};
use image::{
    imageops::{crop_imm, resize, FilterType},
    RgbImage,
};
use miko_core::RedrawCandidateKind;
use miko_ort::{
    create_session,
    ort::{session::Session, value::Tensor},
    ExecutionProviderKind, OrtError,
};
use std::path::Path;

const YOLO_SIZE: u32 = 640;
const BAR_CONF_THRESH: f32 = 0.28;
const MOSAIC_CONF_THRESH: f32 = 0.34;
const NMS_IOU_THRESH: f32 = 0.45;
const CLUSTER_GAP_PX: u32 = 40;
const MAX_CLUSTER_DIM: u32 = 768;

#[derive(Debug, Clone)]
pub struct CensorSegRegion {
    pub kind: RedrawCandidateKind,
    /// Half-open `[x0, y0, x1, y1]` in original page pixel coordinates.
    pub rect: [u32; 4],
    pub confidence: f32,
    /// Tight row-major binary mask (`0` or `255`) of dimensions `(x1 - x0) * (y1 - y0)`.
    pub mask_a: Vec<u8>,
    pub bar_count: usize,
}

struct LetterboxMeta {
    scale: f32,
    pad_x: f32,
    pad_y: f32,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn letterbox_rgb_chw(img: &RgbImage, target: u32) -> (Vec<f32>, LetterboxMeta) {
    let (w, h) = img.dimensions();
    let scale = (target as f32 / w.max(1) as f32).min(target as f32 / h.max(1) as f32);
    let nw = ((w as f32 * scale).round() as u32).clamp(1, target);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, target);
    let pad_x = ((target - nw) / 2) as f32;
    let pad_y = ((target - nh) / 2) as f32;
    let px0 = pad_x as usize;
    let py0 = pad_y as usize;

    let resized = resize(img, nw, nh, FilterType::Triangle);
    let ts = target as usize;
    let plane = ts * ts;
    let mut chw = vec![114.0f32 / 255.0; 3 * plane];
    for y in 0..(nh as usize) {
        let dy = py0 + y;
        for x in 0..(nw as usize) {
            let dx = px0 + x;
            let p = resized.get_pixel(x as u32, y as u32);
            let off = dy * ts + dx;
            chw[off] = p[0] as f32 / 255.0;
            chw[plane + off] = p[1] as f32 / 255.0;
            chw[2 * plane + off] = p[2] as f32 / 255.0;
        }
    }
    (chw, LetterboxMeta { scale, pad_x, pad_y })
}

fn rect_iou(a: [u32; 4], b: [u32; 4]) -> f32 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = (ix1 - ix0) as f64 * (iy1 - iy0) as f64;
    let aa = (a[2] - a[0]) as f64 * (a[3] - a[1]) as f64;
    let ab = (b[2] - b[0]) as f64 * (b[3] - b[1]) as f64;
    (inter / (aa + ab - inter).max(1.0)) as f32
}

pub struct CensorSegDetector {
    session: Session,
    pub ep: ExecutionProviderKind,
}

impl CensorSegDetector {
    pub fn load(onnx_path: &Path, prefer_gpu: bool) -> Result<Self, OrtError> {
        let (session, ep) = create_session(onnx_path, prefer_gpu)?;
        Ok(Self { session, ep })
    }

    fn run_slice(
        &mut self,
        slice_rgb: &RgbImage,
        x_offset: u32,
        y_offset: u32,
        full_w: u32,
        full_h: u32,
    ) -> Result<Vec<CensorSegRegion>, OrtError> {
        let (sw, sh) = slice_rgb.dimensions();
        let (chw, meta) = letterbox_rgb_chw(slice_rgb, YOLO_SIZE);
        let in_tensor = Tensor::from_array(([1usize, 3, YOLO_SIZE as usize, YOLO_SIZE as usize], chw))?;
        let in_name = self
            .session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "images".to_string());
        let outputs = self
            .session
            .run(miko_ort::ort::inputs![in_name => in_tensor])?;

        let (s0, d0) = outputs[0].try_extract_tensor::<f32>()?;
        let (s1, d1) = outputs[1].try_extract_tensor::<f32>()?;
        let ch0 = s0.get(1).copied().unwrap_or(38) as usize;
        let anchors = s0.get(2).copied().unwrap_or(8400) as usize;
        let nm = s1.get(1).copied().unwrap_or(32) as usize;
        let mh = s1.get(2).copied().unwrap_or(160) as usize;
        let mw = s1.get(3).copied().unwrap_or(160) as usize;
        let nc = ch0.saturating_sub(4 + nm);
        if nc == 0 || nm == 0 || mh == 0 || mw == 0 {
            return Ok(Vec::new());
        }

        struct RawDet {
            cls: usize,
            conf: f32,
            rect: [u32; 4],
            coeff: Vec<f32>,
        }
        let mut raw = Vec::new();
        for i in 0..anchors {
            let mut best_cls = 0usize;
            let mut best_score = 0.0f32;
            for c in 0..nc.min(2) {
                let s = d0[(4 + c) * anchors + i];
                if s > best_score {
                    best_score = s;
                    best_cls = c;
                }
            }
            let thresh = if best_cls == 0 {
                BAR_CONF_THRESH
            } else {
                MOSAIC_CONF_THRESH
            };
            if best_score < thresh {
                continue;
            }
            let lcx = d0[i];
            let lcy = d0[anchors + i];
            let lbw = d0[2 * anchors + i];
            let lbh = d0[3 * anchors + i];

            let x0 = ((((lcx - lbw * 0.5) - meta.pad_x) / meta.scale)
                .floor()
                .clamp(0.0, sw.saturating_sub(1) as f32) as u32)
                .saturating_add(x_offset)
                .min(full_w.saturating_sub(1));
            let y0 = ((((lcy - lbh * 0.5) - meta.pad_y) / meta.scale)
                .floor()
                .clamp(0.0, sh.saturating_sub(1) as f32) as u32)
                .saturating_add(y_offset)
                .min(full_h.saturating_sub(1));
            let x1 = ((((lcx + lbw * 0.5) - meta.pad_x) / meta.scale)
                .ceil()
                .clamp(1.0, sw as f32) as u32)
                .saturating_add(x_offset)
                .clamp(x0 + 1, full_w);
            let y1 = ((((lcy + lbh * 0.5) - meta.pad_y) / meta.scale)
                .ceil()
                .clamp(1.0, sh as f32) as u32)
                .saturating_add(y_offset)
                .clamp(y0 + 1, full_h);

            if x1 - x0 < 6 || y1 - y0 < 6 {
                continue;
            }
            let mut coeff = Vec::with_capacity(nm);
            for k in 0..nm {
                coeff.push(d0[(4 + nc + k) * anchors + i]);
            }
            raw.push(RawDet {
                cls: best_cls,
                conf: best_score,
                rect: [x0, y0, x1, y1],
                coeff,
            });
        }

        raw.sort_by(|a, b| b.conf.total_cmp(&a.conf));
        let mut kept: Vec<RawDet> = Vec::new();
        for cand in raw {
            if kept
                .iter()
                .any(|k| k.cls == cand.cls && rect_iou(k.rect, cand.rect) >= NMS_IOU_THRESH)
            {
                continue;
            }
            kept.push(cand);
        }

        let stride = mh * mw;
        let proto_scale_x = (mw as f32) / (YOLO_SIZE as f32);
        let proto_scale_y = (mh as f32) / (YOLO_SIZE as f32);
        let mut regions = Vec::with_capacity(kept.len());

        for det in kept {
            // Expand box by 2 px for edge halo so dilated mask isn't clipped at bbox boundary
            let rx0 = det.rect[0].saturating_sub(2);
            let ry0 = det.rect[1].saturating_sub(2);
            let rx1 = (det.rect[2] + 2).min(full_w);
            let ry1 = (det.rect[3] + 2).min(full_h);
            let rw = (rx1 - rx0) as usize;
            let rh = (ry1 - ry0) as usize;
            if rw == 0 || rh == 0 || rw.saturating_mul(rh) > 2_000_000 {
                continue;
            }
            let mut raw_mask = vec![0u8; rw * rh];
            let mut nonzero = 0usize;
            for ly in 0..rh {
                let gy = ry0 + ly as u32;
                let sy = gy.saturating_sub(y_offset) as f32;
                let py = ((sy * meta.scale + meta.pad_y) * proto_scale_y)
                    .clamp(0.0, (mh - 1) as f32);
                let py0 = py.floor() as usize;
                let py1 = (py0 + 1).min(mh - 1);
                let fy = py - py0 as f32;
                for lx in 0..rw {
                    let gx = rx0 + lx as u32;
                    let sx = gx.saturating_sub(x_offset) as f32;
                    let px = ((sx * meta.scale + meta.pad_x) * proto_scale_x)
                        .clamp(0.0, (mw - 1) as f32);
                    let px0 = px.floor() as usize;
                    let px1 = (px0 + 1).min(mw - 1);
                    let fx = px - px0 as f32;

                    let o00 = py0 * mw + px0;
                    let o01 = py0 * mw + px1;
                    let o10 = py1 * mw + px0;
                    let o11 = py1 * mw + px1;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w01 = fx * (1.0 - fy);
                    let w10 = (1.0 - fx) * fy;
                    let w11 = fx * fy;

                    let mut acc = 0.0f32;
                    for (k, &ck) in det.coeff.iter().enumerate().take(nm) {
                        let base = k * stride;
                        let pv = d1[base + o00] * w00
                            + d1[base + o01] * w01
                            + d1[base + o10] * w10
                            + d1[base + o11] * w11;
                        acc += ck * pv;
                    }
                    if sigmoid(acc) >= 0.45 {
                        raw_mask[ly * rw + lx] = 255;
                        nonzero += 1;
                    }
                }
            }
            if nonzero < 16 {
                continue;
            }
            // Light 2px dilation gives YOLO's coarse 160x160 prototype enough envelope to cover
            // true bar edges, then Pixel Snap trims CensorBar masks tightly to real bar pixels
            // (preserving thin artwork gaps between parallel bars!).
            let dilated = dilate_ellipse(&raw_mask, rw, rh, 2);
            let (kind, mask_a) = if det.cls == 0 {
                let snapped = refine_censor_bar_mask_pixels(
                    slice_rgb,
                    x_offset,
                    y_offset,
                    [rx0, ry0, rx1, ry1],
                    &dilated,
                );
                (RedrawCandidateKind::CensorBar, snapped)
            } else {
                (RedrawCandidateKind::Mosaic, dilated)
            };
            regions.push(CensorSegRegion {
                kind,
                rect: [rx0, ry0, rx1, ry1],
                confidence: det.conf,
                mask_a,
                bar_count: 1,
            });
        }
        Ok(regions)
    }

    pub fn detect(&mut self, img: &RgbImage) -> Result<Vec<CensorSegRegion>, OrtError> {
        let (w, h) = img.dimensions();
        if w < 32 || h < 32 {
            return Ok(Vec::new());
        }
        let mut all = self.run_slice(img, 0, 0, w, h)?;
        if (h as f32) > (w as f32) * 1.65 {
            // Long webtoon strip: overlapping vertical slices
            let slice_h = ((w as f32 * 1.25).round() as u32).max(640).min(h);
            let step = (slice_h * 3 / 5).max(200);
            let mut y = 0u32;
            while y < h {
                let end_y = (y + slice_h).min(h);
                let real_y = end_y.saturating_sub(slice_h);
                let sub = crop_imm(img, 0, real_y, w, end_y - real_y).to_image();
                all.extend(self.run_slice(&sub, 0, real_y, w, h)?);
                if end_y >= h {
                    break;
                }
                y += step;
            }
        } else if w >= 900 || h >= 1100 {
            // Standard high-res manga page (e.g. 1280x1807): 2x3 overlapping tiles keep thin
            // 10-15px censor bars sharp at 640px scale instead of shrinking them down to 4px!
            let tw = ((w as f32 * 0.58).round() as u32).clamp(640.min(w), w);
            let th = ((h as f32 * 0.48).round() as u32).clamp(640.min(h), h);
            let xs = if tw < w { vec![0, w - tw] } else { vec![0] };
            let ys = if th < h {
                let mid = (h - th) / 2;
                let mut v = vec![0, mid, h - th];
                v.dedup();
                v
            } else {
                vec![0]
            };
            for &ty in &ys {
                for &tx in &xs {
                    let sub = crop_imm(img, tx, ty, tw, th).to_image();
                    all.extend(self.run_slice(&sub, tx, ty, w, h)?);
                }
            }
        }
        Ok(cluster_nearby_censor_regions(all, w, h))
    }
}

/// Groups nearby same-class censor detections (gap <= 40 px, combined size <= 768×768) into one
/// candidate whose pixel mask is the exact union of the individual bar/mosaic masks, preserving
/// all real manga artwork between bars untouched (`0`).
pub fn cluster_nearby_censor_regions(
    mut regions: Vec<CensorSegRegion>,
    img_w: u32,
    img_h: u32,
) -> Vec<CensorSegRegion> {
    if regions.len() <= 1 {
        return regions;
    }
    // Sort by confidence descending and deduplicate heavy overlaps first
    regions.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
    let mut deduped: Vec<CensorSegRegion> = Vec::with_capacity(regions.len());
    for r in regions {
        if deduped
            .iter()
            .any(|k| k.kind == r.kind && rect_iou(k.rect, r.rect) >= 0.65)
        {
            continue;
        }
        deduped.push(r);
    }

    let n = deduped.len();
    let mut used = vec![false; n];
    let mut out = Vec::new();

    for i in 0..n {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut group = vec![i];
        let mut union_rect = deduped[i].rect;

        loop {
            let mut added = false;
            for j in 0..n {
                if used[j] || deduped[j].kind != deduped[i].kind {
                    continue;
                }
                let r = deduped[j].rect;
                let near_x = r[0] <= union_rect[2].saturating_add(CLUSTER_GAP_PX)
                    && r[2].saturating_add(CLUSTER_GAP_PX) >= union_rect[0];
                let near_y = r[1] <= union_rect[3].saturating_add(CLUSTER_GAP_PX)
                    && r[3].saturating_add(CLUSTER_GAP_PX) >= union_rect[1];
                if !near_x || !near_y {
                    continue;
                }
                let cand_rect = [
                    union_rect[0].min(r[0]),
                    union_rect[1].min(r[1]),
                    union_rect[2].max(r[2]).min(img_w),
                    union_rect[3].max(r[3]).min(img_h),
                ];
                if (cand_rect[2] - cand_rect[0]) <= MAX_CLUSTER_DIM
                    && (cand_rect[3] - cand_rect[1]) <= MAX_CLUSTER_DIM
                {
                    used[j] = true;
                    union_rect = cand_rect;
                    group.push(j);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        if group.len() == 1 {
            out.push(deduped[group[0]].clone());
            continue;
        }

        let uw = (union_rect[2] - union_rect[0]) as usize;
        let uh = (union_rect[3] - union_rect[1]) as usize;
        let mut merged_mask = vec![0u8; uw * uh];
        let mut max_conf = 0.0f32;
        let mut total_bars = 0usize;
        for &idx in &group {
            let item = &deduped[idx];
            max_conf = max_conf.max(item.confidence);
            total_bars += item.bar_count;
            let iw = (item.rect[2] - item.rect[0]) as usize;
            let ih = (item.rect[3] - item.rect[1]) as usize;
            let ox = (item.rect[0] - union_rect[0]) as usize;
            let oy = (item.rect[1] - union_rect[1]) as usize;
            for ly in 0..ih {
                for lx in 0..iw {
                    if item.mask_a[ly * iw + lx] > 0 {
                        merged_mask[(oy + ly) * uw + (ox + lx)] = 255;
                    }
                }
            }
        }
        out.push(CensorSegRegion {
            kind: deduped[i].kind,
            rect: union_rect,
            confidence: max_conf,
            mask_a: merged_mask,
            bar_count: total_bars,
        });
    }

    out.sort_by(|a, b| a.rect[1].cmp(&b.rect[1]).then(a.rect[0].cmp(&b.rect[0])));
    out
}

/// RT-2.3 (YOLO → Pixel Snap): refines a coarse 160×160 `YOLOv11m-seg` `CensorBar` mask against
/// actual dark/white bar pixels inside `rect`, keeping 1 px anti-aliased JPEG edge fringes while
/// preserving thin artwork gaps between parallel bars. Falls back to `yolo_mask` untouched for
/// non-monochrome / heavily translucent / colored censor bars.
pub fn refine_censor_bar_mask_pixels(
    slice_rgb: &RgbImage,
    x_offset: u32,
    y_offset: u32,
    rect: [u32; 4],
    yolo_mask: &[u8],
) -> Vec<u8> {
    let [rx0, ry0, rx1, ry1] = rect;
    let rw = rx1.saturating_sub(rx0) as usize;
    let rh = ry1.saturating_sub(ry0) as usize;
    if rw == 0 || rh == 0 || yolo_mask.len() != rw * rh {
        return yolo_mask.to_vec();
    }
    let (sw, sh) = slice_rgb.dimensions();
    let sample = |lx: usize, ly: usize| -> Option<(u8, u8)> {
        let gx = rx0 + lx as u32;
        let gy = ry0 + ly as u32;
        if gx < x_offset || gy < y_offset {
            return None;
        }
        let sx = gx - x_offset;
        let sy = gy - y_offset;
        if sx >= sw || sy >= sh {
            return None;
        }
        let p = slice_rgb.get_pixel(sx, sy);
        let r = p[0];
        let g = p[1];
        let b = p[2];
        let lum = ((77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32) >> 8) as u8;
        let sat = r.max(g).max(b) - r.min(g).min(b);
        Some((lum, sat))
    };

    let mut yolo_nz = 0usize;
    let mut dark_cnt = 0usize;
    let mut white_cnt = 0usize;
    for ly in 0..rh {
        let row = ly * rw;
        for lx in 0..rw {
            if yolo_mask[row + lx] == 0 {
                continue;
            }
            yolo_nz += 1;
            if let Some((lum, sat)) = sample(lx, ly) {
                if lum <= 56 && sat <= 42 {
                    dark_cnt += 1;
                } else if lum >= 235 && sat <= 24 {
                    white_cnt += 1;
                }
            }
        }
    }
    let is_white = white_cnt > dark_cnt;
    let dom_cnt = dark_cnt.max(white_cnt);
    // Safe fallback for colored / translucent bars where monochrome bar pixels aren't dominant
    if yolo_nz < 16 || dom_cnt < 16 || (dom_cnt as f32) < (yolo_nz as f32) * 0.12 {
        return yolo_mask.to_vec();
    }

    let mut core = vec![0u8; rw * rh];
    for ly in 0..rh {
        let row = ly * rw;
        for lx in 0..rw {
            if yolo_mask[row + lx] == 0 {
                continue;
            }
            if let Some((lum, sat)) = sample(lx, ly) {
                let hit = if is_white {
                    lum >= 235 && sat <= 24
                } else {
                    lum <= 56 && sat <= 42
                };
                if hit {
                    core[row + lx] = 255;
                }
            }
        }
    }

    // Drop tiny isolated specks/screentone dots inside YOLO's padded halo (area < 12)
    let cc = connected_components(&core, rw, rh);
    let mut cleaned = vec![0u8; rw * rh];
    let mut cleaned_nz = 0usize;
    for (idx, &lbl) in cc.labels.iter().enumerate() {
        if lbl > 0 && cc.stats[(lbl - 1) as usize].area >= 12 {
            cleaned[idx] = 255;
            cleaned_nz += 1;
        }
    }
    if cleaned_nz < 16 {
        return yolo_mask.to_vec();
    }

    // Add 1px monotonic anti-alias fringe strictly inside yolo_mask without bridging artwork gaps
    let mut out = cleaned.clone();
    let dirs: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
    for ly in 0..rh {
        let row = ly * rw;
        for lx in 0..rw {
            let idx = row + lx;
            if cleaned[idx] != 0 || yolo_mask[idx] == 0 {
                continue;
            }
            let Some((lum, sat)) = sample(lx, ly) else {
                continue;
            };
            let candidate_fringe = if is_white {
                sat <= 24 && (195..235).contains(&lum)
            } else {
                sat <= 36 && (61..=145).contains(&lum)
            };
            if !candidate_fringe {
                continue;
            }
            for &(dx, dy) in &dirs {
                let nx = lx as isize + dx;
                let ny = ly as isize + dy;
                let ox = lx as isize - dx;
                let oy = ly as isize - dy;
                if nx < 0 || ny < 0 || nx >= rw as isize || ny >= rh as isize {
                    continue;
                }
                if cleaned[ny as usize * rw + nx as usize] == 0 {
                    continue;
                }
                if ox < 0 || oy < 0 || ox >= rw as isize || oy >= rh as isize {
                    continue;
                }
                if let Some((out_lum, _)) = sample(ox as usize, oy as usize) {
                    let fades = if is_white {
                        out_lum.saturating_add(20) <= lum
                    } else {
                        lum.saturating_add(20) <= out_lum
                    };
                    if fades {
                        out[idx] = 255;
                        break;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn clusters_nearby_bars_while_protecting_artwork_between_them() {
        let bar1 = CensorSegRegion {
            kind: RedrawCandidateKind::CensorBar,
            rect: [100, 100, 140, 112],
            confidence: 0.91,
            mask_a: vec![255u8; 40 * 12],
            bar_count: 1,
        };
        let bar2 = CensorSegRegion {
            kind: RedrawCandidateKind::CensorBar,
            rect: [105, 130, 145, 142],
            confidence: 0.87,
            mask_a: vec![255u8; 40 * 12],
            bar_count: 1,
        };
        let clustered = cluster_nearby_censor_regions(vec![bar1, bar2], 500, 500);
        assert_eq!(clustered.len(), 1);
        let c = &clustered[0];
        assert_eq!(c.rect, [100, 100, 145, 142]);
        assert_eq!(c.bar_count, 2);
        let cw = (c.rect[2] - c.rect[0]) as usize;
        // Inside bar 1 -> 255
        assert_eq!(c.mask_a[5 * cw + 10], 255);
        // Artwork gap between y=112 and y=130 -> 0 (100% protected!)
        assert_eq!(c.mask_a[20 * cw + 20], 0);
        // Inside bar 2 -> 255
        assert_eq!(c.mask_a[35 * cw + 20], 255);
    }

    #[test]
    fn pixel_snap_splits_coarse_yolo_blob_and_preserves_gap_between_bars() {
        // Two parallel 4px black bars separated by a 3px bright artwork gap (y=24..26),
        // with 1px JPEG dark-gray halo on outer edges, all inside one coarse solid YOLO blob!
        let mut img = RgbImage::from_pixel(120, 60, Rgb([210, 210, 210]));
        for x in 20..100 {
            for y in 20..24 {
                img.put_pixel(x, y, Rgb([8, 8, 8]));
            }
            img.put_pixel(x, 19, Rgb([105, 105, 105])); // top 1px JPEG halo
            for y in 27..31 {
                img.put_pixel(x, y, Rgb([10, 10, 10]));
            }
            img.put_pixel(x, 31, Rgb([110, 110, 110])); // bottom 1px JPEG halo
        }
        let rect = [16, 16, 104, 36];
        let rw = (rect[2] - rect[0]) as usize;
        let rh = (rect[3] - rect[1]) as usize;
        let coarse_yolo = vec![255u8; rw * rh];
        let snapped = refine_censor_bar_mask_pixels(&img, 0, 0, rect, &coarse_yolo);

        let at = |gx: u32, gy: u32| snapped[(gy - rect[1]) as usize * rw + (gx - rect[0]) as usize];
        assert_eq!(at(50, 21), 255, "top bar core");
        assert_eq!(at(50, 19), 255, "top 1px JPEG halo captured");
        assert_eq!(at(50, 18), 0, "clean background above top bar protected");
        assert_eq!(at(50, 24), 0, "artwork gap row 24 strictly protected");
        assert_eq!(at(50, 25), 0, "artwork gap row 25 strictly protected");
        assert_eq!(at(50, 26), 0, "artwork gap row 26 strictly protected");
        assert_eq!(at(50, 28), 255, "bottom bar core");
        assert_eq!(at(50, 31), 255, "bottom 1px JPEG halo captured");
        assert_eq!(at(50, 32), 0, "clean background below bottom bar protected");
    }

    #[test]
    fn pixel_snap_handles_white_bar_and_drops_isolated_specks() {
        let mut img = RgbImage::from_pixel(100, 60, Rgb([140, 130, 125]));
        for x in 15..85 {
            for y in 24..30 {
                img.put_pixel(x, y, Rgb([252, 252, 252]));
            }
        }
        // Small 2x2 white noise speck outside bar inside coarse YOLO box
        for x in 20..22 {
            for y in 18..20 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let rect = [10, 15, 90, 36];
        let rw = (rect[2] - rect[0]) as usize;
        let rh = (rect[3] - rect[1]) as usize;
        let coarse_yolo = vec![255u8; rw * rh];
        let snapped = refine_censor_bar_mask_pixels(&img, 0, 0, rect, &coarse_yolo);
        let at = |gx: u32, gy: u32| snapped[(gy - rect[1]) as usize * rw + (gx - rect[0]) as usize];
        assert_eq!(at(50, 26), 255, "white bar core masked");
        assert_eq!(at(20, 18), 0, "tiny 2x2 white speck dropped");
        assert_eq!(at(50, 22), 0, "skin above white bar protected");
    }

    #[test]
    fn pixel_snap_falls_back_to_yolo_mask_for_colored_bar() {
        let mut img = RgbImage::from_pixel(80, 40, Rgb([210, 180, 170]));
        for x in 15..65 {
            for y in 16..24 {
                img.put_pixel(x, y, Rgb([230, 80, 160])); // saturated pink censor bar
            }
        }
        let rect = [10, 12, 70, 28];
        let rw = (rect[2] - rect[0]) as usize;
        let rh = (rect[3] - rect[1]) as usize;
        let coarse_yolo = vec![255u8; rw * rh];
        let snapped = refine_censor_bar_mask_pixels(&img, 0, 0, rect, &coarse_yolo);
        assert_eq!(snapped, coarse_yolo, "colored bar must keep YOLO mask intact");
    }
}
