use crate::preprocess::crop_with_padding;
use image::{Rgb, RgbImage};
use miko_cleaner::{connected_components, fill_polygon};
use miko_core::clip_polygon_to_rect;

fn luma_u8(r: u8, g: u8, b: u8) -> u8 {
    ((0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32).round() as i32).clamp(0, 255) as u8
}

fn percentile_u8(sorted_or_raw: &[u8], pct: f32) -> f32 {
    if sorted_or_raw.is_empty() {
        return 255.0;
    }
    let mut buf = sorted_or_raw.to_vec();
    let max_idx = buf.len() - 1;
    let idx = (((max_idx) as f32) * (pct / 100.0)).round() as usize;
    let (_, val, _) = buf.select_nth_unstable(idx.min(max_idx));
    *val as f32
}

/// Быстрая проверка наличия реальных текстовых чернил (яркость + цветовая насыщенность для вебтунов).
pub fn has_meaningful_ink(crop: &RgbImage, is_free_text: bool) -> (bool, usize) {
    let raw = crop.as_raw();
    let n = (crop.width() * crop.height()) as usize;
    if n < 36 {
        return (false, 0);
    }
    let mut lumas = Vec::with_capacity(n);
    let mut chromas = Vec::with_capacity(n);
    for px in raw.as_chunks::<3>().0 {
        lumas.push(luma_u8(px[0], px[1], px[2]));
        let max_c = px[0].max(px[1]).max(px[2]);
        let min_c = px[0].min(px[1]).min(px[2]);
        chromas.push(max_c - min_c);
    }

    let p50 = percentile_u8(&lumas, 50.0);
    let p75 = percentile_u8(&lumas, 75.0);
    let p90 = percentile_u8(&lumas, 90.0);
    let p10 = percentile_u8(&lumas, 10.0);
    let chroma_med = percentile_u8(&chromas, 50.0);

    let dark_cnt = if p75 >= 200.0 {
        let thr = (p75 - 24.0).max(145.0) as u8;
        lumas
            .iter()
            .zip(chromas.iter())
            .filter(|(&y, &c)| y < thr || (chroma_med <= 14.0 && c >= 42))
            .count()
    } else if p50 < 110.0 && p90 >= 170.0 {
        let thr = (p50 + 42.0).max(165.0) as u8;
        lumas.iter().filter(|&&y| y > thr).count()
    } else {
        if (p90 - p10) < if is_free_text { 32.0 } else { 22.0 } {
            return (false, 0);
        }
        let thr = (p50 - 30.0).max(95.0) as u8;
        lumas
            .iter()
            .zip(chromas.iter())
            .filter(|(&y, &c)| y < thr || c >= 48)
            .count()
    };

    let min_ink = if is_free_text { 20 } else { 12 };
    (dark_cnt >= min_ink, dark_cnt)
}

/// Вычисляет плотный `text_bbox` внутри баббла (включая цветные буквы вебтунов и небольшой выступ за рамку <= 14 px).
pub fn compute_tight_ink_bbox(
    img: &RgbImage,
    bubble_bbox: [i32; 4],
    hint_text_bbox: Option<[i32; 4]>,
    is_free_text: bool,
) -> [i32; 4] {
    let img_w = img.width() as i32;
    let img_h = img.height() as i32;
    let bx1 = bubble_bbox[0].clamp(0, img_w - 2);
    let by1 = bubble_bbox[1].clamp(0, img_h - 2);
    let bx2 = bubble_bbox[2].clamp(bx1 + 2, img_w);
    let by2 = bubble_bbox[3].clamp(by1 + 2, img_h);
    let bw = bx2 - bx1;
    let bh = by2 - by1;
    let max_overhang = 24i32.min(((bw.min(bh) as f32) * 0.25) as i32).max(4);

    let valid_hint = hint_text_bbox.and_then(|h| {
        let hx1 = h[0].clamp((bx1 - max_overhang).max(0), img_w - 2);
        let hy1 = h[1].clamp((by1 - max_overhang).max(0), img_h - 2);
        let hx2 = h[2].clamp(hx1 + 2, (bx2 + max_overhang).min(img_w));
        let hy2 = h[3].clamp(hy1 + 2, (by2 + max_overhang).min(img_h));
        if (hx2 - hx1) >= 10 && (hy2 - hy1) >= 10 {
            Some([hx1, hy1, hx2, hy2])
        } else {
            None
        }
    });

    if bw < 22 || bh < 22 || is_free_text {
        return valid_hint.unwrap_or([bx1, by1, bx2, by2]);
    }

    let pad_in_x = ((bw as f32) * 0.02).round().max(1.0) as i32;
    let pad_in_y = ((bh as f32) * 0.02).round().max(1.0) as i32;
    let ix1 = (bx1 + pad_in_x).min(bx2 - 2);
    let iy1 = (by1 + pad_in_y).min(by2 - 2);
    let ix2 = (bx2 - pad_in_x).max(ix1 + 2);
    let iy2 = (by2 - pad_in_y).max(iy1 + 2);
    let rw = (ix2 - ix1) as usize;
    let rh = (iy2 - iy1) as usize;
    if rw < 12 || rh < 12 {
        return valid_hint.unwrap_or([bx1, by1, bx2, by2]);
    }

    let mut lumas = Vec::with_capacity(rw * rh);
    let mut chromas = Vec::with_capacity(rw * rh);
    for y in iy1..iy2 {
        for x in ix1..ix2 {
            let p = img.get_pixel(x as u32, y as u32);
            lumas.push(luma_u8(p[0], p[1], p[2]));
            chromas.push(p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]));
        }
    }

    let p75 = percentile_u8(&lumas, 75.0);
    let p50 = percentile_u8(&lumas, 50.0);
    let chroma_med = percentile_u8(&chromas, 50.0);
    let mut binary = vec![0u8; rw * rh];

    if p75 >= 210.0 {
        let ink_thr = (p75 - 18.0).max(165.0) as u8;
        let color_thr = if chroma_med <= 14.0 {
            ((chroma_med + 32.0).round() as u8).max(42)
        } else {
            255
        };
        for i in 0..rw * rh {
            if lumas[i] < ink_thr || chromas[i] >= color_thr {
                binary[i] = 255;
            }
        }
    } else if p50 >= 127.0 {
        let thr = (p50 - 25.0).max(95.0) as u8;
        for i in 0..rw * rh {
            if lumas[i] < thr {
                binary[i] = 255;
            }
        }
    } else {
        let thr = (p50 + 35.0).min(175.0) as u8;
        for i in 0..rw * rh {
            if lumas[i] > thr {
                binary[i] = 255;
            }
        }
    }

    let cc = connected_components(&binary, rw, rh);
    let mut min_cx = rw;
    let mut min_cy = rh;
    let mut max_cx = 0usize;
    let mut max_cy = 0usize;
    let mut kept_px = 0usize;

    for comp in &cc.stats {
        if comp.area < 3 {
            continue;
        }
        let touches_l = comp.left <= 1;
        let touches_t = comp.top <= 1;
        let touches_r = comp.left + comp.width >= rw.saturating_sub(1);
        let touches_b = comp.top + comp.height >= rh.saturating_sub(1);
        let touches = [touches_l, touches_t, touches_r, touches_b]
            .into_iter()
            .filter(|&b| b)
            .count();

        if touches >= 2
            && (comp.width as f32 > rw as f32 * 0.65 || comp.height as f32 > rh as f32 * 0.65)
        {
            continue;
        }
        if touches >= 1
            && (comp.width as f32 > rw as f32 * 0.78 || comp.height as f32 > rh as f32 * 0.78)
        {
            continue;
        }
        if touches >= 1
            && (comp.width <= 4 || comp.height <= 4)
            && (comp.width as f32 > rw as f32 * 0.35 || comp.height as f32 > rh as f32 * 0.35)
        {
            continue;
        }

        min_cx = min_cx.min(comp.left);
        min_cy = min_cy.min(comp.top);
        max_cx = max_cx.max(comp.left + comp.width);
        max_cy = max_cy.max(comp.top + comp.height);
        kept_px += comp.area;
    }

    if kept_px < 12 || max_cx <= min_cx || max_cy <= min_cy {
        return valid_hint.unwrap_or([bx1, by1, bx2, by2]);
    }

    let clamp_x1 = valid_hint.map_or(bx1, |h| bx1.min(h[0]));
    let clamp_y1 = valid_hint.map_or(by1, |h| by1.min(h[1]));
    let clamp_x2 = valid_hint.map_or(bx2, |h| bx2.max(h[2]));
    let clamp_y2 = valid_hint.map_or(by2, |h| by2.max(h[3]));

    let ink_x1 = (ix1 + min_cx as i32 - 4).max(clamp_x1);
    let ink_y1 = (iy1 + min_cy as i32 - 4).max(clamp_y1);
    let ink_x2 = (ix1 + max_cx as i32 + 4).min(clamp_x2);
    let ink_y2 = (iy1 + max_cy as i32 + 4).min(clamp_y2);

    if (ink_x2 - ink_x1) < 10 || (ink_y2 - ink_y1) < 10 {
        return valid_hint.unwrap_or([bx1, by1, bx2, by2]);
    }
    [ink_x1, ink_y1, ink_x2, ink_y2]
}

/// Вырезает фрагмент изображения для OCR с отступом `pad`; если передан контур `mask_poly`
/// (для перекрывающихся/сдвоенных бабблов), заливает пиксели снаружи полигона медианным фоном
/// внутри баббла, чтобы OCR не подхватывал перегородку `(` и чужие иероглифы соседнего облачка.
pub fn crop_bubble_for_ocr(
    img: &RgbImage,
    bbox: [i32; 4],
    pad: i32,
    mask_poly: Option<&[[i32; 2]]>,
) -> RgbImage {
    let Some(poly) = mask_poly.filter(|p| p.len() >= 3) else {
        return crop_with_padding(img, bbox, pad);
    };
    let iw = img.width() as i32;
    let ih = img.height() as i32;
    if iw <= 1 || ih <= 1 {
        return crop_with_padding(img, bbox, pad);
    }
    let cx1 = (bbox[0] - pad).clamp(0, iw - 1);
    let cy1 = (bbox[1] - pad).clamp(0, ih - 1);
    let cx2 = (bbox[2] + pad).clamp(cx1 + 1, iw);
    let cy2 = (bbox[3] + pad).clamp(cy1 + 1, ih);
    let cw = (cx2 - cx1) as usize;
    let ch = (cy2 - cy1) as usize;

    let clipped = clip_polygon_to_rect(poly, [cx1, cy1, cx2, cy2]);
    if clipped.len() < 3 {
        return crop_with_padding(img, bbox, pad);
    }
    let local_poly: Vec<[i32; 2]> = clipped
        .iter()
        .map(|&[px, py]| [px - cx1, py - cy1])
        .collect();
    let mask = fill_polygon(&local_poly, cw, ch);
    let inside_cnt = mask.iter().filter(|&&v| v > 0).count();
    if inside_cnt < 36 {
        return crop_with_padding(img, bbox, pad);
    }

    let step = (inside_cnt / 1024).max(1);
    let mut rs = Vec::with_capacity(inside_cnt.min(1024) + 1);
    let mut gs = Vec::with_capacity(inside_cnt.min(1024) + 1);
    let mut bs = Vec::with_capacity(inside_cnt.min(1024) + 1);
    let mut seen = 0usize;
    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            if mask[row + x] > 0 {
                if seen.is_multiple_of(step) {
                    let p = img.get_pixel((cx1 + x as i32) as u32, (cy1 + y as i32) as u32);
                    rs.push(p[0]);
                    gs.push(p[1]);
                    bs.push(p[2]);
                }
                seen += 1;
            }
        }
    }
    let bg = Rgb([
        percentile_u8(&rs, 50.0).round() as u8,
        percentile_u8(&gs, 50.0).round() as u8,
        percentile_u8(&bs, 50.0).round() as u8,
    ]);

    let mut out = RgbImage::from_pixel(cw as u32, ch as u32, bg);
    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            if mask[row + x] > 0 {
                let p = *img.get_pixel((cx1 + x as i32) as u32, (cy1 + y as i32) as u32);
                out.put_pixel(x as u32, y as u32, p);
            }
        }
    }
    out
}

/// Вычисляет плотный `text_bbox` строго по чернилам внутри полигона баббла `poly`
/// (возвращает `None`, если внутри полигона не нашлось чернил — вызывающий код откатывается к обычному боксу).
pub fn compute_tight_ink_bbox_masked(
    img: &RgbImage,
    bubble_bbox: [i32; 4],
    poly: &[[i32; 2]],
) -> Option<[i32; 4]> {
    if poly.len() < 3 {
        return None;
    }
    let iw = img.width() as i32;
    let ih = img.height() as i32;
    if iw <= 2 || ih <= 2 {
        return None;
    }
    let bx1 = bubble_bbox[0].clamp(0, iw - 2);
    let by1 = bubble_bbox[1].clamp(0, ih - 2);
    let bx2 = bubble_bbox[2].clamp(bx1 + 2, iw);
    let by2 = bubble_bbox[3].clamp(by1 + 2, ih);
    let masked = crop_bubble_for_ocr(img, [bx1, by1, bx2, by2], 0, Some(poly));
    let (has_ink, _) = has_meaningful_ink(&masked, false);
    if !has_ink {
        return None;
    }
    let local_tb = compute_tight_ink_bbox(
        &masked,
        [0, 0, masked.width() as i32, masked.height() as i32],
        None,
        false,
    );
    let gx1 = (bx1 + local_tb[0]).clamp(bx1, bx2 - 2);
    let gy1 = (by1 + local_tb[1]).clamp(by1, by2 - 2);
    let gx2 = (bx1 + local_tb[2]).clamp(gx1 + 2, bx2);
    let gy2 = (by1 + local_tb[3]).clamp(gy1 + 2, by2);
    Some([gx1, gy1, gx2, gy2])
}

/// Проверяет, имеет ли кандидат без полигона `YOLO26s-seg` реальную замкнутую светлую полость и тёмную рамку
/// (например, прямоугольная плашка нарратива), чтобы отличать её от безрамочных SFX поверх рисунка (`013.webp #14 "Eeeek!"`).
pub fn verify_closed_bubble_cavity(img: &RgbImage, bbox: [i32; 4]) -> bool {
    let iw = img.width() as i32;
    let ih = img.height() as i32;
    let bx1 = bbox[0].clamp(0, (iw - 2).max(0));
    let by1 = bbox[1].clamp(0, (ih - 2).max(0));
    let bx2 = bbox[2].clamp(bx1 + 2, iw.max(2));
    let by2 = bbox[3].clamp(by1 + 2, ih.max(2));
    let bw = bx2 - bx1;
    let bh = by2 - by1;
    if bw < 18 || bh < 18 {
        return false;
    }

    // 1. Внутри bbox должна быть однородная светлая подложка (не скринтон и не штриховка одежды)
    let in_x1 = (bx1 + 3).min(bx2 - 1);
    let in_y1 = (by1 + 3).min(by2 - 1);
    let in_x2 = (bx2 - 3).max(in_x1 + 1);
    let in_y2 = (by2 - 3).max(in_y1 + 1);
    let mut non_ink = 0usize;
    let mut pure_white = 0usize;
    let mut dark_px = 0usize;
    let mut total_in = 0usize;
    let iw_in = (in_x2 - in_x1) as usize;
    let ih_in = (in_y2 - in_y1) as usize;
    let stride = iw_in + 1;
    let mut dark_integ = vec![0u32; stride * (ih_in + 1)];

    for (ry, y) in (in_y1..in_y2).enumerate() {
        let mut row_acc = 0u32;
        for (rx, x) in (in_x1..in_x2).enumerate() {
            total_in += 1;
            let p = img.get_pixel(x as u32, y as u32);
            let lum = luma_u8(p[0], p[1], p[2]);
            let chr = p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]);
            if lum < 85 {
                dark_px += 1;
                row_acc += 1;
            }
            dark_integ[(ry + 1) * stride + (rx + 1)] = dark_integ[ry * stride + (rx + 1)] + row_acc;
            if lum >= 135 {
                non_ink += 1;
                if lum >= 234 && chr <= 22 {
                    pure_white += 1;
                }
            }
        }
    }
    let max_dark_pct = if pure_white * 100 >= non_ink * 88 {
        42
    } else {
        30
    };
    if total_in == 0
        || non_ink * 100 < total_in * 35
        || pure_white * 100 < non_ink * 72
        || dark_px * 100 > total_in * max_dark_pct
    {
        return false;
    }

    // Отсекаем лица персонажей с крупными чёрными пятнами волос или открытым ртом (`112.webp #7 "DORU"`):
    // в текстовых штрихах нет плотных чёрных пятен размером 15×15 (>= 82% заливки).
    if iw_in >= 15 && ih_in >= 15 {
        let mut dense_dark_centers = 0usize;
        let mut dense_min_x = usize::MAX;
        let mut dense_max_x = 0usize;
        let mut dense_min_y = usize::MAX;
        let mut dense_max_y = 0usize;
        let win = 15usize;
        for ry in 0..=(ih_in - win) {
            let y0 = ry;
            let y1 = ry + win;
            for rx in 0..=(iw_in - win) {
                let x0 = rx;
                let x1 = rx + win;
                let cnt = dark_integ[y1 * stride + x1] + dark_integ[y0 * stride + x0]
                    - dark_integ[y0 * stride + x1]
                    - dark_integ[y1 * stride + x0];
                if cnt >= 184 {
                    dense_dark_centers += 1;
                    dense_min_x = dense_min_x.min(rx);
                    dense_max_x = dense_max_x.max(rx);
                    dense_min_y = dense_min_y.min(ry);
                    dense_max_y = dense_max_y.max(ry);
                }
            }
        }
        let (dense_span_x, dense_span_y) = if dense_dark_centers == 0 {
            (0usize, 0usize)
        } else {
            (
                dense_max_x + win - dense_min_x,
                dense_max_y + win - dense_min_y,
            )
        };
        let compact_censor_ok = dense_dark_centers > 0
            && pure_white * 100 >= non_ink * 88
            && total_in <= 4500
            && dense_dark_centers <= 450
            && dense_dark_centers * 100 <= total_in * 18
            && (dense_span_x * 100 <= iw_in * 65 || dense_span_y * 100 <= ih_in * 65);
        if !compact_censor_ok
            && (dense_dark_centers >= 220 || dense_dark_centers * 100 > total_in * 8)
        {
            return false;
        }
    }

    // 2. Flood-fill из центра по светлым пикселям в расширенном окне (+10px):
    // у закрытого баббла/плашки чёрная рамка запирает заливку внутри (утечка на внешний край < 14%),
    // а у безрамочного текста на белом фоне заливка свободно вытекает наружу!
    let pad = 10i32;
    let rx1 = (bx1 - pad).max(0);
    let ry1 = (by1 - pad).max(0);
    let rx2 = (bx2 + pad).min(iw);
    let ry2 = (by2 + pad).min(ih);
    let rw = (rx2 - rx1) as usize;
    let rh = (ry2 - ry1) as usize;
    let mut vis = vec![false; rw * rh];
    let mut q = std::collections::VecDeque::new();

    let cx = ((bx1 + bx2) / 2 - rx1).clamp(0, rw as i32 - 1) as usize;
    let cy = ((by1 + by2) / 2 - ry1).clamp(0, rh as i32 - 1) as usize;
    let sx0 = cx.saturating_sub(6);
    let sx1 = (cx + 7).min(rw);
    let sy0 = cy.saturating_sub(6);
    let sy1 = (cy + 7).min(rh);
    for sy in sy0..sy1 {
        for sx in sx0..sx1 {
            let p = img.get_pixel((rx1 + sx as i32) as u32, (ry1 + sy as i32) as u32);
            if luma_u8(p[0], p[1], p[2]) >= 210 {
                vis[sy * rw + sx] = true;
                q.push_back((sx, sy));
            }
        }
    }
    if q.is_empty() {
        return false;
    }

    while let Some((x, y)) = q.pop_front() {
        let nbrs = [
            (x.wrapping_sub(1), y, x > 0),
            (x + 1, y, x + 1 < rw),
            (x, y.wrapping_sub(1), y > 0),
            (x, y + 1, y + 1 < rh),
        ];
        for (nx, ny, ok) in nbrs {
            if !ok {
                continue;
            }
            let ni = ny * rw + nx;
            if !vis[ni] {
                let p = img.get_pixel((rx1 + nx as i32) as u32, (ry1 + ny as i32) as u32);
                if luma_u8(p[0], p[1], p[2]) >= 205 {
                    vis[ni] = true;
                    q.push_back((nx, ny));
                }
            }
        }
    }

    let mut open_perim_total = 0usize;
    let mut open_perim_leaked = 0usize;
    let mut light_perim_total = 0usize;
    let mut light_perim_leaked = 0usize;
    let mut check_edge_px = |lx: usize, ly: usize| {
        open_perim_total += 1;
        let p = img.get_pixel((rx1 + lx as i32) as u32, (ry1 + ly as i32) as u32);
        let is_light = luma_u8(p[0], p[1], p[2]) >= 205;
        if is_light {
            light_perim_total += 1;
        }
        if vis[ly * rw + lx] {
            open_perim_leaked += 1;
            if is_light {
                light_perim_leaked += 1;
            }
        }
    };
    if ry1 > 0 {
        for x in 0..rw {
            check_edge_px(x, 0);
        }
    }
    if ry2 < ih {
        for x in 0..rw {
            check_edge_px(x, rh - 1);
        }
    }
    if rx1 > 0 {
        for y in 0..rh {
            check_edge_px(0, y);
        }
    }
    if rx2 < iw {
        for y in 0..rh {
            check_edge_px(rw - 1, y);
        }
    }

    (open_perim_total == 0 || open_perim_leaked * 100 <= open_perim_total * 14)
        && (light_perim_total < 40 || light_perim_leaked * 100 <= light_perim_total * 18)
}

fn check_straight_wall_cov(img: &RgbImage, horizontal: bool, pos: i32, lo: i32, hi: i32) -> bool {
    if hi <= lo {
        return false;
    }
    let iw = img.width() as i32;
    let ih = img.height() as i32;
    let span = (hi - lo) as usize;
    let mut hits = 0usize;
    for v in lo..hi {
        let mut found = false;
        for d in -2..=2 {
            let (x, y) = if horizontal {
                (v, pos + d)
            } else {
                (pos + d, v)
            };
            if x >= 0 && x < iw && y >= 0 && y < ih {
                let p = img.get_pixel(x as u32, y as u32);
                if luma_u8(p[0], p[1], p[2]) < 120 {
                    found = true;
                    break;
                }
            }
        }
        if found {
            hits += 1;
        }
    }
    hits * 100 >= span * 90
}

/// Для компактной детекции текста вне бабблов (`bbox <= 96x96`, напр. правая часть ячейки `[■郎]`)
/// проверяет, заперт ли её светлый фон со всех сторон чёткой прямоугольной рамкой схемы,
/// и при успехе возвращает полный внешний бокс ячейки.
pub fn find_enclosing_diagram_box(img: &RgbImage, bbox: [i32; 4]) -> Option<[i32; 4]> {
    let iw = img.width() as i32;
    let ih = img.height() as i32;
    if iw < 2 || ih < 2 || bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
        return None;
    }
    if (bbox[2] - bbox[0]) > 96 || (bbox[3] - bbox[1]) > 96 {
        return None;
    }

    let rx1 = (bbox[0] - 95).max(0);
    let ry1 = (bbox[1] - 55).max(0);
    let rx2 = (bbox[2] + 95).min(iw);
    let ry2 = (bbox[3] + 55).min(ih);
    let rw = (rx2 - rx1) as usize;
    let rh = (ry2 - ry1) as usize;
    if rw < 3 || rh < 3 {
        return None;
    }

    let mut vis = vec![false; rw * rh];
    let mut q = std::collections::VecDeque::new();
    let sx0 = (bbox[0] - rx1).clamp(0, rw as i32 - 1) as usize;
    let sy0 = (bbox[1] - ry1).clamp(0, rh as i32 - 1) as usize;
    let sx1 = (bbox[2] - rx1).clamp(sx0 as i32 + 1, rw as i32) as usize;
    let sy1 = (bbox[3] - ry1).clamp(sy0 as i32 + 1, rh as i32) as usize;
    for sy in sy0..sy1 {
        for sx in sx0..sx1 {
            let p = img.get_pixel((rx1 + sx as i32) as u32, (ry1 + sy as i32) as u32);
            if luma_u8(p[0], p[1], p[2]) >= 210 {
                vis[sy * rw + sx] = true;
                q.push_back((sx, sy));
            }
        }
    }
    if q.is_empty() {
        return None;
    }

    let mut min_x = rw;
    let mut max_x = 0usize;
    let mut min_y = rh;
    let mut max_y = 0usize;
    while let Some((x, y)) = q.pop_front() {
        if x == 0 || y == 0 || x + 1 == rw || y + 1 == rh {
            return None;
        }
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        let nbrs = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)];
        for (nx, ny) in nbrs {
            let ni = ny * rw + nx;
            if !vis[ni] {
                let p = img.get_pixel((rx1 + nx as i32) as u32, (ry1 + ny as i32) as u32);
                if luma_u8(p[0], p[1], p[2]) >= 205 {
                    vis[ni] = true;
                    q.push_back((nx, ny));
                }
            }
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return None;
    }

    let fx1 = (rx1 + min_x as i32 - 2).clamp(0, iw - 2);
    let fy1 = (ry1 + min_y as i32 - 2).clamp(0, ih - 2);
    let fx2 = (rx1 + max_x as i32 + 3).clamp(fx1 + 2, iw);
    let fy2 = (ry1 + max_y as i32 + 3).clamp(fy1 + 2, ih);
    let fw = fx2 - fx1;
    let fh = fy2 - fy1;
    if !(36..=180).contains(&fw) || !(28..=95).contains(&fh) {
        return None;
    }

    if !check_straight_wall_cov(img, true, fy1, fx1 + 2, fx2 - 2)
        || !check_straight_wall_cov(img, true, fy2 - 1, fx1 + 2, fx2 - 2)
        || !check_straight_wall_cov(img, false, fx1, fy1 + 2, fy2 - 2)
        || !check_straight_wall_cov(img, false, fx2 - 1, fy1 + 2, fy2 - 2)
    {
        return None;
    }

    let frame = [fx1, fy1, fx2, fy2];
    verify_closed_bubble_cavity(img, frame).then_some(frame)
}
