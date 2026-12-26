//! Transform only the lettering. The cleaned page is never resampled.
use image::{RgbImage, RgbaImage};
use miko_core::TextBlock;

// Only borrow contiguous blank paper. If a border, artwork or a second
// bubble lies in the proposed rectangle, retain the original cavity.
pub(crate) fn expand(
    img: &RgbImage,
    blocks: &[TextBlock],
    suppressed: &[bool],
    index: usize,
) -> Option<TextBlock> {
    let b = &blocks[index];
    let [x, y, r, d] = b.bbox;
    if b.is_free_text
        || x < 0
        || y < 0
        || r <= x
        || d <= y
        || r > img.width() as i32
        || d > img.height() as i32
    {
        return None;
    }
    let dx = ((r - x) / 6).clamp(2, 24);
    let dy = ((d - y) / 6).clamp(2, 24);
    let rect = [x - dx, y - dy, r + dx, d + dy];
    let [l, t, right, bottom] = rect;
    if l < 0 || t < 0 || right > img.width() as i32 || bottom > img.height() as i32 {
        return None;
    }
    // Require a margin for a neighbouring bubble expanding in the other direction.
    if blocks.iter().enumerate().any(|(j, other)| {
        let [a, b, c, d] = other.bbox;
        j != index
            && !suppressed.get(j).copied().unwrap_or(false)
            && !other.is_deleted
            && a < right + 24
            && c > l - 24
            && b < bottom + 24
            && d > t - 24
    }) {
        return None;
    }
    let mut min = 255;
    let mut max = 0;
    for py in t..bottom {
        for px in l..right {
            for channel in img.get_pixel(px as u32, py as u32).0 {
                min = min.min(channel);
                max = max.max(channel);
                if min < 235 || max - min > 10 {
                    return None;
                }
            }
        }
    }
    let mut result = b.clone();
    result.bbox = rect;
    result.bubble_polygon = None;
    Some(result)
}

pub(crate) struct Layer {
    pub pixels: RgbaImage,
    pub left: i32,
    pub top: i32,
    center: [f32; 2],
}

impl Layer {
    pub fn new(rect: [i32; 4], padding: i32) -> Self {
        let [x, y, r, b] = rect;
        let w = r - x + 2 * padding;
        let h = b - y + 2 * padding;
        Self {
            pixels: RgbaImage::new(w as u32, h as u32),
            left: x - padding,
            top: y - padding,
            center: [(x + r) as f32 * 0.5, (y + b) as f32 * 0.5],
        }
    }

    /// Creates a centered transparent layer for standalone SFX lettering at arbitrary position/angle.
    pub fn new_centered(center: [f32; 2], width: u32, height: u32) -> Self {
        let w = width.max(2);
        let h = height.max(2);
        Self {
            pixels: RgbaImage::new(w, h),
            left: (center[0] - w as f32 * 0.5).floor() as i32,
            top: (center[1] - h as f32 * 0.5).floor() as i32,
            center,
        }
    }

    pub fn composite(
        &self,
        page: &mut RgbImage,
        angle: f32,
        rect: [i32; 4],
        cavity: &[u8],
        clip: bool,
    ) -> f32 {
        let [cx, cy] = self.center;
        let [left, top, right, bottom] = rect;
        let width = (right - left) as usize;
        let inside = |x: i32, y: i32| {
            x >= left
                && x < right
                && y >= top
                && y < bottom
                && cavity[(y - top) as usize * width + (x - left) as usize] > 0
        };
        // Browser preview uses rotate(-angle) in downward-positive screen coordinates.
        let (sin, cos) = (-angle).to_radians().sin_cos();
        let (w, h) = self.pixels.dimensions();
        let mut scale = 1.0;
        if clip {
            // Check the actual painted pixels including the halo and backing.
            // Fit the whole layer uniformly before applying the final wall mask.
            for _ in 0..10 {
                let fits = self.pixels.enumerate_pixels().all(|(x, y, p)| {
                    if p[3] < 8 {
                        return true;
                    }
                    let dx = x as f32 + 0.5 - w as f32 * 0.5;
                    let dy = y as f32 + 0.5 - h as f32 * 0.5;
                    inside(
                        (cx + scale * (cos * dx - sin * dy)).floor() as i32,
                        (cy + scale * (sin * dx + cos * dy)).floor() as i32,
                    )
                });
                if fits {
                    break;
                }
                scale *= 0.94;
            }
        }
        let rx = ((w as f32 * cos.abs() + h as f32 * sin.abs()) * 0.5 * scale).ceil() + 1.;
        let ry = ((h as f32 * cos.abs() + w as f32 * sin.abs()) * 0.5 * scale).ceil() + 1.;
        for y in ((cy - ry) as i32).max(0)..((cy + ry) as i32).min(page.height() as i32) {
            for x in ((cx - rx) as i32).max(0)..((cx + rx) as i32).min(page.width() as i32) {
                if clip && !inside(x, y) {
                    continue;
                }
                let dx = (x as f32 + 0.5 - cx) / scale;
                let dy = (y as f32 + 0.5 - cy) / scale;
                let sx = cos * dx + sin * dy + (w as f32 - 1.) * 0.5;
                let sy = cos * dy - sin * dx + (h as f32 - 1.) * 0.5;
                if sx < 0. || sy < 0. || sx >= w as f32 - 1. || sy >= h as f32 - 1. {
                    continue;
                }
                let (u, v) = (sx as u32, sy as u32);
                let (fx, fy) = (sx.fract(), sy.fract());
                let mut ink = [0f32; 4];
                for (i, j, weight) in [
                    (0, 0, (1. - fx) * (1. - fy)),
                    (1, 0, fx * (1. - fy)),
                    (0, 1, (1. - fx) * fy),
                    (1, 1, fx * fy),
                ] {
                    let p = self.pixels.get_pixel(u + i, v + j);
                    for k in 0..4 {
                        ink[k] += p[k] as f32 * weight;
                    }
                }
                if ink[3] > 0. {
                    let base = page.get_pixel_mut(x as u32, y as u32);
                    for k in 0..3 {
                        base[k] = (ink[k] + base[k] as f32 * (1. - ink[3] / 255.)).round() as u8;
                    }
                }
            }
        }
        scale
    }
}

/// Computes axis-aligned integer bounding box `[x0, y0, x1, y1]` of a rectangle `(width, height)`
/// rotated by `angle_deg` around `center`.
pub(crate) fn rotated_bounds(
    center: [f32; 2],
    width: f32,
    height: f32,
    angle_deg: f32,
) -> [i32; 4] {
    let (sin, cos) = (-angle_deg).to_radians().sin_cos();
    let rx = ((width * cos.abs() + height * sin.abs()) * 0.5).ceil();
    let ry = ((height * cos.abs() + width * sin.abs()) * 0.5).ceil();
    [
        (center[0] - rx).floor() as i32,
        (center[1] - ry).floor() as i32,
        (center[0] + rx).ceil() as i32,
        (center[1] + ry).ceil() as i32,
    ]
}
