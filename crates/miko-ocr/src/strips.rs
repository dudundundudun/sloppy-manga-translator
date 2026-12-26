//! Detect on overlapping strips, then recognize on the intact page.
use crate::{box_iomin, box_iou, BubbleDetection};

pub fn windows(w: u32, h: u32) -> Vec<(u32, u32)> {
    let height = w.saturating_mul(2).clamp(1536, 3072);
    if h <= height.max(2048) || h <= w.saturating_mul(2) {
        return vec![(0, h)];
    }
    let mut out = vec![];
    let mut y = 0u32;
    loop {
        let end = y.saturating_add(height).min(h);
        out.push((y, end));
        if end == h {
            return out;
        }
        y = end - height / 4;
    }
}

/// Returns vertical seam bands `(overlap_start, overlap_end)` between consecutive long-strip windows.
pub fn seam_bands(w: u32, h: u32) -> Vec<(u32, u32)> {
    let wins = windows(w, h);
    if wins.len() < 2 {
        return Vec::new();
    }
    wins.windows(2)
        .filter_map(|pair| {
            let a_end = pair[0].1;
            let b_start = pair[1].0;
            (a_end > b_start).then_some((b_start, a_end))
        })
        .collect()
}

/// Checks whether a bounding box touches or crosses any strip overlap seam on a tall image.
pub fn crosses_strip_seam(bbox: [i32; 4], w: u32, h: u32) -> bool {
    let y0 = bbox[1].max(0) as u32;
    let y1 = bbox[3].max(0) as u32;
    if y1 <= y0 {
        return false;
    }
    seam_bands(w, h)
        .into_iter()
        .any(|(s0, s1)| y0 < s1 && y1 > s0)
}

#[derive(Default)]
pub struct Detections(Vec<(BubbleDetection, i32, i32, bool)>);
impl Detections {
    pub fn append(&mut self, detections: Vec<BubbleDetection>, top: u32, end: u32, h: u32) {
        let top = top as i32;
        let prior = self.0.len();
        for mut d in detections {
            d.bbox[1] += top;
            d.bbox[3] += top;
            if let Some(b) = &mut d.text_bbox {
                b[1] += top;
                b[3] += top;
            }
            if let Some(points) = &mut d.bubble_polygon {
                for p in points {
                    p[1] += top
                }
            }
            let margin = if top == 0 { i32::MAX } else { d.bbox[1] - top }.min(if end == h {
                i32::MAX
            } else {
                end as i32 - d.bbox[3]
            });
            let near_seam =
                (top > 0 && d.bbox[1] - top < 24) || (end < h && (end as i32) - d.bbox[3] < 24);
            // Compare only with earlier windows. A clipped detection can be much
            // smaller than the intact bubble or large SFX spanning the seam,
            // hence the containment + horizontal overlap check.
            let duplicate = self.0[..prior]
                .iter_mut()
                .find(|(prev, prev_margin, prev_top, _)| {
                    *prev_top != top && prev.bbox[3] > top && {
                        let horiz_ov = prev.bbox[2].min(d.bbox[2]) - prev.bbox[0].max(d.bbox[0]);
                        let min_w = (prev.bbox[2] - prev.bbox[0])
                            .min(d.bbox[2] - d.bbox[0])
                            .max(1);
                        let seam_touch = (prev.bbox[3] - d.bbox[1]).abs() <= 24
                            && horiz_ov * 100 >= min_w * 60
                            && (prev.is_free_text || d.is_free_text);
                        box_iou(prev.bbox, d.bbox) > 0.48
                            || (margin.min(*prev_margin) < 12
                                && box_iomin(prev.bbox, d.bbox) > 0.82)
                            || seam_touch
                    }
                });
            if let Some(existing) = duplicate {
                // If both halves were clipped at opposite strip edges (e.g. tall vertical SFX > overlap),
                // unite their extents; otherwise keep the cleaner unclipped detection.
                let both_clipped = existing.1 < 12 && margin < 12;
                if both_clipped {
                    existing.0.bbox = [
                        existing.0.bbox[0].min(d.bbox[0]),
                        existing.0.bbox[1].min(d.bbox[1]),
                        existing.0.bbox[2].max(d.bbox[2]),
                        existing.0.bbox[3].max(d.bbox[3]),
                    ];
                    existing.0.text_bbox = None;
                    existing.0.confidence = existing.0.confidence.max(d.confidence);
                    existing.3 = true;
                } else if (margin >= 12, d.confidence) > (existing.1 >= 12, existing.0.confidence) {
                    *existing = (d, margin, top, true);
                } else {
                    existing.3 = true;
                }
            } else {
                self.0.push((d, margin, top, near_seam))
            }
        }
    }
    pub fn finish(self) -> Vec<BubbleDetection> {
        self.0.into_iter().map(|(d, _, _, _)| d).collect()
    }

    pub fn finish_with_seam_flags(self) -> Vec<(BubbleDetection, bool)> {
        self.0
            .into_iter()
            .map(|(d, _, _, seam)| (d, seam))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sort_detections_reading_order;
    fn det(x: i32, y: i32, b: i32) -> BubbleDetection {
        BubbleDetection {
            bbox: [x, y, x + 60, b],
            text_bbox: Some([x + 1, y + 1, x + 59, b - 1]),
            bubble_polygon: Some(vec![[x, y], [x + 60, b]]),
            confidence: 0.9,
            is_free_text: false,
            has_enclosing_frame: true,
            confirmed_by_two_detectors: true,
        }
    }
    #[test]
    fn strips_cover_the_page_and_restore_coordinates_before_reading_order() {
        assert_eq!(windows(900, 1300), vec![(0, 1300)]);
        let parts = windows(768, 5400);
        assert_eq!(parts[0], (0, 1536));
        assert_eq!(parts.last().unwrap().1, 5400);
        assert!(parts.windows(2).all(|p| p[0].1 > p[1].0));
        let mut out = Detections::default();
        out.append(vec![det(10, 1480, 1536)], 0, 1536, 5400);
        out.append(
            vec![det(10, 328, 440), det(130, 330, 440), det(10, 600, 680)],
            1152,
            2688,
            5400,
        );
        let mut blocks = out.finish();
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0].bbox, [10, 1480, 70, 1592]);
        assert_eq!(blocks[0].text_bbox.unwrap()[1], 1481);
        assert_eq!(blocks[0].bubble_polygon.as_ref().unwrap()[1], [70, 1592]);
        sort_detections_reading_order(&mut blocks, true);
        assert_eq!(blocks[0].bbox[0], 130);
        sort_detections_reading_order(&mut blocks, false);
        assert_eq!(blocks[0].bbox[0], 10);
        assert_eq!(blocks[2].bbox[1], 1752);
    }

    #[test]
    fn ma12_1_long_strip_sfx_crossing_seam_merges_without_duplicates() {
        let mut out = Detections::default();
        // Large vertical free-text SFX spanning across the strip boundary [1152..1536] of a 768x5400 strip
        let sfx_top = BubbleDetection {
            bbox: [220, 1080, 360, 1534],
            text_bbox: None,
            bubble_polygon: None,
            confidence: 0.84,
            is_free_text: true,
            has_enclosing_frame: false,
            confirmed_by_two_detectors: false,
        };
        let sfx_bot = BubbleDetection {
            bbox: [222, 4, 358, 520], // page y: 1156..1672
            text_bbox: None,
            bubble_polygon: None,
            confidence: 0.88,
            is_free_text: true,
            has_enclosing_frame: false,
            confirmed_by_two_detectors: false,
        };
        out.append(vec![sfx_top], 0, 1536, 5400);
        out.append(vec![sfx_bot], 1152, 2688, 5400);
        let merged = out.finish_with_seam_flags();
        assert_eq!(merged.len(), 1, "SFX spanning strip seam must merge to 1");
        assert_eq!(merged[0].0.bbox, [220, 1080, 360, 1672]);
        assert!(merged[0].1, "must record crosses_strip_seam");
        assert!(crosses_strip_seam(merged[0].0.bbox, 768, 5400));
    }
}
