//! Detect on overlapping strips, then recognize on the intact page.
use crate::{box_iomin, box_iou, BubbleDetection};
pub(crate) fn windows(w: u32, h: u32) -> Vec<(u32, u32)> {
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

#[derive(Default)]
pub(crate) struct Detections(Vec<(BubbleDetection, i32, i32)>);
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
            // Compare only with earlier windows. A clipped detection can be much
            // smaller than the intact bubble, hence the containment check.
            let duplicate = self.0[..prior]
                .iter_mut()
                .find(|(prev, prev_margin, prev_top)| {
                    *prev_top != top
                        && prev.bbox[3] > top
                        && (box_iou(prev.bbox, d.bbox) > 0.48
                            || (margin.min(*prev_margin) < 12
                                && box_iomin(prev.bbox, d.bbox) > 0.82))
                });
            if let Some(existing) = duplicate {
                if (margin >= 12, d.confidence) > (existing.1 >= 12, existing.0.confidence) {
                    *existing = (d, margin, top);
                }
            } else {
                self.0.push((d, margin, top))
            }
        }
    }
    pub fn finish(self) -> Vec<BubbleDetection> {
        self.0.into_iter().map(|(d, _, _)| d).collect()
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
}
