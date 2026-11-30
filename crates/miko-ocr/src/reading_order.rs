use crate::detectors::BubbleDetection;

#[inline]
fn same_reading_row(anchor: &BubbleDetection, cand: &BubbleDetection) -> bool {
    let ay_mid = (anchor.bbox[1] as f32 + anchor.bbox[3] as f32) * 0.5;
    let by_mid = (cand.bbox[1] as f32 + cand.bbox[3] as f32) * 0.5;
    let ah = (anchor.bbox[3] - anchor.bbox[1]).max(1) as f32;
    let bh = (cand.bbox[3] - cand.bbox[1]).max(1) as f32;
    let y_overlap = (anchor.bbox[3].min(cand.bbox[3]) - anchor.bbox[1].max(cand.bbox[1])) as f32;
    let min_h = ah.min(bh);
    y_overlap > min_h * 0.35 || (ay_mid - by_mid).abs() < min_h * 0.40
}

#[inline]
fn y_mid_x2(b: &BubbleDetection) -> i64 {
    b.bbox[1] as i64 + b.bbox[3] as i64
}

#[inline]
fn x_mid_x2(b: &BubbleDetection) -> i64 {
    b.bbox[0] as i64 + b.bbox[2] as i64
}

/// Порядок чтения бабблов на странице: классический манга RTL (справа налево, сверху вниз в ряду) или LTR.
///
/// Гарантирует строгий линейный порядок (`total order`) на любых пересекающихся/диагональных бабблах:
/// сначала сортировка сверху вниз, затем группировка по горизонтальным полосам и сортировка по X внутри каждой полосы.
pub fn sort_detections_reading_order(dets: &mut [BubbleDetection], rtl: bool) {
    if dets.len() <= 1 {
        return;
    }

    // 1. Строгий линейный порядок сверху вниз (целочисленный кортеж -> Rust total order 100% валиден).
    dets.sort_by(|a, b| {
        y_mid_x2(a)
            .cmp(&y_mid_x2(b))
            .then_with(|| a.bbox[1].cmp(&b.bbox[1]))
            .then_with(|| a.bbox[0].cmp(&b.bbox[0]))
            .then_with(|| a.bbox.cmp(&b.bbox))
    });

    // 2. Разбиваем на горизонтальные полосы относительно якорного баббла полосы и сортируем по X (RTL / LTR).
    let mut row_start = 0usize;
    while row_start < dets.len() {
        let mut row_end = row_start + 1;
        while row_end < dets.len() && same_reading_row(&dets[row_start], &dets[row_end]) {
            row_end += 1;
        }
        if row_end - row_start > 1 {
            dets[row_start..row_end].sort_by(|a, b| {
                let x_ord = if rtl {
                    x_mid_x2(b).cmp(&x_mid_x2(a))
                } else {
                    x_mid_x2(a).cmp(&x_mid_x2(b))
                };
                x_ord
                    .then_with(|| y_mid_x2(a).cmp(&y_mid_x2(b)))
                    .then_with(|| a.bbox.cmp(&b.bbox))
            });
        }
        row_start = row_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_det(bbox: [i32; 4]) -> BubbleDetection {
        BubbleDetection {
            bbox,
            text_bbox: None,
            bubble_polygon: None,
            confidence: 0.9,
            is_free_text: false,
            has_enclosing_frame: true,
            confirmed_by_two_detectors: false,
        }
    }

    #[test]
    fn test_diagonal_staircase_never_panics_total_order() {
        // Классическая лесенка из перекрывающихся облачков, где попарное same_row раньше давало цикл C < B < A < C
        for rtl in [true, false] {
            let mut staircase: Vec<BubbleDetection> = (0..36)
                .map(|i| {
                    let x = if rtl { 900 - i * 20 } else { i * 20 };
                    let y = i * 32;
                    mk_det([x, y, x + 120, y + 95])
                })
                .collect();
            sort_detections_reading_order(&mut staircase, rtl);
            assert_eq!(staircase.len(), 36);
        }
    }

    #[test]
    fn test_rtl_and_ltr_same_row_and_degenerate_boxes() {
        let mut dets = vec![
            mk_det([20, 20, 100, 120]),
            mk_det([260, 22, 340, 118]),
            mk_det([150, 21, 230, 121]),
            mk_det([20, 300, 120, 300]), // вырожденный нулевой по высоте
            mk_det([20, 300, 120, 300]), // полный дубль
        ];
        sort_detections_reading_order(&mut dets, true);
        assert_eq!(dets[0].bbox[0], 260);
        assert_eq!(dets[1].bbox[0], 150);
        assert_eq!(dets[2].bbox[0], 20);

        sort_detections_reading_order(&mut dets, false);
        assert_eq!(dets[0].bbox[0], 20);
        assert_eq!(dets[1].bbox[0], 150);
        assert_eq!(dets[2].bbox[0], 260);
    }
}
