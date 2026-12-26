pub mod detectors;
pub mod filter;
mod languages;
pub mod strips;
pub use languages::{OcrCapabilities, OcrPlan, SourceOptions};
pub mod nar;
pub mod pipeline;
pub mod preprocess;
pub mod reading_order;
pub mod tight_ink;

pub use detectors::{
    box_iomin, box_iou, fuse_detections, nms_boxes, suppress_parent_containers,
    trace_concave_scanline_polygon, BalloonPolygon, BubbleDetection,
};
pub use filter::{
    classify_filter_reason, classify_pre_filter_candidate, is_dialogue_whitelist,
    is_drawn_sfx_text, is_drawn_sfx_with_shape, is_hallucinated_ocr_text, is_likely_sfx_text,
    is_punct_only, is_pure_sigh_text, is_screentone_dialogue_text, normalize_school_roman_numerals,
    sanitize_nar_stutter, should_skip_sfx_block, FilterReason, OcrBackendInfo, OcrCandidateKind,
    OcrPreFilterCandidate,
};
pub use nar::{NarError, NarRecognizer, NarVocabulary};
pub use pipeline::{
    dedup_adjacent_text_overlaps, ocr_candidates_to_redraw, separate_candidates_before_filter,
    OcrOptions, OcrPageResult, OcrTimings, PipelineError, RustOcrEngine,
};
pub use preprocess::{
    crop_with_padding, letterbox_yolo_chw, pad_grid, preprocess_nar_crop, resize_rtdetr_chw,
    LetterboxMeta, NarPreprocessOutput,
};
pub use reading_order::sort_detections_reading_order;
pub use tight_ink::{
    compute_tight_ink_bbox, compute_tight_ink_bbox_masked, crop_bubble_for_ocr,
    find_enclosing_diagram_box, has_meaningful_ink, verify_closed_bubble_cavity,
};

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn test_numeric_dialogue_and_hallucination_rules() {
        assert!(!is_hallucinated_ocr_text("100", 80, false));
        assert!(!is_hallucinated_ocr_text("2026", 110, false));
        assert!(is_hallucinated_ocr_text("1111", 80, false));
        assert!(is_hallucinated_ocr_text("777", 80, false));

        assert!(classify_filter_reason("100", false, "dialogue_only", 2, 0.92, true).is_none());
        assert!(classify_filter_reason("111", false, "dialogue_only", 2, 0.92, true).is_some());
        assert!(classify_filter_reason("100", true, "dialogue_only", 2, 0.92, false).is_some());
    }

    #[test]
    fn test_nar_preprocess_and_vocab_eos_decode() {
        let (_s, gh, gw, rw, rh) = pad_grid(120, 60, 324);
        assert!(gh * gw <= 324 && rw > 0 && rh > 0);
        let crop = RgbImage::from_pixel(60, 120, Rgb([250, 250, 250]));
        let prep = preprocess_nar_crop(&crop);
        assert_eq!(prep.p.len(), 324 * 588);
        assert_eq!(prep.h as usize, gh);
        assert_eq!(prep.w as usize, gw);
        assert_eq!(prep.v[gh * gw - 1], 1.0);
        if gh * gw < 324 {
            assert_eq!(prep.v[gh * gw], 0.0);
        }

        let vocab = NarVocabulary::from_chars(vec!["あ".into(), "い".into(), "う".into()]);
        assert_eq!(vocab.decode_ids(&[0, 2, 3, 1]), "あう");
    }

    #[test]
    fn test_colored_webtoon_tight_ink_bbox_and_rtl_order() {
        let mut page = RgbImage::from_pixel(180, 180, Rgb([255, 255, 255]));
        for y in 55..115 {
            for x in 68..108 {
                page.put_pixel(x, y, Rgb([255, 232, 35]));
            }
        }
        let tb = compute_tight_ink_bbox(&page, [20, 20, 160, 160], None, false);
        assert!(
            (55..=72).contains(&tb[0]) && (104..=120).contains(&tb[2]),
            "tb={tb:?}"
        );

        let mut dets = vec![
            BubbleDetection {
                bbox: [20, 20, 100, 120],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.9,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [150, 20, 230, 120],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.9,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
        ];
        sort_detections_reading_order(&mut dets, true);
        assert_eq!(
            dets[0].bbox[0], 150,
            "RTL должен ставить правый баббл первым"
        );
    }

    #[test]
    fn test_concave_scanline_and_conjoined_triple_bubble_split() {
        // Регрессия 005.webp: 3 вертикально соприкасающихся баббла на одном общем полигоне YOLO26s-seg
        let mut rows = Vec::new();
        for y in 490..=1540 {
            let (lx, rx) = if (750..=880).contains(&y) {
                (978, 1054) // узкая талия среднего баббла #3 (справа на x=1060..1155 волосы и рамка!)
            } else {
                (962, 1158)
            };
            rows.push((y, lx, rx));
        }
        let concave_poly = trace_concave_scanline_polygon(&rows, 96);
        assert!(concave_poly.len() >= 8);
        // Проверяем, что в районе талии y=810 правая стенка не натянулась до 1158 (как делал convex_hull_2d)
        let waist_max_x = concave_poly
            .iter()
            .filter(|&&[_, y]| (780..=850).contains(&y))
            .map(|&[x, _]| x)
            .max()
            .unwrap_or(0);
        assert!(
            waist_max_x <= 1065,
            "expected concave waist <= 1065, got {waist_max_x}"
        );

        let rt0 = vec![
            BubbleDetection {
                bbox: [997, 483, 1164, 789],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.92,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [974, 749, 1058, 883],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.89,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [950, 874, 1153, 1566],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.95,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
        ];
        let rt1 = vec![
            BubbleDetection {
                bbox: [997, 521, 1133, 787],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.91,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [1000, 749, 1050, 871],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.88,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [950, 884, 1153, 1499],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.94,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
        ];
        let seg = vec![BalloonPolygon {
            bbox: [962, 490, 1158, 1542],
            confidence: 0.90,
            polygon: concave_poly,
        }];

        let fused = fuse_detections(rt0, rt1, vec![], vec![], &seg, 0.35, false);
        assert_eq!(fused.len(), 3);
        let p0 = fused[0].bubble_polygon.as_ref().expect("poly #0");
        let p1 = fused[1].bubble_polygon.as_ref().expect("poly #1");
        let p2 = fused[2].bubble_polygon.as_ref().expect("poly #2");

        let max_y0 = p0.iter().map(|p| p[1]).max().unwrap();
        let min_y1 = p1.iter().map(|p| p[1]).min().unwrap();
        let max_y1 = p1.iter().map(|p| p[1]).max().unwrap();
        let min_y2 = p2.iter().map(|p| p[1]).min().unwrap();
        assert!(max_y0 <= 795, "top bubble leaked down to {max_y0}");
        assert!(
            min_y1 >= 743 && max_y1 <= 882,
            "mid bubble y={min_y1}..{max_y1}"
        );
        assert!(min_y2 >= 870, "bottom bubble leaked up to {min_y2}");
    }

    #[test]
    fn test_suppress_parent_matryoshka_and_borderless_sfx_cavity_check() {
        // 1. Регрессия 018.webp (#8, #9, #10): родительский бокс #9 накрывает оба под-баббла #8 и #10
        let mut cands = vec![
            BubbleDetection {
                bbox: [745, 425, 842, 726],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.91,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [636, 424, 842, 722], // дубль-матрёшка поверх обоих!
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.94,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [636, 426, 747, 705],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.90,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
        ];
        suppress_parent_containers(&mut cands);
        assert_eq!(
            cands.len(),
            2,
            "parent matryoshka container must be dropped"
        );

        // 1b. Регрессия 021.webp (#5, #6, #7): широкий единый баббл #6 и два боковых осколка колонок (#5 и #7, сумма < 55%) ->
        // сохраняем именно целый баббл #6, а боковые осколки подавляем!
        let mut single_with_frags = vec![
            BubbleDetection {
                bbox: [311, 62, 408, 328],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.85,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [148, 61, 408, 348],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.93,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
            BubbleDetection {
                bbox: [147, 64, 214, 235],
                text_bbox: None,
                bubble_polygon: None,
                confidence: 0.78,
                is_free_text: false,
                has_enclosing_frame: true,
                confirmed_by_two_detectors: false,
            },
        ];
        suppress_parent_containers(&mut single_with_frags);
        assert_eq!(
            single_with_frags.len(),
            1,
            "sub-column fragments inside a single bubble must be dropped"
        );
        assert_eq!(single_with_frags[0].bbox, [148, 61, 408, 348]);

        // 2. Регрессия 013.webp #14 ("Eeeek!"): SFX на скринтоне без рамки vs реальная закрытая плашка
        let mut art_img = RgbImage::from_pixel(160, 160, Rgb([210, 210, 210]));
        for y in 30..130 {
            for x in 30..130 {
                if (x + y) % 2 == 0 {
                    art_img.put_pixel(x, y, Rgb([145, 145, 150]));
                } else {
                    art_img.put_pixel(x, y, Rgb([250, 250, 250]));
                }
            }
        }
        assert!(
            !verify_closed_bubble_cavity(&art_img, [35, 35, 125, 125]),
            "screentone SFX must NOT pass closed cavity check"
        );

        let mut framed_img = RgbImage::from_pixel(160, 160, Rgb([180, 180, 185]));
        for y in 30..130 {
            for x in 30..130 {
                let border = x <= 32 || x >= 127 || y <= 32 || y >= 127;
                framed_img.put_pixel(
                    x,
                    y,
                    if border {
                        Rgb([15, 15, 15])
                    } else {
                        Rgb([255, 255, 255])
                    },
                );
            }
        }
        assert!(
            verify_closed_bubble_cavity(&framed_img, [30, 30, 130, 130]),
            "closed rectangular narration box must pass cavity check"
        );
    }

    #[test]
    fn test_face_hair_blob_rejected_by_cavity_check() {
        // Регрессия 112.webp #7 ("DORU"): белая щека внутри толстых чёрных волос/рта не является бабблом
        let mut face_img = RgbImage::from_pixel(140, 140, Rgb([250, 250, 250]));
        // Густая чёрная шапка волос сверху [20..120, 20..52] (> 15×15 сплошного чёрного)
        for y in 20..54 {
            for x in 20..120 {
                face_img.put_pixel(x, y, Rgb([12, 12, 14]));
            }
        }
        // Тёмный открытый рот снизу [45..95, 92..120] + боковые границы волос
        for y in 90..122 {
            for x in 42..98 {
                face_img.put_pixel(x, y, Rgb([14, 14, 16]));
            }
        }
        for y in 20..122 {
            for x in 20..24 {
                face_img.put_pixel(x, y, Rgb([14, 14, 16]));
            }
            for x in 116..120 {
                face_img.put_pixel(x, y, Rgb([14, 14, 16]));
            }
        }
        assert!(
            !verify_closed_bubble_cavity(&face_img, [20, 20, 120, 122]),
            "face with thick solid black hair/mouth must NOT pass bubble cavity check"
        );
    }

    #[test]
    fn test_screentone_dialogue_vs_sfx_filtering() {
        // Диалоги на сером скринтоне без баббла принимаются в dialogue_only, а звуки отсеиваются
        assert!(is_screentone_dialogue_text("どうせ未来に帰るんだし…"));
        assert!(is_screentone_dialogue_text(
            "適当な事してもバレないんじゃね？"
        ));
        assert!(classify_filter_reason(
            "どうせ未来に帰るんだし…",
            true,
            "dialogue_only",
            2,
            0.72,
            false
        )
        .is_none());
        assert!(classify_filter_reason(
            "適当な事してもバレないんじゃね？",
            true,
            "dialogue_only",
            2,
            0.76,
            false
        )
        .is_none());

        for sfx in ["ドクン", "ざわっ", "ぎゅっ", "ごろん", "どきどき", "ドる"] {
            assert!(
                classify_filter_reason(sfx, true, "dialogue_only", 2, 0.85, false).is_some(),
                "SFX or noise '{sfx}' must be filtered out on background"
            );
        }
        assert!(
            classify_filter_reason("Family Restaurant", true, "dialogue_only", 2, 0.90, false)
                .is_some(),
            "Latin background signage must NOT be treated as screentone CJK dialogue"
        );
    }

    #[test]
    fn test_nar_stutter_cleanup_and_adjacent_box_overlap_dedup() {
        // 1. Заикание NAR на длинных горизонтальных строках послесловия (стр. 034)
        let stuttered =
            "などがまます。フリーレンがこれれら着着てえっちしまくるのを考えてみくください…";
        let cleaned = sanitize_nar_stutter(stuttered);
        assert!(
            cleaned.contains("これら着て"),
            "expected collapsed stutter in '{cleaned}'"
        );
        assert!(cleaned.contains("フリーレン"));

        let colophon_garbage =
            "タイトルスの愛愛作者た艦艦ぃ発日日24444422ahhhhh0000000lm08歳ののののののの友友ははは違くくくささささ";
        let cleaned_col = sanitize_nar_stutter(colophon_garbage);
        assert!(!cleaned_col.contains("44444"));
        assert!(!cleaned_col.contains("hhhhh"));
        assert!(!cleaned_col.contains("00000"));
        assert!(!cleaned_col.contains("ののの"));

        // Эмоциональные крики и нормальные реплики не должны портиться
        assert_eq!(sanitize_nar_stutter("おおおおぉ!!"), "おおおおぉ!!");
        assert_eq!(
            sanitize_nar_stutter("フリーレン僕は君を永遠に愛そうと誓った"),
            "フリーレン僕は君を永遠に愛そうと誓った"
        );

        // 2. Дубли на стыке соседних рамок (стр. 009 и стр. 020)
        let mut blocks = vec![
            miko_core::TextBlock {
                id: 1,
                bbox: [200, 100, 260, 280],
                original_text: "誰がお兄さんだ?".into(),
                ..Default::default()
            },
            miko_core::TextBlock {
                id: 2,
                bbox: [110, 95, 212, 310],
                original_text: "さんだ?私からすればお前らまだ子供じゃん".into(),
                ..Default::default()
            },
            miko_core::TextBlock {
                id: 3,
                bbox: [500, 80, 610, 320],
                original_text: "とても似合っていますよ!う上かう".into(),
                ..Default::default()
            },
            miko_core::TextBlock {
                id: 4,
                bbox: [390, 85, 508, 330],
                original_text: "すよ!お店から制服を借りてきてよかったです!".into(),
                ..Default::default()
            },
        ];
        dedup_adjacent_text_overlaps(&mut blocks);
        assert_eq!(blocks[0].original_text, "誰がお兄さんだ?");
        assert_eq!(blocks[1].original_text, "私からすればお前らまだ子供じゃん");
        assert_eq!(blocks[2].original_text, "とても似合っていますよ!");
        assert_eq!(
            blocks[3].original_text,
            "お店から制服を借りてきてよかったです!"
        );
    }

    #[test]
    fn test_drawn_sfx_and_pure_sigh_detection() {
        for sfx in [
            "ちゅるるるる～っ♡♡",
            "ちゅちる",
            "じゅぽじゅぽ",
            "ぐちゅっ",
            "びくびくっ",
            "どぴゅっ♥",
            "ドクン",
            "ちゅっ♡",
        ] {
            assert!(
                is_drawn_sfx_text(sfx),
                "expected '{sfx}' to be detected as drawn SFX"
            );
        }

        for dlg in [
            "イクッ!!",
            "またイっちゃう!!",
            "すき",
            "好き",
            "だめっ",
            "ダメ!",
            "やめて",
            "いや",
            "もっと♥",
            "は?",
            "へ?",
            "ええ?",
            "ふう…",
            "はぁ…",
        ] {
            assert!(
                !is_drawn_sfx_text(dlg),
                "dialogue or bubble sigh '{dlg}' must NOT be misclassified as drawn SFX"
            );
        }

        for sigh in ["はぁ…", "ふう…", "んんっ", "あっ", "あん…", "ひゃっ"] {
            assert!(
                is_pure_sigh_text(sigh),
                "expected '{sigh}' to be detected as pure sigh/moan"
            );
        }
        assert!(!is_pure_sigh_text("は?"));
        assert!(!is_pure_sigh_text("イクッ!!"));
        assert!(!is_pure_sigh_text("ほほう〜絶頂しましたね"));

        // Озвученные звуки/стоны в закрытом речевом баббле (84x355) НЕ должны отсеиваться skip_sfx,
        // а на фоне без рамки — должны отсеиваться.
        let narrow_bubble = [10, 10, 94, 365];
        for vocal in ["んちゅるうぅ〜っ…!!", "んぢゅるぅう〜〜っ……!!"] {
            assert!(
                !should_skip_sfx_block(vocal, narrow_bubble, false, true, 0.85),
                "vocalized sound '{vocal}' inside enclosed speech bubble must be preserved"
            );
            assert!(
                should_skip_sfx_block(vocal, narrow_bubble, true, false, 0.85),
                "unframed drawn SFX '{vocal}' outside bubble should still be skipped"
            );
        }
    }

    #[test]
    fn test_diagram_censor_box_and_framed_katakana_name_preserved() {
        // Прямоугольная ячейка схемы 76x46 с чёрной рамкой, цензурным квадратом 20x20 и штрихами иероглифа
        let mut box_img = RgbImage::from_pixel(110, 80, Rgb([255, 255, 255]));
        let (bx1, by1, bx2, by2) = (17u32, 17u32, 93u32, 63u32);
        for y in by1..by2 {
            for x in bx1..bx2 {
                let border = x <= bx1 + 1 || x >= bx2 - 2 || y <= by1 + 1 || y >= by2 - 2;
                if border {
                    box_img.put_pixel(x, y, Rgb([12, 12, 12]));
                }
            }
        }
        // Чёрный квадрат цензуры 20x20 (■) внутри ячейки
        for y in (by1 + 12)..(by1 + 32) {
            for x in (bx1 + 14)..(bx1 + 34) {
                box_img.put_pixel(x, y, Rgb([10, 10, 10]));
            }
        }
        // Несколько штрихов кандзи рядом с квадратом
        for y in (by1 + 14)..(by1 + 30) {
            box_img.put_pixel(bx1 + 44, y, Rgb([15, 15, 15]));
            box_img.put_pixel(bx1 + 52, y, Rgb([15, 15, 15]));
        }
        assert!(
            verify_closed_bubble_cavity(&box_img, [bx1 as i32, by1 as i32, bx2 as i32, by2 as i32]),
            "closed diagram box with black censor square must pass cavity check"
        );

        let box_rect = [bx1 as i32, by1 as i32, bx2 as i32, by2 as i32];
        for label in ["■郎", "ミク"] {
            assert!(
                classify_filter_reason(label, false, "dialogue_only", 2, 0.45, true).is_none(),
                "framed label '{label}' must pass dialogue_only filter"
            );
            assert!(
                !should_skip_sfx_block(label, box_rect, false, true, 0.45),
                "framed label '{label}' must not be skipped as drawn SFX"
            );
        }

        // Реальные пропорции стр. #151: ячейка 68x47 с цензурным квадратом 31x31 слева + иероглиф справа
        let mut real_box = RgbImage::from_pixel(140, 110, Rgb([255, 255, 255]));
        let (rx1, ry1, rx2, ry2) = (30u32, 30u32, 98u32, 77u32);
        for y in ry1..ry2 {
            for x in rx1..rx2 {
                if x <= rx1 + 1 || x >= rx2 - 2 || y <= ry1 + 1 || y >= ry2 - 2 {
                    real_box.put_pixel(x, y, Rgb([10, 10, 10]));
                }
            }
        }
        // Чёрный квадрат 31x31 слева
        for y in (ry1 + 8)..(ry1 + 39) {
            for x in (rx1 + 5)..(rx1 + 36) {
                real_box.put_pixel(x, y, Rgb([8, 8, 8]));
            }
        }
        // Штрихи иероглифа справа
        for y in (ry1 + 10)..(ry1 + 36) {
            real_box.put_pixel(rx1 + 48, y, Rgb([15, 15, 15]));
            real_box.put_pixel(rx1 + 56, y, Rgb([15, 15, 15]));
        }
        assert!(
            verify_closed_bubble_cavity(
                &real_box,
                [rx1 as i32, ry1 as i32, rx2 as i32, ry2 as i32]
            ),
            "68x47 diagram cell with 31x31 censor square must pass cavity check"
        );
        let found = find_enclosing_diagram_box(
            &real_box,
            [
                (rx1 + 38) as i32,
                (ry1 + 6) as i32,
                (rx2 - 4) as i32,
                (ry2 - 6) as i32,
            ],
        )
        .expect("right-half kanji sub-box must expand to enclosing 68x47 frame");
        assert!((found[0] - rx1 as i32).abs() <= 2 && (found[2] - rx2 as i32).abs() <= 2);
        assert!((found[1] - ry1 as i32).abs() <= 2 && (found[3] - ry2 as i32).abs() <= 2);

        // Имитация лица (`112.webp #7`): плотные волосы сверху и по половине боков, но > 18% светлого периметра протекает наружу
        let mut leaky_face = RgbImage::from_pixel(150, 170, Rgb([252, 252, 252]));
        for y in 20..30 {
            for x in 20..135 {
                leaky_face.put_pixel(x, y, Rgb([12, 12, 12]));
            }
        }
        for y in 20..95 {
            for x in 20..24 {
                leaky_face.put_pixel(x, y, Rgb([12, 12, 12]));
            }
            for x in 131..135 {
                leaky_face.put_pixel(x, y, Rgb([12, 12, 12]));
            }
        }
        assert!(
            !verify_closed_bubble_cavity(&leaky_face, [20, 20, 135, 158]),
            "open face cavity leaking >18% of light perimeter must NOT pass"
        );
    }

    #[test]
    fn test_polygon_masked_ocr_crop_excludes_sibling_bubble_bleed_for_light_and_dark_bubbles() {
        // Имитация сдвоенного баббла (`28.webp #4/#5`):
        // левая доля: полигон x=10..150, собственный текст x=90..115;
        // правая доля: текст x=165..195, но прямоугольник левой доли `bbox` заходит до x=200!
        let mut img = RgbImage::from_pixel(240, 220, Rgb([255, 255, 255]));
        for y in 40..170 {
            for x in 90..115 {
                img.put_pixel(x, y, Rgb([15, 15, 15]));
            }
            for x in 165..195 {
                img.put_pixel(x, y, Rgb([15, 15, 15]));
            }
        }
        let left_poly = vec![[10, 20], [150, 20], [150, 200], [10, 200]];
        let overlapping_bbox = [10, 20, 200, 200];

        let masked_tb = compute_tight_ink_bbox_masked(&img, overlapping_bbox, &left_poly)
            .expect("must find ink inside left polygon");
        assert!(
            masked_tb[2] <= 125,
            "masked tight text_bbox must NOT include right sibling ink at x=165..195, got {:?}",
            masked_tb
        );
        assert!(
            masked_tb[0] >= 80 && masked_tb[0] <= 95,
            "masked tight text_bbox must preserve left ink at x=90..115, got {:?}",
            masked_tb
        );

        let crop = crop_bubble_for_ocr(&img, overlapping_bbox, 8, Some(&left_poly));
        let mut right_bleed_dark = 0usize;
        for y in 40..170 {
            for x in 165..195 {
                let cx = (x - (overlapping_bbox[0] - 8).max(0)) as u32;
                let cy = (y - (overlapping_bbox[1] - 8).max(0)) as u32;
                if crop.get_pixel(cx, cy)[0] < 120 {
                    right_bleed_dark += 1;
                }
            }
        }
        assert_eq!(
            right_bleed_dark, 0,
            "sibling bubble ink outside polygon must be masked to white background"
        );

        // Инвертированный чёрный баббл с белым текстом: снаружи полигона заливается чёрным фоном
        let mut dark_img = RgbImage::from_pixel(240, 220, Rgb([12, 12, 12]));
        for y in 40..170 {
            for x in 90..115 {
                dark_img.put_pixel(x, y, Rgb([248, 248, 248]));
            }
            for x in 165..195 {
                dark_img.put_pixel(x, y, Rgb([248, 248, 248]));
            }
        }
        let dark_crop = crop_bubble_for_ocr(&dark_img, overlapping_bbox, 0, Some(&left_poly));
        let px_out = dark_crop.get_pixel(170, 100);
        assert!(
            px_out[0] < 40,
            "dark inverted bubble must mask outside polygon with dark background, got {:?}",
            px_out
        );
    }

    #[test]
    fn ma12_1_pre_filter_candidates_separated_without_altering_dialogue_blocks() {
        let dialogue = BubbleDetection {
            bbox: [40, 40, 180, 180],
            text_bbox: Some([55, 55, 165, 165]),
            bubble_polygon: Some(vec![[40, 40], [180, 40], [180, 180], [40, 180]]),
            confidence: 0.92,
            is_free_text: false,
            has_enclosing_frame: true,
            confirmed_by_two_detectors: true,
        };
        let large_sfx = BubbleDetection {
            bbox: [220, 120, 380, 340],
            text_bbox: None,
            bubble_polygon: None,
            confidence: 0.85,
            is_free_text: true,
            has_enclosing_frame: false,
            confirmed_by_two_detectors: false,
        };
        let free_note = BubbleDetection {
            bbox: [60, 260, 150, 310],
            text_bbox: None,
            bubble_polygon: None,
            confidence: 0.72,
            is_free_text: true,
            has_enclosing_frame: false,
            confirmed_by_two_detectors: false,
        };
        let opts = OcrOptions {
            detect_free_text: false,
            text_filter_mode: "dialogue_only".to_string(),
            min_text_length: 1,
            conf_threshold: 0.35,
            rtl: true,
            skip_sfx: true,
            skip_sighs: true,
        };
        let (blocks, cands) = separate_candidates_before_filter(
            &[
                (dialogue, "おはようございます".to_string()),
                (large_sfx, "ドクンッ".to_string()),
                (free_note, "看板".to_string()),
            ],
            500,
            600,
            &opts,
        );
        assert_eq!(blocks.len(), 1, "only confirmed dialogue stays in blocks");
        assert_eq!(blocks[0].original_text, "おはようございます");
        assert!(
            cands.iter().any(|c| c.kind == OcrCandidateKind::LargeSfx
                && c.ocr_text == "ドクンッ"
                && c.sfx_protect_suggested),
            "large SFX must be captured before skip_sfx removes it: {cands:?}"
        );
        let redraw_cands = ocr_candidates_to_redraw(&cands, 500, 600);
        let excls = miko_core::suggested_sfx_exclusions(&redraw_cands, true);
        assert_eq!(excls.len(), 1);
        assert_eq!(excls[0].rect, [220, 120, 380, 340]);
    }
}
