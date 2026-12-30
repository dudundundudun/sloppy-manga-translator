pub mod cache;
pub mod censor_seg;
pub mod cv;
pub mod disk_cache;
pub mod engine;
pub mod lama;
pub mod segmenter;
pub mod smart;
pub mod upscale;

pub use cache::{
    compute_clean_state_hash, compute_clean_state_hash_opts, compute_clean_state_hash_v2,
};
pub use censor_seg::{cluster_nearby_censor_regions, CensorSegDetector, CensorSegRegion};
pub use cv::{
    blend_candidate_strict_a, compute_rgb_median_and_std, connected_components,
    detect_interior_holes, detect_visual_candidates, dilate_ellipse, distance_transform_l2,
    draw_circle, draw_polyline, erode_ellipse, estimate_rect_art_class_hint, fill_polygon,
    hermite_wall_bridge, inpaint_laplace_sor, otsu_threshold, rasterize_explicit_mask_a,
    rasterize_redraw_mask_a, CcComponent, CcResult, RedrawMaskRaster,
};
pub use disk_cache::CleanDiskCache;
pub use engine::{
    preview_redraw_mask_a, CleanOptions, CleanPageResult, CleanTimings, CleanerError,
    RedrawCandidateRequest, RedrawCandidateResult, RedrawExecutor, RedrawMaskInput,
    RedrawMaskPreview, RedrawMethod, RedrawStrokeInput, RedrawTransform, RustCleanerEngine,
    CLEAN_ALGO_VERSION,
};
pub use lama::AnimeLamaInpainter;
pub use segmenter::NeuralStrokeSegmenter;
pub use smart::{
    analyze_art_ring, choose_smart_auto_profile, compute_r035_metrics, method_label_ru,
    run_smart_inpaint, ArtClass, ArtRingAnalysis, LocalMethodProfile, R035Metrics,
    SmartAutoDecision, SmartMode,
};
pub use upscale::{
    measure_edge_sharpness, resolve_and_validate_upscale_dims, upscale_image_tiled, UpscaleConfig,
    UpscaleError, UpscaleMetrics, UpscaleMode, UpscaleResult, DEFAULT_TILE_OVERLAP,
    DEFAULT_TILE_SIZE, MAX_UPSCALE_OUTPUT_DIM, MAX_UPSCALE_OUTPUT_PIXELS,
    MAX_UPSCALE_SOURCE_PIXELS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use miko_core::TextBlock;

    #[test]
    fn test_otsu_cc_dt_and_hermite() {
        let mut gray = vec![245u8; 64];
        for y in 2..6 {
            for x in 2..6 {
                gray[y * 8 + x] = 20;
            }
        }
        let thr = otsu_threshold(&gray);
        assert!(thr > 40 && thr < 230, "unexpected otsu threshold: {thr}");

        let bin: Vec<u8> = gray
            .iter()
            .map(|&p| if p < thr { 255 } else { 0 })
            .collect();
        let cc = connected_components(&bin, 8, 8);
        assert_eq!(cc.stats.len(), 1);
        assert_eq!(cc.stats[0].area, 16);

        let dt = distance_transform_l2(&bin, 8, 8);
        let center_dt = dt[4 * 8 + 4];
        assert!((1.9..=2.5).contains(&center_dt), "center_dt={center_dt}");

        let pts = hermite_wall_bridge([0.0, 0.0], [1.0, 0.0], [10.0, 0.0], [1.0, 0.0], 11);
        assert_eq!(pts.len(), 11);
        assert_eq!(pts[0], [0, 0]);
        assert_eq!(pts[10], [10, 0]);
    }

    #[test]
    fn test_clean_hash_invariant_to_bbox_drag() {
        let b1 = TextBlock {
            id: 1,
            bbox: [20, 20, 100, 100],
            clean_bbox: Some([20, 20, 100, 100]),
            text_bbox: Some([12, 30, 90, 90]),
            bubble_polygon: Some(vec![[20, 20], [100, 20], [100, 100], [20, 100]]),
            original_text: "テスト".into(),
            translated_text: "Тест".into(),
            ..Default::default()
        };
        let b2 = TextBlock {
            bbox: [45, 55, 125, 135],
            bbox_modified: true,
            ..b1.clone()
        };
        let h1 = compute_clean_state_hash(&[b1], "p1.webp", 100, 9, "anime_lama_sota", "ultra");
        let h2 = compute_clean_state_hash(&[b2], "p1.webp", 100, 9, "anime_lama_sota", "ultra");
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_polygon_raster_and_euclidean_morphology() {
        let poly = vec![[10, 10], [40, 10], [40, 30], [10, 30]];
        let mask = fill_polygon(&poly, 60, 50);
        assert_eq!(mask[20 * 60 + 25], 255);
        assert_eq!(mask[5 * 60 + 25], 0);

        let eroded = erode_ellipse(&mask, 60, 50, 3);
        assert_eq!(eroded[11 * 60 + 25], 0);
        assert_eq!(eroded[20 * 60 + 25], 255);

        let dilated = dilate_ellipse(&eroded, 60, 50, 3);
        assert!(dilated[12 * 60 + 25] == 255);
        assert_eq!(dilated[2 * 60 + 25], 0);
    }

    #[test]
    fn test_laplace_sor_smooth_gradient() {
        let (w, h) = (40usize, 40usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let v = (140 + y * 2).min(255) as u8;
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = v;
                rgb[idx + 1] = v;
                rgb[idx + 2] = v;
            }
        }
        let mut mask = vec![0u8; w * h];
        for y in 15..25 {
            for x in 15..25 {
                let i = y * w + x;
                mask[i] = 255;
                rgb[i * 3] = 10;
                rgb[i * 3 + 1] = 10;
                rgb[i * 3 + 2] = 10;
            }
        }
        inpaint_laplace_sor(&mut rgb, &mask, w, h, 200, 1.75);
        for y in 15..25 {
            let expected = (140 + y * 2) as i32;
            for x in 15..25 {
                let got = rgb[(y * w + x) * 3] as i32;
                assert!(
                    (got - expected).abs() <= 4,
                    "gradient mismatch at ({x},{y}): got={got}, expected={expected}"
                );
            }
        }
        // Пиксель вне маски остался нетронутым
        assert_eq!(rgb[(5 * w + 5) * 3], 150);
    }

    #[test]
    fn test_tract_a_mask_dilate_and_colored_ink() {
        let mut img = image::RgbImage::from_pixel(120, 120, image::Rgb([30, 30, 30]));
        // Рисуем белый баббл [20..100, 20..100] с тёмной рамкой 3px и цветным (красным) текстом внутри
        for y in 20..100 {
            for x in 20..100 {
                let on_border = !(23..97).contains(&x) || !(23..97).contains(&y);
                let px = if on_border {
                    image::Rgb([15, 15, 15])
                } else {
                    image::Rgb([250, 250, 250])
                };
                img.put_pixel(x, y, px);
            }
        }
        for y in 52..68 {
            for x in 46..74 {
                if (x + y) % 3 == 0 {
                    img.put_pixel(x, y, image::Rgb([210, 45, 55]));
                }
            }
        }

        let base_block = TextBlock {
            id: 1,
            bbox: [20, 20, 100, 100],
            bubble_polygon: Some(vec![[20, 20], [100, 20], [100, 100], [20, 100]]),
            original_text: "テスト".into(),
            ..Default::default()
        };
        let mut b_small = base_block.clone();
        b_small.mask_dilate = Some(2);
        let mut b_large = base_block.clone();
        b_large.mask_dilate = Some(14);

        let mut engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_dil"));
        let opts = CleanOptions {
            use_neural_segmenter: false,
            use_cache: false,
            ..Default::default()
        };
        let m_small = engine.build_text_mask(&img, &[b_small], None, &opts);
        let m_large = engine.build_text_mask(&img, &[b_large], None, &opts);
        let c_small: usize = m_small.iter().filter(|&&v| v > 0).count();
        let c_large: usize = m_large.iter().filter(|&&v| v > 0).count();
        assert!(
            c_small > 40 && c_large > c_small,
            "small={c_small} large={c_large}"
        );

        let cleaned = engine.clean_image_with_neural_mask(&img, &[base_block], None, &opts);
        // Красный текст внутри стёрт в белый, рамка баббла [21, 50] сохранена тёмной!
        assert!(cleaned.cleaned.get_pixel(57, 60)[0] > 235);
        assert!(cleaned.cleaned.get_pixel(21, 50)[0] < 40);
    }

    #[test]
    fn test_chibi_art_protection_with_neural_mask() {
        let mut img = image::RgbImage::from_pixel(140, 140, image::Rgb([252, 252, 252]));
        // Большой плотный тёмный чиби-рисунок 26x26 (area=676, max_dt >= 13) и мелкий штрих текста
        for y in 40..66 {
            for x in 35..61 {
                img.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        for y in 85..100 {
            for x in 55..85 {
                if x % 4 == 0 {
                    img.put_pixel(x, y, image::Rgb([20, 20, 20]));
                }
            }
        }

        let mut neural = vec![0u8; 140 * 140];
        // Нейросеть подтверждает только нижнюю область текста, но НЕ чиби-рисунок!
        for y in 85..100 {
            for x in 55..85 {
                neural[y * 140 + x] = 220;
            }
        }

        let blk = TextBlock {
            id: 1,
            bbox: [15, 15, 125, 125],
            bubble_polygon: Some(vec![[15, 15], [125, 15], [125, 125], [15, 125]]),
            original_text: "あ".into(),
            ..Default::default()
        };
        let engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_chibi"));
        let opts = CleanOptions::default();
        let mask = engine.build_text_mask(&img, &[blk], Some(&neural), &opts);

        assert_eq!(
            mask[52 * 140 + 48],
            0,
            "chibi blob center must be protected!"
        );
        assert_eq!(mask[92 * 140 + 60], 255, "text stroke must be masked!");
    }

    #[test]
    fn test_zero_bleed_and_hermite_wall_bridge() {
        // Тёмный внешний фон [25, 25, 35], белый баббл [30..90, 30..90] с тёмной стенкой [20, 20, 20],
        // и нависающий чёрный штрих, перерезающий правую стенку x=90 наружу до x=106.
        let mut img = image::RgbImage::from_pixel(120, 120, image::Rgb([25, 25, 35]));
        for y in 30..91 {
            for x in 30..91 {
                let wall = x <= 32 || x >= 88 || y <= 32 || y >= 88;
                img.put_pixel(
                    x,
                    y,
                    if wall {
                        image::Rgb([18, 18, 18])
                    } else {
                        image::Rgb([250, 250, 250])
                    },
                );
            }
        }
        // Нависающий штрих внутри+через стенку+снаружи [75..105, 58..63]
        for y in 58..63 {
            for x in 75..106 {
                img.put_pixel(x, y, image::Rgb([240, 40, 40]));
            }
        }

        let blk = TextBlock {
            id: 1,
            bbox: [30, 30, 110, 90],
            clean_bbox: Some([30, 30, 90, 90]),
            text_bbox: Some([45, 55, 108, 66]),
            bubble_polygon: Some(vec![[30, 30], [90, 30], [90, 90], [30, 90]]),
            original_text: "ドン!".into(),
            ..Default::default()
        };
        let mut engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_zb"));
        let opts = CleanOptions {
            use_neural_segmenter: false,
            use_cache: false,
            ..Default::default()
        };
        let res = engine.clean_image_with_neural_mask(&img, &[blk], None, &opts);

        // 1. Внутри зачищено в белый
        assert!(res.cleaned.get_pixel(78, 60)[0] > 230);
        // 2. Снаружи у x=102 фон тёмный (белый не вытек из баббла!)
        let ext = res.cleaned.get_pixel(102, 60);
        assert!(
            ext[0] < 70 && ext[2] < 80,
            "white bleed detected outside: {:?}",
            ext
        );
        // 3. Разорванная правая стенка x=89..90 замкнута тёмным контуром!
        let wall_mid = res.cleaned.get_pixel(90, 60);
        assert!(
            wall_mid[0] < 90,
            "hermite wall bridge did not close wall: {:?}",
            wall_mid
        );
    }

    #[test]
    fn test_clean_disk_cache_lossless_webp_roundtrip() {
        let dir = std::env::temp_dir().join(format!("miko_webp_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut cache = CleanDiskCache::new(dir.clone(), 4, 2);
        let mut img = image::RgbImage::new(32, 24);
        for y in 0..24 {
            for x in 0..32 {
                img.put_pixel(
                    x,
                    y,
                    image::Rgb([(x * 7) as u8, (y * 9) as u8, ((x + y) * 3) as u8]),
                );
            }
        }
        cache.put("key_one", &img).expect("put webp 1");
        cache.clear_ram();
        let loaded = cache.get("key_one").expect("get webp 1 from disk");
        assert_eq!(
            loaded.as_raw(),
            img.as_raw(),
            "WebP must be bit-exact lossless!"
        );

        std::thread::sleep(std::time::Duration::from_millis(20));
        cache.put("key_two", &img).expect("put webp 2");
        std::thread::sleep(std::time::Duration::from_millis(20));
        cache
            .put("key_three", &img)
            .expect("put webp 3 triggers prune max_disk=2");

        let count_webp = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("webp"))
            .count();
        assert_eq!(count_webp, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_truncated_tall_bubble_polygon_cleans_tail_without_erasing_wall() {
        // Регрессия 002.webp: высокий баббл [20..80, 10..230] с чёрной рамкой,
        // где полигон от YOLO26s-seg обрезан на y=150, а текст `ああ!!` доходит до y=215!
        let mut img = image::RgbImage::from_pixel(100, 250, image::Rgb([110, 110, 115]));
        for y in 10..231 {
            for x in 20..81 {
                let wall = x <= 22 || x >= 78 || y <= 12 || y >= 228;
                img.put_pixel(
                    x,
                    y,
                    if wall {
                        image::Rgb([12, 12, 12])
                    } else {
                        image::Rgb([255, 255, 255])
                    },
                );
            }
        }
        // Текст в верхней части (внутри обрезанного полигона) и хвост `ああ!!` внизу (y=185..212)
        for &(y0, y1) in &[(45u32, 80u32), (185u32, 212u32)] {
            for y in y0..y1 {
                for x in 42..58 {
                    if (x + y) % 2 == 0 {
                        img.put_pixel(x, y, image::Rgb([15, 15, 15]));
                    }
                }
            }
        }

        let blk = TextBlock {
            id: 1,
            bbox: [20, 10, 80, 230],
            clean_bbox: Some([20, 10, 80, 230]),
            text_bbox: Some([40, 40, 60, 215]),
            // Обрезанный полигон (заканчивается на y=150 вместо 230!)
            bubble_polygon: Some(vec![[22, 12], [78, 12], [78, 150], [22, 150]]),
            original_text: "孫ができたーああ!!".into(),
            translated_text: "У Маго будет ребёнок!".into(),
            ..Default::default()
        };

        let mut engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_tall"));
        let opts = CleanOptions {
            use_neural_segmenter: false,
            use_cache: false,
            ..Default::default()
        };
        let res = engine.clean_image_with_neural_mask(&img, &[blk], None, &opts);

        // Нижний хвост `ああ!!` на y=198 полностью очищен в чисто белый [255, 255, 255]!
        let tail_px = res.cleaned.get_pixel(50, 198);
        assert!(
            tail_px[0] >= 250 && tail_px[1] >= 250,
            "tail characters left uncleaned: {:?}",
            tail_px
        );
        // Нижняя чёрная рамка баббла y=229 осталась нетронутой!
        assert!(res.cleaned.get_pixel(50, 229)[0] < 30);
    }

    #[test]
    fn test_oversized_shared_polygon_clips_to_clean_bbox_without_hair_blur() {
        // Регрессия 005.webp: общий полигон охватывает y=10..230, включая чёрные волосы на y=105..145,
        // но текущий блок имеет clean_bbox [20, 10, 90, 95]. Волосы и рамка на y=120 не должны стираться!
        let mut img = image::RgbImage::from_pixel(120, 240, image::Rgb([255, 255, 255]));
        // Чёрные волосы / рамка панели между бабблами на y=105..145
        for y in 105..145 {
            for x in 20..90 {
                img.put_pixel(x, y, image::Rgb([18, 18, 20]));
            }
        }
        // Текст внутри верхнего баббла y=40..70
        for y in 40..70 {
            for x in 45..65 {
                if x % 3 == 0 {
                    img.put_pixel(x, y, image::Rgb([15, 15, 15]));
                }
            }
        }

        let blk = TextBlock {
            id: 2,
            bbox: [20, 10, 90, 95],
            clean_bbox: Some([20, 10, 90, 95]),
            text_bbox: Some([42, 38, 68, 72]),
            bubble_polygon: Some(vec![[20, 10], [90, 10], [90, 230], [20, 230]]),
            original_text: "テスト".into(),
            translated_text: "Test".into(),
            ..Default::default()
        };

        let mut engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_noblur"));
        let opts = CleanOptions {
            use_neural_segmenter: false,
            use_cache: false,
            ..Default::default()
        };
        let res = engine.clean_image_with_neural_mask(&img, &[blk], None, &opts);

        // Текст в верхнем баббле чисто белый без серого блюра
        assert_eq!(res.cleaned.get_pixel(48, 55)[0], 255);
        // Чёрные волосы / рамка на y=125 побайтово целы!
        assert_eq!(res.cleaned.get_pixel(55, 125)[0], 18);
    }

    #[test]
    fn test_double_bubble_v_notch_wall_preserved_and_zero_grey_blur() {
        // Регрессия 011.webp (#3/#4) + 005.webp (#3):
        // Горизонтально сдвоенный баббл с чёрной верхней галочкой-седловиной (V-notch) и серым скринтоном снаружи,
        // где грубый полигон YOLO26s-seg натянут прямой линией поверх седловины!
        let mut img = image::RgbImage::from_pixel(160, 140, image::Rgb([195, 195, 200]));
        for y in 20..120 {
            for x in 20..140 {
                // Вдавленная сверху и снизу седловина на x=72..88
                let notch_depth = if (72..=88).contains(&x) {
                    18 - ((x as i32 - 80).abs() * 2).min(18)
                } else {
                    0
                };
                let top_wall = 20 + notch_depth as u32;
                let bot_wall = 120 - notch_depth as u32;
                if y < top_wall || y > bot_wall {
                    continue;
                }
                let is_wall = x <= 22 || x >= 138 || y <= top_wall + 2 || y >= bot_wall - 2;
                img.put_pixel(
                    x,
                    y,
                    if is_wall {
                        image::Rgb([12, 12, 12])
                    } else {
                        image::Rgb([255, 255, 255])
                    },
                );
            }
        }
        // Текст внутри правого купола [95..125, 45..95]
        for y in 45..95 {
            for x in 95..125 {
                if (x + y) % 3 == 0 {
                    img.put_pixel(x, y, image::Rgb([15, 15, 15]));
                }
            }
        }

        let blk = TextBlock {
            id: 3,
            bbox: [78, 18, 142, 122],
            clean_bbox: Some([78, 18, 142, 122]),
            text_bbox: Some([80, 22, 136, 115]),
            // Общий грубый полигон охватывает ОБА купола и натянут прямой линией поверх верхней и нижней V-седловины!
            bubble_polygon: Some(vec![[20, 20], [140, 20], [140, 120], [20, 120]]),
            original_text: "テスト".into(),
            translated_text: "Test".into(),
            ..Default::default()
        };

        let mut engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_vnotch"));
        let opts = CleanOptions {
            use_neural_segmenter: false,
            use_cache: false,
            ..Default::default()
        };
        let res = engine.clean_image_with_neural_mask(&img, &[blk], None, &opts);

        // 1. Внутри купола чисто белый [255, 255, 255] без серого блюра!
        assert_eq!(res.cleaned.get_pixel(105, 65)[0], 255);
        // 2. Чёрная стенка в седловине (x=80, y=39) сохранена нетронутой!
        assert!(
            res.cleaned.get_pixel(80, 39)[0] < 30,
            "upper V-notch outline was erased: {:?}",
            res.cleaned.get_pixel(80, 39)
        );
        // 3. Внешний скринтон в седловине (x=80, y=26) не залит белым!
        assert_eq!(res.cleaned.get_pixel(80, 26)[0], 195);
    }

    #[test]
    fn test_draw_circle_negative_and_extreme_coords_never_panic() {
        // Точное воспроизведение паники на 048-й странице:
        // кроп 103x233 (len = 23999), cx = -3, cy = 51, radius = 1 -> раньше x1 = (-1) as usize = usize::MAX!
        let (w, h) = (103usize, 233usize);
        let mut mask = vec![0u8; w * h];
        draw_circle(&mut mask, w, h, -3, 51, 1, 255);
        assert!(mask.iter().all(|&v| v == 0));

        // Проверка частичного захода с отрицательных координат и экстремальных i32
        draw_circle(&mut mask, w, h, -1, 10, 3, 255);
        assert_eq!(mask[10 * w], 255);
        draw_circle(&mut mask, w, h, 10, -1, 3, 255);
        assert_eq!(mask[10], 255);
        draw_circle(&mut mask, w, h, i32::MIN, i32::MAX, 50, 255);
        draw_polyline(
            &mut mask,
            w,
            h,
            &[[-15, -20], [5, 5], [w as i32 + 30, h as i32 + 40]],
            2,
            255,
        );
        assert_eq!(mask[5 * w + 5], 255);
    }

    #[test]
    fn test_tract_b_spiky_bubble_preserves_walls_no_white_square() {
        // Регрессия 013.webp #14 ("Eeeek!"): без полигона YOLO26s-seg шипастый белый баббл
        // поверх тёмного фона не должен закрашиваться белым квадратом поверх контура!
        let mut img = image::RgbImage::from_pixel(160, 160, image::Rgb([45, 45, 50]));
        for y in 30..130 {
            for x in 30..130 {
                let wall = x <= 32 || x >= 127 || y <= 32 || y >= 127;
                img.put_pixel(
                    x,
                    y,
                    if wall {
                        image::Rgb([15, 15, 15])
                    } else {
                        image::Rgb([252, 252, 252])
                    },
                );
            }
        }
        // Текст внутри шипастой полости (сплошной тёмный штрих 6×24 внутри белого баббла)
        for y in 68..92 {
            for x in 72..78 {
                img.put_pixel(x, y, image::Rgb([15, 15, 15]));
            }
        }
        // Грубая нейро-маска, накрывшая весь bbox (включая углы и рамку)
        let mut neural = vec![0u8; 160 * 160];
        for y in 26..134 {
            for x in 26..134 {
                neural[y * 160 + x] = 200;
            }
        }
        let blk = TextBlock {
            id: 14,
            bbox: [24, 24, 136, 136],
            clean_bbox: Some([24, 24, 136, 136]),
            bubble_polygon: None,
            is_free_text: false,
            original_text: "ヒイイ".into(),
            translated_text: "Eeeek!".into(),
            ..Default::default()
        };
        let mut engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_spiky"));
        let opts = CleanOptions {
            use_cache: false,
            ..Default::default()
        };
        let res_cv =
            engine.clean_image_with_neural_mask(&img, std::slice::from_ref(&blk), None, &opts);
        assert!(
            res_cv.cleaned.get_pixel(75, 80)[0] >= 245,
            "CV path must clean solid stroke"
        );
        assert!(res_cv.cleaned.get_pixel(31, 80)[0] < 35);
        assert_eq!(res_cv.cleaned.get_pixel(26, 26), &image::Rgb([45, 45, 50]));

        let res = engine.clean_image_with_neural_mask(&img, &[blk], Some(&neural), &opts);
        // Внутри шипастого баббла сплошной штрих очищен до белого
        assert!(res.cleaned.get_pixel(75, 80)[0] >= 245);
        // Чёрная стенка баббла сохранена
        assert!(res.cleaned.get_pixel(31, 80)[0] < 35);
        // Тёмный фон снаружи баббла (внутри bbox!) остался побайтово нетронутым!
        assert_eq!(res.cleaned.get_pixel(26, 26), &image::Rgb([45, 45, 50]));
    }

    #[test]
    fn test_tract_a_neural_spillover_preserves_spiky_wall_and_panel_border() {
        // Регрессия 006.webp #2: нейро-маска выплеснулась за полигон на стенку и соседнюю тёмную рамку панели
        let mut img = image::RgbImage::from_pixel(160, 160, image::Rgb([245, 245, 245]));
        // Чёрная рамка панели слева x=16..20 и стенка баббла на x=30..32
        for y in 15..145 {
            for x in 16..21 {
                img.put_pixel(x, y, image::Rgb([15, 15, 15]));
            }
        }
        for y in 25..135 {
            for x in 30..130 {
                let wall = x <= 32 || x >= 127 || y <= 27 || y >= 132;
                img.put_pixel(
                    x,
                    y,
                    if wall {
                        image::Rgb([15, 15, 15])
                    } else {
                        image::Rgb([255, 255, 255])
                    },
                );
            }
        }
        // Текст внутри x=55..105
        for y in 60..95 {
            for x in 55..105 {
                if (x + y) % 3 == 0 {
                    img.put_pixel(x, y, image::Rgb([18, 18, 18]));
                }
            }
        }
        // Грубая нейро-маска, выплеснувшаяся до x=14 (на стенку и рамку панели)
        let mut neural = vec![0u8; 160 * 160];
        for y in 40..110 {
            for x in 14..115 {
                neural[y * 160 + x] = 170;
            }
        }
        let blk = TextBlock {
            id: 2,
            bbox: [28, 25, 132, 135],
            text_bbox: Some([18, 45, 110, 105]),
            bubble_polygon: Some(vec![[30, 25], [130, 25], [130, 135], [30, 135]]),
            original_text: "テスト".into(),
            translated_text: "Test".into(),
            ..Default::default()
        };
        let mut engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_spill"));
        let opts = CleanOptions {
            use_cache: false,
            ..Default::default()
        };
        let res = engine.clean_image_with_neural_mask(&img, &[blk], Some(&neural), &opts);
        // Стенка баббла на x=31 и рамка панели на x=18 остались чёрными!
        assert!(res.cleaned.get_pixel(31, 75)[0] < 35);
        assert!(res.cleaned.get_pixel(18, 75)[0] < 35);
    }

    #[test]
    fn test_free_text_screentone_white_halo_masking() {
        // Регрессия скриншота 4: тёмный текст с белой обводкой поверх тёмно-серого скринтона [85, 85, 90]
        let mut img = image::RgbImage::from_pixel(140, 140, image::Rgb([85, 85, 90]));
        // Белая обводка 3px вокруг чёрного вертикального штриха на x=66..74, y=45..95
        for y in 42..98 {
            for x in 63..77 {
                img.put_pixel(x, y, image::Rgb([252, 252, 252]));
            }
        }
        for y in 46..94 {
            for x in 67..73 {
                img.put_pixel(x, y, image::Rgb([15, 15, 18]));
            }
        }
        let blk = TextBlock {
            id: 5,
            bbox: [55, 35, 85, 105],
            clean_bbox: Some([55, 35, 85, 105]),
            bubble_polygon: None,
            is_free_text: true,
            original_text: "どうせ未来に帰るんだし".into(),
            translated_text: "Мы всё равно вернёмся…".into(),
            ..Default::default()
        };
        let engine = RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_halo"));
        let opts = CleanOptions {
            use_neural_segmenter: false,
            use_cache: false,
            ..Default::default()
        };
        let mask = engine.build_text_mask(&img, &[blk], None, &opts);
        // Покрыт и чёрный штрих, и белая обводка рядом, а серый скринтон сбоку не задет!
        assert_eq!(mask[70 * 140 + 70], 255, "dark stroke core must be masked");
        assert_eq!(
            mask[70 * 140 + 64],
            255,
            "white halo around stroke must be masked"
        );
        assert_eq!(
            mask[70 * 140 + 30],
            0,
            "surrounding screentone must stay clean"
        );
    }

    #[test]
    fn test_skip_untranslated_preserves_original_ink_and_updates_hash() {
        let mut img = image::RgbImage::from_pixel(120, 120, image::Rgb([252, 252, 252]));
        for y in 45..75 {
            for x in 45..75 {
                if (x + y) % 3 == 0 {
                    img.put_pixel(x, y, image::Rgb([18, 18, 18]));
                }
            }
        }
        let mut blk = TextBlock {
            id: 1,
            bbox: [20, 20, 100, 100],
            bubble_polygon: Some(vec![[20, 20], [100, 20], [100, 100], [20, 100]]),
            original_text: "テスト".into(),
            translated_text: String::new(),
            ..Default::default()
        };

        let mut engine =
            RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_skip_untr"));
        let res_skip = engine.clean_image_with_neural_mask(
            &img,
            std::slice::from_ref(&blk),
            None,
            &CleanOptions {
                use_neural_segmenter: false,
                use_cache: false,
                skip_untranslated: true,
                ..Default::default()
            },
        );
        assert_eq!(res_skip.blocks_cleaned, 0);
        // Оригинальные тёмные пиксели должны остаться нетронутыми!
        assert!(res_skip.cleaned.get_pixel(51, 51)[0] < 40);

        let res_clean = engine.clean_image_with_neural_mask(
            &img,
            std::slice::from_ref(&blk),
            None,
            &CleanOptions {
                use_neural_segmenter: false,
                use_cache: false,
                skip_untranslated: false,
                ..Default::default()
            },
        );
        assert_eq!(res_clean.blocks_cleaned, 1);
        assert!(res_clean.cleaned.get_pixel(51, 51)[0] > 235);

        let h_empty = compute_clean_state_hash_opts(
            std::slice::from_ref(&blk),
            "p1.webp",
            100,
            9,
            CLEAN_ALGO_VERSION,
            "balanced",
            true,
        );
        blk.translated_text = "Тест".into();
        let h_done = compute_clean_state_hash_opts(
            &[blk],
            "p1.webp",
            100,
            9,
            CLEAN_ALGO_VERSION,
            "balanced",
            true,
        );
        assert_ne!(h_empty, h_done);
    }

    #[test]
    fn test_cleaner_skips_unchanged_translation_to_preserve_original_signage() {
        let mut img = image::RgbImage::from_pixel(120, 120, image::Rgb([240, 240, 240]));
        for y in 40..80 {
            for x in 30..90 {
                img.put_pixel(x, y, image::Rgb([15, 15, 15]));
            }
        }
        let mut blk = TextBlock {
            id: 1,
            bbox: [20, 20, 100, 100],
            original_text: "Family Restaurant".into(),
            translated_text: "FAMILY RESTAURANT".into(),
            is_free_text: true,
            ..Default::default()
        };
        let mut engine =
            RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_t_unchanged_clean"));
        let res = engine.clean_image_with_neural_mask(
            &img,
            std::slice::from_ref(&blk),
            None,
            &CleanOptions {
                use_neural_segmenter: false,
                use_cache: false,
                skip_untranslated: true,
                ..Default::default()
            },
        );
        assert_eq!(res.blocks_cleaned, 0);
        assert_eq!(res.cleaned.get_pixel(60, 60), &image::Rgb([15, 15, 15]));

        let h_unchanged = compute_clean_state_hash_opts(
            std::slice::from_ref(&blk),
            "sign.png",
            100,
            9,
            CLEAN_ALGO_VERSION,
            "balanced",
            true,
        );
        let h_empty = compute_clean_state_hash_opts(
            &[],
            "sign.png",
            100,
            9,
            CLEAN_ALGO_VERSION,
            "balanced",
            true,
        );
        assert_eq!(
            h_unchanged, h_empty,
            "unchanged block must be excluded from clean hash"
        );
        blk.translated_text = "СЕМЕЙНЫЙ РЕСТОРАН".into();
        let h_translated = compute_clean_state_hash_opts(
            &[blk],
            "sign.png",
            100,
            9,
            CLEAN_ALGO_VERSION,
            "balanced",
            true,
        );
        assert_ne!(
            h_unchanged, h_translated,
            "editing an unchanged block must invalidate clean cache hash"
        );
    }

    #[test]
    fn ma11_2_rejects_empty_and_fully_erased_mask_a() {
        let img = image::RgbImage::from_pixel(96, 64, image::Rgb([240, 240, 240]));
        let sha = miko_core::compute_rgb_pixels_sha256(img.as_raw(), 96, 64);
        let dir = std::env::temp_dir().join(format!("miko_ma11_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut engine = RustCleanerEngine::new_cv_only(dir.clone());

        // 1. Нет мазков
        let err = engine
            .compute_redraw_candidate(
                &img,
                &RedrawCandidateRequest {
                    page: "01.png".into(),
                    page_revision: 1,
                    base_pixels_sha256: sha.clone(),
                    requested_rect: None,
                    mask_version: 1,
                    mask: RedrawMaskInput::Strokes(vec![]),
                    expand_px: 0,
                    context_pad_px: 32,
                    generator_dilate_px: 2,
                    feather_px: 2,
                    method: RedrawMethod::FastAuto,
                    variant_index: 0,
                    shrink_cuda_arena: false,
                    verified_profiles: vec![],
                    speculative_confirmed: false,
                },
            )
            .expect_err("empty strokes must be rejected");
        assert!(matches!(err, CleanerError::EmptyMask));

        // 2. Кисть полностью стёрта ластиком — даже с expand_px > 0 маска A должна быть пустой
        let erased_all = vec![
            RedrawStrokeInput {
                tool: "brush".into(),
                radius: 8,
                points: vec![[40, 32], [50, 32]],
            },
            RedrawStrokeInput {
                tool: "erase".into(),
                radius: 20,
                points: vec![[40, 32], [50, 32]],
            },
        ];
        let err2 = preview_redraw_mask_a(96, 64, &RedrawMaskInput::Strokes(erased_all), 6, None)
            .expect_err("fully erased mask must be rejected even with expand_px");
        assert!(matches!(err2, CleanerError::EmptyMask));

        // 3. Несовпадение base_pixels_sha256 отклоняется
        let err3 = engine
            .compute_redraw_candidate(
                &img,
                &RedrawCandidateRequest {
                    page: "01.png".into(),
                    page_revision: 1,
                    base_pixels_sha256: "0".repeat(64),
                    requested_rect: None,
                    mask_version: 2,
                    mask: RedrawMaskInput::Strokes(vec![RedrawStrokeInput {
                        tool: "brush".into(),
                        radius: 6,
                        points: vec![[30, 30]],
                    }]),
                    expand_px: 0,
                    context_pad_px: 32,
                    generator_dilate_px: 2,
                    feather_px: 2,
                    method: RedrawMethod::FastAuto,
                    variant_index: 0,
                    shrink_cuda_arena: false,
                    verified_profiles: vec![],
                    speculative_confirmed: false,
                },
            )
            .expect_err("base hash mismatch must fail");
        assert!(matches!(err3, CleanerError::InvalidInput(_)));
        assert!(
            !dir.exists(),
            "compute_redraw_candidate must not touch disk cache"
        );
    }

    #[test]
    fn ma11_2_grid_hole_and_thin_line_zero_changes_outside_a() {
        // Эталонная геометрия MA-00 grid/: 96×64, область [22,74)×[14,50), отверстие [46,50)×[18,26)
        let (w, h) = (96u32, 64u32);
        let mut base = image::RgbImage::from_pixel(w, h, image::Rgb([245, 245, 245]));
        // Тонкая горизонтальная линия y=37 (как в grid/)
        for x in 0..w {
            base.put_pixel(x, 37, image::Rgb([48, 48, 48]));
        }
        // Тёмный мусор/надпись внутри разрешённой области
        for y in 26..36 {
            for x in 26..42 {
                base.put_pixel(x, y, image::Rgb([15, 20, 25]));
            }
        }
        // Уникальный эталонный цвет в отверстии [46,50)×[18,26)
        for y in 18..26 {
            for x in 46..50 {
                base.put_pixel(x, y, image::Rgb([250, 120, 42]));
            }
        }
        let orig_bytes = base.as_raw().clone();
        let sha = miko_core::compute_rgb_pixels_sha256(base.as_raw(), w, h);

        let rw = 52usize;
        let rh = 36usize;
        let mut mask_a = vec![255u8; rw * rh];
        for y in 18..26 {
            for x in 46..50 {
                mask_a[(y - 14) * rw + (x - 22)] = 0;
            }
        }

        let dir = std::env::temp_dir().join(format!("miko_ma11_grid_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut engine = RustCleanerEngine::new_cv_only(dir.clone());

        // FastLama без ONNX обязан честно вернуть ошибку, а FastAuto — откат на CvLaplace
        assert!(engine
            .compute_redraw_candidate(
                &base,
                &RedrawCandidateRequest {
                    page: "grid.png".into(),
                    page_revision: 3,
                    base_pixels_sha256: sha.clone(),
                    requested_rect: Some([22, 14, 74, 50]),
                    mask_version: 1,
                    mask: RedrawMaskInput::ExplicitMask {
                        rect: [22, 14, 74, 50],
                        mask_a: mask_a.clone(),
                    },
                    expand_px: 4,
                    context_pad_px: 24,
                    generator_dilate_px: 2,
                    feather_px: 2,
                    method: RedrawMethod::FastLama,
                    variant_index: 0,
                    shrink_cuda_arena: false,
                    verified_profiles: vec![],
                    speculative_confirmed: false,
                },
            )
            .is_err());

        for vi in 0..4u8 {
            let res = engine
                .compute_redraw_candidate(
                    &base,
                    &RedrawCandidateRequest {
                        page: "grid.png".into(),
                        page_revision: 3,
                        base_pixels_sha256: sha.clone(),
                        requested_rect: None,
                        mask_version: 1,
                        mask: RedrawMaskInput::ExplicitMask {
                            rect: [22, 14, 74, 50],
                            mask_a: mask_a.clone(),
                        },
                        expand_px: 4,
                        context_pad_px: 24,
                        generator_dilate_px: 2,
                        feather_px: 2,
                        method: RedrawMethod::FastAuto,
                        variant_index: vi,
                        shrink_cuda_arena: false,
                        verified_profiles: vec![],
                        speculative_confirmed: false,
                    },
                )
                .expect("candidate must succeed");
            assert_eq!(res.executor, RedrawExecutor::CvLaplace);
            assert!(res.fallback_reason.is_some());
            assert_eq!(res.changed_outside_a, 0);
            assert_eq!(res.transform.page_width, w);
            assert_eq!(res.transform.page_height, h);
            assert_eq!(res.transform.visible_rect, res.rect);
            assert_eq!(
                res.transform.padding,
                [
                    res.rect[0] - res.transform.context_rect[0],
                    res.rect[1] - res.transform.context_rect[1],
                    res.transform.context_rect[2] - res.rect[2],
                    res.transform.context_rect[3] - res.rect[3],
                ]
            );

            // Проверяем, что отверстие [46,50)×[18,26) защищено даже при expand_px=4!
            let vw = (res.rect[2] - res.rect[0]) as usize;
            for py in 18..26i32 {
                for px in 46..50i32 {
                    let lx = (px - res.rect[0]) as usize;
                    let ly = (py - res.rect[1]) as usize;
                    let idx = ly * vw + lx;
                    assert_eq!(
                        res.mask_a[idx], 0,
                        "hole pixel ({px},{py}) leaked into mask A"
                    );
                    assert_eq!(
                        &res.patch_rgb[idx * 3..idx * 3 + 3],
                        &[250, 120, 42],
                        "hole pixel ({px},{py}) modified!"
                    );
                }
            }
            // Внутри A тёмное пятно (32, 30) реально очистилось к светлому фону
            let tx = (32 - res.rect[0]) as usize;
            let ty = (30 - res.rect[1]) as usize;
            let ti = (ty * vw + tx) * 3;
            assert!(
                res.patch_rgb[ti] > 170,
                "variant {vi} did not clean dark patch: {:?}",
                &res.patch_rgb[ti..ti + 3]
            );
        }

        // Основа не мутировала, дисковый кэш не создавался
        assert_eq!(base.as_raw(), &orig_bytes);
        assert!(!dir.exists());
    }

    #[test]
    fn ma11_2_four_corners_and_erased_hole_under_expand() {
        let (w, h) = (120u32, 90u32);
        let mut base = image::RgbImage::from_pixel(w, h, image::Rgb([230, 230, 230]));
        // Ставим тёмные метки в 4 углах страницы
        for &(cx, cy) in &[(0u32, 0u32), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
            for dy in 0..8u32 {
                for dx in 0..8u32 {
                    let px = if cx == 0 { dx } else { cx - dx };
                    let py = if cy == 0 { dy } else { cy - dy };
                    base.put_pixel(px, py, image::Rgb([15, 15, 15]));
                }
            }
        }
        let sha = miko_core::compute_rgb_pixels_sha256(base.as_raw(), w, h);
        let mut engine =
            RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_ma11_corners"));

        for &(cx, cy) in &[(2i32, 2i32), (117, 2), (2, 87), (117, 87)] {
            let res = engine
                .compute_redraw_candidate(
                    &base,
                    &RedrawCandidateRequest {
                        page: "corners.png".into(),
                        page_revision: 1,
                        base_pixels_sha256: sha.clone(),
                        requested_rect: None,
                        mask_version: 1,
                        mask: RedrawMaskInput::Strokes(vec![RedrawStrokeInput {
                            tool: "brush".into(),
                            radius: 9,
                            points: vec![[cx, cy]],
                        }]),
                        expand_px: 2,
                        context_pad_px: 32,
                        generator_dilate_px: 2,
                        feather_px: 3,
                        method: RedrawMethod::FastCv,
                        variant_index: 0,
                        shrink_cuda_arena: false,
                        verified_profiles: vec![],
                        speculative_confirmed: false,
                    },
                )
                .expect("corner redraw must succeed");
            assert_eq!(res.changed_outside_a, 0);
            // Пиксель самого угла страницы (на краю изображения) должен быть очищен, а не заглушён feathering'ом!
            let corner_x = if cx < 10 { 0i32 } else { w as i32 - 1 };
            let corner_y = if cy < 10 { 0i32 } else { h as i32 - 1 };
            let vw = (res.rect[2] - res.rect[0]) as usize;
            let lx = (corner_x - res.rect[0]) as usize;
            let ly = (corner_y - res.rect[1]) as usize;
            let idx = (ly * vw + lx) * 3;
            assert!(
                res.patch_rgb[idx] > 180,
                "corner ({corner_x},{corner_y}) was not cleaned cleanly: {:?}",
                &res.patch_rgb[idx..idx + 3]
            );
        }

        // Проверка защиты стёртого ластиком отверстия при expand_px > 0
        let preview = preview_redraw_mask_a(
            w,
            h,
            &RedrawMaskInput::Strokes(vec![
                RedrawStrokeInput {
                    tool: "brush".into(),
                    radius: 18,
                    points: vec![[60, 45]],
                },
                RedrawStrokeInput {
                    tool: "erase".into(),
                    radius: 6,
                    points: vec![[60, 45]],
                },
            ]),
            8,
            None,
        )
        .expect("donut preview");
        assert!(preview.has_holes);
        let vw = (preview.visible_rect[2] - preview.visible_rect[0]) as usize;
        let cx = (60 - preview.visible_rect[0]) as usize;
        let cy = (45 - preview.visible_rect[1]) as usize;
        assert_eq!(
            preview.mask_a[cy * vw + cx],
            0,
            "erased center must stay 0 even with expand_px=8"
        );
    }

    #[test]
    fn ma12_1_visual_candidates_true_positives_and_negative_controls() {
        // 1. Negative controls: panel frames (рамки), grid/plaid (клетка), hatching (штриховка), screentone (растр)
        // Panel frame
        let mut frame_img = image::RgbImage::from_pixel(320, 320, image::Rgb([252, 252, 252]));
        for x in 20..300 {
            for dy in 0..8 {
                frame_img.put_pixel(x, 20 + dy, image::Rgb([10, 10, 10]));
                frame_img.put_pixel(x, 292 + dy, image::Rgb([10, 10, 10]));
            }
        }
        for y in 20..300 {
            for dx in 0..8 {
                frame_img.put_pixel(20 + dx, y, image::Rgb([10, 10, 10]));
                frame_img.put_pixel(292 + dx, y, image::Rgb([10, 10, 10]));
            }
        }
        let c_frame = detect_visual_candidates(&frame_img, &[], &[]);
        assert!(
            c_frame.is_empty(),
            "panel frame must yield 0 false candidates, got: {c_frame:?}"
        );

        // Grid / plaid (клетка)
        let mut grid_img = image::RgbImage::from_pixel(240, 240, image::Rgb([246, 246, 246]));
        for y in 0..240u32 {
            for x in 0..240u32 {
                if x % 12 < 2 || y % 12 < 2 {
                    grid_img.put_pixel(x, y, image::Rgb([25, 25, 25]));
                }
            }
        }
        let c_grid = detect_visual_candidates(&grid_img, &[], &[]);
        assert!(
            c_grid.is_empty(),
            "grid/plaid must yield 0 false candidates, got: {c_grid:?}"
        );

        // Diagonal hatching (штриховка)
        let mut hatch_img = image::RgbImage::from_pixel(240, 240, image::Rgb([244, 244, 244]));
        for y in 0..240u32 {
            for x in 0..240u32 {
                if (x + y) % 6 < 2 {
                    hatch_img.put_pixel(x, y, image::Rgb([30, 30, 30]));
                }
            }
        }
        let c_hatch = detect_visual_candidates(&hatch_img, &[], &[]);
        assert!(
            c_hatch.is_empty(),
            "hatching must yield 0 false candidates, got: {c_hatch:?}"
        );

        // Halftone screentone (растр)
        let mut tone_img = image::RgbImage::from_pixel(240, 240, image::Rgb([242, 242, 242]));
        for y in 0..240u32 {
            for x in 0..240u32 {
                if x % 4 < 2 && y % 4 < 2 {
                    tone_img.put_pixel(x, y, image::Rgb([40, 40, 40]));
                }
            }
        }
        let c_tone = detect_visual_candidates(&tone_img, &[], &[]);
        assert!(
            c_tone.is_empty(),
            "screentone must yield 0 false candidates, got: {c_tone:?}"
        );

        // 2. True positives: black censor bar on shaded artwork, multi-tone 8x8 mosaic, and vertical scan scratch
        let mut pos_img = image::RgbImage::from_pixel(360, 360, image::Rgb([195, 185, 178]));
        // Add subtle shading gradient so artwork is clearly non-blank
        for y in 0..360u32 {
            for x in 0..360u32 {
                let v = (170 + ((x + y) % 40)) as u8;
                pos_img.put_pixel(
                    x,
                    y,
                    image::Rgb([v, v.saturating_sub(8), v.saturating_sub(14)]),
                );
            }
        }
        // Black censor bar [60..140, 50..66] (80×16)
        for y in 50..66u32 {
            for x in 60..140u32 {
                pos_img.put_pixel(x, y, image::Rgb([6, 6, 6]));
            }
        }
        // Multi-tone 8x8 mosaic patch at [160..240, 120..200] (10x10 cells, 8+ distinct tones)
        for by in 0..10u32 {
            for bx in 0..10u32 {
                let tone = (45 + ((bx * 37 + by * 59) % 180)) as u8;
                for dy in 0..8u32 {
                    for dx in 0..8u32 {
                        pos_img.put_pixel(
                            160 + bx * 8 + dx,
                            120 + by * 8 + dy,
                            image::Rgb([tone, tone, tone]),
                        );
                    }
                }
            }
        }
        // Smooth margin band on left + vertical scan scratch at x=24, y=120..230
        for y in 100..260u32 {
            for x in 10..42u32 {
                pos_img.put_pixel(x, y, image::Rgb([238, 238, 238]));
            }
        }
        for y in 120..230u32 {
            pos_img.put_pixel(24, y, image::Rgb([30, 30, 30]));
        }

        let found = detect_visual_candidates(&pos_img, &[], &[]);
        assert!(
            found
                .iter()
                .any(|c| c.kind == miko_core::RedrawCandidateKind::CensorBar
                    && c.requires_adult_manual_confirm
                    && c.speculative_reconstruction),
            "censor bar must be detected with adult confirm & speculative flags, found: {found:?}"
        );
        assert!(
            found
                .iter()
                .any(|c| c.kind == miko_core::RedrawCandidateKind::Mosaic
                    && c.requires_adult_manual_confirm
                    && c.speculative_reconstruction),
            "mosaic must be detected with adult confirm & speculative flags, found: {found:?}"
        );
        assert!(
            found
                .iter()
                .any(|c| c.kind == miko_core::RedrawCandidateKind::ScanDefect),
            "scan defect scratch must be detected, found: {found:?}"
        );
    }

    #[test]
    fn ma12_2_smart_continue_lines_screentone_and_speculative_guard() {
        // Test 1: Horizontal dark contour cut by white text inside mask A -> SmartContinueLines reconnects it!
        let (w, h) = (128u32, 96u32);
        let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([244, 244, 244]));
        for x in 0..w {
            for y in 46..=49u32 {
                img.put_pixel(x, y, image::Rgb([20, 20, 20]));
            }
        }
        // Occlude center [48..80, 34..62] with white smudge
        for y in 34..62u32 {
            for x in 48..80u32 {
                img.put_pixel(x, y, image::Rgb([244, 244, 244]));
            }
        }
        let mask = vec![255u8; 32 * 28];
        let sha = miko_core::compute_rgb_pixels_sha256(img.as_raw(), w, h);
        let mut engine =
            RustCleanerEngine::new_cv_only(std::env::temp_dir().join("miko_ma12_smart"));

        let res = engine
            .compute_redraw_candidate(
                &img,
                &RedrawCandidateRequest {
                    page: "line.png".into(),
                    page_revision: 1,
                    base_pixels_sha256: sha.clone(),
                    requested_rect: None,
                    mask_version: 1,
                    mask: RedrawMaskInput::ExplicitMask {
                        rect: [48, 34, 80, 62],
                        mask_a: mask.clone(),
                    },
                    expand_px: 0,
                    context_pad_px: 24,
                    generator_dilate_px: 0,
                    feather_px: 1,
                    method: RedrawMethod::SmartContinueLines,
                    variant_index: 0,
                    shrink_cuda_arena: false,
                    verified_profiles: vec![],
                    speculative_confirmed: false,
                },
            )
            .expect("SmartContinueLines must succeed");
        assert_eq!(res.changed_outside_a, 0);
        assert_eq!(res.metrics.changed_outside_a, 0);
        // Center of the bridged line (x=64, y=47 -> local 16, 13) must be dark ink again!
        let mid_idx = (13 * 32 + 16) * 3;
        assert!(
            res.patch_rgb[mid_idx] < 90,
            "SmartContinueLines must reconnect dark contour across mask, got {:?}",
            &res.patch_rgb[mid_idx..mid_idx + 3]
        );

        // Test 2: SmartReconstructOccluded without speculative_confirmed MUST fail!
        let err = engine
            .compute_redraw_candidate(
                &img,
                &RedrawCandidateRequest {
                    page: "line.png".into(),
                    page_revision: 1,
                    base_pixels_sha256: sha.clone(),
                    requested_rect: None,
                    mask_version: 1,
                    mask: RedrawMaskInput::ExplicitMask {
                        rect: [48, 34, 80, 62],
                        mask_a: mask.clone(),
                    },
                    expand_px: 0,
                    context_pad_px: 24,
                    generator_dilate_px: 0,
                    feather_px: 1,
                    method: RedrawMethod::SmartReconstructOccluded,
                    variant_index: 0,
                    shrink_cuda_arena: false,
                    verified_profiles: vec![],
                    speculative_confirmed: false,
                },
            )
            .expect_err("unconfirmed occluded reconstruction must be rejected");
        assert!(matches!(err, CleanerError::InvalidInput(_)));

        // Confirmed occluded reconstruction succeeds with mandatory speculative marker
        let ok_occ = engine
            .compute_redraw_candidate(
                &img,
                &RedrawCandidateRequest {
                    page: "line.png".into(),
                    page_revision: 1,
                    base_pixels_sha256: sha,
                    requested_rect: None,
                    mask_version: 1,
                    mask: RedrawMaskInput::ExplicitMask {
                        rect: [48, 34, 80, 62],
                        mask_a: mask,
                    },
                    expand_px: 0,
                    context_pad_px: 24,
                    generator_dilate_px: 0,
                    feather_px: 1,
                    method: RedrawMethod::SmartReconstructOccluded,
                    variant_index: 0,
                    shrink_cuda_arena: false,
                    verified_profiles: vec![],
                    speculative_confirmed: true,
                },
            )
            .expect("confirmed occluded reconstruction succeeds");
        assert!(ok_occ.speculative_reconstruction);
        assert_eq!(
            ok_occ.speculative_label.as_deref(),
            Some("Предположительная дорисовка")
        );

        // Test 3: Screentone preservation with SmartRestoreBg preserves periodic texture better than flat blur
        let mut tone = image::RgbImage::from_pixel(128, 128, image::Rgb([240, 240, 240]));
        for y in 0..128u32 {
            for x in 0..128u32 {
                if x % 4 < 2 && y % 4 < 2 {
                    tone.put_pixel(x, y, image::Rgb([60, 60, 60]));
                }
            }
        }
        // Put solid black box inside [48..76, 48..76]
        for y in 48..76u32 {
            for x in 48..76u32 {
                tone.put_pixel(x, y, image::Rgb([0, 0, 0]));
            }
        }
        let tone_sha = miko_core::compute_rgb_pixels_sha256(tone.as_raw(), 128, 128);
        let tone_mask = vec![255u8; 28 * 28];
        let res_tone = engine
            .compute_redraw_candidate(
                &tone,
                &RedrawCandidateRequest {
                    page: "tone.png".into(),
                    page_revision: 1,
                    base_pixels_sha256: tone_sha,
                    requested_rect: None,
                    mask_version: 1,
                    mask: RedrawMaskInput::ExplicitMask {
                        rect: [48, 48, 76, 76],
                        mask_a: tone_mask,
                    },
                    expand_px: 0,
                    context_pad_px: 24,
                    generator_dilate_px: 0,
                    feather_px: 0,
                    method: RedrawMethod::SmartAuto,
                    variant_index: 0,
                    shrink_cuda_arena: false,
                    verified_profiles: vec![],
                    speculative_confirmed: false,
                },
            )
            .expect("SmartAuto on screentone");
        assert_eq!(res_tone.art_analysis.art_class, ArtClass::Screentone);
        assert!(res_tone.auto_decision.is_some());
        assert_eq!(res_tone.changed_outside_a, 0);
        assert!(
            res_tone.metrics.texture_phase_match.unwrap_or(0.0) >= 0.70,
            "screentone phase match must stay high, got {:?}",
            res_tone.metrics
        );
    }

    #[test]
    fn ma12_4_upscale_overlapping_tiles_lanczos_and_quota() {
        // Diagonal lines + fine contrast pattern across a 2-tile tall strip (260x640 -> 520x1280)
        let (w, h) = (260u32, 640u32);
        let mut strip = image::RgbImage::from_pixel(w, h, image::Rgb([246, 246, 246]));
        for y in 0..h {
            let dx = (y / 2) % w;
            for k in 0..3 {
                strip.put_pixel((dx + k).min(w - 1), y, image::Rgb([18, 18, 18]));
            }
        }
        let cfg_on = UpscaleConfig {
            mode: UpscaleMode::DetailEnhance,
            target_width: None,
            target_height: None,
            scale: 2.0,
            local_correction: true,
            correction_strength: 0.55,
            tile_size: 256,
            tile_overlap: 24,
        };
        let res_on = upscale_image_tiled(&strip, &cfg_on, true).expect("upscale on");
        assert_eq!(res_on.output.dimensions(), (520, 1280));
        assert!(res_on.metrics.tiles_processed >= 4);
        assert!(res_on.metrics.local_correction_applied);
        assert!(res_on.metrics.sharpness_output >= res_on.metrics.sharpness_lanczos);
        assert!(res_on.metrics.mean_diff_vs_lanczos > 0.0);

        // Local correction OFF must match pure Lanczos baseline byte-for-byte
        let mut cfg_off = cfg_on.clone();
        cfg_off.local_correction = false;
        let res_off = upscale_image_tiled(&strip, &cfg_off, true).expect("upscale off");
        assert!(!res_off.metrics.local_correction_applied);
        assert_eq!(res_off.metrics.mean_diff_vs_lanczos, 0.0);
        assert_eq!(
            res_off.output.as_raw(),
            res_off.lanczos_baseline.as_ref().unwrap().as_raw()
        );

        // Oversized decoded output quota MUST be rejected before allocation!
        let err = resolve_and_validate_upscale_dims(
            6000,
            6000,
            &UpscaleConfig {
                scale: 3.0,
                ..Default::default()
            },
        )
        .expect_err("18000x18000 must violate decoded-size quota");
        assert!(matches!(err, UpscaleError::QuotaExceeded(_)));
    }
}
