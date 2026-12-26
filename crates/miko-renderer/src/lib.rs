pub mod engine;
pub mod layout;
pub mod painter;
mod transform;
pub mod typography;

pub use engine::{
    RenderOptions, RenderPageResult, RenderTimings, RendererError, RustRendererEngine,
    SfxNeighborCollision, SfxRenderReport, SfxValidationReport,
};
pub use layout::{
    classify_bubble_role, compute_page_target_base_fs, compute_scanline_chords,
    dialogue_spacious_cap_fs, find_optimal_box_center, harmonize_page_font_sizes,
    harmonize_page_roles, solve_bubble_layout, solve_bubble_layout_anchored,
    solve_bubble_layout_scaled, solve_bubble_layout_with_options, BubbleLayout, BubbleTextRole,
    PageHarmonizeInput,
};
pub use painter::{
    check_text_lines_wall_contact, draw_text_line, draw_text_line_scaled, measure_text_width,
    measure_text_width_scaled, parse_hex_color, resolve_font_for_text, sanitize_text_for_font,
    FontCache,
};
pub use typography::{
    auto_diamond_wrap_lines, auto_diamond_wrap_lines_opts, compact_scream_for_narrow_bubble,
    format_comic_typography, hyphenate_word, is_scream_stretch_word,
};

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FontInfo {
    pub id: String,
    pub name: String,
    pub filename: String,
    pub path: String,
    #[serde(default)]
    pub supports_ru: bool,
    #[serde(default)]
    pub supports_en: bool,
}

fn font_sort_rank(filename: &str) -> u8 {
    let low = filename.to_ascii_lowercase();
    if low.contains("wild")
        || low.contains("anime")
        || low.contains("manga")
        || low.contains("chinacat")
    {
        0 // Классические манга-шрифты всегда на первом месте
    } else if matches!(
        low.as_str(),
        "balsamiqsans-bold.ttf"
            | "pangolin-regular.ttf"
            | "neucha.ttf"
            | "russoone-regular.ttf"
            | "comicneue-bold.ttf"
            | "bangers-regular.ttf"
    ) {
        2 // Базовый авто-пак Google Fonts ниже пользовательских шрифтов
    } else {
        1 // Любые пользовательские шрифты, закинутые вручную в fonts/
    }
}

/// Сканирует директорию шрифтов (`fonts/`) без Python/Pillow и проверяет поддержку RU/EN глифов.
pub fn list_available_fonts(fonts_dir: &Path) -> Vec<FontInfo> {
    let Ok(entries) = std::fs::read_dir(fonts_dir) else {
        return Vec::new();
    };
    let cache = FontCache::new();
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "ttf" | "otf" | "ttc") {
            continue;
        }
        let filename = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let name = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&filename)
            .to_string();
        let supports_ru = cache.font_supports_text(&p, "Привет мир");
        let supports_en = cache.font_supports_text(&p, "Hello World");
        out.push(FontInfo {
            id: filename.clone(),
            name,
            filename,
            path: {
                let raw = p.to_string_lossy();
                raw.strip_prefix(r"\\?\").unwrap_or(&raw).to_string()
            },
            supports_ru,
            supports_en,
        });
    }
    out.sort_by(|a, b| {
        font_sort_rank(&a.filename)
            .cmp(&font_sort_rank(&b.filename))
            .then_with(|| {
                a.filename
                    .to_ascii_lowercase()
                    .cmp(&b.filename.to_ascii_lowercase())
            })
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use miko_core::TextBlock;
    use std::path::PathBuf;

    #[test]
    fn test_typography_and_hyphenation() {
        assert_eq!(
            format_comic_typography("hey...  i know -- right", false),
            "hey… I know — right"
        );
        assert_eq!(
            format_comic_typography("What if we have a daughter.?", false),
            "What if we have a daughter…?"
        );
        assert_eq!(format_comic_typography(".Probably.", false), "…Probably.");
        assert_eq!(format_comic_typography("привет", true), "ПРИВЕТ");
        assert_eq!(
            compact_scream_for_narrow_bubble("Whaaaaaaaaaat?!", 140, 620),
            "Whaaaat?!"
        );

        let ru_parts = hyphenate_word("приключение");
        assert!(ru_parts.len() >= 2 && ru_parts.join("") == "приключение");
        let en_parts = hyphenate_word("unbelievable!");
        assert!(en_parts.len() >= 2 && en_parts.join("") == "unbelievable!");
        let compound = hyphenate_word("matter-of-factly.");
        assert_eq!(compound, vec!["matter-", "of-", "factly."]);
        assert_eq!(hyphenate_word("strength"), vec!["strength"]);

        let lines = auto_diamond_wrap_lines(
            "Привет друг как твои дела сегодня на улице солнце",
            140.0,
            |s| (s.chars().count() as f32) * 10.0,
        );
        assert!(lines.len() >= 3);
        for l in &lines {
            assert!(
                (l.chars().count() as f32) * 10.0 <= 145.0,
                "line too wide: {l}"
            );
        }
    }

    #[test]
    fn test_optimal_box_center_and_harmonize() {
        let (w, h) = (60usize, 60usize);
        let mut mask = vec![255u8; w * h];
        // Стенка слева препятствует (0..25), валидная полость справа
        for y in 0..h {
            for x in 0..25 {
                mask[y * w + x] = 0;
            }
        }
        let c = find_optimal_box_center(&mask, w, h, 20, 20);
        assert!(
            c[0] >= 35,
            "center should stay inside valid right region: {:?}",
            c
        );

        let harmonized = harmonize_page_font_sizes(&[
            (0, 18, 25, false),
            (1, 19, 30, false),
            (2, 42, 3, false), // короткая реплика-выброс 42px должна приглушиться!
        ]);
        assert!(harmonized[2] <= 24, "harmonized={harmonized:?}");
    }

    #[test]
    fn test_render_page_cyrillic_light_and_dark_bubbles() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let mut img = image::RgbImage::from_pixel(320, 320, image::Rgb([180, 180, 180]));
        // Белый баббл [20..150, 20..140]
        for y in 20..140 {
            for x in 20..150 {
                img.put_pixel(x, y, image::Rgb([252, 252, 252]));
            }
        }
        // Тёмный баббл [160..300, 160..290]
        for y in 160..290 {
            for x in 160..300 {
                img.put_pixel(x, y, image::Rgb([18, 18, 22]));
            }
        }

        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [20, 20, 150, 140],
                bubble_polygon: Some(vec![[20, 20], [150, 20], [150, 140], [20, 140]]),
                original_text: "こんにちは".into(),
                translated_text: "Привет, как дела!".into(),
                ..Default::default()
            },
            TextBlock {
                id: 2,
                bbox: [160, 160, 300, 290],
                bubble_polygon: Some(vec![[160, 160], [300, 160], [300, 290], [160, 290]]),
                original_text: "何だと！？".into(),
                translated_text: "Что ты сказал?!".into(),
                ..Default::default()
            },
        ];

        let res = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render_page");
        assert_eq!(res.blocks_rendered, 2);
        assert!(blocks[0].rendered_font_size.unwrap_or(0) >= 12);
        assert!(blocks[1].rendered_font_size.unwrap_or(0) >= 12);

        // В белом баббле появились тёмные чернила кириллицы
        let mut dark_in_white = 0usize;
        for y in 25..135 {
            for x in 25..145 {
                if res.rendered.get_pixel(x, y)[0] < 100 {
                    dark_in_white += 1;
                }
            }
        }
        assert!(
            dark_in_white > 40,
            "expected dark text in white bubble, got {dark_in_white}"
        );

        // В тёмном баббле появились светлые чернила кириллицы
        let mut light_in_dark = 0usize;
        for y in 165..285 {
            for x in 165..295 {
                if res.rendered.get_pixel(x, y)[0] > 200 {
                    light_in_dark += 1;
                }
            }
        }
        assert!(
            light_in_dark > 40,
            "expected bright text in dark bubble, got {light_in_dark}"
        );
    }

    #[test]
    fn test_conjoined_bubbles_with_shared_polygon_never_stack_text() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let img = image::RgbImage::from_pixel(240, 600, image::Rgb([255, 255, 255]));
        // Один гигантский общий полигон на все 3 баббла (имитация старого состояния 005.webp)
        let shared_poly = vec![[30, 30], [210, 30], [210, 560], [30, 560]];
        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [40, 30, 200, 190],
                text_bbox: Some([55, 50, 185, 175]),
                bubble_polygon: Some(shared_poly.clone()),
                original_text: "俺ぁ家族の為に".into(),
                translated_text: "I work hard for my family".into(),
                ..Default::default()
            },
            TextBlock {
                id: 2,
                bbox: [40, 185, 145, 285],
                text_bbox: Some([55, 195, 130, 275]),
                bubble_polygon: Some(shared_poly.clone()),
                original_text: "って?".into(),
                translated_text: "Huh?".into(),
                ..Default::default()
            },
            TextBlock {
                id: 3,
                bbox: [35, 280, 205, 560],
                text_bbox: Some([50, 300, 190, 530]),
                bubble_polygon: Some(shared_poly),
                original_text: "うおおおおお?!".into(),
                translated_text: "WHOOOOOOA?!".into(),
                ..Default::default()
            },
        ];

        let res = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render conjoined");
        assert_eq!(res.blocks_rendered, 3);

        // В каждом из трёх вертикальных диапазонов должен быть свой отрендеренный текст!
        let count_ink_band = |y0: u32, y1: u32| -> usize {
            let mut cnt = 0usize;
            for y in y0..y1 {
                for x in 35..205 {
                    if res.rendered.get_pixel(x, y)[0] < 120 {
                        cnt += 1;
                    }
                }
            }
            cnt
        };
        let top_ink = count_ink_band(40, 180);
        let mid_ink = count_ink_band(190, 280);
        let bot_ink = count_ink_band(300, 550);
        assert!(top_ink > 30, "top bubble missing text: {top_ink}");
        assert!(mid_ink > 15, "mid bubble missing text: {mid_ink}");
        assert!(bot_ink > 30, "bottom bubble missing text: {bot_ink}");
    }

    #[test]
    fn test_overhanging_neighbor_with_wall_does_not_crush_font_size() {
        // Регрессия 014.webp (#1 vs #4): верхний вертикальный крик #1 с чёрной рамкой
        // частично перекрывает правый верхний угол прямоугольника #4, но разделён с ним чёрной стенкой!
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let mut img = image::RgbImage::from_pixel(300, 420, image::Rgb([30, 30, 35]));
        // Нижний баббл #4: [40..150, 180..400] с чисто белой полостью и чёрной рамкой
        for y in 180..400 {
            for x in 40..150 {
                let wall = x <= 42 || x >= 147 || y <= 182 || y >= 397;
                img.put_pixel(
                    x,
                    y,
                    if wall {
                        image::Rgb([10, 10, 10])
                    } else {
                        image::Rgb([255, 255, 255])
                    },
                );
            }
        }
        // Верхний баббл #1: [90..240, 10..260] (срезан чёрной стенкой выше #4 в левой зоне, но его bbox нависает)
        for y in 10..176 {
            for x in 90..240 {
                let wall = x <= 92 || x >= 237 || y <= 12 || y >= 173;
                img.put_pixel(
                    x,
                    y,
                    if wall {
                        image::Rgb([10, 10, 10])
                    } else {
                        image::Rgb([255, 255, 255])
                    },
                );
            }
        }

        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [90, 10, 240, 310],
                text_bbox: Some([90, 20, 240, 300]),
                bubble_polygon: Some(vec![[93, 13], [236, 13], [236, 172], [93, 172]]),
                original_text: "のぉおおおおお!!!".into(),
                translated_text: "Nooooooo!!!".into(),
                ..Default::default()
            },
            TextBlock {
                id: 4,
                bbox: [40, 180, 150, 400],
                text_bbox: Some([44, 195, 120, 390]),
                // Усечённый справа полигон (до x=122 вместо 147), как на 014.webp #4!
                bubble_polygon: Some(vec![[43, 183], [122, 183], [122, 396], [43, 396]]),
                original_text: "この世界の風景は宇宙なんですよ".into(),
                translated_text: "This world's scenery is outer space.".into(),
                ..Default::default()
            },
        ];

        let _ = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render 014 regression");
        let fs4 = blocks[1].rendered_font_size.unwrap_or(0);
        assert!(
            fs4 >= 17,
            "expected healthy font size >= 17px on 014.webp #4 regression, got {fs4}px"
        );
    }

    #[test]
    fn test_asymmetric_conjoined_oval_no_wall_overflow() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let mut img = image::RgbImage::from_pixel(320, 280, image::Rgb([245, 245, 245]));
        // Сдвоенный асимметричный баббл: левый овал [20..150, 50..255], правый овал [135..300, 15..220]
        // с открытым белым перешейком посередине и чёрной стенкой [10,10,10] по периметру.
        let mut wall_pixels: Vec<(u32, u32)> = Vec::new();
        for y in 0..280u32 {
            for x in 0..320u32 {
                let d1 = ((x as f32 - 85.0) / 62.0).powi(2) + ((y as f32 - 152.0) / 100.0).powi(2);
                let d2 = ((x as f32 - 218.0) / 78.0).powi(2) + ((y as f32 - 118.0) / 98.0).powi(2);
                let in_union = d1 <= 1.0 || d2 <= 1.0;
                if in_union {
                    let is_inner = d1 <= 0.90 || d2 <= 0.90;
                    if is_inner {
                        img.put_pixel(x, y, image::Rgb([255, 255, 255]));
                    } else {
                        img.put_pixel(x, y, image::Rgb([10, 10, 10]));
                        wall_pixels.push((x, y));
                    }
                }
            }
        }

        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [20, 50, 155, 255],
                text_bbox: Some([42, 80, 132, 225]),
                bubble_polygon: Some(vec![[20, 50], [155, 50], [155, 255], [20, 255]]),
                original_text: "未来から来たのか知らないが".into(),
                translated_text: "I don't know if you're from the future, but.".into(),
                ..Default::default()
            },
            TextBlock {
                id: 2,
                bbox: [140, 15, 300, 220],
                text_bbox: Some([160, 45, 280, 185]),
                bubble_polygon: Some(vec![[140, 15], [300, 15], [300, 220], [140, 220]]),
                original_text: "目の前に現れたんだ".into(),
                translated_text: "Well, you did appear right in front of me.".into(),
                ..Default::default()
            },
        ];

        let res = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render asymmetric ovals");
        assert_eq!(res.blocks_rendered, 2);

        // Проверяем, что левая чёрная стенка и верхняя дуга не перетёрты текстом и не получили посторонней обводки
        let mut damaged = 0usize;
        for &(wx, wy) in &wall_pixels {
            let p = res.rendered.get_pixel(wx, wy);
            if p[0] > 40 || p[1] > 40 || p[2] > 40 {
                damaged += 1;
            }
        }
        assert_eq!(
            damaged, 0,
            "expected zero wall pixels damaged by text/halo in asymmetric oval, got {damaged}"
        );
    }

    #[test]
    fn test_adaptive_white_halo_when_text_touches_wall() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let mut img = image::RgbImage::from_pixel(140, 140, image::Rgb([15, 15, 15]));
        // Узкий белый баббл [20..120, 25..115] с чёрной стенкой вокруг
        for y in 28..112u32 {
            for x in 24..116u32 {
                img.put_pixel(x, y, image::Rgb([255, 255, 255]));
            }
        }

        // Принудительно ставим слишком крупный кегль 28px, чтобы текст точно задел чёрную стенку по краям!
        let mut blocks = vec![TextBlock {
            id: 1,
            bbox: [20, 25, 120, 115],
            bubble_polygon: Some(vec![[24, 28], [116, 28], [116, 112], [24, 112]]),
            font_size: Some(28),
            original_text: "テスト".into(),
            translated_text: "UNBELIEVABLE!".into(),
            ..Default::default()
        }];

        let res = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render forced overflow with halo");

        // На чёрной рамке слева/справа от баббла (x < 24 или x >= 116) должны появиться белые пиксели защитного ореола!
        let mut halo_on_wall = 0usize;
        for y in 25..115u32 {
            for x in 0..24u32 {
                if res.rendered.get_pixel(x, y)[0] > 180 {
                    halo_on_wall += 1;
                }
            }
            for x in 116..140u32 {
                if res.rendered.get_pixel(x, y)[0] > 180 {
                    halo_on_wall += 1;
                }
            }
        }
        assert!(
            halo_on_wall >= 15,
            "expected adaptive white halo on dark wall when text overflows, got {halo_on_wall} px"
        );
    }

    #[test]
    fn test_cc_wild_words_em_dash_fallback() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let font_path = fonts_dir.join("cc-wild-words-roman.ttf");
        if !font_path.is_file() {
            return;
        }
        let cache = FontCache::new();
        let font = cache.load_font(&font_path).expect("load cc-wild-words");
        let sanitized = sanitize_text_for_font(&font, "Wait—what… ’tis “fine”");
        assert!(
            !sanitized.contains('—'),
            "em-dash should fallback: {sanitized}"
        );
        assert!(
            sanitized.contains("--"),
            "expected '--' fallback: {sanitized}"
        );
    }

    #[test]
    fn test_tall_flared_scream_bubble_stays_vertically_centered() {
        // Регрессия 012.webp #1 ("BIG BANG!") и 013.webp #1 ("WAAAH!!"):
        // высокий крик слегка шире у самого потолка (115px) и чуть уже посередине (105px) —
        // текст НЕ должен улетать под потолок, оставляя 80% баббла снизу пустыми!
        let (w, h) = (136usize, 380usize);
        let mut mask = vec![0u8; w * h];
        for y in 12..368 {
            let half = if y < 65 { 56usize } else { 51usize };
            let cx = w / 2;
            for x in (cx - half)..(cx + half) {
                mask[y * w + x] = 255;
            }
        }
        let lay = solve_bubble_layout_with_options(
            "WAAAH!!",
            &mask,
            w,
            h,
            12,
            32,
            None,
            true,
            |s, fs, sx| (s.chars().count() as f32) * fs * 0.62 * sx,
        );
        let cy = lay.center_xy[1];
        assert!(
            (130..=250).contains(&cy),
            "scream text jumped out of vertical center: cy={cy} (expected 130..=250 in h={h})"
        );
    }

    #[test]
    fn test_no_midline_hyphens_and_english_digraphs() {
        // Регрессия артефактов BRE-AKFAST, TOGE-THER, THO-USAND, APPE-ARED, BLA-CKOUT, ATTA-CHED, STAN-CES
        for w in [
            "breakfast",
            "thousand",
            "cooperate",
            "appeared",
            "attached?",
        ] {
            let parts = hyphenate_word(w);
            let joined_hy = parts.join("-");
            assert!(
                !joined_hy.contains("bre-ak")
                    && !joined_hy.contains("tho-us")
                    && !joined_hy.contains("coo-pe")
                    && !joined_hy.contains("appe-ar")
                    && !joined_hy.contains("atta-ched"),
                "bad English digraph/silent-ed split for {w}: {parts:?}"
            );
        }
        assert_eq!(hyphenate_word("blackout"), vec!["black", "out"]);

        let (w, h) = (190usize, 250usize);
        let mask = vec![255u8; w * h];
        let samples = [
            "THOUGHT YOU'D COME HERE FOR BREAKFAST FOR ONCE, BUT YOU'RE JUST BRAGGING ABOUT BEING PREGNANT?",
            "I DON'T EVEN REMEMBER THAT TIME WE GOT BLACKOUT DRUNK TOGETHER.",
            "GOT IT?! UNDER NO CIRCUMSTANCES TELL ANYONE ABOUT THE FUTURE. DON'T DO ANYTHING THAT COULD CHANGE HISTORY!",
        ];
        for sample in samples {
            let lay = solve_bubble_layout_with_options(
                sample,
                &mask,
                w,
                h,
                12,
                28,
                None,
                true,
                |s, fs, sx| (s.chars().count() as f32) * fs * 0.58 * sx,
            );
            for line in &lay.lines {
                // Внутри строки (кроме самого последнего символа при реальном переносе на следующую строку)
                // НИКОГДА не должно появляться искусственных дефисов между буквами!
                let body = line.strip_suffix('-').unwrap_or(line);
                assert!(
                    !body.contains('-'),
                    "unexpected mid-line hyphen in line {line:?} (all lines: {:?})",
                    lay.lines
                );
            }
        }
    }

    #[test]
    fn test_staggered_side_by_side_conjoined_scream_bubbles_stay_centered() {
        // Точная регрессия 015.webp (#5 [473, 424, 652, 763] и #6 [374, 495, 504, 868]):
        // два высоких баббла крика стоят БОК О БОК с открытым белым перешейком, но смещены по Y (dy=109 > dx=99).
        // Шов обязан быть вертикальным (seam_x), чтобы оба текста центрировались по всей высоте своих бабблов!
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let mut img = image::RgbImage::from_pixel(320, 500, image::Rgb([30, 30, 35]));
        // Правый баббл [123..302, 24..363], левый баббл [24..154, 95..468], общий белый перешеек без чёрной стены между ними
        for y in 24..363u32 {
            for x in 123..302u32 {
                let wall =
                    x >= 299 || y <= 26 || y >= 360 || (x <= 125 && !(100..=355).contains(&y));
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
        for y in 95..468u32 {
            for x in 24..154u32 {
                let wall =
                    x <= 26 || y <= 97 || y >= 465 || (x >= 151 && !(100..=355).contains(&y));
                if img.get_pixel(x, y)[0] != 255 {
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
        }

        let mut blocks = vec![
            TextBlock {
                id: 5,
                bbox: [123, 24, 302, 363],
                text_bbox: Some([123, 27, 272, 326]),
                bubble_polygon: Some(vec![[125, 27], [298, 27], [298, 359], [125, 359]]),
                original_text: "大事なことは最初に言え!!".into(),
                translated_text: "Could you tell me important stuff like that first?!".into(),
                ..Default::default()
            },
            TextBlock {
                id: 6,
                bbox: [24, 95, 154, 468],
                text_bbox: Some([42, 134, 154, 437]),
                bubble_polygon: Some(vec![[27, 98], [150, 98], [150, 464], [27, 464]]),
                original_text: "あぶなかった死ぬとこだった!".into(),
                translated_text: "That was insanely close! I almost died!".into(),
                ..Default::default()
            },
        ];

        let res = engine
            .render_page(
                &img,
                &mut blocks,
                &RenderOptions {
                    uppercase: true,
                    ..Default::default()
                },
            )
            .expect("render 015 regression");

        // Правый баббл (y=24..363, середина ~193) должен иметь чернила НИЖЕ бывшего ложного среза y=230!
        let mut right_lower_ink = 0usize;
        for y in 215..320u32 {
            for x in 145..295u32 {
                if res.rendered.get_pixel(x, y)[0] < 100 {
                    right_lower_ink += 1;
                }
            }
        }
        // Левый баббл (y=95..468, середина ~281) должен иметь чернила ВЫШЕ бывшего ложного среза y=230!
        let mut left_upper_ink = 0usize;
        for y in 150..240u32 {
            for x in 30..135u32 {
                if res.rendered.get_pixel(x, y)[0] < 100 {
                    left_upper_ink += 1;
                }
            }
        }
        assert!(
            right_lower_ink > 30,
            "right bubble text was pushed to top ceiling (right_lower_ink={right_lower_ink})"
        );
        assert!(
            left_upper_ink > 30,
            "left bubble text was pushed to bottom floor (left_upper_ink={left_upper_ink})"
        );
    }

    #[test]
    fn test_target_anchored_page_consistency_and_shout_hierarchy() {
        // На полноценной странице манги (1168x1650) весь обычный диалог (и короткий, и длинный)
        // держится на едином базовом размере сканлейта (~20 px), ремарка в скобках ниже (~16 px),
        // а крик "Whaaaaat?!" — отчётливо крупнее (~25–26 px)!
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let img = image::RgbImage::from_pixel(1168, 1650, image::Rgb([255, 255, 255]));
        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [100, 100, 260, 280],
                bubble_polygon: Some(vec![[105, 105], [255, 105], [255, 275], [105, 275]]),
                original_text: "これだ".into(),
                translated_text: "This one.".into(),
                ..Default::default()
            },
            TextBlock {
                id: 2,
                bbox: [300, 100, 480, 390],
                bubble_polygon: Some(vec![[305, 105], [475, 105], [475, 385], [305, 385]]),
                original_text: "長いセリフ".into(),
                translated_text: "More precisely, this, the device on my wrist, and my genes."
                    .into(),
                ..Default::default()
            },
            TextBlock {
                id: 3,
                bbox: [520, 100, 670, 325],
                bubble_polygon: Some(vec![[525, 105], [665, 105], [665, 320], [525, 320]]),
                original_text: "ひ孫".into(),
                translated_text: "So what does my great-granddaughter want with me?".into(),
                ..Default::default()
            },
            TextBlock {
                id: 4,
                bbox: [720, 100, 960, 520],
                bubble_polygon: Some(vec![[725, 105], [955, 105], [955, 515], [725, 515]]),
                original_text: "なああああに?!".into(),
                translated_text: "Whaaaaat?!".into(),
                ..Default::default()
            },
            TextBlock {
                id: 5,
                bbox: [100, 550, 260, 700],
                bubble_polygon: Some(vec![[105, 555], [255, 555], [255, 695], [105, 695]]),
                original_text: "（ひそひそ…）".into(),
                translated_text: "(Whispering softly…)".into(),
                ..Default::default()
            },
        ];

        let opts = RenderOptions {
            min_font_size: 12,
            max_font_size: 32,
            ..Default::default()
        };
        let _ = engine
            .render_page(&img, &mut blocks, &opts)
            .expect("render page consistency");

        let fs_short = blocks[0].rendered_font_size.unwrap();
        let fs_long = blocks[1].rendered_font_size.unwrap();
        let fs_compound = blocks[2].rendered_font_size.unwrap();
        let fs_shout = blocks[3].rendered_font_size.unwrap();
        let fs_aside = blocks[4].rendered_font_size.unwrap();

        assert!(
            (19..=21).contains(&fs_short),
            "short dialogue must lock to pro base ~20px: fs_short={fs_short}"
        );
        assert!(
            (19..=21).contains(&fs_long),
            "long dialogue out of pro base band: fs_long={fs_long}"
        );
        assert!(
            fs_compound >= 17,
            "great-granddaughter compound crushed font size: fs_compound={fs_compound}"
        );
        assert!(
            (fs_short - fs_long).abs() <= 1,
            "dialogue sizes must stay virtually identical: short={fs_short} vs long={fs_long}"
        );
        assert!(
            fs_aside <= fs_short - 2 && fs_aside >= 14,
            "aside/whisper should be cleanly smaller than dialogue: aside={fs_aside} vs short={fs_short}"
        );
        assert!(
            fs_shout >= fs_short + 3,
            "shout should stand out above normal dialogue: shout={fs_shout} vs short={fs_short}"
        );
    }

    #[test]
    fn test_spacious_hero_ovals_and_small_question_bubbles_scale_naturally() {
        // Регрессия 005.webp / 006.webp (1168x1650):
        // - крупные овалы (`I have come from the future.`, `My name is Miku, a time traveler.`) не застревают в 17 px,
        //   а масштабируются до ~23–27 px с чистым запасом белого воздуха;
        // - короткие вопросы в небольших бабблах (`...what?`, `Mom`) не классифицируются как шёпот `Aside` и читаются крупнее 14 px.
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let img = image::RgbImage::from_pixel(1168, 1650, image::Rgb([255, 255, 255]));
        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [12, 0, 253, 398],
                bubble_polygon: Some(vec![[22, 10], [243, 10], [243, 388], [22, 388]]),
                original_text: "私は未来から来ました".into(),
                translated_text: "I have come from the future.".into(),
                ..Default::default()
            },
            TextBlock {
                id: 2,
                bbox: [9, 654, 325, 1091],
                bubble_polygon: Some(vec![[24, 670], [310, 670], [310, 1075], [24, 1075]]),
                original_text: "タイムトラベラーのミクと言います".into(),
                translated_text: "My name is Miku, a time traveler.".into(),
                ..Default::default()
            },
            TextBlock {
                id: 3,
                bbox: [974, 749, 1058, 883],
                bubble_polygon: Some(vec![[978, 755], [1054, 755], [1054, 878], [978, 878]]),
                original_text: "って?".into(),
                translated_text: "...what?".into(),
                ..Default::default()
            },
            TextBlock {
                id: 4,
                bbox: [500, 500, 602, 601],
                bubble_polygon: Some(vec![[505, 505], [597, 505], [597, 596], [505, 596]]),
                original_text: "ママ".into(),
                translated_text: "Mom".into(),
                ..Default::default()
            },
        ];

        assert_eq!(
            classify_bubble_role("...what?", "dialogue", 84, 134, false),
            BubbleTextRole::Dialogue
        );
        assert_eq!(
            classify_bubble_role("Mom", "dialogue", 102, 101, false),
            BubbleTextRole::Dialogue
        );

        let opts = RenderOptions {
            min_font_size: 12,
            max_font_size: 32,
            ..Default::default()
        };
        let _ = engine
            .render_page(&img, &mut blocks, &opts)
            .expect("render hero ovals & small bubbles");

        let fs_future = blocks[0].rendered_font_size.unwrap();
        let fs_miku = blocks[1].rendered_font_size.unwrap();
        let fs_what = blocks[2].rendered_font_size.unwrap();
        let fs_mom = blocks[3].rendered_font_size.unwrap();

        assert!(
            fs_future >= 23,
            "large 241x398 oval should scale up above 20px base: got {fs_future}px"
        );
        assert!(
            fs_miku >= 24,
            "giant 316x437 oval should scale up cleanly: got {fs_miku}px"
        );
        assert!(
            fs_what >= 15,
            "small '...what?' bubble should stay readable (>=15px): got {fs_what}px"
        );
        assert!(
            fs_mom >= 18,
            "small 'Mom' bubble must not be downgraded to whisper: got {fs_mom}px"
        );
    }

    #[test]
    fn test_glued_em_dash_and_double_dash_wrap_cleanly_without_crushing_font_size() {
        // Регрессия A/B-теста: в шрифте CC Wild Words длинное тире `—` заменяется на `--`,
        // из-за чего `WHOAAAA--HEY?!` (005 #4) падал до 16 px, а `WHOA--SHE'S EXACTLY MY TYPE!!` (006 #4) — до 15 px.
        assert_eq!(hyphenate_word("WAIT--WHAT?!"), vec!["WAIT--", "WHAT?!"]);
        assert_eq!(hyphenate_word("WHOA--SHE'S"), vec!["WHOA--", "SHE'S"]);
        assert_eq!(hyphenate_word("WAIT—WHAT?!"), vec!["WAIT—", "WHAT?!"]);
        let scream_dash = hyphenate_word("WHOAAAA--HEY?!");
        assert_eq!(scream_dash.join(""), "WHOAAAA--HEY?!");
        assert_eq!(scream_dash.last().map(String::as_str), Some("HEY?!"));
        assert!(scream_dash.len() >= 2);
        // Хвостовая пунктуация после `--` не должна отрываться сиротой на новую строку
        let trail_parts = hyphenate_word("WHOAAAAAA--?!");
        assert!(
            !trail_parts.iter().any(|p| p == "?!"),
            "trailing punctuation must never be orphaned after '--': {trail_parts:?}"
        );

        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let img = image::RgbImage::from_pixel(1168, 1650, image::Rgb([255, 255, 255]));
        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [950, 874, 1153, 1566],
                bubble_polygon: Some(vec![[965, 890], [1138, 890], [1138, 1550], [965, 1550]]),
                original_text: "うおおおおおおい?!".into(),
                translated_text: "WHOAAAA—HEY?!".into(),
                ..Default::default()
            },
            TextBlock {
                id: 2,
                bbox: [926, 721, 1069, 1034],
                bubble_polygon: Some(vec![[936, 735], [1059, 735], [1059, 1020], [936, 1020]]),
                original_text: "うわーっめっちゃ俺好み!!".into(),
                translated_text: "Whoa—she's exactly my type!!".into(),
                ..Default::default()
            },
        ];
        let opts = RenderOptions {
            min_font_size: 12,
            max_font_size: 32,
            ..Default::default()
        };
        let _ = engine
            .render_page(&img, &mut blocks, &opts)
            .expect("render dash wrap regression");

        let fs_scream = blocks[0].rendered_font_size.unwrap();
        let fs_type = blocks[1].rendered_font_size.unwrap();
        assert!(
            fs_scream >= 24,
            "WHOAAAA—HEY?! in tall shout bubble must wrap after '--' instead of shrinking to 16px: got {fs_scream}px"
        );
        assert!(
            fs_type >= 20,
            "Whoa—she's exactly my type!! must wrap after '--' instead of shrinking to 15px: got {fs_type}px"
        );
    }

    #[test]
    fn test_free_text_on_grey_screentone_renders_black_with_white_halo() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        // Тёмно-серый скринтон без баббла (скриншот 4)
        let img = image::RgbImage::from_pixel(300, 300, image::Rgb([85, 85, 90]));
        let mut blocks = vec![TextBlock {
            id: 1,
            bbox: [60, 60, 240, 240],
            bubble_polygon: None,
            is_free_text: true,
            original_text: "どうせ未来に帰るんだし…".into(),
            translated_text: "I'm going back to the future anyway…".into(),
            ..Default::default()
        }];

        let res = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render free_text screentone");
        assert_eq!(res.blocks_rendered, 1);

        let mut dark_glyph_px = 0usize;
        let mut white_halo_px = 0usize;
        for y in 65..235 {
            for x in 65..235 {
                let p = res.rendered.get_pixel(x, y);
                let lum = ((77 * p[0] as u32 + 150 * p[1] as u32 + 29 * p[2] as u32) >> 8) as u8;
                if lum < 45 {
                    dark_glyph_px += 1;
                } else if lum > 225 {
                    white_halo_px += 1;
                }
            }
        }
        assert!(
            dark_glyph_px >= 40,
            "expected black text pixels (<45 lum), got {dark_glyph_px}"
        );
        assert!(
            white_halo_px >= 80,
            "expected white halo pixels (>225 lum), got {white_halo_px}"
        );
    }

    #[test]
    fn test_glued_dots_apostrophe_hyphenation_and_narrow_sluuurp_rescue() {
        // Проверка всех трёх реальных багов со скриншотов пользователя:
        // 1) "Mmm.such a.strange.feeling." (133x287) — было 10px из-за точек без пробелов
        // 2) "Something's.c-coming." (136x232) — было 10px из-за точек и запрета переноса апострофа
        // 3) "Sluuurp" (66x202) — было 10px в узком вертикальном баббле
        // 4) "THOOM" (225x485) со спидлайнами внутри полигона — было 10px из-за урезания flood-маски
        assert_eq!(
            format_comic_typography("Mmm.such a.strange.feeling.", false),
            "Mmm… such a… strange… feeling."
        );
        assert_eq!(
            format_comic_typography("Something's.c-coming.", false),
            "Something's… c-coming."
        );
        assert!(
            hyphenate_word("Something's").len() >= 2,
            "expected Something's to hyphenate cleanly"
        );
        assert_eq!(
            compact_scream_for_narrow_bubble("Sluuurp", 66, 202),
            "Sluurp"
        );

        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        let mut img = image::RgbImage::from_pixel(1280, 1750, image::Rgb([255, 255, 255]));
        // Внутри баббла #4 (THOOM, многоугольник 8 вершин) рисуем тёмные диагональные спидлайны, чтобы flood fill покрывал <50% полигона
        for y in 220..640u32 {
            for x in 730..895u32 {
                if (x + y) % 9 < 3 {
                    img.put_pixel(x, y, image::Rgb([35, 35, 35]));
                }
            }
        }

        let mut blocks = vec![
            TextBlock {
                id: 1,
                bbox: [1030, 100, 1163, 387],
                bubble_polygon: Some(vec![[1032, 105], [1157, 105], [1157, 375], [1032, 375]]),
                original_text: "ん…変な感じ…".into(),
                translated_text: "Mmm.such a.strange.feeling.".into(),
                ..Default::default()
            },
            TextBlock {
                id: 2,
                bbox: [450, 256, 586, 488],
                bubble_polygon: Some(vec![[454, 262], [584, 262], [584, 482], [454, 482]]),
                original_text: "なんか…くる…".into(),
                translated_text: "Something's.c-coming.".into(),
                ..Default::default()
            },
            TextBlock {
                id: 3,
                bbox: [154, 1082, 220, 1284],
                bubble_polygon: Some(vec![[156, 1086], [218, 1086], [218, 1280], [156, 1280]]),
                original_text: "じゅるっ".into(),
                translated_text: "Sluuurp".into(),
                ..Default::default()
            },
            TextBlock {
                id: 4,
                bbox: [700, 181, 925, 666],
                bubble_polygon: Some(vec![
                    [725, 217],
                    [812, 210],
                    [898, 217],
                    [904, 420],
                    [898, 642],
                    [812, 648],
                    [725, 642],
                    [718, 420],
                ]),
                style_preset: "shout".into(),
                original_text: "ドクン".into(),
                translated_text: "THOOM!!".into(),
                ..Default::default()
            },
        ];

        let opts = RenderOptions {
            min_font_size: 12,
            max_font_size: 32,
            font_scale_pct: 100,
            uppercase: true,
            ..Default::default()
        };
        let _ = engine
            .render_page(&img, &mut blocks, &opts)
            .expect("render screenshot regressions");

        let fs1 = blocks[0].rendered_font_size.unwrap_or(0);
        let fs2 = blocks[1].rendered_font_size.unwrap_or(0);
        let fs3 = blocks[2].rendered_font_size.unwrap_or(0);
        let fs4 = blocks[3].rendered_font_size.unwrap_or(0);

        assert!(
            fs1 >= 18,
            "Mmm.such a.strange.feeling. stayed too small: {fs1}px"
        );
        assert!(fs2 >= 18, "Something's.c-coming. stayed too small: {fs2}px");
        assert!(
            fs3 >= 14,
            "Sluuurp in narrow 66x202 bubble stayed too small: {fs3}px"
        );
        assert!(
            fs4 >= 25,
            "THOOM!! in 225x485 burst bubble stayed too small: {fs4}px"
        );
    }

    #[test]
    fn test_cc_wild_words_tilde_and_heart_never_become_bang_or_vanish() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let font_path = fonts_dir.join("cc-wild-words-roman.ttf");
        if !font_path.is_file() {
            return;
        }
        let cache = FontCache::new();
        let font = cache.load_font(&font_path).expect("load cc-wild-words");
        let sanitized = sanitize_text_for_font(&font, "it~ ♥");
        assert_eq!(sanitized, "it~ ♥");
        assert!(!sanitized.contains('!'));

        let engine = RustRendererEngine::new(fonts_dir);
        let img = image::RgbImage::from_pixel(280, 140, image::Rgb([255, 255, 255]));
        let mut blocks_heart = vec![TextBlock {
            id: 1,
            bbox: [40, 20, 240, 120],
            bubble_polygon: Some(vec![[45, 25], [235, 25], [235, 115], [45, 115]]),
            original_text: "♥".into(),
            translated_text: "♥".into(),
            ..Default::default()
        }];
        let res_h = engine
            .render_page(
                &img,
                &mut blocks_heart,
                &RenderOptions {
                    default_font_path: Some(font_path.clone()),
                    ..Default::default()
                },
            )
            .expect("render procedural heart");
        let mut dark_heart_px = 0usize;
        for y in 20..120u32 {
            for x in 40..240u32 {
                if res_h.rendered.get_pixel(x, y)[0] < 120 {
                    dark_heart_px += 1;
                }
            }
        }
        assert!(
            dark_heart_px >= 15,
            "procedural heart drew too few pixels: {dark_heart_px}"
        );

        let mut blocks_tilde = vec![TextBlock {
            id: 1,
            bbox: [20, 20, 260, 120],
            bubble_polygon: Some(vec![[25, 25], [255, 25], [255, 115], [25, 115]]),
            original_text: "残念ですね〜".into(),
            translated_text: "it~ ♥".into(),
            ..Default::default()
        }];
        let res_t = engine
            .render_page(
                &img,
                &mut blocks_tilde,
                &RenderOptions {
                    default_font_path: Some(font_path),
                    ..Default::default()
                },
            )
            .expect("render tilde and heart");
        let mut right_tail_ink = 0usize;
        for y in 25..115u32 {
            for x in 130..255u32 {
                if res_t.rendered.get_pixel(x, y)[0] < 120 {
                    right_tail_ink += 1;
                }
            }
        }
        assert!(
            right_tail_ink >= 15,
            "tilde/heart right tail ink missing: {right_tail_ink}"
        );
    }

    #[test]
    fn test_dehyphenation_prefers_minor_fontsize_stepdown_over_broken_words() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let font_path = fonts_dir.join("cc-wild-words-roman.ttf");
        if !font_path.is_file() {
            return;
        }
        let cache = FontCache::new();
        let font = cache.load_font(&font_path).expect("load cc-wild-words");

        for (text, w, h, min_expected_fs) in [
            ("You lecherous monk.", 121usize, 199usize, 16i32),
            ("YOU LECHEROUS MONK.", 121usize, 199usize, 16i32),
            (
                "BUT I AM INTERESTED IN THE ACT OF SEX ITSELF.",
                143usize,
                270usize,
                17i32,
            ),
        ] {
            let mut mask = vec![0u8; w * h];
            let cx = w as f32 * 0.5;
            let cy = h as f32 * 0.5;
            let rx = (w as f32 * 0.45).max(4.0);
            let ry = (h as f32 * 0.45).max(4.0);
            for y in 0..h {
                let dy = (y as f32 + 0.5 - cy) / ry;
                for x in 0..w {
                    let dx = (x as f32 + 0.5 - cx) / rx;
                    if dx * dx + dy * dy <= 1.0 {
                        mask[y * w + x] = 255;
                    }
                }
            }
            let lay = solve_bubble_layout_anchored(
                text,
                &mask,
                w,
                h,
                12,
                23,
                None,
                Some(20),
                true,
                |s, fs, sx| measure_text_width_scaled(&font, fs, sx, s),
            );
            assert!(
                lay.font_size >= min_expected_fs,
                "expected readable font_size >= {min_expected_fs}px for {text:?}, got {}px (lines: {:?})",
                lay.font_size,
                lay.lines
            );
            for line in &lay.lines {
                assert!(
                    !line.ends_with('-'),
                    "expected whole words without soft hyphen break in {text:?}, got line {line:?} (all: {:?})",
                    lay.lines
                );
            }
        }
    }

    #[test]
    fn test_ellipsis_typography_repairs() {
        assert_eq!(
            format_comic_typography("Mmm. It feels. strange.", false),
            "Mmm. It feels… strange."
        );
        assert_eq!(
            format_comic_typography("I don't hate it, but.", false),
            "I don't hate it, but…"
        );
        assert_eq!(
            format_comic_typography("Wait. hold on", false),
            "Wait… hold on"
        );
        assert_eq!(
            format_comic_typography("Mr. Smith went home.", false),
            "Mr. Smith went home."
        );
    }

    #[test]
    fn test_max_one_hyphen_per_word_and_hyphenless_scream_wrapping() {
        // 1. Обычное слово вроде "wonderful" даже в узком окне переносится МАКСИМУМ 1 раз (никогда `won- / der- / ful`)
        let wrapped_won =
            auto_diamond_wrap_lines("wonderful", 72.0, |s| (s.chars().count() as f32) * 10.0);
        assert!(
            wrapped_won.len() <= 2,
            "regular word must never split into 3+ hyphenated lines: {wrapped_won:?}"
        );
        if wrapped_won.len() == 2 {
            assert!(wrapped_won[0].ends_with('-'), "{wrapped_won:?}");
            assert!(!wrapped_won[1].ends_with('-'), "{wrapped_won:?}");
        }

        // Проверка через полный решатель полости баббла
        let (nw, nh) = (84usize, 210usize);
        let narrow_mask = vec![255u8; nw * nh];
        let lay_won = solve_bubble_layout_anchored(
            "What a wonderful morning!",
            &narrow_mask,
            nw,
            nh,
            10,
            24,
            None,
            Some(17),
            true,
            |s, fs, sx| (s.chars().count() as f32) * fs * 0.58 * sx,
        );
        let hyphen_endings = lay_won.lines.iter().filter(|l| l.ends_with('-')).count();
        assert!(
            hyphen_endings <= 1,
            "expected at most 1 hyphenated line in narrow bubble, got {:?}",
            lay_won.lines
        );

        // 2. Протяжки и восклицания ("АААААААААА!", "ОООООООО!", "Whaaaaaaat?!") переносятся на 2-3+ строки БЕЗ дефисов!
        assert!(is_scream_stretch_word("АААААААААА!"));
        assert!(is_scream_stretch_word("ОООООООО"));
        assert!(is_scream_stretch_word("ХАХАХАХА!"));
        assert!(!is_scream_stretch_word("длинношеее"));

        // Чистые крики в узком вертикальном баббле не схлопываются до 2 букв
        assert_eq!(
            compact_scream_for_narrow_bubble("АААААААААА!", 70, 240),
            "АААААААА!"
        );

        for scream in ["АААААААААА!", "ОООООООО!", "Whaaaaaaat?!", "ХАХАХАХА!"]
        {
            let lines =
                auto_diamond_wrap_lines(scream, 50.0, |s| (s.chars().count() as f32) * 10.0);
            assert!(
                lines.len() >= 2,
                "expected scream {scream:?} to wrap across >=2 lines at 50px, got {lines:?}"
            );
            for l in &lines {
                assert!(
                    !l.contains('-'),
                    "scream line must wrap WITHOUT hyphens, got {lines:?}"
                );
                assert!(
                    l.chars().filter(|c| c.is_alphabetic()).count() >= 2,
                    "scream line must not leave 1-letter orphan: {lines:?}"
                );
            }
            assert_eq!(lines.join(""), scream);
        }

        // 3. Предлоги и форма овала: "в" и "с" не зависают на конце нефинальной строки
        let ru_lines = auto_diamond_wrap_lines(
            "Я пошёл гулять в лес с другом",
            160.0,
            |s| (s.chars().count() as f32) * 10.0,
        );
        for line in ru_lines.iter().take(ru_lines.len().saturating_sub(1)) {
            let last_w = line.split_whitespace().last().unwrap_or("");
            assert!(
                !matches!(last_w, "в" | "с"),
                "hanging preposition {last_w:?} at end of line in {ru_lines:?}"
            );
        }
    }

    #[test]
    fn test_renderer_skips_unchanged_translation_block() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);
        let img = image::RgbImage::from_pixel(240, 160, image::Rgb([245, 245, 245]));
        let mut blocks = vec![TextBlock {
            id: 1,
            bbox: [20, 20, 220, 140],
            original_text: "Family Restaurant".into(),
            translated_text: "Family Restaurant".into(),
            is_free_text: true,
            ..Default::default()
        }];
        let res = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render_page");
        assert_eq!(res.blocks_rendered, 0);
        assert_eq!(res.rendered.as_raw(), img.as_raw());
    }

    #[test]
    fn test_taskmaster_never_double_hyphenates_and_splits_on_morpheme() {
        let parts = hyphenate_word("taskmaster!");
        assert_eq!(
            parts.first().map(String::as_str),
            Some("task"),
            "expected morpheme split starting with 'task', got {parts:?}"
        );

        let wrapped = auto_diamond_wrap_lines("SHE WAS A TOTAL TASKMASTER!", 56.0, |s| {
            (s.chars().count() as f32) * 10.0
        });
        let consecutive_hy = wrapped
            .windows(2)
            .any(|w| w[0].ends_with('-') && w[1].ends_with('-'));
        assert!(
            !consecutive_hy,
            "TASKMASTER! must never split across 3 lines with two consecutive hyphens: {wrapped:?}"
        );

        let (bw, bh) = (107usize, 245usize);
        let mut oval = vec![0u8; bw * bh];
        let cx = bw as f32 * 0.5;
        let cy = bh as f32 * 0.5;
        let rx = bw as f32 * 0.44;
        let ry = bh as f32 * 0.44;
        for y in 0..bh {
            let dy = (y as f32 + 0.5 - cy) / ry;
            for x in 0..bw {
                let dx = (x as f32 + 0.5 - cx) / rx;
                if dx * dx + dy * dy <= 1.0 {
                    oval[y * bw + x] = 255;
                }
            }
        }
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let font_path = fonts_dir.join("cc-wild-words-roman.ttf");
        let cache = FontCache::new();
        let lay = if font_path.is_file() {
            let font = cache.load_font(&font_path).expect("load cc-wild-words");
            solve_bubble_layout_anchored(
                "SHE WAS A TOTAL TASKMASTER!",
                &oval,
                bw,
                bh,
                12,
                32,
                None,
                Some(17),
                true,
                |s, fs, sx| measure_text_width_scaled(&font, fs, sx, s),
            )
        } else {
            solve_bubble_layout_anchored(
                "SHE WAS A TOTAL TASKMASTER!",
                &oval,
                bw,
                bh,
                12,
                32,
                None,
                Some(17),
                true,
                |s, fs, sx| (s.chars().count() as f32) * fs * 0.58 * sx,
            )
        };
        let hy_cnt = lay.lines.iter().filter(|l| l.ends_with('-')).count();
        assert!(
            hy_cnt <= 1,
            "expected at most 1 hyphenated line in 107x245 bubble, got {:?}",
            lay.lines
        );
    }

    #[test]
    fn test_spread_aside_auto_rescue_never_panics() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);

        // Двойной разворот 1280x904 (как стр. #3): anchor_fs = 14, для Aside pass1_max_fs = 12
        let img = image::RgbImage::from_pixel(1280, 904, image::Rgb([255, 255, 255]));
        let mut blocks = vec![TextBlock {
            id: 1,
            bbox: [152, 496, 190, 581],
            bubble_polygon: Some(vec![[152, 496], [190, 496], [190, 581], [152, 581]]),
            original_text: "は〜…".into(),
            translated_text: "(I totally forgot what happened that night...)".into(),
            style_preset: "aside".into(),
            ..Default::default()
        }];
        let opts = RenderOptions {
            min_font_size: 12,
            max_font_size: 32,
            ..Default::default()
        };
        let res = engine
            .render_page(&img, &mut blocks, &opts)
            .expect("spread aside render_page must not panic");
        assert_eq!(res.blocks_rendered, 1);

        // Перевёрнутые границы min_font_size > max_font_size также не должны паниковать
        let mut inverted_blocks = vec![TextBlock {
            id: 2,
            bbox: [152, 496, 190, 581],
            bubble_polygon: Some(vec![[152, 496], [190, 496], [190, 581], [152, 581]]),
            original_text: "は〜…".into(),
            translated_text: "(Sigh...)".into(),
            style_preset: "aside".into(),
            ..Default::default()
        }];
        let inverted_opts = RenderOptions {
            min_font_size: 20,
            max_font_size: 12,
            ..Default::default()
        };
        let res_inv = engine
            .render_page(&img, &mut inverted_blocks, &inverted_opts)
            .expect("inverted min/max font bounds must not panic");
        assert_eq!(res_inv.blocks_rendered, 1);
    }

    #[test]
    fn expansion_only_uses_blank_space() {
        let engine =
            RustRendererEngine::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fonts"));
        let mut img = image::RgbImage::from_pixel(260, 240, image::Rgb([255; 3]));
        let b = TextBlock {
            bbox: [80, 60, 180, 180],
            original_text: "原文".into(),
            translated_text:
                "Something far longer than a typical small bubble can comfortably fit.".into(),
            ..Default::default()
        };
        let draw = |img: &image::RgbImage, mode: &str| {
            let opts = RenderOptions {
                overflow_mode: mode.into(),
                min_font_size: 16,
                ..Default::default()
            };
            engine
                .render_page(img, &mut [b.clone()], &opts)
                .unwrap()
                .rendered
        };
        assert!(draw(&img, "expand_bubble") != draw(&img, "shrink"));
        let neighbor = TextBlock {
            bbox: [181, 60, 231, 180],
            ..b.clone()
        };
        assert!(
            crate::transform::expand(&img, &[b.clone(), neighbor], &[false, false], 0).is_none()
        );
        img.put_pixel(184, 120, image::Rgb([0; 3]));
        assert!(draw(&img, "expand_bubble") == draw(&img, "shrink"));
    }
    #[test]
    fn angle_output_matches_css_direction_in_saved_png() {
        let engine =
            RustRendererEngine::new(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fonts"));
        for text in ["ПРИВЕТ", "HELLO"] {
            let draw = |angle| {
                let mut blocks = [TextBlock {
                    bbox: [40, 30, 260, 250],
                    original_text: "原文".into(),
                    translated_text: text.into(),
                    angle,
                    font_size: Some(24),
                    bg_style: "box".into(),
                    bg_color: Some("#FFDDBB".into()),
                    stroke_color: Some("#662222".into()),
                    stroke_width: Some(2),
                    ..Default::default()
                }];
                let img = image::RgbImage::from_pixel(300, 280, image::Rgb([255; 3]));
                let result = engine
                    .render_page(&img, &mut blocks, &RenderOptions::default())
                    .unwrap();
                let mut buf = std::io::Cursor::new(vec![]);
                result
                    .rendered
                    .write_to(&mut buf, image::ImageFormat::Png)
                    .unwrap();
                image::load_from_memory(&buf.into_inner())
                    .unwrap()
                    .to_rgb8()
            };
            let straight = draw(0.);
            for angle in [30., -30.] {
                let rotated = draw(angle);
                assert!(straight != rotated, "angle ignored");
                let mut slope = 0i64;
                for (x, y, _) in rotated.enumerate_pixels().filter(|(_, _, p)| p[2] < 245) {
                    assert!((40..260).contains(&x) && (30..250).contains(&y));
                    slope += (x as i64 - 150) * (y as i64 - 140);
                }
                assert!(slope as f32 * angle < 0., "CSS uses rotate(-angle)");
            }
        }
    }

    #[test]
    fn test_censor_square_procedural_glyph_preserved_and_rendered() {
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let font_path = fonts_dir.join("cc-wild-words-roman.ttf");
        if font_path.is_file() {
            let cache = FontCache::new();
            let font = cache.load_font(&font_path).expect("load cc-wild-words");
            assert_eq!(sanitize_text_for_font(&font, "■ro"), "■ro");
            assert_eq!(sanitize_text_for_font(&font, "█RO"), "■RO");
        }

        let engine = RustRendererEngine::new(fonts_dir);
        let img = image::RgbImage::from_pixel(160, 120, image::Rgb([255, 255, 255]));
        let mut blocks = vec![TextBlock {
            id: 1,
            bbox: [20, 20, 120, 90],
            bubble_polygon: Some(vec![[20, 20], [120, 20], [120, 90], [20, 90]]),
            original_text: "■郎".into(),
            translated_text: "■ro".into(),
            ..Default::default()
        }];
        let res = engine
            .render_page(&img, &mut blocks, &RenderOptions::default())
            .expect("render censor square");
        assert_eq!(res.blocks_rendered, 1);
        // Проверяем, что на белом фоне слева от "RO" действительно нарисовались тёмные пиксели квадрата ■
        let mut dark_px = 0usize;
        for y in 30..80 {
            for x in 30..90 {
                if res.rendered.get_pixel(x, y)[0] < 80 {
                    dark_px += 1;
                }
            }
        }
        assert!(dark_px > 40, "expected dark pixels for ■ro, got {dark_px}");
    }

    #[test]
    fn test_suppressed_matryoshka_parent_does_not_slice_child_double_bubbles() {
        // Регрессия `28.webp #4/#5 + #7`:
        // два сдвоенных баббла #4 (правый) и #5 (левый), поверх которых лежит подавленный
        // родитель-матрёшка #7. Скрытый #7 не должен распиливать полости #4 и #5 пополам!
        let fonts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);
        let img = image::RgbImage::from_pixel(600, 700, image::Rgb([255, 255, 255]));

        let make_pair = || {
            vec![
                TextBlock {
                    id: 4,
                    bbox: [200, 56, 361, 356],
                    text_bbox: Some([200, 116, 361, 354]),
                    bubble_polygon: Some(vec![[233, 65], [361, 65], [361, 356], [233, 356]]),
                    original_text: "俺はまだ正常だ大丈夫大丈夫".into(),
                    translated_text: "I'm still normal. It's okay, it's okay.".into(),
                    ..Default::default()
                },
                TextBlock {
                    id: 5,
                    bbox: [103, 161, 290, 509],
                    text_bbox: Some([112, 164, 287, 452]),
                    bubble_polygon: Some(vec![[110, 161], [250, 161], [250, 495], [110, 495]]),
                    original_text: "正常正常正常…".into(),
                    translated_text: "Normal, normal, normal…".into(),
                    ..Default::default()
                },
            ]
        };

        let opts = RenderOptions {
            min_font_size: 12,
            max_font_size: 32,
            ..Default::default()
        };

        let mut clean_blocks = make_pair();
        let clean_res = engine
            .render_page(&img, &mut clean_blocks, &opts)
            .expect("render clean pair");
        assert_eq!(clean_res.blocks_rendered, 2);

        let mut with_ghost = make_pair();
        with_ghost.push(TextBlock {
            id: 7,
            bbox: [93, 55, 380, 546],
            original_text: "俺はまだ正常だ大丈夫大丈夫正常正常正常…".into(),
            translated_text: "I'm still normal. It's okay, okay. Normal, normal, normal…".into(),
            ..Default::default()
        });
        let ghost_res = engine
            .render_page(&img, &mut with_ghost, &opts)
            .expect("render pair with suppressed parent");
        assert_eq!(ghost_res.blocks_rendered, 2);
        assert_eq!(
            with_ghost[2].rendered_font_size, None,
            "matryoshka parent #7 must stay suppressed"
        );
        assert_eq!(
            with_ghost[0].rendered_font_size, clean_blocks[0].rendered_font_size,
            "suppressed parent must not shrink right bubble #4 font size"
        );
        assert_eq!(
            with_ghost[1].rendered_font_size, clean_blocks[1].rendered_font_size,
            "suppressed parent must not shrink left bubble #5 font size"
        );
    }

    #[test]
    fn ma12_3_slanted_cyrillic_sfx_glyph_check_neighbor_collision_and_no_double_render() {
        let fonts_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("fonts");
        let engine = RustRendererEngine::new(fonts_dir);
        let canvas = image::RgbImage::from_pixel(420, 320, image::Rgb([245, 245, 245]));

        let neighbor_bubble = TextBlock {
            id: 1,
            bbox: [20, 20, 150, 110],
            original_text: "こんにちは".into(),
            translated_text: "Привет!".into(),
            ..Default::default()
        };
        let free_sfx_block = TextBlock {
            id: 2,
            bbox: [200, 140, 360, 220],
            is_free_text: true,
            original_text: "ドクン".into(),
            translated_text: "ТУК-ТУК".into(),
            ..Default::default()
        };

        // 1. Slanted Cyrillic SFX that replaces linked_block_id=2 (must NOT double-render block #2)
        let sfx = miko_core::SfxLayerItem {
            id: "sfx_1".into(),
            candidate_id: Some("cand_1".into()),
            outcome: miko_core::SfxOutcome::ReplaceRussian,
            rect: [200, 140, 360, 220],
            background_layer_id: Some("layer_bg_1".into()),
            source_original_text: Some("ドクン".into()),
            text: "БАБАХ!".into(),
            pos: [280.0, 180.0],
            angle: -20.0,
            scale: 1.15,
            font_size: 36,
            font_family: Some("BalsamiqSans-Bold.ttf".into()),
            fill_color: "#181820".into(),
            stroke_color: "#FFFFFF".into(),
            stroke_width: 4,
            enabled: true,
            linked_block_id: Some(2),
        };
        let mut blocks = vec![neighbor_bubble.clone(), free_sfx_block.clone()];
        let (res, sfx_rep) = engine
            .render_page_with_sfx(
                &canvas,
                &mut blocks,
                std::slice::from_ref(&sfx),
                &RenderOptions::default(),
            )
            .expect("render with sfx");
        assert_eq!(
            res.blocks_rendered, 1,
            "linked SFX block #2 must be suppressed from normal typesetting to avoid duplication"
        );
        assert_eq!(sfx_rep.rendered_count, 1);
        assert!(sfx_rep.reports[0].valid);
        assert!(sfx_rep.reports[0].font_supports_cyrillic);
        assert!(sfx_rep.reports[0].missing_glyphs.is_empty());
        assert!(sfx_rep.reports[0].neighbor_collisions.is_empty());

        // Verify dark slanted Cyrillic ink appeared near pos=[280,180] and distant corner remained untouched
        let mut sfx_dark_px = 0usize;
        for y in 145..215u32 {
            for x in 205..355u32 {
                if res.rendered.get_pixel(x, y)[0] < 80 {
                    sfx_dark_px += 1;
                }
            }
        }
        assert!(
            sfx_dark_px >= 120,
            "expected visible slanted Cyrillic SFX pixels, got {sfx_dark_px}"
        );
        assert_eq!(res.rendered.get_pixel(410, 310).0, [245, 245, 245]);

        // 2. Moving SFX over neighbor_bubble must trigger neighbor_collisions!
        let mut colliding = sfx.clone();
        colliding.pos = [85.0, 65.0];
        let val_coll = engine.validate_sfx_item(&colliding, (420, 320), &blocks, None);
        assert!(
            val_coll.neighbor_collisions.iter().any(|c| c.block_id == 1),
            "overlapping neighbor speech bubble #1 must be reported: {val_coll:?}"
        );

        // 3. Using an unsupported glyph must be reported in missing_glyphs
        let mut bad_glyph = sfx;
        bad_glyph.text = "БАБАХ\u{1F9E8}".into(); // firecracker emoji missing in BalsamiqSans
        let val_bad = engine.validate_sfx_item(&bad_glyph, (420, 320), &blocks, None);
        assert!(!val_bad.missing_glyphs.is_empty());
        assert!(!val_bad.valid);
    }
}
