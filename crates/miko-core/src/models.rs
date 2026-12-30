use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MaskStroke {
    pub x: i32,
    pub y: i32,
    pub r: i32,
    pub mode: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextBlock {
    pub id: i64,
    pub bbox: [i32; 4],
    #[serde(default)]
    pub clean_bbox: Option<[i32; 4]>,
    #[serde(default)]
    pub text_bbox: Option<[i32; 4]>,
    #[serde(default)]
    pub bubble_polygon: Option<Vec<[i32; 2]>>,
    #[serde(default)]
    pub bbox_modified: bool,
    #[serde(default)]
    pub clean_bbox_modified: bool,
    #[serde(default)]
    pub bbox_resized: bool,
    #[serde(default)]
    pub is_merged_bubble: bool,
    #[serde(default = "default_confidence")]
    pub confidence: f32,
    #[serde(default)]
    pub original_text: String,
    /// Leading kanji name and its separately recognized small kana column.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub furigana: Option<[String; 2]>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub recovered_text: bool,
    #[serde(default)]
    pub romaji_text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub romaji_source: Option<String>,
    #[serde(default)]
    pub translated_text: String,
    /// A local model produced the draft. Keep it out of future hybrid cloud context.
    #[serde(default)]
    pub translation_local: bool,
    #[serde(default)]
    pub is_free_text: bool,
    #[serde(default)]
    pub is_deleted: bool,
    #[serde(default)]
    pub font_size: Option<i32>,
    #[serde(default)]
    pub rendered_font_size: Option<i32>,
    #[serde(default)]
    pub font_family: Option<String>,
    #[serde(default)]
    pub text_color: Option<String>,
    #[serde(default)]
    pub stroke_color: Option<String>,
    #[serde(default)]
    pub stroke_width: Option<i32>,
    #[serde(default = "default_align")]
    pub align: String,
    #[serde(default)]
    pub angle: f32,
    #[serde(default = "default_style_preset")]
    pub style_preset: String,
    #[serde(default = "default_bg_style")]
    pub bg_style: String,
    #[serde(default)]
    pub bg_color: Option<String>,
    #[serde(default)]
    pub bg_padding: Option<i32>,
    #[serde(default)]
    pub overflow_mode: Option<String>,
    #[serde(default)]
    pub safe_bbox: Option<[i32; 4]>,
    #[serde(default)]
    pub bubble_bbox: Option<[i32; 4]>,
    #[serde(default)]
    pub lir_bbox: Option<[i32; 4]>,
    #[serde(default)]
    pub mask_dilate: Option<u8>,
    #[serde(default)]
    pub custom_mask_strokes: Option<Vec<MaskStroke>>,
    #[serde(default)]
    pub skip_reason: Option<String>,
}

fn default_confidence() -> f32 {
    1.0
}

fn default_align() -> String {
    "center".to_string()
}

fn default_style_preset() -> String {
    "dialogue".to_string()
}

fn default_bg_style() -> String {
    "none".to_string()
}

impl Default for TextBlock {
    fn default() -> Self {
        Self {
            id: 1,
            bbox: [0, 0, 0, 0],
            clean_bbox: None,
            text_bbox: None,
            bubble_polygon: None,
            bbox_modified: false,
            clean_bbox_modified: false,
            bbox_resized: false,
            is_merged_bubble: false,
            confidence: 1.0,
            original_text: String::new(),
            romaji_text: String::new(),
            furigana: None,
            recovered_text: false,
            romaji_source: None,
            translated_text: String::new(),
            translation_local: false,
            is_free_text: false,
            is_deleted: false,
            font_size: None,
            rendered_font_size: None,
            font_family: None,
            text_color: None,
            stroke_color: None,
            stroke_width: None,
            align: default_align(),
            angle: 0.0,
            style_preset: default_style_preset(),
            bg_style: default_bg_style(),
            bg_color: None,
            bg_padding: None,
            overflow_mode: None,
            safe_bbox: None,
            bubble_bbox: None,
            lir_bbox: None,
            mask_dilate: None,
            custom_mask_strokes: None,
            skip_reason: None,
        }
    }
}

/// Нормализует `clean_bbox`, `bubble_polygon`, `mask_dilate` и флаги модификации,
/// гарантируя, что сдвиг `bbox` не сбрасывает `clean_bbox_modified` и полигон.
pub fn normalize_clean_bbox(block: &mut TextBlock) {
    let cb = match block.clean_bbox {
        Some(c) => c,
        None => block.bbox,
    };
    block.clean_bbox = Some(cb);
    block.bbox_modified = block.bbox_modified || (cb != block.bbox);

    let cw = cb[2] - cb[0];
    let ch = cb[3] - cb[1];
    let nw = block.bbox[2] - block.bbox[0];
    let nh = block.bbox[3] - block.bbox[1];
    block.bbox_resized = block.bbox_resized || (nw - cw).abs() >= 3 || (nh - ch).abs() >= 3;

    if block.is_free_text || block.clean_bbox_modified {
        block.bubble_polygon = None;
    } else if let Some(ref mut poly) = block.bubble_polygon {
        if poly.len() > 256 {
            poly.truncate(256);
        }
        if poly.len() < 3 {
            block.bubble_polygon = None;
        }
    }

    if let Some(d) = block.mask_dilate {
        block.mask_dilate = if d == 0 { None } else { Some(d.clamp(1, 28)) };
    }

    if let Some(ref mut strokes) = block.custom_mask_strokes {
        for s in strokes.iter_mut() {
            s.r = s.r.clamp(1, 80);
            s.mode = if s.mode.trim().eq_ignore_ascii_case("erase") {
                "erase".to_string()
            } else {
                "add".to_string()
            };
        }
        if strokes.is_empty() {
            block.custom_mask_strokes = None;
        }
    }
}

/// Абсолютная площадь произвольного 2D-полигона по формуле шнурования Гаусса.
pub fn polygon_area_abs(poly: &[[i32; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum: i64 = 0;
    let n = poly.len();
    for i in 0..n {
        let [x1, y1] = poly[i];
        let [x2, y2] = poly[(i + 1) % n];
        sum += (x1 as i64) * (y2 as i64) - (x2 as i64) * (y1 as i64);
    }
    (sum.abs() as f64) * 0.5
}

/// Отсекает произвольный (в т.ч. невыпуклый) полигон по осевому прямоугольнику `rect = [x1, y1, x2, y2]`
/// методом Сазерленда–Ходжмана без превращения талии баббла в выпуклую оболочку.
pub fn clip_polygon_to_rect(poly: &[[i32; 2]], rect: [i32; 4]) -> Vec<[i32; 2]> {
    if poly.len() < 3 || rect[0] >= rect[2] || rect[1] >= rect[3] {
        return Vec::new();
    }
    let [rx1, ry1, rx2, ry2] = [
        rect[0] as f64,
        rect[1] as f64,
        rect[2] as f64,
        rect[3] as f64,
    ];

    let clip_plane = |pts: Vec<[f64; 2]>,
                      inside: &dyn Fn([f64; 2]) -> bool,
                      intersect: &dyn Fn([f64; 2], [f64; 2]) -> [f64; 2]|
     -> Vec<[f64; 2]> {
        if pts.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(pts.len() + 4);
        let mut prev = *pts.last().expect("non-empty");
        let mut prev_in = inside(prev);
        for &cur in &pts {
            let cur_in = inside(cur);
            if cur_in {
                if !prev_in {
                    out.push(intersect(prev, cur));
                }
                out.push(cur);
            } else if prev_in {
                out.push(intersect(prev, cur));
            }
            prev = cur;
            prev_in = cur_in;
        }
        out
    };

    let mut pts: Vec<[f64; 2]> = poly.iter().map(|&[x, y]| [x as f64, y as f64]).collect();

    // 1. x >= rx1
    pts = clip_plane(pts, &|p| p[0] >= rx1, &|a, b| {
        let dx = b[0] - a[0];
        let t = if dx.abs() > 1e-9 {
            (rx1 - a[0]) / dx
        } else {
            0.0
        };
        [rx1, a[1] + t * (b[1] - a[1])]
    });
    // 2. x <= rx2
    pts = clip_plane(pts, &|p| p[0] <= rx2, &|a, b| {
        let dx = b[0] - a[0];
        let t = if dx.abs() > 1e-9 {
            (rx2 - a[0]) / dx
        } else {
            0.0
        };
        [rx2, a[1] + t * (b[1] - a[1])]
    });
    // 3. y >= ry1
    pts = clip_plane(pts, &|p| p[1] >= ry1, &|a, b| {
        let dy = b[1] - a[1];
        let t = if dy.abs() > 1e-9 {
            (ry1 - a[1]) / dy
        } else {
            0.0
        };
        [a[0] + t * (b[0] - a[0]), ry1]
    });
    // 4. y <= ry2
    pts = clip_plane(pts, &|p| p[1] <= ry2, &|a, b| {
        let dy = b[1] - a[1];
        let t = if dy.abs() > 1e-9 {
            (ry2 - a[1]) / dy
        } else {
            0.0
        };
        [a[0] + t * (b[0] - a[0]), ry2]
    });

    let mut res: Vec<[i32; 2]> = Vec::with_capacity(pts.len());
    for p in pts {
        let q = [
            p[0].round().clamp(rx1, rx2) as i32,
            p[1].round().clamp(ry1, ry2) as i32,
        ];
        if res.last().copied() != Some(q) {
            res.push(q);
        }
    }
    if res.len() >= 2 && res.first() == res.last() {
        res.pop();
    }
    if res.len() < 3 || polygon_area_abs(&res) < 16.0 {
        return Vec::new();
    }
    res
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GlossaryEntry {
    pub src: String,
    pub dst: String,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AutoFixRaw {
    pub from: String,
    pub to: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CanonOverride {
    pub id: String,
    #[serde(default = "default_canon_category")]
    pub category: String,
    #[serde(default)]
    pub jp: Vec<String>,
    #[serde(default)]
    pub expand_kana: bool,
    #[serde(default)]
    pub jp_regex: Option<String>,
    #[serde(default)]
    pub en: String,
    #[serde(default)]
    pub en_alts: Vec<String>,
    #[serde(default)]
    pub forbid_en: Vec<String>,
    #[serde(default)]
    pub required_en_any: Vec<String>,
    #[serde(default)]
    pub auto_fix: Vec<AutoFixRaw>,
    #[serde(default)]
    pub note: String,
    #[serde(default = "default_canon_priority")]
    pub priority: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_canon_category() -> String {
    "act".to_string()
}

fn default_canon_priority() -> i32 {
    80
}

fn default_true() -> bool {
    true
}

fn default_qa_linter_mode() -> String {
    "fix_and_retry".to_string()
}

fn default_lookahead_lines() -> u32 {
    4
}

fn default_reserve_mib() -> u32 {
    2048
}

fn default_local_num_ctx() -> u32 {
    8192
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub selected_model: String,
    pub unsloth_url: String,
    #[serde(skip_serializing)]
    pub unsloth_api_key: String,
    pub auto_save_web_pages: bool,
    pub auto_export_chapter_book: bool,
    #[serde(default)]
    pub auto_story_after_translation: bool,
    #[serde(default)]
    pub auto_story_types: Vec<String>,
    pub web_save_dir: String,
    pub text_filter_mode: String,
    pub skip_sighs: bool,
    pub skip_sfx: bool,
    pub detect_free_text: bool,
    pub min_text_length: u32,
    pub min_font_size: u32,
    pub max_font_size: u32,
    pub font_scale_pct: u32,
    pub default_font: String,
    pub uppercase: bool,
    pub overflow_mode: String,
    pub batch_pages: u32,
    pub translation_profile: String,
    pub pipeline_mode: String,
    pub use_image_context: bool,
    pub local_fallback_model_multilang: String,
    pub anti_censorship_prompt: bool,
    pub anti_censorship_custom_prompt: String,
    #[serde(default)]
    pub custom_system_prompt: String,
    #[serde(default)]
    pub custom_context_prompt: String,
    #[serde(default = "default_prompt_preset_id")]
    pub prompt_preset_id: String,
    #[serde(default = "default_true")]
    pub adult_canon_en: bool,
    #[serde(default = "default_true")]
    pub chapter_prepass: bool,
    #[serde(default = "default_true")]
    pub name_lock: bool,
    #[serde(default = "default_true")]
    pub fast_dict_enabled: bool,
    #[serde(default = "default_true")]
    pub jmnedict_enabled: bool,
    #[serde(default = "default_qa_linter_mode")]
    pub qa_linter_mode: String,
    #[serde(default = "default_lookahead_lines")]
    pub lookahead_lines: u32,
    pub preflight_nsfw_split: bool,
    pub cloud_only_no_local_fallback: bool,
    pub cloud_fallback_model: String,
    pub ultra_proofread_mode: String,
    #[serde(default = "default_local_num_ctx")]
    pub local_num_ctx: u32,
    #[serde(default = "default_reserve_mib")]
    pub llamacpp_reserve_mib: u32,
    #[serde(default)]
    pub llamacpp_n_cpu_moe: u32,
    #[serde(default)]
    pub comfyui_enabled: bool,
    #[serde(default = "default_comfyui_host")]
    pub comfyui_host: String,
    #[serde(default = "default_comfyui_port")]
    pub comfyui_port: u16,
    #[serde(default)]
    pub comfyui_checkpoint: String,
    #[serde(default = "default_comfyui_profile_id")]
    pub comfyui_profile_id: String,
    #[serde(skip_serializing, default)]
    pub hf_token: String,
    pub ui_settings: serde_json::Value,
    pub glossary: Vec<GlossaryEntry>,
}

fn default_comfyui_host() -> String {
    "127.0.0.1".to_string()
}

fn default_comfyui_port() -> u16 {
    8188
}

fn default_comfyui_profile_id() -> String {
    "sdxl_inpaint_v1".to_string()
}

/// R06 / MA-14.1: Strict loopback-only host/port validation for local ComfyUI.
/// Rejects schemes, credentials, paths, proxies, external hosts, and privileged ports (< 1024).
pub fn validate_comfyui_endpoint(host: &str, port: u16) -> Result<(String, u16), String> {
    let raw = host.trim();
    if raw.is_empty()
        || raw.contains("://")
        || raw.contains('@')
        || raw.contains('/')
        || raw.contains('\\')
        || raw.contains('?')
        || raw.contains('#')
        || raw.bytes().any(|b| b.is_ascii_whitespace() || b < 0x20)
    {
        return Err(
            "Адрес ComfyUI должен содержать только локальный loopback-хост (127.0.0.1, ::1 или localhost) без пути, логина и параметров"
                .into(),
        );
    }
    let stripped = raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw);
    let normalized = if stripped.eq_ignore_ascii_case("localhost") {
        "localhost".to_string()
    } else if let Ok(ip) = stripped.parse::<std::net::IpAddr>() {
        if !ip.is_loopback() {
            return Err(format!(
                "Внешний адрес '{raw}' запрещён: ComfyUI разрешён только на loopback (127.0.0.1 / ::1 / localhost)"
            ));
        }
        ip.to_string()
    } else {
        return Err(format!(
            "Хост '{raw}' запрещён: разрешены только локальные loopback-адреса 127.0.0.1, ::1 или localhost"
        ));
    };
    if port < 1024 {
        return Err("Порт ComfyUI должен быть в диапазоне 1024..=65535".into());
    }
    Ok((normalized, port))
}

/// MA-14.2: Validates logical checkpoint identifier (no absolute paths, UNC, traversal, or control chars).
pub fn validate_comfyui_checkpoint_id(id: &str) -> Result<String, String> {
    let clean = id.trim();
    if clean.is_empty() {
        return Ok(String::new());
    }
    if clean.len() > 256
        || clean.contains('\0')
        || clean.bytes().any(|b| b < 0x20)
        || clean.starts_with('/')
        || clean.starts_with('\\')
        || clean.contains("..")
        || clean.contains(':')
    {
        return Err(
            "Некорректный идентификатор чекпоинта ComfyUI: запрещены абсолютные пути и '..'".into(),
        );
    }
    Ok(clean.to_string())
}

fn default_prompt_preset_id() -> String {
    "standard".to_string()
}

impl AppConfig {
    pub const MAX_BATCH_PAGES: u32 = 100;
    pub fn batch_size(value: u32) -> u32 {
        value.clamp(1, Self::MAX_BATCH_PAGES)
    }

    pub fn update_provider(
        &mut self,
        url: Option<&str>,
        key: Option<&str>,
        clear: bool,
    ) -> Result<(), &'static str> {
        use crate::security::provider_origin;
        let next = url.unwrap_or(&self.unsloth_url).trim();
        let origin = provider_origin(next);
        let replacement = key.map(str::trim).filter(|s| !s.is_empty());
        if origin.is_none() && (!next.is_empty() || (!clear && replacement.is_some())) {
            return Err("Укажите адрес API с http:// или https:// без логина, пароля, параметров и фрагмента");
        }
        if clear || origin.is_none() || origin != provider_origin(&self.unsloth_url) {
            self.unsloth_api_key.clear();
        }
        if let Some(secret) = replacement.filter(|_| !clear) {
            self.unsloth_api_key = secret.to_owned();
        }
        self.unsloth_url = next.to_owned();
        Ok(())
    }

    /// A stale cloud model or a per-request override must not bypass the offline profile.
    pub fn translation_snapshot(&self) -> Self {
        let mut cfg = self.clone();
        if cfg
            .translation_profile
            .trim()
            .eq_ignore_ascii_case("local_only")
        {
            cfg.unsloth_url.clear();
            cfg.unsloth_api_key.clear();
            cfg.cloud_only_no_local_fallback = false;
        } else if cfg.cloud_only_no_local_fallback {
            cfg.preflight_nsfw_split = false;
        }
        cfg
    }

    pub fn resolve_default_font_path(&self, base_dir: &Path) -> Option<std::path::PathBuf> {
        let f = self.default_font.trim();
        if f.is_empty() || f.eq_ignore_ascii_case("auto") {
            return None;
        }
        let direct = Path::new(f);
        if direct.is_file() {
            return Some(direct.to_path_buf());
        }
        let in_fonts = base_dir.join("fonts").join(f);
        if in_fonts.is_file() {
            return Some(in_fonts);
        }
        None
    }

    pub fn default_with_base(base_dir: &Path) -> Self {
        Self {
            selected_model: "unsloth::deepseek-v4-flash".to_string(),
            unsloth_url: String::new(),
            unsloth_api_key: String::new(),
            auto_save_web_pages: true,
            auto_export_chapter_book: false,
            auto_story_after_translation: false,
            auto_story_types: vec!["annotation".into(), "synopsis".into(), "retelling".into()],
            web_save_dir: {
                let p = base_dir.join("Saved_Manga");
                let raw = p.to_string_lossy();
                raw.strip_prefix(r"\\?\").unwrap_or(&raw).to_string()
            },
            text_filter_mode: "dialogue_only".to_string(),
            skip_sighs: true,
            skip_sfx: true,
            detect_free_text: false,
            min_text_length: 2,
            min_font_size: 12,
            max_font_size: 32,
            font_scale_pct: 100,
            default_font: String::new(),
            uppercase: false,
            overflow_mode: "shrink".to_string(),
            batch_pages: 15,
            translation_profile: "balanced".to_string(),
            pipeline_mode: "balanced".to_string(),
            use_image_context: false,
            local_fallback_model_multilang: "auto".to_string(),
            anti_censorship_prompt: true,
            anti_censorship_custom_prompt: String::new(),
            custom_system_prompt: String::new(),
            custom_context_prompt: String::new(),
            prompt_preset_id: default_prompt_preset_id(),
            adult_canon_en: true,
            chapter_prepass: true,
            name_lock: true,
            fast_dict_enabled: true,
            jmnedict_enabled: true,
            qa_linter_mode: default_qa_linter_mode(),
            lookahead_lines: default_lookahead_lines(),
            preflight_nsfw_split: true,
            cloud_only_no_local_fallback: false,
            cloud_fallback_model: "auto".to_string(),
            ultra_proofread_mode: "selective".to_string(),
            local_num_ctx: default_local_num_ctx(),
            llamacpp_reserve_mib: default_reserve_mib(),
            llamacpp_n_cpu_moe: 0,
            comfyui_enabled: false,
            comfyui_host: default_comfyui_host(),
            comfyui_port: default_comfyui_port(),
            comfyui_checkpoint: String::new(),
            comfyui_profile_id: default_comfyui_profile_id(),
            hf_token: String::new(),
            ui_settings: serde_json::json!({}),
            glossary: Vec::new(),
        }
    }

    /// Сохраняет актуальные настройки в `config.json` атомарно (с сохранением пользовательских стеков и прочих полей).
    pub fn save_to_config_json(&self, base_dir: &Path) -> std::io::Result<()> {
        let cfg_path = base_dir.join("config.json");
        let mut root: serde_json::Value = match std::fs::read(&cfg_path) {
            Ok(raw) => serde_json::from_slice(&raw)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_json::json!({}),
            Err(e) => return Err(e),
        };
        if !root.is_object() {
            return Err(std::io::Error::other("Повреждён config.json"));
        }

        if let Some(obj) = root.as_object_mut() {
            obj.insert(
                "selected_model".into(),
                serde_json::json!(self.selected_model),
            );
            obj.insert("unsloth_url".into(), serde_json::json!(self.unsloth_url));
            if self.unsloth_api_key.is_empty() {
                obj.remove("unsloth_api_key_origin");
            } else {
                obj.insert(
                    "unsloth_api_key_origin".into(),
                    serde_json::json!(crate::security::provider_origin(&self.unsloth_url)),
                );
            }
            obj.insert(
                "unsloth_api_key".into(),
                serde_json::json!(self.unsloth_api_key),
            );
            obj.insert(
                "auto_save_web_pages".into(),
                serde_json::json!(self.auto_save_web_pages),
            );
            obj.insert(
                "auto_export_chapter_book".into(),
                serde_json::json!(self.auto_export_chapter_book),
            );
            obj.insert(
                "auto_story_after_translation".into(),
                serde_json::json!(self.auto_story_after_translation),
            );
            obj.insert(
                "auto_story_types".into(),
                serde_json::json!(self.auto_story_types),
            );
            obj.insert("web_save_dir".into(), serde_json::json!(self.web_save_dir));
            obj.insert(
                "text_filter_mode".into(),
                serde_json::json!(self.text_filter_mode),
            );
            obj.insert("skip_sighs".into(), serde_json::json!(self.skip_sighs));
            obj.insert("skip_sfx".into(), serde_json::json!(self.skip_sfx));
            obj.insert(
                "detect_free_text".into(),
                serde_json::json!(self.detect_free_text),
            );
            obj.insert(
                "min_text_length".into(),
                serde_json::json!(self.min_text_length),
            );
            obj.insert(
                "min_font_size".into(),
                serde_json::json!(self.min_font_size),
            );
            obj.insert(
                "max_font_size".into(),
                serde_json::json!(self.max_font_size),
            );
            obj.insert(
                "font_scale_pct".into(),
                serde_json::json!(self.font_scale_pct),
            );
            obj.insert("default_font".into(), serde_json::json!(self.default_font));
            obj.insert("uppercase".into(), serde_json::json!(self.uppercase));
            obj.insert(
                "overflow_mode".into(),
                serde_json::json!(self.overflow_mode),
            );
            obj.insert("batch_pages".into(), serde_json::json!(self.batch_pages));
            obj.insert(
                "translation_profile".into(),
                serde_json::json!(self.translation_profile),
            );
            obj.insert(
                "pipeline_mode".into(),
                serde_json::json!(self.pipeline_mode),
            );
            obj.insert(
                "use_image_context".into(),
                serde_json::json!(self.use_image_context),
            );
            obj.insert(
                "local_fallback_model_multilang".into(),
                serde_json::json!(self.local_fallback_model_multilang),
            );
            obj.insert(
                "anti_censorship_prompt".into(),
                serde_json::json!(self.anti_censorship_prompt),
            );
            obj.insert(
                "anti_censorship_custom_prompt".into(),
                serde_json::json!(self.anti_censorship_custom_prompt),
            );
            obj.insert(
                "custom_system_prompt".into(),
                serde_json::json!(self.custom_system_prompt),
            );
            obj.insert(
                "custom_context_prompt".into(),
                serde_json::json!(self.custom_context_prompt),
            );
            obj.insert(
                "prompt_preset_id".into(),
                serde_json::json!(self.prompt_preset_id),
            );
            obj.insert(
                "adult_canon_en".into(),
                serde_json::json!(self.adult_canon_en),
            );
            obj.insert(
                "chapter_prepass".into(),
                serde_json::json!(self.chapter_prepass),
            );
            obj.insert("name_lock".into(), serde_json::json!(self.name_lock));
            obj.insert(
                "fast_dict_enabled".into(),
                serde_json::json!(self.fast_dict_enabled),
            );
            obj.insert(
                "jmnedict_enabled".into(),
                serde_json::json!(self.jmnedict_enabled),
            );
            obj.insert(
                "qa_linter_mode".into(),
                serde_json::json!(self.qa_linter_mode),
            );
            obj.insert(
                "lookahead_lines".into(),
                serde_json::json!(self.lookahead_lines),
            );
            obj.insert(
                "preflight_nsfw_split".into(),
                serde_json::json!(self.preflight_nsfw_split),
            );
            obj.insert(
                "cloud_only_no_local_fallback".into(),
                serde_json::json!(self.cloud_only_no_local_fallback),
            );
            obj.insert(
                "cloud_fallback_model".into(),
                serde_json::json!(self.cloud_fallback_model),
            );
            obj.insert(
                "ultra_proofread_mode".into(),
                serde_json::json!(self.ultra_proofread_mode),
            );
            obj.insert(
                "local_num_ctx".into(),
                serde_json::json!(self.local_num_ctx),
            );
            obj.insert(
                "llamacpp_reserve_mib".into(),
                serde_json::json!(self.llamacpp_reserve_mib),
            );
            obj.insert(
                "llamacpp_n_cpu_moe".into(),
                serde_json::json!(self.llamacpp_n_cpu_moe),
            );
            obj.insert(
                "comfyui_enabled".into(),
                serde_json::json!(self.comfyui_enabled),
            );
            obj.insert("comfyui_host".into(), serde_json::json!(self.comfyui_host));
            obj.insert("comfyui_port".into(), serde_json::json!(self.comfyui_port));
            obj.insert(
                "comfyui_checkpoint".into(),
                serde_json::json!(self.comfyui_checkpoint),
            );
            obj.insert(
                "comfyui_profile_id".into(),
                serde_json::json!(self.comfyui_profile_id),
            );
            obj.insert("hf_token".into(), serde_json::json!(self.hf_token));
            if self.ui_settings.is_object() {
                obj.insert("ui_settings".into(), self.ui_settings.clone());
            }
            if let Ok(g_val) = serde_json::to_value(&self.glossary) {
                obj.insert("glossary".into(), g_val);
            }
            let stack_entry = obj
                .entry("default_model_stack".to_string())
                .or_insert_with(|| serde_json::json!({}));
            if let Some(st_obj) = stack_entry.as_object_mut() {
                st_obj.insert(
                    "translation_model".into(),
                    serde_json::json!(self.selected_model),
                );
                if !self.local_fallback_model_multilang.trim().is_empty()
                    && self.local_fallback_model_multilang != "auto"
                {
                    st_obj.insert(
                        "fallback_model".into(),
                        serde_json::json!(self.local_fallback_model_multilang),
                    );
                }
                st_obj.insert(
                    "pipeline_mode".into(),
                    serde_json::json!(self.pipeline_mode),
                );
                st_obj.insert(
                    "translation_profile".into(),
                    serde_json::json!(self.translation_profile),
                );
            }
        }

        let body = serde_json::to_vec_pretty(&root).map_err(std::io::Error::other)?;
        crate::atomic::atomic_write(&cfg_path, &body)
    }

    /// Читает безопасные дефолты из config.json без раскрытия секретных ключей наружу.
    pub fn load_defaults_from_config_json(base_dir: &Path) -> Self {
        let mut cfg = Self::default_with_base(base_dir);
        let cfg_path = base_dir.join("config.json");
        let Ok(raw) = std::fs::read_to_string(cfg_path) else {
            return cfg;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return cfg;
        };
        let Some(obj) = val.as_object() else {
            return cfg;
        };

        let pick_str = |k: &str| obj.get(k).and_then(|v| v.as_str()).map(str::to_string);
        let pick_bool = |k: &str| obj.get(k).and_then(|v| v.as_bool());
        let pick_u32 = |k: &str| {
            obj.get(k)
                .and_then(|v| v.as_u64())
                .and_then(|n| u32::try_from(n).ok())
        };

        if let Some(v) = pick_str("selected_model") {
            cfg.selected_model = v;
        }
        if let Some(url) = pick_str("unsloth_url") {
            if let Some(origin) = crate::security::provider_origin(&url) {
                cfg.unsloth_url = url.trim().to_owned();
                // Legacy files store the pair without an origin. Bind that pair
                // on the next save. Reject a changed URL in already bound files.
                if obj
                    .get("unsloth_api_key_origin")
                    .is_none_or(|saved| saved.as_str() == Some(origin.as_str()))
                {
                    cfg.unsloth_api_key = pick_str("unsloth_api_key").unwrap_or_default();
                }
            }
        }
        if let Some(v) = pick_bool("auto_save_web_pages") {
            cfg.auto_save_web_pages = v;
        }
        if let Some(v) = pick_bool("auto_export_chapter_book") {
            cfg.auto_export_chapter_book = v;
        }
        if let Some(v) = pick_bool("auto_story_after_translation") {
            cfg.auto_story_after_translation = v;
        }
        if let Some(v) = obj.get("auto_story_types").and_then(|v| v.as_array()) {
            cfg.auto_story_types = v
                .iter()
                .filter_map(|item| item.as_str())
                .map(|item| item.trim().to_ascii_lowercase())
                .filter(|item| {
                    matches!(
                        item.as_str(),
                        "annotation"
                            | "synopsis"
                            | "retelling"
                            | "novelization"
                            | "characters"
                            | "timeline"
                            | "tags"
                            | "motives"
                            | "script"
                    )
                })
                .take(9)
                .collect();
        }
        if let Some(v) = pick_str("web_save_dir") {
            let clean = v.trim();
            if !clean.is_empty() {
                cfg.web_save_dir = clean.strip_prefix(r"\\?\").unwrap_or(clean).to_string();
            }
        }
        if let Some(v) = pick_str("text_filter_mode") {
            cfg.text_filter_mode = v;
        }
        if let Some(v) = pick_bool("skip_sighs") {
            cfg.skip_sighs = v;
        }
        if let Some(v) = pick_bool("skip_sfx") {
            cfg.skip_sfx = v;
        }
        if let Some(v) = pick_bool("detect_free_text") {
            cfg.detect_free_text = v;
        }
        if let Some(v) = pick_u32("min_text_length") {
            cfg.min_text_length = v.clamp(1, 50);
        }
        if let Some(v) = pick_u32("min_font_size") {
            cfg.min_font_size = v.clamp(6, 200);
        }
        if let Some(v) = pick_u32("max_font_size") {
            cfg.max_font_size = v.clamp(8, 300);
        }
        if let Some(v) = pick_u32("font_scale_pct") {
            cfg.font_scale_pct = v.clamp(65, 160);
        }
        if let Some(v) = pick_str("default_font") {
            cfg.default_font = v.trim().to_string();
        }
        if let Some(v) = pick_bool("uppercase") {
            cfg.uppercase = v;
        }
        if let Some(v) = pick_str("overflow_mode") {
            cfg.overflow_mode = v;
        }
        if let Some(v) = pick_u32("batch_pages") {
            cfg.batch_pages = Self::batch_size(v);
        }
        if let Some(v) = pick_str("translation_profile") {
            cfg.translation_profile = v;
        }
        if let Some(v) = pick_str("pipeline_mode") {
            cfg.pipeline_mode = v;
        }
        if let Some(v) = pick_bool("use_image_context") {
            cfg.use_image_context = v;
        }
        if let Some(v) = pick_str("local_fallback_model_multilang") {
            cfg.local_fallback_model_multilang = v;
        }
        if let Some(v) = pick_bool("anti_censorship_prompt") {
            cfg.anti_censorship_prompt = v;
        }
        if let Some(v) = pick_str("anti_censorship_custom_prompt") {
            cfg.anti_censorship_custom_prompt = v;
        }
        if let Some(v) = pick_str("custom_system_prompt") {
            cfg.custom_system_prompt = v;
        }
        if let Some(v) = pick_str("custom_context_prompt") {
            cfg.custom_context_prompt = v;
        }
        if let Some(v) = pick_str("prompt_preset_id") {
            if !v.trim().is_empty() {
                cfg.prompt_preset_id = v.trim().to_string();
            }
        }
        if let Some(v) = pick_bool("adult_canon_en") {
            cfg.adult_canon_en = v;
        }
        if let Some(v) = pick_bool("chapter_prepass") {
            cfg.chapter_prepass = v;
        }
        if let Some(v) = pick_bool("name_lock") {
            cfg.name_lock = v;
        }
        if let Some(v) = pick_bool("fast_dict_enabled") {
            cfg.fast_dict_enabled = v;
        }
        if let Some(v) = pick_bool("jmnedict_enabled") {
            cfg.jmnedict_enabled = v;
        }
        if let Some(v) = pick_str("qa_linter_mode") {
            let m = v.trim().to_ascii_lowercase();
            if matches!(m.as_str(), "off" | "fix" | "fix_and_retry") {
                cfg.qa_linter_mode = m;
            }
        }
        if let Some(v) = pick_u32("lookahead_lines") {
            cfg.lookahead_lines = v.clamp(0, 8);
        }
        if (cfg.local_fallback_model_multilang.trim().is_empty()
            || cfg.local_fallback_model_multilang == "auto")
            && obj.get("default_model_stack").is_some()
        {
            if let Some(fb) = obj
                .get("default_model_stack")
                .and_then(|s| s.get("fallback_model"))
                .and_then(|v| v.as_str())
            {
                if !fb.trim().is_empty() {
                    cfg.local_fallback_model_multilang = fb.trim().to_string();
                }
            }
        }
        if let Some(v) = pick_bool("preflight_nsfw_split") {
            cfg.preflight_nsfw_split = v;
        }
        if let Some(v) = pick_bool("cloud_only_no_local_fallback") {
            cfg.cloud_only_no_local_fallback = v;
        }
        if let Some(v) = pick_str("cloud_fallback_model") {
            cfg.cloud_fallback_model = v;
        }
        if let Some(v) = pick_str("ultra_proofread_mode") {
            cfg.ultra_proofread_mode = v;
        }
        if let Some(v) = pick_u32("local_num_ctx") {
            cfg.local_num_ctx = v.clamp(1024, 32768);
        }
        if let Some(v) = pick_u32("llamacpp_reserve_mib") {
            cfg.llamacpp_reserve_mib = v.clamp(1024, 8192);
        }
        if let Some(v) = pick_u32("llamacpp_n_cpu_moe") {
            cfg.llamacpp_n_cpu_moe = v.clamp(0, 128);
        }
        if let Some(v) = pick_bool("comfyui_enabled") {
            cfg.comfyui_enabled = v;
        }
        let raw_chost = pick_str("comfyui_host").unwrap_or_else(default_comfyui_host);
        let raw_cport = pick_u32("comfyui_port")
            .and_then(|p| u16::try_from(p).ok())
            .unwrap_or_else(default_comfyui_port);
        if let Ok((h, p)) = validate_comfyui_endpoint(&raw_chost, raw_cport) {
            cfg.comfyui_host = h;
            cfg.comfyui_port = p;
        } else {
            cfg.comfyui_enabled = false;
        }
        if let Some(v) = pick_str("comfyui_checkpoint") {
            if let Ok(clean) = validate_comfyui_checkpoint_id(&v) {
                cfg.comfyui_checkpoint = clean;
            }
        }
        if let Some(v) = pick_str("comfyui_profile_id") {
            let clean = v.trim();
            if clean == "sdxl_inpaint_v1" {
                cfg.comfyui_profile_id = clean.to_string();
            }
        }
        if let Some(v) = pick_str("hf_token") {
            cfg.hf_token = v.trim().to_string();
        }
        if let Some(v) = obj.get("ui_settings") {
            if v.is_object() {
                cfg.ui_settings = v.clone();
            }
        }
        if let Some(arr) = obj.get("glossary").and_then(|v| v.as_array()) {
            let mut g_out = Vec::new();
            for item in arr {
                if let Ok(entry) = serde_json::from_value::<GlossaryEntry>(item.clone()) {
                    let src = entry.src.trim().to_string();
                    let dst = entry.dst.trim().to_string();
                    if !src.is_empty() && !dst.is_empty() {
                        g_out.push(GlossaryEntry {
                            src,
                            dst,
                            note: entry.note.trim().to_string(),
                        });
                    }
                }
            }
            cfg.glossary = g_out;
        }
        cfg
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FolderJobState {
    #[serde(default)]
    pub sequence: u64,
    #[serde(default)]
    pub published: Vec<PublishedPage>,
    pub status: String,
    pub total: usize,
    pub done: usize,
    #[serde(default)]
    pub failed_files: Vec<String>,
    #[serde(default)]
    pub incomplete_files: Vec<String>,
    #[serde(default)]
    pub missing_blocks: usize,
    pub current: usize,
    pub elapsed_sec: u64,
    pub current_file: String,
    pub phase: String,
    pub active_model: String,
    pub folder_path: String,
    pub source_dir: String,
    pub output_dir: String,
    pub target_lang: String,
    pub message: String,
    pub logs: Vec<String>,
    pub live: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishedPage {
    pub filename: String,
    pub revision: u64,
    pub missing_blocks: usize,
}

impl Default for FolderJobState {
    fn default() -> Self {
        Self {
            sequence: 0,
            published: Vec::new(),
            status: "idle".to_string(),
            total: 0,
            done: 0,
            failed_files: Vec::new(),
            incomplete_files: Vec::new(),
            missing_blocks: 0,
            current: 0,
            elapsed_sec: 0,
            current_file: String::new(),
            phase: "idle".to_string(),
            active_model: String::new(),
            folder_path: String::new(),
            source_dir: String::new(),
            output_dir: String::new(),
            target_lang: "en".to_string(),
            message: format!("Готово к работе (Rust-ядро v{})", env!("CARGO_PKG_VERSION")),
            logs: Vec::new(),
            live: serde_json::json!({}),
        }
    }
}

#[inline]
pub fn is_cjk_kana_or_hangul_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF65..=0xFF9F).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x323af).contains(&cp)
        || (0x3005..=0x3007).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
        || (0x1100..=0x11FF).contains(&cp)
        || (0x3130..=0x318F).contains(&cp)
}

/// Возвращает `true`, если в строке присутствует хотя бы один японский, китайский или корейский символ.
pub fn has_cjk_kana_or_hangul(text: &str) -> bool {
    text.chars().any(is_cjk_kana_or_hangul_char)
}

/// A partial transcription must never count as a translated page.
pub fn complete_romaji(text: &str) -> bool {
    !has_cjk_kana_or_hangul(text)
        && text
            .chars()
            .any(|c| c.is_ascii_alphabetic() || "ĀāĪīŪūĒēŌō".contains(c))
        && text
            .chars()
            .all(|c| !c.is_alphabetic() || c.is_ascii_alphabetic() || "ĀāĪīŪūĒēŌō".contains(c))
}

/// Проверяет, написан ли исходный текст блока уже на целевом языке (или состоит только из цифр),
/// чтобы не переводить, не затирать и не перерисовывать английские вывески вроде `Family Restaurant` при переводе на `en`.
pub fn is_text_already_in_target_lang(text: &str, target_lang: &str) -> bool {
    let mut has_cjk = false;
    let mut has_cyrillic = false;
    let mut has_latin = false;
    let mut has_alnum = false;

    for ch in text.chars() {
        let cp = ch as u32;
        if is_cjk_kana_or_hangul_char(ch) {
            has_cjk = true;
            has_alnum = true;
        } else if (0x0400..=0x04FF).contains(&cp) {
            has_cyrillic = true;
            has_alnum = true;
        } else if ch.is_ascii_alphabetic()
            || (0x00C0..=0x024F).contains(&cp)
            || (0xFF21..=0xFF3A).contains(&cp)
            || (0xFF41..=0xFF5A).contains(&cp)
        {
            has_latin = true;
            has_alnum = true;
        } else if ch.is_alphanumeric() || (0xFF10..=0xFF19).contains(&cp) {
            has_alnum = true;
        }
    }

    if !has_alnum {
        return false;
    }
    if !has_cjk && !has_cyrillic && !has_latin {
        return true;
    }

    let lang = target_lang.trim().to_ascii_lowercase();
    if lang == "en" || lang.starts_with("en-") || lang.starts_with("en_") || lang == "romaji" {
        return !has_cjk && !has_cyrillic;
    }
    if lang == "ru" || lang.starts_with("ru-") || lang.starts_with("ru_") {
        return !has_cjk && !has_latin;
    }
    false
}

fn normalize_comparable_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.trim().chars() {
        let cp = ch as u32;
        let mapped = if (0xFF01..=0xFF5E).contains(&cp) {
            char::from_u32(cp - 0xFEE0).unwrap_or(ch)
        } else {
            match ch {
                '\u{3000}' => ' ',
                '’' | '‘' | 'ʼ' => '\'',
                '“' | '”' | '«' | '»' => '"',
                c if c.is_whitespace() => ' ',
                c => c,
            }
        };
        if mapped == ' ' {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else if matches!(mapped, '…' | '‥') {
            out.push_str("...");
            prev_space = false;
        } else {
            for lc in mapped.to_lowercase() {
                out.push(lc);
            }
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Возвращает `true`, если `translated_text` совпадает с `original_text` (без учёта регистра, ширины ASCII и лишних пробелов) —
/// такой блок бессмысленно затирать и рисовать поверх оригинала.
pub fn is_translation_effectively_unchanged(block: &TextBlock) -> bool {
    let orig = normalize_comparable_text(&block.original_text);
    let tr = normalize_comparable_text(&block.translated_text);
    !orig.is_empty() && !tr.is_empty() && orig.chars().any(|c| c.is_alphanumeric()) && orig == tr
}

// ---------------------------------------------------------------------------
// MA-10: Immutable redraw layers, pinned clean base, and SFX exclusion rects
// ---------------------------------------------------------------------------

/// Protected region that must remain untouched by standard cleaning (e.g., preserved SFX).
/// Coordinates use half-open integer rectangle `[x0, y0, x1, y1]` in original page space.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SfxExclusionRect {
    pub id: String,
    pub rect: [u32; 4],
    #[serde(default)]
    pub reason: String,
}

/// Pinned lossless cleaned base `B` stored under `<output_dir>/.miko/redraw/` (R03/MA-10.1).
/// Independent of the volatile clean cache so layers and rollbacks reproduce without ONNX.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CleanBaseRef {
    pub id: String,
    pub file: String,
    pub source_sha256: String,
    pub pixels_sha256: String,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_rgb8_format")]
    pub format: String,
    #[serde(default)]
    pub sfx_exclusion_hash: String,
    #[serde(default)]
    pub algo_version: String,
    #[serde(default)]
    pub clean_state_hash: String,
    #[serde(default)]
    pub created_at: u64,
}

fn default_rgb8_format() -> String {
    "rgb8".to_string()
}

/// Immutable accepted redraw layer stored under `<output_dir>/.miko/redraw/` (R03/MA-10.1).
/// Stores ready post-blend pixels for `rect` and binary/alpha mask `A` (never private prompts).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RedrawLayerRef {
    pub id: String,
    pub base_id: String,
    #[serde(default)]
    pub basis_revision: u64,
    #[serde(default)]
    pub predecessor_ids: Vec<String>,
    #[serde(default)]
    pub predecessor_sha256: String,
    pub source_sha256: String,
    pub base_pixels_sha256: String,
    /// Half-open `[x0, y0, x1, y1]` in original page pixel coordinates.
    pub rect: [u32; 4],
    pub pixels_file: String,
    pub mask_file: String,
    pub pixels_sha256: String,
    pub mask_sha256: String,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub method_version: String,
    #[serde(default)]
    pub origin: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub params: serde_json::Value,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub created_at: u64,
}

/// Validates that an artifact filename inside `.miko/redraw/` is a safe single-segment PNG name.
pub fn validate_redraw_artifact_name(name: &str) -> bool {
    if name.is_empty() || name.len() > 128 || !name.ends_with(".png") {
        return false;
    }
    if name.contains(['/', '\\', ':', '*', '?', '"', '|', '<', '>', '\0'])
        || name.starts_with('.')
        || name.contains("..")
    {
        return false;
    }
    name.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Deterministic SHA-256 over RGB8 decoded pixel buffer and dimensions (top-to-bottom).
pub fn compute_rgb_pixels_sha256(raw_rgb: &[u8], width: u32, height: u32) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"miko-rgb8-v1:");
    h.update(width.to_le_bytes());
    h.update(height.to_le_bytes());
    h.update(raw_rgb);
    hex::encode(h.finalize())
}

/// Deterministic SHA-256 over L8 decoded mask buffer and dimensions (top-to-bottom).
pub fn compute_l8_pixels_sha256(raw_l8: &[u8], width: u32, height: u32) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"miko-l8-v1:");
    h.update(width.to_le_bytes());
    h.update(height.to_le_bytes());
    h.update(raw_l8);
    hex::encode(h.finalize())
}

/// Deterministic fingerprint of active SFX cleaning exclusions (empty string when none).
pub fn compute_sfx_exclusion_hash(exclusions: &[SfxExclusionRect]) -> String {
    use sha2::{Digest, Sha256};
    if exclusions.is_empty() {
        return String::new();
    }
    let mut normalized: Vec<(&str, [u32; 4], &str)> = exclusions
        .iter()
        .map(|e| (e.id.as_str(), e.rect, e.reason.as_str()))
        .collect();
    normalized.sort();
    let encoded = serde_json::to_vec(&normalized).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(b"miko-sfx-excl-v1:");
    h.update(&encoded);
    hex::encode(h.finalize())
}

/// Combined SHA-256 of the base pixels and ordered predecessor layers (R03 dependency chain).
pub fn compute_predecessor_chain_sha256(
    base_pixels_sha256: &str,
    predecessors: &[RedrawLayerRef],
) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"miko-pred-v1:");
    h.update(base_pixels_sha256.as_bytes());
    for p in predecessors {
        h.update(b"|");
        h.update(p.id.as_bytes());
        h.update(b":");
        h.update(p.pixels_sha256.as_bytes());
        h.update(b":");
        h.update(p.mask_sha256.as_bytes());
        h.update(b":");
        for c in p.rect {
            h.update(c.to_le_bytes());
        }
        h.update(if p.enabled { b"1" } else { b"0" });
    }
    hex::encode(h.finalize())
}

/// Strips private prompt fields from layer parameters so prompts never land in manifests/layers.
pub fn sanitize_layer_params(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                let low = k.to_ascii_lowercase();
                if low.contains("prompt")
                    || low.contains("secret")
                    || low.contains("token")
                    || low == "messages"
                    || low == "api_key"
                {
                    continue;
                }
                out.insert(k.clone(), sanitize_layer_params(v));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(sanitize_layer_params).collect())
        }
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// MA-12: Redraw candidates, SFX outcomes & editable Cyrillic SFX layers
// ---------------------------------------------------------------------------

/// Visual/OCR candidate category for artist review (MA-12.1).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RedrawCandidateKind {
    FreeText,
    LargeSfx,
    CensorBar,
    Mosaic,
    ScanDefect,
}

impl RedrawCandidateKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FreeText => "free_text",
            Self::LargeSfx => "large_sfx",
            Self::CensorBar => "censor_bar",
            Self::Mosaic => "mosaic",
            Self::ScanDefect => "scan_defect",
        }
    }

    pub fn label_ru(self) -> &'static str {
        match self {
            Self::FreeText => "Свободная надпись",
            Self::LargeSfx => "Крупный звук (SFX)",
            Self::CensorBar => "Полоса (только ручная проверка 18+)",
            Self::Mosaic => "Мозаика (только ручная проверка 18+)",
            Self::ScanDefect => "Дефект скана",
        }
    }

    /// Bar/mosaic reconstruction is strictly restricted to explicitly verified regions on
    /// permissible adult artwork and banned from folder-wide / workflow application (D05/MA-12.2).
    pub fn is_restricted_occluded(self) -> bool {
        matches!(self, Self::CensorBar | Self::Mosaic)
    }
}

/// Lifecycle state of a detected candidate region (MA-12.1).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RedrawCandidateState {
    Proposed,
    Edited,
    Dismissed,
    ProtectedSfx,
    Applied,
}

/// Detected candidate area separated from translatable dialogue blocks (MA-12.1).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RedrawCandidate {
    pub id: String,
    pub kind: RedrawCandidateKind,
    pub reason: String,
    pub source: String,
    /// Half-open `[x0, y0, x1, y1]` in original page pixel coordinates.
    pub rect: [u32; 4],
    pub state: RedrawCandidateState,
    #[serde(default)]
    pub confidence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ocr_text: Option<String>,
    #[serde(default)]
    pub requires_adult_manual_confirm: bool,
    #[serde(default)]
    pub speculative_reconstruction: bool,
    #[serde(default)]
    pub crosses_strip_seam: bool,
    #[serde(default)]
    pub sfx_protect_suggested: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub art_class_hint: Option<String>,
    /// Optional tight row-major base64 mask (`0`/`255`, width*height == rect) from neural segmentation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seg_mask_b64: Option<String>,
}

/// Deterministic stable ID for a redraw candidate from kind, source, and coordinates.
pub fn make_redraw_candidate_id(kind: RedrawCandidateKind, source: &str, rect: [u32; 4]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"miko-cand-v1:");
    h.update(kind.as_str().as_bytes());
    h.update(b"|");
    h.update(source.as_bytes());
    for c in rect {
        h.update(c.to_le_bytes());
    }
    format!("cand_{}", &hex::encode(h.finalize())[..14])
}

/// Derives `SfxExclusionRect` list from candidates marked for SFX protection before cleaning.
/// When `include_suggested` is true, also protects un-dismissed `sfx_protect_suggested` candidates.
pub fn suggested_sfx_exclusions(
    candidates: &[RedrawCandidate],
    include_suggested: bool,
) -> Vec<SfxExclusionRect> {
    let mut out = Vec::new();
    for c in candidates {
        if c.state == RedrawCandidateState::Dismissed {
            continue;
        }
        let protect = c.state == RedrawCandidateState::ProtectedSfx
            || (include_suggested && c.sfx_protect_suggested);
        if !protect || c.rect[2] <= c.rect[0] || c.rect[3] <= c.rect[1] {
            continue;
        }
        out.push(SfxExclusionRect {
            id: format!("sfx_excl_{}", c.id),
            rect: c.rect,
            reason: if c.reason.trim().is_empty() {
                "Защита SFX до очистки".to_string()
            } else {
                c.reason.clone()
            },
        });
    }
    out
}

/// Three artist outcomes for an SFX region (MA-12.3).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SfxOutcome {
    KeepJapanese,
    Remove,
    ReplaceRussian,
}

impl SfxOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::KeepJapanese => "keep_japanese",
            Self::Remove => "remove",
            Self::ReplaceRussian => "replace_russian",
        }
    }

    pub fn label_ru(self) -> &'static str {
        match self {
            Self::KeepJapanese => "Оставить японский",
            Self::Remove => "Удалить",
            Self::ReplaceRussian => "Заменить русским",
        }
    }
}

/// Editable standalone SFX localization layer stored separately from `TextBlock` (MA-12.3).
/// Rendered after regular typesetting without touching bubble layout or duplicating dialogue.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SfxLayerItem {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_id: Option<String>,
    pub outcome: SfxOutcome,
    /// Original SFX region `[x0, y0, x1, y1]` in page pixels.
    pub rect: [u32; 4],
    /// Accepted redraw background layer ID (mandatory before `Remove` or `ReplaceRussian`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_layer_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_original_text: Option<String>,
    #[serde(default)]
    pub text: String,
    /// Center position `[x, y]` in original page pixel coordinates.
    pub pos: [f32; 2],
    #[serde(default)]
    pub angle: f32,
    #[serde(default = "default_sfx_scale")]
    pub scale: f32,
    #[serde(default = "default_sfx_font_size")]
    pub font_size: i32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_family: Option<String>,
    #[serde(default = "default_sfx_fill")]
    pub fill_color: String,
    #[serde(default = "default_sfx_stroke")]
    pub stroke_color: String,
    #[serde(default = "default_sfx_stroke_width")]
    pub stroke_width: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Optional suppressed dialogue block ID replaced by this SFX layer (prevents double render).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub linked_block_id: Option<i64>,
}

fn default_sfx_scale() -> f32 {
    1.0
}

fn default_sfx_font_size() -> i32 {
    34
}

fn default_sfx_fill() -> String {
    "#141418".to_string()
}

fn default_sfx_stroke() -> String {
    "#FFFFFF".to_string()
}

fn default_sfx_stroke_width() -> i32 {
    4
}

/// Deterministic SHA-256 fingerprint over active editable SFX layers for `final_render_key`.
pub fn compute_sfx_layers_hash(layers: &[SfxLayerItem]) -> String {
    use sha2::{Digest, Sha256};
    if layers.is_empty() {
        return String::new();
    }
    let encoded = serde_json::to_vec(layers).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(b"miko-sfx-layers-v1:");
    h.update(&encoded);
    hex::encode(h.finalize())
}
