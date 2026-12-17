//! Common effective translation policy for a page, a chapter or an explicit edit.
use crate::{
    folder_job::{natural_cmp, output_dir_for_folder, unwrap_source_folder},
    page_store as store, AppState,
};
use miko_core::{AppConfig, GlossaryEntry, TextBlock};
use miko_translator::{
    merge_glossaries, ChapterAnalysis, QaMode, TranslateBatchRequest, TranslateBatchResult,
    TranslatorError,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;

#[derive(Debug, Clone, Default, Deserialize, serde::Serialize)]
pub struct Options {
    pub pipeline_mode: Option<String>,
    pub use_image_context: Option<bool>,
    pub translation_profile: Option<String>,
    pub ultra_proofread_mode: Option<String>,
}
impl Options {
    pub fn effective(&self, st: &AppState) -> AppConfig {
        let mut cfg = st.config.read().unwrap_or_else(|e| e.into_inner()).clone();
        self.apply(&mut cfg);
        cfg.translation_snapshot()
    }
    pub(crate) fn apply(&self, cfg: &mut AppConfig) {
        if let Some(v) = self
            .pipeline_mode
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            cfg.pipeline_mode = v.trim().into()
        }
        if let Some(v) = self.use_image_context {
            cfg.use_image_context = v
        }
        if let Some(v) = self
            .ultra_proofread_mode
            .as_deref()
            .filter(|s| matches!(*s, "off" | "selective" | "full"))
        {
            cfg.ultra_proofread_mode = v.into()
        }
        if let Some(p) = &self.translation_profile {
            if !cfg
                .translation_profile
                .trim()
                .eq_ignore_ascii_case("local_only")
                && !p.trim().is_empty()
            {
                cfg.translation_profile = p.trim().into();
            }
        }
    }
}

const FOLDER_GLOSSARY_FILES: &[&str] = &[
    "glossary.json",
    "glossary.csv",
    "glossary.tsv",
    "glossary.txt",
    "miko_glossary.json",
];
const MAX_GLOSSARY_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Автоматически подхватывает внешние файлы глоссария (`glossary.json`, `.csv`, `.tsv`, `.txt`)
/// из родительской папки тайтла (если она в разрешённых корнях и не является корнем диска)
/// и из самой папки главы (приоритет у папки главы).
pub fn load_folder_glossary_files(
    st: &AppState,
    folder: &Path,
) -> (Vec<GlossaryEntry>, Vec<String>) {
    let mut dirs_to_check: Vec<(&Path, bool)> = Vec::new();
    if let Some(parent) = folder.parent() {
        if parent.parent().is_some() && st.allowed_roots.is_within_allowed_roots(parent) {
            dirs_to_check.push((parent, true));
        }
    }
    if st.allowed_roots.is_within_allowed_roots(folder) {
        dirs_to_check.push((folder, false));
    }

    let mut combined: Vec<GlossaryEntry> = Vec::new();
    let mut loaded_sources: Vec<String> = Vec::new();

    for (dir, is_parent) in dirs_to_check {
        for &fname in FOLDER_GLOSSARY_FILES {
            let candidate = dir.join(fname);
            if !candidate.is_file() || !st.allowed_roots.is_within_allowed_roots(&candidate) {
                continue;
            }
            let Ok(meta) = std::fs::metadata(&candidate) else {
                continue;
            };
            if meta.len() == 0 || meta.len() > MAX_GLOSSARY_FILE_BYTES {
                continue;
            }
            let Ok(raw) = std::fs::read_to_string(&candidate) else {
                continue;
            };
            let parsed = miko_translator::parse_glossary_file_content(&raw, fname);
            if !parsed.is_empty() {
                combined = merge_glossaries(&combined, &parsed);
                if is_parent {
                    loaded_sources.push(format!("../{fname} ({})", parsed.len()));
                } else {
                    loaded_sources.push(format!("{fname} ({})", parsed.len()));
                }
            }
        }
    }

    (combined, loaded_sources)
}

pub fn glossary(
    st: &AppState,
    cfg: &AppConfig,
    folder: Option<&Path>,
    names: &[GlossaryEntry],
) -> Vec<GlossaryEntry> {
    let global = st
        .db
        .load_glossary("global")
        .unwrap_or_else(|_| cfg.glossary.clone());
    let file_glossary = folder
        .map(|dir| load_folder_glossary_files(st, dir).0)
        .unwrap_or_default();
    let local = folder
        .and_then(|dir| {
            st.db
                .load_glossary(&format!(
                    "folder:{}",
                    dir.to_string_lossy().trim().to_ascii_lowercase()
                ))
                .ok()
        })
        .unwrap_or_default();
    let base = if cfg.name_lock {
        merge_glossaries(names, &global)
    } else {
        global
    };
    let with_files = merge_glossaries(&base, &file_glossary);
    merge_glossaries(&with_files, &local)
}

pub fn clean_options(mode: &str, use_cache: bool) -> miko_cleaner::CleanOptions {
    miko_cleaner::CleanOptions {
        pipeline_mode: mode.to_owned(),
        skip_untranslated: true,
        use_cache,
        ..Default::default()
    }
}

pub type History = Vec<(String, bool)>;
pub fn previous(manifest: &Value, dir: &Path, before: &str) -> History {
    let Some(pages) = manifest["pages"].as_object() else {
        return vec![];
    };
    let mut names: Vec<_> = pages
        .keys()
        .filter(|key| {
            natural_cmp(key, before).is_lt()
                && Path::new(key).file_name().and_then(|s| s.to_str()) == Some(key.as_str())
        })
        .collect();
    names.sort_by(|a, b| natural_cmp(b, a));
    let mut rows = vec![];
    for name in names {
        let p = &pages[name];
        let path = dir.join(name);
        if !path.is_file() || !store::current(p, &path) {
            continue;
        }
        if let Some(blocks) = p["blocks"].as_array() {
            for b in blocks.iter().rev() {
                let o = b["original_text"].as_str().unwrap_or("").trim();
                let t = b["translated_text"].as_str().unwrap_or("").trim();
                if b["is_deleted"] != true
                    && !o.is_empty()
                    && !t.is_empty()
                    && !miko_translator::is_refusal_response(t)
                {
                    rows.push((format!("{o} => {t}"), b["translation_local"] == true));
                }
                if rows.len() == 16 {
                    break;
                }
            }
        }
        if rows.len() == 16 {
            break;
        }
    }
    rows.reverse();
    rows
}
pub fn set_history(req: &mut TranslateBatchRequest, rows: &[(String, bool)]) {
    req.context_lines = rows.iter().map(|(s, _)| s.clone()).collect();
    req.cloud_context_lines = rows.iter().any(|(_, local)| *local).then(|| {
        rows.iter()
            .filter(|(_, local)| !*local)
            .map(|(s, _)| s.clone())
            .collect()
    });
}

pub fn template(
    cfg: &AppConfig,
    dir: Option<&Path>,
    lang: &str,
    model: String,
    manual: bool,
) -> TranslateBatchRequest {
    TranslateBatchRequest {
        target_lang: lang.into(),
        model,
        fallback_model: cfg.local_fallback_model_multilang.clone(),
        cloud_only_no_local_fallback: cfg.cloud_only_no_local_fallback,
        cloud_url: cfg.unsloth_url.clone(),
        cloud_api_key: cfg.unsloth_api_key.clone(),
        anti_censorship: cfg.anti_censorship_prompt,
        anti_censorship_custom_prompt: cfg.anti_censorship_custom_prompt.clone(),
        custom_system_prompt: cfg.custom_system_prompt.clone(),
        custom_context_prompt: miko_translator::compose_context_with_series_hint(
            &cfg.custom_context_prompt,
            dir,
        ),
        adult_canon_en: cfg.adult_canon_en,
        fast_dict_enabled: cfg.fast_dict_enabled,
        jmnedict_enabled: cfg.jmnedict_enabled,
        qa_linter_mode: QaMode::from_str_lossy(&cfg.qa_linter_mode),
        split_nsfw_phrases_to_local: cfg.preflight_nsfw_split,
        bypass_target_lang_skip: manual,
        local_num_ctx: cfg.local_num_ctx,
        llamacpp_n_cpu_moe: cfg.llamacpp_n_cpu_moe,
        use_cache: !manual,
        ..Default::default()
    }
}

pub fn for_page(
    st: &AppState,
    cfg: &AppConfig,
    src: Option<&Path>,
    folder: Option<&Path>,
    lang: &str,
    model: String,
    manual: bool,
) -> TranslateBatchRequest {
    let dir = src
        .and_then(Path::parent)
        .or(folder)
        .map(unwrap_source_folder);
    let mut req = template(cfg, dir.as_deref(), lang, model, manual);
    let mut names = Vec::new();
    if let Some(dir) = &dir {
        let out = output_dir_for_folder(dir, lang);
        if st.allowed_roots.is_within_allowed_roots(dir)
            && st.allowed_roots.is_within_allowed_roots(&out)
            && st
                .allowed_roots
                .is_within_allowed_roots(&out.join(".translation_state.json"))
        {
            if let Ok(m) = store::read(&out) {
                if m["target_lang"]
                    .as_str()
                    .is_none_or(|l| l.eq_ignore_ascii_case(lang))
                {
                    names = serde_json::from_value(m["name_lock"].clone()).unwrap_or_default();
                    if let Ok(analysis) =
                        serde_json::from_value::<ChapterAnalysis>(m["chapter_analysis"].clone())
                    {
                        req.chapter_brief = analysis.chapter_brief(600);
                    }
                    if let Some(key) = src.and_then(|p| p.file_name()?.to_str()) {
                        set_history(&mut req, &previous(&m, dir, key));
                    }
                }
            }
        }
    }
    req.glossary = glossary(st, cfg, dir.as_deref(), &names);
    req.canon_overrides = st.db.load_canon_overrides("en").unwrap_or_default();
    req
}

pub fn details(req: &TranslateBatchRequest, cfg: &AppConfig, model: &str, image: bool) -> Value {
    json!({"active_model":model,"pipeline_mode":cfg.pipeline_mode,"glossary_count":req.glossary.len(),
        "chapter_brief_available":!req.chapter_brief.is_empty(),
        "image_requested":cfg.use_image_context || image,"image_used":image})
}

pub async fn manual(
    st: &AppState,
    mut req: TranslateBatchRequest,
    text: &str,
) -> Result<(String, TranslateBatchResult), TranslatorError> {
    req.blocks = vec![TextBlock {
        id: 1,
        bbox: [0, 0, 220, 140],
        original_text: text.into(),
        ..Default::default()
    }];
    let r = st.translator.translate_blocks(req, Some(&st.db)).await?;
    let translated = r
        .blocks
        .first()
        .map(|b| b.translated_text.clone())
        .unwrap_or_default();
    if translated.trim().is_empty() {
        return Err(TranslatorError::UnavailableOrRefused);
    }
    Ok((translated, r))
}

pub async fn read_region(
    st: &AppState,
    cfg: &AppConfig,
    model: &str,
    src: &Path,
    rect: [i32; 4],
) -> Result<String, String> {
    let path = src.to_path_buf();
    let jpeg = tokio::task::spawn_blocking(move || {
        let rgb = image::open(path).map_err(|e| e.to_string())?.to_rgb8();
        let [l, t, r, d] = rect;
        let x = l.clamp(0, rgb.width() as i32 - 1);
        let y = t.clamp(0, rgb.height() as i32 - 1);
        let w = r.clamp(x + 1, rgb.width() as i32) - x;
        let h = d.clamp(y + 1, rgb.height() as i32) - y;
        let crop =
            image::imageops::crop_imm(&rgb, x as u32, y as u32, w as u32, h as u32).to_image();
        crate::folder_job::page_thumbnail(&crop)
            .ok_or_else(|| "Не удалось подготовить выделение".to_string())
    })
    .await
    .map_err(|e| e.to_string())??;
    let local = if model.starts_with("llamacpp::") {
        model
    } else {
        &cfg.local_fallback_model_multilang
    };
    st.translator.read_local_region(local,&jpeg,cfg.local_num_ctx,cfg.llamacpp_n_cpu_moe).await
        .map_err(|_|"Для VLM OCR нужна локальная модель llama.cpp с поддержкой изображений и mmproj. Проверьте модель или отключите VLM OCR.".into())
}
