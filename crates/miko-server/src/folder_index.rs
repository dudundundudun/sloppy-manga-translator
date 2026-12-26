//! Directory discovery and full or lightweight chapter listings.
use crate::{page_store as store, AppState};
use miko_core::{models::normalize_clean_bbox, TextBlock};
use miko_translator::kana_to_romaji;
use serde_json::{json, Value};
use std::{
    cmp::Ordering,
    path::{Path, PathBuf},
};

#[inline]
fn is_supported_img(p: &Path) -> bool {
    p.extension().and_then(|s| s.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "bmp"
        )
    })
}

/// Естественное сравнение имён файлов (`2.png < 10.png`).
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let ba = a.as_bytes();
    let bb = b.as_bytes();
    let (mut ia, mut ib) = (0usize, 0usize);

    while ia < ba.len() && ib < bb.len() {
        let da = ba[ia].is_ascii_digit();
        let db = bb[ib].is_ascii_digit();
        if da && db {
            let za = ia;
            let zb = ib;
            while ia < ba.len() && ba[ia].is_ascii_digit() {
                ia += 1;
            }
            while ib < bb.len() && bb[ib].is_ascii_digit() {
                ib += 1;
            }
            let sa = std::str::from_utf8(&ba[za..ia])
                .unwrap_or("")
                .trim_start_matches('0');
            let sb = std::str::from_utf8(&bb[zb..ib])
                .unwrap_or("")
                .trim_start_matches('0');
            let cmp = sa.len().cmp(&sb.len()).then_with(|| sa.cmp(sb));
            if cmp != Ordering::Equal {
                return cmp;
            }
            // Если числовые значения равны (`02` vs `2`), короче = меньше по количеству ведущих нулей
            let raw_cmp = (ia - za).cmp(&(ib - zb));
            if raw_cmp != Ordering::Equal {
                return raw_cmp;
            }
        } else {
            let ca = ba[ia].to_ascii_lowercase();
            let cb = bb[ib].to_ascii_lowercase();
            if ca != cb {
                return ca.cmp(&cb);
            }
            ia += 1;
            ib += 1;
        }
    }
    ba.len().cmp(&bb.len())
}

fn chapter_image(p: &Path) -> bool {
    is_supported_img(p)
        && !matches!(
            p.file_name().and_then(|s| s.to_str()),
            Some("mascot.png" | "mascot_fox.png" | "mascot_fox_sprites.png")
        )
}

/// A read snapshot must not silently turn an unreadable directory into an
/// empty chapter or follow a link before the caller can check its boundary.
pub(crate) fn snapshot_names(dir: &Path, limit: usize) -> std::io::Result<Vec<String>> {
    use std::io::{Error, ErrorKind};
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        if !chapter_image(&entry.path()) || entry.file_type()?.is_dir() {
            continue;
        }
        if names.len() >= limit {
            return Err(Error::from(ErrorKind::FileTooLarge));
        }
        names.push(
            entry
                .file_name()
                .into_string()
                .map_err(|_| Error::from(ErrorKind::InvalidData))?,
        );
    }
    names.sort_by(|a, b| natural_cmp(a, b).then_with(|| a.cmp(b)));
    Ok(names)
}

pub fn collect_folder_images(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| chapter_image(p) && p.is_file())
        .collect();
    files.sort_by(|a, b| {
        let na = a.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let nb = b.file_name().and_then(|s| s.to_str()).unwrap_or("");
        natural_cmp(na, nb).then_with(|| na.cmp(nb))
    });
    files
}

/// Убирает суффикс вывода (`_RU`/`_EN`/`_ROMAJI`), если пользователь передал уже переведённую папку.
pub fn unwrap_source_folder(dir: &Path) -> PathBuf {
    let Some(name) = dir.file_name().and_then(|s| s.to_str()) else {
        return dir.to_path_buf();
    };
    for sfx in ["_ROMAJI", "_romaji", "_RU", "_ru", "_EN", "_en"] {
        if name.ends_with(sfx) && name.len() > sfx.len() {
            let stem = &name[..name.len() - sfx.len()];
            return dir.parent().unwrap_or(dir).join(stem);
        }
    }
    dir.to_path_buf()
}

pub fn output_dir_for_folder(source_dir: &Path, target_lang: &str) -> PathBuf {
    let base = unwrap_source_folder(source_dir);
    let name = base.file_name().and_then(|s| s.to_str()).unwrap_or("manga");
    let lang_up = match target_lang.trim().to_ascii_lowercase().as_str() {
        "en" => "EN",
        "romaji" => "ROMAJI",
        _ => "RU",
    };
    base.parent()
        .unwrap_or(&base)
        .join(format!("{name}_{lang_up}"))
}

pub fn manifest_path(output_dir: &Path) -> PathBuf {
    output_dir.join(".translation_state.json")
}

pub fn load_manifest(output_dir: &Path) -> Value {
    store::read(output_dir).unwrap_or_else(|e| {
        tracing::error!("{e}");
        json!({"load_error":e.to_string()})
    })
}

pub(crate) fn is_page_fully_translated_in_manifest(
    manifest: &Value,
    fname: &str,
    dest_path: &Path,
    target_lang: &str,
) -> bool {
    let page = &manifest["pages"][fname];
    if !dest_path.is_file()
        || page["needs_render"] == true
        || (!page["output_stamp"].is_null() && page["output_stamp"] != store::stamp(dest_path))
        || page["target_lang"]
            .as_str()
            .is_some_and(|l| !l.eq_ignore_ascii_case(target_lang))
        || (page["output_stamp"].is_null() && image::image_dimensions(dest_path).is_err())
    {
        return false;
    }
    if let Some(out_dir) = dest_path.parent() {
        match store::inspect_output_state(out_dir, manifest, fname) {
            store::OutputIntegrity::Verified | store::OutputIntegrity::LegacyOk => {}
            store::OutputIntegrity::Incomplete { .. }
            | store::OutputIntegrity::TamperedConflict { .. } => return false,
        }
    }
    let Some(blocks_arr) = manifest
        .get("pages")
        .and_then(|p| p.get(fname))
        .and_then(|v| v.as_object())
        .and_then(|m| m.get("blocks"))
        .and_then(|v| v.as_array())
    else {
        return false;
    };
    let is_romaji = target_lang.trim().eq_ignore_ascii_case("romaji");
    for item in blocks_arr {
        if item.get("is_deleted").and_then(|v| v.as_bool()) == Some(true) {
            continue;
        }
        let orig = item
            .get("original_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if orig.is_empty() || miko_core::is_text_already_in_target_lang(orig, target_lang) {
            continue;
        }
        let tr = item
            .get("translated_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if tr.is_empty()
            || miko_translator::is_refusal_response(tr)
            || (is_romaji && !miko_core::complete_romaji(tr))
        {
            return false;
        }
    }
    true
}

pub fn inspect_folder_pages_json(state: &AppState, raw_dir: &Path, target_lang: &str) -> Value {
    inspect_folder(state, raw_dir, target_lang, false)
}

pub fn inspect_folder(
    state: &AppState,
    raw_dir: &Path,
    target_lang: &str,
    summary_only: bool,
) -> Value {
    let t_lang = match target_lang.trim().to_ascii_lowercase().as_str() {
        "ru" => "ru",
        "romaji" => "romaji",
        _ => "en",
    };
    let _ = state.allowed_roots.register_root(raw_dir);
    let source_dir = unwrap_source_folder(raw_dir);
    let output_dir = output_dir_for_folder(&source_dir, t_lang);
    let _ = state.allowed_roots.register_root(&source_dir);
    let _ = state.allowed_roots.register_root(&output_dir);

    let images = collect_folder_images(&source_dir);
    let manifest = load_manifest(&output_dir);
    if manifest.get("load_error").is_some() {
        return json!({"status":"error","detail":manifest["load_error"]});
    }
    let pages_meta = manifest.get("pages").and_then(|v| v.as_object());
    let phrase_cache = manifest.get("phrase_cache").and_then(|v| v.as_object());

    let mut pages_info = Vec::with_capacity(images.len());
    let mut translated_count = 0usize;

    for (idx, img_path) in images.iter().enumerate() {
        let filename = img_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("page.png")
            .to_string();
        let dest_path = output_dir.join(&filename);
        let dest_exists = dest_path.is_file();
        let saved = &manifest["pages"][&filename];
        let current = store::current(saved, img_path)
            && manifest["target_lang"]
                .as_str()
                .is_none_or(|l| l.eq_ignore_ascii_case(t_lang));

        let meta_opt = pages_meta
            .and_then(|m| m.get(&filename))
            .filter(|_| current)
            .and_then(|v| v.as_object());
        let has_saved_blocks = meta_opt
            .and_then(|m| m.get("blocks"))
            .is_some_and(|v| v.is_array());

        let mut enriched_blocks: Vec<TextBlock> = Vec::new();
        if let Some(raw_arr) = meta_opt
            .filter(|_| !summary_only)
            .and_then(|m| m.get("blocks"))
            .and_then(|v| v.as_array())
        {
            if let Ok(mut parsed) =
                serde_json::from_value::<Vec<TextBlock>>(Value::Array(raw_arr.clone()))
            {
                for b in &mut parsed {
                    normalize_clean_bbox(b);
                    let orig_s = b.original_text.trim().to_string();
                    if !orig_s.is_empty() && b.romaji_text.trim().is_empty() {
                        let cached_rom = phrase_cache
                            .and_then(|pc| pc.get(&format!("romaji||{orig_s}")))
                            .and_then(|v| v.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                        b.romaji_text = cached_rom.unwrap_or_else(|| kana_to_romaji(&orig_s));
                    }
                }
                enriched_blocks = parsed;
            }
        }

        let is_translated = current
            && is_page_fully_translated_in_manifest(&manifest, &filename, &dest_path, t_lang);
        if is_translated {
            translated_count += 1;
        }
        let fallback_cnt = meta_opt
            .and_then(|m| m.get("blocks"))
            .and_then(Value::as_array)
            .map(Vec::len);
        let version = store::info(&manifest, &filename);
        let missing = if current {
            version["missing_blocks"].as_u64().unwrap_or_default()
        } else {
            0
        };
        let blocks_count = meta_opt
            .and_then(|m| m.get("blocks_count"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .or(fallback_cnt);
        let free_text_count = meta_opt
            .and_then(|m| m.get("free_text_count"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        let mut item = json!({
            "index": idx + 1,
            "rel_path": &filename,
            "applied":saved["applied"],"ocr":saved["ocr"],
            "filename": &filename,
            "source_path": img_path.to_string_lossy(),
            "dest_path": dest_path.to_string_lossy(),
            "dest_exists": dest_exists,
            "version":version,
            "source_changed":!current,"unverified":dest_exists && saved.is_null(),
            "missing_blocks":missing,
            "is_translated": is_translated,
            "blocks_count": blocks_count,
            "free_text_count": free_text_count,
            "detected_lang": meta_opt.and_then(|m| m.get("detected_lang")).cloned().unwrap_or(Value::Null),
            "updated_at": meta_opt.and_then(|m| m.get("updated_at")).cloned().unwrap_or(Value::Null),
            "has_saved_blocks": has_saved_blocks,
        });
        if !summary_only {
            item["blocks"] = json!(enriched_blocks);
        }
        pages_info.push(item);
    }

    let folder_glossary = state
        .db
        .load_glossary(&format!(
            "folder:{}",
            source_dir.to_string_lossy().trim().to_ascii_lowercase()
        ))
        .unwrap_or_default();

    json!({
        "status": "ok",
        "source_dir": source_dir.to_string_lossy(),
        "output_dir": output_dir.to_string_lossy(),
        "target_lang": t_lang,
        "total_pages": images.len(),
        "translated_pages": translated_count,
        "remaining_pages": images.len().saturating_sub(translated_count),
        "folder_glossary": folder_glossary,
        "pages": pages_info,
    })
}
