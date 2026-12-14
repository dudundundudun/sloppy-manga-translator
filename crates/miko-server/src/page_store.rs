//! Chapter writes are serialized only for the short read/check/replace transaction.
//! A stale render cannot publish pixels over a more recent edit.
use crate::folder_job::manifest_path;
use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use image::RgbImage;
use miko_core::{
    atomic::{atomic_write, StagedFile},
    TextBlock,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, Cursor},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

const HISTORY: usize = 8;

pub fn failure(e: impl ToString) -> Response {
    let detail = e.to_string();
    let code = if detail.starts_with("Конфликт") {
        StatusCode::CONFLICT
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    (code, Json(json!({"detail":detail}))).into_response()
}
pub fn stamp(path: &Path) -> Value {
    match fs::metadata(path).and_then(|m| Ok((m.len(), m.modified()?))) {
        Ok((len, t)) => json!(format!(
            "{len}-{}",
            t.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos()
        )),
        Err(_) => Value::Null,
    }
}
pub fn current(page: &Value, src: &Path) -> bool {
    page["source_stamp"].is_null() || page["source_stamp"] == stamp(src)
}
pub fn revision(page: &Value) -> u64 {
    page["revision"].as_u64().unwrap_or(0)
}
pub fn mirror(
    state: &crate::AppState,
    src: &Path,
    lang: &str,
    source_stamp: &Value,
    blocks: &[TextBlock],
) {
    let id = format!(
        "v2:{}:{}:{}",
        lang.to_lowercase(),
        source_stamp,
        src.to_string_lossy()
    );
    let hash = miko_cleaner::compute_clean_state_hash_opts(
        blocks,
        &src.to_string_lossy(),
        crate::folder_job::file_stamp_ns(src),
        9,
        miko_cleaner::CLEAN_ALGO_VERSION,
        "balanced",
        true,
    );
    if let Err(e) = state.db.save_page_state(&id, &hash, blocks) {
        tracing::warn!("Не обновлена копия страницы в SQLite: {e}");
    }
}
pub fn info(m: &Value, key: &str) -> Value {
    let history: Vec<_> = m["history"][key]
        .as_array()
        .into_iter()
        .flatten()
        .rev()
        .map(|v| {
            json!({
                "revision": revision(v),
                "updated_at": v["updated_at"],
                "blocks_count": v["blocks_count"]
            })
        })
        .collect();
    let page = &m["pages"][key];
    let lang = page["target_lang"]
        .as_str()
        .or_else(|| m["target_lang"].as_str())
        .unwrap_or("ru");
    let missing = page["blocks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|b| {
            let orig = b["original_text"].as_str().unwrap_or("").trim();
            b["is_deleted"] != true
                && !orig.is_empty()
                && !lang.eq_ignore_ascii_case("romaji")
                && !miko_core::is_text_already_in_target_lang(orig, lang)
                && b["translated_text"]
                    .as_str()
                    .unwrap_or("")
                    .trim()
                    .is_empty()
        })
        .count();
    json!({"revision":revision(page),"history":history,"missing_blocks":missing,"needs_render":page["needs_render"]})
}
pub fn read(dir: &Path) -> io::Result<Value> {
    let file = manifest_path(dir);
    let mut m: Value = match fs::read(&file) {
        Ok(b) => serde_json::from_slice(&b).map_err(|e| {
            io::Error::other(format!(
                "Повреждён {} ({e}). Проверьте резервную копию .translation_state.json.bak",
                file.display()
            ))
        })?,
        Err(e)
            if e.kind() == io::ErrorKind::NotFound
                && !dir.join(".translation_state.json.bak").exists() =>
        {
            json!({"pages":{}})
        }
        Err(e) => {
            return Err(io::Error::other(format!(
                "Невозможно прочитать {} ({e}). Проверьте резервную копию.",
                file.display()
            )))
        }
    };
    if !m["pages"].as_object().is_some_and(|pages| {
        pages.values().all(|p| {
            p.is_object()
                && p["blocks"]
                    .as_array()
                    .is_some_and(|b| b.iter().all(Value::is_object))
        })
    }) {
        return Err(io::Error::other(
            "Повреждён список страниц. Запись отменена",
        ));
    }
    for k in ["ocr_prepass", "phrase_cache", "history"] {
        if m.get(k).is_none() {
            m[k] = json!({});
        }
        if !m[k].is_object() {
            return Err(io::Error::other(format!("Повреждено поле {k}")));
        }
    }
    Ok(m)
}
fn transact<T>(
    dir: &Path,
    change: impl FnOnce(&mut Value) -> io::Result<T>,
    image: Option<StagedFile>,
) -> io::Result<T> {
    fs::create_dir_all(dir)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".translation_state.lock"))?;
    lock.lock()?;
    let mut m = read(dir)?;
    let result = change(&mut m)?;
    m["generation"] = json!(m["generation"]
        .as_u64()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| io::Error::other("Слишком много сохранений"))?);
    let target = manifest_path(dir);
    let next = StagedFile::new(&target, &serde_json::to_vec(&m)?)?;
    if target.try_exists()? {
        atomic_write(
            &dir.join(".translation_state.json.bak"),
            &fs::read(&target)?,
        )?;
    }
    // Publish metadata first. A crash or failed rename leaves an output_stamp
    // mismatch, so resume can re-render the saved text without calling an LLM.
    next.commit()?;
    if let Some(img) = image {
        img.commit().map_err(|e|io::Error::other(format!("Текст сохранён. Файл изображения не обновлён ({e}). Откройте главу заново и продолжите обработку.")))?;
    }
    Ok(result)
}
fn conflict(key: &str) -> io::Error {
    io::Error::other(format!(
        "Конфликт версий ({key}). Правки на диске сохранены. Обновите страницу перед повтором."
    ))
}
fn put(m: &mut Value, key: &str, expected: u64, mut page: Value) -> io::Result<Value> {
    let previous = &m["pages"][key];
    if revision(previous) != expected {
        return Err(conflict(key));
    }
    if previous.is_object()
        && (previous["blocks"] != page["blocks"]
            || previous["source_stamp"] != page["source_stamp"]
            || [
                "uppercase",
                "min_font_size",
                "max_font_size",
                "font_scale_pct",
                "default_font",
                "overflow_mode",
            ]
            .iter()
            .any(|&k| previous[k] != page[k]))
    {
        let old = previous.clone();
        let list = &mut m["history"][key];
        if list.is_null() {
            *list = json!([])
        }
        let list = list
            .as_array_mut()
            .ok_or_else(|| io::Error::other("Повреждена история страницы"))?;
        list.push(old);
        if list.len() > HISTORY {
            list.drain(..list.len() - HISTORY);
        }
    }
    if !page["blocks"].is_array() {
        return Err(io::Error::other("Отсутствуют блоки страницы"));
    }
    page["revision"] = json!(expected
        .checked_add(1)
        .ok_or_else(|| io::Error::other("Слишком много версий"))?);
    page["updated_at"] = json!(SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs());
    m["pages"][key] = page;
    Ok(info(m, key))
}
pub fn save_manifest(dir: &Path, updated: &Value) -> io::Result<()> {
    transact(
        dir,
        |m| {
            if m["generation"] != updated["generation"] {
                return Err(conflict("глава"));
            }
            let pages = updated["pages"]
                .as_object()
                .ok_or_else(|| io::Error::other("Нет страниц"))?;
            for (k, v) in pages {
                if &m["pages"][k] != v {
                    let mut page = v.clone();
                    page["needs_render"] = json!(true);
                    put(m, k, revision(&m["pages"][k]), page)?;
                }
            }
            for (k, v) in updated.as_object().unwrap() {
                if !matches!(k.as_str(), "history" | "pages" | "generation") {
                    m[k] = v.clone();
                }
            }
            Ok(())
        },
        None,
    )
}
pub fn metadata(dir: &Path, updated: &Value) -> Result<(), String> {
    transact(
        dir,
        |m| {
            for k in [
                "source_dir",
                "target_lang",
                "ocr_prepass",
                "chapter_analysis",
                "name_lock",
            ] {
                if updated.get(k).is_some() {
                    m[k] = updated[k].clone();
                }
            }
            Ok(())
        },
        None,
    )
    .map_err(|e| e.to_string())
}
pub fn checkpoint(dir: &Path, items: Vec<(String, u64, Value)>) -> Result<Vec<String>, String> {
    transact(
        dir,
        |m| {
            let mut conflicts = vec![];
            for (key, expected, mut page) in items {
                if revision(&m["pages"][&key]) != expected {
                    conflicts.push(key);
                    continue;
                }
                if let Some(lang) = page["target_lang"].as_str() {
                    if m["target_lang"]
                        .as_str()
                        .is_some_and(|l| !l.eq_ignore_ascii_case(lang))
                    {
                        return Err(conflict("язык перевода"));
                    }
                    m["target_lang"] = json!(lang);
                }
                page["needs_render"] = json!(true);
                put(m, &key, expected, page)?;
            }
            Ok(conflicts)
        },
        None,
    )
    .map_err(|e| e.to_string())
}
pub fn encode(dest: &Path, rgb: &RgbImage) -> Result<Vec<u8>, String> {
    let mut data = Cursor::new(Vec::new());
    rgb.write_to(
        &mut data,
        image::ImageFormat::from_path(dest).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    Ok(data.into_inner())
}
pub fn page_data(blocks: &[TextBlock]) -> Value {
    json!({"blocks":blocks,"blocks_count":blocks.iter().filter(|b|!b.is_deleted).count(),
    "free_text_count":blocks.iter().filter(|b|!b.is_deleted && b.is_free_text).count()})
}
pub fn key(src: &Path) -> Result<&str, String> {
    src.file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Некорректное имя файла".to_owned())
}
/// A manual change must refer to the original that the editor opened.
pub fn edit_snapshot(src: &Path, dest: &Path, expected: Option<u64>) -> Result<u64, String> {
    let dir = dest.parent().ok_or("Нет выходной папки")?;
    let m = read(dir).map_err(|e| e.to_string())?;
    let name = key(src)?;
    if !current(&m["pages"][name], src) {
        return Err(conflict("изменён оригинал, требуется повторное распознавание").to_string());
    }
    check_revision(&m, name, expected)
}
pub fn snapshot(src: &Path, dest: &Path, expected: Option<u64>) -> Result<u64, String> {
    let dir = dest.parent().ok_or("Нет выходной папки")?;
    let name = key(src)?;
    let m = read(dir).map_err(|e| e.to_string())?;
    check_revision(&m, name, expected)
}
fn check_revision(m: &Value, name: &str, expected: Option<u64>) -> Result<u64, String> {
    let rev = revision(&m["pages"][name]);
    if expected.is_some_and(|r| r != rev) {
        return Err(conflict(name).to_string());
    }
    Ok(rev)
}
pub fn publish(
    src: &Path,
    dest: &Path,
    expected: u64,
    source_stamp: &Value,
    mut page: Value,
    bytes: &[u8],
) -> Result<Value, String> {
    let dir = dest.parent().ok_or("Нет выходной папки")?;
    let name = key(src)?;
    if src == dest || (dest.exists() && src.canonicalize().ok() == dest.canonicalize().ok()) {
        return Err("Запись поверх оригинала запрещена".into());
    }
    let img = StagedFile::new(dest, bytes).map_err(|e| e.to_string())?;
    page["output_stamp"] = stamp(img.path());
    page["needs_render"] = json!(false);
    page["source_stamp"] = source_stamp.clone();
    transact(
        dir,
        |m| {
            if source_stamp.is_null() || &stamp(src) != source_stamp {
                return Err(conflict("исходник изменился"));
            }
            let old = &m["pages"][name];
            for k in [
                "detected_lang",
                "model",
                "uppercase",
                "min_font_size",
                "max_font_size",
                "font_scale_pct",
                "default_font",
                "overflow_mode",
            ] {
                if page.get(k).is_none() && old.get(k).is_some() {
                    page[k] = old[k].clone();
                }
            }
            if let Some(lang) = page["target_lang"].as_str() {
                if m["target_lang"]
                    .as_str()
                    .is_some_and(|l| !l.eq_ignore_ascii_case(lang))
                {
                    return Err(conflict("язык перевода"));
                }
                m["target_lang"] = json!(lang);
            }
            if let Some(parent) = src.parent() {
                m["source_dir"] = json!(parent);
            }
            let lang = m["target_lang"].as_str().unwrap_or("ru").to_lowercase();
            for b in page["blocks"].as_array().into_iter().flatten() {
                let orig = b["original_text"].as_str().unwrap_or("").trim();
                if orig.is_empty() || b["is_deleted"] == true {
                    continue;
                }
                for (l, k) in [
                    (lang.as_str(), "translated_text"),
                    ("romaji", "romaji_text"),
                ] {
                    let text = b[k].as_str().unwrap_or("").trim();
                    if !text.is_empty() {
                        m["phrase_cache"][format!("{l}||{orig}")] = json!(text);
                    }
                }
            }
            put(m, name, expected, page)
        },
        Some(img),
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_snapshot_does_not_overwrite_an_editor_change() {
        let dir = std::env::temp_dir().join(format!(
            "miko_batch_cas_{}_{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let mut old = read(&dir).unwrap();
        let first = json!({"blocks":[{"original_text":"A","translated_text":"edited"}]});
        let other = json!({"blocks":[{"original_text":"B","translated_text":"auto"}]});
        save_manifest(&dir, &json!({"pages":{"a.png":first}})).unwrap();
        old["name_lock"] = json!([]);
        metadata(&dir, &old).unwrap();
        let conflicts = checkpoint(
            &dir,
            vec![
                ("a.png".into(), 0, other.clone()),
                ("b.png".into(), 0, other),
            ],
        )
        .unwrap();
        assert_eq!(conflicts, ["a.png"]);
        let latest = read(&dir).unwrap();
        assert_eq!(
            latest["pages"]["a.png"]["blocks"][0]["translated_text"],
            "edited"
        );
        assert_eq!(
            latest["pages"]["b.png"]["blocks"][0]["translated_text"],
            "auto"
        );
        assert_eq!(latest["pages"]["b.png"]["needs_render"], true);
        fs::remove_dir_all(dir).unwrap();
    }
}
