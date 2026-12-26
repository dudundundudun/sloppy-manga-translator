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
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Cursor},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const HISTORY: usize = 8;

/// Integrity status of a page's published output image relative to manifest metadata (MA-10.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputIntegrity {
    /// Output exists and its byte SHA-256 matches manifest `output_sha256`.
    Verified,
    /// Legacy page without `output_sha256` whose output file and stamp look valid.
    LegacyOk,
    /// Confirmed incomplete output (missing file, `needs_render`, or previous revision left on disk).
    /// Safe to recover by re-rendering without calling an LLM or generator.
    Incomplete { reason: &'static str },
    /// Unknown external modification (including identical size & mtime with different bytes).
    /// Must report conflict rather than silently overwriting.
    TamperedConflict {
        expected_sha256: String,
        actual_sha256: String,
        stamp_matched: bool,
    },
}

impl OutputIntegrity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::LegacyOk => "legacy_ok",
            Self::Incomplete { .. } => "incomplete",
            Self::TamperedConflict { .. } => "tampered_conflict",
        }
    }
}

pub fn inspect_output_state(dir: &Path, manifest: &Value, key: &str) -> OutputIntegrity {
    let page = &manifest["pages"][key];
    if !page.is_object() {
        return OutputIntegrity::LegacyOk;
    }
    let dest = dir.join(key);
    let expected_sha = page["output_sha256"].as_str().filter(|s| !s.is_empty());

    let Some(expected_sha) = expected_sha else {
        if !dest.is_file() {
            return OutputIntegrity::Incomplete {
                reason: "missing_output_file",
            };
        }
        if page["needs_render"] == true {
            return OutputIntegrity::Incomplete {
                reason: "needs_render",
            };
        }
        if !page["output_stamp"].is_null() && page["output_stamp"] != stamp(&dest) {
            return OutputIntegrity::Incomplete {
                reason: "legacy_stamp_mismatch",
            };
        }
        return OutputIntegrity::LegacyOk;
    };

    if !dest.is_file() {
        return OutputIntegrity::Incomplete {
            reason: "missing_output_file",
        };
    }
    let Ok(actual_sha) = crate::redraw_store::file_sha256(&dest) else {
        return OutputIntegrity::Incomplete {
            reason: "unreadable_output_file",
        };
    };
    if actual_sha == expected_sha {
        if page["needs_render"] == true {
            return OutputIntegrity::Incomplete {
                reason: "needs_render",
            };
        }
        return OutputIntegrity::Verified;
    }

    // Bytes differ from current expected output_sha256.
    // Check if the bytes match a known previous revision in history (confirmed failed image replace)
    // or if needs_render is already flagged.
    let matches_known_history = manifest["history"][key]
        .as_array()
        .into_iter()
        .flatten()
        .any(|h| h["output_sha256"].as_str() == Some(actual_sha.as_str()));
    if matches_known_history || page["needs_render"] == true {
        return OutputIntegrity::Incomplete {
            reason: if matches_known_history {
                "previous_revision_on_disk"
            } else {
                "needs_render"
            },
        };
    }

    let stamp_matched = !page["output_stamp"].is_null() && page["output_stamp"] == stamp(&dest);
    OutputIntegrity::TamperedConflict {
        expected_sha256: expected_sha.to_string(),
        actual_sha256: actual_sha,
        stamp_matched,
    }
}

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
    if !page["source_stamp"].is_null() && page["source_stamp"] != stamp(src) {
        return false;
    }
    if let Some(expected_sha) = page["source_sha256"].as_str().filter(|s| !s.is_empty()) {
        return crate::redraw_store::file_sha256(src)
            .map(|actual| actual == expected_sha)
            .unwrap_or(false);
    }
    true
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
            let layers_count = v["redraw_layers"].as_array().map_or(0, Vec::len);
            json!({
                "revision": revision(v),
                "updated_at": v["updated_at"],
                "blocks_count": v["blocks_count"],
                "layers_count": layers_count,
                "has_clean_base": v["clean_base"].is_object(),
                "output_sha256": v["output_sha256"],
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
                && !miko_core::is_text_already_in_target_lang(orig, lang)
                && {
                    let tr = b["translated_text"].as_str().unwrap_or("").trim();
                    tr.is_empty()
                        || miko_translator::is_refusal_response(tr)
                        || (lang.eq_ignore_ascii_case("romaji") && !miko_core::complete_romaji(tr))
                }
        })
        .count();
    let layers_count = page["redraw_layers"].as_array().map_or(0, Vec::len);
    json!({
        "revision": revision(page),
        "history": history,
        "missing_blocks": missing,
        "needs_render": page["needs_render"],
        "layers_count": layers_count,
        "has_clean_base": page["clean_base"].is_object(),
        "output_sha256": page["output_sha256"],
    })
}
pub fn read(dir: &Path) -> io::Result<Value> {
    read_original(dir).map(|(value, _)| value)
}

fn read_original(dir: &Path) -> io::Result<(Value, Option<Vec<u8>>)> {
    let file = manifest_path(dir);
    let mut original = None;
    let mut m: Value = match fs::read(&file) {
        Ok(b) => serde_json::from_slice(original.insert(b)).map_err(|e| {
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
    Ok((m, original))
}

fn transact<T>(
    dir: &Path,
    change: impl FnOnce(&mut Value) -> io::Result<T>,
    after: impl FnOnce(&mut T),
) -> io::Result<T> {
    fs::create_dir_all(dir)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(".translation_state.lock"))?;
    lock.lock()?;
    let (mut m, original) = read_original(dir)?;
    let mut result = change(&mut m)?;
    m["generation"] = json!(m["generation"]
        .as_u64()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or_else(|| io::Error::other("Слишком много сохранений"))?);
    let target = manifest_path(dir);
    let next = StagedFile::new(&target, &serde_json::to_vec(&m)?)?;
    if let Some(bytes) = original {
        atomic_write(&dir.join(".translation_state.json.bak"), &bytes)?;
    }
    // Publish metadata first. A crash or failed rename leaves an output_stamp
    // mismatch, so resume can re-render the saved text without calling an LLM.
    next.commit()?;
    after(&mut result);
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
    if !page["blocks"].is_array() || expected == u64::MAX {
        return Err(io::Error::other("Некорректные блоки или версия страницы"));
    }
    if previous.is_object()
        && (previous["blocks"] != page["blocks"]
            || previous["source_stamp"] != page["source_stamp"]
            || previous["redraw_layers"] != page["redraw_layers"]
            || previous["clean_base"] != page["clean_base"]
            || previous["sfx_exclusions"] != page["sfx_exclusions"]
            || previous["sfx_layers"] != page["sfx_layers"]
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
        let mut old = previous.clone();
        // MA-10.1: Before accepting the first layer, preserve the pinned clean_base ref in the
        // pre-layer history entry so reverting to 0 layers reproduces cleanly without ONNX.
        if old["clean_base"].is_null()
            && page["clean_base"].is_object()
            && old["source_stamp"] == page["source_stamp"]
            && old["blocks"] == page["blocks"]
        {
            old["clean_base"] = page["clean_base"].clone();
        }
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
        |_| {},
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
                "quality_run",
                "name_lock",
            ] {
                if updated.get(k).is_some() {
                    m[k] = updated[k].clone();
                }
            }
            Ok(())
        },
        |_| {},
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
                let prev = &m["pages"][&key];
                for k in [
                    "clean_base",
                    "redraw_layers",
                    "sfx_exclusions",
                    "sfx_layers",
                    "redraw_candidates",
                    "source_sha256",
                    "composite_hash",
                    "final_render_key",
                    "output_sha256",
                ] {
                    if page.get(k).is_none() && prev.get(k).is_some() {
                        page[k] = prev[k].clone();
                    }
                }
                page["needs_render"] = json!(true);
                put(m, &key, expected, page)?;
            }
            Ok(conflicts)
        },
        |_| {},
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
    if let OutputIntegrity::TamperedConflict { stamp_matched, .. } =
        inspect_output_state(dir, &m, name)
    {
        return Err(format!(
            "Конфликт выходного файла ({name}): обнаружена неизвестная внешняя подмена байтов{}. Перезапись отменена.",
            if stamp_matched { " при совпадающих размере и времени" } else { "" }
        ));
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
pub struct StagedPage {
    src: PathBuf,
    dir: PathBuf,
    expected: u64,
    page: Value,
    img: StagedFile,
}

pub fn stage_page(
    src: &Path,
    dest: &Path,
    expected: u64,
    source_stamp: &Value,
    mut page: Value,
    bytes: &[u8],
) -> Result<StagedPage, String> {
    let dir = dest.parent().ok_or("Нет выходной папки")?;
    key(src)?;
    if src == dest || (dest.exists() && src.canonicalize().ok() == dest.canonicalize().ok()) {
        return Err("Запись поверх оригинала запрещена".into());
    }
    let source_sha256 = crate::redraw_store::file_sha256(src)
        .map_err(|e| format!("Не удалось прочитать исходник: {e}"))?;
    let output_sha256 = hex::encode(Sha256::digest(bytes));
    let img = StagedFile::new(dest, bytes).map_err(|e| e.to_string())?;
    page["output_stamp"] = stamp(img.path());
    page["output_sha256"] = json!(output_sha256);
    page["needs_render"] = json!(false);
    page["source_stamp"] = source_stamp.clone();
    if page["source_sha256"].is_null() {
        page["source_sha256"] = json!(source_sha256);
    }
    Ok(StagedPage {
        src: src.to_owned(),
        dir: dir.to_owned(),
        expected,
        page,
        img,
    })
}

fn apply_page(m: &mut Value, item: &mut StagedPage) -> io::Result<Value> {
    let src = &item.src;
    let name = key(src).map_err(io::Error::other)?;
    let expected = item.expected;
    let mut page = item.page.take();
    let source_stamp = &page["source_stamp"];
    if source_stamp.is_null() || &stamp(src) != source_stamp {
        return Err(conflict("исходник изменился"));
    }
    let live_src_sha = crate::redraw_store::file_sha256(src)
        .map_err(|e| io::Error::other(format!("Не удалось проверить исходник: {e}")))?;
    if let Some(staged_sha) = page["source_sha256"].as_str().filter(|s| !s.is_empty()) {
        if staged_sha != live_src_sha {
            return Err(conflict("байты исходника изменились"));
        }
    } else {
        page["source_sha256"] = json!(live_src_sha);
    }
    if revision(&m["pages"][name]) != expected || expected == u64::MAX {
        return Err(conflict(name));
    }
    if let OutputIntegrity::TamperedConflict { stamp_matched, .. } =
        inspect_output_state(&item.dir, m, name)
    {
        return Err(io::Error::other(format!(
            "Конфликт выходного файла ({name}): обнаружена неизвестная внешняя подмена байтов{}. Перезапись отменена.",
            if stamp_matched { " при совпадающих размере и времени" } else { "" }
        )));
    }
    let old = &m["pages"][name];
    for k in [
        "detected_lang",
        "applied",
        "ocr",
        "model",
        "uppercase",
        "min_font_size",
        "max_font_size",
        "font_scale_pct",
        "default_font",
        "overflow_mode",
        "clean_base",
        "redraw_layers",
        "sfx_exclusions",
        "sfx_layers",
        "redraw_candidates",
        "composite_hash",
        "final_render_key",
    ] {
        if page.get(k).is_none() && old.get(k).is_some() {
            page[k] = old[k].clone();
        }
    }
    // Re-verify pinned clean_base and layer artifacts under chapter lock (MA-10.3).
    if page["clean_base"].is_object()
        || page["redraw_layers"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    {
        let verif = crate::redraw_store::inspect_page_layers(&item.dir, &page, Some(&live_src_sha))
            .map_err(io::Error::other)?;
        match verif.state.as_str() {
            "stale_source" => {
                return Err(conflict(
                    "исходник не совпадает с закреплённой основой или слоями",
                ));
            }
            "missing_ref" => {
                return Err(io::Error::other(format!(
                    "Конфликт: отсутствуют файлы слоёв ({})",
                    verif.missing_refs.join("; ")
                )));
            }
            "blocked_tail" => {
                return Err(io::Error::other(format!(
                    "Конфликт: зависимые слои заблокированы до нового сравнения ({})",
                    verif.blocked_layer_ids.join(", ")
                )));
            }
            _ => {}
        }
    }
    if let Some(lang) = page["target_lang"].as_str() {
        if m["target_lang"]
            .as_str()
            .is_some_and(|l| !l.eq_ignore_ascii_case(lang))
        {
            return Err(conflict("язык перевода"));
        }
    }
    // Validate the page and history before modifying shared chapter fields.
    let version = put(m, name, expected, page)?;
    let page = &m["pages"][name];
    if let Some(lang) = page["target_lang"].as_str() {
        m["target_lang"] = json!(lang);
    }
    if let Some(parent) = src.parent() {
        m["source_dir"] = json!(parent);
    }
    let lang = m["target_lang"].as_str().unwrap_or("ru").to_lowercase();
    let mut entries = Vec::new();
    for b in m["pages"][name]["blocks"].as_array().into_iter().flatten() {
        let orig = b["original_text"].as_str().unwrap_or("").trim();
        if orig.is_empty() || b["is_deleted"] == true {
            continue;
        }
        for (l, k) in [
            (lang.as_str(), "translated_text"),
            ("romaji", "romaji_text"),
        ] {
            let text = b[k].as_str().unwrap_or("").trim();
            if !text.is_empty() && !miko_translator::is_refusal_response(text) {
                entries.push((format!("{l}||{orig}"), json!(text)));
            }
        }
    }

    for (key, value) in entries {
        m["phrase_cache"][key] = value;
    }
    Ok(version)
}

/// Stage the images before taking the chapter lock. Commit one manifest per group.
/// A failed rename leaves a recoverable output stamp mismatch for that page alone.
pub fn publish_group(
    dir: &Path,
    mut items: Vec<StagedPage>,
) -> Result<Vec<Result<Value, String>>, String> {
    if items.is_empty() {
        return Ok(vec![]);
    }
    if items.iter().any(|item| item.dir != dir) {
        return Err("Смешаны выходные папки".into());
    }
    let results = transact(
        dir,
        |m| {
            let mut results = Vec::with_capacity(items.len());
            for mut item in items.drain(..) {
                let result = apply_page(m, &mut item).map_err(|e| e.to_string());
                let img = result.is_ok().then_some(item.img);
                results.push((result, img));
            }
            // With no successful pages there is no new manifest to publish.
            if results.iter().all(|(r, _)| r.is_err()) {
                return Err(io::Error::other(results[0].0.as_ref().unwrap_err().clone()));
            }
            Ok(results)
        },
        |results| {
            for (result, img) in results {
                if let Some(img) = img.take() {
                    if let Err(e) = img.commit() {
                        *result = Err(format!(
                            "Текст сохранён. Файл изображения не обновлён ({e}). \
                             Откройте главу заново и продолжите обработку."
                        ));
                    }
                }
            }
        },
    )
    .map_err(|e| e.to_string())?;
    Ok(results.into_iter().map(|(r, _)| r).collect())
}

pub fn publish(
    src: &Path,
    dest: &Path,
    expected: u64,
    source_stamp: &Value,
    page: Value,
    bytes: &[u8],
) -> Result<Value, String> {
    let item = stage_page(src, dest, expected, source_stamp, page, bytes)?;
    let dir = item.dir.clone();
    publish_group(&dir, vec![item])?.pop().expect("one page")
}

/// Recovers a confirmed incomplete output image on disk without bumping revision or invoking models (MA-10.3).
/// Rejects unknown external tampering (`TamperedConflict`) with a conflict error.
pub fn recover_incomplete_output(
    dir: &Path,
    name: &str,
    expected_rev: u64,
    rendered_bytes: &[u8],
) -> Result<Value, String> {
    let dest = dir.join(name);
    let rendered_sha = hex::encode(Sha256::digest(rendered_bytes));
    let staged = StagedFile::new(&dest, rendered_bytes).map_err(|e| e.to_string())?;
    let next_stamp = stamp(staged.path());
    let mut commit_err: Option<String> = None;

    let (res, _) = transact(
        dir,
        |m| {
            if revision(&m["pages"][name]) != expected_rev {
                return Err(conflict(name));
            }
            match inspect_output_state(dir, m, name) {
                OutputIntegrity::TamperedConflict { stamp_matched, .. } => {
                    return Err(io::Error::other(format!(
                        "Конфликт выходного файла ({name}): обнаружена неизвестная подмена байтов{}. Автовосстановление запрещено.",
                        if stamp_matched { " при совпадающих размере и времени" } else { "" }
                    )));
                }
                OutputIntegrity::Verified | OutputIntegrity::LegacyOk => {
                    return Ok((info(m, name), None));
                }
                OutputIntegrity::Incomplete { .. } => {}
            }
            m["pages"][name]["output_stamp"] = next_stamp.clone();
            m["pages"][name]["output_sha256"] = json!(rendered_sha);
            m["pages"][name]["needs_render"] = json!(false);
            Ok((info(m, name), Some(staged)))
        },
        |(_, staged_slot)| {
            if let Some(s) = staged_slot.take() {
                if let Err(e) = s.commit() {
                    commit_err = Some(format!("Не удалось заменить файл при восстановлении: {e}"));
                }
            }
        },
    )
    .map_err(|e| e.to_string())?;
    if let Some(err) = commit_err {
        return Err(err);
    }
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_preserves_concurrent_editor_output_and_publishes_other_pages() {
        let root = crate::updates::Stage::new(&std::env::temp_dir()).unwrap();
        let out = root.0.join("out");
        fs::create_dir(&out).unwrap();
        let page = |s: &str| json!({"blocks":[{"original_text":"src","translated_text":s}]});
        let prepare = |name: &str| {
            let src = root.0.join(name);
            fs::write(&src, name).unwrap();
            stage_page(
                &src,
                &out.join(name),
                0,
                &stamp(&src),
                page("batch"),
                b"batch",
            )
            .unwrap()
        };
        let group = vec![prepare("a.png"), prepare("b.png")];
        let a = root.0.join("a.png");
        publish(
            &a,
            &out.join("a.png"),
            0,
            &stamp(&a),
            page("editor"),
            b"editor",
        )
        .unwrap();
        let before = read(&out).unwrap();
        let results = publish_group(&out, group).unwrap();
        assert!(results[0].as_ref().unwrap_err().contains("Конфликт"));
        assert!(results[1].is_ok());
        let after = read(&out).unwrap();
        assert_eq!(after["pages"]["a.png"], before["pages"]["a.png"]);
        assert_eq!(after["pages"]["b.png"]["revision"], 1);
        assert_eq!(fs::read(out.join("a.png")).unwrap(), b"editor");
        assert_eq!(fs::read(out.join("b.png")).unwrap(), b"batch");
        let backup: Value =
            serde_json::from_slice(&fs::read(out.join(".translation_state.json.bak")).unwrap())
                .unwrap();
        assert_eq!(backup, before);
    }

    #[test]
    fn failed_image_commit_keeps_text_for_resume_and_does_not_block_next_page() {
        let root = crate::updates::Stage::new(&std::env::temp_dir()).unwrap();
        let dir = root.0.join("out");
        let stage = |name: &str| {
            let src = root.0.join(name);
            fs::write(&src, name).unwrap();
            stage_page(
                &src,
                &dir.join(name),
                0,
                &stamp(&src),
                json!({"blocks":[{"original_text":"A","translated_text":"kept"}]}),
                b"output",
            )
            .unwrap()
        };
        let batch = vec![stage("a.png"), stage("b.png")];
        // Simulate a destination becoming unavailable between staging and publication.
        fs::create_dir(dir.join("a.png")).unwrap();
        let results = publish_group(&dir, batch).unwrap();
        assert!(results[0].as_ref().unwrap_err().contains("Текст сохранён"));
        assert!(results[1].is_ok());
        assert_eq!(fs::read(dir.join("b.png")).unwrap(), b"output");
        let saved = read(&dir).unwrap();
        let page = &saved["pages"]["a.png"];
        assert_eq!(page["blocks"][0]["translated_text"], "kept");
        assert_ne!(page["output_stamp"], stamp(&dir.join("a.png")));
        assert_eq!(
            saved["pages"]["b.png"]["output_stamp"],
            stamp(&dir.join("b.png"))
        );
    }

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
