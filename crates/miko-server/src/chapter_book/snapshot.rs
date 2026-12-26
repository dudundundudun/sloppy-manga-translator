//! Read-only chapter inventory. Manifest names are keys, never paths to open.
//! Import/export keeps its own strict format and revision contract.
use crate::{folder_index, page_store, AppState};
use axum::http::StatusCode;
use miko_core::{reject_unc_path, TextBlock};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
};

pub(crate) type Result<T> = std::result::Result<T, StatusCode>;
const CHANGED: StatusCode = StatusCode::CONFLICT;
const DENIED: StatusCode = StatusCode::FORBIDDEN;
const LARGE: StatusCode = StatusCode::PAYLOAD_TOO_LARGE;
const MAX_PAGES: usize = 2048;
const MAX_MANIFEST: u64 = 32 << 20;
const MAX_IMAGES: u64 = 2 << 30;
const MAX_BLOCKS: usize = 32768;

pub(crate) struct Snapshot {
    pub version: String,
    pub chapter: String,
    pub pages: Vec<SourcePage>,
    pub missing: usize,
}

#[derive(Serialize)]
pub(crate) struct SourcePage {
    pub page: usize,
    pub name: String,
    pub revision: u64,
    pub fingerprint: String,
    pub state: &'static str,
    pub deleted: usize,
    pub skipped: usize,
    pub untranslated: usize,
    pub needs_render: bool,
    pub layers_count: usize,
    pub has_clean_base: bool,
    pub layer_ids: Vec<String>,
    #[serde(skip)]
    pub lines: Vec<Line>,
}
pub(crate) struct Line {
    pub id: i64,
    pub original: String,
    pub translation: String,
    pub confidence: f32,
}

fn safe_name(s: &str) -> bool {
    let stem = s
        .split('.')
        .next()
        .unwrap_or("")
        .trim_end()
        .to_ascii_uppercase();
    !s.is_empty()
        && !s.ends_with(['.', ' '])
        && !s.contains(['/', '\\', ':', '*', '?', '"', '|', '<', '>'])
        && !s.chars().any(char::is_control)
        && !matches!(
            stem.as_str(),
            "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
        )
        && !["COM", "LPT"].iter().any(|p| {
            stem.strip_prefix(p)
                .is_some_and(|n| n.chars().count() == 1 && "0123456789¹²³".contains(n))
        })
}

fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    meta.file_type().is_symlink()
}
fn directory(st: &AppState, dir: &Path) -> Result<PathBuf> {
    if !dir.is_absolute() || dir.parent().is_none() {
        return Err(DENIED);
    }
    for part in dir.components() {
        if let Component::Normal(n) = part {
            if !n.to_str().is_some_and(safe_name) {
                return Err(DENIED);
            }
        } else if matches!(part, Component::ParentDir | Component::CurDir) {
            return Err(DENIED);
        }
    }
    for path in dir.ancestors().collect::<Vec<_>>().into_iter().rev() {
        let meta = fs::symlink_metadata(path).map_err(|_| CHANGED)?;
        if linked(&meta) || !meta.is_dir() {
            return Err(DENIED);
        }
    }
    if !st.allowed_roots.is_within_allowed_roots(dir) {
        return Err(DENIED);
    }
    dir.canonicalize().map_err(|_| CHANGED)
}

/// Check each individual input, including files discovered after selection.
fn open(st: &AppState, path: &Path, parent: &Path, max: u64) -> Result<fs::File> {
    let meta = fs::symlink_metadata(path).map_err(|_| CHANGED)?;
    if linked(&meta)
        || !meta.is_file()
        || !st.allowed_roots.is_within_allowed_roots(path)
        || path.canonicalize().map_err(|_| CHANGED)?.parent() != Some(parent)
    {
        return Err(DENIED);
    }
    if meta.len() > max {
        return Err(LARGE);
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let file = options.open(path).map_err(|_| CHANGED)?;
    let current = file.metadata().map_err(|_| CHANGED)?;
    if linked(&current)
        || !current.is_file()
        || current.len() != meta.len()
        || path.canonicalize().map_err(|_| CHANGED)?.parent() != Some(parent)
    {
        return Err(CHANGED);
    }
    Ok(file)
}

fn manifest(st: &AppState, out: &Path) -> Result<Value> {
    let path = folder_index::manifest_path(out);
    let empty = || serde_json::json!({"pages":{}});
    match fs::symlink_metadata(out) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(empty()),
        Err(_) => return Err(CHANGED),
        Ok(_) => {}
    }
    let parent = directory(st, out)?;
    if !path.try_exists().map_err(|_| CHANGED)? {
        if fs::symlink_metadata(&path).is_ok()
            || out
                .join(".translation_state.json.bak")
                .try_exists()
                .map_err(|_| CHANGED)?
        {
            return Err(CHANGED);
        }
        return Ok(empty());
    }
    let mut buf = Vec::new();
    open(st, &path, &parent, MAX_MANIFEST)?
        .take(MAX_MANIFEST + 1)
        .read_to_end(&mut buf)
        .map_err(|_| CHANGED)?;
    if buf.len() as u64 > MAX_MANIFEST {
        return Err(LARGE);
    }
    serde_json::from_slice(&buf).map_err(|_| CHANGED)
}

pub(crate) fn path_key(s: &str) -> String {
    #[cfg(windows)]
    {
        s.trim_start_matches(r"\\?\")
            .replace('/', r"\")
            .trim_end_matches('\\')
            .to_lowercase()
    }
    #[cfg(not(windows))]
    {
        s.trim_end_matches('/').to_owned()
    }
}

fn page_lines(p: &mut SourcePage, meta: &Value, lang: &str, remaining: &mut usize) -> Result<()> {
    let Some(blocks) = meta["blocks"].as_array() else {
        p.state = "unavailable";
        return Ok(());
    };
    *remaining = remaining.checked_sub(blocks.len()).ok_or(LARGE)?;
    let mut ids = HashSet::new();
    for item in blocks {
        let b: TextBlock = serde_json::from_value(item.clone()).map_err(|_| CHANGED)?;
        if !ids.insert(b.id) || b.id.unsigned_abs() > 9_007_199_254_740_991 {
            return Err(CHANGED);
        }
        if b.is_deleted {
            p.deleted += 1;
            continue;
        }
        if b.skip_reason.is_some_and(|r| !r.is_empty()) {
            p.skipped += 1;
            continue;
        }
        let original = b.original_text.trim().to_owned();
        let mut translation = b.translated_text.trim().to_owned();
        if miko_translator::is_refusal_response(&translation)
            || (lang == "romaji" && !miko_core::complete_romaji(&translation))
        {
            translation.clear()
        }
        if original.is_empty() && translation.is_empty() {
            p.skipped += 1;
            continue;
        }
        if translation.is_empty() && !miko_core::is_text_already_in_target_lang(&original, lang) {
            p.untranslated += 1
        }
        p.lines.push(Line {
            id: b.id,
            original,
            translation,
            confidence: b.confidence.clamp(0., 1.),
        });
    }
    p.state = if p.lines.is_empty() {
        if blocks.is_empty() {
            "empty"
        } else {
            "excluded"
        }
    } else if p.untranslated > 0 {
        "partial"
    } else {
        "ready"
    };
    Ok(())
}

pub(crate) fn read(st: &AppState, folder: &str, lang: &str) -> Result<Snapshot> {
    reject_unc_path(Some(folder), "folder_path").map_err(|_| DENIED)?;
    let src = folder_index::unwrap_source_folder(Path::new(folder.trim()));
    let root = directory(st, &src)?;
    let (_, out) = super::paths(st, folder, lang).map_err(|e| e.0)?;
    let names = folder_index::snapshot_names(&src, MAX_PAGES).map_err(|e| {
        if e.kind() == std::io::ErrorKind::FileTooLarge {
            LARGE
        } else {
            CHANGED
        }
    })?;
    let m = manifest(st, &out)?;
    let entries = m["pages"].as_object().ok_or(CHANGED)?;
    if entries.len() > MAX_PAGES {
        return Err(LARGE);
    }
    if entries.keys().any(|k| !safe_name(k)) {
        return Err(DENIED);
    }
    let key = path_key(&root.to_string_lossy());
    if m.get("target_lang")
        .is_some_and(|v| !v.as_str().is_some_and(|s| s.eq_ignore_ascii_case(lang)))
        || m.get("source_dir")
            .is_some_and(|v| !v.as_str().is_some_and(|s| path_key(s) == key))
    {
        return Err(CHANGED);
    }
    let chapter = hex::encode(Sha256::digest(
        serde_json::to_vec(&(key, lang)).map_err(|_| CHANGED)?,
    ));
    let mut digest = Sha256::new();
    digest.update(b"miko-read-v1");
    digest.update(chapter.as_bytes());
    serde_json::to_writer(&mut digest, entries).map_err(|_| CHANGED)?;
    let mut pages = Vec::with_capacity(names.len());
    let mut missing = entries.len();
    let mut remaining = MAX_IMAGES;
    let mut blocks = MAX_BLOCKS;
    for (index, name) in names.iter().enumerate() {
        if !safe_name(name) {
            return Err(DENIED);
        }
        let path = src.join(name);
        let stamp = page_store::stamp(&path);
        let mut file = open(st, &path, &root, remaining.min(128 << 20))?;
        let mut hash = Sha256::new();
        let len = std::io::copy(
            &mut (&mut file).take((remaining.min(128 << 20)) + 1),
            &mut hash,
        )
        .map_err(|_| CHANGED)?;
        remaining = remaining.checked_sub(len).ok_or(LARGE)?;
        if len > 128 << 20 {
            return Err(LARGE);
        }
        if stamp.is_null() || page_store::stamp(&path) != stamp {
            return Err(CHANGED);
        }
        let fingerprint = hex::encode(hash.finalize());
        serde_json::to_writer(&mut digest, &(name, &stamp, &fingerprint)).map_err(|_| CHANGED)?;
        let mut page = SourcePage {
            page: index + 1,
            name: name.clone(),
            revision: 0,
            fingerprint,
            state: "unprocessed",
            deleted: 0,
            skipped: 0,
            untranslated: 0,
            needs_render: false,
            layers_count: 0,
            has_clean_base: false,
            layer_ids: vec![],
            lines: vec![],
        };
        if let Some(meta) = entries.get(name) {
            missing -= 1;
            if !meta.is_object() || meta.get("revision").is_some_and(|r| !r.is_u64()) {
                return Err(CHANGED);
            }
            page.revision = page_store::revision(meta);
            page.needs_render = meta["needs_render"] == true;
            page.has_clean_base = meta["clean_base"].is_object();
            if let Some(arr) = meta["redraw_layers"].as_array() {
                page.layers_count = arr.len();
                page.layer_ids = arr
                    .iter()
                    .filter_map(|v| v["id"].as_str().map(str::to_owned))
                    .collect();
            }
            if meta
                .get("target_lang")
                .is_some_and(|v| !v.as_str().is_some_and(|l| l.eq_ignore_ascii_case(lang)))
                || (!meta["source_stamp"].is_null() && meta["source_stamp"] != stamp)
                || meta
                    .get("source_sha256")
                    .is_some_and(|v| v.as_str() != Some(&page.fingerprint))
            {
                page.state = "stale";
            } else {
                page_lines(&mut page, meta, lang, &mut blocks)?;
            }
        }
        pages.push(page);
    }
    if directory(st, &src)? != root
        || folder_index::snapshot_names(&src, MAX_PAGES).map_err(|_| CHANGED)? != names
        || manifest(st, &out)? != m
    {
        return Err(CHANGED);
    }
    Ok(Snapshot {
        version: hex::encode(digest.finalize()),
        chapter,
        pages,
        missing,
    })
}

/// Consult only the current folder and the studio glossary. Notes and names
/// from neighbouring folders are never evidence for a saved-text answer.
pub(crate) fn glossary(
    st: &AppState,
    folder: &str,
) -> Result<(String, Vec<miko_core::GlossaryEntry>)> {
    use crate::translation::{FOLDER_GLOSSARY_FILES, MAX_GLOSSARY_FILE_BYTES};
    use miko_translator::{merge_glossaries, parse_glossary_file_content};
    let src = folder_index::unwrap_source_folder(Path::new(folder.trim()));
    let root = directory(st, &src)?;
    let mut names = st.db.load_glossary("global").map_err(|_| CHANGED)?;
    for name in FOLDER_GLOSSARY_FILES {
        let path = src.join(name);
        if !path.try_exists().map_err(|_| CHANGED)? {
            continue;
        }
        let mut contents = String::new();
        open(st, &path, &root, MAX_GLOSSARY_FILE_BYTES)?
            .take(MAX_GLOSSARY_FILE_BYTES + 1)
            .read_to_string(&mut contents)
            .map_err(|_| CHANGED)?;
        if contents.len() as u64 > MAX_GLOSSARY_FILE_BYTES {
            return Err(LARGE);
        }
        names = merge_glossaries(&names, &parse_glossary_file_content(&contents, name));
    }
    let local = st
        .db
        .load_glossary(&format!(
            "folder:{}",
            src.to_string_lossy().to_ascii_lowercase()
        ))
        .map_err(|_| CHANGED)?;
    names = merge_glossaries(&names, &local);
    if names.len() > 8192 {
        return Err(LARGE);
    }
    let mut hash = Sha256::new();
    for n in &names {
        serde_json::to_writer(&mut hash, &(&n.src, &n.dst)).map_err(|_| CHANGED)?
    }
    Ok((hex::encode(hash.finalize()), names))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn inventory_binds_real_bytes_order_revisions_and_absences() {
        let mut id = [0u8; 12];
        getrandom::fill(&mut id).unwrap();
        let root = std::env::temp_dir().join(format!("ma03-inventory-{}", hex::encode(id)));
        let dir = root.join("01");
        fs::create_dir_all(&dir).unwrap();
        let folder = dir.to_str().unwrap();
        let st = AppState::init_in_memory(root.clone()).unwrap();
        let get = || read(&st, folder, "ru").unwrap();
        let out = root.join("01_RU");
        for n in ["1.png", "10.png"] {
            fs::write(dir.join(n), b"first").unwrap()
        }
        assert_eq!(get().pages[0].state, "unprocessed");
        assert!(!out.exists());
        fs::create_dir(&out).unwrap();
        let file = folder_index::manifest_path(&out);
        let line = json!({"id":7,"bbox":[0,0,10,20],"original_text":"凛","translated_text":"Рин"});
        let mut m = json!({"target_lang":"ru","source_dir":dir,"pages":{
            "1.png":{"revision":3,"blocks":[line,{"id":8,"bbox":[0,0,1,1],"is_deleted":true},{"id":9,"bbox":[0,0,1,1],"skip_reason":"skip"}]},
            "10.png":{"source_stamp":page_store::stamp(&dir.join("10.png")),"blocks":[line]},
            "gone.png":{"blocks":[]}
        }});
        let write = |m: &Value| fs::write(&file, m.to_string()).unwrap();
        write(&m);
        let a = get();
        assert_eq!((a.pages.len(), a.missing), (2, 1));
        assert_eq!((a.pages[0].deleted, a.pages[0].skipped), (1, 1));
        assert_eq!(a.pages[0].lines[0].id, a.pages[1].lines[0].id);
        assert_eq!(a.pages[1].revision, 0);
        fs::write(dir.join("2.png"), b"other").unwrap();
        let b = get();
        assert_eq!(b.pages[1].name, "2.png");
        assert_ne!(b.version, a.version);
        let ten = dir.join("10.png");
        let before = fs::metadata(&ten).unwrap().modified().unwrap();
        fs::write(&ten, b"other").unwrap();
        fs::OpenOptions::new()
            .write(true)
            .open(&ten)
            .unwrap()
            .set_modified(before)
            .unwrap();
        assert!(page_store::current(&m["pages"]["10.png"], &ten));
        let c = get();
        assert_ne!(c.version, b.version);
        assert_eq!(c.chapter, b.chapter);
        assert_ne!(c.pages[2].fingerprint, b.pages[2].fingerprint);
        assert_eq!(fs::read_to_string(&file).unwrap(), m.to_string());
        assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
        m["pages"]["1.png"]["revision"] = json!(4);
        write(&m);
        assert_ne!(get().version, c.version);
        m["pages"]["2.png"] = json!({"blocks":[]});
        m["pages"]["10.png"]["source_stamp"] = json!("stale");
        write(&m);
        let d = get();
        assert_eq!(d.pages[1].state, "empty");
        assert_eq!(d.pages[2].state, "stale");
        assert!(d.pages[2].lines.is_empty());
        m["pages"]["1.png"]["blocks"] = json!([line, line]);
        write(&m);
        assert_eq!(read(&st, folder, "ru").err(), Some(CHANGED));
        m["pages"]["../outside.png"] = json!({"blocks":[]});
        write(&m);
        assert_eq!(read(&st, folder, "ru").err(), Some(DENIED));
        assert_eq!(read(&st, r"\\example\share", "ru").err(), Some(DENIED));
        assert_eq!(
            read(&st, std::env::temp_dir().to_str().unwrap(), "ru").err(),
            Some(DENIED)
        );
        assert!(!safe_name("AUX.jpg") && !safe_name("page.png:data"));
        drop(st);
        fs::remove_dir_all(root).unwrap();
    }
}
