//! Chapter text exchange. The chapter fingerprint binds edits to the exported
//! revisions. page_store rechecks each source and revision at publication.
use crate::{
    folder_job::{collect_folder_images, natural_cmp, output_dir_for_folder, unwrap_source_folder},
    page_store as store, AppState,
};
pub(crate) mod snapshot;
use axum::{
    extract::{Query, State},
    http::StatusCode,
    Json,
};
use miko_core::{atomic::atomic_write, reject_unc_path, TextBlock};
use miko_renderer::RenderOptions;
use miko_translator::{strip_model_prefix, TranslateBatchRequest};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

#[derive(Deserialize)]
pub struct BookQuery {
    folder_path: String,
    target_lang: Option<String>,
    save_files: Option<bool>,
}
#[derive(Deserialize)]
pub struct Edit {
    folder_path: String,
    target_lang: Option<String>,
    book_text: Option<String>,
    dry_run: Option<bool>,
    ollama_model: Option<String>,
    reviewed: Option<bool>,
    preview_id: Option<String>,
}
#[derive(Deserialize)]
pub struct Find {
    folder_path: String,
    target_lang: Option<String>,
    find_text: String,
    replace_text: Option<String>,
    match_case: Option<bool>,
    search_in: Option<String>,
    dry_run: Option<bool>,
    preview_id: Option<String>,
}
type Error = (StatusCode, Json<Value>);
type Result<T> = std::result::Result<T, Error>;
fn error(code: StatusCode, msg: impl ToString) -> Error {
    (code, Json(json!({"detail":msg.to_string()})))
}
fn bad(msg: impl ToString) -> Error {
    error(StatusCode::BAD_REQUEST, msg)
}
fn failed(msg: impl ToString) -> Error {
    error(StatusCode::INTERNAL_SERVER_ERROR, msg)
}
fn conflict() -> Error {
    error(
        StatusCode::CONFLICT,
        "Глава изменилась. Сохраните свой текст отдельно и обновите предпросмотр.",
    )
}
fn allowed(st: &AppState, path: &Path) -> Result<()> {
    if !st.allowed_roots.is_within_allowed_roots(path) {
        return Err(error(StatusCode::FORBIDDEN, "Путь вне разрешённых папок"));
    }
    Ok(())
}
pub(crate) fn paths(st: &AppState, folder: &str, lang: &str) -> Result<(PathBuf, PathBuf)> {
    reject_unc_path(Some(folder), "folder_path").map_err(bad)?;
    let src = unwrap_source_folder(Path::new(folder.trim()));
    if !src.is_dir() || !matches!(lang, "en" | "ru" | "romaji") {
        return Err(bad("Проверьте папку и язык главы"));
    }
    allowed(st, &src)?;
    let out = output_dir_for_folder(&src, lang);
    if out.exists() {
        allowed(st, &out)?;
        let manifest = out.join(".translation_state.json");
        if manifest.exists() {
            allowed(st, &manifest)?;
        }
    }
    Ok((src, out))
}

struct Chapter {
    src: PathBuf,
    out: PathBuf,
    lang: String,
    header: String,
    pages: Vec<Page>,
}
#[derive(Clone)]
struct Page {
    index: usize,
    name: String,
    rev: u64,
    stamp: Value,
    blocks: Vec<TextBlock>,
    meta: Value,
}
impl Chapter {
    fn open(st: &AppState, folder: &str, lang: Option<&str>) -> Result<Self> {
        let lang = lang.unwrap_or("ru").trim().to_ascii_lowercase();
        let (src, out) = paths(st, folder, &lang)?;
        let m = store::read(&out).map_err(failed)?;
        if m["target_lang"]
            .as_str()
            .is_some_and(|l| !l.eq_ignore_ascii_case(&lang))
        {
            return Err(conflict());
        }
        let mut entries: Vec<_> = m["pages"]
            .as_object()
            .ok_or_else(|| bad("Нет страниц"))?
            .iter()
            .collect();
        entries.sort_by(|a, b| natural_cmp(a.0, b.0));
        let mut pages = Vec::new();
        let positions: HashMap<_, _> = collect_folder_images(&src)
            .into_iter()
            .enumerate()
            .filter_map(|(idx, path)| Some((path.file_name()?.to_str()?.to_owned(), idx + 1)))
            .collect();
        let mut digest = Sha256::new();
        digest.update(serde_json::to_vec(&(&src, &lang)).map_err(failed)?);
        for (name, meta) in entries {
            let path = src.join(name);
            if path.file_name().and_then(|x| x.to_str()) != Some(name) || !path.is_file() {
                return Err(conflict());
            }
            allowed(st, &path)?;
            if !store::current(meta, &path) {
                return Err(conflict());
            }
            let stamp = store::stamp(&path);
            let rev = store::revision(meta);
            let blocks: Vec<TextBlock> =
                serde_json::from_value(meta["blocks"].clone()).map_err(bad)?;
            let mut ids = HashSet::new();
            if blocks.iter().any(|b| !ids.insert(b.id)) {
                return Err(bad("Повторяется ID реплики на одной странице"));
            }
            digest
                .update(serde_json::to_vec(&(name, rev, &stamp, &meta["blocks"])).map_err(failed)?);
            pages.push(Page {
                index: *positions.get(name).ok_or_else(conflict)?,
                name: name.clone(),
                rev,
                stamp,
                blocks,
                meta: meta.clone(),
            });
        }
        Ok(Self {
            src,
            out,
            lang,
            header: format!("<!-- miko-book-v1 {} -->", hex::encode(digest.finalize())),
            pages,
        })
    }

    fn export(&self, st: &AppState, save: bool) -> Result<Value> {
        let mut md = vec![self.header.clone()];
        let mut txt = md.clone();
        let mut pages = Vec::new();
        let mut total = 0;
        for p in &self.pages {
            let title = format!("=== {} ===", p.name);
            md.push(title.clone());
            txt.push(title);
            let mut turns = Vec::new();
            for b in p.blocks.iter().filter(|b| !b.is_deleted) {
                let tr = json!(b.translated_text);
                md.push(format!("[{}] {tr}", b.id));
                txt.push(format!("[{}] {} || {tr}", b.id, json!(b.original_text)));
                turns.push(json!({"id":b.id,"original_text":b.original_text,"translated_text":tr,"translation_local":b.translation_local}));
                total += 1;
            }
            pages.push(json!({"page":p.name,"revision":p.rev,"blocks":turns}));
        }
        let script = txt.join("\n");
        let mut data = json!({"status":"ok","source_dir":self.src,"output_dir":self.out,
            "pages":pages,"script_text":script,"book_md":md.join("\n"),"bilingual_txt":script,
            "bilingual_json":{"version":self.header,"target_lang":self.lang,"total_pages":pages.len(),"total_blocks":total,"pages":pages}});
        if save {
            if total == 0 {
                return Err(bad("В главе нет реплик для экспорта"));
            }
            let dir = self.out.join(".miko");
            std::fs::create_dir_all(&dir).map_err(failed)?;
            allowed(st, &dir)?;
            for (key, file) in [
                ("book_md", "_chapter_book.md"),
                ("bilingual_txt", "_chapter_script_bilingual.txt"),
                ("bilingual_json", "_chapter_script_bilingual.json"),
            ] {
                let path = dir.join(file);
                if path.exists() {
                    allowed(st, &path)?
                }
                let bytes = if let Some(text) = data[key].as_str() {
                    text.as_bytes().to_vec()
                } else {
                    serde_json::to_vec_pretty(&data[key]).map_err(failed)?
                };
                atomic_write(&path, &bytes).map_err(failed)?;
                data[format!("{key}_path")] = json!(path);
            }
        }
        Ok(data)
    }

    fn parse(&mut self, text: &str, reviewed: bool) -> Result<()> {
        let mut lines = text.trim_start_matches('\u{feff}').lines();
        let first = lines.next().ok_or_else(|| bad("Книга пуста"))?;
        if first.trim() != self.header {
            return Err(conflict());
        }
        let mut expected = HashMap::new();
        let mut names = HashSet::new();
        for (i, p) in self.pages.iter().enumerate() {
            names.insert(p.name.clone());
            for (j, b) in p.blocks.iter().enumerate().filter(|(_, b)| !b.is_deleted) {
                expected.insert((p.name.clone(), b.id), (i, j));
            }
        }
        let mut page = "";
        for (n, line) in lines.enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let invalid = || {
                bad(format!(
                    "Строка {}. Проверьте страницу, ID, оригинал и кавычки.",
                    n + 2
                ))
            };
            if let Some(title) = line
                .strip_prefix("=== ")
                .and_then(|t| t.strip_suffix(" ==="))
            {
                if !names.remove(title) {
                    return Err(invalid());
                }
                page = title;
                continue;
            }
            let (id, rest) = line
                .strip_prefix('[')
                .and_then(|s| s.split_once(']'))
                .ok_or_else(invalid)?;
            let id = id.parse::<i64>().map_err(|_| invalid())?;
            let (i, j) = expected
                .remove(&(page.to_owned(), id))
                .ok_or_else(invalid)?;
            let b = &mut self.pages[i].blocks[j];
            // Read the first quoted field before looking for a separator. Both
            // original and translation may themselves contain " || " and newlines.
            let rest = rest.trim();
            let mut fields = serde_json::Deserializer::from_str(rest).into_iter::<String>();
            let first = fields.next().and_then(|v| v.ok()).ok_or_else(invalid)?;
            let tail = rest[fields.byte_offset()..].trim();
            let tr = if tail.is_empty() {
                first
            } else {
                if first != b.original_text {
                    return Err(invalid());
                }
                serde_json::from_str(tail.strip_prefix("||").ok_or_else(invalid)?)
                    .map_err(|_| invalid())?
            };
            if tr != b.translated_text {
                b.translated_text = tr;
                b.translation_local |= reviewed;
            }
        }
        if !expected.is_empty() || !names.is_empty() {
            return Err(bad("В книге отсутствуют страницы или реплики. Для удаления текста оставьте пустые кавычки."));
        }
        Ok(())
    }
}

pub(crate) fn auto_export(st: &AppState, src: &Path, lang: &str) -> Result<()> {
    Chapter::open(st, &src.to_string_lossy(), Some(lang))?.export(st, true)?;
    Ok(())
}
pub async fn get(
    State(st): State<Arc<AppState>>,
    Query(q): Query<BookQuery>,
) -> Result<Json<Value>> {
    let chapter = Chapter::open(&st, &q.folder_path, q.target_lang.as_deref())?;
    Ok(Json(chapter.export(&st, q.save_files.unwrap_or(false))?))
}

/// Render persisted translations only. No OCR, prepass or LLM request.
pub async fn render_folder(
    State(st): State<Arc<AppState>>,
    Json(q): Json<crate::folder_job::TranslateFolderPayload>,
) -> Result<Json<Value>> {
    let slot = st
        .folder_slot
        .clone()
        .try_lock_owned()
        .map_err(|_| error(StatusCode::CONFLICT, "Папка уже обрабатывается"))?;
    let mut cfg = st.config.read().unwrap_or_else(|e| e.into_inner()).clone();
    q.apply(&mut cfg);
    tokio::task::spawn_blocking(move || {
        let _slot=slot;
        let chapter=Chapter::open(&st,&q.folder_path,q.target_lang.as_deref())?;
        let total=collect_folder_images(&chapter.src).len();
        let mut rendered=0;
        let mut failures=Vec::new();
        for page in chapter.pages {
            let has_layers = crate::redraw_store::page_has_layers(&page.meta);
            let has_text = page
                .blocks
                .iter()
                .any(|b| !b.is_deleted && !b.translated_text.trim().is_empty());
            if page.meta["pending_review_ids"]
                .as_array()
                .is_some_and(|v| !v.is_empty())
                || (!has_text && !has_layers)
            {
                continue;
            }
            let name = page.name.clone();
            match render(&st, &chapter.src, &chapter.out, &chapter.lang, page, Some(&cfg)) {
                Ok(()) => rendered += 1,
                Err(e) => failures.push(json!({"page":name,"detail":e})),
            }
        }
        let status=if failures.is_empty(){"ok"}else if rendered>0{"partial"}else{"error"};
        let data=json!({"status":status,"rerendered_pages_count":rendered,
            "skipped_pages_count":total.saturating_sub(rendered+failures.len()),"failed_pages":failures});
        if status=="error"{return Err((StatusCode::INTERNAL_SERVER_ERROR,Json(data)))}
        Ok(Json(data))
    }).await.map_err(failed)?
}

fn render(
    st: &AppState,
    src: &Path,
    out: &Path,
    lang: &str,
    mut page: Page,
    style_override: Option<&miko_core::AppConfig>,
) -> std::result::Result<(), String> {
    let source = src.join(&page.name);
    let dest = out.join(&page.name);
    if !st.allowed_roots.is_within_allowed_roots(&source)
        || !st.allowed_roots.is_within_allowed_roots(out)
        || (dest.exists() && !st.allowed_roots.is_within_allowed_roots(&dest))
    {
        return Err("Путь вне разрешённых папок".into());
    }
    store::edit_snapshot(&source, &dest, Some(page.rev))?;
    let rgb = image::open(&source).map_err(|e| e.to_string())?.to_rgb8();
    let cfg = style_override
        .cloned()
        .unwrap_or_else(|| st.config.read().unwrap_or_else(|e| e.into_inner()).clone());
    let prepared = {
        let mut clean_opts = crate::translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        crate::redraw_store::prepare_page_canvas(
            st,
            "Книга главы · очистка",
            Some(&source),
            Some(out),
            Some(&page.meta),
            &rgb,
            &page.blocks,
            clean_opts,
        )?
    };
    let page_sfx_layers = crate::redraw_store::parse_page_sfx_layers(&page.meta);
    let page_sfx_excl: Vec<miko_core::SfxExclusionRect> =
        serde_json::from_value(page.meta["sfx_exclusions"].clone()).unwrap_or_default();
    if let Some(cfg) = style_override {
        page.meta = json!({"default_font":cfg.default_font,"min_font_size":cfg.min_font_size,
            "max_font_size":cfg.max_font_size,"font_scale_pct":cfg.font_scale_pct,
            "uppercase":cfg.uppercase,"overflow_mode":cfg.overflow_mode});
    }
    let m = &page.meta;
    let mut style = cfg.clone();
    if let Some(font) = m["default_font"].as_str() {
        style.default_font = font.to_owned()
    }
    let min_fs = m["min_font_size"]
        .as_i64()
        .unwrap_or(cfg.min_font_size as i64) as i32;
    let max_fs = m["max_font_size"]
        .as_i64()
        .unwrap_or(cfg.max_font_size as i64) as i32;
    let scale_pct = m["font_scale_pct"]
        .as_u64()
        .unwrap_or(cfg.font_scale_pct as u64) as u32;
    let uppercase = m["uppercase"].as_bool().unwrap_or(cfg.uppercase);
    let overflow_mode = m["overflow_mode"]
        .as_str()
        .unwrap_or(&cfg.overflow_mode)
        .to_owned();
    let typo_sig = json!({
        "font": style.default_font,
        "min": min_fs,
        "max": max_fs,
        "scale": scale_pct,
        "upper": uppercase,
        "ovf": overflow_mode,
    });
    let (render, _) = st
        .renderer
        .render_page_with_sfx(
            &prepared.canvas,
            &mut page.blocks,
            &page_sfx_layers,
            &RenderOptions {
                min_font_size: min_fs,
                max_font_size: max_fs,
                font_scale_pct: scale_pct,
                uppercase,
                overflow_mode,
                default_font_path: style.resolve_default_font_path(&st.base_dir),
            },
        )
        .map_err(|e| e.to_string())?;
    let mut data = store::page_data(&page.blocks);
    if style_override.is_some() {
        for (key, value) in m.as_object().expect("style object") {
            data[key] = value.clone();
        }
    }
    data["target_lang"] = json!(lang);
    data["source_sha256"] = json!(prepared.source_sha256);
    data["composite_hash"] = json!(prepared.composite_hash);
    data["final_render_key"] = json!(crate::redraw_store::compute_final_render_key_with_sfx(
        &prepared.composite_hash,
        &page.blocks,
        &typo_sig,
        &page_sfx_excl,
        &page_sfx_layers,
    ));
    store::publish(
        &source,
        &dest,
        page.rev,
        &page.stamp,
        data,
        &store::encode(&dest, &render.rendered)?,
    )?;
    store::mirror(st, &source, lang, &page.stamp, &page.blocks);
    Ok(())
}

impl Chapter {
    async fn finish(
        self,
        st: Arc<AppState>,
        before: Vec<Page>,
        dry: bool,
        token: Option<&str>,
        import: bool,
    ) -> Result<Json<Value>> {
        let start = Instant::now();
        let mut matches = Vec::new();
        let mut changed = Vec::new();
        for (old, new) in before.iter().zip(self.pages) {
            let initial = matches.len();
            for (a, b) in old.blocks.iter().zip(&new.blocks) {
                let (from, to) = if a.original_text != b.original_text {
                    (&a.original_text, &b.original_text)
                } else {
                    (&a.translated_text, &b.translated_text)
                };
                if from == to {
                    continue;
                }
                matches.push(
                    json!({"page":new.name,"page_rel_path":new.name,"page_index":new.index,
                   "block_id":a.id,"original_text":a.original_text,"revision":new.rev,
                   "field":if a.original_text!=b.original_text{"original"}else{"translated"},
                   "translation_local":b.translation_local,
                   "before":from,"after":to,"before_text":from,"after_text":to}),
                );
            }
            let count = matches.len() - initial;
            if count > 0 {
                changed.push((new, count))
            }
        }
        let preview_id = hex::encode(Sha256::digest(
            serde_json::to_vec(&(&self.header, &matches)).map_err(failed)?,
        ));
        if !dry && (!import || token.is_some()) && token != Some(&preview_id) {
            return Err(conflict());
        }
        let total = changed.len();
        let mut failures = Vec::new();
        let mut pages = 0;
        let mut updates = 0;
        if !dry {
            for (page, count) in changed {
                let (s, src, out, lang) = (
                    st.clone(),
                    self.src.clone(),
                    self.out.clone(),
                    self.lang.clone(),
                );
                let name = page.name.clone();
                match tokio::task::spawn_blocking(move || render(&s, &src, &out, &lang, page, None))
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|x| x)
                {
                    Ok(()) => {
                        pages += 1;
                        updates += count
                    }
                    Err(e) => failures.push(json!({"page":name,"detail":e})),
                }
            }
        }
        let status = if failures.is_empty() {
            "ok"
        } else if pages == 0 {
            "error"
        } else {
            "partial"
        };
        let mut data = json!({"status":status,"matches_count":matches.len(),"matches":matches,"preview_id":preview_id,
            "dry_run":dry,"affected_pages_count":total,"rerendered_pages_count":pages,"failed_pages":failures,
            "updated_blocks_count":updates,"updated_blocks":updates,"processing_time_sec":start.elapsed().as_secs_f64()});
        if status == "error" {
            data["detail"] =
                json!("Не удалось записать изменения. Проверьте версии страниц и права на запись.");
            let code = if failures.iter().all(|f| {
                f["detail"]
                    .as_str()
                    .is_some_and(|m| m.starts_with("Конфликт"))
            }) {
                StatusCode::CONFLICT
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            return Err((code, Json(data)));
        }
        if import && !dry && updates > 0 && status == "ok" {
            match Chapter::open(&st, &self.src.to_string_lossy(), Some(&self.lang))
                .and_then(|c| c.export(&st, false))
            {
                Ok(v) => data["book"] = v,
                Err(_) => data["reload_required"] = json!(true),
            }
        }
        Ok(Json(data))
    }
}
pub async fn find(State(st): State<Arc<AppState>>, Json(q): Json<Find>) -> Result<Json<Value>> {
    if q.find_text.is_empty() {
        return Err(bad("Пустая строка поиска"));
    }
    let re = regex::RegexBuilder::new(&regex::escape(&q.find_text))
        .case_insensitive(!q.match_case.unwrap_or(false))
        .build()
        .map_err(bad)?;
    let replacement = q.replace_text.as_deref().unwrap_or("");
    let orig = match q.search_in.as_deref().unwrap_or("translated") {
        "original" => true,
        "translated" | "translation" => false,
        _ => return Err(bad("Неизвестное поле поиска")),
    };
    let mut c = Chapter::open(&st, &q.folder_path, q.target_lang.as_deref())?;
    let before = c.pages.clone();
    for p in &mut c.pages {
        for b in p.blocks.iter_mut().filter(|b| !b.is_deleted) {
            let field = if orig {
                &mut b.original_text
            } else {
                &mut b.translated_text
            };
            *field = re
                .replace_all(field, regex::NoExpand(replacement))
                .into_owned();
        }
    }
    c.finish(
        st,
        before,
        q.dry_run.unwrap_or(true),
        q.preview_id.as_deref(),
        false,
    )
    .await
}
pub async fn import(State(st): State<Arc<AppState>>, Json(q): Json<Edit>) -> Result<Json<Value>> {
    let mut c = Chapter::open(&st, &q.folder_path, q.target_lang.as_deref())?;
    let before = c.pages.clone();
    c.parse(
        q.book_text.as_deref().unwrap_or(""),
        q.reviewed.unwrap_or(false),
    )?;
    c.finish(
        st,
        before,
        q.dry_run.unwrap_or(true),
        q.preview_id.as_deref(),
        true,
    )
    .await
}
pub async fn proofread(
    State(st): State<Arc<AppState>>,
    Json(q): Json<Edit>,
) -> Result<Json<Value>> {
    let cfg = st.config.read().unwrap_or_else(|e| e.into_inner()).clone();
    let model = q.ollama_model.unwrap_or(cfg.selected_model);
    let (prefix, name) = strip_model_prefix(&model);
    if !matches!(prefix, Some("ollama" | "llamacpp")) || name.trim().is_empty() {
        return Err(bad(
            "Для вычитки выберите локальную модель Ollama или llama.cpp",
        ));
    }
    let mut c = Chapter::open(&st, &q.folder_path, q.target_lang.as_deref())?;
    c.parse(q.book_text.as_deref().unwrap_or(""), false)?;
    let mut req = TranslateBatchRequest {
        model,
        target_lang: c.lang.clone(),
        glossary: st.db.load_glossary("global").unwrap_or(cfg.glossary),
        canon_overrides: st.db.load_canon_overrides("en").unwrap_or_default(),
        adult_canon_en: cfg.adult_canon_en,
        local_num_ctx: cfg.local_num_ctx,
        llamacpp_n_cpu_moe: cfg.llamacpp_n_cpu_moe,
        bypass_target_lang_skip: true,
        ..Default::default()
    };
    let mut count = 0;
    let mut checked = 0;
    for page in &mut c.pages {
        // Reserve space for the system prompt, context and model output.
        // Split at turn boundaries so IDs always describe complete lines.
        let budget = (req.local_num_ctx as usize / 2).max(512);
        let mut remaining = page.blocks.as_mut_slice();
        while !remaining.is_empty() {
            let mut size = 0;
            let mut end = 0;
            for b in remaining.iter().take(12) {
                size += b.original_text.len() + b.translated_text.len() + 60;
                if size > budget && end > 0 {
                    break;
                }
                end += 1;
            }
            let (part, tail) = remaining.split_at_mut(end);
            remaining = tail;
            let mask: Vec<_> = part
                .iter()
                .map(|b| {
                    !b.is_deleted
                        && !b.original_text.trim().is_empty()
                        && !b.translated_text.trim().is_empty()
                })
                .collect();
            if !mask.contains(&true) {
                continue;
            }
            checked += mask.iter().filter(|v| **v).count();
            count += st
                .translator
                .proofread_local_page(&req, part, &mask, None)
                .await
                .map_err(|_| {
                    error(
                        StatusCode::BAD_GATEWAY,
                        format!(
                            "Локальная вычитка не завершена на странице {}. Книга не изменена.",
                            page.name
                        ),
                    )
                })?;
            req.context_lines = part
                .iter()
                .zip(&mask)
                .rev()
                .filter(|(_, valid)| **valid)
                .take(4)
                .map(|(b, _)| b.translated_text.chars().take(160).collect())
                .collect();
            req.context_lines.reverse();
        }
    }
    if checked == 0 {
        return Err(bad("Нет переведённых реплик для вычитки"));
    }
    let mut v = c.export(&st, false)?;
    v["suggested_count"] = json!(count);
    v["checked_count"] = json!(checked);
    Ok(Json(v))
}

/// Чистый `dry_run` поиска и замены по разрешённым страницам с поддержкой индивидуальных исключений
/// (`exclude_keys` формата `"<page>#<block_id>"`) и вычислением стабильного `preview_id` (MA-06.3).
#[allow(clippy::too_many_arguments)]
pub(crate) fn preview_replace_scoped(
    st: &AppState,
    folder: &str,
    lang: &str,
    allowed_pages: &[String],
    find_text: &str,
    replace_text: &str,
    match_case: bool,
    search_in: &str,
    exclude_keys: &HashSet<String>,
) -> Result<Value> {
    if find_text.is_empty() {
        return Err(bad("Пустая строка поиска"));
    }
    let orig = match search_in {
        "original" => true,
        "translated" | "translation" => false,
        _ => return Err(bad("Неизвестное поле поиска")),
    };
    let re = regex::RegexBuilder::new(&regex::escape(find_text))
        .case_insensitive(!match_case)
        .build()
        .map_err(bad)?;
    let chapter = Chapter::open(st, folder, Some(lang))?;
    let allowed_set: HashSet<&str> = allowed_pages.iter().map(String::as_str).collect();
    let mut all_matches = Vec::new();
    let mut active_matches = Vec::new();
    let mut excluded_matches = Vec::new();
    let mut page_revisions = std::collections::BTreeMap::<String, u64>::new();
    let mut all_blocks = Vec::new();

    for p in &chapter.pages {
        if !allowed_set.is_empty() && !allowed_set.contains(p.name.as_str()) {
            continue;
        }
        all_blocks.extend(p.blocks.iter().cloned());
        for b in p.blocks.iter().filter(|b| !b.is_deleted) {
            let from = if orig {
                &b.original_text
            } else {
                &b.translated_text
            };
            let to = re
                .replace_all(from, regex::NoExpand(replace_text))
                .into_owned();
            if to == *from {
                continue;
            }
            let key = format!("{}#{}", p.name, b.id);
            let is_excluded = exclude_keys.contains(&key);
            let item = json!({
                "key": key,
                "page": p.name,
                "page_index": p.index,
                "block_id": b.id,
                "revision": p.rev,
                "field": if orig { "original" } else { "translated" },
                "original_text": b.original_text,
                "before": from,
                "after": to,
                "excluded": is_excluded,
            });
            if is_excluded {
                excluded_matches.push(item.clone());
            } else {
                page_revisions.insert(p.name.clone(), p.rev);
                active_matches.push(item.clone());
            }
            all_matches.push(item);
        }
    }

    let preview_id = hex::encode(Sha256::digest(
        serde_json::to_vec(&(&chapter.header, &active_matches)).map_err(failed)?,
    ));
    let affected_pages: Vec<Value> = page_revisions
        .iter()
        .map(|(page, rev)| json!({"page": page, "expected_revision": rev}))
        .collect();
    let cfg = st.config.read().unwrap_or_else(|e| e.into_inner()).clone();
    let glossary = crate::translation::glossary(st, &cfg, Some(&chapter.src), &[]);
    let ambiguous_names = miko_translator::detect_ambiguous_names(&glossary, &all_blocks);

    Ok(json!({
        "status": "ok",
        "dry_run": true,
        "header": chapter.header,
        "preview_id": preview_id,
        "total_matches": all_matches.len(),
        "active_matches_count": active_matches.len(),
        "excluded_matches_count": excluded_matches.len(),
        "matches": all_matches,
        "active_matches": active_matches,
        "excluded_matches": excluded_matches,
        "affected_pages": affected_pages,
        "page_revisions": page_revisions,
        "glossary_digest": crate::translation::glossary_digest(st, &cfg, Some(&chapter.src)),
        "ambiguous_names": ambiguous_names,
    }))
}

/// Один элемент подтверждённой пакетной правки или вычитки (MA-06.3–06.4).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ScopedBlockEdit {
    pub page: String,
    pub block_id: i64,
    pub expected_revision: u64,
    pub before_text: String,
    pub after_text: String,
    #[serde(default)]
    pub is_original: bool,
}

/// Вычисляет детерминированный `preview_id` для набора редакторских правок (вычитка / замена).
pub(crate) fn compute_edits_preview_id(
    st: &AppState,
    folder: &str,
    lang: &str,
    edits: &[ScopedBlockEdit],
) -> Result<(String, HashMap<String, u64>)> {
    let chapter = Chapter::open(st, folder, Some(lang))?;
    let mut revs = HashMap::new();
    let mut normalized = Vec::new();
    for e in edits {
        let page = chapter
            .pages
            .iter()
            .find(|p| p.name == e.page)
            .ok_or_else(|| bad(format!("Страница {} не найдена в манифесте", e.page)))?;
        if page.rev != e.expected_revision {
            return Err(conflict());
        }
        let blk = page
            .blocks
            .iter()
            .find(|b| b.id == e.block_id && !b.is_deleted)
            .ok_or_else(|| bad(format!("Реплика #{} на {} не найдена", e.block_id, e.page)))?;
        let cur = if e.is_original {
            &blk.original_text
        } else {
            &blk.translated_text
        };
        if cur != &e.before_text {
            return Err(conflict());
        }
        revs.insert(e.page.clone(), page.rev);
        normalized.push(json!({
            "page": e.page,
            "block_id": e.block_id,
            "revision": page.rev,
            "is_original": e.is_original,
            "before": e.before_text,
            "after": e.after_text,
        }));
    }
    let preview_id = hex::encode(Sha256::digest(
        serde_json::to_vec(&(&chapter.header, &normalized)).map_err(failed)?,
    ));
    Ok((preview_id, revs))
}

/// Публикует подтверждённый набор правок постранично через `page_store`, проверяя `expected_revision`
/// каждой страницы независимо: конфликт на одной странице оставляет её в `failed_pages`, не блокируя
/// публикацию остальных (X01 / X11 / MA-06.4).
pub(crate) async fn apply_scoped_edits(
    st: Arc<AppState>,
    folder: &str,
    lang: &str,
    allowed_pages: &[String],
    edits: &[ScopedBlockEdit],
    reviewed: bool,
) -> Result<Value> {
    let start = Instant::now();
    let (src, out) = paths(&st, folder, lang)?;
    let manifest = store::read(&out).map_err(failed)?;
    if manifest["target_lang"]
        .as_str()
        .is_some_and(|l| !l.eq_ignore_ascii_case(lang))
    {
        return Err(conflict());
    }
    let allowed_set: HashSet<&str> = allowed_pages.iter().map(String::as_str).collect();
    let mut by_page: std::collections::BTreeMap<String, Vec<&ScopedBlockEdit>> =
        std::collections::BTreeMap::new();
    for e in edits {
        if !allowed_set.is_empty() && !allowed_set.contains(e.page.as_str()) {
            return Err(error(
                StatusCode::FORBIDDEN,
                "Страница выходит за пределы открытой области",
            ));
        }
        by_page.entry(e.page.clone()).or_default().push(e);
    }

    let mut succeeded_pages = Vec::new();
    let mut failed_pages = Vec::new();
    let mut updated_blocks = 0usize;

    for (page_name, page_edits) in by_page {
        let Some(expected_rev) = page_edits.first().map(|e| e.expected_revision) else {
            continue;
        };
        if page_edits
            .iter()
            .any(|e| e.expected_revision != expected_rev)
        {
            failed_pages.push(json!({
                "page": page_name,
                "conflict": true,
                "detail": "Несогласованная expected_revision внутри страницы",
            }));
            continue;
        }
        let source_path = src.join(&page_name);
        let dest_path = out.join(&page_name);
        if source_path.file_name().and_then(|x| x.to_str()) != Some(page_name.as_str())
            || !source_path.is_file()
        {
            failed_pages.push(json!({
                "page": page_name,
                "conflict": true,
                "detail": "Исходный файл страницы изменился или отсутствует",
            }));
            continue;
        }
        if !st.allowed_roots.is_within_allowed_roots(&source_path) {
            failed_pages.push(json!({
                "page": page_name,
                "conflict": false,
                "detail": "Путь вне разрешённых папок",
            }));
            continue;
        }
        let live_rev = match store::edit_snapshot(&source_path, &dest_path, Some(expected_rev)) {
            Ok(r) => r,
            Err(e) => {
                failed_pages.push(json!({
                    "page": page_name,
                    "conflict": e.starts_with("Конфликт"),
                    "detail": e,
                }));
                continue;
            }
        };
        let live_manifest = match store::read(&out) {
            Ok(m) => m,
            Err(e) => {
                failed_pages.push(json!({
                    "page": page_name,
                    "conflict": false,
                    "detail": e.to_string(),
                }));
                continue;
            }
        };
        let Some(meta) = live_manifest["pages"].get(&page_name).cloned() else {
            failed_pages.push(json!({
                "page": page_name,
                "conflict": true,
                "detail": "Страница отсутствует в манифесте",
            }));
            continue;
        };
        let mut blocks: Vec<TextBlock> = match serde_json::from_value(meta["blocks"].clone()) {
            Ok(b) => b,
            Err(e) => {
                failed_pages.push(json!({
                    "page": page_name,
                    "conflict": false,
                    "detail": e.to_string(),
                }));
                continue;
            }
        };
        let mut mismatch: Option<String> = None;
        let mut applied_here = 0usize;
        for e in &page_edits {
            let Some(blk) = blocks
                .iter_mut()
                .find(|b| b.id == e.block_id && !b.is_deleted)
            else {
                mismatch = Some(format!(
                    "Конфликт: реплика #{} больше не существует",
                    e.block_id
                ));
                break;
            };
            let current = if e.is_original {
                &blk.original_text
            } else {
                &blk.translated_text
            };
            if current != &e.before_text {
                mismatch = Some(format!(
                    "Конфликт: текст реплики #{} изменился до подтверждения",
                    e.block_id
                ));
                break;
            }
            if e.is_original {
                blk.original_text = e.after_text.clone();
            } else {
                blk.translated_text = e.after_text.clone();
                blk.translation_local |= reviewed;
            }
            applied_here += 1;
        }
        if let Some(detail) = mismatch {
            failed_pages.push(json!({
                "page": page_name,
                "conflict": true,
                "detail": detail,
            }));
            continue;
        }
        let stamp = store::stamp(&source_path);
        let page_obj = Page {
            index: 0,
            name: page_name.clone(),
            rev: live_rev,
            stamp,
            blocks: blocks.clone(),
            meta,
        };
        let st_c = st.clone();
        let src_c = src.clone();
        let out_c = out.clone();
        let lang_c = lang.to_string();
        match tokio::task::spawn_blocking(move || {
            render(&st_c, &src_c, &out_c, &lang_c, page_obj, None)
        })
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r)
        {
            Ok(()) => {
                let new_rev = store::read(&out)
                    .ok()
                    .and_then(|m| m["pages"].get(&page_name).map(store::revision))
                    .unwrap_or(live_rev + 1);
                updated_blocks += applied_here;
                succeeded_pages.push(json!({
                    "page": page_name,
                    "previous_revision": live_rev,
                    "revision": new_rev,
                    "updated_blocks": applied_here,
                    "blocks": blocks,
                }));
            }
            Err(e) => {
                failed_pages.push(json!({
                    "page": page_name,
                    "conflict": e.starts_with("Конфликт"),
                    "detail": e,
                }));
            }
        }
    }

    let status = if failed_pages.is_empty() {
        "ok"
    } else if succeeded_pages.is_empty() {
        "error"
    } else {
        "partial"
    };
    let data = json!({
        "status": status,
        "succeeded_pages": succeeded_pages,
        "failed_pages": failed_pages,
        "rerendered_pages_count": succeeded_pages.len(),
        "updated_blocks_count": updated_blocks,
        "processing_time_sec": start.elapsed().as_secs_f64(),
    });
    if status == "error" {
        let code = if failed_pages
            .iter()
            .all(|f| f["conflict"].as_bool() == Some(true))
        {
            StatusCode::CONFLICT
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        return Err((code, Json(data)));
    }
    Ok(data)
}
