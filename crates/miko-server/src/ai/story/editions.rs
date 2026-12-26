//! Immutable revisions. A draft is named separately and never becomes a branch
//! head until its owner explicitly saves it against a live snapshot.
use super::*;
use std::io::ErrorKind;

fn io_error(_: std::io::Error) -> StoryError {
    StoryError::status(StatusCode::INTERNAL_SERVER_ERROR)
}
fn conflict() -> StoryError {
    StoryError::with(StatusCode::CONFLICT, "Глава или редакция изменилась")
}
fn denied() -> StoryError {
    StoryError::status(StatusCode::FORBIDDEN)
}

// Share the page writer's manifest lock. Never take the device lease here.
pub(super) fn lock_chapter(state: &AppState, scope: &Scope) -> Result<fs::File> {
    let (_, out) =
        crate::chapter_book::paths(state, &scope.folder, &scope.lang).map_err(|_| denied())?;
    let path = out.join(".translation_state.lock");
    if !state.allowed_roots.is_within_allowed_roots(&out) || is_reparse(&out) {
        return Err(denied());
    }
    match fs::symlink_metadata(&path) {
        Ok(m) if !m.is_file() || is_reparse(&path) => return Err(denied()),
        Err(e) if e.kind() != ErrorKind::NotFound => return Err(denied()),
        _ => {}
    }
    let file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(io_error)?;
    file.try_lock()
        .map_err(|_| StoryError::with(StatusCode::LOCKED, "Глава занята, повторите сохранение"))?;
    Ok(file)
}

pub(super) fn verify_live(state: &AppState, scope: &Scope) -> Result<()> {
    let fresh = snapshot::read(state, &scope.folder, &scope.lang).map_err(StoryError::status)?;
    if fresh.version != scope.version || fresh.chapter != scope.chapter {
        return Err(conflict());
    }
    Ok(())
}

pub(super) fn new_edition(
    scope: &Scope,
    kind: StoryKind,
    profile: &Profile,
    text: String,
    links: Vec<StoryCitation>,
) -> Result<StoryEdition> {
    let timestamp = now();
    if text.trim().is_empty() {
        return Err(StoryError::status(StatusCode::UNPROCESSABLE_ENTITY));
    }
    let processed_pages = links
        .iter()
        .map(|link| link.page)
        .collect::<HashSet<_>>()
        .len();
    Ok(StoryEdition {
        id: super::super::chat::id().map_err(StoryError::status)?,
        kind,
        title: kind.title().into(),
        generation: 1,
        expected_revision: scope.version.clone(),
        target_lang: scope.lang.clone(),
        text,
        processed_lines: links.len(),
        processed_pages,
        total_lines: scope.line_count(),
        total_pages: scope.pages.len(),
        partial: scope.partial || links.len() != scope.line_count(),
        links,
        snapshot_version: scope.version.clone(),
        model: profile.model.clone(),
        prompt_version: STORY_PROMPT_VERSION.into(),
        creative: kind.creative(),
        manual: false,
        draft: false,
        auto_key: None,
        parent_id: None,
        scope_id: scope.id.clone(),
        coverage: scope.coverage.clone(),
        folder_path: scope.folder.clone(),
        chapter: scope.chapter.clone(),
        warning: (kind == StoryKind::Synopsis).then(|| "Синопсис содержит развязку.".into()),
        created_at: timestamp,
        updated_at: timestamp,
    })
}

fn parse_file_name(name: &str) -> Option<(&str, bool)> {
    let stem = name.strip_suffix(".json")?;
    let (id, draft) = stem
        .strip_suffix(".draft")
        .map_or((stem, false), |id| (id, true));
    valid_id(id).then_some((id, draft))
}

fn load(
    state: &AppState,
    path: &Path,
    kind: StoryKind,
    id: &str,
    draft: bool,
) -> Result<StoryEdition> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            StoryError::with(StatusCode::NOT_FOUND, "Версия истории не найдена")
        } else {
            denied()
        }
    })?;
    if !meta.is_file() || is_reparse(path) || !state.allowed_roots.is_within_allowed_roots(path) {
        return Err(denied());
    }
    if meta.len() > MAX_EDITION_BYTES as u64 {
        return Err(StoryError::status(StatusCode::PAYLOAD_TOO_LARGE));
    }
    let bytes = fs::read(path).map_err(io_error)?;
    let mut item: StoryEdition = serde_json::from_slice(&bytes).map_err(|_| conflict())?;
    if item.id != id || item.kind != kind || (item.draft && !draft) || item.generation == 0 {
        return Err(conflict());
    }
    // Pre-MA-04 draft files have the suffix but no serialized flag.
    item.draft = draft;
    Ok(item)
}

fn visible(scope: &Scope, item: &StoryEdition) -> bool {
    if item.folder_path != scope.folder
        || item.chapter != scope.chapter
        || item.target_lang != scope.lang
    {
        return false;
    }
    // Legacy versions did not persist full coverage. A truncated citation list
    // cannot prove that an edition is safe in a narrower selection.
    if scope.unrestricted {
        return true;
    }
    if item.coverage.is_empty() {
        return item.scope_id == scope.id;
    }
    let allowed: HashSet<_> = scope.coverage.iter().collect();
    item.coverage.iter().all(|name| allowed.contains(name))
        && item.links.iter().all(|link| allowed.contains(&link.name))
}

pub(super) fn read_edition(
    state: &AppState,
    scope: &Scope,
    kind: StoryKind,
    id: &str,
) -> Result<StoryEdition> {
    let path = edition_path(state, scope, kind, id)?;
    let item = match load(state, &path, kind, id, false) {
        Err(e) if e.0 == StatusCode::NOT_FOUND => {
            load(state, &path.with_extension("draft.json"), kind, id, true)?
        }
        result => result?,
    };
    if !visible(scope, &item) {
        return Err(denied());
    }
    Ok(item)
}

fn visit(
    state: &AppState,
    scope: &Scope,
    kind: StoryKind,
    mut f: impl FnMut(StoryEdition) -> Result<()>,
) -> Result<()> {
    let dir = kind_dir(state, scope, kind, false)?;
    let entries = match fs::read_dir(dir) {
        Ok(v) => v,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(io_error(e)),
    };
    for entry in entries {
        let entry = entry.map_err(io_error)?;
        let name = entry.file_name();
        let Some((id, draft)) = name.to_str().and_then(parse_file_name) else {
            continue;
        };
        let item = load(state, &entry.path(), kind, id, draft)?;
        f(item)?;
    }
    Ok(())
}

pub(super) fn list_editions(state: &AppState, scope: &Scope) -> Result<Vec<Value>> {
    let mut output = Vec::new();
    for kind in StoryKind::all() {
        visit(state, scope, kind, |item| {
            if visible(scope, &item) {
                output.push(json!({
                    "id":item.id,"kind":item.kind,"title":item.title,
                    "generation":item.generation,"expected_revision":item.expected_revision,
                    "snapshot_version":item.snapshot_version,"manual":item.manual,
                    "draft":item.draft,"parent_id":item.parent_id,"partial":item.partial,
                    "creative":item.creative,"stale":item.expected_revision!=scope.version,
                    "warning":item.warning,"updated_at":item.updated_at,
                }));
            }
            Ok(())
        })?;
    }
    output.sort_by(|a, b| {
        b["updated_at"]
            .as_u64()
            .cmp(&a["updated_at"].as_u64())
            .then_with(|| b["generation"].as_u64().cmp(&a["generation"].as_u64()))
    });
    Ok(output)
}

pub(super) fn ensure_latest(state: &AppState, scope: &Scope, edition: &StoryEdition) -> Result<()> {
    visit(state, scope, edition.kind, |other| {
        if !other.draft && other.parent_id.as_deref() == Some(&edition.id) {
            return Err(conflict());
        }
        Ok(())
    })
}

pub(super) fn save_edition(state: &AppState, edition: &StoryEdition, scope: &Scope) -> Result<()> {
    if !valid_id(&edition.id) || !visible(scope, edition) {
        return Err(denied());
    }
    let dir = kind_dir(state, scope, edition.kind, true)?;
    let file = if edition.draft {
        format!("{}.draft.json", edition.id)
    } else {
        format!("{}.json", edition.id)
    };
    let path = dir.join(file);
    if path.try_exists().map_err(io_error)? || fs::symlink_metadata(&path).is_ok() {
        return Err(conflict());
    }
    let bytes = serde_json::to_vec_pretty(edition).map_err(|_| conflict())?;
    if bytes.len() > MAX_EDITION_BYTES {
        return Err(StoryError::status(StatusCode::PAYLOAD_TOO_LARGE));
    }
    atomic_write(&path, &bytes).map_err(io_error)
}

pub(super) fn edit_edition(
    state: &AppState,
    scope: &Scope,
    data: &Edit,
    live: Result<()>,
) -> Result<Value> {
    let mut next = read_edition(state, scope, data.kind, &data.id)?;
    let mut stale = match live {
        Ok(()) => false,
        Err(err) if err.0 == StatusCode::CONFLICT => true,
        Err(err) => return Err(err),
    };
    if let Err(err) = ensure_latest(state, scope, &next) {
        if err.0 != StatusCode::CONFLICT {
            return Err(err);
        }
        stale = true;
    }
    stale |= next.generation != data.expected_generation
        || data.expected_revision != scope.version
        || (!next.draft && next.expected_revision != scope.version);
    next.parent_id = Some(next.id);
    next.id = super::super::chat::id().map_err(StoryError::status)?;
    next.text.clone_from(&data.text);
    next.manual = true;
    next.draft = stale;
    next.auto_key = None;
    next.scope_id.clone_from(&scope.id);
    next.coverage.clone_from(&scope.coverage);
    next.updated_at = now();
    next.created_at = next.updated_at;
    if stale {
        save_edition(state, &next, scope)?;
        return Err(StoryError::data(
            StatusCode::CONFLICT,
            "Глава или версия изменилась, черновик сохранён",
            json!({"draft_id":next.id,"expected_revision":scope.version}),
        ));
    }
    next.generation = next.generation.checked_add(1).ok_or_else(conflict)?;
    if next.snapshot_version != scope.version {
        // Explicitly recovered text cannot inherit evidence from another revision.
        next.links.clear();
        next.processed_lines = 0;
        next.processed_pages = 0;
        next.partial = true;
        next.total_lines = scope.line_count();
        next.total_pages = scope.pages.len();
    }
    next.expected_revision.clone_from(&scope.version);
    next.snapshot_version.clone_from(&scope.version);
    save_edition(state, &next, scope)?;
    Ok(json!({"edition":next,"draft":false}))
}
