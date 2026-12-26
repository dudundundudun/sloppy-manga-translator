//! Isolated chapter Story operations and durable revisions.
//!
//! Story requests receive a bounded, read-only projection of the saved chapter.
//! Each generation has its own request and has no access to chat or reading
//! history. Files are staged atomically below the chapter's `.miko/story` tree.

mod auto;
mod editions;
mod export;
mod generation;
pub(crate) use auto::{after_translation, generate_story_for_workflow};
use editions::*;
use export::PendingExport;
pub(crate) use export::{export, export_prepare};

use super::{one, selection, valid, Profile, Session, TTL};
use crate::{
    chapter_book::snapshot::{self, Line, SourcePage},
    AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    Json,
};
use futures_util::stream;
use miko_core::atomic::atomic_write;
use miko_translator::{client::chat, STORY_PROMPT_VERSION};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    convert::Infallible,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::watch;

const MAX_SCOPE_BYTES: usize = 2 * 1024 * 1024;
const MAX_STORY_BYTES: usize = 2 * 1024 * 1024;
const MAX_GENERATIONS: usize = 512;
const MAX_EDITION_BYTES: usize = 16 * 1024 * 1024;
static PUBLICATION: Mutex<()> = Mutex::new(());
fn publication_lock() -> &'static Mutex<()> {
    &PUBLICATION
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum StoryKind {
    Annotation,
    Synopsis,
    Retelling,
    Novelization,
    Characters,
    Timeline,
    Tags,
    Motives,
    Script,
}
impl StoryKind {
    fn all() -> [Self; 9] {
        [
            Self::Annotation,
            Self::Synopsis,
            Self::Retelling,
            Self::Novelization,
            Self::Characters,
            Self::Timeline,
            Self::Tags,
            Self::Motives,
            Self::Script,
        ]
    }
    fn code(self) -> &'static str {
        match self {
            Self::Annotation => "annotation",
            Self::Synopsis => "synopsis",
            Self::Retelling => "retelling",
            Self::Novelization => "novelization",
            Self::Characters => "characters",
            Self::Timeline => "timeline",
            Self::Tags => "tags",
            Self::Motives => "motives",
            Self::Script => "script",
        }
    }
    fn title(self) -> &'static str {
        match self {
            Self::Annotation => "Аннотация",
            Self::Synopsis => "Синопсис",
            Self::Retelling => "Пересказ",
            Self::Novelization => "Новеллизация",
            Self::Characters => "Персонажи и связи",
            Self::Timeline => "Хронология",
            Self::Tags => "Теги",
            Self::Motives => "Мотивы и конфликт",
            Self::Script => "Сценарий по страницам",
        }
    }
    fn creative(self) -> bool {
        matches!(self, Self::Novelization | Self::Motives | Self::Tags)
    }
    fn requires_boundary(self) -> bool {
        self == Self::Annotation
    }
}

#[derive(Clone)]
struct ScopeLine {
    id: i64,
    original: String,
    translation: String,
    confidence: f32,
}
#[derive(Clone)]
struct ScopePage {
    page: usize,
    name: String,
    revision: u64,
    fingerprint: String,
    state: &'static str,
    lines: Vec<ScopeLine>,
}
#[derive(Clone)]
struct Scope {
    id: String,
    folder: String,
    lang: String,
    version: String,
    chapter: String,
    pages: Vec<ScopePage>,
    coverage: Vec<String>,
    unrestricted: bool,
    missing: usize,
    boundary: Option<String>,
    partial: bool,
}
impl Scope {
    fn line_count(&self) -> usize {
        self.pages.iter().map(|p| p.lines.len()).sum()
    }
    fn view(&self, conversation: &str) -> Value {
        json!({
            "conversation_id": conversation,
            "scope_id": self.id,
            "folder_path": self.folder,
            "target_lang": self.lang,
            "snapshot_version": self.version,
            "chapter": self.chapter,
            "pages": self.pages.len(),
            "lines": self.line_count(),
            "missing": self.missing,
            "empty_pages": self.pages.iter().filter(|p| p.state == "empty").count(),
            "partial": self.partial,
            "boundary_known": self.boundary.is_some(),
            "boundary_page": self.boundary,
        })
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct StoryCitation {
    pub page: usize,
    pub name: String,
    pub revision: u64,
    pub block: i64,
    pub quote: String,
    pub translation: String,
    pub fingerprint: String,
    pub confidence: f32,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct StoryEdition {
    pub id: String,
    pub kind: StoryKind,
    pub title: String,
    pub generation: u32,
    pub expected_revision: String,
    pub target_lang: String,
    pub text: String,
    pub links: Vec<StoryCitation>,
    pub snapshot_version: String,
    pub model: String,
    pub prompt_version: String,
    pub creative: bool,
    pub manual: bool,
    pub parent_id: Option<String>,
    pub scope_id: String,
    pub folder_path: String,
    pub chapter: String,
    pub warning: Option<String>,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub draft: bool,
    #[serde(default)]
    pub coverage: Vec<String>,
    #[serde(default)]
    pub auto_key: Option<String>,
    #[serde(default)]
    pub processed_lines: usize,
    #[serde(default)]
    pub processed_pages: usize,
    #[serde(default)]
    pub total_lines: usize,
    #[serde(default)]
    pub total_pages: usize,
    #[serde(default)]
    pub partial: bool,
}

#[derive(Default)]
pub(super) struct StorySession {
    scope: Option<Arc<Scope>>,
    opening: Option<String>,
    active: Option<Arc<Job>>,
    used: HashSet<String>,
    exports: HashMap<String, PendingExport>,
}

impl StorySession {
    pub(super) fn revoke(&mut self) {
        if let Some(job) = self.active.take() {
            job.cancel();
        }
        self.scope = None;
        self.opening = None;
        self.exports.clear();
        self.used.clear();
    }

    pub(super) fn current_chapter(&self) -> Option<(String, String, String, String, Vec<String>)> {
        let sc = self.scope.as_ref()?;
        Some((
            sc.folder.clone(),
            sc.lang.clone(),
            sc.version.clone(),
            sc.chapter.clone(),
            sc.coverage.clone(),
        ))
    }
}
impl Drop for StorySession {
    fn drop(&mut self) {
        self.revoke();
    }
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Queued,
    Loading,
    Running,
    Publishing,
    Cancelling,
    Cancelled,
    Done,
    Failed,
}
impl Phase {
    fn terminal(self) -> bool {
        matches!(self, Self::Cancelled | Self::Done | Self::Failed)
    }
}
struct Progress {
    phase: Phase,
    seq: u64,
    text: String,
    offset: usize,
    budget: Option<chat::Budget>,
    edition_id: Option<String>,
    error: Option<String>,
    stage_note: Option<String>,
}
struct Job {
    id: String,
    request: String,
    conversation: String,
    scope: Arc<Scope>,
    kind: StoryKind,
    output_lang: String,
    profile: Profile,
    changes: watch::Sender<Progress>,
    stop: watch::Sender<bool>,
}
impl Job {
    fn new(
        conversation: String,
        request: String,
        scope: Arc<Scope>,
        kind: StoryKind,
        output_lang: String,
        profile: Profile,
    ) -> Result<Self> {
        Ok(Self {
            id: super::chat::id().map_err(StoryError::status)?,
            request,
            conversation,
            scope,
            kind,
            output_lang,
            profile,
            changes: watch::channel(Progress {
                phase: Phase::Queued,
                seq: 1,
                text: String::new(),
                offset: 0,
                budget: None,
                edition_id: None,
                error: None,
                stage_note: None,
            })
            .0,
            stop: watch::channel(false).0,
        })
    }
    fn set_stage(&self, note: &str) {
        self.changes.send_if_modified(|p| {
            if p.phase.terminal() || p.phase == Phase::Cancelling {
                return false;
            }
            if p.stage_note.as_deref() == Some(note) {
                return false;
            }
            p.offset = p.text.len();
            p.stage_note = Some(note.to_owned());
            if p.phase == Phase::Queued {
                p.phase = Phase::Running;
            }
            p.seq += 1;
            true
        });
    }
    fn update(&self, update: chat::Update<'_>) {
        self.changes.send_if_modified(|p| {
            if p.phase.terminal() || p.phase == Phase::Cancelling {
                return false;
            }
            p.offset = p.text.len();
            match update {
                chat::Update::Loading => p.phase = Phase::Loading,
                chat::Update::Budget(b) => {
                    p.phase = Phase::Running;
                    p.budget = Some(b);
                }
                chat::Update::Text(s) => p.text.push_str(s),
            }
            p.seq += 1;
            true
        });
    }
    // This transition and cancel share the watch writer lock. Once publication wins,
    // an arriving cancellation must report the real outcome, never a false rollback.
    fn begin_publication(&self) -> bool {
        self.changes.send_if_modified(|p| {
            if !matches!(p.phase, Phase::Running | Phase::Loading | Phase::Queued) {
                return false;
            }
            p.phase = Phase::Publishing;
            p.offset = p.text.len();
            p.seq += 1;
            true
        })
    }
    fn cancel(&self) {
        self.changes.send_if_modified(|p| {
            if p.phase.terminal() || matches!(p.phase, Phase::Cancelling | Phase::Publishing) {
                return false;
            }
            self.stop.send_replace(true);
            p.phase = Phase::Cancelling;
            p.offset = p.text.len();
            p.seq += 1;
            true
        });
    }
    fn view(&self, p: &Progress, full: bool) -> Value {
        let mut value = json!({
            "conversation_id": self.conversation,
            "request_id": self.request,
            "job_id": self.id,
            "scope_id": self.scope.id,
            "kind": self.kind,
            "seq": p.seq,
            "phase": p.phase,
            "terminal": p.phase.terminal(),
            "budget": p.budget,
            "edition_id": p.edition_id,
            "error": p.error,
        });
        if full {
            value["text"] = json!(p.text);
        } else {
            value["delta"] = json!(&p.text[p.offset..]);
        }
        if let Some(note) = &p.stage_note {
            value["stage_note"] = json!(note);
        }
        value
    }
    fn current(&self, state: &AppState, tab: &str) -> bool {
        state.reading_enabled()
            && selection(state).as_ref() == Ok(&self.profile)
            && state.ai_sessions.tabs.lock().is_ok_and(|sessions| {
                sessions.get(tab).is_some_and(|s| {
                    s.expires > std::time::Instant::now()
                        && s.conversation.id == self.conversation
                        && s.story
                            .active
                            .as_ref()
                            .is_some_and(|j| std::ptr::eq(self, j.as_ref()))
                        && s.story
                            .scope
                            .as_ref()
                            .is_some_and(|scope| Arc::ptr_eq(scope, &self.scope))
                })
            })
    }
    fn finish(&self, result: std::result::Result<StoryEdition, chat::Failure>) {
        self.changes.send_modify(|p| {
            if p.phase.terminal() {
                return;
            }
            p.offset = p.text.len();
            p.seq += 1;
            if p.phase == Phase::Cancelling && !matches!(result, Err(chat::Failure::Unknown)) {
                p.phase = Phase::Cancelled;
                return;
            }
            match result {
                Ok(edition) if !edition.text.trim().is_empty() => {
                    // The preview already contains the streamed prefix. Only the appended
                    // script or other remaining suffix belongs in the terminal delta.
                    if !edition.text.starts_with(&p.text) {
                        p.offset = 0;
                    }
                    p.text = edition.text.clone();
                    p.edition_id = Some(edition.id.clone());
                    p.phase = Phase::Done;
                }
                Err(chat::Failure::Cancelled) => p.phase = Phase::Cancelled,
                Err(error) => {
                    p.phase = Phase::Failed;
                    p.error = Some(format!("{error:?}"));
                }
                Ok(_) => {
                    p.phase = Phase::Failed;
                    p.error = Some("empty".into());
                }
            }
        });
    }
}

#[derive(Debug)]
pub(crate) struct StoryError(
    pub(super) StatusCode,
    pub(super) &'static str,
    Option<Value>,
);
impl StoryError {
    fn status(code: StatusCode) -> Self {
        Self(code, "Ошибка операции истории", None)
    }
    fn with(code: StatusCode, detail: &'static str) -> Self {
        Self(code, detail, None)
    }
    fn data(code: StatusCode, detail: &'static str, data: Value) -> Self {
        Self(code, detail, Some(data))
    }
}
impl IntoResponse for StoryError {
    fn into_response(self) -> Response {
        let mut body = json!({"detail": self.1});
        if let Some(data) = self.2 {
            body["data"] = data;
        }
        (self.0, Json(body)).into_response()
    }
}
type Result<T> = std::result::Result<T, StoryError>;

fn own<T>(
    state: &AppState,
    headers: &HeaderMap,
    conversation: &str,
    check_profile: bool,
    action: impl FnOnce(&mut Session) -> Result<T>,
) -> Result<T> {
    let pinned = super::authorize(state, headers).map_err(StoryError::status)?;
    if check_profile && pinned != selection(state) {
        return Err(StoryError::with(StatusCode::CONFLICT, "Профиль изменился"));
    }
    let tab =
        one(headers, super::TAB).ok_or_else(|| StoryError::status(StatusCode::UNAUTHORIZED))?;
    let mut sessions = state
        .ai_sessions
        .tabs
        .lock()
        .map_err(|_| StoryError::status(StatusCode::SERVICE_UNAVAILABLE))?;
    let session = sessions
        .get_mut(tab)
        .filter(|s| valid(s, headers))
        .ok_or_else(|| StoryError::status(StatusCode::UNAUTHORIZED))?;
    if session.conversation.id != conversation {
        return Err(StoryError::with(
            StatusCode::CONFLICT,
            "Диалог принадлежит другой вкладке",
        ));
    }
    session.expires = std::time::Instant::now() + TTL;
    action(session)
}

fn parse<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T> {
    super::chat::parse(body).map_err(StoryError::status)
}

fn safe_language(value: &str) -> Option<String> {
    let lang = value.trim().to_ascii_lowercase();
    matches!(lang.as_str(), "en" | "ru" | "romaji").then_some(lang)
}

fn clone_page(page: &SourcePage) -> ScopePage {
    ScopePage {
        page: page.page,
        name: page.name.clone(),
        revision: page.revision,
        fingerprint: page.fingerprint.clone(),
        state: page.state,
        lines: page
            .lines
            .iter()
            .map(|line: &Line| ScopeLine {
                id: line.id,
                original: line.original.clone(),
                translation: line.translation.clone(),
                confidence: line.confidence,
            })
            .collect(),
    }
}

fn build_scope(
    state: &AppState,
    folder: &str,
    lang: &str,
    through: Option<String>,
    boundary: Option<String>,
    exclude: &[String],
) -> Result<Scope> {
    let lang = safe_language(lang)
        .ok_or_else(|| StoryError::with(StatusCode::BAD_REQUEST, "Недопустимый язык"))?;
    if exclude.len() > 128 {
        return Err(StoryError::with(
            StatusCode::BAD_REQUEST,
            "Слишком много исключений",
        ));
    }
    if matches!((&boundary, &through), (Some(a), Some(b)) if a != b) {
        return Err(StoryError::with(
            StatusCode::BAD_REQUEST,
            "Границы истории не совпадают",
        ));
    }
    let unrestricted = boundary.is_none() && through.is_none() && exclude.is_empty();
    let all = snapshot::read(state, folder, &lang).map_err(StoryError::status)?;
    let mut pages = all.pages;
    let boundary = boundary.or(through);
    if let Some(end) = boundary.as_deref() {
        let pos = pages
            .iter()
            .position(|p| p.name == end)
            .ok_or_else(|| StoryError::with(StatusCode::CONFLICT, "Граница страницы устарела"))?;
        pages.truncate(pos + 1);
    }
    let before = pages.len();
    pages.retain(|p| !exclude.iter().any(|name| name == &p.name));
    if before - pages.len() != exclude.len() {
        return Err(StoryError::with(
            StatusCode::BAD_REQUEST,
            "Исключённая страница отсутствует",
        ));
    }
    if let Some(page) = boundary.as_deref() {
        if !pages.iter().any(|p| p.name == page) {
            return Err(StoryError::with(
                StatusCode::BAD_REQUEST,
                "Граница не входит в область",
            ));
        }
    }
    let bytes = pages
        .iter()
        .flat_map(|p| &p.lines)
        .map(|line| line.original.len() + line.translation.len())
        .sum::<usize>();
    if bytes > MAX_SCOPE_BYTES {
        return Err(StoryError::with(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Область главы слишком велика",
        ));
    }
    if pages.iter().all(|p| p.lines.is_empty()) {
        return Err(StoryError::with(
            StatusCode::UNPROCESSABLE_ENTITY,
            "В области нет сохранённых реплик",
        ));
    }
    let partial = all.missing > 0
        || pages
            .iter()
            .any(|p| p.state != "ready" || p.skipped > 0 || p.untranslated > 0);
    Ok(Scope {
        id: super::chat::id().map_err(StoryError::status)?,
        folder: folder.trim().to_owned(),
        lang,
        version: all.version,
        chapter: all.chapter,
        coverage: pages.iter().map(|p| p.name.clone()).collect(),
        unrestricted,
        pages: pages.iter().map(clone_page).collect(),
        missing: all.missing,
        boundary,
        partial,
    })
}

fn story_root(state: &AppState, scope: &Scope, create: bool) -> Result<PathBuf> {
    let (_, out) = crate::chapter_book::paths(state, &scope.folder, &scope.lang)
        .map_err(|(_, _)| StoryError::with(StatusCode::BAD_REQUEST, "Папка главы недоступна"))?;
    if out.exists() && is_reparse(&out) {
        return Err(StoryError::with(
            StatusCode::FORBIDDEN,
            "Каталог истории не разрешён",
        ));
    }
    let root = out.join(".miko").join("story");
    let mut current = out;
    for component in [".miko", "story"] {
        current.push(component);
        if current.exists() {
            if is_reparse(&current) || !current.is_dir() {
                return Err(StoryError::with(
                    StatusCode::FORBIDDEN,
                    "Каталог истории не разрешён",
                ));
            }
        } else if create {
            fs::create_dir(&current)
                .map_err(|_| StoryError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
        } else {
            return Ok(root);
        }
    }
    if root.exists()
        && (!state.allowed_roots.is_within_allowed_roots(&root) || root.canonicalize().is_err())
    {
        return Err(StoryError::with(
            StatusCode::FORBIDDEN,
            "Каталог истории не разрешён",
        ));
    }
    Ok(root)
}

fn is_reparse(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return true;
    };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    meta.file_type().is_symlink()
}

fn child_dir(state: &AppState, parent: &Path, name: &str, create: bool) -> Result<PathBuf> {
    let path = parent.join(name);
    if path.exists() {
        if is_reparse(&path)
            || !path.is_dir()
            || !state.allowed_roots.is_within_allowed_roots(&path)
        {
            return Err(StoryError::with(
                StatusCode::FORBIDDEN,
                "Каталог истории не разрешён",
            ));
        }
    } else if create {
        fs::create_dir(&path).map_err(|_| StoryError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
    }
    Ok(path)
}

fn kind_dir(state: &AppState, scope: &Scope, kind: StoryKind, create: bool) -> Result<PathBuf> {
    let dir = story_root(state, scope, create)?.join(kind.code());
    if create {
        fs::create_dir_all(&dir)
            .map_err(|_| StoryError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
    }
    if dir.exists() && (is_reparse(&dir) || !state.allowed_roots.is_within_allowed_roots(&dir)) {
        return Err(StoryError::with(
            StatusCode::FORBIDDEN,
            "Каталог истории не разрешён",
        ));
    }
    Ok(dir)
}

fn valid_id(id: &str) -> bool {
    id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit())
}

fn edition_path(state: &AppState, scope: &Scope, kind: StoryKind, id: &str) -> Result<PathBuf> {
    if !valid_id(id) {
        return Err(StoryError::with(
            StatusCode::BAD_REQUEST,
            "Недопустимый ID версии",
        ));
    }
    Ok(kind_dir(state, scope, kind, false)?.join(format!("{id}.json")))
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

async fn scope_live(state: &Arc<AppState>, scope: &Scope) -> bool {
    let state = state.clone();
    let folder = scope.folder.clone();
    let lang = scope.lang.clone();
    let version = scope.version.clone();
    let chapter = scope.chapter.clone();
    tokio::task::spawn_blocking(move || {
        snapshot::read(&state, &folder, &lang)
            .is_ok_and(|s| s.version == version && s.chapter == chapter)
    })
    .await
    .unwrap_or(false)
}

fn generate_view(job: &Arc<Job>) -> Json<Value> {
    Json(job.view(&job.changes.borrow(), true))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Open {
    conversation_id: String,
    folder_path: String,
    target_lang: String,
    through: Option<String>,
    boundary_page: Option<String>,
    expected_end: Option<usize>,
    #[serde(default)]
    exclude: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct List {
    conversation_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Item {
    conversation_id: String,
    kind: StoryKind,
    id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Generate {
    #[serde(default)]
    allow_partial: bool,
    #[serde(default)]
    output_lang: Option<String>,
    conversation_id: String,
    request_id: String,
    scope_id: String,
    kind: StoryKind,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Address {
    conversation_id: String,
    request_id: String,
    job_id: Option<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Resume {
    conversation_id: String,
    request_id: String,
    job_id: String,
    seq: u64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cancel {
    conversation_id: String,
    request_id: String,
    job_id: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Edit {
    conversation_id: String,
    kind: StoryKind,
    id: String,
    expected_revision: String,
    expected_generation: u32,
    text: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Close {
    conversation_id: String,
    scope_id: String,
}

fn normalized_source_key(folder: &str) -> String {
    let src = crate::folder_index::unwrap_source_folder(Path::new(folder.trim()));
    let resolved = src.canonicalize().unwrap_or(src);
    snapshot::path_key(&resolved.to_string_lossy())
}

// An interrupted run may leave a complete manifest from a previous run.
fn unfinished_translation(state: &AppState, scope: &Scope) -> Result<bool> {
    let job = state
        .folder_job
        .read()
        .map_err(|_| StoryError::status(StatusCode::SERVICE_UNAVAILABLE))?;
    Ok(
        matches!(job.status.as_str(), "partial" | "error" | "stopped")
            && !job.source_dir.trim().is_empty()
            && normalized_source_key(&job.source_dir) == normalized_source_key(&scope.folder)
            && job.target_lang.eq_ignore_ascii_case(&scope.lang),
    )
}

pub(crate) async fn open(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Open = parse(&body)?;
    let conversation = data.conversation_id.clone();
    let ticket = own(&state, &headers, &conversation, false, |session| {
        if !state.reading_enabled() {
            return Err(StoryError::status(StatusCode::SERVICE_UNAVAILABLE));
        }
        session.story.revoke();
        session.vision.clear();
        session.qa.clear();
        session.redraw.clear();
        session.smart.clear();
        let ticket = super::chat::id().map_err(StoryError::status)?;
        session.story.opening = Some(ticket.clone());
        Ok(ticket)
    })?;
    let st = state.clone();
    let scope = tokio::task::spawn_blocking(move || {
        let mut scope = build_scope(
            &st,
            &data.folder_path,
            &data.target_lang,
            data.through,
            data.boundary_page,
            &data.exclude,
        )?;
        // Compare the position shown in the picker, before exclusions. Inserting
        // an earlier page can move the named boundary without changing its name.
        let end = scope.pages.len() + data.exclude.len();
        if data.expected_end.is_some_and(|n| n != end) {
            return Err(StoryError::with(
                StatusCode::CONFLICT,
                "Порядок страниц изменился. Обновите список и выберите границу заново",
            ));
        }
        scope.partial |= unfinished_translation(&st, &scope)?;
        Ok(scope)
    })
    .await
    .map_err(|_| StoryError::status(StatusCode::SERVICE_UNAVAILABLE))??;
    let view = own(&state, &headers, &conversation, false, |session| {
        if session.story.opening.as_ref() != Some(&ticket) || !state.reading_enabled() {
            return Err(StoryError::status(StatusCode::CONFLICT));
        }
        session.story.opening = None;
        let view = scope.view(&conversation);
        session.story.scope = Some(Arc::new(scope));
        Ok(view)
    })?;
    Ok(Json(view))
}

pub(crate) async fn close(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Close = parse(&body)?;
    own(&state, &headers, &data.conversation_id, false, |session| {
        if session
            .story
            .scope
            .as_ref()
            .is_none_or(|s| s.id != data.scope_id)
        {
            return Err(StoryError::status(StatusCode::CONFLICT));
        }
        session.story.revoke();
        session.vision.clear();
        session.qa.clear();
        session.redraw.clear();
        session.smart.clear();
        Ok(Json(json!({"closed":true})))
    })
}

fn selected(session: &Session) -> Result<Arc<Scope>> {
    session.story.scope.clone().ok_or_else(|| {
        StoryError::with(
            StatusCode::PRECONDITION_FAILED,
            "Сначала откройте область истории",
        )
    })
}

pub(crate) async fn list(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: List = parse(&body)?;
    let scope = own(&state, &headers, &data.conversation_id, false, |s| {
        selected(s)
    })?;
    let st = state.clone();
    let current = scope.clone();
    let items = tokio::task::spawn_blocking(move || list_editions(&st, &current))
        .await
        .map_err(|_| StoryError::status(StatusCode::SERVICE_UNAVAILABLE))??;
    own(&state, &headers, &data.conversation_id, false, |s| {
        if !Arc::ptr_eq(&scope, &selected(s)?) {
            return Err(StoryError::status(StatusCode::CONFLICT));
        }
        Ok(Json(
            json!({"conversation_id":data.conversation_id,"scope_id":scope.id,"items":items}),
        ))
    })
}

pub(crate) async fn get(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<StoryEdition>> {
    let data: Item = parse(&body)?;
    own(&state, &headers, &data.conversation_id, false, |session| {
        let scope = selected(session)?;
        read_edition(&state, &scope, data.kind, &data.id).map(Json)
    })
}

pub(crate) async fn generate(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    let data: Generate = parse(&body)?;
    if !valid_id(&data.request_id) || data.request_id == data.scope_id {
        return Err(StoryError::with(
            StatusCode::BAD_REQUEST,
            "Недопустимый ID запроса",
        ));
    }
    let tab = one(&headers, super::TAB)
        .ok_or_else(|| StoryError::status(StatusCode::UNAUTHORIZED))?
        .to_owned();
    let (job, existing) = own(&state, &headers, &data.conversation_id, true, |session| {
        let scope = session.story.scope.clone().ok_or_else(|| {
            StoryError::with(
                StatusCode::PRECONDITION_FAILED,
                "Сначала откройте область истории",
            )
        })?;
        if scope.id != data.scope_id {
            return Err(StoryError::with(StatusCode::CONFLICT, "Область устарела"));
        }
        if data.kind.requires_boundary() && scope.boundary.is_none() {
            return Err(StoryError::with(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Для аннотации укажите последнюю страницу без развязки",
            ));
        }
        if !scope.partial && unfinished_translation(&state, &scope)? {
            return Err(StoryError::with(
                StatusCode::CONFLICT,
                "Перевод не завершён. Перечитайте главу для анализа доступных реплик",
            ));
        }
        if scope.partial && !data.allow_partial {
            return Err(StoryError::with(
                StatusCode::UNPROCESSABLE_ENTITY,
                "Подтвердите анализ неполной главы",
            ));
        }
        if !state.reading_enabled() {
            return Err(StoryError::status(StatusCode::SERVICE_UNAVAILABLE));
        }
        let profile = session
            .selection
            .as_ref()
            .map_err(|_| StoryError::with(StatusCode::CONFLICT, "Не выбран локальный GGUF"))?
            .clone();
        if let Some(active) = &session.story.active {
            if active.request == data.request_id {
                if active.kind != data.kind {
                    return Err(StoryError::status(StatusCode::CONFLICT));
                }
                return Ok((active.clone(), true));
            }
            if !active.changes.borrow().phase.terminal() {
                return Err(StoryError::with(
                    StatusCode::CONFLICT,
                    "Другая история уже генерируется",
                ));
            }
        }
        if session.story.used.contains(&data.request_id)
            || session.story.used.len() >= MAX_GENERATIONS
        {
            return Err(StoryError::with(
                StatusCode::CONFLICT,
                "Запрос уже использован",
            ));
        }
        let output_lang = match data.output_lang.as_deref() {
            Some(raw) if !raw.trim().is_empty() => safe_language(raw).ok_or_else(|| {
                StoryError::with(StatusCode::BAD_REQUEST, "Недопустимый язык ответа")
            })?,
            _ => scope.lang.clone(),
        };
        let job = Arc::new(Job::new(
            data.conversation_id.clone(),
            data.request_id.clone(),
            scope,
            data.kind,
            output_lang,
            profile,
        )?);
        session.story.used.insert(data.request_id.clone());
        session.story.active = Some(job.clone());
        Ok((job, false))
    })?;
    if !existing {
        tokio::spawn(run(state, tab, job.clone()));
    }
    Ok((StatusCode::ACCEPTED, generate_view(&job)).into_response())
}

async fn run(state: Arc<AppState>, tab: String, job: Arc<Job>) {
    let current = || async { job.current(&state, &tab) && scope_live(&state, &job.scope).await };
    let result = generation::generate(
        &state,
        &job.scope,
        job.kind,
        &job.output_lang,
        &job.profile,
        job.stop.subscribe(),
        current,
        |update| job.update(update),
        |stage| job.set_stage(stage),
    )
    .await;
    let finished = match result {
        Ok((text, links)) => {
            let publish = job.clone();
            tokio::task::spawn_blocking(move || {
                let _guard = publication_lock()
                    .lock()
                    .map_err(|_| chat::Failure::Unknown)?;
                let _chapter =
                    lock_chapter(&state, &publish.scope).map_err(|_| chat::Failure::Stale)?;
                verify_live(&state, &publish.scope).map_err(|_| chat::Failure::Stale)?;
                let edition =
                    new_edition(&publish.scope, publish.kind, &publish.profile, text, links)
                        .map_err(|_| chat::Failure::Unknown)?;
                if !publish.current(&state, &tab) {
                    return Err(chat::Failure::Stale);
                }
                if !publish.begin_publication() {
                    return Err(chat::Failure::Cancelled);
                }
                save_edition(&state, &edition, &publish.scope)
                    .map_err(|_| chat::Failure::Unknown)?;
                Ok(edition)
            })
            .await
            .unwrap_or(Err(chat::Failure::Unknown))
        }
        Err(err) => Err(err),
    };
    job.finish(finished);
}

fn find_job(
    state: &AppState,
    headers: &HeaderMap,
    data: &Address,
    cancel: bool,
) -> Result<Arc<Job>> {
    own(state, headers, &data.conversation_id, !cancel, |session| {
        let job = session
            .story
            .active
            .clone()
            .ok_or_else(|| StoryError::with(StatusCode::NOT_FOUND, "История не найдена"))?;
        if job.request != data.request_id || data.job_id.as_ref().is_some_and(|id| id != &job.id) {
            return Err(StoryError::with(
                StatusCode::NOT_FOUND,
                "История не найдена",
            ));
        }
        if cancel {
            job.cancel();
        }
        Ok(job)
    })
}

pub(crate) async fn status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Address = parse(&body)?;
    let job = find_job(&state, &headers, &data, false)?;
    let view = job.view(&job.changes.borrow(), true);
    Ok(Json(view))
}
pub(crate) async fn cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Cancel = parse(&body)?;
    let job = find_job(
        &state,
        &headers,
        &Address {
            conversation_id: data.conversation_id,
            request_id: data.request_id,
            job_id: Some(data.job_id),
        },
        true,
    )?;
    let view = job.view(&job.changes.borrow(), true);
    Ok(Json(view))
}
pub(crate) async fn stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    let data: Resume = parse(&body)?;
    let job = find_job(
        &state,
        &headers,
        &Address {
            conversation_id: data.conversation_id,
            request_id: data.request_id,
            job_id: Some(data.job_id),
        },
        false,
    )?;
    if data.seq > job.changes.borrow().seq {
        return Err(StoryError::with(
            StatusCode::CONFLICT,
            "Последовательность устарела",
        ));
    }
    let tab = one(&headers, super::TAB)
        .ok_or_else(|| StoryError::status(StatusCode::UNAUTHORIZED))?
        .to_owned();
    let rx = job.changes.subscribe();
    let stream = stream::unfold(
        (rx, data.seq, job, state, tab),
        |(mut rx, last, job, state, tab)| async move {
            loop {
                if !job.current(&state, &tab) {
                    return None;
                }
                let (seq, event, done) = {
                    let p = rx.borrow_and_update();
                    let event = (p.seq > last)
                        .then(|| Event::default().json_data(job.view(&p, false)).ok())
                        .flatten();
                    (p.seq, event, p.phase.terminal())
                };
                if let Some(event) = event {
                    return Some((Ok::<_, Infallible>(event), (rx, seq, job, state, tab)));
                }
                if done {
                    return None;
                }
                if tokio::time::timeout(Duration::from_secs(10), rx.changed())
                    .await
                    .is_err()
                {
                    return None;
                }
            }
        },
    );
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(8)))
        .into_response())
}

pub(crate) async fn edit(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Edit = parse(&body)?;
    if data.text.trim().is_empty() || data.text.len() > MAX_STORY_BYTES {
        return Err(StoryError::with(
            StatusCode::BAD_REQUEST,
            "Пустой или слишком большой текст",
        ));
    }
    let scope = own(&state, &headers, &data.conversation_id, false, |s| {
        selected(s)
    })?;
    tokio::task::spawn_blocking(move || {
        let _guard = publication_lock()
            .lock()
            .map_err(|_| StoryError::status(StatusCode::SERVICE_UNAVAILABLE))?;
        let _chapter = lock_chapter(&state, &scope)?;
        let live = verify_live(&state, &scope);
        own(&state, &headers, &data.conversation_id, false, |s| {
            if !Arc::ptr_eq(&scope, &selected(s)?) {
                return Err(StoryError::status(StatusCode::CONFLICT));
            }
            edit_edition(&state, &scope, &data, live).map(Json)
        })
    })
    .await
    .map_err(|_| StoryError::status(StatusCode::SERVICE_UNAVAILABLE))?
}

pub(crate) async fn copy(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Item = parse(&body)?;
    let edition = own(&state, &headers, &data.conversation_id, false, |session| {
        let scope = session.story.scope.clone().ok_or_else(|| {
            StoryError::with(
                StatusCode::PRECONDITION_FAILED,
                "Сначала откройте область истории",
            )
        })?;
        read_edition(&state, &scope, data.kind, &data.id)
    })?;
    Ok(Json(
        json!({"id":edition.id,"kind":edition.kind,"text":edition.text}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn publication() -> Job {
        let scope = Arc::new(Scope {
            id: "test".into(),
            folder: String::new(),
            lang: "ru".into(),
            version: "1".into(),
            chapter: "fixture".into(),
            pages: vec![],
            coverage: vec![],
            unrestricted: true,
            missing: 0,
            boundary: None,
            partial: false,
        });
        let profile = Profile {
            requested_context: 4096,
            context: 4096,
            model: "test".into(),
            cpu_moe: 0,
            reserve_mib: 2048,
            template: "gguf",
            policy: "local_only",
            projector: None,
            files: vec![],
        };
        Job::new(
            "dialogue".into(),
            "request".into(),
            scope,
            StoryKind::Synopsis,
            "ru".into(),
            profile,
        )
        .unwrap()
    }

    #[test]
    fn cancel_and_publish_have_one_winner() {
        let job = publication();
        job.cancel();
        assert!(!job.begin_publication());
        job.finish(Err(chat::Failure::Cancelled));
        assert_eq!(job.changes.borrow().phase, Phase::Cancelled);
        assert!(job.changes.borrow().edition_id.is_none());

        let job = publication();
        let edition =
            new_edition(&job.scope, job.kind, &job.profile, "test".into(), vec![]).unwrap();
        let id = edition.id.clone();
        assert!(job.begin_publication());
        job.cancel();
        assert_eq!(job.changes.borrow().phase, Phase::Publishing);
        job.finish(Ok(edition));
        job.cancel();
        assert_eq!(job.changes.borrow().phase, Phase::Done);
        assert_eq!(job.changes.borrow().edition_id, Some(id));
    }

    #[tokio::test]
    async fn resumed_stream_emits_only_the_remaining_script_once() {
        use axum::body::to_bytes;
        use axum::http::HeaderValue;

        // The selected profile must stay valid for SSE. Only its inventory is
        // needed, the worker below is advanced by hand and never runs a model.
        let base = std::env::temp_dir().join(super::super::chat::id().unwrap());
        fs::create_dir(&base).unwrap();
        let models = base.join("models/gguf");
        let tools = base.join("tools/llama_cpp");
        fs::create_dir_all(&models).unwrap();
        fs::create_dir_all(&tools).unwrap();
        fs::File::create(models.join("test.gguf"))
            .unwrap()
            .set_len(51 << 20)
            .unwrap();
        fs::write(
            tools.join(if cfg!(windows) {
                "llama-server.exe"
            } else {
                "llama-server"
            }),
            b"stub",
        )
        .unwrap();
        let state = AppState::init_in_memory(base.clone()).unwrap();
        state.config.write().unwrap().selected_model = "llamacpp::test.gguf".into();
        let mut headers = HeaderMap::new();
        headers.insert("origin", HeaderValue::from_static("http://127.0.0.1:8134"));
        let tab = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        headers.insert("x-miko-tab", HeaderValue::from_static(tab));
        let response = super::super::session(State(state.clone()), headers.clone(), Bytes::new())
            .await
            .unwrap();
        headers.insert(
            "x-miko-session",
            response.headers()["x-miko-session"].clone(),
        );
        let job = {
            let mut sessions = state.ai_sessions.tabs.lock().unwrap();
            let session = sessions.get_mut(tab).unwrap();
            let mut job = publication();
            job.kind = StoryKind::Script;
            job.profile = session.selection.clone().unwrap();
            job.conversation.clone_from(&session.conversation.id);
            let job = Arc::new(job);
            session.story.scope = Some(job.scope.clone());
            session.story.active = Some(job.clone());
            job
        };
        job.update(chat::Update::Text("Сцена"));
        assert!(job.begin_publication());
        let before = job.changes.borrow().seq;
        let edition = new_edition(
            &job.scope,
            job.kind,
            &job.profile,
            "Сцена\n灯台".into(),
            vec![],
        )
        .unwrap();
        job.finish(Ok(edition));
        let resume = |seq: u64| {
            let data = json!({
                "conversation_id":job.conversation, "job_id":job.id,
                "request_id":job.request, "seq":seq
            });
            stream(
                State(state.clone()),
                headers.clone(),
                data.to_string().into(),
            )
        };
        let bytes = |response: Response| to_bytes(response.into_body(), 8192);
        let result = bytes(resume(before).await.unwrap()).await.unwrap();
        let data = std::str::from_utf8(&result).unwrap().trim();
        let event: Value = serde_json::from_str(data.strip_prefix("data:").unwrap()).unwrap();
        assert_eq!(event["delta"], "\n灯台");
        assert_eq!(event["seq"], before + 1);
        assert_eq!(event["phase"], "done");
        assert!(bytes(resume(before + 1).await.unwrap())
            .await
            .unwrap()
            .is_empty());
        assert_eq!(
            resume(before + 2).await.unwrap_err().0,
            StatusCode::CONFLICT
        );
        // A lagging subscriber detects a seq gap and falls back to full status.
        let gapped = bytes(resume(1).await.unwrap()).await.unwrap();
        let gapped_str = std::str::from_utf8(&gapped).unwrap().trim();
        let gapped_event: Value =
            serde_json::from_str(gapped_str.strip_prefix("data:").unwrap()).unwrap();
        assert!(gapped_event["seq"].as_u64().unwrap() > 2);
        let full = status(
            State(state.clone()),
            headers.clone(),
            json!({
                "conversation_id": job.conversation,
                "job_id": job.id,
                "request_id": job.request,
            })
            .to_string()
            .into(),
        )
        .await
        .unwrap()
        .0;
        assert_eq!(full["text"], "Сцена\n灯台");
        assert_eq!(full["phase"], "done");
        state.ai_sessions.tabs.lock().unwrap().clear();
        assert_eq!(
            resume(before).await.unwrap_err().0,
            StatusCode::UNAUTHORIZED
        );
        drop(state);
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn kinds_are_stable_and_annotation_requires_boundary() {
        assert_eq!(StoryKind::all().len(), 9);
        assert!(StoryKind::Annotation.requires_boundary());
        assert!(!StoryKind::Synopsis.requires_boundary());
        assert!(valid_id("0123456789abcdef0123456789abcdef"));
        assert!(!valid_id("../bad"));
    }
}
