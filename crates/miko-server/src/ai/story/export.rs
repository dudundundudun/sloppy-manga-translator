//! Confirm a tab's exact public projection. A repeat prepare reconciles a lost
//! response against the committed intent and file, without publishing it again.
use super::*;
use miko_core::{
    atomic::StagedFile,
    storage::operations::{ExportIntent, ExportState, Journal},
};
use sha2::{Digest, Sha256};
use std::{
    io::{self, Read},
    time::Instant,
};

const MAX_EXPORT_AGE: Duration = Duration::from_secs(300);
const MAX_CONFIRMATIONS: usize = 32;
const RECEIPT_SPACE: u64 = 16 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ExportPrepare {
    conversation_id: String,
    kind: StoryKind,
    id: String,
    expected_revision: String,
    format: String,
    destination: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Export {
    conversation_id: String,
    token: String,
}

pub(super) struct PendingExport {
    selection: Selection,
    intent: ExportIntent,
    scope_id: String,
    expires: Instant,
    resume: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum Inspection {
    Ready,
    Resume,
    Done,
}

struct Selection {
    id: String,
    kind: StoryKind,
    revision: String,
    format: ExportFormat,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum ExportFormat {
    Txt,
    Markdown,
    Json,
}

// Count the caller's existing header and leave space for the final LF.
pub(super) fn append_markdown(out: &mut String, text: &str) -> Result<()> {
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c if c.is_ascii_punctuation() => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
        if out.len() >= MAX_STORY_BYTES {
            return Err(too_large());
        }
    }
    Ok(())
}

impl ExportFormat {
    fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "txt" | "text" => Ok(Self::Txt),
            "md" | "markdown" => Ok(Self::Markdown),
            "json" => Ok(Self::Json),
            _ => Err(StoryError::with(
                StatusCode::BAD_REQUEST,
                "Недопустимый формат экспорта",
            )),
        }
    }

    fn extension(self) -> &'static str {
        match self {
            Self::Txt => "txt",
            Self::Markdown => "md",
            Self::Json => "json",
        }
    }

    fn render(self, edition: &StoryEdition) -> Result<(Vec<u8>, Vec<&'static str>)> {
        let title = edition.kind.title();
        let (bytes, fields) = match self {
            Self::Txt => (format!("{}\n", edition.text).into_bytes(), vec!["текст"]),
            Self::Markdown => {
                let mut out = format!("# {title}\n\n");
                append_markdown(&mut out, &edition.text)?;
                out.push('\n');
                (out.into_bytes(), vec!["заголовок", "текст"])
            }
            Self::Json => {
                // Never serialize the internal edition, citation list or file paths.
                let public = json!({
                    "kind": edition.kind, "title": title, "target_lang": edition.target_lang,
                    "text": edition.text, "generation": edition.generation,
                    "creative": edition.creative, "manual": edition.manual, "partial": edition.partial,
                });
                (
                    serde_json::to_vec_pretty(&public).map_err(|_| unavailable())?,
                    vec![
                        "вид",
                        "заголовок",
                        "язык",
                        "текст",
                        "поколение",
                        "творческая версия",
                        "ручная правка",
                        "неполный охват",
                    ],
                )
            }
        };
        if bytes.len() > MAX_STORY_BYTES {
            return Err(too_large());
        }
        Ok((bytes, fields))
    }
}

fn too_large() -> StoryError {
    StoryError::with(StatusCode::PAYLOAD_TOO_LARGE, "Экспорт превышает 2 МиБ")
}

fn unavailable() -> StoryError {
    StoryError::with(
        StatusCode::SERVICE_UNAVAILABLE,
        "Экспорт недоступен. Повторите проверку состояния",
    )
}

fn conflict() -> StoryError {
    StoryError::with(
        StatusCode::CONFLICT,
        "Назначение или версия изменились. Требуется сверка экспорта",
    )
}

fn no_space() -> StoryError {
    StoryError::with(
        StatusCode::INSUFFICIENT_STORAGE,
        "Недостаточно места или не удалось проверить диск",
    )
}

fn write_error(e: io::Error) -> StoryError {
    match e.kind() {
        io::ErrorKind::AlreadyExists => conflict(),
        io::ErrorKind::StorageFull | io::ErrorKind::QuotaExceeded => no_space(),
        _ => unavailable(),
    }
}

fn check_space(parent: &Path, bytes: u64) -> Result<()> {
    crate::updates::check_space(parent, bytes.saturating_add(RECEIPT_SPACE)).map_err(|_| no_space())
}

fn scope_of(session: &Session) -> Result<Arc<Scope>> {
    session.story.scope.clone().ok_or_else(|| {
        StoryError::with(StatusCode::PRECONDITION_FAILED, "Откройте область истории")
    })
}

fn digest(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

struct Publication {
    name: String,
    fields: Vec<&'static str>,
    target: PathBuf,
    receipt: PathBuf,
    bytes: Vec<u8>,
    intent: ExportIntent,
}

impl Publication {
    fn build(state: &AppState, scope: &Scope, selected: &Selection) -> Result<Self> {
        let (plan, edition) = Self::projection(state, scope, selected)?;
        Self::require_current(state, scope, &edition)?;
        Ok(plan)
    }

    fn require_current(state: &AppState, scope: &Scope, edition: &StoryEdition) -> Result<()> {
        verify_live(state, scope)?;
        if edition.expected_revision != scope.version {
            return Err(StoryError::with(
                StatusCode::PRECONDITION_FAILED,
                "Сначала сохраните актуальную версию",
            ));
        }
        ensure_latest(state, scope, edition)
    }

    // Reconstruct the exact, authorized projection even if a newer edition exists.
    fn projection(
        state: &AppState,
        scope: &Scope,
        selected: &Selection,
    ) -> Result<(Self, StoryEdition)> {
        let edition = read_edition(state, scope, selected.kind, &selected.id)?;
        if edition.draft || edition.expected_revision != selected.revision {
            return Err(StoryError::with(
                StatusCode::PRECONDITION_FAILED,
                "Сначала сохраните актуальную версию",
            ));
        }
        let (bytes, fields) = selected.format.render(&edition)?;
        let root = kind_dir(state, scope, selected.kind, false)?;
        let dir = child_dir(state, &root, "exports", false)?;
        child_dir(state, &dir, ".ops", false)?;
        let name = format!(
            "{}-{}.{}",
            selected.kind.code(),
            edition.id,
            selected.format.extension()
        );
        // Keep the canonical long-path prefix when calling Win32.
        let exports = root.canonicalize().map_err(|_| conflict())?.join("exports");
        let target = exports.join(&name);
        let operation_id = digest(target.as_os_str().as_encoded_bytes());
        let params_hash = digest(
            &serde_json::to_vec(&(
                "story-export-v1",
                &operation_id,
                selected.format,
                edition.kind,
                &edition.id,
                &edition.expected_revision,
                edition.generation,
                &edition.target_lang,
            ))
            .map_err(|_| unavailable())?,
        );
        let receipt = exports.join(".ops").join(format!("{operation_id}.json"));
        let intent = ExportIntent {
            operation_id,
            params_hash,
            output_hash: digest(&bytes),
        };
        Ok((
            Self {
                name,
                fields,
                target,
                receipt,
                bytes,
                intent,
            },
            edition,
        ))
    }

    // Absence and a broken link must not look alike. A legacy lock belongs to
    // a previous publisher. Never remove or replace it.
    fn check_lock(&self) -> Result<()> {
        let mut name = self.target.as_os_str().to_os_string();
        name.push("-lock");
        if present(Path::new(&name))? {
            return Err(conflict());
        }
        Ok(())
    }

    fn verify_file(&self) -> Result<()> {
        if !matches_bytes(&self.target, &self.bytes)? {
            return Err(conflict());
        }
        Ok(())
    }

    fn receipt_bytes(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(
            &json!({"version": 1, "destination":"story", "file": self.name,
            "operation_id": self.intent.operation_id, "params_hash": self.intent.params_hash,
            "output_hash": self.intent.output_hash}),
        )
        .map_err(|_| unavailable())
    }

    fn reconcile(&self, journal: &Journal) -> Result<Inspection> {
        self.reconcile_with(journal, publish_new)
    }

    fn reconcile_with(
        &self,
        journal: &Journal,
        publish_receipt: impl FnOnce(&StagedFile, &Path) -> Result<()>,
    ) -> Result<Inspection> {
        let status = journal
            .export_status(&self.intent)
            .map_err(|_| conflict())?;
        if status == ExportState::Absent {
            self.check_lock()?;
            if present(&self.target)? || present(&self.receipt)? {
                return Err(conflict());
            }
            return Ok(Inspection::Ready);
        }
        // Only a fresh confirmation after an explicit check can resume an
        // unfinished intent with neither output nor receipt. Never recreate
        // a missing file for a completed operation.
        if status == ExportState::Pending && !present(&self.target)? && !present(&self.receipt)? {
            self.check_lock()?;
            return Ok(Inspection::Resume);
        }
        // An incomplete intent alone proves neither failure nor success.
        self.verify_file()?;
        let receipt = self.receipt_bytes()?;
        if present(&self.receipt)? {
            if !matches_bytes(&self.receipt, &receipt)? {
                return Err(conflict());
            }
        } else {
            let parent = self.receipt.parent().ok_or_else(conflict)?;
            if is_reparse(parent) || !parent.is_dir() {
                return Err(conflict());
            }
            check_space(parent, 0)?;
            let staged = StagedFile::new(&self.receipt, &receipt).map_err(write_error)?;
            publish_receipt(&staged, &self.receipt)?;
            if !matches_bytes(&self.receipt, &receipt)? {
                return Err(conflict());
            }
        }
        self.verify_file()?;
        if status == ExportState::Pending {
            journal
                .finish_export(&self.intent)
                .map_err(|_| unavailable())?;
        }
        Ok(Inspection::Done)
    }

    fn stage(&self, state: &AppState, scope: &Scope, selected: &Selection) -> Result<StagedFile> {
        let root = kind_dir(state, scope, selected.kind, false)?;
        check_space(&root, self.bytes.len() as u64)?;
        let dir = child_dir(state, &root, "exports", true)?;
        child_dir(state, &dir, ".ops", true)?;
        self.check_lock()?;
        if present(&self.target)? || present(&self.receipt)? {
            return Err(conflict());
        }
        let staged = StagedFile::new(&self.target, &self.bytes).map_err(write_error)?;
        if !matches_bytes(staged.path(), &self.bytes)? {
            return Err(conflict());
        }
        Ok(staged)
    }
}

fn present(path: &Path) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(_) => Err(conflict()),
    }
}

fn matches_bytes(path: &Path, expected: &[u8]) -> Result<bool> {
    if is_reparse(path) {
        return Err(conflict());
    }
    let file = fs::File::open(path).map_err(|_| conflict())?;
    let meta = file.metadata().map_err(|_| conflict())?;
    if !meta.is_file() || meta.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut actual = Vec::with_capacity(expected.len());
    file.take(expected.len() as u64 + 1)
        .read_to_end(&mut actual)
        .map_err(|_| conflict())?;
    Ok(actual == expected)
}

fn publish_new(staged: &StagedFile, dest: &Path) -> Result<()> {
    // Staging is on the same volume. The filesystem arbitrates the final name
    // in one operation for both the public file and its receipt.
    #[cfg(windows)]
    let result = move_new(staged.path(), dest);
    #[cfg(not(windows))]
    let result = fs::hard_link(staged.path(), dest);
    result.map_err(write_error)
}

#[cfg(windows)]
fn move_new(from: &Path, to: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> i32;
    }
    fn wide(path: &Path) -> io::Result<Vec<u16>> {
        let mut units: Vec<_> = path.as_os_str().encode_wide().collect();
        if units.contains(&0) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        units.push(0);
        Ok(units)
    }
    let from = wide(from)?;
    let to = wide(to)?;
    // SAFETY: both NUL-terminated strings live through the synchronous call.
    // Zero flags exclude MOVEFILE_REPLACE_EXISTING and cross-volume copying.
    if unsafe { MoveFileExW(from.as_ptr(), to.as_ptr(), 0) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(crate) async fn export_prepare(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: ExportPrepare = parse(&body)?;
    tokio::task::spawn_blocking(move || prepare(state, headers, data))
        .await
        .map_err(|_| unavailable())?
}

fn prepare(state: Arc<AppState>, headers: HeaderMap, data: ExportPrepare) -> Result<Json<Value>> {
    if data.destination != "story" {
        return Err(StoryError::with(
            StatusCode::BAD_REQUEST,
            "Недопустимое назначение экспорта",
        ));
    }
    let selection = Selection {
        id: data.id,
        kind: data.kind,
        revision: data.expected_revision,
        format: ExportFormat::parse(&data.format)?,
    };
    let scope = own(&state, &headers, &data.conversation_id, false, |s| {
        scope_of(s)
    })?;
    let _guard = publication_lock().lock().map_err(|_| unavailable())?;
    let _chapter = lock_chapter(&state, &scope)?;
    let (plan, edition) = Publication::projection(&state, &scope, &selection)?;
    // A lost response may predate a chapter edit. Only an exact journal and
    // output match may settle that request. Never issue a stale (re)try token.
    let stale = match Publication::require_current(&state, &scope, &edition) {
        Ok(()) => None,
        Err(e) if matches!(e.0, StatusCode::CONFLICT | StatusCode::PRECONDITION_FAILED) => Some(e),
        Err(e) => return Err(e),
    };
    own(&state, &headers, &data.conversation_id, false, |session| {
        if !Arc::ptr_eq(&scope, &scope_of(session)?) {
            return Err(conflict());
        }
        let status = plan.reconcile(&state.db.operations)?;
        let done = status == Inspection::Done;
        let resume = status == Inspection::Resume;
        let mut result = json!({"status": if done {"done"} else {"ready"}, "target":plan.name,
            "format":selection.format, "fields":plan.fields, "operation_id":plan.intent.operation_id,
            "bytes":plan.bytes.len(), "destination":"story", "resume":resume});
        if resume {
            result["fields"].as_array_mut().expect("fields is an array").push(
                json!("Незавершённый экспорт. Файл и квитанция отсутствуют. Подтвердите возобновление."));
        }
        if !done {
            if let Some(error) = stale {
                return Err(error);
            }
            let dir = kind_dir(&state, &scope, selection.kind, false)?;
            check_space(&dir, plan.bytes.len() as u64)?;
            let now = Instant::now();
            session.story.exports.retain(|_, p| p.expires > now);
            if session.story.exports.len() >= MAX_CONFIRMATIONS {
                return Err(StoryError::status(StatusCode::TOO_MANY_REQUESTS));
            }
            let token = super::super::chat::id().map_err(StoryError::status)?;
            result["token"] = json!(token);
            result["expires_seconds"] = json!(MAX_EXPORT_AGE.as_secs());
            session.story.exports.insert(
                token,
                PendingExport {
                    selection,
                    intent: plan.intent,
                    scope_id: scope.id.clone(),
                    expires: now + MAX_EXPORT_AGE,
                    resume,
                },
            );
        }
        Ok(Json(result))
    })
}

pub(crate) async fn export(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Export = parse(&body)?;
    tokio::task::spawn_blocking(move || confirm(state, headers, data))
        .await
        .map_err(|_| unavailable())?
}

fn confirm(state: Arc<AppState>, headers: HeaderMap, data: Export) -> Result<Json<Value>> {
    let (scope, pending) = own(&state, &headers, &data.conversation_id, false, |session| {
        let pending = session
            .story
            .exports
            .remove(&data.token)
            .ok_or_else(|| StoryError::status(StatusCode::NOT_FOUND))?;
        let scope = scope_of(session)?;
        if pending.expires <= Instant::now() || pending.scope_id != scope.id {
            return Err(StoryError::status(StatusCode::GONE));
        }
        Ok((scope, pending))
    })?;
    let _guard = publication_lock().lock().map_err(|_| unavailable())?;
    let _chapter = lock_chapter(&state, &scope)?;
    let plan = Publication::build(&state, &scope, &pending.selection)?;
    if plan.intent != pending.intent {
        return Err(conflict());
    }
    let journal = &state.db.operations;
    let staged = if pending.resume
        || journal
            .export_status(&plan.intent)
            .map_err(|_| conflict())?
            == ExportState::Absent
    {
        Some(plan.stage(&state, &scope, &pending.selection)?)
    } else {
        None
    };
    // Refresh the file, selection, snapshot and owner after potentially slow I/O.
    let current = Publication::build(&state, &scope, &pending.selection)?;
    if current.intent != pending.intent {
        return Err(conflict());
    }
    own(&state, &headers, &data.conversation_id, false, |session| {
        if pending.expires <= Instant::now() || !Arc::ptr_eq(&scope, &scope_of(session)?) {
            return Err(conflict());
        }
        let status = plan.reconcile(journal)?;
        if status != Inspection::Done {
            if pending.resume != (status == Inspection::Resume) {
                return Err(conflict());
            }
            let staged = staged.ok_or_else(conflict)?;
            if !matches_bytes(staged.path(), &plan.bytes)?
                || journal.begin_export(&plan.intent).map_err(|_| conflict())?
                    != ExportState::Pending
            {
                return Err(conflict());
            }
            plan.check_lock()?;
            publish_new(&staged, &plan.target)?;
            if plan.reconcile(journal)? != Inspection::Done {
                return Err(conflict());
            }
        }
        Ok(Json(
            json!({"status":"done","operation_id":plan.intent.operation_id,
            "id":pending.selection.id, "kind":pending.selection.kind, "format":pending.selection.format,
            "file":plan.name}),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn publication(dir: &Path) -> Publication {
        let target = dir.join("story.txt");
        let bytes = b"story\n".to_vec();
        fs::create_dir(dir.join(".ops")).unwrap();
        Publication {
            name: "story.txt".into(),
            fields: vec!["text"],
            target,
            receipt: dir.join(".ops/receipt.json"),
            intent: ExportIntent {
                operation_id: digest(b"story.txt"),
                params_hash: digest(b"parameters"),
                output_hash: digest(&bytes),
            },
            bytes,
        }
    }

    #[test]
    fn late_collision_keeps_both_foreign_output_and_foreign_receipt() {
        let dir = crate::updates::Stage::new(&std::env::temp_dir()).unwrap();
        let plan = publication(&dir.0);
        for destination in [&plan.target, &plan.receipt] {
            let staged = StagedFile::new(destination, b"staged").unwrap();
            assert!(!present(destination).unwrap());
            fs::write(destination, b"other writer").unwrap();
            let err = publish_new(&staged, destination).unwrap_err();
            assert_eq!(err.0, StatusCode::CONFLICT);
            assert_eq!(fs::read(destination).unwrap(), b"other writer");
        }
    }

    #[test]
    fn full_disk_before_staging_and_at_receipt_commit_leaves_one_recoverable_output() {
        let dir = crate::updates::Stage::new(&std::env::temp_dir()).unwrap();
        let plan = publication(&dir.0);
        let journal = Journal::memory().unwrap();
        let error = check_space(&dir.0, u64::MAX).unwrap_err();
        assert_eq!(error.0, StatusCode::INSUFFICIENT_STORAGE);
        assert_eq!(plan.reconcile(&journal).unwrap(), Inspection::Ready);

        let staged = StagedFile::new(&plan.target, &plan.bytes).unwrap();
        journal.begin_export(&plan.intent).unwrap();
        publish_new(&staged, &plan.target).unwrap();
        let err = plan
            .reconcile_with(&journal, |staged, destination| {
                assert!(staged.path().is_file());
                assert_eq!(destination, plan.receipt);
                Err(write_error(io::ErrorKind::StorageFull.into()))
            })
            .unwrap_err();
        assert_eq!(err.0, StatusCode::INSUFFICIENT_STORAGE);
        assert_eq!(
            journal.export_status(&plan.intent).unwrap(),
            ExportState::Pending
        );
        assert_eq!(
            fs::read_dir(plan.receipt.parent().unwrap())
                .unwrap()
                .count(),
            0
        );
        plan.verify_file().unwrap();
        assert_eq!(plan.reconcile(&journal).unwrap(), Inspection::Done);
        assert_eq!(
            journal.export_status(&plan.intent).unwrap(),
            ExportState::Done
        );
        assert_eq!(
            fs::read(&plan.receipt).unwrap(),
            plan.receipt_bytes().unwrap()
        );
    }
}
