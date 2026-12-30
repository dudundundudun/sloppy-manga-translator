//! MA-05 authorized actions, generalized one-time proposals/confirmations,
//! FULL-WAL idempotency ledger, and run_id-bound chapter controls.
mod read;
mod registry;

use super::{
    editorial, memory, one, redraw, selection, sfx, upscale, valid, Profile, Session, TTL,
};
use crate::{
    chapter_book::{self, snapshot, ScopedBlockEdit},
    folder_job::{self, FolderControlCmd, TranslateFolderPayload},
    page_store as store,
    studio::{self, TranslatePageFilePayload},
    translation, AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use miko_core::storage::operations::{ActionIntent, ActionState};
use read::AuthorizedChapter;
use registry::*;
pub(super) use registry::{GlossaryChangeItem, GlossaryChangeOp, RestoreStrokeArg};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

const MAX_PROPOSAL_AGE: Duration = Duration::from_secs(300);
const MAX_PENDING_PROPOSALS: usize = 32;

#[derive(Default)]
pub(super) struct ActionSession {
    proposals: HashMap<String, PendingProposal>,
}

impl ActionSession {
    pub(super) fn revoke(&mut self) {
        self.proposals.clear();
    }

    pub(super) fn revoke_editorial(&mut self) {
        self.proposals
            .retain(|_, p| !p.action.kind().is_editorial());
    }

    pub(super) fn revoke_memory(&mut self) {
        self.proposals.retain(|_, p| !p.action.kind().is_memory());
    }

    pub(super) fn revoke_redraw(&mut self) {
        self.proposals.retain(|_, p| !p.action.kind().is_redraw());
    }

    pub(super) fn revoke_smart(&mut self) {
        self.proposals.retain(|_, p| !p.action.kind().is_smart());
    }

    pub(super) fn revoke_redraw_job(&mut self, job_id: &str) {
        self.proposals.retain(|_, p| {
            !matches!(
                &p.action,
                ValidatedAction::ApplyRedrawLayer(a) if a.job_id == job_id
            )
        });
    }
}

struct PendingProposal {
    conversation_id: String,
    action: ValidatedAction,
    intent: ActionIntent,
    profile: Option<Profile>,
    scope: Option<AuthorizedChapter>,
    target_run_id: Option<String>,
    story_export_token: Option<String>,
    glossary_digest: Option<String>,
    scoped_edits: Vec<ScopedBlockEdit>,
    redraw_commit: Option<redraw::RedrawCommitPayload>,
    sfx_commit: Option<sfx::SfxCommitPayload>,
    upscale_commit: Option<upscale::UpscaleExportPayload>,
    preview: Value,
    expires: Instant,
}

#[derive(Debug)]
pub(crate) struct ActionError(StatusCode, std::borrow::Cow<'static, str>, Option<Value>);
impl ActionError {
    pub(super) fn status(code: StatusCode) -> Self {
        Self(
            code,
            std::borrow::Cow::Borrowed("Ошибка операции ассистента"),
            None,
        )
    }
    pub(super) fn with(code: StatusCode, detail: &'static str) -> Self {
        Self(code, std::borrow::Cow::Borrowed(detail), None)
    }
    pub(super) fn msg(code: StatusCode, detail: impl Into<String>) -> Self {
        Self(code, std::borrow::Cow::Owned(detail.into()), None)
    }
    pub(super) fn data(code: StatusCode, detail: &'static str, data: Value) -> Self {
        Self(code, std::borrow::Cow::Borrowed(detail), Some(data))
    }
    pub(super) fn detail(&self) -> &str {
        &self.1
    }
}
impl IntoResponse for ActionError {
    fn into_response(self) -> Response {
        let mut body = json!({"detail": self.1});
        if let Some(data) = self.2 {
            body["data"] = data;
        }
        (self.0, Json(body)).into_response()
    }
}
type Result<T> = std::result::Result<T, ActionError>;
pub(super) type ActionResult<T> = Result<T>;

fn digest_json(v: &Value) -> String {
    let bytes = serde_json::to_vec(v).unwrap_or_default();
    hex::encode(Sha256::digest(&bytes))
}

pub(super) fn own_tab_session<T>(
    state: &AppState,
    headers: &HeaderMap,
    conversation: &str,
    check_profile: bool,
    action: impl FnOnce(&mut Session) -> Result<T>,
) -> Result<T> {
    own(state, headers, conversation, check_profile, action)
}

pub(super) fn parse_strict_body<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T> {
    parse_body(body)
}

fn own<T>(
    state: &AppState,
    headers: &HeaderMap,
    conversation: &str,
    check_profile: bool,
    action: impl FnOnce(&mut Session) -> Result<T>,
) -> Result<T> {
    let pinned = super::authorize(state, headers).map_err(ActionError::status)?;
    if check_profile && pinned != selection(state) {
        return Err(ActionError::with(
            StatusCode::CONFLICT,
            "Профиль модели изменился. Обновите предпросмотр",
        ));
    }
    let tab =
        one(headers, super::TAB).ok_or_else(|| ActionError::status(StatusCode::UNAUTHORIZED))?;
    let mut sessions = state
        .ai_sessions
        .tabs
        .lock()
        .map_err(|_| ActionError::status(StatusCode::SERVICE_UNAVAILABLE))?;
    let session = sessions
        .get_mut(tab)
        .filter(|s| valid(s, headers))
        .ok_or_else(|| ActionError::status(StatusCode::UNAUTHORIZED))?;
    if session.conversation.id != conversation {
        return Err(ActionError::with(
            StatusCode::CONFLICT,
            "Диалог принадлежит другой вкладке",
        ));
    }
    session.expires = Instant::now() + TTL;
    action(session)
}

fn parse_body<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T> {
    let raw = std::str::from_utf8(body)
        .map_err(|_| ActionError::with(StatusCode::BAD_REQUEST, "Некорректная кодировка UTF-8"))?;
    match has_duplicate_json_keys(raw) {
        Ok(true) => {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Повторяющиеся ключи JSON запрещены",
            ));
        }
        Err(_) => {
            return Err(ActionError::with(
                StatusCode::BAD_REQUEST,
                "Некорректный JSON-запрос",
            ));
        }
        Ok(false) => {}
    }
    serde_json::from_slice(body)
        .map_err(|_| ActionError::with(StatusCode::BAD_REQUEST, "Некорректные поля запроса"))
}

/// Resolve the tab's currently authorized chapter scope (from active Story or
/// Reading binding). Never accepts arbitrary paths from model arguments.
pub(super) fn resolve_authorized_chapter(session: &Session) -> Option<AuthorizedChapter> {
    if let Some(story) = session.story.current_chapter() {
        return Some(AuthorizedChapter {
            folder: story.0,
            lang: story.1,
            snapshot_version: story.2,
            chapter: story.3,
            pages: story.4,
        });
    }
    if let Some(binding) = session.conversation.reading.as_ref() {
        return Some(AuthorizedChapter {
            folder: binding.folder_path().to_owned(),
            lang: binding.target_lang().to_owned(),
            snapshot_version: binding.version().to_owned(),
            chapter: binding.chapter_name().to_owned(),
            pages: binding.allowed_pages(),
        });
    }
    None
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ParseRequest {
    conversation_id: String,
    raw: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReadRequest {
    conversation_id: String,
    intent_source: IntentSource,
    action: String,
    #[serde(default)]
    args: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProposeRequest {
    conversation_id: String,
    intent_source: IntentSource,
    action: String,
    #[serde(default)]
    args: Value,
    #[serde(default)]
    operation_key: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfirmRequest {
    conversation_id: String,
    proposal_id: String,
    #[serde(default)]
    operation_key: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CancelRequest {
    conversation_id: String,
    proposal_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StatusRequest {
    conversation_id: String,
    #[serde(default)]
    operation_id: Option<String>,
    #[serde(default)]
    proposal_id: Option<String>,
}

pub(crate) async fn registry(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    if !body.is_empty() {
        return Err(ActionError::status(StatusCode::BAD_REQUEST));
    }
    let _ = super::authorize(&state, &headers).map_err(ActionError::status)?;
    let mut desc = registry_descriptor();
    desc["actions_enabled"] = json!(state.actions_enabled());
    Ok(Json(desc))
}

pub(crate) async fn parse(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: ParseRequest = parse_body(&body)?;
    own(&state, &headers, &data.conversation_id, false, |_| Ok(()))?;
    match parse_strict_envelope(&data.raw) {
        Ok(validated) => Ok(Json(json!({
            "ok": true,
            "schema_version": SCHEMA_VERSION,
            "category": validated.kind().category(),
            "requires_confirmation": validated.kind().requires_confirmation(),
            "parsed": validated,
        }))),
        Err(rej) => Ok(Json(json!({
            "ok": false,
            "rejection": rej,
        }))),
    }
}

pub(crate) async fn read_action(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: ReadRequest = parse_body(&body)?;
    let _ = data.intent_source;
    let args = if data.args.is_null() {
        json!({})
    } else {
        data.args
    };
    let validated = validate_action_pair(&data.action, args)
        .map_err(|rej| ActionError::data(StatusCode::BAD_REQUEST, rej.message, json!(rej)))?;
    if !matches!(
        validated.kind().category(),
        ActionCategory::Read | ActionCategory::Propose
    ) {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Для управляющих и изменяющих действий требуется предпросмотр и подтверждение",
        ));
    }
    let scope = own(&state, &headers, &data.conversation_id, false, |session| {
        Ok(resolve_authorized_chapter(session))
    })?;
    let st = state.clone();
    let result =
        tokio::task::spawn_blocking(move || read::execute_read(&st, scope.as_ref(), &validated))
            .await
            .map_err(|_| ActionError::status(StatusCode::SERVICE_UNAVAILABLE))?
            .map_err(|(code, msg)| ActionError::with(code, msg))?;
    Ok(Json(result))
}

fn validate_operation_key(key: &str) -> Result<String> {
    let trimmed = key.trim();
    if trimmed.len() == 64 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok(trimmed.to_ascii_lowercase());
    }
    if !trimmed.is_empty()
        && trimmed.len() <= 128
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b':'))
    {
        return Ok(hex::encode(Sha256::digest(trimmed.as_bytes())));
    }
    Err(ActionError::with(
        StatusCode::BAD_REQUEST,
        "Недопустимый ключ идемпотентности операции",
    ))
}

pub(crate) async fn propose(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: ProposeRequest = parse_body(&body)?;
    let _ = data.intent_source;
    let args = if data.args.is_null() {
        json!({})
    } else {
        data.args
    };
    let validated = validate_action_pair(&data.action, args)
        .map_err(|rej| ActionError::data(StatusCode::BAD_REQUEST, rej.message, json!(rej)))?;

    // Compound plan or read-only action returns preview immediately without execution token.
    if validated.kind() == ActionKind::PlanSteps {
        own(&state, &headers, &data.conversation_id, false, |_| Ok(()))?;
        if let ValidatedAction::PlanSteps(ref plan) = validated {
            return Ok(Json(read::build_plan_view(plan)));
        }
    }
    if validated.kind().category() == ActionCategory::Read {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Операции чтения выполняются через /ai/actions/read без подтверждения",
        ));
    }

    if !state.actions_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Действия ассистента отключены (режим только чтения)",
        ));
    }
    if validated.kind().is_editorial() && !state.editorial_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редакторские предложения отключены",
        ));
    }
    if validated.kind().is_memory() && !state.memory_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Память произведения отключена (--no-ai-memory)",
        ));
    }
    if validated.kind().is_redraw() && !state.layers_editor_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }

    let needs_profile = matches!(
        validated.kind(),
        ActionKind::TranslatePage | ActionKind::TranslateFolder
    );
    let (scope, pinned_profile) = own(
        &state,
        &headers,
        &data.conversation_id,
        needs_profile,
        |session| {
            let prof = if needs_profile {
                let p = session
                    .selection
                    .as_ref()
                    .map_err(|_| {
                        ActionError::with(
                            StatusCode::CONFLICT,
                            "Для перевода необходимо выбрать локальную GGUF-модель",
                        )
                    })?
                    .clone();
                Some(p)
            } else {
                None
            };
            Ok((resolve_authorized_chapter(session), prof))
        },
    )?;

    // Special unified bridge for StoryExport: reuses MA-04's exact export prepare logic
    // so there is ONE confirmation mechanism without duplicating export rules.
    if let ValidatedAction::StoryExport(ref exp_args) = validated {
        let req_json = json!({
            "conversation_id": data.conversation_id,
            "kind": exp_args.kind,
            "id": exp_args.id,
            "expected_revision": exp_args.expected_revision,
            "format": exp_args.format,
            "destination": exp_args.destination,
        });
        let prep_resp = super::story::export_prepare(
            State(state.clone()),
            headers.clone(),
            Bytes::from(req_json.to_string()),
        )
        .await
        .map_err(|e| ActionError::with(e.0, e.1))?
        .0;
        let done = prep_resp["status"] == "done";
        let export_op_id = prep_resp["operation_id"].as_str().unwrap_or("").to_owned();
        let preview = json!({
            "action": "story_export",
            "category": "mutate",
            "title": ActionKind::StoryExport.title(),
            "status": prep_resp["status"],
            "target": prep_resp["target"],
            "format": prep_resp["format"],
            "fields": prep_resp["fields"],
            "bytes": prep_resp["bytes"],
            "destination": prep_resp["destination"],
            "operation_id": export_op_id,
            "resume": prep_resp["resume"],
        });
        if done {
            return Ok(Json(json!({
                "status": "done",
                "operation_id": export_op_id,
                "preview": preview,
            })));
        }
        let story_token = prep_resp["token"]
            .as_str()
            .ok_or_else(|| ActionError::status(StatusCode::SERVICE_UNAVAILABLE))?
            .to_owned();
        let proposal_id = super::chat::id().map_err(ActionError::status)?;
        let op_id = match data.operation_key.as_deref() {
            Some(k) => validate_operation_key(k)?,
            None => export_op_id.clone(),
        };
        let params_hash = digest_json(&json!(validated));
        let mut stable_preview = preview.clone();
        if let Some(obj) = stable_preview.as_object_mut() {
            for volatile in [
                "current_status",
                "lifecycle_state",
                "done",
                "total",
                "current_pause_after_batch",
            ] {
                obj.remove(volatile);
            }
        }
        let preview_hash = digest_json(&stable_preview);
        let intent = ActionIntent {
            operation_id: op_id.clone(),
            kind: ActionKind::StoryExport.code().to_owned(),
            params_hash,
            preview_hash,
        };
        own(&state, &headers, &data.conversation_id, false, |session| {
            let now = Instant::now();
            session.actions.proposals.retain(|_, p| p.expires > now);
            if session.actions.proposals.len() >= MAX_PENDING_PROPOSALS {
                return Err(ActionError::status(StatusCode::TOO_MANY_REQUESTS));
            }
            session.actions.proposals.insert(
                proposal_id.clone(),
                PendingProposal {
                    conversation_id: data.conversation_id.clone(),
                    action: validated,
                    intent,
                    profile: None,
                    scope,
                    target_run_id: None,
                    story_export_token: Some(story_token),
                    glossary_digest: None,
                    scoped_edits: Vec::new(),
                    redraw_commit: None,
                    sfx_commit: None,
                    upscale_commit: None,
                    preview: preview.clone(),
                    expires: now + MAX_PROPOSAL_AGE,
                },
            );
            Ok(())
        })?;
        return Ok(Json(json!({
            "status": "ready",
            "proposal_id": proposal_id,
            "operation_id": op_id,
            "expires_seconds": MAX_PROPOSAL_AGE.as_secs(),
            "preview": preview,
        })));
    }

    let needs_scope_pin = matches!(
        validated.kind(),
        ActionKind::TranslatePage
            | ActionKind::TranslateFolder
            | ActionKind::ApplyVariant
            | ActionKind::BatchReplace
            | ActionKind::ApplyProofread
            | ActionKind::GlossaryChange
            | ActionKind::MemoryBindChapter
            | ActionKind::ApplyRedrawLayer
            | ActionKind::ApplySfxOutcome
            | ActionKind::ExportUpscaledPage
    );
    let pinned_scope = if needs_scope_pin { scope } else { None };

    // Build preview for Control or Mutate actions.
    let (
        preview,
        target_run_id,
        pinned_glossary_digest,
        scoped_edits,
        redraw_commit,
        sfx_commit,
        upscale_commit,
    ) = if let ValidatedAction::ApplyRedrawLayer(ref r_args) = validated {
        let sc = pinned_scope.as_ref().ok_or_else(|| {
            ActionError::with(
                StatusCode::PRECONDITION_FAILED,
                "Откройте область главы перед принятием слоя ретуши",
            )
        })?;
        let (pv, commit_payload) =
            own(&state, &headers, &data.conversation_id, false, |session| {
                redraw::prepare_apply_redraw_proposal(
                    &state,
                    session,
                    &sc.folder,
                    &sc.lang,
                    &sc.pages,
                    &r_args.job_id,
                    &r_args.variant_id,
                    &r_args.page,
                    r_args.expected_revision,
                    r_args.mask_version,
                    &r_args.reason,
                    &r_args.restore_strokes,
                )
            })?;
        (pv, None, None, Vec::new(), Some(commit_payload), None, None)
    } else if let ValidatedAction::ApplySfxOutcome(ref s_args) = validated {
        let sc = pinned_scope.as_ref().ok_or_else(|| {
            ActionError::with(
                StatusCode::PRECONDITION_FAILED,
                "Откройте область главы перед применением исхода SFX",
            )
        })?;
        let sfx_req = sfx::SfxPreviewRequest {
            conversation_id: data.conversation_id.clone(),
            page: s_args.page.clone(),
            expected_revision: s_args.expected_revision,
            outcome: s_args.outcome,
            rect: s_args.rect,
            sfx_id: s_args.sfx_id.clone(),
            candidate_id: s_args.candidate_id.clone(),
            background_layer_id: s_args.background_layer_id.clone(),
            background_job_id: s_args.background_job_id.clone(),
            background_variant_id: s_args.background_variant_id.clone(),
            source_original_text: s_args.source_original_text.clone(),
            text: s_args.text.clone(),
            pos: s_args.pos,
            angle: s_args.angle,
            scale: s_args.scale,
            font_size: s_args.font_size,
            font_family: s_args.font_family.clone(),
            fill_color: s_args.fill_color.clone(),
            stroke_color: s_args.stroke_color.clone(),
            stroke_width: s_args.stroke_width,
            linked_block_id: s_args.linked_block_id,
        };
        let (pv, commit_payload) =
            own(&state, &headers, &data.conversation_id, false, |session| {
                sfx::prepare_apply_sfx_proposal(
                    &state, session, &sc.folder, &sc.lang, &sc.pages, &sfx_req,
                )
            })?;
        (pv, None, None, Vec::new(), None, Some(commit_payload), None)
    } else if let ValidatedAction::ExportUpscaledPage(ref u_args) = validated {
        let sc = pinned_scope.as_ref().ok_or_else(|| {
            ActionError::with(
                StatusCode::PRECONDITION_FAILED,
                "Откройте область главы перед экспортом увеличенной страницы",
            )
        })?;
        let up_args = upscale::ExportUpscaleArgs {
            page: u_args.page.clone(),
            expected_revision: u_args.expected_revision,
            filename: u_args.filename.clone(),
            mode: u_args.mode,
            scale: u_args.scale,
            target_width: u_args.target_width,
            target_height: u_args.target_height,
            local_correction: u_args.local_correction,
            correction_strength: u_args.correction_strength,
            tile_size: u_args.tile_size,
            tile_overlap: u_args.tile_overlap,
        };
        let (pv, commit_payload) = upscale::prepare_export_upscale_proposal(
            &state, &sc.folder, &sc.lang, &sc.pages, &up_args,
        )?;
        (pv, None, None, Vec::new(), None, None, Some(commit_payload))
    } else {
        let (pv, trid, gd, se) = build_preview(
            &state,
            pinned_scope.as_ref(),
            pinned_profile.as_ref(),
            &validated,
        )?;
        (pv, trid, gd, se, None, None, None)
    };
    let proposal_id = super::chat::id().map_err(ActionError::status)?;
    let params_hash = digest_json(&json!({
        "action": validated,
        "scope_folder": pinned_scope.as_ref().map(|s| &s.folder),
        "scope_lang": pinned_scope.as_ref().map(|s| &s.lang),
        "scope_version": pinned_scope.as_ref().map(|s| &s.snapshot_version),
        "profile_model": pinned_profile.as_ref().map(|p| &p.model),
        "glossary_digest": pinned_glossary_digest,
    }));
    let mut stable_preview = preview.clone();
    if let Some(obj) = stable_preview.as_object_mut() {
        for volatile in [
            "current_status",
            "lifecycle_state",
            "done",
            "total",
            "current_pause_after_batch",
        ] {
            obj.remove(volatile);
        }
    }
    let preview_hash = digest_json(&stable_preview);
    let op_id = match data.operation_key.as_deref() {
        Some(k) => validate_operation_key(k)?,
        None => digest_json(&json!(["miko-action-v1", proposal_id, params_hash])),
    };
    let intent = ActionIntent {
        operation_id: op_id.clone(),
        kind: validated.kind().code().to_owned(),
        params_hash,
        preview_hash,
    };

    // If caller supplied an operation_key that already exists with different args, reject early (409).
    if data.operation_key.is_some() {
        let existing = state
            .db
            .operations
            .action_status(&intent)
            .map_err(|e| match e {
                miko_core::storage::StorageError::Conflict => ActionError::with(
                    StatusCode::CONFLICT,
                    "Ключ операции уже использован с другими аргументами",
                ),
                _ => ActionError::status(StatusCode::SERVICE_UNAVAILABLE),
            })?;
        if existing.state != ActionState::Absent {
            let parsed_res: Value = serde_json::from_str(&existing.result).unwrap_or(Value::Null);
            return Ok(Json(json!({
                "status": existing.state,
                "operation_id": op_id,
                "replayed": true,
                "result": parsed_res,
                "preview": preview,
            })));
        }
    }

    own(
        &state,
        &headers,
        &data.conversation_id,
        needs_profile,
        |session| {
            let now = Instant::now();
            session.actions.proposals.retain(|_, p| p.expires > now);
            if session.actions.proposals.len() >= MAX_PENDING_PROPOSALS {
                return Err(ActionError::status(StatusCode::TOO_MANY_REQUESTS));
            }
            session.actions.proposals.insert(
                proposal_id.clone(),
                PendingProposal {
                    conversation_id: data.conversation_id.clone(),
                    action: validated,
                    intent,
                    profile: pinned_profile,
                    scope: pinned_scope,
                    target_run_id,
                    story_export_token: None,
                    glossary_digest: pinned_glossary_digest,
                    scoped_edits,
                    redraw_commit,
                    sfx_commit,
                    upscale_commit,
                    preview: preview.clone(),
                    expires: now + MAX_PROPOSAL_AGE,
                },
            );
            Ok(())
        },
    )?;

    Ok(Json(json!({
        "status": "ready",
        "proposal_id": proposal_id,
        "operation_id": op_id,
        "expires_seconds": MAX_PROPOSAL_AGE.as_secs(),
        "preview": preview,
    })))
}

type PreviewBundle = (Value, Option<String>, Option<String>, Vec<ScopedBlockEdit>);

fn build_preview(
    state: &AppState,
    scope: Option<&AuthorizedChapter>,
    profile: Option<&Profile>,
    action: &ValidatedAction,
) -> Result<PreviewBundle> {
    match action {
        ValidatedAction::FolderPause(args)
        | ValidatedAction::FolderResume(args)
        | ValidatedAction::FolderStop(args) => {
            let st = read::read_status(state);
            let live_run = st["run_id"].as_str().unwrap_or("");
            if live_run != args.run_id {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Целевой запуск устарел или не найден",
                ));
            }
            if matches!(action, ValidatedAction::FolderResume(_))
                && st["status"].as_str() == Some("stopped")
            {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Задание остановлено. Для продолжения нужен новый запуск",
                ));
            }
            let preview = json!({
                "action": action.kind().code(),
                "category": "control",
                "title": action.kind().title(),
                "target_run_id": args.run_id,
                "current_status": st["status"],
                "lifecycle_state": st["lifecycle_state"],
                "done": st["done"],
                "total": st["total"],
                "write_bounds": "Файлы главы не перезаписываются; меняется только состояние указанного запуска",
            });
            Ok((preview, Some(args.run_id.clone()), None, Vec::new()))
        }
        ValidatedAction::FolderPauseAfterBatch(args) => {
            let st = read::read_status(state);
            let live_run = st["run_id"].as_str().unwrap_or("");
            if live_run != args.run_id {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Целевой запуск устарел или не найден",
                ));
            }
            let preview = json!({
                "action": "folder_pause_after_batch",
                "category": "control",
                "title": ActionKind::FolderPauseAfterBatch.title(),
                "target_run_id": args.run_id,
                "desired_enabled": args.enabled,
                "current_pause_after_batch": st["pause_after_batch"],
                "current_status": st["status"],
                "write_bounds": "Устанавливает явное состояние паузы после текущей пачки для указанного запуска",
            });
            Ok((preview, Some(args.run_id.clone()), None, Vec::new()))
        }
        ValidatedAction::TranslatePage(args) => {
            let sc = scope.ok_or_else(|| {
                ActionError::with(
                    StatusCode::PRECONDITION_FAILED,
                    "Откройте область главы для перевода страницы",
                )
            })?;
            if !sc.pages.is_empty() && !sc.pages.iter().any(|p| p == &args.page) {
                return Err(ActionError::with(
                    StatusCode::FORBIDDEN,
                    "Страница вне разрешённой области главы",
                ));
            }
            let prof = profile.ok_or_else(|| {
                ActionError::with(StatusCode::CONFLICT, "Не выбрана локальная GGUF-модель")
            })?;
            let snap = snapshot::read(state, &sc.folder, &sc.lang).map_err(ActionError::status)?;
            if snap.version != sc.snapshot_version {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Снимок главы устарел. Перечитайте область",
                ));
            }
            let page = snap
                .pages
                .iter()
                .find(|p| p.name == args.page)
                .ok_or_else(|| ActionError::with(StatusCode::NOT_FOUND, "Страница не найдена"))?;
            if page.revision != args.expected_revision {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Ревизия страницы изменилась. Обновите снимок",
                ));
            }
            let src_dir = folder_job::unwrap_source_folder(Path::new(&sc.folder));
            let out_dir = folder_job::output_dir_for_folder(&src_dir, &sc.lang);
            let out_label = out_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("output");
            let preview = json!({
                "action": "translate_page",
                "category": "mutate",
                "title": ActionKind::TranslatePage.title(),
                "chapter": sc.chapter,
                "target_lang": sc.lang,
                "page": args.page,
                "expected_revision": args.expected_revision,
                "snapshot_version": sc.snapshot_version,
                "model": format!("llamacpp::{}", prof.model),
                "policy": "local_only",
                "force_retranslate": args.force_retranslate,
                "destination": format!("{out_label}/{}", args.page),
                "write_bounds": {
                    "max_pages": 1,
                    "files": [args.page, ".translation_state.json"],
                    "local_only_locked": true,
                },
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::TranslateFolder(args) => {
            let sc = scope.ok_or_else(|| {
                ActionError::with(
                    StatusCode::PRECONDITION_FAILED,
                    "Откройте область главы для запуска перевода",
                )
            })?;
            let prof = profile.ok_or_else(|| {
                ActionError::with(StatusCode::CONFLICT, "Не выбрана локальная GGUF-модель")
            })?;
            if let Some(ref sel) = args.selected_files {
                if !sc.pages.is_empty() && !sel.iter().all(|f| sc.pages.iter().any(|p| p == f)) {
                    return Err(ActionError::with(
                        StatusCode::FORBIDDEN,
                        "Выбранные страницы выходят за пределы открытой области",
                    ));
                }
            }
            let snap = snapshot::read(state, &sc.folder, &sc.lang).map_err(ActionError::status)?;
            if snap.version != sc.snapshot_version {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Снимок главы устарел. Перечитайте область",
                ));
            }
            let effective_files: Option<Vec<String>> = args.selected_files.clone().or_else(|| {
                (!sc.pages.is_empty() && sc.pages.len() < snap.pages.len())
                    .then(|| sc.pages.clone())
            });
            let plan = folder_job::plan_folder_run(
                state,
                &sc.folder,
                &sc.lang,
                effective_files.as_deref(),
                args.skip_existing,
                args.force_retranslate,
            )
            .map_err(|(code, msg)| ActionError::with(code, msg))?;
            let preview = json!({
                "action": "translate_folder",
                "category": "mutate",
                "title": ActionKind::TranslateFolder.title(),
                "chapter": sc.chapter,
                "target_lang": plan.target_lang,
                "snapshot_version": sc.snapshot_version,
                "model": format!("llamacpp::{}", prof.model),
                "policy": "local_only",
                "total_images": plan.total_images,
                "already_translated": plan.already_translated,
                "remaining_images": plan.remaining_images,
                "batch_pages": plan.batch_pages,
                "skip_existing": args.skip_existing,
                "force_retranslate": args.force_retranslate,
                "destination": plan.output_dir_name,
                "write_bounds": {
                    "max_pages": plan.total_images,
                    "planned_files": plan.planned_files,
                    "local_only_locked": true,
                },
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::ApplyVariant(args) => {
            let sc = scope.ok_or_else(|| {
                ActionError::with(
                    StatusCode::PRECONDITION_FAILED,
                    "Откройте область главы перед применением варианта",
                )
            })?;
            if !sc.pages.is_empty() && !sc.pages.iter().any(|p| p == &args.page) {
                return Err(ActionError::with(
                    StatusCode::FORBIDDEN,
                    "Страница выходит за пределы открытой области",
                ));
            }
            let cfg = state
                .config
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let (src_dir, out_dir) = chapter_book::paths(state, &sc.folder, &sc.lang)
                .map_err(|(code, _)| ActionError::with(code, "Глава недоступна"))?;
            let cur_digest = translation::glossary_digest(state, &cfg, Some(&src_dir));
            if let Some(ref exp_dig) = args.expected_glossary_digest {
                if exp_dig != &cur_digest {
                    return Err(ActionError::with(
                        StatusCode::CONFLICT,
                        "Словарь изменился. Пересчитайте предпросмотр",
                    ));
                }
            }
            let page_path = src_dir.join(&args.page);
            let dest_path = out_dir.join(&args.page);
            let live_rev =
                store::edit_snapshot(&page_path, &dest_path, Some(args.expected_revision))
                    .map_err(|e| {
                        let code = if e.starts_with("Конфликт") {
                            StatusCode::CONFLICT
                        } else {
                            StatusCode::BAD_REQUEST
                        };
                        ActionError::with(
                            code,
                            "Ревизия страницы изменилась. Обновите предпросмотр",
                        )
                    })?;
            let manifest = store::read(&out_dir)
                .map_err(|_| ActionError::with(StatusCode::CONFLICT, "Манифест недоступен"))?;
            let blocks: Vec<miko_core::TextBlock> =
                serde_json::from_value(manifest["pages"][&args.page]["blocks"].clone())
                    .map_err(|_| ActionError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
            let blk = blocks
                .iter()
                .find(|b| b.id == args.block_id && !b.is_deleted)
                .ok_or_else(|| {
                    ActionError::with(StatusCode::NOT_FOUND, "Реплика не найдена на странице")
                })?;
            let eff_gloss = translation::glossary(state, &cfg, Some(&src_dir), &[]);
            let ambiguous = miko_translator::detect_ambiguous_names(&eff_gloss, &blocks);
            let preview = json!({
                "action": "apply_variant",
                "category": "mutate",
                "title": ActionKind::ApplyVariant.title(),
                "chapter": sc.chapter,
                "target_lang": sc.lang,
                "page": args.page,
                "block_id": args.block_id,
                "expected_revision": live_rev,
                "original_text": blk.original_text,
                "before_text": blk.translated_text,
                "after_text": args.text,
                "mode": args.mode,
                "glossary_digest": cur_digest,
                "ambiguous_names": ambiguous,
            });
            Ok((preview, None, Some(cur_digest), Vec::new()))
        }
        ValidatedAction::BatchReplace(args) => {
            let sc = scope.ok_or_else(|| {
                ActionError::with(
                    StatusCode::PRECONDITION_FAILED,
                    "Откройте область главы перед пакетной заменой",
                )
            })?;
            let cfg = state
                .config
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let (src_dir, _) = chapter_book::paths(state, &sc.folder, &sc.lang)
                .map_err(|(code, _)| ActionError::with(code, "Глава недоступна"))?;
            let cur_digest = translation::glossary_digest(state, &cfg, Some(&src_dir));
            if let Some(ref exp_dig) = args.expected_glossary_digest {
                if exp_dig != &cur_digest {
                    return Err(ActionError::with(
                        StatusCode::CONFLICT,
                        "Словарь изменился. Пересчитайте предпросмотр",
                    ));
                }
            }
            let exclude_set: HashSet<String> = args.exclude_keys.iter().cloned().collect();
            let rep_preview = chapter_book::preview_replace_scoped(
                state,
                &sc.folder,
                &sc.lang,
                &sc.pages,
                &args.find_text,
                &args.replace_text,
                args.match_case,
                &args.search_in,
                &exclude_set,
            )
            .map_err(|(code, _)| {
                ActionError::with(code, "Не удалось построить предпросмотр пакетной замены")
            })?;
            let live_pid = rep_preview["preview_id"].as_str().unwrap_or("");
            if let Some(ref exp_pid) = args.expected_preview_id {
                if exp_pid != live_pid {
                    return Err(ActionError::with(
                        StatusCode::CONFLICT,
                        "Список совпадений устарел. Обновите предпросмотр",
                    ));
                }
            }
            let active_arr = rep_preview["active_matches"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            if active_arr.is_empty() {
                return Err(ActionError::with(
                    StatusCode::BAD_REQUEST,
                    "Нет активных совпадений для замены после учёта исключений",
                ));
            }
            let mut edits = Vec::with_capacity(active_arr.len());
            for item in &active_arr {
                edits.push(ScopedBlockEdit {
                    page: item["page"].as_str().unwrap_or("").to_string(),
                    block_id: item["block_id"].as_i64().unwrap_or(0),
                    expected_revision: item["revision"].as_u64().unwrap_or(0),
                    before_text: item["before"].as_str().unwrap_or("").to_string(),
                    after_text: item["after"].as_str().unwrap_or("").to_string(),
                    is_original: item["field"].as_str() == Some("original"),
                });
            }
            let preview = json!({
                "action": "batch_replace",
                "category": "mutate",
                "title": ActionKind::BatchReplace.title(),
                "chapter": sc.chapter,
                "target_lang": sc.lang,
                "find_text": args.find_text,
                "replace_text": args.replace_text,
                "search_in": args.search_in,
                "preview_id": live_pid,
                "total_matches": rep_preview["total_matches"],
                "active_matches_count": rep_preview["active_matches_count"],
                "excluded_matches_count": rep_preview["excluded_matches_count"],
                "active_matches": rep_preview["active_matches"],
                "excluded_matches": rep_preview["excluded_matches"],
                "affected_pages": rep_preview["affected_pages"],
                "glossary_digest": cur_digest,
                "ambiguous_names": rep_preview["ambiguous_names"],
            });
            Ok((preview, None, Some(cur_digest), edits))
        }
        ValidatedAction::ApplyProofread(args) => {
            let sc = scope.ok_or_else(|| {
                ActionError::with(
                    StatusCode::PRECONDITION_FAILED,
                    "Откройте область главы перед применением вычитки",
                )
            })?;
            let cfg = state
                .config
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let (src_dir, _) = chapter_book::paths(state, &sc.folder, &sc.lang)
                .map_err(|(code, _)| ActionError::with(code, "Глава недоступна"))?;
            let cur_digest = translation::glossary_digest(state, &cfg, Some(&src_dir));
            if let Some(ref exp_dig) = args.expected_glossary_digest {
                if exp_dig != &cur_digest {
                    return Err(ActionError::with(
                        StatusCode::CONFLICT,
                        "Словарь изменился. Пересчитайте предпросмотр",
                    ));
                }
            }
            let exclude_set: HashSet<String> = args.exclude_keys.iter().cloned().collect();
            let mut edits = Vec::new();
            let mut excluded = Vec::new();
            for item in &args.edits {
                if !sc.pages.is_empty() && !sc.pages.iter().any(|p| p == &item.page) {
                    return Err(ActionError::with(
                        StatusCode::FORBIDDEN,
                        "Правка выходит за пределы открытой области",
                    ));
                }
                let key = format!("{}#{}", item.page, item.block_id);
                if exclude_set.contains(&key) {
                    excluded.push(key);
                    continue;
                }
                edits.push(ScopedBlockEdit {
                    page: item.page.clone(),
                    block_id: item.block_id,
                    expected_revision: item.expected_revision,
                    before_text: item.before_text.clone(),
                    after_text: item.after_text.clone(),
                    is_original: false,
                });
            }
            if edits.is_empty() {
                return Err(ActionError::with(
                    StatusCode::BAD_REQUEST,
                    "Все предложенные правки вычитки исключены",
                ));
            }
            let (live_pid, revs) =
                chapter_book::compute_edits_preview_id(state, &sc.folder, &sc.lang, &edits)
                    .map_err(|(code, _)| {
                        ActionError::with(code, "Список правок вычитки устарел. Повторите вычитку")
                    })?;
            if let Some(ref exp_pid) = args.expected_preview_id {
                if exp_pid != &live_pid {
                    return Err(ActionError::with(
                        StatusCode::CONFLICT,
                        "Список правок вычитки устарел. Обновите предпросмотр",
                    ));
                }
            }
            let affected_pages: Vec<Value> = revs
                .iter()
                .map(|(p, r)| json!({"page": p, "expected_revision": r}))
                .collect();
            let preview = json!({
                "action": "apply_proofread",
                "category": "mutate",
                "title": ActionKind::ApplyProofread.title(),
                "chapter": sc.chapter,
                "target_lang": sc.lang,
                "preview_id": live_pid,
                "active_edits_count": edits.len(),
                "excluded_keys": excluded,
                "edits": edits,
                "affected_pages": affected_pages,
                "glossary_digest": cur_digest,
            });
            Ok((preview, None, Some(cur_digest), edits))
        }
        ValidatedAction::GlossaryChange(args) => {
            let folder_opt = scope.map(|s| Path::new(s.folder.as_str()));
            let plan =
                editorial::compute_glossary_diff(state, folder_opt, &args.scope, &args.changes)?;
            if let Some(ref exp_dig) = args.expected_glossary_digest {
                if exp_dig != &plan.current_digest {
                    return Err(ActionError::with(
                        StatusCode::CONFLICT,
                        "Словарь изменился. Пересчитайте предпросмотр",
                    ));
                }
            }
            let mut preview = plan.preview;
            preview["title"] = json!(ActionKind::GlossaryChange.title());
            preview["is_rollback"] = json!(args.is_rollback);
            Ok((preview, None, Some(plan.current_digest), Vec::new()))
        }
        ValidatedAction::MemoryCreateSeries(args) => {
            let preview = json!({
                "action": "memory_create_series",
                "title": ActionKind::MemoryCreateSeries.title(),
                "series_title": args.title.trim(),
                "notes": args.notes.trim(),
                "auto_merge": false,
                "backup_notice": memory::BACKUP_FATE_NOTICE,
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::MemoryBindChapter(args) => {
            let folder = args
                .folder_path
                .clone()
                .or_else(|| scope.map(|s| s.folder.clone()))
                .ok_or_else(|| {
                    ActionError::with(
                        StatusCode::PRECONDITION_FAILED,
                        "Укажите папку главы или откройте область главы",
                    )
                })?;
            let lang = args
                .target_lang
                .clone()
                .or_else(|| scope.map(|s| s.lang.clone()))
                .unwrap_or_else(|| "ru".into());
            let preview = json!({
                "action": "memory_bind_chapter",
                "title": ActionKind::MemoryBindChapter.title(),
                "series_id": args.series_id,
                "binding_id": args.binding_id,
                "order_index": args.order_index,
                "chapter_title": args.title,
                "target_lang": lang,
                "is_rebind_or_reorder": args.binding_id.is_some(),
                "has_folder": !folder.trim().is_empty(),
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::MemoryUnbindChapter(args) => {
            let preview = json!({
                "action": "memory_unbind_chapter",
                "title": ActionKind::MemoryUnbindChapter.title(),
                "series_id": args.series_id,
                "binding_id": args.binding_id,
                "effect": "Зависимые извлечённые факты станут stale, ручные заметки перейдут в needs_review. Файлы главы не удаляются.",
                "backup_notice": memory::BACKUP_FATE_NOTICE,
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::MemoryUpsertFact(args) => {
            let preview = json!({
                "action": "memory_upsert_fact",
                "title": ActionKind::MemoryUpsertFact.title(),
                "series_id": args.series_id,
                "fact_id": args.id,
                "kind": args.kind,
                "entity_key": args.entity_key,
                "subject": args.subject,
                "value": args.value,
                "origin": args.origin,
                "confirmed": args.confirmed,
                "sources_count": args.sources.len(),
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::MemoryRebuild(args) => {
            let preview = json!({
                "action": "memory_rebuild",
                "title": ActionKind::MemoryRebuild.title(),
                "series_id": args.series_id,
                "effect": "Перепроверит привязанные главы, пометит устаревшие факты, сохранит ручные заметки на проверку и обновит индексы.",
                "backup_notice": memory::BACKUP_FATE_NOTICE,
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::MemoryExportFile(args) => {
            let (content, count) =
                memory::build_export_payload(state, &args.series_id, &args.format)?;
            let preview = json!({
                "action": "memory_export_file",
                "title": ActionKind::MemoryExportFile.title(),
                "series_id": args.series_id,
                "format": args.format,
                "facts_count": count,
                "bytes": content.len(),
                "destination": ".miko/memory_exports/",
                "backup_notice": memory::BACKUP_FATE_NOTICE,
            });
            Ok((preview, None, None, Vec::new()))
        }
        ValidatedAction::MemoryClear(args) => {
            let preview = json!({
                "action": "memory_clear",
                "title": ActionKind::MemoryClear.title(),
                "series_id": args.series_id,
                "delete_series": args.delete_series,
                "pages_untouched": true,
                "backup_notice": memory::BACKUP_FATE_NOTICE,
            });
            Ok((preview, None, None, Vec::new()))
        }
        _ => Err(ActionError::status(StatusCode::BAD_REQUEST)),
    }
}

pub(crate) async fn confirm(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: ConfirmRequest = parse_body(&body)?;
    if !state.actions_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Действия ассистента отключены (режим только чтения)",
        ));
    }

    let pending = own(&state, &headers, &data.conversation_id, false, |session| {
        let p = session
            .actions
            .proposals
            .remove(&data.proposal_id)
            .ok_or_else(|| {
                ActionError::with(
                    StatusCode::NOT_FOUND,
                    "Подтверждение не найдено или уже использовано",
                )
            })?;
        if p.expires <= Instant::now() || p.conversation_id != data.conversation_id {
            return Err(ActionError::with(
                StatusCode::GONE,
                "Срок действия подтверждения истёк",
            ));
        }
        Ok(p)
    })?;

    // Unified StoryExport confirmation delegates to MA-04 export handler.
    if let Some(story_token) = pending.story_export_token {
        let req_json = json!({
            "conversation_id": data.conversation_id,
            "token": story_token,
        });
        let res = super::story::export(State(state), headers, Bytes::from(req_json.to_string()))
            .await
            .map_err(|e| ActionError::with(e.0, e.1))?
            .0;
        return Ok(Json(json!({
            "status": "done",
            "action": "story_export",
            "operation_id": pending.intent.operation_id,
            "result": res,
        })));
    }

    if pending.action.kind().is_editorial() && !state.editorial_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редакторские предложения отключены",
        ));
    }
    if pending.action.kind().is_redraw() && !state.layers_editor_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв AI Redraw отключён (--no-ai-layers)",
        ));
    }
    if pending.action.kind().is_smart() && !state.smart_redraw_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Функции Smart / SFX / Увеличение (MA-12) отключены (--no-ai-smart)",
        ));
    }

    // Re-verify profile, glossary digest & chapter snapshot at execution time before claiming ledger key.
    if let Some(ref expected_prof) = pending.profile {
        if selection(&state).as_ref() != Ok(expected_prof) {
            return Err(ActionError::with(
                StatusCode::CONFLICT,
                "Профиль локальной модели изменился. Создайте новый предпросмотр",
            ));
        }
    }
    if let Some(ref expected_gloss) = pending.glossary_digest {
        let cfg = state
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let folder_opt = pending.scope.as_ref().map(|s| Path::new(s.folder.as_str()));
        let live_gloss = translation::glossary_digest(&state, &cfg, folder_opt);
        if &live_gloss != expected_gloss {
            return Err(ActionError::with(
                StatusCode::CONFLICT,
                "Словарь изменился после предпросмотра. Пересчитайте предпросмотр",
            ));
        }
    }
    if let Some(ref sc) = pending.scope {
        let current_scope = own(&state, &headers, &data.conversation_id, false, |s| {
            Ok(resolve_authorized_chapter(s))
        })?;
        let is_per_page_verified = pending.action.kind().is_editorial()
            || pending.action.kind().is_redraw()
            || pending.action.kind().is_smart();
        if is_per_page_verified {
            if current_scope.as_ref().map(|c| (&c.folder, &c.lang)) != Some((&sc.folder, &sc.lang))
            {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Область главы изменилась после предпросмотра",
                ));
            }
        } else {
            if current_scope
                .as_ref()
                .map(|c| (&c.folder, &c.lang, &c.snapshot_version))
                != Some((&sc.folder, &sc.lang, &sc.snapshot_version))
            {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Область главы изменилась после предпросмотра",
                ));
            }
            let st_check = state.clone();
            let f = sc.folder.clone();
            let l = sc.lang.clone();
            let expected_v = sc.snapshot_version.clone();
            let live_ok = tokio::task::spawn_blocking(move || {
                snapshot::read(&st_check, &f, &l).is_ok_and(|s| s.version == expected_v)
            })
            .await
            .unwrap_or(false);
            if !live_ok {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Исходники или манифест главы изменились. Перечитайте область",
                ));
            }
        }
    }

    let mut intent = pending.intent.clone();
    if let Some(ref caller_key) = data.operation_key {
        intent.operation_id = validate_operation_key(caller_key)?;
    }

    // Atomically claim the operation key in FULL-WAL ledger BEFORE any side effect.
    let claimed = state
        .db
        .operations
        .begin_action(&intent)
        .map_err(|e| match e {
            miko_core::storage::StorageError::Conflict => ActionError::with(
                StatusCode::CONFLICT,
                "Ключ операции уже использован с другими параметрами",
            ),
            _ => ActionError::with(
                StatusCode::SERVICE_UNAVAILABLE,
                "Не удалось зафиксировать намерение в журнале операций",
            ),
        })?;

    if !claimed.claimed {
        let res_val: Value = serde_json::from_str(&claimed.result).unwrap_or(Value::Null);
        return Ok(Json(json!({
            "status": claimed.state,
            "action": intent.kind,
            "operation_id": intent.operation_id,
            "replayed": true,
            "result": res_val,
        })));
    }

    // Execute the single authorized action via shared internal services.
    let exec_result: Result<Value> = match &pending.action {
        ValidatedAction::FolderPause(args) => folder_job::control_folder_run(
            &state,
            Some(&args.run_id),
            FolderControlCmd::SetPaused(true),
        )
        .map_err(|(code, msg)| ActionError::with(code, msg)),
        ValidatedAction::FolderResume(args) => folder_job::control_folder_run(
            &state,
            Some(&args.run_id),
            FolderControlCmd::SetPaused(false),
        )
        .map_err(|(code, msg)| ActionError::with(code, msg)),
        ValidatedAction::FolderPauseAfterBatch(args) => folder_job::control_folder_run(
            &state,
            Some(&args.run_id),
            FolderControlCmd::SetPauseAfterBatch(args.enabled),
        )
        .map_err(|(code, msg)| ActionError::with(code, msg)),
        ValidatedAction::FolderStop(args) => {
            folder_job::control_folder_run(&state, Some(&args.run_id), FolderControlCmd::Stop)
                .map_err(|(code, msg)| ActionError::with(code, msg))
        }
        ValidatedAction::TranslateFolder(args) => {
            let sc = pending
                .scope
                .as_ref()
                .ok_or_else(|| ActionError::status(StatusCode::PRECONDITION_FAILED))?;
            let prof = pending
                .profile
                .as_ref()
                .ok_or_else(|| ActionError::status(StatusCode::CONFLICT))?;
            let pinned = format!("llamacpp::{}", prof.model);
            let planned_files: Option<Vec<String>> = pending.preview["write_bounds"]
                ["planned_files"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(str::to_owned))
                        .collect()
                });
            let payload = TranslateFolderPayload {
                recovery_id: None,
                source: Default::default(),
                folder_path: sc.folder.clone(),
                target_lang: Some(sc.lang.clone()),
                model: Some(pinned.clone()),
                ollama_model: Some(pinned.clone()),
                selected_files: planned_files,
                skip_existing: Some(args.skip_existing),
                force_retranslate: Some(args.force_retranslate),
                detect_free_text: None,
                text_filter_mode: None,
                skip_sfx: None,
                skip_sighs: None,
                min_text_length: None,
                uppercase: None,
                min_font_size: None,
                max_font_size: None,
                overflow_mode: None,
                font_scale_pct: None,
                default_font: None,
                batch_pages: None,
                anti_censorship_prompt: None,
                options: Default::default(),
                enforce_local_only: true,
                pinned_local_model: Some(pinned),
                use_series_memory: Some(args.use_series_memory),
                series_id: args.series_id.clone(),
            };
            folder_job::start_folder_job(state.clone(), payload).map_err(|(code, val)| {
                let _ = val;
                ActionError::with(code, "Не удалось запустить перевод главы")
            })
        }
        ValidatedAction::TranslatePage(args) => {
            let sc = pending
                .scope
                .as_ref()
                .ok_or_else(|| ActionError::status(StatusCode::PRECONDITION_FAILED))?;
            let prof = pending
                .profile
                .as_ref()
                .ok_or_else(|| ActionError::status(StatusCode::CONFLICT))?;
            let pinned = format!("llamacpp::{}", prof.model);
            let src_dir = folder_job::unwrap_source_folder(Path::new(&sc.folder));
            let src_path = src_dir.join(&args.page);
            let payload = TranslatePageFilePayload {
                source: Default::default(),
                options: Default::default(),
                source_path: Some(src_path.to_string_lossy().to_string()),
                file_path: None,
                source_dir: Some(src_dir.to_string_lossy().to_string()),
                expected_revision: Some(args.expected_revision),
                dest_path: None,
                target_lang: Some(sc.lang.clone()),
                model: Some(pinned.clone()),
                ollama_model: Some(pinned.clone()),
                uppercase: None,
                min_font_size: None,
                max_font_size: None,
                overflow_mode: None,
                detect_free_text: None,
                text_filter_mode: None,
                skip_sfx: None,
                skip_sighs: None,
                min_text_length: None,
                anti_censorship_prompt: None,
                force_retranslate: Some(args.force_retranslate),
                return_image: Some(false),
                image_format: Some("png".to_string()),
                enforce_local_only: true,
                pinned_local_model: Some(pinned),
            };
            studio::translate_page_file_inner(state.clone(), payload)
                .await
                .map(|val| {
                    json!({
                        "status": "done",
                        "page": args.page,
                        "version": val["version"],
                        "blocks_count": val["blocks"].as_array().map_or(0, Vec::len),
                    })
                })
                .map_err(|(code, _)| ActionError::with(code, "Не удалось перевести страницу"))
        }
        ValidatedAction::ApplyVariant(args) => {
            let sc = pending
                .scope
                .as_ref()
                .ok_or_else(|| ActionError::status(StatusCode::PRECONDITION_FAILED))?;
            let (src_dir, out_dir) = chapter_book::paths(&state, &sc.folder, &sc.lang)
                .map_err(|(code, _)| ActionError::with(code, "Глава недоступна"))?;
            studio::publish_single_block_edit(
                state.clone(),
                src_dir.join(&args.page),
                out_dir.join(&args.page),
                sc.lang.clone(),
                args.expected_revision,
                args.block_id,
                args.text.clone(),
                true,
            )
            .await
            .map_err(|(code, val)| {
                let msg = if code == StatusCode::CONFLICT {
                    "Ревизия страницы изменилась. Локальный ввод сохранён, обновите предпросмотр"
                } else {
                    "Не удалось применить выбранный вариант"
                };
                ActionError::data(code, msg, val)
            })
        }
        ValidatedAction::BatchReplace(_) => {
            let sc = pending
                .scope
                .as_ref()
                .ok_or_else(|| ActionError::status(StatusCode::PRECONDITION_FAILED))?;
            chapter_book::apply_scoped_edits(
                state.clone(),
                &sc.folder,
                &sc.lang,
                &sc.pages,
                &pending.scoped_edits,
                false,
            )
            .await
            .map_err(|(code, Json(val))| {
                let msg = if code == StatusCode::CONFLICT {
                    "Конфликт ревизий на всех выбранных страницах. Локальные правки сохранены"
                } else {
                    "Не удалось выполнить пакетную замену"
                };
                ActionError::data(code, msg, val)
            })
        }
        ValidatedAction::ApplyProofread(_) => {
            let sc = pending
                .scope
                .as_ref()
                .ok_or_else(|| ActionError::status(StatusCode::PRECONDITION_FAILED))?;
            chapter_book::apply_scoped_edits(
                state.clone(),
                &sc.folder,
                &sc.lang,
                &sc.pages,
                &pending.scoped_edits,
                true,
            )
            .await
            .map_err(|(code, Json(val))| {
                let msg = if code == StatusCode::CONFLICT {
                    "Конфликт ревизий на всех выбранных страницах вычитки. Локальные правки сохранены"
                } else {
                    "Не удалось применить правки вычитки"
                };
                ActionError::data(code, msg, val)
            })
        }
        ValidatedAction::GlossaryChange(args) => {
            let folder_opt = pending.scope.as_ref().map(|s| Path::new(s.folder.as_str()));
            let exp_digest = pending.glossary_digest.as_deref().unwrap_or("");
            editorial::apply_glossary_changes(
                &state,
                folder_opt,
                &args.scope,
                &args.changes,
                exp_digest,
            )
        }
        ValidatedAction::MemoryCreateSeries(args) => {
            memory::exec_create_series(&state, &args.title, &args.notes)
        }
        ValidatedAction::MemoryBindChapter(args) => {
            let folder = args
                .folder_path
                .clone()
                .or_else(|| pending.scope.as_ref().map(|s| s.folder.clone()))
                .ok_or_else(|| {
                    ActionError::with(StatusCode::PRECONDITION_FAILED, "Отсутствует папка главы")
                })?;
            let lang = args
                .target_lang
                .clone()
                .or_else(|| pending.scope.as_ref().map(|s| s.lang.clone()))
                .unwrap_or_else(|| "ru".into());
            memory::exec_bind_chapter(
                &state,
                &args.series_id,
                args.binding_id.as_deref(),
                args.order_index,
                args.title.as_deref(),
                &folder,
                &lang,
            )
        }
        ValidatedAction::MemoryUnbindChapter(args) => {
            memory::exec_unbind_chapter(&state, &args.series_id, &args.binding_id)
        }
        ValidatedAction::MemoryUpsertFact(args) => {
            let input = miko_core::storage::memory::UpsertFactInput {
                id: args.id.clone(),
                series_id: args.series_id.clone(),
                chapter_binding_id: args.chapter_binding_id.clone(),
                kind: args.kind.clone(),
                entity_key: args.entity_key.clone(),
                subject: args.subject.clone(),
                value: args.value.clone(),
                target_lang: args.target_lang.clone(),
                origin: args.origin.clone(),
                confirmed: args.confirmed,
                confidence: args.confidence,
                manual_note: args.manual_note.clone(),
                sources: args
                    .sources
                    .iter()
                    .map(|s| miko_core::storage::memory::MemorySourceInput {
                        chapter_binding_id: s.chapter_binding_id.clone(),
                        chapter_order: s.chapter_order,
                        page_name: s.page_name.clone(),
                        page_index: s.page_index,
                        page_revision: s.page_revision,
                        source_fingerprint: s.source_fingerprint.clone(),
                        block_id: s.block_id,
                        quote: s.quote.clone(),
                        evidence_type: s.evidence_type.clone(),
                        snapshot_version: s.snapshot_version.clone(),
                    })
                    .collect(),
            };
            memory::exec_upsert_fact(&state, &input)
        }
        ValidatedAction::MemoryRebuild(args) => {
            memory::exec_rebuild_memory(&state, &args.series_id)
        }
        ValidatedAction::MemoryExportFile(args) => {
            memory::exec_export_file(&state, &args.series_id, &args.format)
        }
        ValidatedAction::MemoryClear(args) => {
            memory::exec_clear_memory(&state, &args.series_id, args.delete_series)
        }
        ValidatedAction::ApplyRedrawLayer(args) => {
            let commit_payload = pending.redraw_commit.clone().ok_or_else(|| {
                ActionError::with(
                    StatusCode::CONFLICT,
                    "Данные выбранного варианта ретуши утрачены — повторите предпросмотр",
                )
            })?;
            redraw::commit_redraw_layer(state.clone(), commit_payload, args.reason.clone()).await
        }
        ValidatedAction::ApplySfxOutcome(_) => {
            let commit_payload = pending.sfx_commit.clone().ok_or_else(|| {
                ActionError::with(
                    StatusCode::CONFLICT,
                    "Данные исхода SFX утрачены — повторите предпросмотр",
                )
            })?;
            sfx::commit_sfx_outcome(state.clone(), commit_payload).await
        }
        ValidatedAction::ExportUpscaledPage(_) => {
            let commit_payload = pending.upscale_commit.clone().ok_or_else(|| {
                ActionError::with(
                    StatusCode::CONFLICT,
                    "Данные экспорта увеличения утрачены — повторите предпросмотр",
                )
            })?;
            upscale::commit_export_upscale(state.clone(), commit_payload).await
        }
        _ => Err(ActionError::status(StatusCode::BAD_REQUEST)),
    };

    let _ = pending.target_run_id;
    match exec_result {
        Ok(res) => {
            // Keep only tiny sanitized technical summary in the FULL ledger (no paths/text).
            let ledger_summary = sanitize_ledger_result(&intent.kind, &res);
            let ledger_str = serde_json::to_string(&ledger_summary).unwrap_or_else(|_| "{}".into());
            let _ = state
                .db
                .operations
                .finish_action(&intent, ActionState::Done, &ledger_str);
            let response_result = if pending.action.kind().is_editorial()
                || pending.action.kind().is_memory()
                || pending.action.kind().is_redraw()
                || pending.action.kind().is_smart()
            {
                res
            } else {
                ledger_summary
            };
            Ok(Json(json!({
                "status": "done",
                "action": intent.kind,
                "operation_id": intent.operation_id,
                "replayed": false,
                "result": response_result,
            })))
        }
        Err(err) => {
            let err_json = json!({"error_status": err.0.as_u16()}).to_string();
            let _ = state
                .db
                .operations
                .finish_action(&intent, ActionState::Failed, &err_json);
            Err(err)
        }
    }
}

fn sanitize_ledger_result(kind: &str, res: &Value) -> Value {
    match kind {
        "translate_folder" => json!({
            "status": res["status"],
            "run_id": res["run_id"],
            "total_images": res["total_images"],
            "already_translated": res["already_translated"],
            "remaining_images": res["remaining_images"],
            "target_lang": res["target_lang"],
            "local_only_locked": res["local_only_locked"],
        }),
        "translate_page" => json!({
            "status": res["status"],
            "page": res["page"],
            "version": res["version"],
            "blocks_count": res["blocks_count"],
        }),
        "apply_variant" => json!({
            "status": res["status"],
            "page": res["page"],
            "block_id": res["block_id"],
            "previous_revision": res["previous_revision"],
            "revision": res["revision"],
        }),
        "batch_replace" | "apply_proofread" => json!({
            "status": res["status"],
            "rerendered_pages_count": res["rerendered_pages_count"],
            "updated_blocks_count": res["updated_blocks_count"],
            "failed_pages_count": res["failed_pages"].as_array().map_or(0, Vec::len),
        }),
        "glossary_change" => json!({
            "status": res["status"],
            "scope": res["scope"],
            "applied_count": res["applied_count"],
            "glossary_digest": res["glossary_digest"],
            "total_entries": res["total_entries"],
        }),
        "apply_redraw_layer" => json!({
            "status": res["status"],
            "page": res["page"],
            "previous_revision": res["previous_revision"],
            "revision": res["revision"],
            "layer_id": res["layer_id"],
            "used_pinned_base": res["used_pinned_base"],
            "layers_applied": res["layers_applied"],
            "changed_outside_a": res["changed_outside_a"],
        }),
        "apply_sfx_outcome" => json!({
            "status": res["status"],
            "page": res["page"],
            "outcome": res["outcome"],
            "previous_revision": res["previous_revision"],
            "revision": res["revision"],
            "sfx_layers_count": res["sfx_layers_count"],
            "sfx_rendered_count": res["sfx_rendered_count"],
        }),
        "export_upscaled_page" => json!({
            "status": res["status"],
            "page": res["page"],
            "fixed_revision": res["fixed_revision"],
            "bytes": res["bytes"],
            "output_sha256": res["output_sha256"],
            "base_coords_modified": res["base_coords_modified"],
        }),
        _ => json!({
            "status": res["status"],
            "action": res["action"],
            "run_id": res["run_id"],
            "paused": res["paused"],
            "pause_after_batch": res["pause_after_batch"],
            "phase": res["phase"],
            "already_applied": res["already_applied"],
            "already_stopped": res["already_stopped"],
        }),
    }
}

pub(crate) async fn cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: CancelRequest = parse_body(&body)?;
    own(&state, &headers, &data.conversation_id, false, |session| {
        let existed = session
            .actions
            .proposals
            .remove(&data.proposal_id)
            .is_some();
        Ok(Json(json!({
            "cancelled": true,
            "existed": existed,
            "proposal_id": data.proposal_id,
        })))
    })
}

pub(crate) async fn status(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: StatusRequest = parse_body(&body)?;
    let pending_info = own(&state, &headers, &data.conversation_id, false, |session| {
        let now = Instant::now();
        session.actions.proposals.retain(|_, p| p.expires > now);
        let found = data
            .proposal_id
            .as_deref()
            .and_then(|pid| session.actions.proposals.get(pid))
            .map(|p| {
                json!({
                    "proposal_id": data.proposal_id,
                    "operation_id": p.intent.operation_id,
                    "action": p.intent.kind,
                    "pending": true,
                    "expires_in_secs": p.expires.saturating_duration_since(now).as_secs(),
                })
            });
        Ok(found)
    })?;
    let folder = read::read_status(&state);
    Ok(Json(json!({
        "proposal": pending_info,
        "operation_id": data.operation_id,
        "folder": folder,
        "actions_enabled": state.actions_enabled(),
    })))
}
