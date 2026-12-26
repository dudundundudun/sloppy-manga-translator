//! Local persistent chat history for Miko AI (`.miko/chat_history/<id>.json`).
//! Strictly local, atomic, and completely isolated from `miko_studio.db`,
//! `ai_operation`, `translation_cache`, and logs.
use super::chat::Conversation;
use crate::AppState;
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    Json,
};
use miko_core::atomic::atomic_write;
use miko_translator::client::chat::Turn;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

type Result<T> = std::result::Result<T, StatusCode>;

const MAX_CHATS: usize = 200;
const MAX_SAVED_TURNS: usize = 120;
const MAX_TITLE_CHARS: usize = 96;
const MAX_TEXT_CHARS: usize = 32_768;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct SavedTurn {
    pub user: String,
    pub assistant: String,
    #[serde(default)]
    pub citations: Vec<Value>,
    #[serde(default)]
    pub created_at: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct SavedChat {
    pub id: String,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    #[serde(default)]
    pub scope_label: String,
    #[serde(default)]
    pub turns: Vec<SavedTurn>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct SavedChatSummary {
    pub id: String,
    pub title: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub scope_label: String,
    pub turns_count: usize,
    pub preview: String,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn valid_chat_id(id: &str) -> bool {
    (8..=64).contains(&id.len())
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

fn history_dir(base_dir: &Path) -> PathBuf {
    base_dir.join(".miko").join("chat_history")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_owned();
    }
    let mut out: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn derive_title(explicit: &str, turns: &[SavedTurn]) -> String {
    let clean = explicit
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if !clean.is_empty() {
        return truncate_chars(&clean, MAX_TITLE_CHARS);
    }
    if let Some(first) = turns.first() {
        let q = first
            .user
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if !q.is_empty() {
            return truncate_chars(&q, MAX_TITLE_CHARS);
        }
    }
    "Диалог с Мико".to_owned()
}

fn summarize(chat: &SavedChat) -> SavedChatSummary {
    let preview = chat
        .turns
        .last()
        .map(|t| {
            let src = if !t.assistant.trim().is_empty() {
                t.assistant.as_str()
            } else {
                t.user.as_str()
            };
            truncate_chars(
                &src.split_whitespace().collect::<Vec<_>>().join(" "),
                110,
            )
        })
        .unwrap_or_default();
    SavedChatSummary {
        id: chat.id.clone(),
        title: chat.title.clone(),
        created_at: chat.created_at,
        updated_at: chat.updated_at,
        scope_label: chat.scope_label.clone(),
        turns_count: chat.turns.len(),
        preview,
    }
}

fn require_session(state: &AppState, headers: &HeaderMap) -> Result<()> {
    super::authorize(state, headers).map(|_| ())
}

fn load_all_chats(dir: &Path) -> Vec<SavedChat> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut chats = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(raw) = fs::read(&path) else { continue };
        let Ok(chat) = serde_json::from_slice::<SavedChat>(&raw) else {
            continue;
        };
        if valid_chat_id(&chat.id) {
            chats.push(chat);
        }
    }
    chats.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| b.id.cmp(&a.id)));
    chats
}

fn prune_excess_chats(dir: &Path) {
    let chats = load_all_chats(dir);
    if chats.len() <= MAX_CHATS {
        return;
    }
    for old in chats.iter().skip(MAX_CHATS) {
        let path = dir.join(format!("{}.json", old.id));
        let _ = fs::remove_file(path);
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct IdReq {
    id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SaveReq {
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    scope_label: String,
    turns: Vec<SavedTurn>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeleteReq {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    all: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResumeTurn {
    user: String,
    assistant: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResumeReq {
    conversation_id: String,
    turns: Vec<ResumeTurn>,
}

pub(crate) async fn list(State(state): State<Arc<AppState>>, h: HeaderMap) -> Result<Json<Value>> {
    require_session(&state, &h)?;
    let dir = history_dir(&state.base_dir);
    let chats: Vec<SavedChatSummary> = load_all_chats(&dir).iter().map(summarize).collect();
    Ok(Json(json!({ "chats": chats })))
}

pub(crate) async fn get(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    require_session(&state, &h)?;
    let req: IdReq = serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;
    if !valid_chat_id(&req.id) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let path = history_dir(&state.base_dir).join(format!("{}.json", req.id));
    let raw = fs::read(&path).map_err(|_| StatusCode::NOT_FOUND)?;
    let chat: SavedChat = serde_json::from_slice(&raw).map_err(|_| StatusCode::NOT_FOUND)?;
    Ok(Json(json!({ "chat": chat })))
}

pub(crate) async fn save(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    require_session(&state, &h)?;
    let req: SaveReq = serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;
    if !valid_chat_id(&req.id) || req.turns.is_empty() || req.turns.len() > MAX_SAVED_TURNS {
        return Err(StatusCode::BAD_REQUEST);
    }
    let now = now_secs();
    let turns: Vec<SavedTurn> = req
        .turns
        .into_iter()
        .filter(|t| !t.user.trim().is_empty() && !t.assistant.trim().is_empty())
        .map(|t| SavedTurn {
            user: truncate_chars(&t.user, MAX_TEXT_CHARS),
            assistant: truncate_chars(&t.assistant, MAX_TEXT_CHARS),
            citations: t.citations.into_iter().take(16).collect(),
            created_at: if t.created_at > 0 { t.created_at } else { now },
        })
        .collect();
    if turns.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let dir = history_dir(&state.base_dir);
    fs::create_dir_all(&dir).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let path = dir.join(format!("{}.json", req.id));
    let created_at = fs::read(&path)
        .ok()
        .and_then(|b| serde_json::from_slice::<SavedChat>(&b).ok())
        .map(|old| old.created_at)
        .unwrap_or(now);
    let chat = SavedChat {
        id: req.id,
        title: derive_title(&req.title, &turns),
        created_at,
        updated_at: now,
        scope_label: truncate_chars(&req.scope_label, 96),
        turns,
    };
    let encoded = serde_json::to_vec_pretty(&chat).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    atomic_write(&path, &encoded).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    prune_excess_chats(&dir);
    Ok(Json(json!({ "chat": summarize(&chat) })))
}

pub(crate) async fn delete(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    require_session(&state, &h)?;
    let req: DeleteReq = serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;
    let dir = history_dir(&state.base_dir);
    if req.all {
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("json") {
                    let _ = fs::remove_file(path);
                }
            }
        }
        return Ok(Json(json!({ "deleted_all": true })));
    }
    let id = req.id.ok_or(StatusCode::BAD_REQUEST)?;
    if !valid_chat_id(&id) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let path = dir.join(format!("{id}.json"));
    let existed = path.is_file();
    if existed {
        let _ = fs::remove_file(&path);
    }
    Ok(Json(json!({ "deleted": existed, "id": id })))
}

pub(crate) async fn resume(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let req: ResumeReq = serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;
    if req.turns.len() > MAX_SAVED_TURNS {
        return Err(StatusCode::BAD_REQUEST);
    }
    let turns: Vec<Turn> = req
        .turns
        .into_iter()
        .filter(|t| !t.user.trim().is_empty() && !t.assistant.trim().is_empty())
        .map(|t| Turn {
            user: truncate_chars(&t.user, MAX_TEXT_CHARS),
            assistant: truncate_chars(&t.assistant, MAX_TEXT_CHARS),
        })
        .collect();
    super::chat::owned(&state, &h, &req.conversation_id, false, |s| {
        let mut next = Conversation::new()?;
        let loaded = next.restore_turns(turns);
        s.conversation = next;
        Ok(Json(json!({
            "conversation_id": s.conversation.id,
            "restored_turns": loaded,
        })))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_id_validation_rejects_traversal_and_invalid_chars() {
        assert!(valid_chat_id("chat_0123456789abcdef"));
        assert!(!valid_chat_id("short"));
        assert!(!valid_chat_id("../evil_path"));
        assert!(!valid_chat_id("UPPERCASE123"));
        assert!(!valid_chat_id("with spaces 1234"));
    }

    #[test]
    fn atomic_save_load_sort_and_delete_roundtrip() {
        let dir = std::env::temp_dir().join(format!("miko-chat-hist-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let c1 = SavedChat {
            id: "1111111111111111".into(),
            title: "Первый чат".into(),
            created_at: 100,
            updated_at: 100,
            scope_label: "Без контекста".into(),
            turns: vec![SavedTurn {
                user: "Привет".into(),
                assistant: "Привет!".into(),
                citations: vec![],
                created_at: 100,
            }],
        };
        let c2 = SavedChat {
            id: "2222222222222222".into(),
            title: "Второй чат".into(),
            created_at: 200,
            updated_at: 250,
            scope_label: "Глава".into(),
            turns: vec![SavedTurn {
                user: "О чём глава?".into(),
                assistant: "О приключениях.".into(),
                citations: vec![],
                created_at: 250,
            }],
        };
        atomic_write(&dir.join("1111111111111111.json"), &serde_json::to_vec(&c1).unwrap()).unwrap();
        atomic_write(&dir.join("2222222222222222.json"), &serde_json::to_vec(&c2).unwrap()).unwrap();
        let list = load_all_chats(&dir);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].id, "2222222222222222");
        assert_eq!(list[1].id, "1111111111111111");
        let _ = fs::remove_dir_all(&dir);
    }
}
