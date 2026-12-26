//! The tab owns one short-lived conversation. Only the worker touches inference.
//! Slow/disconnected readers see a coalesced watch snapshot, never a token queue.
use super::{one, selection, valid, Profile, Session, TTL};
use crate::AppState;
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
use miko_translator::client::chat::{self, Budget, Failure, Turn, Update};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    convert::Infallible,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::watch;

type Result<T> = std::result::Result<T, StatusCode>;
const MAX_REQUESTS: usize = 512;
const MAX_TURNS: usize = 24;
const MAX_HISTORY: usize = 128 * 1024;

pub(super) fn id() -> Result<String> {
    let mut bytes = [0_u8; 16];
    getrandom::fill(&mut bytes).map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    Ok(hex::encode(bytes))
}
pub(super) fn parse<T: DeserializeOwned>(body: &Bytes) -> Result<T> {
    serde_json::from_slice(body).map_err(|_| StatusCode::BAD_REQUEST)
}

pub(super) struct Conversation {
    pub(super) reading: Option<Arc<super::reading::Binding>>,
    pub(super) id: String,
    history: Vec<Turn>,
    omitted: usize,
    used: HashSet<String>,
    active: Option<Arc<Job>>,
}

impl Conversation {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            id: id()?,
            reading: None,
            history: vec![],
            omitted: 0,
            used: HashSet::new(),
            active: None,
        })
    }
    pub(super) fn clear(&mut self) {
        self.reading = None;
        if let Some(job) = self.active.take() {
            job.cancel();
        }
        self.history.clear();
        self.used.clear();
        self.omitted = 0;
    }
    fn commit(&mut self, turn: Turn, drop_count: usize) {
        self.history.drain(..drop_count);
        self.omitted += drop_count;
        self.history.push(turn);
        while self.history.len() > MAX_TURNS
            || self
                .history
                .iter()
                .map(|t| t.user.len() + t.assistant.len())
                .sum::<usize>()
                > MAX_HISTORY
        {
            self.history.remove(0);
            self.omitted += 1;
        }
    }
    pub(super) fn restore_turns(&mut self, turns: Vec<Turn>) -> usize {
        self.history.clear();
        self.omitted = 0;
        for t in turns {
            self.commit(t, 0);
        }
        self.history.len()
    }
}
impl Drop for Conversation {
    fn drop(&mut self) {
        self.clear()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Queued,
    Loading,
    Running,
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
    citations: Vec<Value>,
    phase: Phase,
    seq: u64,
    text: String,
    offset: usize,
    budget: Option<Budget>,
    omitted: usize,
    error: Option<Failure>,
}
struct Job {
    reading: Option<Arc<super::reading::Binding>>,
    projected: std::sync::OnceLock<(usize, usize)>,
    conversation: String,
    request: String,
    id: String,
    input: String,
    profile: Profile,
    changes: watch::Sender<Progress>,
    stop: watch::Sender<bool>,
}
impl Job {
    fn new(conv: &Conversation, request: String, input: String, profile: Profile) -> Result<Self> {
        Ok(Self {
            id: id()?,
            request,
            reading: conv.reading.clone(),
            projected: std::sync::OnceLock::new(),
            conversation: conv.id.clone(),
            input,
            profile,
            changes: watch::channel(Progress {
                citations: vec![],
                phase: Phase::Queued,
                seq: 1,
                text: String::new(),
                offset: 0,
                budget: None,
                omitted: conv.omitted,
                error: None,
            })
            .0,
            stop: watch::channel(false).0,
        })
    }

    fn update(&self, update: Update<'_>) {
        self.changes.send_if_modified(|p| {
            if p.phase.terminal() || p.phase == Phase::Cancelling {
                return false;
            }
            p.offset = p.text.len();
            match update {
                Update::Loading => p.phase = Phase::Loading,
                Update::Budget(b) => {
                    p.phase = Phase::Running;
                    p.budget = Some(b);
                    p.omitted += b.dropped;
                }
                Update::Text(s) => p.text.push_str(s),
            }
            p.seq += 1;
            true
        });
    }
    fn cancel(&self) {
        self.changes.send_if_modified(|p| {
            if p.phase.terminal() || p.phase == Phase::Cancelling {
                return false;
            }
            self.stop.send_replace(true);
            p.phase = Phase::Cancelling;
            p.offset = p.text.len();
            p.seq += 1;
            true
        });
    }

    fn snapshot(&self, p: &Progress, full: bool) -> Value {
        let mut v = json!({
            "conversation_id":self.conversation,"request_id":self.request,"job_id":self.id,
            "seq":p.seq,"phase":p.phase,"terminal":p.phase.terminal(),
            "budget":p.budget,"omitted":p.omitted,"error":p.error,
        });
        if full {
            v["text"] = json!(p.text)
        } else {
            v["delta"] = json!(&p.text[p.offset..])
        }
        if let Some(grant) = &self.reading {
            v["snapshot_id"] = json!(grant.id);
            v["citations"] = json!(p.citations);
            if let Some((pages, fragments)) =
                self.projected.get().filter(|_| p.phase == Phase::Done)
            {
                v["source_pages"] = json!(pages);
                v["source_fragments"] = json!(fragments);
            }
        }
        v
    }
    async fn verify_output(&self, st: &Arc<AppState>) -> Result<()> {
        if let Some(grant) = &self.reading {
            if self.changes.borrow().phase == Phase::Done {
                grant.verify_async(st).await?;
            }
        }
        Ok(())
    }
    fn current(&self, state: &AppState, tab: &str) -> bool {
        state.chat_enabled()
            && state.config.read().is_ok_and(|cfg| {
                cfg.selected_model.strip_prefix("llamacpp::") == Some(&self.profile.model)
                    && cfg.local_num_ctx == self.profile.requested_context
                    && cfg.llamacpp_n_cpu_moe == self.profile.cpu_moe
                    && cfg.llamacpp_reserve_mib == self.profile.reserve_mib
            })
            && state.ai_sessions.tabs.lock().is_ok_and(|sessions| {
                sessions.get(tab).is_some_and(|s| {
                    s.expires > Instant::now()
                        && s.conversation
                            .active
                            .as_ref()
                            .is_some_and(|j| std::ptr::eq(self, j.as_ref()))
                })
            })
    }
    // Called under the session lock. This is the cancellation/commit boundary.
    fn finish(
        &self,
        conversation: &mut Conversation,
        result: std::result::Result<(String, Vec<Value>), Failure>,
    ) {
        self.changes.send_modify(|p| {
            if p.phase.terminal() {
                return;
            }
            p.offset = p.text.len();
            p.seq += 1;
            if p.phase == Phase::Cancelling && !matches!(result, Err(Failure::Unknown)) {
                p.phase = Phase::Cancelled;
                p.omitted = conversation.omitted;
                return;
            }
            match result {
                Ok((text, citations))
                    if !text.trim().is_empty()
                        && match &self.reading {
                            Some(grant) => grant.live() && !citations.is_empty(),
                            None => text == p.text && citations.is_empty(),
                        } =>
                {
                    if self.reading.is_some() {
                        p.text = text.clone();
                        p.citations = citations;
                        p.offset = 0;
                    }
                    let drop_count = p.budget.map_or(0, |b| b.dropped);
                    conversation.commit(
                        Turn {
                            user: self.input.clone(),
                            assistant: text,
                        },
                        drop_count,
                    );
                    p.phase = Phase::Done;
                }
                Err(Failure::Cancelled) => p.phase = Phase::Cancelled,
                other => {
                    p.phase = Phase::Failed;
                    p.error = Some(other.err().unwrap_or(Failure::Empty));
                }
            }
            // Once terminal, show the retained context, including byte/turn
            // eviction. A cancelled prompt never evicts a successful pair.
            p.omitted = conversation.omitted;
        });
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Start {
    snapshot_id: Option<String>,
    #[serde(default)]
    allow_partial: bool,
    conversation_id: String,
    request_id: String,
    text: String,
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
struct Reset {
    conversation_id: String,
}

pub(super) fn owned<T>(
    state: &AppState,
    h: &HeaderMap,
    conversation: &str,
    check_profile: bool,
    action: impl FnOnce(&mut Session) -> Result<T>,
) -> Result<T> {
    let pinned = super::authorize(state, h)?;
    if check_profile && pinned != selection(state) {
        return Err(StatusCode::CONFLICT);
    }
    let tab = one(h, super::TAB).ok_or(StatusCode::UNAUTHORIZED)?;
    let mut sessions = state
        .ai_sessions
        .tabs
        .lock()
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?;
    if !state.chat_enabled() {
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }
    let session = sessions
        .get_mut(tab)
        .filter(|s| valid(s, h))
        .ok_or(StatusCode::UNAUTHORIZED)?;
    if session.conversation.id != conversation {
        return Err(StatusCode::CONFLICT);
    }
    session.expires = Instant::now() + TTL;
    action(session)
}

pub(crate) async fn start(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    let data: Start = parse(&body)?;
    if data.request_id.len() != 32
        || !data.request_id.bytes().all(|b| b.is_ascii_hexdigit())
        || data.text.trim().is_empty()
        || data.text.contains('\0')
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    if data.text.len() > chat::INPUT_BYTES {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let reading = owned(&state, &h, &data.conversation_id, true, |session| {
        let grant = session.conversation.reading.as_ref();
        if grant.map(|g| &g.id) != data.snapshot_id.as_ref()
            || grant.is_none() && data.allow_partial
        {
            return Err(StatusCode::PRECONDITION_FAILED);
        }
        if grant.is_some_and(|g| g.partial() && !data.allow_partial) {
            return Err(StatusCode::UNPROCESSABLE_ENTITY);
        }
        Ok(grant.cloned())
    })?;
    if let Some(grant) = reading {
        grant.verify_async(&state).await?;
    }
    let tab = one(&h, super::TAB)
        .ok_or(StatusCode::UNAUTHORIZED)?
        .to_owned();
    let (job, history) = owned(&state, &h, &data.conversation_id, true, |session| {
        let profile = session
            .selection
            .as_ref()
            .map_err(|_| StatusCode::CONFLICT)?
            .clone();
        let conv = &mut session.conversation;
        if conv
            .reading
            .as_ref()
            .is_some_and(|g| !g.live() || !state.reading_enabled())
        {
            return Err(StatusCode::PRECONDITION_FAILED);
        }
        if let Some(existing) = &conv.active {
            if existing.request == data.request_id && existing.input == data.text {
                return Ok((existing.clone(), None));
            }
            if !existing.changes.borrow().phase.terminal() {
                return Err(StatusCode::CONFLICT);
            }
        }
        if conv.used.contains(&data.request_id) {
            return Err(StatusCode::CONFLICT);
        }
        if conv.used.len() >= MAX_REQUESTS {
            return Err(StatusCode::TOO_MANY_REQUESTS);
        }
        let job = Arc::new(Job::new(conv, data.request_id, data.text, profile)?);
        conv.used.insert(job.request.clone());
        conv.active = Some(job.clone());
        Ok((job, Some(conv.history.clone())))
    })?;
    let view = job.snapshot(&job.changes.borrow(), true);
    if let Some(history) = history {
        tokio::spawn(run(state, tab, job, history));
    }
    Ok((StatusCode::ACCEPTED, Json(view)).into_response())
}

async fn infer(
    state: &Arc<AppState>,
    tab: &str,
    job: &Job,
    history: &[Turn],
) -> std::result::Result<(String, Vec<Value>), Failure> {
    let p = &job.profile;
    let projection = job
        .reading
        .as_ref()
        .map(|r| r.project(&job.input, p.context))
        .transpose()?;
    if let Some(q) = &projection {
        let _ = job.projected.set(q.coverage());
    }
    let current = || async {
        if !job.current(state, tab) || selection(state).as_ref() != Ok(p) {
            return false;
        }
        if let Some(grant) = &job.reading {
            if grant.verify_async(state).await.is_err() {
                return false;
            }
        }
        job.current(state, tab)
    };
    let result = state
        .translator
        .stream_chat(
            chat::Profile {
                model: &p.model,
                context: p.context,
                cpu_moe: p.cpu_moe,
                reserve_mib: p.reserve_mib,
            },
            history,
            chat::Input {
                text: projection.as_ref().map_or(&job.input, |q| &q.payload),
                reading: projection.is_some(),
                story: false,
            },
            job.stop.subscribe(),
            current,
            |u| job.update(u),
        )
        .await;
    if matches!(result, Err(Failure::Unknown)) {
        return Err(Failure::Unknown);
    }
    if !current().await {
        return Err(if job.reading.is_some() {
            Failure::Stale
        } else {
            Failure::Profile
        });
    }
    let text = result?;
    match (&job.reading, projection) {
        (Some(grant), Some(q)) => grant.answer(&q, &text),
        _ => Ok((text, Vec::new())),
    }
}

async fn run(state: Arc<AppState>, tab: String, job: Arc<Job>, history: Vec<Turn>) {
    let result = infer(&state, &tab, &job, &history).await;
    let Ok(mut sessions) = state.ai_sessions.tabs.lock() else {
        return;
    };
    let Some(session) = sessions.get_mut(&tab) else {
        return;
    };
    let conv = &mut session.conversation;
    if conv.active.as_ref().is_some_and(|j| Arc::ptr_eq(j, &job)) {
        job.finish(conv, result);
    }
}

fn lookup(state: &AppState, h: &HeaderMap, address: &Address, stop: bool) -> Result<Arc<Job>> {
    owned(state, h, &address.conversation_id, !stop, |s| {
        let job = s
            .conversation
            .active
            .as_ref()
            .filter(|j| {
                j.request == address.request_id
                    && address.job_id.as_ref().is_none_or(|id| id == &j.id)
            })
            .ok_or(StatusCode::NOT_FOUND)?;
        if stop {
            if address.job_id.is_none() {
                return Err(StatusCode::BAD_REQUEST);
            }
            job.cancel();
        }
        Ok(job.clone())
    })
}

pub(crate) async fn status(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    checked_view(&state, &h, parse(&body)?, false).await
}
pub(crate) async fn cancel(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    checked_view(&state, &h, parse(&body)?, true).await
}

async fn checked_view(
    state: &Arc<AppState>,
    h: &HeaderMap,
    address: Address,
    stop: bool,
) -> Result<Json<Value>> {
    let job = lookup(state, h, &address, stop)?;
    // Freeze the visible state before awaiting I/O. A job finishing meanwhile
    // cannot replace a queued view with an unchecked answer.
    let (view, verify) = {
        let p = job.changes.borrow();
        (
            job.snapshot(&p, true),
            job.reading.is_some() && p.phase == Phase::Done,
        )
    };
    if verify {
        job.verify_output(state).await?;
        lookup(state, h, &address, false)?;
    }
    Ok(Json(view))
}
pub(crate) async fn reset(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let req: Reset = parse(&body)?;
    owned(&state, &h, &req.conversation_id, false, |s| {
        s.story.revoke();
        s.actions.revoke();
        s.vision.clear();
        s.qa.clear();
        s.redraw.clear();
        s.smart.clear();
        s.conversation = Conversation::new()?;
        Ok(Json(json!({"conversation_id":s.conversation.id})))
    })
}

pub(crate) async fn stream(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Response> {
    let req: Resume = parse(&body)?;
    let addr = Address {
        conversation_id: req.conversation_id,
        request_id: req.request_id,
        job_id: Some(req.job_id),
    };
    let job = lookup(&state, &h, &addr, false)?;
    if req.seq > job.changes.borrow().seq {
        return Err(StatusCode::CONFLICT);
    }
    let tab = one(&h, super::TAB)
        .ok_or(StatusCode::UNAUTHORIZED)?
        .to_owned();
    let rx = job.changes.subscribe();
    if job.changes.receiver_count() > 3 {
        return Err(StatusCode::TOO_MANY_REQUESTS);
    }
    let stream = futures_util::stream::unfold(
        (rx, req.seq, job, state, tab),
        |(mut rx, last, job, state, tab)| async move {
            loop {
                // Never hold watch or session guards over await or a slow socket.
                if !job.current(&state, &tab) {
                    return None;
                }
                let (seq, event, done) = {
                    let p = rx.borrow_and_update();
                    let event = if p.seq > last {
                        Event::default().json_data(job.snapshot(&p, false)).ok()
                    } else {
                        None
                    };
                    (p.seq, event, p.phase.terminal())
                };
                if let Some(event) = event {
                    if done
                        && (job.verify_output(&state).await.is_err() || !job.current(&state, &tab))
                    {
                        return None;
                    }
                    return Some((Ok::<_, Infallible>(event), (rx, seq, job, state, tab)));
                }
                if done {
                    return None;
                }
                if matches!(
                    tokio::time::timeout(Duration::from_secs(10), rx.changed()).await,
                    Ok(Err(_))
                ) {
                    return None;
                }
            }
        },
    );
    Ok(Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(8)))
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn job(conv: &Conversation) -> Job {
        Job::new(
            conv,
            id().unwrap(),
            "secret".into(),
            Profile {
                requested_context: 4096,
                model: "x".into(),
                context: 4096,
                cpu_moe: 0,
                reserve_mib: 2048,
                template: "gguf",
                policy: "local_only",
                projector: None,
                files: vec![],
            },
        )
        .unwrap()
    }
    #[test]
    fn cancel_wins_against_late_output_and_only_complete_turns_survive() {
        let mut conv = Conversation::new().unwrap();
        let late = job(&conv);
        late.update(Update::Text("partial"));
        late.cancel();
        late.update(Update::Text("late"));
        late.finish(&mut conv, Ok(("partial".into(), vec![])));
        assert_eq!(late.changes.borrow().text, "partial");
        assert!(late.changes.borrow().phase == Phase::Cancelled);
        let broken = job(&conv);
        broken.update(Update::Text("half"));
        broken.finish(&mut conv, Err(Failure::Interrupted));
        job(&conv).finish(&mut conv, Ok((String::new(), vec![])));
        assert!(conv.history.is_empty());
        for number in 0..=MAX_TURNS {
            let current = job(&conv);
            let reply = number.to_string();
            current.update(Update::Text(&reply));
            current.finish(&mut conv, Ok((reply, vec![])));
            current.cancel();
            assert!(current.changes.borrow().phase == Phase::Done);
            assert_eq!(current.changes.borrow().omitted, conv.omitted);
        }
        assert_eq!(conv.history.len(), MAX_TURNS);
        assert_eq!(conv.history[0].assistant, "1");
        assert_eq!(conv.omitted, 1);
        let cancelled = job(&conv);
        cancelled.update(Update::Budget(Budget {
            context: 1024,
            prompt: 700,
            answer: 256,
            margin: 64,
            estimated: false,
            dropped: 5,
        }));
        cancelled.cancel();
        cancelled.finish(&mut conv, Err(Failure::Cancelled));
        assert_eq!(cancelled.changes.borrow().omitted, 1);
        assert_eq!(conv.history.len(), MAX_TURNS);
        conv.clear();
        assert!(conv.history.is_empty());
    }
}
