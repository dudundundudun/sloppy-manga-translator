//! A single binary submission followed by safe status reads. Keep a small
//! receipt even after the extension acknowledges or discards the large image.
use crate::{studio, AppState};
use axum::{
    body::{to_bytes, Bytes},
    extract::{Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::task::AbortHandle;

const HEADER_LIMIT: usize = 64 * 1024;
pub const MAX_BODY: usize = studio::MAX_IMAGE_BYTES + HEADER_LIMIT + 4;
const KEEP: Duration = Duration::from_secs(15 * 60);
pub type Registry = Mutex<HashMap<String, Job>>;
pub struct Job {
    fingerprint: [u8; 32],
    result: Outcome,
}
enum Outcome {
    Running(AbortHandle),
    Ready(StatusCode, Bytes),
    Released,
}
#[derive(Deserialize)]
pub struct Id {
    id: String,
}

fn problem(code: StatusCode, detail: &str) -> Response {
    (code, Json(json!({"detail":detail}))).into_response()
}
fn pending(id: &str) -> Response {
    (
        StatusCode::ACCEPTED,
        Json(json!({"job_id":id,"status":"running"})),
    )
        .into_response()
}
fn answer(job: &Job, id: &str) -> Response {
    match &job.result {
        Outcome::Running(_) => pending(id),
        Outcome::Ready(status, body) => (
            *status,
            [(header::CONTENT_TYPE, "application/json")],
            body.clone(),
        )
            .into_response(),
        Outcome::Released => problem(
            StatusCode::GONE,
            "Задача отменена или результат уже получен",
        ),
    }
}

pub async fn status(State(st): State<Arc<AppState>>, Query(q): Query<Id>) -> Response {
    let jobs = st.web_jobs.lock().unwrap_or_else(|e| e.into_inner());
    match jobs.get(&q.id) {
        Some(job) => answer(job, &q.id),
        None => problem(
            StatusCode::NOT_FOUND,
            "Задача не найдена. Проверьте результат перед повторным запуском.",
        ),
    }
}
pub async fn cancel(State(st): State<Arc<AppState>>, Query(q): Query<Id>) -> Response {
    let mut jobs = st.web_jobs.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(job) = jobs.get_mut(&q.id) {
        if let Outcome::Running(handle) = &job.result {
            handle.abort()
        }
        job.result = Outcome::Released;
    }
    StatusCode::NO_CONTENT.into_response()
}

// Four little-endian bytes give the UTF-8 JSON header length. Only the
// remaining bytes count against the image limit. Empty image = URL fallback.
pub async fn submit(State(st): State<Arc<AppState>>, Query(q): Query<Id>, body: Bytes) -> Response {
    if !(16..=64).contains(&q.id.len())
        || !q.id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        || body.len() < 4
    {
        return problem(StatusCode::BAD_REQUEST, "Проверьте ID и формат задачи");
    }
    let n = u32::from_le_bytes(body[..4].try_into().unwrap()) as usize;
    if n > HEADER_LIMIT || n + 4 > body.len() {
        return problem(StatusCode::BAD_REQUEST, "Неверная длина заголовка");
    }
    let Ok(payload) = serde_json::from_slice::<studio::TranslatePayload>(&body[4..n + 4]) else {
        return problem(StatusCode::BAD_REQUEST, "Некорректный заголовок задачи");
    };
    let image = body.slice(n + 4..);
    if image.len() > studio::MAX_IMAGE_BYTES {
        return problem(StatusCode::PAYLOAD_TOO_LARGE, "Лимит изображения 25 МиБ");
    }
    if payload.image.is_some()
        || payload.image_base64.is_some()
        || (image.is_empty() && payload.image_url.as_deref().unwrap_or("").is_empty())
    {
        return problem(
            StatusCode::BAD_REQUEST,
            "Требуется бинарное изображение или URL",
        );
    }
    let fingerprint = Sha256::digest(&body).into();
    let mut jobs = st.web_jobs.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(job) = jobs.get(&q.id) {
        if job.fingerprint != fingerprint {
            return problem(
                StatusCode::CONFLICT,
                "ID уже занят другим изображением или настройками",
            );
        }
        return answer(job, &q.id);
    }
    if jobs.len() >= 4096
        || jobs
            .values()
            .filter(|j| !matches!(j.result, Outcome::Released))
            .count()
            >= 8
    {
        return problem(
            StatusCode::TOO_MANY_REQUESTS,
            "Дождитесь завершения текущих переводов",
        );
    }

    let state = st.clone();
    let work = tokio::spawn(async move {
        let res = if image.is_empty() {
            studio::translate_page(State(state), Json(payload)).await
        } else {
            let decoded =
                tokio::task::spawn_blocking(move || studio::decode_image_bytes(&image)).await;
            match decoded {
                Ok(Ok(rgb)) => studio::translate_rgb(state, payload, rgb).await,
                Ok(Err(e)) => problem(StatusCode::BAD_REQUEST, &e),
                Err(_) => problem(StatusCode::INTERNAL_SERVER_ERROR, "Ошибка декодирования"),
            }
        };
        (
            res.status(),
            to_bytes(res.into_body(), 64 * 1024 * 1024).await,
        )
    });
    let id = q.id;
    jobs.insert(
        id.clone(),
        Job {
            fingerprint,
            result: Outcome::Running(work.abort_handle()),
        },
    );
    let weak = Arc::downgrade(&st);
    let key = id.clone();
    tokio::spawn(async move {
        let result = match work.await {
            Ok((code, Ok(bytes))) => Outcome::Ready(code, bytes),
            _ => Outcome::Ready(
                StatusCode::INTERNAL_SERVER_ERROR,
                Bytes::from_static(br#"{"detail":"Translation job failed"}"#),
            ),
        };
        if let Some(state) = weak.upgrade() {
            let mut jobs = state.web_jobs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(job) = jobs.get_mut(&key) {
                if matches!(job.result, Outcome::Running(_)) {
                    job.result = result
                }
            }
        }
        tokio::time::sleep(KEEP).await;
        if let Some(state) = weak.upgrade() {
            state
                .web_jobs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key);
        }
    });
    pending(&id)
}
