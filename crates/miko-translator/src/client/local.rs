//! Keep the device reservation through the entire response, including retries.
use super::{local_activity, RustTranslator, TranslatorError as Error};
use crate::llamacpp::{admission, DeviceLease};
use miko_core::storage::operations::{Outcome, Resource};
use serde_json::Value;
use std::time::Duration;

const BUSY: &str = "Внешняя служба занята. Повторите после завершения её работы.";
const UNKNOWN: &str = "Ответ локального исполнителя прервался. Требуется сверка устройства.";
const MAX_BYTES: usize = 8 * 1024 * 1024;

fn fixed(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|u| {
        u.scheme() == "http"
            && matches!(u.host_str(), Some("127.0.0.1" | "[::1]"))
            && u.username().is_empty()
            && u.password().is_none()
            && u.query().is_none()
            && u.fragment().is_none()
            && u.path() == "/"
    })
}

async fn limited(mut response: reqwest::Response) -> Result<Vec<u8>, Error> {
    let mut data = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| Error::Admission(UNKNOWN.into()))?
    {
        if data.len().saturating_add(chunk.len()) > MAX_BYTES {
            return Err(Error::Admission(UNKNOWN.into()));
        }
        data.extend_from_slice(&chunk);
    }
    Ok(data)
}

impl RustTranslator {
    async fn foreign_load(&self, model: &str) -> Result<bool, Error> {
        // Standalone translator tests also support simple /api/chat-only stubs.
        if !self.llamacpp.tracked() {
            return Ok(false);
        }
        let url = format!("{}/api/ps", self.ollama_base_url);
        let resp = self
            .http_local
            .get(url)
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .and_then(reqwest::Response::error_for_status)
            .map_err(|_| Error::UnavailableOrRefused)?;
        let doc: Value = serde_json::from_slice(&limited(resp).await?)
            .map_err(|_| Error::UnavailableOrRefused)?;
        let loaded = doc["models"]
            .as_array()
            .ok_or(Error::UnavailableOrRefused)?;
        // Residency is not a queue length. Treat a different resident model
        // conservatively, and never issue a global stop to Ollama.
        Ok(loaded.iter().any(|v| {
            v["name"]
                .as_str()
                .is_none_or(|n| n.trim_end_matches(":latest") != model.trim_end_matches(":latest"))
        }))
    }

    pub(super) async fn ollama_lease(&self, model: &str) -> Result<DeviceLease<'_>, Error> {
        if !fixed(&self.ollama_base_url) {
            return Err(Error::UnavailableOrRefused);
        }
        local_activity("queued");
        for _ in 0..3 {
            if !self.foreign_load(model).await? {
                let lease = self
                    .llamacpp
                    .admit("Ollama")
                    .await
                    .map_err(Error::Admission)?;
                if !self.foreign_load(model).await? {
                    if self.llamacpp.tracked() {
                        let first = crate::gpu::sample();
                        let switching = self.llamacpp.loaded_model().is_some();
                        if switching
                            && (first.device_id.is_none() || first.commit_free_mib.is_none())
                        {
                            return Err(Error::Admission(admission::NO_SENSOR.into()));
                        }
                        if switching {
                            self.llamacpp.stop_locked(&lease).await;
                        }
                        let released = self.llamacpp.release_onnx_locked(&lease);
                        if switching || released {
                            tokio::time::sleep(Duration::from_millis(250)).await;
                            if !crate::gpu::sample().permits_transition(first.device_id.as_deref())
                            {
                                return Err(Error::Admission(admission::NO_SENSOR.into()));
                            }
                        }
                    }
                    return Ok(lease);
                }
            }
            // No device permit during backoff.
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        Err(Error::Admission(BUSY.into()))
    }

    pub(super) async fn local_post(
        &self,
        lease: &DeviceLease<'_>,
        kind: Resource,
        endpoint: &str,
        body: &Value,
    ) -> Result<Value, Error> {
        let pid = if kind == Resource::Gguf {
            self.llamacpp
                .active_pid()
                .ok_or(Error::UnavailableOrRefused)?
        } else {
            0
        };
        let footprint = admission::Footprint::Ollama(
            body["model"].as_str().unwrap_or_default().to_owned(),
            body["options"]["num_ctx"].as_u64().unwrap_or_default(),
        );
        if kind == Resource::Ollama {
            self.llamacpp
                .check_profile(&footprint)
                .map_err(Error::Admission)?;
        }
        let work = lease.start(kind, pid).map_err(Error::Admission)?;
        local_activity("awaiting_response");
        let resp = match self.http_local.post(endpoint).json(body).send().await {
            Ok(response) => response,
            Err(e) if e.is_connect() => {
                work.finish(Outcome::Failed).map_err(Error::Admission)?;
                return Err(Error::UnavailableOrRefused);
            }
            Err(_) => return Err(Error::Admission(UNKNOWN.into())),
        };
        let status = resp.status();
        let bytes = limited(resp).await?;
        if !status.is_success() {
            let text = String::from_utf8_lossy(&bytes);
            let allocation = status.is_server_error() && admission::is_oom(&text);
            if allocation && kind == Resource::Gguf {
                self.llamacpp.stop_locked(lease).await;
            } else if allocation {
                self.llamacpp.reject_profile(footprint);
            }
            if allocation {
                self.llamacpp.recheck_after_oom().await;
            }
            work.finish(if allocation {
                Outcome::Oom
            } else {
                Outcome::Http
            })
            .map_err(Error::Admission)?;
            if allocation {
                return Err(Error::Admission(admission::SMALLER.into()));
            }
            let mut error = Error::ApiStatus {
                status: status.as_u16(),
                body: text.into_owned(),
            };
            let overflow = super::is_local_context_overflow_error(&error);
            if let Error::ApiStatus { body, .. } = &mut error {
                body.clear();
                if overflow {
                    body.push_str("context");
                }
            }
            return Err(error);
        }
        let result = serde_json::from_slice(&bytes).map_err(|_| Error::UnavailableOrRefused);
        work.finish(if result.is_ok() {
            Outcome::Done
        } else {
            Outcome::Failed
        })
        .map_err(Error::Admission)?;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use miko_core::storage::operations::Journal;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    async fn mock(
        reply: &'static str,
        foreign: bool,
    ) -> (Arc<RustTranslator>, Arc<Journal>, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tr = Arc::new(RustTranslator::new(Some(format!(
            "http://{}",
            listener.local_addr().unwrap()
        ))));
        let log = Arc::new(Journal::memory().unwrap());
        tr.llamacpp.bind_journal(log.clone());
        let n = Arc::new(AtomicUsize::new(0));
        let counter = n.clone();
        let durable = log.clone();
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = [0; 8192];
                let len = stream.read(&mut buf).await.unwrap_or(0);
                let (status, body) = if buf[..len].starts_with(b"GET /api/ps ") {
                    (
                        "200 OK",
                        if foreign {
                            r#"{"models":[{"name":"other"}]}"#
                        } else {
                            r#"{"models":[]}"#
                        },
                    )
                } else {
                    assert_eq!(durable.current().unwrap().unwrap().kind, "ollama");
                    counter.fetch_add(1, Ordering::SeqCst);
                    if reply == "drop" {
                        continue;
                    }
                    if reply == "wait" {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                    if reply == "redirect" {
                        ("307 Temporary Redirect\r\nLocation: /again", "")
                    } else {
                        ("500 Error", reply)
                    }
                };
                let response = format!(
                    "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes()).await;
            }
        });
        (tr, log, n)
    }
    async fn request(tr: &RustTranslator) -> Result<String, Error> {
        tr.call_ollama_chat("local", "PRIVATE_INPUT", "PRIVATE_INPUT", Some(4096))
            .await
    }

    #[tokio::test]
    async fn broken_post_blocks_all_new_work_without_replay() {
        let (tr, log, n) = mock("drop", false).await;
        let err = request(&tr).await.unwrap_err();
        assert!(!format!("{err:?}").contains("PRIVATE_INPUT"));
        assert_eq!(log.current().unwrap().unwrap().state, "unknown");
        assert!(request(&tr).await.is_err());
        assert_eq!(n.load(Ordering::SeqCst), 1);
        assert!(tr
            .llamacpp
            .ensure_running("demo", 4096, 0)
            .await
            .unwrap_err()
            .contains("сверки"));
        assert!(tr.llamacpp.device_status().owner.is_none());
    }
    #[tokio::test]
    async fn unknown_only_after_effect_not_on_queue_cancel() {
        let (tr, log, n) = mock("wait", false).await;
        let lease = tr.llamacpp.acquire_device("test").await;
        assert!(
            tokio::time::timeout(Duration::from_millis(150), request(&tr))
                .await
                .is_err()
        );
        assert!(tr.llamacpp.device_status().queued.is_empty());
        assert!(log.current().unwrap().is_none());
        drop(lease);
        let worker = tr.clone();
        let task = tokio::spawn(async move { request(&worker).await });
        tokio::time::timeout(Duration::from_secs(3), async {
            while n.load(Ordering::SeqCst) == 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();
        task.abort();
        let _ = task.await;
        assert_eq!(log.current().unwrap().unwrap().state, "unknown");
        assert!(tr.llamacpp.device_status().owner.is_none());
    }
    #[tokio::test]
    async fn distinct_http_error_oom_and_redirect_do_not_leak_or_retry() {
        for (response, expected) in [
            ("PRIVATE_REPLY", "http"),
            ("CUDA out of memory PRIVATE_REPLY", "oom"),
            ("redirect", "http"),
        ] {
            let (tr, log, n) = mock(response, false).await;
            let error = request(&tr).await.unwrap_err();
            assert!(!format!("{error:?}").contains("PRIVATE_"));
            assert!(log.current().unwrap().is_none());
            assert_eq!(log.latest().unwrap().unwrap().state, expected);
            if expected == "oom" {
                assert_eq!(
                    request(&tr).await.unwrap_err().to_string(),
                    admission::SMALLER
                );
            }
            assert_eq!(n.load(Ordering::SeqCst), 1);
        }
    }
    #[tokio::test]
    async fn foreign_residency_never_takes_a_lease() {
        let (tr, log, n) = mock("unused", true).await;
        let (result, ()) = tokio::join!(request(&tr), async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            assert!(tr.llamacpp.device_status().owner.is_none());
            let _guard = tr.llamacpp.acquire_device("free").await;
        });
        assert_eq!(result.unwrap_err().to_string(), BUSY);
        assert!(log.latest().unwrap().is_none());
        assert_eq!(n.load(Ordering::SeqCst), 0);
    }
}
