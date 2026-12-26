//! MA-14.1, MA-14.3, MA-14.5: Strictly loopback-pinned HTTP + RFC 6455 WebSocket transport
//! for an optional local ComfyUI installation.
//!
//! Security invariants (R06 / X18):
//! - Loopback IP only (`127.0.0.1` / `::1` / `localhost` resolved and verified loopback).
//! - Zero redirects (`Policy::none()`), zero proxies (`.no_proxy()`), zero credentials.
//! - Both HTTP and WS pin the exact resolved `SocketAddr`.
//! - Download bounds enforced before full decode (`<= 25 MiB` raw, `<= 16 MP` / `4096 px`, single-frame only)
//!   and re-encoded to clean lossless RGB PNG stripping all ComfyUI `prompt`/`workflow` metadata chunks.
//! - Targeted interrupt ONLY when proven supported and prompt ownership verified; never global interrupt or `/free`.

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{ImageFormat, RgbImage};
use miko_core::validate_comfyui_endpoint;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{io::Cursor, net::SocketAddr, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

pub(crate) const MAX_VIEW_RAW_BYTES: usize = 25 * 1024 * 1024;
pub(crate) const MAX_VIEW_DIM: u32 = 4096;
pub(crate) const MAX_VIEW_PIXELS: u64 = 16 * 1024 * 1024;
const MAX_WS_FRAME_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone)]
pub(crate) struct ResolvedComfyEndpoint {
    pub socket_addr: SocketAddr,
    pub http_base: String,
    pub ws_host_header: String,
}

impl ResolvedComfyEndpoint {
    pub(crate) fn endpoint_key(&self) -> String {
        format!("{}:{}", self.socket_addr.ip(), self.socket_addr.port())
    }
}

/// Resolves and pins a strictly loopback `SocketAddr` for both HTTP and WS (R06).
pub(crate) async fn resolve_loopback_endpoint(
    host: &str,
    port: u16,
) -> Result<ResolvedComfyEndpoint, String> {
    let (norm_host, norm_port) = validate_comfyui_endpoint(host, port)?;
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((norm_host.as_str(), norm_port))
        .await
        .map_err(|e| {
            format!("Не удалось разрешить локальный адрес ComfyUI ({norm_host}:{norm_port}): {e}")
        })?
        .collect();
    if addrs.is_empty() {
        return Err(format!(
            "Адрес ComfyUI ({norm_host}:{norm_port}) не разрешился ни в один loopback IP"
        ));
    }
    // R06: for localhost, verify EVERY resolved IP is loopback!
    for a in &addrs {
        if !a.ip().is_loopback() {
            return Err(format!(
                "Заблокирован не-loopback адрес {} для хоста '{}' (R06)",
                a.ip(),
                norm_host
            ));
        }
    }
    // Prefer IPv4 loopback when available (Windows ComfyUI defaults to 127.0.0.1)
    let chosen = addrs
        .iter()
        .copied()
        .find(|a| a.is_ipv4())
        .unwrap_or(addrs[0]);
    let host_part = match chosen.ip() {
        std::net::IpAddr::V4(v4) => v4.to_string(),
        std::net::IpAddr::V6(v6) => format!("[{v6}]"),
    };
    let http_base = format!("http://{host_part}:{}", chosen.port());
    let ws_host_header = format!("{host_part}:{}", chosen.port());
    Ok(ResolvedComfyEndpoint {
        socket_addr: chosen,
        http_base,
        ws_host_header,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ComfyQueueSnapshot {
    pub running_ids: Vec<String>,
    pub pending_ids: Vec<String>,
}

impl ComfyQueueSnapshot {
    pub(crate) fn foreign_count(&self, our_prompt_id: Option<&str>) -> usize {
        let r = self
            .running_ids
            .iter()
            .filter(|id| our_prompt_id != Some(id.as_str()))
            .count();
        let p = self
            .pending_ids
            .iter()
            .filter(|id| our_prompt_id != Some(id.as_str()))
            .count();
        r + p
    }

    pub(crate) fn contains_running(&self, pid: &str) -> bool {
        self.running_ids.iter().any(|x| x == pid)
    }

    pub(crate) fn contains_pending(&self, pid: &str) -> bool {
        self.pending_ids.iter().any(|x| x == pid)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ComfyProbeReport {
    pub reachable: bool,
    pub endpoint: String,
    pub http_base: String,
    pub ws_url: String,
    pub comfyui_version: Option<String>,
    pub pytorch_version: Option<String>,
    pub devices: Vec<Value>,
    pub checkpoints: Vec<String>,
    pub required_nodes_present: Vec<String>,
    pub required_nodes_missing: Vec<String>,
    pub network_nodes_detected: Vec<String>,
    pub queue_running_count: usize,
    pub queue_pending_count: usize,
    pub targeted_interrupt_supported: bool,
    pub targeted_interrupt_reason: String,
    pub compatible_for_sdxl_inpaint: bool,
    pub limitations: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub(crate) enum SubmitPromptOutcome {
    Accepted { prompt_id: String },
    Rejected { detail: String },
    AmbiguousLost { detail: String },
}

#[derive(Debug, Clone)]
pub(crate) struct SanitizedViewImage {
    pub rgb: RgbImage,
    pub clean_png_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(crate) enum ComfyWsEvent {
    Progress {
        value: u64,
        max: u64,
        prompt_id: Option<String>,
    },
    Executing {
        node: Option<String>,
        prompt_id: Option<String>,
    },
    Executed,
    ExecutionError {
        prompt_id: String,
        message: String,
    },
    ExecutionInterrupted {
        prompt_id: String,
    },
}

pub(crate) struct ComfyClient {
    http: reqwest::Client,
    pub endpoint: ResolvedComfyEndpoint,
}

impl ComfyClient {
    pub(crate) fn new(endpoint: ResolvedComfyEndpoint) -> Result<Self, String> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(4))
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| format!("Не удалось создать локальный HTTP-клиент ComfyUI: {e}"))?;
        Ok(Self { http, endpoint })
    }

    async fn get_json_checked(&self, path: &str, timeout_secs: u64) -> Result<Value, String> {
        let url = format!("{}{}", self.endpoint.http_base, path);
        let resp = self
            .http
            .get(&url)
            .timeout(Duration::from_secs(timeout_secs))
            .send()
            .await
            .map_err(|e| format!("Нет связи с ComfyUI ({path}): {e}"))?;
        let status = resp.status();
        if status.is_redirection() {
            return Err(format!(
                "Заблокировано перенаправление HTTP {} от ComfyUI ({path}) — редиректы запрещены (R06/X18)",
                status.as_u16()
            ));
        }
        if !status.is_success() {
            return Err(format!(
                "ComfyUI вернул HTTP {} на GET {path}",
                status.as_u16()
            ));
        }
        let bytes = resp
            .bytes()
            .await
            .map_err(|e| format!("Ошибка чтения ответа ComfyUI ({path}): {e}"))?;
        if bytes.len() > 16 * 1024 * 1024 {
            return Err(format!("Слишком большой JSON-ответ от ComfyUI ({path})"));
        }
        serde_json::from_slice(&bytes)
            .map_err(|e| format!("Некорректный JSON от ComfyUI ({path}): {e}"))
    }

    /// MA-14.1: Probes `/system_stats`, `/object_info`, `/models/checkpoints`, and `/queue`.
    pub(crate) async fn probe(
        &self,
        required_nodes: &[&str],
        forbidden_net_nodes: &[&str],
    ) -> ComfyProbeReport {
        let ep_key = self.endpoint.endpoint_key();
        let ws_url = format!("ws://{}/ws", self.endpoint.ws_host_header);
        let mut limitations = vec![
            "Работает только по фиксированному loopback-адресу без редиректов, прокси и сетевых узлов.".to_string(),
            "Переданные кропы, маски, результаты и история остаются на стороне локального ComfyUI.".to_string(),
        ];

        let stats = match self.get_json_checked("/system_stats", 5).await {
            Ok(v) => v,
            Err(err) => {
                return ComfyProbeReport {
                    reachable: false,
                    endpoint: ep_key,
                    http_base: self.endpoint.http_base.clone(),
                    ws_url,
                    comfyui_version: None,
                    pytorch_version: None,
                    devices: Vec::new(),
                    checkpoints: Vec::new(),
                    required_nodes_present: Vec::new(),
                    required_nodes_missing: required_nodes
                        .iter()
                        .map(|s| (*s).to_string())
                        .collect(),
                    network_nodes_detected: Vec::new(),
                    queue_running_count: 0,
                    queue_pending_count: 0,
                    targeted_interrupt_supported: false,
                    targeted_interrupt_reason: "Сервис недоступен".into(),
                    compatible_for_sdxl_inpaint: false,
                    limitations,
                    error: Some(err),
                };
            }
        };

        let comfy_ver = stats["system"]["comfyui_version"]
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let pytorch_ver = stats["system"]["pytorch_version"]
            .as_str()
            .map(ToString::to_string);
        let devices = stats["devices"].as_array().cloned().unwrap_or_default();

        // Determine proven targeted interrupt support (MA-14.5: NEVER guess on legacy servers!).
        let (targeted_supported, targeted_reason) =
            detect_targeted_interrupt_support(&stats, comfy_ver.as_deref());
        if !targeted_supported {
            limitations.push(
                "Адресная отмена по prompt_id не доказана для этой версии ComfyUI: при отмене студия отбросит результат и дождётся завершения, не вызывая общий /interrupt."
                    .to_string(),
            );
        }

        // Check /object_info for required nodes and forbidden network nodes
        let mut present = Vec::new();
        let mut missing = Vec::new();
        let mut net_nodes = Vec::new();
        let mut fallback_ckpts: Vec<String> = Vec::new();
        match self.get_json_checked("/object_info", 8).await {
            Ok(Value::Object(map)) => {
                for &rn in required_nodes {
                    if map.contains_key(rn) {
                        present.push(rn.to_string());
                    } else {
                        missing.push(rn.to_string());
                    }
                }
                for &fn_node in forbidden_net_nodes {
                    if map.contains_key(fn_node) {
                        net_nodes.push(fn_node.to_string());
                    }
                }
                if let Some(arr) = map
                    .get("CheckpointLoaderSimple")
                    .and_then(|n| n["input"]["required"]["ckpt_name"][0].as_array())
                {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            if miko_core::validate_comfyui_checkpoint_id(s).is_ok() {
                                fallback_ckpts.push(s.to_string());
                            }
                        }
                    }
                }
            }
            Ok(_) => {
                missing = required_nodes.iter().map(|s| (*s).to_string()).collect();
                limitations.push("Ответ /object_info не является объектом узлов.".into());
            }
            Err(e) => {
                missing = required_nodes.iter().map(|s| (*s).to_string()).collect();
                limitations.push(format!("Не удалось проверить узлы (/object_info): {e}"));
            }
        }

        // Check /models/checkpoints (fallback to CheckpointLoaderSimple list)
        let checkpoints: Vec<String> = match self.get_json_checked("/models/checkpoints", 5).await {
            Ok(Value::Array(arr)) => arr
                .into_iter()
                .filter_map(|v| v.as_str().map(ToString::to_string))
                .filter(|s| miko_core::validate_comfyui_checkpoint_id(s).is_ok())
                .collect(),
            _ => fallback_ckpts,
        };
        if checkpoints.is_empty() {
            limitations.push(
                "В ComfyUI не найдено доступных чекпоинтов (/models/checkpoints пуст).".into(),
            );
        }
        if !net_nodes.is_empty() {
            limitations.push(format!(
                "В установке обнаружены сетевые узлы ({}): встроенный граф студии их не использует и блокирует.",
                net_nodes.join(", ")
            ));
        }

        // Check /queue
        let (q_run, q_pend) = match self.get_queue().await {
            Ok(q) => (q.running_ids.len(), q.pending_ids.len()),
            Err(e) => {
                limitations.push(format!("Не удалось прочитать /queue: {e}"));
                (0, 0)
            }
        };
        if q_run + q_pend > 0 {
            limitations.push(format!(
                "Сейчас в очереди ComfyUI есть задания (выполняется: {q_run}, ожидает: {q_pend}) — студия дождётся без захвата GPU."
            ));
        }

        let compatible = missing.is_empty() && !checkpoints.is_empty();
        ComfyProbeReport {
            reachable: true,
            endpoint: ep_key,
            http_base: self.endpoint.http_base.clone(),
            ws_url,
            comfyui_version: comfy_ver,
            pytorch_version: pytorch_ver,
            devices,
            checkpoints,
            required_nodes_present: present,
            required_nodes_missing: missing,
            network_nodes_detected: net_nodes,
            queue_running_count: q_run,
            queue_pending_count: q_pend,
            targeted_interrupt_supported: targeted_supported,
            targeted_interrupt_reason: targeted_reason,
            compatible_for_sdxl_inpaint: compatible,
            limitations,
            error: None,
        }
    }

    pub(crate) async fn get_queue(&self) -> Result<ComfyQueueSnapshot, String> {
        let v = self.get_json_checked("/queue", 5).await?;
        let extract_ids = |key: &str| -> Vec<String> {
            v[key]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .filter_map(|item| {
                            // ComfyUI queue entry format: [number, prompt_id, prompt, extra, outputs]
                            item.as_array()
                                .and_then(|row| row.get(1))
                                .and_then(|p| p.as_str())
                                .map(ToString::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        Ok(ComfyQueueSnapshot {
            running_ids: extract_ids("queue_running"),
            pending_ids: extract_ids("queue_pending"),
        })
    }

    pub(crate) async fn get_history(&self, prompt_id: &str) -> Result<Option<Value>, String> {
        if !is_safe_prompt_id(prompt_id) {
            return Err("Некорректный prompt_id".into());
        }
        let v = self
            .get_json_checked(&format!("/history/{prompt_id}"), 6)
            .await?;
        Ok(v.get(prompt_id).cloned())
    }

    /// Uploads a single PNG buffer via `POST /upload/image` using a studio-generated internal filename
    /// with a pure-Rust RFC 7578 `multipart/form-data` payload (no extra `reqwest/multipart` feature needed).
    pub(crate) async fn upload_image(
        &self,
        studio_filename: &str,
        png_bytes: Vec<u8>,
    ) -> Result<String, String> {
        if !is_safe_flat_filename(studio_filename) {
            return Err("Некорректное имя загружаемого файла".into());
        }
        let boundary = "----MikoComfyBoundary7a9f3e21b5c8";
        let mut body = Vec::with_capacity(png_bytes.len() + 512);
        body.extend_from_slice(
            format!(
                "--{boundary}\r\n\
                 Content-Disposition: form-data; name=\"type\"\r\n\r\n\
                 input\r\n\
                 --{boundary}\r\n\
                 Content-Disposition: form-data; name=\"overwrite\"\r\n\r\n\
                 true\r\n\
                 --{boundary}\r\n\
                 Content-Disposition: form-data; name=\"image\"; filename=\"{studio_filename}\"\r\n\
                 Content-Type: image/png\r\n\r\n"
            )
            .as_bytes(),
        );
        body.extend_from_slice(&png_bytes);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

        let url = format!("{}/upload/image", self.endpoint.http_base);
        let resp = self
            .http
            .post(&url)
            .header(
                reqwest::header::CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(body)
            .timeout(Duration::from_secs(20))
            .send()
            .await
            .map_err(|e| format!("Ошибка передачи изображения в ComfyUI: {e}"))?;
        if resp.status().is_redirection() {
            return Err(
                "Заблокировано перенаправление HTTP при загрузке изображения в ComfyUI".into(),
            );
        }
        if !resp.status().is_success() {
            return Err(format!(
                "ComfyUI отклонил загрузку изображения (HTTP {})",
                resp.status().as_u16()
            ));
        }
        let v: Value = resp
            .json()
            .await
            .map_err(|e| format!("Некорректный ответ /upload/image: {e}"))?;
        let name = v["name"]
            .as_str()
            .map(str::trim)
            .filter(|s| is_safe_flat_filename(s))
            .ok_or_else(|| "ComfyUI вернул небезопасное имя загруженного файла".to_string())?;
        let sub = v["subfolder"].as_str().unwrap_or("").trim();
        if !sub.is_empty() {
            if sub.contains("..")
                || sub.starts_with('/')
                || sub.starts_with('\\')
                || sub.contains(':')
            {
                return Err("ComfyUI вернул небезопасный subfolder".into());
            }
            Ok(format!("{sub}/{name}"))
        } else {
            Ok(name.to_string())
        }
    }

    /// MA-14.3: Submits `/prompt` ONCE (never retries ambiguous network loss — X06!).
    pub(crate) async fn submit_prompt_once(
        &self,
        graph: &Value,
        client_id: &str,
        local_prompt_id: &str,
    ) -> SubmitPromptOutcome {
        let url = format!("{}/prompt", self.endpoint.http_base);
        let body = json!({
            "prompt": graph,
            "client_id": client_id,
            "prompt_id": local_prompt_id,
        });
        let resp = match self
            .http
            .post(&url)
            .json(&body)
            .timeout(Duration::from_secs(15))
            .send()
            .await
        {
            Ok(r) => r,
            Err(e) => {
                return SubmitPromptOutcome::AmbiguousLost {
                    detail: format!(
                        "Связь потеряна во время отправки /prompt до получения prompt_id ({e}); повтор запрещён, требуется сверка (X06)"
                    ),
                };
            }
        };
        let status = resp.status();
        if status.is_redirection() {
            return SubmitPromptOutcome::Rejected {
                detail: "Заблокировано перенаправление HTTP при /prompt (R06/X18)".into(),
            };
        }
        let raw = match resp.bytes().await {
            Ok(b) => b,
            Err(e) => {
                return SubmitPromptOutcome::AmbiguousLost {
                    detail: format!(
                        "Ответ /prompt оборвался при чтении ({e}); задание могло быть принято, требуется сверка (X06)"
                    ),
                };
            }
        };
        let val: Value = match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                if status.is_success() {
                    return SubmitPromptOutcome::AmbiguousLost {
                        detail: format!(
                            "Нечитаемый ответ 200 на /prompt ({e}); требуется сверка (X06)"
                        ),
                    };
                }
                return SubmitPromptOutcome::Rejected {
                    detail: format!("ComfyUI отклонил /prompt (HTTP {})", status.as_u16()),
                };
            }
        };
        if !status.is_success() || val.get("error").is_some() {
            let detail = val["error"]["message"]
                .as_str()
                .or_else(|| val["error"].as_str())
                .unwrap_or("ComfyUI отклонил граф (ошибка валидации)")
                .to_string();
            return SubmitPromptOutcome::Rejected { detail };
        }
        match val["prompt_id"].as_str().filter(|s| is_safe_prompt_id(s)) {
            Some(pid) => SubmitPromptOutcome::Accepted {
                prompt_id: pid.to_string(),
            },
            None => SubmitPromptOutcome::AmbiguousLost {
                detail: "Ответ /prompt не содержит корректный prompt_id; требуется сверка (X06)"
                    .into(),
            },
        }
    }

    /// MA-14.3 / X18: Downloads ONLY the single expected output image from `/view`, validates raw size,
    /// magic bytes, single-frame format, decoded pixel limits, and re-encodes to metadata-free RGB PNG.
    pub(crate) async fn download_and_sanitize_output(
        &self,
        filename: &str,
        subfolder: &str,
        img_type: &str,
        expected_w: u32,
        expected_h: u32,
    ) -> Result<SanitizedViewImage, String> {
        if img_type != "output" {
            return Err(format!(
                "Неожиданный тип файла вывода '{img_type}' (разрешён только 'output', X18)"
            ));
        }
        if !is_safe_flat_filename(filename) {
            return Err("Небезопасное имя файла вывода ComfyUI (X18)".into());
        }
        if !subfolder.is_empty()
            && (subfolder.contains("..")
                || subfolder.starts_with('/')
                || subfolder.starts_with('\\')
                || subfolder.contains(':'))
        {
            return Err("Небезопасный subfolder файла вывода ComfyUI (X18)".into());
        }

        let url = format!("{}/view", self.endpoint.http_base);
        let resp = self
            .http
            .get(&url)
            .query(&[
                ("filename", filename),
                ("subfolder", subfolder),
                ("type", img_type),
            ])
            .timeout(Duration::from_secs(20))
            .send()
            .await
            .map_err(|e| format!("Ошибка загрузки результата из ComfyUI (/view): {e}"))?;
        if resp.status().is_redirection() {
            return Err("Заблокировано перенаправление HTTP на /view (R06/X18)".into());
        }
        if !resp.status().is_success() {
            return Err(format!(
                "ComfyUI вернул HTTP {} на /view",
                resp.status().as_u16()
            ));
        }
        if let Some(cl) = resp.content_length() {
            if cl as usize > MAX_VIEW_RAW_BYTES {
                return Err(format!(
                    "Выходной файл ComfyUI превышает лимит {} МиБ (X18)",
                    MAX_VIEW_RAW_BYTES / (1024 * 1024)
                ));
            }
        }
        let mut raw = Vec::new();
        let mut stream = resp;
        while let Some(chunk) = stream
            .chunk()
            .await
            .map_err(|e| format!("Обрыв при чтении /view: {e}"))?
        {
            if raw.len().saturating_add(chunk.len()) > MAX_VIEW_RAW_BYTES {
                return Err(format!(
                    "Выходной файл ComfyUI превысил лимит {} МиБ во время чтения (X18)",
                    MAX_VIEW_RAW_BYTES / (1024 * 1024)
                ));
            }
            raw.extend_from_slice(&chunk);
        }
        sanitize_downloaded_image_bytes(&raw, expected_w, expected_h)
    }

    /// MA-14.5: Targeted interrupt ONLY when `targeted_interrupt_supported == true` and ownership verified.
    pub(crate) async fn send_targeted_interrupt(&self, prompt_id: &str) -> Result<(), String> {
        if !is_safe_prompt_id(prompt_id) {
            return Err("Некорректный prompt_id для адресного прерывания".into());
        }
        let url = format!("{}/interrupt", self.endpoint.http_base);
        let resp = self
            .http
            .post(&url)
            .json(&json!({ "prompt_id": prompt_id }))
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| format!("Ошибка адресного /interrupt: {e}"))?;
        if resp.status().is_redirection() || !resp.status().is_success() {
            return Err(format!(
                "ComfyUI отклонил адресное прерывание (HTTP {})",
                resp.status().as_u16()
            ));
        }
        Ok(())
    }

    /// MA-14.5: Deletes ONLY our own pending `prompt_id` from ComfyUI queue (`POST /queue {"delete":[id]}`).
    pub(crate) async fn delete_own_pending_prompt(&self, prompt_id: &str) -> Result<(), String> {
        if !is_safe_prompt_id(prompt_id) {
            return Err("Некорректный prompt_id для снятия из очереди".into());
        }
        let url = format!("{}/queue", self.endpoint.http_base);
        let resp = self
            .http
            .post(&url)
            .json(&json!({ "delete": [prompt_id] }))
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| format!("Ошибка снятия собственного задания из /queue: {e}"))?;
        if resp.status().is_redirection() || !resp.status().is_success() {
            return Err(format!(
                "ComfyUI отклонил снятие задания из очереди (HTTP {})",
                resp.status().as_u16()
            ));
        }
        Ok(())
    }

    /// Checks whether the pinned loopback TCP port refuses connections (useful for X06 reconcile when
    /// connection was lost before receiving `prompt_id`).
    pub(crate) async fn is_service_stopped(&self) -> bool {
        matches!(
            tokio::time::timeout(Duration::from_secs(2), TcpStream::connect(self.endpoint.socket_addr)).await,
            Ok(Err(e)) if e.kind() == std::io::ErrorKind::ConnectionRefused
        )
    }

    /// MA-14.1 / MA-14.3: Pure-Rust RFC 6455 WebSocket connection pinned to the exact loopback `SocketAddr`.
    pub(crate) async fn connect_ws(&self, client_id: &str) -> Result<LoopbackWs, String> {
        LoopbackWs::connect(
            self.endpoint.socket_addr,
            &self.endpoint.ws_host_header,
            client_id,
        )
        .await
    }
}

/// Validates raw bytes from ComfyUI `/view`: strict magic bytes (PNG/JPEG/WebP), single-frame check
/// (rejects animated GIF/APNG/WebP), pre-decode dimension & pixel budget, exact expected dimensions,
/// and re-encodes to clean RGB8 PNG without any PNG text/prompt/workflow metadata chunks (MA-14.3 / X18).
pub(crate) fn sanitize_downloaded_image_bytes(
    raw: &[u8],
    expected_w: u32,
    expected_h: u32,
) -> Result<SanitizedViewImage, String> {
    if raw.len() < 12 || raw.len() > MAX_VIEW_RAW_BYTES {
        return Err("Недопустимый размер выходного изображения ComfyUI".into());
    }
    let fmt = if raw.starts_with(b"\x89PNG\r\n\x1a\n") {
        // Reject APNG (`acTL` animation control chunk) — single frame only!
        if raw.windows(4).any(|w| w == b"acTL") {
            return Err("Многокадровый APNG запрещён в выходе ComfyUI (разрешён 1 кадр)".into());
        }
        ImageFormat::Png
    } else if raw.starts_with(&[0xFF, 0xD8, 0xFF]) {
        ImageFormat::Jpeg
    } else if raw.starts_with(b"RIFF") && raw.get(8..12) == Some(b"WEBP") {
        if raw.windows(4).any(|w| w == b"ANIM") {
            return Err("Анимированный WebP запрещён в выходе ComfyUI (разрешён 1 кадр)".into());
        }
        ImageFormat::WebP
    } else {
        return Err(
            "Неподдерживаемый формат выхода ComfyUI (разрешены только PNG/JPEG/WebP, 1 кадр)"
                .into(),
        );
    };

    // Pre-decode dimensions check BEFORE allocating pixel buffer!
    let reader = image::ImageReader::with_format(Cursor::new(raw), fmt);
    let (w, h) = reader
        .into_dimensions()
        .map_err(|e| format!("Не удалось прочитать размеры выхода ComfyUI: {e}"))?;
    if w == 0
        || h == 0
        || w > MAX_VIEW_DIM
        || h > MAX_VIEW_DIM
        || (w as u64) * (h as u64) > MAX_VIEW_PIXELS
    {
        return Err(format!(
            "Размеры выхода ComfyUI ({w}×{h}) превышают допустимые пределы (X18)"
        ));
    }
    if expected_w > 0 && expected_h > 0 && (w != expected_w || h != expected_h) {
        return Err(format!(
            "Неожиданные размеры выхода ComfyUI: получено {w}×{h}, ожидалось {expected_w}×{expected_h} (возможна подмена выхода)"
        ));
    }

    let dyn_img = image::load_from_memory_with_format(raw, fmt)
        .map_err(|e| format!("Ошибка декодирования выхода ComfyUI: {e}"))?;
    let rgb = dyn_img.to_rgb8();

    // Re-encode clean lossless RGB8 PNG — zero tEXt/iTXt/zTXt/EXIF/prompt/workflow metadata!
    let mut clean_png_bytes = Vec::new();
    rgb.write_to(&mut Cursor::new(&mut clean_png_bytes), ImageFormat::Png)
        .map_err(|e| format!("Ошибка перекодирования чистого PNG: {e}"))?;
    Ok(SanitizedViewImage {
        rgb,
        clean_png_bytes,
    })
}

fn detect_targeted_interrupt_support(stats: &Value, version: Option<&str>) -> (bool, String) {
    if let Some(explicit) = stats["system"]["targeted_interrupt"].as_bool() {
        return if explicit {
            (true, "Сервер явно подтвердил targeted_interrupt".into())
        } else {
            (
                false,
                "Сервер сообщил об отсутствии targeted_interrupt".into(),
            )
        };
    }
    // ComfyUI added `prompt_id` support to POST /interrupt in v0.3.20+.
    if let Some(ver) = version {
        let parts: Vec<u32> = ver
            .trim_start_matches('v')
            .split(['.', '-', '+'])
            .take(3)
            .filter_map(|p| p.parse::<u32>().ok())
            .collect();
        if parts.len() >= 3 && (parts[0], parts[1], parts[2]) >= (0, 3, 20) {
            return (
                true,
                format!("Подтверждена версия ComfyUI {ver} (>= 0.3.20 с поддержкой prompt_id в /interrupt)"),
            );
        }
        return (
            false,
            format!("Версия ComfyUI '{ver}' ниже 0.3.20 или не подтверждает адресный /interrupt"),
        );
    }
    (
        false,
        "Версия ComfyUI не указана в /system_stats — адресное прерывание отключено из безопасности"
            .into(),
    )
}

pub(crate) fn is_safe_prompt_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub(crate) fn is_safe_flat_filename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 160
        && !name.contains("..")
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains(':')
        && !name.contains('\0')
        && name.bytes().all(|b| b >= 0x20 && b != 0x7f)
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust RFC 6455 Loopback WebSocket Client (zero extra crates!)
// ---------------------------------------------------------------------------

pub(crate) struct LoopbackWs {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl LoopbackWs {
    async fn connect(addr: SocketAddr, host_header: &str, client_id: &str) -> Result<Self, String> {
        if !addr.ip().is_loopback() {
            return Err("WS разрешён только на loopback (R06)".into());
        }
        let mut stream = tokio::time::timeout(Duration::from_secs(4), TcpStream::connect(addr))
            .await
            .map_err(|_| "Таймаут подключения к WebSocket ComfyUI".to_string())?
            .map_err(|e| format!("Ошибка подключения к WebSocket ComfyUI: {e}"))?;

        let mut key_raw = [0u8; 16];
        getrandom::fill(&mut key_raw).map_err(|e| format!("Ошибка генерации WS-ключа: {e}"))?;
        let ws_key = BASE64.encode(key_raw);
        let expected_accept = compute_ws_accept(&ws_key);

        let req = format!(
            "GET /ws?clientId={client_id} HTTP/1.1\r\n\
             Host: {host_header}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: {ws_key}\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| format!("Ошибка отправки WS handshake: {e}"))?;

        let mut hdr_buf = Vec::with_capacity(1024);
        let mut tmp = [0u8; 512];
        let header_end = loop {
            let n = tokio::time::timeout(Duration::from_secs(4), stream.read(&mut tmp))
                .await
                .map_err(|_| "Таймаут WS handshake".to_string())?
                .map_err(|e| format!("Ошибка чтения WS handshake: {e}"))?;
            if n == 0 {
                return Err("Соединение WS закрыто во время handshake".into());
            }
            hdr_buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = hdr_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
            if hdr_buf.len() > 16 * 1024 {
                return Err("Слишком большой заголовок ответа WS".into());
            }
        };

        let head = String::from_utf8_lossy(&hdr_buf[..header_end]);
        let mut lines = head.lines();
        let status_line = lines.next().unwrap_or("");
        if !status_line.contains(" 101 ") {
            return Err(format!("WS handshake отклонён: {status_line}"));
        }
        let mut accept_ok = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("sec-websocket-accept")
                    && v.trim() == expected_accept
                {
                    accept_ok = true;
                }
            }
        }
        if !accept_ok {
            return Err("Некорректный Sec-WebSocket-Accept в ответе ComfyUI".into());
        }
        let leftover = hdr_buf[header_end..].to_vec();
        Ok(Self {
            stream,
            buf: leftover,
        })
    }

    async fn read_exact_buffered(
        &mut self,
        n: usize,
        timeout: Duration,
    ) -> Result<Vec<u8>, String> {
        while self.buf.len() < n {
            let mut chunk = [0u8; 4096];
            let read_n = tokio::time::timeout(timeout, self.stream.read(&mut chunk))
                .await
                .map_err(|_| "timeout".to_string())?
                .map_err(|e| format!("WS read error: {e}"))?;
            if read_n == 0 {
                return Err("WS closed".into());
            }
            self.buf.extend_from_slice(&chunk[..read_n]);
        }
        let out = self.buf.drain(..n).collect();
        Ok(out)
    }

    pub(crate) async fn next_event(
        &mut self,
        timeout: Duration,
    ) -> Result<Option<ComfyWsEvent>, String> {
        let h2 = match self.read_exact_buffered(2, timeout).await {
            Ok(b) => b,
            Err(e) if e == "timeout" => return Ok(None),
            Err(e) => return Err(e),
        };
        let opcode = h2[0] & 0x0f;
        let masked = (h2[1] & 0x80) != 0;
        let mut len = (h2[1] & 0x7f) as usize;
        if len == 126 {
            let ext = self.read_exact_buffered(2, timeout).await?;
            len = u16::from_be_bytes([ext[0], ext[1]]) as usize;
        } else if len == 127 {
            let ext = self.read_exact_buffered(8, timeout).await?;
            let l64 = u64::from_be_bytes(ext.try_into().unwrap_or([0; 8]));
            if l64 > MAX_WS_FRAME_BYTES as u64 {
                return Err("Превышен лимит размера WS-кадра ComfyUI".into());
            }
            len = l64 as usize;
        }
        if len > MAX_WS_FRAME_BYTES {
            return Err("Превышен лимит размера WS-кадра ComfyUI".into());
        }
        let mask_key = if masked {
            Some(self.read_exact_buffered(4, timeout).await?)
        } else {
            None
        };
        let mut payload = self.read_exact_buffered(len, timeout).await?;
        if let Some(mk) = mask_key {
            for (i, b) in payload.iter_mut().enumerate() {
                *b ^= mk[i % 4];
            }
        }
        match opcode {
            0x8 => Err("WS closed by server".into()),
            0x9 => {
                // Ping -> send masked Pong
                let _ = self.send_pong(&payload).await;
                Ok(None)
            }
            0x1 => {
                // Text frame (ComfyUI JSON event)
                let Ok(v) = serde_json::from_slice::<Value>(&payload) else {
                    return Ok(None);
                };
                let ev_type = v["type"].as_str().unwrap_or("");
                let data = &v["data"];
                let pid = data["prompt_id"].as_str().map(ToString::to_string);
                match ev_type {
                    "progress" => Ok(Some(ComfyWsEvent::Progress {
                        value: data["value"].as_u64().unwrap_or(0),
                        max: data["max"].as_u64().unwrap_or(1).max(1),
                        prompt_id: pid,
                    })),
                    "executing" => Ok(Some(ComfyWsEvent::Executing {
                        node: data["node"].as_str().map(ToString::to_string),
                        prompt_id: pid,
                    })),
                    "executed" => Ok(Some(ComfyWsEvent::Executed)),
                    "execution_error" => Ok(Some(ComfyWsEvent::ExecutionError {
                        prompt_id: pid.unwrap_or_default(),
                        message: data["exception_message"]
                            .as_str()
                            .unwrap_or("Ошибка исполнения узла ComfyUI")
                            .to_string(),
                    })),
                    "execution_interrupted" => Ok(Some(ComfyWsEvent::ExecutionInterrupted {
                        prompt_id: pid.unwrap_or_default(),
                    })),
                    _ => Ok(None),
                }
            }
            _ => Ok(None), // Ignore binary previews & pong frames
        }
    }

    async fn send_pong(&mut self, payload: &[u8]) -> std::io::Result<()> {
        let len = payload.len().min(125);
        let mut frame = Vec::with_capacity(6 + len);
        frame.push(0x8A); // FIN + Pong
        frame.push(0x80 | (len as u8)); // MASKED
        let mask = [0x12u8, 0x34, 0x56, 0x78];
        frame.extend_from_slice(&mask);
        for (i, &b) in payload[..len].iter().enumerate() {
            frame.push(b ^ mask[i % 4]);
        }
        self.stream.write_all(&frame).await
    }
}

/// Pure-Rust SHA-1 strictly for RFC 6455 `Sec-WebSocket-Accept` handshake validation.
fn compute_ws_accept(ws_key: &str) -> String {
    const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    let mut msg = Vec::with_capacity(ws_key.len() + GUID.len() + 64);
    msg.extend_from_slice(ws_key.as_bytes());
    msg.extend_from_slice(GUID.as_bytes());
    let bit_len = (msg.len() as u64) * 8;
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut h = [
        0x67452301u32,
        0xEFCDAB89u32,
        0x98BADCFEu32,
        0x10325476u32,
        0xC3D2E1F0u32,
    ];
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDCu32),
                _ => (b ^ c ^ d, 0xCA62C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut digest = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        digest[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    BASE64.encode(digest)
}
