use crate::{bootstrap, updates, AppState};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use miko_translator::{
    assess_hardware_fit_for_model, build_ollama_modelfile, extract_gguf_quant,
    find_recommended_model, infer_model_family, inference_profile_for_model, is_auxiliary_mmproj,
    is_auxiliary_mtp, is_auxiliary_non_model, parse_hf_repo_input, parse_split_gguf_part,
    recommended_n_cpu_moe, suggest_ollama_tag_for_hf, validate_hf_gguf_filename,
    validate_ollama_tag, ModelFamily,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct LlamaInstallProgress {
    pub status: String, // "idle" | "running" | "completed" | "error"
    pub progress_pct: u8,
    pub message: String,
    pub error: Option<String>,
    pub tag_name: Option<String>,
}

impl Default for LlamaInstallProgress {
    fn default() -> Self {
        Self {
            status: "idle".to_string(),
            progress_pct: 0,
            message: "Ожидание".to_string(),
            error: None,
            tag_name: None,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct HfInspectFileGroup {
    pub id: String,
    pub display_name: String,
    pub quant: String,
    pub files: Vec<String>,
    pub sha256s: Vec<Option<String>>,
    pub total_size_bytes: u64,
    pub total_size_gb: f64,
    pub shard_count: usize,
    pub fit_tier: String,
    pub fit_badge: String,
    pub fit_note: String,
    pub low_quant_warn: bool,
    pub is_moe: bool,
    pub recommended_n_cpu_moe: u32,
    pub suggested_ollama_tag: String,
}

#[derive(Debug, Deserialize)]
pub struct HfInspectPayload {
    pub repo_or_url: String,
    pub hf_token: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct HfDownloadPayload {
    pub repo: String,
    pub files: Vec<String>,
    pub target_backend: Option<String>, // "llamacpp" | "ollama" | "download_only"
    pub ollama_tag: Option<String>,
    pub delete_gguf_after_ollama_import: Option<bool>,
    pub set_as_default: Option<bool>,
    pub set_as_fallback: Option<bool>,
    pub num_ctx: Option<u32>,
    pub hf_token: Option<String>,
    #[serde(default)]
    pub download_mmproj: Option<bool>,
    #[serde(default)]
    pub download_mtp: Option<bool>,
    #[serde(default)]
    pub mmproj_repo: Option<String>,
    #[serde(default)]
    pub mmproj_file: Option<String>,
    #[serde(default)]
    pub mtp_repo: Option<String>,
    #[serde(default)]
    pub mtp_file: Option<String>,
}

#[derive(Debug, Clone)]
struct AuxiliaryDownloadSpec {
    repo: String,
    rfilename: String,
    label: &'static str,
}

#[derive(Debug, Deserialize)]
pub struct HfImportOllamaPayload {
    pub rel_path: String,
    pub ollama_tag: Option<String>,
    pub delete_after_import: Option<bool>,
    pub set_as_default: Option<bool>,
    pub num_ctx: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct LlamaWarmupPayload {
    pub model: String,
}

#[derive(Debug, Clone)]
struct HfSiblingMeta {
    rfilename: String,
    size_bytes: u64,
    sha256: Option<String>,
}

fn build_direct_http_client(timeout_secs: u64) -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .unwrap_or_default()
}

// Model repositories may redirect. Local service requests must stay on loopback.
fn ollama_client(timeout_secs: u64) -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .expect("loopback Ollama client")
}

fn resolve_effective_hf_token(state: &AppState, override_tok: Option<&str>) -> Option<String> {
    if let Some(t) = override_tok.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(t.to_string());
    }
    if let Ok(cfg) = state.config.read() {
        let t = cfg.hf_token.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    for env_k in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = std::env::var(env_k) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

async fn fetch_hf_repo_siblings(
    client: &reqwest::Client,
    repo: &str,
    hf_token: Option<&str>,
) -> Result<Vec<HfSiblingMeta>, String> {
    let api_url = format!("https://huggingface.co/api/models/{repo}?blobs=true");
    let mut req = client
        .get(&api_url)
        .header("User-Agent", "MikoMangaStudio-Rust/7.0");
    if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok.trim());
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Не удалось подключиться к Hugging Face API: {e}"))?;
    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        return Err(
            "Репозиторий закрыт (gated/private) — укажите HF Token в настройках Hugging Face."
                .to_string(),
        );
    }
    if status == reqwest::StatusCode::NOT_FOUND {
        return Err(format!("Репозиторий '{repo}' не найден на Hugging Face."));
    }
    if !status.is_success() {
        return Err(format!("Hugging Face API вернул HTTP {status}"));
    }

    let val: Value = resp
        .json()
        .await
        .map_err(|e| format!("Ошибка разбора ответа Hugging Face API: {e}"))?;
    let siblings = val
        .get("siblings")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "В ответе Hugging Face отсутствует список файлов".to_string())?;

    let mut out = Vec::new();
    for item in siblings {
        let Some(rfilename) = item.get("rfilename").and_then(|v| v.as_str()) else {
            continue;
        };
        if !rfilename.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let lfs_obj = item.get("lfs");
        let size_bytes = lfs_obj
            .and_then(|l| l.get("size"))
            .and_then(|v| v.as_u64())
            .or_else(|| item.get("size").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        let sha256 = lfs_obj
            .and_then(|l| l.get("sha256"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| s.len() == 64);
        out.push(HfSiblingMeta {
            rfilename: rfilename.to_string(),
            size_bytes,
            sha256,
        });
    }
    Ok(out)
}

fn quant_rank_score(quant: &str, low_quant_warn: bool) -> i32 {
    let q = quant.to_ascii_uppercase();
    if low_quant_warn {
        return 10;
    }
    if q.contains("Q6_K") {
        return 100;
    }
    if q.contains("Q8") {
        return 90;
    }
    if q.contains("Q5_K_M") || q.contains("Q5_K_P") {
        return 80;
    }
    if q.contains("Q5") {
        return 70;
    }
    50
}

fn group_hf_siblings(
    repo: &str,
    siblings: &[HfSiblingMeta],
    hint: Option<&str>,
) -> (Vec<HfInspectFileGroup>, Vec<Value>, Vec<Value>) {
    let mut aux_mmproj = Vec::new();
    let mut aux_mtp = Vec::new();

    struct Accum {
        display_name: String,
        quant: String,
        parts: Vec<(u32, HfSiblingMeta)>,
        expected_total_shards: Option<u32>,
    }
    let mut groups: BTreeMap<String, Accum> = BTreeMap::new();

    for s in siblings {
        let leaf = Path::new(&s.rfilename)
            .file_name()
            .and_then(|x| x.to_str())
            .unwrap_or(&s.rfilename);
        let gb = ((s.size_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;

        if is_auxiliary_mmproj(leaf) {
            aux_mmproj.push(json!({
                "repo": repo,
                "rfilename": s.rfilename,
                "size_gb": gb,
            }));
            continue;
        }
        if is_auxiliary_mtp(leaf) {
            aux_mtp.push(json!({
                "repo": repo,
                "rfilename": s.rfilename,
                "size_gb": gb,
            }));
            continue;
        }
        if is_auxiliary_non_model(leaf) {
            continue;
        }

        if let Some((stem, part, total)) = parse_split_gguf_part(leaf) {
            let parent = Path::new(&s.rfilename)
                .parent()
                .and_then(|p| p.to_str())
                .unwrap_or("")
                .replace('\\', "/");
            let key = if parent.is_empty() {
                format!("split:{stem}")
            } else {
                format!("split:{parent}/{stem}")
            };
            let quant = extract_gguf_quant(leaf);
            let acc = groups.entry(key).or_insert_with(|| Accum {
                display_name: format!("{stem}.gguf ({total} частей)"),
                quant,
                parts: Vec::new(),
                expected_total_shards: Some(total),
            });
            acc.parts.push((part, s.clone()));
        } else {
            let quant = extract_gguf_quant(leaf);
            groups.insert(
                format!("single:{}", s.rfilename),
                Accum {
                    display_name: s.rfilename.clone(),
                    quant,
                    parts: vec![(1, s.clone())],
                    expected_total_shards: None,
                },
            );
        }
    }

    let hint_low = hint.map(|h| h.to_ascii_lowercase());
    let mut out = Vec::new();
    for mut acc in groups.into_values() {
        acc.parts.sort_by_key(|(p, _)| *p);
        if let Some(exp) = acc.expected_total_shards {
            if acc.parts.len() != exp as usize {
                continue;
            }
        }
        let total_size_bytes: u64 = acc.parts.iter().map(|(_, m)| m.size_bytes).sum();
        let total_size_gb =
            ((total_size_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
        let files: Vec<String> = acc.parts.iter().map(|(_, m)| m.rfilename.clone()).collect();
        let sha256s: Vec<Option<String>> =
            acc.parts.iter().map(|(_, m)| m.sha256.clone()).collect();
        let first_file = files.first().cloned().unwrap_or_default();
        let model_hint = format!("{repo}/{first_file}");
        let fit = assess_hardware_fit_for_model(&model_hint, total_size_bytes, &acc.quant, true);
        let prof = inference_profile_for_model(&model_hint, None);
        let n_cpu_moe = recommended_n_cpu_moe(&model_hint, total_size_bytes, 0);
        let tag = suggest_ollama_tag_for_hf(repo, &first_file, &acc.quant);
        out.push(HfInspectFileGroup {
            id: first_file,
            display_name: acc.display_name,
            quant: acc.quant,
            shard_count: files.len(),
            files,
            sha256s,
            total_size_bytes,
            total_size_gb,
            fit_tier: fit.tier.to_string(),
            fit_badge: fit.badge.to_string(),
            fit_note: fit.note.to_string(),
            low_quant_warn: fit.low_quant_warn,
            is_moe: prof.is_moe,
            recommended_n_cpu_moe: n_cpu_moe,
            suggested_ollama_tag: tag,
        });
    }

    out.sort_by(|a, b| {
        let a_hint = hint_low
            .as_ref()
            .is_some_and(|h| a.display_name.to_ascii_lowercase().contains(h));
        let b_hint = hint_low
            .as_ref()
            .is_some_and(|h| b.display_name.to_ascii_lowercase().contains(h));
        b_hint
            .cmp(&a_hint)
            .then_with(|| {
                quant_rank_score(&b.quant, b.low_quant_warn)
                    .cmp(&quant_rank_score(&a.quant, a.low_quant_warn))
            })
            .then_with(|| b.total_size_bytes.cmp(&a.total_size_bytes))
    });

    (out, aux_mmproj, aux_mtp)
}

fn companion_static_gguf_repo(repo: &str) -> Option<String> {
    let trimmed = repo.trim();
    if trimmed.len() > 8 && trimmed[trimmed.len() - 8..].eq_ignore_ascii_case("-i1-gguf") {
        let prefix = &trimmed[..trimmed.len() - 8];
        return Some(format!("{prefix}-GGUF"));
    }
    None
}

fn pick_recommended_mmproj(items: &[Value]) -> Option<Value> {
    items
        .iter()
        .max_by_key(|item| {
            let name = item
                .get("rfilename")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let q = if name.contains("q8_0") {
                3u8
            } else if name.contains("bf16") {
                2
            } else if name.contains("f16") {
                1
            } else {
                0
            };
            (q, std::cmp::Reverse(name))
        })
        .cloned()
}

fn pick_recommended_mtp(repo: &str, aux_mtp: &[Value]) -> Option<Value> {
    if let Some(first) = aux_mtp.first() {
        return Some(first.clone());
    }
    let norm = repo.to_ascii_lowercase().replace('_', "-");
    if norm.contains("26b-a4b")
        && (norm.contains("gemma-4") || norm.contains("gemma4") || norm.contains("g4-"))
    {
        return Some(json!({
            "repo": "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP",
            "rfilename": "mtp-gemma-4-26B-A4B-it.gguf",
            "size_gb": 0.24,
        }));
    }
    None
}

pub async fn post_hf_inspect(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<HfInspectPayload>,
) -> Response {
    let (repo, hint) = match parse_hf_repo_input(&payload.repo_or_url) {
        Ok(v) => v,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
        }
    };
    let tok = resolve_effective_hf_token(&state, payload.hf_token.as_deref());
    let client = build_direct_http_client(20);
    let siblings = match fetch_hf_repo_siblings(&client, &repo, tok.as_deref()).await {
        Ok(s) => s,
        Err(msg) => {
            return (StatusCode::BAD_GATEWAY, Json(json!({ "detail": msg }))).into_response();
        }
    };
    if siblings.is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({
                "detail": format!("В репозитории '{repo}' не найдено ни одного .gguf файла.")
            })),
        )
            .into_response();
    }

    let (groups, mut aux_mmproj, aux_mtp) = group_hf_siblings(&repo, &siblings, hint.as_deref());
    if aux_mmproj.is_empty() {
        if let Some(companion) = companion_static_gguf_repo(&repo) {
            if let Ok(comp_sibs) = fetch_hf_repo_siblings(&client, &companion, tok.as_deref()).await
            {
                let (_, comp_mm, _) = group_hf_siblings(&companion, &comp_sibs, None);
                aux_mmproj.extend(comp_mm);
            }
        }
    }
    let recommended_mmproj = pick_recommended_mmproj(&aux_mmproj);
    let recommended_mtp = pick_recommended_mtp(&repo, &aux_mtp);
    let local_num_ctx = state.config.read().map(|c| c.local_num_ctx).unwrap_or(4096);
    let prof = inference_profile_for_model(&repo, Some(local_num_ctx));
    let modelfile_preview = build_ollama_modelfile(
        Path::new("models/gguf/<model>.gguf"),
        &repo,
        Some(local_num_ctx),
    )
    .unwrap_or_default();

    Json(json!({
        "status": "ok",
        "repo": repo,
        "hint": hint,
        "family": prof.family.as_str(),
        "is_moe": prof.is_moe,
        "recommended_profile": prof,
        "modelfile_preview": modelfile_preview,
        "gguf_groups": groups,
        "auxiliary_mmproj": aux_mmproj,
        "auxiliary_mtp": aux_mtp,
        "recommended_mmproj": recommended_mmproj,
        "recommended_mtp": recommended_mtp,
    }))
    .into_response()
}

fn sanitize_repo_subdir(repo: &str) -> String {
    repo.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn format_eta_short(secs: u64) -> String {
    if secs < 60 {
        format!("{secs}с")
    } else if secs < 3600 {
        format!("{}м {}с", secs / 60, secs % 60)
    } else {
        format!("{}ч {}м", secs / 3600, (secs % 3600) / 60)
    }
}

struct Downloaded {
    paths: Vec<PathBuf>,
    relative: Vec<String>,
    changes: Vec<(PathBuf, PathBuf)>,
}

fn validate_gguf(path: &Path, size: u64) -> Result<(), String> {
    use std::io::Read;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let mut header = [0u8; 24];
    if len < 24
        || (size != 0 && len != size)
        || file.read_exact(&mut header).is_err()
        || &header[..4] != b"GGUF"
        || !matches!(u32::from_le_bytes(header[4..8].try_into().unwrap()), 2 | 3)
        || u64::from_le_bytes(header[8..16].try_into().unwrap()) == 0
    {
        return Err(format!(
            "Неверный размер или заголовок GGUF — {}",
            path.display()
        ));
    }
    Ok(())
}

fn check_parts(files: &[String]) -> Result<(), String> {
    let first = files.first().ok_or("Пустой список файлов GGUF")?;
    if let Some((stem, _, count)) = parse_split_gguf_part(first) {
        if files.len() != count as usize
            || files
                .iter()
                .enumerate()
                .any(|(i, f)| parse_split_gguf_part(f) != Some((stem.clone(), i as u32 + 1, count)))
        {
            return Err("Нужны все части одной модели GGUF в порядке нумерации".into());
        }
    } else if files.len() != 1 {
        return Err("Выберите одну модель GGUF".into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn download_hf_files_with_resume(
    state: &Arc<AppState>,
    client: &reqwest::Client,
    repo: &str,
    files: &[String],
    expected_sha256s: &[Option<String>],
    expected_sizes: &[u64],
    hf_token: Option<&str>,
    display_model: &str,
    target_backend: &str,
) -> Result<Downloaded, String> {
    check_parts(files)?;
    let partials = state
        .base_dir
        .join("models/.partial")
        .join(sanitize_repo_subdir(repo));
    fs::create_dir_all(&partials).map_err(|e| e.to_string())?;
    let mut changes = Vec::new();
    let gguf_root = state.base_dir.join("models").join("gguf");
    fs::create_dir_all(&gguf_root)
        .map_err(|e| format!("Не удалось создать папку models/gguf: {e}"))?;

    let is_split = files.len() > 1;
    let target_dir = if is_split {
        let sub = gguf_root.join(sanitize_repo_subdir(repo));
        fs::create_dir_all(&sub)
            .map_err(|e| format!("Не удалось создать подпапку для split-GGUF: {e}"))?;
        sub
    } else {
        gguf_root.clone()
    };

    let mut local_paths = Vec::with_capacity(files.len());
    let mut rel_paths = Vec::with_capacity(files.len());
    let total_known_all = expected_sizes
        .iter()
        .try_fold(0u64, |n, s| n.checked_add(*s))
        .ok_or("Слишком большой размер GGUF")?;
    let needed = files
        .iter()
        .zip(expected_sizes)
        .map(|(f, size)| {
            let leaf = Path::new(f).file_name().unwrap_or_default();
            if target_dir
                .join(leaf)
                .metadata()
                .is_ok_and(|m| m.len() == *size)
            {
                return 0;
            }
            let part = partials.join(format!("{}.part", leaf.to_string_lossy()));
            size.saturating_sub(part.metadata().map(|m| m.len()).unwrap_or(0))
        })
        .sum();
    updates::check_space(&partials, needed)?;
    let mut finished_prior_bytes: u64 = 0;

    for (idx, rfilename) in files.iter().enumerate() {
        let valid_rf = validate_hf_gguf_filename(rfilename)?;
        let leaf = Path::new(&valid_rf)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty() && *s != "." && *s != "..")
            .ok_or_else(|| format!("Некорректное имя файла: '{valid_rf}'"))?;
        let final_path = target_dir.join(leaf);
        let part_path = partials.join(format!("{leaf}.part"));
        let rel_str = final_path
            .strip_prefix(&gguf_root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| leaf.to_string());

        let exp_sha = expected_sha256s.get(idx).and_then(|o| o.as_deref());
        let exp_sz = expected_sizes.get(idx).copied().unwrap_or(0);

        if exp_sha.is_none()
            && final_path.is_file()
            && exp_sz != final_path.metadata().map_err(|e| e.to_string())?.len()
            && target_backend == "download_only"
        {
            return Err(format!(
                "Нет SHA-256 для замены существующего {leaf} без запуска"
            ));
        }
        let mut already_ok = false;
        if final_path.is_file()
            && (exp_sz > 0 || exp_sha.is_some())
            && validate_gguf(&final_path, exp_sz).is_ok()
        {
            if let Some(sha) = exp_sha {
                if let Ok(mut st) = state.ollama_pull_state.write() {
                    st.message = format!("Проверка кэша SHA-256 ({leaf})...");
                }
                let fp_clone = final_path.clone();
                if let Ok(Ok(actual_sha)) =
                    tokio::task::spawn_blocking(move || bootstrap::compute_file_sha256(&fp_clone))
                        .await
                {
                    if actual_sha.eq_ignore_ascii_case(sha) {
                        already_ok = true;
                    }
                }
            } else {
                already_ok = true;
            }
        }

        if !already_ok {
            if state.hf_cancel_flag.load(Ordering::Relaxed) {
                return Err("CANCELLED".to_string());
            }
            let encoded_path = valid_rf
                .split('/')
                .map(urlencoding_segment)
                .collect::<Vec<_>>()
                .join("/");
            let dl_url = format!("https://huggingface.co/{repo}/resolve/main/{encoded_path}");

            let mut existing_len = part_path.metadata().map(|m| m.len()).unwrap_or(0);
            if exp_sz > 0 && existing_len > exp_sz {
                let _ = fs::remove_file(&part_path);
                existing_len = 0;
            }

            let mut req = client
                .get(&dl_url)
                .header("User-Agent", "MikoMangaStudio-Rust/7.0");
            if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
                req = req.bearer_auth(tok.trim());
            }
            if existing_len > 0 {
                req = req.header("Range", format!("bytes={existing_len}-"));
            }

            let mut resp = req
                .send()
                .await
                .map_err(|e| format!("Ошибка сети при скачивании {leaf}: {e}"))?;

            if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
                let _ = fs::remove_file(&part_path);
                existing_len = 0;
                let mut retry_req = client
                    .get(&dl_url)
                    .header("User-Agent", "MikoMangaStudio-Rust/7.0");
                if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
                    retry_req = retry_req.bearer_auth(tok.trim());
                }
                resp = retry_req
                    .send()
                    .await
                    .map_err(|e| format!("Ошибка повторного запроса {leaf}: {e}"))?;
            }

            if !resp.status().is_success() {
                return Err(format!(
                    "Hugging Face вернул HTTP {} при скачивании {leaf}",
                    resp.status()
                ));
            }

            let is_partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
            if !is_partial {
                existing_len = 0;
            }
            let file_total = resp
                .content_length()
                .map(|cl| cl + existing_len)
                .unwrap_or(exp_sz);
            if file_total == 0 || (exp_sz > 0 && file_total != exp_sz) {
                return Err(format!("Неверный размер загрузки {leaf}"));
            }
            updates::check_space(&partials, file_total.saturating_sub(existing_len))?;
            let overall_total = if total_known_all > 0 {
                total_known_all
            } else {
                file_total
            };

            let mut out_f = if is_partial && existing_len > 0 {
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&part_path)
                    .map_err(|e| format!("Ошибка открытия .part файла: {e}"))?
            } else {
                File::create(&part_path).map_err(|e| format!("Ошибка создания .part файла: {e}"))?
            };

            let mut file_done = existing_len;
            let session_start = Instant::now();
            let mut last_tick = Instant::now();

            while let Some(chunk) = resp
                .chunk()
                .await
                .map_err(|e| format!("Обрыв загрузки {leaf} (можно продолжить докачкой): {e}"))?
            {
                if state.hf_cancel_flag.load(Ordering::Relaxed) {
                    let _ = out_f.flush();
                    return Err("CANCELLED".to_string());
                }
                out_f
                    .write_all(&chunk)
                    .map_err(|e| format!("Ошибка записи {leaf}: {e}"))?;
                file_done += chunk.len() as u64;

                if last_tick.elapsed() >= Duration::from_millis(250) {
                    last_tick = Instant::now();
                    let total_done = finished_prior_bytes + file_done;
                    let elapsed_s = session_start.elapsed().as_secs_f64().max(0.05);
                    let session_bytes = file_done.saturating_sub(existing_len);
                    let speed_mbps = (session_bytes as f64 / (1024.0 * 1024.0)) / elapsed_s;
                    let dl_gb =
                        ((total_done as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
                    let tot_gb = ((overall_total as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0)
                        .round()
                        / 100.0;
                    let pct = if overall_total > 0 {
                        ((total_done as f64 / overall_total as f64) * 99.0)
                            .round()
                            .clamp(1.0, 99.0) as u8
                    } else {
                        5
                    };
                    let eta_str = if speed_mbps > 0.05 && overall_total > total_done {
                        let rem_mb = (overall_total - total_done) as f64 / (1024.0 * 1024.0);
                        format!(
                            " · осталось ~{}",
                            format_eta_short((rem_mb / speed_mbps) as u64)
                        )
                    } else {
                        String::new()
                    };
                    let part_hint = if files.len() > 1 {
                        format!(" [{}/{}]", idx + 1, files.len())
                    } else {
                        String::new()
                    };
                    if let Ok(mut st) = state.ollama_pull_state.write() {
                        st.model = display_model.to_string();
                        st.target_backend = target_backend.to_string();
                        st.progress_pct = pct;
                        st.downloaded_gb = dl_gb;
                        st.total_gb = tot_gb;
                        st.speed_mbps = (speed_mbps * 10.0).round() / 10.0;
                        st.message = format!(
                            "Скачивание{part_hint}: {dl_gb} / {tot_gb} ГБ ({:.1} МБ/с{eta_str})",
                            speed_mbps
                        );
                    }
                }
            }
            out_f.flush().map_err(|e| e.to_string())?;
            drop(out_f);

            if let Some(sha) = exp_sha {
                if let Ok(mut st) = state.ollama_pull_state.write() {
                    st.message = format!("Проверка целостности SHA-256 ({leaf})...");
                }
                let p_clone = part_path.clone();
                let actual =
                    tokio::task::spawn_blocking(move || bootstrap::compute_file_sha256(&p_clone))
                        .await
                        .map_err(|e| format!("Ошибка потока проверки SHA-256: {e}"))??;
                if !actual.eq_ignore_ascii_case(sha) {
                    let _ = fs::remove_file(&part_path);
                    return Err(format!("Контрольная сумма SHA-256 не совпала для {leaf}"));
                }
            }

            if let Err(err) = validate_gguf(&part_path, file_total) {
                let _ = fs::remove_file(&part_path);
                return Err(err);
            }
            changes.push((part_path, final_path.clone()));
            finished_prior_bytes += file_done;
        } else {
            finished_prior_bytes += final_path.metadata().map(|m| m.len()).unwrap_or(exp_sz);
        }

        local_paths.push(final_path);
        rel_paths.push(rel_str);
    }

    Ok(Downloaded {
        paths: local_paths,
        relative: rel_paths,
        changes,
    })
}

fn urlencoding_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len());
    for b in seg.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

async fn ensure_ollama_daemon_running(client: &reqwest::Client) -> Result<(), String> {
    if client
        .get("http://127.0.0.1:11434/api/tags")
        .timeout(Duration::from_secs(2))
        .send()
        .await
        .is_ok()
    {
        return Ok(());
    }
    let mut cmd = Command::new("ollama");
    cmd.arg("serve")
        .env("OLLAMA_HOST", "127.0.0.1:11434")
        .env("LLAMA_ARG_CTX_CHECKPOINTS", "0")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.spawn().map_err(|e| {
        format!("Не удалось запустить `ollama serve` (проверьте, установлена ли Ollama): {e}")
    })?;
    for _ in 0..14 {
        tokio::time::sleep(Duration::from_millis(500)).await;
        if client
            .get("http://127.0.0.1:11434/api/tags")
            .timeout(Duration::from_secs(2))
            .send()
            .await
            .is_ok()
        {
            return Ok(());
        }
    }
    Err("Ollama не отвечает на порту 11434 после запуска".to_string())
}

#[allow(clippy::too_many_arguments)]
async fn import_gguf_into_ollama(
    state: &Arc<AppState>,
    lease: &miko_translator::llamacpp::DeviceLease<'_>,
    primary_gguf: &Path,
    all_local_files: &[PathBuf],
    local_tag: &str,
    model_hint: &str,
    num_ctx: u32,
    delete_after_import: bool,
) -> Result<(), String> {
    let valid_tag = validate_ollama_tag(local_tag)?;
    let modelfile_text = build_ollama_modelfile(primary_gguf, model_hint, Some(num_ctx))?;

    let gguf_dir = state.base_dir.join("models").join("gguf");
    fs::create_dir_all(&gguf_dir).map_err(|e| e.to_string())?;
    let safe_mf: String = valid_tag
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mf_path = gguf_dir.join(format!("Modelfile.{safe_mf}"));
    fs::write(&mf_path, &modelfile_text)
        .map_err(|e| format!("Не удалось записать Modelfile: {e}"))?;

    let local_client = ollama_client(10);
    ensure_ollama_daemon_running(&local_client).await?;
    if infer_model_family(model_hint) == ModelFamily::Qwen4
        || infer_model_family(&valid_tag) == ModelFamily::Qwen4
    {
        check_qwen4_ollama_version(&local_client).await?;
    }

    let tag_owned = valid_tag.clone();
    let mf_clone = mf_path.clone();
    use miko_core::storage::operations::{Outcome, Resource};
    let work = lease.start(Resource::Ollama, 0)?;
    let out = tokio::task::spawn_blocking(move || {
        let mut cmd = Command::new("ollama");
        cmd.args(["create", &tag_owned, "-f"])
            .env("OLLAMA_HOST", "127.0.0.1:11434")
            .arg(&mf_clone);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        cmd.output()
    })
    .await
    .map_err(|_| "Потерян ответ задачи импорта в Ollama")?;
    let Ok(out) = out else {
        work.finish(Outcome::Failed)?;
        return Err("Не удалось запустить импорт в Ollama".into());
    };
    if !out.status.success() {
        work.finish(Outcome::Failed)?;
        return Err("Ollama отклонила импорт модели".into());
    }
    work.finish(Outcome::Done)?;

    if delete_after_import {
        for p in all_local_files {
            fs::remove_file(p).map_err(|e| {
                format!(
                    "Модель импортирована, удалить {} не удалось: {e}",
                    p.display()
                )
            })?;
            if let Some(parent) = p.parent() {
                if parent != gguf_dir {
                    let _ = fs::remove_dir(parent);
                }
            }
        }
    }
    Ok(())
}

async fn resolve_curated_or_hf_files(
    client: &reqwest::Client,
    repo: &str,
    default_filename: &str,
    quant_hint: &str,
    hf_token: Option<&str>,
) -> Result<(Vec<String>, Vec<Option<String>>, Vec<u64>), String> {
    let siblings = fetch_hf_repo_siblings(client, repo, hf_token).await?;
    let (groups, _, _) = group_hf_siblings(repo, &siblings, Some(quant_hint));
    if !default_filename.trim().is_empty() {
        if let Some(exact) = groups.iter().find(|g| {
            g.files
                .iter()
                .any(|f| f.eq_ignore_ascii_case(default_filename.trim()))
        }) {
            let sizes: Vec<u64> = exact
                .files
                .iter()
                .map(|fname| {
                    siblings
                        .iter()
                        .find(|s| s.rfilename == *fname)
                        .map(|s| s.size_bytes)
                        .unwrap_or(0)
                })
                .collect();
            return Ok((exact.files.clone(), exact.sha256s.clone(), sizes));
        }
    }
    if let Some(by_q) = groups.iter().find(|g| {
        g.quant.eq_ignore_ascii_case(quant_hint.trim())
            || g.display_name
                .to_ascii_lowercase()
                .contains(&quant_hint.trim().to_ascii_lowercase())
    }) {
        let sizes: Vec<u64> = by_q
            .files
            .iter()
            .map(|fname| {
                siblings
                    .iter()
                    .find(|s| s.rfilename == *fname)
                    .map(|s| s.size_bytes)
                    .unwrap_or(0)
            })
            .collect();
        return Ok((by_q.files.clone(), by_q.sha256s.clone(), sizes));
    }
    groups
        .into_iter()
        .next()
        .map(|g| {
            let sizes: Vec<u64> = g
                .files
                .iter()
                .map(|fname| {
                    siblings
                        .iter()
                        .find(|s| s.rfilename == *fname)
                        .map(|s| s.size_bytes)
                        .unwrap_or(0)
                })
                .collect();
            (g.files, g.sha256s, sizes)
        })
        .ok_or_else(|| format!("Подходящий .gguf файл в репозитории '{repo}' не найден."))
}

pub async fn post_hf_download(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<HfDownloadPayload>,
) -> Response {
    let (repo, _) = match parse_hf_repo_input(&payload.repo) {
        Ok(v) => v,
        Err(msg) => {
            return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
        }
    };
    if payload.files.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Не выбрано ни одного .gguf файла" })),
        )
            .into_response();
    }
    let mut clean_files = Vec::with_capacity(payload.files.len());
    for f in &payload.files {
        match validate_hf_gguf_filename(f) {
            Ok(vf) => clean_files.push(vf),
            Err(msg) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": msg }))).into_response();
            }
        }
    }

    let backend = payload
        .target_backend
        .as_deref()
        .unwrap_or("llamacpp")
        .trim()
        .to_ascii_lowercase();
    let backend = match backend.as_str() {
        "ollama" | "llamacpp" | "download_only" => backend,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "Недопустимый target_backend (допустимо: llamacpp, ollama, download_only)" })),
            )
                .into_response();
        }
    };

    let custom_tag = match payload
        .ollama_tag
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(t) => match validate_ollama_tag(t) {
            Ok(vt) => Some(vt),
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response();
            }
        },
        None => None,
    };

    {
        let st = state
            .ollama_pull_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if st.status == "downloading" || st.status == "importing" {
            return (
                StatusCode::CONFLICT,
                Json(json!({ "detail": "Другая загрузка модели уже выполняется" })),
            )
                .into_response();
        }
    }

    let Ok(download_slot) = state.download_slot.clone().try_lock_owned() else {
        return (
            StatusCode::CONFLICT,
            Json(json!({"detail":"Уже выполняется загрузка GGUF"})),
        )
            .into_response();
    };
    state.hf_cancel_flag.store(false, Ordering::SeqCst);
    let disp_name = clean_files[0].clone();
    {
        let mut st = state
            .ollama_pull_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *st = bootstrap::OllamaPullProgress {
            status: "downloading".to_string(),
            model: disp_name.clone(),
            repo: repo.clone(),
            target_backend: backend.clone(),
            progress_pct: 1,
            downloaded_gb: 0.0,
            total_gb: 0.0,
            speed_mbps: 0.0,
            message: format!("Подготовка скачивания с Hugging Face ({repo})..."),
            error: None,
        };
    }

    let bg_state = state.clone();
    let hf_token = resolve_effective_hf_token(&state, payload.hf_token.as_deref());
    let set_def = payload.set_as_default.unwrap_or(true);
    let set_fb = payload.set_as_fallback.unwrap_or(false);
    let del_after = payload.delete_gguf_after_ollama_import.unwrap_or(true);
    let num_ctx_ov = payload.num_ctx;
    let mut aux_specs = Vec::new();
    if backend != "ollama" {
        if payload.download_mmproj.unwrap_or(false) {
            if let Some(mm_file) = payload
                .mmproj_file
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let mm_repo = payload
                    .mmproj_repo
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&repo);
                if let (Ok((clean_mm_repo, _)), Ok(clean_mm_file)) = (
                    parse_hf_repo_input(mm_repo),
                    validate_hf_gguf_filename(mm_file),
                ) {
                    aux_specs.push(AuxiliaryDownloadSpec {
                        repo: clean_mm_repo,
                        rfilename: clean_mm_file,
                        label: "mmproj",
                    });
                }
            }
        }
        if payload.download_mtp.unwrap_or(false) {
            if let Some(mtp_file) = payload
                .mtp_file
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let mtp_repo = payload
                    .mtp_repo
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&repo);
                if let (Ok((clean_mtp_repo, _)), Ok(clean_mtp_file)) = (
                    parse_hf_repo_input(mtp_repo),
                    validate_hf_gguf_filename(mtp_file),
                ) {
                    aux_specs.push(AuxiliaryDownloadSpec {
                        repo: clean_mtp_repo,
                        rfilename: clean_mtp_file,
                        label: "mtp",
                    });
                }
            }
        }
    }
    let repo_resp = repo.clone();
    let backend_resp = backend.clone();

    tokio::spawn(async move {
        let _slot = download_slot;
        let res = execute_hf_download_pipeline(
            &bg_state,
            &repo,
            &clean_files,
            &backend,
            custom_tag.as_deref(),
            del_after,
            set_def,
            set_fb,
            num_ctx_ov,
            hf_token.as_deref(),
            &aux_specs,
        )
        .await;
        match res {
            Ok((final_id, aux_note)) => {
                if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                    st.status = "completed".to_string();
                    st.model = final_id.clone();
                    st.progress_pct = 100;
                    st.message = match aux_note {
                        Some(note) if !note.is_empty() => {
                            format!("Модель {final_id} готова к работе! ({note})")
                        }
                        _ => format!("Модель {final_id} готова к работе!"),
                    };
                    st.error = None;
                }
            }
            Err(e) if e == "CANCELLED" => {
                if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                    st.status = "cancelled".to_string();
                    st.message = "Загрузка приостановлена (можно продолжить докачку)".to_string();
                    st.error = None;
                }
            }
            Err(e) => {
                if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                    st.status = "error".to_string();
                    st.error = Some(e.clone());
                    st.message = format!("Ошибка: {e}");
                }
            }
        }
    });

    Json(json!({
        "status": "started",
        "repo": repo_resp,
        "model": disp_name,
        "target_backend": backend_resp,
    }))
    .into_response()
}

#[allow(clippy::too_many_arguments)]
async fn download_single_auxiliary_gguf(
    state: &Arc<AppState>,
    api_client: &reqwest::Client,
    dl_client: &reqwest::Client,
    spec: &AuxiliaryDownloadSpec,
    target_dir: &Path,
    hf_token: Option<&str>,
    target_backend: &str,
) -> Result<String, String> {
    let valid_rf = validate_hf_gguf_filename(&spec.rfilename)?;
    let leaf = Path::new(&valid_rf)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty() && *s != "." && *s != "..")
        .ok_or_else(|| format!("Некорректное имя файла: '{valid_rf}'"))?;

    let siblings = fetch_hf_repo_siblings(api_client, &spec.repo, hf_token).await?;
    let meta = siblings
        .iter()
        .find(|s| s.rfilename.eq_ignore_ascii_case(&valid_rf))
        .ok_or_else(|| format!("Файл '{valid_rf}' не найден в репозитории '{}'", spec.repo))?;
    let exp_sha = meta.sha256.as_deref();
    let exp_sz = meta.size_bytes;

    fs::create_dir_all(target_dir).map_err(|e| e.to_string())?;
    let final_path = target_dir.join(leaf);
    if final_path.is_file()
        && (exp_sz > 0 || exp_sha.is_some())
        && validate_gguf(&final_path, exp_sz).is_ok()
    {
        let cached_ok = if let Some(sha) = exp_sha {
            let fp = final_path.clone();
            tokio::task::spawn_blocking(move || bootstrap::compute_file_sha256(&fp))
                .await
                .ok()
                .and_then(Result::ok)
                .is_some_and(|actual| actual.eq_ignore_ascii_case(sha))
        } else {
            true
        };
        if cached_ok {
            return Ok(leaf.to_string());
        }
    }

    let partials = state
        .base_dir
        .join("models/.partial")
        .join(sanitize_repo_subdir(&spec.repo));
    fs::create_dir_all(&partials).map_err(|e| e.to_string())?;
    let part_path = partials.join(format!("{leaf}.part"));
    let mut existing_len = part_path.metadata().map(|m| m.len()).unwrap_or(0);
    if exp_sz > 0 && existing_len > exp_sz {
        let _ = fs::remove_file(&part_path);
        existing_len = 0;
    }
    updates::check_space(&partials, exp_sz.saturating_sub(existing_len))?;

    let encoded_path = valid_rf
        .split('/')
        .map(urlencoding_segment)
        .collect::<Vec<_>>()
        .join("/");
    let dl_url = format!(
        "https://huggingface.co/{}/resolve/main/{encoded_path}",
        spec.repo
    );
    let mut req = dl_client
        .get(&dl_url)
        .header("User-Agent", "MikoMangaStudio-Rust/7.0");
    if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
        req = req.bearer_auth(tok.trim());
    }
    if existing_len > 0 {
        req = req.header("Range", format!("bytes={existing_len}-"));
    }
    let mut resp = req
        .send()
        .await
        .map_err(|e| format!("Ошибка сети при скачивании {} ({leaf}): {e}", spec.label))?;
    if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        let _ = fs::remove_file(&part_path);
        existing_len = 0;
        let mut retry_req = dl_client
            .get(&dl_url)
            .header("User-Agent", "MikoMangaStudio-Rust/7.0");
        if let Some(tok) = hf_token.filter(|s| !s.trim().is_empty()) {
            retry_req = retry_req.bearer_auth(tok.trim());
        }
        resp = retry_req
            .send()
            .await
            .map_err(|e| format!("Ошибка повторного запроса {leaf}: {e}"))?;
    }
    if !resp.status().is_success() {
        return Err(format!(
            "Hugging Face вернул HTTP {} для {} ({leaf})",
            resp.status(),
            spec.label
        ));
    }
    let is_partial = resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    if !is_partial {
        existing_len = 0;
    }
    let file_total = resp
        .content_length()
        .map(|cl| cl + existing_len)
        .unwrap_or(exp_sz);
    if file_total == 0 || (exp_sz > 0 && file_total != exp_sz) {
        return Err(format!("Неверный размер загрузки {leaf}"));
    }

    let mut out_f = if is_partial && existing_len > 0 {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .map_err(|e| e.to_string())?
    } else {
        File::create(&part_path).map_err(|e| e.to_string())?
    };
    let mut file_done = existing_len;
    let mut last_tick = Instant::now();
    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("Обрыв загрузки {leaf}: {e}"))?
    {
        if state.hf_cancel_flag.load(Ordering::Relaxed) {
            let _ = out_f.flush();
            return Err("CANCELLED".to_string());
        }
        out_f.write_all(&chunk).map_err(|e| e.to_string())?;
        file_done += chunk.len() as u64;
        if last_tick.elapsed() >= Duration::from_millis(250) {
            last_tick = Instant::now();
            if let Ok(mut st) = state.ollama_pull_state.write() {
                st.target_backend = target_backend.to_string();
                st.progress_pct = 99;
                st.message = format!(
                    "Скачивание модуля {} ({leaf}): {:.0} / {:.0} МБ...",
                    spec.label,
                    file_done as f64 / (1024.0 * 1024.0),
                    file_total as f64 / (1024.0 * 1024.0)
                );
            }
        }
    }
    out_f.flush().map_err(|e| e.to_string())?;
    drop(out_f);

    if let Some(sha) = exp_sha {
        let p_clone = part_path.clone();
        let actual = tokio::task::spawn_blocking(move || bootstrap::compute_file_sha256(&p_clone))
            .await
            .map_err(|e| format!("Ошибка потока SHA-256: {e}"))??;
        if !actual.eq_ignore_ascii_case(sha) {
            let _ = fs::remove_file(&part_path);
            return Err(format!("SHA-256 не совпал для {leaf}"));
        }
    }
    if let Err(err) = validate_gguf(&part_path, file_total) {
        let _ = fs::remove_file(&part_path);
        return Err(err);
    }

    let stage = updates::Stage::new(&state.base_dir.join("models"))?;
    let staged = stage.0.join(leaf);
    fs::rename(&part_path, &staged).map_err(|e| e.to_string())?;
    updates::Update::publish(&[(staged, final_path)])?.commit();
    Ok(leaf.to_string())
}

#[allow(clippy::too_many_arguments)]
async fn execute_hf_download_pipeline(
    state: &Arc<AppState>,
    repo: &str,
    files: &[String],
    target_backend: &str,
    custom_ollama_tag: Option<&str>,
    delete_gguf_after_import: bool,
    set_as_default: bool,
    set_as_fallback: bool,
    num_ctx_override: Option<u32>,
    hf_token: Option<&str>,
    aux_specs: &[AuxiliaryDownloadSpec],
) -> Result<(String, Option<String>), String> {
    if target_backend == "ollama"
        && (infer_model_family(repo) == ModelFamily::Qwen4
            || files
                .iter()
                .any(|f| infer_model_family(f) == ModelFamily::Qwen4)
            || custom_ollama_tag.is_some_and(|t| infer_model_family(t) == ModelFamily::Qwen4))
    {
        let local_client = ollama_client(10);
        ensure_ollama_daemon_running(&local_client).await?;
        check_qwen4_ollama_version(&local_client).await?;
    }

    let api_client = build_direct_http_client(20);
    let siblings = fetch_hf_repo_siblings(&api_client, repo, hf_token).await?;
    let mut sha256s = Vec::with_capacity(files.len());
    let mut sizes = Vec::with_capacity(files.len());
    for f in files {
        let meta = siblings.iter().find(|s| s.rfilename == *f);
        sha256s.push(meta.and_then(|m| m.sha256.clone()));
        sizes.push(meta.map(|m| m.size_bytes).unwrap_or(0));
    }

    let dl_client = build_direct_http_client(7200);
    let Downloaded {
        paths: local_paths,
        relative: rel_paths,
        changes,
    } = download_hf_files_with_resume(
        state,
        &dl_client,
        repo,
        files,
        &sha256s,
        &sizes,
        hf_token,
        &files[0],
        target_backend,
    )
    .await?;

    let primary_rel = rel_paths
        .first()
        .ok_or_else(|| "Пустой список относительных путей".to_string())?;

    let eff_num_ctx = num_ctx_override
        .filter(|&v| v >= 1024)
        .unwrap_or_else(|| state.config.read().map(|c| c.local_num_ctx).unwrap_or(4096));

    let manager = state.translator.llamacpp();
    let lease = manager
        .admit(format!("Проверка GGUF · {primary_rel}"))
        .await?;
    if state.hf_cancel_flag.load(Ordering::SeqCst) {
        return Err("CANCELLED".into());
    }
    let stage = updates::Stage::new(&state.base_dir.join("models"))?;
    let mut staged = Vec::new();
    let mut publish = Vec::new();
    for dest in &local_paths {
        let src = changes.iter().find(|(_, p)| p == dest).map(|(s, _)| s);
        let candidate = stage.0.join(dest.file_name().ok_or("Нет имени GGUF")?);
        if let Some(part) = src {
            fs::rename(part, &candidate).map_err(|e| e.to_string())?;
            publish.push((candidate.clone(), dest.clone()));
        } else {
            updates::link_or_copy(dest, &candidate).map_err(|e| e.to_string())?;
        }
        staged.push(candidate);
    }
    if target_backend == "llamacpp"
        && !is_auxiliary_mmproj(primary_rel)
        && !is_auxiliary_mtp(primary_rel)
    {
        if let Ok(mut st) = state.ollama_pull_state.write() {
            st.message = "Пробная загрузка GGUF в llama.cpp…".into();
        }
        manager
            .probe_candidate(&lease, primary_rel, &staged, eff_num_ctx)
            .await?;
    }
    if state.hf_cancel_flag.load(Ordering::SeqCst) {
        return Err("CANCELLED".into());
    }
    let final_model_id = if target_backend == "ollama" {
        let quant = extract_gguf_quant(primary_rel);
        let tag = custom_ollama_tag
            .map(|s| s.to_string())
            .unwrap_or_else(|| suggest_ollama_tag_for_hf(repo, primary_rel, &quant));
        if let Ok(mut st) = state.ollama_pull_state.write() {
            st.status = "importing".to_string();
            st.progress_pct = 99;
            st.message = format!(
                "Создание модели '{tag}' в Ollama (авто-настройка шаблона и параметров)..."
            );
        }
        import_gguf_into_ollama(
            state,
            &lease,
            &staged[0],
            &staged,
            &tag,
            &format!("{repo}/{primary_rel}"),
            eff_num_ctx,
            false,
        )
        .await?;
        format!("ollama::{tag}")
    } else {
        format!("llamacpp::{primary_rel}")
    };

    let aux_target_dir = local_paths
        .first()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| state.base_dir.join("models").join("gguf"));

    if target_backend == "ollama" && delete_gguf_after_import {
        // New candidates disappear with the stage. Remove only verified cache hits on explicit request.
        if publish.is_empty() {
            manager.stop_locked(&lease).await;
            let (status, details) = crate::compat::delete_gguf_files(primary_rel, local_paths);
            if !status.is_success() {
                return Err(format!("Модель импортирована. {}", details["detail"]));
            }
        }
    } else if !publish.is_empty() {
        if publish.iter().any(|(_, dest)| dest.exists()) {
            manager.stop_locked(&lease).await;
        }
        updates::Update::publish(&publish)?.commit();
    }
    let is_pure_ocr = final_model_id.to_ascii_lowercase().contains("glm-ocr");
    if (set_as_default && !is_pure_ocr && target_backend != "download_only") || set_as_fallback {
        if let Ok(mut cfg) = state.config.write() {
            if set_as_default && !is_pure_ocr && target_backend != "download_only" {
                cfg.selected_model = final_model_id.clone();
            }
            if set_as_fallback && !is_pure_ocr {
                cfg.local_fallback_model_multilang = final_model_id.clone();
            }
            state.persist_config_if_enabled(&cfg);
        }
    }

    drop(lease);
    let mut aux_ok_labels: Vec<String> = Vec::new();
    let mut aux_warn_notes: Vec<String> = Vec::new();
    if target_backend != "ollama" && !aux_specs.is_empty() {
        for spec in aux_specs {
            if state.hf_cancel_flag.load(Ordering::Relaxed) {
                aux_warn_notes.push(format!("{} пропущен (отменено)", spec.label));
                break;
            }
            match download_single_auxiliary_gguf(
                state,
                &api_client,
                &dl_client,
                spec,
                &aux_target_dir,
                hf_token,
                target_backend,
            )
            .await
            {
                Ok(_) => aux_ok_labels.push(spec.label.to_string()),
                Err(e) => {
                    tracing::warn!(
                        aux = spec.label,
                        repo = %spec.repo,
                        file = %spec.rfilename,
                        "Не удалось скачать дополнительный модуль (основная модель сохранена): {e}"
                    );
                    aux_warn_notes.push(format!("{}: {e}", spec.label));
                }
            }
        }
    }
    let mut note_parts = Vec::new();
    if !aux_ok_labels.is_empty() {
        note_parts.push(format!("+ {}", aux_ok_labels.join(" + ")));
    }
    if !aux_warn_notes.is_empty() {
        note_parts.push(format!(
            "доп. модуль не скачан: {}",
            aux_warn_notes.join("; ")
        ));
    }
    let aux_note = (!note_parts.is_empty()).then(|| note_parts.join(" · "));

    Ok((final_model_id, aux_note))
}

pub async fn post_hf_cancel(State(state): State<Arc<AppState>>) -> Json<Value> {
    state.hf_cancel_flag.store(true, Ordering::SeqCst);
    Json(json!({ "status": "cancelling" }))
}

pub async fn post_hf_import_ollama(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<HfImportOllamaPayload>,
) -> Response {
    let manager = state.translator.llamacpp();
    let lease = match manager.admit("Импорт в Ollama").await {
        Ok(lease) => lease,
        Err(e) => return (StatusCode::CONFLICT, Json(json!({"detail":e}))).into_response(),
    };
    let Ok((primary_path, _, all_shards)) = manager.resolve_gguf_path(&payload.rel_path) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": format!("Файл GGUF '{}' не найден в models/gguf/", payload.rel_path) })),
        )
            .into_response();
    };
    let quant = extract_gguf_quant(&payload.rel_path);
    let tag = match payload
        .ollama_tag
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(t) => match validate_ollama_tag(t) {
            Ok(vt) => vt,
            Err(e) => {
                return (StatusCode::BAD_REQUEST, Json(json!({ "detail": e }))).into_response();
            }
        },
        None => suggest_ollama_tag_for_hf("local", &payload.rel_path, &quant),
    };
    let num_ctx = payload
        .num_ctx
        .unwrap_or_else(|| state.config.read().map(|c| c.local_num_ctx).unwrap_or(4096));
    let delete_after = payload.delete_after_import.unwrap_or(false);
    if delete_after {
        let st_info = state.translator.llamacpp().status().await;
        if st_info
            .active_model
            .as_deref()
            .is_some_and(|m| m.eq_ignore_ascii_case(payload.rel_path.trim()))
        {
            manager.stop_locked(&lease).await;
        }
    }

    match import_gguf_into_ollama(
        &state,
        &lease,
        &primary_path,
        &all_shards,
        &tag,
        &payload.rel_path,
        num_ctx,
        delete_after,
    )
    .await
    {
        Ok(()) => {
            let full_id = format!("ollama::{tag}");
            if payload.set_as_default.unwrap_or(false) {
                if let Ok(mut cfg) = state.config.write() {
                    cfg.selected_model = full_id.clone();
                    state.persist_config_if_enabled(&cfg);
                }
            }
            Json(json!({
                "status": "ok",
                "ollama_tag": tag,
                "model_id": full_id,
            }))
            .into_response()
        }
        Err(e) => (StatusCode::BAD_GATEWAY, Json(json!({ "detail": e }))).into_response(),
    }
}

fn supports_qwen4(version: &str) -> bool {
    let mut parts = version
        .trim()
        .trim_start_matches('v')
        .split(['.', '-', '+']);
    let mut number = || parts.next()?.parse::<u32>().ok();
    match (number(), number(), number()) {
        (Some(major), Some(minor), Some(patch)) => (major, minor, patch) >= (0, 40, 21),
        _ => false,
    }
}

async fn check_qwen4_ollama_version(client: &reqwest::Client) -> Result<(), String> {
    check_qwen4_ollama_version_at(client, "http://127.0.0.1:11434").await
}

async fn check_qwen4_ollama_version_at(
    client: &reqwest::Client,
    base_url: &str,
) -> Result<(), String> {
    let url = format!("{}/api/version", base_url.trim_end_matches('/'));
    let info = client
        .get(&url)
        .timeout(Duration::from_secs(4))
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|_| "Не удалось проверить версию Ollama. Проверьте, запущена ли Ollama.")?
        .json::<Value>()
        .await
        .map_err(|_| "Ollama не вернула версию.")?;
    let version = info["version"].as_str().unwrap_or("?");
    if !supports_qwen4(version) {
        return Err(format!(
            "Установлена Ollama {version}. Для Qwen4 обновите Ollama до 0.40.21 или новее и перезапустите её."
        ));
    }
    Ok(())
}

/// Умная версия `POST /pull_model`: для HF-моделей и кураторских пресетов качает напрямую через Rust (обход VPN Fake-IP),
/// для чистых тегов библиотеки Ollama (например `glm-ocr:latest`) вызывает локальный `/api/pull`.
pub async fn post_smart_pull_model(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<bootstrap::PullModelPayload>,
) -> Response {
    let raw_model = payload.model.trim();
    let clean_tag = raw_model
        .strip_prefix("ollama::")
        .unwrap_or(raw_model)
        .trim();
    if clean_tag.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": "Не указано имя модели" })),
        )
            .into_response();
    }

    // Reject changes during recovery. Network-only file transfers themselves
    // do not hold the compute queue. GGUF probes/imports acquire it again.
    let recovering = match state.db.operations.current() {
        Ok(None) => false,
        Ok(Some(job)) => {
            job.state == "unknown" || state.translator.llamacpp().device_status().owner.is_none()
        }
        Err(_) => true,
    };
    if recovering {
        return (
            StatusCode::CONFLICT,
            Json(json!({"detail":"Устройство занято или требуется сверка"})),
        )
            .into_response();
    }

    {
        let st = state
            .ollama_pull_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if st.status == "downloading" || st.status == "importing" {
            return (
                StatusCode::CONFLICT,
                Json(json!({ "detail": "Другая модель уже скачивается" })),
            )
                .into_response();
        }
    }

    let rec_opt = find_recommended_model(clean_tag);
    let parsed_hf = parse_hf_repo_input(clean_tag).ok();
    let hf_target: Option<(String, String, String, Option<String>)> = if let Some(rec) = rec_opt {
        if !rec.hf_repo.is_empty() {
            Some((
                rec.hf_repo.to_string(),
                rec.hf_filename.to_string(),
                rec.hf_quant.to_string(),
                Some(rec.local_tag.to_string()),
            ))
        } else {
            None
        }
    } else if clean_tag.to_ascii_lowercase().starts_with("hf.co/") {
        parsed_hf.map(|(repo, hint)| {
            let q = hint.clone().unwrap_or_else(|| "Q6_K".to_string());
            let tag = suggest_ollama_tag_for_hf(&repo, &q, &q);
            (repo, hint.unwrap_or_default(), q, Some(tag))
        })
    } else {
        None
    };

    let backend = payload
        .backend
        .as_deref()
        .unwrap_or("ollama")
        .trim()
        .to_ascii_lowercase();
    let set_def = payload.set_as_default.unwrap_or(true);
    let set_fb = payload.set_as_fallback.unwrap_or(false);
    let del_after = payload.delete_gguf_after_ollama_import.unwrap_or(true);
    let mut curated_aux_specs = Vec::new();
    if backend == "llamacpp" {
        if let Some(rec) = rec_opt {
            if payload.download_mmproj.unwrap_or(true)
                && !rec.mmproj_repo.is_empty()
                && !rec.mmproj_filename.is_empty()
            {
                curated_aux_specs.push(AuxiliaryDownloadSpec {
                    repo: rec.mmproj_repo.to_string(),
                    rfilename: rec.mmproj_filename.to_string(),
                    label: "mmproj",
                });
            }
            if payload.download_mtp.unwrap_or(false)
                && !rec.mtp_repo.is_empty()
                && !rec.mtp_filename.is_empty()
            {
                curated_aux_specs.push(AuxiliaryDownloadSpec {
                    repo: rec.mtp_repo.to_string(),
                    rfilename: rec.mtp_filename.to_string(),
                    label: "mtp",
                });
            }
        }
    }

    if let Some((repo, def_file, quant_hint, custom_tag)) = hf_target {
        let Ok(download_slot) = state.download_slot.clone().try_lock_owned() else {
            return (
                StatusCode::CONFLICT,
                Json(json!({"detail":"Уже выполняется загрузка GGUF"})),
            )
                .into_response();
        };
        state.hf_cancel_flag.store(false, Ordering::SeqCst);
        {
            let mut st = state
                .ollama_pull_state
                .write()
                .unwrap_or_else(|e| e.into_inner());
            *st = bootstrap::OllamaPullProgress {
                status: "downloading".to_string(),
                model: clean_tag.to_string(),
                repo: repo.clone(),
                target_backend: backend.clone(),
                progress_pct: 1,
                downloaded_gb: 0.0,
                total_gb: 0.0,
                speed_mbps: 0.0,
                message: format!("Поиск файла GGUF в {repo} (обход VPN)..."),
                error: None,
            };
        }

        let bg_state = state.clone();
        let hf_tok = resolve_effective_hf_token(&state, None);
        let backend_resp = backend.clone();
        tokio::spawn(async move {
            let _slot = download_slot;
            let api_client = build_direct_http_client(20);
            let res = match resolve_curated_or_hf_files(
                &api_client,
                &repo,
                &def_file,
                &quant_hint,
                hf_tok.as_deref(),
            )
            .await
            {
                Ok((files, _, _)) => {
                    execute_hf_download_pipeline(
                        &bg_state,
                        &repo,
                        &files,
                        if backend == "llamacpp" {
                            "llamacpp"
                        } else {
                            "ollama"
                        },
                        custom_tag.as_deref(),
                        del_after,
                        set_def,
                        set_fb,
                        None,
                        hf_tok.as_deref(),
                        &curated_aux_specs,
                    )
                    .await
                }
                Err(e) => Err(e),
            };
            match res {
                Ok((final_id, aux_note)) => {
                    if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                        st.status = "completed".to_string();
                        st.model = final_id.clone();
                        st.progress_pct = 100;
                        st.message = match aux_note {
                            Some(note) if !note.is_empty() => {
                                format!("Модель {final_id} готова! ({note})")
                            }
                            _ => format!("Модель {final_id} готова!"),
                        };
                        st.error = None;
                    }
                }
                Err(e) if e == "CANCELLED" => {
                    if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                        st.status = "cancelled".to_string();
                        st.message = "Загрузка приостановлена".to_string();
                        st.error = None;
                    }
                }
                Err(e) => {
                    if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                        st.status = "error".to_string();
                        st.error = Some(e.clone());
                        st.message = format!("Ошибка: {e}");
                    }
                }
            }
        });

        return Json(json!({
            "status": "started",
            "model": clean_tag,
            "target_backend": backend_resp,
        }))
        .into_response();
    }

    // Стандартный Ollama Library pull (например glm-ocr:latest, qwen4:35b-a3b)
    let model_owned = clean_tag.to_string();
    {
        let mut st = state
            .ollama_pull_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *st = bootstrap::OllamaPullProgress {
            status: "downloading".to_string(),
            model: model_owned.clone(),
            repo: String::new(),
            target_backend: "ollama".to_string(),
            progress_pct: 1,
            downloaded_gb: 0.0,
            total_gb: 0.0,
            speed_mbps: 0.0,
            message: format!("Подключение к Ollama: {model_owned}..."),
            error: None,
        };
    }

    let bg_state = state.clone();
    let ret_model = model_owned.clone();
    tokio::spawn(async move {
        let client = ollama_client(7200);
        if let Err(e) = ensure_ollama_daemon_running(&client).await {
            if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                st.status = "error".to_string();
                st.error = Some(e.clone());
                st.message = "Сначала установите и запустите Ollama".to_string();
            }
            return;
        }
        if infer_model_family(&model_owned) == ModelFamily::Qwen4 {
            if let Err(error) = check_qwen4_ollama_version(&client).await {
                if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                    st.status = "error".to_string();
                    st.message = error.clone();
                    st.error = Some(error);
                }
                return;
            }
        }
        let res = client
            .post("http://127.0.0.1:11434/api/pull")
            .json(&json!({ "name": model_owned, "stream": true }))
            .send()
            .await;

        let mut resp = match res {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                    st.status = "error".to_string();
                    st.error = Some(format!("Ollama вернула HTTP {}", r.status()));
                    st.message = "Ошибка скачивания из Ollama".to_string();
                }
                return;
            }
            Err(e) => {
                if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                    st.status = "error".to_string();
                    st.error = Some(format!("Ollama недоступна: {e}"));
                    st.message = "Сначала установите и запустите Ollama".to_string();
                }
                return;
            }
        };

        let mut buf = Vec::new();
        let mut confirmed = false;
        while let Ok(Some(chunk)) = resp.chunk().await {
            buf.extend_from_slice(&chunk);
            while let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = buf.drain(..=nl_pos).collect();
                if let Ok(val) = serde_json::from_slice::<Value>(&line_bytes) {
                    if let Some(err_s) = val.get("error").and_then(|v| v.as_str()) {
                        if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                            st.status = "error".to_string();
                            st.error = Some(err_s.to_string());
                            st.message = format!("Ошибка: {err_s}");
                        }
                        return;
                    }
                    let status_txt = val
                        .get("status")
                        .and_then(|v| v.as_str())
                        .unwrap_or("Скачивание...");
                    confirmed = status_txt == "success";
                    let completed = val.get("completed").and_then(|v| v.as_u64()).unwrap_or(0);
                    let total = val.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
                    let pct = if total > 0 {
                        ((completed as f64 / total as f64) * 100.0)
                            .round()
                            .clamp(1.0, 99.0) as u8
                    } else {
                        5
                    };
                    if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                        st.progress_pct = pct;
                        st.downloaded_gb =
                            ((completed as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round()
                                / 100.0;
                        st.total_gb =
                            ((total as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
                        st.message = format!("{status_txt} ({pct}%)");
                    }
                }
            }
        }

        if !confirmed
            && !serde_json::from_slice::<Value>(&buf).is_ok_and(|v| v["status"] == "success")
        {
            if let Ok(mut st) = bg_state.ollama_pull_state.write() {
                st.status = "error".to_string();
                st.message =
                    "Ollama не подтвердила завершение загрузки. Повторите попытку.".to_string();
                st.error = Some(st.message.clone());
            }
            return;
        }
        if set_def || set_fb {
            let full_id = format!("ollama::{model_owned}");
            if let Ok(mut cfg) = bg_state.config.write() {
                if set_def {
                    cfg.selected_model = full_id.clone();
                }
                if set_fb {
                    cfg.local_fallback_model_multilang = full_id;
                }
                bg_state.persist_config_if_enabled(&cfg);
            }
        }
        if let Ok(mut st) = bg_state.ollama_pull_state.write() {
            st.status = "completed".to_string();
            st.progress_pct = 100;
            st.message = format!("Модель {model_owned} готова!");
        }
    });

    Json(json!({
        "status": "started",
        "model": ret_model,
        "target_backend": "ollama",
    }))
    .into_response()
}

pub async fn get_llamacpp_status(State(state): State<Arc<AppState>>) -> Json<Value> {
    let runtime_st = state.translator.llamacpp().status().await;
    let install_st = state
        .llamacpp_install_state
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let ggufs = state.translator.llamacpp().list_local_gguf_models();
    Json(json!({
        "status": "ok",
        "runtime": runtime_st,
        "install": install_st,
        "gguf_count": ggufs.len(),
    }))
}

pub async fn post_llamacpp_unload(State(state): State<Arc<AppState>>) -> Json<Value> {
    let stopped = state.translator.stop_llamacpp_server().await;
    Json(json!({
        "status": "ok",
        "stopped": stopped,
    }))
}

pub async fn post_llamacpp_warmup(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<LlamaWarmupPayload>,
) -> Response {
    let (num_ctx, n_moe, want_vision) = state
        .config
        .read()
        .map(|c| {
            let vision = c.use_image_context
                && matches!(
                    c.pipeline_mode.as_str(),
                    "ultra" | "accuracy" | "hq" | "max" | "high"
                )
                && matches!(c.ultra_proofread_mode.as_str(), "full" | "selective");
            (c.local_num_ctx, c.llamacpp_n_cpu_moe, vision)
        })
        .unwrap_or((4096, 0, false));
    match state
        .translator
        .llamacpp()
        .ensure_running_with_vision(&payload.model, num_ctx, n_moe, want_vision)
        .await
    {
        Ok(url) => {
            let st = state.translator.llamacpp().status().await;
            Json(json!({
                "status": "ok",
                "url": url,
                "runtime": st,
            }))
            .into_response()
        }
        Err(e) => (StatusCode::BAD_GATEWAY, Json(json!({ "detail": e }))).into_response(),
    }
}

pub async fn post_install_llamacpp(State(state): State<Arc<AppState>>) -> Response {
    {
        let mut st = state
            .llamacpp_install_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if st.status == "running" {
            return (
                StatusCode::CONFLICT,
                Json(json!({ "detail": "Установка llama.cpp уже выполняется" })),
            )
                .into_response();
        }
        *st = LlamaInstallProgress {
            status: "running".to_string(),
            progress_pct: 2,
            message: "Поиск последнего релиза ggml-org/llama.cpp...".to_string(),
            error: None,
            tag_name: None,
        };
    }

    let bg_state = state.clone();
    tokio::spawn(async move {
        match install_llamacpp_pipeline(&bg_state).await {
            Ok(tag) => {
                if let Ok(mut st) = bg_state.llamacpp_install_state.write() {
                    st.status = "completed".to_string();
                    st.progress_pct = 100;
                    st.tag_name = Some(tag.clone());
                    st.message = format!("Турбо-движок llama.cpp ({tag}) установлен!");
                    st.error = None;
                }
            }
            Err(e) => {
                if let Ok(mut st) = bg_state.llamacpp_install_state.write() {
                    st.status = "error".to_string();
                    st.error = Some(e.clone());
                    st.message = format!("Ошибка установки llama.cpp: {e}");
                }
            }
        }
    });

    Json(json!({ "status": "started" })).into_response()
}

#[derive(Debug, Clone)]
struct GitHubReleaseAsset {
    digest: Option<String>,
    name: String,
    url: String,
    size: u64,
}

#[derive(Debug, Clone)]
struct GitHubReleaseInfo {
    tag_name: String,
    prerelease: bool,
    draft: bool,
    assets: Vec<GitHubReleaseAsset>,
}

fn extract_cuda_tag_version(low_name: &str) -> String {
    if let Some(rest) = low_name.split("cuda-").nth(1) {
        let ver: String = rest
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        if !ver.is_empty() {
            return ver;
        }
    }
    for marker in ["-cu", "_cu"] {
        if let Some(rest) = low_name.split(marker).nth(1) {
            let ver: String = rest
                .chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect();
            if !ver.is_empty() {
                return ver;
            }
        }
    }
    String::new()
}

fn is_windows_x64_zip(low: &str) -> bool {
    low.ends_with(".zip")
        && low.contains("win")
        && !low.contains("arm64")
        && !low.contains("aarch64")
        && !low.contains("win32")
        && !low.contains("x86-")
        && !low.contains("symbols")
}

fn select_llamacpp_cuda_assets(assets: &[GitHubReleaseAsset]) -> Vec<GitHubReleaseAsset> {
    let mut cuda_main: Vec<(String, &GitHubReleaseAsset)> = Vec::new();
    for a in assets {
        let low = a.name.to_ascii_lowercase();
        let is_llama_bin = low.starts_with("llama-") || low.contains("llama-");
        let is_cudart = low.starts_with("cudart");
        let is_cuda_build = low.contains("cuda") || low.contains("-cu13") || low.contains("-cu12");
        if is_llama_bin && !is_cudart && is_windows_x64_zip(&low) && is_cuda_build {
            let ver = extract_cuda_tag_version(&low);
            cuda_main.push((ver, a));
        }
    }

    cuda_main.sort_by(|(va, aa), (vb, ab)| {
        let score = |v: &str, name: &str| -> u32 {
            let mut s = if v.starts_with("13") {
                300
            } else if v.starts_with("12") {
                200
            } else {
                100
            };
            if name.to_ascii_lowercase().contains("x64") {
                s += 10;
            }
            s
        };
        score(vb, &ab.name)
            .cmp(&score(va, &aa.name))
            .then_with(|| vb.cmp(va))
    });

    if let Some((chosen_ver, main_asset)) = cuda_main.first() {
        let mut out = vec![(*main_asset).clone()];
        let major = chosen_ver.split('.').next().unwrap_or("");
        let cudart_exact = assets.iter().find(|a| {
            let low = a.name.to_ascii_lowercase();
            low.starts_with("cudart")
                && is_windows_x64_zip(&low)
                && !chosen_ver.is_empty()
                && (low.contains(&format!("cuda-{chosen_ver}"))
                    || low.contains(&format!("cu{chosen_ver}")))
        });
        let cudart_major = cudart_exact.or_else(|| {
            assets.iter().find(|a| {
                let low = a.name.to_ascii_lowercase();
                low.starts_with("cudart")
                    && is_windows_x64_zip(&low)
                    && !major.is_empty()
                    && (low.contains(&format!("cuda-{major}"))
                        || low.contains(&format!("cu{major}")))
            })
        });
        if let Some(cudart) = cudart_major {
            out.push(cudart.clone());
        }
        return out;
    }
    Vec::new()
}

fn select_llamacpp_fallback_windows_assets(
    assets: &[GitHubReleaseAsset],
) -> Vec<GitHubReleaseAsset> {
    for pat in ["vulkan", "avx2", "cpu"] {
        if let Some(a) = assets.iter().find(|a| {
            let low = a.name.to_ascii_lowercase();
            (low.starts_with("llama-") || low.contains("llama-"))
                && !low.starts_with("cudart")
                && is_windows_x64_zip(&low)
                && low.contains(pat)
        }) {
            return vec![a.clone()];
        }
    }
    Vec::new()
}

fn pick_llamacpp_release_and_assets(
    releases: &[GitHubReleaseInfo],
    has_nvidia: bool,
) -> Result<(String, Vec<GitHubReleaseAsset>), String> {
    let mut candidates: Vec<&GitHubReleaseInfo> = releases.iter().filter(|r| !r.draft).collect();
    // Сначала стабильные/обычные релизы (в порядке убывания новизны), затем пререлизы если вдруг иных нет
    candidates.sort_by_key(|r| r.prerelease);

    if has_nvidia {
        for rel in &candidates {
            let picked = select_llamacpp_cuda_assets(&rel.assets);
            if !picked.is_empty() {
                return Ok((rel.tag_name.clone(), picked));
            }
        }
    }

    for rel in &candidates {
        let picked = select_llamacpp_fallback_windows_assets(&rel.assets);
        if !picked.is_empty() {
            return Ok((rel.tag_name.clone(), picked));
        }
    }

    let tags_preview = candidates
        .iter()
        .take(5)
        .map(|r| r.tag_name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let first_assets_preview = candidates
        .first()
        .map(|r| {
            r.assets
                .iter()
                .filter(|a| a.name.to_ascii_lowercase().contains("win"))
                .take(6)
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    Err(format!(
        "Не найден подходящий Windows-архив в последних релизах llama.cpp (проверены теги: [{tags_preview}]; win-файлы в свежем: [{first_assets_preview}])"
    ))
}

#[cfg(test)]
fn select_llamacpp_windows_assets(
    assets: &[GitHubReleaseAsset],
    has_nvidia: bool,
) -> Vec<GitHubReleaseAsset> {
    if has_nvidia {
        let cuda = select_llamacpp_cuda_assets(assets);
        if !cuda.is_empty() {
            return cuda;
        }
    }
    select_llamacpp_fallback_windows_assets(assets)
}

fn parse_github_releases_json(val: &Value) -> Vec<GitHubReleaseInfo> {
    let parse_one = |item: &Value| -> Option<GitHubReleaseInfo> {
        let tag_name = item.get("tag_name").and_then(|v| v.as_str())?.to_string();
        let prerelease = item
            .get("prerelease")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let draft = item.get("draft").and_then(|v| v.as_bool()).unwrap_or(false);
        let assets = item
            .get("assets")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|a| {
                        Some(GitHubReleaseAsset {
                            digest: a.get("digest").and_then(Value::as_str).map(str::to_owned),
                            name: a.get("name")?.as_str()?.to_string(),
                            url: a.get("browser_download_url")?.as_str()?.to_string(),
                            size: a.get("size").and_then(|v| v.as_u64()).unwrap_or(0),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(GitHubReleaseInfo {
            tag_name,
            prerelease,
            draft,
            assets,
        })
    };

    if let Some(arr) = val.as_array() {
        arr.iter().filter_map(parse_one).collect()
    } else if val.is_object() {
        parse_one(val).into_iter().collect()
    } else {
        Vec::new()
    }
}

fn verify_asset(asset: &GitHubReleaseAsset, path: &Path) -> Result<(), String> {
    let expected = asset
        .digest
        .as_deref()
        .and_then(|d| d.strip_prefix("sha256:"))
        .filter(|s| s.len() == 64)
        .ok_or_else(|| format!("У {} отсутствует SHA-256 от GitHub", asset.name))?;
    if asset.size == 0
        || path.metadata().map_err(|e| e.to_string())?.len() != asset.size
        || !bootstrap::compute_file_sha256(path)?.eq_ignore_ascii_case(expected)
    {
        return Err(format!("Ошибка размера или SHA-256 архива {}", asset.name));
    }
    Ok(())
}

fn probe_binary(dir: &Path) -> Result<(), String> {
    let mut cmd = Command::new(dir.join("llama-server.exe"));
    cmd.current_dir(dir)
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Пробный запуск llama.cpp: {e}"))?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            return if status.success() {
                Ok(())
            } else {
                Err(format!("Пробный запуск llama.cpp: {status}"))
            };
        }
        if start.elapsed() > Duration::from_secs(30) {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Превышено время запуска llama.cpp".into());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

async fn install_llamacpp_pipeline(state: &Arc<AppState>) -> Result<String, String> {
    let client = build_direct_http_client(1800);
    let mut releases = Vec::new();
    if let Ok(rel_list_resp) = client
        .get("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10")
        .header("User-Agent", "MikoMangaStudio-Rust/7.0")
        .send()
        .await
    {
        if rel_list_resp.status().is_success() {
            if let Ok(val) = rel_list_resp.json::<Value>().await {
                releases = parse_github_releases_json(&val);
            }
        }
    }

    if releases.is_empty() {
        let rel_resp = client
            .get("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
            .header("User-Agent", "MikoMangaStudio-Rust/7.0")
            .send()
            .await
            .map_err(|e| format!("Не удалось запросить GitHub релизы llama.cpp: {e}"))?;
        if !rel_resp.status().is_success() {
            return Err(format!("GitHub API вернул HTTP {}", rel_resp.status()));
        }
        let rel_val: Value = rel_resp
            .json()
            .await
            .map_err(|e| format!("Ошибка разбора ответа GitHub: {e}"))?;
        releases = parse_github_releases_json(&rel_val);
    }

    if releases.is_empty() {
        return Err("GitHub вернул пустой список релизов llama.cpp".to_string());
    }

    let gpu = bootstrap::detect_system_gpu();
    let (tag_name, selected) = pick_llamacpp_release_and_assets(&releases, gpu.has_nvidia)?;
    if let Ok(mut st) = state.llamacpp_install_state.write() {
        st.tag_name = Some(tag_name.clone());
        st.message = format!("Найден релиз {tag_name} — подготовка загрузки...");
    }

    let tools = state.base_dir.join("tools");
    let stage = updates::Stage::new(&tools)?;
    let tools_dir = stage.0.join("llama_cpp");
    let dl_dir = stage.0.join("_dl");
    updates::check_space(
        &tools,
        selected.iter().fold(0u64, |size, a| {
            size.saturating_add(a.size.saturating_mul(5))
        }),
    )?;
    fs::create_dir_all(&dl_dir).map_err(|e| e.to_string())?;

    let total_assets = selected.len();
    for (idx, asset) in selected.iter().enumerate() {
        if asset.name.contains(['/', '\\', ':'])
            || !asset.name.ends_with(".zip")
            || asset.digest.is_none()
            || asset.size == 0
        {
            return Err(format!(
                "Неполные данные архива или отсутствует SHA-256: {}",
                asset.name
            ));
        }
        let zip_path = dl_dir.join(&asset.name);
        let part_path = dl_dir.join(format!("{}.part", asset.name));
        let mut resp = client
            .get(&asset.url)
            .header("User-Agent", "MikoMangaStudio-Rust/7.0")
            .send()
            .await
            .map_err(|e| format!("Ошибка скачивания {}: {e}", asset.name))?;
        if !resp.status().is_success() {
            return Err(format!(
                "Ошибка скачивания {}: HTTP {}",
                asset.name,
                resp.status()
            ));
        }
        let tot_b = resp.content_length().unwrap_or(asset.size);
        let mut f = File::create(&part_path).map_err(|e| e.to_string())?;
        let mut dl_b: u64 = 0;
        let mut last_tick = Instant::now();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("Обрыв загрузки {}: {e}", asset.name))?
        {
            f.write_all(&chunk).map_err(|e| e.to_string())?;
            dl_b += chunk.len() as u64;
            if last_tick.elapsed() >= Duration::from_millis(200) {
                last_tick = Instant::now();
                let frac = if tot_b > 0 {
                    (dl_b as f64 / tot_b as f64).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let pct = (((idx as f64 + frac) / total_assets as f64) * 90.0)
                    .round()
                    .clamp(3.0, 92.0) as u8;
                if let Ok(mut st) = state.llamacpp_install_state.write() {
                    st.progress_pct = pct;
                    st.tag_name = Some(tag_name.clone());
                    st.message = format!(
                        "Скачивание {} ({}/{}): {:.1} МБ...",
                        asset.name,
                        idx + 1,
                        total_assets,
                        dl_b as f64 / (1024.0 * 1024.0)
                    );
                }
            }
        }
        f.flush().map_err(|e| e.to_string())?;
        drop(f);
        verify_asset(asset, &part_path)?;
        fs::rename(&part_path, &zip_path).map_err(|e| e.to_string())?;

        if let Ok(mut st) = state.llamacpp_install_state.write() {
            st.progress_pct = 94;
            st.message = format!("Распаковка {}...", asset.name);
        }
        let zp = zip_path.clone();
        let td = tools_dir.clone();
        tokio::task::spawn_blocking(move || {
            bootstrap::extract_matching_from_zip(&zp, &td, &[".exe", ".dll"])
        })
        .await
        .map_err(|e| e.to_string())??;
        let _ = fs::remove_file(&zip_path);
    }
    let _ = fs::remove_dir_all(&dl_dir);

    if !tools_dir.join("llama-server.exe").is_file() {
        return Err("В распакованном архиве llama.cpp не найден llama-server.exe".to_string());
    }
    let candidate = tools_dir.clone();
    tokio::task::spawn_blocking(move || probe_binary(&candidate))
        .await
        .map_err(|e| e.to_string())??;
    let manager = state.translator.llamacpp();
    let lease = manager.admit("Обновление llama.cpp").await?;
    manager.stop_locked(&lease).await;
    let live = tools.join("llama_cpp");
    let previous = tools.join(format!(
        "llama_cpp.previous-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let replacing = live.is_dir();
    if replacing {
        fs::rename(&live, &previous).map_err(|e| format!("Не удалось сохранить llama.cpp: {e}"))?;
    }
    if let Err(e) = fs::rename(&tools_dir, &live) {
        if replacing {
            fs::rename(&previous, &live).map_err(|err| {
                format!(
                    "Ошибка замены {e}, откат {err}, копия {}",
                    previous.display()
                )
            })?;
        }
        return Err(e.to_string());
    }
    Ok(tag_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_requires_ollama_with_native_support() {
        assert!(!supports_qwen4("0.40.17"));
        assert!(!supports_qwen4("0.40.20"));
        assert!(!supports_qwen4("0.9.99"));
        assert!(!supports_qwen4("unknown"));
        assert!(supports_qwen4("0.40.21"));
        assert!(supports_qwen4("0.40.21-rc1"));
        assert!(supports_qwen4("v0.41.0"));
        assert!(supports_qwen4("1.0.0"));
    }

    #[tokio::test]
    async fn qwen4_version_check_blocks_old_ollama_and_allows_0_40_21() {
        async fn serve_version(body: &'static str) -> String {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                if let Ok((mut stream, _)) = listener.accept().await {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buf = [0u8; 512];
                    let _ = stream.read(&mut buf).await;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                }
            });
            format!("http://{addr}")
        }

        let client = build_direct_http_client(4);
        let old_url = serve_version(r#"{"version":"0.40.17"}"#).await;
        let err = check_qwen4_ollama_version_at(&client, &old_url)
            .await
            .unwrap_err();
        assert!(
            err.contains("0.40.17") && err.contains("0.40.21"),
            "unexpected error: {err}"
        );

        let new_url = serve_version(r#"{"version":"0.40.21"}"#).await;
        check_qwen4_ollama_version_at(&client, &new_url)
            .await
            .expect("0.40.21 should be accepted");
    }

    #[test]
    fn reject_incomplete_gguf_and_unsigned_or_damaged_asset() {
        let stage = updates::Stage::new(&std::env::temp_dir()).unwrap();
        let f = stage.0.join("candidate");
        fs::write(&f, b"abc").unwrap();
        assert!(validate_gguf(&f, 3).is_err());
        let mut asset = mk_asset("candidate.zip");
        asset.size = 3;
        assert!(verify_asset(&asset, &f).is_err());
        asset.digest =
            Some("sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad".into());
        verify_asset(&asset, &f).unwrap();
        fs::write(&f, b"abd").unwrap();
        assert!(verify_asset(&asset, &f).is_err());
        let parts = vec![
            "a-00001-of-00002.gguf".to_string(),
            "a-00002-of-00002.gguf".to_string(),
        ];
        assert!(check_parts(&parts[..1]).is_err());
        check_parts(&parts).unwrap();
    }

    fn mk_asset(name: &str) -> GitHubReleaseAsset {
        GitHubReleaseAsset {
            name: name.to_string(),
            digest: None,
            url: format!("https://example.invalid/{name}"),
            size: 1024,
        }
    }

    #[test]
    fn test_pick_llamacpp_release_skips_incomplete_latest_and_pairs_cudart() {
        let releases = vec![
            // Latest release just tagged, Windows CUDA CI hasn't finished yet (only Linux/macOS/CPU)
            GitHubReleaseInfo {
                tag_name: "b12860".to_string(),
                prerelease: false,
                draft: false,
                assets: vec![
                    mk_asset("llama-b12860-bin-macos-arm64.zip"),
                    mk_asset("llama-b12860-bin-win-cpu-x64.zip"),
                ],
            },
            // Previous release has both CUDA 12 & CUDA 13 Windows x64 + cudart
            GitHubReleaseInfo {
                tag_name: "b12859".to_string(),
                prerelease: false,
                draft: false,
                assets: vec![
                    mk_asset("llama-b12859-bin-win-cuda-12.4-x64.zip"),
                    mk_asset("cudart-llama-bin-win-cuda-12.4-x64.zip"),
                    mk_asset("llama-b12859-bin-win-cuda-13.1-x64.zip"),
                    mk_asset("cudart-llama-bin-win-cuda-13.1-x64.zip"),
                    mk_asset("llama-b12859-bin-win-cuda-13.1-arm64.zip"),
                ],
            },
        ];

        let (tag, picked) =
            pick_llamacpp_release_and_assets(&releases, true).expect("cuda release selected");
        assert_eq!(tag, "b12859");
        assert_eq!(picked.len(), 2);
        assert_eq!(picked[0].name, "llama-b12859-bin-win-cuda-13.1-x64.zip");
        assert_eq!(picked[1].name, "cudart-llama-bin-win-cuda-13.1-x64.zip");

        // Non-NVIDIA prefers Vulkan/CPU from the newest release
        let (cpu_tag, cpu_picked) =
            pick_llamacpp_release_and_assets(&releases, false).expect("cpu release selected");
        assert_eq!(cpu_tag, "b12860");
        assert_eq!(cpu_picked.len(), 1);
        assert_eq!(cpu_picked[0].name, "llama-b12860-bin-win-cpu-x64.zip");
    }

    #[test]
    fn test_pick_llamacpp_accepts_cu_short_naming_and_reports_diagnostics() {
        let short_assets = vec![
            mk_asset("llama-b13000-win-cu13-x64.zip"),
            mk_asset("cudart-llama-win-cu13-x64.zip"),
        ];
        let selected = select_llamacpp_windows_assets(&short_assets, true);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].name, "llama-b13000-win-cu13-x64.zip");
        assert_eq!(selected[1].name, "cudart-llama-win-cu13-x64.zip");

        let empty_releases = vec![GitHubReleaseInfo {
            tag_name: "b99999".to_string(),
            prerelease: false,
            draft: false,
            assets: vec![mk_asset("llama-b99999-bin-win-weird.tar.zst")],
        }];
        let err = pick_llamacpp_release_and_assets(&empty_releases, true).unwrap_err();
        assert!(err.contains("b99999"), "err should list tag: {err}");
        assert!(
            err.contains("llama-b99999-bin-win-weird.tar.zst"),
            "err should include asset preview: {err}"
        );
    }

    #[test]
    fn test_hf_grouping_qwen4_fit_companion_repo_and_aux_recommendations() {
        assert_eq!(
            companion_static_gguf_repo("mradermacher/gemma-4-26B-A4B-it-heretic-ara-v2-i1-GGUF"),
            Some("mradermacher/gemma-4-26B-A4B-it-heretic-ara-v2-GGUF".to_string())
        );
        assert_eq!(
            companion_static_gguf_repo("HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced"),
            None
        );

        let siblings = vec![
            HfSiblingMeta {
                rfilename: "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf"
                    .into(),
                size_bytes: 24_720_000_000,
                sha256: None,
            },
            HfSiblingMeta {
                rfilename: "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00002-of-00002.gguf"
                    .into(),
                size_bytes: 11_520_000_000,
                sha256: None,
            },
            HfSiblingMeta {
                rfilename: "mmproj-Qwen4-35B-A3B-BF16.gguf".into(),
                size_bytes: 902_000_000,
                sha256: None,
            },
            HfSiblingMeta {
                rfilename: "Qwen4-35B-A3B.imatrix.gguf".into(),
                size_bytes: 15_000_000,
                sha256: None,
            },
        ];
        let (groups, aux_mm, aux_mtp) = group_hf_siblings(
            "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
            &siblings,
            Some("UD-Q4_K_XL"),
        );
        assert_eq!(groups.len(), 1, "imatrix must be filtered out: {groups:?}");
        assert_eq!(groups[0].shard_count, 2);
        assert_eq!(groups[0].quant, "UD-Q4_K_XL");
        assert_eq!(groups[0].fit_tier, "comfort_ram");
        assert!(groups[0].fit_note.contains("SSD"));
        assert_eq!(aux_mm.len(), 1);
        assert_eq!(
            aux_mm[0]["repo"].as_str(),
            Some("OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF")
        );
        assert!(aux_mtp.is_empty());

        let best_mm = pick_recommended_mmproj(&[
            json!({ "repo": "a/b", "rfilename": "mmproj-f16.gguf", "size_gb": 1.1 }),
            json!({ "repo": "a/b", "rfilename": "mmproj-Q8_0.gguf", "size_gb": 0.77 }),
            json!({ "repo": "a/b", "rfilename": "mmproj-BF16.gguf", "size_gb": 0.9 }),
        ])
        .expect("best mmproj");
        assert_eq!(best_mm["rfilename"].as_str(), Some("mmproj-Q8_0.gguf"));

        let gemma_mtp =
            pick_recommended_mtp("HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced", &[])
                .expect("companion Gemma4 26B-A4B MTP");
        assert_eq!(
            gemma_mtp["rfilename"].as_str(),
            Some("mtp-gemma-4-26B-A4B-it.gguf")
        );
        assert!(
            pick_recommended_mtp("mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF", &[]).is_none()
        );
    }
}
