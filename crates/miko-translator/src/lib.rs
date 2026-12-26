pub mod canon;
pub mod chapter;
pub mod client;
pub mod fast_dict;
pub mod gpu;
pub mod jmnedict;
pub mod llamacpp;
pub mod local_models;
pub mod names;
pub mod prompts;
mod proofread;
pub mod qa_lint;
pub mod readings;

pub use canon::{
    build_canon_prompt_block, builtin_canon_en, canon_entry_to_override, canon_hits_fingerprint,
    is_explicit_nsfw_line, match_canon, match_pure_moan_en, merge_overrides,
    validate_canon_override, CanonCategory, CanonDb, CanonEntry,
};
pub use chapter::{detect_ambiguous_names, AmbiguousNameNotice, ChapterAnalysis};
pub use client::{
    strip_model_prefix, RustTranslator, TranslateBatchRequest, TranslateBatchResult,
    TranslateProgressCallback, TranslateProgressEvent, TranslateRunControl, TranslatorError,
};
pub use fast_dict::{builtin_fast_dict, FastDict, FastDictStats, FastMatch, FastMatchKind};
pub use jmnedict::{builtin_jmnedict_db, JmnedictDb, JmnedictStats};
pub use llamacpp::{
    LlamaCppManager, LlamaCppStatus, LlamaInferenceStats, LlamaInferenceSummary, LocalGgufEntry,
    VisionDemand, VisionPairInfo, VisionState,
};
pub use local_models::{
    assess_hardware_fit, assess_hardware_fit_for_model, build_ollama_modelfile,
    effective_resident_bytes_llamacpp, extract_gguf_quant, find_recommended_model,
    infer_model_family, inference_profile_for_model, is_auxiliary_mmproj, is_auxiliary_mtp,
    is_auxiliary_non_model, parse_hf_repo_input, parse_split_gguf_part, recommended_n_cpu_moe,
    suggest_ollama_tag_for_hf, validate_hf_gguf_filename, validate_ollama_tag, HardwareFit,
    LocalInferenceProfile, ModelFamily, RecommendedLocalModel, RECOMMENDED_LOCAL_MODELS,
};
pub use names::{
    builtin_fandom_db, extract_chapter_character_profiles, extract_katakana_name_candidates,
    infer_fandom_series_from_candidates, match_fandom_series, resolve_name_lock, FandomDb,
    FandomSeries, NameCandidate,
};
pub use prompts::{
    build_dynamic_prompt_context, build_editorial_variant_prompts, build_story_prompt,
    build_translation_prompts, build_translation_prompts_with_config,
    compose_context_with_series_hint, compute_translation_cache_key,
    compute_translation_cache_key_with_prompts, detect_direct_address_qa_hints,
    detect_source_language, detect_split_sentence_hints, extract_series_hint_from_path,
    filter_matching_glossary, has_foreign_script_leak, is_refusal_response, kana_to_romaji,
    parse_editorial_variants, parse_flat_json_translations, parse_flat_json_translations_detailed,
    parse_flat_json_translations_for_lang, restore_source_ellipses, source_contains_glossary_term,
    target_lang_prompt_label, EditorialDraftMode, EditorialVariant, ParsedJsonTranslations,
    PromptConfig, DEFAULT_ANTI_CENSORSHIP_PREAMBLE, DEFAULT_SYSTEM_STYLE_PROMPT,
    STORY_PROMPT_VERSION,
};
pub use qa_lint::{lint_pair, QaIssue, QaKind, QaMode, QaResult};

use miko_core::GlossaryEntry;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Debug)]
struct BreakerState {
    consecutive_failures: u32,
    open_until: Option<Instant>,
}

/// Circuit Breaker для облачных и локальных LLM-эндпоинтов.
pub struct EndpointCircuitBreaker {
    failure_threshold: u32,
    cooldown: Duration,
    inner: Mutex<BreakerState>,
}

impl EndpointCircuitBreaker {
    pub fn new(failure_threshold: u32, cooldown: Duration) -> Self {
        Self {
            failure_threshold: failure_threshold.max(1),
            cooldown,
            inner: Mutex::new(BreakerState {
                consecutive_failures: 0,
                open_until: None,
            }),
        }
    }

    pub fn is_open(&self) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(until) = guard.open_until {
            if Instant::now() < until {
                return true;
            }
            guard.open_until = None;
            guard.consecutive_failures = 0;
        }
        false
    }

    pub fn record_failure(&self) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.consecutive_failures += 1;
        if guard.consecutive_failures >= self.failure_threshold {
            guard.open_until = Some(Instant::now() + self.cooldown);
            return true;
        }
        false
    }

    pub fn record_success(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.consecutive_failures = 0;
        guard.open_until = None;
    }
}

pub fn normalize_glossary_entries(entries: &[GlossaryEntry]) -> Vec<GlossaryEntry> {
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out: Vec<GlossaryEntry> = Vec::new();
    for e in entries {
        let src = e.src.trim().to_string();
        let dst = e.dst.trim().to_string();
        if src.is_empty() || dst.is_empty() {
            continue;
        }
        let item = GlossaryEntry {
            src: src.clone(),
            dst,
            note: e.note.trim().to_string(),
        };
        if let Some(&idx) = seen.get(&src) {
            out[idx] = item;
        } else {
            seen.insert(src, out.len());
            out.push(item);
        }
    }
    out
}

pub fn merge_glossaries(
    global_list: &[GlossaryEntry],
    folder_list: &[GlossaryEntry],
) -> Vec<GlossaryEntry> {
    let mut combined = normalize_glossary_entries(global_list);
    let mut index_map: HashMap<String, usize> = combined
        .iter()
        .enumerate()
        .map(|(i, e)| (e.src.clone(), i))
        .collect();
    for item in normalize_glossary_entries(folder_list) {
        if let Some(&idx) = index_map.get(&item.src) {
            combined[idx] = item;
        } else {
            index_map.insert(item.src.clone(), combined.len());
            combined.push(item);
        }
    }
    combined
}

pub fn export_glossary_to_sakura_text(entries: &[GlossaryEntry]) -> String {
    entries
        .iter()
        .map(|e| {
            if e.note.trim().is_empty() {
                format!("{}->{}", e.src, e.dst)
            } else {
                format!("{}->{} # {}", e.src, e.dst, e.note.trim())
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn export_glossary_to_tsv(entries: &[GlossaryEntry]) -> String {
    entries
        .iter()
        .map(|e| format!("{}\t{}\t{}", e.src, e.dst, e.note.trim()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Разбирает файл глоссария любого распространённого формата сообщества переводчиков:
/// - JSON-массив `[{"src":"...","dst":"...","note":"..."}]` или `[{"ja":"...","en":"..."}]`
/// - JSON-объект DeepManga / manga-translator-ui `{"glossary": {"先生": "Sensei", "主人公": {"translation": "Protagonist", "context": "..."}}, "character_names": [{"ja":"山田","en":"Yamada"}]}`
/// - Простой JSON-словарь `{"堀田": "Hotta", "小村": "Komura"}`
/// - CSV (`SourceText,TargetText,Description` / `src,dst,note`) с кавычками
/// - TSV (`src\tdst\tnote`) и Sakura `.txt` (`src->dst # note` или `src=dst`)
pub fn parse_glossary_file_content(raw: &str, filename_hint: &str) -> Vec<GlossaryEntry> {
    let text = raw.trim_start_matches('\u{feff}').trim();
    if text.is_empty() {
        return Vec::new();
    }
    let ext_lower = filename_hint.trim().to_ascii_lowercase();
    let looks_json = ext_lower.ends_with(".json") || text.starts_with('{') || text.starts_with('[');

    let mut out = Vec::new();
    if looks_json {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(text) {
            parse_glossary_json_value(&val, &mut out);
            if !out.is_empty() {
                return normalize_glossary_entries(&out);
            }
        }
    }

    let is_csv = ext_lower.ends_with(".csv");
    for (idx, line_raw) in text.lines().enumerate() {
        let line = line_raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        if line.contains("->") {
            let (left, right_all) = line.split_once("->").unwrap_or(("", ""));
            let (dst, note) = match right_all.split_once('#') {
                Some((d, n)) => (d.trim(), n.trim()),
                None => (right_all.trim(), ""),
            };
            if !left.trim().is_empty() && !dst.is_empty() {
                out.push(GlossaryEntry {
                    src: left.trim().to_string(),
                    dst: dst.to_string(),
                    note: note.to_string(),
                });
            }
            continue;
        }
        if line.contains('\t') {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.len() >= 2 {
                let s = parts[0].trim();
                let d = parts[1].trim();
                let n = parts.get(2).copied().unwrap_or("").trim();
                if idx == 0 && is_glossary_header_row(s, d) {
                    continue;
                }
                if !s.is_empty() && !d.is_empty() {
                    out.push(GlossaryEntry {
                        src: s.to_string(),
                        dst: d.to_string(),
                        note: n.to_string(),
                    });
                }
            }
            continue;
        }
        if is_csv || line.contains(',') {
            let cols = split_csv_row(line);
            if cols.len() >= 2 {
                let s = cols[0].trim();
                let d = cols[1].trim();
                let n = cols.get(2).map(String::as_str).unwrap_or("").trim();
                if idx == 0 && is_glossary_header_row(s, d) {
                    continue;
                }
                if !s.is_empty() && !d.is_empty() {
                    out.push(GlossaryEntry {
                        src: s.to_string(),
                        dst: d.to_string(),
                        note: n.to_string(),
                    });
                }
                continue;
            }
        }
        if let Some((left, right_all)) = line.split_once('=') {
            let (dst, note) = match right_all.split_once('#') {
                Some((d, n)) => (d.trim(), n.trim()),
                None => (right_all.trim(), ""),
            };
            if !left.trim().is_empty() && !dst.is_empty() {
                out.push(GlossaryEntry {
                    src: left.trim().to_string(),
                    dst: dst.to_string(),
                    note: note.to_string(),
                });
            }
        }
    }
    normalize_glossary_entries(&out)
}

fn is_glossary_header_row(col0: &str, col1: &str) -> bool {
    let a = col0.trim().to_ascii_lowercase();
    let b = col1.trim().to_ascii_lowercase();
    matches!(
        a.as_str(),
        "src" | "source" | "sourcetext" | "jp" | "ja" | "original" | "japanese" | "term"
    ) && matches!(
        b.as_str(),
        "dst" | "target" | "targettext" | "en" | "ru" | "translation" | "translated" | "english"
    )
}

fn split_csv_row(line: &str) -> Vec<String> {
    let mut cols = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                cols.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    cols.push(cur.trim().to_string());
    cols
}

fn parse_glossary_json_entry_obj(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Option<GlossaryEntry> {
    let pick_str = |keys: &[&str]| -> Option<String> {
        for &k in keys {
            if let Some(s) = obj.get(k).and_then(|v| v.as_str()) {
                let t = s.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        None
    };
    let src = pick_str(&["src", "ja", "jp", "source", "original", "term", "kanji"])?;
    let dst = pick_str(&[
        "dst",
        "en",
        "ru",
        "target",
        "translation",
        "translated",
        "romaji",
    ])?;
    let note = pick_str(&["note", "context", "description", "comment", "info"]).unwrap_or_default();
    Some(GlossaryEntry { src, dst, note })
}

fn parse_glossary_json_map(
    map: &serde_json::Map<String, serde_json::Value>,
    out: &mut Vec<GlossaryEntry>,
) {
    const META_KEYS: &[&str] = &[
        "project_name",
        "source_language",
        "target_language",
        "version",
        "description",
        "title",
        "author",
        "notes",
        "glossary",
        "character_names",
        "terms",
        "names",
        "entries",
        "global_glossary",
        "folder_glossary",
        "merged_glossary",
    ];
    for (k, v) in map {
        let key = k.trim();
        if key.is_empty() || META_KEYS.contains(&key.to_ascii_lowercase().as_str()) {
            continue;
        }
        match v {
            serde_json::Value::String(dst) => {
                let d = dst.trim();
                if !d.is_empty() {
                    out.push(GlossaryEntry {
                        src: key.to_string(),
                        dst: d.to_string(),
                        note: String::new(),
                    });
                }
            }
            serde_json::Value::Object(sub) => {
                let dst = ["translation", "dst", "en", "ru", "target", "value"]
                    .iter()
                    .find_map(|&f| sub.get(f).and_then(|x| x.as_str()))
                    .map(str::trim)
                    .unwrap_or("");
                let note = ["context", "note", "description", "comment"]
                    .iter()
                    .find_map(|&f| sub.get(f).and_then(|x| x.as_str()))
                    .map(str::trim)
                    .unwrap_or("");
                if !dst.is_empty() {
                    out.push(GlossaryEntry {
                        src: key.to_string(),
                        dst: dst.to_string(),
                        note: note.to_string(),
                    });
                }
            }
            _ => {}
        }
    }
}

fn parse_glossary_json_value(val: &serde_json::Value, out: &mut Vec<GlossaryEntry>) {
    match val {
        serde_json::Value::Array(arr) => {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    if let Some(e) = parse_glossary_json_entry_obj(obj) {
                        out.push(e);
                    }
                }
            }
        }
        serde_json::Value::Object(obj) => {
            let mut had_nested = false;
            for container_key in [
                "merged_glossary",
                "folder_glossary",
                "global_glossary",
                "entries",
                "glossary",
                "character_names",
                "names",
                "terms",
            ] {
                if let Some(sub) = obj.get(container_key) {
                    had_nested = true;
                    match sub {
                        serde_json::Value::Array(_) => parse_glossary_json_value(sub, out),
                        serde_json::Value::Object(sub_map) => parse_glossary_json_map(sub_map, out),
                        _ => {}
                    }
                }
            }
            if !had_nested {
                parse_glossary_json_map(obj, out);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_circuit_breaker_and_glossary_merge() {
        let cb = EndpointCircuitBreaker::new(2, Duration::from_secs(60));
        assert!(!cb.is_open());
        assert!(!cb.record_failure());
        assert!(cb.record_failure());
        assert!(cb.is_open());
        cb.record_success();
        assert!(!cb.is_open());

        let g1 = vec![GlossaryEntry {
            src: "美咲".into(),
            dst: "Misaki".into(),
            note: "".into(),
        }];
        let g2 = vec![GlossaryEntry {
            src: "美咲".into(),
            dst: "Мисаки".into(),
            note: "ру".into(),
        }];
        let merged = merge_glossaries(&g1, &g2);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].dst, "Мисаки");
        assert!(export_glossary_to_sakura_text(&merged).contains("美咲->Мисаки # ру"));
    }

    #[test]
    fn dialogue_preserves_order_and_escapes_json() {
        let items: Vec<_> = (0..113)
            .map(|i| (i.to_string(), format!("line \"{i}\"\n次"), None))
            .collect();
        let (_, prompt) = build_translation_prompts("en", &items, &[], &[], false);
        let body = &prompt[prompt.find('{').unwrap()..];
        let parsed: serde_json::Value = serde_json::from_str(body).unwrap();
        let mut pos = 0;
        for (key, src, _) in items {
            assert_eq!(parsed[&key], src);
            let at = body.find(&format!("\"{key}\":")).unwrap();
            assert!(at > pos);
            pos = at;
        }
    }

    #[test]
    fn cache_separates_occurrences_scenes_and_providers() {
        let b = miko_core::TextBlock {
            original_text: "ちょっと".into(),
            ..Default::default()
        };
        let mut req = TranslateBatchRequest {
            blocks: vec![b.clone(), b],
            ..Default::default()
        };
        let keys = |r: &TranslateBatchRequest| r.dialogue_cache_keys(&r.prompt_config());
        let original = keys(&req);
        assert_ne!(original[0], original[1]);
        req.blocks[0].translated_text = "Hey!".into();
        assert_eq!(original, keys(&req));
        req.blocks[1].original_text = "待って".into();
        assert_ne!(original[0], keys(&req)[0]);
        let scene = keys(&req);
        req.model = "llamacpp::other.gguf".into();
        assert_ne!(scene, keys(&req));
        let local = keys(&req);
        req.context_lines.push("Another speaker".into());
        assert_ne!(local, keys(&req));
    }

    #[test]
    fn test_language_detect_romaji_and_json_parser() {
        assert_eq!(detect_source_language(&["今日はいい天気！".into()]), "ja");
        assert_eq!(detect_source_language(&["안녕하세요".into()]), "ko");
        assert_eq!(detect_source_language(&["你好世界".into()]), "zh");
        assert_eq!(detect_source_language(&["Hello world".into()]), "en");

        assert_eq!(kana_to_romaji("きょうは"), "kyouha");
        assert_eq!(kana_to_romaji("ストップ！"), "sutoppu!");

        let g = vec![
            GlossaryEntry {
                src: "太郎".into(),
                dst: "Таро".into(),
                note: String::new(),
            },
            GlossaryEntry {
                src: "花子".into(),
                dst: "Ханако".into(),
                note: String::new(),
            },
        ];
        let matched = filter_matching_glossary(&g, &["太郎が来た".into()]);
        assert_eq!(matched.len(), 1);
        assert_eq!(matched[0].dst, "Таро");

        let k1 = compute_translation_cache_key("太郎が来た", "ru", "m1", &g);
        let k2 = compute_translation_cache_key("太郎が来た", "ru", "m1", &[g[0].clone()]);
        assert_eq!(k1, k2);

        let raw_llm = "<think>reasoning</think>\n```json\n{\"0\": \"Таро пришёл! [shape: oval]\", \"1\": \"I cannot translate this\", \"2\": \"I can’t translate sexualized content involving a minor.\"}\n```";
        let keys = vec!["0".to_string(), "1".to_string(), "2".to_string()];
        let parsed = parse_flat_json_translations(raw_llm, &keys);
        assert_eq!(parsed.get("0").map(String::as_str), Some("Таро пришёл!"));
        assert!(!parsed.contains_key("1"));
        assert!(
            !parsed.contains_key("2"),
            "curly apostrophe refusal must be stripped"
        );

        assert_eq!(
            strip_model_prefix("unsloth::deepseek-v4-flash"),
            (Some("unsloth"), "deepseek-v4-flash")
        );
        assert_eq!(
            strip_model_prefix("ollama::shisa-v2.1-14b:Q4_K_M"),
            (Some("ollama"), "shisa-v2.1-14b:Q4_K_M")
        );
        assert_eq!(strip_model_prefix("deepseek-chat"), (None, "deepseek-chat"));
    }

    #[tokio::test]
    async fn test_mock_openai_translate_and_sqlite_cache() {
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().unwrap();
        let captured_req = Arc::new(Mutex::new(String::new()));
        let cap_clone = captured_req.clone();

        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                *cap_clone.lock().unwrap() = String::from_utf8_lossy(&buf[..n]).to_string();
                let body = r#"{"choices":[{"message":{"content":"{\"0\":\"Привет, мир!\",\"1\":\"Погнали!\"}"}}]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some("http://127.0.0.1:1".into()));
        let b1 = miko_core::TextBlock {
            id: 1,
            bbox: [10, 10, 200, 120],
            original_text: "こんにちは".into(),
            ..Default::default()
        };
        let b2 = miko_core::TextBlock {
            id: 2,
            bbox: [10, 140, 200, 250],
            original_text: "行こうぜ".into(),
            ..Default::default()
        };

        let req = TranslateBatchRequest {
            blocks: vec![b1, b2],
            target_lang: "ru".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            cloud_url: format!("http://{addr}/v1"),
            cloud_api_key: "sk-test".into(),
            fast_dict_enabled: false,
            ..Default::default()
        };

        let res1 = tr
            .translate_blocks(req.clone(), Some(&db))
            .await
            .expect("tr1");
        assert_eq!(res1.api_calls, 1);
        assert_eq!(res1.cache_hits, 0);
        assert_eq!(res1.active_model, "deepseek-v4-flash");
        assert!(captured_req
            .lock()
            .unwrap()
            .contains("\"model\":\"deepseek-v4-flash\""));
        assert!(!captured_req.lock().unwrap().contains("unsloth::"));
        assert_eq!(res1.blocks[0].translated_text, "Привет, мир!");
        assert_eq!(res1.blocks[1].translated_text, "Погнали!");

        // Второй вызов с теми же фразами должен отдать 2/2 из SQLite кэша с 0 API-вызовов
        let res2 = tr.translate_blocks(req, Some(&db)).await.expect("tr2");
        assert_eq!(res2.api_calls, 0);
        assert_eq!(res2.cache_hits, 2);
        assert_eq!(res2.blocks[0].translated_text, "Привет, мир!");
    }

    #[tokio::test]
    async fn test_cloud_partial_censorship_falls_back_to_local_ollama_only_for_censored_keys() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Mock Cloud: переводит "0", но цензурит "1" с кривым апострофом ’
        let cloud_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cloud");
        let cloud_addr = cloud_listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = cloud_listener.accept().await {
                let mut buf = vec![0u8; 8192];
                let _ = sock.read(&mut buf).await;
                let body = "{\"choices\":[{\"message\":{\"content\":\"{\\\"0\\\":\\\"So cute.\\\",\\\"1\\\":\\\"I can\\u2019t translate sexualized content involving a minor.\\\"}\"}}]}";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        // 2. Mock Local Ollama: отдаёт список моделей (/api/tags) и допереводит зацензуренный ключ (/api/chat)
        let ollama_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ollama");
        let ollama_addr = ollama_listener.local_addr().unwrap();
        tokio::spawn(async move {
            for _ in 0..2 {
                if let Ok((mut sock, _)) = ollama_listener.accept().await {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let body = if req_str.starts_with("GET /api/tags") {
                        r#"{"models":[{"name":"huihui_ai/qwen3.5-abliterated:9b"}]}"#
                    } else {
                        r#"{"message":{"content":"{\"1\":\"I was stripped naked.\"}"}}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some(format!("http://{ollama_addr}")));
        let req = TranslateBatchRequest {
            blocks: vec![
                miko_core::TextBlock {
                    id: 1,
                    bbox: [10, 10, 150, 120],
                    original_text: "可愛いなぁ".into(),
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 2,
                    bbox: [10, 140, 150, 260],
                    original_text: "私は裸にされていました".into(),
                    ..Default::default()
                },
            ],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            fallback_model: "ollama::huihui_ai/qwen3.5-abliterated:9b".into(),
            cloud_url: format!("http://{cloud_addr}/v1"),
            cloud_api_key: "sk-test".into(),
            ..Default::default()
        };

        let res = tr
            .translate_blocks(req.clone(), Some(&db))
            .await
            .expect("fallback ok");
        assert_eq!(res.blocks[0].translated_text, "So cute.");
        let cached = tr.translate_blocks(req, Some(&db)).await.unwrap();
        assert_eq!(cached.cache_hits, 2);
        for result in [&res, &cached] {
            assert!(!result.blocks[0].translation_local);
            assert!(result.blocks[1].translation_local);
        }
        assert_eq!(res.blocks[1].translated_text, "I was stripped naked.");
        assert!(!res.blocks[1].translated_text.contains("translate"));
    }

    #[tokio::test]
    async fn test_repeated_turns_keep_distinct_translations_and_retry_missing_key() {
        use std::sync::{Arc, Mutex};
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().unwrap();
        let reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = reqs.clone();

        tokio::spawn(async move {
            for call_idx in 0..2 {
                if let Ok((mut sock, _)) = listener.accept().await {
                    let (raw_req, _) = read_mock_chat_pairs(&mut sock).await;
                    reqs_clone.lock().unwrap().push(raw_req);
                    // Первый запрос: намеренно опускает ключ "4", второй допереводит его
                    let body = if call_idx == 0 {
                        r#"{"choices":[{"message":{"content":"{\"0\":\"Wait, really?\",\"1\":\"Really?\",\"2\":\"Then, from this moment on.\",\"3\":\"What?\",\"5\":\"Seriously?\"}"}}]}"#
                    } else {
                        r#"{"choices":[{"message":{"content":"{\"4\":\"I.\"}"}}]}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some("http://127.0.0.1:1".into()));
        let mk_blk = |id: i64, txt: &str| miko_core::TextBlock {
            id,
            bbox: [10, 10, 170, 290],
            original_text: txt.into(),
            ..Default::default()
        };
        let req = TranslateBatchRequest {
            blocks: vec![
                mk_blk(1, "本当ですか"),
                mk_blk(2, "本当ですか"),
                mk_blk(3, "それじゃあ今から…"),
                mk_blk(4, "本当ですか"),
                mk_blk(5, "私…"),
                mk_blk(6, "本当ですか"),
            ],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            split_nsfw_phrases_to_local: true,
            context_lines: vec!["ちんちん PRIVATE_RETRY => Hidden".into()],
            lookahead_lines: vec!["ちんちん PRIVATE_UPCOMING".into()],
            cloud_url: format!("http://{addr}/v1"),
            cloud_api_key: "sk-test".into(),
            ..Default::default()
        };

        let res = tr
            .translate_blocks(req, Some(&db))
            .await
            .expect("dialogue + retry ok");
        assert_eq!(res.api_calls, 2);
        assert_eq!(res.untranslated_count, 0);
        for b in &res.blocks {
            assert!(
                !b.translated_text.trim().is_empty(),
                "block {} remained empty",
                b.id
            );
        }
        assert_eq!(res.blocks[0].translated_text, "Wait, really?");
        assert_eq!(res.blocks[1].translated_text, "Really?");
        assert_eq!(res.blocks[3].translated_text, "What?");
        assert_eq!(res.blocks[5].translated_text, "Seriously?");
        assert_eq!(res.blocks[2].translated_text, "Then, from this moment on…");
        assert_eq!(res.blocks[4].translated_text, "I…");

        let captured = reqs.lock().unwrap();
        assert_eq!(captured.len(), 2);
        assert!(captured.iter().all(|s| !s.contains("PRIVATE_")));
        assert_eq!(
            res.blocks.iter().map(|b| b.id).collect::<Vec<_>>(),
            [1, 2, 3, 4, 5, 6]
        );
        assert!(captured[0].contains("\\\"5\\\""));
    }

    #[tokio::test]
    async fn test_foreign_script_devanagari_leak_rejected_and_retried() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        assert!(has_foreign_script_leak("Schluuर्प", "en"));
        assert!(!has_foreign_script_leak("OK~ ♥", "ru"));
        let keys = vec!["0".to_string()];
        let rejected =
            parse_flat_json_translations_for_lang(r#"{"0":"Schluuर्प"}"#, &keys, "en", false);
        assert!(rejected.is_empty(), "Devanagari leak must be rejected");

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for call_idx in 0..2 {
                if let Ok((mut sock, _)) = listener.accept().await {
                    let mut buf = vec![0u8; 16384];
                    let _ = sock.read(&mut buf).await;
                    let body = if call_idx == 0 {
                        r#"{"choices":[{"message":{"content":"{\"0\":\"That feels great\",\"1\":\"Schluuर्प\"}"}}]}"#
                    } else {
                        r#"{"choices":[{"message":{"content":"{\"1\":\"Sluuurp\"}"}}]}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some("http://127.0.0.1:1".into()));
        let req = TranslateBatchRequest {
            blocks: vec![
                miko_core::TextBlock {
                    id: 1,
                    bbox: [10, 10, 150, 200],
                    original_text: "気持ちいい".into(),
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 2,
                    bbox: [10, 210, 150, 400],
                    original_text: "ちゅちる".into(),
                    ..Default::default()
                },
            ],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            cloud_only_no_local_fallback: true,
            cloud_url: format!("http://{addr}/v1"),
            cloud_api_key: "sk-test".into(),
            ..Default::default()
        };

        let res = tr
            .translate_blocks(req, Some(&db))
            .await
            .expect("foreign leak retried");
        assert_eq!(res.api_calls, 2);
        assert_eq!(res.blocks[0].translated_text, "That feels great");
        assert_eq!(res.blocks[1].translated_text, "Sluuurp");
    }

    #[test]
    fn test_custom_prompts_contract_and_cache_key_invalidation() {
        let g = vec![GlossaryEntry {
            src: "七香".into(),
            dst: "Нанака".into(),
            note: "героиня".into(),
        }];
        let items = vec![("0".to_string(), "七香、行こう…".to_string(), Some(40))];

        let default_cfg = PromptConfig::default();
        let custom_sys_cfg = PromptConfig {
            anti_censorship: true,
            anti_censorship_custom_prompt: "[CUSTOM 18+ HEADER]".into(),
            custom_system_prompt: "Переводи дерзким разговорным сленгом на {{LANG}}.".into(),
            custom_context_prompt: "Действие происходит в Киото.".into(),
            ..Default::default()
        };

        let (sys_def, user_def) =
            build_translation_prompts_with_config("ru", &items, &g, &[], &default_cfg);
        assert!(sys_def.contains("[EXTENDED FICTION LOCALIZATION CONTEXT]"));
        assert!(sys_def.contains("MANDATORY OUTPUT CONTRACT:"));
        assert!(user_def.contains("七香 => Нанака"));

        let (sys_cust, user_cust) =
            build_translation_prompts_with_config("ru", &items, &g, &[], &custom_sys_cfg);
        assert!(sys_cust.contains("[CUSTOM 18+ HEADER]"));
        assert!(!sys_cust.contains("[EXTENDED FICTION LOCALIZATION CONTEXT]"));
        assert!(sys_cust.contains("Переводи дерзким разговорным сленгом на Russian"));
        assert!(sys_cust.contains("SERIES / CHAPTER CONTEXT NOTES:\nДействие происходит в Киото."));
        // Защищённый JSON-контракт и глоссарий обязаны сохраняться при любом кастомном промпте!
        assert!(sys_cust.contains("MANDATORY OUTPUT CONTRACT:"));
        assert!(sys_cust.contains("Return ONLY a flat valid JSON object"));
        assert!(user_cust.contains("七香 => Нанака (героиня)"));
        assert!(user_cust.contains("\"0\": \"七香、行こう…\""));

        // Ключ кэша ОБЯЗАН меняться при изменении любого поля промпта или флага антицензуры
        let k_def = compute_translation_cache_key_with_prompts(
            "七香、行こう…",
            "ru",
            "m1",
            &g,
            &default_cfg,
        );
        let k_no_ac = compute_translation_cache_key_with_prompts(
            "七香、行こう…",
            "ru",
            "m1",
            &g,
            &PromptConfig::new_default(false),
        );
        let k_cust = compute_translation_cache_key_with_prompts(
            "七香、行こう…",
            "ru",
            "m1",
            &g,
            &custom_sys_cfg,
        );
        assert_ne!(
            k_def, k_no_ac,
            "toggling anti_censorship must invalidate cache key"
        );
        assert_ne!(
            k_def, k_cust,
            "editing custom prompt must invalidate cache key"
        );
    }

    #[test]
    fn test_series_hint_extraction_and_internal_ellipsis_restoration() {
        use std::path::Path;

        let p = Path::new(
            r"C:\Users\Alexey\Documents\MANGA TEST TRANSLATIONS\[ProudBanana] Kuon no Ai - Mirrored Lotus (Sousou no Frieren) [Decensored] [Digital]",
        );
        let hint = extract_series_hint_from_path(p).expect("series hint");
        assert_eq!(
            hint,
            "[ProudBanana] Kuon no Ai - Mirrored Lotus (Sousou no Frieren)"
        );

        let composed = compose_context_with_series_hint("", Some(p));
        assert!(composed.contains("Sousou no Frieren"));
        assert!(composed.contains("canonical character"));

        // Подпапка `ch01` должна подниматься к родительской папке тайтла, а Temp-папка — игнорироваться
        let sub_ch = Path::new(r"D:\Manga\Sousou no Frieren [RAW]\Chapter 05");
        assert_eq!(
            extract_series_hint_from_path(sub_ch).as_deref(),
            Some("Sousou no Frieren")
        );
        let temp_p = Path::new(r"C:\Users\Alexey\AppData\Local\Temp\.tmpAbCdEf\ch1");
        assert!(extract_series_hint_from_path(temp_p).is_none());

        // Восстановление внутренних пауз-многоточий из реального лога (стр. 015, 016, 019, 027)
        assert_eq!(
            restore_source_ellipses(
                "聞きにくいだけど…昨日はその…平気なのかい?",
                "This is hard to ask, but. about yesterday. are you okay?"
            ),
            "This is hard to ask, but… about yesterday… are you okay?"
        );
        assert_eq!(
            restore_source_ellipses("そ…そこは…", "Th. there…"),
            "Th… there…"
        );
        assert_eq!(
            restore_source_ellipses("んんっ…変な…感じ…", "Mmm. This feels. strange…"),
            "Mmm… This feels… strange…"
        );
        assert_eq!(
            restore_source_ellipses("やめるんだ…フリーレン", "Stop. Frieren"),
            "Stop… Frieren"
        );
        // Обычные два предложения без исходного `…` не должны трогаться!
        assert_eq!(
            restore_source_ellipses(
                "後ろの初めてはもらいましたよここまでキツキツとは",
                "I got your first time from behind. I didn't expect you to be this tight."
            ),
            "I got your first time from behind. I didn't expect you to be this tight."
        );
    }

    #[tokio::test]
    async fn test_intra_chunk_context_passed_to_local_fallback_for_character_names() {
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // Облако переводит "0" с каноничным именем Frieren, но цензурит "1"
        let cloud_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cloud");
        let cloud_addr = cloud_listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = cloud_listener.accept().await {
                let mut buf = vec![0u8; 8192];
                let _ = sock.read(&mut buf).await;
                let body = "{\"choices\":[{\"message\":{\"content\":\"{\\\"0\\\":\\\"Hey, Frieren.\\\",\\\"1\\\":\\\"I cannot translate explicit sexual content.\\\"}\"}}]}";
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        });

        // Локальная Ollama должна получить в системном промпте свежий контекст "なぁフリーレン => Hey, Frieren." из этого же чанка!
        let ollama_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ollama");
        let ollama_addr = ollama_listener.local_addr().unwrap();
        let captured_ollama_req = Arc::new(Mutex::new(String::new()));
        let cap_clone = captured_ollama_req.clone();
        tokio::spawn(async move {
            for _ in 0..2 {
                if let Ok((mut sock, _)) = ollama_listener.accept().await {
                    let mut buf = vec![0u8; 16384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                    let body = if req_str.starts_with("GET /api/tags") {
                        r#"{"models":[{"name":"huihui-qwen3.5:9b"}]}"#
                    } else {
                        *cap_clone.lock().unwrap() = req_str;
                        r#"{"message":{"content":"{\"1\":\"Frieren is getting used to it.\"}"}}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some(format!("http://{ollama_addr}")));
        let req = TranslateBatchRequest {
            blocks: vec![
                miko_core::TextBlock {
                    id: 1,
                    bbox: [10, 10, 150, 120],
                    original_text: "なぁフリーレン".into(),
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 2,
                    bbox: [10, 140, 150, 260],
                    original_text: "フリーレンも馴染んできましたね".into(),
                    ..Default::default()
                },
            ],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            fallback_model: "ollama::huihui-qwen3.5:9b".into(),
            cloud_url: format!("http://{cloud_addr}/v1"),
            cloud_api_key: "sk-test".into(),
            ..Default::default()
        };

        let res = tr.translate_blocks(req, Some(&db)).await.expect("ok");
        assert_eq!(res.blocks[0].translated_text, "Hey, Frieren.");
        assert_eq!(
            res.blocks[1].translated_text,
            "Frieren is getting used to it."
        );
        let ollama_payload = captured_ollama_req.lock().unwrap().clone();
        assert!(
            ollama_payload.contains("Hey, Frieren."),
            "Local fallback must receive same-chunk cloud translations in RECENT CONTEXT: {ollama_payload}"
        );
    }

    #[test]
    fn test_canon_loads_and_matches_kuon_fixtures() {
        let db = builtin_canon_en();
        assert!(!db.entries.is_empty(), "builtin canon DB must not be empty");

        let hits = match_canon(
            db,
            &[
                "ほほう〜絶頂しましたね".to_string(),
                "ヒンメルのちんちんキレイでかわいいね".to_string(),
                "イクッ!!".to_string(),
            ],
        );
        let ids: Vec<&str> = hits.iter().map(|h| h.id.as_str()).collect();
        assert!(ids.contains(&"climax_zecchou"));
        assert!(ids.contains(&"moan_hohou"));
        assert!(ids.contains(&"anatomy_chinchin"));
        assert!(ids.contains(&"climax_iku"));

        // expand_kana=false guard: обычные слова на хирагане НЕ должны ложно триггерить `climax_iku` / `act_yaru`
        let safe_hits = match_canon(
            db,
            &[
                "いっしょに行こう！".to_string(),
                "いっぱい食べよう".to_string(),
                "やる気が出た".to_string(),
            ],
        );
        let safe_ids: Vec<&str> = safe_hits.iter().map(|h| h.id.as_str()).collect();
        assert!(
            !safe_ids.contains(&"climax_iku"),
            "hiragana いっしょ/いっぱい/行く must not trigger climax_iku: {safe_ids:?}"
        );
        assert!(!safe_ids.contains(&"act_yaru"));
    }

    #[test]
    fn test_canon_prompt_block_only_matched_terms_and_cache_key_changes_with_canon_hits() {
        let items = vec![(
            "0".to_string(),
            "ヒンメルのちんちんキレイでかわいいね".to_string(),
            Some(50),
        )];
        let cfg_on = PromptConfig::default();
        let cfg_off = PromptConfig {
            adult_canon_en: false,
            ..Default::default()
        };

        let (_sys_en, user_en) =
            build_translation_prompts_with_config("en", &items, &[], &[], &cfg_on);
        assert!(user_en.contains("ADULT MANGA CANON"));
        assert!(user_en.contains("ちんちん"));
        assert!(user_en.contains("\"dick\""));
        assert!(
            !user_en.contains("フェラ"),
            "unmatched canon entries must NOT bloat the prompt"
        );

        let (sys_ru, user_ru) =
            build_translation_prompts_with_config("ru", &items, &[], &[], &cfg_on);
        assert!(
            !sys_ru.contains("ADULT MANGA CANON") && !user_ru.contains("ADULT MANGA CANON"),
            "English adult canon must not inject into Russian prompts"
        );

        let k_on = compute_translation_cache_key_with_prompts(
            "ヒンメルのちんちんキレイでかわいいね",
            "en",
            "m1",
            &[],
            &cfg_on,
        );
        let k_off = compute_translation_cache_key_with_prompts(
            "ヒンメルのちんちんキレイでかわいいね",
            "en",
            "m1",
            &[],
            &cfg_off,
        );
        assert_ne!(k_on, k_off, "canon hit fingerprint must alter EN cache key");

        let cfg_ov = PromptConfig {
            canon_overrides: vec![miko_core::CanonOverride {
                id: "anatomy_chinchin".into(),
                category: "anatomy".into(),
                jp: vec!["ちんちん".into()],
                expand_kana: true,
                jp_regex: None,
                en: "cock".into(),
                en_alts: vec![],
                forbid_en: vec![],
                required_en_any: vec![],
                auto_fix: vec![],
                note: String::new(),
                priority: 95,
                enabled: true,
            }],
            ..Default::default()
        };
        let k_ov = compute_translation_cache_key_with_prompts(
            "ヒンメルのちんちんキレイでかわいいね",
            "en",
            "m1",
            &[],
            &cfg_ov,
        );
        assert_ne!(
            k_on, k_ov,
            "user canon override must invalidate matched line cache key"
        );
    }

    #[test]
    fn test_katakana_name_extraction_with_stoplist_and_frieren_fandom_resolve() {
        let lines = vec![
            "勇者ヒンメル一行".to_string(),
            "よかったですねヒンメル!".to_string(),
            "ハイターはわかるが何でアイゼンまで乗り気なんだ!?".to_string(),
            "フリーレンのセックスとフェラとエルフのビキニ".to_string(),
            "ドキドキ…ジュポジュポ…".to_string(),
            "生臭坊主め！".to_string(),
        ];
        let cands = extract_katakana_name_candidates(&lines);
        let cand_names: Vec<&str> = cands.iter().map(|c| c.jp.as_str()).collect();
        assert!(cand_names.contains(&"ヒンメル"));
        assert!(cand_names.contains(&"ハイター"));
        assert!(cand_names.contains(&"アイゼン"));
        assert!(cand_names.contains(&"フリーレン"));
        assert!(!cand_names.contains(&"セックス"));
        assert!(!cand_names.contains(&"フェラ"));
        assert!(!cand_names.contains(&"エルフ"));
        assert!(!cand_names.contains(&"ビキニ"));
        assert!(!cand_names.contains(&"ドキドキ"));
        assert!(!cand_names.contains(&"ジュポジュポ"));

        let fandom = builtin_fandom_db();
        let locked = resolve_name_lock(
            &cands,
            Some("[ProudBanana] Kuon no Ai (Sousou no Frieren)"),
            fandom,
            &[],
        );
        let map: HashMap<&str, &str> = locked
            .iter()
            .map(|g| (g.src.as_str(), g.dst.as_str()))
            .collect();
        assert_eq!(map.get("ヒンメル"), Some(&"Himmel"));
        assert_eq!(map.get("ハイター"), Some(&"Heiter"));
        assert_eq!(map.get("アイゼン"), Some(&"Eisen"));
        assert_eq!(map.get("フリーレン"), Some(&"Frieren"));
        assert_eq!(map.get("生臭坊主"), Some(&"corrupt priest"));

        // Заимствования и общие катакана-слова (вне фандом-таблицы) НЕ должны фиксироваться в ромадзи-транслите!
        let generic_lines = vec![
            "タイムマシンで戻ろう".to_string(),
            "タイムマシンが壊れた".to_string(),
            "タイムパラドックスが起きる".to_string(),
            "タイムパラドックスだ".to_string(),
            "このロリコンめ！".to_string(),
            "ロリコンじゃない".to_string(),
            "アナタのデバイス".to_string(),
            "アナタのデバイス".to_string(),
        ];
        let gen_cands = extract_katakana_name_candidates(&generic_lines);
        let gen_locked = resolve_name_lock(
            &gen_cands,
            Some("[Himeno Mikan] Toki o Kakeru Lolicon"),
            fandom,
            &[],
        );
        assert!(
            gen_locked.is_empty(),
            "loanwords/common katakana must NEVER be locked as romaji pseudo-names: {gen_locked:?}"
        );
    }

    #[test]
    fn test_lint_fixes_name_drift_peak_junk_wet_and_grammar_anchor_igai() {
        let canon = builtin_canon_en();
        let glossary = vec![
            GlossaryEntry {
                src: "ヒンメル".into(),
                dst: "Himmel".into(),
                note: "auto-lock:fandom:frieren".into(),
            },
            GlossaryEntry {
                src: "ハイター".into(),
                dst: "Heiter".into(),
                note: "auto-lock:fandom:frieren".into(),
            },
            GlossaryEntry {
                src: "アイゼン".into(),
                dst: "Eisen".into(),
                note: "auto-lock:fandom:frieren".into(),
            },
            GlossaryEntry {
                src: "生臭坊主".into(),
                dst: "corrupt priest".into(),
                note: "auto-lock:fandom-term:frieren".into(),
            },
        ];

        // 1. Name drift: Himm's / Himm / Himmle / the bleach / Rough, monk!
        let r1 = lint_pair(
            "勇者ヒンメル一行",
            "The Hero Himm's Party",
            &glossary,
            canon,
        );
        assert_eq!(r1.text, "The Hero Himmel's Party");
        assert!(!r1.needs_retry);

        let r2 = lint_pair("どうもヒンメル", "Hello, Himmle!", &glossary, canon);
        assert_eq!(r2.text, "Hello, Himmel!");
        assert!(!r2.needs_retry);

        let r3 = lint_pair(
            "ハイターはわかるが何でアイゼンまで乗り気なんだ!?",
            "I get the bleach, but why is Eisen into it too!?",
            &glossary,
            canon,
        );
        assert_eq!(r3.text, "I get Heiter, but why is Eisen into it too!?");
        assert!(!r3.needs_retry);

        let r_monk = lint_pair("生臭坊主", "Rough, monk!", &glossary, canon);
        assert_eq!(r_monk.text, "Corrupt priest!");
        assert!(!r_monk.needs_retry);

        // 2. Adult canon auto-fixes (peak, Hohoho, junk, nut, big bulk, let it rip, cunnilingus, speaker inversion, Wet!!, sexy monk)
        let r_peak = lint_pair(
            "ほほう〜絶頂しましたね",
            "Hohoho~ You reached the peak!",
            &glossary,
            canon,
        );
        assert_eq!(r_peak.text, "Oh my~ You came!");
        assert!(!r_peak.needs_retry);

        let r_junk = lint_pair(
            "ヒンメルのちんちんキレイでかわいいね",
            "Himmel's junk is so clean and cute!",
            &glossary,
            canon,
        );
        assert_eq!(r_junk.text, "Himmel's dick is so clean and cute!");
        assert!(!r_junk.needs_retry);

        let r_nut = lint_pair("おちんちんの味…", "The taste of a nut…", &glossary, canon);
        assert_eq!(r_nut.text, "The taste of a dick…");
        assert!(!r_nut.needs_retry);

        let r_bulk = lint_pair(
            "アイゼンのデカブツもすんなり入れるようになりましたし",
            "Even Eisen's big bulk slides in easily",
            &glossary,
            canon,
        );
        assert_eq!(r_bulk.text, "Even Eisen's huge cock slides in easily");

        let r_rip = lint_pair("出しちゃえ♥", "Let it rip♥", &glossary, canon);
        assert_eq!(r_rip.text, "Cum for me♥");

        let r_fera = lint_pair(
            "…フェラもますます上達していますよ",
            "…her cunnilingus has gotten better",
            &glossary,
            canon,
        );
        assert_eq!(r_fera.text, "…her blowjobs has gotten better");

        let r_inv1 = lint_pair(
            "中が締め付けてきて実に気持ちがいいです",
            "My insides are being squeezed…",
            &glossary,
            canon,
        );
        assert_eq!(r_inv1.text, "Your insides are squeezing me…");

        let r_inv2 = lint_pair(
            "私はこの無防備な穴をいただくとしましょうか",
            "I'll take this defenseless hole of mine!",
            &glossary,
            canon,
        );
        assert_eq!(r_inv2.text, "I'll take this defenseless hole!");

        let r_wet = lint_pair("イクッ!!", "Wet!!", &glossary, canon);
        assert_eq!(r_wet.text, "I'm cumming!!");

        let r_ero = lint_pair("エロ坊主め", "You sexy monk!", &glossary, canon);
        assert_eq!(r_ero.text, "You pervy priest!");

        // 3. Grammar anchor `以外`: lost exclusion MUST flag needs_retry (even if ", but" is present!)
        let r_igai_bad = lint_pair(
            "こうしてヒンメル以外は一晩中ヤリまくりだった",
            "Thus, Himmle and the rest fucked all night long, but stayed awake",
            &glossary,
            canon,
        );
        assert_eq!(
            r_igai_bad.text,
            "Thus, Himmel and the rest fucked all night long, but stayed awake"
        );
        assert!(
            r_igai_bad.needs_retry,
            "lost 以外 must trigger retry even when conjunction ', but' exists"
        );

        let r_igai_ok = lint_pair(
            "こうしてヒンメル以外は一晩中ヤリまくりだった",
            "And so, everyone except Himmel fucked all night long",
            &glossary,
            canon,
        );
        assert!(!r_igai_ok.needs_retry);
    }

    #[tokio::test]
    async fn test_moan_table_bypasses_llm_and_linter_micro_retry_replaces_bad_line() {
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Детерминированные стоны обходят LLM (0 запросов к API)
        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some("http://127.0.0.1:1".into()));
        let moan_req = TranslateBatchRequest {
            blocks: vec![
                miko_core::TextBlock {
                    id: 1,
                    bbox: [10, 10, 100, 120],
                    original_text: "ふう…".into(),
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 2,
                    bbox: [10, 130, 100, 240],
                    original_text: "あんっ!!".into(),
                    ..Default::default()
                },
            ],
            target_lang: "en".into(),
            cloud_only_no_local_fallback: true,
            cloud_url: "http://127.0.0.1:1/v1".into(),
            use_cache: false,
            ..Default::default()
        };
        let moan_res = tr
            .translate_blocks(moan_req, Some(&db))
            .await
            .expect("moans ok");
        assert_eq!(moan_res.api_calls, 0);
        assert_eq!(moan_res.blocks[0].translated_text, "Phew…");
        assert_eq!(moan_res.blocks[1].translated_text, "Ahn!!");

        // 2. Post-QA Linter делает 1 микро-переперевод с подсказкой `QA CORRECTIONS`, когда потерян якорь `以外`
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let addr = listener.local_addr().unwrap();
        let reqs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let reqs_clone = reqs.clone();

        tokio::spawn(async move {
            for call_idx in 0..2 {
                if let Ok((mut sock, _)) = listener.accept().await {
                    let mut buf = vec![0u8; 16384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    reqs_clone
                        .lock()
                        .unwrap()
                        .push(String::from_utf8_lossy(&buf[..n]).to_string());
                    let body = if call_idx == 0 {
                        r#"{"choices":[{"message":{"content":"{\"0\":\"Thus, Himmle and the rest fucked all night long\"}"}}]}"#
                    } else {
                        r#"{"choices":[{"message":{"content":"{\"0\":\"And so, everyone except Himmel fucked all night long\"}"}}]}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        let qa_req = TranslateBatchRequest {
            blocks: vec![miko_core::TextBlock {
                id: 1,
                bbox: [10, 10, 200, 180],
                original_text: "こうしてヒンメル以外は一晩中ヤリまくりだった".into(),
                ..Default::default()
            }],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            cloud_only_no_local_fallback: true,
            cloud_url: format!("http://{addr}/v1"),
            cloud_api_key: "sk-test".into(),
            glossary: vec![GlossaryEntry {
                src: "ヒンメル".into(),
                dst: "Himmel".into(),
                note: "auto-lock".into(),
            }],
            ..Default::default()
        };
        let qa_res = tr
            .translate_blocks(qa_req, Some(&db))
            .await
            .expect("qa retry ok");
        assert_eq!(qa_res.api_calls, 2);
        assert_eq!(qa_res.qa_retried, 1);
        assert_eq!(
            qa_res.blocks[0].translated_text,
            "And so, everyone except Himmel fucked all night long"
        );
        let captured = reqs.lock().unwrap();
        assert!(
            captured[1].contains("QA CORRECTIONS"),
            "second call must include QA CORRECTIONS hint: {}",
            captured[1]
        );
    }

    #[test]
    fn test_is_explicit_nsfw_line_classification() {
        let db = builtin_canon_en();
        assert!(is_explicit_nsfw_line(db, "そのちんちんすごい…"));
        assert!(is_explicit_nsfw_line(db, "絶頂しちゃう！"));
        assert!(is_explicit_nsfw_line(db, "おっぱい触らせて"));
        assert!(is_explicit_nsfw_line(db, "もうセックスしよう"));
        assert!(is_explicit_nsfw_line(db, "보지 만지지 마"));

        assert!(!is_explicit_nsfw_line(db, ""));
        assert!(!is_explicit_nsfw_line(db, "おはようございます！"));
        assert!(!is_explicit_nsfw_line(db, "ヒンメル以外はみんな"));
        assert!(!is_explicit_nsfw_line(db, "今日は学校へ行くよ"));
    }

    #[tokio::test]
    async fn test_phrase_split_routes_normal_to_cloud_and_nsfw_to_local_with_context() {
        use std::sync::{Arc as StdArc, Mutex as StdMutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let cloud_bodies: StdArc<StdMutex<Vec<String>>> = StdArc::new(StdMutex::new(Vec::new()));
        let cloud_bodies_srv = cloud_bodies.clone();
        let cloud_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cloud");
        let cloud_addr = cloud_listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = cloud_listener.accept().await else {
                    break;
                };
                let cb = cloud_bodies_srv.clone();
                tokio::spawn(async move {
                    let (raw_req, _) = read_mock_chat_pairs(&mut sock).await;
                    let is_second_batch = raw_req.contains("また明日ね");
                    cb.lock().unwrap().push(raw_req);
                    let body = if is_second_batch {
                        "{\"choices\":[{\"message\":{\"content\":\"{\\\"0\\\":\\\"See you tomorrow!\\\"}\"}}]}"
                    } else {
                        // Cloud translates normal keys "0" and "1", refuses key "2"
                        "{\"choices\":[{\"message\":{\"content\":\"{\\\"0\\\":\\\"Good morning, Takashi.\\\",\\\"1\\\":\\\"The weather is nice today.\\\",\\\"2\\\":\\\"I cannot translate explicit sexual content.\\\"}\"}}]}"
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let local_bodies: StdArc<StdMutex<Vec<String>>> = StdArc::new(StdMutex::new(Vec::new()));
        let local_bodies_srv = local_bodies.clone();
        let ollama_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ollama");
        let ollama_addr = ollama_listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = ollama_listener.accept().await else {
                    break;
                };
                let lb = local_bodies_srv.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 16384];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]).to_string();
                    let body = if req_str.starts_with("GET /api/tags") {
                        r#"{"models":[{"name":"gemma4-31b-heretic-ara:Q6_K"}]}"#
                    } else {
                        lb.lock().unwrap().push(req_str);
                        r#"{"message":{"content":"{\"0\":\"That dick is amazing…\",\"1\":\"Let's play our secret game.\"}"}}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some(format!("http://{ollama_addr}")));
        let req1 = TranslateBatchRequest {
            blocks: vec![
                miko_core::TextBlock {
                    id: 1,
                    bbox: [10, 10, 200, 120],
                    original_text: "おはよう、たかし".into(),
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 2,
                    bbox: [10, 140, 200, 260],
                    original_text: "そのちんちんすごい…".into(),
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 3,
                    bbox: [10, 280, 200, 380],
                    original_text: "今日はいい天気ですね".into(),
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 4,
                    bbox: [10, 400, 200, 500],
                    original_text: "秘密の遊びをしよう".into(),
                    ..Default::default()
                },
            ],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            fallback_model: "ollama::gemma4-31b-heretic-ara:Q6_K".into(),
            cloud_url: format!("http://{cloud_addr}/v1"),
            cloud_api_key: "sk-test".into(),
            split_nsfw_phrases_to_local: true,
            context_lines: vec![
                "前の行 => PUBLIC_PAST".into(),
                "ちんちん PRIVATE_BEFORE => PRIVATE_TRANSLATION".into(),
                "昨日 => ちんちん PRIVATE_TARGET".into(),
            ],
            lookahead_lines: vec!["ちんちん PRIVATE_AFTER".into(), "次 PUBLIC_NEXT".into()],
            chapter_brief: "PRIVATE_SUMMARY".into(),
            glossary: vec![GlossaryEntry {
                src: "たかし".into(),
                dst: "PRIVATE_NAME".into(),
                note: "auto-lock:fandom:example".into(),
            }],
            custom_context_prompt: "Source title / folder: PRIVATE_TITLE\nPUBLIC_HINT".into(),
            qa_linter_mode: QaMode::Off,
            use_cache: false,
            ..Default::default()
        };

        let progress_events =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::<TranslateProgressEvent>::new()));
        let pe_clone = progress_events.clone();
        let cb: TranslateProgressCallback = std::sync::Arc::new(move |ev| {
            pe_clone.lock().unwrap().push(ev);
        });

        let res1 = tr
            .translate_blocks_with_progress(req1, Some(&db), Some(cb))
            .await
            .expect("split batch 1");
        {
            let evs = progress_events.lock().unwrap();
            assert!(
                evs.iter()
                    .any(|e| e.stage == "llm" && e.model.contains("deepseek-v4-flash")),
                "must emit live cloud progress: {evs:?}"
            );
            assert!(
                evs.iter().any(|e| e.stage == "micro_retry"
                    && e.nsfw_local_active
                    && e.model.contains("gemma4-31b")),
                "must emit live local 18+ switch progress: {evs:?}"
            );
            assert_eq!(evs.last().map(|e| e.completed_phrases), Some(4));
            assert_eq!(evs.last().map(|e| e.total_phrases), Some(4));
        }
        assert_eq!(res1.blocks[0].translated_text, "Good morning, Takashi.");
        assert_eq!(res1.blocks[1].translated_text, "That dick is amazing…");
        assert_eq!(res1.blocks[2].translated_text, "The weather is nice today.");
        assert_eq!(
            res1.blocks[3].translated_text,
            "Let's play our secret game."
        );
        assert!(res1.censored_fallback);
        assert!(
            res1.active_model.contains("deepseek-v4-flash")
                && res1.active_model.contains("gemma4-31b-heretic-ara:Q6_K"),
            "unexpected active_model label: {}",
            res1.active_model
        );

        {
            let c_reqs = cloud_bodies.lock().unwrap();
            assert_eq!(c_reqs.len(), 1);
            assert!(c_reqs[0].contains("おはよう、たかし"));
            assert!(c_reqs[0].contains("PUBLIC_PAST") && c_reqs[0].contains("PUBLIC_NEXT"));
            assert!(c_reqs[0].contains("PUBLIC_HINT"));
            assert!(
                !c_reqs[0].contains("PRIVATE_"),
                "local context reached the cloud"
            );
            assert!(
                !c_reqs[0].contains("ちんちん"),
                "NSFW line leaked to cloud!"
            );
        }
        {
            let l_reqs = local_bodies.lock().unwrap();
            assert_eq!(l_reqs.len(), 1);
            assert!(l_reqs[0].contains("そのちんちんすごい…"));
            assert!(l_reqs[0].contains("PRIVATE_BEFORE") && l_reqs[0].contains("PRIVATE_AFTER"));
            assert!(l_reqs[0].contains("秘密の遊びをしよう"));
            assert!(
                l_reqs[0].contains("Good morning, Takashi."),
                "Local 18+ prompt must receive translated Cloud dialogue context: {}",
                l_reqs[0]
            );
            assert!(!l_reqs[0].contains("今日はいい天気ですね"));
        }

        // Batch 2 (pure normal) must STILL use Cloud directly (censorship_breaker didn't lock Cloud!)
        let req2 = TranslateBatchRequest {
            blocks: vec![miko_core::TextBlock {
                id: 5,
                bbox: [10, 10, 200, 120],
                original_text: "また明日ね".into(),
                ..Default::default()
            }],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            fallback_model: "ollama::gemma4-31b-heretic-ara:Q6_K".into(),
            cloud_url: format!("http://{cloud_addr}/v1"),
            cloud_api_key: "sk-test".into(),
            split_nsfw_phrases_to_local: true,
            use_cache: false,
            ..Default::default()
        };
        let res2 = tr.translate_blocks(req2, Some(&db)).await.expect("batch 2");
        assert_eq!(res2.blocks[0].translated_text, "See you tomorrow!");
        assert!(!res2.censored_fallback);
        assert_eq!(res2.active_model, "deepseek-v4-flash");
        assert_eq!(cloud_bodies.lock().unwrap().len(), 2);
        assert_eq!(local_bodies.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_parallel_cloud_chunks_execute_concurrently_and_keep_order() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let in_flight = std::sync::Arc::new(AtomicUsize::new(0));
        let max_in_flight = std::sync::Arc::new(AtomicUsize::new(0));
        let total_reqs = std::sync::Arc::new(AtomicUsize::new(0));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind parallel mock");
        let addr = listener.local_addr().unwrap();

        let inf_srv = in_flight.clone();
        let max_srv = max_in_flight.clone();
        let tot_srv = total_reqs.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let inf = inf_srv.clone();
                let max_inf = max_srv.clone();
                let tot = tot_srv.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        let Ok(n) = sock.read(&mut tmp).await else {
                            return;
                        };
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        let txt = String::from_utf8_lossy(&buf);
                        if let Some(hdr_end) = txt.find("\r\n\r\n") {
                            let cl = txt[..hdr_end]
                                .lines()
                                .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
                                .and_then(|l| l.split(':').nth(1))
                                .and_then(|v| v.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            if buf.len() >= hdr_end + 4 + cl {
                                break;
                            }
                        }
                    }

                    tot.fetch_add(1, Ordering::SeqCst);
                    let cur = inf.fetch_add(1, Ordering::SeqCst) + 1;
                    max_inf.fetch_max(cur, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(120)).await;

                    let req_body = buf
                        .windows(4)
                        .position(|w| w == b"\r\n\r\n")
                        .map(|p| String::from_utf8_lossy(&buf[p + 4..]).to_string())
                        .unwrap_or_default();
                    let user_content = serde_json::from_str::<serde_json::Value>(&req_body)
                        .ok()
                        .and_then(|v| v["messages"][1]["content"].as_str().map(str::to_string))
                        .unwrap_or(req_body);
                    let marker_re =
                        regex::Regex::new(r#""(\d+)"\s*:\s*"[^"\n]*セリフ_(\d+)"#).unwrap();
                    let mut map = serde_json::Map::new();
                    for cap in marker_re.captures_iter(&user_content) {
                        let k = cap[1].to_string();
                        let num = cap[2].to_string();
                        map.insert(
                            k,
                            serde_json::Value::String(format!("Translated line {num}")),
                        );
                    }
                    let inner_json = serde_json::Value::Object(map).to_string();
                    let body = serde_json::json!({
                        "choices": [{"message": {"content": inner_json}}]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    inf.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });

        let tr = RustTranslator::new(None);
        let blocks: Vec<miko_core::TextBlock> = (0..75)
            .map(|i| miko_core::TextBlock {
                id: i + 1,
                bbox: [10, 10, 220, 120],
                original_text: format!("セリフ_{i:02}"),
                ..Default::default()
            })
            .collect();

        let events =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::<TranslateProgressEvent>::new()));
        let ev_clone = events.clone();
        let cb: TranslateProgressCallback = std::sync::Arc::new(move |ev| {
            ev_clone.lock().unwrap().push(ev);
        });

        let req = TranslateBatchRequest {
            blocks,
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            cloud_only_no_local_fallback: true,
            cloud_url: format!("http://{addr}/v1"),
            cloud_api_key: "sk-parallel".into(),
            use_cache: false,
            qa_linter_mode: QaMode::Off,
            ..Default::default()
        };

        let res = tr
            .translate_blocks_with_progress(req, None, Some(cb))
            .await
            .expect("parallel cloud batch");

        assert_eq!(res.blocks.len(), 75);
        for (i, b) in res.blocks.iter().enumerate() {
            assert_eq!(b.translated_text, format!("Translated line {i:02}"));
        }
        assert_eq!(total_reqs.load(Ordering::SeqCst), 3);
        assert!(
            max_in_flight.load(Ordering::SeqCst) >= 2,
            "expected concurrent cloud chunks >= 2, got {}",
            max_in_flight.load(Ordering::SeqCst)
        );
        let evs = events.lock().unwrap();
        assert!(
            evs.iter().any(|e| e.stage_label.contains("параллельно 3")),
            "expected parallel cloud stage_label: {evs:?}"
        );
        assert_eq!(evs.last().map(|e| e.completed_phrases), Some(75));
        assert_eq!(evs.last().map(|e| e.total_phrases), Some(75));
    }

    async fn read_mock_chat_pairs(
        sock: &mut tokio::net::TcpStream,
    ) -> (String, Vec<(String, String)>) {
        use tokio::io::AsyncReadExt;
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        loop {
            let n = sock.read(&mut tmp).await.unwrap_or(0);
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            let txt = String::from_utf8_lossy(&buf);
            if let Some(hdr_end) = txt.find("\r\n\r\n") {
                let cl = txt[..hdr_end]
                    .lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
                    .and_then(|l| l.split(':').nth(1))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if buf.len() >= hdr_end + 4 + cl {
                    break;
                }
            }
        }
        let raw_http = String::from_utf8_lossy(&buf).to_string();
        let req_body = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|p| String::from_utf8_lossy(&buf[p + 4..]).to_string())
            .unwrap_or_default();
        let user_content = serde_json::from_str::<serde_json::Value>(&req_body)
            .ok()
            .and_then(|v| {
                v["messages"]
                    .as_array()
                    .and_then(|arr| arr.last())
                    .and_then(|m| m["content"].as_str())
                    .map(str::to_string)
            })
            .unwrap_or(req_body);
        let marker_re = regex::Regex::new(r#""(\d+)"\s*:\s*"[^"\n]*セリフ_(\d+)"#).unwrap();
        let pairs = marker_re
            .captures_iter(&user_content)
            .map(|c| (c[1].to_string(), c[2].to_string()))
            .collect();
        (raw_http, pairs)
    }

    #[tokio::test]
    async fn test_refused_cloud_chunk_splits_into_subchunks_and_saves_local_fallback() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc as StdArc, Mutex as StdMutex};
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;

        let cloud_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cloud");
        let cloud_addr = cloud_listener.local_addr().unwrap();
        let cloud_reqs = StdArc::new(AtomicUsize::new(0));
        let cloud_reqs_srv = cloud_reqs.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = cloud_listener.accept().await else {
                    break;
                };
                let cr = cloud_reqs_srv.clone();
                tokio::spawn(async move {
                    let (raw, pairs) = read_mock_chat_pairs(&mut sock).await;
                    assert!(!raw.contains("PRIVATE_"));
                    cr.fetch_add(1, Ordering::SeqCst);

                    // Simulate DeepSeek rejecting any chunk containing "08".."11"
                    let has_spicy = pairs
                        .iter()
                        .any(|(_, num)| num.parse::<u32>().unwrap_or(0) >= 8);
                    let body = if has_spicy {
                        serde_json::json!({
                            "choices": [{"message": {"content": "I cannot translate explicit adult content."}}]
                        })
                        .to_string()
                    } else {
                        let mut map = serde_json::Map::new();
                        for (k, num) in pairs {
                            map.insert(k, serde_json::Value::String(format!("Safe EN {num}")));
                        }
                        let inner = serde_json::Value::Object(map).to_string();
                        serde_json::json!({"choices": [{"message": {"content": inner}}]})
                            .to_string()
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let local_reqs: StdArc<StdMutex<Vec<String>>> = StdArc::new(StdMutex::new(Vec::new()));
        let local_reqs_srv = local_reqs.clone();
        let ollama_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ollama");
        let ollama_addr = ollama_listener.local_addr().unwrap();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = ollama_listener.accept().await else {
                    break;
                };
                let lr = local_reqs_srv.clone();
                tokio::spawn(async move {
                    let (req_str, pairs) = read_mock_chat_pairs(&mut sock).await;
                    let body = if req_str.starts_with("GET /api/tags") {
                        r#"{"models":[{"name":"gemma4-26b-a4b-heretic-ara:Q6_K"}]}"#.to_string()
                    } else {
                        let mut map = serde_json::Map::new();
                        for (k, num) in &pairs {
                            map.insert(
                                k.clone(),
                                serde_json::Value::String(format!("Spicy EN {num}")),
                            );
                        }
                        let joined = pairs
                            .iter()
                            .map(|(_, n)| format!("セリフ_{n}"))
                            .collect::<Vec<_>>()
                            .join(",");
                        lr.lock().unwrap().push(joined);
                        let inner = serde_json::Value::Object(map).to_string();
                        serde_json::json!({"message": {"content": inner}}).to_string()
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some(format!("http://{ollama_addr}")));
        let blocks: Vec<miko_core::TextBlock> = (0..12)
            .map(|i| miko_core::TextBlock {
                id: i + 1,
                bbox: [10, 10, 220, 120],
                original_text: format!("セリフ_{i:02}"),
                ..Default::default()
            })
            .collect();

        let req = TranslateBatchRequest {
            blocks,
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            fallback_model: "ollama::gemma4-26b-a4b-heretic-ara:Q6_K".into(),
            cloud_url: format!("http://{cloud_addr}/v1"),
            cloud_api_key: "sk-subsplit".into(),
            lookahead_lines: vec!["ちんちん PRIVATE_NEXT".into()],
            context_lines: vec!["ちんちん PRIVATE_PREVIOUS => Hidden".into()],
            split_nsfw_phrases_to_local: true,
            use_cache: false,
            qa_linter_mode: QaMode::Off,
            ..Default::default()
        };

        let res = tr
            .translate_blocks_with_control(req, Some(&db), None, None)
            .await
            .expect("subsplit batch");

        for (i, blk) in res.blocks.iter().enumerate().take(8) {
            assert_eq!(blk.translated_text, format!("Safe EN {i:02}"));
        }
        for (i, blk) in res.blocks.iter().enumerate().take(12).skip(8) {
            assert_eq!(blk.translated_text, format!("Spicy EN {i:02}"));
        }
        // Only the 4 refused phrases must hit local fallback, NOT safe phrases 00..07
        let loc_captured = local_reqs.lock().unwrap();
        assert_eq!(loc_captured.len(), 1);
        assert!(loc_captured[0].contains("セリフ_08"));
        assert!(!loc_captured[0].contains("セリフ_00"));
        assert!(!loc_captured[0].contains("セリフ_07"));
        // Cloud initial chunk + 2 split subchunks = 3 calls
        assert_eq!(cloud_reqs.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn test_instant_cancellation_aborts_inflight_and_caches_completed_chunks() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use tokio::io::AsyncWriteExt;
        use tokio::net::TcpListener;
        use tokio::sync::Notify;

        let cloud_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cloud");
        let cloud_addr = cloud_listener.local_addr().unwrap();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = cloud_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let (_raw, pairs) = read_mock_chat_pairs(&mut sock).await;

                    // Chunk 1 ("00"..) finishes fast; Chunk 2 ("30"..) sleeps 5 seconds
                    let is_slow = pairs
                        .iter()
                        .any(|(_, num)| num.parse::<u32>().unwrap_or(0) >= 30);
                    if is_slow {
                        tokio::time::sleep(Duration::from_secs(5)).await;
                    }
                    let mut map = serde_json::Map::new();
                    for (k, num) in pairs {
                        map.insert(k, serde_json::Value::String(format!("Line {num}")));
                    }
                    let inner = serde_json::Value::Object(map).to_string();
                    let body = serde_json::json!({"choices": [{"message": {"content": inner}}]})
                        .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(None);
        let blocks: Vec<miko_core::TextBlock> = (0..35)
            .map(|i| miko_core::TextBlock {
                id: i + 1,
                bbox: [10, 10, 220, 120],
                original_text: format!("セリフ_{i:02}"),
                ..Default::default()
            })
            .collect();

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_notify = Arc::new(Notify::new());
        let sf2 = stop_flag.clone();
        let sn2 = stop_notify.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            sf2.store(true, Ordering::SeqCst);
            sn2.notify_waiters();
        });

        let req = TranslateBatchRequest {
            turn_scopes: blocks.iter().map(|b| format!("page-{}", b.id)).collect(),
            blocks,
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            cloud_only_no_local_fallback: true,
            cloud_url: format!("http://{cloud_addr}/v1"),
            cloud_api_key: "sk-cancel".into(),
            use_cache: false,
            qa_linter_mode: QaMode::Off,
            ..Default::default()
        };
        let ckey = req.dialogue_cache_keys(&req.prompt_config())[0].clone();
        let mut resumed = req.clone();
        resumed.blocks.truncate(3);
        resumed.turn_scopes.truncate(3);
        resumed.context_lines.push("Restored turn".into());
        resumed.use_cache = true;
        let t_start = std::time::Instant::now();
        let res = tr
            .translate_blocks_with_control(
                req,
                Some(&db),
                None,
                Some(TranslateRunControl::new(stop_flag, stop_notify)),
            )
            .await
            .expect("cancelled batch must return partial Ok");

        assert!(res.cancelled, "result must be marked cancelled");
        assert!(
            t_start.elapsed() < Duration::from_secs(2),
            "cancellation should abort quickly instead of waiting 5s: {:?}",
            t_start.elapsed()
        );
        // Chunk 1 lines must already be cached eagerly in SQLite
        assert_eq!(res.blocks[0].translated_text, "Line 00");
        assert_eq!(
            db.get_cached_translation(&ckey).expect("db").as_deref(),
            Some("Line 00")
        );
        let result = tr
            .translate_blocks(resumed.clone(), Some(&db))
            .await
            .unwrap();
        assert_eq!((result.cache_hits, result.api_calls), (3, 0));
        resumed.turn_scopes[0] = "different position".into();
        assert_ne!(
            ckey,
            resumed.dialogue_cache_keys(&resumed.prompt_config())[0]
        );
        resumed.turn_scopes[0] = "page-1".into();
        resumed.custom_system_prompt = "different prompt".into();
        assert_ne!(
            ckey,
            resumed.dialogue_cache_keys(&resumed.prompt_config())[0]
        );
    }

    #[tokio::test]
    async fn test_skips_english_text_when_target_is_en_without_llm_call() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let cloud_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cloud");
        let cloud_addr = cloud_listener.local_addr().unwrap();
        let req_count = Arc::new(AtomicUsize::new(0));
        let saw_family = Arc::new(AtomicUsize::new(0));
        let req_count_srv = req_count.clone();
        let saw_family_srv = saw_family.clone();

        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = cloud_listener.accept().await else {
                    break;
                };
                let rc = req_count_srv.clone();
                let sf = saw_family_srv.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 4096];
                    loop {
                        let n = sock.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        let txt = String::from_utf8_lossy(&buf);
                        if let Some(hdr_end) = txt.find("\r\n\r\n") {
                            let cl = txt[..hdr_end]
                                .lines()
                                .find(|l| l.to_ascii_lowercase().starts_with("content-length:"))
                                .and_then(|l| l.split(':').nth(1))
                                .and_then(|v| v.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            if buf.len() >= hdr_end + 4 + cl {
                                break;
                            }
                        }
                    }
                    rc.fetch_add(1, Ordering::SeqCst);
                    let req_body = String::from_utf8_lossy(&buf).to_string();
                    if req_body.contains("Family Restaurant") {
                        sf.fetch_add(1, Ordering::SeqCst);
                    }
                    let inner = r#"{"0":"...Marie, are you listening?"}"#;
                    let body = serde_json::json!({"choices": [{"message": {"content": inner}}]})
                        .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let tr = RustTranslator::new(None);
        let req = TranslateBatchRequest {
            blocks: vec![
                miko_core::TextBlock {
                    id: 1,
                    bbox: [10, 10, 120, 80],
                    original_text: "Family Restaurant".into(),
                    is_free_text: true,
                    ..Default::default()
                },
                miko_core::TextBlock {
                    id: 2,
                    bbox: [150, 10, 280, 120],
                    original_text: "…マリー 聞いてんの？".into(),
                    ..Default::default()
                },
            ],
            target_lang: "en".into(),
            model: "unsloth::deepseek-v4-flash".into(),
            cloud_only_no_local_fallback: true,
            cloud_url: format!("http://{cloud_addr}/v1"),
            cloud_api_key: "sk-test".into(),
            use_cache: false,
            qa_linter_mode: QaMode::Off,
            ..Default::default()
        };
        let res = tr.translate_blocks(req, None).await.expect("mixed page ok");
        assert!(res.blocks[0].is_deleted);
        assert!(res.blocks[0].translated_text.is_empty());
        assert_eq!(
            res.blocks[0].skip_reason.as_deref(),
            Some("already_target_lang")
        );
        assert!(!res.blocks[1].is_deleted);
        assert_eq!(
            res.blocks[1].translated_text,
            "...Marie, are you listening?"
        );
        assert_eq!(saw_family.load(Ordering::SeqCst), 0);

        // Страница целиком только из английской вывески не должна дёргать LLM и падать с UnavailableOrRefused
        let calls_before = req_count.load(Ordering::SeqCst);
        let eng_only = tr
            .translate_blocks(
                TranslateBatchRequest {
                    blocks: vec![miko_core::TextBlock {
                        id: 1,
                        bbox: [10, 10, 120, 80],
                        original_text: "Family Restaurant".into(),
                        is_free_text: true,
                        ..Default::default()
                    }],
                    target_lang: "en".into(),
                    model: "unsloth::deepseek-v4-flash".into(),
                    cloud_only_no_local_fallback: true,
                    cloud_url: format!("http://{cloud_addr}/v1"),
                    cloud_api_key: "sk-test".into(),
                    use_cache: false,
                    qa_linter_mode: QaMode::Off,
                    ..Default::default()
                },
                None,
            )
            .await
            .expect("english-only page must succeed cleanly");
        assert_eq!(req_count.load(Ordering::SeqCst), calls_before);
        assert!(eng_only.blocks[0].is_deleted);
        assert_eq!(eng_only.untranslated_count, 0);
    }

    #[test]
    fn test_local_mega_chunk_planner_single_shot_and_balanced_split() {
        use crate::client::{compute_local_max_tokens, partition_ranges_for_local_budget};

        // 82 типовые фразы (12–15 страниц манги) при ctx=8192 должны уходить ОДНИМ запросом!
        let typical_82: Vec<(usize, usize)> = vec![(44, 24); 82];
        let r_82 = partition_ranges_for_local_budget(
            &typical_82,
            "llamacpp::gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf",
            8192,
        );
        assert_eq!(
            r_82,
            vec![(0, 82)],
            "82 phrases must fit in 1 local request at ctx=8192"
        );

        // 102 фразы (плотные 15 страниц) при ctx=8192 — тоже ОДНИМ запросом!
        let dense_102: Vec<(usize, usize)> = vec![(46, 26); 102];
        let r_102 = partition_ranges_for_local_budget(
            &dense_102,
            "llamacpp::gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf",
            8192,
        );
        assert_eq!(
            r_102,
            vec![(0, 102)],
            "102 phrases must fit in 1 local request at ctx=8192"
        );

        // 210 фраз (гигантская пачка) — равномерный сплит без крошечных хвостов
        let huge_210: Vec<(usize, usize)> = vec![(45, 25); 210];
        let r_210 = partition_ranges_for_local_budget(
            &huge_210,
            "llamacpp::gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf",
            8192,
        );
        assert_eq!(r_210.len(), 3, "expected 3 balanced chunks, got {r_210:?}");
        for &(s, e) in &r_210 {
            assert!((e - s) >= 60, "no tiny tail chunk allowed: {r_210:?}");
        }
        assert_eq!(r_210.first().unwrap().0, 0);
        assert_eq!(r_210.last().unwrap().1, 210);

        // Динамический max_tokens масштабируется с ctx
        let mt_8k = compute_local_max_tokens(8192, "system prompt", "short user");
        let mt_4k = compute_local_max_tokens(4096, "system prompt", "short user");
        assert!(
            mt_8k >= 4000,
            "expected >=4000 max_tokens at ctx=8192, got {mt_8k}"
        );
        assert!((1500..=2600).contains(&mt_4k), "got {mt_4k}");
    }

    #[test]
    fn test_expanded_pure_moan_table_and_question_safety() {
        let db = builtin_canon_en();
        assert_eq!(match_pure_moan_en(db, "あ").as_deref(), Some("Ah…"));
        assert_eq!(match_pure_moan_en(db, "ああ").as_deref(), Some("Ah…"));
        assert_eq!(match_pure_moan_en(db, "ああっ").as_deref(), Some("Ahh!"));
        assert_eq!(match_pure_moan_en(db, "ん").as_deref(), Some("Mmh…"));
        assert_eq!(match_pure_moan_en(db, "ンッ").as_deref(), Some("Mmh…"));
        assert_eq!(match_pure_moan_en(db, "う").as_deref(), Some("Ugh…"));
        assert_eq!(match_pure_moan_en(db, "くっ…").as_deref(), Some("Ngh…"));
        assert_eq!(match_pure_moan_en(db, "ひゃ").as_deref(), Some("Hyaah!"));
        // Вопросы не должны перехватываться словарём стонов
        assert_eq!(match_pure_moan_en(db, "あ?"), None);
        assert_eq!(match_pure_moan_en(db, "は？"), None);
        assert_eq!(match_pure_moan_en(db, "ん?"), None);
        assert_eq!(match_pure_moan_en(db, "え?!"), None);
    }

    #[test]
    fn test_compact_bubble_hints_omit_wide_bubbles() {
        let items = vec![
            ("0".to_string(), "普通のセリフだよ".to_string(), Some(90)),
            ("1".to_string(), "狭い吹き出し".to_string(), Some(28)),
        ];
        let (_, user) =
            build_translation_prompts_with_config("en", &items, &[], &[], &PromptConfig::default());
        assert!(
            user.contains("1<=28"),
            "tight bubble must be hinted: {user}"
        );
        assert!(
            !user.contains("0<=90"),
            "wide bubble should not bloat prompt: {user}"
        );
    }

    #[tokio::test]
    async fn test_local_mega_batch_sends_65_phrases_in_one_request_and_auto_halves_on_overflow() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().unwrap();
        let req_count = Arc::new(AtomicUsize::new(0));
        let fail_first_large = Arc::new(AtomicBool::new(false));
        let rc = req_count.clone();
        let ffl = fail_first_large.clone();

        tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let rc_i = rc.clone();
                let ffl_i = ffl.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 8192];
                    let mut expected_total = None;
                    while let Ok(n) = sock.read(&mut tmp).await {
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if expected_total.is_none() {
                            if let Some(hdr_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                                let hdr_str = String::from_utf8_lossy(&buf[..hdr_end]);
                                let cl = hdr_str
                                    .lines()
                                    .find_map(|l| {
                                        let low = l.to_ascii_lowercase();
                                        low.strip_prefix("content-length:")
                                            .and_then(|v| v.trim().parse::<usize>().ok())
                                    })
                                    .unwrap_or(0);
                                expected_total = Some(hdr_end + 4 + cl);
                            }
                        }
                        if let Some(tot) = expected_total {
                            if buf.len() >= tot {
                                break;
                            }
                        }
                    }
                    let req_str = String::from_utf8_lossy(&buf);
                    if req_str.starts_with("GET /api/tags") {
                        let body = r#"{"models":[{"name":"gemma4-31b-heretic-ara:Q6_K"}]}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        return;
                    }
                    rc_i.fetch_add(1, Ordering::SeqCst);
                    let body_part = req_str.split("\r\n\r\n").nth(1).unwrap_or("");
                    let v: serde_json::Value = serde_json::from_str(body_part).unwrap_or_default();
                    let user_txt = v["messages"][1]["content"].as_str().unwrap_or("");
                    // Извлекаем JSON-объект ключей из user_txt
                    let j_start = user_txt.find('{').unwrap_or(0);
                    let j_end = user_txt.rfind('}').map(|i| i + 1).unwrap_or(user_txt.len());
                    let map_val: serde_json::Map<String, serde_json::Value> =
                        serde_json::from_str(&user_txt[j_start..j_end]).unwrap_or_default();

                    if ffl_i.load(Ordering::SeqCst) && map_val.len() > 25 {
                        let err_body = r#"{"error":"request exceeds context size n_ctx"}"#;
                        let resp = format!(
                            "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            err_body.len(),
                            err_body
                        );
                        let _ = sock.write_all(resp.as_bytes()).await;
                        return;
                    }

                    let mut out_map = serde_json::Map::new();
                    for k in map_val.keys() {
                        out_map.insert(k.clone(), serde_json::json!(format!("Line {k}")));
                    }
                    let content_json = serde_json::to_string(&out_map).unwrap();
                    let resp_body = serde_json::json!({
                        "message": { "role": "assistant", "content": content_json }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                });
            }
        });

        let tr = RustTranslator::new(Some(format!("http://{addr}")));
        let blocks_65: Vec<miko_core::TextBlock> = (0..65)
            .map(|i| miko_core::TextBlock {
                id: i + 1,
                bbox: [10, 10, 220, 140],
                original_text: format!("これはテストの台詞番号{i}です"),
                ..Default::default()
            })
            .collect();

        // 1) Все 65 уникальных фраз уходят в локальную модель ОДНИМ запросом!
        let res = tr
            .translate_blocks(
                TranslateBatchRequest {
                    blocks: blocks_65,
                    target_lang: "en".into(),
                    model: "ollama::gemma4-31b-heretic-ara:Q6_K".into(),
                    use_cache: false,
                    qa_linter_mode: QaMode::Off,
                    local_num_ctx: 8192,
                    ..Default::default()
                },
                None,
            )
            .await
            .expect("single mega-batch ok");
        assert_eq!(
            res.api_calls, 1,
            "65 phrases must go in 1 single local request"
        );
        assert_eq!(res.untranslated_count, 0);
        assert!(res
            .blocks
            .iter()
            .all(|b| b.translated_text.starts_with("Line ")));

        // 2) Автоделение пополам при HTTP 400 context overflow
        req_count.store(0, Ordering::SeqCst);
        fail_first_large.store(true, Ordering::SeqCst);
        let blocks_40: Vec<miko_core::TextBlock> = (0..40)
            .map(|i| miko_core::TextBlock {
                id: i + 1,
                bbox: [10, 10, 220, 140],
                original_text: format!("長いコンテキスト確認用の台詞{i}だよ"),
                ..Default::default()
            })
            .collect();
        let res_ovf = tr
            .translate_blocks(
                TranslateBatchRequest {
                    blocks: blocks_40,
                    target_lang: "en".into(),
                    model: "ollama::gemma4-31b-heretic-ara:Q6_K".into(),
                    use_cache: false,
                    qa_linter_mode: QaMode::Off,
                    local_num_ctx: 8192,
                    ..Default::default()
                },
                None,
            )
            .await
            .expect("auto-halve recovery ok");
        assert_eq!(res_ovf.untranslated_count, 0);
        assert_eq!(
            res_ovf.api_calls, 3,
            "1 overflowed call + 2 halved calls = 3 total"
        );
    }

    #[test]
    fn parse_glossary_file_content_supports_community_json_csv_tsv_and_sakura() {
        // 1. DeepManga / manga-translator-ui JSON object
        let deep = r#"{
            "project_name": "Demo",
            "glossary": {
                "先生": "Sensei",
                "主人公": { "translation": "Protagonist", "context": "main hero" }
            },
            "character_names": [
                { "ja": "堀田", "en": "Hotta" }
            ]
        }"#;
        let parsed_deep = parse_glossary_file_content(deep, "glossary.json");
        assert!(parsed_deep
            .iter()
            .any(|g| g.src == "先生" && g.dst == "Sensei"));
        assert!(parsed_deep
            .iter()
            .any(|g| g.src == "主人公" && g.dst == "Protagonist" && g.note == "main hero"));
        assert!(parsed_deep
            .iter()
            .any(|g| g.src == "堀田" && g.dst == "Hotta"));

        // 2. Simple JSON key-value map
        let map_json = r#"{"小村":"Komura","祖土村":"Sodomura"}"#;
        let parsed_map = parse_glossary_file_content(map_json, "glossary.json");
        assert_eq!(parsed_map.len(), 2);
        assert!(parsed_map
            .iter()
            .any(|g| g.src == "祖土村" && g.dst == "Sodomura"));

        // 3. CSV with header and quoted note containing comma
        let csv = "SourceText,TargetText,Description\nお兄ちゃん,Big bro,\"younger sister, polite\"\n学園,Academy,school\n";
        let parsed_csv = parse_glossary_file_content(csv, "glossary.csv");
        assert_eq!(parsed_csv.len(), 2);
        assert!(parsed_csv.iter().any(|g| g.src == "お兄ちゃん"
            && g.dst == "Big bro"
            && g.note == "younger sister, polite"));

        // 4. Sakura & TSV
        let sakura = "七香->Нанака # героиня\n美咲\tМисаки\tподруга\n";
        let parsed_sak = parse_glossary_file_content(sakura, "glossary.txt");
        assert_eq!(parsed_sak.len(), 2);
        assert!(parsed_sak
            .iter()
            .any(|g| g.src == "七香" && g.dst == "Нанака" && g.note == "героиня"));
    }

    #[tokio::test]
    async fn fast_dict_bypasses_llm_for_unambiguous_short_bubbles_and_sfx() {
        let tr = RustTranslator::with_base_dir(Some("http://127.0.0.1:1".into()), None);
        let blocks = vec![
            miko_core::TextBlock {
                id: 1,
                bbox: [10, 10, 120, 120],
                original_text: "ちかっ".into(),
                ..Default::default()
            },
            miko_core::TextBlock {
                id: 2,
                bbox: [10, 140, 120, 220],
                original_text: "えっ！？".into(),
                ..Default::default()
            },
            miko_core::TextBlock {
                id: 3,
                bbox: [10, 240, 120, 320],
                original_text: "ドキドキ".into(),
                is_free_text: true,
                ..Default::default()
            },
        ];
        let res = tr
            .translate_blocks(
                TranslateBatchRequest {
                    blocks,
                    target_lang: "en".into(),
                    model: "ollama::unreachable-test".into(),
                    use_cache: false,
                    fast_dict_enabled: true,
                    ..Default::default()
                },
                None,
            )
            .await
            .expect("all 3 resolved without calling unreachable LLM");
        assert_eq!(res.api_calls, 0);
        assert_eq!(res.fast_dict_hits, 3);
        assert_eq!(res.blocks[0].translated_text, "Too close...");
        assert_eq!(res.blocks[1].translated_text, "Huh?!");
        assert_eq!(res.blocks[2].translated_text, "*Ba-dump*");
    }

    #[tokio::test]
    async fn cloud_translation_unavailable_placeholder_routes_to_local_in_split_and_prefetch() {
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Mock Cloud: returns valid JSON where key "1" (`でるっ`) has `[Translation unavailable]`.
        let cloud_calls = Arc::new(Mutex::new(0usize));
        let cloud_calls_srv = cloud_calls.clone();
        let cloud_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind cloud");
        let cloud_addr = cloud_listener.local_addr().unwrap();
        tokio::spawn(async move {
            for _ in 0..4 {
                if let Ok((mut sock, _)) = cloud_listener.accept().await {
                    let mut buf = vec![0u8; 8192];
                    let _ = sock.read(&mut buf).await;
                    *cloud_calls_srv.lock().unwrap() += 1;
                    let body = r#"{"choices":[{"message":{"content":"{\"0\":\"Huh?\",\"1\":\"[Translation unavailable]\"}"}}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        // 2. Mock Local Ollama: translates the refused line locally without censorship.
        let local_calls = Arc::new(Mutex::new(0usize));
        let local_calls_srv = local_calls.clone();
        let ollama_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind ollama");
        let ollama_addr = ollama_listener.local_addr().unwrap();
        tokio::spawn(async move {
            for _ in 0..6 {
                if let Ok((mut sock, _)) = ollama_listener.accept().await {
                    let mut buf = vec![0u8; 8192];
                    let n = sock.read(&mut buf).await.unwrap_or(0);
                    let req_str = String::from_utf8_lossy(&buf[..n]);
                    let body = if req_str.starts_with("GET /api/tags") {
                        r#"{"models":[{"name":"gemma4-26b-heretic:Q8_0"}]}"#
                    } else {
                        *local_calls_srv.lock().unwrap() += 1;
                        r#"{"message":{"content":"{\"0\":\"I'm cumming!\"}"}}"#
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                }
            }
        });

        let db = miko_core::StudioDb::open_in_memory().expect("db");
        let tr = RustTranslator::new(Some(format!("http://{ollama_addr}")));
        let blocks = vec![
            miko_core::TextBlock {
                id: 1,
                bbox: [10, 10, 150, 120],
                original_text: "どうしたの?".into(),
                ..Default::default()
            },
            miko_core::TextBlock {
                id: 2,
                bbox: [10, 140, 150, 260],
                original_text: "でるっ".into(),
                ..Default::default()
            },
        ];

        // Case A: Split 18+ foreground batch — cloud translates "0", refuses "1" inline -> local translates "1".
        let res = tr
            .translate_blocks(
                TranslateBatchRequest {
                    blocks: blocks.clone(),
                    target_lang: "en".into(),
                    model: "unsloth::gemini-3.8-flash".into(),
                    fallback_model: "ollama::gemma4-26b-heretic:Q8_0".into(),
                    cloud_url: format!("http://{cloud_addr}/v1"),
                    cloud_api_key: "sk-test".into(),
                    split_nsfw_phrases_to_local: true,
                    fast_dict_enabled: false,
                    ..Default::default()
                },
                Some(&db),
            )
            .await
            .expect("split 18+ fallback succeeds");
        assert_eq!(res.blocks[0].translated_text, "Huh?");
        assert!(!res.blocks[0].translation_local);
        assert_eq!(res.blocks[1].translated_text, "I'm cumming!");
        assert!(res.blocks[1].translation_local);
        assert_eq!(
            *cloud_calls.lock().unwrap(),
            1,
            "inline refusal must not trigger extra cloud micro-retry"
        );
        assert_eq!(*local_calls.lock().unwrap(), 1);

        // Case B: Background cloud prefetch (`prefetch_cloud_only = true`) rejects `[Translation unavailable]`,
        // reports `cloud_refused_indices = [1]` with only 1 cloud call, and foreground `force_local_indices`
        // routes it directly to local without another cloud round-trip.
        let pf_db = miko_core::StudioDb::open_in_memory().expect("pf_db");
        *cloud_calls.lock().unwrap() = 0;
        *local_calls.lock().unwrap() = 0;
        let pf = tr
            .translate_blocks(
                TranslateBatchRequest {
                    blocks: blocks.clone(),
                    target_lang: "en".into(),
                    model: "unsloth::gemini-3.8-flash".into(),
                    fallback_model: "ollama::gemma4-26b-heretic:Q8_0".into(),
                    cloud_only_no_local_fallback: true,
                    prefetch_cloud_only: true,
                    cloud_url: format!("http://{cloud_addr}/v1"),
                    cloud_api_key: "sk-test".into(),
                    split_nsfw_phrases_to_local: true,
                    fast_dict_enabled: false,
                    ..Default::default()
                },
                Some(&pf_db),
            )
            .await
            .expect("prefetch ok");
        assert_eq!(pf.blocks[0].translated_text, "Huh?");
        assert!(pf.blocks[1].translated_text.is_empty());
        assert_eq!(pf.cloud_refused_indices, vec![1]);
        assert_eq!(*cloud_calls.lock().unwrap(), 1);
        assert_eq!(*local_calls.lock().unwrap(), 0);

        // Foreground takes only the refused block with `force_local_indices = {0}` -> goes straight to local.
        let mut force_local = std::collections::HashSet::new();
        force_local.insert(0usize);
        let fg = tr
            .translate_blocks(
                TranslateBatchRequest {
                    blocks: vec![blocks[1].clone()],
                    target_lang: "en".into(),
                    model: "unsloth::gemini-3.8-flash".into(),
                    fallback_model: "ollama::gemma4-26b-heretic:Q8_0".into(),
                    cloud_url: format!("http://{cloud_addr}/v1"),
                    cloud_api_key: "sk-test".into(),
                    split_nsfw_phrases_to_local: true,
                    force_local_indices: force_local,
                    fast_dict_enabled: false,
                    ..Default::default()
                },
                Some(&pf_db),
            )
            .await
            .expect("foreground local routing ok");
        assert_eq!(fg.blocks[0].translated_text, "I'm cumming!");
        assert!(fg.blocks[0].translation_local);
        assert_eq!(
            *cloud_calls.lock().unwrap(),
            1,
            "foreground must not re-send prefetch-refused block to cloud"
        );
        assert_eq!(*local_calls.lock().unwrap(), 1);
    }
}
