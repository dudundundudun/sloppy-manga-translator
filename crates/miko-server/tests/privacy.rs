//! Synthetic providers only. Keep full request bodies and fake keys in memory.
use axum::{
    body::{to_bytes, Body, Bytes},
    http::{HeaderMap, Request, Uri},
    response::{IntoResponse, Redirect},
    Json, Router,
};
use miko_server::{build_router, AppState};
use miko_translator::RustTranslator;
use serde_json::{json, Value};
use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex},
};
use tower::ServiceExt;

type Calls = Arc<Mutex<Vec<(String, String, Bytes)>>>;
const KEY_A: &str = "synthetic-alpha-only";
const KEY_B: &str = "synthetic-bravo-only";

async fn provider(redirect: Option<String>) -> (String, Calls) {
    let requests = Calls::default();
    let calls = requests.clone();
    let router = Router::new().fallback(move |uri: Uri, headers: HeaderMap, body: Bytes| {
        let dest = redirect.clone();
        let log = calls.clone();
        async move {
            if uri.path().ends_with("/api/tags") {
                return Json(json!({"models":[{"name":"local-test"}]})).into_response();
            }
            let auth = headers
                .get("authorization")
                .map(|v| v.to_str().unwrap())
                .unwrap_or("");
            log.lock()
                .unwrap()
                .push((uri.path().into(), auth.into(), body.clone()));
            if uri.path().starts_with("/redirect/") || (uri.path() == "/api/chat" && dest.is_some()) {
                return Redirect::temporary(&dest.unwrap()).into_response();
            }
            if uri.path().starts_with("/echo/") {
                return (axum::http::StatusCode::UNAUTHORIZED, auth.to_owned()).into_response();
            }
            if uri.path()=="/api/chat" && serde_json::from_slice::<Value>(&body).unwrap()["model"]=="reader" {
                return Json(json!({"message":{"content":json!({"0":"とうきょう","1":"大阪","2":"wrong answer"}).to_string()}})).into_response();
            }
            if uri.path() == "/api/chat" {
                return Json(json!({"message":{"content":"{\"0\":\"Local sentence.\"}"}}))
                    .into_response();
            }
            if uri.path().ends_with("/models") {
                return Json(json!({"data":[{"id":"public-model"}]})).into_response();
            }
            Json(json!({"choices":[{"message":{"content":"{\"0\":\"See you later.\"}"}}]}))
                .into_response()
        }
    });
    let socket = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", socket.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(socket, router).await.unwrap() });
    (url, requests)
}

fn app(root: &Path, ollama: &str) -> Router {
    let mut state = AppState::init(root.into()).unwrap();
    Arc::get_mut(&mut state).unwrap().translator = Arc::new(RustTranslator::with_base_dir(
        Some(ollama.into()),
        Some(root.into()),
    ));
    build_router(state)
}

async fn call(app: &Router, path: &str, payload: Value) -> Value {
    let req = Request::builder()
        .uri(path)
        .method(if payload.is_null() { "GET" } else { "POST" })
        .header("host", "127.0.0.1:8000")
        .header("content-type", "application/json")
        .body(if payload.is_null() {
            Body::empty()
        } else {
            Body::from(payload.to_string())
        })
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    assert!(res.status().is_success() || (path == "/test_prompt" && res.status().as_u16() == 502));
    let body = to_bytes(res.into_body(), 2_000_000).await.unwrap();
    let text = std::str::from_utf8(&body).unwrap();
    assert!(!text.contains(KEY_A) && !text.contains(KEY_B));
    serde_json::from_str(text).unwrap()
}

async fn use_provider(app: &Router) {
    call(app, "/models?refresh=true", Value::Null).await;
    call(
        app,
        "/test_prompt",
        json!({"text":"また明日ね","target_lang":"en"}),
    )
    .await;
}

fn assert_pair(calls: &Calls, expected: &str) {
    let mut calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(calls[0].0.ends_with("/models"));
    assert!(calls[1].0.ends_with("/chat/completions"));
    assert!(calls.iter().all(|(_, auth, _)| auth == expected));
    calls.clear();
}

#[tokio::test]
async fn provider_switch_restart_clear_and_redirects() {
    let (b, seen_b) = provider(None).await;
    let (a, seen_a) = provider(Some(format!("{b}/wrong"))).await;
    let root = temp_root();
    {
        let ui = app(&root, &a);
        call(&ui, "/settings", json!({"unsloth_url":format!("{a}/v1"),"unsloth_api_key":KEY_A,"cloud_only_no_local_fallback":true})).await;
        call(
            &ui,
            "/settings",
            json!({"unsloth_url":format!("{a}/v2/"),"unsloth_api_key":"  "}),
        )
        .await;
        use_provider(&ui).await;
        assert_pair(&seen_a, &format!("Bearer {KEY_A}"));
        let saved = call(&ui, "/settings", json!({"unsloth_url":format!("{b}/v1")})).await;
        use_provider(&ui).await;
        assert_pair(&seen_b, "");
        assert_eq!(saved["has_unsloth_key"], false);
    }
    {
        let ui = app(&root, &a);
        use_provider(&ui).await;
        assert_pair(&seen_b, "");
        call(&ui, "/settings", json!({"unsloth_api_key":KEY_B})).await;
    }
    {
        let ui = app(&root, &a);
        use_provider(&ui).await;
        assert_pair(&seen_b, &format!("Bearer {KEY_B}"));
        call(
            &ui,
            "/settings",
            json!({"clear_api_key":true,"unsloth_api_key":KEY_B}),
        )
        .await;
    }
    {
        let ui = app(&root, &a);
        use_provider(&ui).await;
        assert_pair(&seen_b, "");
        call(
            &ui,
            "/settings",
            json!({"unsloth_url":format!("{a}/redirect"),"unsloth_api_key":KEY_A}),
        )
        .await;
        use_provider(&ui).await;
        assert!(seen_b.lock().unwrap().is_empty());
        call(&ui, "/settings", json!({"unsloth_url":format!("{a}/echo")})).await;
        use_provider(&ui).await;
    }
    // Simulate changing just the URL in a bound file while the program is closed.
    let path = root.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(cfg["unsloth_api_key_origin"], a);
    cfg["unsloth_url"] = json!(b);
    fs::write(&path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    use_provider(&app(&root, &a)).await;
    assert_pair(&seen_b, "");
    fs::remove_dir_all(root).unwrap();
}

fn temp_root() -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let path = std::env::temp_dir().join(format!(
            "miko-provider-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::create_dir(&path) {
            Ok(()) => return path,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("Cannot create test directory: {e}"),
        }
    }
}

#[tokio::test]
async fn manual_translation_and_shortening_respect_the_original_route() {
    let (cloud, sent) = provider(None).await;
    let (local, received) = provider(None).await;
    let root = temp_root();
    let ui = app(&root, &local);
    call(
        &ui,
        "/settings",
        json!({
            "unsloth_url":cloud, "preflight_nsfw_split":true,
            "local_fallback_model_multilang":"ollama::local-test"
        }),
    )
    .await;
    let original = "ちんちん PRIVATE_ORIGINAL";
    let draft = "This is a neutral line from the local model.";
    call(
        &ui,
        "/test_prompt",
        json!({"text":original,"target_lang":"en"}),
    )
    .await;
    call(
        &ui,
        "/shorten_block_text",
        json!({"original_text":original,"text":draft,"target_lang":"en"}),
    )
    .await;
    let row = miko_core::TextBlock {
        id: 9,
        original_text: original.into(),
        translated_text: draft.into(),
        ..Default::default()
    };
    call(
        &ui,
        "/shorten_block_text",
        json!({"block_id":9,"blocks":[row],"target_lang":"en"}),
    )
    .await;
    assert_eq!(received.lock().unwrap().len(), 3);
    assert!(sent.lock().unwrap().is_empty());
    drop(ui);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn local_failure_never_calls_cloud_even_with_stale_model_and_profile() {
    let (cloud, seen_cloud) = provider(None).await;
    let (local, seen_local) = provider(Some(format!("{cloud}/wrong"))).await;
    let root = temp_root();
    // Ollama uses a fixed loopback origin. Redirect the actual chat route.
    let ui = app(&root, &local);
    for (model, profile) in [
        ("ollama::local-test", "balanced"),
        ("unsloth::stale", "local_only"),
    ] {
        call(
            &ui,
            "/settings",
            json!({"unsloth_url":&cloud, "selected_model":model,
            "translation_profile":profile, "local_fallback_model_multilang":"ollama::local-test"}),
        )
        .await;
        let reply = call(
            &ui,
            "/test_prompt",
            json!({"text":"また明日ね","target_lang":"en"}),
        )
        .await;
        assert!(reply.get("detail").is_some());
        assert!(seen_cloud.lock().unwrap().is_empty());
        assert!(seen_local
            .lock()
            .unwrap()
            .iter()
            .any(|(path, _, _)| path == "/api/chat"));
        seen_local.lock().unwrap().clear();
    }
    drop(ui);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn kana_and_context_readings_are_separate_and_never_send_pages_to_cloud() {
    let (cloud, sent) = provider(None).await;
    let (local, calls) = provider(None).await;
    let root = temp_root();
    let src = root.join("chapter");
    fs::create_dir_all(&src).unwrap();
    let mut state = AppState::init_in_memory(root.clone()).unwrap();
    state.allowed_roots.register_root(&root).unwrap();
    Arc::get_mut(&mut state).unwrap().translator = Arc::new(RustTranslator::with_base_dir(
        Some(local),
        Some(root.clone()),
    ));
    {
        let mut cfg = state.config.write().unwrap();
        cfg.unsloth_url = cloud;
        cfg.selected_model = "unsloth::cloud".into();
        cfg.local_fallback_model_multilang = "auto".into();
    }
    let scope = format!("folder:{}", src.to_string_lossy().to_ascii_lowercase());
    state
        .db
        .replace_glossary(
            &scope,
            &[miko_core::GlossaryEntry {
                src: "七香".into(),
                dst: "Нанака".into(),
                note: "героиня; romaji=Nanaka".into(),
            }],
        )
        .unwrap();
    let router = build_router(state);
    let mut input = json!({"source_dir":src,"blocks":[
        {"id":1,"original_text":"こんにちは","translated_text":"Hello!"},
        {"id":2,"original_text":"東京へ"},
        {"id":3,"original_text":"七香さん"},
        {"id":4,"original_text":"大阪"},
        {"id":5,"original_text":"横浜"},
        {"id":6,"original_text":"秘密","is_deleted":true}
    ]});
    for b in input["blocks"].as_array_mut().unwrap() {
        b["bbox"] = json!([1, 1, 60, 120]);
    }
    let basic = call(&router, "/page_romaji", input.clone()).await;
    assert_eq!(basic["status"], "partial");
    assert_eq!(basic["blocks"][0]["romaji_text"], "konnichiha");
    assert_eq!(basic["blocks"][2]["romaji_text"], "Nanakasan");
    assert_eq!(basic["blocks"][2]["romaji_source"], "glossary");
    assert_eq!(basic["unread"][0]["characters"], "東京");
    assert_eq!(basic["unread"].as_array().unwrap().len(), 3);
    input["use_llm"] = json!(true);
    let no_local = call(&router, "/page_romaji", input.clone()).await;
    assert_eq!(no_local["status"], "partial");
    assert_eq!(no_local["local_calls"], 0);
    assert!(calls.lock().unwrap().is_empty());
    input["ollama_model"] = json!("ollama::reader");
    let read = call(&router, "/page_romaji", input).await;
    assert_eq!(read["status"], "partial");
    assert_eq!(read["blocks"][0]["translated_text"], "Hello!");
    assert_eq!(read["blocks"][1]["romaji_text"], "toukyouhe");
    assert_eq!(read["blocks"][1]["romaji_source"], "local");
    assert_eq!(read["unread"].as_array().unwrap().len(), 2);
    assert_eq!(read["unread"][0]["characters"], "大阪");
    assert_eq!(read["unread"][1]["characters"], "横浜");
    assert!(sent.lock().unwrap().is_empty());
    let requests = calls.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let body = String::from_utf8_lossy(&requests[0].2);
    assert!(body.contains("こんにちは") && body.contains("東京へ") && !body.contains("秘密"));
    drop(router);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn manual_translation_uses_saved_names_and_reports_actual_settings() {
    let (url, calls) = provider(None).await;
    let root = temp_root();
    let src = root.join("source");
    let out = root.join("source_EN");
    fs::create_dir_all(&src).unwrap();
    fs::create_dir(&out).unwrap();
    let mut state = AppState::init_in_memory(root.clone()).unwrap();
    state.allowed_roots.register_root(&root).unwrap();
    Arc::get_mut(&mut state).unwrap().translator =
        Arc::new(RustTranslator::with_base_dir(Some(url), Some(root.clone())));
    state.config.write().unwrap().name_lock = true;
    let analysis = miko_translator::ChapterAnalysis {
        series_hint: Some("Example series".into()),
        ..Default::default()
    };
    let manifest =
        json!({"pages":{},"name_lock":[{"src":"レナ","dst":"Rena"}],"chapter_analysis":analysis});
    fs::write(
        miko_server::folder_job::manifest_path(&out),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let router = build_router(state);
    let response = call(
        &router,
        "/retranslate_single_block",
        json!({"folder_path":src,"target_lang":"en","text":"STOP",
        "ollama_model":"ollama::local-test","pipeline_mode":"ultra","use_image_context":true}),
    )
    .await;
    assert_eq!(response["translated_text"], "Local sentence.");
    let applied = &response["applied"];
    assert_eq!(applied["active_model"], "local-test");
    assert_eq!(applied["pipeline_mode"], "ultra");
    assert_eq!(applied["glossary_count"], 1);
    assert_eq!(applied["chapter_brief_available"], true);
    assert_eq!(applied["image_requested"], true);
    assert_eq!(applied["image_used"], false);
    let requests = calls.lock().unwrap();
    assert_eq!(requests.len(), 1);
    let body = String::from_utf8_lossy(&requests[0].2);
    assert!(body.contains("STOP") && body.contains("Example series"));
    drop(router);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn resume_then_prefetch_keeps_both_sides_of_local_dialogue_private() {
    use miko_core::TextBlock;
    use miko_server::folder_job::*;
    let (cloud, seen_cloud) = provider(None).await;
    let (local, seen_local) = provider(None).await;
    let root = temp_root();
    let src = root.join("source");
    let out = root.join("source_EN");
    fs::create_dir_all(&src).unwrap();
    fs::create_dir(&out).unwrap();
    let mut state = AppState::init_in_memory(root.clone()).unwrap();
    Arc::get_mut(&mut state).unwrap().translator = Arc::new(RustTranslator::with_base_dir(
        Some(local),
        Some(root.clone()),
    ));
    {
        let mut cfg = state.config.write().unwrap();
        cfg.unsloth_url = cloud;
        cfg.local_fallback_model_multilang = "ollama::local-test".into();
        cfg.batch_pages = 1;
        cfg.chapter_prepass = true;
        cfg.preflight_nsfw_split = true;
        cfg.lookahead_lines = 8;
    }
    let block = |id, src: &str, dst: &str| TextBlock {
        id,
        original_text: src.into(),
        translated_text: dst.into(),
        bbox: [8, 8, 142, 142],
        ..Default::default()
    };
    let pages = [
        vec![
            block(1, "ちんちん PRIVATE_PREVIOUS", "PRIVATE_DRAFT"),
            block(2, "昨日", "PUBLIC_PAST"),
            TextBlock {
                translation_local: true,
                ..block(3, "去年", "PRIVATE_NEUTRAL")
            },
        ],
        vec![
            block(1, "今日 PUBLIC_NOW", ""),
            block(2, "ちんちん PRIVATE_NOW", ""),
        ],
        vec![block(1, "明日 PUBLIC_PREFETCH", "")],
        vec![block(1, "ちんちん PRIVATE_NEXT", "")],
        vec![block(1, "来週 PUBLIC_NEXT", "")],
    ];
    let mut manifest = json!({"pages":{}});
    for (i, blocks) in pages.iter().enumerate() {
        let name = format!("{i}.png");
        image::RgbImage::from_pixel(160, 160, image::Rgb([255, 255, 255]))
            .save(src.join(&name))
            .unwrap();
        manifest["pages"][&name] = json!({"blocks":blocks});
    }
    fs::copy(src.join("0.png"), out.join("0.png")).unwrap();
    fs::write(manifest_path(&out), serde_json::to_vec(&manifest).unwrap()).unwrap();
    let opts = BatchFolderOptions {
        ocr: Default::default(),
        images: collect_folder_images(&src),
        source_dir: src,
        output_dir: out.clone(),
        target_lang: "en".into(),
        model_override: None,
        detect_free_text: false,
        text_filter_mode: "dialogue_only".into(),
        skip_existing: true,
        force_retranslate: false,
        uppercase: false,
        min_font_size: 12,
        max_font_size: 28,
        mock_text: None,
    };
    let result = process_chapter_folder_sync(state.clone(), opts)
        .await
        .unwrap();
    assert_eq!(result.status, "completed");
    assert_eq!(result.skipped, 1);
    let captured = |log: &Calls| {
        log.lock()
            .unwrap()
            .iter()
            .map(|(_, _, b)| String::from_utf8(b.to_vec()).unwrap())
            .collect::<Vec<_>>()
    };
    let sent = captured(&seen_cloud);
    assert!(sent
        .iter()
        .all(|s| !s.contains("PRIVATE_") && !s.contains("ちんちん")));
    assert!(sent[0].contains("PUBLIC_PAST") && sent[0].contains("PUBLIC_NOW"));
    assert!(sent.iter().any(|s| s.contains("PUBLIC_PREFETCH")
        && s.contains("PUBLIC_NEXT")
        && s.contains("PUBLIC_PAST")
        && !s.contains("PUBLIC_NOW")));
    let received = captured(&seen_local);
    assert!(received
        .iter()
        .any(|s| s.contains("PRIVATE_NOW") && s.contains("PRIVATE_DRAFT")));
    assert!(received.iter().any(|s| s.contains("PRIVATE_NEXT")));
    assert!(received.iter().any(|s| s.contains("PRIVATE_NEUTRAL")));
    assert_eq!(
        load_manifest(&out)["pages"]["1.png"]["blocks"][1]["translation_local"],
        true
    );
    assert_eq!(
        load_manifest(&out)["pages"]["2.png"]["blocks"][0]["translated_text"],
        "See you later."
    );
    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn chapter_passport_school_ciphers_and_qa_hints_work_end_to_end_without_cloud_leak() {
    use miko_core::TextBlock;
    use miko_server::folder_job::*;
    let seen_cloud = Calls::default();
    let seen_local = Calls::default();
    let cloud_log = seen_cloud.clone();
    let cloud_router = Router::new().fallback(move |uri: Uri, _h: HeaderMap, body: Bytes| {
        let log = cloud_log.clone();
        async move {
            log.lock().unwrap().push((uri.path().into(), String::new(), body.clone()));
            let payload = json!({
                "0": "So you're Yukie-chan's nephew, huh?",
                "1": "Yes, she's my maternal aunt who'll be looking after me.",
                "2": "I'm Kyuji Hotta, a 2nd-year high schooler.",
                "3": "Hana Komura (14), a cousin the same age.",
                "4": "Thank you, Sansuke-san.",
                "5": "Sansuke-san is so kind."
            })
            .to_string();
            Json(json!({"choices":[{"message":{"content":payload}}]})).into_response()
        }
    });
    let cloud_sock = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cloud = format!("http://{}", cloud_sock.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(cloud_sock, cloud_router).await.unwrap() });

    let local_log = seen_local.clone();
    let local_router = Router::new().fallback(move |uri: Uri, _h: HeaderMap, body: Bytes| {
        let log = local_log.clone();
        async move {
            if uri.path().ends_with("/api/tags") {
                return Json(json!({"models":[{"name":"local-test"}]})).into_response();
            }
            log.lock().unwrap().push((uri.path().into(), String::new(), body.clone()));
            Json(json!({"message":{"content":"{\"0\":\"Local explicit line.\"}"}})).into_response()
        }
    });
    let local_sock = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let local = format!("http://{}", local_sock.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(local_sock, local_router).await.unwrap() });

    let root = temp_root();
    let src = root.join("source");
    let out = root.join("source_EN");
    fs::create_dir_all(&src).unwrap();
    fs::create_dir(&out).unwrap();
    let mut state = AppState::init_in_memory(root.clone()).unwrap();
    Arc::get_mut(&mut state).unwrap().translator = Arc::new(RustTranslator::with_base_dir(
        Some(local),
        Some(root.clone()),
    ));
    {
        let mut cfg = state.config.write().unwrap();
        cfg.unsloth_url = cloud;
        cfg.local_fallback_model_multilang = "ollama::local-test".into();
        cfg.batch_pages = 4;
        cfg.chapter_prepass = true;
        cfg.name_lock = true;
        cfg.preflight_nsfw_split = true;
        cfg.adult_canon_en = true;
    }
    let block = |id, text: &str| TextBlock {
        id,
        original_text: text.into(),
        bbox: [8, 8, 142, 142],
        ..Default::default()
    };
    let pages = [
        vec![
            block(1, "あんちゃんはユキエちゃんの甥っ子なんだってな"),
            block(2, "はい、これからお世話になる母方の叔母なんです"),
            block(3, "ボクは堀田キュウジ C学Ⅱ年"),
            block(4, "小村ハナ(14) 同い年のいとこ"),
        ],
        vec![
            block(1, "サンスケさんありがとう"),
            block(2, "サンスケさんは優しいな"),
            block(3, "ちんちん PRIVATE_NSFW_PASSPORT"),
        ],
    ];
    let mut manifest = json!({"pages":{}});
    for (i, blocks) in pages.iter().enumerate() {
        let name = format!("{i}.png");
        image::RgbImage::from_pixel(160, 160, image::Rgb([255, 255, 255]))
            .save(src.join(&name))
            .unwrap();
        manifest["pages"][&name] = json!({"blocks":blocks});
    }
    fs::write(manifest_path(&out), serde_json::to_vec(&manifest).unwrap()).unwrap();
    let opts = BatchFolderOptions {
        ocr: Default::default(),
        images: collect_folder_images(&src),
        source_dir: src,
        output_dir: out.clone(),
        target_lang: "en".into(),
        model_override: None,
        detect_free_text: false,
        text_filter_mode: "dialogue_only".into(),
        skip_existing: true,
        force_retranslate: false,
        uppercase: false,
        min_font_size: 12,
        max_font_size: 28,
        mock_text: None,
    };
    let result = process_chapter_folder_sync(state.clone(), opts)
        .await
        .unwrap();
    assert_eq!(result.status, "completed");

    let captured = |log: &Calls| {
        log.lock()
            .unwrap()
            .iter()
            .map(|(_, _, b)| String::from_utf8(b.to_vec()).unwrap())
            .collect::<Vec<_>>()
    };
    let cloud_bodies = captured(&seen_cloud);
    let local_bodies = captured(&seen_local);
    assert!(!cloud_bodies.is_empty(), "neutral lines should reach cloud");
    assert!(!local_bodies.is_empty(), "nsfw line should reach local");

    // Cloud gets Q&A continuity hint and school-cipher canon on neutral lines,
    // NEVER gets auto-lock chapter passport or private NSFW lines.
    assert!(cloud_bodies
        .iter()
        .any(|b| b.contains("DIALOGUE CONTINUITY HINTS:") && b.contains("C学 / C校 / JC (中学)")));
    assert!(cloud_bodies.iter().all(|b| !b.contains("PRIVATE_NSFW_PASSPORT")
        && !b.contains("auto-lock:chapter-intro")
        && !b.contains("Characters:")));

    // Local model receives the full chapter passport with age cards and locked names.
    assert!(local_bodies
        .iter()
        .any(|b| b.contains("PRIVATE_NSFW_PASSPORT")
            && b.contains("Characters:")
            && b.contains("ハナ=Hana (14)")));

    // QA auto-fix rewrote erroneous "high schooler" to "middle schooler" for C学Ⅱ年!
    let saved_manifest = load_manifest(&out);
    assert_eq!(
        saved_manifest["pages"]["0.png"]["blocks"][2]["translated_text"],
        "I'm Kyuji Hotta, a 2nd-year middle schooler."
    );
    // Cloud NEVER receives auto-lock:jmnedict either
    assert!(cloud_bodies.iter().all(|b| !b.contains("auto-lock:jmnedict")));
    // Chapter analysis name_lock automatically locked JMnedict surnames (堀田 => Hotta, 小村 => Komura)
    let nl = saved_manifest["name_lock"].as_array().unwrap();
    assert!(nl
        .iter()
        .any(|e| e["src"] == "堀田" && e["dst"] == "Hotta"));
    assert!(nl
        .iter()
        .any(|e| e["src"] == "小村" && e["dst"] == "Komura"));

    drop(state);
    fs::remove_dir_all(root).unwrap();
}

#[tokio::test]
async fn folder_glossary_autoload_community_import_and_dict_settings() {
    let (mock_url, _) = provider(None).await;
    let root = temp_root();
    let series_dir = root.join("my_manga_series");
    let ch_dir = series_dir.join("chapter #01");
    fs::create_dir_all(&ch_dir).unwrap();

    // Parent series glossary.json (DeepManga object format)
    fs::write(
        series_dir.join("glossary.json"),
        r#"{"glossary":{"祖土村":"Sodomura","小村":"Komura-Series"}}"#,
    )
    .unwrap();
    // Chapter glossary.csv overrides 小村 and adds 堀田
    fs::write(
        ch_dir.join("glossary.csv"),
        "SourceText,TargetText,Description\n小村,Komura,chapter override\n堀田,Hotta,surname\n",
    )
    .unwrap();

    let state = AppState::init(root.clone()).unwrap();
    state.allowed_roots.register_root(&root).unwrap();
    let ui = build_router(state);

    // 1. /health reports fast_dict and jmnedict stats & defaults
    let h = call(&ui, "/health", Value::Null).await;
    assert_eq!(h["fast_dict_enabled"], true);
    assert_eq!(h["jmnedict_enabled"], true);
    assert!(h["fast_dict_stats"]["phrase_keys"].as_u64().unwrap() >= 250);
    assert!(h["jmnedict_stats"]["surnames"].as_u64().unwrap() >= 70_000);

    // 2. /settings persists toggling fast_dict_enabled / jmnedict_enabled
    let s = call(
        &ui,
        "/settings",
        json!({"fast_dict_enabled": false, "jmnedict_enabled": false}),
    )
    .await;
    assert_eq!(s["fast_dict_enabled"], false);
    assert_eq!(s["jmnedict_enabled"], false);

    // 3. GET /glossary auto-loads both parent glossary.json and chapter glossary.csv
    let enc_fp = url::form_urlencoded::byte_serialize(ch_dir.to_string_lossy().as_bytes())
        .collect::<String>();
    let g = call(
        &ui,
        &format!("/glossary?folder_path={enc_fp}"),
        Value::Null,
    )
    .await;
    let sources: Vec<String> = g["file_glossary_sources"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    assert!(sources.iter().any(|s| s.contains("../glossary.json")));
    assert!(sources.iter().any(|s| s.contains("glossary.csv")));
    let file_entries = g["file_glossary"].as_array().unwrap();
    assert!(file_entries
        .iter()
        .any(|e| e["src"] == "祖土村" && e["dst"] == "Sodomura"));
    assert!(file_entries
        .iter()
        .any(|e| e["src"] == "小村" && e["dst"] == "Komura"));
    assert!(file_entries
        .iter()
        .any(|e| e["src"] == "堀田" && e["dst"] == "Hotta"));

    // 4. POST /glossary import_text actually imports community JSON and returns imported_count
    let imp = call(
        &ui,
        "/glossary",
        json!({
            "folder_path": ch_dir.to_string_lossy(),
            "import_text": r#"{"character_names":[{"ja":"七香","en":"Nanaka"}]}"#,
            "import_filename": "community.json",
            "import_scope": "global",
            "merge_import": true
        }),
    )
    .await;
    assert_eq!(imp["imported_count"], 1);
    assert!(imp["global_glossary"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["src"] == "七香" && e["dst"] == "Nanaka"));

    let _ = mock_url;
    drop(ui);
    fs::remove_dir_all(root).unwrap();
}
