//! MA-06 editorial proposals, Name Lock agreement, per-page revision conflict,
//! glossary digest invalidation & rollback, and `--no-ai-editorial` kill switch tests.
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use miko_core::{GlossaryEntry, TextBlock};
use miko_server::{build_router, AppState};
use miko_translator::{
    builtin_canon_en, builtin_fandom_db, detect_ambiguous_names, ChapterAnalysis,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::UNIX_EPOCH,
};
use tower::ServiceExt;

const ORIGIN: &str = "http://127.0.0.1:8136";
static NEXT_ID: AtomicUsize = AtomicUsize::new(1);

struct Bench {
    root: PathBuf,
    folder: String,
    out_dir: PathBuf,
    state: Arc<AppState>,
    tab: &'static str,
}

impl Drop for Bench {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn sha256_file(path: &Path) -> String {
    let bytes = fs::read(path).expect("read file for sha256");
    hex::encode(Sha256::digest(&bytes))
}

fn file_stamp_json(path: &Path) -> Value {
    let meta = fs::metadata(path).expect("metadata");
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    json!(format!("{}-{mtime}", meta.len()))
}

fn read_manifest(out_dir: &Path) -> Value {
    let bytes = fs::read(out_dir.join(".translation_state.json")).expect("read manifest");
    serde_json::from_slice(&bytes).expect("parse manifest")
}

fn make_png(w: u32, h: u32, fill: u8) -> Vec<u8> {
    let img = image::RgbImage::from_pixel(w, h, image::Rgb([fill, fill, fill]));
    let mut out = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
        .expect("encode png");
    out
}

impl Bench {
    fn new(tab: &'static str) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("miko-ma06-test-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("models/gguf")).unwrap();
        fs::create_dir_all(root.join("tools/llama_cpp")).unwrap();
        fs::create_dir_all(root.join("fonts")).unwrap();
        fs::write(root.join("models/gguf/local26b.gguf"), b"GGUF-stub").unwrap();
        fs::write(root.join("tools/llama_cpp/llama-server.exe"), b"stub").unwrap();
        let repo_font =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fonts/BalsamiqSans-Bold.ttf");
        if repo_font.is_file() {
            fs::copy(&repo_font, root.join("fonts/BalsamiqSans-Bold.ttf")).unwrap();
        }

        let book = root.join("book");
        let out_dir = root.join("book_RU");
        fs::create_dir_all(&book).unwrap();
        fs::create_dir_all(&out_dir).unwrap();
        let p1 = book.join("1.png");
        let p2 = book.join("2.png");
        let png_bytes = make_png(160, 220, 250);
        fs::write(&p1, &png_bytes).unwrap();
        fs::write(&p2, &png_bytes).unwrap();
        fs::write(out_dir.join("1.png"), &png_bytes).unwrap();
        fs::write(out_dir.join("2.png"), &png_bytes).unwrap();

        let state = AppState::init_in_memory(root.clone()).unwrap();
        {
            let mut cfg = state.config.write().unwrap();
            cfg.selected_model = "llamacpp::local26b.gguf".into();
            cfg.local_num_ctx = 4096;
            cfg.name_lock = true;
            cfg.default_font = "BalsamiqSans-Bold.ttf".into();
        }
        state.allowed_roots.register_root(&book).unwrap();
        state.allowed_roots.register_root(&out_dir).unwrap();

        let b1_1 = TextBlock {
            id: 1,
            bbox: [10, 10, 140, 80],
            original_text: "凛さん、待って！".into(),
            translated_text: "Рин, подожди меня!".into(),
            ..Default::default()
        };
        let b1_2 = TextBlock {
            id: 2,
            bbox: [10, 100, 140, 180],
            original_text: "鈴も一緒だよ".into(),
            translated_text: "Рин тоже с нами".into(),
            ..Default::default()
        };
        let b2_1 = TextBlock {
            id: 1,
            bbox: [10, 10, 140, 90],
            original_text: "凛は灯台へ向かった".into(),
            translated_text: "Рин пошла к маяку".into(),
            ..Default::default()
        };

        let manifest = json!({
            "source_dir": book,
            "target_lang": "ru",
            "pages": {
                "1.png": {
                    "revision": 1,
                    "source_stamp": file_stamp_json(&p1),
                    "target_lang": "ru",
                    "blocks": [b1_1, b1_2],
                    "history": []
                },
                "2.png": {
                    "revision": 1,
                    "source_stamp": file_stamp_json(&p2),
                    "target_lang": "ru",
                    "blocks": [b2_1],
                    "history": []
                }
            }
        });
        fs::write(
            out_dir.join(".translation_state.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        Self {
            root,
            folder: book.to_string_lossy().to_string(),
            out_dir,
            state,
            tab,
        }
    }

    async fn call(&self, path: &str, secret: &str, body: Value, expected: u16) -> Value {
        let mut req = Request::post(format!("/ai/{path}"))
            .header("host", "127.0.0.1:8136")
            .header("origin", ORIGIN)
            .header("referer", format!("{ORIGIN}/"))
            .header("sec-fetch-site", "same-origin")
            .header("x-miko-tab", self.tab);
        if !secret.is_empty() {
            req = req.header("x-miko-session", secret);
        }
        let body_bytes = if body.is_null() {
            Body::empty()
        } else {
            req = req.header("content-type", "application/json");
            Body::from(body.to_string())
        };
        let response = build_router(self.state.clone())
            .oneshot(req.body(body_bytes).unwrap())
            .await
            .unwrap();
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(
            status,
            expected,
            "/ai/{path} expected {expected} got {status}: {}",
            String::from_utf8_lossy(&bytes)
        );
        if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        }
    }

    async fn post_studio(&self, path: &str, body: Value, expected: u16) -> Value {
        let req = Request::post(path)
            .header("host", "127.0.0.1:8136")
            .header("origin", ORIGIN)
            .header("referer", format!("{ORIGIN}/"))
            .header("sec-fetch-site", "same-origin")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = build_router(self.state.clone()).oneshot(req).await.unwrap();
        let status = response.status().as_u16();
        let bytes = to_bytes(response.into_body(), 2 * 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(
            status,
            expected,
            "{path} expected {expected} got {status}: {}",
            String::from_utf8_lossy(&bytes)
        );
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn session(&self) -> (String, String) {
        let resp = build_router(self.state.clone())
            .oneshot(
                Request::post("/ai/session")
                    .header("host", "127.0.0.1:8136")
                    .header("origin", ORIGIN)
                    .header("referer", format!("{ORIGIN}/"))
                    .header("sec-fetch-site", "same-origin")
                    .header("x-miko-tab", self.tab)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), 204);
        let secret = resp.headers()["x-miko-session"]
            .to_str()
            .unwrap()
            .to_owned();
        let cap = self.call("capabilities", &secret, Value::Null, 200).await;
        assert_eq!(cap["features"]["editorial"], true);
        (secret, cap["conversation_id"].as_str().unwrap().to_owned())
    }

    async fn open_scope(&self, secret: &str, conv: &str) -> Value {
        self.call(
            "story/open",
            secret,
            json!({
                "conversation_id": conv,
                "folder_path": self.folder,
                "target_lang": "ru",
                "exclude": []
            }),
            200,
        )
        .await
    }
}

#[tokio::test]
async fn ma06_name_lock_both_positions_and_ambiguous_names() {
    let b = Bench::new("0102030405060708090a0b0c0d0e0f61");
    let blocks = vec![
        TextBlock {
            original_text: "サンスケさんありがとう".into(),
            ..Default::default()
        },
        TextBlock {
            original_text: "サンスケさんは優しいな".into(),
            ..Default::default()
        },
        TextBlock {
            original_text: "小村ハナ(14) 同い年のいとこ".into(),
            ..Default::default()
        },
    ];
    let analysis = ChapterAnalysis::build(&blocks, None, builtin_canon_en(), builtin_fandom_db());
    assert!(analysis.name_lock.iter().any(|g| g.src == "サンスケ"));
    assert!(analysis
        .chapter_brief_with_name_lock(600, true)
        .contains("Locked names:"));
    assert!(!analysis
        .chapter_brief_with_name_lock(600, false)
        .contains("Locked names:"));
    assert!(!analysis
        .chapter_brief_with_name_lock(600, false)
        .contains("Sansuke"));

    let homonyms = vec![
        GlossaryEntry {
            src: "凛".into(),
            dst: "Рин".into(),
            note: "сестра".into(),
        },
        GlossaryEntry {
            src: "鈴".into(),
            dst: "Рин".into(),
            note: "одноклассница".into(),
        },
    ];
    b.state.db.replace_glossary("global", &homonyms).unwrap();
    let notices = detect_ambiguous_names(&homonyms, &[]);
    assert!(notices
        .iter()
        .any(|n| n.kind == "homonym_character" && n.name == "Рин"));

    let (secret, conv) = b.session().await;
    b.open_scope(&secret, &conv).await;
    let prev = b
        .call(
            "editorial/preview_replace",
            &secret,
            json!({
                "conversation_id": conv,
                "find_text": "Рин",
                "replace_text": "Линь",
                "match_case": true,
                "search_in": "translated"
            }),
            200,
        )
        .await;
    assert_eq!(prev["total_matches"], 3);
    assert!(prev["ambiguous_names"]
        .as_array()
        .unwrap()
        .iter()
        .any(|n| n["kind"] == "homonym_character" && n["name"] == "Рин"));
}

#[tokio::test]
async fn ma06_apply_variant_cancel_preserves_hashes_idempotent_replay_and_rollback() {
    let b = Bench::new("0102030405060708090a0b0c0d0e0f62");
    let (secret, conv) = b.session().await;
    b.open_scope(&secret, &conv).await;

    let manifest_path = b.out_dir.join(".translation_state.json");
    let out1_path = b.out_dir.join("1.png");
    let h_manifest_before = sha256_file(&manifest_path);
    let h_out1_before = sha256_file(&out1_path);

    // 1. Propose apply_variant -> cancel -> exact SHA-256 preserved!
    let p_cancel = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "apply_variant",
                "args": {
                    "page": "1.png",
                    "block_id": 1,
                    "expected_revision": 1,
                    "text": "Рин-сан, постой!",
                    "mode": "keep_address"
                }
            }),
            200,
        )
        .await;
    assert_eq!(p_cancel["status"], "ready");
    assert_eq!(p_cancel["preview"]["before_text"], "Рин, подожди меня!");
    assert_eq!(p_cancel["preview"]["after_text"], "Рин-сан, постой!");
    b.call(
        "actions/cancel",
        &secret,
        json!({"conversation_id": conv, "proposal_id": p_cancel["proposal_id"]}),
        200,
    )
    .await;
    assert_eq!(sha256_file(&manifest_path), h_manifest_before);
    assert_eq!(sha256_file(&out1_path), h_out1_before);

    // 2. Propose + Confirm with operation_key -> publishes revision 2, second confirm -> 404!
    let p_apply = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "apply_variant",
                "args": {
                    "page": "1.png",
                    "block_id": 1,
                    "expected_revision": 1,
                    "text": "Рин-сан, постой!",
                    "mode": "keep_address"
                },
                "operation_key": "ma06-var-1"
            }),
            200,
        )
        .await;
    let c1 = b
        .call(
            "actions/confirm",
            &secret,
            json!({"conversation_id": conv, "proposal_id": p_apply["proposal_id"]}),
            200,
        )
        .await;
    assert_eq!(c1["replayed"], false);
    assert_eq!(c1["result"]["revision"], 2);
    assert_eq!(c1["result"]["after_text"], "Рин-сан, постой!");
    b.call(
        "actions/confirm",
        &secret,
        json!({"conversation_id": conv, "proposal_id": p_apply["proposal_id"]}),
        404,
    )
    .await;

    // 3. Rollback to revision 1 via /save_edited_page creates revision 3 restoring original text!
    let rb = b
        .post_studio(
            "/save_edited_page",
            json!({
                "source_path": PathBuf::from(&b.folder).join("1.png"),
                "dest_path": out1_path,
                "target_lang": "ru",
                "expected_revision": 2,
                "restore_revision": 1
            }),
            200,
        )
        .await;
    assert_eq!(rb["version"]["revision"], 3);
    let m_after_rb = read_manifest(&b.out_dir);
    assert_eq!(
        m_after_rb["pages"]["1.png"]["blocks"][0]["translated_text"],
        "Рин, подожди меня!"
    );
}

#[tokio::test]
async fn ma06_batch_replace_with_exclusions_stale_preview_and_tab2_partial_conflict() {
    let b = Bench::new("0102030405060708090a0b0c0d0e0f63");
    let (secret, conv) = b.session().await;
    b.open_scope(&secret, &conv).await;

    // 1. Preview replace excluding 1.png#2 (homonym exclusion)
    let prev = b
        .call(
            "editorial/preview_replace",
            &secret,
            json!({
                "conversation_id": conv,
                "find_text": "Рин",
                "replace_text": "Линь",
                "match_case": true,
                "search_in": "translated",
                "exclude_keys": ["1.png#2"]
            }),
            200,
        )
        .await;
    assert_eq!(prev["total_matches"], 3);
    assert_eq!(prev["active_matches_count"], 2);
    assert_eq!(prev["excluded_matches_count"], 1);
    let pid = prev["preview_id"].as_str().unwrap().to_owned();

    // 2. Stale preview_id rejected with 409
    b.call(
        "actions/propose",
        &secret,
        json!({
            "conversation_id": conv,
            "intent_source": "user_ui",
            "action": "batch_replace",
            "args": {
                "find_text": "Рин",
                "replace_text": "Линь",
                "match_case": true,
                "search_in": "translated",
                "exclude_keys": ["1.png#2"],
                "expected_preview_id": "deadbeef"
            }
        }),
        409,
    )
    .await;

    // 3. Propose valid batch_replace (affects 1.png#1 and 2.png#1, excludes 1.png#2)
    let prop = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "batch_replace",
                "args": {
                    "find_text": "Рин",
                    "replace_text": "Линь",
                    "match_case": true,
                    "search_in": "translated",
                    "exclude_keys": ["1.png#2"],
                    "expected_preview_id": pid
                },
                "operation_key": "ma06-rep-1"
            }),
            200,
        )
        .await;
    assert_eq!(prop["preview"]["active_matches_count"], 2);

    // 4. X01 + X11: Simulate Tab 2 editing 1.png (rev 1 -> 2) via /save_edited_page before Tab 1 clicks Confirm!
    let p1 = PathBuf::from(&b.folder).join("1.png");
    let tab2_blocks = vec![
        TextBlock {
            id: 1,
            bbox: [10, 10, 140, 80],
            original_text: "凛さん、待って！".into(),
            translated_text: "Правка второй вкладки!".into(),
            ..Default::default()
        },
        TextBlock {
            id: 2,
            bbox: [10, 100, 140, 180],
            original_text: "鈴も一緒だよ".into(),
            translated_text: "Рин тоже с нами".into(),
            ..Default::default()
        },
    ];
    b.post_studio(
        "/save_edited_page",
        json!({
            "source_path": p1,
            "dest_path": b.out_dir.join("1.png"),
            "target_lang": "ru",
            "expected_revision": 1,
            "blocks": tab2_blocks
        }),
        200,
    )
    .await;

    // 5. Confirm in Tab 1 -> partial success: 2.png updated (rev 2), 1.png skipped with conflict=true!
    let conf = b
        .call(
            "actions/confirm",
            &secret,
            json!({"conversation_id": conv, "proposal_id": prop["proposal_id"]}),
            200,
        )
        .await;
    assert_eq!(conf["result"]["status"], "partial");
    assert_eq!(conf["result"]["rerendered_pages_count"], 1);
    assert_eq!(conf["result"]["succeeded_pages"][0]["page"], "2.png");
    assert_eq!(conf["result"]["succeeded_pages"][0]["revision"], 2);
    assert_eq!(conf["result"]["failed_pages"][0]["page"], "1.png");
    assert_eq!(conf["result"]["failed_pages"][0]["conflict"], true);

    // Verify 1.png kept Tab 2's edit & excluded 1.png#2, while 2.png got "Линь пошла к маяку"!
    let m = read_manifest(&b.out_dir);
    assert_eq!(
        m["pages"]["1.png"]["blocks"][0]["translated_text"],
        "Правка второй вкладки!"
    );
    assert_eq!(
        m["pages"]["1.png"]["blocks"][1]["translated_text"],
        "Рин тоже с нами"
    );
    assert_eq!(
        m["pages"]["2.png"]["blocks"][0]["translated_text"],
        "Линь пошла к маяку"
    );

    // 6. X03: Replacing source bytes of 2.png (different size/mtime) blocks further apply_variant with 409!
    fs::write(
        PathBuf::from(&b.folder).join("2.png"),
        make_png(180, 240, 180),
    )
    .unwrap();
    b.call(
        "actions/propose",
        &secret,
        json!({
            "conversation_id": conv,
            "intent_source": "user_ui",
            "action": "apply_variant",
            "args": {
                "page": "2.png",
                "block_id": 1,
                "expected_revision": 2,
                "text": "Новый текст"
            }
        }),
        409,
    )
    .await;
}

#[tokio::test]
async fn ma06_apply_proofread_glossary_digest_invalidation_and_rollback() {
    let b = Bench::new("0102030405060708090a0b0c0d0e0f64");
    let (secret, conv) = b.session().await;
    b.open_scope(&secret, &conv).await;

    // 1. Propose + confirm apply_proofread with exclusion (2 edits supplied, 1 excluded)
    let p_pr = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "apply_proofread",
                "args": {
                    "edits": [
                        {
                            "page": "1.png",
                            "block_id": 1,
                            "expected_revision": 1,
                            "before_text": "Рин, подожди меня!",
                            "after_text": "Рин-сан, подожди меня!"
                        },
                        {
                            "page": "1.png",
                            "block_id": 2,
                            "expected_revision": 1,
                            "before_text": "Рин тоже с нами",
                            "after_text": "Судзу тоже с нами"
                        }
                    ],
                    "exclude_keys": ["1.png#2"]
                }
            }),
            200,
        )
        .await;
    assert_eq!(p_pr["preview"]["active_edits_count"], 1);
    let c_pr = b
        .call(
            "actions/confirm",
            &secret,
            json!({"conversation_id": conv, "proposal_id": p_pr["proposal_id"]}),
            200,
        )
        .await;
    assert_eq!(c_pr["result"]["status"], "ok");
    assert_eq!(c_pr["result"]["updated_blocks_count"], 1);
    let m = read_manifest(&b.out_dir);
    assert_eq!(
        m["pages"]["1.png"]["blocks"][0]["translated_text"],
        "Рин-сан, подожди меня!"
    );
    assert_eq!(m["pages"]["1.png"]["blocks"][0]["translation_local"], true);
    assert_eq!(
        m["pages"]["1.png"]["blocks"][1]["translated_text"],
        "Рин тоже с нами"
    );

    // 2. Propose apply_variant BEFORE glossary change -> then change glossary -> stale apply_variant returns 409!
    let stale_var = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "apply_variant",
                "args": {
                    "page": "2.png",
                    "block_id": 1,
                    "expected_revision": 1,
                    "text": "Рин отправилась к маяку"
                }
            }),
            200,
        )
        .await;

    let g_prop = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "glossary_change",
                "args": {
                    "scope": "folder",
                    "changes": [{"op": "upsert", "src": "凛", "dst": "Рин-сан", "note": "главная героиня"}]
                },
                "operation_key": "ma06-gloss-1"
            }),
            200,
        )
        .await;
    let g_conf = b
        .call(
            "actions/confirm",
            &secret,
            json!({"conversation_id": conv, "proposal_id": g_prop["proposal_id"]}),
            200,
        )
        .await;
    assert_eq!(g_conf["result"]["applied_count"], 1);
    let new_digest = g_conf["result"]["glossary_digest"]
        .as_str()
        .unwrap()
        .to_owned();
    let rollback_changes = g_conf["result"]["rollback_changes"].clone();

    // Now the earlier apply_variant proposal MUST fail with 409 because glossary changed!
    b.call(
        "actions/confirm",
        &secret,
        json!({"conversation_id": conv, "proposal_id": stale_var["proposal_id"]}),
        409,
    )
    .await;

    // 3. Separate confirmed rollback of glossary restores empty folder glossary!
    let rb_prop = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "glossary_change",
                "args": {
                    "scope": "folder",
                    "changes": rollback_changes,
                    "expected_glossary_digest": new_digest,
                    "is_rollback": true
                }
            }),
            200,
        )
        .await;
    let rb_conf = b
        .call(
            "actions/confirm",
            &secret,
            json!({"conversation_id": conv, "proposal_id": rb_prop["proposal_id"]}),
            200,
        )
        .await;
    assert_eq!(rb_conf["result"]["total_entries"], 0);
}

#[tokio::test]
async fn ma06_x14_validation_x13_key_conflict_and_no_ai_editorial_kill_switch() {
    let b = Bench::new("0102030405060708090a0b0c0d0e0f65");
    let (secret, conv) = b.session().await;
    b.open_scope(&secret, &conv).await;

    // X14: reject path traversal, invalid glossary scope
    b.call(
        "actions/propose",
        &secret,
        json!({
            "conversation_id": conv,
            "intent_source": "user_ui",
            "action": "apply_variant",
            "args": {"page": "../1.png", "block_id": 1, "expected_revision": 1, "text": "x"}
        }),
        400,
    )
    .await;
    b.call(
        "actions/propose",
        &secret,
        json!({
            "conversation_id": conv,
            "intent_source": "user_ui",
            "action": "glossary_change",
            "args": {"scope": "system", "changes": [{"op": "upsert", "src": "a", "dst": "b"}]}
        }),
        400,
    )
    .await;

    // X13: same operation_key with different args -> 409
    let p1 = b
        .call(
            "actions/propose",
            &secret,
            json!({
                "conversation_id": conv,
                "intent_source": "user_ui",
                "action": "glossary_change",
                "args": {"scope": "global", "changes": [{"op": "upsert", "src": "灯台", "dst": "Маяк"}]},
                "operation_key": "ma06-dup-key"
            }),
            200,
        )
        .await;
    b.call(
        "actions/confirm",
        &secret,
        json!({"conversation_id": conv, "proposal_id": p1["proposal_id"]}),
        200,
    )
    .await;
    b.call(
        "actions/propose",
        &secret,
        json!({
            "conversation_id": conv,
            "intent_source": "user_ui",
            "action": "glossary_change",
            "args": {"scope": "global", "changes": [{"op": "upsert", "src": "灯台", "dst": "Башня"}]},
            "operation_key": "ma06-dup-key"
        }),
        409,
    )
    .await;

    // --no-ai-editorial kill switch: disables editorial endpoints & proposals (503) while keeping read_status & MA-05 actions!
    b.state.disable_editorial();
    let cap = b.call("capabilities", &secret, Value::Null, 200).await;
    assert_eq!(cap["features"]["editorial"], false);
    assert_eq!(cap["features"]["actions"], true);
    assert_eq!(cap["features"]["reading"], true);

    b.call(
        "editorial/preview_replace",
        &secret,
        json!({"conversation_id": conv, "find_text": "Рин", "replace_text": "Линь"}),
        503,
    )
    .await;
    b.call(
        "actions/propose",
        &secret,
        json!({
            "conversation_id": conv,
            "intent_source": "user_ui",
            "action": "apply_variant",
            "args": {"page": "1.png", "block_id": 1, "expected_revision": 1, "text": "x"}
        }),
        503,
    )
    .await;
    let ro = b
        .call(
            "actions/read",
            &secret,
            json!({"conversation_id": conv, "intent_source": "user_ui", "action": "read_status", "args": {}}),
            200,
        )
        .await;
    assert_eq!(ro["action"], "read_status");
}
