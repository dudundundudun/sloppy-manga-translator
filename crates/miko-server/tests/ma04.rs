//! MA-04 contracts without invoking a local model.
#[path = "ma04/export.rs"]
mod export;
use axum::{
    body::{to_bytes, Body},
    http::Request,
};
use miko_server::{build_router, AppState};
use serde_json::{json, Value};
use std::{fs, sync::Arc, time::Duration};
use tower::ServiceExt;

const TAB: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const ORIGIN: &str = "http://127.0.0.1:8134";

struct Bench {
    state: Arc<AppState>,
    folder: String,
    tab: &'static str,
    owner: bool,
}
impl Bench {
    fn new() -> Self {
        let mut nonce = [0_u8; 8];
        getrandom::fill(&mut nonce).unwrap();
        let base = std::env::temp_dir().join(format!("miko-ma04-{}", hex::encode(nonce)));
        fs::create_dir(&base).unwrap();
        let folder = base.join("book");
        let output = base.join("book_RU");
        fs::create_dir_all(&folder).unwrap();
        fs::create_dir_all(&output).unwrap();
        for name in ["1.png", "2.png"] {
            fs::write(folder.join(name), name.as_bytes()).unwrap();
        }
        let line =
            json!({"id":7,"bbox":[0,0,10,20],"original_text":"灯台","translated_text":"Маяк"});
        fs::write(
            output.join(".translation_state.json"),
            json!({"source_dir":folder,"target_lang":"ru","pages":{
                "1.png":{"blocks":[line]},"2.png":{"blocks":[line]}
            }})
            .to_string(),
        )
        .unwrap();
        Self {
            state: AppState::init_in_memory(base).unwrap(),
            tab: TAB,
            owner: true,
            folder: folder.to_string_lossy().into(),
        }
    }
    async fn call(&self, path: &str, secret: &str, body: Value, expected: u16) -> Value {
        let mut request = Request::post(format!("/ai/{path}"))
            .header("host", "127.0.0.1:8134")
            .header("origin", ORIGIN)
            .header("referer", format!("{ORIGIN}/"))
            .header("sec-fetch-site", "same-origin")
            .header("x-miko-tab", self.tab)
            .header("content-type", "application/json");
        if !secret.is_empty() {
            request = request.header("x-miko-session", secret);
        }
        let payload = if body.is_null() {
            Body::empty()
        } else {
            Body::from(body.to_string())
        };
        let response = build_router(self.state.clone())
            .oneshot(request.body(payload).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let bytes = tokio::time::timeout(
            Duration::from_secs(2),
            to_bytes(response.into_body(), 2 * 1024 * 1024),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            status.as_u16(),
            expected,
            "{path} body={}",
            String::from_utf8_lossy(&bytes)
        );
        if bytes.is_empty() {
            return Value::Null;
        }
        serde_json::from_slice(&bytes).unwrap()
    }
    async fn session(&self) -> (String, String) {
        let token_response = build_router(self.state.clone())
            .oneshot(
                Request::post("/ai/session")
                    .header("host", "127.0.0.1:8134")
                    .header("origin", ORIGIN)
                    .header("referer", format!("{ORIGIN}/"))
                    .header("sec-fetch-site", "same-origin")
                    .header("x-miko-tab", self.tab)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(token_response.status(), 204);
        let token = token_response.headers()["x-miko-session"]
            .to_str()
            .unwrap()
            .to_owned();
        let cap = self.call("capabilities", &token, Value::Null, 200).await;
        (token, cap["conversation_id"].as_str().unwrap().to_owned())
    }
}
impl Drop for Bench {
    fn drop(&mut self) {
        if self.owner {
            let _ = fs::remove_dir_all(&self.state.base_dir);
        }
    }
}
impl Bench {
    fn second(&self) -> Self {
        Self {
            state: self.state.clone(),
            folder: self.folder.clone(),
            tab: "ddbbbbbbbbbbbbbbbbbbbbbbbbbbbbdd",
            owner: false,
        }
    }
    async fn open(&self, secret: &str, conv: &str, through: Option<&str>) -> Value {
        self.call("story/open",secret,json!({"conversation_id":conv,"folder_path":self.folder,"target_lang":"ru","through":through}),200).await
    }
    fn seed(&self, s: &Value) -> Value {
        let dir = self.state.base_dir.join("book_RU/.miko/story/synopsis");
        fs::create_dir_all(&dir).unwrap();
        let id = "abcdef0123456789abcdef0123456789";
        let edition = json!({
            "id":id,"kind":"synopsis","title":"Синопсис","generation":1,
            "expected_revision":s["snapshot_version"],"target_lang":"ru","text":"ЗАКРЫТЫЙ_ФИНАЛ",
            "links":[],"snapshot_version":s["snapshot_version"],"model":"mock",
            "prompt_version":"miko-story-v1","creative":false,"manual":false,"parent_id":null,
            "scope_id":s["scope_id"],"folder_path":self.folder,"chapter":s["chapter"],"warning":null,
            "created_at":1,"updated_at":1,"coverage":["1.png","2.png"]
        });
        fs::write(dir.join(format!("{id}.json")), edition.to_string()).unwrap();
        json!({"conversation_id":s["conversation_id"],"kind":"synopsis","id":id})
    }
}

#[tokio::test]
async fn authorization_precedes_io_and_reopening_revokes_old_scope() {
    let b = Bench::new();
    let (secret, conv) = b.session().await;
    let invalid = json!({"conversation_id":conv,"folder_path":"not-a-chapter","target_lang":"bad"});
    b.call("story/open", "wrong", invalid.clone(), 401).await;
    let foreign = b.second();
    let (other, _) = foreign.session().await;
    foreign.call("story/open", &other, invalid, 409).await;
    b.call(
        "story/open",
        &secret,
        json!({"conversation_id":conv,"folder_path":r"\\server\share","target_lang":"ru"}),
        403,
    )
    .await;
    let s = b.open(&secret, &conv, None).await;
    let item = b.seed(&s);
    let mut prepare = item.clone();
    prepare["expected_revision"] = s["snapshot_version"].clone();
    prepare["format"] = json!("txt");
    prepare["destination"] = json!("story");
    let token = b
        .call("story/export/prepare", &secret, prepare.clone(), 200)
        .await;
    b.call("story/open",&secret,json!({"conversation_id":conv,"folder_path":b.folder,"target_lang":"ru","through":"1.png","boundary_page":"2.png"}),400).await;
    b.call("story/get", &secret, item.clone(), 412).await;
    let narrow = b.open(&secret, &conv, Some("1.png")).await;
    assert_eq!(s["snapshot_version"], narrow["snapshot_version"]);
    let list = b
        .call("story/list", &secret, json!({"conversation_id":conv}), 200)
        .await;
    assert_eq!(list["items"], json!([]));
    for path in ["story/get", "story/copy"] {
        b.call(path, &secret, item.clone(), 403).await;
    }
    b.call("story/export/prepare", &secret, prepare, 403).await;
    b.call(
        "story/export",
        &secret,
        json!({"conversation_id":conv,"token":token["token"]}),
        404,
    )
    .await;
    b.call(
        "story/close",
        &secret,
        json!({"conversation_id":conv,"scope_id":s["scope_id"]}),
        409,
    )
    .await;
    b.call(
        "story/close",
        &secret,
        json!({"conversation_id":conv,"scope_id":narrow["scope_id"]}),
        200,
    )
    .await;
    b.call("story/list", &secret, json!({"conversation_id":conv}), 412)
        .await;
    b.open(&secret, &conv, None).await;
    b.call("story/get", &secret, item, 200).await;
    let new = b
        .call("chat/reset", &secret, json!({"conversation_id":conv}), 200)
        .await;
    b.call(
        "story/list",
        &secret,
        json!({"conversation_id":new["conversation_id"]}),
        412,
    )
    .await;
    b.state.disable_reading();
    b.call(
        "story/open",
        &secret,
        json!({"conversation_id":new["conversation_id"],"folder_path":b.folder,"target_lang":"ru"}),
        503,
    )
    .await;
}

#[tokio::test]
async fn named_boundary_must_keep_its_displayed_position_before_exclusions() {
    let b = Bench::new();
    let (secret, conv) = b.session().await;
    let mut request = json!({
        "conversation_id":conv, "folder_path":b.folder, "target_lang":"ru",
        "through":"2.png", "boundary_page":"2.png", "expected_end":2, "exclude":["1.png"]
    });
    let first = b.call("story/open", &secret, request.clone(), 200).await;
    assert_eq!(first["pages"], 1);
    fs::write(b.state.base_dir.join("book/0.png"), b"inserted").unwrap();
    b.call("story/open", &secret, request.clone(), 409).await;
    b.call("story/list", &secret, json!({"conversation_id":conv}), 412)
        .await;
    request["expected_end"] = json!(3);
    let opened = b.call("story/open", &secret, request, 200).await;
    assert_ne!(opened["scope_id"], first["scope_id"]);
    assert_eq!(opened["pages"], 2);
    assert_eq!(opened["partial"], true);
}

#[tokio::test]
async fn unfinished_translation_needs_consent_even_with_an_older_complete_manifest() {
    let b = Bench::new();
    let (secret, conv) = b.session().await;
    let generate = |s: &Value| {
        json!({
            "conversation_id":conv, "scope_id":s["scope_id"], "kind":"retelling",
            "request_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
        })
    };
    let initial = b.open(&secret, &conv, None).await;
    assert_eq!(initial["partial"], false);
    for status in ["partial", "error", "stopped"] {
        {
            let mut job = b.state.folder_job.write().unwrap();
            job.source_dir.clone_from(&b.folder);
            job.target_lang = "ru".into();
            job.status = status.into();
        }
        if status == "partial" {
            b.call("story/generate", &secret, generate(&initial), 409)
                .await;
        }
        let scope = b.open(&secret, &conv, None).await;
        assert_eq!(scope["partial"], true);
        assert_eq!(scope["snapshot_version"], initial["snapshot_version"]);
        b.call("story/generate", &secret, generate(&scope), 422)
            .await;
    }
    // Opening via the output `*_RU` alias with alternate slashes/case still detects
    // the unfinished folder_job for the underlying source chapter.
    let alias = b
        .state
        .base_dir
        .join("book_RU")
        .to_string_lossy()
        .replace('\\', "/");
    let alias_scope = b
        .call(
            "story/open",
            &secret,
            json!({"conversation_id":conv,"folder_path":alias,"target_lang":"ru"}),
            200,
        )
        .await;
    assert_eq!(alias_scope["partial"], true);
    b.state.folder_job.write().unwrap().target_lang = "en".into();
    assert_eq!(b.open(&secret, &conv, None).await["partial"], false);
    let path = b.state.base_dir.join("book_RU/.translation_state.json");
    let mut manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    manifest["pages"]["2.png"]["blocks"] = json!([]);
    fs::write(&path, manifest.to_string()).unwrap();
    let scope = b.open(&secret, &conv, None).await;
    assert_eq!(scope["empty_pages"], 1);
    assert_eq!(scope["partial"], true);
    b.call("story/repeat", &secret, generate(&scope), 422).await;
}

#[tokio::test]
async fn two_tabs_conflict_draft_reopens_and_preserves_manual_branch() {
    let b = Bench::new();
    let second = b.second();
    let (secret, conv) = b.session().await;
    let (secret2, conv2) = second.session().await;
    let scope = b.open(&secret, &conv, None).await;
    second.open(&secret2, &conv2, None).await;
    let item = b.seed(&scope);
    let mut edit = item.clone();
    edit["expected_revision"] = scope["snapshot_version"].clone();
    edit["expected_generation"] = json!(1);
    edit["text"] = json!("Первый вариант");
    let first = b.call("story/edit", &secret, edit.clone(), 200).await;
    let saved = first["edition"]["id"].clone();
    edit["conversation_id"] = json!(conv2);
    edit["text"] = json!("Рин\n★ Несохранённый вариант");
    let conflict = second.call("story/edit", &secret2, edit.clone(), 409).await;
    let draft = conflict["data"]["draft_id"].clone();
    assert!(draft.is_string());
    let reopened = Bench {
        state: AppState::init_in_memory(b.state.base_dir.clone()).unwrap(),
        tab: TAB,
        folder: b.folder.clone(),
        owner: false,
    };
    let (token, c) = reopened.session().await;
    reopened.open(&token, &c, None).await;
    let list = reopened
        .call("story/list", &token, json!({"conversation_id":c}), 200)
        .await;
    assert_eq!(list["items"].as_array().unwrap().len(), 3);
    assert!(list["items"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["draft"] == true && i["id"] == draft));
    let read = reopened
        .call(
            "story/get",
            &token,
            json!({"conversation_id":c,"kind":"synopsis","id":draft}),
            200,
        )
        .await;
    assert_eq!(read["text"], edit["text"]);
    assert_eq!(read["parent_id"], item["id"]);
    edit["id"] = draft;
    edit["conversation_id"] = json!(c);
    let recovered = reopened.call("story/edit", &token, edit.clone(), 200).await;
    assert_eq!(recovered["edition"]["draft"], false);
    assert_eq!(recovered["edition"]["text"], edit["text"]);
    let prev = reopened
        .call(
            "story/get",
            &token,
            json!({"conversation_id":c,"kind":"synopsis","id":saved}),
            200,
        )
        .await;
    assert_eq!(prev["text"], "Первый вариант");
    assert_eq!(
        b.call("story/get", &secret, item, 200).await["text"],
        "ЗАКРЫТЫЙ_ФИНАЛ"
    );
}

#[tokio::test]
async fn source_change_invalidates_confirmation_and_preserves_input() {
    let b = Bench::new();
    let (secret, conv) = b.session().await;
    let scope = b.open(&secret, &conv, None).await;
    let mut item = b.seed(&scope);
    item["expected_revision"] = scope["snapshot_version"].clone();
    let mut prep = item.clone();
    prep["format"] = json!("txt");
    prep["destination"] = json!("story");
    let p = b.call("story/export/prepare", &secret, prep, 200).await;
    fs::write(b.state.base_dir.join("book/2.png"), "X.png").unwrap();
    b.call(
        "story/export",
        &secret,
        json!({"conversation_id":conv,"token":p["token"]}),
        409,
    )
    .await;
    item["expected_generation"] = json!(1);
    item["text"] = json!("Сохранить при смене источника");
    let conflict = b.call("story/edit", &secret, item.clone(), 409).await;
    let new = b.open(&secret, &conv, None).await;
    assert_ne!(new["snapshot_version"], scope["snapshot_version"]);
    item["id"] = conflict["data"]["draft_id"].clone();
    item["expected_revision"] = new["snapshot_version"].clone();
    let saved = b.call("story/edit", &secret, item, 200).await;
    assert_eq!(saved["edition"]["partial"], true);
    assert_eq!(saved["edition"]["links"], json!([]));
}

#[tokio::test]
async fn story_annotation_requires_a_safe_boundary_and_keeps_scope_isolated() {
    let b = Bench::new();
    let (secret, conversation) = b.session().await;
    let scope = b.call("story/open", &secret, json!({"conversation_id":conversation,"folder_path":b.folder,"target_lang":"ru","exclude":[]}), 200).await;
    assert_eq!(scope["boundary_known"], false);
    assert_eq!(scope["pages"], 2);
    b.call("story/generate", &secret, json!({"conversation_id":conversation,"request_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","scope_id":scope["scope_id"],"kind":"annotation"}), 422).await;
    let bounded = b.call("story/open", &secret, json!({"conversation_id":conversation,"folder_path":b.folder,"target_lang":"ru","through":"1.png","boundary_page":"1.png","exclude":[]}), 200).await;
    assert_eq!(bounded["boundary_known"], true);
    assert_eq!(bounded["pages"], 1);
    let list = b
        .call(
            "story/list",
            &secret,
            json!({"conversation_id":conversation}),
            200,
        )
        .await;
    assert!(list["items"].as_array().unwrap().is_empty());
}

#[tokio::test]
async fn story_manual_revision_and_one_time_export_preserve_previous_version() {
    let b = Bench::new();
    let (secret, conversation) = b.session().await;
    let scope = b.call("story/open", &secret, json!({"conversation_id":conversation,"folder_path":b.folder,"target_lang":"ru","through":"1.png","boundary_page":"1.png","exclude":[]}), 200).await;
    let output = std::path::Path::new(&b.folder).with_file_name("book_RU");
    let dir = output.join(".miko/story/synopsis");
    fs::create_dir_all(&dir).unwrap();
    let id = "0123456789abcdef0123456789abcdef";
    fs::write(dir.join(format!("{id}.json")), json!({
        "id":id,"kind":"synopsis","title":"Синопсис","generation":1,
        "expected_revision":scope["snapshot_version"],"target_lang":"ru","text":"Старая версия",
        "links":[],"snapshot_version":scope["snapshot_version"],"model":"test.gguf",
        "prompt_version":"miko-story-v1","creative":false,"manual":false,"parent_id":null,
        "scope_id":scope["scope_id"],"folder_path":b.folder,"chapter":scope["chapter"],"warning":null,
        "created_at":1,"updated_at":1
    }).to_string()).unwrap();
    let loaded = b
        .call(
            "story/get",
            &secret,
            json!({"conversation_id":conversation,"kind":"synopsis","id":id}),
            200,
        )
        .await;
    assert_eq!(loaded["text"], "Старая версия");
    let edited = b.call("story/edit", &secret, json!({"conversation_id":conversation,"kind":"synopsis","id":id,"expected_revision":scope["snapshot_version"],"expected_generation":1,"text":"Ручная версия"}), 200).await;
    assert_eq!(edited["edition"]["manual"], true);
    assert_ne!(edited["edition"]["id"], id);
    let prepare = b.call("story/export/prepare", &secret, json!({"conversation_id":conversation,"kind":"synopsis","id":edited["edition"]["id"],"expected_revision":scope["snapshot_version"],"format":"txt","destination":"story"}), 200).await;
    b.call(
        "story/export",
        &secret,
        json!({"conversation_id":conversation,"token":prepare["token"]}),
        200,
    )
    .await;
    b.call(
        "story/export",
        &secret,
        json!({"conversation_id":conversation,"token":prepare["token"]}),
        404,
    )
    .await;
    assert!(output
        .join(".miko/story/synopsis/exports")
        .read_dir()
        .unwrap()
        .next()
        .is_some());
}
