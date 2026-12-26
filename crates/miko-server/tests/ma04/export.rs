use super::*;

fn proposal(item: &Value, scope: &Value, format: &str) -> Value {
    json!({"conversation_id":item["conversation_id"], "kind":item["kind"], "id":item["id"],
        "expected_revision":scope["snapshot_version"], "format":format, "destination":"story"})
}

#[tokio::test]
async fn public_projection_and_repeated_prepare_match_published_bytes() {
    let b = Bench::new();
    let (secret, conv) = b.session().await;
    let scope = b.open(&secret, &conv, None).await;
    let item = b.seed(&scope);
    let root = b.state.base_dir.join("book_RU/.miko/story/synopsis");
    let file = root.join(format!("{}.json", item["id"].as_str().unwrap()));
    let mut edition: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    edition["links"] = json!([{"page":1,"name":"1.png","revision":5,"block":1,"quote":"PRIVATE_QUOTE",
        "translation":"PRIVATE_TRANSLATION","fingerprint":"PRIVATE_FINGERPRINT","confidence":1.0}]);
    edition["model"] = json!("PRIVATE_MODEL");
    let raw = "Версия <img> & ![рисунок](url)\n# Примечание";
    edition["text"] = json!(raw);
    fs::write(&file, edition.to_string()).unwrap();
    for (format, ext, count) in [
        ("txt", "txt", 1),
        ("markdown", "md", 2),
        ("json", "json", 8),
    ] {
        let prep = proposal(&item, &scope, format);
        let p = b
            .call("story/export/prepare", &secret, prep.clone(), 200)
            .await;
        assert_eq!(p["status"], "ready");
        assert_eq!(p["fields"].as_array().unwrap().len(), count);
        let filename = p["target"].as_str().unwrap();
        assert!(filename.ends_with(&format!(".{ext}")));
        let target = root.join("exports").join(filename);
        assert!(!target.exists());
        let request = json!({"conversation_id":conv,"token":p["token"]});
        let published = b.call("story/export", &secret, request.clone(), 200).await;
        assert_eq!(published["operation_id"], p["operation_id"]);
        assert_eq!(published["file"], p["target"]);
        b.call("story/export", &secret, request, 404).await;
        let output = fs::read_to_string(&target).unwrap();
        assert_eq!(p["bytes"], output.len());
        for hidden in [
            "PRIVATE_",
            "folder_path",
            "scope_id",
            "chapter",
            "snapshot_version",
            "links",
            "book_RU",
            &b.folder,
        ] {
            assert!(!output.contains(hidden));
        }
        match format {
            "txt" => assert_eq!(output, format!("{raw}\n")),
            "markdown" => {
                assert!(output.starts_with("# Синопсис\n"));
                assert!(output.contains("&lt;img&gt; &amp;"));
                assert!(!output.contains("!["));
                assert!(!output.contains("\n# Примечание"));
            }
            _ => {
                let doc: Value = serde_json::from_str(&output).unwrap();
                assert_eq!(doc["text"], raw);
                assert_eq!(doc.as_object().unwrap().len(), count);
            }
        }
        let stat = fs::metadata(&target).unwrap().modified().unwrap();
        let again = b
            .call("story/export/prepare", &secret, prep.clone(), 200)
            .await;
        assert_eq!(again["status"], "done");
        assert_eq!(again["operation_id"], p["operation_id"]);
        assert!(again.get("token").is_none());
        assert_eq!(stat, fs::metadata(&target).unwrap().modified().unwrap());
        fs::write(&target, "чужой результат").unwrap();
        b.call("story/export/prepare", &secret, prep, 409).await;
        assert_eq!(fs::read_to_string(&target).unwrap(), "чужой результат");
    }
    assert!(b.state.db.operations.current().unwrap().is_none());
}

#[tokio::test]
async fn occupied_targets_foreign_locks_and_changed_editions_are_not_overwritten() {
    let b = Bench::new();
    let (secret, conv) = b.session().await;
    let scope = b.open(&secret, &conv, None).await;
    let item = b.seed(&scope);
    let prep = proposal(&item, &scope, "txt");
    let mut bad = prep.clone();
    bad["destination"] = json!("elsewhere");
    b.call("story/export/prepare", &secret, bad, 400).await;
    let dir = b
        .state
        .base_dir
        .join("book_RU/.miko/story/synopsis/exports");
    fs::create_dir(&dir).unwrap();
    for lock in [true, false] {
        let p = b
            .call("story/export/prepare", &secret, prep.clone(), 200)
            .await;
        let dest = dir.join(p["target"].as_str().unwrap());
        let foreign = if lock {
            dest.with_extension("txt-lock")
        } else {
            dest.clone()
        };
        fs::write(&foreign, "принадлежит другому процессу").unwrap();
        b.call(
            "story/export",
            &secret,
            json!({"conversation_id":conv,"token":p["token"]}),
            409,
        )
        .await;
        assert_eq!(
            fs::read_to_string(&foreign).unwrap(),
            "принадлежит другому процессу"
        );
        assert_eq!(dest.exists(), !lock);
        fs::remove_file(&foreign).unwrap();
    }
    let p = b.call("story/export/prepare", &secret, prep, 200).await;
    let file = dir
        .parent()
        .unwrap()
        .join(format!("{}.json", item["id"].as_str().unwrap()));
    let mut edited: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    edited["text"] = json!("подмена после подтверждения");
    fs::write(file, edited.to_string()).unwrap();
    b.call(
        "story/export",
        &secret,
        json!({"conversation_id":conv,"token":p["token"]}),
        409,
    )
    .await;
    assert!(!dir.join(p["target"].as_str().unwrap()).exists());
}

async fn publish(b: &Bench, secret: &str, prep: &Value) -> Value {
    let p = b
        .call("story/export/prepare", secret, prep.clone(), 200)
        .await;
    assert_eq!(p["status"], "ready");
    b.call(
        "story/export",
        secret,
        json!({"conversation_id":prep["conversation_id"],"token":p["token"]}),
        200,
    )
    .await;
    p
}

#[tokio::test]
async fn child_edition_allows_checking_parent_but_never_exporting_it_again() {
    let b = Bench::new();
    let (secret, conv) = b.session().await;
    let scope = b.open(&secret, &conv, None).await;
    let item = b.seed(&scope);
    let published = proposal(&item, &scope, "txt");
    let previous = publish(&b, &secret, &published).await;
    let missing = proposal(&item, &scope, "json");
    let token = b
        .call("story/export/prepare", &secret, missing.clone(), 200)
        .await;
    let mut edit = item;
    edit["expected_revision"] = scope["snapshot_version"].clone();
    edit["expected_generation"] = json!(1);
    edit["text"] = json!("Новая версия");
    b.call("story/edit", &secret, edit, 200).await;

    let checked = b
        .call("story/export/prepare", &secret, published, 200)
        .await;
    assert_eq!(checked["status"], "done");
    assert_eq!(checked["operation_id"], previous["operation_id"]);
    assert!(checked.get("token").is_none());
    b.call("story/export/prepare", &secret, missing, 409).await;
    b.call(
        "story/export",
        &secret,
        json!({"conversation_id":conv,"token":token["token"]}),
        409,
    )
    .await;
    assert!(!b
        .state
        .base_dir
        .join("book_RU/.miko/story/synopsis/exports")
        .join(token["target"].as_str().unwrap())
        .exists());
}

#[tokio::test]
async fn restart_after_publication_settles_only_matching_output_in_an_authorized_scope() {
    let temp = Bench::new();
    let base = &temp.state.base_dir;
    let restart = || Bench {
        state: AppState::init(base.clone()).unwrap(),
        folder: temp.folder.clone(),
        tab: TAB,
        owner: false,
    };
    let dir = base.join("book_RU/.miko/story/synopsis/exports");
    let receipt = |p: &Value| {
        dir.join(".ops")
            .join(format!("{}.json", p["operation_id"].as_str().unwrap()))
    };
    let target = |p: &Value| dir.join(p["target"].as_str().unwrap());
    let (mut item, original, written, missing) = {
        let b = restart();
        let (secret, conv) = b.session().await;
        let scope = b.open(&secret, &conv, None).await;
        let item = b.seed(&scope);
        let written = publish(&b, &secret, &proposal(&item, &scope, "txt")).await;
        let missing = publish(&b, &secret, &proposal(&item, &scope, "json")).await;
        (item, scope, written, missing)
    };
    // Recreate two crash boundaries in the closed disposable ledger: one
    // after publishing the output and one before either file exists.
    let ledger = base.join(".miko/miko_studio.exports.db");
    let expected_receipt = fs::read(receipt(&written)).unwrap();
    let file = target(&written);
    let bytes = fs::read(&file).unwrap();
    let modified = fs::metadata(&file).unwrap().modified().unwrap();
    fs::remove_file(receipt(&written)).unwrap();
    fs::remove_file(receipt(&missing)).unwrap();
    fs::remove_file(target(&missing)).unwrap();
    {
        let db = rusqlite::Connection::open(&ledger).unwrap();
        assert_eq!(db.execute("UPDATE story_export SET done=0", []).unwrap(), 2);
    }
    fs::write(base.join("book/2.png"), "changed").unwrap();
    {
        let b = restart();
        let (secret, conv) = b.session().await;
        item["conversation_id"] = json!(conv);
        let prep = proposal(&item, &original, "txt");
        b.open(&secret, &conv, Some("1.png")).await;
        b.call("story/export/prepare", &secret, prep.clone(), 403)
            .await;
        assert!(!receipt(&written).exists());

        let live = b.open(&secret, &conv, None).await;
        assert_ne!(live["snapshot_version"], original["snapshot_version"]);
        b.call(
            "story/export/prepare",
            &secret,
            proposal(&item, &live, "txt"),
            412,
        )
        .await;
        assert!(!receipt(&written).exists());
        let checked = b.call("story/export/prepare", &secret, prep, 200).await;
        assert_eq!(checked["operation_id"], written["operation_id"]);
        assert_eq!(checked["status"], "done");
        assert!(checked.get("token").is_none());
        assert_eq!(fs::read(receipt(&written)).unwrap(), expected_receipt);
        assert_eq!(fs::read(&file).unwrap(), bytes);
        assert_eq!(fs::metadata(&file).unwrap().modified().unwrap(), modified);
        b.call(
            "story/export/prepare",
            &secret,
            proposal(&item, &original, "json"),
            412,
        )
        .await;
        assert!(!target(&missing).exists());
        assert!(!receipt(&missing).exists());
    }
    let db = rusqlite::Connection::open(&ledger).unwrap();
    for (p, expected) in [(&written, true), (&missing, false)] {
        let done: bool = db
            .query_row(
                "SELECT done FROM story_export WHERE id=?1",
                [p["operation_id"].as_str().unwrap()],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(done, expected);
    }
}

#[tokio::test]
async fn restart_and_second_tab_edit_still_reconciles_pending_export() {
    let temp = Bench::new();
    let base = &temp.state.base_dir;
    let restart = || Bench {
        state: AppState::init(base.clone()).unwrap(),
        folder: temp.folder.clone(),
        tab: TAB,
        owner: false,
    };
    let dir = base.join("book_RU/.miko/story/synopsis/exports");
    let (item, original, written) = {
        let b = restart();
        let (secret, conv) = b.session().await;
        let scope = b.open(&secret, &conv, None).await;
        let item = b.seed(&scope);
        let written = publish(&b, &secret, &proposal(&item, &scope, "txt")).await;
        (item, scope, written)
    };
    let receipt = dir.join(".ops").join(format!(
        "{}.json",
        written["operation_id"].as_str().unwrap()
    ));
    let target = dir.join(written["target"].as_str().unwrap());
    let expected_receipt = fs::read(&receipt).unwrap();
    let expected_bytes = fs::read(&target).unwrap();
    let modified = fs::metadata(&target).unwrap().modified().unwrap();
    fs::remove_file(&receipt).unwrap();
    let ledger = base.join(".miko/miko_studio.exports.db");
    {
        let db = rusqlite::Connection::open(&ledger).unwrap();
        assert_eq!(db.execute("UPDATE story_export SET done=0", []).unwrap(), 1);
    }
    // After restart, a second tab edits the parent edition before the first tab reconciles.
    let b = restart();
    let second = b.second();
    let (s2, c2) = second.session().await;
    second.open(&s2, &c2, None).await;
    second
        .call(
            "story/edit",
            &s2,
            json!({
                "conversation_id": c2,
                "kind": "synopsis",
                "id": item["id"],
                "expected_revision": original["snapshot_version"],
                "expected_generation": 1,
                "text": "Правка второй вкладки после рестарта"
            }),
            200,
        )
        .await;
    let (s1, c1) = b.session().await;
    b.open(&s1, &c1, None).await;
    let mut parent = item;
    parent["conversation_id"] = json!(c1);
    let checked = b
        .call(
            "story/export/prepare",
            &s1,
            proposal(&parent, &original, "txt"),
            200,
        )
        .await;
    assert_eq!(checked["status"], "done");
    assert_eq!(checked["operation_id"], written["operation_id"]);
    assert!(checked.get("token").is_none());
    assert_eq!(fs::read(&receipt).unwrap(), expected_receipt);
    assert_eq!(fs::read(&target).unwrap(), expected_bytes);
    assert_eq!(fs::metadata(&target).unwrap().modified().unwrap(), modified);
    let db = rusqlite::Connection::open(&ledger).unwrap();
    let done: bool = db
        .query_row(
            "SELECT done FROM story_export WHERE id=?1",
            [written["operation_id"].as_str().unwrap()],
            |row| row.get(0),
        )
        .unwrap();
    assert!(done);
}
