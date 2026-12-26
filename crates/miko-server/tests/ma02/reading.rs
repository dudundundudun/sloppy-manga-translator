//! MA-03 reuses the protected tab and fake GGUF fixture. The queue stays locked.
use super::*;
fn book(b: &Bench) -> Value {
    let dir = b.0.base_dir.join("book");
    let out = b.0.base_dir.join("book_RU");
    fs::create_dir(&dir).unwrap();
    fs::create_dir(&out).unwrap();
    for name in ["1.png", "2.png", "10.png"] {
        fs::write(dir.join(name), name.as_bytes()).unwrap()
    }
    let line =
        |s: &str| json!({"id":7,"bbox":[0,0,10,20],"original_text":"灯台","translated_text":s});
    // Block 8 is still untranslated: that is a real gap. The wordless page
    // 2.png alone would not make the chapter partial.
    let untranslated =
        json!({"id":8,"bbox":[0,30,10,50],"original_text":"灯台","translated_text":""});
    let data = json!({"source_dir":dir,"target_lang":"ru","pages":{
       "1.png":{"blocks":[line("PRIVATE_A"), untranslated]}, "2.png":{"blocks":[]},
       "10.png":{"blocks":[line("PRIVATE_B")]}
    }});
    fs::write(out.join(".translation_state.json"), data.to_string()).unwrap();
    json!({"folder_path":dir,"target_lang":"ru","area":{"kind":"chapter","through":"2.png"}})
}

#[tokio::test]
async fn scopes_are_fresh_after_a_b_a_foreign_tab_and_source_change() {
    let b = Bench::new();
    let _lock = b.0.translator.llamacpp().acquire_device("chapter").await;
    let mut choice = book(&b);
    let (secret, c) = b.session(A).await;
    let (other, d) = b.session(B).await;
    let open = |c: &Value, choice: &Value| json!({"conversation_id":c,"choice":choice});
    let scope =
        |r: &Value| json!({"conversation_id":r["conversation_id"],"snapshot_id":r["snapshot_id"]});
    let mut changed_order = open(&c, &choice);
    changed_order["expected_end"] = json!(3);
    b.send("reading/open", A, &secret, changed_order, 412).await;
    let first = b
        .send("reading/open", A, &secret, open(&c, &choice), 200)
        .await;
    assert_eq!(first["available"], 1);
    assert_eq!(first["total"], 2);
    assert_eq!(first["gaps"]["empty"], 1);
    assert_eq!(first["partial"], true);
    let mut start =
        json!({"conversation_id":first["conversation_id"],"request_id":A,"text":"PRIVATE_REQUEST"});
    b.send("chat/start", A, &secret, start.clone(), 412).await;
    start["snapshot_id"] = json!(B);
    b.send("chat/start", A, &secret, start.clone(), 412).await;
    start["snapshot_id"] = first["snapshot_id"].clone();
    b.send("chat/start", A, &secret, start.clone(), 422).await;
    start["allow_partial"] = json!(true);
    b.send("chat/start", B, &other, start.clone(), 409).await;
    let queued = b.send("chat/start", A, &secret, start, 202).await;
    assert_eq!(queued["snapshot_id"], first["snapshot_id"]);
    assert_eq!(queued["text"], "");
    let old_job = json!({"conversation_id":first["conversation_id"],"request_id":A,"job_id":queued["job_id"]});
    b.send("reading/check", B, &other, scope(&first), 409).await;
    let mut forged = scope(&first);
    forged["conversation_id"] = d;
    b.send("reading/check", B, &other, forged, 412).await;
    b.send("reading/check", A, &secret, scope(&first), 200)
        .await;
    let mut prev = first.clone();
    for name in ["1.png", "10.png", "1.png"] {
        choice["area"] = json!({"kind":"line","page":name,"block":7});
        let new = b
            .send(
                "reading/open",
                A,
                &secret,
                open(&prev["conversation_id"], &choice),
                200,
            )
            .await;
        assert_eq!(new["lines"], 1);
        assert_ne!(new["snapshot_id"], first["snapshot_id"]);
        assert_ne!(new["conversation_id"], prev["conversation_id"]);
        b.send("reading/check", A, &secret, scope(&prev), 409).await;
        b.send("chat/status", A, &secret, old_job.clone(), 409)
            .await;
        let mut stream = old_job.clone();
        stream["seq"] = json!(0);
        b.send("chat/stream", A, &secret, stream, 409).await;
        prev = new;
    }
    let mut invalid = choice.clone();
    invalid["area"]["tools"] = json!([]);
    b.send(
        "reading/open",
        A,
        &secret,
        open(&prev["conversation_id"], &invalid),
        400,
    )
    .await;
    invalid = choice.clone();
    invalid["folder_path"] = json!(r"\\invalid\share");
    b.send(
        "reading/open",
        A,
        &secret,
        open(&prev["conversation_id"], &invalid),
        403,
    )
    .await;
    invalid["folder_path"] = json!(std::env::temp_dir());
    b.send(
        "reading/open",
        A,
        &secret,
        open(&prev["conversation_id"], &invalid),
        403,
    )
    .await;
    invalid = choice.clone();
    invalid["area"]["block"] = json!(12345);
    b.send(
        "reading/open",
        A,
        &secret,
        open(&prev["conversation_id"], &invalid),
        412,
    )
    .await;
    let file = b.0.base_dir.join("book/1.png");
    let modified = fs::metadata(&file).unwrap().modified().unwrap();
    fs::write(&file, b"equal").unwrap();
    fs::OpenOptions::new()
        .write(true)
        .open(file)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    b.send("reading/check", A, &secret, scope(&prev), 412).await;
    b.send(
        "chat/start",
        A,
        &secret,
        json!({"conversation_id":prev["conversation_id"],
        "snapshot_id":prev["snapshot_id"],"request_id":A,"text":"PRIVATE_STALE"}),
        412,
    )
    .await;
    b.0.disable_reading();
    b.send("reading/check", A, &secret, scope(&prev), 401).await;
    let (token, fresh) = b.session(A).await;
    b.send("reading/open", A, &token, open(&fresh, &choice), 503)
        .await;
    let flags = b.send("capabilities", A, &token, Value::Null, 200).await;
    assert_eq!(flags["features"]["reading"], false);
    assert_eq!(flags["features"]["chat"], true);
    assert!(b.0.db.operations.latest().unwrap().is_none());
}
