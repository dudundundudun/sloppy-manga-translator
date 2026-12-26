//! One optional Story trigger per completed chapter run. No chat history,
//! browser session, translation mutation or implicit change of provider.
use super::*;
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

// This set only coalesces concurrent requests. The published edition itself
// is the durable success record. A failed attempt never poisons a later retry.
static RUNNING: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
struct Claim(String);
impl Claim {
    fn acquire(key: String) -> Option<Self> {
        let mut active = RUNNING.get_or_init(Mutex::default).lock().ok()?;
        if !active.insert(key.clone()) {
            return None;
        }
        Some(Self(key))
    }
}
impl Drop for Claim {
    fn drop(&mut self) {
        if let Some(mut active) = RUNNING.get().and_then(|set| set.lock().ok()) {
            active.remove(&self.0);
        }
    }
}

fn run_key(run: &str, scope: &Scope, profile: &Profile, kind: StoryKind) -> Option<String> {
    // Scope/session nonces change on reopen. Hash only the stable projection,
    // including profile values deliberately hidden from the UI.
    let mut hash = Sha256::new();
    serde_json::to_writer(
        &mut hash,
        &(
            "auto-story-v2",
            run,
            &scope.chapter,
            &scope.version,
            &scope.lang,
            &scope.coverage,
            &scope.boundary,
            scope.unrestricted,
            profile,
            profile.requested_context,
            &profile.files,
            kind,
            STORY_PROMPT_VERSION,
        ),
    )
    .ok()?;
    Some(hex::encode(hash.finalize()))
}

fn enabled(state: &AppState, kind: StoryKind) -> bool {
    state.reading_enabled()
        && !kind.requires_boundary()
        && state.config.read().is_ok_and(|cfg| {
            cfg.auto_story_after_translation
                && cfg.auto_story_types.iter().any(|s| s == kind.code())
        })
}

fn vacant(state: &AppState, scope: &Scope, kind: StoryKind, id: &str) -> bool {
    // Never replace a previous run, even if its JSON is damaged or unreadable.
    edition_path(state, scope, kind, id).is_ok_and(|path| {
        fs::symlink_metadata(path).is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    })
}

fn publish(
    state: &AppState,
    scope: &Scope,
    profile: &Profile,
    edition: &StoryEdition,
) -> Result<()> {
    let _writer = publication_lock()
        .lock()
        .map_err(|_| StoryError::status(StatusCode::INTERNAL_SERVER_ERROR))?;
    let _chapter = lock_chapter(state, scope)?;
    verify_live(state, scope)?;
    if !enabled(state, edition.kind)
        || selection(state).as_ref() != Ok(profile)
        || !vacant(state, scope, edition.kind, &edition.id)
    {
        return Err(StoryError::status(StatusCode::CONFLICT));
    }
    save_edition(state, edition, scope)
}

pub(crate) async fn after_translation(
    state: Arc<AppState>,
    folder: String,
    lang: String,
    run_id: String,
    background: bool,
) -> Option<&'static str> {
    if state.is_story_trigger_owned_by_workflow(&folder, &lang) {
        return Some(
            " Автоистория передана активному сценарию Мико (будет выполнена один раз в фазе 6 после проверки).",
        );
    }
    let kinds: Vec<_> = StoryKind::all()
        .into_iter()
        .filter(|kind| enabled(&state, *kind))
        .collect();
    if kinds.is_empty() || run_id.is_empty() {
        return None;
    }
    let Ok(profile) = selection(&state) else {
        return None;
    };
    // Capture the final snapshot before the folder slot is released. Later
    // edits invalidate the work rather than changing its input in the queue.
    let app = state.clone();
    let Ok(Ok(scope)) =
        tokio::task::spawn_blocking(move || build_scope(&app, &folder, &lang, None, None, &[]))
            .await
    else {
        return None;
    };
    if scope.partial || !scope.unrestricted {
        let empty = scope.pages.iter().any(|p| p.state == "empty");
        return Some(if empty {
            " Автоистория пропущена: в главе есть страницы без реплик (доступен ручной запуск в «Истории»)."
        } else {
            " Автоистория пропущена: глава неполная (доступен ручной запуск в «Истории»)."
        });
    }
    let task = run(state, Arc::new(scope), profile, run_id, kinds);
    if background {
        // The HTTP job can finish its own recovery record and release its slot.
        tokio::spawn(task);
    } else {
        // A synchronous caller (including the CLI) may tear down the runtime.
        task.await;
    }
    None
}

async fn run(
    state: Arc<AppState>,
    scope: Arc<Scope>,
    profile: Profile,
    run_id: String,
    kinds: Vec<StoryKind>,
) {
    for kind in kinds {
        if !enabled(&state, kind) {
            continue;
        }
        if selection(&state).as_ref() != Ok(&profile) {
            break;
        }
        let Some(key) = run_key(&run_id, &scope, &profile, kind) else {
            break;
        };
        let Some(_claim) = Claim::acquire(key.clone()) else {
            continue;
        };
        let id = &key[..32];
        if !vacant(&state, &scope, kind, id) {
            continue;
        }
        let stop = watch::channel(false).0;
        let current = || async {
            enabled(&state, kind)
                && selection(&state).as_ref() == Ok(&profile)
                && scope_live(&state, &scope).await
        };
        let result = generation::generate(
            &state,
            &scope,
            kind,
            &scope.lang,
            &profile,
            stop.subscribe(),
            current,
            |_| {},
            |_| {},
        )
        .await;
        let (text, links) = match result {
            Ok(value) => value,
            Err(chat::Failure::Unknown | chat::Failure::Oom | chat::Failure::Stale) => break,
            Err(_) => continue,
        };
        let Ok(mut edition) = new_edition(&scope, kind, &profile, text, links) else {
            break;
        };
        edition.id = id.to_owned();
        edition.auto_key = Some(key);
        let (app, snapshot, pinned) = (state.clone(), scope.clone(), profile.clone());
        if !matches!(
            tokio::task::spawn_blocking(move || { publish(&app, &snapshot, &pinned, &edition) })
                .await,
            Ok(Ok(()))
        ) {
            break;
        }
    }
}

/// Single-owner Story generation called by MA-13 Phase 6 (`workflows/runner.rs`) ONCE after
/// final QA & book refresh (R07.7). Idempotent by `(workflow_id, scope.version, kind)` so
/// crash/resume never produces duplicate editions.
pub(crate) async fn generate_story_for_workflow(
    state: Arc<AppState>,
    folder: &str,
    lang: &str,
    workflow_id: &str,
    kind_code: &str,
    boundary_page: Option<String>,
    allow_partial: bool,
) -> std::result::Result<Value, String> {
    if !state.reading_enabled() {
        return Err("Раздел «История» отключён (--no-ai-reading или --no-ai-chat)".into());
    }
    let kind = StoryKind::all()
        .into_iter()
        .find(|k| k.code() == kind_code)
        .ok_or_else(|| format!("Неизвестный вид текста «Истории»: {kind_code}"))?;
    if kind.requires_boundary() && boundary_page.is_none() {
        return Err(
            "Для аннотации без спойлеров не задана безопасная граница (boundary_page)".into(),
        );
    }
    let profile = selection(&state)
        .map_err(|r| format!("Локальная GGUF-модель недоступна для «Истории» ({r})"))?;

    let app = state.clone();
    let f_owned = folder.to_string();
    let l_owned = lang.to_string();
    let bp = if kind.requires_boundary() {
        boundary_page
    } else {
        None
    };
    let scope =
        tokio::task::spawn_blocking(move || build_scope(&app, &f_owned, &l_owned, None, bp, &[]))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| format!("Не удалось прочитать книгу главы для «Истории»: {:?}", e.0))?;

    if scope.partial && !allow_partial {
        return Err("Глава неполная — требуется явное согласие allow_partial для «Истории»".into());
    }

    let key = run_key(&format!("wf:{workflow_id}"), &scope, &profile, kind)
        .ok_or_else(|| "Не удалось вычислить ключ дедупликации «Истории»".to_string())?;
    let id = key[..32].to_string();
    if !vacant(&state, &scope, kind, &id) {
        return Ok(json!({
            "edition_id": id,
            "kind": kind.code(),
            "reused": true,
        }));
    }
    let Some(_claim) = Claim::acquire(key.clone()) else {
        return Ok(json!({
            "edition_id": id,
            "kind": kind.code(),
            "reused": true,
        }));
    };

    let scope = Arc::new(scope);
    let stop = watch::channel(false).0;
    let current = || async {
        state.reading_enabled()
            && selection(&state).as_ref() == Ok(&profile)
            && scope_live(&state, &scope).await
    };
    let (text, links) = generation::generate(
        &state,
        &scope,
        kind,
        &scope.lang,
        &profile,
        stop.subscribe(),
        current,
        |_| {},
        |_| {},
    )
    .await
    .map_err(|e| format!("Ошибка генерации «Истории» ({kind_code}): {e:?}"))?;

    let mut edition = new_edition(&scope, kind, &profile, text, links)
        .map_err(|_| "Не удалось собрать редакцию «Истории»".to_string())?;
    edition.id = id.clone();
    edition.auto_key = Some(key);
    let app_pub = state.clone();
    let sc_pub = scope.clone();
    tokio::task::spawn_blocking(move || {
        let _writer = publication_lock()
            .lock()
            .map_err(|_| "Блокировка публикации «Истории» повреждена".to_string())?;
        let _chapter = lock_chapter(&app_pub, &sc_pub)
            .map_err(|_| "Не удалось заблокировать главу для «Истории»".to_string())?;
        verify_live(&app_pub, &sc_pub)
            .map_err(|_| "Книга главы изменилась во время генерации «Истории»".to_string())?;
        if !vacant(&app_pub, &sc_pub, edition.kind, &edition.id) {
            return Ok(());
        }
        save_edition(&app_pub, &edition, &sc_pub)
            .map_err(|_| "Ошибка сохранения редакции «Истории»".to_string())
    })
    .await
    .map_err(|e| e.to_string())??;

    Ok(json!({
        "edition_id": id,
        "kind": kind.code(),
        "reused": false,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_duplicate_is_held_only_until_worker_releases_key() {
        let key = "isolated-test-run";
        let attempt = Claim::acquire(key.into()).unwrap();
        assert!(Claim::acquire(key.into()).is_none());
        // Failed before saving. The next attempt is eligible again.
        drop(attempt);
        assert!(Claim::acquire(key.into()).is_some());
    }

    #[test]
    fn automatic_edition_is_unique_per_run_and_rechecks_settings_and_source() {
        // Fake inventory only. No processes, device work or network requests.
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).unwrap();
        let base = std::env::temp_dir().join(format!("miko-auto-{}", hex::encode(nonce)));
        fs::create_dir(&base).unwrap();
        let folder = base.join("book");
        let out = base.join("book_RU");
        let tools = base.join("tools/llama_cpp");
        let models = base.join("models/gguf");
        for path in [&folder, &out, &tools, &models] {
            fs::create_dir_all(path).unwrap();
        }
        fs::write(
            tools.join(if cfg!(windows) {
                "llama-server.exe"
            } else {
                "llama-server"
            }),
            b"stub",
        )
        .unwrap();
        fs::File::create(models.join("test.gguf"))
            .unwrap()
            .set_len(51 << 20)
            .unwrap();
        let line =
            json!({"id":7,"bbox":[0,0,10,10],"original_text":"灯台","translated_text":"Маяк"});
        for name in ["1.png", "2.png"] {
            fs::write(folder.join(name), name).unwrap();
        }
        fs::write(
            out.join(".translation_state.json"),
            json!({
                "source_dir":folder,"target_lang":"ru",
                "pages":{"1.png":{"blocks":[line]},"2.png":{"blocks":[line]}}
            })
            .to_string(),
        )
        .unwrap();
        let state = AppState::init_in_memory(base.clone()).unwrap();
        let kind = StoryKind::Synopsis;
        assert!(!enabled(&state, kind));
        {
            let mut cfg = state.config.write().unwrap();
            cfg.selected_model = "llamacpp::test.gguf".into();
            cfg.auto_story_after_translation = true;
        }
        assert!(enabled(&state, kind));
        assert!(!enabled(&state, StoryKind::Annotation));
        let profile = selection(&state).unwrap();
        let open =
            |end| build_scope(&state, &folder.to_string_lossy(), "ru", end, None, &[]).unwrap();
        let scope = open(None);
        let short = open(Some("1.png".into()));
        let key = run_key("run1", &scope, &profile, kind).unwrap();
        assert_eq!(
            Some(&key),
            run_key("run1", &open(None), &profile, kind).as_ref()
        );
        let shortened = new_edition(&short, kind, &profile, "brief".into(), vec![]).unwrap();
        save_edition(&state, &shortened, &short).unwrap();
        assert_ne!(key, run_key("run1", &short, &profile, kind).unwrap());
        let mut larger = profile.clone();
        larger.context += 1024;
        assert_ne!(key, run_key("run1", &scope, &larger, kind).unwrap());
        assert!(vacant(&state, &scope, kind, &key[..32]));
        let mut edition = new_edition(&scope, kind, &profile, "whole".into(), vec![]).unwrap();
        edition.id = key[..32].into();
        edition.auto_key = Some(key.clone());
        publish(&state, &scope, &profile, &edition).unwrap();
        assert!(!vacant(&state, &open(None), kind, &edition.id));
        assert!(publish(&state, &scope, &profile, &edition).is_err());
        let other = run_key("run2", &scope, &profile, kind).unwrap();
        assert_ne!(other, key);
        edition.id = other[..32].into();
        edition.auto_key = Some(other);
        state.config.write().unwrap().auto_story_after_translation = false;
        assert!(!enabled(&state, StoryKind::Retelling));
        assert!(publish(&state, &scope, &profile, &edition).is_err());
        state.config.write().unwrap().auto_story_after_translation = true;
        assert!(publish(&state, &scope, &larger, &edition).is_err());
        fs::write(folder.join("2.png"), "changed").unwrap();
        assert!(publish(&state, &scope, &profile, &edition).is_err());
        assert!(vacant(&state, &scope, kind, &edition.id));
        drop(state);
        fs::remove_dir_all(&base).unwrap();
    }
}
