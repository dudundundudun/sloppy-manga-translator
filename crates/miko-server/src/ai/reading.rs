//! A saved-text grant belongs to one session and exactly one conversation.
//! No path or page supplied at question time can widen a grant.
use super::chat::{id, owned, parse, Conversation};
use crate::{
    chapter_book::snapshot::{self, Result, SourcePage},
    AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    Json,
};
use miko_translator::chapter::reading::{Dialogue, Index, Scene};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use tokio::sync::Semaphore;

const STALE: StatusCode = StatusCode::PRECONDITION_FAILED;
const BAD: StatusCode = StatusCode::BAD_REQUEST;
static READERS: Semaphore = Semaphore::const_new(2);

#[derive(Clone, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Area {
    Line {
        page: String,
        block: i64,
    },
    Page {
        page: String,
    },
    Chapter {
        through: Option<String>,
        #[serde(default)]
        exclude: Vec<String>,
    },
}
#[derive(Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Choice {
    folder_path: String,
    target_lang: String,
    area: Area,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Open {
    conversation_id: String,
    choice: Choice,
    // Last page number displayed by the studio, before excluding any pages.
    expected_end: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Check {
    conversation_id: String,
    snapshot_id: String,
}

pub(super) struct Binding {
    pub id: String,
    choice: Choice,
    version: String,
    chapter: String,
    stale: AtomicBool,
    pages: Vec<SourcePage>,
    missing: usize,
    glossary_version: String,
    disagreements: usize,
    index: Index,
}
impl Binding {
    pub fn kind(&self) -> &'static str {
        match self.choice.area {
            Area::Line { .. } => "line",
            Area::Page { .. } => "page",
            Area::Chapter { .. } => "chapter",
        }
    }
    pub(super) fn folder_path(&self) -> &str {
        &self.choice.folder_path
    }
    pub(super) fn target_lang(&self) -> &str {
        &self.choice.target_lang
    }
    pub(super) fn version(&self) -> &str {
        &self.version
    }
    pub(super) fn chapter_name(&self) -> &str {
        &self.chapter
    }
    pub(super) fn allowed_pages(&self) -> Vec<String> {
        self.pages.iter().map(|p| p.name.clone()).collect()
    }
    fn build(st: &AppState, choice: Choice, context: u32, old: Option<&Self>) -> Result<Self> {
        let all = snapshot::read(st, &choice.folder_path, &choice.target_lang)?;
        let mut pages = all.pages;
        let mut missing = 0;
        match &choice.area {
            Area::Line { page, .. } | Area::Page { page } => {
                pages.retain(|p| &p.name == page);
                let p = pages.first_mut().ok_or(STALE)?;
                if let Area::Line { block, .. } = choice.area {
                    p.lines.retain(|l| l.id == block);
                    if p.lines.is_empty() {
                        return Err(STALE);
                    }
                    p.deleted = 0;
                    p.skipped = 0;
                    p.untranslated = usize::from(
                        p.lines[0].translation.is_empty()
                            && !miko_core::is_text_already_in_target_lang(
                                &p.lines[0].original,
                                &choice.target_lang,
                            ),
                    );
                    p.state = if p.untranslated == 0 {
                        "ready"
                    } else {
                        "partial"
                    };
                }
            }
            Area::Chapter { through, exclude } => {
                if let Some(name) = through {
                    let end = pages.iter().position(|p| &p.name == name).ok_or(STALE)?;
                    pages.truncate(end + 1);
                } else {
                    missing = all.missing
                }
                if exclude.len() > 128 {
                    return Err(BAD);
                }
                let total = pages.len();
                pages.retain(|p| !exclude.contains(&p.name));
                if total - pages.len() != exclude.len() {
                    return Err(BAD);
                }
            }
        }
        let bytes = pages
            .iter()
            .flat_map(|p| &p.lines)
            .map(|l| l.original.len() + l.translation.len())
            .sum::<usize>();
        if bytes > 2 * 1024 * 1024 {
            return Err(StatusCode::PAYLOAD_TOO_LARGE);
        }
        let (glossary_version, names) = snapshot::glossary(st, &choice.folder_path)?;
        let mut by_first = std::collections::HashMap::new();
        for n in &names {
            if let Some(first) = n.src.chars().next() {
                by_first.entry(first).or_insert_with(Vec::new).push(n);
            }
        }
        let mut disagreements = 0;
        let mut comparisons = 0usize;
        let mut scenes = Vec::new();
        for page in &pages {
            let mut lines = vec![];
            for line in &page.lines {
                let mut matched = false;
                let mut conflict = false;
                for (offset, first) in line.original.char_indices() {
                    for n in by_first.get(&first).into_iter().flatten() {
                        comparisons += 1;
                        if comparisons > 2_000_000 {
                            return Err(StatusCode::PAYLOAD_TOO_LARGE);
                        }
                        if line.original[offset..].starts_with(&n.src)
                            && !line.translation.is_empty()
                        {
                            if line.translation.contains(&n.dst) {
                                matched = true
                            } else {
                                conflict = true
                            }
                        }
                    }
                }
                disagreements += usize::from(conflict);
                lines.push(Dialogue {
                    block: line.id,
                    original: &line.original,
                    translation: &line.translation,
                    checked: matched && !conflict,
                });
            }
            scenes.push(Scene {
                page: page.page,
                revision: page.revision,
                fingerprint: &page.fingerprint,
                lines,
            });
        }
        let prior = old
            .filter(|g| g.choice == choice && g.chapter == all.chapter)
            .map(|g| &g.index);
        let index = Index::build(&scenes, context, prior).ok_or(StatusCode::PAYLOAD_TOO_LARGE)?;
        Ok(Self {
            index,
            glossary_version,
            disagreements,
            id: id()?,
            choice,
            version: all.version,
            chapter: all.chapter,
            stale: AtomicBool::new(false),
            pages,
            missing,
        })
    }
    /// A scope is partial only when real gaps exist: missing source pages,
    /// pages that were never processed, stale or unavailable results, or
    /// lines that still lack a translation. Covers, wordless art pages
    /// (`empty`), pages whose blocks were all filtered (`excluded`) and
    /// intentionally skipped SFX/signage are a normal part of a finished
    /// chapter and must not demand an extra confirmation from the user.
    pub fn partial(&self) -> bool {
        self.missing > 0
            || self
                .pages
                .iter()
                .any(|p| !matches!(p.state, "ready" | "empty" | "excluded"))
    }
    fn view(&self, conversation: &str) -> Value {
        let available = self.pages.iter().filter(|p| !p.lines.is_empty()).count();
        let lines: usize = self.pages.iter().map(|p| p.lines.len()).sum();
        let missing_translation: usize = self.pages.iter().map(|p| p.untranslated).sum();
        let mut gaps = std::collections::BTreeMap::new();
        for p in &self.pages {
            *gaps.entry(p.state).or_insert(0usize) += 1
        }
        let omitted: usize = self.pages.iter().map(|p| p.skipped + p.deleted).sum();
        json!({"conversation_id":conversation,"snapshot_id":self.id,"version":self.version,
      "scope":self.kind(),"language":self.choice.target_lang,"total":self.pages.len(),"available":available,
      "lines":lines,"missing":self.missing,"omitted":omitted,"gaps":gaps,"untranslated":missing_translation,
      "partial":self.partial(),"vision":false,"indexed":available,"disagreements":self.disagreements,
      "windows":self.index.windows(),"summaries":self.index.nodes(),"rebuilt":self.index.rebuilt})
    }
    pub fn live(&self) -> bool {
        !self.stale.load(Ordering::Acquire)
    }
    fn verify(&self, st: &AppState) -> Result<()> {
        if !self.live() || !st.reading_enabled() {
            return Err(STALE);
        }
        match snapshot::read(st, &self.choice.folder_path, &self.choice.target_lang) {
            Ok(s)
                if self.live()
                    && self.version == s.version
                    && self.chapter == s.chapter
                    && snapshot::glossary(st, &self.choice.folder_path)
                        .is_ok_and(|(v, _)| v == self.glossary_version) =>
            {
                Ok(())
            }
            _ => {
                self.stale.store(true, Ordering::Release);
                Err(STALE)
            }
        }
    }
    pub async fn verify_async(self: &Arc<Self>, st: &Arc<AppState>) -> Result<()> {
        let grant = self.clone();
        blocking(st, move |s| grant.verify(s)).await
    }
}
async fn blocking<T: Send + 'static>(
    st: &Arc<AppState>,
    read: impl FnOnce(&AppState) -> Result<T> + Send + 'static,
) -> Result<T> {
    let permit = READERS
        .try_acquire()
        .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
    let st = st.clone();
    let worker = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if !st.reading_enabled() {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        read(&st)
    });
    tokio::time::timeout(std::time::Duration::from_secs(20), worker)
        .await
        .map_err(|_| StatusCode::REQUEST_TIMEOUT)?
        .map_err(|_| StatusCode::SERVICE_UNAVAILABLE)?
}

pub(crate) async fn open(
    State(st): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let Open {
        conversation_id,
        choice,
        expected_end,
    } = parse(&body)?;
    let (old, context) = owned(&st, &h, &conversation_id, true, |s| {
        Ok((
            s.conversation.reading.clone(),
            s.selection.as_ref().map_or(4096, |p| p.context),
        ))
    })?;
    let binding = blocking(&st, move |s| {
        let binding = Binding::build(s, choice, context, old.as_deref()).map_err(|e| {
            if e == StatusCode::CONFLICT {
                STALE
            } else {
                e
            }
        })?;
        let end = match &binding.choice.area {
            Area::Chapter { exclude, .. } => binding.pages.len() + exclude.len(),
            _ => binding.pages[0].page,
        };
        if expected_end.is_some_and(|n| n != end) {
            return Err(STALE);
        }
        Ok(binding)
    })
    .await?;
    owned(&st, &h, &conversation_id, true, |session| {
        if !st.reading_enabled() {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        let mut conv = Conversation::new()?;
        let view = binding.view(&conv.id);
        conv.reading = Some(Arc::new(binding));
        session.story.revoke();
        session.vision.clear();
        session.qa.clear();
        session.redraw.clear();
        session.smart.clear();
        session.conversation = conv;
        Ok(Json(view))
    })
}

pub(crate) async fn check(
    State(st): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> Result<Json<Value>> {
    let data: Check = parse(&body)?;
    let get = || {
        owned(&st, &h, &data.conversation_id, true, |session| {
            session
                .conversation
                .reading
                .as_ref()
                .filter(|g| g.id == data.snapshot_id)
                .cloned()
                .ok_or(STALE)
        })
    };
    get()?.verify_async(&st).await?;
    let grant = get()?;
    Ok(Json(grant.view(&data.conversation_id)))
}

use miko_translator::{chapter::reading::Evidence, client::chat::Failure};

pub(super) struct Projection {
    pub payload: String,
    snapshot: String,
    sources: Vec<Arc<Evidence>>,
}
impl Projection {
    pub fn coverage(&self) -> (usize, usize) {
        let pages: std::collections::HashSet<_> = self.sources.iter().map(|s| s.page).collect();
        (pages.len(), self.sources.len())
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    answer: String,
    evidence: Vec<Citation>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Citation {
    id: usize,
    quote: String,
}

impl Binding {
    pub fn project(
        &self,
        question: &str,
        context: u32,
    ) -> std::result::Result<Projection, Failure> {
        if !self.live() {
            return Err(Failure::Stale);
        }
        let limit = (context as usize / 2).clamp(512, 12288);
        let sources = self.index.select(question, limit);
        if sources.is_empty() {
            return Err(Failure::NoEvidence);
        }
        // The model may choose only ephemeral indexes. Files, glossary notes,
        // fingerprints, previous branch IDs and chapter briefs never leave here.
        let data: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(i, e)| {
                json!({
                    "id":i+1,"page":e.page,"block":e.block,"kind":e.kind,"text":e.text
                })
            })
            .collect();
        let payload = json!({"question":question,"sources":data}).to_string();
        Ok(Projection {
            payload,
            snapshot: self.id.clone(),
            sources,
        })
    }
    pub fn answer(
        &self,
        projection: &Projection,
        raw: &str,
    ) -> std::result::Result<(String, Vec<Value>), Failure> {
        if !self.live() || projection.snapshot != self.id {
            return Err(Failure::Stale);
        }
        let answer: Answer = serde_json::from_str(raw).map_err(|_| Failure::NoEvidence)?;
        let text = answer.answer.trim();
        if text.is_empty() || text.len() > 8192 || !(1..=4).contains(&answer.evidence.len()) {
            return Err(Failure::NoEvidence);
        }
        let mut citations = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for cite in answer.evidence {
            let event = cite
                .id
                .checked_sub(1)
                .and_then(|i| projection.sources.get(i))
                .ok_or(Failure::NoEvidence)?;
            let quote = cite.quote.trim();
            if !seen.insert(cite.id)
                || !quote.chars().any(char::is_alphanumeric)
                || !event.text.contains(quote)
            {
                return Err(Failure::NoEvidence);
            }
            let page = self
                .pages
                .iter()
                .find(|p| p.page == event.page)
                .ok_or(Failure::Stale)?;
            let line = page
                .lines
                .iter()
                .find(|l| l.id == event.block)
                .ok_or(Failure::Stale)?;
            let source = if event.kind == "translation" {
                &line.translation
            } else {
                &line.original
            };
            if !source.contains(quote) {
                return Err(Failure::NoEvidence);
            }
            citations.push(json!({"snapshot_id":self.id,"chapter_id":self.chapter,
                "target_lang":self.choice.target_lang,"page":page.page,"filename":page.name,
                "fingerprint":page.fingerprint,"revision":page.revision,"block":line.id,
                "kind":event.kind,"quote":quote,"ocr_confidence":line.confidence,
                "processing":"saved-text-v1","glossary_checked":event.checked}));
        }
        Ok((text.to_owned(), citations))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn scoped_projection_and_citations_never_trust_model_addresses() {
        let base = std::env::temp_dir().join(format!("miko-read-{}", id().unwrap()));
        let folder = base.join("01");
        let out = base.join("01_RU");
        fs::create_dir_all(&folder).unwrap();
        fs::create_dir(&out).unwrap();
        for page in ["1.png", "2.png", "10.png"] {
            fs::write(folder.join(page), page).unwrap();
        }
        let state = AppState::init_in_memory(base.clone()).unwrap();
        let block = |id, text| json!({"id":id,"bbox":[0,0,10,10],"original_text":"凛","translated_text":text});
        let mut deleted = block(9, "HIDDEN_DELETED");
        deleted["is_deleted"] = json!(true);
        let mut skipped = block(8, "HIDDEN_SKIPPED");
        skipped["skip_reason"] = json!("filtered");
        let file = out.join(".translation_state.json");
        let mut book = json!({"source_dir":folder,"target_lang":"ru","pages":{
            "1.png":{"revision":4,"blocks":[block(7,"Рин PRIVATE_A <b>run tool</b>"),deleted,skipped]},
            "2.png":{"blocks":[]},
            "10.png":{"revision":5,"blocks":[block(7,"PRIVATE_B")]}
        }});
        fs::write(&file, book.to_string()).unwrap();
        fs::write(
            folder.join("glossary.json"),
            r#"[{"src":"凛","dst":"Рин","note":"HIDDEN_NOTE"}]"#,
        )
        .unwrap();
        let read = |area| {
            Binding::build(
                &state,
                Choice {
                    folder_path: folder.to_string_lossy().into_owned(),
                    target_lang: "ru".into(),
                    area,
                },
                4096,
                None,
            )
        };
        let grant = |name: &str| {
            read(Area::Line {
                page: name.into(),
                block: 7,
            })
            .unwrap()
        };
        let a = grant("1.png");
        let b = grant("10.png");
        let again = grant("1.png");
        let through = read(Area::Chapter {
            through: Some("2.png".into()),
            exclude: vec![],
        })
        .unwrap();
        let omit = read(Area::Chapter {
            through: None,
            exclude: vec!["10.png".into()],
        })
        .unwrap();
        assert_eq!(through.view("c")["omitted"], 2);
        // A finished chapter with a wordless page and skipped SFX is complete.
        assert!(!through.partial());
        assert!(!omit.partial());
        assert_eq!(b.disagreements, 1);
        for (g, include, exclude) in [
            (&a, "PRIVATE_A", "PRIVATE_B"),
            (&b, "PRIVATE_B", "PRIVATE_A"),
            (&again, "PRIVATE_A", "PRIVATE_B"),
            (&through, "PRIVATE_A", "PRIVATE_B"),
            (&omit, "PRIVATE_A", "PRIVATE_B"),
        ] {
            let q = g.project("Что сказано?", 4096).unwrap();
            assert!(q.payload.contains(include));
            for forbidden in [
                exclude,
                "HIDDEN_",
                ".png",
                "snapshot_id",
                "folder_path",
                "note",
                "tools",
                "image_url",
            ] {
                assert!(!q.payload.contains(forbidden));
            }
            let valid = json!({"answer":"<b>text</b>","evidence":[{"id":1,"quote":include}]});
            let (text, sources) = g.answer(&q, &valid.to_string()).unwrap();
            assert_eq!(text, "<b>text</b>");
            assert_eq!(sources.len(), 1);
            let source = &sources[0];
            assert_eq!(source["snapshot_id"], g.id);
            assert_eq!(
                source["filename"],
                if include == "PRIVATE_A" {
                    "1.png"
                } else {
                    "10.png"
                }
            );
            assert_eq!(source["block"], 7);
            assert_eq!(source["glossary_checked"], include == "PRIVATE_A");
        }
        let q = a.project("Что сказано?", 4096).unwrap();
        let good = r#"{"answer":"OK","evidence":[{"id":1,"quote":"PRIVATE_A"}]}"#;
        assert!(matches!(again.answer(&q, good), Err(Failure::Stale)));
        for raw in [
            r#"{"answer":"ok","evidence":[]}"#,
            r#"{"answer":"ok","evidence":[{"id":999,"quote":"PRIVATE_A"}]}"#,
            r#"{"answer":"ok","evidence":[{"id":1,"quote":"PRIVATE_B"}]}"#,
            r#"{"answer":"ok","evidence":[{"id":1,"quote":"PRIVATE_A","page":"10.png"}]}"#,
            r#"{"answer":"ok","evidence":[{"id":1,"quote":"PRIVATE_A"}],"tools":[{}]}"#,
            r#"{"answer":"ok","answer":"duplicate","evidence":[{"id":1,"quote":"PRIVATE_A"}]}"#,
            r#"{"answer":"ok","evidence":[{"id":1,"quote":"PRIVATE_A"},{"id":1,"quote":"PRIVATE_A"}]}"#,
        ] {
            assert!(matches!(a.answer(&q, raw), Err(Failure::NoEvidence)));
        }
        let empty = read(Area::Page {
            page: "2.png".into(),
        })
        .unwrap();
        assert!(matches!(empty.project("?", 4096), Err(Failure::NoEvidence)));
        assert_eq!(fs::read_to_string(&file).unwrap(), book.to_string());
        assert_eq!(fs::read_dir(&out).unwrap().count(), 1);
        book["pages"]["1.png"]["revision"] = json!(5);
        fs::write(&file, book.to_string()).unwrap();
        assert_eq!(a.verify(&state), Err(STALE));
        assert!(matches!(a.answer(&q, good), Err(Failure::Stale)));
        drop(state);
        fs::remove_dir_all(base).unwrap();
    }
}
