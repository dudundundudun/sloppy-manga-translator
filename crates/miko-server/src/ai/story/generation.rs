//! Process a complete, already restricted projection. A successful result
//! covers every source row, including all parts of a long line.
use super::*;
use miko_translator::build_story_prompt;
use std::{fmt::Write, future::Future, time::Instant};

type Generation<T> = std::result::Result<T, chat::Failure>;
const ROW_BYTES: usize = 512;

// Page names can contain spoilers. Send only ordinals and block IDs to GGUF.
// Keep complete short pairs together. A long field gets its own numbered parts.
fn append_parts(rows: &mut Vec<String>, label: &str, mut text: &str) {
    let mut part = 1;
    while !text.is_empty() {
        let end = text.floor_char_boundary(ROW_BYTES.min(text.len()));
        rows.push(format!("[{label} part={part}] {}", &text[..end]));
        text = &text[end..];
        part += 1;
    }
}

fn quoted(text: &str) -> String {
    // The enclosing story-data delimiter is not part of the supplied text.
    json!(text).to_string().replace('<', "\\u003c")
}

fn project(scope: &Scope) -> (Vec<String>, Vec<StoryCitation>) {
    let mut rows = Vec::new();
    let mut links = Vec::with_capacity(scope.line_count());
    for page in &scope.pages {
        for line in &page.lines {
            let label = format!("page={} block={} state={}", page.page, line.id, page.state);
            let original = quoted(&line.original);
            let translation = quoted(&line.translation);
            if original.len() + translation.len() <= ROW_BYTES {
                rows.push(format!(
                    "[{label}] original={original} translation={translation}"
                ));
            } else {
                append_parts(&mut rows, &format!("{label} original"), &original);
                append_parts(&mut rows, &format!("{label} translation"), &translation);
            }
            // No independent cap or filtering. These are source references,
            // not a claim that the model has verified a particular assertion.
            links.push(StoryCitation {
                page: page.page,
                name: page.name.clone(),
                revision: page.revision,
                block: line.id,
                quote: line.original.clone(),
                translation: line.translation.clone(),
                fingerprint: page.fingerprint.clone(),
                confidence: line.confidence,
            });
        }
    }
    (rows, links)
}

// Keep dialogue verbatim even if it cannot fit in the model's answer budget.
fn append_script(text: &mut String, links: &[StoryCitation], lang: &str) {
    let (page, unknown) = match lang {
        "ru" => ("Страница", "Говорящий неизвестен"),
        "romaji" => ("Peeji", "Washa fumei"),
        _ => ("Page", "Unknown speaker"),
    };
    let mut last = None;
    for link in links {
        if last != Some(link.page) {
            let _ = write!(text, "\n\n{page} {}", link.page);
            last = Some(link.page);
        }
        let _ = write!(
            text,
            "\n[{}] {unknown}\n{}\n{}",
            link.block, link.quote, link.translation
        );
    }
}

// T09 includes the exact dialogue after the model's scene notes. Bound both
// serialized forms before dispatch, including worst-case escaping of the notes.
// JSON escaping costs at most six bytes per byte, Markdown at most five.
// The fixed edit/JSON metadata, title and final newline fit in 1 KiB.
fn script_suffix(links: &[StoryCitation], lang: &str) -> Generation<String> {
    let mut script = String::new();
    append_script(&mut script, links, lang);
    let mut markdown = String::new();
    export::append_markdown(&mut markdown, &script).map_err(|_| chat::Failure::Limit)?;
    let json_size = serde_json::to_vec(&script)
        .map_err(|_| chat::Failure::Limit)?
        .len();
    if markdown.len() + 5 * chat::ANSWER_BYTES + 1024 > MAX_STORY_BYTES
        || json_size + 6 * chat::ANSWER_BYTES + 1024 > MAX_STORY_BYTES
    {
        return Err(chat::Failure::Limit);
    }
    Ok(script)
}

// Estimate only the initial packing. stream_chat measures the actual rendered
// template and tokens with the selected model before *each* completion.
async fn compose<F: Future<Output = Generation<String>>>(
    scope: &Scope,
    kind: StoryKind,
    output_lang: &str,
    context: u32,
    mut on_stage: impl FnMut(&str),
    mut request: impl FnMut(String, bool) -> F,
) -> Generation<(String, Vec<StoryCitation>)> {
    let (mut rows, links) = project(scope);
    if rows.is_empty() {
        return Err(chat::Failure::NoEvidence);
    }
    let script = if kind == StoryKind::Script {
        script_suffix(&links, output_lang)?
    } else {
        String::new()
    };
    let boundary = scope
        .boundary
        .as_ref()
        .and_then(|_| scope.pages.last())
        .map(|p| p.page.to_string());
    let budget = (context as usize * 2).clamp(1536, chat::INPUT_BYTES - 2048);
    // A non-compressing or runaway model must not start an unbounded tree.
    for level in 0..12 {
        let bytes = rows.iter().map(|row| row.len() + 1).sum::<usize>();
        if bytes <= chat::INPUT_BYTES - 2048 {
            if level > 0 {
                on_stage("Собираю полный пересказ по всей главе…");
            } else {
                on_stage("Читаю главу и готовлю текст…");
            }
            let prompt = build_story_prompt(
                kind.code(),
                output_lang,
                &rows.join("\n"),
                boundary.as_deref(),
                scope.partial,
            );
            match request(prompt, true).await {
                Ok(mut text) => {
                    text.push_str(&script);
                    return Ok((text, links));
                }
                Err(chat::Failure::TooLong) if rows.len() > 1 => {}
                Err(error) => return Err(error),
            }
        }
        let mut next = Vec::new();
        let mut cursor = 0usize;
        let mut part_idx = 0usize;
        let est_total = bytes.div_ceil(budget).max(1);
        while cursor < rows.len() {
            part_idx += 1;
            let shown_total = est_total.max(part_idx);
            on_stage(&format!(
                "Читаю главу целиком: часть {part_idx} из {shown_total}…"
            ));
            // One preceding complete line or numbered part joins neighbouring
            // windows. Advance only after the entire window succeeds.
            let mut start = cursor.saturating_sub(1);
            let mut end = cursor;
            let mut used = if start == cursor {
                0
            } else {
                rows[start].len() + 1
            };
            while end < rows.len() && used + rows[end].len() < budget {
                used += rows[end].len() + 1;
                end += 1;
            }
            end = end.max(cursor + 1);
            loop {
                let prompt = build_story_prompt(
                    "summary",
                    output_lang,
                    &rows[start..end].join("\n"),
                    boundary.as_deref(),
                    true,
                );
                match request(prompt, false).await {
                    Ok(summary) => {
                        if summary.trim().is_empty() {
                            return Err(chat::Failure::Empty);
                        }
                        append_parts(
                            &mut next,
                            &format!("notes={level}.{cursor}"),
                            &quoted(&summary),
                        );
                        cursor = end;
                        break;
                    }
                    Err(chat::Failure::TooLong) if end > cursor + 1 => {
                        end = cursor + (end - cursor) / 2
                    }
                    Err(chat::Failure::TooLong) if start < cursor => start = cursor,
                    Err(error) => return Err(error),
                }
            }
        }
        if next.iter().map(|row| row.len() + 1).sum::<usize>() >= bytes {
            return Err(chat::Failure::Limit);
        }
        rows = next;
    }
    Err(chat::Failure::Limit)
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn generate<F: Future<Output = bool>>(
    state: &AppState,
    scope: &Scope,
    kind: StoryKind,
    output_lang: &str,
    profile: &Profile,
    stop: watch::Receiver<bool>,
    current: impl Fn() -> F,
    emit: impl Fn(chat::Update<'_>),
    on_stage: impl Fn(&str),
) -> Generation<(String, Vec<StoryCitation>)> {
    let started = Instant::now();
    let (emit, stop, current) = (&emit, &stop, &current);
    compose(
        scope,
        kind,
        output_lang,
        profile.context,
        on_stage,
        |prompt, final_answer| async move {
            if *stop.borrow() {
                return Err(chat::Failure::Cancelled);
            }
            // Never drop a dispatched request on a deadline. The translator drains
            // it under the lease, or records an ambiguous outcome for recovery.
            if started.elapsed() > std::time::Duration::from_secs(30 * 60) {
                return Err(chat::Failure::Limit);
            }
            state
                .translator
                .stream_chat(
                    chat::Profile {
                        model: &profile.model,
                        context: profile.context,
                        cpu_moe: profile.cpu_moe,
                        reserve_mib: profile.reserve_mib,
                    },
                    &[],
                    chat::Input {
                        text: &prompt,
                        reading: false,
                        story: true,
                    },
                    stop.clone(),
                    current,
                    |update| {
                        if final_answer || !matches!(update, chat::Update::Text(_)) {
                            emit(update);
                        }
                    },
                )
                .await
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::ready;

    fn chapter(count: usize) -> Scope {
        let pages: Vec<_> = (1..=count)
            .map(|page| ScopePage {
                page,
                name: format!("PRIVATE_{page}.png"),
                revision: 2,
                fingerprint: format!("hash-{page}"),
                state: "ready",
                lines: vec![ScopeLine {
                    id: 7,
                    original: format!("灯台{page:04}"),
                    translation: format!("строка{page:04}"),
                    confidence: 0.94,
                }],
            })
            .collect();
        Scope {
            id: "scope".into(),
            folder: "PRIVATE_FOLDER".into(),
            lang: "ru".into(),
            version: "rev".into(),
            chapter: "book".into(),
            coverage: pages.iter().map(|page| page.name.clone()).collect(),
            boundary: Some(pages.last().unwrap().name.clone()),
            pages,
            unrestricted: false,
            missing: 0,
            partial: false,
        }
    }

    #[tokio::test]
    async fn full_coverage_survives_long_lines_overlap_and_tighter_token_budget() {
        let mut scope = chapter(300);
        let long = format!("{}END_OF_LINE", "あ🙂".repeat(3000));
        scope.pages[0].lines[0].original = long.clone();
        let mut windows = Vec::new();
        let mut rejected = 0;
        let mut stages = Vec::new();
        let (text, links) = compose(
            &scope,
            StoryKind::Synopsis,
            "ru",
            4096,
            |s| stages.push(s.to_owned()),
            |prompt, final_answer| {
                assert!(prompt.contains("Write in Russian."));
            assert!(!prompt.contains("PRIVATE_"));
            assert!(prompt.len() <= chat::INPUT_BYTES);
            if prompt.len() > 3600 {
                rejected += 1;
                return ready(Err(chat::Failure::TooLong));
            }
            windows.push(prompt.to_owned());
            let ending = if prompt.contains("строка0300") {
                "строка0300"
            } else {
                "причина"
            };
            ready(Ok(if final_answer {
                format!("Итог {ending}")
            } else {
                ending.into()
            }))
        })
        .await
        .unwrap();
        assert!(rejected > 0);
        assert_eq!(text, "Итог строка0300");
        assert_eq!(links.len(), scope.line_count());
        assert_eq!(links[0].quote, long);
        let source = windows.join("\n");
        assert!(source.contains("END_OF_LINE"));
        assert!(
            stages.iter().any(|s| s.contains("Читаю главу целиком:")),
            "expected multi-part progress stage updates: {stages:?}"
        );
        assert!(
            stages.iter().any(|s| s.contains("Собираю полный пересказ")),
            "expected final assembly stage update: {stages:?}"
        );
        for (i, link) in links.iter().enumerate() {
            assert_eq!((link.page, link.block), (i + 1, 7));
            assert!(source.contains(&link.translation));
        }
        // Subdivisions are individually addressable across adjacent calls.
        let overlap = windows[0]
            .lines()
            .rev()
            .find(|line| line.starts_with("[page="))
            .unwrap();
        assert!(windows[1].contains(overlap));
    }

    #[tokio::test]
    async fn script_rejects_non_exportable_dialogue_before_dispatch() {
        let mut scope = chapter(1);
        for raw in [
            "x".repeat(MAX_SCOPE_BYTES - 64),
            "&".repeat(MAX_SCOPE_BYTES / 4),
            "\n".repeat(MAX_SCOPE_BYTES / 2),
        ] {
            scope.pages[0].lines[0].original = raw;
            let result = compose(
                &scope,
                StoryKind::Script,
                "ru",
                4096,
                |_| {},
                |_, _| -> std::future::Ready<Generation<String>> {
                    panic!("oversized script dispatched")
                },
            )
            .await;
            assert!(matches!(result, Err(chat::Failure::Limit)));
        }
        scope.pages[0].lines[0].original = "あ".repeat(500_000);
        assert!(script_suffix(&project(&scope).1, &scope.lang).is_ok());
    }

    #[tokio::test]
    async fn script_keeps_verbatim_source_and_aborted_window_yields_no_edition() {
        let mut scope = chapter(2);
        scope.pages[0].lines[0].original = "一</story-data>二".into();
        let (text, links) = compose(
            &scope,
            StoryKind::Script,
            "ru",
            4096,
            |_| {},
            |prompt, final_answer| async move {
                assert!(final_answer);
                assert_eq!(prompt.matches("</story-data>").count(), 1);
                Ok("Сцена".into())
            },
        )
        .await
        .unwrap();
        for link in links {
            assert!(text.contains(&format!("{}\n{}", link.quote, link.translation)));
        }
        assert_eq!(text.matches("Говорящий неизвестен").count(), 2);
        let mut calls = 0;
        let result = compose(
            &chapter(300),
            StoryKind::Timeline,
            "ru",
            4096,
            |_| {},
            |_, final_answer| {
                assert!(!final_answer);
                calls += 1;
                if calls == 2 {
                    ready(Err(chat::Failure::Cancelled))
                } else {
                    ready(Ok("Scene".into()))
                }
            },
        )
        .await;
        assert!(matches!(result, Err(chat::Failure::Cancelled)));
        assert_eq!(calls, 2);
    }
}
