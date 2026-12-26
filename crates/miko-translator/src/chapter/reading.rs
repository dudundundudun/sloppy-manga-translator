//! Extractive scene index over an already restricted, ordered projection.
//! A leaf is a page or a bounded part of one. Summaries are actual excerpts,
//! never new facts inferred from a neighbouring page or the translation prepass.
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

const FANOUT: usize = 8;
const MAX_EVENTS: usize = 8192;
const EXCERPT: usize = 320;

pub struct Scene<'a> {
    pub page: usize,
    pub revision: u64,
    pub fingerprint: &'a str,
    pub lines: Vec<Dialogue<'a>>,
}
pub struct Dialogue<'a> {
    pub block: i64,
    pub original: &'a str,
    pub translation: &'a str,
    pub checked: bool,
}

#[derive(Serialize, Debug)]
pub struct Evidence {
    pub page: usize,
    pub block: i64,
    pub part: usize,
    pub kind: &'static str,
    pub text: String,
    pub checked: bool,
}
type Event = Arc<Evidence>;
type Key = [u8; 32];

struct Summary {
    digest: Key,
    excerpts: Vec<Event>,
}
struct Window {
    events: Vec<Event>,
    summary: Arc<Summary>,
}
pub struct Index {
    windows: Vec<Window>,
    nodes: HashMap<Key, Arc<Summary>>,
    root: Option<Arc<Summary>>,
    pub rebuilt: usize,
}
impl Index {
    pub fn windows(&self) -> usize {
        self.windows.len()
    }
    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }
    fn summarize(&mut self, old: Option<&Self>, digest: Key, events: &[Event]) -> Arc<Summary> {
        let node = if let Some(reused) = old.and_then(|i| i.nodes.get(&digest)) {
            reused.clone()
        } else {
            self.rebuilt += 1;
            let len = events.len();
            let excerpts = if len <= 4 {
                events.to_vec()
            } else {
                [0, len / 3, 2 * len / 3, len - 1]
                    .map(|i| events[i].clone())
                    .to_vec()
            };
            Arc::new(Summary { digest, excerpts })
        };
        self.nodes.insert(digest, node.clone());
        node
    }
    pub fn build(scenes: &[Scene<'_>], context: u32, old: Option<&Self>) -> Option<Self> {
        let max = (context as usize / 2).clamp(512, 2048);
        let mut index = Self {
            windows: vec![],
            nodes: HashMap::new(),
            root: None,
            rebuilt: 0,
        };
        let mut previous: Vec<Event> = Vec::new();
        let mut count = 0;
        for scene in scenes {
            let mut groups = Vec::new();
            let mut group = Vec::new();
            let mut used = 0;
            for line in &scene.lines {
                for (kind, mut text) in [("translation", line.translation), ("ocr", line.original)]
                {
                    if kind == "ocr" && text == line.translation {
                        continue;
                    }
                    let mut part = 0;
                    while !text.is_empty() {
                        count += 1;
                        if count > MAX_EVENTS {
                            return None;
                        }
                        let mut end = text.len().min(EXCERPT);
                        while !text.is_char_boundary(end) {
                            end -= 1
                        }
                        if used + end + 64 > max && !group.is_empty() {
                            groups.push(std::mem::take(&mut group));
                            used = 0;
                        }
                        group.push(Arc::new(Evidence {
                            page: scene.page,
                            block: line.block,
                            kind,
                            part,
                            text: text[..end].to_owned(),
                            checked: line.checked,
                        }));
                        part += 1;
                        used += end + 64;
                        text = &text[end..];
                    }
                }
            }
            if !group.is_empty() {
                groups.push(group)
            }
            for group in groups {
                // Complete previous scene, or the last complete subdivision of
                // a long page. Each event remains addressable across overlap.
                let mut events = std::mem::take(&mut previous);
                events.extend(group.iter().cloned());
                previous = group;
                let mut hash = Sha256::new();
                hash.update(b"window-v1");
                hash.update(scene.revision.to_le_bytes());
                hash.update(scene.fingerprint.as_bytes());
                for event in &events {
                    serde_json::to_writer(&mut hash, event.as_ref()).ok()?
                }
                let summary = index.summarize(old, hash.finalize().into(), &events);
                index.windows.push(Window { events, summary });
            }
        }
        let mut level: Vec<_> = index.windows.iter().map(|w| w.summary.clone()).collect();
        while level.len() > 1 {
            let mut parents = vec![];
            for children in level.chunks(FANOUT) {
                let mut digest = Sha256::new();
                digest.update(b"summary-v1");
                let mut excerpts = vec![];
                let mut seen = HashSet::new();
                for child in children {
                    digest.update(child.digest);
                    for event in &child.excerpts {
                        if seen.insert(identity(event)) {
                            excerpts.push(event.clone())
                        }
                    }
                }
                parents.push(index.summarize(old, digest.finalize().into(), &excerpts));
            }
            level = parents;
        }
        index.root = level.pop();
        Some(index)
    }

    /// Search every allowed leaf, including ones absent from a parent synopsis.
    /// Keep the chapter overview for broad questions. Never duplicate overlap.
    pub fn select(&self, question: &str, max_bytes: usize) -> Vec<Event> {
        let q = question.to_lowercase();
        let words: Vec<_> = q
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() > 1)
            .take(32)
            .map(|w| w.chars().take(5).collect::<String>())
            .collect();
        let overview: HashSet<_> = self
            .root
            .iter()
            .flat_map(|r| &r.excerpts)
            .map(|e| identity(e))
            .collect();
        let mut seen = HashSet::new();
        let mut scores = Vec::new();
        for window in &self.windows {
            for event in &window.events {
                let key = identity(event);
                if !seen.insert(key) {
                    continue;
                }
                let line = event.text.to_lowercase();
                let hits = words.iter().filter(|w| line.contains(w.as_str())).count();
                let score = hits * 16
                    + usize::from(overview.contains(&key)) * 3
                    + usize::from(event.kind == "translation") * 2
                    + usize::from(event.checked);
                scores.push((score, scores.len(), event.clone()));
            }
        }
        scores.sort_by_key(|(score, ..)| std::cmp::Reverse(*score));
        let mut selected = vec![];
        let mut left = max_bytes;
        for (_, order, event) in scores {
            let cost = serde_json::to_vec(event.as_ref()).map_or(usize::MAX, |v| v.len() + 16);
            if cost <= left {
                left -= cost;
                selected.push((order, event));
                if selected.len() == 48 {
                    break;
                }
            }
        }
        selected.sort_by_key(|(order, _)| *order);
        selected.into_iter().map(|(_, event)| event).collect()
    }
}
fn identity(e: &Evidence) -> (usize, i64, usize, &'static str) {
    (e.page, e.block, e.part, e.kind)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_scenes_long_page_and_incremental_ancestors() {
        let long = "岸辺で".repeat(1800) + "семафор";
        let mut pages: Vec<_> = (1..=80)
            .map(|page| Scene {
                page,
                revision: 1,
                fingerprint: "v1",
                lines: vec![Dialogue {
                    block: 7,
                    original: "",
                    translation: if page == 35 {
                        &long
                    } else {
                        "общая фраза"
                    },
                    checked: false,
                }],
            })
            .collect();
        let a = Index::build(&pages, 2048, None).unwrap();
        assert!(a.windows() > 80 && a.nodes() > a.windows());
        assert!(a.windows.iter().all(|w| w
            .events
            .iter()
            .map(|e| e.text.len() + 64)
            .sum::<usize>()
            <= 2048));
        let found = a.select("Где семафор?", 700);
        assert!(found
            .iter()
            .any(|l| l.page == 35 && l.text.contains("семафор")));
        let many = a.select("общая фраза", 1800);
        let ids: HashSet<_> = many.iter().map(|l| identity(l)).collect();
        assert!(many.len() > 3 && many.len() == ids.len());
        let same = Index::build(&pages, 2048, Some(&a)).unwrap();
        assert_eq!(same.rebuilt, 0);
        pages[55].lines[0].translation = "уникальное событие";
        let changed = Index::build(&pages, 2048, Some(&a)).unwrap();
        assert!(changed.rebuilt >= 3 && changed.rebuilt < changed.nodes() / 2);
        assert!(changed
            .select("уникальное", 512)
            .iter()
            .any(|e| e.page == 56));
    }
}
