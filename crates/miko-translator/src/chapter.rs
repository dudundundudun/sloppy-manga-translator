pub mod reading;

use crate::canon::{is_explicit_nsfw_line, match_canon, CanonDb};
use crate::jmnedict::builtin_jmnedict_db;
use crate::names::{
    extract_chapter_character_profiles, extract_katakana_name_candidates,
    infer_fandom_series_from_candidates, match_fandom_series, resolve_name_lock, FandomDb,
};
use miko_core::{GlossaryEntry, TextBlock};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChapterAnalysis {
    pub series_hint: Option<String>,
    pub matched_fandom_id: Option<String>,
    pub name_lock: Vec<GlossaryEntry>,
    #[serde(default)]
    pub character_profiles: Vec<String>,
    pub canon_hit_ids: Vec<String>,
    pub nsfw_line_ratio: f32,
    pub nsfw_explicit_lines: usize,
    pub repeated_lines: Vec<(String, usize)>,
    pub total_lines: usize,
}

impl ChapterAnalysis {
    /// Выполняет мгновенный локальный анализ всех распознанных блоков главы без вызова LLM (< 5 мс).
    pub fn build(
        blocks: &[TextBlock],
        series_hint: Option<&str>,
        canon: &CanonDb,
        fandom: &FandomDb,
    ) -> Self {
        Self::build_with_options(blocks, series_hint, canon, fandom, true)
    }

    /// Локальный анализ главы с явным управлением офлайн-подсказками фамилий и топонимов `JMnedict`.
    pub fn build_with_options(
        blocks: &[TextBlock],
        series_hint: Option<&str>,
        canon: &CanonDb,
        fandom: &FandomDb,
        jmnedict_enabled: bool,
    ) -> Self {
        let lines: Vec<String> = blocks
            .iter()
            .filter(|b| !b.is_deleted && !b.original_text.trim().is_empty())
            .map(|b| b.original_text.trim().to_string())
            .collect();
        let total_lines = lines.len();
        let joined_chapter = lines.join("\n");

        let cands = extract_katakana_name_candidates(&lines);
        let matched_series = match_fandom_series(fandom, series_hint)
            .or_else(|| infer_fandom_series_from_candidates(fandom, &cands));

        let mut name_lock = resolve_name_lock(&cands, series_hint, fandom, &[]);

        // Подхватываем кандзи-имена из распознанного фандома, если они реально встретились в тексте главы
        if let Some(series) = matched_series {
            let mut existing_srcs: HashSet<String> =
                name_lock.iter().map(|g| g.src.clone()).collect();
            let mut kanji_names: Vec<(&String, &String)> = series.names.iter().collect();
            kanji_names.sort_by(|(a, _), (b, _)| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            for (jp_name, en_name) in kanji_names {
                if !existing_srcs.contains(jp_name.as_str())
                    && joined_chapter.contains(jp_name.as_str())
                {
                    existing_srcs.insert(jp_name.clone());
                    name_lock.push(GlossaryEntry {
                        src: jp_name.clone(),
                        dst: en_name.clone(),
                        note: format!("auto-lock:fandom:{}", series.id),
                    });
                }
            }
            // Оставляем в `name_lock` главы только те фандом-термины, которые реально есть на страницах главы
            if !lines.is_empty() {
                name_lock.retain(|g| {
                    !g.note.starts_with("auto-lock:fandom-term:")
                        || joined_chapter.contains(g.src.as_str())
                });
            }
        }

        let (intro_locks, character_profiles) = extract_chapter_character_profiles(&lines, &[]);
        if !intro_locks.is_empty() {
            let mut existing_srcs: HashSet<String> =
                name_lock.iter().map(|g| g.src.clone()).collect();
            for entry in intro_locks {
                if existing_srcs.insert(entry.src.clone()) {
                    name_lock.push(entry);
                }
            }
        }

        // A printed reading takes precedence over an inferred dictionary reading.
        // Conflicting readings remain visible for manual review instead of voting.
        let mut readings = std::collections::BTreeMap::<&str, HashSet<&str>>::new();
        for b in blocks.iter().filter(|b| !b.is_deleted) {
            if let Some([src, kana]) = &b.furigana {
                if b.original_text.starts_with(src) && !src.is_empty() {
                    readings.entry(src).or_default().insert(kana);
                }
            }
        }
        let mut ambiguous = HashSet::new();
        for (src, variants) in readings {
            if variants.len() != 1 {
                ambiguous.insert(src);
                name_lock.retain(|g| g.src != src);
                continue;
            }
            let kana = variants.into_iter().next().unwrap();
            let mut dst = crate::kana_to_romaji(kana);
            if !(2..=24).contains(&dst.len()) || !dst.bytes().all(|c| c.is_ascii_alphabetic()) {
                continue;
            }
            dst[..1].make_ascii_uppercase();
            name_lock.retain(|g| g.src != src);
            name_lock.push(GlossaryEntry {
                src: src.into(),
                note: format!("auto-lock:furigana={kana};romaji={dst}"),
                dst,
            });
        }

        if jmnedict_enabled && !lines.is_empty() {
            let jm_locks = builtin_jmnedict_db().extract_name_locks(&lines, &name_lock);
            if !jm_locks.is_empty() {
                let mut existing_srcs: HashSet<String> =
                    name_lock.iter().map(|g| g.src.clone()).collect();
                for entry in jm_locks {
                    if !ambiguous.contains(entry.src.as_str())
                        && existing_srcs.insert(entry.src.clone())
                    {
                        name_lock.push(entry);
                    }
                }
            }
        }

        name_lock.sort_by_key(|g| std::cmp::Reverse(g.src.len()));
        let hits = match_canon(canon, &lines);
        let canon_hit_ids: Vec<String> = hits.iter().map(|h| h.id.clone()).collect();

        let mut nsfw_explicit_lines = 0usize;
        for line in &lines {
            if is_explicit_nsfw_line(canon, line) {
                nsfw_explicit_lines += 1;
            }
        }
        let nsfw_line_ratio = if total_lines > 0 {
            (nsfw_explicit_lines as f32) / (total_lines as f32)
        } else {
            0.0
        };

        let mut freq: HashMap<String, usize> = HashMap::new();
        for line in &lines {
            if line.chars().count() >= 2 {
                *freq.entry(line.clone()).or_insert(0) += 1;
            }
        }
        let mut repeated_lines: Vec<(String, usize)> =
            freq.into_iter().filter(|(_, c)| *c >= 2).collect();
        repeated_lines.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        Self {
            series_hint: series_hint
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            matched_fandom_id: matched_series.map(|s| s.id.clone()),
            name_lock,
            character_profiles,
            canon_hit_ids,
            nsfw_line_ratio,
            nsfw_explicit_lines,
            repeated_lines,
            total_lines,
        }
    }

    /// Возвращает краткую сводку главы (`<= 600` символов) для системного промпта.
    pub fn chapter_brief(&self, max_chars: usize) -> String {
        self.chapter_brief_with_name_lock(max_chars, true)
    }

    /// Возвращает краткую сводку главы (`<= 600` символов) с явным управлением Name Lock.
    /// При `include_name_lock == false` автоматически закреплённые имена и профили героев
    /// исключаются из сводки, чтобы итоговый промпт точно соответствовал отключённому Name Lock.
    pub fn chapter_brief_with_name_lock(
        &self,
        max_chars: usize,
        include_name_lock: bool,
    ) -> String {
        let cap = max_chars.min(600);
        if cap == 0 {
            return String::new();
        }
        let is_heavy_nsfw = self.nsfw_line_ratio >= 0.12 || self.nsfw_explicit_lines >= 8;
        let char_names: Vec<&GlossaryEntry> = if include_name_lock {
            self.name_lock
                .iter()
                .filter(|g| !g.note.starts_with("auto-lock:fandom-term:"))
                .take(10)
                .collect()
        } else {
            Vec::new()
        };
        let profiles: &[String] = if include_name_lock {
            &self.character_profiles
        } else {
            &[]
        };

        if self.series_hint.is_none()
            && char_names.is_empty()
            && profiles.is_empty()
            && !is_heavy_nsfw
        {
            return String::new();
        }

        let mut parts = Vec::new();
        let mut head = String::from("CHAPTER BRIEF: ");
        match (&self.series_hint, is_heavy_nsfw) {
            (Some(h), true) => {
                head.push_str(&format!(
                    "parody/series \"{h}\"; explicit adult content throughout."
                ));
            }
            (Some(h), false) => {
                head.push_str(&format!("series/title \"{h}\"."));
            }
            (None, true) => {
                head.push_str("explicit adult manga chapter throughout.");
            }
            (None, false) => {
                head.push_str("recurring character names locked across the chapter.");
            }
        }
        parts.push(head);

        if !profiles.is_empty() {
            parts.push(format!("Characters: {}.", profiles.join(", ")));
        }

        if !char_names.is_empty() {
            let pairs: Vec<String> = char_names
                .iter()
                .map(|g| format!("{}={}", g.src, g.dst))
                .collect();
            parts.push(format!("Locked names: {}.", pairs.join(", ")));
        }

        let full = parts.join("\n");
        if full.chars().count() <= cap {
            full
        } else {
            let mut truncated: String = full.chars().take(cap.saturating_sub(1)).collect();
            truncated.push('…');
            truncated
        }
    }
}

/// Уведомление об одноимённых персонажах или конфликтующих чтениях/переводах имени,
/// требующее явного уточнения пользователем перед массовым применением.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AmbiguousNameNotice {
    pub kind: String,
    pub name: String,
    pub candidates: Vec<String>,
    pub reason: String,
}

/// Выявляет неоднозначности имён в глоссарии и блоках главы:
/// 1) разные персонажи / исходные записи с одинаковым целевым именем (`dst`);
/// 2) одна исходная запись (`src`) с разными переводами (`dst`);
/// 3) противоречивые фуриганы на одно и то же имя в блоках главы.
pub fn detect_ambiguous_names(
    glossary: &[GlossaryEntry],
    blocks: &[TextBlock],
) -> Vec<AmbiguousNameNotice> {
    let mut notices = Vec::new();
    let mut by_src: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    let mut by_dst: std::collections::BTreeMap<String, (String, Vec<String>)> =
        std::collections::BTreeMap::new();

    for entry in glossary {
        let src = entry.src.trim();
        let dst = entry.dst.trim();
        if src.is_empty() || dst.is_empty() {
            continue;
        }
        let dsts = by_src.entry(src.to_string()).or_default();
        if !dsts.iter().any(|d| d.eq_ignore_ascii_case(dst)) {
            dsts.push(dst.to_string());
        }
        let key = dst.to_ascii_lowercase();
        let entry_label = if entry.note.trim().is_empty() {
            src.to_string()
        } else {
            format!("{src} ({})", entry.note.trim())
        };
        let slot = by_dst
            .entry(key)
            .or_insert_with(|| (dst.to_string(), Vec::new()));
        if !slot.1.iter().any(|existing| existing == &entry_label) {
            slot.1.push(entry_label);
        }
    }

    for (src, dsts) in by_src {
        if dsts.len() > 1 {
            notices.push(AmbiguousNameNotice {
                kind: "conflicting_translation".to_string(),
                name: src,
                candidates: dsts,
                reason: "Для одного термина заданы разные варианты перевода. Уточните выбор."
                    .to_string(),
            });
        }
    }

    for (_key, (display_name, srcs)) in by_dst {
        if srcs.len() > 1 {
            notices.push(AmbiguousNameNotice {
                kind: "homonym_character".to_string(),
                name: display_name,
                candidates: srcs,
                reason: "Разные исходные записи или персонажи используют одно и то же имя. Уточните перед заменой."
                    .to_string(),
            });
        }
    }

    let mut furigana_map: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for b in blocks.iter().filter(|b| !b.is_deleted) {
        if let Some([src, kana]) = &b.furigana {
            let s = src.trim();
            let k = kana.trim();
            if !s.is_empty() && !k.is_empty() {
                let readings = furigana_map.entry(s.to_string()).or_default();
                if !readings.iter().any(|r| r == k) {
                    readings.push(k.to_string());
                }
            }
        }
    }
    for (src, readings) in furigana_map {
        if readings.len() > 1 {
            notices.push(AmbiguousNameNotice {
                kind: "conflicting_reading".to_string(),
                name: src,
                candidates: readings,
                reason: "В главе встречаются противоречивые чтения фуриганы для одного имени."
                    .to_string(),
            });
        }
    }

    notices
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{builtin_canon_en, builtin_fandom_db};

    #[test]
    fn chapter_analysis_builds_local_character_passport_for_original_manga() {
        let blocks = vec![
            TextBlock {
                original_text: "ボクは堀田キュウジ C学Ⅱ年".to_string(),
                ..Default::default()
            },
            TextBlock {
                original_text: "小村ハナ(14) 同い年のいとこ".to_string(),
                ..Default::default()
            },
            TextBlock {
                original_text: "小村ユキエ(38) 叔母".to_string(),
                ..Default::default()
            },
            TextBlock {
                original_text: "サンスケさんありがとう".to_string(),
                ..Default::default()
            },
            TextBlock {
                original_text: "サンスケさんは優しいな".to_string(),
                ..Default::default()
            },
        ];

        let analysis =
            ChapterAnalysis::build(&blocks, None, builtin_canon_en(), builtin_fandom_db());
        assert!(analysis
            .character_profiles
            .iter()
            .any(|p| p == "ハナ=Hana (14)"));
        assert!(analysis
            .character_profiles
            .iter()
            .any(|p| p == "ユキエ=Yukie (38, female)"));
        assert!(analysis
            .character_profiles
            .iter()
            .any(|p| p == "キュウジ=Kyuji (male)"));
        assert!(analysis
            .name_lock
            .iter()
            .any(|g| g.src == "サンスケ" && g.dst == "Sansuke"));
        assert!(analysis
            .name_lock
            .iter()
            .all(|g| g.note.starts_with("auto-lock")));

        let brief = analysis.chapter_brief(600);
        assert!(brief.contains("Characters:"));
        assert!(brief.contains("ハナ=Hana (14)"));
        assert!(brief.contains("Locked names:"));
        assert!(brief.chars().count() <= 600);

        let brief_no_lock = analysis.chapter_brief_with_name_lock(600, false);
        assert!(!brief_no_lock.contains("Locked names:"));
        assert!(!brief_no_lock.contains("Characters:"));
        assert!(!brief_no_lock.contains("Sansuke"));
    }

    #[test]
    fn detect_ambiguous_names_catches_homonyms_conflicts_and_furigana() {
        let glossary = vec![
            GlossaryEntry {
                src: "凛".into(),
                dst: "Рин".into(),
                note: "старшая сестра".into(),
            },
            GlossaryEntry {
                src: "鈴".into(),
                dst: "Рин".into(),
                note: "одноклассница".into(),
            },
            GlossaryEntry {
                src: "桜".into(),
                dst: "Сакура".into(),
                note: String::new(),
            },
            GlossaryEntry {
                src: "桜".into(),
                dst: "Сакура-тян".into(),
                note: String::new(),
            },
        ];
        let blocks = vec![
            TextBlock {
                original_text: "懐宝".into(),
                furigana: Some(["懐宝".into(), "なほ".into()]),
                ..Default::default()
            },
            TextBlock {
                original_text: "懐宝".into(),
                furigana: Some(["懐宝".into(), "かいほ".into()]),
                ..Default::default()
            },
        ];
        let notices = detect_ambiguous_names(&glossary, &blocks);
        assert!(notices
            .iter()
            .any(|n| n.kind == "homonym_character" && n.name == "Рин"));
        assert!(notices
            .iter()
            .any(|n| n.kind == "conflicting_translation" && n.name == "桜"));
        assert!(notices
            .iter()
            .any(|n| n.kind == "conflicting_reading" && n.name == "懐宝"));
    }
}

#[cfg(test)]
mod ruby_tests {
    use super::*;
    #[test]
    fn printed_reading_precedes_shorter_variant() {
        let block = |name: &str, kana: &str| TextBlock {
            original_text: format!("{name}!?"),
            furigana: Some([name.into(), kana.into()]),
            ..Default::default()
        };
        let mut page = vec![
            block("懐宝", "なほ"),
            block("愛懐宝", "おなほ"),
            block("愛凛愛", "ありあ"),
        ];
        let analyze = |p: &[TextBlock]| {
            ChapterAnalysis::build_with_options(
                p,
                None,
                crate::builtin_canon_en(),
                crate::builtin_fandom_db(),
                false,
            )
            .name_lock
        };
        let locks = analyze(&page);
        for (src, dst) in [("懐宝", "Naho"), ("愛懐宝", "Onaho"), ("愛凛愛", "Aria")] {
            let terms = crate::filter_matching_glossary(&locks, &[src.into()]);
            assert_eq!(terms.len(), 1);
            assert_eq!(terms[0].dst, dst);
        }
        assert_eq!(
            crate::filter_matching_glossary(&locks, &["懐宝、愛懐宝".into()]).len(),
            2
        );
        page.push(block("懐宝", "かいほ"));
        assert!(!analyze(&page).iter().any(|g| g.src == "懐宝"));
    }
}
