use miko_core::GlossaryEntry;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

const BUILTIN_FAST_DICT_JSON: &str = include_str!("../assets/fast_dict.json");

#[derive(Debug, Clone, Deserialize)]
struct RawFastDict {
    version: String,
    #[serde(default)]
    phrases: Vec<RawPhraseEntry>,
    #[serde(default)]
    sfx: Vec<RawSfxEntry>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawPhraseEntry {
    jp: Vec<String>,
    en: String,
    #[serde(default)]
    ru: String,
    #[serde(default)]
    q_only: bool,
    #[serde(default)]
    exact_no_q: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSfxEntry {
    jp: Vec<String>,
    en: String,
    #[serde(default)]
    ru: String,
    #[serde(default)]
    sfx_only: bool,
}

#[derive(Debug, Clone)]
struct PhraseRule {
    en: String,
    ru: String,
    q_only: bool,
    exact_no_q: bool,
}

#[derive(Debug, Clone)]
struct SfxRule {
    en: String,
    ru: String,
    sfx_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastMatchKind {
    Phrase,
    Sfx,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FastMatch {
    pub text: String,
    pub kind: FastMatchKind,
}

#[derive(Debug, Clone, Serialize)]
pub struct FastDictStats {
    pub version: String,
    pub phrase_keys: usize,
    pub sfx_keys: usize,
}

pub struct FastDict {
    version: String,
    phrases: HashMap<String, Vec<PhraseRule>>,
    sfx: HashMap<String, SfxRule>,
}

fn hira_to_kata(s: &str) -> String {
    s.chars()
        .map(|ch| {
            let cp = ch as u32;
            if (0x3041..=0x3096).contains(&cp) {
                char::from_u32(cp + 0x60).unwrap_or(ch)
            } else {
                ch
            }
        })
        .collect()
}

fn is_pure_katakana_word(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|c| ('\u{30A1}'..='\u{30FA}').contains(&c) || matches!(c, 'ー' | 'ッ'))
}

fn strip_enclosing_quotes(s: &str) -> &str {
    let mut cur = s.trim();
    loop {
        let next = cur
            .strip_prefix('「')
            .and_then(|x| x.strip_suffix('」'))
            .or_else(|| cur.strip_prefix('『').and_then(|x| x.strip_suffix('』')))
            .or_else(|| cur.strip_prefix('（').and_then(|x| x.strip_suffix('）')))
            .or_else(|| cur.strip_prefix('(').and_then(|x| x.strip_suffix(')')))
            .map(str::trim);
        match next {
            Some(inner) if !inner.is_empty() => cur = inner,
            _ => break,
        }
    }
    cur
}

fn is_trailing_punct(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '!' | '！'
                | '?'
                | '？'
                | '⁉'
                | '⁈'
                | '…'
                | '‥'
                | '.'
                | '。'
                | '、'
                | ','
                | '・'
                | '~'
                | '〜'
                | '～'
                | '♡'
                | '♥'
                | '♪'
                | '—'
                | '―'
                | '-'
        )
}

#[derive(Debug, Default)]
struct PunctProfile {
    has_q: bool,
    has_excl: bool,
    double_excl: bool,
    has_ellipsis: bool,
    has_heart: bool,
}

fn extract_punct_profile(tail: &str) -> PunctProfile {
    let mut prof = PunctProfile::default();
    let mut excl_cnt = 0usize;
    let mut dot_cnt = 0usize;
    for ch in tail.chars() {
        match ch {
            '?' | '？' => prof.has_q = true,
            '!' | '！' => {
                prof.has_excl = true;
                excl_cnt += 1;
            }
            '⁉' | '⁈' => {
                prof.has_q = true;
                prof.has_excl = true;
                excl_cnt += 1;
            }
            '…' | '‥' => prof.has_ellipsis = true,
            '.' | '。' => dot_cnt += 1,
            '♡' | '♥' => prof.has_heart = true,
            _ => {}
        }
    }
    if excl_cnt >= 2 {
        prof.double_excl = true;
    }
    if dot_cnt >= 2 {
        prof.has_ellipsis = true;
    }
    prof
}

fn apply_punctuation(base: &str, core: &str, punct: &PunctProfile) -> String {
    let mut out = base.trim().to_string();
    let already_punct = out.ends_with('?')
        || out.ends_with('!')
        || out.ends_with('.')
        || out.ends_with('—')
        || out.ends_with('…');
    if !already_punct {
        if punct.has_q && punct.has_excl {
            out.push_str("?!");
        } else if punct.has_q {
            out.push('?');
        } else if punct.double_excl {
            out.push_str("!!");
        } else if punct.has_excl {
            out.push('!');
        } else if punct.has_ellipsis || core.ends_with('っ') || core.ends_with('ッ') {
            out.push_str("...");
        } else {
            out.push('.');
        }
    }
    if punct.has_heart {
        out.push_str(" ♥");
    }
    out
}

impl FastDict {
    fn from_json(raw_json: &str) -> Self {
        let parsed: RawFastDict =
            serde_json::from_str(raw_json).expect("valid builtin fast_dict.json");
        let mut phrases: HashMap<String, Vec<PhraseRule>> = HashMap::new();
        for p in parsed.phrases {
            let rule = PhraseRule {
                en: p.en.trim().to_string(),
                ru: p.ru.trim().to_string(),
                q_only: p.q_only,
                exact_no_q: p.exact_no_q,
            };
            for jp in p.jp {
                let key = jp.trim().to_string();
                if !key.is_empty() {
                    phrases.entry(key).or_default().push(rule.clone());
                }
            }
        }
        let mut sfx: HashMap<String, SfxRule> = HashMap::new();
        for s in parsed.sfx {
            let rule = SfxRule {
                en: s.en.trim().to_string(),
                ru: s.ru.trim().to_string(),
                sfx_only: s.sfx_only,
            };
            for jp in s.jp {
                let key = hira_to_kata(jp.trim());
                if !key.is_empty() {
                    sfx.entry(key).or_insert_with(|| rule.clone());
                }
            }
        }
        Self {
            version: parsed.version,
            phrases,
            sfx,
        }
    }

    pub fn stats(&self) -> FastDictStats {
        FastDictStats {
            version: self.version.clone(),
            phrase_keys: self.phrases.len(),
            sfx_keys: self.sfx.len(),
        }
    }

    /// Проверяет короткую однозначную манга-фразу или SFX без вызова LLM.
    /// Никогда не перебивает пользовательский глоссарий и не трогает длинные предложения.
    pub fn lookup(
        &self,
        src: &str,
        target_lang: &str,
        is_free_text: bool,
        glossary: &[GlossaryEntry],
    ) -> Option<FastMatch> {
        let lang = target_lang.trim().to_ascii_lowercase();
        if lang != "en" && lang != "ru" {
            return None;
        }
        let trimmed = src.trim();
        if trimmed.is_empty() || trimmed.chars().count() > 20 {
            return None;
        }
        // Пользовательский глоссарий всегда имеет приоритет над быстрым словарём
        if glossary.iter().any(|g| {
            !g.note.starts_with("auto-lock")
                && !g.src.trim().is_empty()
                && trimmed.contains(g.src.trim())
        }) {
            return None;
        }

        let compact: String = strip_enclosing_quotes(trimmed)
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        if compact.is_empty() || compact.chars().count() > 16 {
            return None;
        }

        let core = compact.trim_end_matches(is_trailing_punct);
        if core.is_empty() {
            return None;
        }
        let tail = &compact[core.len()..];
        let punct = extract_punct_profile(tail);

        // 1. Сначала ищем в проверенных коротких фразах (работают в любом облачке)
        let mut phrase_candidates: Vec<&str> = vec![core];
        let stripped_emph = core.trim_end_matches(['っ', 'ッ', 'ー', '〜', '～']);
        if stripped_emph != core && stripped_emph.chars().count() >= 2 {
            phrase_candidates.push(stripped_emph);
        }

        for cand in phrase_candidates {
            if let Some(rules) = self.phrases.get(cand) {
                for rule in rules {
                    if rule.q_only && !punct.has_q {
                        continue;
                    }
                    if rule.exact_no_q && punct.has_q {
                        continue;
                    }
                    let base = if lang == "ru" { &rule.ru } else { &rule.en };
                    if base.is_empty() {
                        continue;
                    }
                    return Some(FastMatch {
                        text: apply_punctuation(base, core, &punct),
                        kind: FastMatchKind::Phrase,
                    });
                }
            }
        }

        // 2. Затем ищем среди звуковых эффектов (SFX / ономатопея)
        let kata = hira_to_kata(core);
        let mut sfx_candidates: Vec<String> = vec![kata.clone()];
        let kata_trimmed = kata.trim_end_matches(['ッ', 'ー']);
        if kata_trimmed != kata && kata_trimmed.chars().count() >= 2 {
            sfx_candidates.push(kata_trimmed.to_string());
        }

        let pure_kata_3 = is_pure_katakana_word(core) && core.chars().count() >= 3;
        for cand in sfx_candidates {
            if let Some(rule) = self.sfx.get(&cand) {
                // Авто-импортированные SFX из JADED применяем только на free_text или чистой катакане ≥ 3 знаков
                if rule.sfx_only && !is_free_text && !pure_kata_3 {
                    continue;
                }
                let base = if lang == "ru" { &rule.ru } else { &rule.en };
                if base.is_empty() {
                    continue;
                }
                let mut out = base.clone();
                if punct.has_excl && !out.ends_with('!') {
                    if let Some(inner) = out.strip_suffix('*') {
                        out = format!("{inner}!*");
                    } else {
                        out.push('!');
                    }
                }
                return Some(FastMatch {
                    text: out,
                    kind: FastMatchKind::Sfx,
                });
            }
        }

        None
    }
}

pub fn builtin_fast_dict() -> &'static FastDict {
    static DB: OnceLock<FastDict> = OnceLock::new();
    DB.get_or_init(|| FastDict::from_json(BUILTIN_FAST_DICT_JSON))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_dict_translates_short_phrases_and_sfx_with_punctuation() {
        let db = builtin_fast_dict();
        let st = db.stats();
        assert!(st.phrase_keys >= 250);
        assert!(st.sfx_keys >= 1000);

        let m1 = db.lookup("ちかっ", "en", false, &[]).expect("chikatsu");
        assert_eq!(m1.text, "Too close...");
        assert_eq!(m1.kind, FastMatchKind::Phrase);

        let m2 = db.lookup("えっ！？", "en", false, &[]).expect("eh?!");
        assert_eq!(m2.text, "Huh?!");

        let m3 = db.lookup("待って！", "ru", false, &[]).expect("matte ru");
        assert_eq!(m3.text, "Подожди!");

        let m4 = db.lookup("大丈夫？", "en", false, &[]).expect("daijoubu?");
        assert_eq!(m4.text, "Are you okay?");

        let m5 = db.lookup("大丈夫。", "en", false, &[]).expect("daijoubu.");
        assert_eq!(m5.text, "I'm fine.");

        let m6 = db
            .lookup("ドキドキ", "en", false, &[])
            .expect("dokidoki en");
        assert_eq!(m6.text, "*Ba-dump*");
        assert_eq!(m6.kind, FastMatchKind::Sfx);

        let m7 = db
            .lookup("ドキドキ！", "ru", false, &[])
            .expect("dokidoki ru");
        assert_eq!(m7.text, "*Тук-тук!*");

        // Длинные предложения не должны перехватываться
        assert!(db
            .lookup(
                "あんちゃんはユキエちゃんの甥っ子なんだってな",
                "en",
                false,
                &[]
            )
            .is_none());

        // Пользовательский глоссарий всегда побеждает
        let user_g = vec![GlossaryEntry {
            src: "ちかっ".into(),
            dst: "Way too close!".into(),
            note: String::new(),
        }];
        assert!(db.lookup("ちかっ", "en", false, &user_g).is_none());

        // Контекстно-зависимые いいぞ / いいよ / ううん не перехватываются жёстким словарём
        assert!(db.lookup("いいぞ…", "en", false, &[]).is_none());
        assert!(db.lookup("いいよ…", "en", false, &[]).is_none());
        assert!(db.lookup("ううん", "en", false, &[]).is_none());
    }
}
