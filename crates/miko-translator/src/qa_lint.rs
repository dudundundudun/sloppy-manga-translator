use crate::canon::{CanonCategory, CanonDb, CanonEntry};
use crate::names::builtin_fandom_db;
use crate::prompts::{has_foreign_script_leak, source_contains_glossary_term};
use miko_core::GlossaryEntry;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[derive(Default)]
pub enum QaMode {
    Off,
    Fix,
    #[default]
    FixAndRetry,
}

impl QaMode {
    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "disabled" | "none" => Self::Off,
            "fix" | "fix_only" => Self::Fix,
            _ => Self::FixAndRetry,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Fix => "fix",
            Self::FixAndRetry => "fix_and_retry",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QaKind {
    NameDrift,
    CanonForbidden,
    GrammarAnchor,
    StyleBan,
    UntranslatedJp,
}

impl QaKind {
    pub fn inspector_kind(&self) -> &'static str {
        match self {
            Self::NameDrift => "name_drift",
            Self::CanonForbidden => "canon_slang",
            Self::GrammarAnchor => "grammar_anchor",
            Self::StyleBan => "style_ban",
            Self::UntranslatedJp => "canon_slang",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QaIssue {
    pub kind: QaKind,
    pub rule_id: String,
    pub message: String,
    pub fixed: bool,
    pub hint_for_retry: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QaResult {
    pub text: String,
    pub issues: Vec<QaIssue>,
    pub needs_retry: bool,
}

fn cap_word_token_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[A-Z\u{00C0}-\u{00DE}][a-zA-Z\u{00C0}-\u{017F}'’\-]{2,}")
            .expect("valid token regex")
    })
}

fn levenshtein_ascii_ci(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().flat_map(|c| c.to_lowercase()).collect();
    let bc: Vec<char> = b.chars().flat_map(|c| c.to_lowercase()).collect();
    let m = ac.len();
    let n = bc.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}

fn common_prefix_len_ci(a: &str, b: &str) -> usize {
    a.chars()
        .flat_map(|c| c.to_lowercase())
        .zip(b.chars().flat_map(|c| c.to_lowercase()))
        .take_while(|(x, y)| x == y)
        .count()
}

fn contains_term_word_ci(haystack: &str, term: &str) -> bool {
    let t = term.trim();
    if t.is_empty() {
        return true;
    }
    let pat = format!(r"(?i)\b{}(?:s|es|'s|’s)?\b", regex::escape(t));
    if let Ok(re) = Regex::new(&pat) {
        if re.is_match(haystack) {
            return true;
        }
    }
    haystack.to_lowercase().contains(&t.to_lowercase())
}

fn apply_case_preserving_regex(re: &Regex, text: &str, replacement_tpl: &str) -> String {
    re.replace_all(text, |caps: &regex::Captures<'_>| {
        let matched = caps.get(0).map(|m| m.as_str()).unwrap_or("");
        let mut expanded = String::new();
        caps.expand(replacement_tpl, &mut expanded);

        let mut alpha_iter = matched.chars().filter(|c| c.is_alphabetic());
        let first_alpha = alpha_iter.next();
        let matched_all_upper = first_alpha.is_some()
            && first_alpha
                .into_iter()
                .chain(alpha_iter)
                .all(char::is_uppercase);
        let matched_starts_upper = first_alpha.is_some_and(char::is_uppercase);
        let repl_starts_lower = expanded
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_lowercase());

        if matched_all_upper && matched.chars().filter(|c| c.is_alphabetic()).count() >= 2 {
            return expanded.to_uppercase();
        }
        if matched_starts_upper && repl_starts_lower {
            let mut chs = expanded.chars();
            if let Some(first) = chs.next() {
                return format!("{}{}", first.to_ascii_uppercase(), chs.as_str());
            }
        }
        expanded
    })
    .into_owned()
}

fn lookup_known_mistranslations(jp_src: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in &builtin_fandom_db().series {
        if let Some(list) = s.known_mistranslations.get(jp_src) {
            for item in list {
                if !out.contains(item) {
                    out.push(item.clone());
                }
            }
        }
    }
    // Сначала более длинные фразы (`"the bleach"` раньше `"bleach"`), чтобы артикль не оставался висеть
    out.sort_by_key(|b| std::cmp::Reverse(b.len()));
    out
}

fn try_fix_known_mistranslation(text: &str, jp_src: &str, dst: &str) -> Option<String> {
    let bad_list = lookup_known_mistransations_cached(jp_src);
    if bad_list.is_empty() {
        return None;
    }
    let mut cur = text.to_string();
    let mut changed = false;
    for bad in bad_list {
        let pat = format!(r"\b{}\b", regex::escape(&bad));
        if let Ok(re) = RegexBuilder::new(&pat).case_insensitive(true).build() {
            if re.is_match(&cur) {
                cur = apply_case_preserving_regex(&re, &cur, dst);
                changed = true;
            }
        }
    }
    if changed {
        Some(cur)
    } else {
        None
    }
}

fn lookup_known_mistransations_cached(jp_src: &str) -> Vec<String> {
    lookup_known_mistranslations(jp_src)
}

fn try_fix_fuzzy_capitalized_name(text: &str, target_name: &str) -> Option<String> {
    if target_name.chars().count() < 4 {
        return None;
    }
    let mut replacements: Vec<(usize, usize, String)> = Vec::new();
    for m in cap_word_token_regex().find_iter(text) {
        let tok = m.as_str();
        let (stem, suffix) = if let Some(s) = tok.strip_suffix("'s") {
            (s, "'s")
        } else if let Some(s) = tok.strip_suffix("’s") {
            (s, "’s")
        } else {
            (tok, "")
        };
        if stem.eq_ignore_ascii_case(target_name) {
            continue;
        }
        let pref = common_prefix_len_ci(stem, target_name);
        let dist = levenshtein_ascii_ci(stem, target_name);
        if pref >= 3 && dist <= 2 {
            replacements.push((m.start(), m.end(), format!("{target_name}{suffix}")));
        }
    }
    if replacements.is_empty() {
        return None;
    }
    let mut out = text.to_string();
    for (start, end, repl) in replacements.into_iter().rev() {
        out.replace_range(start..end, &repl);
    }
    Some(out)
}

fn starts_with_latin_uppercase(s: &str) -> bool {
    s.chars().next().is_some_and(|c| {
        c.is_uppercase() && (c.is_ascii_alphabetic() || ('\u{00C0}'..='\u{017F}').contains(&c))
    })
}

fn enforce_forbid_en_entry(
    entry: &CanonEntry,
    cur_text: &mut String,
    issues: &mut Vec<QaIssue>,
    needs_retry: &mut bool,
) {
    if entry.forbid_en.is_empty() {
        return;
    }
    let hit_forbidden = entry.forbid_en.iter().any(|re| re.is_match(cur_text));
    if !hit_forbidden {
        return;
    }

    let before = cur_text.clone();
    for (af_re, af_to) in &entry.auto_fix {
        if af_re.is_match(cur_text) {
            *cur_text = apply_case_preserving_regex(af_re, cur_text, af_to);
        }
    }
    let still_forbidden = entry.forbid_en.iter().any(|re| re.is_match(cur_text));
    if !still_forbidden && *cur_text != before {
        issues.push(QaIssue {
            kind: QaKind::CanonForbidden,
            rule_id: entry.id.clone(),
            message: format!(
                "Автозамена неканоничного термина по правилу {} → «{}»",
                entry.id, entry.en
            ),
            fixed: true,
            hint_for_retry: None,
        });
    } else {
        *needs_retry = true;
        let jp_lbl = entry
            .raw_jp
            .first()
            .cloned()
            .or_else(|| entry.jp_regex_raw.clone())
            .unwrap_or_else(|| entry.id.clone());
        let hint = if !entry.note.is_empty() {
            format!("Translate {} as \"{}\". {}", jp_lbl, entry.en, entry.note)
        } else {
            format!(
                "Translate {} using classic adult-manga English: \"{}\".",
                jp_lbl, entry.en
            )
        };
        issues.push(QaIssue {
            kind: QaKind::CanonForbidden,
            rule_id: entry.id.clone(),
            message: format!("Нарушен канон ({}): ожидается «{}»", entry.id, entry.en),
            fixed: false,
            hint_for_retry: Some(hint),
        });
    }
}

fn source_mentions_higher_school(src_jp: &str) -> bool {
    [
        "高校", "高等", "K校", "Ｋ校", "K高", "Ｋ高", "JK", "ＪＫ", "大学", "D学", "Ｄ学", "JD",
        "ＪＤ",
    ]
    .iter()
    .any(|kw| src_jp.contains(kw))
}

fn perfect_cummed_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(has|have|had|'ve|’ve|'d|’d)\s+cummed\b")
            .expect("valid perfect cummed regex")
    })
}

fn bare_cummed_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bcummed\b").expect("valid bare cummed regex"))
}

fn angry_haa_src_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:はぁ|はあ|ハァ|ハア)[ー〜~っッ]*[?？!！]")
            .expect("valid angry haa source regex")
    })
}

fn phew_question_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bphew([?？!！]+)").expect("valid phew question regex"))
}

fn non_relative_ojisan_src_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:おじさん|オジサン)").expect("valid ojisan src regex"))
}

fn uncle_en_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\buncle(?:'s|’s|s)?\b").expect("valid uncle regex"))
}

fn years_later_src_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:\d+|数|十|百|千|何)[ヶか]?年後").expect("valid years later src regex")
    })
}

fn years_ago_src_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:\d+|数|十|百|千|何)[ヶか]?年前").expect("valid years ago src regex")
    })
}

fn en_years_ago_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:\d+|a\s+few|several|many|some|ten|hundred|thousand)\s+years?\s+ago\b")
            .expect("valid en years ago regex")
    })
}

fn en_years_future_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:\d+|a\s+few|several|many|some|ten|hundred|thousand)\s+years?\s+(?:later|in\s+the\s+future|from\s+now)\b")
            .expect("valid en years future regex")
    })
}

fn is_blood_uncle_context(src_jp: &str, glossary: &[GlossaryEntry]) -> bool {
    const KINSHIP_SRC_CUES: &[&str] = &[
        "叔父",
        "伯父",
        "甥",
        "姪",
        "義理",
        "親戚",
        "家族",
        "父の弟",
        "父の兄",
        "母の弟",
        "母の兄",
        "おじの",
        "おじは",
        "いとこ",
    ];
    if KINSHIP_SRC_CUES.iter().any(|kw| src_jp.contains(kw)) {
        return true;
    }
    glossary.iter().any(|g| {
        let note_l = g.note.to_ascii_lowercase();
        let dst_l = g.dst.to_ascii_lowercase();
        (g.src.contains("叔父") || g.src.contains("伯父") || g.src.contains("おじ"))
            && (dst_l.contains("uncle") || note_l.contains("uncle"))
    })
}

fn trailing_repeated_digit_run_after_dot(src_trimmed: &str) -> Option<&str> {
    let end = src_trimmed.len();
    let mut chars_rev = src_trimmed.char_indices().rev();
    let (_, last_ch) = chars_rev.next()?;
    if !last_ch.is_ascii_digit() {
        return None;
    }
    let mut run_start = end - last_ch.len_utf8();
    let mut run_len = 1usize;
    let mut prev_ch = None;
    for (idx, ch) in chars_rev {
        if ch == last_ch {
            run_start = idx;
            run_len += 1;
        } else {
            prev_ch = Some((idx, ch));
            break;
        }
    }
    if run_len < 3 {
        return None;
    }
    let (prev_idx, ch) = prev_ch?;
    let before = if ch.is_whitespace() {
        src_trimmed[..prev_idx].trim_end()
    } else {
        src_trimmed[..run_start].trim_end()
    };
    if before.ends_with(['・', '･']) {
        Some(&src_trimmed[run_start..end])
    } else {
        None
    }
}

fn sanitize_english_nonwords_and_ocr_artifacts(
    src_jp: &str,
    cur_text: &mut String,
    issues: &mut Vec<QaIssue>,
) {
    let before = cur_text.clone();
    if perfect_cummed_regex().is_match(cur_text) {
        *cur_text = apply_case_preserving_regex(perfect_cummed_regex(), cur_text, "$1 come");
    }
    if bare_cummed_regex().is_match(cur_text) {
        *cur_text = apply_case_preserving_regex(bare_cummed_regex(), cur_text, "came");
    }
    if *cur_text != before {
        issues.push(QaIssue {
            kind: QaKind::StyleBan,
            rule_id: "grammar_cummed".to_string(),
            message: "Исправлена неграмотная форма 'cummed' → 'came'/'come'".to_string(),
            fixed: true,
            hint_for_retry: None,
        });
    }

    // Возмущённое/удивлённое `はぁーっ?!` не должно переводиться как вздох облегчения `Phew?!`.
    const RELIEF_CUES: &[&str] = &[
        "よかった",
        "良かった",
        "助かった",
        "安心",
        "ホッと",
        "ほっと",
    ];
    if angry_haa_src_regex().is_match(src_jp)
        && !RELIEF_CUES.iter().any(|kw| src_jp.contains(kw))
        && phew_question_regex().is_match(cur_text)
    {
        let before_phew = cur_text.clone();
        *cur_text = apply_case_preserving_regex(phew_question_regex(), cur_text, "huh$1");
        if *cur_text != before_phew {
            issues.push(QaIssue {
                kind: QaKind::CanonForbidden,
                rule_id: "angry_haa_phew".to_string(),
                message: "Исправлен перевод возмущённого `はぁ?!` с 'Phew?!' → 'Huh?!'".to_string(),
                fixed: true,
                hint_for_retry: None,
            });
        }
    }

    // Убираем паразитный ведущий слэш (`/` или `|`) перед словом, если он пришёл из OCR-артефакта рамки баббла (`/ぁッ` -> `/Ah!`)
    let src_trimmed = src_jp.trim();
    let src_has_edge_slash_before_jp = src_trimmed
        .strip_prefix(['/', '\\', '|'])
        .and_then(|rest| rest.chars().next())
        .is_some_and(|c| {
            ('\u{3040}'..='\u{30FF}').contains(&c)
                || ('\u{4E00}'..='\u{9FFF}').contains(&c)
                || ('\u{3400}'..='\u{4DBF}').contains(&c)
        });
    if src_has_edge_slash_before_jp {
        if let Some(stripped) = cur_text
            .strip_prefix(['/', '\\', '|'])
            .filter(|rest| rest.chars().next().is_some_and(|c| c.is_alphabetic()))
        {
            *cur_text = stripped.to_string();
            issues.push(QaIssue {
                kind: QaKind::StyleBan,
                rule_id: "ocr_leading_slash".to_string(),
                message: "Удалён паразитный ведущий слэш от рамки баббла".to_string(),
                fixed: true,
                hint_for_retry: None,
            });
        }
    }

    // Нормализуем японские угловые кавычки (`「」「『』`) в английские `"` (например `「Since ..."` -> `"Since ..."`).
    if cur_text.contains(['「', '」', '『', '』']) {
        *cur_text = cur_text.replace(['「', '」', '『', '』'], "\"");
        issues.push(QaIssue {
            kind: QaKind::StyleBan,
            rule_id: "cjk_quote_brackets".to_string(),
            message: "Заменены японские угловые кавычки на английские кавычки \"".to_string(),
            fixed: true,
            hint_for_retry: None,
        });
    }

    // Убираем паразитный хвост повторяющихся цифр после `・` на заголовках (например `時をかけるるリリコン・333` -> `...Time`).
    if let Some(digit_run) = trailing_repeated_digit_run_after_dot(src_trimmed) {
        if let Some(without_digits) = cur_text.trim_end().strip_suffix(digit_run) {
            let trimmed_before = without_digits
                .trim_end_matches(|c: char| {
                    c.is_whitespace() || matches!(c, '・' | '･' | '-' | '—' | '–' | ':')
                })
                .trim_end();
            if !trimmed_before.is_empty() {
                *cur_text = trimmed_before.to_string();
                issues.push(QaIssue {
                    kind: QaKind::StyleBan,
                    rule_id: "ocr_title_repeated_digits".to_string(),
                    message: "Удалён паразитный повтор цифр после разделителя `・` в заголовке"
                        .to_string(),
                    fixed: true,
                    hint_for_retry: None,
                });
            }
        }
    }
}

/// Проверяет переведённую английскую реплику против глоссария имён, базы 18+ канона и грамматических якорей.
pub fn lint_pair(
    src_jp: &str,
    tr_en: &str,
    glossary: &[GlossaryEntry],
    canon: &CanonDb,
) -> QaResult {
    let mut cur_text = tr_en.trim().to_string();
    let mut issues: Vec<QaIssue> = Vec::new();
    let mut needs_retry = false;

    if src_jp.trim().is_empty() || cur_text.is_empty() {
        return QaResult {
            text: cur_text,
            issues,
            needs_retry: false,
        };
    }

    // 1. NameDrift + Fandom Terms
    for g in glossary {
        if g.note.trim().eq_ignore_ascii_case("auto-lock:katakana") {
            continue;
        }
        let g_src = g.src.trim();
        let g_dst = g.dst.trim();
        if g_src.is_empty() || g_dst.is_empty() || !source_contains_glossary_term(src_jp, g_src) {
            continue;
        }
        if !crate::prompts::standalone_term(src_jp, g_src, glossary) {
            continue;
        }
        let is_proper_name = starts_with_latin_uppercase(g_dst);
        let is_fandom_term = g.note.starts_with("auto-lock:fandom-term:")
            || !lookup_known_mistranslations(g_src).is_empty();
        if !is_proper_name && !is_fandom_term {
            continue;
        }
        if contains_term_word_ci(&cur_text, g_dst) {
            continue;
        }

        // Сначала проверяем известные ложные друзья переводчика (`"the bleach"` -> `"Heiter"`, `"Rough, monk"` -> `"Corrupt priest"`)
        if let Some(fixed_mistr) = try_fix_known_mistranslation(&cur_text, g_src, g_dst) {
            cur_text = fixed_mistr;
            issues.push(QaIssue {
                kind: QaKind::NameDrift,
                rule_id: format!("name_mistranslation:{g_src}"),
                message: format!("Исправлена буквальная ошибка имени/термина {g_src} → {g_dst}"),
                fixed: true,
                hint_for_retry: None,
            });
            continue;
        }

        // Затем ищем искажённые имена по Левенштейну <= 2 и общему префиксу >= 3 (`Himm` / `Himmle` -> `Himmel`)
        if is_proper_name {
            if let Some(fixed_fuzzy) = try_fix_fuzzy_capitalized_name(&cur_text, g_dst) {
                cur_text = fixed_fuzzy;
                issues.push(QaIssue {
                    kind: QaKind::NameDrift,
                    rule_id: format!("name_fuzzy:{g_src}"),
                    message: format!("Исправлена опечатка в имени {g_src} → {g_dst}"),
                    fixed: true,
                    hint_for_retry: None,
                });
                continue;
            }
        }

        // Если это общий короткий титул вроде `勇者 => Hero`, а в строке есть более длинный `勇者一行`, не спамим ложным retry
        if g_src == "勇者"
            && src_jp.contains("勇者一行")
            && contains_term_word_ci(&cur_text, "Hero")
        {
            continue;
        }

        needs_retry = true;
        let hint = if is_proper_name {
            format!("Must use the exact name \"{g_dst}\" for {g_src}.")
        } else {
            format!("Must translate {g_src} as \"{g_dst}\".")
        };
        issues.push(QaIssue {
            kind: QaKind::NameDrift,
            rule_id: format!("name_missing:{g_src}"),
            message: format!("Потеряно или искажено каноничное имя/термин {g_src} → {g_dst}"),
            fixed: false,
            hint_for_retry: Some(hint),
        });
    }

    // 2. CanonForbidden + GrammarAnchor + StyleBan
    for entry in &canon.entries {
        match entry.category {
            CanonCategory::StyleBan => {
                if entry.id == "style_lol"
                    && (src_jp.contains('笑') || src_jp.contains('ｗ') || src_jp.contains('w'))
                {
                    continue;
                }
                let matched_ban = entry.forbid_en.iter().any(|re| re.is_match(&cur_text));
                if matched_ban {
                    issues.push(QaIssue {
                        kind: QaKind::StyleBan,
                        rule_id: entry.id.clone(),
                        message: format!(
                            "Нежелательный современный сленг в классическом 18+ регистре ({})",
                            entry.id
                        ),
                        fixed: false,
                        hint_for_retry: None,
                    });
                }
            }
            CanonCategory::Grammar => {
                if !entry.matches_jp(src_jp) {
                    continue;
                }
                if !entry.required_en_any.is_empty() {
                    let has_anchor = entry
                        .required_en_any
                        .iter()
                        .any(|re| re.is_match(&cur_text));
                    if !has_anchor {
                        needs_retry = true;
                        let hint = if entry.id == "grammar_igai" {
                            "The source says \"everyone EXCEPT / other than\" (以外) — preserve the exception using 'except' or 'other than'.".to_string()
                        } else if !entry.note.is_empty() {
                            entry.note.clone()
                        } else {
                            format!("Preserve grammar anchor: {}", entry.en)
                        };
                        issues.push(QaIssue {
                            kind: QaKind::GrammarAnchor,
                            rule_id: entry.id.clone(),
                            message: format!(
                                "Потеряна грамматическая конструкция исключения ({})",
                                entry.id
                            ),
                            fixed: false,
                            hint_for_retry: Some(hint),
                        });
                    }
                }
                if !entry.forbid_en.is_empty()
                    && !(entry.id == "school_cipher_chuugaku"
                        && source_mentions_higher_school(src_jp))
                {
                    enforce_forbid_en_entry(entry, &mut cur_text, &mut issues, &mut needs_retry);
                }
            }
            _ => {
                if entry.forbid_en.is_empty() || !entry.matches_jp(src_jp) {
                    continue;
                }
                enforce_forbid_en_entry(entry, &mut cur_text, &mut issues, &mut needs_retry);
            }
        }
    }

    // 3. Глобальная санитизация неграмотных форм (`cummed` -> `came`/`come`) и OCR-слэша (`/Ah!` -> `Ah!`)
    sanitize_english_nonwords_and_ocr_artifacts(src_jp, &mut cur_text, &mut issues);

    // 4. UntranslatedJp / Foreign script leak
    if has_foreign_script_leak(&cur_text, "en") {
        needs_retry = true;
        issues.push(QaIssue {
            kind: QaKind::UntranslatedJp,
            rule_id: "untranslated_jp".to_string(),
            message: "В переводе остались непереведённые японские или посторонние символы"
                .to_string(),
            fixed: false,
            hint_for_retry: Some(
                "Output pure English only — do not leave any Japanese kana/kanji or foreign characters."
                    .to_string(),
            ),
        });
    }

    // 5. Неродственный `おじさん` -> "uncle" (без маркеров кровного родства в реплике/глоссарии)
    if non_relative_ojisan_src_regex().is_match(src_jp)
        && uncle_en_regex().is_match(&cur_text)
        && !is_blood_uncle_context(src_jp, glossary)
    {
        needs_retry = true;
        issues.push(QaIssue {
            kind: QaKind::StyleBan,
            rule_id: "ojisan_non_relative_uncle".to_string(),
            message: "Некровный `おじさん` переведён как 'uncle' — предпочтительнее 'mister'/'old man'/'sir'"
                .to_string(),
            fixed: false,
            hint_for_retry: Some(
                "おじさん here is a stranger/older man, NOT a blood relative — use 'mister', 'old man', 'guy', or 'sir', never 'uncle'."
                    .to_string(),
            ),
        });
    }

    // 6. Инверсия направления времени (`N年後` -> "years ago" или `N年前` -> "years later/in the future")
    let src_has_later = years_later_src_regex().is_match(src_jp);
    let src_has_ago = years_ago_src_regex().is_match(src_jp);
    if src_has_later && !src_has_ago && en_years_ago_regex().is_match(&cur_text) {
        needs_retry = true;
        issues.push(QaIssue {
            kind: QaKind::GrammarAnchor,
            rule_id: "temporal_direction_flip".to_string(),
            message: "Перепутано направление времени: `〜年後` переведено как 'years ago'".to_string(),
            fixed: false,
            hint_for_retry: Some(
                "The source says `〜年後` (years LATER / in the future / from now), NOT 'years ago'!"
                    .to_string(),
            ),
        });
    } else if src_has_ago && !src_has_later && en_years_future_regex().is_match(&cur_text) {
        needs_retry = true;
        issues.push(QaIssue {
            kind: QaKind::GrammarAnchor,
            rule_id: "temporal_direction_flip".to_string(),
            message: "Перепутано направление времени: `〜年前` переведено как 'years later/in the future'"
                .to_string(),
            fixed: false,
            hint_for_retry: Some(
                "The source says `〜年前` (years AGO / before), NOT 'years later' or 'in the future'!"
                    .to_string(),
            ),
        });
    }

    QaResult {
        text: cur_text,
        issues,
        needs_retry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin_canon_en;

    #[test]
    fn lint_pair_fixes_nonword_cummed_and_leading_ocr_slash() {
        let canon = builtin_canon_en();

        let r1 = lint_pair("イっちゃった", "I cummed", &[], canon);
        assert_eq!(r1.text, "I came");
        assert!(!r1.needs_retry);

        let r2 = lint_pair("イっちゃった", "I've cummed!", &[], canon);
        assert_eq!(r2.text, "I've come!");
        assert!(!r2.needs_retry);

        let r3 = lint_pair("出しちゃった", "I CUMMED!", &[], canon);
        assert_eq!(r3.text, "I CAME!");
        assert!(!r3.needs_retry);

        let r4 = lint_pair("/ぁッ", "/Ah!", &[], canon);
        assert_eq!(r4.text, "Ah!");
        assert!(!r4.needs_retry);

        // Normal ratios or non-OCR slashes must remain intact
        let r5 = lint_pair("1/2の確率", "1/2 chance", &[], canon);
        assert_eq!(r5.text, "1/2 chance");
    }

    #[test]
    fn lint_pair_fixes_angry_haa_mistranslated_as_phew_question() {
        let canon = builtin_canon_en();

        let r1 = lint_pair("はぁーっ?!", "Phew?!", &[], canon);
        assert_eq!(r1.text, "Huh?!");
        assert!(!r1.needs_retry);
        assert!(r1
            .issues
            .iter()
            .any(|i| i.rule_id == "angry_haa_phew" && i.fixed));

        let r2 = lint_pair("はぁ?", "Phew?", &[], canon);
        assert_eq!(r2.text, "Huh?");

        let r3 = lint_pair("はあ?!", "PHEW?!", &[], canon);
        assert_eq!(r3.text, "HUH?!");

        // Relief context or ellipsis sigh must remain untouched
        let r4 = lint_pair("よかった…はぁ!", "Phew!", &[], canon);
        assert_eq!(r4.text, "Phew!");

        let r5 = lint_pair("はぁ〜…", "Phew...", &[], canon);
        assert_eq!(r5.text, "Phew...");
    }

    #[test]
    fn canon_anatomy_manko_matches_ocr_garbled_variants_without_false_positives() {
        let canon = builtin_canon_en();
        for src in [
            "お艦こ",
            "おぁんこを舐められると",
            "陽子のお曇んこに",
            "苺ちゃ〜んつ■つるのワメメが見えてるよ〜",
            "■まここキッス!",
            "苺ちゃんのーっつるのまここおいいいね〜",
        ] {
            let hits = crate::match_canon(canon, &[src.to_string()]);
            assert!(
                hits.iter().any(|e| e.id == "anatomy_manko"),
                "expected anatomy_manko hit for `{src}`"
            );
        }
        // Normal sentence containing `まここ` inside `そのままここに` must NOT trigger
        let benign = crate::match_canon(canon, &["そのままここに置いてね".to_string()]);
        assert!(!benign.iter().any(|e| e.id == "anatomy_manko"));
    }

    #[test]
    fn lint_pair_normalizes_cjk_quotes_and_strips_repeated_title_digits() {
        let canon = builtin_canon_en();

        // CJK quote normalization (mixed and paired)
        let q1 = lint_pair(
            "「アナタがロリコンで…」",
            "「Since you're a lolicon, catch your eye.\"",
            &[],
            canon,
        );
        assert_eq!(q1.text, "\"Since you're a lolicon, catch your eye.\"");
        assert!(!q1.needs_retry);
        assert!(q1
            .issues
            .iter()
            .any(|i| i.rule_id == "cjk_quote_brackets" && i.fixed));

        let q2 = lint_pair("『こんにちは』", "『hello』", &[], canon);
        assert_eq!(q2.text, "\"hello\"");

        // Trailing repeated digits after middle dot (`・`/`･`)
        let d1 = lint_pair(
            "時をかけるるリリコン・333",
            "The Lolicon Who Leaps Through Time 333",
            &[],
            canon,
        );
        assert_eq!(d1.text, "The Lolicon Who Leaps Through Time");
        assert!(!d1.needs_retry);
        assert!(d1
            .issues
            .iter()
            .any(|i| i.rule_id == "ocr_title_repeated_digits" && i.fixed));

        let d2 = lint_pair(
            "時をかけるロリコン･ 2222",
            "The Time-Traveling Lolicon - 2222",
            &[],
            canon,
        );
        assert_eq!(d2.text, "The Time-Traveling Lolicon");

        // Negative cases: legitimate numbers must remain untouched
        for (src, en) in [
            ("西暦2020年現代", "Present Day, 2020 AD"),
            ("1000円", "1000 yen"),
            ("第3話", "Chapter 3"),
            ("Vol. 111", "Vol. 111"),
            ("タイトル・12", "Title 12"),
            ("タイトル・123", "Title 123"),
        ] {
            let r = lint_pair(src, en, &[], canon);
            assert_eq!(
                r.text, en,
                "must not mutate legitimate number in `{src}` => `{en}`"
            );
        }
    }

    #[test]
    fn lint_pair_flags_non_relative_ojisan_uncle_and_temporal_direction_flips() {
        let canon = builtin_canon_en();

        // Non-relative おじさん => uncle triggers retry with crisp hint
        let oj1 = lint_pair(
            "今日陽子は本物のタイムトラベラーのおじさんに会いました",
            "Today, Yooko met a real time traveler uncle.",
            &[],
            canon,
        );
        assert!(oj1.needs_retry);
        assert!(oj1
            .issues
            .iter()
            .any(|i| i.rule_id == "ojisan_non_relative_uncle"));

        // Non-uncle renderings pass cleanly
        let oj_ok = lint_pair(
            "今日陽子は本物のタイムトラベラーのおじさんに会いました",
            "Today, Yooko met a real time traveler old man.",
            &[],
            canon,
        );
        assert!(!oj_ok.needs_retry);

        // Blood-relative kinship cue or glossary lock suppresses the flag
        let oj_kin = lint_pair("叔父のおじさんが来たよ", "Uncle came over.", &[], canon);
        assert!(!oj_kin
            .issues
            .iter()
            .any(|i| i.rule_id == "ojisan_non_relative_uncle"));

        let uncle_glossary = [GlossaryEntry {
            src: "叔父さん".into(),
            dst: "Uncle".into(),
            note: "blood uncle".into(),
        }];
        let oj_gl = lint_pair(
            "おじさんが来たよ",
            "Uncle came over.",
            &uncle_glossary,
            canon,
        );
        assert!(!oj_gl
            .issues
            .iter()
            .any(|i| i.rule_id == "ojisan_non_relative_uncle"));

        // Temporal flip: N年後 => years ago
        let tf1 = lint_pair(
            "現在から言えば35年後に撮られた写真です",
            "It's a photo taken 35 years ago from the present.",
            &[],
            canon,
        );
        assert!(tf1.needs_retry);
        assert!(tf1
            .issues
            .iter()
            .any(|i| i.rule_id == "temporal_direction_flip"));

        // Temporal flip: N年前 => years later / in the future
        let tf2 = lint_pair(
            "44年前に起きた事です",
            "It happened 44 years in the future.",
            &[],
            canon,
        );
        assert!(tf2.needs_retry);
        assert!(tf2
            .issues
            .iter()
            .any(|i| i.rule_id == "temporal_direction_flip"));

        // Correct directions and mixed both-direction sentences stay clean
        let tf_ok1 = lint_pair(
            "現在から言えば35年後に撮られた写真です",
            "It's a photo taken 35 years in the future from the present.",
            &[],
            canon,
        );
        assert!(!tf_ok1.needs_retry);
        let tf_ok2 = lint_pair(
            "ここは1976年、44年前ですね",
            "This is 1976, so that's 44 years ago.",
            &[],
            canon,
        );
        assert!(!tf_ok2.needs_retry);
        let tf_mixed = lint_pair(
            "10年前から20年後まで",
            "From 10 years ago to 20 years later.",
            &[],
            canon,
        );
        assert!(!tf_mixed.needs_retry);
    }
}
