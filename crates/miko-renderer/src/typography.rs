use regex::Regex;
use std::sync::OnceLock;

fn multi_space_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[ \t]{2,}").expect("space regex"))
}

fn crossbar_i_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\bi\b").expect("crossbar i regex"))
}

fn leading_dot_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\.([A-Za-zА-Яа-яЁё])").expect("leading dot regex"))
}

fn broken_hesitation_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(But|Uh|Uhh|Um|Ah|Oh|No|Wait|Well|Hmm)\.\s+([a-zа-яё])")
            .expect("hesitation regex")
    })
}

/// Разлепляет склеенные нейросетью точки внутри реплик без пробела (`"Mmm.such a.strange.feeling."` -> `"Mmm… such a… strange… feeling."`,
/// `"Something's.c-coming."` -> `"Something's… c-coming."`), не трогая аббревиатуры (`U.S.A.`, `e.g.`) и домены/расширения.
fn split_glued_sentence_dots(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    if len < 4 || !chars.contains(&'.') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len() + 8);
    let mut i = 0usize;
    while i < len {
        let ch = chars[i];
        if ch == '.' && i > 0 && i + 1 < len {
            let prev = chars[i - 1];
            let next = chars[i + 1];
            let prev_ok = prev.is_alphabetic() || matches!(prev, '\'' | '’');
            let next_ok = next.is_alphabetic();
            if prev_ok && next_ok {
                let mut left_alpha = 0usize;
                let mut l = i;
                while l > 0 {
                    let c = chars[l - 1];
                    if c.is_alphabetic() {
                        left_alpha += 1;
                        l -= 1;
                    } else if matches!(c, '\'' | '’' | '-') {
                        l -= 1;
                    } else {
                        break;
                    }
                }

                let mut right_word = String::new();
                let mut right_alpha = 0usize;
                let mut r = i + 1;
                while r < len {
                    let c = chars[r];
                    if c.is_alphabetic() {
                        right_alpha += 1;
                        right_word.push(c.to_ascii_lowercase());
                        r += 1;
                    } else if matches!(c, '\'' | '’' | '-') {
                        r += 1;
                    } else {
                        break;
                    }
                }

                let is_domain_ext = matches!(
                    right_word.as_str(),
                    "com"
                        | "net"
                        | "org"
                        | "jp"
                        | "ru"
                        | "io"
                        | "co"
                        | "png"
                        | "jpg"
                        | "webp"
                        | "exe"
                );
                if (left_alpha >= 2 || right_alpha >= 2) && !is_domain_ext {
                    out.push('…');
                    out.push(' ');
                    i += 1;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn trailing_dangling_conj_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(,\s*(?:but|and|or|so|но|а|да))\.$").expect("dangling conj regex")
    })
}

/// Исправляет оборванные точки внутри реплики перед строчным словом (`"Mmm. It feels. strange."` -> `"Mmm. It feels… strange."`),
/// не затрагивая стандартные сокращения (`Mr.`, `Dr.`, `etc.`).
fn repair_mid_sentence_periods(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    if len < 5 || !chars.contains(&'.') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len() + 4);
    let mut i = 0usize;
    while i < len {
        let ch = chars[i];
        if ch == '.' && i >= 2 && i + 2 < len && chars[i - 1].is_alphabetic() {
            let prev_is_dot = chars[i - 1] == '.' || (i >= 2 && chars[i - 2] == '.');
            let mut j = i + 1;
            let mut saw_space = false;
            while j < len && matches!(chars[j], ' ' | '\t') {
                saw_space = true;
                j += 1;
            }
            if !prev_is_dot
                && saw_space
                && j < len
                && chars[j].is_alphabetic()
                && chars[j].is_lowercase()
            {
                let mut w_start = i;
                while w_start > 0 && chars[w_start - 1].is_alphabetic() {
                    w_start -= 1;
                }
                let word: String = chars[w_start..i].iter().collect();
                let word_len = word.chars().count();
                let is_abbrev = matches!(
                    word.to_ascii_lowercase().as_str(),
                    "mr" | "mrs" | "ms" | "dr" | "st" | "vs" | "etc"
                );
                if word_len >= 2 && !is_abbrev {
                    out.push('…');
                    i += 1;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

/// Нормализует комиксную типографику: длинное тире, многоточие, артефакты `.?`/`.!`, склеенные точки ИИ, пробелы и правило Crossbar-I.
pub fn format_comic_typography(text: &str, uppercase: bool) -> String {
    let mut s = text
        .replace("\r\n", "\n")
        .replace("...", "…")
        .replace("..", "…")
        .replace(".?", "…?")
        .replace(".!", "…!")
        .replace("--", "—");
    s = split_glued_sentence_dots(&s);
    s = multi_space_re().replace_all(&s, " ").trim().to_string();
    s = leading_dot_word_re().replace_all(&s, "…$1").to_string();
    s = broken_hesitation_re().replace_all(&s, "$1… $2").to_string();
    s = repair_mid_sentence_periods(&s);
    let replaced_conj = trailing_dangling_conj_re().replace(&s, "$1…");
    if replaced_conj != s {
        s = replaced_conj.into_owned();
    }
    if s == "I." || s == "i." {
        s = "I…".to_string();
    } else if s == "Я." || s == "я." {
        s = "Я…".to_string();
    }
    if uppercase {
        s = s.to_uppercase();
    } else if s.chars().any(|c| c.is_ascii_alphabetic()) {
        // В английских комиксах одиночное местоимение 'i' всегда пишется с заглавной I (учитывая … и —)
        s = crossbar_i_re().replace_all(&s, "I").to_string();
    }
    s
}

/// Для узких вертикальных бабблов крика (`tategaki`, `cav_h >= cav_w * 2`) мягко поджимает
/// сверхдлинные серии одинаковых букв (`Whaaaaaaaaaat?!` -> `Whaaaat?!`, `Sluuurp` в 65px -> `Sluurp`),
/// полностью сохраняя экспрессию крика, а чистые протяжки вроде `АААААААААА!` оставляет достаточной длины для многострочного переноса без дефиса.
pub fn compact_scream_for_narrow_bubble(text: &str, cav_w: usize, cav_h: usize) -> String {
    if cav_w >= 185 || cav_h < cav_w.saturating_mul(2) {
        return text.to_string();
    }
    let base_repeat = if cav_w < 78 && cav_h * 10 >= cav_w * 22 {
        2usize
    } else if cav_w < 100 {
        3usize
    } else {
        4usize
    };
    let mut out = String::with_capacity(text.len());
    let parts: Vec<&str> = text.split_inclusive(char::is_whitespace).collect();
    for piece in parts {
        let mut distinct_low: Vec<char> = Vec::new();
        for ch in piece.chars() {
            if ch.is_alphabetic() {
                let low = ch.to_lowercase().next().unwrap_or(ch);
                if !distinct_low.contains(&low) {
                    distinct_low.push(low);
                }
            }
        }
        let word_max_repeat = if distinct_low.len() <= 2
            && piece.chars().filter(|c| c.is_alphabetic()).count() >= 5
        {
            base_repeat.max(8)
        } else {
            base_repeat
        };

        let mut prev_low: Option<char> = None;
        let mut run_len = 0usize;
        for ch in piece.chars() {
            if ch.is_alphabetic() {
                let low = ch.to_lowercase().next().unwrap_or(ch);
                if prev_low == Some(low) {
                    run_len += 1;
                    if run_len <= word_max_repeat {
                        out.push(ch);
                    }
                } else {
                    prev_low = Some(low);
                    run_len = 1;
                    out.push(ch);
                }
            } else {
                prev_low = None;
                run_len = 0;
                out.push(ch);
            }
        }
    }
    out
}

#[inline]
fn is_vowel(ch: char) -> bool {
    matches!(
        ch.to_ascii_lowercase(),
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'y'
            | 'а'
            | 'е'
            | 'ё'
            | 'и'
            | 'о'
            | 'у'
            | 'ы'
            | 'э'
            | 'ю'
            | 'я'
            | 'А'
            | 'Е'
            | 'Ё'
            | 'И'
            | 'О'
            | 'У'
            | 'Ы'
            | 'Э'
            | 'Ю'
            | 'Я'
    )
}

#[inline]
fn is_silent_sign(ch: char) -> bool {
    matches!(ch, 'ь' | 'ъ' | 'Ь' | 'Ъ' | 'й' | 'Й')
}

fn longest_char_run(chars: &[char]) -> (usize, usize, usize) {
    let mut best_len = 0usize;
    let mut best_start = 0usize;
    let mut best_end = 0usize;
    let mut cur_len = 0usize;
    let mut cur_start = 0usize;
    let mut prev: Option<char> = None;
    for (idx, &c) in chars.iter().enumerate() {
        let low = c.to_lowercase().next().unwrap_or(c);
        if prev == Some(low) {
            cur_len += 1;
        } else {
            prev = Some(low);
            cur_len = 1;
            cur_start = idx;
        }
        if cur_len > best_len {
            best_len = cur_len;
            best_start = cur_start;
            best_end = idx + 1;
        }
    }
    (best_len, best_start, best_end)
}

fn count_distinct_alpha_ci(chars: &[char]) -> usize {
    let mut seen: Vec<char> = Vec::new();
    for &c in chars {
        let low = c.to_lowercase().next().unwrap_or(c);
        if !seen.contains(&low) {
            seen.push(low);
        }
    }
    seen.len()
}

/// Определяет звуковую протяжку / крик / повторяющийся SFX (`АААААААААА!`, `ОООООООО`, `Whaaaaaat?!`, `ХАХАХАХА!`)
/// и разбивает её строго внутри повторяющегося участка (без дефисов и без одиноких крайних букв).
fn split_scream_or_sfx_stretch(
    lead: &str,
    core_chars: &[char],
    trail: &str,
) -> Option<Vec<String>> {
    let n = core_chars.len();
    if n < 6 {
        return None;
    }

    let (run_len, run_start, run_end) = longest_char_run(core_chars);
    let distinct = count_distinct_alpha_ci(core_chars);
    let is_repeat_scream =
        run_len >= 4 || (run_len == 3 && (n <= 7 || distinct <= 3 || run_len * 2 >= n));

    if is_repeat_scream {
        let lo = (run_start + usize::from(run_start == 0) * 2 + usize::from(run_start > 0)).max(2);
        let hi = (run_end.saturating_sub(usize::from(run_end == n) * 2 + usize::from(run_end < n)))
            .min(n.saturating_sub(2));
        if lo <= hi {
            let mut cuts = vec![lo];
            let mut cur = lo;
            while cur + 2 <= hi {
                cur += 2;
                cuts.push(cur);
            }
            let mut parts = Vec::with_capacity(cuts.len() + 1);
            let mut start = 0usize;
            for (idx, cp) in cuts.into_iter().enumerate() {
                let chunk: String = core_chars[start..cp].iter().collect();
                if idx == 0 {
                    parts.push(format!("{lead}{chunk}"));
                } else {
                    parts.push(chunk);
                }
                start = cp;
            }
            let tail_chunk: String = core_chars[start..].iter().collect();
            parts.push(format!("{tail_chunk}{trail}"));
            return Some(parts);
        }
    }

    // Повторяющиеся 2-буквенные смешки/эффекты (`ХАХАХАХА`, `АХАХАХА`, `ХИХИХИ`)
    if n >= 6 && distinct <= 3 {
        let low: Vec<char> = core_chars
            .iter()
            .map(|c| c.to_lowercase().next().unwrap_or(*c))
            .collect();
        let full_rep =
            n.is_multiple_of(2) && low.as_chunks::<2>().0.iter().all(|c| c == &low[0..2]);
        let offset_rep = n >= 7
            && (n - 1).is_multiple_of(2)
            && low[1..].as_chunks::<2>().0.iter().all(|c| c == &low[1..3]);
        if full_rep || offset_rep {
            let first_end = if offset_rep { 3 } else { 2 };
            let mut cuts = vec![first_end];
            let mut cur = first_end;
            while cur + 2 <= n - 2 {
                cur += 2;
                cuts.push(cur);
            }
            let mut parts = Vec::with_capacity(cuts.len() + 1);
            let mut start = 0usize;
            for (idx, cp) in cuts.into_iter().enumerate() {
                let chunk: String = core_chars[start..cp].iter().collect();
                if idx == 0 {
                    parts.push(format!("{lead}{chunk}"));
                } else {
                    parts.push(chunk);
                }
                start = cp;
            }
            let tail_chunk: String = core_chars[start..].iter().collect();
            parts.push(format!("{tail_chunk}{trail}"));
            return Some(parts);
        }
    }

    None
}

/// Проверяет, содержит ли английский хвост слова хотя бы одну реально произносимую слоговую гласную
/// (исключая немое окончание `-e`, а также `-ed` и `-es` без слогообразующей основы).
fn has_spoken_english_vowel(chars: &[char]) -> bool {
    if chars.is_empty() {
        return false;
    }
    let low: String = chars.iter().map(|c| c.to_ascii_lowercase()).collect();
    if matches!(low.as_str(), "e" | "ed" | "es" | "s" | "d") {
        return false;
    }
    let stem = if let Some(base) = low.strip_suffix("ed") {
        if base.ends_with('t') || base.ends_with('d') {
            return true;
        }
        base
    } else if let Some(base) = low.strip_suffix("es") {
        if base.ends_with('s')
            || base.ends_with('z')
            || base.ends_with('x')
            || base.ends_with("ch")
            || base.ends_with("sh")
        {
            return true;
        }
        base
    } else if let Some(base) = low.strip_suffix('e') {
        if base.ends_with('l') && base.len() >= 2 {
            return true;
        }
        base
    } else {
        low.as_str()
    };
    stem.chars().any(is_vowel)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrapToken {
    pub text: String,
    /// Идентификатор исходного слова в предложении (чтобы ограничивать число переносов одного слова до 1).
    pub word_id: usize,
    /// Следующий токен — продолжение этого же слова (без пробела между ними).
    pub glue_next: bool,
    /// При разрыве строки сразу после этого токена в конец строки добавляется дефис `'-'`.
    pub soft_hyphen_after: bool,
    /// Токен является частью звуковой протяжки/крика (`ааааааааа`, `Whaaaaaat?!`), переносимой без дефисов.
    pub is_scream_split: bool,
}

/// Разбивает одно слово на токены укладки (с мягкими слоговыми переносами, дефисами составных слов или бездефисными протяжками криков).
pub fn tokenize_word_for_wrap(word: &str, allow_hyphenate: bool) -> Vec<WrapToken> {
    tokenize_word_for_wrap_with_id(word, allow_hyphenate, 0)
}

/// Разбивает слово с привязкой к `word_id` для контроля лимита переносов одного слова.
pub fn tokenize_word_for_wrap_with_id(
    word: &str,
    allow_hyphenate: bool,
    word_id: usize,
) -> Vec<WrapToken> {
    if !allow_hyphenate {
        return vec![WrapToken {
            text: word.to_string(),
            word_id,
            glue_next: false,
            soft_hyphen_after: false,
            is_scream_split: false,
        }];
    }
    let (parts, is_scream) = split_word_for_wrap(word);
    if parts.len() <= 1 {
        return vec![WrapToken {
            text: word.to_string(),
            word_id,
            glue_next: false,
            soft_hyphen_after: false,
            is_scream_split: false,
        }];
    }
    let total = parts.len();
    let mut out = Vec::with_capacity(total);
    for (idx, part) in parts.into_iter().enumerate() {
        let is_last = idx + 1 == total;
        if is_last {
            out.push(WrapToken {
                text: part,
                word_id,
                glue_next: false,
                soft_hyphen_after: false,
                is_scream_split: is_scream,
            });
        } else if is_scream || part.ends_with('-') || part.ends_with('—') {
            // Для звуковых протяжек, составных дефисов и тире (`—` / `--`) мягкий '-' на стыке НЕ дописывается!
            out.push(WrapToken {
                text: part,
                word_id,
                glue_next: true,
                soft_hyphen_after: false,
                is_scream_split: is_scream,
            });
        } else {
            // Мягкий слоговой перенос: внутри одной строки склеивается чисто без '-', дефис появляется ТОЛЬКО на конце строки!
            out.push(WrapToken {
                text: part,
                word_id,
                glue_next: true,
                soft_hyphen_after: true,
                is_scream_split: false,
            });
        }
    }
    out
}

/// Собирает срез токенов `tokens[i..j]` в строку: мягкий дефис ставится ТОЛЬКО если строка обрывается посреди слова!
pub fn join_wrap_tokens(tokens: &[WrapToken], i: usize, j: usize) -> String {
    if i >= j || i >= tokens.len() {
        return String::new();
    }
    let end = j.min(tokens.len());
    let mut out = String::new();
    for (k, tok) in tokens.iter().enumerate().take(end).skip(i) {
        out.push_str(&tok.text);
        let is_line_end = k + 1 == end;
        if is_line_end {
            if tok.soft_hyphen_after {
                out.push('-');
            }
        } else if !tok.glue_next {
            out.push(' ');
        }
    }
    out
}

/// Слоговой и дефисный перенос длинных слов (RU и EN) с отделением краевых знаков препинания
/// (`Whaaaaat?!`, `matter-of-factly.`, `smartphone.`) и защитой односложных слов и дифтонгов от разрыва.
pub fn hyphenate_word(word: &str) -> Vec<String> {
    split_word_for_wrap(word).0
}

fn split_word_for_wrap(word: &str) -> (Vec<String>, bool) {
    if word.is_empty() {
        return (vec![word.to_string()], false);
    }

    // 0. Склеенные тире (`WHOAAAA--HEY?!`, `WHOA--SHE'S`, `WHOAAAA—HEY?!`, `Wait—what?!`):
    // делим по границе тире (`—` или `--`), оставляя тире на конце левой части, чтобы
    // пара слов через тире не превращалась в один неделимый блок и не роняла кегль.
    // Защита `any(is_alphanumeric)` не даёт оторвать хвостовую пунктуацию (`WHOAAAAAA--?!`).
    for dash in ["—", "--"] {
        if word.contains(dash) && !word.starts_with(dash) && !word.ends_with(dash) {
            let dash_parts: Vec<&str> = word.split(dash).filter(|p| !p.is_empty()).collect();
            if dash_parts.len() >= 2
                && dash_parts
                    .iter()
                    .all(|p| p.chars().any(|c| c.is_alphanumeric()))
            {
                let mut out = Vec::with_capacity(dash_parts.len() + 2);
                let mut any_scream = false;
                for (i, p) in dash_parts.iter().enumerate() {
                    let is_last = i + 1 == dash_parts.len();
                    if is_scream_stretch_word(p) {
                        let (mut sub, sub_scream) = split_word_for_wrap(p);
                        if sub_scream && sub.len() >= 2 {
                            any_scream = true;
                            if !is_last {
                                if let Some(last_sub) = sub.last_mut() {
                                    last_sub.push_str(dash);
                                }
                            }
                            out.extend(sub);
                            continue;
                        }
                    }
                    if !is_last {
                        out.push(format!("{p}{dash}"));
                    } else {
                        out.push((*p).to_string());
                    }
                }
                return (out, any_scream);
            }
        }
    }

    // Разрешаем слоговой перенос длинных слов с апострофным окончанием ("Something's" -> ["Some", "thing's"], "EVERYTHING'S!"),
    // оставляя короткие стяжения ("don't", "can't", "I'm", "you're") неделимыми!
    if word.contains('\'') || word.contains('’') {
        for apos in ['\'', '’'] {
            if let Some(pos) = word.rfind(apos) {
                let stem = &word[..pos];
                let suffix = &word[pos..]; // напр. "'s", "'ll", "'ve!"
                let suffix_alpha: String = suffix
                    .chars()
                    .filter(|c| c.is_alphabetic())
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                let stem_alpha = stem.chars().filter(|c| c.is_alphabetic()).count();
                if matches!(suffix_alpha.as_str(), "s" | "d" | "ll" | "ve" | "re")
                    && stem_alpha >= 7
                    && !stem.contains('\'')
                    && !stem.contains('’')
                {
                    let (mut parts, is_scream) = split_word_for_wrap(stem);
                    if parts.len() >= 2 {
                        if let Some(last) = parts.last_mut() {
                            last.push_str(suffix);
                        }
                        return (parts, is_scream);
                    }
                }
            }
        }
        return (vec![word.to_string()], false);
    }

    // 1. Составные слова с собственным дефисом ("matter-of-factly", "twenty-nine", "great-granddaughter"):
    // бьём по их дефисам, а сверхдлинные половинки (>= 10 букв, вроде "granddaughter") дополнительно делим по слогам!
    if word.contains('-') && !word.starts_with('-') && !word.ends_with('-') && !word.contains("--")
    {
        let hy_parts: Vec<&str> = word.split('-').filter(|p| !p.is_empty()).collect();
        if hy_parts.len() >= 2 && hy_parts.iter().all(|p| p.chars().count() >= 2) {
            let mut out = Vec::new();
            for (i, p) in hy_parts.iter().enumerate() {
                let is_last = i + 1 == hy_parts.len();
                let alpha_cnt = p.chars().filter(|c| c.is_alphabetic()).count();
                if alpha_cnt >= 10 {
                    let (sub, _) = split_word_for_wrap(p);
                    if sub.len() >= 2 {
                        let sub_len = sub.len();
                        for (si, sp) in sub.into_iter().enumerate() {
                            if si + 1 == sub_len && !is_last {
                                out.push(format!("{sp}-"));
                            } else {
                                out.push(sp);
                            }
                        }
                        continue;
                    }
                }
                if !is_last {
                    out.push(format!("{p}-"));
                } else {
                    out.push((*p).to_string());
                }
            }
            return (out, false);
        }
    }

    // 2. Отделяем ведущую и хвостовую пунктуацию ("Whaaaaaat?!" -> "", "Whaaaaaat", "?!")
    let all_chars: Vec<char> = word.chars().collect();
    let Some(first_alpha) = all_chars.iter().position(|c| c.is_alphabetic()) else {
        return (vec![word.to_string()], false);
    };
    let Some(last_alpha_rev) = all_chars.iter().rev().position(|c| c.is_alphabetic()) else {
        return (vec![word.to_string()], false);
    };
    let last_alpha = all_chars.len() - 1 - last_alpha_rev;
    if last_alpha < first_alpha {
        return (vec![word.to_string()], false);
    }

    let lead: String = all_chars[..first_alpha].iter().collect();
    let core_chars: &[char] = &all_chars[first_alpha..=last_alpha];
    let trail: String = all_chars[(last_alpha + 1)..].iter().collect();

    if !core_chars.iter().all(|c| c.is_alphabetic()) {
        return (vec![word.to_string()], false);
    }

    // Keep short stretched words such as LAAATE! intact. Pure cries may
    // still wrap across lines without a hyphen.
    if core_chars.len() <= 7
        && count_distinct_alpha_ci(core_chars) >= 4
        && longest_char_run(core_chars).0 >= 3
    {
        return (vec![word.to_string()], false);
    }
    if let Some(scream_parts) = split_scream_or_sfx_stretch(&lead, core_chars, &trail) {
        return (scream_parts, true);
    }

    let n = core_chars.len();
    if n < 7 {
        return (vec![word.to_string()], false);
    }

    let is_latin = core_chars.iter().all(|c| c.is_ascii_alphabetic());

    // Запрещаем разрывать односложные слова (обе половины обязаны содержать слоговую гласную)
    let mut cut_points: Vec<usize> = Vec::new();
    if is_latin {
        let low_core: String = core_chars.iter().map(|c| c.to_ascii_lowercase()).collect();

        // 1. Чистые морфологические префиксы английского языка (>= 3 букв)
        for pref in [
            "under", "inter", "super", "trans", "counter", "ultra", "extra", "intro", "retro",
            "hyper", "cyber", "over", "anti", "auto", "semi", "tele", "micro", "multi", "mega",
            "giga", "kilo", "tera", "para", "meta", "abso", "dis", "mis", "pre", "pro", "sub",
            "out", "non",
        ] {
            let plen = pref.len();
            if plen >= 3
                && n >= plen + 4
                && low_core.starts_with(pref)
                && has_spoken_english_vowel(&core_chars[plen..])
            {
                cut_points.push(plen);
                break;
            }
        }

        // 2. Слогораздел по стечениям согласных (VC-CV: `break-fast`, `impor-tant`, `cir-cum-stances`, `black-out`),
        // без разрыва одиночной интервокальной согласной (`coo-perate`, `tho-usand`, `appe-ared`) и без разрыва дифтонгов!
        for i in 2..=(n - 3) {
            if !is_vowel(core_chars[i - 1]) || is_vowel(core_chars[i]) {
                continue;
            }
            if i + 1 >= n || is_vowel(core_chars[i + 1]) {
                continue;
            }
            let pair = format!(
                "{}{}",
                core_chars[i].to_ascii_lowercase(),
                core_chars[i + 1].to_ascii_lowercase()
            );
            let cut_idx = if pair == "ck" {
                i + 2
            } else if matches!(pair.as_str(), "th" | "sh" | "ch" | "ph" | "wh" | "gh") {
                let left_low = &low_core[..i];
                if matches!(left_low, "any" | "some" | "every") {
                    i
                } else {
                    i + 2
                }
            } else if i + 2 < n && !is_vowel(core_chars[i + 2]) {
                let next_pair = format!(
                    "{}{}",
                    core_chars[i + 1].to_ascii_lowercase(),
                    core_chars[i + 2].to_ascii_lowercase()
                );
                if matches!(
                    next_pair.as_str(),
                    "bl" | "br"
                        | "cl"
                        | "cr"
                        | "dr"
                        | "fl"
                        | "fr"
                        | "gl"
                        | "gr"
                        | "pl"
                        | "pr"
                        | "sc"
                        | "sk"
                        | "sl"
                        | "sm"
                        | "sn"
                        | "sp"
                        | "st"
                        | "sw"
                        | "tr"
                        | "tw"
                        | "ch"
                        | "sh"
                        | "th"
                        | "ph"
                        | "wh"
                        | "qu"
                ) {
                    i + 1
                } else {
                    i + 2
                }
            } else {
                i + 1
            };

            if cut_idx >= 3
                && cut_idx <= n - 3
                && core_chars[..cut_idx].iter().any(|&c| is_vowel(c))
                && has_spoken_english_vowel(&core_chars[cut_idx..])
                && cut_points.last().is_none_or(|&prev| cut_idx >= prev + 3)
            {
                cut_points.push(cut_idx);
            }
        }

        // 3. Продуктивные английские суффиксы (`unbeliev-able`, `insane-ly`, `care-lessly`, `apart-ment`)
        for suf in [
            "lessly", "fully", "ingly", "ation", "ition", "able", "ible", "tion", "sion", "ment",
            "ness", "less", "ward", "ship", "ing", "ly",
        ] {
            let slen = suf.len();
            if n >= slen + 4 && low_core.ends_with(suf) {
                let c_idx = n - slen;
                if c_idx >= 3
                    && core_chars[..c_idx].iter().any(|&c| is_vowel(c))
                    && has_spoken_english_vowel(&core_chars[c_idx..])
                {
                    if let Some(&last) = cut_points.last() {
                        if c_idx >= last + 3 {
                            cut_points.push(c_idx);
                        }
                    } else {
                        cut_points.push(c_idx);
                    }
                    break;
                }
            }
        }
    } else {
        for i in 3..=(n - 3) {
            let left_has_vowel = core_chars[..i].iter().any(|&c| is_vowel(c));
            let right_has_vowel = core_chars[i..].iter().any(|&c| is_vowel(c));
            if !left_has_vowel || !right_has_vowel {
                continue;
            }
            if is_vowel(core_chars[i - 1]) && !is_silent_sign(core_chars[i]) {
                let cut_idx = if i < n - 3
                    && !is_vowel(core_chars[i])
                    && !is_vowel(core_chars[i + 1])
                    && !is_silent_sign(core_chars[i + 1])
                {
                    i + 1
                } else {
                    i
                };
                if core_chars[cut_idx..].iter().any(|&c| is_vowel(c))
                    && cut_points.last().is_none_or(|&prev| cut_idx - prev >= 3)
                {
                    cut_points.push(cut_idx);
                }
            }
        }

        if cut_points.is_empty() {
            let mid = n / 2;
            let left_v = core_chars[..mid].iter().any(|&c| is_vowel(c));
            let right_v = core_chars[mid..].iter().any(|&c| is_vowel(c));
            if mid >= 3 && n - mid >= 3 && left_v && right_v && !is_silent_sign(core_chars[mid]) {
                cut_points.push(mid);
            }
        }
    }

    if cut_points.is_empty() {
        return (vec![word.to_string()], false);
    }

    let mut parts = Vec::with_capacity(cut_points.len() + 1);
    let mut start = 0usize;
    for (idx, cp) in cut_points.into_iter().enumerate() {
        let chunk: String = core_chars[start..cp].iter().collect();
        if idx == 0 {
            parts.push(format!("{lead}{chunk}"));
        } else {
            parts.push(chunk);
        }
        start = cp;
    }
    let last_chunk: String = core_chars[start..].iter().collect();
    if parts.is_empty() {
        parts.push(format!("{lead}{last_chunk}{trail}"));
    } else {
        parts.push(format!("{last_chunk}{trail}"));
    }
    (parts, false)
}

/// Приклеивает частицы (`бы`, `ли`, `же`, `то`) к предыдущему слову и связывает однобуквенные предлоги
/// с короткими 1–2-буквенными словами, чтобы они не оставались сиротами на краю строки.
pub fn preprocess_words_no_orphans(line: &str) -> Vec<String> {
    let raw_words: Vec<&str> = line.split_whitespace().collect();
    if raw_words.is_empty() {
        return Vec::new();
    }
    let mut step1: Vec<String> = Vec::with_capacity(raw_words.len());
    for tok in raw_words {
        let clean_low: String = tok
            .chars()
            .filter(|c| c.is_alphabetic())
            .flat_map(|c| c.to_lowercase())
            .collect();
        let is_enclitic = matches!(
            clean_low.as_str(),
            "бы" | "б" | "ли" | "ль" | "же" | "ж" | "то" | "ка"
        ) || matches!(
            tok,
            "—" | "--" | "–" | "!" | "?" | "?!" | "!?" | "..." | "…" | "~" | "♥" | "♡" | "★" | "☆"
        );
        if let Some(prev) = step1.last_mut() {
            if is_enclitic {
                prev.push(' ');
                prev.push_str(tok);
                continue;
            }
        }
        step1.push(tok.to_string());
    }

    let mut merged: Vec<String> = Vec::with_capacity(step1.len());
    let mut i = 0usize;
    while i < step1.len() {
        let tok = &step1[i];
        let clean_low: String = tok
            .trim_matches(|c: char| !c.is_alphabetic())
            .chars()
            .flat_map(|c| c.to_lowercase())
            .collect();
        let has_trailing_punct = tok.ends_with(['.', ',', '!', '?', ';', ':', '…', '»', ')']);
        if i + 1 < step1.len()
            && !has_trailing_punct
            && matches!(
                clean_low.as_str(),
                "в" | "к" | "с" | "у" | "о" | "а" | "и" | "a" | "i"
            )
        {
            let next_alpha_len = step1[i + 1].chars().filter(|c| c.is_alphabetic()).count();
            if (1..=2).contains(&next_alpha_len) {
                merged.push(format!("{tok} {}", step1[i + 1]));
                i += 2;
                continue;
            }
        }
        merged.push(tok.clone());
        i += 1;
    }
    merged
}

/// Проверяет, является ли токен коротким висячим предлогом, союзом или артиклем,
/// который нежелательно оставлять в конце нефинальной строки.
pub fn is_hanging_short_word(tok: &str) -> bool {
    let last_piece = tok.rsplit(' ').next().unwrap_or(tok);
    if last_piece.ends_with(['.', ',', '!', '?', ';', ':', '…', '»', ')']) {
        return false;
    }
    let clean: String = last_piece
        .trim_matches(|c: char| !c.is_alphabetic() && c != '\'' && c != '’')
        .chars()
        .flat_map(|c| c.to_lowercase())
        .collect();
    matches!(
        clean.as_str(),
        "в" | "к"
            | "с"
            | "у"
            | "о"
            | "а"
            | "и"
            | "я"
            | "не"
            | "ни"
            | "на"
            | "но"
            | "по"
            | "за"
            | "из"
            | "от"
            | "до"
            | "об"
            | "ко"
            | "со"
            | "во"
            | "про"
            | "без"
            | "для"
            | "под"
            | "над"
            | "при"
            | "i"
            | "a"
            | "an"
            | "the"
            | "to"
            | "in"
            | "on"
            | "of"
            | "at"
            | "by"
            | "or"
            | "so"
            | "no"
            | "my"
            | "we"
            | "he"
            | "it"
            | "is"
            | "be"
            | "do"
            | "as"
            | "if"
            | "up"
            | "us"
            | "am"
            | "for"
            | "and"
            | "but"
            | "not"
            | "his"
            | "her"
            | "our"
            | "its"
            | "who"
    )
}

#[inline]
pub fn has_clause_break_punct(tok_text: &str) -> bool {
    tok_text.ends_with([',', ';', ':', '…', '—', '.', '!', '?', '»', '"'])
        || tok_text.ends_with("--")
}

#[inline]
pub fn superellipse_factor(k_idx: usize, total_lines: usize) -> f32 {
    if total_lines <= 1 {
        return 1.0;
    }
    if total_lines == 2 {
        return 0.94;
    }
    let t = ((2.0 * (k_idx as f32 + 0.5)) / (total_lines as f32) - 1.0) * 0.78;
    let t_abs = t.abs().min(0.84);
    (1.0 - t_abs.powf(1.85)).powf(1.0 / 1.85).max(0.68)
}

/// Оценивает типографский штраф за перенос на срезе `tokens[j..i]` (линия `k_idx` из `total_k`):
/// возвращает `None`, если переход запрещён (двойной мягкий перенос одного обычного слова).
pub fn wrap_transition_penalty(
    tokens: &[WrapToken],
    j: usize,
    i: usize,
    k_idx: usize,
    total_k: usize,
    forbid_same_word_double_soft_hyphen: bool,
) -> Option<f32> {
    let n = tokens.len();
    let is_last_line = k_idx + 1 == total_k;
    let starts_after_soft_hy = j > 0 && tokens[j - 1].soft_hyphen_after;
    let ends_with_soft_hy = i < n && tokens[i - 1].soft_hyphen_after;

    // 1. Запрещаем/блокируем >= 2 мягких переносов внутри одного и того же обычного слова (`won-der-ful`)
    if starts_after_soft_hy
        && ends_with_soft_hy
        && tokens[j - 1].word_id == tokens[i - 1].word_id
        && !tokens[i - 1].is_scream_split
    {
        if forbid_same_word_double_soft_hyphen {
            return None;
        }
        return Some(100_000.0);
    }

    let mut pen = 0.0f32;
    if ends_with_soft_hy {
        pen += 130.0;
        // Штраф против «лесенки» из двух переносов подряд на соседних строках
        if starts_after_soft_hy {
            pen += 450.0;
        }
    } else if i < n && tokens[i - 1].glue_next {
        // Протяжка крика без дефиса или естественный дефис составного слова
        pen += if tokens[i - 1].is_scream_split {
            4.0
        } else {
            12.0
        };
    }

    if !is_last_line {
        let last_tok = &tokens[i - 1];
        if !last_tok.glue_next && is_hanging_short_word(&last_tok.text) {
            pen += 110.0;
        }
        if !last_tok.glue_next && has_clause_break_punct(&last_tok.text) {
            pen -= 16.0;
        }
    } else if (i - j) == 1 && tokens[j].text.chars().count() <= 3 && j > 0 {
        pen += 55.0;
    }

    Some(pen)
}

/// Проверяет, является ли слово бездефисной звуковой протяжкой / криком / повторяющимся SFX.
pub fn is_scream_stretch_word(word: &str) -> bool {
    let all_chars: Vec<char> = word.chars().collect();
    let Some(first_alpha) = all_chars.iter().position(|c| c.is_alphabetic()) else {
        return false;
    };
    let Some(last_alpha_rev) = all_chars.iter().rev().position(|c| c.is_alphabetic()) else {
        return false;
    };
    let last_alpha = all_chars.len() - 1 - last_alpha_rev;
    if last_alpha < first_alpha {
        return false;
    }
    let core_chars = &all_chars[first_alpha..=last_alpha];
    core_chars.iter().all(|c| c.is_alphabetic())
        && split_scream_or_sfx_stretch("", core_chars, "").is_some()
}

/// Строит поток токенов укладки для одного абзаца: приклеивает предлоги/частицы и разрешает
/// слоговой перенос длинных слов, дефисных композитов и бездефисных звуковых протяжек.
pub fn build_paragraph_wrap_tokens<F: Fn(&str) -> f32>(
    para: &str,
    hyphen_threshold_px: f32,
    allow_soft_hyphen: bool,
    measure_width: F,
) -> (Vec<String>, Vec<WrapToken>) {
    let words = preprocess_words_no_orphans(para);
    let mut tokens: Vec<WrapToken> = Vec::with_capacity(words.len());
    for (word_id, w) in words.iter().enumerate() {
        let has_compound = (w.contains('-') && !w.starts_with('-') && !w.ends_with('-'))
            || (w.contains('—') && !w.starts_with('—') && !w.ends_with('—'));
        let is_scream = is_scream_stretch_word(w);
        let need_split = has_compound
            || ((allow_soft_hyphen || is_scream) && measure_width(w) > hyphen_threshold_px);
        tokens.extend(tokenize_word_for_wrap_with_id(w, need_split, word_id));
    }
    (words, tokens)
}

/// DP-разбивка текста на строки с ромбовидным профилем (края уже середины, без висячих коротких слов и без дефисов внутри строки).
pub fn auto_diamond_wrap_lines<F: Fn(&str) -> f32>(
    text: &str,
    max_width_px: f32,
    measure_width: F,
) -> Vec<String> {
    auto_diamond_wrap_lines_opts(text, max_width_px, true, measure_width)
}

/// 2D-DP разбивка текста на строки с овально-ромбовидным профилем, запретом двойного переноса одного слова
/// и бездефисным разрывом звуковых протяжек (`allow_soft_hyphen`).
pub fn auto_diamond_wrap_lines_opts<F: Fn(&str) -> f32>(
    text: &str,
    max_width_px: f32,
    allow_soft_hyphen: bool,
    measure_width: F,
) -> Vec<String> {
    let clean = text.trim();
    if clean.is_empty() {
        return Vec::new();
    }
    let max_w = max_width_px.max(24.0);
    let mut raw_lines = Vec::new();

    for para in clean.lines() {
        let p_trim = para.trim();
        if p_trim.is_empty() {
            continue;
        }
        let (words, tokens) =
            build_paragraph_wrap_tokens(p_trim, max_w * 0.92, allow_soft_hyphen, &measure_width);
        if words.is_empty() || tokens.is_empty() {
            continue;
        }
        if tokens.len() == 1 {
            raw_lines.push(tokens[0].text.clone());
            continue;
        }

        let n = tokens.len();
        let mut span_w = vec![vec![0.0f32; n + 1]; n];
        for (i, row_w) in span_w.iter_mut().enumerate().take(n) {
            for (j, cell) in row_w.iter_mut().enumerate().take(n + 1).skip(i + 1) {
                let line = join_wrap_tokens(&tokens, i, j);
                *cell = measure_width(&line);
            }
        }

        if span_w[0][n] <= max_w && (words.len() <= 2 || span_w[0][n] <= max_w * 0.78) {
            raw_lines.push(join_wrap_tokens(&tokens, 0, n));
            continue;
        }

        let k_min = ((span_w[0][n] / max_w).ceil() as usize).max(1).min(n);
        let inf = 1.0e12f32;
        let mut best_cost = inf;
        let mut best_lines: Option<Vec<String>> = None;
        let mut first_valid_k: Option<usize> = None;

        for k_lines in k_min..=n {
            if let Some(fk) = first_valid_k {
                if k_lines > fk + 5 {
                    break;
                }
            }
            let mut dp = vec![vec![inf; k_lines + 1]; n + 1];
            let mut parent = vec![vec![usize::MAX; k_lines + 1]; n + 1];
            dp[0][0] = 0.0;
            let mid_idx = (k_lines as f32 - 1.0) * 0.5;

            for k in 1..=k_lines {
                let target_w = max_w * 0.90 * superellipse_factor(k - 1, k_lines);
                for i in k..=(n - (k_lines - k)) {
                    for j in (k - 1..i).rev() {
                        let w = span_w[j][i];
                        let same_word_span = tokens[j].word_id == tokens[i - 1].word_id;
                        if i > j + 1 && w > max_w && !same_word_span {
                            continue;
                        }
                        if dp[j][k - 1] >= inf * 0.5 {
                            continue;
                        }
                        let Some(mut typ_pen) =
                            wrap_transition_penalty(&tokens, j, i, k - 1, k_lines, true)
                        else {
                            continue;
                        };
                        let overflow_pen = if w > max_w {
                            (w - max_w) * 60.0 + 4000.0
                        } else {
                            0.0
                        };
                        let slack = (target_w - w) / max_w;
                        let shape_pen = slack * slack * 110.0;

                        if k >= 2 && k_lines >= 3 {
                            let prev_q = parent[j][k - 1];
                            if prev_q < j {
                                let prev_w = span_w[prev_q][j];
                                if (((k - 1) as f32) <= mid_idx && w < prev_w * 0.88)
                                    || (((k - 1) as f32) > mid_idx && w > prev_w * 1.10)
                                {
                                    typ_pen += 140.0;
                                }
                            }
                        }

                        let cost = dp[j][k - 1] + shape_pen + overflow_pen + typ_pen;
                        if cost < dp[i][k] {
                            dp[i][k] = cost;
                            parent[i][k] = j;
                        }
                    }
                }
            }

            if dp[n][k_lines] >= inf * 0.5 {
                continue;
            }
            if first_valid_k.is_none() {
                first_valid_k = Some(k_lines);
            }
            let total_cost = dp[n][k_lines] + (k_lines as f32) * 16.0;
            if total_cost < best_cost {
                let mut lines = Vec::with_capacity(k_lines);
                let mut cur = n;
                let mut ok = true;
                for k in (1..=k_lines).rev() {
                    let prev = parent[cur][k];
                    if prev >= cur || prev == usize::MAX {
                        ok = false;
                        break;
                    }
                    lines.push(join_wrap_tokens(&tokens, prev, cur));
                    cur = prev;
                }
                if ok && cur == 0 {
                    lines.reverse();
                    best_cost = total_cost;
                    best_lines = Some(lines);
                }
            }
        }

        if let Some(lines) = best_lines {
            raw_lines.extend(lines);
        } else {
            // Аварийная жадная сборка с сохранением запрета на двойной мягкий перенос слова
            let mut line_start = 0usize;
            for idx in 1..=n {
                if idx == n {
                    raw_lines.push(join_wrap_tokens(&tokens, line_start, idx));
                    break;
                }
                let would_double_hy = line_start > 0
                    && tokens[line_start - 1].soft_hyphen_after
                    && tokens[idx - 1].soft_hyphen_after
                    && tokens[line_start - 1].word_id == tokens[idx - 1].word_id
                    && !tokens[idx - 1].is_scream_split;
                let next_cand = join_wrap_tokens(&tokens, line_start, idx + 1);
                if !would_double_hy && measure_width(&next_cand) > max_w {
                    raw_lines.push(join_wrap_tokens(&tokens, line_start, idx));
                    line_start = idx;
                }
            }
        }
    }

    raw_lines
}

#[test]
fn keeps_short_stretched_words_and_apostrophes_whole() {
    for word in ["LAAATE!", "YOU'RE", "Aria…?"] {
        assert_eq!(tokenize_word_for_wrap(word, true).len(), 1);
    }
}
