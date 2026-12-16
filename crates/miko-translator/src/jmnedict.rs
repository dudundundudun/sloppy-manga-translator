use flate2::read::GzDecoder;
use miko_core::GlossaryEntry;
use regex::Regex;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::OnceLock;

const JMNEDICT_TSV_GZ: &[u8] = include_bytes!("../assets/jmnedict_names.tsv.gz");

const MAJOR_PLACES: &[&str] = &[
    "東京",
    "大阪",
    "京都",
    "渋谷",
    "新宿",
    "池袋",
    "秋葉原",
    "横浜",
    "名古屋",
    "札幌",
    "福岡",
    "神戸",
    "広島",
    "仙台",
    "沖縄",
    "北海道",
    "浅草",
    "銀座",
    "原宿",
    "上野",
    "品川",
    "鎌倉",
    "奈良",
    "箱根",
    "熱海",
    "軽井沢",
    "江ノ島",
    "お台場",
    "吉祥寺",
    "下北沢",
    "六本木",
    "表参道",
    "歌舞伎町",
];

#[derive(Debug, Clone, Serialize)]
pub struct JmnedictStats {
    pub surnames: usize,
    pub places: usize,
    pub given_names: usize,
}

pub struct JmnedictDb {
    surnames: HashMap<String, String>,
    places: HashMap<String, String>,
    given_names: HashMap<String, String>,
}

fn age_card_kanji_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"([\u{4E00}-\u{9FFF}々]{2,4})\s*([ァ-ヶー]{2,7}|[\u{4E00}-\u{9FFF}々]{2,3})\s*[（(](\d{1,2})[)）]")
            .expect("valid age_card_kanji_regex")
    })
}

fn self_intro_kanji_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:ボク|僕|俺|オレ|私|あたし|ワタシ)は\s*([\u{4E00}-\u{9FFF}々]{2,4})\s*([ァ-ヶー]{2,7}|[\u{4E00}-\u{9FFF}々]{2,3})?")
            .expect("valid self_intro_kanji_regex")
    })
}

fn kanji_honorific_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"([\u{4E00}-\u{9FFF}々]{2,4})(?:さん|くん|君|ちゃん|様|さま|先生|先輩|センパイ|部長|社長|店長|家|氏|殿|叔母|叔父|伯母|伯父)")
            .expect("valid kanji_honorific_regex")
    })
}

fn kanji_katakana_pair_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"([\u{4E00}-\u{9FFF}々]{2,3})\s*([ァ-ヶー]{2,6})")
            .expect("valid kanji_katakana_pair_regex")
    })
}

fn place_suffix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"([\u{4E00}-\u{9FFF}々]{1,3}(?:村|町|市|県|区|駅|島|山|川|神社))")
            .expect("valid place_suffix_regex")
    })
}

impl JmnedictDb {
    fn from_gz(bytes: &[u8]) -> Self {
        let mut decoder = GzDecoder::new(bytes);
        let mut text = String::new();
        decoder
            .read_to_string(&mut text)
            .expect("valid builtin jmnedict_names.tsv.gz");

        let mut surnames = HashMap::with_capacity(80_000);
        let mut places = HashMap::with_capacity(50_000);
        let mut given_names = HashMap::with_capacity(4_000);

        for line in text.lines() {
            let mut parts = line.split('\t');
            let (Some(kind), Some(kanji), Some(romaji)) =
                (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            if kanji.is_empty() || romaji.is_empty() {
                continue;
            }
            match kind {
                "S" => {
                    surnames.insert(kanji.to_string(), romaji.to_string());
                }
                "P" => {
                    places.insert(kanji.to_string(), romaji.to_string());
                }
                "G" => {
                    given_names.insert(kanji.to_string(), romaji.to_string());
                }
                _ => {}
            }
        }

        Self {
            surnames,
            places,
            given_names,
        }
    }

    pub fn stats(&self) -> JmnedictStats {
        JmnedictStats {
            surnames: self.surnames.len(),
            places: self.places.len(),
            given_names: self.given_names.len(),
        }
    }

    pub fn lookup_surname(&self, kanji: &str) -> Option<&str> {
        self.surnames.get(kanji.trim()).map(String::as_str)
    }

    pub fn lookup_place(&self, kanji: &str) -> Option<&str> {
        self.places.get(kanji.trim()).map(String::as_str)
    }

    pub fn lookup_given(&self, kanji: &str) -> Option<&str> {
        self.given_names.get(kanji.trim()).map(String::as_str)
    }

    pub fn lookup_any(&self, kanji: &str) -> Option<&str> {
        let k = kanji.trim();
        self.lookup_surname(k)
            .or_else(|| self.lookup_given(k))
            .or_else(|| self.lookup_place(k))
    }

    /// Контекстное извлечение японских фамилий, имён и топонимов из реплик главы.
    /// Работает только в надёжных именных/географических контекстах (карточка с возрастом,
    /// самопредставление, суффикс `-さん/-くん/-ちゃん/-先生`, пара `Кандзи+Катакана`, крупные города
    /// и географические суффиксы), чтобы не перехватывать обычные слова.
    pub fn extract_name_locks(
        &self,
        lines: &[String],
        user_glossary: &[GlossaryEntry],
    ) -> Vec<GlossaryEntry> {
        let user_srcs: HashSet<&str> = user_glossary.iter().map(|g| g.src.trim()).collect();
        let mut out: Vec<GlossaryEntry> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        const MAX_LOCKS: usize = 18;

        let mut push_lock = |kanji: &str, reading: &str| {
            if out.len() >= MAX_LOCKS || kanji.is_empty() || reading.is_empty() {
                return;
            }
            if user_srcs.contains(kanji) || !seen.insert(kanji.to_string()) {
                return;
            }
            out.push(GlossaryEntry {
                src: kanji.to_string(),
                dst: reading.to_string(),
                note: format!("auto-lock:jmnedict; romaji={reading}"),
            });
        };

        for line in lines {
            // 1. Карточки знакомства с возрастом: `小村ハナ(14)`, `佐藤美咲(17)`
            for caps in age_card_kanji_regex().captures_iter(line) {
                let Ok(age) = caps.get(3).map(|m| m.as_str()).unwrap_or("").parse::<u8>() else {
                    continue;
                };
                if !(6..=95).contains(&age) {
                    continue;
                }
                if let Some(k1) = caps.get(1).map(|m| m.as_str()) {
                    if let Some(r) = self.lookup_surname(k1) {
                        push_lock(k1, r);
                    }
                }
                if let Some(k2) = caps.get(2).map(|m| m.as_str()) {
                    if let Some(r) = self.lookup_given(k2) {
                        push_lock(k2, r);
                    }
                }
            }

            // 2. Самопредставление: `ボクは堀田キュウジ`, `俺は佐藤健太`
            for caps in self_intro_kanji_regex().captures_iter(line) {
                if let Some(k1) = caps.get(1).map(|m| m.as_str()) {
                    if let Some(r) = self.lookup_surname(k1) {
                        push_lock(k1, r);
                    } else if let Some(r) = self.lookup_given(k1) {
                        push_lock(k1, r);
                    }
                }
                if let Some(k2) = caps.get(2).map(|m| m.as_str()) {
                    if let Some(r) = self.lookup_given(k2) {
                        push_lock(k2, r);
                    }
                }
            }

            // 3. Обращения с суффиксами: `小村さん`, `堀田くん`, `美咲ちゃん`, `佐藤先生`
            for caps in kanji_honorific_regex().captures_iter(line) {
                if let Some(k) = caps.get(1).map(|m| m.as_str()) {
                    if let Some(r) = self.lookup_surname(k).or_else(|| self.lookup_given(k)) {
                        push_lock(k, r);
                    }
                }
            }

            // 4. Пара `Кандзи-фамилия + Катакана-имя`: `堀田キュウジ`, `小村ユキエ`
            for caps in kanji_katakana_pair_regex().captures_iter(line) {
                let Some(k) = caps.get(1).map(|m| m.as_str()) else {
                    continue;
                };
                let Some(kata) = caps.get(2).map(|m| m.as_str()) else {
                    continue;
                };
                if crate::names::is_valid_katakana_given_name(kata) {
                    if let Some(r) = self.lookup_surname(k) {
                        push_lock(k, r);
                    }
                }
            }

            // 5. Известные города и топонимы Японии
            for &city in MAJOR_PLACES {
                if line.contains(city) {
                    if let Some(r) = self.lookup_place(city) {
                        push_lock(city, r);
                    }
                }
            }
            for caps in place_suffix_regex().captures_iter(line) {
                if let Some(pl) = caps.get(1).map(|m| m.as_str()) {
                    if let Some(r) = self.lookup_place(pl) {
                        push_lock(pl, r);
                    }
                }
            }
        }

        out
    }
}

pub fn builtin_jmnedict_db() -> &'static JmnedictDb {
    static DB: OnceLock<JmnedictDb> = OnceLock::new();
    DB.get_or_init(|| JmnedictDb::from_gz(JMNEDICT_TSV_GZ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jmnedict_loads_and_resolves_primary_surnames_and_places() {
        let db = builtin_jmnedict_db();
        let st = db.stats();
        assert!(st.surnames >= 70_000);
        assert!(st.places >= 40_000);
        assert_eq!(db.lookup_surname("堀田"), Some("Hotta"));
        assert_eq!(db.lookup_surname("小村"), Some("Komura"));
        assert_eq!(db.lookup_surname("小林"), Some("Kobayashi"));
        assert_eq!(db.lookup_surname("井上"), Some("Inoue"));
        assert_eq!(db.lookup_surname("佐藤"), Some("Sato"));
        assert_eq!(db.lookup_place("東京"), Some("Tokyo"));
        assert_eq!(db.lookup_place("秋葉原"), Some("Akihabara"));
    }

    #[test]
    fn jmnedict_context_extractor_locks_benchmark_surnames_without_false_positives() {
        let db = builtin_jmnedict_db();
        let lines = vec![
            "ボクは堀田キュウジ\nC学Ⅱ年".to_string(),
            "小村ハナ(14)\n同い年のいとこ\n初顔合わせ".to_string(),
            "小村ユキエ(38)\n叔母・旦那は\n単身赴任中".to_string(),
            "秋葉原で買ったよ".to_string(),
            "普通の会話です、大丈夫".to_string(),
        ];
        let locks = db.extract_name_locks(&lines, &[]);
        assert!(locks.iter().any(|g| g.src == "堀田" && g.dst == "Hotta"));
        assert!(locks.iter().any(|g| g.src == "小村" && g.dst == "Komura"));
        assert!(locks.iter().any(|g| g.src == "秋葉原" && g.dst == "Akihabara"));
        assert!(locks.iter().all(|g| g.note.starts_with("auto-lock:jmnedict")));
        assert!(!locks.iter().any(|g| g.src == "普通" || g.src == "会話"));

        // Пользовательский глоссарий имеет приоритет
        let user = vec![GlossaryEntry {
            src: "堀田".into(),
            dst: "Horita-Custom".into(),
            note: String::new(),
        }];
        let locks2 = db.extract_name_locks(&lines, &user);
        assert!(!locks2.iter().any(|g| g.src == "堀田"));
    }
}
