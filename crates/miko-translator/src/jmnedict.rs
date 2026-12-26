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

/// Частые нарицательные кандзи-слова, которые встречаются среди 80K редких фамилий/имён JMnedict,
/// но в обычном диалоге манги почти всегда являются обычными существительными/наречиями, а не именами людей.
const COMMON_NON_NAME_KANJI: &[&str] = &[
    "未来",
    "過去",
    "現在",
    "空中",
    "天空",
    "宇宙",
    "地球",
    "世界",
    "自然",
    "人間",
    "人類",
    "普通",
    "特別",
    "一般",
    "本当",
    "実際",
    "事実",
    "現実",
    "理想",
    "想像",
    "妄想",
    "記憶",
    "意識",
    "感覚",
    "感情",
    "気持",
    "心境",
    "事情",
    "理由",
    "原因",
    "結果",
    "意味",
    "目的",
    "目標",
    "計画",
    "予定",
    "約束",
    "秘密",
    "極秘",
    "任務",
    "仕事",
    "勉強",
    "練習",
    "特訓",
    "経験",
    "体験",
    "知識",
    "技術",
    "能力",
    "資格",
    "才能",
    "天才",
    "秀才",
    "馬鹿",
    "変態",
    "痴漢",
    "犯罪",
    "事件",
    "事故",
    "問題",
    "解決",
    "確認",
    "準備",
    "開始",
    "終了",
    "時間",
    "期間",
    "瞬間",
    "毎日",
    "今日",
    "明日",
    "昨日",
    "今年",
    "去年",
    "来年",
    "最初",
    "最後",
    "最近",
    "永遠",
    "一生",
    "生涯",
    "人生",
    "生活",
    "日常",
    "普段",
    "場所",
    "空間",
    "部屋",
    "自宅",
    "実家",
    "家族",
    "両親",
    "父親",
    "母親",
    "兄弟",
    "姉妹",
    "親戚",
    "友達",
    "友人",
    "親友",
    "仲間",
    "相手",
    "自分",
    "本人",
    "他人",
    "別人",
    "隣人",
    "恋人",
    "彼女",
    "彼氏",
    "子供",
    "大人",
    "老人",
    "少年",
    "少女",
    "青年",
    "男性",
    "女性",
    "男子",
    "女子",
    "夫婦",
    "親子",
    "生徒",
    "学生",
    "先生",
    "先輩",
    "後輩",
    "上司",
    "部下",
    "同僚",
    "社長",
    "部長",
    "店長",
    "店員",
    "医者",
    "患者",
    "警察",
    "刑事",
    "探偵",
    "博士",
    "教授",
    "主人",
    "旦那",
    "奥様",
    "叔母",
    "叔父",
    "伯母",
    "伯父",
    "祖母",
    "祖父",
    "息子",
    "従兄弟",
    "幼馴染",
    "同級生",
    "学校",
    "教室",
    "学園",
    "学院",
    "大学",
    "高校",
    "中学",
    "小学",
    "会社",
    "職場",
    "病院",
    "公園",
    "商店",
    "食堂",
    "旅館",
    "温泉",
    "神社",
    "都会",
    "田舎",
    "地元",
    "故郷",
    "外国",
    "日本",
    "写真",
    "動画",
    "映画",
    "漫画",
    "小説",
    "音楽",
    "料理",
    "食事",
    "朝食",
    "昼食",
    "夕食",
    "弁当",
    "風呂",
    "掃除",
    "洗濯",
    "買物",
    "電話",
    "携帯",
    "電車",
    "階段",
    "玄関",
    "廊下",
    "屋上",
    "裏山",
    "沢山",
    "全部",
    "全体",
    "一部",
    "半分",
    "両方",
    "一番",
    "大丈夫",
    "一緒",
    "一人",
    "二人",
    "三人",
    "全員",
    "誰か",
    "何か",
    "何処",
    "身体",
    "健康",
    "病気",
    "怪我",
    "性別",
    "年齢",
    "身長",
    "体重",
    "服装",
    "下着",
    "制服",
    "水着",
    "眼鏡",
    "指輪",
    "時計",
    "財布",
    "道具",
    "機械",
    "装置",
    "薬品",
    "性行為",
    "行為",
    "関係",
    "状態",
    "状況",
    "環境",
    "時代",
    "歴史",
    "変化",
    "異常",
    "矛盾",
    "現象",
    "存在",
    "正体",
    "名前",
    "名字",
    "発言",
    "言葉",
    "会話",
    "相談",
    "説明",
    "質問",
    "返事",
    "謝罪",
    "反省",
    "決意",
    "覚悟",
    "安心",
    "心配",
    "不安",
    "恐怖",
    "緊張",
    "興奮",
    "快感",
    "快楽",
    "絶頂",
    "我慢",
    "無理",
    "限界",
    "必死",
    "真剣",
    "本気",
    "冗談",
    "真実",
    "偶然",
    "必然",
    "当然",
    "突然",
    "自由",
    "平和",
    "幸福",
    "不幸",
    "運命",
    "奇跡",
    "魔法",
    "勇者",
    "魔王",
    "王子",
    "騎士",
    "冒険",
    "勝負",
    "勝利",
    "敗北",
    "最強",
    "最弱",
    "最年少",
    "最高",
    "最低",
    "最大",
    "最小",
    "完璧",
    "優秀",
    "立派",
    "素敵",
    "可愛",
    "美人",
    "美少女",
    "素直",
    "正直",
    "真面目",
    "親切",
    "丁寧",
    "失礼",
    "迷惑",
    "邪魔",
    "危険",
    "安全",
    "重要",
    "必要",
    "不要",
    "可能",
    "不可能",
    "成功",
    "失敗",
    "成長",
    "進化",
    "改造",
    "操作",
    "研究",
    "実験",
    "調査",
    "観察",
    "検査",
    "治療",
    "教育",
    "訓練",
    "指導",
    "命令",
    "禁止",
    "許可",
    "契約",
    "条件",
    "交換",
    "報酬",
    "悪戯",
    "本音",
    "建前",
    "常識",
    "非常識",
    "現実主義",
    "超天才",
    "超天才児",
    "未来人",
    "宇宙人",
    "一般人",
    "社会人",
    "日本人",
    "外国人",
    "素人",
    "玄人",
    "新人",
    "変人",
    "悪人",
    "善人",
    "犯人",
    "証人",
    "客人",
    "お客",
    "お客様",
    "物心",
    "大家",
    "主婦",
];

/// Нарицательные существительные с географическими иероглифами на конце (`山`/`川`/`島`/`町`/`村`/`市`/`区`/`駅`/`県`),
/// которые НЕ являются топонимами (`沢山` = «много», `裏山` = «холм позади», `都市` = «город», `地区` = «район»).
const COMMON_NON_PLACE_WORDS: &[&str] = &[
    "沢山",
    "裏山",
    "火山",
    "登山",
    "高山",
    "雪山",
    "氷山",
    "鉱山",
    "奥山",
    "里山",
    "小山",
    "大山",
    "本山",
    "外山",
    "築山",
    "下山",
    "入山",
    "閉山",
    "開山",
    "全山",
    "連山",
    "深山",
    "遠山",
    "名山",
    "霊山",
    "小川",
    "大川",
    "河川",
    "支川",
    "本川",
    "半島",
    "孤島",
    "離島",
    "小島",
    "大島",
    "列島",
    "本島",
    "無人島",
    "宝島",
    "南島",
    "北島",
    "諸島",
    "群島",
    "絶島",
    "浮島",
    "下町",
    "横町",
    "裏町",
    "新町",
    "本町",
    "港町",
    "城下町",
    "温泉町",
    "田舎町",
    "宿場町",
    "門前町",
    "農村",
    "漁村",
    "山村",
    "寒村",
    "廃村",
    "隣村",
    "孤村",
    "僻村",
    "全村",
    "一村",
    "都市",
    "夜市",
    "朝市",
    "闇市",
    "古市",
    "花市",
    "互市",
    "地区",
    "校区",
    "学区",
    "特区",
    "住区",
    "市区",
    "禁区",
    "戦区",
    "管区",
    "選挙区",
    "隣駅",
    "無人駅",
    "終着駅",
    "始発駅",
    "主要駅",
    "最寄駅",
    "隣県",
    "他県",
    "全県",
    "県内",
    "近県",
    "各県",
    "大神社",
    "小神社",
];

fn is_common_non_name_kanji(word: &str) -> bool {
    COMMON_NON_NAME_KANJI.contains(&word)
}

fn is_common_non_place_word(word: &str) -> bool {
    COMMON_NON_PLACE_WORDS.contains(&word)
}

fn is_explicit_kanji_intro_tail(tail: &str) -> bool {
    let t = tail.trim_start_matches([' ', '\t', '　']);
    const EXPLICIT_INTRO: &[&str] = &[
        "と言います",
        "といいます",
        "っていいます",
        "と申します",
        "ですっ",
        "ですよ",
        "ですね",
        "です",
        "だよ",
        "だね",
        "だぞ",
    ];
    EXPLICIT_INTRO.iter().any(|ok| t.starts_with(ok))
}

fn age_card_kanji_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[^\u{4E00}-\u{9FFF}々])([\u{4E00}-\u{9FFF}々]{2,})\s*([ァ-ヶー]{2,}|[\u{4E00}-\u{9FFF}々]{2,})\s*[（(](\d{1,2})[)）]")
            .expect("valid age_card_kanji_regex")
    })
}

fn self_intro_kanji_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:ボク|僕|俺|オレ|私|あたし|ワタシ)は\s*([\u{4E00}-\u{9FFF}々]{2,})(?:\s*([ァ-ヶー]{2,}|[\u{4E00}-\u{9FFF}々]{2,}))?")
            .expect("valid self_intro_kanji_regex")
    })
}

/// Проверенные чтения частых 1-иероглифных личных имён, отсутствующих в сжатом `jmnedict_names.tsv.gz`.
/// Используются только при >= 3 вхождениях с именным суффиксом `ちゃん`/`くん`/`君`.
const COMMON_SINGLE_KANJI_GIVEN_NAMES: &[(&str, &str)] = &[
    ("苺", "Ichigo"),
    ("葵", "Aoi"),
    ("凛", "Rin"),
    ("杏", "Anzu"),
    ("楓", "Kaede"),
    ("桜", "Sakura"),
    ("椿", "Tsubaki"),
    ("茜", "Akane"),
    ("栞", "Shiori"),
    ("雫", "Shizuku"),
    ("瞳", "Hitomi"),
    ("蓮", "Ren"),
    ("翔", "Sho"),
    ("湊", "Minato"),
    ("樹", "Itsuki"),
    ("陸", "Riku"),
    ("隼", "Hayato"),
    ("誠", "Makoto"),
    ("健", "Ken"),
    ("亮", "Ryo"),
    ("剛", "Tsuyoshi"),
    ("悟", "Satoru"),
    ("薫", "Kaoru"),
    ("忍", "Shinobu"),
    ("司", "Tsukasa"),
    ("光", "Hikaru"),
    ("萌", "Moe"),
    ("晶", "Akira"),
    ("雅", "Miyabi"),
    ("藍", "Ai"),
    ("蛍", "Hotaru"),
    ("翼", "Tsubasa"),
];

fn lookup_single_kanji_given_fallback(kanji: &str) -> Option<&'static str> {
    COMMON_SINGLE_KANJI_GIVEN_NAMES
        .iter()
        .find_map(|&(k, r)| (k == kanji).then_some(r))
}

fn normalize_long_vowel_key(romaji: &str) -> String {
    let lower = romaji.trim().to_ascii_lowercase();
    if lower.is_empty() || !lower.bytes().all(|b| b.is_ascii_alphabetic()) {
        return String::new();
    }
    lower
        .replace("uu", "u")
        .replace("ou", "o")
        .replace("oo", "o")
        .replace("aa", "a")
        .replace("ii", "i")
        .replace("ee", "e")
}

fn is_katakana_src(src: &str) -> bool {
    !src.is_empty()
        && src
            .chars()
            .all(|c| ('\u{30A1}'..='\u{30FA}').contains(&c) || matches!(c, 'ー' | '・'))
}

fn bare_kanji_name_mention_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:^|[^\u{4E00}-\u{9FFF}々]|今日|明日|昨日)([\u{4E00}-\u{9FFF}]{2,3})(?:は|が|を|の|に|へ|と|も|編|、|。|）|\)|歳|$)",
        )
        .expect("valid bare_kanji_name_mention_regex")
    })
}

fn kanji_honorific_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[^\u{4E00}-\u{9FFF}々])([\u{4E00}-\u{9FFF}々]{2,})(?:さん|くん|君|ちゃん|様|さま|先生|先輩|センパイ|部長|社長|店長|家|氏|殿|叔母|叔父|伯母|伯父)")
            .expect("valid kanji_honorific_regex")
    })
}

fn kanji_katakana_pair_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Захватываем полные токены кандзи и катаканы, чтобы длинные заимствования не обрезались
        Regex::new(r"(?:^|[^\u{4E00}-\u{9FFF}々])([\u{4E00}-\u{9FFF}々]{2,})\s*([ァ-ヶー]{2,})")
            .expect("valid kanji_katakana_pair_regex")
    })
}

fn place_suffix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[^\u{4E00}-\u{9FFF}々])([\u{4E00}-\u{9FFF}々]{1,4}(?:村|町|市|県|区|駅|島|山|川|神社))")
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
        // Собираем однозначные уже зафиксированные катакана-имена (`ユーコ=Yuuko`, `ヨーコ=Yooko`),
        // чтобы кандзи-варианты (`裕子`, `陽子`) не расходились в написании (Yuko/Yuuko, Youko/Yooko).
        let mut locked_by_norm: HashMap<String, Option<String>> = HashMap::new();
        for g in user_glossary {
            let src = g.src.trim();
            let dst = g.dst.trim();
            if !is_katakana_src(src) || dst.is_empty() {
                continue;
            }
            let key = normalize_long_vowel_key(dst);
            if key.len() < 3 {
                continue;
            }
            locked_by_norm
                .entry(key)
                .and_modify(|slot| {
                    if slot.as_deref() != Some(dst) {
                        *slot = None;
                    }
                })
                .or_insert_with(|| Some(dst.to_string()));
        }
        let align_to_locked_spelling = |reading: &str| -> String {
            let key = normalize_long_vowel_key(reading);
            locked_by_norm
                .get(&key)
                .and_then(Option::as_deref)
                .unwrap_or(reading)
                .to_string()
        };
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
                    if (2..=4).contains(&k1.chars().count()) && !is_common_non_name_kanji(k1) {
                        if let Some(r) = self.lookup_surname(k1) {
                            push_lock(k1, r);
                        }
                    }
                }
                if let Some(k2) = caps.get(2).map(|m| m.as_str()) {
                    if (2..=3).contains(&k2.chars().count()) && !is_common_non_name_kanji(k2) {
                        if let Some(r) = self.lookup_given(k2) {
                            let aligned = align_to_locked_spelling(r);
                            push_lock(k2, &aligned);
                        }
                    }
                }
            }

            // 2. Самопредставление: `ボクは堀田キュウジ`, `俺は佐藤健太`, `私は佐藤です`
            // Исключает обычные фразы вроде `私は未来から来ました` или `あたしは空中に…`
            for caps in self_intro_kanji_regex().captures_iter(line) {
                let Some(m1) = caps.get(1) else {
                    continue;
                };
                let k1 = m1.as_str();
                if !(2..=4).contains(&k1.chars().count()) || is_common_non_name_kanji(k1) {
                    continue;
                }
                if let Some(m2) = caps.get(2) {
                    let k2 = m2.as_str();
                    let tail = &line[m2.end()..];
                    if !crate::names::is_valid_self_intro_tail(tail) {
                        continue;
                    }
                    let k2_is_kata_name = crate::names::is_valid_katakana_given_name(k2);
                    let k2_kanji_reading = if !k2_is_kata_name
                        && (2..=3).contains(&k2.chars().count())
                        && !is_common_non_name_kanji(k2)
                    {
                        self.lookup_given(k2)
                    } else {
                        None
                    };
                    if k2_is_kata_name || k2_kanji_reading.is_some() {
                        if let Some(r) = self.lookup_surname(k1) {
                            push_lock(k1, r);
                        }
                        if let Some(r2) = k2_kanji_reading {
                            let aligned = align_to_locked_spelling(r2);
                            push_lock(k2, &aligned);
                        }
                    }
                } else {
                    let tail = &line[m1.end()..];
                    if is_explicit_kanji_intro_tail(tail) {
                        if let Some(r) = self.lookup_surname(k1).or_else(|| self.lookup_given(k1)) {
                            let aligned = align_to_locked_spelling(r);
                            push_lock(k1, &aligned);
                        }
                    }
                }
            }

            // 3. Обращения с суффиксами: `小村さん`, `堀田くん`, `美咲ちゃん`, `双葉ちゃん`, `佐藤先生`
            for caps in kanji_honorific_regex().captures_iter(line) {
                if let Some(k) = caps.get(1).map(|m| m.as_str()) {
                    if (2..=4).contains(&k.chars().count()) && !is_common_non_name_kanji(k) {
                        if let Some(r) = self.lookup_surname(k).or_else(|| self.lookup_given(k)) {
                            let aligned = align_to_locked_spelling(r);
                            push_lock(k, &aligned);
                        }
                    }
                }
            }

            // 4. Пара `Кандзи-фамилия + Катакана-имя`: `堀田キュウジ`, `小村ユキエ`
            for caps in kanji_katakana_pair_regex().captures_iter(line) {
                let Some(k) = caps.get(1).map(|m| m.as_str()) else {
                    continue;
                };
                let Some(m_kata) = caps.get(2) else {
                    continue;
                };
                let kata = m_kata.as_str();
                let tail = &line[m_kata.end()..];
                let looks_like_loanword_usage =
                    ["する", "した", "して", "され", "用", "的", "風", "感"]
                        .iter()
                        .any(|p| tail.starts_with(p));
                if !looks_like_loanword_usage
                    && (2..=3).contains(&k.chars().count())
                    && !is_common_non_name_kanji(k)
                    && crate::names::is_valid_katakana_given_name(kata)
                {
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
                    if is_common_non_place_word(pl) || is_common_non_name_kanji(pl) {
                        continue;
                    }
                    // Для 2-иероглифных слов с широкими суффиксами (`山`, `川`, `島`, `町`, `市`, `区`)
                    // слишком много нарицательных существительных (`沢山`, `裏山`, `火山`, `小川`, `都市`, `地区`),
                    // поэтому требуем >= 3 иероглифов (крупные 2-иероглифные города уже покрыты `MAJOR_PLACES`).
                    let ambiguous_suffix = pl.ends_with(['山', '川', '島', '町', '市', '区']);
                    if ambiguous_suffix && pl.chars().count() < 3 {
                        continue;
                    }
                    if let Some(r) = self.lookup_place(pl) {
                        push_lock(pl, r);
                    }
                }
            }
        }

        // 3b. Частые (`>= 3` раз) 1-иероглифные личные имена с `ちゃん`/`くん`/`君` (`苺ちゃん` -> `Ichigo`)
        for (k, _) in crate::names::extract_frequent_single_kanji_honorific_candidates(lines, 3) {
            if let Some(r) = self
                .lookup_given(&k)
                .or_else(|| lookup_single_kanji_given_fallback(&k))
            {
                let aligned = align_to_locked_spelling(r);
                push_lock(&k, &aligned);
            }
        }

        // 3c. Консервативная привязка кандзи-имён (`裕子`, `陽子`) к уже зафиксированным катакана-именам
        // (`ユーコ=Yuuko`, `ヨーコ=Yooko`) при совпадении нормализованного чтения и >= 2 упоминаний.
        if locked_by_norm.values().any(Option::is_some) {
            let mut mention_counts: HashMap<String, usize> = HashMap::new();
            for line in lines {
                for caps in bare_kanji_name_mention_regex().captures_iter(line) {
                    if let Some(m) = caps.get(1) {
                        let k = m.as_str();
                        if !is_common_non_name_kanji(k) && !user_srcs.contains(k) {
                            *mention_counts.entry(k.to_string()).or_insert(0) += 1;
                        }
                    }
                }
            }
            let mut matched_kanji: Vec<(String, usize, String)> = mention_counts
                .into_iter()
                .filter_map(|(k, c)| {
                    if c < 2 {
                        return None;
                    }
                    let r = self.lookup_given(&k)?;
                    let key = normalize_long_vowel_key(r);
                    let existing = locked_by_norm.get(&key).and_then(Option::as_deref)?;
                    Some((k, c, existing.to_string()))
                })
                .collect();
            matched_kanji.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (k, _, existing_dst) in matched_kanji {
                push_lock(&k, &existing_dst);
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
        assert!(locks
            .iter()
            .any(|g| g.src == "秋葉原" && g.dst == "Akihabara"));
        assert!(locks
            .iter()
            .all(|g| g.note.starts_with("auto-lock:jmnedict")));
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

    #[test]
    fn jmnedict_rejects_common_nouns_in_self_intro_and_place_suffixes_while_keeping_real_names() {
        let db = builtin_jmnedict_db();
        let lines = vec![
            "私は未来から来ました".to_string(),
            "あたしは空中に立体映像がでてくる小さいテレビやったからなぁ…".to_string(),
            "裏山のこの辺なら■も来ないかな…".to_string(),
            "裕子のおまたから沢山のお汁がでていました…".to_string(),
            "双葉ちゃんって言うのか".to_string(),
            "僕は本当はユーコちゃんにこんな事したくない".to_string(),
            "俺は男だろ性別違うじゃん!".to_string(),
        ];
        let locks = db.extract_name_locks(&lines, &[]);
        assert!(
            locks.iter().any(|g| g.src == "双葉" && g.dst == "Futaba"),
            "real given name 双葉ちゃん should still lock: {locks:?}"
        );
        for bad in ["未来", "空中", "裏山", "沢山", "本当"] {
            assert!(
                !locks.iter().any(|g| g.src == bad),
                "common word `{bad}` must NOT be auto-locked by JMnedict: {locks:?}"
            );
        }
    }

    #[test]
    fn jmnedict_locks_frequent_single_kanji_names_and_aligns_kanji_spelling_to_katakana_lock() {
        let db = builtin_jmnedict_db();
        let lines = vec![
            "い…苺ちゃん!始めまして!".to_string(),
            "苺ちゃん気持ちいい?".to_string(),
            "苺ちゃん大丈夫かい!".to_string(),
            // Kinship / pronoun / common 1-kanji words must NOT lock even >= 3 times
            "母ちゃん!母ちゃん!母ちゃん!".to_string(),
            "兄ちゃん!兄ちゃん!兄ちゃん!".to_string(),
            "赤ちゃんだ!赤ちゃん!赤ちゃん!".to_string(),
            "誰ちゃん?誰ちゃん?誰ちゃん?".to_string(),
            "猫ちゃん!猫ちゃん!猫ちゃん!".to_string(),
            // Bare kanji matching existing katakana locks
            "今日裕子は未来人に会いました".to_string(),
            "裕子の所にも来るとは".to_string(),
            "陽子の家はあっち".to_string(),
            "今日陽子はタイムトラベラーに会いました".to_string(),
            // Only 1 mention of rare variant should not lock
            "洋子編おしまい".to_string(),
        ];
        let existing_locks = vec![
            GlossaryEntry {
                src: "ユーコ".into(),
                dst: "Yuuko".into(),
                note: "auto-lock:chapter-intro".into(),
            },
            GlossaryEntry {
                src: "ヨーコ".into(),
                dst: "Yooko".into(),
                note: "auto-lock:chapter-intro".into(),
            },
        ];
        let locks = db.extract_name_locks(&lines, &existing_locks);
        assert!(
            locks.iter().any(|g| g.src == "苺" && g.dst == "Ichigo"),
            "frequent 苺ちゃん should lock as Ichigo: {locks:?}"
        );
        assert!(
            locks.iter().any(|g| g.src == "裕子" && g.dst == "Yuuko"),
            "裕子 should align to Yuuko: {locks:?}"
        );
        assert!(
            locks.iter().any(|g| g.src == "陽子" && g.dst == "Yooko"),
            "陽子 should align to Yooko: {locks:?}"
        );
        for bad in ["母", "兄", "赤", "誰", "猫", "洋子"] {
            assert!(
                !locks.iter().any(|g| g.src == bad),
                "`{bad}` must NOT lock: {locks:?}"
            );
        }

        // User override always wins for single-kanji names
        let mut with_user = existing_locks;
        with_user.push(GlossaryEntry {
            src: "苺".into(),
            dst: "Ichika".into(),
            note: String::new(),
        });
        let locks_user = db.extract_name_locks(&lines, &with_user);
        assert!(!locks_user.iter().any(|g| g.src == "苺"));

        // Below threshold (< 3) must NOT lock single-kanji name
        let short_lines = vec!["苺ちゃん!".to_string(), "苺ちゃん?".to_string()];
        let locks_short = db.extract_name_locks(&short_lines, &[]);
        assert!(!locks_short.iter().any(|g| g.src == "苺"));
    }
}
