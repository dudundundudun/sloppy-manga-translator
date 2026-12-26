use crate::canon::{builtin_canon_en, CanonCategory};
use miko_core::GlossaryEntry;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

const BUILTIN_FANDOM_JSON: &str = include_str!("../assets/fandom_names.json");

/// Стоп-лист частых нарицательных слов катаканой, которые НЕ являются именами персонажей.
const KATAKANA_STOPLIST: &[&str] = &[
    "セックス",
    "エッチ",
    "エロ",
    "エルフ",
    "ドワーフ",
    "シスター",
    "ナース",
    "ビキニ",
    "マイクロビキニ",
    "ネコミミ",
    "バニー",
    "メイド",
    "コスプレ",
    "キス",
    "キッス",
    "フェラ",
    "フェラチオ",
    "クンニ",
    "パイズリ",
    "手コキ",
    "足コキ",
    "アナル",
    "チンポ",
    "チンコ",
    "チンチン",
    "マンコ",
    "オマンコ",
    "オナニー",
    "ザーメン",
    "アソコ",
    "デカブツ",
    "デカチン",
    "デカマラ",
    "キツキツ",
    "バック",
    "スタイル",
    "タイトル",
    "オーケー",
    "ベッド",
    "ホテル",
    "トイレ",
    "シャワー",
    "コンドーム",
    "ゴム",
    "バイブ",
    "ローター",
    "ミルク",
    "パンツ",
    "ブラジャー",
    "スカート",
    "モンスター",
    "スライム",
    "ゴブリン",
    "オーク",
    "ドラゴン",
    "マジック",
    "パーティー",
    "パーティ",
    "ダンジョン",
    "ギルド",
    "クエスト",
    "スキル",
    "レベル",
    "ステータス",
    "アイテム",
    "ポーション",
    "ヒーロー",
    "プリースト",
    "ウォーリアー",
    "メイジ",
    "ページ",
    "コメント",
    "シリーズ",
    "オリジナル",
    "パロディ",
    "デジタル",
    "カラー",
    "モノクロ",
    "イラスト",
    "マンガ",
    "アニメ",
    "ゲーム",
    "タイプ",
    "サイズ",
    "ポイント",
    "チャンス",
    "サービス",
    "プレゼント",
    "メッセージ",
    "アナタ",
    "ワタシ",
    "ボク",
    "オレ",
    "キミ",
    "オマエ",
    "カラダ",
    "ココロ",
    "ロリコン",
    "ロリ",
    "ショタ",
    "ショタコン",
    "シスコン",
    "マザコン",
    "ファザコン",
    "ブラコン",
    "コン",
    "タイムマシン",
    "タイムパラドックス",
    "タイムトラベル",
    "タイムトラベラー",
    "タイムトラベラ",
    "タイムワープ",
    "タイムリミット",
    "ナノマシン",
    "ワープゾーン",
    "スーパーコンピューター",
    "コンピューター",
    "コンピュータ",
    "スマホ",
    "テレビ",
    "パソコン",
    "デバイス",
    "システム",
    "システムダウン",
    "テスト",
    "リセット",
    "クローン",
    "エネルギー",
    "マッサージ",
    "コスチューム",
    "トラウマ",
    "ノーブラ",
    "ブルマ",
    "ペニス",
    "ラッキー",
    "ホールド",
    "パパ",
    "パパー",
    "ママ",
    "ママー",
    "オラ",
    "オラァ",
    "ピーマン",
    "オタク",
    "アニメキャラ",
    "キャラクター",
    "キャラ",
    "エロゲ",
    "エロマンガ",
    "セフレ",
    "ビッチ",
    "ギャル",
    "ヤンキー",
    "アイドル",
    "モデル",
    "マネージャー",
    "ドクター",
    "ポリス",
    "スパイ",
    "エージェント",
    "サイボーグ",
    "アンドロイド",
    "ロボット",
    "エイリアン",
    "パラドックス",
    "ミッション",
    "プロジェクト",
    "ターゲット",
    "パートナー",
    "ライバル",
    "マスター",
    "スレーブ",
    "ペット",
    "プリンセス",
    "プリンス",
    "キング",
    "クイーン",
    "ナイト",
    "ウィザード",
    "サキュバス",
    "インキュバス",
    "ヴァンパイア",
    "ゾンビ",
    "ゴースト",
    "デーモン",
    "エンジェル",
    "アヘガオ",
    "イラマチオ",
    "ソープ",
    "デリヘル",
    "ラブホ",
    "ラブホテル",
    "キャバクラ",
    "ホスト",
    "ナンパ",
    "セクハラ",
    "メンヘラ",
    "ツンデレ",
    "ヤンデレ",
    "ムラムラ",
    "イチャイチャ",
    "ラブラブ",
    "ピチピチ",
    "ピッチピチ",
    "ドストライク",
    "ストライク",
    "スーパー",
    "ウルトラ",
    "ハイパー",
    "スペシャル",
    "リアル",
    "バーチャル",
    "ネット",
    "インターネット",
    "アプリ",
    "サイト",
    "メール",
    "カメラ",
    "ビデオ",
    "チェック",
    "クリア",
    "スタート",
    "ストップ",
    "ゴール",
    "ランク",
    "クラス",
    "グループ",
    "チーム",
    "メンバー",
    "リーダー",
    "キャプテン",
    "ボス",
    "バイト",
    "アルバイト",
    "カップル",
    "デート",
    "ハグ",
    "タッチ",
    "プレイ",
    "コース",
    "メニュー",
    "ルール",
    "マナー",
    "パターン",
    "バランス",
    "イメージ",
    "テンション",
    "リアクション",
    "トラブル",
    "アクシデント",
    "ハプニング",
    "サプライズ",
    "イベント",
    "キャンプ",
    "プール",
    "ビーチ",
    "リゾート",
    "マンション",
    "アパート",
    "リビング",
    "キッチン",
    "ベランダ",
    "コンビニ",
    "デパート",
    "レストラン",
    "カフェ",
    "カラオケ",
    "ファミレス",
    "ゲーセン",
    "パチンコ",
    "クリニック",
    "サロン",
    "ジム",
    "スタジオ",
    "オフィス",
    "スクール",
    "キャンパス",
    "クラスメイト",
    "ルームメイト",
    "プロポーズ",
    "ベビー",
    "キッズ",
    "アダルト",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NameCandidate {
    pub jp: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FandomSeries {
    pub id: String,
    pub aliases: Vec<String>,
    pub names: HashMap<String, String>,
    #[serde(default)]
    pub known_mistranslations: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub terms: HashMap<String, String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FandomDb {
    pub series: Vec<FandomSeries>,
}

/// Загружает встроенную фандом-таблицу канонических имён и терминов (panic-free).
pub fn builtin_fandom_db() -> &'static FandomDb {
    static DB: OnceLock<FandomDb> = OnceLock::new();
    DB.get_or_init(
        || match serde_json::from_str::<FandomDb>(BUILTIN_FANDOM_JSON) {
            Ok(parsed) => parsed,
            Err(err) => {
                tracing::error!(
                    "Не удалось распарсить встроенный fandom_names.json: {}",
                    err
                );
                FandomDb::default()
            }
        },
    )
}

/// Находит подходящий тайтл в фандом-таблице по подсказке из названия папки (`series_hint`).
pub fn match_fandom_series<'a>(
    fandom: &'a FandomDb,
    series_hint: Option<&str>,
) -> Option<&'a FandomSeries> {
    let hint = series_hint?.trim();
    if hint.is_empty() {
        return None;
    }
    let hint_lc = hint.to_lowercase();
    fandom.series.iter().find(|s| {
        s.aliases
            .iter()
            .any(|alias| !alias.is_empty() && hint_lc.contains(&alias.to_lowercase()))
    })
}

/// Резервный поиск фандома по уникальным именам персонажей, если папка названа нейтрально (`ch01`).
pub fn infer_fandom_series_from_candidates<'a>(
    fandom: &'a FandomDb,
    cands: &[NameCandidate],
) -> Option<&'a FandomSeries> {
    let mut best: Option<(&'a FandomSeries, usize)> = None;
    for s in &fandom.series {
        let matched_distinct = cands
            .iter()
            .filter(|c| c.jp.chars().count() >= 3 && s.names.contains_key(&c.jp))
            .count();
        if matched_distinct >= 2 && best.is_none_or(|(_, prev)| matched_distinct > prev) {
            best = Some((s, matched_distinct));
        }
    }
    best.map(|(s, _)| s)
}

#[inline]
fn is_katakana_name_char(c: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&c) || matches!(c, 'ー' | '・')
}

fn strip_katakana_honorific(s: &str) -> &str {
    let mut cur = s.trim_matches('・').trim_start_matches('ー');
    for sfx in ["チャン", "サマ", "サン", "クン", "タチ", "ドノ"] {
        if let Some(stem) = cur.strip_suffix(sfx) {
            if stem.chars().count() >= 3 {
                cur = stem.trim_matches('・').trim_start_matches('ー');
                break;
            }
        }
    }
    cur
}

fn is_likely_katakana_sfx(word: &str) -> bool {
    let body: Vec<char> = word
        .chars()
        .filter(|&c| !matches!(c, 'ッ' | 'ー' | '・'))
        .collect();
    if body.len() < 2 {
        return true;
    }
    let len = body.len();
    // Повторы слогов (`ドキドキ`, `ビクビク`, `パンパン`, `ジュポジュポ`)
    if (len == 4 || len == 6 || len == 8) && body[..len / 2] == body[len / 2..] {
        return true;
    }
    if len >= 4 && len.is_multiple_of(2) && body.chunks(2).all(|ch| ch == &body[..2]) {
        return true;
    }
    // Короткие обрывистые звуки на `ッ` (`ギュッ`, `ビクッ`, `チュッ`, `ドキッ`)
    if word.ends_with('ッ') && word.chars().count() <= 4 {
        return true;
    }
    for sfx_pref in [
        "チュ",
        "ジュ",
        "グチュ",
        "クチュ",
        "ヌプ",
        "ズプ",
        "ズブ",
        "ビク",
        "ドピュ",
        "ビュル",
        "ゴク",
        "ドクン",
        "ビクン",
    ] {
        if word.starts_with(sfx_pref) {
            return true;
        }
    }
    false
}

fn build_katakana_stoplist() -> &'static HashSet<String> {
    static STOP: OnceLock<HashSet<String>> = OnceLock::new();
    STOP.get_or_init(|| {
        let mut set: HashSet<String> = KATAKANA_STOPLIST.iter().map(|s| (*s).to_string()).collect();
        for entry in &builtin_canon_en().entries {
            if matches!(
                entry.category,
                CanonCategory::Anatomy
                    | CanonCategory::Act
                    | CanonCategory::Descriptor
                    | CanonCategory::Moan
                    | CanonCategory::Sfx
            ) {
                for j in &entry.jp {
                    if j.chars().all(is_katakana_name_char) {
                        set.insert(j.clone());
                    }
                }
            }
        }
        set
    })
}

fn all_known_fandom_katakana_names() -> &'static HashSet<String> {
    static KNOWN: OnceLock<HashSet<String>> = OnceLock::new();
    KNOWN.get_or_init(|| {
        let mut set = HashSet::new();
        for s in &builtin_fandom_db().series {
            for k in s.names.keys() {
                if k.chars().all(is_katakana_name_char) {
                    set.insert(k.clone());
                }
            }
        }
        set
    })
}

/// Извлекает кандидатов в имена персонажей катаканой (длина >= 3, без гонорификов, стоп-слов и SFX).
pub fn extract_katakana_name_candidates(lines: &[String]) -> Vec<NameCandidate> {
    let stoplist = build_katakana_stoplist();
    let known_fandom = all_known_fandom_katakana_names();
    let mut counts: HashMap<String, usize> = HashMap::new();

    for line in lines {
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            if is_katakana_name_char(chars[i]) {
                let start = i;
                while i < chars.len() && is_katakana_name_char(chars[i]) {
                    i += 1;
                }
                let raw_run: String = chars[start..i].iter().collect();
                // Если дальше в строке сразу идёт хирагана гонорифика/частицы — они уже вне `raw_run`,
                // срезаем только катакана-суффиксы и краевые разделители
                let cleaned = strip_katakana_honorific(&raw_run);
                let char_len = cleaned.chars().count();
                if !(3..=14).contains(&char_len) {
                    continue;
                }
                if stoplist.contains(cleaned) {
                    continue;
                }
                if !known_fandom.contains(cleaned) && is_likely_katakana_sfx(cleaned) {
                    continue;
                }
                *counts.entry(cleaned.to_string()).or_insert(0) += 1;
            } else {
                i += 1;
            }
        }
    }

    let mut out: Vec<NameCandidate> = counts
        .into_iter()
        .map(|(jp, count)| NameCandidate { jp, count })
        .collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.jp.cmp(&b.jp)));
    out
}

/// Строит автоматический `NameLock`-глоссарий для главы по проверенной фандом-таблице
/// с учётом приоритета пользовательского глоссария.
///
/// Неизвестные катакана-слова НЕ транслитерируются вслепую в ромадзи, чтобы не ломать
/// заимствования и нарицательные термины (`タイムマシン`, `ロリコン`, `タイムパラドックス`, `アナタ`).
pub fn resolve_name_lock(
    cands: &[NameCandidate],
    series_hint: Option<&str>,
    fandom: &FandomDb,
    user_glossary: &[GlossaryEntry],
) -> Vec<GlossaryEntry> {
    let user_srcs: HashSet<&str> = user_glossary.iter().map(|g| g.src.trim()).collect();
    let matched_series = match_fandom_series(fandom, series_hint)
        .or_else(|| infer_fandom_series_from_candidates(fandom, cands));

    let mut out: Vec<GlossaryEntry> = Vec::new();
    let mut seen_src: HashSet<String> = HashSet::new();

    for cand in cands {
        let src = cand.jp.trim();
        if src.is_empty() || user_srcs.contains(src) || seen_src.contains(src) {
            continue;
        }
        if let Some(series) = matched_series {
            if let Some(canon_name) = series.names.get(src) {
                seen_src.insert(src.to_string());
                out.push(GlossaryEntry {
                    src: src.to_string(),
                    dst: canon_name.clone(),
                    note: format!("auto-lock:fandom:{}", series.id),
                });
            }
        }
    }

    // Если тайтл опознан — добавляем каноничные термины фандома (например, `生臭坊主` -> `corrupt priest`)
    if let Some(series) = matched_series {
        let mut sorted_terms: Vec<(&String, &String)> = series.terms.iter().collect();
        sorted_terms.sort_by(|(a, _), (b, _)| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        for (term_jp, term_en) in sorted_terms {
            let s = term_jp.trim();
            if s.is_empty() || user_srcs.contains(s) || seen_src.contains(s) {
                continue;
            }
            seen_src.insert(s.to_string());
            out.push(GlossaryEntry {
                src: s.to_string(),
                dst: term_en.clone(),
                note: format!("auto-lock:fandom-term:{}", series.id),
            });
        }
    }

    out
}

const NON_NAME_HONORIFIC_STEMS: &[&str] = &[
    "オニイ",
    "オネエ",
    "オジ",
    "オバ",
    "オジイ",
    "オバア",
    "オトウ",
    "オカア",
    "パパ",
    "ママ",
    "センセイ",
    "センパイ",
    "テンチョウ",
    "シャチョウ",
    "オキャク",
    "オキヤク",
    "オク",
    "カア",
    "トウ",
    "アニ",
    "アネ",
    "イモウト",
    "オトウト",
    "ダレ",
    "ミナ",
    "ミナサン",
    "アンタ",
    "アナタ",
    "オマエ",
    "キミ",
    "ボク",
    "オレ",
    "ワタシ",
    "オオヤ",
    "ダンナ",
    "シュジン",
    "ヨメ",
    "オトコ",
    "オンナ",
    "コドモ",
    "カノジョ",
    "カレシ",
    "ヒト",
];

fn age_card_name_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:^|[^ァ-ヶー])(?:[\u{4E00}-\u{9FFF}々]{1,4}\s*)?([ァ-ヶー]{2,})\s*[（(](\d{1,2})[)）]",
        )
        .expect("valid age card regex")
    })
}

fn self_intro_name_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Захватываем полный катакана-токен (`{2,}` без обрезки по 7 символам), чтобы
        // длинные заимствования вроде `タイムトラベラー` не превращались в обрубок `タイムトラベラ`
        Regex::new(
            r"(?:ボク|僕|俺|オレ|私|あたし|ワタシ)は\s*(?:[\u{4E00}-\u{9FFF}々]{1,4}\s*)?([ァ-ヶー]{2,})",
        )
        .expect("valid self intro regex")
    })
}

fn called_name_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:^|[^ァ-ヶー])([ァ-ヶー]{2,})(?:と言います|といいます|っていいます|と申します)",
        )
        .expect("valid called name regex")
    })
}

fn honorific_stem_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // Левая граница `[^ァ-ヶー]` и полный захват `{2,}` защищают от отрезания хвоста длинных заимствований
        Regex::new(
            r"(?:^|[^ァ-ヶー])([ァ-ヶー]{2,})(?:さん|くん|君|ちゃん|様|さま|叔母さん|叔父さん|姉さん|兄さん|叔母|叔父)",
        )
        .expect("valid honorific stem regex")
    })
}

/// Проверяет, что хвост сразу после предполагаемого имени в самопредставлении (`私は…`, `ボクは…`)
/// действительно похож на представление (конец фразы, пробел/перенос, пунктуация или связка `です`/`だ`/`と言います`),
/// а не на падежную/служебную частицу (`から`, `に`, `へ`, `で`, `を`, `の`, `用`, `なの`).
pub(crate) fn is_valid_self_intro_tail(tail: &str) -> bool {
    let trimmed_ws = tail.trim_start_matches([' ', '\t', '　']);
    if trimmed_ws.is_empty() {
        return true;
    }
    if tail.starts_with(['\n', '\r']) {
        return true;
    }
    const REJECT_PARTICLES: &[&str] = &[
        "から",
        "まで",
        "より",
        "なの",
        "なん",
        "じゃ",
        "では",
        "みたい",
        "っぽ",
        "だけ",
        "しか",
        "ばかり",
        "くらい",
        "ぐらい",
        "ほど",
        "用",
        "的",
        "の",
        "を",
        "に",
        "へ",
        "で",
        "が",
        "も",
        "は",
    ];
    if tail.starts_with([' ', '\t', '　']) {
        return !REJECT_PARTICLES.iter().any(|p| trimmed_ws.starts_with(p));
    }
    if trimmed_ws.starts_with([
        '。', '、', '！', '!', '？', '?', '…', '」', '』', '）', ')', '・', '\n', '\r',
    ]) {
        return true;
    }
    const INTRO_ENDINGS: &[&str] = &[
        "と言います",
        "といいます",
        "っていいます",
        "と申します",
        "って呼んで",
        "ですっ",
        "ですよ",
        "ですね",
        "です",
        "だよ",
        "だね",
        "だぞ",
        "だっ",
        "だ",
    ];
    if INTRO_ENDINGS.iter().any(|ok| trimmed_ws.starts_with(ok)) {
        // Исключаем глагольные/разговорные склейки вроде `だっけ`/`だけど`/`だろ`/`だから`/`だし`
        let bad_da = [
            "だけど",
            "だから",
            "だろ",
            "だし",
            "だっけ",
            "だって",
            "だもん",
        ]
        .iter()
        .any(|b| trimmed_ws.starts_with(b));
        return !bad_da;
    }
    false
}

fn format_katakana_name_romaji(kata: &str) -> String {
    let raw = crate::prompts::kana_to_romaji(kata);
    let cleaned = raw
        .replace("kyuu", "kyu")
        .replace("ryuu", "ryu")
        .replace("shuu", "shu")
        .replace("chuu", "chu")
        .replace("juu", "ju");
    cleaned
        .split_whitespace()
        .filter(|w| !w.is_empty())
        .map(|w| {
            let mut chs = w.chars();
            match chs.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chs.as_str()),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Частые 1-иероглифные нарицательные слова, родство, местоимения, числа и животные,
/// которые НЕ могут быть личными именами перед `ちゃん`/`くん`/`君`.
pub(crate) const SINGLE_KANJI_NON_NAMES: &[&str] = &[
    "母", "父", "兄", "姉", "弟", "妹", "婆", "爺", "嫁", "妻", "夫", "娘", "孫", "赤", "私", "俺",
    "僕", "君", "彼", "誰", "何", "他", "皆", "女", "男", "子", "人", "方", "神", "犬", "猫", "奥",
    "嬢", "坊", "姫", "王", "鬼", "敵", "奴", "町", "村", "市", "県", "国", "家", "店", "客", "親",
    "叔", "伯", "祖", "曾", "甥", "姪", "義", "主", "師", "僧", "医", "氏", "殿", "様", "衆", "連",
    "輩", "達", "全", "各", "本", "当", "同", "別", "新", "旧", "古", "小", "大", "中", "高", "低",
    "老", "若", "美", "悪", "善", "変", "馬", "豚", "牛", "鳥", "魚", "虫", "猿", "兎", "狐", "狸",
    "熊", "虎", "狼", "羊", "蛇", "龍", "竜", "草", "木", "山", "川", "海", "空", "日", "年", "時",
    "今", "前", "後", "先", "長", "次", "末", "第", "番", "歳", "一", "二", "三", "四", "五", "六",
    "七", "八", "九", "十", "百", "千", "万",
];

pub(crate) fn is_single_kanji_non_name(kanji: &str) -> bool {
    SINGLE_KANJI_NON_NAMES.contains(&kanji)
}

fn single_kanji_honorific_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:^|[^\u{4E00}-\u{9FFF}々])([\u{4E00}-\u{9FFF}])(?:ちゃん|くん|君)")
            .expect("valid single_kanji_honorific_regex")
    })
}

/// Извлекает частые (`>= 3` вхождений) 1-иероглифные кандидаты личных имён с суффиксами
/// `ちゃん`/`くん`/`君` (например, `苺ちゃん`), строго отсеивая родство, местоимения и нарицательные кандзи.
pub(crate) fn extract_frequent_single_kanji_honorific_candidates(
    lines: &[String],
    min_count: usize,
) -> Vec<(String, usize)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for line in lines {
        for caps in single_kanji_honorific_regex().captures_iter(line) {
            if let Some(m) = caps.get(1) {
                let k = m.as_str();
                if !is_single_kanji_non_name(k) {
                    *counts.entry(k.to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    let mut ranked: Vec<(String, usize)> = counts
        .into_iter()
        .filter(|(_, c)| *c >= min_count)
        .collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked
}

pub(crate) fn is_valid_katakana_given_name(stem: &str) -> bool {
    is_valid_auto_name_stem(stem, build_katakana_stoplist())
}

fn is_valid_auto_name_stem(stem: &str, stoplist: &HashSet<String>) -> bool {
    let trimmed = stem.trim_matches('・').trim_start_matches('ー');
    let char_len = trimmed.chars().count();
    if !(2..=7).contains(&char_len) {
        return false;
    }
    let body_count = trimmed
        .chars()
        .filter(|&c| !matches!(c, 'ー' | '・' | 'ッ'))
        .count();
    if body_count < 2 || !trimmed.chars().all(is_katakana_name_char) {
        return false;
    }
    if stoplist.contains(trimmed) || NON_NAME_HONORIFIC_STEMS.contains(&trimmed) {
        return false;
    }
    if is_likely_katakana_sfx(trimmed) {
        return false;
    }
    let romaji = format_katakana_name_romaji(trimmed);
    let ascii_letters = romaji.chars().filter(char::is_ascii_alphabetic).count();
    ascii_letters >= 2 && romaji.chars().all(|c| c.is_ascii_alphabetic() || c == ' ')
}

/// Извлекает «паспорт героев главы» для авторской манги без обращения к LLM:
/// карточки знакомства `Имя(возраст)`, самопредставления `ボクは…Имя` и частые обращения с суффиксами (`≥ 2` раз).
/// Все автозаписи помечаются `auto-lock:chapter-intro` и остаются строго локальными (отсекаются в `cloud_prompts`).
/// Извлекает однозначный маркер пола (`male` / `female`) из строки представления или карточки персонажа.
/// При наличии противоречивых маркеров обоих полов в одной строке возвращает `None`, чтобы не угадывать.
fn infer_gender_hint_from_line(line: &str) -> Option<&'static str> {
    const FEMALE_CUES: &[&str] = &[
        "あたし",
        "アタシ",
        "叔母",
        "伯母",
        "おばさん",
        "お姉さん",
        "お姉ちゃん",
        "おねえちゃん",
        "お嬢様",
        "女子",
        "女の子",
        "女のコ",
        "少女",
        "美少女",
        "彼女",
        "妹",
        "姉",
        "母",
        "娘",
        "妻",
        "嫁",
        "ママ",
        "女生徒",
        "女教師",
        "JK",
        "JC",
        "JD",
    ];
    const MALE_CUES: &[&str] = &[
        "ボクは",
        "僕は",
        "俺は",
        "オレは",
        "ボクの",
        "僕の",
        "俺の",
        "オレの",
        "叔父",
        "伯父",
        "おじさん",
        "お兄さん",
        "お兄ちゃん",
        "おにいちゃん",
        "男子",
        "男の子",
        "男のコ",
        "少年",
        "彼氏",
        "弟",
        "兄",
        "父",
        "息子",
        "夫",
        "旦那",
        "パパ",
    ];
    let has_female = FEMALE_CUES.iter().any(|c| line.contains(c));
    let has_male = MALE_CUES.iter().any(|c| line.contains(c));
    match (has_male, has_female) {
        (true, false) => Some("male"),
        (false, true) => Some("female"),
        _ => None,
    }
}

pub fn extract_chapter_character_profiles(
    lines: &[String],
    user_glossary: &[GlossaryEntry],
) -> (Vec<GlossaryEntry>, Vec<String>) {
    let stoplist = build_katakana_stoplist();
    let user_srcs: HashSet<&str> = user_glossary.iter().map(|g| g.src.trim()).collect();

    let mut entries: Vec<GlossaryEntry> = Vec::new();
    let mut profiles: Vec<String> = Vec::new();
    let mut seen_src: HashSet<String> = HashSet::new();
    let mut profiled_src: HashSet<String> = HashSet::new();

    let mut add_entry = |src: &str, age: Option<u8>, gender: Option<&'static str>| {
        let clean = src.trim_matches('・').trim_start_matches('ー');
        if !is_valid_auto_name_stem(clean, stoplist) || user_srcs.contains(clean) {
            return;
        }
        let dst = format_katakana_name_romaji(clean);
        if seen_src.insert(clean.to_string()) && entries.len() < 12 {
            entries.push(GlossaryEntry {
                src: clean.to_string(),
                dst: dst.clone(),
                note: "auto-lock:chapter-intro".to_string(),
            });
        }
        let label = match (age, gender) {
            (Some(a), Some(g)) => format!("{clean}={dst} ({a}, {g})"),
            (Some(a), None) => format!("{clean}={dst} ({a})"),
            (None, Some(g)) => format!("{clean}={dst} ({g})"),
            (None, None) => format!("{clean}={dst}"),
        };
        if profiled_src.insert(clean.to_string()) && profiles.len() < 8 {
            profiles.push(label);
        }
    };

    // 1. Карточки знакомства с возрастом (`小村ハナ(14)`, `小村ユキエ(38)`)
    for line in lines {
        let gender = infer_gender_hint_from_line(line);
        for caps in age_card_name_regex().captures_iter(line) {
            let Some(stem) = caps.get(1).map(|m| m.as_str()) else {
                continue;
            };
            let Ok(age) = caps.get(2).map(|m| m.as_str()).unwrap_or("").parse::<u8>() else {
                continue;
            };
            if (6..=95).contains(&age) {
                add_entry(stem, Some(age), gender);
            }
        }
    }

    // 2. Самопредставления (`ボクは堀田キュウジ`, `タイムトラベラーのミクと言います`)
    for line in lines {
        let gender = infer_gender_hint_from_line(line);
        for caps in self_intro_name_regex().captures_iter(line) {
            if let Some(m) = caps.get(1) {
                let tail = &line[m.end()..];
                if is_valid_self_intro_tail(tail) {
                    add_entry(m.as_str(), None, gender);
                }
            }
        }
        for caps in called_name_regex().captures_iter(line) {
            if let Some(m) = caps.get(1) {
                add_entry(m.as_str(), None, gender);
            }
        }
    }

    // 3. Повторяющиеся обращения с именными суффиксами (`サンスケさん`, `キュウくん` >= 2 раз)
    let mut hon_counts: HashMap<String, usize> = HashMap::new();
    for line in lines {
        for caps in honorific_stem_regex().captures_iter(line) {
            if let Some(m) = caps.get(1) {
                let clean = m.as_str().trim_matches('・').trim_start_matches('ー');
                if is_valid_auto_name_stem(clean, stoplist) && !user_srcs.contains(clean) {
                    *hon_counts.entry(clean.to_string()).or_insert(0) += 1;
                }
            }
        }
    }
    let mut ranked: Vec<(String, usize)> =
        hon_counts.into_iter().filter(|(_, c)| *c >= 2).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for (stem, _) in ranked {
        if entries.len() >= 12 {
            break;
        }
        if seen_src.insert(stem.clone()) {
            let dst = format_katakana_name_romaji(&stem);
            entries.push(GlossaryEntry {
                src: stem,
                dst,
                note: "auto-lock:chapter-intro".to_string(),
            });
        }
    }

    (entries, profiles)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_chapter_character_profiles_locks_cards_intros_and_honorifics_with_stoplist() {
        let lines = vec![
            "ボクは堀田キュウジ C学Ⅱ年".to_string(),
            "小村ハナ(14) 同い年のいとこ".to_string(),
            "小村ユキエ(38) 叔母".to_string(),
            "サンスケさん、おはよう".to_string(),
            "サンスケさんはどこ？".to_string(),
            "キュウくん、こっち！".to_string(),
            "キュウくん待って".to_string(),
            // Anti-examples that must be rejected
            "お客さん、いらっしゃい".to_string(),
            "お客さん、こちらへ".to_string(),
            "おじさんありがとう".to_string(),
            "おじさんどこ？".to_string(),
            "エッチ(18)な本".to_string(),
            "パパさん大好き".to_string(),
            "パパさんお帰り".to_string(),
            "ドキドキさん".to_string(),
            "ドキドキさん".to_string(),
        ];

        let (entries, profiles) = extract_chapter_character_profiles(&lines, &[]);
        let map: HashMap<&str, &str> = entries
            .iter()
            .map(|e| (e.src.as_str(), e.dst.as_str()))
            .collect();

        assert_eq!(map.get("ハナ"), Some(&"Hana"));
        assert_eq!(map.get("ユキエ"), Some(&"Yukie"));
        assert_eq!(map.get("キュウジ"), Some(&"Kyuji"));
        assert_eq!(map.get("サンスケ"), Some(&"Sansuke"));
        assert_eq!(map.get("キュウ"), Some(&"Kyu"));
        assert!(entries.iter().all(|e| e.note == "auto-lock:chapter-intro"));

        assert!(!map.contains_key("エッチ"));
        assert!(!map.contains_key("パパ"));
        assert!(!map.contains_key("ドキドキ"));
        assert!(!map.contains_key("お客"));
        assert!(!map.contains_key("おじ"));

        assert!(profiles.iter().any(|p| p == "ハナ=Hana (14)"));
        assert!(profiles.iter().any(|p| p == "ユキエ=Yukie (38, female)"));
        assert!(profiles.iter().any(|p| p == "キュウジ=Kyuji (male)"));
        assert_eq!(infer_gender_hint_from_line("姉と兄が来た"), None);

        // User glossary always wins
        let user = vec![GlossaryEntry {
            src: "キュウジ".to_string(),
            dst: "Kyuji-Custom".to_string(),
            note: String::new(),
        }];
        let (entries_u, _) = extract_chapter_character_profiles(&lines, &user);
        assert!(!entries_u.iter().any(|e| e.src == "キュウジ"));
    }

    #[test]
    fn chapter_profiles_rejects_truncated_loanwords_and_locks_explicit_called_names() {
        let lines = vec![
            "タイムトラベラーのミクと言います".to_string(),
            "手のデバイスと私はタイムトラベラー用の遺伝子改造を受けています".to_string(),
            "未来の俺はコンなのになんでに手出なんだ…?".to_string(),
            "タイムトラベラーさん、すごい！".to_string(),
            "タイムトラベラーさん、待って！".to_string(),
            "よし…ロリコン辞めた".to_string(),
        ];

        let (entries, profiles) = extract_chapter_character_profiles(&lines, &[]);
        let map: HashMap<&str, &str> = entries
            .iter()
            .map(|e| (e.src.as_str(), e.dst.as_str()))
            .collect();

        assert_eq!(map.get("ミク"), Some(&"Miku"));
        assert!(!map.contains_key("タイムトラベラ"));
        assert!(!map.contains_key("タイムトラベラー"));
        assert!(!map.contains_key("イムトラベラー"));
        assert!(!map.contains_key("コン"));
        assert!(!map.contains_key("ロリコン"));
        assert!(profiles.iter().any(|p| p == "ミク=Miku"));
        assert!(!profiles.iter().any(|p| p.contains("Taimutorabera")));
        assert!(!profiles.iter().any(|p| p.contains("Kon")));
    }
}
