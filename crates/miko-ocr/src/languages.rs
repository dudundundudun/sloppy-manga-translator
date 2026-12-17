//! Requested layout and actual recognizer capabilities are independent.
use crate::NarVocabulary;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct SourceOptions {
    pub lang: Option<String>,
    pub reading_direction: Option<String>,
    pub rtl: Option<bool>,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct OcrPlan {
    pub lang: &'static str,
    pub reading_direction: &'static str,
    pub rtl: bool,
    pub warning: Option<&'static str>,
}
impl SourceOptions {
    pub fn resolve(&self) -> OcrPlan {
        let (lang,warning)=match self.lang.as_deref().unwrap_or("auto").trim().to_ascii_lowercase().as_str(){
            "ja"=>("ja",None),
            "ko"=>("ko",Some("Для корейского текста нет проверенного OCR. Японская модель может пропустить или исказить хангыль.")),
            "zh"=>("zh",Some("Китайский OCR экспериментальный. Японская модель распознаёт лишь часть иероглифов.")),
            ""|"auto"=>("auto",None),
            _=>("auto",Some("Для выбранного языка нет распознавателя. Используется японский OCR.")),
        };
        let rtl = match self.reading_direction.as_deref() {
            Some("rtl") => true,
            Some("ltr") => false,
            _ => self.rtl.unwrap_or(matches!(lang, "auto" | "ja")),
        };
        OcrPlan {
            lang,
            reading_direction: if rtl { "rtl" } else { "ltr" },
            rtl,
            warning,
        }
    }
}
impl Default for OcrPlan {
    fn default() -> Self {
        SourceOptions::default().resolve()
    }
}

pub(crate) fn vocabulary_path(base: &Path) -> PathBuf {
    let path = base.join("models/onnx/nar_vocabulary_6817.json");
    if path.is_file() {
        path
    } else {
        base.join("models/manga-ocr-nar-small/nar_vocabulary_6817.json")
    }
}

#[derive(Debug, Serialize)]
pub struct OcrCapabilities {
    pub recognizer: &'static str,
    pub files_present: bool,
    pub vocabulary: &'static str,
    pub tokens: usize,
    pub kana: usize,
    pub han: usize,
    pub hangul: usize,
    pub japanese: bool,
}
impl OcrCapabilities {
    pub fn inspect(base: &Path) -> Self {
        let path = vocabulary_path(base);
        let origin = if !path.is_file() {
            "embedded"
        } else if path.starts_with(base.join("models/onnx")) {
            "onnx"
        } else {
            "manga-ocr-nar-small"
        };
        let mut info = Self {
            recognizer: "manga-ocr-nar-small",
            files_present: ["manga_ocr_nar_small.onnx", "rtdetr_v2_comic.onnx"]
                .iter()
                .all(|file| {
                    base.join("models/onnx")
                        .join(file)
                        .metadata()
                        .is_ok_and(|m| m.is_file() && m.len() > 0)
                }),
            vocabulary: origin,
            tokens: 0,
            kana: 0,
            han: 0,
            hangul: 0,
            japanese: false,
        };
        let Ok(vocab) = NarVocabulary::load(&path) else {
            info.vocabulary = "invalid";
            return info;
        };
        info.tokens = vocab.chars.len();
        for ch in vocab.chars.iter().flat_map(|s| s.chars()) {
            match ch as u32 {
                0x3041..=0x3096 | 0x30a1..=0x30fa => info.kana += 1,
                0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xf900..=0xfaff | 0x20000..=0x323af => {
                    info.han += 1
                }
                0x1100..=0x11ff
                | 0x3130..=0x318f
                | 0xac00..=0xd7af
                | 0xa960..=0xa97f
                | 0xd7b0..=0xd7ff => info.hangul += 1,
                _ => {}
            }
        }
        info.japanese = info.files_present && info.tokens == 6817 && info.kana > 0 && info.han > 0;
        info
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn language_defaults_and_direction_override() {
        for (lang, rtl, warning) in [
            ("ja", true, false),
            ("auto", true, false),
            ("ko", false, true),
            ("zh", false, true),
        ] {
            let mut opts = SourceOptions {
                lang: Some(lang.into()),
                ..Default::default()
            };
            let plan = opts.resolve();
            assert_eq!(plan.rtl, rtl);
            assert_eq!(plan.warning.is_some(), warning);
            opts.reading_direction = Some(if rtl { "ltr" } else { "rtl" }.into());
            assert_ne!(opts.resolve().rtl, rtl);
        }
    }
    #[test]
    fn effective_dictionary_is_the_one_used_by_nar() {
        let base = std::env::temp_dir().join(format!(
            "miko_ocr_lang_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let embedded = OcrCapabilities::inspect(&base);
        assert_eq!((embedded.tokens, embedded.hangul), (6817, 0));
        assert!(embedded.kana > 0 && embedded.han > 0);
        let dir = base.join("models/onnx");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nar_vocabulary_6817.json");
        std::fs::write(&path, r#"{"characters":["あ","愛","한"]}"#).unwrap();
        let info = OcrCapabilities::inspect(&base);
        assert_eq!((info.kana, info.han, info.hangul), (1, 1, 1));
        assert!(!info.japanese);
        std::fs::write(&path, "{").unwrap();
        assert_eq!(OcrCapabilities::inspect(&base).vocabulary, "invalid");
        std::fs::remove_dir_all(base).unwrap();
    }
}
