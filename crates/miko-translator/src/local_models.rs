use serde::Serialize;
use std::path::Path;

/// Семейство локальной LLM для точного подбора `Modelfile`, параметров сэмплинга и MoE-оффлоада.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Gemma4,
    Qwen4,
    Qwen3,
    Shisa,
    HyMt3,
    Sugoi,
    Generic,
}

impl ModelFamily {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gemma4 => "gemma4",
            Self::Qwen4 => "qwen4",
            Self::Qwen3 => "qwen3",
            Self::Shisa => "shisa",
            Self::HyMt3 => "hy_mt3",
            Self::Sugoi => "sugoi",
            Self::Generic => "generic",
        }
    }
}

/// Профиль оптимальных гиперпараметров и директив Ollama/llama.cpp для семейства моделей.
#[derive(Debug, Clone, Serialize)]
pub struct LocalInferenceProfile {
    pub family: ModelFamily,
    pub ollama_renderer: Option<&'static str>,
    pub ollama_parser: Option<&'static str>,
    pub default_num_ctx: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub is_moe: bool,
    pub recommended_chunk_size: usize,
}

/// Кураторская запись о проверенной локальной модели из исследований 2026 года.
#[derive(Debug, Clone, Serialize)]
pub struct RecommendedLocalModel {
    pub id: &'static str,
    pub ollama_tag: &'static str,
    pub local_tag: &'static str,
    pub hf_repo: &'static str,
    pub hf_filename: &'static str,
    pub hf_quant: &'static str,
    pub title: &'static str,
    pub short_name: &'static str,
    pub size_gb: &'static str,
    pub size_bytes_approx: u64,
    pub langs: &'static str,
    pub fit_tier: &'static str,
    pub role: &'static str,
    pub is_moe: bool,
    pub is_vlm: bool,
    pub ollama_only: bool,
    pub mmproj_repo: &'static str,
    pub mmproj_filename: &'static str,
    pub mtp_repo: &'static str,
    pub mtp_filename: &'static str,
    pub description: &'static str,
}

/// Оценка посадки GGUF-файла в память типовой конфигурации (16 ГБ VRAM + 32 ГБ RAM).
#[derive(Debug, Clone, Serialize)]
pub struct HardwareFit {
    pub tier: &'static str,
    pub badge: &'static str,
    pub note: &'static str,
    pub low_quant_warn: bool,
}

/// Модели для установки из Hugging Face и библиотеки Ollama.
pub const RECOMMENDED_LOCAL_MODELS: &[RecommendedLocalModel] = &[
    RecommendedLocalModel {
        id: "ollama::gemma4-31b-heretic-ara:Q6_K",
        ollama_tag: "hf.co/mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF:i1-Q6_K",
        local_tag: "gemma4-31b-heretic-ara:Q6_K",
        hf_repo: "mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF",
        hf_filename: "gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf",
        hf_quant: "i1-Q6_K",
        title: "👑 Gemma 4 31B Heretic ARA (Q6_K, ~25.3 ГБ) — Топ-1 качество JA➔EN/RU",
        short_name: "Gemma 4 31B Heretic (Q6_K)",
        size_gb: "25.3 ГБ",
        size_bytes_approx: 27_165_000_000,
        langs: "JA / KO / ZH ➔ EN / RU (18+ без цензуры)",
        fit_tier: "heavy_ram",
        role: "translation",
        is_moe: false,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "mradermacher/gemma-4-31b-it-heretic-ara-GGUF",
        mmproj_filename: "gemma-4-31b-it-heretic-ara.mmproj-Q8_0.gguf",
        mtp_repo: "",
        mtp_filename: "",
        description: "Эталон художественного перевода конца 2026 года (KL 0.012, 5/100 отказов). Максимально живые диалоги, сленг, игра слов и сохранение характеров 18+. В Q6_K желательно закрыть лишние вкладки браузера.",
    },
    RecommendedLocalModel {
        id: "ollama::gemma4-26b-a4b-heretic:Q8_0",
        ollama_tag: "hf.co/prithivMLmods/gemma-4-26B-A4B-Heretic-Stable-GGUF:Q8_0",
        local_tag: "gemma4-26b-a4b-heretic:Q8_0",
        hf_repo: "prithivMLmods/gemma-4-26B-A4B-Heretic-Stable-GGUF",
        hf_filename: "gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf",
        hf_quant: "Q8_0",
        title: "💎 Gemma 4 26B-A4B Heretic Stable (Q8_0, ~26.9 ГБ) — MoE почти без потерь",
        short_name: "Gemma 4 26B-A4B Heretic (Q8_0)",
        size_gb: "26.9 ГБ",
        size_bytes_approx: 26_860_000_000,
        langs: "JA / KO / ZH ➔ EN / RU (18+, 0/500 отказов)",
        fit_tier: "heavy_ram",
        role: "translation",
        is_moe: true,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "prithivMLmods/gemma-4-26B-A4B-Heretic-Stable-GGUF",
        mmproj_filename: "gemma-4-26B-A4B-Heretic-Stable.mmproj-q8_0.gguf",
        mtp_repo: "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP",
        mtp_filename: "mtp-gemma-4-26B-A4B-it.gguf",
        description: "Максимальная 8-битная точность MoE-архитектуры Gemma 4 (3.8B активных на токен, 0/500 отказов). Идеально раскрывается на турбо-движке llama.cpp с родным модулем зрения mmproj.",
    },
    RecommendedLocalModel {
        id: "ollama::gemma4-26b-a4b-hauhaucs-balanced:Q6_K_P",
        ollama_tag: "hf.co/HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced:Q6_K_P",
        local_tag: "gemma4-26b-a4b-hauhaucs-balanced:Q6_K_P",
        hf_repo: "HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced",
        hf_filename: "Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-Q6_K_P.gguf",
        hf_quant: "Q6_K_P",
        title: "⚡ Gemma 4 26B-A4B HauhauCS Balanced (Q6_K_P, ~22.8 ГБ) — Хит, мягкий 18+ и MTP",
        short_name: "Gemma 4 26B-A4B HauhauCS (Q6_K_P)",
        size_gb: "22.8 ГБ",
        size_bytes_approx: 22_760_000_000,
        langs: "JA / KO / ZH ➔ EN / RU (18+, 0/465 отказов)",
        fit_tier: "comfort_ram",
        role: "translation",
        is_moe: true,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "HauhauCS/Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced",
        mmproj_filename: "mmproj-Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-f16.gguf",
        mtp_repo: "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP",
        mtp_filename: "mtp-gemma-4-26B-A4B-it.gguf",
        description: "Самая популярная мягкая сборка Gemma 4 26B-A4B: сбалансированное снятие цензуры (0/465 отказов) с сохранением интонаций и совместимым ускорителем MTP (240 МБ) в llama.cpp.",
    },
    RecommendedLocalModel {
        id: "ollama::gemma4-26b-a4b-heretic-ara-v2:Q6_K",
        ollama_tag: "hf.co/mradermacher/gemma-4-26B-A4B-it-heretic-ara-v2-i1-GGUF:i1-Q6_K",
        local_tag: "gemma4-26b-a4b-heretic-ara-v2:Q6_K",
        hf_repo: "mradermacher/gemma-4-26B-A4B-it-heretic-ara-v2-i1-GGUF",
        hf_filename: "gemma-4-26B-A4B-it-heretic-ara-v2.i1-Q6_K.gguf",
        hf_quant: "i1-Q6_K",
        title: "🎯 Gemma 4 26B-A4B Heretic ARA v2 (Q6_K, ~22.6 ГБ) — 0/100 отказов, чистая речь",
        short_name: "Gemma 4 26B-A4B ARA v2 (Q6_K)",
        size_gb: "22.6 ГБ",
        size_bytes_approx: 22_640_000_000,
        langs: "JA / KO / ZH ➔ EN / RU (18+, KL 0.080, 0/100 отказов)",
        fit_tier: "comfort_ram",
        role: "translation",
        is_moe: true,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "mradermacher/gemma-4-26B-A4B-it-heretic-ara-v2-GGUF",
        mmproj_filename: "gemma-4-26B-A4B-it-heretic-ara-v2.mmproj-Q8_0.gguf",
        mtp_repo: "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP",
        mtp_filename: "mtp-gemma-4-26B-A4B-it.gguf",
        description: "Обновлённая хирургическая сборка ARA v2: ранние языковые слои 0–10 не затронуты, 0/100 отказов и восстановленная башня зрения. Комфортно влезает в память с браузером.",
    },
    RecommendedLocalModel {
        id: "ollama::gemma4-26b-a4b-heretic-ara:Q6_K",
        ollama_tag: "hf.co/mradermacher/gemma-4-26B-A4B-it-heretic-ara-i1-GGUF:i1-Q6_K",
        local_tag: "gemma4-26b-a4b-heretic-ara:Q6_K",
        hf_repo: "mradermacher/gemma-4-26B-A4B-it-heretic-ara-i1-GGUF",
        hf_filename: "gemma-4-26B-A4B-it-heretic-ara.i1-Q6_K.gguf",
        hf_quant: "i1-Q6_K",
        title: "🥇 Gemma 4 26B-A4B Heretic ARA v1 (Q6_K, ~22.6 ГБ) — Минимум искажений (KL 0.049)",
        short_name: "Gemma 4 26B-A4B ARA v1 (Q6_K)",
        size_gb: "22.6 ГБ",
        size_bytes_approx: 22_640_000_000,
        langs: "JA / KO / ZH ➔ EN / RU (18+, KL 0.049, 2/100 отказов)",
        fit_tier: "comfort_ram",
        role: "translation",
        is_moe: true,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "mradermacher/gemma-4-26B-A4B-it-heretic-ara-GGUF",
        mmproj_filename: "gemma-4-26B-A4B-it-heretic-ara.mmproj-Q8_0.gguf",
        mtp_repo: "HauhauCS/Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP",
        mtp_filename: "mtp-gemma-4-26B-A4B-it.gguf",
        description: "Самое деликатное снятие цензуры ARA v1 (KL 0.049): максимально бережно сохраняет интонации и вежливость оригинала Google, свободно работает с открытым браузером в llama.cpp.",
    },
    RecommendedLocalModel {
        id: "ollama::qwen4-35b-a3b-ja-clean-heretic:i1-IQ4_XS",
        ollama_tag: "hf.co/mradermacher/Qwen4-35B-A3B-ja-clean-Uncensored-Heretic-i1-GGUF:i1-IQ4_XS",
        local_tag: "qwen4-35b-a3b-ja-clean-heretic:i1-IQ4_XS",
        hf_repo: "mradermacher/Qwen4-35B-A3B-ja-clean-Uncensored-Heretic-i1-GGUF",
        hf_filename: "Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.i1-IQ4_XS.gguf",
        hf_quant: "i1-IQ4_XS",
        title: "🐉 Qwen 4 35B-A3B ja-clean Heretic (i1-IQ4_XS, 31.5 ГБ / ~19.5 ГБ в RAM) — 18+ JA",
        short_name: "Qwen4 35B-A3B ja-clean Heretic",
        size_gb: "31.5 ГБ (~19.5 ГБ в RAM)",
        size_bytes_approx: 31_500_000_000,
        langs: "JA / ZH / KO ➔ EN / RU (18+, KL 0.041 JA, 1/208 отказов)",
        fit_tier: "comfort_ram",
        role: "translation",
        is_moe: true,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "mradermacher/Qwen4-35B-A3B-ja-clean-Uncensored-Heretic-GGUF",
        mmproj_filename: "Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.mmproj-Q8_0.gguf",
        mtp_repo: "",
        mtp_filename: "",
        description: "Очищенная под японский язык Qwen 4 MoE (3B активных) с хирургическим Heretic v3 (0 затронутых экспертов, 1/208 отказов). В llama.cpp таблица слов ~11.5 ГБ читается с SSD — в памяти всего ~19.5 ГБ!",
    },
    RecommendedLocalModel {
        id: "ollama::qwen4-35b-a3b-heretic-v3:UD-Q4_K_XL",
        ollama_tag: "hf.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF:UD-Q4_K_XL",
        local_tag: "qwen4-35b-a3b-heretic-v3:UD-Q4_K_XL",
        hf_repo: "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        hf_filename: "Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf",
        hf_quant: "UD-Q4_K_XL",
        title: "🔥 Qwen 4 35B-A3B Heretic v3 (UD-Q4_K_XL, 36.2 ГБ / ~24.7 ГБ в RAM) — 2 тома + MTP",
        short_name: "Qwen4 35B-A3B Heretic v3",
        size_gb: "36.2 ГБ (~24.7 ГБ в RAM)",
        size_bytes_approx: 36_240_000_000,
        langs: "JA / ZH / KO ➔ EN / RU (18+, 2/208 отказов, MTP)",
        fit_tier: "comfort_ram",
        role: "translation",
        is_moe: true,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        mmproj_filename: "mmproj-Qwen4-35B-A3B-BF16.gguf",
        mtp_repo: "",
        mtp_filename: "",
        description: "Оригинальная Unsloth Dynamic сборка Heretic v3 со встроенным обновлением MTP (07.12.2026) и родным mmproj. В llama.cpp второй том (~11.5 ГБ n-gram) читается с SSD и не забивает 32 ГБ ОЗУ.",
    },
    RecommendedLocalModel {
        id: "ollama::qwen4:35b-a3b",
        ollama_tag: "qwen4:35b-a3b",
        local_tag: "qwen4:35b-a3b",
        hf_repo: "",
        hf_filename: "",
        hf_quant: "Q4_K_M",
        title: "Qwen4-35B-A3B · Ollama · Q4_K_M · ~37 ГБ",
        short_name: "Qwen4-35B-A3B (Ollama)",
        size_gb: "37 ГБ",
        size_bytes_approx: 37_000_000_000,
        langs: "Мультиязычный перевод (официальная, с цензурой)",
        fit_tier: "over_limit",
        role: "translation",
        is_moe: true,
        is_vlm: true,
        ollama_only: true,
        mmproj_repo: "",
        mmproj_filename: "",
        mtp_repo: "",
        mtp_filename: "",
        description: "Официальная сборка в библиотеке Ollama (требуется Ollama 0.40.21+). Для 16 ГБ VRAM + 32 ГБ ОЗУ лучше использовать Uncensored-сборки Qwen 4 выше через llama.cpp.",
    },
    RecommendedLocalModel {
        id: "ollama::gemma4-31b-heretic-ara:Q5_K_M",
        ollama_tag: "hf.co/mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF:i1-Q5_K_M",
        local_tag: "gemma4-31b-heretic-ara:Q5_K_M",
        hf_repo: "mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF",
        hf_filename: "gemma-4-31b-it-heretic-ara.i1-Q5_K_M.gguf",
        hf_quant: "i1-Q5_K_M",
        title: "✨ Gemma 4 31B Heretic ARA (Q5_K_M, ~21.8 ГБ) — 31B под обычный режим RAM",
        short_name: "Gemma 4 31B Heretic (Q5_K_M)",
        size_gb: "21.8 ГБ",
        size_bytes_approx: 23_407_000_000,
        langs: "JA / KO / ZH ➔ EN / RU (18+ без цензуры)",
        fit_tier: "comfort_ram",
        role: "translation",
        is_moe: false,
        is_vlm: true,
        ollama_only: false,
        mmproj_repo: "mradermacher/gemma-4-31b-it-heretic-ara-GGUF",
        mmproj_filename: "gemma-4-31b-it-heretic-ara.mmproj-Q8_0.gguf",
        mtp_repo: "",
        mtp_filename: "",
        description: "Флагманская Gemma 4 31B в imatrix Q5_K_M — сохраняет художественный слог старшей модели и комфортно помещается в память при открытом браузере.",
    },
    RecommendedLocalModel {
        id: "ollama::shisa-v2.1-14b:Q6_K",
        ollama_tag: "hf.co/mradermacher/shisa-v2.1-unphi4-14b-GGUF:Q6_K",
        local_tag: "shisa-v2.1-14b:Q6_K",
        hf_repo: "mradermacher/shisa-v2.1-unphi4-14b-GGUF",
        hf_filename: "shisa-v2.1-unphi4-14b.Q6_K.gguf",
        hf_quant: "Q6_K",
        title: "⚡ Shisa V2.1 14B Phi-4 (Q6_K, ~12.1 ГБ) — 100% в видеокарте (4–7 с/стр)",
        short_name: "Shisa V2.1 14B (Q6_K)",
        size_gb: "12.1 ГБ",
        size_bytes_approx: 12_992_000_000,
        langs: "JA ➔ EN / RU (мгновенная, мягкая 18+)",
        fit_tier: "vram",
        role: "translation",
        is_moe: false,
        is_vlm: false,
        ollama_only: false,
        mmproj_repo: "",
        mmproj_filename: "",
        mtp_repo: "",
        mtp_filename: "",
        description: "Целиком помещается в 16 ГБ видеопамяти RTX 5070 Ti (~56 tok/s). Без Heretic-абляции (на экстремальном 18+ возможны редкие отказы), но идеальна для быстрых прогонов.",
    },
    RecommendedLocalModel {
        id: "ollama::hy-mt3-30b-a3b:Q6_K",
        ollama_tag: "hf.co/Xylolabs/Hy-MT3-30B-A3B-GGUF:Q6_K",
        local_tag: "hy-mt3-30b-a3b:Q6_K",
        hf_repo: "Xylolabs/Hy-MT3-30B-A3B-GGUF",
        hf_filename: "Hy-MT3-30B-A3B-Q6_K.gguf",
        hf_quant: "Q6_K",
        title: "🧪 Hy-MT3 30B-A3B (Q6_K, ~25.1 ГБ) — Спец. локализатор (эксперимент)",
        short_name: "Hy-MT3 30B-A3B (Q6_K)",
        size_gb: "25.1 ГБ",
        size_bytes_approx: 26_950_000_000,
        langs: "JA / KO / ZH ➔ EN / RU (18+ не проверено)",
        fit_tier: "heavy_ram",
        role: "translation",
        is_moe: true,
        is_vlm: false,
        ollama_only: false,
        mmproj_repo: "",
        mmproj_filename: "",
        mtp_repo: "",
        mtp_filename: "",
        description: "Новейший MoE-переводчик от Tencent для локализации игр с нативным JSON. Пока без Heretic-сборок — подходит как второе мнение для обычной и умеренной манги.",
    },
    RecommendedLocalModel {
        id: "ollama::glm-ocr:latest",
        ollama_tag: "glm-ocr:latest",
        local_tag: "glm-ocr:latest",
        hf_repo: "",
        hf_filename: "",
        hf_quant: "F16",
        title: "👁 GLM-OCR 0.9B (Vision) — Снайперский VLM-OCR для сложных SFX (~1.9 ГБ)",
        short_name: "GLM-OCR 0.9B (VLM-OCR)",
        size_gb: "1.9 ГБ",
        size_bytes_approx: 2_040_000_000,
        langs: "Vision OCR: JA / KO / ZH / EN",
        fit_tier: "vram",
        role: "vlm",
        is_moe: false,
        is_vlm: true,
        ollama_only: true,
        mmproj_repo: "",
        mmproj_filename: "",
        mtp_repo: "",
        mtp_filename: "",
        description: "Компактная модель зрения только в Ollama для снайперского чтения рукописных звуковых эффектов (SFX) и цветных обложек.",
    },
];

/// Находит запись из кураторского каталога по `id`, `ollama_tag` или `local_tag`.
pub fn find_recommended_model(raw: &str) -> Option<&'static RecommendedLocalModel> {
    let norm = raw.trim().strip_prefix("ollama::").unwrap_or(raw.trim());
    RECOMMENDED_LOCAL_MODELS.iter().find(|m| {
        m.id.eq_ignore_ascii_case(raw.trim())
            || m.ollama_tag.eq_ignore_ascii_case(norm)
            || m.local_tag.eq_ignore_ascii_case(norm)
    })
}

/// Определяет семейство модели по имени тега, HF-репозиторию или имени `.gguf` файла.
pub fn infer_model_family(name_or_repo: &str) -> ModelFamily {
    let low = name_or_repo.trim().to_ascii_lowercase();
    if low.contains("gemma-4") || low.contains("gemma4") || low.contains("g4-meromero") {
        ModelFamily::Gemma4
    } else if low.contains("qwen4") || low.contains("qwen-4") {
        ModelFamily::Qwen4
    } else if low.contains("hy-mt3") || low.contains("hymt3") {
        ModelFamily::HyMt3
    } else if low.contains("shisa") {
        ModelFamily::Shisa
    } else if low.contains("sugoi") {
        ModelFamily::Sugoi
    } else if low.contains("qwen3") || low.contains("qwen-3") {
        ModelFamily::Qwen3
    } else {
        ModelFamily::Generic
    }
}

/// Возвращает оптимальные параметры инференса и шаблонизатора для конкретной модели.
pub fn inference_profile_for_model(
    name_or_repo: &str,
    custom_num_ctx: Option<u32>,
) -> LocalInferenceProfile {
    let low = name_or_repo.trim().to_ascii_lowercase();
    let family = infer_model_family(&low);
    let has_moe_hint = low.contains("a4b")
        || low.contains("a3b")
        || low.contains("26b-a")
        || low.contains("35b-a")
        || low.contains("30b-a")
        || low.contains("moe");

    let (renderer, parser, def_ctx, temp, top_p, rep_pen, is_moe, base_chunk_sz) = match family {
        ModelFamily::Gemma4 => (
            Some("gemma4"),
            Some("gemma4"),
            8192,
            0.25,
            0.85,
            1.08,
            has_moe_hint || low.contains("26b"),
            100,
        ),
        ModelFamily::Qwen4 => (None, None, 8192, 0.25, 0.85, 1.05, true, 96),
        ModelFamily::Qwen3 => (None, None, 8192, 0.25, 0.85, 1.05, has_moe_hint, 96),
        ModelFamily::HyMt3 => (None, None, 8192, 0.20, 0.85, 1.05, true, 96),
        ModelFamily::Shisa => (None, None, 8192, 0.20, 0.90, 1.08, false, 96),
        ModelFamily::Sugoi => (None, None, 4096, 0.20, 0.90, 1.10, false, 32),
        ModelFamily::Generic => (None, None, 8192, 0.25, 0.88, 1.08, has_moe_hint, 90),
    };

    let eff_ctx = custom_num_ctx
        .filter(|&v| v >= 1024)
        .unwrap_or(def_ctx)
        .clamp(1024, 32768);

    // Масштабируем рекомендованный размер мега-чанка под фактический размер контекста
    let chunk_sz = if matches!(family, ModelFamily::Sugoi) {
        if eff_ctx <= 2048 {
            16
        } else {
            base_chunk_sz
        }
    } else if eff_ctx >= 12288 {
        base_chunk_sz + 40
    } else if eff_ctx >= 8192 {
        base_chunk_sz
    } else if eff_ctx >= 6144 {
        (base_chunk_sz * 80 / 100).max(56)
    } else {
        (base_chunk_sz * 55 / 100).max(40)
    };

    LocalInferenceProfile {
        family,
        ollama_renderer: renderer,
        ollama_parser: parser,
        default_num_ctx: eff_ctx,
        temperature: temp,
        top_p,
        repeat_penalty: rep_pen,
        is_moe,
        recommended_chunk_size: chunk_sz,
    }
}

/// Оценивает эффективный резидентный объём модели в памяти (VRAM + RAM) для `llama.cpp`.
/// У `Qwen4` (`arch=qwen4exp`) таблица `per_layer_token_embd` (~11.5–21.8 ГБ) читается с SSD по `mmap`,
/// не занимая оперативную память целиком.
pub fn effective_resident_bytes_llamacpp(model_hint: &str, file_size_bytes: u64) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    if infer_model_family(model_hint) == ModelFamily::Qwen4 && file_size_bytes > 18 * GIB {
        let ngram_table_bytes = if file_size_bytes <= 40_000_000_000 {
            11_520_000_000_u64
        } else if file_size_bytes <= 46_000_000_000 {
            15_360_000_000_u64
        } else {
            21_760_000_000_u64
        };
        file_size_bytes
            .saturating_sub(ngram_table_bytes)
            .max(file_size_bytes / 2)
    } else {
        file_size_bytes
    }
}

/// Подбирает оптимальное значение `--n-cpu-moe` для 16 ГБ VRAM (или возвращает ручное значение).
pub fn recommended_n_cpu_moe(model_hint: &str, file_size_bytes: u64, override_n: u32) -> u32 {
    if override_n > 0 {
        return override_n.clamp(1, 128);
    }
    let prof = inference_profile_for_model(model_hint, None);
    if !prof.is_moe {
        return 0;
    }
    let eff_bytes = effective_resident_bytes_llamacpp(model_hint, file_size_bytes);
    let gb = (eff_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    if prof.family == ModelFamily::Qwen4 {
        // У Qwen4-35B-A3B 40 MoE-слоёв (против 30 у Gemma 4 26B-A4B): при --n-cpu-moe 12–13
        // на RTX 5070 Ti (16 ГБ) возникает WDDM-перелив VRAM в ОЗУ (~5 tok/s), тогда как при 20–24
        // видеопамять держится в 12.8–14.5 ГБ, а скорость вырастает до ~100+ tok/s.
        return if gb <= 12.8 {
            0
        } else if gb <= 21.5 {
            20
        } else if gb <= 26.5 {
            24
        } else {
            28
        };
    }
    if gb <= 12.8 {
        0
    } else if gb <= 20.0 {
        12
    } else if gb <= 24.5 {
        19
    } else if gb <= 30.0 {
        20
    } else {
        24
    }
}

/// Проверяет допустимость имени тега Ollama.
pub fn validate_ollama_tag(tag: &str) -> Result<String, String> {
    let t = tag.trim();
    if t.is_empty() || t.len() > 128 || t.contains("..") {
        return Err(format!("Недопустимое имя тега Ollama: '{tag}'"));
    }
    let mut chars = t.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
    let rest_ok =
        chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '-'));
    if !first_ok || !rest_ok {
        return Err(format!("Недопустимое имя тега Ollama: '{tag}'"));
    }
    Ok(t.to_string())
}

/// Формирует текст `Modelfile` для `ollama create` с автоматическими `RENDERER`/`PARSER` для Gemma 4.
pub fn build_ollama_modelfile(
    gguf_path: &Path,
    model_hint: &str,
    custom_num_ctx: Option<u32>,
) -> Result<String, String> {
    let abs = std::fs::canonicalize(gguf_path).unwrap_or_else(|_| gguf_path.to_path_buf());
    let raw_str = abs.to_string_lossy();
    let clean_path = raw_str
        .strip_prefix(r"\\?\")
        .unwrap_or(&raw_str)
        .replace('\\', "/");
    if clean_path.contains('"')
        || clean_path.contains('\n')
        || clean_path.contains('\r')
        || clean_path.contains('\0')
    {
        return Err("Небезопасные символы в пути к GGUF-файлу для Modelfile".to_string());
    }

    let prof = inference_profile_for_model(model_hint, custom_num_ctx);
    let mut lines = Vec::with_capacity(8);
    lines.push(format!("FROM \"{clean_path}\""));
    if let Some(r) = prof.ollama_renderer {
        lines.push(format!("RENDERER {r}"));
    }
    if let Some(p) = prof.ollama_parser {
        lines.push(format!("PARSER {p}"));
    }
    lines.push(format!("PARAMETER num_ctx {}", prof.default_num_ctx));
    lines.push(format!("PARAMETER temperature {:.2}", prof.temperature));
    lines.push(format!("PARAMETER top_p {:.2}", prof.top_p));
    lines.push(format!(
        "PARAMETER repeat_penalty {:.2}",
        prof.repeat_penalty
    ));
    Ok(lines.join("\n") + "\n")
}

/// Разбирает пользовательский ввод (`owner/repo`, URL на Hugging Face или `hf.co/owner/repo:quant`).
pub fn parse_hf_repo_input(raw: &str) -> Result<(String, Option<String>), String> {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return Err("Укажите репозиторий или ссылку Hugging Face".to_string());
    }
    if let Some(rest) = s.strip_prefix("ollama::") {
        s = rest.trim().to_string();
    }
    if let Some(rest) = s.strip_prefix("hf.co/") {
        s = rest.trim().to_string();
    } else if let Some(rest) = s.strip_prefix("https://huggingface.co/") {
        s = rest.trim().to_string();
    } else if let Some(rest) = s.strip_prefix("http://huggingface.co/") {
        s = rest.trim().to_string();
    } else if s.starts_with("http://") || s.starts_with("https://") {
        return Err("Поддерживаются только ссылки на huggingface.co".to_string());
    }

    let s = s
        .split('?')
        .next()
        .unwrap_or(&s)
        .split('#')
        .next()
        .unwrap_or(&s)
        .trim();
    let (repo_and_path, quant_hint) =
        if !s.contains("/blob/") && !s.contains("/tree/") && !s.contains("/resolve/") {
            if let Some((left, right)) = s.rsplit_once(':') {
                (left.trim(), Some(right.trim().to_string()))
            } else {
                (s, None)
            }
        } else {
            (s, None)
        };

    let parts: Vec<&str> = repo_and_path
        .split('/')
        .filter(|p| !p.trim().is_empty())
        .collect();
    if parts.len() < 2 {
        return Err(
            "Укажите репозиторий в формате автор/модель или полную ссылку Hugging Face".to_string(),
        );
    }
    let owner = parts[0].trim();
    let repo = parts[1].trim();
    if !is_valid_hf_segment(owner) || !is_valid_hf_segment(repo) {
        return Err(format!(
            "Недопустимое имя репозитория Hugging Face: '{owner}/{repo}'"
        ));
    }

    let mut file_hint = quant_hint;
    if parts.len() >= 5 && matches!(parts[2], "blob" | "resolve" | "tree") {
        let tail = parts[4..].join("/");
        if tail.to_ascii_lowercase().ends_with(".gguf") {
            file_hint = Some(tail);
        }
    }

    Ok((format!("{owner}/{repo}"), file_hint))
}

fn is_valid_hf_segment(seg: &str) -> bool {
    !seg.is_empty()
        && seg.len() <= 120
        && !seg.contains("..")
        && seg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

/// Проверяет, что имя файла внутри репозитория безопасно и оканчивается на `.gguf`.
pub fn validate_hf_gguf_filename(rfilename: &str) -> Result<String, String> {
    let trimmed = rfilename.trim();
    if trimmed.is_empty()
        || !trimmed.to_ascii_lowercase().ends_with(".gguf")
        || trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.starts_with('/')
    {
        return Err(format!("Недопустимое имя GGUF-файла: '{rfilename}'"));
    }
    Ok(trimmed.to_string())
}

/// Определяет является ли файл вспомогательным vision-проектором (`mmproj`).
pub fn is_auxiliary_mmproj(filename: &str) -> bool {
    filename.to_ascii_lowercase().contains("mmproj")
}

/// Определяет является ли файл вспомогательным MTP draft-модулем (`mtp-*.gguf`, `*-mtp.gguf`).
pub fn is_auxiliary_mtp(filename: &str) -> bool {
    let leaf = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(filename)
        .to_ascii_lowercase();
    leaf.starts_with("mtp-")
        || leaf.starts_with("mtp_")
        || leaf.ends_with("-mtp.gguf")
        || leaf.contains(".mtp.")
        || leaf.contains("_mtp.gguf")
}

/// Определяет является ли `.gguf` вспомогательным не-модельным файлом (`imatrix`, `LoRA`).
pub fn is_auxiliary_non_model(filename: &str) -> bool {
    let leaf = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(filename)
        .to_ascii_lowercase();
    leaf.contains("imatrix")
        || leaf.ends_with("-lora.gguf")
        || leaf.ends_with("_lora.gguf")
        || leaf.ends_with(".lora.gguf")
        || leaf.ends_with("-denseonly.gguf")
}

/// Разбирает многотомный split-GGUF вида `model-00001-of-00002.gguf` -> `(base_stem, part_idx, total_parts)`.
pub fn parse_split_gguf_part(filename: &str) -> Option<(String, u32, u32)> {
    let stem = filename
        .strip_suffix(".gguf")
        .or_else(|| filename.strip_suffix(".GGUF"))?;
    let of_pos = stem.rfind("-of-")?;
    let total_str = &stem[of_pos + 4..];
    let left = &stem[..of_pos];
    let dash_pos = left.rfind('-')?;
    let part_str = &left[dash_pos + 1..];
    if part_str.len() < 4
        || total_str.len() < 4
        || !part_str.chars().all(|c| c.is_ascii_digit())
        || !total_str.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let part: u32 = part_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if part == 0 || total <= 1 || part > total {
        return None;
    }
    Some((left[..dash_pos].to_string(), part, total))
}

/// Извлекает название квантования из имени `.gguf` файла.
pub fn extract_gguf_quant(filename: &str) -> String {
    let leaf = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    let mut stem = leaf
        .strip_suffix(".gguf")
        .or_else(|| leaf.strip_suffix(".GGUF"))
        .unwrap_or(leaf)
        .to_string();
    if let Some((base, _, _)) = parse_split_gguf_part(leaf) {
        stem = base;
    }

    let upper = stem.to_ascii_uppercase();
    const KNOWN_QUANTS: &[&str] = &[
        "I1-Q6_K",
        "I1-Q5_K_M",
        "I1-Q5_K_S",
        "I1-Q4_K_M",
        "I1-Q4_K_S",
        "I1-IQ4_XS",
        "UD-Q8_K_XL",
        "UD-Q6_K_XL",
        "UD-Q5_K_XL",
        "UD-Q5_K_S",
        "UD-Q4_K_XL",
        "UD-IQ4_XS",
        "UD-Q3_K_XL",
        "UD-Q2_K_XL",
        "GSQ-RCO-IQ3_S",
        "Q8_K_P",
        "Q8_0",
        "Q6_K_P",
        "Q6_K",
        "Q5_K_P",
        "Q5_K_M",
        "Q5_K_S",
        "Q5_1",
        "Q5_0",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_K_P",
        "Q4_0",
        "IQ4_XS",
        "IQ4_NL",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K",
        "BF16",
        "F16",
    ];
    for q in KNOWN_QUANTS {
        if upper.contains(q) {
            return (*q).to_string();
        }
    }
    stem.rsplit(['.', '-']).next().unwrap_or("GGUF").to_string()
}

/// Оценивает посадку файла в память RTX 5070 Ti (16 ГБ VRAM) + 32 ГБ RAM с учётом семейства модели и движка.
pub fn assess_hardware_fit_for_model(
    model_hint: &str,
    size_bytes: u64,
    quant: &str,
    for_llamacpp: bool,
) -> HardwareFit {
    let is_qwen4_ssd = for_llamacpp
        && infer_model_family(model_hint) == ModelFamily::Qwen4
        && size_bytes > 18 * 1024_u64.pow(3);
    let eff_bytes = if is_qwen4_ssd {
        effective_resident_bytes_llamacpp(model_hint, size_bytes)
    } else {
        size_bytes
    };
    let mut fit = assess_hardware_fit(eff_bytes, quant);
    if is_qwen4_ssd {
        fit.note = match fit.tier {
            "vram" => "Активные веса помещаются в 16 ГБ VRAM; таблица n-gram (~11.5 ГБ) читается с SSD в llama.cpp",
            "comfort_ram" => "В llama.cpp таблица n-gram (~11.5 ГБ) читается с SSD — в памяти ≤25 ГБ (для Ollama нужно ~37 ГБ ОЗУ)",
            "heavy_ram" => "В llama.cpp таблица n-gram читается с SSD, но активный мозг >25 ГБ — закройте лишние вкладки",
            _ => "Даже без SSD-таблицы n-gram активные веса превышают безопасный потолок 35 ГБ",
        };
    }
    fit
}

/// Оценивает посадку файла в память RTX 5070 Ti (16 ГБ VRAM) + 32 ГБ RAM и порог ≥Q5.
pub fn assess_hardware_fit(size_bytes: u64, quant: &str) -> HardwareFit {
    let gb = (size_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    let q_up = quant.to_ascii_uppercase();
    let low_quant_warn = q_up.contains("Q4")
        || q_up.contains("Q3")
        || q_up.contains("Q2")
        || q_up.contains("IQ3")
        || q_up.contains("IQ2");

    if gb <= 12.6 {
        HardwareFit {
            tier: "vram",
            badge: "🟢 100% в видеокарте",
            note: "Целиком помещается в 16 ГБ VRAM RTX 5070 Ti (максимальная скорость)",
            low_quant_warn,
        }
    } else if gb <= 23.2 {
        HardwareFit {
            tier: "comfort_ram",
            badge: "🟡 Комфортно ≤25 ГБ",
            note: "Помещается в VRAM + RAM даже при открытом браузере",
            low_quant_warn,
        }
    } else if gb <= 33.8 {
        HardwareFit {
            tier: "heavy_ram",
            badge: "🟠 Тяжёлая (до 35 ГБ)",
            note: "Для стабильной работы без свопа лучше закрыть браузер и лишние программы",
            low_quant_warn,
        }
    } else {
        HardwareFit {
            tier: "over_limit",
            badge: "🔴 >35 ГБ (своп SSD)",
            note: "Превышает безопасный потолок 35 ГБ для 16 ГБ VRAM + 32 ГБ RAM",
            low_quant_warn,
        }
    }
}

/// Безопасный слаг для локального тега Ollama из имени репозитория/файла HF.
pub fn suggest_ollama_tag_for_hf(repo: &str, filename: &str, quant: &str) -> String {
    let repo_leaf = repo.split('/').next_back().unwrap_or(repo);
    let base = repo_leaf
        .trim_end_matches("-GGUF")
        .trim_end_matches("-gguf")
        .trim_end_matches("-i1")
        .to_ascii_lowercase();
    let clean_base: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let clean_q: String = quant
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let q_part = if clean_q.is_empty() {
        extract_gguf_quant(filename)
    } else {
        clean_q
    };
    let raw = format!("{clean_base}:{q_part}");
    validate_ollama_tag(&raw).unwrap_or_else(|_| "custom-hf-model:latest".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemma4_modelfile_includes_renderer_and_parser() {
        let mf = build_ollama_modelfile(
            Path::new(r"C:\models\gguf\gemma-4-26B-A4B-it-heretic-ara.i1-Q6_K.gguf"),
            "mradermacher/gemma-4-26B-A4B-it-heretic-ara-i1-GGUF",
            None,
        )
        .expect("modelfile");
        assert!(mf.contains("RENDERER gemma4"));
        assert!(mf.contains("PARSER gemma4"));
        assert!(mf.contains("PARAMETER num_ctx 8192"));
        assert!(mf.contains("PARAMETER repeat_penalty 1.08"));
        assert!(mf.contains("PARAMETER top_p 0.85"));
    }

    #[test]
    fn test_parse_hf_repo_input_variants() {
        assert_eq!(
            parse_hf_repo_input(
                "https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF"
            )
            .unwrap(),
            (
                "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF".to_string(),
                None
            )
        );
        assert_eq!(
            parse_hf_repo_input("hf.co/mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF:i1-Q6_K")
                .unwrap(),
            (
                "mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF".to_string(),
                Some("i1-Q6_K".to_string())
            )
        );
        assert_eq!(
            parse_hf_repo_input("https://huggingface.co/mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF/blob/main/gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf").unwrap(),
            ("mradermacher/gemma-4-31b-it-heretic-ara-i1-GGUF".to_string(), Some("gemma-4-31b-it-heretic-ara.i1-Q6_K.gguf".to_string()))
        );
        assert!(parse_hf_repo_input("https://evil.example.com/a/b").is_err());
        assert!(parse_hf_repo_input("../bad/repo").is_err());
    }

    #[test]
    fn test_split_and_auxiliary_detection() {
        assert_eq!(
            parse_split_gguf_part("gemma-4-31b-Q6_K-00001-of-00002.gguf"),
            Some(("gemma-4-31b-Q6_K".to_string(), 1, 2))
        );
        assert_eq!(parse_split_gguf_part("single-Q6_K.gguf"), None);
        assert!(is_auxiliary_mmproj("mmproj-model-f16.gguf"));
        assert!(is_auxiliary_mtp("RVN-Q6_K-multilingual-mtp.gguf"));
        assert!(is_auxiliary_mtp("mtp-gemma-4-26B-A4B-it.gguf"));
        assert!(is_auxiliary_mtp("mtp-Qwen4-35B-A3B-Heretic-Q4_K_M.gguf"));
        assert!(!is_auxiliary_mtp("RVN-Q6_K-multilingual.gguf"));
        assert!(is_auxiliary_non_model("Qwen4-35B-A3B.imatrix.gguf"));
        assert!(is_auxiliary_non_model("Qwen4-35B-A3B-Uncensored-LoRA.gguf"));
        assert!(!is_auxiliary_non_model(
            "Qwen4-35B-A3B-ja-clean-Uncensored-Heretic.i1-IQ4_XS.gguf"
        ));
    }

    #[test]
    fn curated_catalog_includes_qwen4_uncensored_and_soft_26b_a4b_without_retired_qwen() {
        let qwen_ollama = find_recommended_model("ollama::qwen4:35b-a3b").unwrap();
        assert_eq!(qwen_ollama.role, "translation");
        assert!(qwen_ollama.hf_repo.is_empty() && qwen_ollama.hf_filename.is_empty());
        assert!(qwen_ollama.is_moe && qwen_ollama.is_vlm && qwen_ollama.ollama_only);
        assert_eq!(
            qwen_ollama.fit_tier,
            assess_hardware_fit(qwen_ollama.size_bytes_approx, qwen_ollama.hf_quant).tier
        );

        let qwen_ja =
            find_recommended_model("ollama::qwen4-35b-a3b-ja-clean-heretic:i1-IQ4_XS").unwrap();
        assert!(!qwen_ja.ollama_only && qwen_ja.is_moe && qwen_ja.is_vlm);
        assert_eq!(
            qwen_ja.fit_tier,
            assess_hardware_fit_for_model(
                qwen_ja.hf_filename,
                qwen_ja.size_bytes_approx,
                qwen_ja.hf_quant,
                true
            )
            .tier
        );
        assert_eq!(qwen_ja.fit_tier, "comfort_ram");
        assert_eq!(
            recommended_n_cpu_moe(qwen_ja.hf_filename, qwen_ja.size_bytes_approx, 0),
            20
        );

        let qwen_v3 =
            find_recommended_model("ollama::qwen4-35b-a3b-heretic-v3:UD-Q4_K_XL").unwrap();
        assert!(!qwen_v3.ollama_only && qwen_v3.is_moe && qwen_v3.is_vlm);
        assert_eq!(qwen_v3.fit_tier, "comfort_ram");
        assert_eq!(
            recommended_n_cpu_moe(qwen_v3.hf_filename, qwen_v3.size_bytes_approx, 0),
            24
        );

        let heretic_q8 = find_recommended_model("ollama::gemma4-26b-a4b-heretic:Q8_0").unwrap();
        assert_eq!(
            heretic_q8.hf_filename,
            "gemma-4-26B-A4B-Heretic-Stable.Q8_0.gguf"
        );
        assert!(!heretic_q8.ollama_only);

        let hauhau =
            find_recommended_model("ollama::gemma4-26b-a4b-hauhaucs-balanced:Q6_K_P").unwrap();
        assert!(
            !hauhau.ollama_only
                && !hauhau.mmproj_filename.is_empty()
                && !hauhau.mtp_filename.is_empty()
        );

        let ara_v2 = find_recommended_model("ollama::gemma4-26b-a4b-heretic-ara-v2:Q6_K").unwrap();
        assert!(!ara_v2.ollama_only && !ara_v2.mmproj_filename.is_empty());

        assert!(RECOMMENDED_LOCAL_MODELS.iter().all(|m| !m
            .ollama_tag
            .to_ascii_lowercase()
            .contains("qwen2")
            && !m.ollama_tag.to_ascii_lowercase().contains("qwen3")));

        for name in [
            qwen_ollama.id,
            qwen_ja.hf_repo,
            "unsloth/Qwen4-35B-A3B-GGUF",
        ] {
            let profile = inference_profile_for_model(name, None);
            assert_eq!(profile.family, ModelFamily::Qwen4);
            assert!(profile.is_moe);
            assert_eq!(profile.default_num_ctx, 8192);
        }
    }

    #[test]
    fn test_qwen4_and_shisa_modelfiles_and_validation() {
        let mf_qwen = build_ollama_modelfile(
            Path::new(r"C:\models\gguf\Qwen4-35B-A3B-Q4_K_M.gguf"),
            "unsloth/Qwen4-35B-A3B-GGUF",
            Some(6144),
        )
        .expect("qwen4 modelfile");
        assert!(!mf_qwen.contains("RENDERER gemma4"));
        assert!(mf_qwen.contains("PARAMETER num_ctx 6144"));
        assert!(mf_qwen.contains("PARAMETER repeat_penalty 1.05"));
        assert!(mf_qwen.contains("PARAMETER top_p 0.85"));

        let mf_shisa = build_ollama_modelfile(
            Path::new(r"C:\models\gguf\shisa-v2.1-unphi4-14b.Q6_K.gguf"),
            "mradermacher/shisa-v2.1-unphi4-14b-GGUF",
            None,
        )
        .expect("shisa modelfile");
        assert!(mf_shisa.contains("PARAMETER num_ctx 8192"));
        assert!(mf_shisa.contains("PARAMETER repeat_penalty 1.08"));

        assert!(build_ollama_modelfile(Path::new("bad\"path.gguf"), "shisa", None,).is_err());
    }

    #[test]
    fn test_recommended_n_cpu_moe_thresholds() {
        // Dense models should return 0 when override_n == 0
        assert_eq!(
            recommended_n_cpu_moe("gemma-4-31b-it", 27_000_000_000, 0),
            0
        );
        assert_eq!(
            recommended_n_cpu_moe("Qwen3.8-27B-RVN", 30_000_000_000, 0),
            0
        );

        // MoE models scale with size buckets (16 GB VRAM budget)
        let gb = 1024_u64 * 1024 * 1024;
        assert_eq!(recommended_n_cpu_moe("gemma-4-26B-A4B", 11 * gb, 0), 0);
        assert_eq!(recommended_n_cpu_moe("gemma-4-26B-A4B", 18 * gb, 0), 12);
        assert_eq!(recommended_n_cpu_moe("gemma-4-26B-A4B", 23 * gb, 0), 19);
        assert_eq!(recommended_n_cpu_moe("Qwen3.6-35B-A3B", 29 * gb, 0), 20);
        assert_eq!(recommended_n_cpu_moe("Qwen3.6-35B-A3B", 33 * gb, 0), 24);
        assert_eq!(recommended_n_cpu_moe("gemma-4-26B-A4B", 23 * gb, 14), 14);
    }

    #[test]
    fn test_assess_hardware_fit_thresholds() {
        let gb = 1024_u64 * 1024 * 1024;
        let vram = assess_hardware_fit(12 * gb, "Q6_K");
        assert_eq!(vram.tier, "vram");
        assert!(!vram.low_quant_warn);

        let comfort = assess_hardware_fit(22 * gb, "i1-Q6_K");
        assert_eq!(comfort.tier, "comfort_ram");
        assert!(!comfort.low_quant_warn);

        let heavy = assess_hardware_fit(29 * gb, "Q8_0");
        assert_eq!(heavy.tier, "heavy_ram");
        assert!(!heavy.low_quant_warn);

        let over = assess_hardware_fit(36 * gb, "Q6_K");
        assert_eq!(over.tier, "over_limit");
        assert!(!over.low_quant_warn);

        let low_q = assess_hardware_fit(8 * gb, "Q4_K_M");
        assert!(low_q.low_quant_warn);
    }
}
