//! MA-13.1 & MA-13.2: Canonical workflow plan builder, presets, natural-language §1 chat parser,
//! strict MA-05 step-type/DAG cycle/dependency/resource validator, and atomic template store.
//! Guarantees identical canonical plans (`plan_hash`) whether built from chat or UI buttons,
//! rejects arbitrary code/graphs, and never silently skips a promised step.
use miko_core::atomic::StagedFile;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    path::{Path, PathBuf},
};

pub(crate) const WORKFLOW_SCHEMA_VERSION: u32 = 1;
const TEMPLATES_FILE: &str = "workflow_templates.json";
const MAX_SAVED_TEMPLATES: usize = 32;
const MAX_WORKFLOW_STEPS: usize = 12;

/// Strictly closed MA-05 action kinds permitted as workflow steps (no arbitrary code/shell/graphs).
pub(crate) const ALLOWED_WORKFLOW_ACTION_KINDS: &[&str] = &[
    "read_status",
    "read_report",
    "read_qa",
    "search_chapter",
    "explain_line",
    "plan_steps",
    "translate_folder",
    "apply_redraw_layer",
    "apply_sfx_outcome",
    "story_export",
    "memory_rebuild",
    "export_upscaled_page",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WorkflowPreset {
    TranslateAndStory,
    CheckReadyChapter,
    RedrawProposalsOnly,
    FullProcessing,
    Custom,
}

impl WorkflowPreset {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::TranslateAndStory => "translate_and_story",
            Self::CheckReadyChapter => "check_ready_chapter",
            Self::RedrawProposalsOnly => "redraw_proposals_only",
            Self::FullProcessing => "full_processing",
            Self::Custom => "custom",
        }
    }

    pub(crate) fn title_ru(self) -> &'static str {
        match self {
            Self::TranslateAndStory => "Перевод и история",
            Self::CheckReadyChapter => "Проверка готовой главы",
            Self::RedrawProposalsOnly => "Только предложения ретуши",
            Self::FullProcessing => "Полная обработка",
            Self::Custom => "Пользовательский сценарий",
        }
    }

    pub(crate) fn description_ru(self) -> &'static str {
        match self {
            Self::TranslateAndStory => {
                "Проверка главы, локальный перевод, контроль качества и однократная генерация выбранных текстов в «Истории»."
            }
            Self::CheckReadyChapter => {
                "Чтение сохранённой главы, полный отчёт QA со ссылками на маску и итоговый отчёт без повторного OCR и перевода."
            }
            Self::RedrawProposalsOnly => {
                "Поиск кандидатов ретуши и крупных звуков SFX, пауза выбора без GPU, публикация принятых слоёв и перепроверка QA."
            }
            Self::FullProcessing => {
                "Все 6 фаз: проверка, чтение и защита SFX, локальный перевод, пауза выбора ретуши/звуков, контроль QA, книга, «История» и отчёт."
            }
            Self::Custom => "Настраиваемый набор проверенных локальных шагов MA-05.",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SfxPolicy {
    KeepJapanese,
    #[default]
    ProposeRemove,
    ProposeReplace,
    Ignore,
}

impl SfxPolicy {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::KeepJapanese => "keep_japanese",
            Self::ProposeRemove => "propose_remove",
            Self::ProposeReplace => "propose_replace",
            Self::Ignore => "ignore",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WorkflowOptions {
    #[serde(default = "default_lang")]
    pub target_lang: String,
    #[serde(default = "default_true")]
    pub preserve_address: bool,
    #[serde(default = "default_true")]
    pub include_qa: bool,
    #[serde(default)]
    pub sfx_policy: SfxPolicy,
    #[serde(default)]
    pub story_types: Vec<String>,
    #[serde(default)]
    pub boundary_page: Option<String>,
    #[serde(default)]
    pub use_memory: bool,
    #[serde(default)]
    pub series_id: Option<String>,
    #[serde(default)]
    pub use_vision: bool,
    /// MA-15.4: Enable Artist (ComfyUI) option in Phase 4 when profile is available.
    #[serde(default)]
    pub use_artist: bool,
    /// MA-15.4: Prepare Series Memory update candidates in Phase 6 after re-reading the chapter book.
    #[serde(default)]
    pub update_memory: bool,
    #[serde(default)]
    pub allow_partial: bool,
    #[serde(default = "default_true")]
    pub export_report: bool,
}

fn default_lang() -> String {
    "ru".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for WorkflowOptions {
    fn default() -> Self {
        Self {
            target_lang: "ru".into(),
            preserve_address: true,
            include_qa: true,
            sfx_policy: SfxPolicy::ProposeRemove,
            story_types: vec!["annotation".into(), "synopsis".into(), "retelling".into()],
            boundary_page: None,
            use_memory: false,
            series_id: None,
            use_vision: false,
            use_artist: false,
            update_memory: false,
            allow_partial: false,
            export_report: true,
        }
    }
}

impl WorkflowOptions {
    /// Normalizes options so chat-built and button-built plans hash identically.
    pub(crate) fn normalize(&mut self) {
        self.target_lang = match self.target_lang.trim().to_ascii_lowercase().as_str() {
            "en" => "en".into(),
            "romaji" => "romaji".into(),
            _ => "ru".into(),
        };
        let valid_story = [
            "annotation",
            "synopsis",
            "retelling",
            "novelization",
            "characters",
            "timeline",
            "tags",
            "motives",
            "script",
        ];
        let mut norm_story = Vec::new();
        for k in valid_story {
            if self
                .story_types
                .iter()
                .any(|s| s.trim().eq_ignore_ascii_case(k))
            {
                norm_story.push(k.to_string());
            }
        }
        self.story_types = norm_story;
        self.boundary_page = self
            .boundary_page
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        self.series_id = self
            .series_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct WorkflowStepSpec {
    pub step_key: String,
    pub phase: u8,
    pub action_kind: String,
    pub title: String,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub optional: bool,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct WorkflowPlanSpec {
    #[serde(default = "default_schema_v1")]
    pub schema_version: u32,
    pub preset: WorkflowPreset,
    pub title: String,
    pub options: WorkflowOptions,
    pub steps: Vec<WorkflowStepSpec>,
}

fn default_schema_v1() -> u32 {
    WORKFLOW_SCHEMA_VERSION
}

/// Builds the canonical 6-phase step graph for any of the 4 MA-13.2 presets.
pub(crate) fn build_preset_plan(
    preset: WorkflowPreset,
    mut options: WorkflowOptions,
) -> WorkflowPlanSpec {
    options.normalize();
    let (en_read, en_translate, en_choice, en_control, en_summary) = match preset {
        WorkflowPreset::TranslateAndStory => (true, true, false, options.include_qa, true),
        WorkflowPreset::CheckReadyChapter => (false, false, false, true, options.export_report),
        WorkflowPreset::RedrawProposalsOnly => (true, false, true, true, options.export_report),
        WorkflowPreset::FullProcessing => (true, true, true, true, true),
        WorkflowPreset::Custom => (true, true, true, true, true),
    };
    if preset == WorkflowPreset::CheckReadyChapter {
        options.sfx_policy = SfxPolicy::Ignore;
        options.story_types.clear();
    } else if preset == WorkflowPreset::RedrawProposalsOnly {
        options.story_types.clear();
        if options.sfx_policy == SfxPolicy::Ignore {
            options.sfx_policy = SfxPolicy::ProposeRemove;
        }
    }

    let phase5_deps = {
        let mut d = vec!["phase1_check".to_string()];
        if en_read {
            d.push("phase2_read".into());
        }
        if en_translate {
            d.push("phase3_translate".into());
        }
        if en_choice {
            d.push("phase4_choice".into());
        }
        d
    };
    let phase6_deps = if en_control {
        vec!["phase5_control".into()]
    } else if en_translate {
        vec!["phase3_translate".into()]
    } else {
        vec!["phase1_check".into()]
    };

    let steps = vec![
        WorkflowStepSpec {
            step_key: "phase1_check".into(),
            phase: 1,
            action_kind: "read_status".into(),
            title: "Фаза 1 · Проверка папки, ревизий, моделей и места на диске".into(),
            depends_on: vec![],
            enabled: true,
            optional: false,
            params: json!({ "target_lang": options.target_lang }),
        },
        WorkflowStepSpec {
            step_key: "phase2_read".into(),
            phase: 2,
            action_kind: "search_chapter".into(),
            title: "Фаза 2 · Чтение, кандидаты ретуши и защита SFX до очистки".into(),
            depends_on: vec!["phase1_check".into()],
            enabled: en_read,
            optional: preset == WorkflowPreset::CheckReadyChapter,
            params: json!({
                "sfx_policy": options.sfx_policy.as_str(),
                "use_memory": options.use_memory,
                "use_vision": options.use_vision,
            }),
        },
        WorkflowStepSpec {
            step_key: "phase3_translate".into(),
            phase: 3,
            action_kind: "translate_folder".into(),
            title: "Фаза 3 · Локальный перевод, вычитка, очистка и первый рендер".into(),
            depends_on: vec!["phase1_check".into(), "phase2_read".into()],
            enabled: en_translate,
            optional: !matches!(
                preset,
                WorkflowPreset::TranslateAndStory | WorkflowPreset::FullProcessing
            ),
            params: json!({
                "target_lang": options.target_lang,
                "preserve_address": options.preserve_address,
                "local_only_locked": true,
            }),
        },
        WorkflowStepSpec {
            step_key: "phase4_choice".into(),
            phase: 4,
            action_kind: "apply_sfx_outcome".into(),
            title: "Фаза 4 · Выбор вариантов ретуши и звуков (пауза без GPU)".into(),
            depends_on: if en_translate {
                vec!["phase2_read".into(), "phase3_translate".into()]
            } else {
                vec!["phase2_read".into()]
            },
            enabled: en_choice,
            optional: true,
            params: json!({
                "sfx_policy": options.sfx_policy.as_str(),
                "pause_without_gpu": true,
                "d05_bar_mosaic_manual_only": true,
            }),
        },
        WorkflowStepSpec {
            step_key: "phase5_control".into(),
            phase: 5,
            action_kind: "read_qa".into(),
            title: "Фаза 5 · Публикация выбранного, рендер, QA и перепроверка".into(),
            depends_on: phase5_deps,
            enabled: en_control,
            optional: preset == WorkflowPreset::TranslateAndStory,
            params: json!({
                "include_qa": options.include_qa,
                "link_qa_to_mask": true,
            }),
        },
        WorkflowStepSpec {
            step_key: "phase6_summary".into(),
            phase: 6,
            action_kind: if !options.story_types.is_empty() {
                "story_export".into()
            } else {
                "read_report".into()
            },
            title: "Фаза 6 · Перечтение книги, «История», память и итоговый отчёт".into(),
            depends_on: phase6_deps,
            enabled: en_summary,
            optional: true,
            params: json!({
                "story_types": options.story_types,
                "boundary_page": options.boundary_page,
                "use_memory": options.use_memory,
                "update_memory": options.update_memory,
                "use_artist": options.use_artist,
                "export_report": options.export_report,
            }),
        },
    ];

    WorkflowPlanSpec {
        schema_version: WORKFLOW_SCHEMA_VERSION,
        preset,
        title: preset.title_ru().to_string(),
        options,
        steps,
    }
}

/// Deterministically parses a natural-language §1 chat request into the exact same canonical
/// `WorkflowPlanSpec` as the UI buttons. Rejects code/shell/SQL/ComfyUI graph injection!
pub(crate) fn parse_chat_workflow_request(
    raw_text: &str,
    default_lang: &str,
    boundary_page: Option<String>,
    series_id: Option<String>,
) -> Result<WorkflowPlanSpec, String> {
    let text = raw_text.trim();
    if text.is_empty() || text.len() > 2000 {
        return Err("Текст поручения для сценария должен быть от 1 до 2000 символов".into());
    }
    let low = text.to_ascii_lowercase();
    let lower_ru = text.to_lowercase();

    // Strict guard against arbitrary code, shell, SQL, URLs, or ComfyUI graphs in chat text!
    for forbidden in [
        "```",
        "shell",
        "os_exec",
        "powershell",
        "cmd.exe",
        "bash ",
        "drop table",
        "select * from",
        "comfy_graph",
        "http://",
        "https://",
        "<script",
    ] {
        if low.contains(forbidden) {
            return Err(format!(
                "Запрещённый фрагмент в описании сценария ({forbidden}): разрешены только локальные шаги MA-05 без кода и внешних графов"
            ));
        }
    }

    let wants_translate = lower_ru.contains("перевед")
        || low.contains("translate")
        || lower_ru.contains("полная обработка");
    let wants_qa = lower_ru.contains("сомнитель")
        || lower_ru.contains("провер")
        || lower_ru.contains("качеств")
        || low.contains("qa");
    let wants_sfx_remove =
        lower_ru.contains("удален") && (lower_ru.contains("звук") || low.contains("sfx"));
    let wants_sfx_replace =
        lower_ru.contains("замен") && (lower_ru.contains("звук") || low.contains("sfx"));
    let wants_sfx_keep = lower_ru.contains("остав")
        && (lower_ru.contains("японск") || lower_ru.contains("звук") || low.contains("sfx"));
    let wants_redraw = lower_ru.contains("ретуш")
        || lower_ru.contains("варианты удален")
        || wants_sfx_remove
        || wants_sfx_replace;
    let wants_address =
        lower_ru.contains("обращен") || lower_ru.contains("имена") || low.contains("name lock");
    let wants_memory = lower_ru.contains("памят") && lower_ru.contains("сери");
    let wants_update_memory =
        (lower_ru.contains("обнов") || lower_ru.contains("сохран")) && lower_ru.contains("памят");
    let wants_vision = low.contains("vision") || lower_ru.contains("зрени");
    let wants_artist =
        low.contains("artist") || low.contains("comfyui") || lower_ru.contains("художник");

    let target_lang = if lower_ru.contains("на русский") || lower_ru.contains("по-русски")
    {
        "ru".to_string()
    } else if lower_ru.contains("на английск") || low.contains("to english") {
        "en".to_string()
    } else if lower_ru.contains("ромадзи") || low.contains("romaji") {
        "romaji".to_string()
    } else {
        default_lang.to_string()
    };

    let mut story_types = Vec::new();
    if lower_ru.contains("аннотац") {
        story_types.push("annotation".into());
    }
    if lower_ru.contains("синопсис") {
        story_types.push("synopsis".into());
    }
    if lower_ru.contains("пересказ") {
        story_types.push("retelling".into());
    }
    if lower_ru.contains("новеллизац") {
        story_types.push("novelization".into());
    }
    if lower_ru.contains("персонаж") {
        story_types.push("characters".into());
    }
    if lower_ru.contains("хронолог") || lower_ru.contains("таймлайн") {
        story_types.push("timeline".into());
    }
    if lower_ru.contains("теги") || lower_ru.contains("тэги") {
        story_types.push("tags".into());
    }
    if lower_ru.contains("мотив") {
        story_types.push("motives".into());
    }
    if lower_ru.contains("сценарий главы") || lower_ru.contains("постраничный сценарий")
    {
        story_types.push("script".into());
    }

    let sfx_policy = if wants_sfx_remove {
        SfxPolicy::ProposeRemove
    } else if wants_sfx_replace {
        SfxPolicy::ProposeReplace
    } else if wants_sfx_keep {
        SfxPolicy::KeepJapanese
    } else if wants_redraw {
        SfxPolicy::ProposeRemove
    } else {
        SfxPolicy::Ignore
    };

    let preset = if wants_translate && (wants_redraw || !story_types.is_empty()) {
        if wants_redraw {
            WorkflowPreset::FullProcessing
        } else {
            WorkflowPreset::TranslateAndStory
        }
    } else if !wants_translate && wants_redraw {
        WorkflowPreset::RedrawProposalsOnly
    } else if !wants_translate && wants_qa {
        WorkflowPreset::CheckReadyChapter
    } else if wants_translate {
        WorkflowPreset::TranslateAndStory
    } else {
        return Err(
            "Не удалось определить локальный сценарий из текста. Укажите пресет или действие (перевод, проверка QA, предложения ретуши/SFX, «История»)."
                .into(),
        );
    };

    let options = WorkflowOptions {
        target_lang,
        preserve_address: wants_address || preset != WorkflowPreset::CheckReadyChapter,
        include_qa: wants_qa
            || preset == WorkflowPreset::FullProcessing
            || preset == WorkflowPreset::CheckReadyChapter,
        sfx_policy,
        story_types,
        boundary_page,
        use_memory: wants_memory || wants_update_memory,
        series_id,
        use_vision: wants_vision,
        use_artist: wants_artist,
        update_memory: wants_update_memory,
        allow_partial: false,
        export_report: true,
    };

    Ok(build_preset_plan(preset, options))
}

#[derive(Debug, Clone)]
pub(crate) struct PlanReadiness {
    pub local_model_id: Option<String>,
    pub local_model_ready: bool,
    pub model_reason: Option<String>,
    pub device_uncertain_review: Option<String>,
    pub reading_enabled: bool,
    pub actions_enabled: bool,
    pub qa_enabled: bool,
    pub layers_editor_enabled: bool,
    pub smart_redraw_enabled: bool,
    pub memory_enabled: bool,
    pub memory_series_bound: bool,
    pub vision_enabled: bool,
    pub vision_verified: bool,
    pub artist_available: bool,
    pub artist_unavailable_reason: Option<String>,
    pub lama_available: bool,
    pub free_disk_bytes: Option<u64>,
    pub has_unsaved_edits: bool,
    pub total_pages: usize,
    pub already_translated_pages: usize,
    pub pages_remaining_translate: usize,
    pub valid_page_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct UnavailableStepNotice {
    pub step_key: String,
    pub phase: u8,
    pub reason: String,
    pub adjustment_hint: String,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct PlanValidationResult {
    pub valid: bool,
    pub errors: Vec<String>,
    pub unavailable_steps: Vec<UnavailableStepNotice>,
    pub requires_plan_adjustment: bool,
    pub warnings: Vec<String>,
    pub execution_order: Vec<String>,
}

/// Validates MA-13.1/MA-13.2 invariants: closed MA-05 action kinds, cycle-free DAG,
/// dependency consistency after toggling, model/disk/resource readiness, and explicit
/// disclosure of unavailable promised steps (never silently skipping them!).
pub(crate) fn validate_workflow_plan(
    plan: &WorkflowPlanSpec,
    env: &PlanReadiness,
) -> PlanValidationResult {
    let mut errors = Vec::new();
    let mut unavailable_steps = Vec::new();
    let mut warnings = Vec::new();

    if plan.schema_version != WORKFLOW_SCHEMA_VERSION {
        errors.push(format!(
            "Неподдерживаемая версия схемы сценария: {}",
            plan.schema_version
        ));
    }
    if plan.steps.is_empty() || plan.steps.len() > MAX_WORKFLOW_STEPS {
        errors.push(format!(
            "Число шагов сценария должно быть от 1 до {MAX_WORKFLOW_STEPS}"
        ));
    }
    if env.total_pages == 0 {
        errors.push("В выбранной области главы нет страниц".into());
    }
    if let Some(ref rev) = env.device_uncertain_review {
        errors.push(format!(
            "Допуск вычислений заблокирован из-за неопределённого исхода ({rev}): сначала выполните сверку"
        ));
    }
    if env.has_unsaved_edits {
        errors.push(
            "В редакторе есть несохранённые правки страницы: сохраните или отмените их перед запуском сценария"
                .into(),
        );
    }
    if let Some(free) = env.free_disk_bytes {
        if free < 128 * 1024 * 1024 {
            errors.push("Недостаточно свободного места на диске (< 128 МиБ) для безопасного запуска сценария".into());
        }
    }

    // 1. Validate unique keys, closed MA-05 action kinds, and phase range 1..=6
    let mut by_key: HashMap<&str, &WorkflowStepSpec> = HashMap::new();
    for s in &plan.steps {
        let k = s.step_key.trim();
        if k.is_empty()
            || k.len() > 64
            || !k
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            errors.push(format!("Некорректный идентификатор шага: '{}'", s.step_key));
            continue;
        }
        if by_key.insert(k, s).is_some() {
            errors.push(format!("Повторяющийся шаг сценария: '{k}'"));
        }
        if !(1..=6).contains(&s.phase) {
            errors.push(format!(
                "Шаг '{k}' имеет недопустимую фазу {} (разрешены 1..6)",
                s.phase
            ));
        }
        if !ALLOWED_WORKFLOW_ACTION_KINDS.contains(&s.action_kind.as_str()) {
            errors.push(format!(
                "Шаг '{k}' использует запрещённый тип '{}' (разрешены только типы MA-05)",
                s.action_kind
            ));
        }
    }

    // 2. Cycle detection (Kahn's topological sort) + missing/disabled dependency check
    let mut in_deg: HashMap<&str, usize> = HashMap::new();
    let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
    for s in &plan.steps {
        in_deg.entry(s.step_key.as_str()).or_insert(0);
    }
    for s in &plan.steps {
        for dep in &s.depends_on {
            if dep == &s.step_key {
                errors.push(format!("Циклическая самозависимость шага '{}'", s.step_key));
                continue;
            }
            let Some(pred) = by_key.get(dep.as_str()) else {
                errors.push(format!(
                    "Шаг '{}' ссылается на несуществующую зависимость '{}'",
                    s.step_key, dep
                ));
                continue;
            };
            if s.enabled && !pred.enabled {
                errors.push(format!(
                    "Включённый шаг '{}' зависит от отключённого шага '{}' — включите зависимость или отключите шаг",
                    s.step_key, dep
                ));
            }
            adj.entry(dep.as_str())
                .or_default()
                .push(s.step_key.as_str());
            *in_deg.entry(s.step_key.as_str()).or_insert(0) += 1;
        }
    }
    let mut q: VecDeque<&str> = in_deg
        .iter()
        .filter(|(_, &d)| d == 0)
        .map(|(&k, _)| k)
        .collect();
    let mut order = Vec::new();
    let mut visited = HashSet::new();
    while let Some(u) = q.pop_front() {
        if !visited.insert(u) {
            continue;
        }
        order.push(u.to_string());
        if let Some(nbrs) = adj.get(u) {
            for &v in nbrs {
                if let Some(d) = in_deg.get_mut(v) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        q.push_back(v);
                    }
                }
            }
        }
    }
    if order.len() < by_key.len() {
        let cycle_nodes: Vec<&str> = by_key
            .keys()
            .copied()
            .filter(|k| !visited.contains(k))
            .collect();
        errors.push(format!(
            "Обнаружен цикл в зависимостях шагов сценария: {}",
            cycle_nodes.join(", ")
        ));
    }

    // 3. Per-step resource, feature, and model availability (NEVER silently skip a promised step!)
    let mut enabled_any = false;
    for s in &plan.steps {
        if !s.enabled {
            continue;
        }
        enabled_any = true;
        match s.step_key.as_str() {
            "phase2_read" => {
                if plan.options.use_vision && (!env.vision_enabled || !env.vision_verified) {
                    unavailable_steps.push(UnavailableStepNotice {
                        step_key: s.step_key.clone(),
                        phase: s.phase,
                        reason: "Запрошен Vision, но пара GGUF+mmproj не проверена или отключена (--no-ai-vision)".into(),
                        adjustment_hint: "Отключите опцию Vision в плане или проверьте пару GGUF+mmproj в разделе Vision".into(),
                    });
                }
                if plan.options.use_memory && (!env.memory_enabled || !env.memory_series_bound) {
                    unavailable_steps.push(UnavailableStepNotice {
                        step_key: s.step_key.clone(),
                        phase: s.phase,
                        reason: "Запрошена память произведения, но память отключена или глава не привязана к выбранной серии".into(),
                        adjustment_hint: "Отключите использование памяти в плане или выберите привязанную серию".into(),
                    });
                }
            }
            "phase3_translate" => {
                if !env.actions_enabled {
                    unavailable_steps.push(UnavailableStepNotice {
                        step_key: s.step_key.clone(),
                        phase: s.phase,
                        reason: "Запуск перевода через сценарий недоступен в режиме только чтения (--no-ai-actions)".into(),
                        adjustment_hint: "Отключите фазу перевода или запустите студию без --no-ai-actions".into(),
                    });
                } else if env.pages_remaining_translate > 0 && !env.local_model_ready {
                    unavailable_steps.push(UnavailableStepNotice {
                        step_key: s.step_key.clone(),
                        phase: s.phase,
                        reason: format!(
                            "Для перевода оставшихся {} стр. требуется локальная GGUF-модель ({})",
                            env.pages_remaining_translate,
                            env.model_reason.as_deref().unwrap_or("модель не выбрана")
                        ),
                        adjustment_hint: "Выберите локальную GGUF-модель в настройках или отключите фазу перевода для уже готовой главы".into(),
                    });
                }
            }
            "phase4_choice" => {
                if !env.layers_editor_enabled || !env.smart_redraw_enabled {
                    unavailable_steps.push(UnavailableStepNotice {
                        step_key: s.step_key.clone(),
                        phase: s.phase,
                        reason: "Предложения ретуши и SFX отключены (--no-ai-layers или --no-ai-smart)".into(),
                        adjustment_hint: "Отключите фазу выбора ретуши в плане либо запустите студию со Smart/слоями".into(),
                    });
                } else {
                    if plan.options.use_artist && !env.artist_available {
                        unavailable_steps.push(UnavailableStepNotice {
                            step_key: s.step_key.clone(),
                            phase: s.phase,
                            reason: format!(
                                "Запрошен профиль Artist (ComfyUI), но он недоступен ({})",
                                env.artist_unavailable_reason
                                    .as_deref()
                                    .unwrap_or("ComfyUI выключен")
                            ),
                            adjustment_hint: "Отключите опцию Artist для локальных предложений Fast/Smart либо включите и проверьте локальный ComfyUI".into(),
                        });
                    }
                    if !env.lama_available {
                        warnings.push("ONNX Anime-LaMa не загружен: предложения ретуши будут рассчитаны локальным Smart/CV".into());
                    }
                }
            }
            "phase5_control" => {
                if plan.options.include_qa && !env.qa_enabled {
                    unavailable_steps.push(UnavailableStepNotice {
                        step_key: s.step_key.clone(),
                        phase: s.phase,
                        reason: "Отчёт о качестве Мико отключён (--no-ai-qa)".into(),
                        adjustment_hint:
                            "Снимите опцию QA в плане или запустите студию без --no-ai-qa".into(),
                    });
                }
            }
            "phase6_summary" => {
                if plan.options.update_memory && (!env.memory_enabled || !env.memory_series_bound) {
                    unavailable_steps.push(UnavailableStepNotice {
                        step_key: s.step_key.clone(),
                        phase: s.phase,
                        reason: "Запрошено обновление памяти произведения, но память отключена (--no-ai-memory) или серия не привязана".into(),
                        adjustment_hint: "Отключите обновление памяти в плане либо привяжите главу к серии".into(),
                    });
                }
                if !plan.options.story_types.is_empty() {
                    if !env.reading_enabled {
                        unavailable_steps.push(UnavailableStepNotice {
                            step_key: s.step_key.clone(),
                            phase: s.phase,
                            reason: "Раздел «История» отключён (--no-ai-reading или --no-ai-chat)"
                                .into(),
                            adjustment_hint:
                                "Снимите виды «Истории» в плане, оставив только итоговый отчёт"
                                    .into(),
                        });
                    } else if !env.local_model_ready {
                        unavailable_steps.push(UnavailableStepNotice {
                            step_key: s.step_key.clone(),
                            phase: s.phase,
                            reason: format!(
                                "Для генерации текстов «Истории» ({}) нужна локальная GGUF-модель ({})",
                                plan.options.story_types.join(", "),
                                env.model_reason.as_deref().unwrap_or("не выбрана")
                            ),
                            adjustment_hint: "Выберите локальную GGUF-модель либо снимите генерацию «Истории» в плане".into(),
                        });
                    }
                    if plan.options.story_types.iter().any(|t| t == "annotation") {
                        match plan.options.boundary_page.as_deref() {
                            None => {
                                unavailable_steps.push(UnavailableStepNotice {
                                    step_key: s.step_key.clone(),
                                    phase: s.phase,
                                    reason: "Для «Аннотации без спойлеров» (T01) требуется явно указать безопасную границу (boundary_page)".into(),
                                    adjustment_hint: "Укажите последнюю страницу завязки или снимите аннотацию из списка «Истории»".into(),
                                });
                            }
                            Some(bp) if !env.valid_page_names.iter().any(|p| p == bp) => {
                                errors.push(format!(
                                    "Указанная страница границы аннотации '{bp}' не найдена в выбранной области"
                                ));
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
    }

    if !enabled_any {
        errors.push("В сценарии должен быть включён хотя бы один шаг".into());
    }

    let requires_plan_adjustment = !unavailable_steps.is_empty();
    let valid = errors.is_empty() && !requires_plan_adjustment;
    PlanValidationResult {
        valid,
        errors,
        unavailable_steps,
        requires_plan_adjustment,
        warnings,
        execution_order: order,
    }
}

/// Deterministic canonical hash of a workflow plan + target scope so identical requests from
/// chat and UI buttons produce the exact same `plan_hash` (MA-13.1 / M08).
pub(crate) fn canonical_plan_hash(
    plan: &WorkflowPlanSpec,
    folder_key: &str,
    pages: &[String],
    page_revisions: &[(String, u64)],
) -> String {
    let mut sorted_revs = page_revisions.to_vec();
    sorted_revs.sort_by(|a, b| a.0.cmp(&b.0));
    let payload = json!({
        "schema_version": plan.schema_version,
        "preset": plan.preset.as_str(),
        "options": plan.options,
        "steps": plan.steps,
        "folder_key": folder_key,
        "pages": pages,
        "page_revisions": sorted_revs,
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    hex::encode(Sha256::digest(&bytes))
}

// ---------------------------------------------------------------------------
// Saved user templates (`.miko/workflow_templates.json`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct SavedWorkflowTemplate {
    pub id: String,
    pub name: String,
    pub schema_version: u32,
    pub plan: WorkflowPlanSpec,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TemplatesStoreFile {
    schema_version: u32,
    templates: Vec<SavedWorkflowTemplate>,
}

fn templates_path(base_dir: &Path) -> PathBuf {
    base_dir.join(".miko").join(TEMPLATES_FILE)
}

pub(crate) fn load_workflow_templates(base_dir: &Path) -> Vec<SavedWorkflowTemplate> {
    let p = templates_path(base_dir);
    let Ok(raw) = fs::read(&p) else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_slice::<TemplatesStoreFile>(&raw) else {
        return Vec::new();
    };
    if parsed.schema_version != WORKFLOW_SCHEMA_VERSION {
        return Vec::new();
    }
    parsed.templates
}

pub(crate) fn save_workflow_template(
    base_dir: &Path,
    name: &str,
    plan: &WorkflowPlanSpec,
) -> Result<Vec<SavedWorkflowTemplate>, String> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed.len() > 80 {
        return Err("Название шаблона должно быть от 1 до 80 символов".into());
    }
    // Validate closed action kinds & acyclic graph before persisting template!
    for s in &plan.steps {
        if !ALLOWED_WORKFLOW_ACTION_KINDS.contains(&s.action_kind.as_str()) {
            return Err(format!(
                "В шаблоне запрещённый тип шага '{}'",
                s.action_kind
            ));
        }
    }
    let dummy_env = PlanReadiness {
        local_model_id: Some("local".into()),
        local_model_ready: true,
        model_reason: None,
        device_uncertain_review: None,
        reading_enabled: true,
        actions_enabled: true,
        qa_enabled: true,
        layers_editor_enabled: true,
        smart_redraw_enabled: true,
        memory_enabled: true,
        memory_series_bound: true,
        vision_enabled: true,
        vision_verified: true,
        artist_available: true,
        artist_unavailable_reason: None,
        lama_available: true,
        free_disk_bytes: None,
        has_unsaved_edits: false,
        total_pages: 1,
        already_translated_pages: 0,
        pages_remaining_translate: 0,
        valid_page_names: plan.options.boundary_page.clone().into_iter().collect(),
    };
    let check = validate_workflow_plan(plan, &dummy_env);
    if !check.errors.is_empty() {
        return Err(check.errors.join("; "));
    }

    let mut list = load_workflow_templates(base_dir);
    let id = format!(
        "tpl_{}",
        &hex::encode(Sha256::digest(trimmed.as_bytes()))[..12]
    );
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let entry = SavedWorkflowTemplate {
        id: id.clone(),
        name: trimmed.to_string(),
        schema_version: WORKFLOW_SCHEMA_VERSION,
        plan: plan.clone(),
        updated_at: now,
    };
    if let Some(ex) = list.iter_mut().find(|t| t.id == id) {
        *ex = entry;
    } else {
        if list.len() >= MAX_SAVED_TEMPLATES {
            return Err(format!(
                "Превышен лимит сохранённых шаблонов ({MAX_SAVED_TEMPLATES})"
            ));
        }
        list.push(entry);
    }
    persist_templates(base_dir, &list)?;
    Ok(list)
}

pub(crate) fn delete_workflow_template(
    base_dir: &Path,
    template_id: &str,
) -> Result<Vec<SavedWorkflowTemplate>, String> {
    let mut list = load_workflow_templates(base_dir);
    let before = list.len();
    list.retain(|t| t.id != template_id);
    if list.len() == before {
        return Err("Шаблон сценария не найден".into());
    }
    persist_templates(base_dir, &list)?;
    Ok(list)
}

fn persist_templates(base_dir: &Path, list: &[SavedWorkflowTemplate]) -> Result<(), String> {
    let dir = base_dir.join(".miko");
    fs::create_dir_all(&dir).map_err(|e| format!("Не создать .miko: {e}"))?;
    let payload = TemplatesStoreFile {
        schema_version: WORKFLOW_SCHEMA_VERSION,
        templates: list.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&payload).map_err(|e| e.to_string())?;
    let staged = StagedFile::new(&templates_path(base_dir), &bytes).map_err(|e| e.to_string())?;
    staged.commit().map_err(|e| e.to_string())?;
    Ok(())
}
