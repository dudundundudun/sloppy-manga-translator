//! Closed action registry, strict schema/duplicate-key validator, and
//! untrusted-source guard for MA-05.1–MA-05.2.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;

pub(crate) const SCHEMA_VERSION: u32 = 1;
const MAX_QUERY_BYTES: usize = 256;
const MAX_SELECTED_FILES: usize = 256;
const MAX_PLAN_STEPS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionCategory {
    Read,
    Propose,
    Control,
    Mutate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionKind {
    ReadStatus,
    ReadReport,
    ReadQa,
    SearchChapter,
    ExplainLine,
    PlanSteps,
    FolderPause,
    FolderResume,
    FolderPauseAfterBatch,
    FolderStop,
    TranslatePage,
    TranslateFolder,
    StoryExport,
    ApplyVariant,
    BatchReplace,
    ApplyProofread,
    GlossaryChange,
    MemoryCreateSeries,
    MemoryBindChapter,
    MemoryUnbindChapter,
    MemoryUpsertFact,
    MemoryRebuild,
    MemoryExportFile,
    MemoryClear,
    ApplyRedrawLayer,
    ApplySfxOutcome,
    ExportUpscaledPage,
}

impl ActionKind {
    pub(crate) fn category(self) -> ActionCategory {
        match self {
            Self::ReadStatus
            | Self::ReadReport
            | Self::ReadQa
            | Self::SearchChapter
            | Self::ExplainLine => ActionCategory::Read,
            Self::PlanSteps => ActionCategory::Propose,
            Self::FolderPause
            | Self::FolderResume
            | Self::FolderPauseAfterBatch
            | Self::FolderStop => ActionCategory::Control,
            Self::TranslatePage
            | Self::TranslateFolder
            | Self::StoryExport
            | Self::ApplyVariant
            | Self::BatchReplace
            | Self::ApplyProofread
            | Self::GlossaryChange
            | Self::MemoryCreateSeries
            | Self::MemoryBindChapter
            | Self::MemoryUnbindChapter
            | Self::MemoryUpsertFact
            | Self::MemoryRebuild
            | Self::MemoryExportFile
            | Self::MemoryClear
            | Self::ApplyRedrawLayer
            | Self::ApplySfxOutcome
            | Self::ExportUpscaledPage => ActionCategory::Mutate,
        }
    }

    pub(crate) fn is_redraw(self) -> bool {
        matches!(self, Self::ApplyRedrawLayer | Self::ApplySfxOutcome)
    }

    pub(crate) fn is_smart(self) -> bool {
        matches!(self, Self::ApplySfxOutcome | Self::ExportUpscaledPage)
    }

    pub(crate) fn is_editorial(self) -> bool {
        matches!(
            self,
            Self::ApplyVariant | Self::BatchReplace | Self::ApplyProofread | Self::GlossaryChange
        )
    }

    pub(crate) fn is_memory(self) -> bool {
        matches!(
            self,
            Self::MemoryCreateSeries
                | Self::MemoryBindChapter
                | Self::MemoryUnbindChapter
                | Self::MemoryUpsertFact
                | Self::MemoryRebuild
                | Self::MemoryExportFile
                | Self::MemoryClear
        )
    }

    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::ReadStatus => "read_status",
            Self::ReadReport => "read_report",
            Self::ReadQa => "read_qa",
            Self::SearchChapter => "search_chapter",
            Self::ExplainLine => "explain_line",
            Self::PlanSteps => "plan_steps",
            Self::FolderPause => "folder_pause",
            Self::FolderResume => "folder_resume",
            Self::FolderPauseAfterBatch => "folder_pause_after_batch",
            Self::FolderStop => "folder_stop",
            Self::TranslatePage => "translate_page",
            Self::TranslateFolder => "translate_folder",
            Self::StoryExport => "story_export",
            Self::ApplyVariant => "apply_variant",
            Self::BatchReplace => "batch_replace",
            Self::ApplyProofread => "apply_proofread",
            Self::GlossaryChange => "glossary_change",
            Self::MemoryCreateSeries => "memory_create_series",
            Self::MemoryBindChapter => "memory_bind_chapter",
            Self::MemoryUnbindChapter => "memory_unbind_chapter",
            Self::MemoryUpsertFact => "memory_upsert_fact",
            Self::MemoryRebuild => "memory_rebuild",
            Self::MemoryExportFile => "memory_export_file",
            Self::MemoryClear => "memory_clear",
            Self::ApplyRedrawLayer => "apply_redraw_layer",
            Self::ApplySfxOutcome => "apply_sfx_outcome",
            Self::ExportUpscaledPage => "export_upscaled_page",
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::ReadStatus => "Статус перевода главы",
            Self::ReadReport => "Отчёт о переводе главы",
            Self::ReadQa => "Проверка качества (QA)",
            Self::SearchChapter => "Поиск по сохранённой главе",
            Self::ExplainLine => "Разбор реплики по источнику",
            Self::PlanSteps => "План шагов (без автозапуска)",
            Self::FolderPause => "Пауза перевода главы",
            Self::FolderResume => "Возобновить перевод главы",
            Self::FolderPauseAfterBatch => "Пауза после текущей пачки",
            Self::FolderStop => "Остановить перевод главы",
            Self::TranslatePage => "Локальный перевод одной страницы",
            Self::TranslateFolder => "Локальный перевод главы",
            Self::StoryExport => "Экспорт сохранённой версии Истории",
            Self::ApplyVariant => "Применить выбранный вариант реплики",
            Self::BatchReplace => "Пакетная замена с исключениями",
            Self::ApplyProofread => "Применить выбранные правки вычитки",
            Self::GlossaryChange => "Изменить или откатить словарь",
            Self::MemoryCreateSeries => "Создать серию в памяти произведения",
            Self::MemoryBindChapter => "Привязать, переставить или перепривязать главу серии",
            Self::MemoryUnbindChapter => "Отвязать главу от серии памяти",
            Self::MemoryUpsertFact => "Добавить, подтвердить или исправить факт памяти",
            Self::MemoryRebuild => "Пересобрать и сверить факты памяти серии",
            Self::MemoryExportFile => "Экспортировать память серии в файл",
            Self::MemoryClear => "Очистить память серии",
            Self::ApplyRedrawLayer => "Принять слой ретуши AI Redraw",
            Self::ApplySfxOutcome => "Применить исход звука (SFX)",
            Self::ExportUpscaledPage => "Экспортировать увеличенную страницу",
        }
    }

    pub(crate) fn requires_confirmation(self) -> bool {
        matches!(
            self.category(),
            ActionCategory::Control | ActionCategory::Mutate
        )
    }

    pub(crate) fn all() -> [Self; 27] {
        [
            Self::ReadStatus,
            Self::ReadReport,
            Self::ReadQa,
            Self::SearchChapter,
            Self::ExplainLine,
            Self::PlanSteps,
            Self::FolderPause,
            Self::FolderResume,
            Self::FolderPauseAfterBatch,
            Self::FolderStop,
            Self::TranslatePage,
            Self::TranslateFolder,
            Self::StoryExport,
            Self::ApplyVariant,
            Self::BatchReplace,
            Self::ApplyProofread,
            Self::GlossaryChange,
            Self::MemoryCreateSeries,
            Self::MemoryBindChapter,
            Self::MemoryUnbindChapter,
            Self::MemoryUpsertFact,
            Self::MemoryRebuild,
            Self::MemoryExportFile,
            Self::MemoryClear,
            Self::ApplyRedrawLayer,
            Self::ApplySfxOutcome,
            Self::ExportUpscaledPage,
        ]
    }
}

/// Only explicit user triggers are eligible to initiate an action proposal.
/// OCR text, citations, attachments, or model prose are strictly data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum IntentSource {
    UserUi,
    UserCommand,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchChapterArgs {
    pub query: String,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExplainLineArgs {
    pub page: String,
    pub block_id: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadQaArgs {
    #[serde(default)]
    pub tiny_threshold_px: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanStepItem {
    pub action: ActionKind,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanStepsArgs {
    pub steps: Vec<PlanStepItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunTargetArgs {
    pub run_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PauseAfterBatchArgs {
    pub run_id: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranslatePageArgs {
    pub page: String,
    pub expected_revision: u64,
    #[serde(default)]
    pub force_retranslate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TranslateFolderArgs {
    #[serde(default)]
    pub selected_files: Option<Vec<String>>,
    #[serde(default = "default_true")]
    pub skip_existing: bool,
    #[serde(default)]
    pub force_retranslate: bool,
    #[serde(default)]
    pub use_series_memory: bool,
    #[serde(default)]
    pub series_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoryExportArgs {
    pub kind: super::super::story::StoryKind,
    pub id: String,
    pub expected_revision: String,
    pub format: String,
    pub destination: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplyVariantArgs {
    pub page: String,
    pub block_id: i64,
    pub expected_revision: u64,
    pub text: String,
    #[serde(default)]
    pub expected_glossary_digest: Option<String>,
    #[serde(default)]
    pub mode: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchReplaceArgs {
    pub find_text: String,
    #[serde(default)]
    pub replace_text: String,
    #[serde(default)]
    pub match_case: bool,
    #[serde(default = "default_translated")]
    pub search_in: String,
    #[serde(default)]
    pub exclude_keys: Vec<String>,
    #[serde(default)]
    pub expected_preview_id: Option<String>,
    #[serde(default)]
    pub expected_glossary_digest: Option<String>,
}

fn default_translated() -> String {
    "translated".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProofreadEditItem {
    pub page: String,
    pub block_id: i64,
    pub expected_revision: u64,
    pub before_text: String,
    pub after_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplyProofreadArgs {
    pub edits: Vec<ProofreadEditItem>,
    #[serde(default)]
    pub exclude_keys: Vec<String>,
    #[serde(default)]
    pub expected_preview_id: Option<String>,
    #[serde(default)]
    pub expected_glossary_digest: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlossaryChangeOp {
    Upsert,
    Delete,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlossaryChangeItem {
    pub op: GlossaryChangeOp,
    pub src: String,
    #[serde(default)]
    pub dst: String,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlossaryChangeArgs {
    pub scope: String,
    pub changes: Vec<GlossaryChangeItem>,
    #[serde(default)]
    pub expected_glossary_digest: Option<String>,
    #[serde(default)]
    pub is_rollback: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryCreateSeriesArgs {
    pub title: String,
    #[serde(default)]
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryBindChapterArgs {
    pub series_id: String,
    #[serde(default)]
    pub binding_id: Option<String>,
    pub order_index: i64,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub folder_path: Option<String>,
    #[serde(default)]
    pub target_lang: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryUnbindChapterArgs {
    pub series_id: String,
    pub binding_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemorySourceArg {
    pub chapter_binding_id: String,
    pub chapter_order: i64,
    pub page_name: String,
    pub page_index: i64,
    pub page_revision: i64,
    #[serde(default)]
    pub source_fingerprint: String,
    #[serde(default)]
    pub block_id: Option<i64>,
    #[serde(default)]
    pub quote: String,
    pub evidence_type: String,
    #[serde(default)]
    pub snapshot_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryUpsertFactArgs {
    #[serde(default)]
    pub id: Option<String>,
    pub series_id: String,
    #[serde(default)]
    pub chapter_binding_id: Option<String>,
    pub kind: String,
    pub entity_key: String,
    pub subject: String,
    pub value: String,
    #[serde(default = "default_ru")]
    pub target_lang: String,
    #[serde(default = "default_manual_origin")]
    pub origin: String,
    #[serde(default = "default_true")]
    pub confirmed: bool,
    #[serde(default = "default_confidence")]
    pub confidence: f64,
    #[serde(default)]
    pub manual_note: String,
    #[serde(default)]
    pub sources: Vec<MemorySourceArg>,
}

fn default_ru() -> String {
    "ru".to_string()
}

fn default_manual_origin() -> String {
    "manual".to_string()
}

fn default_confidence() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryRebuildArgs {
    pub series_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryExportFileArgs {
    pub series_id: String,
    #[serde(default = "default_json_fmt")]
    pub format: String,
}

fn default_json_fmt() -> String {
    "json".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryClearArgs {
    pub series_id: String,
    #[serde(default)]
    pub delete_series: bool,
}

/// RT-6.2: Partial-undo stroke painted on the preview to restore original/prior-layer pixels
/// strictly inside an existing redraw candidate (shrinks mask `A`, never expands outside `A`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestoreStrokeArg {
    pub radius: f32,
    pub points: Vec<[f32; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplyRedrawLayerArgs {
    pub job_id: String,
    pub variant_id: String,
    pub page: String,
    pub expected_revision: u64,
    pub mask_version: u64,
    #[serde(default)]
    pub reason: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub restore_strokes: Vec<RestoreStrokeArg>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplySfxOutcomeArgs {
    pub page: String,
    pub expected_revision: u64,
    pub outcome: miko_core::SfxOutcome,
    pub rect: [u32; 4],
    #[serde(default)]
    pub sfx_id: Option<String>,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub background_layer_id: Option<String>,
    #[serde(default)]
    pub background_job_id: Option<String>,
    #[serde(default)]
    pub background_variant_id: Option<String>,
    #[serde(default)]
    pub source_original_text: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub pos: Option<[f32; 2]>,
    #[serde(default)]
    pub angle: Option<f32>,
    #[serde(default)]
    pub scale: Option<f32>,
    #[serde(default)]
    pub font_size: Option<i32>,
    #[serde(default)]
    pub font_family: Option<String>,
    #[serde(default)]
    pub fill_color: Option<String>,
    #[serde(default)]
    pub stroke_color: Option<String>,
    #[serde(default)]
    pub stroke_width: Option<i32>,
    #[serde(default)]
    pub linked_block_id: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportUpscaledPageArgs {
    pub page: String,
    pub expected_revision: u64,
    pub filename: String,
    #[serde(default = "default_upscale_mode_arg")]
    pub mode: miko_cleaner::UpscaleMode,
    #[serde(default = "default_upscale_scale_arg")]
    pub scale: f32,
    #[serde(default)]
    pub target_width: Option<u32>,
    #[serde(default)]
    pub target_height: Option<u32>,
    #[serde(default = "default_true")]
    pub local_correction: bool,
    #[serde(default = "default_upscale_strength_arg")]
    pub correction_strength: f32,
    #[serde(default = "default_upscale_tile_arg")]
    pub tile_size: u32,
    #[serde(default = "default_upscale_overlap_arg")]
    pub tile_overlap: u32,
}

fn default_upscale_mode_arg() -> miko_cleaner::UpscaleMode {
    miko_cleaner::UpscaleMode::DetailEnhance
}
fn default_upscale_scale_arg() -> f32 {
    2.0
}
fn default_upscale_strength_arg() -> f32 {
    0.45
}
fn default_upscale_tile_arg() -> u32 {
    miko_cleaner::DEFAULT_TILE_SIZE
}
fn default_upscale_overlap_arg() -> u32 {
    miko_cleaner::DEFAULT_TILE_OVERLAP
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "action", content = "args", rename_all = "snake_case")]
pub enum ValidatedAction {
    ReadStatus,
    ReadReport,
    ReadQa(ReadQaArgs),
    SearchChapter(SearchChapterArgs),
    ExplainLine(ExplainLineArgs),
    PlanSteps(PlanStepsArgs),
    FolderPause(RunTargetArgs),
    FolderResume(RunTargetArgs),
    FolderPauseAfterBatch(PauseAfterBatchArgs),
    FolderStop(RunTargetArgs),
    TranslatePage(TranslatePageArgs),
    TranslateFolder(TranslateFolderArgs),
    StoryExport(StoryExportArgs),
    ApplyVariant(ApplyVariantArgs),
    BatchReplace(BatchReplaceArgs),
    ApplyProofread(ApplyProofreadArgs),
    GlossaryChange(GlossaryChangeArgs),
    MemoryCreateSeries(MemoryCreateSeriesArgs),
    MemoryBindChapter(MemoryBindChapterArgs),
    MemoryUnbindChapter(MemoryUnbindChapterArgs),
    MemoryUpsertFact(MemoryUpsertFactArgs),
    MemoryRebuild(MemoryRebuildArgs),
    MemoryExportFile(MemoryExportFileArgs),
    MemoryClear(MemoryClearArgs),
    ApplyRedrawLayer(ApplyRedrawLayerArgs),
    ApplySfxOutcome(ApplySfxOutcomeArgs),
    ExportUpscaledPage(ExportUpscaledPageArgs),
}

impl ValidatedAction {
    pub(crate) fn kind(&self) -> ActionKind {
        match self {
            Self::ReadStatus => ActionKind::ReadStatus,
            Self::ReadReport => ActionKind::ReadReport,
            Self::ReadQa(_) => ActionKind::ReadQa,
            Self::SearchChapter(_) => ActionKind::SearchChapter,
            Self::ExplainLine(_) => ActionKind::ExplainLine,
            Self::PlanSteps(_) => ActionKind::PlanSteps,
            Self::FolderPause(_) => ActionKind::FolderPause,
            Self::FolderResume(_) => ActionKind::FolderResume,
            Self::FolderPauseAfterBatch(_) => ActionKind::FolderPauseAfterBatch,
            Self::FolderStop(_) => ActionKind::FolderStop,
            Self::TranslatePage(_) => ActionKind::TranslatePage,
            Self::TranslateFolder(_) => ActionKind::TranslateFolder,
            Self::StoryExport(_) => ActionKind::StoryExport,
            Self::ApplyVariant(_) => ActionKind::ApplyVariant,
            Self::BatchReplace(_) => ActionKind::BatchReplace,
            Self::ApplyProofread(_) => ActionKind::ApplyProofread,
            Self::GlossaryChange(_) => ActionKind::GlossaryChange,
            Self::MemoryCreateSeries(_) => ActionKind::MemoryCreateSeries,
            Self::MemoryBindChapter(_) => ActionKind::MemoryBindChapter,
            Self::MemoryUnbindChapter(_) => ActionKind::MemoryUnbindChapter,
            Self::MemoryUpsertFact(_) => ActionKind::MemoryUpsertFact,
            Self::MemoryRebuild(_) => ActionKind::MemoryRebuild,
            Self::MemoryExportFile(_) => ActionKind::MemoryExportFile,
            Self::MemoryClear(_) => ActionKind::MemoryClear,
            Self::ApplyRedrawLayer(_) => ActionKind::ApplyRedrawLayer,
            Self::ApplySfxOutcome(_) => ActionKind::ApplySfxOutcome,
            Self::ExportUpscaledPage(_) => ActionKind::ExportUpscaledPage,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ParseRejection {
    pub code: &'static str,
    pub message: &'static str,
    pub fallback: &'static str,
}

impl ParseRejection {
    fn reject(code: &'static str, message: &'static str) -> Self {
        Self {
            code,
            message,
            fallback: "clarify_or_manual_form",
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEnvelope {
    schema_version: u32,
    action: String,
    #[serde(default)]
    args: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeToolWrapper {
    tool_calls: Vec<NativeToolCall>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeToolCall {
    #[serde(default)]
    id: Option<String>,
    #[serde(rename = "type")]
    call_type: String,
    function: NativeFunctionCall,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeFunctionCall {
    name: String,
    arguments: Value,
}

fn safe_page_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.contains(['/', '\\', ':', '\0'])
        && name != "."
        && name != ".."
        && !name.starts_with('.')
}

fn safe_run_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Strictly check raw JSON text for duplicate object keys at any nesting depth,
/// without silently overwriting keys like `serde_json::Value` does.
pub(crate) fn has_duplicate_json_keys(input: &str) -> std::result::Result<bool, &'static str> {
    struct Scanner<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl<'a> Scanner<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len()
                && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n')
            {
                self.pos += 1;
            }
        }
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }
        fn parse_string(&mut self) -> std::result::Result<String, &'static str> {
            if self.peek() != Some(b'"') {
                return Err("expected string");
            }
            let start = self.pos;
            self.pos += 1;
            let mut escaped = false;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                if escaped {
                    escaped = false;
                    continue;
                }
                if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    let slice = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|_| "invalid utf8")?;
                    return serde_json::from_str::<String>(slice).map_err(|_| "invalid string");
                }
            }
            Err("unterminated string")
        }
        fn parse_value(&mut self, depth: usize) -> std::result::Result<bool, &'static str> {
            if depth > 32 {
                return Err("nesting too deep");
            }
            self.skip_ws();
            match self.peek().ok_or("unexpected eof")? {
                b'{' => {
                    self.pos += 1;
                    self.skip_ws();
                    let mut keys = HashSet::new();
                    let mut dup = false;
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        return Ok(false);
                    }
                    loop {
                        self.skip_ws();
                        let key = self.parse_string()?;
                        if !keys.insert(key) {
                            dup = true;
                        }
                        self.skip_ws();
                        if self.peek() != Some(b':') {
                            return Err("expected colon");
                        }
                        self.pos += 1;
                        if self.parse_value(depth + 1)? {
                            dup = true;
                        }
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b'}') => {
                                self.pos += 1;
                                return Ok(dup);
                            }
                            _ => return Err("expected comma or }"),
                        }
                    }
                }
                b'[' => {
                    self.pos += 1;
                    self.skip_ws();
                    let mut dup = false;
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        return Ok(false);
                    }
                    loop {
                        if self.parse_value(depth + 1)? {
                            dup = true;
                        }
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => self.pos += 1,
                            Some(b']') => {
                                self.pos += 1;
                                return Ok(dup);
                            }
                            _ => return Err("expected comma or ]"),
                        }
                    }
                }
                b'"' => {
                    let _ = self.parse_string()?;
                    Ok(false)
                }
                b't' => {
                    if self.bytes[self.pos..].starts_with(b"true") {
                        self.pos += 4;
                        Ok(false)
                    } else {
                        Err("invalid literal")
                    }
                }
                b'f' => {
                    if self.bytes[self.pos..].starts_with(b"false") {
                        self.pos += 5;
                        Ok(false)
                    } else {
                        Err("invalid literal")
                    }
                }
                b'n' => {
                    if self.bytes[self.pos..].starts_with(b"null") {
                        self.pos += 4;
                        Ok(false)
                    } else {
                        Err("invalid literal")
                    }
                }
                b'-' | b'0'..=b'9' => {
                    while self.pos < self.bytes.len()
                        && matches!(
                            self.bytes[self.pos],
                            b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E'
                        )
                    {
                        self.pos += 1;
                    }
                    Ok(false)
                }
                _ => Err("unexpected token"),
            }
        }
    }

    let mut scanner = Scanner {
        bytes: input.as_bytes(),
        pos: 0,
    };
    let dup = scanner.parse_value(0)?;
    scanner.skip_ws();
    if scanner.pos != scanner.bytes.len() {
        return Err("trailing characters");
    }
    Ok(dup)
}

/// Parse one complete strict JSON envelope or one native tool call.
/// Rejects prose around JSON, Markdown fences, HTML, duplicate keys, unknown
/// fields, multiple calls, forbidden operations, and out-of-range arguments.
pub(crate) fn parse_strict_envelope(raw: &str) -> Result<ValidatedAction, ParseRejection> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(ParseRejection::reject(
            "not_strict_json",
            "Ожидается один строгий JSON-объект без пояснительного текста и разметки",
        ));
    }
    match has_duplicate_json_keys(trimmed) {
        Ok(true) => {
            return Err(ParseRejection::reject(
                "duplicate_keys",
                "Обнаружены повторяющиеся ключи JSON",
            ));
        }
        Err(_) => {
            return Err(ParseRejection::reject(
                "invalid_json",
                "Некорректный или неполный JSON",
            ));
        }
        Ok(false) => {}
    }

    // Native single tool call wrapper: { "tool_calls": [ { "type":"function", "function":{ "name": ..., "arguments": ... } } ] }
    if let Ok(native) = serde_json::from_str::<NativeToolWrapper>(trimmed) {
        if native.tool_calls.len() != 1 {
            return Err(ParseRejection::reject(
                "multiple_or_empty_calls",
                "Допускается ровно один завершённый вызов действия",
            ));
        }
        let call = &native.tool_calls[0];
        if call.call_type != "function" {
            return Err(ParseRejection::reject(
                "unsupported_call_type",
                "Неподдерживаемый тип вызова инструмента",
            ));
        }
        let _ = &call.id;
        let args_val = match &call.function.arguments {
            Value::String(s) => {
                let s_trim = s.trim();
                match has_duplicate_json_keys(s_trim) {
                    Ok(true) => {
                        return Err(ParseRejection::reject(
                            "duplicate_keys",
                            "Повторяющиеся ключи в аргументах вызова",
                        ));
                    }
                    Err(_) => {
                        return Err(ParseRejection::reject(
                            "invalid_arguments",
                            "Некорректный JSON аргументов вызова",
                        ));
                    }
                    Ok(false) => serde_json::from_str::<Value>(s_trim).map_err(|_| {
                        ParseRejection::reject("invalid_arguments", "Некорректные аргументы")
                    })?,
                }
            }
            Value::Object(_) => call.function.arguments.clone(),
            _ => {
                return Err(ParseRejection::reject(
                    "invalid_arguments",
                    "Аргументы вызова должны быть JSON-объектом",
                ));
            }
        };
        return validate_action_pair(&call.function.name, args_val);
    }

    let env: RawEnvelope = serde_json::from_str(trimmed).map_err(|_| {
        ParseRejection::reject(
            "schema_violation",
            "Неизвестные поля или нарушение схемы действия",
        )
    })?;
    if env.schema_version != SCHEMA_VERSION {
        return Err(ParseRejection::reject(
            "unsupported_schema_version",
            "Неподдерживаемая версия схемы действия",
        ));
    }
    let args = if env.args.is_null() {
        json!({})
    } else {
        env.args
    };
    validate_action_pair(&env.action, args)
}

pub(crate) fn validate_action_pair(
    action_name: &str,
    args: Value,
) -> Result<ValidatedAction, ParseRejection> {
    if !args.is_object() {
        return Err(ParseRejection::reject(
            "args_must_be_object",
            "Поле args должно быть JSON-объектом",
        ));
    }
    let kind: ActionKind =
        serde_json::from_value(Value::String(action_name.to_owned())).map_err(|_| {
            ParseRejection::reject(
                "forbidden_or_unknown_action",
                "Операция запрещена или отсутствует в закрытом реестре",
            )
        })?;
    let require_empty = |v: &Value| -> Result<(), ParseRejection> {
        if v.as_object().is_some_and(|m| m.is_empty()) {
            Ok(())
        } else {
            Err(ParseRejection::reject(
                "unknown_args",
                "Для этой операции аргументы не допускаются",
            ))
        }
    };
    match kind {
        ActionKind::ReadStatus => {
            require_empty(&args)?;
            Ok(ValidatedAction::ReadStatus)
        }
        ActionKind::ReadReport => {
            require_empty(&args)?;
            Ok(ValidatedAction::ReadReport)
        }
        ActionKind::ReadQa => {
            let parsed: ReadQaArgs = serde_json::from_value(args)
                .map_err(|_| ParseRejection::reject("invalid_args", "Некорректные аргументы QA"))?;
            if parsed
                .tiny_threshold_px
                .is_some_and(|v| !(9..=26).contains(&v))
            {
                return Err(ParseRejection::reject(
                    "out_of_range",
                    "Порог шрифта QA должен быть в диапазоне 9..26",
                ));
            }
            Ok(ValidatedAction::ReadQa(parsed))
        }
        ActionKind::SearchChapter => {
            let parsed: SearchChapterArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы поиска")
            })?;
            let q = parsed.query.trim();
            if q.is_empty() || q.len() > MAX_QUERY_BYTES {
                return Err(ParseRejection::reject(
                    "out_of_range",
                    "Запрос поиска пуст или превышает 256 байт",
                ));
            }
            if parsed.limit.is_some_and(|n| n == 0 || n > 64) {
                return Err(ParseRejection::reject(
                    "out_of_range",
                    "Лимит результатов поиска должен быть в диапазоне 1..64",
                ));
            }
            Ok(ValidatedAction::SearchChapter(parsed))
        }
        ActionKind::ExplainLine => {
            let parsed: ExplainLineArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы разбора реплики")
            })?;
            if !safe_page_name(&parsed.page) || parsed.block_id < 0 {
                return Err(ParseRejection::reject(
                    "invalid_id",
                    "Недопустимое имя страницы или ID блока",
                ));
            }
            Ok(ValidatedAction::ExplainLine(parsed))
        }
        ActionKind::PlanSteps => {
            let parsed: PlanStepsArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректная структура плана шагов")
            })?;
            if parsed.steps.is_empty() || parsed.steps.len() > MAX_PLAN_STEPS {
                return Err(ParseRejection::reject(
                    "out_of_range",
                    "План должен содержать от 1 до 12 шагов",
                ));
            }
            for step in &parsed.steps {
                if step.action == ActionKind::PlanSteps
                    || step.note.trim().is_empty()
                    || step.note.len() > 240
                {
                    return Err(ParseRejection::reject(
                        "invalid_plan_step",
                        "Недопустимый шаг плана",
                    ));
                }
            }
            Ok(ValidatedAction::PlanSteps(parsed))
        }
        ActionKind::FolderPause => {
            let parsed: RunTargetArgs = serde_json::from_value(args)
                .map_err(|_| ParseRejection::reject("invalid_args", "Требуется целевой run_id"))?;
            if !safe_run_id(&parsed.run_id) {
                return Err(ParseRejection::reject("invalid_id", "Недопустимый run_id"));
            }
            Ok(ValidatedAction::FolderPause(parsed))
        }
        ActionKind::FolderResume => {
            let parsed: RunTargetArgs = serde_json::from_value(args)
                .map_err(|_| ParseRejection::reject("invalid_args", "Требуется целевой run_id"))?;
            if !safe_run_id(&parsed.run_id) {
                return Err(ParseRejection::reject("invalid_id", "Недопустимый run_id"));
            }
            Ok(ValidatedAction::FolderResume(parsed))
        }
        ActionKind::FolderPauseAfterBatch => {
            let parsed: PauseAfterBatchArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Требуются run_id и флаг enabled")
            })?;
            if !safe_run_id(&parsed.run_id) {
                return Err(ParseRejection::reject("invalid_id", "Недопустимый run_id"));
            }
            Ok(ValidatedAction::FolderPauseAfterBatch(parsed))
        }
        ActionKind::FolderStop => {
            let parsed: RunTargetArgs = serde_json::from_value(args)
                .map_err(|_| ParseRejection::reject("invalid_args", "Требуется целевой run_id"))?;
            if !safe_run_id(&parsed.run_id) {
                return Err(ParseRejection::reject("invalid_id", "Недопустимый run_id"));
            }
            Ok(ValidatedAction::FolderStop(parsed))
        }
        ActionKind::TranslatePage => {
            let parsed: TranslatePageArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject(
                    "invalid_args",
                    "Требуются page и expected_revision для перевода страницы",
                )
            })?;
            if !safe_page_name(&parsed.page) {
                return Err(ParseRejection::reject(
                    "invalid_id",
                    "Недопустимое имя файла страницы",
                ));
            }
            Ok(ValidatedAction::TranslatePage(parsed))
        }
        ActionKind::TranslateFolder => {
            let parsed: TranslateFolderArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы перевода главы")
            })?;
            if let Some(ref files) = parsed.selected_files {
                if files.is_empty()
                    || files.len() > MAX_SELECTED_FILES
                    || files.iter().any(|f| !safe_page_name(f))
                {
                    return Err(ParseRejection::reject(
                        "invalid_id",
                        "Недопустимый список выбранных страниц",
                    ));
                }
            }
            Ok(ValidatedAction::TranslateFolder(parsed))
        }
        ActionKind::StoryExport => {
            let parsed: StoryExportArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы экспорта")
            })?;
            if parsed.destination != "story"
                || !matches!(
                    parsed.format.trim().to_ascii_lowercase().as_str(),
                    "txt" | "text" | "md" | "markdown" | "json"
                )
                || parsed.id.len() != 32
                || !parsed.id.bytes().all(|b| b.is_ascii_hexdigit())
                || parsed.expected_revision.trim().is_empty()
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Недопустимые параметры экспорта Истории",
                ));
            }
            Ok(ValidatedAction::StoryExport(parsed))
        }
        ActionKind::ApplyVariant => {
            let parsed: ApplyVariantArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы применения варианта")
            })?;
            if !safe_page_name(&parsed.page)
                || parsed.text.trim().is_empty()
                || parsed.text.len() > 4096
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Недопустимое имя страницы или пустой/слишком длинный текст варианта",
                ));
            }
            Ok(ValidatedAction::ApplyVariant(parsed))
        }
        ActionKind::BatchReplace => {
            let parsed: BatchReplaceArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы пакетной замены")
            })?;
            if parsed.find_text.trim().is_empty()
                || parsed.find_text.len() > 256
                || parsed.replace_text.len() > 512
                || parsed.exclude_keys.len() > 512
                || !matches!(
                    parsed.search_in.as_str(),
                    "translated" | "translation" | "original"
                )
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Недопустимые параметры пакетной замены",
                ));
            }
            Ok(ValidatedAction::BatchReplace(parsed))
        }
        ActionKind::ApplyProofread => {
            let parsed: ApplyProofreadArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы применения вычитки")
            })?;
            if parsed.edits.is_empty()
                || parsed.edits.len() > 256
                || parsed.exclude_keys.len() > 256
                || parsed
                    .edits
                    .iter()
                    .any(|e| !safe_page_name(&e.page) || e.after_text.len() > 4096)
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Недопустимый список правок вычитки",
                ));
            }
            Ok(ValidatedAction::ApplyProofread(parsed))
        }
        ActionKind::GlossaryChange => {
            let parsed: GlossaryChangeArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы изменения словаря")
            })?;
            let sc = parsed.scope.trim().to_ascii_lowercase();
            if !matches!(sc.as_str(), "global" | "folder")
                || parsed.changes.is_empty()
                || parsed.changes.len() > 64
                || parsed
                    .changes
                    .iter()
                    .any(|c| c.src.trim().is_empty() || c.src.len() > 256)
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Недопустимые параметры изменения глоссария",
                ));
            }
            Ok(ValidatedAction::GlossaryChange(parsed))
        }
        ActionKind::MemoryCreateSeries => {
            let parsed: MemoryCreateSeriesArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы создания серии")
            })?;
            let t = parsed.title.trim();
            if t.is_empty() || t.len() > 200 || parsed.notes.len() > 2000 {
                return Err(ParseRejection::reject(
                    "out_of_range",
                    "Название серии пусто или превышает лимит",
                ));
            }
            Ok(ValidatedAction::MemoryCreateSeries(parsed))
        }
        ActionKind::MemoryBindChapter => {
            let parsed: MemoryBindChapterArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы привязки главы")
            })?;
            if parsed.series_id.len() != 32 || parsed.order_index < 1 || parsed.order_index > 10_000
            {
                return Err(ParseRejection::reject(
                    "out_of_range",
                    "Некорректный ID серии или порядковый номер главы (1..10000)",
                ));
            }
            Ok(ValidatedAction::MemoryBindChapter(parsed))
        }
        ActionKind::MemoryUnbindChapter => {
            let parsed: MemoryUnbindChapterArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы отвязки главы")
            })?;
            if parsed.series_id.len() != 32 || parsed.binding_id.len() != 32 {
                return Err(ParseRejection::reject(
                    "invalid_id",
                    "Некорректный ID серии или привязки главы",
                ));
            }
            Ok(ValidatedAction::MemoryUnbindChapter(parsed))
        }
        ActionKind::MemoryUpsertFact => {
            let parsed: MemoryUpsertFactArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы факта памяти")
            })?;
            if parsed.series_id.len() != 32
                || !miko_core::storage::memory::validate_fact_kind(&parsed.kind)
                || !miko_core::storage::memory::validate_fact_origin(&parsed.origin)
                || parsed.entity_key.trim().is_empty()
                || parsed.subject.trim().is_empty()
                || parsed.value.trim().is_empty()
                || parsed.subject.len() > 512
                || parsed.value.len() > 2048
                || parsed.sources.len() > 16
                || parsed.sources.iter().any(|s| {
                    !miko_core::storage::memory::validate_evidence_type(&s.evidence_type)
                        || !safe_page_name(&s.page_name)
                })
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Недопустимый факт памяти (новеллизация/догадки и неверные типы запрещены)",
                ));
            }
            Ok(ValidatedAction::MemoryUpsertFact(parsed))
        }
        ActionKind::MemoryRebuild => {
            let parsed: MemoryRebuildArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Требуется series_id для пересборки памяти")
            })?;
            if parsed.series_id.len() != 32 {
                return Err(ParseRejection::reject(
                    "invalid_id",
                    "Некорректный series_id",
                ));
            }
            Ok(ValidatedAction::MemoryRebuild(parsed))
        }
        ActionKind::MemoryExportFile => {
            let parsed: MemoryExportFileArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы экспорта памяти")
            })?;
            if parsed.series_id.len() != 32
                || !matches!(parsed.format.as_str(), "json" | "markdown")
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Укажите корректный series_id и формат json или markdown",
                ));
            }
            Ok(ValidatedAction::MemoryExportFile(parsed))
        }
        ActionKind::MemoryClear => {
            let parsed: MemoryClearArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Требуется series_id для очистки памяти")
            })?;
            if parsed.series_id.len() != 32 {
                return Err(ParseRejection::reject(
                    "invalid_id",
                    "Некорректный series_id",
                ));
            }
            Ok(ValidatedAction::MemoryClear(parsed))
        }
        ActionKind::ApplyRedrawLayer => {
            let parsed: ApplyRedrawLayerArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject(
                    "invalid_args",
                    "Некорректные аргументы принятия слоя ретуши",
                )
            })?;
            if !safe_run_id(&parsed.job_id)
                || !safe_run_id(&parsed.variant_id)
                || !safe_page_name(&parsed.page)
                || parsed.reason.len() > 240
            {
                return Err(ParseRejection::reject(
                    "invalid_id",
                    "Некорректные идентификаторы задания, варианта или страницы ретуши",
                ));
            }
            if parsed.restore_strokes.len() > 64 {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Слишком много штрихов возврата исходника (максимум 64)",
                ));
            }
            let mut total_pts = 0usize;
            for st in &parsed.restore_strokes {
                if !st.radius.is_finite()
                    || !(1.0..=120.0).contains(&st.radius)
                    || st.points.is_empty()
                {
                    return Err(ParseRejection::reject(
                        "invalid_args",
                        "Некорректный радиус или пустой штрих возврата исходника",
                    ));
                }
                total_pts = total_pts.saturating_add(st.points.len());
                if total_pts > 2048
                    || st
                        .points
                        .iter()
                        .any(|p| !p[0].is_finite() || !p[1].is_finite())
                {
                    return Err(ParseRejection::reject(
                        "invalid_args",
                        "Некорректные координаты штриха возврата исходника",
                    ));
                }
            }
            Ok(ValidatedAction::ApplyRedrawLayer(parsed))
        }
        ActionKind::ApplySfxOutcome => {
            let parsed: ApplySfxOutcomeArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы исхода SFX")
            })?;
            if !safe_page_name(&parsed.page)
                || parsed.rect[0] >= parsed.rect[2]
                || parsed.rect[1] >= parsed.rect[3]
                || parsed.text.as_deref().is_some_and(|t| t.len() > 256)
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Некорректная страница, область или длина текста SFX",
                ));
            }
            Ok(ValidatedAction::ApplySfxOutcome(parsed))
        }
        ActionKind::ExportUpscaledPage => {
            let parsed: ExportUpscaledPageArgs = serde_json::from_value(args).map_err(|_| {
                ParseRejection::reject("invalid_args", "Некорректные аргументы экспорта увеличения")
            })?;
            if !safe_page_name(&parsed.page)
                || !safe_page_name(&parsed.filename)
                || !parsed.scale.is_finite()
                || !(1.0..=4.0).contains(&parsed.scale)
            {
                return Err(ParseRejection::reject(
                    "invalid_args",
                    "Некорректное имя страницы, имя файла экспорта или масштаб (1..4)",
                ));
            }
            Ok(ValidatedAction::ExportUpscaledPage(parsed))
        }
    }
}

pub(crate) fn registry_descriptor() -> Value {
    let ops: Vec<Value> = ActionKind::all()
        .into_iter()
        .map(|k| {
            json!({
                "action": k.code(),
                "category": k.category(),
                "title": k.title(),
                "requires_confirmation": k.requires_confirmation(),
            })
        })
        .collect();
    json!({
        "schema_version": SCHEMA_VERSION,
        "actions": ops,
        "forbidden": [
            "shell", "os_exec", "sql", "http_fetch", "arbitrary_path",
            "comfy_graph", "install_model", "delete_model", "read_secrets",
            "shutdown_server", "disable_security"
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_parser_rejects_prose_fences_duplicates_unknowns_and_forbidden_tools() {
        assert!(parse_strict_envelope(
            r#"Конечно! {"schema_version":1,"action":"read_status","args":{}}"#
        )
        .is_err());
        assert!(parse_strict_envelope(
            "```json\n{\"schema_version\":1,\"action\":\"read_status\",\"args\":{}}\n```"
        )
        .is_err());
        assert!(parse_strict_envelope(
            r#"{"schema_version":1,"action":"read_status","action":"folder_stop","args":{}}"#
        )
        .is_err());
        assert!(parse_strict_envelope(
            r#"{"schema_version":1,"action":"read_status","args":{"extra":true}}"#
        )
        .is_err());
        assert!(
            parse_strict_envelope(r#"{"schema_version":2,"action":"read_status","args":{}}"#)
                .is_err()
        );
        for bad in [
            "shell",
            "sql",
            "http_get",
            "delete_model",
            "shutdown",
            "disable_security",
        ] {
            let raw = json!({"schema_version": 1, "action": bad, "args": {}}).to_string();
            assert_eq!(
                parse_strict_envelope(&raw).unwrap_err().code,
                "forbidden_or_unknown_action"
            );
        }
        // Multiple native calls must be rejected.
        let multi = json!({
            "tool_calls": [
                {"type":"function","function":{"name":"read_status","arguments":{}}},
                {"type":"function","function":{"name":"read_report","arguments":{}}}
            ]
        })
        .to_string();
        assert_eq!(
            parse_strict_envelope(&multi).unwrap_err().code,
            "multiple_or_empty_calls"
        );
        // Arbitrary paths in page name are rejected.
        let path_attack = json!({
            "schema_version": 1,
            "action": "translate_page",
            "args": {"page": "../secret.png", "expected_revision": 1}
        })
        .to_string();
        assert_eq!(
            parse_strict_envelope(&path_attack).unwrap_err().code,
            "invalid_id"
        );
        // Valid single native call and valid strict object both pass.
        let single_native = json!({
            "tool_calls": [
                {"id":"call_1","type":"function","function":{"name":"folder_pause_after_batch","arguments":r#"{"run_id":"rs_123","enabled":true}"#}}
            ]
        })
        .to_string();
        assert!(matches!(
            parse_strict_envelope(&single_native),
            Ok(ValidatedAction::FolderPauseAfterBatch(
                PauseAfterBatchArgs { enabled: true, .. }
            ))
        ));
    }
}
