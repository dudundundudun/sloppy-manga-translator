//! MA-08 Quality Report: unified read-only deterministic QA over
//! `/chapter_qa_check`, `/folder_report`, `qa_lint`, and page geometry/order,
//! with 7 explicit categories separating facts, hypotheses, and unavailable
//! visual checks (before MA-15), page-by-page pagination, revision-bound
//! dismissals, stale detection, and `--no-ai-qa` rollback.
use super::actions::{
    own_tab_session, parse_strict_body, resolve_authorized_chapter, ActionError, ActionResult,
};
use crate::{
    chapter_book::{self, snapshot},
    compat, folder_job, AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    Json,
};
use miko_core::TextBlock;
use miko_ocr::{is_likely_sfx_text, sort_detections_reading_order, BubbleDetection};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

const DEFAULT_PAGE_LIMIT: usize = 5;
const MAX_PAGE_LIMIT: usize = 20;
const MAX_FINDINGS_PER_RESPONSE: usize = 64;
const MAX_IGNORED_ENTRIES: usize = 512;
const MAX_REPORT_EXCERPT_BYTES: usize = 2048;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QaCategory {
    RemainingSource,
    MissingLine,
    PoorCleaning,
    ArtDamage,
    BubbleOverflow,
    WrongOrder,
    SeamArtifact,
}

impl QaCategory {
    pub const ALL: [Self; 7] = [
        Self::RemainingSource,
        Self::MissingLine,
        Self::PoorCleaning,
        Self::ArtDamage,
        Self::BubbleOverflow,
        Self::WrongOrder,
        Self::SeamArtifact,
    ];

    pub fn code(self) -> &'static str {
        match self {
            Self::RemainingSource => "remaining_source",
            Self::MissingLine => "missing_line",
            Self::PoorCleaning => "poor_cleaning",
            Self::ArtDamage => "art_damage",
            Self::BubbleOverflow => "bubble_overflow",
            Self::WrongOrder => "wrong_order",
            Self::SeamArtifact => "seam_artifact",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::RemainingSource => "Оставшийся исходный текст",
            Self::MissingLine => "Пропущенная реплика",
            Self::PoorCleaning => "Плохая очистка",
            Self::ArtDamage => "Повреждение рисунка",
            Self::BubbleOverflow => "Выход за пузырь",
            Self::WrongOrder => "Неверный порядок",
            Self::SeamArtifact => "Шов",
        }
    }

    pub fn is_visual_only(self) -> bool {
        matches!(
            self,
            Self::PoorCleaning | Self::ArtDamage | Self::SeamArtifact
        )
    }

    pub fn unavailable_note(self) -> &'static str {
        match self {
            Self::PoorCleaning => {
                "Визуальная проверка качества очистки: сравнение оригинала и опубликованного вывода одной ревизии (MA-15.3)."
            }
            Self::ArtDamage => {
                "Визуальная проверка повреждения рисунка вне рамок текста и слоёв ретуши (MA-15.3)."
            }
            Self::SeamArtifact => {
                "Визуальная проверка резких швов по границам слоёв ретуши и свободных надписей (MA-15.3)."
            }
            _ => "Детерминированная текстовая и геометрическая проверка активна.",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FindingKind {
    Fact,
    Hypothesis,
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    High,
    Medium,
    Low,
    Info,
}

#[derive(Clone, Debug, Serialize)]
pub struct QaBasis {
    pub source: &'static str,
    pub rule: String,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct QaFindingActions {
    pub compare: bool,
    pub ignore: bool,
    pub suggest_translation: bool,
    pub open_mask: bool,
    pub open_mask_reason: &'static str,
}

#[derive(Clone, Debug, Serialize)]
pub struct QaFinding {
    pub id: String,
    pub category: QaCategory,
    pub category_label: &'static str,
    pub kind: FindingKind,
    pub severity: Severity,
    pub page: Option<String>,
    pub page_index: Option<usize>,
    pub block_id: Option<i64>,
    pub revision: u64,
    pub coords: Option<[i32; 4]>,
    pub explanation: String,
    pub basis: QaBasis,
    pub ignored: bool,
    pub actions: QaFindingActions,
}

#[derive(Clone)]
struct QaReportAnchor {
    report_id: String,
    folder: String,
    lang: String,
    snapshot_version: String,
    page_revisions: HashMap<String, (u64, String)>,
    /// Verified published output SHA-256 per page (MA-15.3 publication freshness check).
    page_output_shas: HashMap<String, String>,
}

#[derive(Default)]
pub(super) struct QaSession {
    anchor: Option<QaReportAnchor>,
    /// Revision-bound dismissals: `(page_name, page_revision, finding_id)`.
    ignored: HashSet<(String, u64, String)>,
}

impl QaSession {
    pub(super) fn clear(&mut self) {
        self.anchor = None;
        self.ignored.clear();
    }

    fn set_ignored(
        &mut self,
        page: String,
        revision: u64,
        finding_id: String,
        ignored: bool,
    ) -> Result<(), (StatusCode, &'static str)> {
        let key = (page, revision, finding_id);
        if ignored {
            if !self.ignored.contains(&key) && self.ignored.len() >= MAX_IGNORED_ENTRIES {
                return Err((
                    StatusCode::TOO_MANY_REQUESTS,
                    "Достигнут лимит игнорируемых замечаний в сеансе",
                ));
            }
            self.ignored.insert(key);
        } else {
            self.ignored.remove(&key);
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QaReportRequest {
    conversation_id: String,
    #[serde(default)]
    page_offset: Option<usize>,
    #[serde(default)]
    page_limit: Option<usize>,
    #[serde(default)]
    tiny_threshold_px: Option<i32>,
    #[serde(default)]
    category_filter: Option<QaCategory>,
    #[serde(default)]
    refresh: Option<bool>,
    /// MA-15.3: Optional local Vision hypothesis pass executed AFTER deterministic pixel & text QA.
    #[serde(default)]
    include_vision: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QaCheckRequest {
    conversation_id: String,
    report_id: String,
    snapshot_version: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct QaIgnoreRequest {
    conversation_id: String,
    report_id: String,
    snapshot_version: String,
    page: String,
    expected_revision: u64,
    finding_id: String,
    ignored: bool,
}

/// Returns true when a block is intentionally preserved as original text/SFX
/// or already in the target language, so QA must not produce false findings.
pub(crate) fn is_intentionally_preserved(block: &TextBlock, target_lang: &str) -> bool {
    let src = block.original_text.trim();
    let tr = block.translated_text.trim();
    if let Some(reason) = block.skip_reason.as_deref() {
        let r = reason.trim();
        if !r.is_empty() {
            return true;
        }
    }
    if !src.is_empty()
        && miko_core::is_text_already_in_target_lang(src, target_lang)
        && (tr.is_empty() || miko_core::is_translation_effectively_unchanged(block))
    {
        return true;
    }
    if block.is_free_text
        && !src.is_empty()
        && is_likely_sfx_text(src)
        && (tr.is_empty() || miko_core::is_translation_effectively_unchanged(block))
    {
        return true;
    }
    false
}

/// Checks whether a translation still contains untranslated CJK/Kana or other
/// foreign script characters unexpected for `target_lang`.
pub(crate) fn contains_source_script_leak(translated: &str, target_lang: &str) -> bool {
    let tr = translated.trim();
    if tr.is_empty() {
        return false;
    }
    if miko_translator::has_foreign_script_leak(tr, target_lang) {
        return true;
    }
    if matches!(
        target_lang.trim().to_ascii_lowercase().as_str(),
        "ru" | "en"
    ) {
        return tr.chars().any(|c| {
            matches!(
                c,
                '\u{3040}'..='\u{309F}' // Hiragana
                    | '\u{30A0}'..='\u{30FF}' // Katakana
                    | '\u{4E00}'..='\u{9FFF}' // CJK Unified Ideographs
                    | '\u{AC00}'..='\u{D7AF}' // Hangul
            )
        });
    }
    false
}

fn rect_iou(a: [i32; 4], b: [i32; 4]) -> f64 {
    let ix0 = a[0].max(b[0]);
    let iy0 = a[1].max(b[1]);
    let ix1 = a[2].min(b[2]);
    let iy1 = a[3].min(b[3]);
    let iw = (ix1 - ix0).max(0) as f64;
    let ih = (iy1 - iy0).max(0) as f64;
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let aa = ((a[2] - a[0]).max(0) as f64) * ((a[3] - a[1]).max(0) as f64);
    let ba = ((b[2] - b[0]).max(0) as f64) * ((b[3] - b[1]).max(0) as f64);
    let union = (aa + ba - inter).max(1.0);
    inter / union
}

/// Detects clear reading-order inversions among non-overlapping active dialogue
/// blocks compared against canonical `sort_detections_reading_order`.
pub(crate) fn detect_wrong_order(blocks: &[TextBlock], rtl: bool) -> Vec<(i64, i64, [i32; 4])> {
    let active: Vec<&TextBlock> = blocks
        .iter()
        .filter(|b| {
            !b.is_deleted
                && !b.is_free_text
                && b.bbox[2] > b.bbox[0]
                && b.bbox[3] > b.bbox[1]
                && !b.original_text.trim().is_empty()
        })
        .collect();
    if active.len() < 2 {
        return Vec::new();
    }
    let mut dets: Vec<BubbleDetection> = active
        .iter()
        .map(|b| BubbleDetection {
            bbox: b.bbox,
            text_bbox: b.text_bbox,
            bubble_polygon: b.bubble_polygon.clone(),
            confidence: if b.confidence > 0.0 {
                b.confidence
            } else {
                0.9
            },
            is_free_text: false,
            has_enclosing_frame: true,
            confirmed_by_two_detectors: false,
        })
        .collect();
    sort_detections_reading_order(&mut dets, rtl);

    // Map each active block bbox back to its canonical rank (handles distinct boxes cleanly).
    let mut canonical_rank = vec![0usize; active.len()];
    let mut used = vec![false; dets.len()];
    for (idx, blk) in active.iter().enumerate() {
        if let Some(pos) = dets
            .iter()
            .enumerate()
            .position(|(j, d)| !used[j] && d.bbox == blk.bbox)
        {
            used[pos] = true;
            canonical_rank[idx] = pos;
        } else {
            canonical_rank[idx] = idx;
        }
    }

    let mut out = Vec::new();
    for i in 0..(active.len() - 1) {
        if canonical_rank[i] <= canonical_rank[i + 1] {
            continue;
        }
        let a = active[i];
        let b = active[i + 1];
        if rect_iou(a.bbox, b.bbox) >= 0.05 {
            continue;
        }
        let ay_mid = (a.bbox[1] + a.bbox[3]) / 2;
        let by_mid = (b.bbox[1] + b.bbox[3]) / 2;
        let ax_mid = (a.bbox[0] + a.bbox[2]) / 2;
        let bx_mid = (b.bbox[0] + b.bbox[2]) / 2;
        let clearly_vertical = ay_mid - by_mid > 40;
        let same_band = (ay_mid - by_mid).abs() <= 40;
        let clearly_horizontal = if rtl {
            bx_mid - ax_mid > 40
        } else {
            ax_mid - bx_mid > 40
        };
        if clearly_vertical || (same_band && clearly_horizontal) {
            out.push((a.id, b.id, b.bbox));
        }
    }
    out
}

fn read_image_dimensions(path: &Path) -> Option<(i32, i32)> {
    let reader = image::ImageReader::open(path)
        .ok()?
        .with_guessed_format()
        .ok()?;
    let (w, h) = reader.into_dimensions().ok()?;
    Some((w as i32, h as i32))
}

fn sanitize_report_excerpt(raw: Option<&str>) -> (Option<String>, bool) {
    let Some(text) = raw else {
        return (None, false);
    };
    let mut out = String::new();
    let mut truncated = false;
    for line in text.lines() {
        let cleaned = if line.starts_with("Source:") || line.starts_with("Output:") {
            let prefix = line.split(':').next().unwrap_or("");
            format!("{prefix}: [chapter]")
        } else {
            line.to_owned()
        };
        if out.len() + cleaned.len() + 1 > MAX_REPORT_EXCERPT_BYTES {
            truncated = true;
            break;
        }
        out.push_str(&cleaned);
        out.push('\n');
    }
    (Some(out.trim_end().to_owned()), truncated)
}

fn make_actions(
    category: QaCategory,
    kind: FindingKind,
    has_block: bool,
    layers_enabled: bool,
) -> QaFindingActions {
    let is_unavailable = kind == FindingKind::Unavailable;
    let can_suggest = !is_unavailable
        && has_block
        && matches!(
            category,
            QaCategory::RemainingSource | QaCategory::MissingLine | QaCategory::BubbleOverflow
        );
    QaFindingActions {
        compare: !is_unavailable,
        ignore: !is_unavailable,
        suggest_translation: can_suggest,
        open_mask: !is_unavailable && layers_enabled,
        open_mask_reason: if is_unavailable {
            "Визуальная проверка недоступна до MA-15"
        } else if !layers_enabled {
            "Редактор слоёв отключён (--no-ai-layers)"
        } else {
            "Открыть ручную маску AI Redraw в области замечания (MA-11)"
        },
    }
}

fn make_finding_id(
    category: QaCategory,
    page: Option<&str>,
    block_id: Option<i64>,
    subkind: &str,
) -> String {
    let p = page.unwrap_or("_chapter");
    let b = block_id
        .map(|id| id.to_string())
        .unwrap_or_else(|| "0".into());
    format!("{}:{}:{}:{}", category.code(), p, b, subkind)
}

/// `POST /ai/qa/report` — builds or refreshes a paginated deterministic quality
/// report for the authorized chapter scope without writing to disk or calling LLM.
pub(crate) async fn report(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    if !state.qa_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Отчёт о качестве Мико отключён (--no-ai-qa). Используйте штатный /chapter_qa_check и /folder_report.",
        ));
    }
    let req: QaReportRequest = parse_strict_body(&body)?;
    let _refresh = req.refresh.unwrap_or(false);
    let (scope, ignored_snapshot) =
        own_tab_session(&state, &h, &req.conversation_id, false, |session| {
            let scope = resolve_authorized_chapter(session).ok_or_else(|| {
                ActionError::with(
                    StatusCode::PRECONDITION_FAILED,
                    "Откройте область главы для построения отчёта о качестве",
                )
            })?;
            Ok((scope, session.qa.ignored.clone()))
        })?;

    let snap = snapshot::read(&state, &scope.folder, &scope.lang).map_err(ActionError::status)?;
    let allowed: HashSet<&str> = scope.pages.iter().map(String::as_str).collect();
    let scope_pages: Vec<&snapshot::SourcePage> = snap
        .pages
        .iter()
        .filter(|p| allowed.is_empty() || allowed.contains(p.name.as_str()))
        .collect();

    let total_scope_pages = scope_pages.len();
    let page_limit = req
        .page_limit
        .unwrap_or(DEFAULT_PAGE_LIMIT)
        .clamp(1, MAX_PAGE_LIMIT);
    let page_offset = req.page_offset.unwrap_or(0).min(total_scope_pages);
    let page_end = (page_offset + page_limit).min(total_scope_pages);
    let slice_pages = &scope_pages[page_offset..page_end];
    let has_more = page_end < total_scope_pages;
    let next_page_offset = has_more.then_some(page_end);

    let threshold_px = req.tiny_threshold_px.unwrap_or(14).clamp(9, 26);

    // Combine existing studio services (MA-08.1): /chapter_qa_check + /folder_report.
    let chapter_qa = compat::chapter_qa_summary(&state, &scope.folder, &scope.lang, threshold_px)
        .map_err(|(code, _)| {
        ActionError::with(code, "Не удалось прочитать сводку /chapter_qa_check")
    })?;
    let folder_rep = folder_job::folder_report_summary(&state, &scope.folder, &scope.lang)
        .map_err(|(code, _)| {
            ActionError::with(code, "Не удалось прочитать сводку /folder_report")
        })?;

    let (src_dir, out_dir) = chapter_book::paths(&state, &scope.folder, &scope.lang)
        .map_err(|_| ActionError::with(StatusCode::FORBIDDEN, "Папка главы недоступна"))?;
    let manifest = folder_job::load_manifest(&out_dir);

    let mut page_revisions: HashMap<String, (u64, String)> = HashMap::new();
    for p in &scope_pages {
        page_revisions.insert(p.name.clone(), (p.revision, p.fingerprint.clone()));
    }

    // Index existing chapter_qa_summary issues by page name for deterministic enrichment.
    let mut qa_issues_by_page: HashMap<String, Vec<&Value>> = HashMap::new();
    if let Some(arr) = chapter_qa["issues"].as_array() {
        for item in arr {
            if let Some(pg) = item["page"].as_str() {
                qa_issues_by_page
                    .entry(pg.to_owned())
                    .or_default()
                    .push(item);
            }
        }
    }

    // Index folder_report page summaries by page name.
    let mut report_by_page: HashMap<String, &Value> = HashMap::new();
    if let Some(arr) = folder_rep["pages"].as_array() {
        for item in arr {
            if let Some(pg) = item["page"].as_str() {
                report_by_page.insert(pg.to_owned(), item);
            }
        }
    }

    let mut findings: Vec<QaFinding> = Vec::new();
    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut checked_blocks = 0usize;
    let mut intentional_preserved = 0usize;
    let mut translated_pages = 0usize;
    let mut unprocessed_pages = 0usize;
    let mut stale_source_pages = 0usize;
    let mut blank_pages = 0usize;
    let mut truncated_findings = false;

    let mut push_finding = |f: QaFinding| {
        if let Some(filter) = req.category_filter {
            if f.category != filter {
                return;
            }
        }
        if !seen_ids.insert(f.id.clone()) {
            return;
        }
        if findings.len() < MAX_FINDINGS_PER_RESPONSE {
            findings.push(f);
        } else {
            truncated_findings = true;
        }
    };

    // Tally chapter-wide page state coverage across all authorized scope pages.
    for sp in &scope_pages {
        let rep = report_by_page.get(&sp.name);
        let is_tr = rep
            .and_then(|r| r["is_translated"].as_bool())
            .unwrap_or(false);
        if is_tr {
            translated_pages += 1;
        }
        match sp.state {
            "unprocessed" | "missing" => {
                unprocessed_pages += 1;
            }
            "stale" => {
                stale_source_pages += 1;
            }
            "empty" => {
                blank_pages += 1;
            }
            _ => {}
        }
    }

    // Analyze each page in the requested pagination window.
    for sp in slice_pages {
        let page_name = sp.name.as_str();
        let page_idx = sp.page;
        let rev = sp.revision;
        let img_path = src_dir.join(page_name);
        let img_dims = read_image_dimensions(&img_path);
        let pmeta = &manifest["pages"][page_name];
        let blocks: Vec<TextBlock> = pmeta["blocks"]
            .as_array()
            .and_then(|arr| serde_json::from_value(Value::Array(arr.clone())).ok())
            .unwrap_or_default();

        // Unprocessed / missing manifest page reported as MissingLine fact.
        if matches!(sp.state, "unprocessed" | "missing") {
            let fid = make_finding_id(
                QaCategory::MissingLine,
                Some(page_name),
                None,
                "unprocessed_page",
            );
            let ignored = ignored_snapshot.contains(&(page_name.to_owned(), rev, fid.clone()));
            push_finding(QaFinding {
                id: fid,
                category: QaCategory::MissingLine,
                category_label: QaCategory::MissingLine.label(),
                kind: FindingKind::Fact,
                severity: Severity::High,
                page: Some(page_name.to_owned()),
                page_index: Some(page_idx),
                block_id: None,
                revision: rev,
                coords: None,
                explanation: "Страница отсутствует в манифесте перевода или не обработана.".into(),
                basis: QaBasis {
                    source: "folder_report",
                    rule: "missing_manifest_page".into(),
                    detail: format!("state={:?}", sp.state),
                },
                ignored,
                actions: make_actions(
                    QaCategory::MissingLine,
                    FindingKind::Fact,
                    false,
                    state.layers_editor_enabled(),
                ),
            });
            continue;
        }

        let block_by_id: HashMap<i64, &TextBlock> = blocks.iter().map(|b| (b.id, b)).collect();

        // 1. Per-block deterministic checks (bounds, emptiness, source/language, intentional SFX).
        for b in &blocks {
            if b.is_deleted {
                continue;
            }
            checked_blocks += 1;
            if is_intentionally_preserved(b, &scope.lang) {
                intentional_preserved += 1;
                continue;
            }

            let src = b.original_text.trim();
            let tr = b.translated_text.trim();

            // 1a. Missing translation or refusal stub -> MissingLine (Fact).
            if (tr.is_empty() || miko_translator::is_refusal_response(tr))
                && folder_job::needs_translation(b, &scope.lang)
            {
                let fid = make_finding_id(
                    QaCategory::MissingLine,
                    Some(page_name),
                    Some(b.id),
                    "missing_translation",
                );
                let ignored = ignored_snapshot.contains(&(page_name.to_owned(), rev, fid.clone()));
                let reason = if tr.is_empty() {
                    "Отсутствует перевод активной реплики."
                } else {
                    "Вместо перевода сохранена заглушка/отказ модели."
                };
                push_finding(QaFinding {
                    id: fid,
                    category: QaCategory::MissingLine,
                    category_label: QaCategory::MissingLine.label(),
                    kind: FindingKind::Fact,
                    severity: Severity::High,
                    page: Some(page_name.to_owned()),
                    page_index: Some(page_idx),
                    block_id: Some(b.id),
                    revision: rev,
                    coords: Some(b.bbox),
                    explanation: reason.into(),
                    basis: QaBasis {
                        source: "chapter_qa_check",
                        rule: "missing_translation".into(),
                        detail: format!("block #{}, orig_len={}", b.id, src.chars().count()),
                    },
                    ignored,
                    actions: make_actions(
                        QaCategory::MissingLine,
                        FindingKind::Fact,
                        true,
                        state.layers_editor_enabled(),
                    ),
                });
            }

            // 1b. Remaining source script inside translated text -> RemainingSource (Fact).
            if !tr.is_empty() && contains_source_script_leak(tr, &scope.lang) {
                let fid = make_finding_id(
                    QaCategory::RemainingSource,
                    Some(page_name),
                    Some(b.id),
                    "source_script_leak",
                );
                let ignored = ignored_snapshot.contains(&(page_name.to_owned(), rev, fid.clone()));
                push_finding(QaFinding {
                    id: fid,
                    category: QaCategory::RemainingSource,
                    category_label: QaCategory::RemainingSource.label(),
                    kind: FindingKind::Fact,
                    severity: Severity::High,
                    page: Some(page_name.to_owned()),
                    page_index: Some(page_idx),
                    block_id: Some(b.id),
                    revision: rev,
                    coords: Some(b.bbox),
                    explanation:
                        "В переведённой реплике остались непереведённые символы исходного языка."
                            .into(),
                    basis: QaBasis {
                        source: "qa_lint",
                        rule: "source_script_leak".into(),
                        detail: format!("target_lang={}, block #{}", scope.lang, b.id),
                    },
                    ignored,
                    actions: make_actions(
                        QaCategory::RemainingSource,
                        FindingKind::Fact,
                        true,
                        state.layers_editor_enabled(),
                    ),
                });
            }

            // 1c. Geometry bounds check -> BubbleOverflow (Fact).
            let degenerate = b.bbox[2] <= b.bbox[0] || b.bbox[3] <= b.bbox[1];
            let out_of_image = img_dims.is_some_and(|(w, h)| {
                b.bbox[0] < 0 || b.bbox[1] < 0 || b.bbox[2] > w || b.bbox[3] > h
            });
            let escapes_bubble = b.bubble_bbox.is_some_and(|bb| {
                b.bbox[0] < bb[0] - 8
                    || b.bbox[1] < bb[1] - 8
                    || b.bbox[2] > bb[2] + 8
                    || b.bbox[3] > bb[3] + 8
            });
            if degenerate || out_of_image || escapes_bubble {
                let subkind = if degenerate {
                    "degenerate_bbox"
                } else if out_of_image {
                    "bbox_out_of_page"
                } else {
                    "bbox_escapes_bubble"
                };
                let fid = make_finding_id(
                    QaCategory::BubbleOverflow,
                    Some(page_name),
                    Some(b.id),
                    subkind,
                );
                let ignored = ignored_snapshot.contains(&(page_name.to_owned(), rev, fid.clone()));
                let explanation = if degenerate {
                    "Некорректная нулевая или отрицательная рамка блока текста."
                } else if out_of_image {
                    "Рамка текста выходит за границы изображения страницы."
                } else {
                    "Рамка вёрстки выходит за границы обнаруженного пузыря (>8 px)."
                };
                push_finding(QaFinding {
                    id: fid,
                    category: QaCategory::BubbleOverflow,
                    category_label: QaCategory::BubbleOverflow.label(),
                    kind: FindingKind::Fact,
                    severity: Severity::High,
                    page: Some(page_name.to_owned()),
                    page_index: Some(page_idx),
                    block_id: Some(b.id),
                    revision: rev,
                    coords: Some(b.bbox),
                    explanation: explanation.into(),
                    basis: QaBasis {
                        source: "geometry",
                        rule: subkind.into(),
                        detail: format!("bbox={:?}", b.bbox),
                    },
                    ignored,
                    actions: make_actions(
                        QaCategory::BubbleOverflow,
                        FindingKind::Fact,
                        true,
                        state.layers_editor_enabled(),
                    ),
                });
            }
        }

        // 2. Reading-order deterministic check -> WrongOrder (Fact).
        let rtl = pmeta["ocr"]["rtl"].as_bool().unwrap_or(true);
        for (prev_id, curr_id, coords) in detect_wrong_order(&blocks, rtl) {
            let fid = make_finding_id(
                QaCategory::WrongOrder,
                Some(page_name),
                Some(curr_id),
                "reading_order",
            );
            let ignored = ignored_snapshot.contains(&(page_name.to_owned(), rev, fid.clone()));
            let dir_label = if rtl {
                "RTL (справа налево)"
            } else {
                "LTR (слева направо)"
            };
            push_finding(QaFinding {
                id: fid,
                category: QaCategory::WrongOrder,
                category_label: QaCategory::WrongOrder.label(),
                kind: FindingKind::Fact,
                severity: Severity::Medium,
                page: Some(page_name.to_owned()),
                page_index: Some(page_idx),
                block_id: Some(curr_id),
                revision: rev,
                coords: Some(coords),
                explanation: format!(
                    "Реплика №{curr_id} идёт после №{prev_id}, но по порядку чтения {dir_label} расположена раньше."
                ),
                basis: QaBasis {
                    source: "geometry",
                    rule: "reading_order_inversion".into(),
                    detail: format!("prev=#{prev_id}, curr=#{curr_id}, rtl={rtl}"),
                },
                ignored,
                actions: make_actions(
                    QaCategory::WrongOrder,
                    FindingKind::Fact,
                    true,
                    state.layers_editor_enabled(),
                ),
            });
        }

        // 3. Merge existing `/chapter_qa_check` issues for this page (respecting intentional SFX).
        if let Some(items) = qa_issues_by_page.get(page_name) {
            for item in items {
                let raw_kind = item["kind"].as_str().unwrap_or("");
                let bid = item["block_id"].as_i64();
                let blk_opt = bid.and_then(|id| block_by_id.get(&id).copied());
                if let Some(blk) = blk_opt {
                    if is_intentionally_preserved(blk, &scope.lang) {
                        continue;
                    }
                }
                let coords = blk_opt.map(|b| b.bbox);
                let reason = item["reason"]
                    .as_str()
                    .unwrap_or("Замечание штатного инспектора QA")
                    .to_owned();
                let mapped = match raw_kind {
                    "script" => Some((
                        QaCategory::RemainingSource,
                        FindingKind::Fact,
                        Severity::High,
                        "source_script_leak",
                    )),
                    "name_drift" | "canon_slang" | "grammar_anchor" | "style_ban" | "subject"
                    | "reading_conflict" => Some((
                        QaCategory::RemainingSource,
                        FindingKind::Hypothesis,
                        Severity::Medium,
                        raw_kind,
                    )),
                    "missing_translation" => Some((
                        QaCategory::MissingLine,
                        FindingKind::Fact,
                        Severity::High,
                        "missing_translation",
                    )),
                    "ocr_noise" => Some((
                        QaCategory::MissingLine,
                        FindingKind::Hypothesis,
                        Severity::Low,
                        "ocr_noise",
                    )),
                    "crowded_bubble" | "glued_dots" | "duplicate" => Some((
                        QaCategory::BubbleOverflow,
                        FindingKind::Fact,
                        Severity::Medium,
                        raw_kind,
                    )),
                    "tiny_font" => Some((
                        QaCategory::BubbleOverflow,
                        FindingKind::Hypothesis,
                        Severity::Low,
                        "tiny_font",
                    )),
                    _ => None,
                };
                if let Some((cat, kind, sev, subkind)) = mapped {
                    let fid = make_finding_id(cat, Some(page_name), bid, subkind);
                    let ignored =
                        ignored_snapshot.contains(&(page_name.to_owned(), rev, fid.clone()));
                    push_finding(QaFinding {
                        id: fid,
                        category: cat,
                        category_label: cat.label(),
                        kind,
                        severity: sev,
                        page: Some(page_name.to_owned()),
                        page_index: Some(page_idx),
                        block_id: bid,
                        revision: rev,
                        coords,
                        explanation: reason,
                        basis: QaBasis {
                            source: "chapter_qa_check",
                            rule: raw_kind.to_owned(),
                            detail: format!("page={page_name}, block={:?}", bid),
                        },
                        ignored,
                        actions: make_actions(
                            cat,
                            kind,
                            bid.is_some(),
                            state.layers_editor_enabled(),
                        ),
                    });
                }
            }
        }
    }

    // 4. MA-15.3: Deterministic visual comparison (original vs published output of ONE verified revision
    //    with output_sha256 freshness check) covering PoorCleaning, ArtDamage, and SeamArtifact!
    let mut page_output_shas: HashMap<String, String> = HashMap::new();
    let mut visual_checked_pages: usize = 0;
    let mut visual_unavailable_pages: usize = 0;
    let mut visual_tiled_long_strips: usize = 0;
    let mut unavailable_checks: Vec<QaFinding> = Vec::new();
    let mut vision_candidate_pages: Vec<(String, usize, u64)> = Vec::new();

    for sp in slice_pages {
        let page_name = sp.name.as_str();
        let page_idx = sp.page;
        let rev = sp.revision;
        let audit = compat::inspect_visual_pair_for_revision(
            &src_dir,
            &out_dir,
            &manifest,
            page_name,
            &scope.lang,
        );
        if !audit.output_sha256.is_empty() {
            page_output_shas.insert(page_name.to_owned(), audit.output_sha256.clone());
        }
        if audit.checked {
            visual_checked_pages += 1;
            if audit.tiled_long_strip {
                visual_tiled_long_strips += 1;
            }
            if vision_candidate_pages.len() < 4 {
                vision_candidate_pages.push((page_name.to_owned(), page_idx, rev));
            }
            for vf in audit.findings {
                let cat = match vf.category {
                    "poor_cleaning" => QaCategory::PoorCleaning,
                    "art_damage" => QaCategory::ArtDamage,
                    "seam_artifact" => QaCategory::SeamArtifact,
                    _ => continue,
                };
                let kind = if vf.is_fact {
                    FindingKind::Fact
                } else {
                    FindingKind::Hypothesis
                };
                let sev = match vf.severity {
                    "high" => Severity::High,
                    "medium" => Severity::Medium,
                    _ => Severity::Low,
                };
                let fid = make_finding_id(cat, Some(page_name), vf.block_id, vf.rule);
                let ignored = ignored_snapshot.contains(&(page_name.to_owned(), rev, fid.clone()));
                push_finding(QaFinding {
                    id: fid,
                    category: cat,
                    category_label: cat.label(),
                    kind,
                    severity: sev,
                    page: Some(page_name.to_owned()),
                    page_index: Some(page_idx),
                    block_id: vf.block_id,
                    revision: rev,
                    coords: Some(vf.coords),
                    explanation: vf.explanation,
                    basis: QaBasis {
                        source: "visual_pair",
                        rule: vf.rule.to_owned(),
                        detail: vf.detail,
                    },
                    ignored,
                    actions: make_actions(
                        cat,
                        kind,
                        vf.block_id.is_some(),
                        state.layers_editor_enabled(),
                    ),
                });
            }
        } else {
            visual_unavailable_pages += 1;
            let reason = audit
                .unavailable_reason
                .unwrap_or_else(|| "Публикация недоступна для визуального сравнения".into());
            for cat in QaCategory::ALL {
                if !cat.is_visual_only() {
                    continue;
                }
                if let Some(filter) = req.category_filter {
                    if cat != filter {
                        continue;
                    }
                }
                let fid = make_finding_id(cat, Some(page_name), None, "visual_unavailable");
                unavailable_checks.push(QaFinding {
                    id: fid,
                    category: cat,
                    category_label: cat.label(),
                    kind: FindingKind::Unavailable,
                    severity: Severity::Info,
                    page: Some(page_name.to_owned()),
                    page_index: Some(page_idx),
                    block_id: None,
                    revision: rev,
                    coords: None,
                    explanation: format!("{}: {reason}", cat.label()),
                    basis: QaBasis {
                        source: "visual_unavailable",
                        rule: "publication_unavailable_or_stale".into(),
                        detail: format!("page={page_name}, rev={rev}"),
                    },
                    ignored: false,
                    actions: make_actions(
                        cat,
                        FindingKind::Unavailable,
                        false,
                        state.layers_editor_enabled(),
                    ),
                });
            }
        }
    }

    // 4b. MA-15.3: Optional Vision hypothesis pass AFTER deterministic checks (strictly Hypothesis, 0 writes!).
    let mut vision_qa_status = "skipped_not_requested";
    let mut vision_qa_note =
        "Визуальный проход Vision не запрашивался (выполнены детерминированные проверки по 7 классам)."
            .to_string();
    let mut vision_hypotheses_added: usize = 0;

    if req.include_vision == Some(true) {
        if !state.vision_enabled() {
            vision_qa_status = "unavailable";
            vision_qa_note = "Vision отключён (--no-ai-vision); сохранены детерминированные проверки по 7 классам.".into();
        } else if vision_candidate_pages.is_empty() {
            vision_qa_status = "unavailable";
            vision_qa_note =
                "Нет опубликованных страниц с актуальным output_sha256 для прохода Vision.".into();
        } else if let Ok(profile) = super::selection(&state) {
            let model_id = format!("llamacpp::{}", profile.model);
            let pair = state.translator.llamacpp().inspect_vision_pair(&model_id);
            if pair.verified && pair.state == miko_translator::VisionState::Available {
                vision_qa_status = "checked";
                for (vpage, vidx, vrev) in &vision_candidate_pages {
                    let out_p = out_dir.join(vpage);
                    let enc = tokio::task::spawn_blocking(move || {
                        let im = image::open(&out_p).ok()?.to_rgb8();
                        let (ow, oh) = im.dimensions();
                        let max_side = ow.max(oh);
                        let resized = if max_side > 1024 {
                            let scale = 1024.0 / max_side as f64;
                            image::imageops::resize(
                                &im,
                                ((ow as f64 * scale).round() as u32).max(1),
                                ((oh as f64 * scale).round() as u32).max(1),
                                image::imageops::FilterType::Triangle,
                            )
                        } else {
                            im
                        };
                        let mut buf = Vec::new();
                        let mut enc =
                            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 85);
                        enc.encode_image(&resized).ok()?;
                        Some((
                            base64::Engine::encode(
                                &base64::engine::general_purpose::STANDARD,
                                &buf,
                            ),
                            ow as i32,
                            oh as i32,
                        ))
                    })
                    .await
                    .ok()
                    .flatten();
                    let Some((b64, ow, oh)) = enc else {
                        continue;
                    };
                    let sys = "You are a manga QA inspector. Inspect the published translated manga page and report ONLY likely visual or text defects as hypotheses in strict JSON: {\"hypotheses\": [{\"category\": \"remaining_source|missing_line|poor_cleaning|art_damage|bubble_overflow|wrong_order|seam_artifact\", \"explanation\": \"short Russian explanation\", \"coords_norm_1000\": [x0,y0,x1,y1]}]}. If no clear visual defect is visible, return {\"hypotheses\": []}.";
                    let user = format!("Inspect published page {vpage} (rev {vrev}).");
                    if let Ok(raw) = state
                        .translator
                        .call_local_vision_prompt(
                            "Визуальный QA (Vision-гипотезы)",
                            &model_id,
                            sys,
                            &user,
                            profile.context,
                            profile.cpu_moe,
                            &[b64.as_str()],
                        )
                        .await
                    {
                        if let Some(start) = raw.find('{') {
                            if let Some(end) = raw.rfind('}') {
                                if let Ok(v) = serde_json::from_str::<Value>(&raw[start..=end]) {
                                    if let Some(arr) = v["hypotheses"].as_array() {
                                        for (hi, item) in arr.iter().take(6).enumerate() {
                                            let cat_s = item["category"].as_str().unwrap_or("");
                                            let cat = match cat_s {
                                                "remaining_source" => QaCategory::RemainingSource,
                                                "missing_line" => QaCategory::MissingLine,
                                                "poor_cleaning" => QaCategory::PoorCleaning,
                                                "art_damage" => QaCategory::ArtDamage,
                                                "bubble_overflow" => QaCategory::BubbleOverflow,
                                                "wrong_order" => QaCategory::WrongOrder,
                                                "seam_artifact" => QaCategory::SeamArtifact,
                                                _ => continue,
                                            };
                                            let expl = item["explanation"]
                                                .as_str()
                                                .map(str::trim)
                                                .filter(|s| !s.is_empty())
                                                .unwrap_or("Гипотеза визуального QA (требует ручной проверки)");
                                            let coords = item["coords_norm_1000"]
                                                .as_array()
                                                .filter(|a| a.len() == 4)
                                                .map(|a| {
                                                    let n = |k: usize, m: i32| {
                                                        ((a[k]
                                                            .as_f64()
                                                            .unwrap_or(0.0)
                                                            .clamp(0.0, 1000.0)
                                                            / 1000.0)
                                                            * m as f64)
                                                            .round()
                                                            as i32
                                                    };
                                                    [n(0, ow), n(1, oh), n(2, ow), n(3, oh)]
                                                });
                                            let sub = format!("vision_h{hi}");
                                            let fid = make_finding_id(cat, Some(vpage), None, &sub);
                                            let ignored = ignored_snapshot.contains(&(
                                                vpage.clone(),
                                                *vrev,
                                                fid.clone(),
                                            ));
                                            push_finding(QaFinding {
                                                id: fid,
                                                category: cat,
                                                category_label: cat.label(),
                                                kind: FindingKind::Hypothesis,
                                                severity: Severity::Low,
                                                page: Some(vpage.clone()),
                                                page_index: Some(*vidx),
                                                block_id: None,
                                                revision: *vrev,
                                                coords,
                                                explanation: format!("Гипотеза Vision: {expl}"),
                                                basis: QaBasis {
                                                    source: "vision_qa",
                                                    rule: "vision_hypothesis".into(),
                                                    detail: format!(
                                                        "model={}, page={vpage}",
                                                        profile.model
                                                    ),
                                                },
                                                ignored,
                                                actions: make_actions(
                                                    cat,
                                                    FindingKind::Hypothesis,
                                                    false,
                                                    state.layers_editor_enabled(),
                                                ),
                                            });
                                            vision_hypotheses_added += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                vision_qa_note = format!(
                    "Выполнен проход локальной Vision-модели ({}, страниц: {}, гипотез: {}). Гипотезы отделены от подтверждённых фактов.",
                    profile.model,
                    vision_candidate_pages.len(),
                    vision_hypotheses_added
                );
            } else {
                vision_qa_status = "unavailable";
                vision_qa_note = "Локальная Vision-пара GGUF+mmproj не проверена; выполнены детерминированные проверки по 7 классам.".into();
            }
        } else {
            vision_qa_status = "unavailable";
            vision_qa_note = "Локальная GGUF-модель не выбрана; выполнены детерминированные проверки по 7 классам.".into();
        }
    }

    // Build per-category coverage table covering all 7 categories.
    let visual_qa_available = visual_checked_pages > 0;
    let visual_cat_status = if visual_checked_pages > 0 && visual_unavailable_pages == 0 {
        "checked"
    } else if visual_checked_pages > 0 {
        "partial"
    } else {
        "unavailable"
    };
    let mut category_coverage = Vec::with_capacity(QaCategory::ALL.len());
    for cat in QaCategory::ALL {
        let cat_findings: Vec<&QaFinding> = findings.iter().filter(|f| f.category == cat).collect();
        let facts_count = cat_findings
            .iter()
            .filter(|f| f.kind == FindingKind::Fact && !f.ignored)
            .count();
        let hypotheses_count = cat_findings
            .iter()
            .filter(|f| f.kind == FindingKind::Hypothesis && !f.ignored)
            .count();
        let ignored_count = cat_findings.iter().filter(|f| f.ignored).count();
        category_coverage.push(json!({
            "category": cat.code(),
            "label": cat.label(),
            "visual_only": cat.is_visual_only(),
            "status": if cat.is_visual_only() { visual_cat_status } else { "checked" },
            "facts": facts_count,
            "hypotheses": hypotheses_count,
            "ignored": ignored_count,
            "note": cat.unavailable_note(),
        }));
    }

    let facts_active = findings
        .iter()
        .filter(|f| f.kind == FindingKind::Fact && !f.ignored)
        .count();
    let hypotheses_active = findings
        .iter()
        .filter(|f| f.kind == FindingKind::Hypothesis && !f.ignored)
        .count();
    let ignored_total = findings.iter().filter(|f| f.ignored).count();
    let active_findings = facts_active + hypotheses_active;
    let unavailable_count = unavailable_checks.len();

    // Honest verdict: NEVER claim guaranteed perfection even when 0 findings across all 7 classes!
    let (verdict, verdict_message) = if active_findings > 0 {
        (
            "issues_found",
            format!(
                "Найдено замечаний: {active_findings} (факты: {facts_active}, гипотезы: {hypotheses_active}). Визуально сверено страниц: {visual_checked_pages}/{} (недоступно: {visual_unavailable_pages}).",
                slice_pages.len()
            ),
        )
    } else if visual_unavailable_pages == 0 && visual_checked_pages > 0 {
        (
            "no_findings_not_guaranteed",
            "По всем 7 классам (текст, геометрия и визуальное сравнение пары ревизии) замечаний не найдено. Отсутствие находок не гарантирует отсутствие скрытых ошибок — при необходимости откройте сравнение или Vision.".to_owned(),
        )
    } else {
        (
            "partial_text_only",
            format!(
                "Текстовые и геометрические проверки в этой порции без замечаний, но визуальная сверка недоступна для {visual_unavailable_pages} из {} страниц (нет актуальной публикации или расхождение output_sha256).",
                slice_pages.len()
            ),
        )
    };

    let report_id = super::chat::id().map_err(ActionError::status)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        session.qa.anchor = Some(QaReportAnchor {
            report_id: report_id.clone(),
            folder: scope.folder.clone(),
            lang: scope.lang.clone(),
            snapshot_version: snap.version.clone(),
            page_revisions,
            page_output_shas,
        });
        Ok(())
    })?;

    let (report_excerpt, report_truncated) =
        sanitize_report_excerpt(folder_rep["report_text"].as_str());

    Ok(Json(json!({
        "report_id": report_id,
        "chapter": scope.chapter,
        "target_lang": scope.lang,
        "snapshot_version": snap.version,
        "stale": false,
        "verdict": verdict,
        "verdict_message": verdict_message,
        "no_findings_not_guarantee": true,
        "visual_qa_available": visual_qa_available,
        "vision_qa": {
            "status": vision_qa_status,
            "hypotheses_added": vision_hypotheses_added,
            "note": vision_qa_note,
        },
        "coverage": {
            "total_scope_pages": total_scope_pages,
            "returned_pages": slice_pages.len(),
            "page_offset": page_offset,
            "page_limit": page_limit,
            "has_more": has_more,
            "next_page_offset": next_page_offset,
            "translated_pages": translated_pages,
            "unprocessed_pages": unprocessed_pages,
            "stale_source_pages": stale_source_pages,
            "blank_pages": blank_pages,
            "checked_blocks": checked_blocks,
            "intentional_preserved": intentional_preserved,
            "text_categories_checked": 4,
            "visual_categories_checked": if visual_qa_available { 3 } else { 0 },
            "visual_categories_unavailable": if visual_qa_available { 0 } else { 3 },
            "visual_checked_pages": visual_checked_pages,
            "visual_unavailable_pages": visual_unavailable_pages,
            "visual_tiled_long_strips": visual_tiled_long_strips,
            "truncated_findings": truncated_findings,
        },
        "counts": {
            "findings_total": findings.len(),
            "active_findings": active_findings,
            "facts": facts_active,
            "hypotheses": hypotheses_active,
            "unavailable_checks": unavailable_count,
            "ignored": ignored_total,
        },
        "categories": category_coverage,
        "findings": findings,
        "unavailable_checks": unavailable_checks,
        "folder_report": {
            "has_report_file": folder_rep["report_text"].is_string(),
            "translated_pages": folder_rep["translated_pages"],
            "total_pages": folder_rep["total_pages"],
            "total_blocks": folder_rep["total_blocks"],
            "free_text_blocks": folder_rep["free_text_blocks"],
            "truncated": report_truncated,
            "excerpt": report_excerpt,
        },
        "limits_note": "Отчёт не изменяет перевод или изображения. При смене версии страницы действия скрываются и требуется перепроверка.",
    })))
}

/// `POST /ai/qa/check` — verifies whether the last QA report is still fresh
/// against the live chapter snapshot and per-page revisions/fingerprints.
pub(crate) async fn check(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    if !state.qa_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Отчёт о качестве Мико отключён (--no-ai-qa)",
        ));
    }
    let req: QaCheckRequest = parse_strict_body(&body)?;
    let anchor = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let anchor = session
            .qa
            .anchor
            .clone()
            .filter(|a| a.report_id == req.report_id)
            .ok_or_else(|| {
                ActionError::with(
                    StatusCode::NOT_FOUND,
                    "Отчёт о качестве устарел или не найден — выполните перепроверку",
                )
            })?;
        Ok(anchor)
    })?;

    let live = snapshot::read(&state, &anchor.folder, &anchor.lang).map_err(ActionError::status)?;
    let out_dir_opt = chapter_book::paths(&state, &anchor.folder, &anchor.lang)
        .ok()
        .map(|(_, o)| o);
    let mut changed_pages = Vec::new();
    for (name, (old_rev, old_fp)) in &anchor.page_revisions {
        let rev_ok = live
            .pages
            .iter()
            .find(|p| &p.name == name)
            .is_some_and(|lp| lp.revision == *old_rev && lp.fingerprint == *old_fp);
        let out_sha_ok = match (anchor.page_output_shas.get(name), out_dir_opt.as_ref()) {
            (Some(old_sha), Some(od)) => {
                crate::redraw_store::file_sha256(&od.join(name))
                    .ok()
                    .as_deref()
                    == Some(old_sha.as_str())
            }
            _ => true,
        };
        if !rev_ok || !out_sha_ok {
            changed_pages.push(name.clone());
        }
    }
    changed_pages.sort();
    let stale = live.version != anchor.snapshot_version
        || req.snapshot_version != anchor.snapshot_version
        || !changed_pages.is_empty();

    Ok(Json(json!({
        "report_id": anchor.report_id,
        "stale": stale,
        "snapshot_version": anchor.snapshot_version,
        "live_snapshot_version": live.version,
        "changed_pages": changed_pages,
        "message": if stale {
            "Версия главы или исходников изменилась — действия скрыты, перечитайте отчёт."
        } else {
            "Отчёт актуален."
        }
    })))
}

/// `POST /ai/qa/ignore` — binds an ignore/unignore toggle strictly to the
/// current page revision and snapshot version in tab-session memory (zero disk writes).
pub(crate) async fn ignore(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Json<Value>> {
    if !state.qa_enabled() {
        return Err(ActionError::with(
            StatusCode::SERVICE_UNAVAILABLE,
            "Отчёт о качестве Мико отключён (--no-ai-qa)",
        ));
    }
    let req: QaIgnoreRequest = parse_strict_body(&body)?;
    if req.finding_id.trim().is_empty() || req.finding_id.len() > 256 {
        return Err(ActionError::with(
            StatusCode::BAD_REQUEST,
            "Некорректный ID замечания",
        ));
    }
    let anchor = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let anchor = session
            .qa
            .anchor
            .clone()
            .filter(|a| a.report_id == req.report_id && a.snapshot_version == req.snapshot_version)
            .ok_or_else(|| {
                ActionError::with(
                    StatusCode::CONFLICT,
                    "Отчёт устарел — перечитайте отчёт перед изменением статуса замечания",
                )
            })?;
        Ok(anchor)
    })?;

    // Re-verify live snapshot & page revision before mutating session ignore state (X01/X03).
    let live = snapshot::read(&state, &anchor.folder, &anchor.lang).map_err(ActionError::status)?;
    if live.version != anchor.snapshot_version {
        return Err(ActionError::with(
            StatusCode::CONFLICT,
            "Глава изменилась — перечитайте отчёт о качестве",
        ));
    }
    let live_page = live
        .pages
        .iter()
        .find(|p| p.name == req.page)
        .ok_or_else(|| ActionError::with(StatusCode::NOT_FOUND, "Страница не найдена в снимке"))?;
    if live_page.revision != req.expected_revision {
        return Err(ActionError::with(
            StatusCode::CONFLICT,
            "Ревизия страницы изменилась — перечитайте отчёт",
        ));
    }
    if let Some((old_rev, old_fp)) = anchor.page_revisions.get(&req.page) {
        if *old_rev != live_page.revision || *old_fp != live_page.fingerprint {
            return Err(ActionError::with(
                StatusCode::CONFLICT,
                "Исходник или ревизия страницы изменились — перечитайте отчёт",
            ));
        }
    }
    if let Some(old_out_sha) = anchor.page_output_shas.get(&req.page) {
        if let Ok((_, od)) = chapter_book::paths(&state, &anchor.folder, &anchor.lang) {
            let live_out_sha = crate::redraw_store::file_sha256(&od.join(&req.page)).ok();
            if live_out_sha.as_deref() != Some(old_out_sha.as_str()) {
                return Err(ActionError::with(
                    StatusCode::CONFLICT,
                    "Опубликованный файл страницы (output_sha256) изменился — перечитайте отчёт",
                ));
            }
        }
    }

    own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        session
            .qa
            .set_ignored(
                req.page.clone(),
                req.expected_revision,
                req.finding_id.clone(),
                req.ignored,
            )
            .map_err(|(c, m)| ActionError::with(c, m))
    })?;

    Ok(Json(json!({
        "ok": true,
        "report_id": req.report_id,
        "page": req.page,
        "revision": req.expected_revision,
        "finding_id": req.finding_id,
        "ignored": req.ignored,
    })))
}

/// MA-13.3: Runs deterministic MA-08 QA summary over a chapter's target pages for Phase 5
/// without writing to disk, preserving `open_mask` links to AI Redraw (MA-11).
pub(crate) fn compute_workflow_qa_summary(
    state: &AppState,
    folder: &str,
    lang: &str,
    pages: &[String],
) -> Result<Value, String> {
    let chapter_qa = compat::chapter_qa_summary(state, folder, lang, 14)
        .map_err(|(_, v)| v["detail"].as_str().unwrap_or("QA error").to_string())?;
    let (src_dir, out_dir) =
        chapter_book::paths(state, folder, lang).map_err(|(_, axum::Json(v))| {
            v["detail"]
                .as_str()
                .unwrap_or("Глава недоступна")
                .to_string()
        })?;
    let manifest = folder_job::load_manifest(&out_dir);
    let layers_ok = state.layers_editor_enabled();

    let mut findings = Vec::new();
    let mut open_mask_links = Vec::new();
    let mut visual_checked_pages = 0usize;
    let mut visual_unavailable_pages = 0usize;
    let mut visual_tiled_long_strips = 0usize;
    let rtl = !matches!(lang, "en" | "ko" | "zh");

    for page_name in pages {
        let pval = &manifest["pages"][page_name];
        if !pval.is_object() {
            visual_unavailable_pages += 1;
            continue;
        }
        let rev = crate::page_store::revision(pval);
        // MA-15.3/MA-15.4: Visual pair audit per page (drops decoded RGB buffers immediately per page!)
        let vis = compat::inspect_visual_pair_for_revision(
            &src_dir, &out_dir, &manifest, page_name, lang,
        );
        if vis.checked {
            visual_checked_pages += 1;
            if vis.tiled_long_strip {
                visual_tiled_long_strips += 1;
            }
            for vf in vis.findings {
                let fid = format!("{}:{page_name}:{}", vf.category, vf.rule);
                findings.push(json!({
                    "id": fid,
                    "category": vf.category,
                    "kind": if vf.is_fact { "fact" } else { "hypothesis" },
                    "page": page_name,
                    "revision": rev,
                    "block_id": vf.block_id,
                    "bbox": vf.coords,
                    "explanation": vf.explanation,
                    "open_mask": layers_ok,
                }));
                if layers_ok {
                    open_mask_links.push(json!({
                        "finding_id": fid,
                        "page": page_name,
                        "revision": rev,
                        "rect": vf.coords,
                    }));
                }
            }
        } else {
            visual_unavailable_pages += 1;
        }
        let blocks: Vec<TextBlock> =
            serde_json::from_value(pval["blocks"].clone()).unwrap_or_default();
        for b in &blocks {
            if b.is_deleted || is_intentionally_preserved(b, lang) {
                continue;
            }
            if !b.original_text.trim().is_empty() && b.translated_text.trim().is_empty() {
                let fid = format!("missing_line:{page_name}:{}", b.id);
                findings.push(json!({
                    "id": fid,
                    "category": "missing_line",
                    "page": page_name,
                    "revision": rev,
                    "block_id": b.id,
                    "bbox": b.bbox,
                    "open_mask": layers_ok,
                }));
                if layers_ok {
                    open_mask_links.push(json!({
                        "finding_id": fid,
                        "page": page_name,
                        "revision": rev,
                        "rect": b.bbox,
                    }));
                }
            } else if contains_source_script_leak(&b.translated_text, lang) {
                let fid = format!("remaining_source:{page_name}:{}", b.id);
                findings.push(json!({
                    "id": fid,
                    "category": "remaining_source",
                    "page": page_name,
                    "revision": rev,
                    "block_id": b.id,
                    "bbox": b.bbox,
                    "open_mask": layers_ok,
                }));
                if layers_ok {
                    open_mask_links.push(json!({
                        "finding_id": fid,
                        "page": page_name,
                        "revision": rev,
                        "rect": b.bbox,
                    }));
                }
            }
        }
        for (a_id, b_id, bbox) in detect_wrong_order(&blocks, rtl) {
            let fid = format!("wrong_order:{page_name}:{a_id}_{b_id}");
            findings.push(json!({
                "id": fid,
                "category": "wrong_order",
                "page": page_name,
                "revision": rev,
                "block_id": a_id,
                "bbox": bbox,
                "open_mask": layers_ok,
            }));
        }
    }

    Ok(json!({
        "findings_count": findings.len(),
        "chapter_qa_issues_count": chapter_qa["issues"].as_array().map_or(0, Vec::len),
        "visual_qa_available": visual_checked_pages > 0,
        "visual_checked_pages": visual_checked_pages,
        "visual_unavailable_pages": visual_unavailable_pages,
        "visual_tiled_long_strips": visual_tiled_long_strips,
        "no_findings_not_guarantee": true,
        "visual_qa_note": if visual_checked_pages > 0 && visual_unavailable_pages == 0 {
            "Выполнены все 7 классов QA (текст, геометрия и визуальное сравнение пары ревизии). Отсутствие находок не гарантирует идеальное качество."
        } else {
            "Визуальная сверка выполнена для опубликованных страниц с актуальным output_sha256; неопубликованные страницы отмечены отдельно."
        },
        "open_mask_links": open_mask_links,
        "findings": findings,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_block(id: i64, bbox: [i32; 4], orig: &str, tr: &str) -> TextBlock {
        TextBlock {
            id,
            bbox,
            original_text: orig.into(),
            translated_text: tr.into(),
            ..Default::default()
        }
    }

    #[test]
    fn intentional_sfx_and_target_lang_are_preserved_without_false_flags() {
        let mut sfx = mk_block(1, [10, 10, 80, 60], "ドォン!!", "");
        sfx.is_free_text = true;
        sfx.skip_reason = Some("intentional_sfx".into());
        assert!(is_intentionally_preserved(&sfx, "ru"));

        let mut already_en = mk_block(2, [10, 80, 120, 120], "EXIT", "");
        already_en.skip_reason = None;
        assert!(is_intentionally_preserved(&already_en, "en"));

        let normal_jp = mk_block(3, [10, 140, 140, 200], "おはよう", "");
        assert!(!is_intentionally_preserved(&normal_jp, "ru"));
    }

    #[test]
    fn source_script_leak_and_wrong_order_are_detected_deterministically() {
        assert!(contains_source_script_leak("Привет 世界", "ru"));
        assert!(!contains_source_script_leak("Привет, мир!", "ru"));

        // RTL: right bubble (x=300) must precede left bubble (x=40) on the same row.
        let inverted = vec![
            mk_block(1, [40, 40, 140, 120], "左", "Левый"),
            mk_block(2, [300, 42, 400, 122], "右", "Правый"),
        ];
        let inv = detect_wrong_order(&inverted, true);
        assert_eq!(inv.len(), 1);
        assert_eq!(inv[0].0, 1);
        assert_eq!(inv[0].1, 2);

        let correct = vec![
            mk_block(1, [300, 42, 400, 122], "右", "Правый"),
            mk_block(2, [40, 40, 140, 120], "左", "Левый"),
        ];
        assert!(detect_wrong_order(&correct, true).is_empty());
    }
}
