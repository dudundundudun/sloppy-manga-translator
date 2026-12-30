//! MA-12.1 & MA-12.5: Candidate scanning/editing/dismissing, verified local method profiles,
//! and bounded sequential batch gallery with lazy previews, R03.5 metrics, D05 bar/mosaic
//! folder-wide ban, and low-memory/doubtful-result stop preserving accepted items.
use super::actions::{own_tab_session, parse_strict_body, ActionError, ActionResult};
use super::redraw::{
    check_image_bounds, compute_compare_rect, ensure_page_in_scope, no_store_json, resolve_scope,
    safe_page_key, validate_live_page_state, RedrawJob, RedrawJobInner, RedrawJobPhase,
    RedrawVariantRecord,
};
use super::{one, TAB};
use crate::{
    page_store as store,
    redraw_store::{
        load_verified_clean_base, parse_page_layer_meta, parse_page_redraw_candidates,
        prepare_page_canvas,
    },
    translation, AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use miko_cleaner::{
    detect_visual_candidates, estimate_rect_art_class_hint, LocalMethodProfile, R035Metrics,
    RedrawCandidateRequest, RedrawMaskInput, RedrawMethod, RustCleanerEngine, CLEAN_ALGO_VERSION,
};
use miko_core::{
    atomic::StagedFile, compute_rgb_pixels_sha256, make_redraw_candidate_id,
    suggested_sfx_exclusions, RedrawCandidate, RedrawCandidateKind, RedrawCandidateState,
    TextBlock,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

const MAX_GALLERY_ITEMS: usize = 12;
const MAX_GALLERIES_PER_TAB: usize = 3;
const GALLERY_TTL: Duration = Duration::from_secs(600);
const PROFILES_FILE: &str = "redraw_profiles.json";
const PROFILES_SCHEMA_VERSION: u32 = 1;

fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ProfilesStoreFile {
    schema_version: u32,
    profiles: Vec<LocalMethodProfile>,
}

fn profiles_path(base_dir: &Path) -> PathBuf {
    base_dir.join(".miko").join(PROFILES_FILE)
}

/// Loads saved verified local profiles from `<base_dir>/.miko/redraw_profiles.json`.
pub(super) fn load_verified_profiles(base_dir: &Path) -> Vec<LocalMethodProfile> {
    let p = profiles_path(base_dir);
    let Ok(raw) = fs::read(&p) else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_slice::<ProfilesStoreFile>(&raw) else {
        return Vec::new();
    };
    if parsed.schema_version != PROFILES_SCHEMA_VERSION {
        return Vec::new();
    }
    parsed.profiles
}

fn save_verified_profiles(base_dir: &Path, profiles: &[LocalMethodProfile]) -> Result<(), String> {
    let dir = base_dir.join(".miko");
    fs::create_dir_all(&dir).map_err(|e| format!("Не создать .miko: {e}"))?;
    let payload = ProfilesStoreFile {
        schema_version: PROFILES_SCHEMA_VERSION,
        profiles: profiles.to_vec(),
    };
    let bytes = serde_json::to_vec_pretty(&payload).map_err(|e| e.to_string())?;
    let target = profiles_path(base_dir);
    let staged = StagedFile::new(&target, &bytes).map_err(|e| e.to_string())?;
    staged.commit().map_err(|e| e.to_string())?;
    Ok(())
}

/// Updates running R03.5 aggregates for `(art_class, method)` and persists atomically.
pub(super) fn record_profile_observation(
    base_dir: &Path,
    art_class: &str,
    method: &str,
    metrics: &R035Metrics,
    elapsed_ms: u128,
    hardware_ep: &str,
    rating: Option<&str>,
) -> Result<(), String> {
    record_profile_observation_with_key(
        base_dir,
        art_class,
        method,
        method,
        metrics,
        elapsed_ms,
        hardware_ep,
        rating,
    )
}

/// Updates running R03.5 aggregates per `(art_class, method, model_profile_key)` (MA-15.2),
/// tracking Fast, Smart, and Artist profiles separately without conflating models/graphs.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_profile_observation_with_key(
    base_dir: &Path,
    art_class: &str,
    method: &str,
    model_profile_key: &str,
    metrics: &R035Metrics,
    elapsed_ms: u128,
    hardware_ep: &str,
    rating: Option<&str>,
) -> Result<(), String> {
    let mut list = load_verified_profiles(base_dir);
    let now = unix_secs_now();
    let key_norm = if model_profile_key.trim().is_empty() {
        method
    } else {
        model_profile_key.trim()
    };
    if let Some(existing) = list.iter_mut().find(|p| {
        p.art_class == art_class
            && p.method == method
            && (p.model_profile_key == key_norm || p.model_profile_key.is_empty())
    }) {
        existing.model_profile_key = key_norm.to_string();
        let n = existing.sample_count as f64;
        let next_n = n + 1.0;
        existing.sample_count = existing.sample_count.saturating_add(1);
        existing.avg_elapsed_ms = (existing.avg_elapsed_ms * n + elapsed_ms as f64) / next_n;
        existing.avg_seam_lum_diff =
            (existing.avg_seam_lum_diff * n + metrics.seam_ring_lum_diff as f64) / next_n;
        existing.avg_seam_grad_diff =
            (existing.avg_seam_grad_diff * n + metrics.seam_ring_grad_energy_diff as f64) / next_n;
        existing.avg_boundary_breaks =
            (existing.avg_boundary_breaks * n + metrics.boundary_stroke_breaks as f64) / next_n;
        if let Some(r) = rating {
            match r {
                "better" => {
                    existing.wins = existing.wins.saturating_add(1);
                    existing.rejected_inferior = false;
                    existing.rejection_reason = None;
                }
                "worse" => existing.losses = existing.losses.saturating_add(1),
                _ => {}
            }
        }
        existing.verified = metrics.changed_outside_a == 0
            && !metrics.doubtful_result
            && !existing.rejected_inferior;
        existing.hardware_ep = hardware_ep.to_string();
        existing.last_verified_at = now;
    } else {
        let (wins, losses) = match rating {
            Some("better") => (1, 0),
            Some("worse") => (0, 1),
            _ => (0, 0),
        };
        list.push(LocalMethodProfile {
            art_class: art_class.to_string(),
            method: method.to_string(),
            model_profile_key: key_norm.to_string(),
            verified: metrics.changed_outside_a == 0 && !metrics.doubtful_result,
            rejected_inferior: false,
            rejection_reason: None,
            sample_count: 1,
            wins,
            losses,
            avg_elapsed_ms: elapsed_ms as f64,
            avg_seam_lum_diff: metrics.seam_ring_lum_diff as f64,
            avg_seam_grad_diff: metrics.seam_ring_grad_energy_diff as f64,
            avg_boundary_breaks: metrics.boundary_stroke_breaks as f64,
            hardware_ep: hardware_ep.to_string(),
            last_verified_at: now,
        });
    }
    save_verified_profiles(base_dir, &list)
}

/// Explicitly marks an inferior/unproven profile as rejected for Auto selection (MA-15.2).
pub(super) fn reject_inferior_profile(
    base_dir: &Path,
    art_class: &str,
    method: &str,
    model_profile_key: &str,
    reason: &str,
) -> Result<(), String> {
    let mut list = load_verified_profiles(base_dir);
    let now = unix_secs_now();
    if let Some(existing) = list.iter_mut().find(|p| {
        p.art_class == art_class
            && p.method == method
            && (p.model_profile_key == model_profile_key || p.model_profile_key.is_empty())
    }) {
        existing.verified = false;
        existing.rejected_inferior = true;
        existing.rejection_reason = Some(reason.to_string());
        existing.losses = existing.losses.saturating_add(1);
        existing.last_verified_at = now;
        save_verified_profiles(base_dir, &list)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum GalleryPhase {
    Queued,
    Running,
    Done,
    PausedLowMemory,
    PausedDoubtful,
    Cancelled,
    Failed,
}

#[derive(Clone, Serialize)]
pub(crate) struct GalleryItemSummary {
    pub candidate_id: String,
    pub kind: RedrawCandidateKind,
    pub rect: [u32; 4],
    pub status: String, // "queued" | "done" | "paused_doubtful" | "paused_low_memory" | "skipped" | "failed"
    pub job_id: Option<String>,
    pub variant_id: Option<String>,
    pub resolved_method: Option<String>,
    pub executor: Option<String>,
    pub elapsed_ms: Option<u128>,
    pub metrics: Option<R035Metrics>,
    pub compare_rect: Option<[i32; 4]>,
    pub note: Option<String>,
}

pub(crate) struct BatchGalleryInner {
    pub phase: GalleryPhase,
    pub stop_reason: Option<String>,
    pub stopped_at_candidate_id: Option<String>,
    pub items: Vec<GalleryItemSummary>,
    pub item_jobs: HashMap<String, Arc<RedrawJob>>,
}

pub(crate) struct BatchGalleryJob {
    pub id: String,
    pub conversation_id: String,
    pub folder: String,
    pub lang: String,
    pub page: String,
    pub page_revision: u64,
    pub method: RedrawMethod,
    pub created_at: Instant,
    pub cancel_flag: Arc<AtomicBool>,
    pub inner: Mutex<BatchGalleryInner>,
}

impl BatchGalleryJob {
    pub(crate) fn cancel(&self) {
        self.cancel_flag.store(true, Ordering::Release);
        if let Ok(mut g) = self.inner.lock() {
            if matches!(g.phase, GalleryPhase::Queued | GalleryPhase::Running) {
                g.phase = GalleryPhase::Cancelled;
            }
            for item in &mut g.items {
                if item.status == "queued" {
                    item.status = "skipped".into();
                    item.note = Some(
                        "Очередь остановлена пользователем; готовые варианты сохранены".into(),
                    );
                }
            }
        }
    }
}

struct ScannedPage {
    source_sha256: String,
    candidates: Vec<RedrawCandidate>,
}

#[derive(Default)]
pub(super) struct SmartSession {
    /// Per `(folder, lang, page)` candidate list with live edit/dismiss/protected_sfx state.
    candidates: HashMap<(String, String, String), ScannedPage>,
    galleries: HashMap<String, Arc<BatchGalleryJob>>,
    gallery_order: VecDeque<String>,
}

impl SmartSession {
    pub(super) fn clear(&mut self) {
        self.candidates.clear();
        for g in self.galleries.values() {
            g.cancel();
        }
        self.galleries.clear();
        self.gallery_order.clear();
    }

    pub(super) fn find_candidate(
        &self,
        folder: &str,
        lang: &str,
        page: &str,
        candidate_id: &str,
    ) -> Option<&RedrawCandidate> {
        self.candidates
            .get(&(folder.to_string(), lang.to_string(), page.to_string()))?
            .candidates
            .iter()
            .find(|c| c.id == candidate_id)
    }

    pub(super) fn get_gallery_item_job(&mut self, job_id: &str) -> Option<Arc<RedrawJob>> {
        self.prune_expired();
        for gal in self.galleries.values() {
            if let Ok(g) = gal.inner.lock() {
                if let Some(j) = g.item_jobs.get(job_id) {
                    return Some(j.clone());
                }
            }
        }
        None
    }

    fn prune_expired(&mut self) {
        let now = Instant::now();
        let expired: Vec<String> = self
            .galleries
            .iter()
            .filter(|(_, g)| now.saturating_duration_since(g.created_at) > GALLERY_TTL)
            .map(|(k, _)| k.clone())
            .collect();
        for id in expired {
            if let Some(gal) = self.galleries.remove(&id) {
                gal.cancel();
            }
            self.gallery_order.retain(|x| x != &id);
        }
    }

    fn insert_gallery(&mut self, gal: Arc<BatchGalleryJob>) {
        self.prune_expired();
        while self.gallery_order.len() >= MAX_GALLERIES_PER_TAB {
            if let Some(ev) = self.gallery_order.pop_front() {
                if let Some(old) = self.galleries.remove(&ev) {
                    old.cancel();
                }
            }
        }
        let id = gal.id.clone();
        self.galleries.insert(id.clone(), gal);
        self.gallery_order.push_back(id);
    }
}

impl Drop for SmartSession {
    fn drop(&mut self) {
        self.clear();
    }
}

// ---------------------------------------------------------------------------
// MA-12.1: Candidate scanning & editing/dismissing endpoints
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CandidatesScanRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    #[serde(default)]
    include_suggested_sfx_exclusions: bool,
}

const MAX_SEGMENT_PIXELS: usize = 1_500_000;

/// A rectangle edit crops a page-space segmentation. It must never translate or
/// scale the mask, even if the old and new rectangles have the same area.
fn reframe_segmentation(mask: &str, old: [u32; 4], new: [u32; 4]) -> Option<String> {
    let [ox, oy, ox1, oy1] = old.map(|n| n as usize);
    let [nx, ny, nx1, ny1] = new.map(|n| n as usize);
    let (left, top) = (ox.max(nx), oy.max(ny));
    let (right, bottom) = (ox1.min(nx1), oy1.min(ny1));
    if left >= right || top >= bottom {
        return None;
    }
    let (ow, nw) = (ox1 - ox, nx1 - nx);
    let len = nw.checked_mul(ny1 - ny)?;
    if len > MAX_SEGMENT_PIXELS || ow.checked_mul(oy1 - oy)? > MAX_SEGMENT_PIXELS {
        return None;
    }
    let original = BASE64.decode(mask).ok()?;
    if original.len() != ow * (oy1 - oy) {
        return None;
    }
    let mut clipped = vec![0; len];
    let width = right - left;
    for y in top..bottom {
        let src = (y - oy) * ow + (left - ox);
        let dst = (y - ny) * nw + (left - nx);
        clipped[dst..dst + width].copy_from_slice(&original[src..src + width]);
    }
    clipped.contains(&255).then(|| BASE64.encode(clipped))
}

fn update_candidate_rect(candidate: &mut RedrawCandidate, rect: [u32; 4]) -> Option<()> {
    if candidate.rect != rect {
        if let Some(mask) = &candidate.seg_mask_b64 {
            candidate.seg_mask_b64 = Some(reframe_segmentation(mask, candidate.rect, rect)?);
        }
        candidate.rect = rect;
    }
    Some(())
}

/// `POST /ai/redraw/candidates/scan` — scans a page for free text, large SFX, censor bars,
/// mosaic, and scan defects without altering dialogue blocks or writing to disk (MA-12.1).
pub(crate) async fn candidates_scan(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() || !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Поиск кандидатов MA-12 отключён (--no-ai-smart или --no-ai-layers)",
        ));
    }
    let req: CandidatesScanRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, _dest_p, page_val, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Путь страницы вне разрешённых корней",
        ));
    }
    let (pw, ph) = check_image_bounds(&src_p)?;
    let blocks: Vec<TextBlock> = if page_val.is_object() {
        serde_json::from_value(page_val["blocks"].clone()).unwrap_or_default()
    } else {
        Vec::new()
    };
    let manifest_cands = if page_val.is_object() {
        parse_page_redraw_candidates(&page_val)
    } else {
        Vec::new()
    };

    let t_scan = Instant::now();
    let neural_ready = state.has_neural_censor_detector();
    let st_scan = state.clone();
    let src_clone = src_p.clone();
    let (detected, neural_error) = tokio::task::spawn_blocking(move || {
        let rgb = image::open(&src_clone)
            .map_err(|e| format!("Ошибка декодирования страницы: {e}"))?
            .to_rgb8();
        let mut neural_cands: Vec<RedrawCandidate> = Vec::new();
        let mut neural_error = None;
        if neural_ready {
            // ORT errors may contain model paths. Log only the error category.
            let regions = st_scan
                .detect_neural_censors(rgb.clone())
                .unwrap_or_else(|error| {
                    neural_error = Some(crate::resources::classify_error(&error).unwrap_or("onnx"));
                    Vec::new()
                });
            for reg in regions {
                let rw = reg.rect[2].saturating_sub(reg.rect[0]);
                let rh = reg.rect[3].saturating_sub(reg.rect[1]);
                let source = if reg.kind == RedrawCandidateKind::Mosaic {
                    "yolo11_mosaic_seg"
                } else {
                    "yolo11_censor_seg"
                };
                if reg.rect[2] > pw
                    || reg.rect[3] > ph
                    || reg.mask_a.len() != (rw as usize) * (rh as usize)
                    || reg.mask_a.len() > MAX_SEGMENT_PIXELS
                    || !reg.mask_a.contains(&255)
                {
                    // Never offer the bounding box as a replacement for a missing mask.
                    neural_error = Some("invalid_mask");
                    continue;
                }
                let seg_mask_b64 = Some(BASE64.encode(&reg.mask_a));
                let art_hint = estimate_rect_art_class_hint(&rgb, reg.rect);
                let reason = if reg.kind == RedrawCandidateKind::Mosaic {
                    format!(
                        "Нейросеть нашла мозаику ({rw}×{rh} px, точность {:.0}%)",
                        reg.confidence * 100.0
                    )
                } else if reg.bar_count > 1 {
                    format!(
                        "Нейросеть нашла цензуру: {} полосок ({rw}×{rh} px, рисунок между ними защищён)",
                        reg.bar_count
                    )
                } else {
                    format!(
                        "Нейросеть нашла полосу цензуры ({rw}×{rh} px, точность {:.0}%)",
                        reg.confidence * 100.0
                    )
                };
                neural_cands.push(RedrawCandidate {
                    id: make_redraw_candidate_id(reg.kind, source, reg.rect),
                    kind: reg.kind,
                    reason,
                    source: source.to_string(),
                    rect: reg.rect,
                    state: RedrawCandidateState::Proposed,
                    confidence: reg.confidence,
                    ocr_text: None,
                    requires_adult_manual_confirm: true,
                    speculative_reconstruction: true,
                    crosses_strip_seam: false,
                    sfx_protect_suggested: false,
                    art_class_hint: Some(art_hint),
                    seg_mask_b64,
                });
            }
        }
        let cv_cands = detect_visual_candidates(&rgb, &blocks, &manifest_cands);
        if neural_cands.is_empty() {
            return Ok::<_, String>((cv_cands, neural_error));
        }
        let mut combined = neural_cands;
        let neural_count = combined.len();
        for c in cv_cands {
            // Skip redundant CV censor/mosaic boxes that overlap a neural segmentation mask
            let overlaps_neural = c.kind.is_restricted_occluded()
                && combined[..neural_count].iter().any(|n| {
                    let ix0 = n.rect[0].max(c.rect[0]);
                    let iy0 = n.rect[1].max(c.rect[1]);
                    let ix1 = n.rect[2].min(c.rect[2]);
                    let iy1 = n.rect[3].min(c.rect[3]);
                    ix1 > ix0 && iy1 > iy0
                });
            if !overlaps_neural {
                combined.push(c);
            }
        }
        Ok((combined, neural_error))
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    // Admission and inference may have waited behind another GPU job.
    let live = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&live, &page_name)?;
    if live.src_dir != scope.src_dir || live.out_dir != scope.out_dir {
        return Err(ActionError::status(StatusCode::CONFLICT));
    }
    let (_, _, _, live_sha) = validate_live_page_state(
        &live.src_dir,
        &live.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    if live_sha != source_sha256 {
        return Err(ActionError::msg(
            StatusCode::CONFLICT,
            "Исходник изменился во время поиска. Повторите сканирование.",
        ));
    }

    // Candidate IDs contain geometry, not a source fingerprint.
    let merged = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let key = (scope.folder.clone(), scope.lang.clone(), page_name.clone());
        let prev_list = session
            .smart
            .candidates
            .get(&key)
            .filter(|p| p.source_sha256 == source_sha256)
            .map(|p| p.candidates.as_slice())
            .unwrap_or_default();
        let mut out = Vec::with_capacity(detected.len() + prev_list.len());
        for mut c in detected {
            if let Some(prev) = prev_list.iter().find(|p| p.id == c.id) {
                c.state = prev.state;
                if update_candidate_rect(&mut c, prev.rect).is_some()
                    && prev.state == RedrawCandidateState::Edited
                {
                    c.reason = prev.reason.clone();
                }
            }
            out.push(c);
        }
        // Keep manually added candidates from session
        for prev in prev_list {
            if prev.source == "manual" && !out.iter().any(|c| c.id == prev.id) {
                out.push(prev.clone());
            }
        }
        session.smart.candidates.insert(
            key,
            ScannedPage {
                source_sha256: source_sha256.clone(),
                candidates: out.clone(),
            },
        );
        Ok(out)
    })?;

    let excls = suggested_sfx_exclusions(&merged, req.include_suggested_sfx_exclusions);
    let neural_ran = neural_ready && neural_error.is_none();
    if state.persist_config {
        let neural_n = merged
            .iter()
            .filter(|c| c.source.starts_with("yolo11_"))
            .count();
        let censor_n = merged
            .iter()
            .filter(|c| c.kind.is_restricted_occluded())
            .count();
        let scan_ep = if neural_ran {
            state.censor_detector_ep().unwrap_or_else(|| "onnx".to_string())
        } else {
            "cv_only".to_string()
        };
        crate::compat::append_log_to_disk(
            &state.base_dir,
            &format!(
                "[Redraw/Scan] page={} ms={} ep={} neural_ready={} neural_ran={} neural_error={} neural_hits={} censor_total={} all_total={}",
                page_name,
                t_scan.elapsed().as_millis(),
                scan_ep,
                neural_ready,
                neural_ran,
                neural_error.unwrap_or("none"),
                neural_n,
                censor_n,
                merged.len()
            ),
        );
    }
    let mut counts = serde_json::Map::new();
    for k in [
        "free_text",
        "large_sfx",
        "censor_bar",
        "mosaic",
        "scan_defect",
    ] {
        let n = merged.iter().filter(|c| c.kind.as_str() == k).count();
        counts.insert(k.to_string(), json!(n));
    }

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "page": page_name,
            "page_revision": req.expected_revision,
            "source_sha256": source_sha256,
            "page_width": pw,
            "page_height": ph,
            "candidates": merged,
            "counts_by_kind": counts,
            "suggested_sfx_exclusions": excls,
            "neural_censor_detector_ready": neural_ran,
            "neural_scan_ran": neural_ran,
            "neural_scan_failed": neural_error.is_some(),
            "disk_writes": 0,
        }),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CandidateUpdateRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    candidate_id: String,
    #[serde(default)]
    state: Option<RedrawCandidateState>,
    #[serde(default)]
    rect: Option<[u32; 4]>,
    #[serde(default)]
    reason: Option<String>,
}

/// `POST /ai/redraw/candidates/update` — allows the artist to edit rect, mark SFX protection,
/// or dismiss a false candidate mask (MA-12.1). Zero disk writes to original/manifest.
pub(crate) async fn candidates_update(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() || !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактирование кандидатов MA-12 отключено (--no-ai-smart или --no-ai-layers)",
        ));
    }
    let req: CandidateUpdateRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, _, _, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    let (pw, ph) = check_image_bounds(&src_p)?;

    let (updated, all_cands) = own_tab_session(
        &state,
        &h,
        &req.conversation_id,
        false,
        |session| {
            let key = (scope.folder.clone(), scope.lang.clone(), page_name.clone());
            let scan = session.smart.candidates.get_mut(&key).ok_or_else(|| {
                ActionError::msg(
                    StatusCode::NOT_FOUND,
                    "Список кандидатов страницы не найден — выполните сканирование",
                )
            })?;
            if scan.source_sha256 != source_sha256 {
                return Err(ActionError::msg(
                    StatusCode::CONFLICT,
                    "Исходник изменился. Повторите сканирование.",
                ));
            }
            let list = &mut scan.candidates;
            let item = list
                .iter_mut()
                .find(|c| c.id == req.candidate_id)
                .ok_or_else(|| ActionError::msg(StatusCode::NOT_FOUND, "Кандидат не найден"))?;
            if let Some(nr) = req.rect {
                if nr[0] >= nr[2] || nr[1] >= nr[3] || nr[2] > pw || nr[3] > ph {
                    return Err(ActionError::msg(
                        StatusCode::BAD_REQUEST,
                        format!("Новая область {nr:?} выходит за пределы страницы {pw}×{ph}"),
                    ));
                }
                update_candidate_rect(item, nr).ok_or_else(|| {
                    ActionError::msg(
                        StatusCode::BAD_REQUEST,
                        "Новая рамка слишком велика или не содержит пикселей маски. Уточните выделение.",
                    )
                })?;
                if req.state.is_none() {
                    item.state = RedrawCandidateState::Edited;
                }
            }
            if let Some(st) = req.state {
                item.state = st;
            }
            if let Some(ref rs) = req.reason {
                let trimmed = rs.trim();
                if !trimmed.is_empty() && trimmed.len() <= 240 {
                    item.reason = trimmed.to_string();
                }
            }
            let cloned = item.clone();
            Ok((cloned, list.clone()))
        },
    )?;

    let excls = suggested_sfx_exclusions(&all_cands, false);
    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "page": page_name,
            "candidate": updated,
            "protected_sfx_exclusions": excls,
            "disk_writes": 0,
        }),
    ))
}

// ---------------------------------------------------------------------------
// MA-12.5: Verified local profiles endpoint
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProfilesRequest {
    conversation_id: String,
    /// `"list"` | `"rate"` | `"reset"`
    #[serde(default = "default_list_op")]
    op: String,
    #[serde(default)]
    art_class: Option<String>,
    #[serde(default)]
    method: Option<String>,
    /// `"better"` | `"equal"` | `"worse"` (R03.5 blind/side-by-side comparison rating)
    #[serde(default)]
    rating: Option<String>,
}

fn default_list_op() -> String {
    "list".to_string()
}

/// `POST /ai/redraw/profiles` — lists, rates (R03.5), or resets verified local profiles per
/// `(art_class, method)` stored in `<base_dir>/.miko/redraw_profiles.json`.
pub(crate) async fn profiles(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Профили Smart отключены (--no-ai-smart); активен ручной выбор MA-11",
        ));
    }
    let req: ProfilesRequest = parse_strict_body(&body)?;
    own_tab_session(&state, &h, &req.conversation_id, false, |_| Ok(()))?;

    match req.op.trim().to_ascii_lowercase().as_str() {
        "list" => {
            let list = load_verified_profiles(&state.base_dir);
            Ok(no_store_json(
                StatusCode::OK,
                json!({
                    "status": "ok",
                    "schema_version": PROFILES_SCHEMA_VERSION,
                    "profiles": list,
                }),
            ))
        }
        "rate" => {
            let art_class = req.art_class.as_deref().unwrap_or("").trim();
            let method = req.method.as_deref().unwrap_or("").trim();
            let rating = req.rating.as_deref().unwrap_or("").trim();
            if !matches!(
                art_class,
                "flat" | "hatching" | "screentone" | "lineart" | "mixed"
            ) {
                return Err(ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    "Допустимые art_class: flat, hatching, screentone, lineart, mixed",
                ));
            }
            if !matches!(
                method,
                "fast_auto"
                    | "fast_lama"
                    | "fast_cv"
                    | "smart_remove_text"
                    | "smart_restore_bg"
                    | "smart_continue_lines"
            ) {
                return Err(ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    "Недопустимый локальный метод для сохранения профиля",
                ));
            }
            if !matches!(rating, "better" | "equal" | "worse") {
                return Err(ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    "Оценка R03.5 должна быть: better, equal или worse",
                ));
            }
            let mut list = load_verified_profiles(&state.base_dir);
            let now = unix_secs_now();
            if let Some(p) = list
                .iter_mut()
                .find(|x| x.art_class == art_class && x.method == method)
            {
                match rating {
                    "better" => p.wins = p.wins.saturating_add(1),
                    "worse" => p.losses = p.losses.saturating_add(1),
                    _ => {}
                }
                p.verified = true;
                p.last_verified_at = now;
            } else {
                list.push(LocalMethodProfile {
                    art_class: art_class.to_string(),
                    method: method.to_string(),
                    model_profile_key: method.to_string(),
                    verified: true,
                    rejected_inferior: false,
                    rejection_reason: None,
                    sample_count: 1,
                    wins: u32::from(rating == "better"),
                    losses: u32::from(rating == "worse"),
                    avg_elapsed_ms: 0.0,
                    avg_seam_lum_diff: 0.0,
                    avg_seam_grad_diff: 0.0,
                    avg_boundary_breaks: 0.0,
                    hardware_ep: "local".to_string(),
                    last_verified_at: now,
                });
            }
            save_verified_profiles(&state.base_dir, &list)
                .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;
            Ok(no_store_json(
                StatusCode::OK,
                json!({
                    "status": "ok",
                    "profiles": list,
                }),
            ))
        }
        "reset" => {
            save_verified_profiles(&state.base_dir, &[])
                .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;
            Ok(no_store_json(
                StatusCode::OK,
                json!({
                    "status": "ok",
                    "profiles": [],
                }),
            ))
        }
        _ => Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Поддерживаются op: list, rate, reset",
        )),
    }
}

// ---------------------------------------------------------------------------
// MA-12.5: Bounded batch gallery with lazy previews, D05 ban, memory/doubt stop
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GalleryStartRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    candidate_ids: Vec<String>,
    #[serde(default = "default_smart_auto")]
    method: RedrawMethod,
    #[serde(default = "default_gallery_feather")]
    feather_px: u8,
    #[serde(default)]
    stop_on_doubtful: bool,
    /// Explicitly rejected if true for any bar/mosaic candidate (D05/MA-12.2 folder-wide ban).
    #[serde(default)]
    folder_wide: bool,
    /// Optional memory floor in MiB (defaults to 512 MiB; stops queue cleanly if free RAM falls below).
    #[serde(default = "default_min_free_ram_mib")]
    min_free_ram_mib: u64,
    /// Optional test/safety guard to simulate low-memory pause at a specific queue index (`X16`).
    #[serde(default)]
    force_low_memory_at_index: Option<usize>,
}

fn default_smart_auto() -> RedrawMethod {
    RedrawMethod::SmartAuto
}
fn default_gallery_feather() -> u8 {
    2
}
fn default_min_free_ram_mib() -> u64 {
    512
}

/// `POST /ai/redraw/gallery/start` — builds a bounded sequential gallery of candidate variants
/// with lazy previews and individual per-item choice. Hard-bans folder-wide & batch bar/mosaic
/// reconstruction (D05/MA-12.2) and stops cleanly on low memory or doubtful result (MA-12.5).
pub(crate) async fn gallery_start(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() || !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Пакетная галерея Smart отключена (--no-ai-smart или --no-ai-layers)",
        ));
    }
    let req: GalleryStartRequest = parse_strict_body(&body)?;
    if req.candidate_ids.is_empty() {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Выберите хотя бы одного кандидата для пакетной галереи",
        ));
    }
    if req.candidate_ids.len() > MAX_GALLERY_ITEMS {
        return Err(ActionError::msg(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("Очередь галереи ограничена {MAX_GALLERY_ITEMS} областями за проход"),
        ));
    }
    // Hard D05/MA-12.2 ban on folder-wide / batch occluded bar/mosaic reconstruction
    if req.method.is_restricted_occluded() {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Реконструкция закрытых областей (полосы/мозаика) запрещена в пакетной галерее и по всей папке (D05/MA-12.2); обрабатывайте такую область только индивидуально с ручным подтверждением 18+",
        ));
    }
    if req.folder_wide {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Пакетная галерея работает только в пределах одной выбранной страницы с индивидуальным выбором каждого варианта (применение ко всей папке запрещено)",
        ));
    }

    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, _dest_p, page_val, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    if !state.allowed_roots.is_within_allowed_roots(&src_p) {
        return Err(ActionError::msg(
            StatusCode::FORBIDDEN,
            "Путь страницы вне разрешённых корней",
        ));
    }
    let _ = check_image_bounds(&src_p)?;

    let selected_cands = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        let mut out = Vec::new();
        for cid in &req.candidate_ids {
            let c = session
                .smart
                .find_candidate(&scope.folder, &scope.lang, &page_name, cid)
                .ok_or_else(|| {
                    ActionError::msg(
                        StatusCode::NOT_FOUND,
                        format!("Кандидат {cid} не найден на странице {page_name}"),
                    )
                })?;
            if c.kind.is_restricted_occluded() {
                return Err(ActionError::msg(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "Кандидат {cid} ({}) запрещён в пакетной галерее и по всей папке (D05/MA-12.2); откройте его вручную с подтверждением 18+",
                        c.kind.label_ru()
                    ),
                ));
            }
            if c.state == RedrawCandidateState::Dismissed {
                return Err(ActionError::msg(
                    StatusCode::CONFLICT,
                    format!(
                        "Кандидат {cid} отклонён пользователем — снимите отклонение перед расчётом"
                    ),
                ));
            }
            out.push(c.clone());
        }
        Ok(out)
    })?;

    let tab = one(&h, TAB)
        .ok_or_else(|| ActionError::status(StatusCode::UNAUTHORIZED))?
        .to_string();
    let gal_id = format!(
        "gal_{}",
        &super::chat::id().map_err(ActionError::status)?[..18]
    );
    let initial_items: Vec<GalleryItemSummary> = selected_cands
        .iter()
        .map(|c| GalleryItemSummary {
            candidate_id: c.id.clone(),
            kind: c.kind,
            rect: c.rect,
            status: "queued".to_string(),
            job_id: None,
            variant_id: None,
            resolved_method: None,
            executor: None,
            elapsed_ms: None,
            metrics: None,
            compare_rect: None,
            note: None,
        })
        .collect();

    let gallery = Arc::new(BatchGalleryJob {
        id: gal_id.clone(),
        conversation_id: req.conversation_id.clone(),
        folder: scope.folder.clone(),
        lang: scope.lang.clone(),
        page: page_name.clone(),
        page_revision: req.expected_revision,
        method: req.method,
        created_at: Instant::now(),
        cancel_flag: Arc::new(AtomicBool::new(false)),
        inner: Mutex::new(BatchGalleryInner {
            phase: GalleryPhase::Queued,
            stop_reason: None,
            stopped_at_candidate_id: None,
            items: initial_items,
            item_jobs: HashMap::new(),
        }),
    });

    own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        session.smart.insert_gallery(gallery.clone());
        Ok(())
    })?;

    let st_bg = state.clone();
    let gal_bg = gallery.clone();
    let src_dir_bg = scope.src_dir.clone();
    let out_dir_bg = scope.out_dir.clone();
    let feather_px = req.feather_px.min(12);
    let stop_on_doubtful = req.stop_on_doubtful;
    let min_free_ram_mib = req.min_free_ram_mib;
    let force_low_mem = req.force_low_memory_at_index;
    tokio::spawn(async move {
        run_gallery_job(
            st_bg,
            tab,
            gal_bg,
            src_dir_bg,
            out_dir_bg,
            page_val,
            source_sha256,
            selected_cands,
            feather_px,
            stop_on_doubtful,
            min_free_ram_mib,
            force_low_mem,
        )
        .await;
    });

    Ok(no_store_json(
        StatusCode::ACCEPTED,
        json!({
            "status": "accepted",
            "gallery_id": gal_id,
            "page": page_name,
            "page_revision": req.expected_revision,
            "method": req.method.as_str(),
            "queued_items": req.candidate_ids.len(),
            "phase": "queued",
        }),
    ))
}

#[allow(clippy::too_many_arguments)]
async fn run_gallery_job(
    state: Arc<AppState>,
    _tab: String,
    gal: Arc<BatchGalleryJob>,
    src_dir: PathBuf,
    out_dir: PathBuf,
    page_val: Value,
    source_sha256: String,
    candidates: Vec<RedrawCandidate>,
    feather_px: u8,
    stop_on_doubtful: bool,
    min_free_ram_mib: u64,
    force_low_memory_at_index: Option<usize>,
) {
    if let Ok(mut g) = gal.inner.lock() {
        if g.phase == GalleryPhase::Cancelled {
            return;
        }
        g.phase = GalleryPhase::Running;
    }

    // Prepare shared page buffers ONCE (no duplicate full-page buffers per item -> low RAM!)
    let st_prep = state.clone();
    let src_p = src_dir.join(&gal.page);
    let out_p = out_dir.clone();
    let pv_p = page_val.clone();
    let prep = tokio::task::spawn_blocking(move || -> Result<_, String> {
        let orig_rgb = Arc::new(
            image::open(&src_p)
                .map_err(|e| format!("Ошибка декодирования страницы: {e}"))?
                .to_rgb8(),
        );
        let (existing_cb, existing_layers, sfx_excl) = if pv_p.is_object() {
            parse_page_layer_meta(&pv_p)?
        } else {
            (None, Vec::new(), Vec::new())
        };
        let blocks: Vec<TextBlock> = if pv_p.is_object() {
            serde_json::from_value(pv_p["blocks"].clone()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let cfg = st_prep
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut clean_opts = translation::clean_options(&cfg.pipeline_mode, true);
        clean_opts.shrink_cuda_arena = true;
        clean_opts.sfx_exclusions = sfx_excl.clone();

        let (clean_base_arc, work_canvas_arc, algo_ver, clean_hash) = if let Some(ref base_ref) =
            existing_cb
        {
            let b_img = load_verified_clean_base(&out_p, base_ref, Some(&base_ref.source_sha256))?;
            let prepared = prepare_page_canvas(
                &st_prep,
                "Галерея Smart · подготовка",
                Some(&src_p),
                Some(&out_p),
                Some(&pv_p),
                &orig_rgb,
                &blocks,
                clean_opts,
            )?;
            (
                Arc::new(b_img),
                prepared.canvas,
                base_ref.algo_version.clone(),
                base_ref.clean_state_hash.clone(),
            )
        } else {
            let prepared = prepare_page_canvas(
                &st_prep,
                "Галерея Smart · подготовка",
                Some(&src_p),
                Some(&out_p),
                pv_p.is_object().then_some(&pv_p),
                &orig_rgb,
                &blocks,
                clean_opts,
            )?;
            (
                prepared.canvas.clone(),
                prepared.canvas,
                if blocks.is_empty() {
                    "original_unmodified".to_string()
                } else {
                    CLEAN_ALGO_VERSION.to_string()
                },
                prepared.composite_hash,
            )
        };
        let (bw, bh) = clean_base_arc.dimensions();
        let cb_sha = compute_rgb_pixels_sha256(clean_base_arc.as_raw(), bw, bh);
        let (ww, wh) = work_canvas_arc.dimensions();
        let wc_sha = compute_rgb_pixels_sha256(work_canvas_arc.as_raw(), ww, wh);
        Ok((
            orig_rgb,
            clean_base_arc,
            work_canvas_arc,
            cb_sha,
            wc_sha,
            existing_cb,
            existing_layers,
            sfx_excl,
            algo_ver,
            clean_hash,
            bw,
            bh,
        ))
    })
    .await;

    let (
        orig_rgb,
        clean_base_arc,
        work_canvas_arc,
        cb_sha,
        wc_sha,
        existing_cb,
        existing_layers,
        sfx_excl,
        algo_ver,
        clean_hash,
        pw,
        ph,
    ) = match prep {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => {
            if let Ok(mut g) = gal.inner.lock() {
                g.phase = GalleryPhase::Failed;
                g.stop_reason = Some(e);
            }
            return;
        }
        Err(e) => {
            if let Ok(mut g) = gal.inner.lock() {
                g.phase = GalleryPhase::Failed;
                g.stop_reason = Some(e.to_string());
            }
            return;
        }
    };

    for (idx, cand) in candidates.iter().enumerate() {
        if gal.cancel_flag.load(Ordering::Acquire) || !state.smart_redraw_enabled() {
            gal.cancel();
            return;
        }

        // Memory pressure check before computing next item (X16 / MA-12.5)
        let low_mem_triggered = force_low_memory_at_index == Some(idx) || {
            let mem = miko_translator::gpu::sample();
            mem.host_free().is_some_and(|free| free < min_free_ram_mib)
                || mem
                    .commit_free_mib
                    .is_some_and(|free| free < min_free_ram_mib)
        };
        if low_mem_triggered {
            if let Ok(mut g) = gal.inner.lock() {
                g.phase = GalleryPhase::PausedLowMemory;
                g.stopped_at_candidate_id = Some(cand.id.clone());
                g.stop_reason = Some(format!(
                    "Остановка очереди галереи из-за нехватки памяти перед областью {} (уже рассчитанные и принятые варианты сохранены)",
                    cand.id
                ));
                for item in g.items.iter_mut().skip(idx) {
                    item.status = "paused_low_memory".into();
                    item.note = Some("Остановлено из-за нехватки памяти (X16)".into());
                }
            }
            return;
        }

        // Build explicit binary mask A covering candidate rect
        let rect_i32 = [
            cand.rect[0] as i32,
            cand.rect[1] as i32,
            cand.rect[2] as i32,
            cand.rect[3] as i32,
        ];
        let rw = (cand.rect[2] - cand.rect[0]) as usize;
        let rh = (cand.rect[3] - cand.rect[1]) as usize;
        let mask_a_raw = vec![255u8; rw.saturating_mul(rh)];
        let profiles = load_verified_profiles(&state.base_dir);
        let req_item = RedrawCandidateRequest {
            page: gal.page.clone(),
            page_revision: gal.page_revision,
            base_pixels_sha256: wc_sha.clone(),
            requested_rect: Some(rect_i32),
            mask_version: 1,
            mask: RedrawMaskInput::ExplicitMask {
                rect: rect_i32,
                mask_a: mask_a_raw.clone(),
            },
            expand_px: 0,
            context_pad_px: 64,
            generator_dilate_px: 2,
            feather_px,
            method: gal.method,
            variant_index: 0,
            shrink_cuda_arena: idx + 1 == candidates.len(),
            verified_profiles: profiles,
            speculative_confirmed: false,
        };

        let st_v = state.clone();
        let wc_v = work_canvas_arc.clone();
        let method = gal.method;
        let calc = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let pure_cpu = matches!(
                method,
                RedrawMethod::FastCv
                    | RedrawMethod::SmartRestoreBg
                    | RedrawMethod::SmartContinueLines
            );
            if pure_cpu {
                let mut eng =
                    RustCleanerEngine::new_cv_only(st_v.base_dir.join(".miko/clean_cache"));
                eng.compute_redraw_candidate(&wc_v, &req_item)
                    .map_err(|e| e.to_string())
            } else {
                st_v.with_cleaner_engine("Галерея Smart", move |eng| {
                    eng.compute_redraw_candidate(&wc_v, &req_item)
                        .map_err(|e| e.to_string())
                })
            }
        })
        .await;

        let res = match calc {
            Ok(Ok(r)) => r,
            Ok(Err(msg)) => {
                if let Ok(mut g) = gal.inner.lock() {
                    if let Some(it) = g.items.get_mut(idx) {
                        it.status = "failed".into();
                        it.note = Some(msg);
                    }
                }
                continue;
            }
            Err(e) => {
                if let Ok(mut g) = gal.inner.lock() {
                    if let Some(it) = g.items.get_mut(idx) {
                        it.status = "failed".into();
                        it.note = Some(e.to_string());
                    }
                }
                continue;
            }
        };

        let _ = record_profile_observation(
            &state.base_dir,
            res.art_analysis.art_class.as_str(),
            &res.resolved_method,
            &res.metrics,
            res.elapsed_ms,
            &res.executor_ep,
            None,
        );

        let item_job_id = format!("rdg_{}_{}", &gal.id[4..12.min(gal.id.len())], idx + 1);
        let variant_id = format!("v1_{}", &item_job_id[4..]);
        let cmp_rect = compute_compare_rect(res.rect, pw, ph);
        let doubtful = res.metrics.doubtful_result;
        let doubtful_msg = res.metrics.doubtful_reason.clone();
        let resolved_m = res.resolved_method.clone();
        let exec_s = res.executor.as_str().to_string();
        let elapsed = res.elapsed_ms;
        let metrics_clone = res.metrics.clone();

        let item_job = Arc::new(RedrawJob {
            id: item_job_id.clone(),
            conversation_id: gal.conversation_id.clone(),
            folder: gal.folder.clone(),
            lang: gal.lang.clone(),
            page: gal.page.clone(),
            page_revision: gal.page_revision,
            mask_version: 1,
            expand_px: 0,
            feather_px,
            method: gal.method,
            variants_requested: 1,
            source_sha256: source_sha256.clone(),
            speculative_confirmed: false,
            candidate_id: Some(cand.id.clone()),
            created_at: Instant::now(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            inner: Mutex::new(RedrawJobInner {
                phase: RedrawJobPhase::Done,
                stale_reason: None,
                error: None,
                variants: vec![RedrawVariantRecord {
                    variant_id: variant_id.clone(),
                    index: 0,
                    rect: res.rect,
                    patch_rgb: res.patch_rgb,
                    mask_a: res.mask_a.clone(),
                    mask_a_nonzero: res.mask_a_nonzero,
                    mask_g_nonzero: res.mask_g_nonzero,
                    executor: res.executor,
                    executor_ep: res.executor_ep,
                    resolved_method: res.resolved_method,
                    fallback_reason: res.fallback_reason,
                    transform: res.transform,
                    effective_context_pad_px: res.effective_context_pad_px,
                    effective_generator_dilate_px: res.effective_generator_dilate_px,
                    effective_feather_px: res.effective_feather_px,
                    changed_outside_a: res.changed_outside_a,
                    art_analysis: res.art_analysis,
                    auto_decision: res.auto_decision,
                    metrics: res.metrics,
                    speculative_reconstruction: res.speculative_reconstruction,
                    speculative_label: res.speculative_label,
                    elapsed_ms: res.elapsed_ms,
                }],
                original_rgb: Some(orig_rgb.clone()),
                clean_base_rgb: Some(clean_base_arc.clone()),
                work_canvas_rgb: Some(work_canvas_arc.clone()),
                clean_base_pixels_sha256: cb_sha.clone(),
                work_canvas_pixels_sha256: wc_sha.clone(),
                existing_clean_base: existing_cb.clone(),
                existing_layers: existing_layers.clone(),
                sfx_exclusions: sfx_excl.clone(),
                algo_version: algo_ver.clone(),
                clean_state_hash: clean_hash.clone(),
                visible_rect: res.rect,
                mask_a_preview: res.mask_a,
                has_holes: false,
                page_width: pw,
                page_height: ph,
                auto_prompt_used: None,
                fooocus_inpaint_used: false,
                effective_denoise: None,
                prep_mode: None,
                context_crop_rect: None,
                vpred_used: false,
                lanpaint_used: false,
                controlnet_used: None,
                loras_used: Vec::new(),
            }),
        });

        if let Ok(mut g) = gal.inner.lock() {
            g.item_jobs.insert(item_job_id.clone(), item_job);
            if let Some(it) = g.items.get_mut(idx) {
                it.status = if doubtful && stop_on_doubtful {
                    "paused_doubtful".into()
                } else {
                    "done".into()
                };
                it.job_id = Some(item_job_id);
                it.variant_id = Some(variant_id);
                it.resolved_method = Some(resolved_m);
                it.executor = Some(exec_s);
                it.elapsed_ms = Some(elapsed);
                it.metrics = Some(metrics_clone);
                it.compare_rect = Some(cmp_rect);
                it.note = doubtful_msg.clone();
            }
            if doubtful && stop_on_doubtful {
                g.phase = GalleryPhase::PausedDoubtful;
                g.stopped_at_candidate_id = Some(cand.id.clone());
                g.stop_reason = Some(format!(
                    "Остановка на сомнительном результате ({}): {}; уже готовые варианты сохранены для выбора",
                    cand.id,
                    doubtful_msg.unwrap_or_else(|| "проверьте стык".into())
                ));
                for rem in g.items.iter_mut().skip(idx + 1) {
                    rem.status = "skipped".into();
                    rem.note = Some("Приостановлено после сомнительного варианта".into());
                }
                return;
            }
        }
    }

    if let Ok(mut g) = gal.inner.lock() {
        if g.phase == GalleryPhase::Running {
            g.phase = GalleryPhase::Done;
        }
    }
    let _ = store::read(&out_dir);
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GalleryStatusRequest {
    conversation_id: String,
    gallery_id: String,
}

/// `POST /ai/redraw/gallery/status` — returns compact gallery status, R03.5 metrics, and lazy
/// preview handles (`job_id` + `variant_id`) without inline base64 images.
pub(crate) async fn gallery_status(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Пакетная галерея Smart отключена (--no-ai-smart)",
        ));
    }
    let req: GalleryStatusRequest = parse_strict_body(&body)?;
    let gal = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        session.smart.prune_expired();
        session
            .smart
            .galleries
            .get(&req.gallery_id)
            .cloned()
            .ok_or_else(|| ActionError::msg(StatusCode::NOT_FOUND, "Галерея не найдена"))
    })?;

    let g = gal.inner.lock().unwrap_or_else(|e| e.into_inner());
    let completed = g
        .items
        .iter()
        .filter(|i| i.status == "done" || i.status == "paused_doubtful")
        .count();

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "gallery_id": gal.id,
            "phase": g.phase,
            "stop_reason": g.stop_reason,
            "stopped_at_candidate_id": g.stopped_at_candidate_id,
            "page": gal.page,
            "page_revision": gal.page_revision,
            "method": gal.method.as_str(),
            "total_items": g.items.len(),
            "completed_items": completed,
            "items": g.items,
        }),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GalleryCancelRequest {
    conversation_id: String,
    gallery_id: String,
}

/// `POST /ai/redraw/gallery/cancel` — cancels remaining queued gallery items while preserving
/// already-computed items for individual inspection.
pub(crate) async fn gallery_cancel(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.smart_redraw_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Пакетная галерея Smart отключена (--no-ai-smart)",
        ));
    }
    let req: GalleryCancelRequest = parse_strict_body(&body)?;
    let gal = own_tab_session(&state, &h, &req.conversation_id, false, |session| {
        session
            .smart
            .galleries
            .get(&req.gallery_id)
            .cloned()
            .ok_or_else(|| ActionError::msg(StatusCode::NOT_FOUND, "Галерея не найдена"))
    })?;
    gal.cancel();
    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "gallery_id": gal.id,
            "cancelled": true,
            "disk_writes": 0,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_mask_stays_at_original_page_coordinates_after_rect_edit() {
        let bars = BASE64.encode([255, 255, 255, 0, 0, 0, 255, 255, 255]);
        let old = [10, 20, 13, 23];
        let shifted = reframe_segmentation(&bars, old, [11, 20, 14, 23]).unwrap();
        assert_eq!(
            BASE64.decode(shifted).unwrap(),
            [255, 255, 0, 0, 0, 0, 255, 255, 0]
        );
        let cropped = reframe_segmentation(&bars, old, [9, 21, 12, 23]).unwrap();
        assert_eq!(BASE64.decode(cropped).unwrap(), [0, 0, 0, 0, 255, 255]);
    }

    #[test]
    fn candidate_mask_rejects_empty_invalid_or_oversized_edits() {
        let old = [10, 20, 12, 22];
        let mask = BASE64.encode([255, 0, 255, 0]);
        assert!(reframe_segmentation(&mask, old, [11, 20, 12, 22]).is_none());
        assert!(reframe_segmentation(&mask, old, [12, 20, 14, 22]).is_none());
        assert!(reframe_segmentation(&mask, old, [0, 0, 2000, 2000]).is_none());
        assert!(reframe_segmentation(&BASE64.encode([255]), old, old).is_none());
    }
}
