//! MA-15.1 & MA-15.2: Unified Artist contract over MA-07 (optional Vision prompt hint),
//! MA-11/12 (`RedrawJob` / `RedrawVariantRecord` + MA-05/MA-10 confirmation & lossless layers),
//! and MA-14 (pinned `sdxl_inpaint_v1` ComfyUI loopback adapter + FULL intent ledger),
//! plus same-mask/same-scale R03.5 Fast vs Smart vs Artist benchmarking and profile verification.

use super::{
    actions::{parse_strict_body, ActionError, ActionResult},
    comfyui::{
        graph::{
            build_sdxl_inpaint_graph_full, build_wd14_tagger_graph, clean_wd14_tags_for_decensor,
            compose_comfy_output, enforce_monochrome_inside_mask, is_vpred_checkpoint,
            prepare_comfy_inputs, prepare_comfy_inputs_detailed, split_mask_into_comfy_clusters,
            validate_comfy_graph, validate_wd14_tagger_graph, CensorPrepMode, ComfyInpaintParams,
            ControlNetOpt, FooocusInpaintFiles, LoraSlot, PreparedComfyInputs, SdxlGraphOptions,
            EXPECTED_OUTPUT_NODE_ID, FORBIDDEN_NETWORK_NODES, PROFILE_SDXL_INPAINT_V1,
            REQUIRED_GRAPH_NODES,
        },
        hex32_to_uuid_v4, load_calibrations, read_comfy_cfg, release_idle_onnx_engines,
        transport::{
            extract_comfy_history_error, resolve_loopback_endpoint, ComfyClient, ComfyProbeReport,
            ComfyWsEvent, SubmitPromptOutcome,
        },
        MIN_FREE_RAM_MIB, MIN_FREE_VRAM_MIB, SAFETY_HEADROOM_MIB, SDXL_UNLOAD_IDLE_THRESHOLD_MIB,
    },
    redraw::{
        check_disk_still_matches, check_image_bounds, detect_lama_capability, ensure_page_in_scope,
        job_still_active_for_tab, no_store_json, resolve_scope, safe_page_key,
        validate_live_page_state, validate_mask_input, validate_mask_with_runs, RedrawJob,
        RedrawJobPhase, RedrawVariantRecord,
    },
    selection,
    smart::{load_verified_profiles, record_profile_observation_with_key, reject_inferior_profile},
};
use crate::{
    redraw_store::{load_verified_clean_base, parse_page_layer_meta, prepare_page_canvas},
    AppState,
};
use axum::{
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::Response,
};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use image::{codecs::jpeg::JpegEncoder, GrayImage, Luma};
use miko_cleaner::{
    analyze_art_ring, compute_r035_metrics, preview_redraw_mask_a, ArtClass, CleanOptions,
    R035Metrics, RedrawCandidateRequest, RedrawExecutor, RedrawMaskInput, RedrawMethod,
    RedrawStrokeInput, RedrawTransform, RustCleanerEngine, CLEAN_ALGO_VERSION,
};
use miko_core::{
    compute_rgb_pixels_sha256, compute_sfx_exclusion_hash,
    storage::operations::{ComfyIntentInput, ComfyIntentStage},
    TextBlock,
};
use miko_translator::VisionState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::{atomic::Ordering, Arc},
    time::{Duration, Instant},
};

const MAX_ARTIST_PROMPT_CHARS: usize = 800;
const ARTIST_POLL_TICKS: usize = 900;

/// Explicit graph capability report for the single pinned `sdxl_inpaint_v1` graph (MA-15.1).
/// Never advertises unsupported monochrome or ControlNet preservation switches!
pub(crate) fn artist_graph_capabilities() -> Value {
    json!({
        "profile_id": PROFILE_SDXL_INPAINT_V1,
        "supports_prompt": true,
        "supports_negative_prompt": true,
        "supports_strength_denoise": true,
        "denoise_range": [0.2, 1.0],
        "supports_steps": true,
        "steps_range": [8, 50],
        "supports_cfg": true,
        "cfg_range": [1.0, 12.0],
        "supports_seed": true,
        "supports_monochrome_mode": false,
        "monochrome_unsupported_reason": "Закреплённый граф sdxl_inpaint_v1 не содержит узла принудительного ч/б режима",
        "supports_preserve_lines": false,
        "preserve_lines_unsupported_reason": "Закреплённый граф sdxl_inpaint_v1 не содержит ControlNet-узла сохранения линий",
        "supports_preserve_screentone": false,
        "preserve_screentone_unsupported_reason": "Закреплённый граф sdxl_inpaint_v1 не содержит узла фиксации скринтона",
    })
}

/// Returns `(artist_available, unavailable_reason, checkpoint, endpoint_label)`.
pub(crate) fn artist_availability(state: &AppState) -> (bool, Option<String>, String, String) {
    if !state.layers_editor_enabled() {
        return (
            false,
            Some("Редактор слоёв отключён (--no-ai-layers)".into()),
            String::new(),
            String::new(),
        );
    }
    if !state.comfyui_adapter_enabled() {
        return (
            false,
            Some("Адаптер ComfyUI отключён при запуске (--no-ai-comfyui)".into()),
            String::new(),
            String::new(),
        );
    }
    let (enabled, host, port, ckpt, _) = read_comfy_cfg(state);
    let ep = format!("{host}:{port}");
    if !enabled {
        return (
            false,
            Some("Локальный ComfyUI выключен в настройках — включите и проверьте его в разделе ComfyUI либо используйте Fast/Smart".into()),
            ckpt,
            ep,
        );
    }
    if ckpt.trim().is_empty() {
        return (
            false,
            Some("Не выбран проверенный чекпоинт ComfyUI".into()),
            ckpt,
            ep,
        );
    }
    if let Ok(Some(unfin)) = state.db.operations.unresolved_comfy_intent() {
        return (
            false,
            Some(format!(
                "Заблокировано неразрешённой операцией ComfyUI {} — сначала выполните сверку",
                unfin.id
            )),
            ckpt,
            ep,
        );
    }
    (true, None, ckpt, ep)
}

/// Deterministic prompt suggestion derived strictly from the unmasked context ring (`ArtClass`),
/// guaranteeing clean manga/anatomy-aware Illustrious tags even without Vision (MA-15.1).
fn deterministic_prompt_for_art_class(art_class: ArtClass, is_occluded: bool) -> (String, String) {
    let style = match art_class {
        ArtClass::Flat => "clean manga ink lineart, smooth shading",
        ArtClass::Screentone => "clean manga ink lineart, subtle screentone shading",
        ArtClass::Hatching => "clean manga ink lineart, fine hatching shading",
        ArtClass::Lineart => "crisp black ink manga lineart, natural continuation",
        ArtClass::Mixed => "clean manga illustration, consistent ink lines and natural shading",
    };
    let pos_full = if is_occluded {
        format!(
            "masterpiece, best quality, amazing quality, uncensored, {style}, natural anime anatomy, seamless continuation"
        )
    } else {
        format!(
            "masterpiece, best quality, amazing quality, uncensored, {style}, seamless continuation"
        )
    };
    let neg = "bad quality, worst quality, worst detail, sketch, bad anatomy, deformed, ugly, blurry, jpeg artifacts, bar censor, black bar, white bar, mosaic censoring, censor, text, watermark"
        .to_string();
    (pos_full, neg)
}

// ---------------------------------------------------------------------------
// 1. POST /ai/redraw/artist/vision_hint (MA-15.1 pre-generation observation)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArtistVisionHintRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    #[serde(default)]
    expand_px: u8,
    #[serde(default)]
    requested_rect: Option<[i32; 4]>,
    #[serde(default)]
    strokes: Vec<RedrawStrokeInput>,
    #[serde(default)]
    explicit_mask_rect: Option<[i32; 4]>,
    #[serde(default)]
    explicit_mask_b64: Option<String>,
    #[serde(default)]
    explicit_mask_runs: Option<Vec<[u32; 2]>>,
    /// Optional manual panel frame `[x0, y0, x1, y1]` for WD14/Vision context crop.
    #[serde(default)]
    context_rect: Option<[i32; 4]>,
    /// When `false`, skips Vision LLM completely and builds deterministic ring-based draft (0 GPU!).
    #[serde(default = "default_true")]
    use_vision: bool,
    #[serde(default)]
    user_notes: Option<String>,
}

fn default_true() -> bool {
    true
}

/// `POST /ai/redraw/artist/vision_hint` — Phase 1 observation before Artist batch:
/// gathers selected visual observations (via local Vision MA-07 when available & requested,
/// or deterministic art-ring analysis without Vision), returning an editable prompt draft
/// without starting ComfyUI and without holding GPU during user editing (MA-15.1).
pub(crate) async fn vision_hint(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв отключён (--no-ai-layers)",
        ));
    }
    let req: ArtistVisionHintRequest = parse_strict_body(&body)?;
    if req.expand_px > 32 {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "expand_px должен быть в диапазоне 0..32",
        ));
    }
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, _dest_p, _page_val, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    let (pw, ph) = check_image_bounds(&src_p)?;
    let mask_input = validate_mask_with_runs(
        (pw, ph),
        &req.strokes,
        req.explicit_mask_rect,
        req.explicit_mask_b64.as_deref(),
        req.explicit_mask_runs.as_deref(),
    )?;
    let preview = preview_redraw_mask_a(pw, ph, &mask_input, req.expand_px, req.requested_rect)
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e.to_string()))?;

    let explicit_ctx: Option<[u32; 4]> = if let Some([x0, y0, x1, y1]) = req.context_rect {
        if x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || x1 as u32 > pw || y1 as u32 > ph {
            return Err(ActionError::msg(
                StatusCode::BAD_REQUEST,
                "context_rect выходит за границы страницы или пуст",
            ));
        }
        Some([x0 as u32, y0 as u32, x1 as u32, y1 as u32])
    } else {
        None
    };

    // Compute art-ring analysis + clean cropped JPEG (stripped of all EXIF/XMP/tEXt!) on blocking thread
    let src_p_bg = src_p.clone();
    let rect = preview.visible_rect;
    let mask_a_vec = preview.mask_a.clone();
    let (art_analysis, crop_jpeg_b64) = tokio::task::spawn_blocking(move || {
        let orig = image::open(&src_p_bg)
            .map_err(|e| format!("Не открыть страницу: {e}"))?
            .to_rgb8();
        let (ow, oh) = orig.dimensions();
        let (cx0, cy0, cx1, cy1) = if let Some([ux0, uy0, ux1, uy1]) = explicit_ctx {
            let mx0 = (rect[0] - 8).clamp(0, ow as i32) as u32;
            let my0 = (rect[1] - 8).clamp(0, oh as i32) as u32;
            let mx1 = (rect[2] + 8).clamp(mx0 as i32 + 1, ow as i32) as u32;
            let my1 = (rect[3] + 8).clamp(my0 as i32 + 1, oh as i32) as u32;
            (ux0.min(mx0), uy0.min(my0), ux1.max(mx1), uy1.max(my1))
        } else {
            let mask_max = (rect[2] - rect[0]).max(rect[3] - rect[1]).max(1);
            let pad = (mask_max * 2).clamp(64, 224);
            let x0 = (rect[0] - pad).clamp(0, ow as i32) as u32;
            let y0 = (rect[1] - pad).clamp(0, oh as i32) as u32;
            let x1 = (rect[2] + pad).clamp(x0 as i32 + 1, ow as i32) as u32;
            let y1 = (rect[3] + pad).clamp(y0 as i32 + 1, oh as i32) as u32;
            (x0, y0, x1, y1)
        };
        let cw = (cx1 - cx0) as usize;
        let ch = (cy1 - cy0) as usize;
        let mut ctx_rgb = vec![0u8; cw * ch * 3];
        let mut ctx_mask = vec![0u8; cw * ch];
        let rw = (rect[2] - rect[0]).max(1) as usize;
        let rh = (rect[3] - rect[1]).max(1) as usize;
        for y in 0..ch {
            for x in 0..cw {
                let px = orig.get_pixel(cx0 + x as u32, cy0 + y as u32);
                let o = (y * cw + x) * 3;
                ctx_rgb[o] = px[0];
                ctx_rgb[o + 1] = px[1];
                ctx_rgb[o + 2] = px[2];
                let gx = (cx0 + x as u32) as i32;
                let gy = (cy0 + y as u32) as i32;
                if gx >= rect[0] && gx < rect[2] && gy >= rect[1] && gy < rect[3] {
                    let lx = (gx - rect[0]) as usize;
                    let ly = (gy - rect[1]) as usize;
                    if lx < rw && ly < rh {
                        ctx_mask[y * cw + x] = mask_a_vec[ly * rw + lx];
                    }
                }
            }
        }
        let analysis = analyze_art_ring(&ctx_rgb, &ctx_mask, cw, ch);
        let crop_img = image::imageops::crop_imm(&orig, cx0, cy0, cw as u32, ch as u32).to_image();
        let mut jpeg_bytes = Vec::new();
        let mut enc = JpegEncoder::new_with_quality(&mut jpeg_bytes, 88);
        enc.encode_image(&crop_img)
            .map_err(|e| format!("Кодирование кропа JPEG: {e}"))?;
        Ok::<_, String>((analysis, BASE64.encode(&jpeg_bytes)))
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let (mut prompt_draft, negative_prompt_draft) =
        deterministic_prompt_for_art_class(art_analysis.art_class, false);
    let mut observations = vec![art_analysis.explanation_ru.clone()];
    let mut vision_used = false;
    let mut vision_note =
        "Использован локальный анализ контекстного кольца без Vision.".to_string();

    // Fast path (~0.3s, 0 VRAM): if local ComfyUI has WD14 Tagger installed, auto-tag the crop directly!
    let (cf_en, cf_host, cf_port, _, _) = read_comfy_cfg(&state);
    if req.use_vision && state.comfyui_adapter_enabled() && cf_en {
        if let Ok(ep) = resolve_loopback_endpoint(&cf_host, cf_port).await {
            let ep_key = ep.endpoint_key();
            if let Ok(client) = ComfyClient::new(ep) {
                let probe = match state.ai_sessions.comfy.cached_probe(&ep_key) {
                    Some(p) => p,
                    None => {
                        let p = client
                            .probe(REQUIRED_GRAPH_NODES, FORBIDDEN_NETWORK_NODES)
                            .await;
                        state.ai_sessions.comfy.store_probe(&ep_key, &p);
                        p
                    }
                };
                if probe.reachable && probe.has_wd14_tagger {
                    if let Some(wd_model) = probe.wd14_tagger_model.as_deref() {
                        if let Ok(raw_jpeg) = BASE64.decode(&crop_jpeg_b64) {
                            if let Ok(dyn_im) = image::load_from_memory(&raw_jpeg) {
                                let mut png_buf = Vec::new();
                                if dyn_im
                                    .to_rgb8()
                                    .write_to(&mut std::io::Cursor::new(&mut png_buf), image::ImageFormat::Png)
                                    .is_ok()
                                {
                                    let tag_id = super::chat::id()
                                        .unwrap_or_else(|_| "0123456789abcdef0123456789abcdef".into());
                                    if let Ok(up_name) = client
                                        .upload_image(&format!("miko_wd14_hint_{}.png", &tag_id[..12]), png_buf)
                                        .await
                                    {
                                        if let Some((_raw_tags, tags)) =
                                            run_wd14_tagger_once(&client, &up_name, wd_model, &tag_id).await
                                        {
                                            prompt_draft = tags
                                                .chars()
                                                .take(MAX_ARTIST_PROMPT_CHARS)
                                                .collect();
                                            observations.push(format!("WD14 ({wd_model}): {prompt_draft}"));
                                            vision_used = true;
                                            vision_note = format!(
                                                "Авто-промпт определён по картинке через WD14 Tagger ({wd_model}) — цензурные теги автоматически удалены."
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if req.use_vision && !vision_used {
        if !state.vision_enabled() {
            vision_note =
                "Vision отключён (--no-ai-vision); сформирован локальный шаблон задания для Artist."
                    .into();
        } else if let Ok(profile) = selection(&state) {
            let model_id = format!("llamacpp::{}", profile.model);
            let pair = state.translator.llamacpp().inspect_vision_pair(&model_id);
            if pair.verified && pair.state == VisionState::Available {
                let sys = "You are a manga redraw assistant. Inspect the attached cropped manga region and describe ONLY visible background texture, ink lines, screentone, and lighting so an inpainting model can seamlessly restore the masked area without text. Reply strictly in JSON: {\"observations\": [\"...\"], \"prompt_en\": \"short English inpainting prompt <= 35 words\"}";
                let mut user = format!(
                    "Detected local ring class: {} ({}).",
                    art_analysis.art_class.as_str(),
                    art_analysis.explanation_ru
                );
                if let Some(ref notes) = req.user_notes {
                    let trimmed = notes.trim();
                    if !trimmed.is_empty() {
                        user.push_str(&format!("\nUser note: {trimmed}"));
                    }
                }
                match state
                    .translator
                    .call_local_vision_prompt(
                        "Подсказка Vision для Artist",
                        &model_id,
                        sys,
                        &user,
                        profile.context,
                        profile.cpu_moe,
                        &[crop_jpeg_b64.as_str()],
                    )
                    .await
                {
                    Ok(raw) => {
                        if let Some(v) = extract_json_object(&raw) {
                            if let Some(arr) = v["observations"].as_array() {
                                for item in arr.iter().take(4) {
                                    if let Some(s) = item.as_str().map(str::trim) {
                                        if !s.is_empty() {
                                            observations.push(s.to_string());
                                        }
                                    }
                                }
                            }
                            if let Some(p) = v["prompt_en"].as_str().map(str::trim) {
                                if !p.is_empty() {
                                    prompt_draft =
                                        p.chars().take(MAX_ARTIST_PROMPT_CHARS).collect();
                                }
                            }
                        } else {
                            let cleaned = raw.trim();
                            if !cleaned.is_empty() {
                                observations.push(cleaned.chars().take(240).collect());
                            }
                        }
                        vision_used = true;
                        vision_note = format!(
                            "Собраны наблюдения локальной Vision-модели ({}); текст задания можно отредактировать перед запуском Artist.",
                            profile.model
                        );
                    }
                    Err(e) => {
                        vision_note = format!(
                            "Vision недоступен в момент запроса ({e}); использован локальный шаблон без Vision."
                        );
                    }
                }
            } else {
                vision_note =
                    "Локальная пара GGUF+mmproj не проверена или отсутствует; Artist доступен без Vision по ручному заданию."
                        .into();
            }
        } else {
            vision_note =
                "Локальная GGUF-модель не выбрана; Artist доступен без Vision по ручному заданию."
                    .into();
        }
    }

    if let Some(ref notes) = req.user_notes {
        let trimmed = notes.trim();
        if !trimmed.is_empty() && !vision_used {
            prompt_draft = format!("{prompt_draft}, {trimmed}")
                .chars()
                .take(MAX_ARTIST_PROMPT_CHARS)
                .collect();
        }
    }

    let (artist_available, artist_unavailable_reason, checkpoint, endpoint) =
        artist_availability(&state);

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "page": page_name,
            "expected_revision": req.expected_revision,
            "source_sha256": source_sha256,
            "visible_rect": preview.visible_rect,
            "mask_a_nonzero": preview.nonzero_a,
            "art_analysis": art_analysis,
            "vision_used": vision_used,
            "vision_note": vision_note,
            "observations": observations,
            "prompt_draft": prompt_draft,
            "negative_prompt_draft": negative_prompt_draft,
            "editable_before_run": true,
            "gpu_held_after_hint": false,
            "artist_available": artist_available,
            "artist_unavailable_reason": artist_unavailable_reason,
            "checkpoint": checkpoint,
            "endpoint": endpoint,
            "graph_capabilities": artist_graph_capabilities(),
        }),
    ))
}

fn extract_json_object(raw: &str) -> Option<Value> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end <= start {
        return None;
    }
    serde_json::from_str(&raw[start..=end]).ok()
}

// ---------------------------------------------------------------------------
// 2. Unified Artist Batch Runner (1–4 sequential variants into `RedrawJob`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(super) struct ArtistRunOptions {
    pub positive_prompt: String,
    pub user_supplied_prompt: bool,
    pub negative_prompt: String,
    pub steps: u32,
    pub cfg: f32,
    pub user_supplied_cfg: bool,
    pub denoise: f32,
    pub user_supplied_denoise: bool,
    pub bars_only: bool,
    pub base_seed: u64,
    pub checkpoint: String,
    pub host: String,
    pub port: u16,
    pub profile_id: String,
    pub context_rect: Option<[u32; 4]>,
    pub prep_mode: CensorPrepMode,
    pub loras: Vec<LoraSlot>,
}

fn graph_opts_from_probe(probe: &ComfyProbeReport) -> SdxlGraphOptions {
    let fooocus = if probe.has_fooocus_inpaint {
        match (&probe.fooocus_head_file, &probe.fooocus_patch_file) {
            (Some(head), Some(patch)) => Some(FooocusInpaintFiles {
                head: head.clone(),
                patch: patch.clone(),
            }),
            _ => None,
        }
    } else {
        None
    };
    SdxlGraphOptions {
        use_differential_diffusion: probe.has_differential_diffusion,
        use_clip_skip_2: probe.has_clip_set_last_layer,
        fooocus,
        ..Default::default()
    }
}

/// Runs the local 2-node `WD14Tagger|pysssss` mini-graph on an already-uploaded crop image
/// (~0.2-0.5s on CPU, 0 VRAM) and returns `(raw_tags, inpaint_safe_tags)`.
async fn run_wd14_tagger_once(
    client: &ComfyClient,
    uploaded_image_name: &str,
    wd14_model: &str,
    tag_hex_id: &str,
) -> Option<(String, String)> {
    let graph = build_wd14_tagger_graph(uploaded_image_name, wd14_model).ok()?;
    validate_wd14_tagger_graph(&graph).ok()?;
    let local_uuid = hex32_to_uuid_v4(tag_hex_id);
    let client_id = format!("miko_wd14_{}", &tag_hex_id[..tag_hex_id.len().min(16)]);
    let prompt_id = match client
        .submit_prompt_once(&graph, &client_id, &local_uuid)
        .await
    {
        SubmitPromptOutcome::Accepted { prompt_id } => prompt_id,
        _ => return None,
    };
    for _ in 0..75 {
        if let Ok(Some(hist)) = client.get_history(&prompt_id).await {
            if hist["status"]["status_str"].as_str() == Some("error") {
                return None;
            }
            if let Some(raw) = hist["outputs"]["2"]["tags"]
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(Value::as_str)
            {
                let cleaned = clean_wd14_tags_for_decensor(raw);
                return Some((raw.to_string(), cleaned));
            }
            return None;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    None
}

fn log_redraw_line(state: &AppState, msg: &str) {
    if state.persist_config {
        crate::compat::append_log_to_disk(&state.base_dir, msg);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn run_artist_redraw_job(
    state: Arc<AppState>,
    tab: String,
    job: Arc<RedrawJob>,
    src_dir: PathBuf,
    out_dir: PathBuf,
    page_val: Value,
    mask_input: RedrawMaskInput,
    requested_rect: Option<[i32; 4]>,
    artist_opts: ArtistRunOptions,
) {
    {
        if let Ok(mut g) = job.inner.lock() {
            if g.phase == RedrawJobPhase::Cancelled {
                return;
            }
            g.phase = RedrawJobPhase::Running;
        }
    }

    let mark_failed = |msg: String| {
        log_redraw_line(
            &state,
            &format!("[Redraw/ComfyUI] ERROR job={} page={} err={msg}", job.id, job.page),
        );
        if let Ok(mut g) = job.inner.lock() {
            if !matches!(g.phase, RedrawJobPhase::Cancelled | RedrawJobPhase::Stale) {
                g.phase = RedrawJobPhase::Failed;
                g.error = Some(msg);
            }
        }
    };

    // 1. Prepare clean base & work canvas strictly in memory (zero disk writes!)
    let st_prep = state.clone();
    let sd_prep = src_dir.clone();
    let od_prep = out_dir.clone();
    let pv_prep = page_val.clone();
    let job_prep = job.clone();
    let prep_res = tokio::task::spawn_blocking(move || {
        let src_p = sd_prep.join(&job_prep.page);
        let orig_rgb = image::open(&src_p)
            .map_err(|e| format!("Декодирование исходника: {e}"))?
            .to_rgb8();
        let (pw, ph) = orig_rgb.dimensions();
        let blocks: Vec<TextBlock> = pv_prep
            .get("blocks")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let (existing_cb, existing_layers, sfx_excl) = if pv_prep.is_object() {
            parse_page_layer_meta(&pv_prep)?
        } else {
            (None, Vec::new(), Vec::new())
        };
        let sfx_hash = compute_sfx_exclusion_hash(&sfx_excl);
        let cfg = st_prep
            .config
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let src_bytes = fs::read(&src_p).map_err(|e| format!("Чтение исходника: {e}"))?;
        let src_sha = hex::encode(Sha256::digest(&src_bytes));
        let clean_opts = CleanOptions {
            source_sha256: Some(src_sha.clone()),
            sfx_exclusions: sfx_excl.clone(),
            ..Default::default()
        };
        let clean_hash = miko_cleaner::compute_clean_state_hash_v2(
            &blocks,
            &src_p.to_string_lossy(),
            src_bytes.len() as i64,
            clean_opts.dilate_size,
            &job_prep.lang,
            CLEAN_ALGO_VERSION,
            false,
            &src_sha,
            &sfx_hash,
        );
        let prepared = prepare_page_canvas(
            &st_prep,
            "Artist · подготовка основы",
            Some(&src_p),
            Some(&od_prep),
            pv_prep.is_object().then_some(&pv_prep),
            &orig_rgb,
            &blocks,
            clean_opts,
        )?;
        let clean_base_rgb = if let Some(ref cb) = existing_cb {
            load_verified_clean_base(&od_prep, cb, Some(&src_sha))?
        } else {
            (*prepared.canvas).clone()
        };
        let work_canvas_rgb = (*prepared.canvas).clone();
        let _ = cfg;
        let preview =
            preview_redraw_mask_a(pw, ph, &mask_input, job_prep.expand_px, requested_rect)
                .map_err(|e| e.to_string())?;
        let mut mask_full = GrayImage::new(pw, ph);
        let [rx0, ry0, rx1, ry1] = preview.visible_rect;
        let rw = (rx1 - rx0).max(1) as usize;
        let rh = (ry1 - ry0).max(1) as usize;
        for ly in 0..rh {
            for lx in 0..rw {
                let v = preview.mask_a[ly * rw + lx];
                if v > 0 {
                    mask_full.put_pixel(
                        rx0 as u32 + lx as u32,
                        ry0 as u32 + ly as u32,
                        Luma([255]),
                    );
                }
            }
        }
        let cb_sha = compute_rgb_pixels_sha256(clean_base_rgb.as_raw(), pw, ph);
        let wc_sha = compute_rgb_pixels_sha256(work_canvas_rgb.as_raw(), pw, ph);
        Ok::<_, String>((
            orig_rgb,
            clean_base_rgb,
            work_canvas_rgb,
            cb_sha,
            wc_sha,
            existing_cb,
            existing_layers,
            sfx_excl,
            clean_hash,
            preview,
            mask_full,
        ))
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|r| r);

    let (
        orig_rgb,
        clean_base_rgb,
        work_canvas_rgb,
        cb_sha,
        wc_sha,
        existing_cb,
        existing_layers,
        sfx_excl,
        clean_hash,
        preview,
        mask_full,
    ) = match prep_res {
        Ok(x) => x,
        Err(e) => {
            mark_failed(e);
            return;
        }
    };

    let expected_layer_ids: Vec<String> = existing_layers.iter().map(|l| l.id.clone()).collect();
    let expected_cb_sha = existing_cb.as_ref().map(|b| b.pixels_sha256.clone());
    let (pw, ph) = orig_rgb.dimensions();

    {
        if let Ok(mut g) = job.inner.lock() {
            if g.phase == RedrawJobPhase::Cancelled {
                return;
            }
            g.original_rgb = Some(Arc::new(orig_rgb));
            g.clean_base_rgb = Some(Arc::new(clean_base_rgb));
            g.work_canvas_rgb = Some(Arc::new(work_canvas_rgb.clone()));
            g.clean_base_pixels_sha256 = cb_sha;
            g.work_canvas_pixels_sha256 = wc_sha;
            g.existing_clean_base = existing_cb;
            g.existing_layers = existing_layers;
            g.sfx_exclusions = sfx_excl;
            g.algo_version = CLEAN_ALGO_VERSION.to_string();
            g.clean_state_hash = clean_hash;
            g.visible_rect = preview.visible_rect;
            g.mask_a_preview = preview.mask_a.clone();
            g.has_holes = preview.has_holes;
            g.page_width = pw;
            g.page_height = ph;
        }
    }

    // 2. Resolve loopback ComfyUI endpoint & analyze art ring once for the series
    let endpoint = match resolve_loopback_endpoint(&artist_opts.host, artist_opts.port).await {
        Ok(e) => e,
        Err(e) => {
            mark_failed(e);
            return;
        }
    };
    let ep_key = endpoint.endpoint_key();
    let client = match ComfyClient::new(endpoint) {
        Ok(c) => c,
        Err(e) => {
            mark_failed(e);
            return;
        }
    };

    // Analyze art ring once for the mask area so each Artist variant carries full R03.5 metrics
    let rect = preview.visible_rect;
    let rw = (rect[2] - rect[0]).max(1) as usize;
    let rh = (rect[3] - rect[1]).max(1) as usize;
    let pad = 32i32;
    let rx0 = (rect[0] - pad).clamp(0, pw as i32) as usize;
    let ry0 = (rect[1] - pad).clamp(0, ph as i32) as usize;
    let rx1 = (rect[2] + pad).clamp(rx0 as i32 + 1, pw as i32) as usize;
    let ry1 = (rect[3] + pad).clamp(ry0 as i32 + 1, ph as i32) as usize;
    let acw = rx1 - rx0;
    let ach = ry1 - ry0;
    let mut ctx_rgb = vec![0u8; acw * ach * 3];
    let mut ctx_mask = vec![0u8; acw * ach];
    for y in 0..ach {
        for x in 0..acw {
            let p = work_canvas_rgb.get_pixel((rx0 + x) as u32, (ry0 + y) as u32);
            let o = (y * acw + x) * 3;
            ctx_rgb[o] = p[0];
            ctx_rgb[o + 1] = p[1];
            ctx_rgb[o + 2] = p[2];
            if mask_full.get_pixel((rx0 + x) as u32, (ry0 + y) as u32)[0] > 0 {
                ctx_mask[y * acw + x] = 255;
            }
        }
    }
    let art_analysis = analyze_art_ring(&ctx_rgb, &ctx_mask, acw, ach);
    let is_monochrome_page = detect_monochrome_context(&ctx_rgb, &ctx_mask);
    let (base_pos_prompt, base_neg_prompt) = condition_artist_prompts(
        &artist_opts.positive_prompt,
        &artist_opts.negative_prompt,
        is_monochrome_page,
        &artist_opts.checkpoint,
    );

    // 3. Wait for any foreign ComfyUI queue WITHOUT holding DeviceLease (X04)
    for _ in 0..180 {
        if !job_still_active_for_tab(&state, &tab, &job) {
            return;
        }
        match client.get_queue().await {
            Ok(q) if q.foreign_count(None) == 0 => break,
            Ok(_) => tokio::time::sleep(Duration::from_millis(250)).await,
            Err(e) => {
                mark_failed(format!("ComfyUI недоступен (X05): {e}"));
                return;
            }
        }
    }

    // 4. Acquire MA-01 DeviceLease & run 1..=4 sequential variants, releasing GPU right after!
    let mgr = state.translator.llamacpp();
    let lease = mgr.acquire_device("Artist (ComfyUI inpainting)").await;
    if let Err(err) = lease.check_ready() {
        drop(lease);
        mark_failed(err);
        return;
    }

    // Check GPU / RAM headroom and unload ONLY studio-managed idle GGUF/ONNX if tight
    let mut mem_before = miko_translator::gpu::sample();
    let calibrations = load_calibrations(&state.base_dir);
    let cal = calibrations
        .iter()
        .find(|c| c.profile_id == artist_opts.profile_id && c.checkpoint == artist_opts.checkpoint);
    let warm_resident = state
        .ai_sessions
        .comfy
        .warm_resident_vram(&ep_key, &artist_opts.checkpoint);
    let req_vram = cal
        .map(|c| {
            c.peak_delta_vram_mib
                .saturating_sub(warm_resident)
                .saturating_add(SAFETY_HEADROOM_MIB)
                .max(MIN_FREE_VRAM_MIB)
        })
        .unwrap_or(MIN_FREE_VRAM_MIB);
    let req_ram = cal
        .map(|c| c.peak_delta_ram_mib.saturating_add(SAFETY_HEADROOM_MIB))
        .unwrap_or(MIN_FREE_RAM_MIB);

    if mem_before.free_mib.is_some_and(|f| f < req_vram)
        || (warm_resident == 0
            && mem_before
                .free_mib
                .is_some_and(|f| f < req_vram.max(SDXL_UNLOAD_IDLE_THRESHOLD_MIB)))
        || mem_before.host_free().is_some_and(|f| f < req_ram)
    {
        mgr.stop_locked(&lease).await;
        release_idle_onnx_engines(&state);
        tokio::time::sleep(Duration::from_millis(450)).await;
        mem_before = miko_translator::gpu::sample();
        if mem_before.free_mib.is_some_and(|f| f < req_vram)
            || mem_before.host_free().is_some_and(|f| f < req_ram)
        {
            drop(lease);
            mark_failed(format!(
                "Недостаточно свободной памяти для Artist/ComfyUI (X16): нужно ≥{req_vram} МиБ VRAM и ≥{req_ram} МиБ RAM; используйте Fast/Smart"
            ));
            return;
        }
    } else if mem_before.free_mib.is_some_and(|f| f < 5500) {
        // P1-3: Proactively free idle studio ONNX (~700 MiB) when VRAM is below 5.5 GiB
        // so ComfyUI's VAEDecode peak does not trigger limited-VRAM pressure.
        release_idle_onnx_engines(&state);
        mem_before = miko_translator::gpu::sample();
    }

    let probe = match state.ai_sessions.comfy.cached_probe(&ep_key) {
        Some(p) => p,
        None => {
            let p = client
                .probe(REQUIRED_GRAPH_NODES, FORBIDDEN_NETWORK_NODES)
                .await;
            state.ai_sessions.comfy.store_probe(&ep_key, &p);
            p
        }
    };
    if !probe.reachable || !probe.compatible_for_sdxl_inpaint {
        drop(lease);
        mark_failed(probe.error.unwrap_or_else(|| {
            "ComfyUI недоступен или не поддерживает sdxl_inpaint_v1 (X05)".into()
        }));
        return;
    }
    let targeted_supported = probe.targeted_interrupt_supported;
    let mut graph_opts = graph_opts_from_probe(&probe);
    // RT-8.1: Optional LoRAs (strictly verified against probed ComfyUI LoRA list)
    if !artist_opts.loras.is_empty() {
        if !probe.has_lora_loader {
            drop(lease);
            mark_failed("В локальном ComfyUI отсутствует узел LoraLoader".into());
            return;
        }
        for l in &artist_opts.loras {
            if !probe.loras.iter().any(|x| x == &l.name) {
                drop(lease);
                mark_failed(format!(
                    "Выбранная LoRA '{}' не найдена в списке моделей ComfyUI",
                    l.name
                ));
                return;
            }
        }
        graph_opts.loras = artist_opts.loras.clone();
    }
    // RT-8.1: Auto-detect NoobAI-XL v-pred checkpoints -> enable ModelSamplingDiscrete(v_prediction, zsnr=true)
    // and disable eps-pred Fooocus Inpaint Head which breaks v-pred latents.
    let vpred_used =
        is_vpred_checkpoint(&artist_opts.checkpoint) && probe.has_model_sampling_discrete;
    if vpred_used {
        graph_opts.use_vpred_sampling = true;
        graph_opts.fooocus = None;
    }
    // RT-4: Fooocus Inpaint Head is built for opaque-hole regeneration at denoise=1.0.
    // For Mosaic and Translucent bars we preserve the underlying color/line signal in the VAE
    // latent via standard InpaintModelConditioning + DifferentialDiffusion at honest denoise!
    let preserve_signal_mode = matches!(
        artist_opts.prep_mode,
        CensorPrepMode::Mosaic | CensorPrepMode::Translucent
    );
    if preserve_signal_mode {
        graph_opts.fooocus = None;
    }
    // RT-8.2: Auto-attach ControlNet Tile/Blur on Mosaic when installed in ComfyUI!
    let mut controlnet_used: Option<String> = None;
    if artist_opts.prep_mode == CensorPrepMode::Mosaic && probe.has_controlnet {
        if let Some(ref tile_cn) = probe.tile_controlnet_model {
            graph_opts.controlnet = Some(ControlNetOpt {
                model_name: tile_cn.clone(),
                strength: 0.55,
                start_percent: 0.0,
                end_percent: 0.65,
            });
            controlnet_used = Some(tile_cn.clone());
        }
    }
    // RT-8.3: Auto-enable LanPaint_KSampler when installed and Fooocus is not active (NoobAI v-pred / Mosaic / no Fooocus).
    let lanpaint_used = probe.has_lanpaint_ksampler && graph_opts.fooocus.is_none();
    graph_opts.use_lanpaint = lanpaint_used;

    let fooocus_used = graph_opts.fooocus.is_some();
    let effective_cfg = if vpred_used && !artist_opts.user_supplied_cfg {
        4.5
    } else {
        artist_opts.cfg
    };
    // P0-1: Always honor an explicitly requested denoise slider value! Only default to 1.0 under
    // Fooocus Inpaint Head when the caller did not pass an explicit denoise.
    let effective_denoise = if fooocus_used && !artist_opts.user_supplied_denoise {
        1.0
    } else {
        artist_opts.denoise
    };
    // P0-3: On sharp censor bars (bars_only && feather==0) under Fooocus at denoise>=0.99,
    // disable DifferentialDiffusion + soft mask blur so pixels outside mask A stay crisp and
    // never fight Fooocus Inpaint Head or corrupt the VAE color-match ring!
    if fooocus_used && artist_opts.bars_only && job.feather_px == 0 && effective_denoise >= 0.99 {
        graph_opts.use_differential_diffusion = false;
    }
    let soft_diff_mask = graph_opts.use_differential_diffusion || (fooocus_used && job.feather_px > 0);
    // P1-3: Use VAEDecodeTiled when VRAM headroom is below 4.5 GiB to avoid the ~2.3 GB decode spike.
    let mut vae_tiled_used = false;
    if let Some(ref tiled_keys) = probe.vae_decode_tiled_keys {
        if mem_before.free_mib.is_some_and(|f| f < 4500) {
            graph_opts.vae_decode_tiled_keys = Some(tiled_keys.clone());
            vae_tiled_used = true;
        }
    }

    // Split distant panels into independent clusters (up to 6) unless user drew a manual panel frame
    let cluster_masks = split_mask_into_comfy_clusters(&mask_full, artist_opts.context_rect);
    struct ClusterPlan {
        mask: GrayImage,
        prep: PreparedComfyInputs,
        pos_prompt: String,
        neg_prompt: String,
        uploaded_in: String,
        uploaded_mask: String,
    }
    let tight_sdxl_zoom = artist_opts.prep_mode == CensorPrepMode::OpaqueBar;
    let mut clusters: Vec<ClusterPlan> = Vec::with_capacity(cluster_masks.len());
    for cm in cluster_masks {
        let prep = match prepare_comfy_inputs_detailed(
            &work_canvas_rgb,
            &cm,
            job.feather_px as u32,
            artist_opts.context_rect,
            soft_diff_mask,
            artist_opts.prep_mode,
            tight_sdxl_zoom,
        ) {
            Ok(p) => p,
            Err(e) => {
                drop(lease);
                mark_failed(e);
                return;
            }
        };
        clusters.push(ClusterPlan {
            mask: cm,
            prep,
            pos_prompt: base_pos_prompt.clone(),
            neg_prompt: base_neg_prompt.clone(),
            uploaded_in: String::new(),
            uploaded_mask: String::new(),
        });
    }

    let total_a_px: usize = clusters.iter().map(|c| c.prep.active_a_pixels).sum();
    let total_g_px: usize = clusters.iter().map(|c| c.prep.active_g_pixels).sum();
    let first_prep = &clusters[0].prep;
    let rect_area = (rw.saturating_mul(rh)).max(1);
    let fill_pct = (total_a_px as f64 * 100.0) / (rect_area as f64);
    let crop_area = (first_prep.transform.crop_w as f64 * first_prep.transform.crop_h as f64).max(1.0);
    let crop_pct = (first_prep.active_a_pixels as f64 * 100.0) / crop_area;
    let (sw_log, sh_log) = first_prep.transform.expected_comfy_dims();
    if !vae_tiled_used && (sw_log as u64) * (sh_log as u64) >= 950_000 {
        if let Some(ref tiled_keys) = probe.vae_decode_tiled_keys {
            if mem_before.free_mib.is_some_and(|f| f < 6500) {
                graph_opts.vae_decode_tiled_keys = Some(tiled_keys.clone());
                vae_tiled_used = true;
            }
        }
    }
    log_redraw_line(
        &state,
        &format!(
            "[Redraw/ComfyUI] START job={} page={} ckpt={} rect={:?} ({}x{}) mask_px={} (fill={:.1}%, crop_cov={:.1}%) crop={}x{}->send={}x{} clusters={} ctx_manual={} soft_diff={} soft_blur_px={} mono={} variants={} user_prompt={} mask_g_px={} dilate_px={} vae_tiled={}",
            job.id,
            job.page,
            artist_opts.checkpoint,
            rect,
            rw,
            rh,
            total_a_px,
            fill_pct,
            crop_pct,
            first_prep.transform.crop_w,
            first_prep.transform.crop_h,
            sw_log,
            sh_log,
            clusters.len(),
            artist_opts.context_rect.is_some(),
            soft_diff_mask,
            first_prep.soft_blur_px,
            is_monochrome_page,
            job.variants_requested,
            artist_opts.user_supplied_prompt,
            total_g_px,
            first_prep.generator_dilate_px,
            vae_tiled_used,
        ),
    );
    if fill_pct >= 80.0 && rw >= 120 && rh >= 120 {
        log_redraw_line(
            &state,
            &format!(
                "[Redraw/ComfyUI] WARN job={} сплошная прямоугольная маска ({}x{}, fill={:.1}%, {:.1}% кропа) — внутри рамки стёрт весь рисунок!",
                job.id, rw, rh, fill_pct, crop_pct
            ),
        );
    }

    log_redraw_line(
        &state,
        &format!(
            "[Redraw/ComfyUI] PROBE job={} prep_mode={} fooocus={} vpred={} lanpaint={} loras={} cn={} diff_diff={} clip_skip={} vae_tiled={} wd14={} ({})",
            job.id,
            artist_opts.prep_mode.as_str(),
            fooocus_used,
            vpred_used,
            lanpaint_used,
            graph_opts.loras.len(),
            controlnet_used.as_deref().unwrap_or("-"),
            graph_opts.use_differential_diffusion,
            probe.has_clip_set_last_layer,
            vae_tiled_used,
            probe.has_wd14_tagger,
            probe.wd14_tagger_model.as_deref().unwrap_or("-")
        ),
    );

    // Auto-Prompt via local WD14 Tagger per cluster on its UN-ERASED context crop, cached by
    // `(page, source_sha256, wd14_crop_rect, wd_model)` so retries never evict SDXL from VRAM!
    let mut wd14_collected: Vec<String> = Vec::new();
    if !artist_opts.user_supplied_prompt && probe.has_wd14_tagger {
        if let Some(wd_model) = probe.wd14_tagger_model.as_deref() {
            let n_cl = clusters.len();
            for (cl_idx, cl) in clusters.iter_mut().enumerate() {
                let cache_key = format!(
                    "{}|{}|{:?}|{}",
                    job.page, job.source_sha256, cl.prep.wd14_crop_rect, wd_model
                );
                let wd_res = if let Some(hit) = state.ai_sessions.comfy.cached_wd14(&cache_key) {
                    Some((hit.0, hit.1, true))
                } else {
                    let tag_hex = super::chat::id()
                        .unwrap_or_else(|_| "abcdef0123456789abcdef0123456789".into());
                    let tag_fname = format!("miko_wd14_{}_c{}.png", &tag_hex[..14], cl_idx);
                    if let Ok(up_tag) = client
                        .upload_image(&tag_fname, cl.prep.raw_crop_rgb_png.clone())
                        .await
                    {
                        run_wd14_tagger_once(&client, &up_tag, wd_model, &tag_hex)
                            .await
                            .map(|(raw, safe)| {
                                state.ai_sessions.comfy.store_wd14(
                                    cache_key,
                                    raw.clone(),
                                    safe.clone(),
                                );
                                (raw, safe, false)
                            })
                    } else {
                        None
                    }
                };
                if let Some((raw_tags, tags, from_cache)) = wd_res {
                    log_redraw_line(
                        &state,
                        &format!(
                            "[Redraw/ComfyUI] WD14 job={} cl={}/{} cached={} raw=\"{}\" -> safe=\"{}\"",
                            job.id,
                            cl_idx + 1,
                            n_cl,
                            from_cache,
                            raw_tags,
                            tags
                        ),
                    );
                    if !tags.is_empty() {
                        // P0-4: Pure Danbooru tags (no prose) for Illustrious/NoobAI checkpoints!
                        let base_tags = format!("{tags}, detailed anatomy, uncensored");
                        let (p2, n2) = condition_artist_prompts(
                            &base_tags,
                            &artist_opts.negative_prompt,
                            is_monochrome_page,
                            &artist_opts.checkpoint,
                        );
                        cl.pos_prompt = p2;
                        cl.neg_prompt = n2;
                        if !wd14_collected.iter().any(|s| s == &tags) {
                            wd14_collected.push(tags);
                        }
                    }
                }
            }
        }
    }
    let auto_prompt_used = (!wd14_collected.is_empty()).then(|| wd14_collected.join(" | "));
    // P0-1: Prevent bit-identical duplicate retries if user clicks Generate twice with same params+seed
    let run_sig = format!(
        "{}|{}|{:?}|{}|{}|{}|{:.3}|{:.3}|{}|{}",
        job.page,
        job.source_sha256,
        rect,
        total_a_px,
        artist_opts.checkpoint,
        clusters[0].pos_prompt,
        effective_denoise,
        effective_cfg,
        artist_opts.steps,
        artist_opts.prep_mode.as_str(),
    );
    let (effective_base_seed, seed_bumped) = state
        .ai_sessions
        .comfy
        .dedup_or_bump_seed(&run_sig, artist_opts.base_seed);
    log_redraw_line(
        &state,
        &format!(
            "[Redraw/ComfyUI] PROMPT job={} pos=\"{}\" neg=\"{}\" steps={} cfg={:.2} denoise={:.2} (req={:.2}) seed={} (bumped={})",
            job.id,
            clusters[0].pos_prompt,
            clusters[0].neg_prompt,
            artist_opts.steps,
            effective_cfg,
            effective_denoise,
            artist_opts.denoise,
            effective_base_seed,
            seed_bumped
        ),
    );
    // P1-2: Upload crop + mask ONCE per cluster before the variant loop so ComfyUI caches
    // LoadImage + VAEEncodeInpaintConditioning + ApplyFooocusInpaint across variants 2..4!
    for (cl_idx, cl) in clusters.iter_mut().enumerate() {
        let in_name = format!("miko_art_in_{}_c{}.png", &job.id[..job.id.len().min(16)], cl_idx);
        let mask_name = format!("miko_art_mask_{}_c{}.png", &job.id[..job.id.len().min(16)], cl_idx);
        cl.uploaded_in = match client
            .upload_image(&in_name, cl.prep.crop_rgb_png.clone())
            .await
        {
            Ok(n) => n,
            Err(e) => {
                state.ai_sessions.comfy.invalidate_probe(&ep_key);
                drop(lease);
                mark_failed(e);
                return;
            }
        };
        cl.uploaded_mask = match client
            .upload_image(&mask_name, cl.prep.comfy_mask_rgba_png.clone())
            .await
        {
            Ok(n) => n,
            Err(e) => {
                state.ai_sessions.comfy.invalidate_probe(&ep_key);
                drop(lease);
                mark_failed(e);
                return;
            }
        };
    }
    let union_crop_rect = clusters.iter().fold(
        [u32::MAX, u32::MAX, 0u32, 0u32],
        |acc, cl| {
            let r = cl.prep.transform.crop_rect;
            [acc[0].min(r[0]), acc[1].min(r[1]), acc[2].max(r[2]), acc[3].max(r[3])]
        },
    );
    let sent_context_rect = (union_crop_rect[2] > union_crop_rect[0]
        && union_crop_rect[3] > union_crop_rect[1])
        .then_some(union_crop_rect);
    if let Ok(mut g) = job.inner.lock() {
        g.auto_prompt_used = auto_prompt_used.clone();
        g.fooocus_inpaint_used = fooocus_used;
        g.effective_denoise = Some(effective_denoise);
        g.prep_mode = Some(artist_opts.prep_mode.as_str().to_string());
        g.context_crop_rect = sent_context_rect;
        g.vpred_used = vpred_used;
        g.lanpaint_used = lanpaint_used;
        g.controlnet_used = controlnet_used.clone();
        g.loras_used = graph_opts.loras.iter().map(|l| l.name.clone()).collect();
    }

    for v_idx in 0..job.variants_requested {
        if !job_still_active_for_tab(&state, &tab, &job) {
            drop(lease);
            return;
        }
        if let Err(reason) = check_disk_still_matches(
            &src_dir,
            &out_dir,
            &job,
            expected_cb_sha.as_deref(),
            Some(&expected_layer_ids),
        ) {
            drop(lease);
            job.mark_stale(reason);
            return;
        }

        let t_var = Instant::now();
        let mut running_full = work_canvas_rgb.clone();
        let mut agg_metrics: Option<R035Metrics> = None;
        let mut total_outside_a = 0usize;
        let n_clusters = clusters.len();

        for (cl_idx, cl) in clusters.iter().enumerate() {
            if !job_still_active_for_tab(&state, &tab, &job) {
                drop(lease);
                return;
            }
            let params = ComfyInpaintParams {
                profile_id: artist_opts.profile_id.clone(),
                checkpoint: artist_opts.checkpoint.clone(),
                positive_prompt: cl.pos_prompt.clone(),
                negative_prompt: cl.neg_prompt.clone(),
                steps: artist_opts.steps,
                cfg: effective_cfg,
                denoise: effective_denoise,
                seed: effective_base_seed
                    .wrapping_add(v_idx as u64)
                    .wrapping_add((cl_idx as u64).wrapping_mul(10_007)),
                sampler_name: "euler_ancestral".into(),
                scheduler: "normal".into(),
                feather_px: job.feather_px as u32,
            };
            if let Err(e) = params.validate() {
                drop(lease);
                mark_failed(e);
                return;
            }
            let params_hash = hex::encode(Sha256::digest(
                serde_json::to_vec(&params).unwrap_or_default(),
            ));

            // Persist durable FULL-sync intent BEFORE /prompt (MA-14.3)
            let op_key = if n_clusters == 1 {
                format!("artist_{}_{}", job.id, v_idx)
            } else {
                format!("artist_{}_{}_c{}", job.id, v_idx, cl_idx)
            };
            let intent_rec = match state.db.operations.begin_comfy_intent(&ComfyIntentInput {
                operation_key: op_key,
                params_hash,
                endpoint: ep_key.clone(),
                profile_id: params.profile_id.clone(),
                targeted_interrupt_supported: targeted_supported,
            }) {
                Ok((rec, _)) => rec,
                Err(e) => {
                    drop(lease);
                    mark_failed(format!("Сбой FULL-журнала ComfyUI: {e}"));
                    return;
                }
            };
            let intent_id = intent_rec.id;

            let out_prefix = format!("miko_art_out_{}", &intent_id[..16]);
            let graph = match build_sdxl_inpaint_graph_full(
                &params,
                &cl.uploaded_in,
                &cl.uploaded_mask,
                &out_prefix,
                &graph_opts,
            ) {
                Ok(g) => g,
                Err(e) => {
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Failed,
                        None,
                        Some(targeted_supported),
                        None,
                        Some(&e),
                    );
                    drop(lease);
                    mark_failed(e);
                    return;
                }
            };
            if let Err(e) = validate_comfy_graph(&graph, &probe.checkpoints) {
                let _ = state.db.operations.update_comfy_stage(
                    &intent_id,
                    ComfyIntentStage::Failed,
                    None,
                    Some(targeted_supported),
                    None,
                    Some(&e),
                );
                drop(lease);
                mark_failed(e);
                return;
            }

            let client_uuid = format!("miko_art_{intent_id}");
            let mut ws_opt = client.connect_ws(&client_uuid).await.ok();
            let _ = state.db.operations.update_comfy_stage(
                &intent_id,
                ComfyIntentStage::Submitting,
                None,
                Some(targeted_supported),
                None,
                None,
            );
            let local_uuid = hex32_to_uuid_v4(&intent_id);
            let prompt_id = match client
                .submit_prompt_once(&graph, &client_uuid, &local_uuid)
                .await
            {
                SubmitPromptOutcome::Accepted { prompt_id } => prompt_id,
                SubmitPromptOutcome::Rejected { detail } => {
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Failed,
                        None,
                        Some(targeted_supported),
                        None,
                        Some(&detail),
                    );
                    drop(lease);
                    mark_failed(detail);
                    return;
                }
                SubmitPromptOutcome::AmbiguousLost { detail } => {
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Unknown,
                        None,
                        Some(targeted_supported),
                        None,
                        Some(&detail),
                    );
                    drop(lease);
                    mark_failed(detail);
                    return;
                }
            };

            let _ = state.db.operations.update_comfy_stage(
                &intent_id,
                ComfyIntentStage::Submitted,
                Some(&prompt_id),
                Some(targeted_supported),
                None,
                None,
            );

            let mut hist_entry = None;
            let mut interrupt_sent = false;
            let mut discard_only = false;
            let mut poll_errors = 0u32;
            for tick in 0..ARTIST_POLL_TICKS {
                if job.cancel_flag.load(Ordering::Acquire) && !interrupt_sent && !discard_only {
                    if let Ok(q) = client.get_queue().await {
                        if q.contains_pending(&prompt_id)
                            && client.delete_own_pending_prompt(&prompt_id).await.is_ok()
                        {
                            let _ = state.db.operations.update_comfy_stage(
                                &intent_id,
                                ComfyIntentStage::Cancelled,
                                Some(&prompt_id),
                                None,
                                None,
                                Some("Снято из очереди ComfyUI"),
                            );
                            drop(lease);
                            return;
                        } else if q.contains_running(&prompt_id) && targeted_supported {
                            let _ = client.send_targeted_interrupt(&prompt_id).await;
                            interrupt_sent = true;
                            discard_only = true;
                        } else {
                            discard_only = true;
                        }
                    } else {
                        discard_only = true;
                    }
                }
                let mut should_poll_history = ws_opt.is_none() || discard_only || interrupt_sent || (tick % 10 == 9);
                if let Some(ref mut ws) = ws_opt {
                    match ws.next_event(Duration::from_millis(160)).await {
                        Ok(Some(ComfyWsEvent::ExecutionInterrupted { prompt_id: pid }))
                            if pid == prompt_id =>
                        {
                            let _ = state.db.operations.update_comfy_stage(
                                &intent_id,
                                ComfyIntentStage::Cancelled,
                                Some(&prompt_id),
                                None,
                                None,
                                Some("Прервано адресно в ComfyUI"),
                            );
                            drop(lease);
                            return;
                        }
                        Ok(Some(ComfyWsEvent::ExecutionError {
                            prompt_id: pid,
                            message,
                        })) if pid == prompt_id => {
                            let _ = state.db.operations.update_comfy_stage(
                                &intent_id,
                                ComfyIntentStage::Failed,
                                Some(&prompt_id),
                                None,
                                None,
                                Some(&message),
                            );
                            drop(lease);
                            mark_failed(message);
                            return;
                        }
                        Ok(Some(ComfyWsEvent::Executing { node: None, prompt_id: ref pid }))
                            if pid.as_deref().is_none() || pid.as_deref() == Some(prompt_id.as_str()) =>
                        {
                            should_poll_history = true;
                        }
                        Ok(Some(ComfyWsEvent::Executed)) => {
                            should_poll_history = true;
                        }
                        Err(_) => {
                            ws_opt = None;
                            should_poll_history = true;
                        }
                        _ => {}
                    }
                } else {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                if !should_poll_history {
                    continue;
                }
                match client.get_history(&prompt_id).await {
                    Ok(Some(h)) => {
                        hist_entry = Some(h);
                        break;
                    }
                    Ok(None) => {
                        poll_errors = 0;
                        if (discard_only || interrupt_sent)
                            && client.get_queue().await.is_ok_and(|q| {
                                !q.contains_running(&prompt_id) && !q.contains_pending(&prompt_id)
                            })
                        {
                            let _ = state.db.operations.update_comfy_stage(
                                &intent_id,
                                ComfyIntentStage::Cancelled,
                                Some(&prompt_id),
                                None,
                                None,
                                Some("Отменено пользователем"),
                            );
                            drop(lease);
                            return;
                        }
                    }
                    Err(e) => {
                        poll_errors += 1;
                        if poll_errors >= 3 {
                            let msg = format!(
                                "Потеряна связь с ComfyUI после prompt_id={prompt_id} ({e}); требуется сверка (X06)"
                            );
                            let _ = state.db.operations.update_comfy_stage(
                                &intent_id,
                                ComfyIntentStage::Unknown,
                                Some(&prompt_id),
                                None,
                                None,
                                Some(&msg),
                            );
                            drop(lease);
                            mark_failed(msg);
                            return;
                        }
                    }
                }
            }

            if discard_only || job.cancel_flag.load(Ordering::Acquire) {
                let _ = state.db.operations.update_comfy_stage(
                    &intent_id,
                    ComfyIntentStage::Cancelled,
                    Some(&prompt_id),
                    None,
                    None,
                    Some("Отменено: результат отброшен"),
                );
                drop(lease);
                return;
            }
            let Some(hist) = hist_entry else {
                let msg = "Таймаут ожидания генерации Artist в ComfyUI".to_string();
                let _ = state.db.operations.update_comfy_stage(
                    &intent_id,
                    ComfyIntentStage::Unknown,
                    Some(&prompt_id),
                    None,
                    None,
                    Some(&msg),
                );
                drop(lease);
                mark_failed(msg);
                return;
            };

            if let Some(err_msg) = extract_comfy_history_error(&hist, &artist_opts.checkpoint) {
                let _ = state.db.operations.update_comfy_stage(
                    &intent_id,
                    ComfyIntentStage::Failed,
                    Some(&prompt_id),
                    None,
                    None,
                    Some(&err_msg),
                );
                drop(lease);
                mark_failed(err_msg);
                return;
            }

            let img_meta = &hist["outputs"][EXPECTED_OUTPUT_NODE_ID]["images"][0];
            let out_fname = img_meta["filename"].as_str().unwrap_or("");
            let out_sub = img_meta["subfolder"].as_str().unwrap_or("");
            let out_type = img_meta["type"].as_str().unwrap_or("");
            if out_fname.is_empty() {
                let msg = format!(
                    "ComfyUI завершил задание для «{}» без выходного изображения (проверьте, что чекпоинт — SDXL / Illustrious / Pony со встроенным CLIP и VAE, и загляните в консоль ComfyUI)",
                    artist_opts.checkpoint
                );
                let _ = state.db.operations.update_comfy_stage(
                    &intent_id,
                    ComfyIntentStage::Failed,
                    Some(&prompt_id),
                    None,
                    None,
                    Some(&msg),
                );
                drop(lease);
                mark_failed(msg);
                return;
            }
            if !out_fname.starts_with(&out_prefix) {
                let msg =
                    format!("Подмена выхода ComfyUI (X18): '{out_fname}' != '{out_prefix}*'");
                let _ = state.db.operations.update_comfy_stage(
                    &intent_id,
                    ComfyIntentStage::Failed,
                    Some(&prompt_id),
                    None,
                    None,
                    Some(&msg),
                );
                drop(lease);
                mark_failed(msg);
                return;
            }
            let (exp_w, exp_h) = cl.prep.transform.expected_comfy_dims();
            let sanitized_rgb = match client
                .download_and_sanitize_output_rgb(out_fname, out_sub, out_type, exp_w, exp_h)
                .await
            {
                Ok(s) => s,
                Err(e) => {
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Failed,
                        Some(&prompt_id),
                        None,
                        None,
                        Some(&e),
                    );
                    drop(lease);
                    mark_failed(e);
                    return;
                }
            };

            let cl_sha = hex::encode(Sha256::digest(sanitized_rgb.as_raw()));
            let cl_mask_bg = cl.mask.clone();
            let cl_xform_bg = cl.prep.transform.clone();
            let feather_bg = job.feather_px as u32;
            let composed = match tokio::task::spawn_blocking(move || {
                compose_comfy_output(
                    &running_full,
                    &cl_mask_bg,
                    &cl_xform_bg,
                    &sanitized_rgb,
                    feather_bg,
                )
            })
            .await
            .map_err(|e| format!("Ошибка потока композиции ComfyUI: {e}"))
            .and_then(|r| r)
            {
                Ok(c) => c,
                Err(e) => {
                    let _ = state.db.operations.update_comfy_stage(
                        &intent_id,
                        ComfyIntentStage::Failed,
                        Some(&prompt_id),
                        None,
                        None,
                        Some(&e),
                    );
                    drop(lease);
                    mark_failed(e);
                    return;
                }
            };
            running_full = composed.composed_full;
            total_outside_a = total_outside_a.saturating_add(composed.changed_outside_a);
            match agg_metrics.as_mut() {
                None => agg_metrics = Some(composed.metrics),
                Some(acc) => {
                    acc.seam_ring_lum_diff =
                        acc.seam_ring_lum_diff.max(composed.metrics.seam_ring_lum_diff);
                    acc.seam_ring_grad_energy_diff = acc
                        .seam_ring_grad_energy_diff
                        .max(composed.metrics.seam_ring_grad_energy_diff);
                    acc.boundary_stroke_breaks = acc
                        .boundary_stroke_breaks
                        .saturating_add(composed.metrics.boundary_stroke_breaks);
                    acc.boundary_endpoints_total = acc
                        .boundary_endpoints_total
                        .saturating_add(composed.metrics.boundary_endpoints_total);
                    acc.residual_ink_ratio =
                        acc.residual_ink_ratio.max(composed.metrics.residual_ink_ratio);
                    acc.changed_outside_a = total_outside_a;
                    acc.doubtful_result |= composed.metrics.doubtful_result;
                }
            }
            let _ = state.db.operations.update_comfy_stage(
                &intent_id,
                ComfyIntentStage::Done,
                Some(&prompt_id),
                None,
                Some(&cl_sha),
                Some(""),
            );
        }

        if is_monochrome_page {
            // RT-5.2: Strip stray VAE color tint and calibrate white-paper / black-ink anchors
            // strictly inside mask A (outside mask A remains 100% byte-identical!) BEFORE final R03.5 metrics.
            enforce_monochrome_inside_mask(&mut running_full, &work_canvas_rgb, &mask_full);
            let mut cal_ctx = vec![0u8; acw * ach * 3];
            for y in 0..ach {
                for x in 0..acw {
                    let p = running_full.get_pixel((rx0 + x) as u32, (ry0 + y) as u32);
                    let o = (y * acw + x) * 3;
                    cal_ctx[o] = p[0];
                    cal_ctx[o + 1] = p[1];
                    cal_ctx[o + 2] = p[2];
                }
            }
            agg_metrics = Some(compute_r035_metrics(
                &cal_ctx,
                &ctx_mask,
                acw,
                ach,
                total_outside_a,
                &art_analysis,
            ));
        }

        // Extract exact tight `visible_rect` RGB patch for unified RedrawVariantRecord
        let mut patch_rgb = vec![0u8; rw * rh * 3];
        for ly in 0..rh {
            for lx in 0..rw {
                let p = running_full
                    .get_pixel(rect[0] as u32 + lx as u32, rect[1] as u32 + ly as u32);
                let o = (ly * rw + lx) * 3;
                patch_rgb[o] = p[0];
                patch_rgb[o + 1] = p[1];
                patch_rgb[o + 2] = p[2];
            }
        }
        let elapsed_ms = t_var.elapsed().as_millis();
        let metrics = agg_metrics.unwrap_or(R035Metrics {
            art_class: art_analysis.art_class,
            changed_outside_a: total_outside_a,
            seam_ring_lum_diff: 0.0,
            seam_ring_grad_energy_diff: 0.0,
            line_continuity_score: None,
            boundary_stroke_breaks: 0,
            boundary_endpoints_total: 0,
            texture_period_px: None,
            texture_phase_match: None,
            residual_ink_ratio: 0.0,
            doubtful_result: false,
            doubtful_reason: None,
        });

        let mem_after = miko_translator::gpu::sample();
        if let (Some(b), Some(a)) = (mem_before.free_mib, mem_after.free_mib) {
            let prev_warm = state
                .ai_sessions
                .comfy
                .warm_resident_vram(&ep_key, &artist_opts.checkpoint);
            let resident = prev_warm.max(b.saturating_sub(a));
            if resident > 0 {
                state.ai_sessions.comfy.record_warm_checkpoint(
                    &ep_key,
                    &artist_opts.checkpoint,
                    resident,
                );
            }
        }

        let (first_exp_w, first_exp_h) = clusters[0].prep.transform.expected_comfy_dims();
        let xform = RedrawTransform {
            page_width: pw,
            page_height: ph,
            visible_rect: rect,
            context_rect: clusters[0].prep.transform.crop_rect.map(|v| v as i32),
            padding: [
                clusters[0].prep.transform.pad_left as i32,
                clusters[0].prep.transform.pad_top as i32,
                clusters[0].prep.transform.pad_right as i32,
                clusters[0].prep.transform.pad_bottom as i32,
            ],
            scale_x: f64::from(first_exp_w) / f64::from(clusters[0].prep.transform.padded_w),
            scale_y: f64::from(first_exp_h) / f64::from(clusters[0].prep.transform.padded_h),
        };
        let profile_key = format!("{}:{}", artist_opts.profile_id, artist_opts.checkpoint);
        let _ = record_profile_observation_with_key(
            &state.base_dir,
            art_analysis.art_class.as_str(),
            "artist",
            &profile_key,
            &metrics,
            elapsed_ms,
            &format!("ComfyUI({})", ep_key),
            None,
        );

        log_redraw_line(
            &state,
            &format!(
                "[Redraw/ComfyUI] VARIANT job={} v={} seed={} clusters={} ms={} seam_lum={:.2} grad={:.2} breaks={}/{} doubtful={} outside_a={} ep={}",
                job.id,
                v_idx + 1,
                effective_base_seed.wrapping_add(v_idx as u64),
                n_clusters,
                elapsed_ms,
                metrics.seam_ring_lum_diff,
                metrics.seam_ring_grad_energy_diff,
                metrics.boundary_stroke_breaks,
                metrics.boundary_endpoints_total,
                metrics.doubtful_result,
                total_outside_a,
                if fooocus_used {
                    format!("{}+Fooocus", artist_opts.checkpoint)
                } else {
                    artist_opts.checkpoint.clone()
                }
            ),
        );

        let rec = RedrawVariantRecord {
            variant_id: format!("v{}", v_idx + 1),
            index: v_idx,
            rect,
            patch_rgb,
            mask_a: preview.mask_a.clone(),
            mask_a_nonzero: preview.nonzero_a,
            mask_g_nonzero: total_g_px,
            executor: RedrawExecutor::ArtistComfyUi,
            executor_ep: if fooocus_used {
                format!("ComfyUI({})/{} + Fooocus", ep_key, artist_opts.checkpoint)
            } else {
                format!("ComfyUI({})/{}", ep_key, artist_opts.checkpoint)
            },
            resolved_method: "artist".into(),
            fallback_reason: None,
            transform: xform,
            effective_context_pad_px: 64,
            effective_generator_dilate_px: clusters[0].prep.generator_dilate_px,
            effective_feather_px: job.feather_px,
            changed_outside_a: total_outside_a,
            art_analysis: art_analysis.clone(),
            auto_decision: None,
            metrics,
            speculative_reconstruction: job.speculative_confirmed,
            speculative_label: job
                .speculative_confirmed
                .then(|| "Предположительная дорисовка".to_string()),
            elapsed_ms,
        };

        if let Ok(mut g) = job.inner.lock() {
            if matches!(g.phase, RedrawJobPhase::Cancelled | RedrawJobPhase::Stale) {
                drop(lease);
                return;
            }
            g.variants.push(rec);
        }
    }

    // Release DeviceLease immediately after sequential batch — ZERO GPU held during user choice!
    drop(lease);

    if let Ok(mut g) = job.inner.lock() {
        if g.phase == RedrawJobPhase::Running {
            g.phase = RedrawJobPhase::Done;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. POST /ai/redraw/benchmark (MA-15.2 R03.5 comparison Fast vs Smart vs Artist)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BenchmarkRequest {
    conversation_id: String,
    page: String,
    expected_revision: u64,
    #[serde(default)]
    expand_px: u8,
    #[serde(default = "default_feather_2")]
    feather_px: u8,
    #[serde(default)]
    requested_rect: Option<[i32; 4]>,
    #[serde(default)]
    strokes: Vec<RedrawStrokeInput>,
    #[serde(default)]
    explicit_mask_rect: Option<[i32; 4]>,
    #[serde(default)]
    explicit_mask_b64: Option<String>,
    /// Methods to compare on the exact same mask & scale (default: fast_auto, fast_cv, smart_remove_text, smart_restore_bg, smart_continue_lines).
    #[serde(default)]
    methods: Vec<RedrawMethod>,
    /// Optional Artist prompt when `artist` is included.
    #[serde(default)]
    artist_prompt: Option<String>,
    /// Optional legacy field kept for backward-compatible JSON parsing (Rule 26).
    #[serde(default, rename = "consent_comfyui_disclosure")]
    _consent_comfyui_disclosure: bool,
    /// Optional rejection threshold: mark profile `rejected_inferior` if seam_lum_diff exceeds best by > 12.0 or doubtful.
    #[serde(default = "default_true")]
    auto_reject_inferior: bool,
}

fn default_feather_2() -> u8 {
    2
}

#[derive(Serialize)]
struct BenchmarkRow {
    method: String,
    model_profile_key: String,
    status: String, // "measured" | "no_data" | "unavailable" | "error"
    executor: Option<String>,
    elapsed_ms: Option<u128>,
    metrics: Option<R035Metrics>,
    composite_score: Option<f64>,
    rejected_inferior: bool,
    note: String,
}

fn score_r035(m: &R035Metrics) -> f64 {
    if m.changed_outside_a > 0 {
        return -1000.0;
    }
    let line_bonus = m.line_continuity_score.unwrap_or(0.5) as f64 * 35.0;
    let tex_bonus = m.texture_phase_match.unwrap_or(0.5) as f64 * 20.0;
    let seam_penalty =
        (m.seam_ring_lum_diff as f64) * 1.1 + (m.seam_ring_grad_energy_diff as f64) * 0.8;
    let break_penalty = (m.boundary_stroke_breaks as f64) * 8.0;
    let ink_penalty = (m.residual_ink_ratio as f64) * 25.0;
    let doubt_penalty = if m.doubtful_result { 25.0 } else { 0.0 };
    100.0 + line_bonus + tex_bonus - seam_penalty - break_penalty - ink_penalty - doubt_penalty
}

/// `POST /ai/redraw/benchmark` — runs an apples-to-apples R03.5 comparison on the exact same
/// page, revision, mask `A`, and scale across Fast, Smart, and (optionally) Artist profiles,
/// updates `.miko/redraw_profiles.json` per `(art_class, method, model_profile_key)`, rejects
/// clearly inferior profiles from Auto, and reports honest "нет данных" for missing engines.
pub(crate) async fn benchmark(
    State(state): State<Arc<AppState>>,
    h: HeaderMap,
    body: Bytes,
) -> ActionResult<Response> {
    if !state.layers_editor_enabled() {
        return Err(ActionError::msg(
            StatusCode::SERVICE_UNAVAILABLE,
            "Редактор слоёв отключён (--no-ai-layers)",
        ));
    }
    let req: BenchmarkRequest = parse_strict_body(&body)?;
    let page_name = safe_page_key(&req.page)?.to_string();
    let scope = resolve_scope(&state, &h, &req.conversation_id)?;
    ensure_page_in_scope(&scope, &page_name)?;
    let (src_p, _dest_p, page_val, source_sha256) = validate_live_page_state(
        &scope.src_dir,
        &scope.out_dir,
        &page_name,
        req.expected_revision,
    )?;
    let (pw, ph) = check_image_bounds(&src_p)?;
    let mask_input = validate_mask_input(
        &req.strokes,
        req.explicit_mask_rect,
        req.explicit_mask_b64.as_deref(),
    )?;
    let preview = preview_redraw_mask_a(pw, ph, &mask_input, req.expand_px, req.requested_rect)
        .map_err(|e| ActionError::msg(StatusCode::BAD_REQUEST, e.to_string()))?;

    let methods = if req.methods.is_empty() {
        vec![
            RedrawMethod::FastAuto,
            RedrawMethod::FastCv,
            RedrawMethod::SmartRemoveText,
            RedrawMethod::SmartRestoreBg,
            RedrawMethod::SmartContinueLines,
            RedrawMethod::Artist,
        ]
    } else {
        req.methods.clone()
    };
    if methods.iter().any(|m| m.is_restricted_occluded()) {
        return Err(ActionError::msg(
            StatusCode::BAD_REQUEST,
            "Сравнительный прогон не запускает реконструкцию полос/мозаики 18+ (D05)",
        ));
    }

    let (lama_avail, lama_ep) = detect_lama_capability(&state);
    let saved_profiles = load_verified_profiles(&state.base_dir);
    let sd = scope.src_dir.clone();
    let od = scope.out_dir.clone();
    let pg = page_name.clone();
    let lang = scope.lang.clone();
    let st_b = state.clone();

    // Prepare work canvas in memory (0 disk writes!)
    let work_canvas = tokio::task::spawn_blocking(move || {
        let src_p = sd.join(&pg);
        let orig = image::open(&src_p)
            .map_err(|e| format!("Не открыть страницу: {e}"))?
            .to_rgb8();
        let blocks: Vec<TextBlock> = page_val
            .get("blocks")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
            .unwrap_or_default();
        let (_, _, sfx_excl) = if page_val.is_object() {
            parse_page_layer_meta(&page_val)?
        } else {
            (None, Vec::new(), Vec::new())
        };
        let clean_opts = CleanOptions {
            sfx_exclusions: sfx_excl,
            ..Default::default()
        };
        let _ = lang;
        let prep = prepare_page_canvas(
            &st_b,
            "Benchmark · подготовка основы",
            Some(&src_p),
            Some(&od),
            page_val.is_object().then_some(&page_val),
            &orig,
            &blocks,
            clean_opts,
        )?;
        Ok::<_, String>((*prep.canvas).clone())
    })
    .await
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ActionError::msg(StatusCode::INTERNAL_SERVER_ERROR, e))?;
    let work_canvas_sha = compute_rgb_pixels_sha256(work_canvas.as_raw(), pw, ph);

    let mut rows: Vec<BenchmarkRow> = Vec::new();
    let mut detected_art_class: Option<ArtClass> = None;

    for m in &methods {
        if m.is_smart() && !state.smart_redraw_enabled() {
            rows.push(BenchmarkRow {
                method: m.as_str().into(),
                model_profile_key: "smart_disabled".into(),
                status: "unavailable".into(),
                executor: None,
                elapsed_ms: None,
                metrics: None,
                composite_score: None,
                rejected_inferior: false,
                note: "нет данных: режимы Smart отключены (--no-ai-smart)".into(),
            });
            continue;
        }
        if *m == RedrawMethod::FastLama && !lama_avail {
            rows.push(BenchmarkRow {
                method: m.as_str().into(),
                model_profile_key: "anime_lama".into(),
                status: "no_data".into(),
                executor: None,
                elapsed_ms: None,
                metrics: None,
                composite_score: None,
                rejected_inferior: false,
                note: "нет данных: модель anime_lama.onnx не установлена".into(),
            });
            continue;
        }
        if m.is_artist() {
            let (art_ok, art_reason, ckpt, ep_label) = artist_availability(&state);
            if !art_ok {
                rows.push(BenchmarkRow {
                    method: "artist".into(),
                    model_profile_key: format!("{PROFILE_SDXL_INPAINT_V1}:{ckpt}"),
                    status: "no_data".into(),
                    executor: None,
                    elapsed_ms: None,
                    metrics: None,
                    composite_score: None,
                    rejected_inferior: false,
                    note: format!(
                        "нет данных: {}",
                        art_reason.unwrap_or_else(|| "ComfyUI недоступен".into())
                    ),
                });
                continue;
            }
            // Measure Artist via pinned ComfyUI graph under DeviceLease!
            let (_, host, port, _, prof_id) = read_comfy_cfg(&state);
            let mut mask_full = GrayImage::new(pw, ph);
            let [rx0, ry0, rx1, ry1] = preview.visible_rect;
            let rw = (rx1 - rx0).max(1) as usize;
            let rh = (ry1 - ry0).max(1) as usize;
            for ly in 0..rh {
                for lx in 0..rw {
                    if preview.mask_a[ly * rw + lx] > 0 {
                        mask_full.put_pixel(
                            rx0 as u32 + lx as u32,
                            ry0 as u32 + ly as u32,
                            Luma([255]),
                        );
                    }
                }
            }
            let prep_c = match prepare_comfy_inputs(&work_canvas, &mask_full, req.feather_px as u32)
            {
                Ok(p) => p,
                Err(e) => {
                    rows.push(BenchmarkRow {
                        method: "artist".into(),
                        model_profile_key: format!("{prof_id}:{ckpt}"),
                        status: "error".into(),
                        executor: None,
                        elapsed_ms: None,
                        metrics: None,
                        composite_score: None,
                        rejected_inferior: false,
                        note: e,
                    });
                    continue;
                }
            };
            let ep = match resolve_loopback_endpoint(&host, port).await {
                Ok(ep) => ep,
                Err(e) => {
                    rows.push(BenchmarkRow {
                        method: "artist".into(),
                        model_profile_key: format!("{prof_id}:{ckpt}"),
                        status: "error".into(),
                        executor: None,
                        elapsed_ms: None,
                        metrics: None,
                        composite_score: None,
                        rejected_inferior: false,
                        note: e,
                    });
                    continue;
                }
            };
            let client = match ComfyClient::new(ep) {
                Ok(c) => c,
                Err(e) => {
                    rows.push(BenchmarkRow {
                        method: "artist".into(),
                        model_profile_key: format!("{prof_id}:{ckpt}"),
                        status: "error".into(),
                        executor: None,
                        elapsed_ms: None,
                        metrics: None,
                        composite_score: None,
                        rejected_inferior: false,
                        note: e,
                    });
                    continue;
                }
            };
            let lease = state
                .translator
                .llamacpp()
                .acquire_device("Сравнение Artist (ComfyUI)")
                .await;
            if let Err(e) = lease.check_ready() {
                drop(lease);
                rows.push(BenchmarkRow {
                    method: "artist".into(),
                    model_profile_key: format!("{prof_id}:{ckpt}"),
                    status: "unavailable".into(),
                    executor: None,
                    elapsed_ms: None,
                    metrics: None,
                    composite_score: None,
                    rejected_inferior: false,
                    note: e,
                });
                continue;
            }
            let probe = client
                .probe(REQUIRED_GRAPH_NODES, FORBIDDEN_NETWORK_NODES)
                .await;
            if !probe.reachable || !probe.compatible_for_sdxl_inpaint {
                drop(lease);
                rows.push(BenchmarkRow {
                    method: "artist".into(),
                    model_profile_key: format!("{prof_id}:{ckpt}"),
                    status: "no_data".into(),
                    executor: None,
                    elapsed_ms: None,
                    metrics: None,
                    composite_score: None,
                    rejected_inferior: false,
                    note: "нет данных: ComfyUI недоступен или несовместим".into(),
                });
                continue;
            }
            let t0 = Instant::now();
            let bid =
                super::chat::id().unwrap_or_else(|_| "0123456789abcdef0123456789abcdef".into());
            let uuid = hex32_to_uuid_v4(&bid);
            let out_pref = format!("miko_bench_{}", &bid[..12]);
            let params = ComfyInpaintParams {
                profile_id: prof_id.clone(),
                checkpoint: ckpt.clone(),
                positive_prompt: req
                    .artist_prompt
                    .clone()
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or_else(|| ComfyInpaintParams::default().positive_prompt),
                steps: 12,
                seed: 777,
                feather_px: req.feather_px as u32,
                ..Default::default()
            };
            let run_res = async {
                let up_in = client
                    .upload_image(&format!("miko_bin_{}.png", &bid[..12]), prep_c.crop_rgb_png)
                    .await?;
                let up_m = client
                    .upload_image(
                        &format!("miko_bm_{}.png", &bid[..12]),
                        prep_c.comfy_mask_rgba_png,
                    )
                    .await?;
                let bench_opts = graph_opts_from_probe(&probe);
                let graph = build_sdxl_inpaint_graph_full(
                    &params,
                    &up_in,
                    &up_m,
                    &out_pref,
                    &bench_opts,
                )?;
                validate_comfy_graph(&graph, &probe.checkpoints)?;
                let pid = match client
                    .submit_prompt_once(&graph, &format!("miko_b_{}", &bid[..12]), &uuid)
                    .await
                {
                    SubmitPromptOutcome::Accepted { prompt_id } => prompt_id,
                    SubmitPromptOutcome::Rejected { detail }
                    | SubmitPromptOutcome::AmbiguousLost { detail } => return Err(detail),
                };
                let (exp_w, exp_h) = prep_c.transform.expected_comfy_dims();
                for _ in 0..450 {
                    if let Ok(Some(h)) = client.get_history(&pid).await {
                        if let Some(err_msg) = extract_comfy_history_error(&h, &ckpt) {
                            return Err(err_msg);
                        }
                        let im = &h["outputs"][EXPECTED_OUTPUT_NODE_ID]["images"][0];
                        let fname = im["filename"].as_str().unwrap_or("");
                        if fname.is_empty() {
                            return Err("ComfyUI завершил бенчмарк без выходного изображения".into());
                        }
                        let san = client
                            .download_and_sanitize_output(
                                fname,
                                im["subfolder"].as_str().unwrap_or(""),
                                im["type"].as_str().unwrap_or(""),
                                exp_w,
                                exp_h,
                            )
                            .await?;
                        return compose_comfy_output(
                            &work_canvas,
                            &mask_full,
                            &prep_c.transform,
                            &san.rgb,
                            req.feather_px as u32,
                        );
                    }
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                Err("Таймаут бенчмарка Artist".into())
            }
            .await;
            drop(lease);
            match run_res {
                Ok(comp) => {
                    let ms = t0.elapsed().as_millis();
                    let sc = score_r035(&comp.metrics);
                    detected_art_class.get_or_insert(comp.metrics.art_class);
                    let pk = format!("{prof_id}:{ckpt}");
                    let _ = record_profile_observation_with_key(
                        &state.base_dir,
                        comp.metrics.art_class.as_str(),
                        "artist",
                        &pk,
                        &comp.metrics,
                        ms,
                        &format!("ComfyUI({ep_label})"),
                        None,
                    );
                    rows.push(BenchmarkRow {
                        method: "artist".into(),
                        model_profile_key: pk,
                        status: "measured".into(),
                        executor: Some("artist_comfyui".into()),
                        elapsed_ms: Some(ms),
                        metrics: Some(comp.metrics),
                        composite_score: Some((sc * 100.0).round() / 100.0),
                        rejected_inferior: false,
                        note: "Замер выполнен на локальном ComfyUI".into(),
                    });
                }
                Err(e) => {
                    rows.push(BenchmarkRow {
                        method: "artist".into(),
                        model_profile_key: format!("{prof_id}:{ckpt}"),
                        status: "error".into(),
                        executor: None,
                        elapsed_ms: None,
                        metrics: None,
                        composite_score: None,
                        rejected_inferior: false,
                        note: e,
                    });
                }
            }
            continue;
        }

        // Local Fast / Smart methods
        let t0 = Instant::now();
        let wc = work_canvas.clone();
        let mi = mask_input.clone();
        let method_c = *m;
        let exp = req.expand_px;
        let fe = req.feather_px;
        let rrect = req.requested_rect;
        let sp = saved_profiles.clone();
        let needs_lama = matches!(
            method_c,
            RedrawMethod::FastAuto
                | RedrawMethod::FastLama
                | RedrawMethod::SmartRemoveText
                | RedrawMethod::SmartAuto
        ) && lama_avail;

        let req_item = RedrawCandidateRequest {
            page: page_name.clone(),
            page_revision: req.expected_revision,
            base_pixels_sha256: work_canvas_sha.clone(),
            requested_rect: rrect,
            mask_version: 1,
            mask: mi,
            expand_px: exp,
            context_pad_px: 64,
            generator_dilate_px: 4,
            feather_px: fe,
            method: method_c,
            variant_index: 0,
            shrink_cuda_arena: false,
            verified_profiles: sp,
            speculative_confirmed: false,
        };
        let local_res = if needs_lama {
            let st_l = state.clone();
            tokio::task::spawn_blocking(move || {
                st_l.with_cleaner_engine("Benchmark R03.5", move |eng| {
                    eng.compute_redraw_candidate(&wc, &req_item)
                        .map_err(|e| e.to_string())
                })
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r)
        } else {
            let cache_dir = state.base_dir.join(".miko").join("clean_cache");
            tokio::task::spawn_blocking(move || {
                let mut eng = RustCleanerEngine::new_cv_only(cache_dir);
                eng.compute_redraw_candidate(&wc, &req_item)
                    .map_err(|e| e.to_string())
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|r| r)
        };

        match local_res {
            Ok(out) => {
                let ms = t0.elapsed().as_millis();
                let sc = score_r035(&out.metrics);
                detected_art_class.get_or_insert(out.art_analysis.art_class);
                let pk = out.executor.as_str().to_string();
                let _ = record_profile_observation_with_key(
                    &state.base_dir,
                    out.art_analysis.art_class.as_str(),
                    method_c.as_str(),
                    &pk,
                    &out.metrics,
                    ms,
                    &out.executor_ep,
                    None,
                );
                rows.push(BenchmarkRow {
                    method: method_c.as_str().into(),
                    model_profile_key: pk,
                    status: "measured".into(),
                    executor: Some(out.executor.as_str().into()),
                    elapsed_ms: Some(ms),
                    metrics: Some(out.metrics),
                    composite_score: Some((sc * 100.0).round() / 100.0),
                    rejected_inferior: false,
                    note: format!(
                        "Исполнитель: {}",
                        lama_ep
                            .as_deref()
                            .filter(|_| out.executor == RedrawExecutor::AnimeLama)
                            .unwrap_or(&out.executor_ep)
                    ),
                });
            }
            Err(e) => {
                rows.push(BenchmarkRow {
                    method: method_c.as_str().into(),
                    model_profile_key: method_c.as_str().into(),
                    status: "error".into(),
                    executor: None,
                    elapsed_ms: None,
                    metrics: None,
                    composite_score: None,
                    rejected_inferior: false,
                    note: e,
                });
            }
        }
    }

    // Determine winner by class & optionally reject clearly inferior profiles (MA-15.2)
    let best_idx = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| {
            r.status == "measured"
                && r.metrics
                    .as_ref()
                    .is_some_and(|m| m.changed_outside_a == 0 && !m.doubtful_result)
        })
        .max_by(|(_, a), (_, b)| {
            a.composite_score
                .unwrap_or(-999.0)
                .total_cmp(&b.composite_score.unwrap_or(-999.0))
        })
        .map(|(i, _)| i);

    let best_score = best_idx.and_then(|i| rows[i].composite_score);
    let art_class_str = detected_art_class.map_or("unknown", |c| c.as_str());

    if req.auto_reject_inferior {
        if let Some(top_s) = best_score {
            for (idx, row) in rows.iter_mut().enumerate() {
                if row.status != "measured" || Some(idx) == best_idx {
                    continue;
                }
                let is_doubtful = row.metrics.as_ref().is_some_and(|m| m.doubtful_result);
                let gap = top_s - row.composite_score.unwrap_or(top_s);
                if is_doubtful || gap >= 18.0 {
                    row.rejected_inferior = true;
                    let reason = if is_doubtful {
                        "Отклонён для Авто: сомнительный шов/артефакт по R03.5".to_string()
                    } else {
                        format!(
                            "Отклонён для Авто как невыигрышный по R03.5 (отставание {gap:.1} баллов)"
                        )
                    };
                    row.note = reason.clone();
                    let _ = reject_inferior_profile(
                        &state.base_dir,
                        art_class_str,
                        &row.method,
                        &row.model_profile_key,
                        &reason,
                    );
                }
            }
        }
    }

    let winner = best_idx.map(|i| {
        json!({
            "method": rows[i].method,
            "model_profile_key": rows[i].model_profile_key,
            "composite_score": rows[i].composite_score,
            "verdict": format!("Подтверждённый лидер для класса «{}»: {}", art_class_str, rows[i].method),
        })
    });

    Ok(no_store_json(
        StatusCode::OK,
        json!({
            "status": "ok",
            "page": page_name,
            "expected_revision": req.expected_revision,
            "source_sha256": source_sha256,
            "art_class": art_class_str,
            "visible_rect": preview.visible_rect,
            "mask_a_nonzero": preview.nonzero_a,
            "results": rows,
            "winner": winner,
            "winner_verdict": best_idx
                .map(|i| format!("Победитель по R03.5: {}", rows[i].method))
                .unwrap_or_else(|| "преимущество не подтверждено".to_string()),
            "auto_uses_only_verified": true,
            "manual_override_allowed": true,
        }),
    ))
}

/// Detects whether unmasked surrounding artwork is black-and-white / monochrome manga.
pub(crate) fn detect_monochrome_context(ctx_rgb: &[u8], ctx_mask: &[u8]) -> bool {
    let mut total = 0usize;
    let mut low_sat = 0usize;
    for (i, &m) in ctx_mask.iter().enumerate() {
        if m > 0 {
            continue;
        }
        let o = i * 3;
        if o + 2 >= ctx_rgb.len() {
            break;
        }
        let r = ctx_rgb[o];
        let g = ctx_rgb[o + 1];
        let b = ctx_rgb[o + 2];
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        total += 1;
        if max_c.saturating_sub(min_c) <= 18 {
            low_sat += 1;
        }
    }
    total >= 32 && low_sat * 100 >= total * 92
}

/// Conditions positive & negative prompts for Illustrious/SDXL manga inpainting (adds quality tags,
/// anti-censor & anime negative tags, and enforces monochrome/greyscale style on B&W pages within 1000 bytes).
pub(crate) fn condition_artist_prompts(
    pos: &str,
    neg: &str,
    is_monochrome: bool,
    checkpoint: &str,
) -> (String, String) {
    let mut out_pos = pos.trim().to_string();
    let mut out_neg = neg.trim().to_string();
    let low_pos = out_pos.to_ascii_lowercase();
    let low_neg = out_neg.to_ascii_lowercase();
    let low_ckpt = checkpoint.to_ascii_lowercase();

    let is_illustrious_like = ["illustrious", "wai", "noob", "flanime", "anime", "pony"]
        .iter()
        .any(|kw| low_ckpt.contains(kw));
    if is_illustrious_like && !low_pos.contains("masterpiece") && !low_pos.contains("best quality") {
        let q = "masterpiece, best quality, amazing quality, ";
        if q.len() + out_pos.len() <= 940 {
            out_pos = format!("{q}{out_pos}");
        }
    }
    if is_monochrome && !low_pos.contains("monochrome") && !low_pos.contains("greyscale") {
        let prefix = "monochrome, greyscale, manga, ink lineart, ";
        if prefix.len() + out_pos.len() <= 960 {
            out_pos = format!("{prefix}{out_pos}");
        }
    }
    if !low_pos.contains("uncensored") {
        let suffix = ", uncensored";
        if out_pos.len() + suffix.len() <= 980 {
            out_pos.push_str(suffix);
        }
    }
    if !low_neg.contains("worst quality") {
        let extra = if out_neg.is_empty() {
            "bad quality, worst quality, worst detail, sketch, bad anatomy, deformed, ugly, blurry"
                .to_string()
        } else {
            ", bad quality, worst quality, worst detail, sketch, bad anatomy, deformed, ugly"
                .to_string()
        };
        if out_neg.len() + extra.len() <= 920 {
            out_neg.push_str(&extra);
        }
    }
    if !low_neg.contains("bar censor") && !low_neg.contains("censor") {
        let extra = if out_neg.is_empty() {
            "bar censor, black bar, white bar, mosaic censoring, censor".to_string()
        } else {
            ", bar censor, black bar, white bar, mosaic censoring, censor".to_string()
        };
        if out_neg.len() + extra.len() <= 960 {
            out_neg.push_str(&extra);
        }
    }
    if is_monochrome && !low_neg.contains("color") {
        let extra = ", color, colored, full color";
        if out_neg.len() + extra.len() <= 980 {
            out_neg.push_str(extra);
        }
    }
    (out_pos, out_neg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monochrome_detection_and_manga_prompt_conditioning() {
        let bw_rgb = vec![210u8; 64 * 3];
        let mask = vec![0u8; 64];
        assert!(detect_monochrome_context(&bw_rgb, &mask));

        let mut col_rgb = vec![0u8; 64 * 3];
        for i in 0..64 {
            col_rgb[i * 3] = 240;
            col_rgb[i * 3 + 1] = 120;
            col_rgb[i * 3 + 2] = 90;
        }
        assert!(!detect_monochrome_context(&col_rgb, &mask));

        let (p, n) = condition_artist_prompts(
            "hand, detailed anatomy",
            "blurry",
            true,
            "SDXL\\waiIllustriousSDXL_v170.safetensors",
        );
        assert!(p.contains("masterpiece, best quality"));
        assert!(p.contains("monochrome, greyscale, manga"));
        assert!(p.contains("uncensored"));
        assert!(n.contains("worst quality"));
        assert!(n.contains("bar censor"));
        assert!(n.contains("color, colored"));
    }
}
