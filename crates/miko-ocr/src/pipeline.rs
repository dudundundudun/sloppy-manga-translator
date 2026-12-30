use crate::detectors::{
    box_iou, fuse_detections, RtDetrDetector, YoloBubbleDetector, YoloSegDetector,
};
use crate::filter::{
    classify_filter_reason, classify_pre_filter_candidate, is_hallucinated_ocr_text,
    is_likely_sfx_text, is_oversized_unanchored_single_char_noise, is_punct_only,
    is_pure_sigh_text, sanitize_nar_stutter, should_skip_sfx_block, OcrCandidateKind,
    OcrPreFilterCandidate,
};
use crate::nar::{NarError, NarRecognizer};
use crate::preprocess::crop_with_padding;
use crate::reading_order::sort_detections_reading_order;
use crate::tight_ink::{
    compute_tight_ink_bbox, compute_tight_ink_bbox_masked, crop_bubble_for_ocr,
    find_enclosing_diagram_box, has_meaningful_ink, verify_closed_bubble_cavity,
};
use image::RgbImage;
use miko_core::{normalize_clean_bbox, TextBlock};
use miko_ort::{ExecutionProviderKind, OrtError};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PipelineError {
    #[error("Ошибка изображения: {0}")]
    Image(#[from] image::ImageError),
    #[error("Ошибка ONNX Runtime: {0}")]
    Ort(#[from] OrtError),
    #[error("Ошибка NAR-OCR: {0}")]
    Nar(#[from] NarError),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrOptions {
    pub detect_free_text: bool,
    pub text_filter_mode: String,
    pub min_text_length: usize,
    pub conf_threshold: f32,
    pub rtl: bool,
    #[serde(default)]
    pub skip_sfx: bool,
    #[serde(default)]
    pub skip_sighs: bool,
}

impl Default for OcrOptions {
    fn default() -> Self {
        Self {
            detect_free_text: false,
            text_filter_mode: "dialogue_only".to_string(),
            min_text_length: 1,
            conf_threshold: 0.35,
            rtl: true,
            skip_sfx: false,
            skip_sighs: false,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrTimings {
    pub detect_ms: u128,
    pub seg_ms: u128,
    pub ocr_ms: u128,
    pub total_ms: u128,
    pub ep: ExecutionProviderKind,
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrPageResult {
    pub width: u32,
    pub height: u32,
    pub blocks: Vec<TextBlock>,
    /// MA-12.1: Pre-filter candidates (large SFX / free text) separated before dialogue filters
    /// discard them, without altering `blocks`.
    #[serde(default)]
    pub candidates: Vec<OcrPreFilterCandidate>,
    pub timings: OcrTimings,
}

/// Converts OCR pre-filter candidates into shared `miko_core::RedrawCandidate` entries.
pub fn ocr_candidates_to_redraw(
    candidates: &[OcrPreFilterCandidate],
    page_w: u32,
    page_h: u32,
) -> Vec<miko_core::RedrawCandidate> {
    let mut out = Vec::with_capacity(candidates.len());
    for c in candidates {
        let x0 = c.bbox[0].clamp(0, page_w as i32) as u32;
        let y0 = c.bbox[1].clamp(0, page_h as i32) as u32;
        let x1 = c.bbox[2].clamp(x0 as i32, page_w as i32) as u32;
        let y1 = c.bbox[3].clamp(y0 as i32, page_h as i32) as u32;
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        let kind = match c.kind {
            OcrCandidateKind::LargeSfx => miko_core::RedrawCandidateKind::LargeSfx,
            OcrCandidateKind::FreeText => miko_core::RedrawCandidateKind::FreeText,
        };
        let rect = [x0, y0, x1, y1];
        out.push(miko_core::RedrawCandidate {
            id: miko_core::make_redraw_candidate_id(kind, &c.source, rect),
            kind,
            reason: c.reason.clone(),
            source: c.source.clone(),
            rect,
            state: miko_core::RedrawCandidateState::Proposed,
            confidence: c.confidence,
            ocr_text: (!c.ocr_text.is_empty()).then(|| c.ocr_text.clone()),
            requires_adult_manual_confirm: false,
            speculative_reconstruction: false,
            crosses_strip_seam: c.crosses_strip_seam,
            sfx_protect_suggested: c.sfx_protect_suggested,
            art_class_hint: None,
            seg_mask_b64: None,
        });
    }
    out
}

/// Pure deterministic MA-12.1 separation helper: splits raw recognized detections into
/// translatable dialogue blocks (unchanged rules) and pre-filter candidates (SFX / free text)
/// BEFORE filtering discards them.
pub fn separate_candidates_before_filter(
    items: &[(crate::detectors::BubbleDetection, String)],
    page_w: u32,
    page_h: u32,
    opts: &OcrOptions,
) -> (Vec<TextBlock>, Vec<OcrPreFilterCandidate>) {
    let mode_lc = opts.text_filter_mode.trim().to_ascii_lowercase();
    let mut blocks = Vec::new();
    let mut pre_candidates = Vec::new();

    for (det, recognized) in items {
        let trimmed = recognized.trim();
        if trimmed.is_empty() || is_punct_only(trimmed) {
            continue;
        }
        let seam = crate::strips::crosses_strip_seam(det.bbox, page_w, page_h);
        let mut dropped_reason: Option<&str> = None;

        if opts.skip_sfx
            && should_skip_sfx_block(
                trimmed,
                det.bbox,
                det.is_free_text,
                det.has_enclosing_frame,
                det.confidence,
            )
        {
            dropped_reason = Some("skip_sfx");
        } else if opts.skip_sighs && det.is_free_text && is_pure_sigh_text(trimmed) {
            dropped_reason = Some("skip_sighs");
        } else {
            let is_confirmed_bubble = !det.is_free_text
                && det.has_enclosing_frame
                && (det.confidence >= 0.42
                    || det.bubble_polygon.is_some()
                    || det.confirmed_by_two_detectors);
            if mode_lc == "dialogue_only"
                && !is_confirmed_bubble
                && det.bubble_polygon.is_none()
                && is_likely_sfx_text(trimmed)
            {
                dropped_reason = Some("dialogue_only_sfx");
            } else if let Some(fr) = classify_filter_reason(
                trimmed,
                det.is_free_text,
                &opts.text_filter_mode,
                opts.min_text_length,
                det.confidence,
                det.has_enclosing_frame,
            ) {
                dropped_reason = Some(if fr.code == "free_text" {
                    "free_text"
                } else {
                    "filtered"
                });
            }
        }

        if let Some(cand) = classify_pre_filter_candidate(
            trimmed,
            det.bbox,
            det.text_bbox,
            det.is_free_text,
            det.has_enclosing_frame,
            det.bubble_polygon.is_some(),
            det.confidence,
            dropped_reason,
            seam,
        ) {
            if !pre_candidates
                .iter()
                .any(|prev: &OcrPreFilterCandidate| box_iou(prev.bbox, cand.bbox) > 0.55)
            {
                pre_candidates.push(cand);
            }
        }

        if dropped_reason.is_some() {
            continue;
        }
        let mut blk = TextBlock {
            id: (blocks.len() + 1) as i64,
            bbox: det.bbox,
            clean_bbox: Some(det.bbox),
            text_bbox: det.text_bbox.or(Some(det.bbox)),
            bubble_polygon: det.bubble_polygon.clone(),
            confidence: det.confidence,
            original_text: trimmed.to_string(),
            is_free_text: det.is_free_text,
            ..Default::default()
        };
        normalize_clean_bbox(&mut blk);
        blocks.push(blk);
    }

    (blocks, pre_candidates)
}

/// Полный нативный GPU OCR-движок на Rust (`RT-DETR-v2 + YOLOv8m + YOLO26s-seg + manga-ocr-nar-small`).
pub struct RustOcrEngine {
    rtdetr: RtDetrDetector,
    yolo_bubble: Option<YoloBubbleDetector>,
    yolo_seg: Option<YoloSegDetector>,
    nar: NarRecognizer,
}

impl RustOcrEngine {
    pub fn load(base_dir: &Path, prefer_gpu: bool) -> Result<Self, PipelineError> {
        let onnx_dir = base_dir.join("models").join("onnx");
        let rtdetr = RtDetrDetector::load(&onnx_dir.join("rtdetr_v2_comic.onnx"), prefer_gpu)?;

        let yolo_path = onnx_dir.join("yolo_bubble_det.onnx");
        let yolo_bubble = if yolo_path.is_file() {
            Some(YoloBubbleDetector::load(&yolo_path, prefer_gpu)?)
        } else {
            None
        };

        let seg_path = onnx_dir.join("yolo26s_seg.onnx");
        let yolo_seg = if seg_path.is_file() {
            Some(YoloSegDetector::load(&seg_path, prefer_gpu)?)
        } else {
            None
        };

        let vocab_path = crate::languages::vocabulary_path(base_dir);
        let nar = NarRecognizer::load(
            &onnx_dir.join("manga_ocr_nar_small.onnx"),
            &vocab_path,
            prefer_gpu,
        )?;

        Ok(Self {
            rtdetr,
            yolo_bubble,
            yolo_seg,
            nar,
        })
    }

    pub fn process_image_path(
        &mut self,
        image_path: &Path,
        opts: &OcrOptions,
    ) -> Result<OcrPageResult, PipelineError> {
        let dyn_im = image::open(image_path)?;
        let rgb = dyn_im.to_rgb8();
        self.process_rgb_image(&rgb, opts)
    }

    pub fn process_rgb_image(
        &mut self,
        img: &RgbImage,
        opts: &OcrOptions,
    ) -> Result<OcrPageResult, PipelineError> {
        let t_total = Instant::now();
        let (w, h) = img.dimensions();

        let mut detect_ms = 0;
        let mut seg_ms = 0;
        let mut detections = crate::strips::Detections::default();
        let mode_lc = opts.text_filter_mode.trim().to_ascii_lowercase();
        let allow_free_pass = opts.detect_free_text
            || matches!(
                mode_lc.as_str(),
                "dialogue_only" | "bubbles_no_sighs" | "all"
            );
        let mut spare = crate::strips::Detections::default();
        for (top, end) in crate::strips::windows(w, h) {
            let crop;
            let img = if top == 0 && end == h {
                img
            } else {
                crop = image::imageops::crop_imm(img, 0, top, w, end - top).to_image();
                &crop
            };
            let t_det = Instant::now();
            let (rt0, rt1, rt2) = self.rtdetr.detect(img, opts.conf_threshold)?;
            let yolo_dets = if let Some(ref mut yb) = self.yolo_bubble {
                yb.detect(img, opts.conf_threshold)?
            } else {
                Vec::new()
            };
            detect_ms += t_det.elapsed().as_millis();

            let t_seg = Instant::now();
            let balloons = if let Some(ref mut seg) = self.yolo_seg {
                seg.detect_balloons(img, opts.conf_threshold)?
            } else {
                Vec::new()
            };
            seg_ms += t_seg.elapsed().as_millis();

            if allow_free_pass && !matches!(mode_lc.as_str(), "long_only" | "bubbles_only") {
                // Retain the detector's original crop before fusion, frame lookup and NMS.
                spare.append(
                    rt2.iter()
                        .filter(|d| d.confidence >= 0.75)
                        .cloned()
                        .collect(),
                    top,
                    end,
                    h,
                );
            }
            let mut fused = fuse_detections(
                rt0,
                rt1,
                rt2,
                yolo_dets,
                &balloons,
                opts.conf_threshold,
                allow_free_pass,
            );
            merge_split_column_strips(img, &balloons, &mut fused);

            detections.append(fused, top, end, h);
        }
        let mut fused = detections.finish();
        sort_detections_reading_order(&mut fused, opts.rtl);

        let t_ocr = Instant::now();
        let existing_bubble_boxes: Vec<[i32; 4]> = fused
            .iter()
            .filter(|d| !d.is_free_text)
            .map(|d| d.bbox)
            .collect();
        let mut blocks: Vec<TextBlock> = Vec::new();
        let mut pre_filter_candidates: Vec<OcrPreFilterCandidate> = Vec::new();
        let mut candidates = spare.finish();
        sort_detections_reading_order(&mut candidates, opts.rtl);
        let mut ordered = fused.clone();
        let mut push_pre_candidate = |cand: OcrPreFilterCandidate| {
            if !pre_filter_candidates
                .iter()
                .any(|prev| box_iou(prev.bbox, cand.bbox) > 0.55)
            {
                pre_filter_candidates.push(cand);
            }
        };
        for mut det in fused {
            // Если YOLO26s-seg не нашёл полигон баббла, отбрасываем слабые одиночные срабатывания
            // (убирает галлюцинации по лицам `112.webp #7 "ドる"` с conf=0.41 и т.п.),
            // иначе проверяем наличие реальной замкнутой светлой полости.
            if !det.is_free_text && det.bubble_polygon.is_none() {
                let can_check_cavity = det.confidence >= 0.44 || det.confirmed_by_two_detectors;
                if can_check_cavity && verify_closed_bubble_cavity(img, det.bbox) {
                    det.has_enclosing_frame = true;
                } else {
                    if det.confidence < 0.56 && !det.confirmed_by_two_detectors {
                        continue;
                    }
                    det.is_free_text = true;
                    det.has_enclosing_frame = false;
                }
            }
            if det.is_free_text && det.confidence >= 0.38 {
                if let Some(frame) = find_enclosing_diagram_box(img, det.bbox) {
                    let dup_existing = existing_bubble_boxes
                        .iter()
                        .any(|&eb| box_iou(eb, frame) >= 0.50)
                        || blocks.iter().any(|b| box_iou(b.bbox, frame) >= 0.50);
                    if dup_existing {
                        continue;
                    }
                    det.bbox = frame;
                    det.text_bbox = None;
                    det.is_free_text = false;
                    det.has_enclosing_frame = true;
                }
            }
            if det.is_free_text {
                let skip_free_dialogue =
                    !allow_free_pass || (!opts.detect_free_text && det.confidence < 0.45);
                if skip_free_dialogue {
                    // MA-12.1: Capture free-text / large SFX candidate before skipping from dialogue
                    let bw = det.bbox[2] - det.bbox[0];
                    let bh = det.bbox[3] - det.bbox[1];
                    if det.confidence >= 0.40 && bw >= 24 && bh >= 24 {
                        let raw_crop = crop_bubble_for_ocr(img, det.bbox, 0, None);
                        let (has_ink, ink_px) = has_meaningful_ink(&raw_crop, true);
                        if has_ink {
                            let padded_crop = crop_bubble_for_ocr(img, det.bbox, 8, None);
                            if let Ok(rec) = recognize_nar_adaptive(&mut self.nar, &padded_crop) {
                                if !is_hallucinated_ocr_text(&rec, ink_px, true) {
                                    let seam = crate::strips::crosses_strip_seam(det.bbox, w, h);
                                    if let Some(cand) = classify_pre_filter_candidate(
                                        &rec,
                                        det.bbox,
                                        det.text_bbox,
                                        true,
                                        false,
                                        false,
                                        det.confidence,
                                        Some("free_text_mode"),
                                        seam,
                                    ) {
                                        push_pre_candidate(cand);
                                    }
                                }
                            }
                        }
                    }
                    continue;
                }
            }

            let overlaps_sibling_bubble = !det.is_free_text
                && existing_bubble_boxes.iter().any(|&eb| {
                    if eb == det.bbox || box_iou(eb, det.bbox) >= 0.85 {
                        return false;
                    }
                    let ix1 = eb[0].max(det.bbox[0]);
                    let iy1 = eb[1].max(det.bbox[1]);
                    let ix2 = eb[2].min(det.bbox[2]);
                    let iy2 = eb[3].min(det.bbox[3]);
                    ix2 > ix1 && iy2 > iy1
                });
            let (tight_tb, ocr_mask_poly) = if overlaps_sibling_bubble {
                if let Some(poly) = det.bubble_polygon.as_deref().filter(|p| p.len() >= 3) {
                    if let Some(masked_tb) = compute_tight_ink_bbox_masked(img, det.bbox, poly) {
                        (masked_tb, Some(poly))
                    } else {
                        (
                            compute_tight_ink_bbox(img, det.bbox, det.text_bbox, det.is_free_text),
                            None,
                        )
                    }
                } else {
                    (
                        compute_tight_ink_bbox(img, det.bbox, det.text_bbox, det.is_free_text),
                        None,
                    )
                }
            } else {
                (
                    compute_tight_ink_bbox(img, det.bbox, det.text_bbox, det.is_free_text),
                    None,
                )
            };
            let ocr_box = if !det.is_free_text {
                tight_tb
            } else {
                det.bbox
            };
            let raw_crop = crop_bubble_for_ocr(img, ocr_box, 0, ocr_mask_poly);
            let (has_ink, ink_px) = has_meaningful_ink(&raw_crop, det.is_free_text);
            if !has_ink {
                continue;
            }

            let padded_crop = crop_bubble_for_ocr(img, ocr_box, 8, ocr_mask_poly);
            let mut recognized = recognize_nar_adaptive(&mut self.nar, &padded_crop)?;
            if is_hallucinated_ocr_text(&recognized, ink_px, det.is_free_text) {
                if !det.is_free_text && ocr_box != det.bbox {
                    let fallback_crop = crop_bubble_for_ocr(img, det.bbox, 10, ocr_mask_poly);
                    let fb_txt = recognize_nar_adaptive(&mut self.nar, &fallback_crop)?;
                    if !is_hallucinated_ocr_text(&fb_txt, ink_px, false) {
                        recognized = fb_txt;
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            }
            if is_punct_only(&recognized) {
                continue;
            }
            if !det.is_free_text
                && !det.has_enclosing_frame
                && det.bubble_polygon.is_none()
                && !det.confirmed_by_two_detectors
                && det.confidence < 0.65
                && recognized.chars().count() <= 2
            {
                continue;
            }
            if is_oversized_unanchored_single_char_noise(
                &recognized,
                det.bbox,
                det.is_free_text,
                det.bubble_polygon.is_some(),
                det.confidence,
            ) {
                continue;
            }
            let crosses_seam = crate::strips::crosses_strip_seam(det.bbox, w, h);
            if opts.skip_sfx
                && should_skip_sfx_block(
                    &recognized,
                    det.bbox,
                    det.is_free_text,
                    det.has_enclosing_frame,
                    det.confidence,
                )
            {
                if let Some(cand) = classify_pre_filter_candidate(
                    &recognized,
                    det.bbox,
                    Some(tight_tb),
                    det.is_free_text,
                    det.has_enclosing_frame,
                    det.bubble_polygon.is_some(),
                    det.confidence,
                    Some("skip_sfx"),
                    crosses_seam,
                ) {
                    push_pre_candidate(cand);
                }
                continue;
            }
            if opts.skip_sighs && det.is_free_text && is_pure_sigh_text(&recognized) {
                if let Some(cand) = classify_pre_filter_candidate(
                    &recognized,
                    det.bbox,
                    Some(tight_tb),
                    det.is_free_text,
                    det.has_enclosing_frame,
                    det.bubble_polygon.is_some(),
                    det.confidence,
                    Some("skip_sighs"),
                    crosses_seam,
                ) {
                    push_pre_candidate(cand);
                }
                continue;
            }
            let is_confirmed_bubble = !det.is_free_text
                && det.has_enclosing_frame
                && (det.confidence >= 0.42
                    || det.bubble_polygon.is_some()
                    || det.confirmed_by_two_detectors);
            if mode_lc == "dialogue_only"
                && !is_confirmed_bubble
                && det.bubble_polygon.is_none()
                && is_likely_sfx_text(&recognized)
            {
                if let Some(cand) = classify_pre_filter_candidate(
                    &recognized,
                    det.bbox,
                    Some(tight_tb),
                    det.is_free_text,
                    det.has_enclosing_frame,
                    det.bubble_polygon.is_some(),
                    det.confidence,
                    Some("dialogue_only_sfx"),
                    crosses_seam,
                ) {
                    push_pre_candidate(cand);
                }
                continue;
            }

            if let Some(fr) = classify_filter_reason(
                &recognized,
                det.is_free_text,
                &opts.text_filter_mode,
                opts.min_text_length,
                det.confidence,
                det.has_enclosing_frame,
            ) {
                if let Some(cand) = classify_pre_filter_candidate(
                    &recognized,
                    det.bbox,
                    Some(tight_tb),
                    det.is_free_text,
                    det.has_enclosing_frame,
                    det.bubble_polygon.is_some(),
                    det.confidence,
                    Some(fr.code.as_str()),
                    crosses_seam,
                ) {
                    push_pre_candidate(cand);
                }
                continue;
            }

            // Also register large free-text SFX candidates even when kept in `all` mode
            // so the artist can protect or localize them cleanly.
            if det.is_free_text {
                if let Some(cand) = classify_pre_filter_candidate(
                    &recognized,
                    det.bbox,
                    Some(tight_tb),
                    det.is_free_text,
                    det.has_enclosing_frame,
                    det.bubble_polygon.is_some(),
                    det.confidence,
                    None,
                    crosses_seam,
                ) {
                    push_pre_candidate(cand);
                }
            }

            let mut blk = TextBlock {
                id: (blocks.len() + 1) as i64,
                bbox: det.bbox,
                clean_bbox: Some(det.bbox),
                text_bbox: Some(tight_tb),
                bubble_polygon: det.bubble_polygon,
                confidence: det.confidence,
                furigana: if det.is_free_text {
                    None
                } else {
                    read_ruby(&mut self.nar, img, tight_tb, &recognized)?
                },
                original_text: recognized,
                is_free_text: det.is_free_text,
                ..Default::default()
            };
            normalize_clean_bbox(&mut blk);
            blocks.push(blk);
        }
        for det in candidates {
            let b = det.bbox;
            if blocks.iter().any(|prev| {
                crate::box_iomin(prev.text_bbox.unwrap_or(prev.bbox), b) > 0.55
                    || crate::box_iou(prev.bbox, b) > 0.45
            }) || b[2] - b[0] < 18
                || b[3] - b[1] < 18
            {
                continue;
            }
            let crop = crop_with_padding(img, b, 8);
            let (ink, count) = has_meaningful_ink(&crop, true);
            if !ink {
                continue;
            }
            // Read the whole crop directly: a column gap can split a single sentence.
            let text = sanitize_nar_stutter(self.nar.recognize_crop(&crop)?.trim());
            if text.chars().count() < 7
                || !crate::is_screentone_dialogue_text(&text)
                || !text.chars().any(|c| ('ぁ'..='ん').contains(&c))
                || is_hallucinated_ocr_text(&text, count, true)
                || (opts.skip_sfx && should_skip_sfx_block(&text, b, true, false, det.confidence))
                || (opts.skip_sighs && is_pure_sigh_text(&text))
                || classify_filter_reason(
                    &text,
                    true,
                    &opts.text_filter_mode,
                    opts.min_text_length,
                    det.confidence,
                    false,
                )
                .is_some()
            {
                continue;
            }
            let mut block = TextBlock {
                bbox: b,
                clean_bbox: Some(b),
                text_bbox: Some(b),
                is_free_text: true,
                recovered_text: true,
                original_text: text,
                confidence: det.confidence,
                ..Default::default()
            };
            normalize_clean_bbox(&mut block);
            ordered.push(det);
            blocks.push(block);
        }
        if blocks.iter().any(|b| b.recovered_text) {
            sort_detections_reading_order(&mut ordered, opts.rtl);
            blocks.sort_by_key(|b| {
                ordered
                    .iter()
                    .position(|d| d.bbox == b.bbox)
                    .unwrap_or(usize::MAX)
            });
        }
        remove_nested_duplicates(&mut blocks);
        for (idx, b) in blocks.iter_mut().enumerate() {
            b.id = (idx + 1) as i64;
        }
        dedup_adjacent_text_overlaps(&mut blocks);
        let ocr_ms = t_ocr.elapsed().as_millis();

        Ok(OcrPageResult {
            width: w,
            height: h,
            blocks,
            candidates: pre_filter_candidates,
            timings: OcrTimings {
                detect_ms,
                seg_ms,
                ocr_ms,
                total_ms: t_total.elapsed().as_millis(),
                ep: self.nar.ep,
            },
        })
    }

    /// Прямое распознавание текста внутри выделенной пользователем прямоугольной области (`➕ Обвести`):
    /// сначала уточняет чернильный бокс и прогоняет NAR-OCR напрямую, затем фоллбэком читает исходный кроп
    /// и при необходимости прогоняет мягкий полный OCR без фильтрации.
    pub fn recognize_manual_region(
        &mut self,
        img: &RgbImage,
        bbox: [i32; 4],
        rtl: bool,
    ) -> Result<String, PipelineError> {
        let (iw, ih) = (img.width() as i32, img.height() as i32);
        if iw <= 1 || ih <= 1 {
            return Ok(String::new());
        }
        let x1 = bbox[0].clamp(0, iw - 2);
        let y1 = bbox[1].clamp(0, ih - 2);
        let x2 = bbox[2].clamp(x1 + 1, iw);
        let y2 = bbox[3].clamp(y1 + 1, ih);
        let clamped = [x1, y1, x2, y2];

        let tight = compute_tight_ink_bbox(img, clamped, None, false);
        let tight_crop = crop_with_padding(img, tight, 8);
        let mut txt = recognize_nar_adaptive(&mut self.nar, &tight_crop)?;

        if txt.trim().is_empty() || is_punct_only(&txt) {
            let direct_crop = crop_with_padding(img, clamped, 8);
            txt = recognize_nar_adaptive(&mut self.nar, &direct_crop)?;
        }

        if txt.trim().is_empty() || is_punct_only(&txt) {
            let crop = image::imageops::crop_imm(
                img,
                x1 as u32,
                y1 as u32,
                (x2 - x1) as u32,
                (y2 - y1) as u32,
            )
            .to_image();
            let res = self.process_rgb_image(
                &crop,
                &OcrOptions {
                    detect_free_text: true,
                    text_filter_mode: "all".to_string(),
                    min_text_length: 1,
                    conf_threshold: 0.25,
                    rtl,
                    skip_sfx: false,
                    skip_sighs: false,
                },
            )?;
            txt = res
                .blocks
                .into_iter()
                .map(|b| b.original_text)
                .filter(|s| !s.trim().is_empty())
                .collect::<Vec<_>>()
                .join(" ");
        }

        Ok(txt.trim().to_string())
    }
}

/// Склеивает ошибочно разрезанный на узкую одноколоночную полоску (`<= 78px`) единый баббл (`021.webp #3 + #4`),
/// если между полоской и соседней половиной нет тёмной перегородки и их вертикальные границы совпадают.
fn merge_split_column_strips(
    img: &RgbImage,
    seg_balloons: &[crate::detectors::BalloonPolygon],
    dets: &mut Vec<crate::detectors::BubbleDetection>,
) {
    let (iw, ih) = (img.width() as i32, img.height() as i32);
    let lum_at = |x: i32, y: i32| -> u8 {
        let px = img.get_pixel(x.clamp(0, iw - 1) as u32, y.clamp(0, ih - 1) as u32);
        (((77u32 * px[0] as u32) + (150u32 * px[1] as u32) + (29u32 * px[2] as u32)) >> 8) as u8
    };
    let is_open_vertical_seam = |seam_x: i32, y_top: i32, y_bot: i32| -> bool {
        let span = (y_bot - y_top).max(1);
        let y0 = y_top + (span * 20) / 100;
        let y1 = y_bot - (span * 20) / 100;
        if y1 <= y0 + 8 {
            return false;
        }
        // Проверяем полосу шириной ±3px вокруг шва между колонками:
        // если там настоящая чёрная стенка баббла, почти на каждом Y найдётся тёмный пиксель стенки;
        // если это просто белый зазор между японскими столбиками одного баббла — >80% строк чисто белые!
        let mut clear_rows = 0usize;
        let mut total_rows = 0usize;
        let mut y = y0;
        while y <= y1 {
            total_rows += 1;
            let row_min = (-2..=2).map(|dx| lum_at(seam_x + dx, y)).min().unwrap_or(0);
            if row_min >= 220 {
                clear_rows += 1;
            }
            y += 2;
        }
        total_rows > 0 && clear_rows * 100 >= total_rows * 78
    };

    let mut merged_any = true;
    while merged_any && dets.len() >= 2 {
        merged_any = false;
        'outer: for i in 0..dets.len() {
            if dets[i].is_free_text {
                continue;
            }
            let bi = dets[i].bbox;
            let wi = bi[2] - bi[0];
            let hi = bi[3] - bi[1];
            for j in (i + 1)..dets.len() {
                if dets[j].is_free_text {
                    continue;
                }
                let bj = dets[j].bbox;
                let wj = bj[2] - bj[0];
                let hj = bj[3] - bj[1];
                let min_w = wi.min(wj);
                let narrow_h = if wi <= wj { hi } else { hj };
                if min_w > 78 || narrow_h < min_w * 2 {
                    continue;
                }
                let gap_x = (bi[0] - bj[2]).max(bj[0] - bi[2]);
                if gap_x > 6 || (bi[1] - bj[1]).abs() > 22 || (bi[3] - bj[3]).abs() > 22 {
                    continue;
                }
                let seam_x = if bi[0] < bj[0] {
                    (bi[2] + bj[0]) / 2
                } else {
                    (bj[2] + bi[0]) / 2
                };
                let y_top = bi[1].max(bj[1]);
                let y_bot = bi[3].min(bj[3]);
                if !is_open_vertical_seam(seam_x, y_top, y_bot) {
                    continue;
                }

                let union_box = [
                    bi[0].min(bj[0]),
                    bi[1].min(bj[1]),
                    bi[2].max(bj[2]),
                    bi[3].max(bj[3]),
                ];
                let union_tb = match (dets[i].text_bbox, dets[j].text_bbox) {
                    (Some(ta), Some(tb)) => Some([
                        ta[0].min(tb[0]),
                        ta[1].min(tb[1]),
                        ta[2].max(tb[2]),
                        ta[3].max(tb[3]),
                    ]),
                    _ => None,
                };
                dets[i].bbox = union_box;
                dets[i].text_bbox = union_tb;
                dets[i].confidence = dets[i].confidence.max(dets[j].confidence);
                // Переподбираем полигон под объединённый bbox
                let clip_r = [
                    union_box[0] - 4,
                    union_box[1] - 4,
                    union_box[2] + 4,
                    union_box[3] + 4,
                ];
                for seg in seg_balloons {
                    if crate::detectors::box_iomin(seg.bbox, union_box) >= 0.55 {
                        let clipped = miko_core::clip_polygon_to_rect(&seg.polygon, clip_r);
                        if clipped.len() >= 3 {
                            dets[i].bubble_polygon = Some(clipped);
                            break;
                        }
                    }
                }
                dets.remove(j);
                merged_any = true;
                break 'outer;
            }
        }
    }
}

fn find_clean_vertical_split_x(crop: &RgbImage) -> Option<u32> {
    let (cw, ch) = crop.dimensions();
    if cw < 240 || ch == 0 || cw < ch * 4 || ch > 76 {
        return None;
    }
    let x_start = (cw * 32) / 100;
    let x_end = (cw * 68) / 100;
    if x_end <= x_start + 6 {
        return None;
    }
    let mid = cw / 2;
    let y0 = (ch * 10) / 100;
    let y1 = ch.saturating_sub(y0).max(y0 + 1);
    let col_h = (y1 - y0).max(1);

    let is_blank_col = |x: u32| -> bool {
        let mut light = 0u32;
        for y in y0..y1 {
            let px = crop.get_pixel(x, y);
            let lum =
                ((77u32 * px[0] as u32) + (150u32 * px[1] as u32) + (29u32 * px[2] as u32)) >> 8;
            if lum >= 215 {
                light += 1;
            }
        }
        light * 100 >= col_h * 95
    };

    let mut best_x: Option<u32> = None;
    let mut best_dist = u32::MAX;
    for x in (x_start + 1)..(x_end - 1) {
        if is_blank_col(x - 1) && is_blank_col(x) && is_blank_col(x + 1) {
            let dist = x.abs_diff(mid);
            if dist < best_dist {
                best_dist = dist;
                best_x = Some(x);
            }
        }
    }
    best_x
}

fn recognize_nar_adaptive(nar: &mut NarRecognizer, crop: &RgbImage) -> Result<String, NarError> {
    if let Some(split_x) = find_clean_vertical_split_x(crop) {
        let (cw, ch) = crop.dimensions();
        if split_x >= 48 && cw.saturating_sub(split_x) >= 48 {
            let left = image::imageops::crop_imm(crop, 0, 0, split_x, ch).to_image();
            let right = image::imageops::crop_imm(crop, split_x, 0, cw - split_x, ch).to_image();
            let l_txt = sanitize_nar_stutter(nar.recognize_crop(&left)?.trim());
            let r_txt = sanitize_nar_stutter(nar.recognize_crop(&right)?.trim());
            let joined = format!("{l_txt}{r_txt}");
            if !joined.trim().is_empty() {
                return Ok(sanitize_nar_stutter(&joined));
            }
        }
    }
    let raw = nar.recognize_crop(crop)?;
    Ok(sanitize_nar_stutter(raw.trim()))
}

fn is_sentence_stop_punct(c: char) -> bool {
    matches!(c, '?' | '!' | '？' | '！' | '。' | '」' | '』')
}

/// Убирает дублирующиеся огрызки текста на стыке соседних/перекрывающихся рамок
/// (например, `'誰がお兄さんだ?'` + `'さんだ?私からすればお前らまだ子供じゃん'` -> `'私からすればお前らまだ子供じゃん'`,
/// `'とても似合っていますよ!う上かう'` + `'すよ!お店から制服を...'` -> `'とても似合っていますよ!'` + `'お店から制服を...'`).
pub fn dedup_adjacent_text_overlaps(blocks: &mut [TextBlock]) {
    let n = blocks.len();
    if n < 2 {
        return;
    }
    for j in 0..n {
        if blocks[j].is_deleted {
            continue;
        }
        let bj = blocks[j].bbox;
        let tj_chars: Vec<char> = blocks[j].original_text.trim().chars().collect();
        if tj_chars.len() < 7 {
            continue;
        }

        // Ищем разделительный знак конца чужой фразы (`?`, `!`, `。`) в первых 2..=10 символах блока `j`
        let max_pref = tj_chars.len().saturating_sub(4).min(10);
        let mut split_pos: Option<usize> = None;
        for idx in 1..max_pref {
            if is_sentence_stop_punct(tj_chars[idx]) {
                let mut end_idx = idx + 1;
                while end_idx < max_pref && is_sentence_stop_punct(tj_chars[end_idx]) {
                    end_idx += 1;
                }
                split_pos = Some(end_idx);
                break;
            }
        }
        let Some(pref_end) = split_pos else {
            continue;
        };
        if tj_chars.len().saturating_sub(pref_end) < 4 {
            continue;
        }
        let prefix: String = tj_chars[..pref_end].iter().collect();
        let pref_char_len = pref_end;

        let mut matched_neighbor: Option<(usize, usize)> = None;
        for (i, blk_i) in blocks.iter().enumerate().take(n) {
            if i == j || blk_i.is_deleted {
                continue;
            }
            let bi = blk_i.bbox;
            let gap_x = (bi[0] - bj[2]).max(bj[0] - bi[2]);
            let gap_y = (bi[1] - bj[3]).max(bj[1] - bi[3]);
            if gap_x > 36 || gap_y > 36 {
                continue;
            }
            let ti = blk_i.original_text.trim();
            let ti_chars: Vec<char> = ti.chars().collect();
            if ti_chars.len() <= pref_char_len {
                continue;
            }
            // Проверяем, стоит ли `prefix` в самом конце `ti` (допуская до 4 символов шумового хвоста после `!`/`?`)
            let tail_start_min = ti_chars.len().saturating_sub(pref_char_len + 4);
            let tail_slice: String = ti_chars[tail_start_min..].iter().collect();
            if let Some(byte_off) = tail_slice.rfind(&prefix) {
                let after_pref = &tail_slice[byte_off + prefix.len()..];
                let after_len = after_pref.chars().count();
                if after_len <= 4 && !after_pref.chars().any(is_sentence_stop_punct) {
                    let cut_chars = ti_chars.len() - after_len;
                    matched_neighbor = Some((i, cut_chars));
                    break;
                }
            }
        }

        if let Some((nbr_idx, nbr_keep_chars)) = matched_neighbor {
            let new_j: String = tj_chars[pref_end..].iter().collect();
            blocks[j].original_text = new_j.trim().to_string();

            let nbr_chars: Vec<char> = blocks[nbr_idx].original_text.trim().chars().collect();
            if nbr_keep_chars < nbr_chars.len() && nbr_keep_chars >= 3 {
                blocks[nbr_idx].original_text =
                    nbr_chars[..nbr_keep_chars].iter().collect::<String>();
            }
        }
    }
}

/// Restrict ruby detection to a short initial name with a separate narrow
/// column on its right. Ordinary sentences often have lexical ruby, too.
fn read_ruby(
    nar: &mut NarRecognizer,
    img: &RgbImage,
    b: [i32; 4],
    s: &str,
) -> Result<Option<[String; 2]>, NarError> {
    let name: String = s
        .chars()
        .take_while(|c| ('一'..='龯').contains(c))
        .collect();
    let tail = &s[name.len()..];
    let n = name.chars().count() as i32;
    if !(2..=4).contains(&n)
        || !(tail.is_empty()
            || tail.starts_with(['?', '!', '…', '！', '？', '、', '。'])
            || ["だろ", "です", "ちゃん", "さん", "くん", "君", "だよ"]
                .iter()
                .any(|t| tail.starts_with(t)))
    {
        return Ok(None);
    }
    let [left, top, right, bottom] = b;
    let right = right.min(img.width() as i32);
    let bottom = bottom.min(img.height() as i32);
    if left < 0
        || top < 0
        || right - left < 24
        || bottom - top < 36
        || right - left > 600
        || bottom - top > 1000
    {
        return Ok(None);
    }
    let ink = |x: i32, y: i32| img.get_pixel(x as u32, y as u32)[0] < 110;
    // The balloon wall can cross either end of the tight box and join
    // both columns. Ignore peripheral strokes behind a wide gap.
    let margin = |reverse: bool| {
        let mut gap = 0;
        let mut trim = 0;
        for offset in 0..(bottom - top) / 3 {
            let y = if reverse {
                bottom - 1 - offset
            } else {
                top + offset
            };
            if (left..right).filter(|&x| ink(x, y)).count() as i32 <= (right - left) / 12 {
                gap += 1;
                if gap >= (bottom - top) / 12 {
                    trim = offset + 1;
                }
            } else {
                gap = 0;
            }
        }
        trim
    };
    let (top, bottom) = (top + margin(false), bottom - margin(true));
    let mut runs: Vec<(i32, i32)> = Vec::new();
    for x in left..right {
        if !(top..bottom).any(|y| ink(x, y)) {
            continue;
        }
        if let Some(last) = runs.last_mut().filter(|last| x - last.1 <= 1) {
            last.1 = x + 1;
        } else {
            runs.push((x, x + 1));
        }
    }
    for pair in runs.windows(2).rev() {
        let (a, z) = pair[0];
        let (l, r) = pair[1];
        let width = z - a;
        let small = r - l;
        if width < 16
            || small < 7
            || small * 3 < width
            || small * 10 > width * 7
            || l - z > width / 2
        {
            continue;
        }
        let mut rows = (top..bottom).filter(|&y| (l..r).any(|x| ink(x, y)));
        let Some(y) = rows.next() else {
            continue;
        };
        let Some(end) = rows.next_back().map(|v| v + 1) else {
            continue;
        };
        let main_top = (top..bottom)
            .find(|&y| (a..z).any(|x| ink(x, y)))
            .unwrap_or(top);
        if (y - main_top).abs() > width || end - y < small * 2 || end - main_top > width * (n + 1) {
            continue;
        }
        let pad = ((l - z) / 2).clamp(1, 4);
        let ruby = crop_with_padding(img, [l, y, r, end], pad);
        let kana = nar.recognize_crop(&ruby)?.trim().to_string();
        if (2..=7).contains(&kana.chars().count())
            && kana
                .chars()
                .all(|c| matches!(c,'ぁ'..='ん'|'ァ'..='ヶ'|'ー'))
        {
            return Ok(Some([name, kana]));
        }
    }
    Ok(None)
}

pub fn nested_duplicate(a: &TextBlock, b: &TextBlock) -> bool {
    if a.is_deleted
        || b.is_deleted
        || a.is_free_text == b.is_free_text
        || crate::box_iomin(a.bbox, b.bbox) < 0.88
    {
        return false;
    }
    let compact = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .collect::<String>()
    };
    let key = compact(&a.original_text);
    key.chars().count() >= 3 && key == compact(&b.original_text)
}
fn remove_nested_duplicates(blocks: &mut Vec<TextBlock>) {
    let mut remove = vec![false; blocks.len()];
    for (i, a) in blocks.iter().enumerate() {
        for (j, b) in blocks.iter().enumerate().skip(i + 1) {
            if !remove[i] && !remove[j] && nested_duplicate(a, b) {
                let score = |b: &TextBlock| {
                    (
                        b.furigana.is_some(),
                        b.bubble_polygon.is_some(),
                        (b.confidence * 100.) as i32,
                    )
                };
                remove[if score(a) >= score(b) { j } else { i }] = true;
            }
        }
    }
    let mut flags = remove.into_iter();
    blocks.retain(|_| !flags.next().unwrap_or(false));
}
#[cfg(test)]
mod quality_tests {
    use super::*;
    #[test]
    fn duplicates_need_both_geometry_and_matching_text() {
        let a = TextBlock {
            bbox: [0, 0, 100, 400],
            original_text: "そうだね！".into(),
            ..Default::default()
        };
        let b = TextBlock {
            bbox: [25, 10, 75, 370],
            is_free_text: true,
            original_text: "そうだね".into(),
            ..a.clone()
        };
        let mut page = vec![
            a,
            b.clone(),
            TextBlock {
                bbox: [125, 10, 175, 370],
                ..b.clone()
            },
            TextBlock {
                original_text: "違うよ".into(),
                ..b
            },
        ];
        remove_nested_duplicates(&mut page);
        assert_eq!(page.len(), 3);
    }
}
