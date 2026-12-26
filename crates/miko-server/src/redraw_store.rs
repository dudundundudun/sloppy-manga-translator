//! MA-10 Immutable `.miko/redraw/` artifact store, pinned clean-base pinning,
//! exact one-shot pixel composition (R03), unified R01 canvas preparation,
//! quota/free-space guards, and safe orphan garbage collection (R06).
use crate::{folder_job::file_stamp_ns, page_store, AppState};
use image::{GrayImage, ImageFormat, RgbImage};
use miko_cleaner::{CleanOptions, CleanTimings};
use miko_core::{
    atomic::StagedFile, compute_l8_pixels_sha256, compute_predecessor_chain_sha256,
    compute_rgb_pixels_sha256, compute_sfx_exclusion_hash, compute_sfx_layers_hash,
    sanitize_layer_params, validate_redraw_artifact_name, CleanBaseRef, RedrawCandidate,
    RedrawLayerRef, SfxExclusionRect, SfxLayerItem, TextBlock,
};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{self, Cursor, Read},
    path::{Path, PathBuf},
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

pub const REDRAW_SUBDIR: &str = "redraw";
pub const MAX_CHAPTER_REDRAW_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB per chapter
pub const MAX_SINGLE_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB per lossless PNG
pub const MAX_DECODED_PIXELS: u64 = 64_000_000; // ~8000x8000 safety limit
pub const MIN_FREE_DISK_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB safety margin

pub fn redraw_dir(output_dir: &Path) -> PathBuf {
    output_dir.join(".miko").join(REDRAW_SUBDIR)
}

fn unix_secs_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

pub fn file_sha256(path: &Path) -> io::Result<String> {
    let mut f = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn is_reparse_or_symlink(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    meta.file_type().is_symlink()
}

/// Opens an immutable artifact strictly inside `<output_dir>/.miko/redraw/`, rejecting
/// path traversal, symlinks/junctions, directories, and oversized files.
fn open_verified_artifact(output_dir: &Path, filename: &str) -> Result<Vec<u8>, String> {
    if !validate_redraw_artifact_name(filename) {
        return Err(format!("Недопустимое имя файла слоя: {filename}"));
    }
    let dir = redraw_dir(output_dir);
    let dir_meta = fs::symlink_metadata(&dir)
        .map_err(|_| format!("Отсутствует каталог слоёв для {filename}"))?;
    if is_reparse_or_symlink(&dir_meta) || !dir_meta.is_dir() {
        return Err("Каталог .miko/redraw недоступен или является ссылкой".into());
    }
    let canon_dir = dir
        .canonicalize()
        .map_err(|e| format!("Ошибка канонизации .miko/redraw: {e}"))?;
    let path = dir.join(filename);
    let meta = fs::symlink_metadata(&path)
        .map_err(|_| format!("missing_ref: отсутствует файл артефакта {filename}"))?;
    if is_reparse_or_symlink(&meta) || !meta.is_file() {
        return Err(format!(
            "missing_ref: артефакт {filename} не является обычным файлом"
        ));
    }
    if meta.len() > MAX_SINGLE_ARTIFACT_BYTES {
        return Err(format!(
            "Файл артефакта {filename} превышает лимит ({} байт)",
            meta.len()
        ));
    }
    let canon_path = path
        .canonicalize()
        .map_err(|_| format!("missing_ref: не удаётся открыть {filename}"))?;
    if canon_path.parent() != Some(canon_dir.as_path()) {
        return Err(format!(
            "Выход артефакта {filename} за пределы .miko/redraw"
        ));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let mut file = opts
        .open(&path)
        .map_err(|_| format!("missing_ref: не удалось открыть {filename}"))?;
    let mut data = Vec::with_capacity(meta.len().min(MAX_SINGLE_ARTIFACT_BYTES) as usize);
    (&mut file)
        .take(MAX_SINGLE_ARTIFACT_BYTES + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("missing_ref: ошибка чтения {filename}: {e}"))?;
    if data.len() as u64 > MAX_SINGLE_ARTIFACT_BYTES {
        return Err(format!("Файл артефакта {filename} превышает лимит буфера"));
    }
    Ok(data)
}

#[cfg(windows)]
pub fn available_disk_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            directory_name: *const u16,
            free_bytes_available: *mut u64,
            total_number_of_bytes: *mut u64,
            total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    let mut cur = path.to_path_buf();
    while !cur.exists() {
        if !cur.pop() {
            break;
        }
    }
    let wide: Vec<u16> = cur
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut avail: u64 = 0;
    let mut total: u64 = 0;
    let mut free: u64 = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
    (ok != 0).then_some(avail)
}

#[cfg(not(windows))]
pub fn available_disk_bytes(_path: &Path) -> Option<u64> {
    None
}

#[derive(Debug, Clone, Serialize)]
pub struct StorageStats {
    pub redraw_dir_bytes: u64,
    pub quota_bytes: u64,
    pub free_disk_bytes: Option<u64>,
    pub min_free_disk_bytes: u64,
    pub artifact_count: usize,
}

pub fn measure_redraw_storage(output_dir: &Path) -> StorageStats {
    let dir = redraw_dir(output_dir);
    let mut total_bytes = 0u64;
    let mut count = 0usize;
    if let Ok(rd) = fs::read_dir(&dir) {
        for entry in rd.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    total_bytes = total_bytes.saturating_add(meta.len());
                    count += 1;
                }
            }
        }
    }
    StorageStats {
        redraw_dir_bytes: total_bytes,
        quota_bytes: MAX_CHAPTER_REDRAW_BYTES,
        free_disk_bytes: available_disk_bytes(output_dir),
        min_free_disk_bytes: MIN_FREE_DISK_BYTES,
        artifact_count: count,
    }
}

pub fn check_storage_quotas(
    output_dir: &Path,
    incoming_bytes: u64,
    quota_override: Option<u64>,
    min_free_override: Option<u64>,
) -> Result<(), String> {
    if incoming_bytes > MAX_SINGLE_ARTIFACT_BYTES {
        return Err(format!(
            "Превышен лимит буфера артефакта ({incoming_bytes} > {MAX_SINGLE_ARTIFACT_BYTES} байт)"
        ));
    }
    let stats = measure_redraw_storage(output_dir);
    let quota = quota_override.unwrap_or(stats.quota_bytes);
    if stats.redraw_dir_bytes.saturating_add(incoming_bytes) > quota {
        return Err(format!(
            "Превышена квота хранилища слоёв .miko/redraw ({} + {} > {} байт)",
            stats.redraw_dir_bytes, incoming_bytes, quota
        ));
    }
    let min_free = min_free_override.unwrap_or(stats.min_free_disk_bytes);
    if let Some(free) = stats.free_disk_bytes {
        if free < min_free.saturating_add(incoming_bytes) {
            return Err(format!(
                "Недостаточно свободного места на диске ({free} байт свободно, требуется минимум {} байт)",
                min_free.saturating_add(incoming_bytes)
            ));
        }
    }
    Ok(())
}

fn encode_lossless_rgb_png(rgb: &RgbImage) -> Result<Vec<u8>, String> {
    let pixels = (rgb.width() as u64).saturating_mul(rgb.height() as u64);
    if pixels == 0 || pixels > MAX_DECODED_PIXELS {
        return Err(format!(
            "Недопустимые размеры изображения слоя: {}x{}",
            rgb.width(),
            rgb.height()
        ));
    }
    let mut buf = Cursor::new(Vec::new());
    rgb.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| format!("Ошибка кодирования PNG слоя: {e}"))?;
    Ok(buf.into_inner())
}

fn encode_lossless_l8_png(mask: &GrayImage) -> Result<Vec<u8>, String> {
    let pixels = (mask.width() as u64).saturating_mul(mask.height() as u64);
    if pixels == 0 || pixels > MAX_DECODED_PIXELS {
        return Err(format!(
            "Недопустимые размеры маски слоя: {}x{}",
            mask.width(),
            mask.height()
        ));
    }
    let mut buf = Cursor::new(Vec::new());
    mask.write_to(&mut buf, ImageFormat::Png)
        .map_err(|e| format!("Ошибка кодирования PNG маски: {e}"))?;
    Ok(buf.into_inner())
}

/// Predicts the exact immutable filename of a pinned clean base `B` before staging to disk
/// (allowing callers to pin the name against concurrent GC before writing).
pub fn predict_clean_base_filename(
    source_sha256: &str,
    pixels_sha256: &str,
    sfx_hash: &str,
) -> (String, String) {
    let mut id_hasher = Sha256::new();
    id_hasher.update(b"miko-base-id-v1:");
    id_hasher.update(source_sha256.as_bytes());
    id_hasher.update(b"|");
    id_hasher.update(pixels_sha256.as_bytes());
    id_hasher.update(b"|");
    id_hasher.update(sfx_hash.as_bytes());
    let id = format!("base_{}", &hex::encode(id_hasher.finalize())[..16]);
    let file = format!("{id}.png");
    (id, file)
}

/// Predicts the exact immutable `(id, pixels_file, mask_file)` of a redraw layer before staging.
pub fn predict_layer_artifact_names(
    base_id: &str,
    predecessor_sha256: &str,
    rect: [u32; 4],
    pixels_sha256: &str,
    mask_sha256: &str,
    basis_revision: u64,
) -> (String, String, String) {
    let mut id_h = Sha256::new();
    id_h.update(b"miko-layer-id-v1:");
    id_h.update(base_id.as_bytes());
    id_h.update(b"|");
    id_h.update(predecessor_sha256.as_bytes());
    id_h.update(b"|");
    for c in rect {
        id_h.update(c.to_le_bytes());
    }
    id_h.update(pixels_sha256.as_bytes());
    id_h.update(mask_sha256.as_bytes());
    id_h.update(basis_revision.to_le_bytes());
    let id = format!("layer_{}", &hex::encode(id_h.finalize())[..16]);
    let pixels_file = format!("{id}_px.png");
    let mask_file = format!("{id}_mask.png");
    (id, pixels_file, mask_file)
}

/// Stages, fsyncs, commits, and re-verifies a pinned lossless cleaned base `B` under `.miko/redraw/`.
/// Reuses an existing identical immutable base if already verified on disk.
pub fn pin_clean_base(
    output_dir: &Path,
    source_path: &Path,
    clean_rgb: &RgbImage,
    sfx_exclusions: &[SfxExclusionRect],
    algo_version: &str,
    clean_state_hash: &str,
) -> Result<CleanBaseRef, String> {
    let source_sha256 =
        file_sha256(source_path).map_err(|e| format!("Не удалось хешировать оригинал: {e}"))?;
    let (w, h) = clean_rgb.dimensions();
    let pixels_sha256 = compute_rgb_pixels_sha256(clean_rgb.as_raw(), w, h);
    let sfx_hash = compute_sfx_exclusion_hash(sfx_exclusions);
    let (id, file) = predict_clean_base_filename(&source_sha256, &pixels_sha256, &sfx_hash);

    let candidate = CleanBaseRef {
        id: id.clone(),
        file: file.clone(),
        source_sha256,
        pixels_sha256,
        width: w,
        height: h,
        format: "rgb8".to_string(),
        sfx_exclusion_hash: sfx_hash,
        algo_version: algo_version.to_string(),
        clean_state_hash: clean_state_hash.to_string(),
        created_at: unix_secs_now(),
    };

    // Reuse verified immutable artifact if already present on disk.
    if load_verified_clean_base(output_dir, &candidate, Some(&candidate.source_sha256)).is_ok() {
        return Ok(candidate);
    }

    let png_bytes = encode_lossless_rgb_png(clean_rgb)?;
    check_storage_quotas(output_dir, png_bytes.len() as u64, None, None)?;
    let dir = redraw_dir(output_dir);
    fs::create_dir_all(&dir).map_err(|e| format!("Не удалось создать .miko/redraw: {e}"))?;
    let target = dir.join(&file);
    let staged = StagedFile::new(&target, &png_bytes)
        .map_err(|e| format!("Ошибка подготовки основы {file}: {e}"))?;
    staged
        .commit()
        .map_err(|e| format!("Ошибка фиксации основы {file}: {e}"))?;

    // Re-verify immediately after commit before returning reference.
    load_verified_clean_base(output_dir, &candidate, Some(&candidate.source_sha256))?;
    Ok(candidate)
}

/// Loads and strictly verifies a pinned clean base PNG from `.miko/redraw/` (without ONNX).
pub fn load_verified_clean_base(
    output_dir: &Path,
    base: &CleanBaseRef,
    expected_source_sha256: Option<&str>,
) -> Result<RgbImage, String> {
    if let Some(live_src) = expected_source_sha256 {
        if base.source_sha256 != live_src {
            return Err("Конфликт: оригинал изменился относительно закреплённой основы B".into());
        }
    }
    if base.format != "rgb8" {
        return Err(format!("Неподдерживаемый формат основы B: {}", base.format));
    }
    let bytes = open_verified_artifact(output_dir, &base.file)?;
    let img = image::load_from_memory_with_format(&bytes, ImageFormat::Png)
        .map_err(|e| format!("missing_ref: повреждён PNG основы {}: {e}", base.file))?
        .into_rgb8();
    if img.dimensions() != (base.width, base.height) {
        return Err(format!(
            "missing_ref: несовпадение размеров основы {} ({:?} != ({}, {}))",
            base.file,
            img.dimensions(),
            base.width,
            base.height
        ));
    }
    let actual_sha = compute_rgb_pixels_sha256(img.as_raw(), img.width(), img.height());
    if actual_sha != base.pixels_sha256 {
        return Err(format!(
            "missing_ref: несовпадение SHA-256 пикселей основы {}",
            base.file
        ));
    }
    Ok(img)
}

#[derive(Debug, Clone)]
pub struct NewLayerInput<'a> {
    pub base: &'a CleanBaseRef,
    pub basis_revision: u64,
    pub predecessors: &'a [RedrawLayerRef],
    pub rect: [u32; 4],
    pub patch_rgb: &'a RgbImage,
    pub mask_l8: &'a GrayImage,
    pub method: &'a str,
    pub method_version: &'a str,
    pub origin: &'a str,
    pub reason: &'a str,
    pub params: &'a Value,
}

/// Stages, fsyncs, commits, and verifies an immutable redraw layer (ready post-blend RGB8 + L8 mask).
pub fn stage_and_commit_layer(
    output_dir: &Path,
    input: &NewLayerInput<'_>,
) -> Result<RedrawLayerRef, String> {
    let [x0, y0, x1, y1] = input.rect;
    if x0 >= x1 || y0 >= y1 || x1 > input.base.width || y1 > input.base.height {
        return Err(format!(
            "Некорректная область слоя {:?} для страницы {}x{}",
            input.rect, input.base.width, input.base.height
        ));
    }
    let rw = x1 - x0;
    let rh = y1 - y0;
    if input.patch_rgb.dimensions() != (rw, rh) {
        return Err("Размеры фрагмента слоя не совпадают с rect".into());
    }
    if input.mask_l8.dimensions() != (rw, rh) {
        return Err("Размеры маски слоя не совпадают с rect".into());
    }
    if !input.mask_l8.as_raw().iter().any(|&v| v > 0) {
        return Err("Пустая маска слоя отклонена (R03)".into());
    }

    let pixels_sha256 = compute_rgb_pixels_sha256(input.patch_rgb.as_raw(), rw, rh);
    let mask_sha256 = compute_l8_pixels_sha256(input.mask_l8.as_raw(), rw, rh);
    let predecessor_ids: Vec<String> = input.predecessors.iter().map(|p| p.id.clone()).collect();
    let predecessor_sha256 =
        compute_predecessor_chain_sha256(&input.base.pixels_sha256, input.predecessors);

    let (id, pixels_file, mask_file) = predict_layer_artifact_names(
        &input.base.id,
        &predecessor_sha256,
        input.rect,
        &pixels_sha256,
        &mask_sha256,
        input.basis_revision,
    );

    let px_bytes = encode_lossless_rgb_png(input.patch_rgb)?;
    let mask_bytes = encode_lossless_l8_png(input.mask_l8)?;
    let total_incoming = (px_bytes.len() as u64).saturating_add(mask_bytes.len() as u64);
    check_storage_quotas(output_dir, total_incoming, None, None)?;

    let dir = redraw_dir(output_dir);
    fs::create_dir_all(&dir).map_err(|e| format!("Не удалось создать .miko/redraw: {e}"))?;

    let staged_px = StagedFile::new(&dir.join(&pixels_file), &px_bytes)
        .map_err(|e| format!("Ошибка подготовки {pixels_file}: {e}"))?;
    let staged_mask = StagedFile::new(&dir.join(&mask_file), &mask_bytes)
        .map_err(|e| format!("Ошибка подготовки {mask_file}: {e}"))?;
    staged_px
        .commit()
        .map_err(|e| format!("Ошибка фиксации {pixels_file}: {e}"))?;
    staged_mask
        .commit()
        .map_err(|e| format!("Ошибка фиксации {mask_file}: {e}"))?;

    let layer_ref = RedrawLayerRef {
        id,
        base_id: input.base.id.clone(),
        basis_revision: input.basis_revision,
        predecessor_ids,
        predecessor_sha256,
        source_sha256: input.base.source_sha256.clone(),
        base_pixels_sha256: input.base.pixels_sha256.clone(),
        rect: input.rect,
        pixels_file,
        mask_file,
        pixels_sha256,
        mask_sha256,
        method: input.method.to_string(),
        method_version: input.method_version.to_string(),
        origin: input.origin.to_string(),
        reason: input.reason.to_string(),
        params: sanitize_layer_params(input.params),
        enabled: true,
        created_at: unix_secs_now(),
    };

    // Re-verify immediately after commit before returning.
    let _ = load_verified_layer(output_dir, &layer_ref, input.base)?;
    Ok(layer_ref)
}

/// Loads and verifies a single layer's lossless RGB8 patch and L8 mask from `.miko/redraw/`.
pub fn load_verified_layer(
    output_dir: &Path,
    layer: &RedrawLayerRef,
    base: &CleanBaseRef,
) -> Result<(RgbImage, GrayImage), String> {
    if layer.base_id != base.id || layer.base_pixels_sha256 != base.pixels_sha256 {
        return Err(format!(
            "blocked_by_ancestor: слой {} ссылается на другую очищенную основу",
            layer.id
        ));
    }
    let [x0, y0, x1, y1] = layer.rect;
    if x0 >= x1 || y0 >= y1 || x1 > base.width || y1 > base.height {
        return Err(format!("missing_ref: некорректный rect слоя {}", layer.id));
    }
    let (rw, rh) = (x1 - x0, y1 - y0);

    let px_bytes = open_verified_artifact(output_dir, &layer.pixels_file)?;
    let patch = image::load_from_memory_with_format(&px_bytes, ImageFormat::Png)
        .map_err(|e| format!("missing_ref: повреждён PNG слоя {}: {e}", layer.pixels_file))?
        .into_rgb8();
    if patch.dimensions() != (rw, rh) {
        return Err(format!(
            "missing_ref: несовпадение размеров фрагмента {}",
            layer.pixels_file
        ));
    }
    if compute_rgb_pixels_sha256(patch.as_raw(), rw, rh) != layer.pixels_sha256 {
        return Err(format!(
            "missing_ref: повреждён SHA-256 фрагмента {}",
            layer.pixels_file
        ));
    }

    let mask_bytes = open_verified_artifact(output_dir, &layer.mask_file)?;
    let mask = image::load_from_memory_with_format(&mask_bytes, ImageFormat::Png)
        .map_err(|e| format!("missing_ref: повреждена маска {}: {e}", layer.mask_file))?
        .into_luma8();
    if mask.dimensions() != (rw, rh) {
        return Err(format!(
            "missing_ref: несовпадение размеров маски {}",
            layer.mask_file
        ));
    }
    if compute_l8_pixels_sha256(mask.as_raw(), rw, rh) != layer.mask_sha256 {
        return Err(format!(
            "missing_ref: повреждён SHA-256 маски {}",
            layer.mask_file
        ));
    }
    Ok((patch, mask))
}

pub type ParsedPageLayers = (
    Option<CleanBaseRef>,
    Vec<RedrawLayerRef>,
    Vec<SfxExclusionRect>,
);

/// Extracts optional `clean_base`, `redraw_layers`, and `sfx_exclusions` from a manifest page object.
pub fn parse_page_layer_meta(page: &Value) -> Result<ParsedPageLayers, String> {
    let clean_base = match page.get("clean_base") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            serde_json::from_value::<CleanBaseRef>(v.clone())
                .map_err(|e| format!("Повреждено поле clean_base в манифесте: {e}"))?,
        ),
    };
    let layers = match page.get("redraw_layers") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => serde_json::from_value::<Vec<RedrawLayerRef>>(v.clone())
            .map_err(|e| format!("Повреждено поле redraw_layers в манифесте: {e}"))?,
    };
    let sfx_exclusions = match page.get("sfx_exclusions") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => serde_json::from_value::<Vec<SfxExclusionRect>>(v.clone())
            .map_err(|e| format!("Повреждено поле sfx_exclusions в манифесте: {e}"))?,
    };
    Ok((clean_base, layers, sfx_exclusions))
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerCheckItem {
    pub id: String,
    pub index: usize,
    pub status: String, // "ok" | "disabled" | "missing_ref" | "blocked_by_ancestor" | "stale_source"
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PageLayersVerification {
    /// "empty" | "valid" | "missing_ref" | "blocked_tail" | "stale_source"
    pub state: String,
    pub has_clean_base: bool,
    pub clean_base_verified: bool,
    pub missing_refs: Vec<String>,
    pub blocked_layer_ids: Vec<String>,
    pub items: Vec<LayerCheckItem>,
}

/// Inspects a page's clean base and ordered redraw layers without mutating disk.
/// Strictly distinguishes empty list `[]` from broken/missing refs (`missing_ref`)
/// and blocks dependent tail layers when an earlier layer changed/was removed (R03/MA-10.3).
pub fn inspect_page_layers(
    output_dir: &Path,
    page: &Value,
    live_source_sha256: Option<&str>,
) -> Result<PageLayersVerification, String> {
    let (clean_base, layers, _) = parse_page_layer_meta(page)?;
    if clean_base.is_none() && layers.is_empty() {
        return Ok(PageLayersVerification {
            state: "empty".into(),
            has_clean_base: false,
            clean_base_verified: false,
            missing_refs: Vec::new(),
            blocked_layer_ids: Vec::new(),
            items: Vec::new(),
        });
    }

    let mut missing_refs = Vec::new();
    let mut blocked_layer_ids = Vec::new();
    let mut stale_source = false;

    let Some(ref base) = clean_base else {
        // Layers exist without a pinned clean base -> broken ref!
        for l in &layers {
            missing_refs.push(format!("clean_base (требуется для слоя {})", l.id));
        }
        return Ok(PageLayersVerification {
            state: "missing_ref".into(),
            has_clean_base: false,
            clean_base_verified: false,
            missing_refs,
            blocked_layer_ids,
            items: layers
                .iter()
                .enumerate()
                .map(|(i, l)| LayerCheckItem {
                    id: l.id.clone(),
                    index: i,
                    status: "missing_ref".into(),
                    detail: Some("Отсутствует закреплённая очищенная основа B".into()),
                })
                .collect(),
        });
    };

    let clean_base_verified = match load_verified_clean_base(output_dir, base, live_source_sha256) {
        Ok(_) => true,
        Err(err) => {
            if err.starts_with("Конфликт:") {
                stale_source = true;
            } else {
                missing_refs.push(format!("{} ({err})", base.file));
            }
            false
        }
    };

    let mut items = Vec::with_capacity(layers.len());
    let mut seen_predecessors: Vec<RedrawLayerRef> = Vec::new();
    let mut ancestor_disrupted = !clean_base_verified;

    for (idx, layer) in layers.iter().enumerate() {
        if let Some(live_src) = live_source_sha256 {
            if layer.source_sha256 != live_src {
                stale_source = true;
                items.push(LayerCheckItem {
                    id: layer.id.clone(),
                    index: idx,
                    status: "stale_source".into(),
                    detail: Some("Оригинал страницы изменился".into()),
                });
                ancestor_disrupted = true;
                seen_predecessors.push(layer.clone());
                continue;
            }
        }

        let expected_pred_ids: Vec<String> =
            seen_predecessors.iter().map(|p| p.id.clone()).collect();
        let expected_pred_sha =
            compute_predecessor_chain_sha256(&base.pixels_sha256, &seen_predecessors);
        let chain_broken = ancestor_disrupted
            || layer.base_id != base.id
            || layer.base_pixels_sha256 != base.pixels_sha256
            || layer.predecessor_ids != expected_pred_ids
            || (!layer.predecessor_sha256.is_empty()
                && layer.predecessor_sha256 != expected_pred_sha);

        if chain_broken {
            blocked_layer_ids.push(layer.id.clone());
            items.push(LayerCheckItem {
                id: layer.id.clone(),
                index: idx,
                status: "blocked_by_ancestor".into(),
                detail: Some(
                    "Предыдущий слой или основа изменились — требуется новое сравнение хвоста"
                        .into(),
                ),
            });
            ancestor_disrupted = true;
            seen_predecessors.push(layer.clone());
            continue;
        }

        if !layer.enabled {
            items.push(LayerCheckItem {
                id: layer.id.clone(),
                index: idx,
                status: "disabled".into(),
                detail: None,
            });
            // Disabling an earlier layer alters pixels for any downstream layer depending on it.
            ancestor_disrupted = true;
            seen_predecessors.push(layer.clone());
            continue;
        }

        match load_verified_layer(output_dir, layer, base) {
            Ok(_) => {
                items.push(LayerCheckItem {
                    id: layer.id.clone(),
                    index: idx,
                    status: "ok".into(),
                    detail: None,
                });
            }
            Err(err) => {
                missing_refs.push(format!("{} ({err})", layer.id));
                items.push(LayerCheckItem {
                    id: layer.id.clone(),
                    index: idx,
                    status: "missing_ref".into(),
                    detail: Some(err),
                });
                ancestor_disrupted = true;
            }
        }
        seen_predecessors.push(layer.clone());
    }

    let state = if stale_source {
        "stale_source"
    } else if !missing_refs.is_empty() {
        "missing_ref"
    } else if !blocked_layer_ids.is_empty() {
        "blocked_tail"
    } else {
        "valid"
    };

    Ok(PageLayersVerification {
        state: state.into(),
        has_clean_base: true,
        clean_base_verified,
        missing_refs,
        blocked_layer_ids,
        items,
    })
}

/// Pastes ready post-blend pixels of each enabled layer onto a fresh copy of `base`
/// strictly inside mask `A > 0` **exactly once with zero re-feathering** (R03/MA-10.2).
/// Pixels where `mask == 0` remain byte-for-byte identical to the previous canvas.
pub fn compose_layers(
    base: &RgbImage,
    loaded_layers: &[(RedrawLayerRef, RgbImage, GrayImage)],
) -> RgbImage {
    let mut canvas = base.clone();
    let (bw, bh) = canvas.dimensions();
    let canvas_raw = canvas.as_mut();
    let stride = bw as usize;

    for (layer, patch, mask) in loaded_layers {
        if !layer.enabled {
            continue;
        }
        let [x0, y0, x1, y1] = layer.rect;
        if x0 >= x1 || y0 >= y1 || x1 > bw || y1 > bh {
            continue;
        }
        let rw = (x1 - x0) as usize;
        let rh = (y1 - y0) as usize;
        let patch_raw = patch.as_raw();
        let mask_raw = mask.as_raw();

        for ly in 0..rh {
            let dst_row = ((y0 as usize + ly) * stride + x0 as usize) * 3;
            let src_row = ly * rw * 3;
            let m_row = ly * rw;
            for lx in 0..rw {
                if mask_raw[m_row + lx] > 0 {
                    let d = dst_row + lx * 3;
                    let s = src_row + lx * 3;
                    canvas_raw[d] = patch_raw[s];
                    canvas_raw[d + 1] = patch_raw[s + 1];
                    canvas_raw[d + 2] = patch_raw[s + 2];
                }
            }
        }
    }
    canvas
}

/// Computes deterministic composite hash over base pixels and ordered active layers (R03).
pub fn compute_composite_hash(base_pixels_sha256: &str, layers: &[RedrawLayerRef]) -> String {
    let mut h = Sha256::new();
    h.update(b"miko-composite-v1:");
    h.update(base_pixels_sha256.as_bytes());
    for l in layers {
        h.update(b"|");
        h.update(l.id.as_bytes());
        h.update(b":");
        h.update(l.pixels_sha256.as_bytes());
        h.update(b":");
        h.update(l.mask_sha256.as_bytes());
        for c in l.rect {
            h.update(c.to_le_bytes());
        }
        h.update(if l.enabled { b"1" } else { b"0" });
    }
    hex::encode(h.finalize())
}

/// Parses optional MA-12.3 `sfx_layers` array from a manifest page object.
pub fn parse_page_sfx_layers(page: &Value) -> Vec<SfxLayerItem> {
    page.get("sfx_layers")
        .and_then(|v| serde_json::from_value::<Vec<SfxLayerItem>>(v.clone()).ok())
        .unwrap_or_default()
}

/// Parses optional MA-12.1 `redraw_candidates` array from a manifest page object.
pub fn parse_page_redraw_candidates(page: &Value) -> Vec<RedrawCandidate> {
    page.get("redraw_candidates")
        .and_then(|v| serde_json::from_value::<Vec<RedrawCandidate>>(v.clone()).ok())
        .unwrap_or_default()
}

/// Computes final render cache/identity key covering layer order, bytes, blocks, typography,
/// SFX exclusions, and editable SFX layers (MA-10.2 / MA-12.3).
pub fn compute_final_render_key_with_sfx(
    composite_hash: &str,
    blocks: &[TextBlock],
    typography_signature: &Value,
    sfx_exclusions: &[SfxExclusionRect],
    sfx_layers: &[SfxLayerItem],
) -> String {
    let mut h = Sha256::new();
    h.update(b"miko-final-v1:");
    h.update(composite_hash.as_bytes());
    h.update(b"|");
    h.update(compute_sfx_exclusion_hash(sfx_exclusions).as_bytes());
    if !sfx_layers.is_empty() {
        h.update(b"|sfx:");
        h.update(compute_sfx_layers_hash(sfx_layers).as_bytes());
    }
    h.update(b"|");
    let _ = serde_json::to_writer(&mut h, blocks);
    h.update(b"|");
    let _ = serde_json::to_writer(&mut h, typography_signature);
    hex::encode(h.finalize())
}

/// Computes final render cache/identity key covering layer order, bytes, blocks, typography, and SFX (MA-10.2).
pub fn compute_final_render_key(
    composite_hash: &str,
    blocks: &[TextBlock],
    typography_signature: &Value,
    sfx_exclusions: &[SfxExclusionRect],
) -> String {
    compute_final_render_key_with_sfx(
        composite_hash,
        blocks,
        typography_signature,
        sfx_exclusions,
        &[],
    )
}

pub struct PreparedCanvas {
    pub canvas: Arc<RgbImage>,
    pub source_sha256: String,
    pub composite_hash: String,
    pub used_pinned_base: bool,
    pub layers_applied: usize,
    pub clean_timings: CleanTimings,
}

/// Unified R01 composition entry point used by EVERY render path:
/// `original -> standard clean (or pinned base B without ONNX) -> accepted layers in order -> (caller renders text & SFX)`.
///
/// - When `output_dir` is `None` (one-off web image), never touches folder artifacts or manifests.
/// - When `page_meta` has a pinned `clean_base` (and optionally `redraw_layers`), loads `B` directly
///   from `.miko/redraw/` **without calling ONNX**, verifies every layer and predecessor chain, and
///   pastes ready pixels once without writing layers into the clean cache.
/// - When `page_meta` has no `clean_base` and empty `redraw_layers`, runs standard cleaning with
///   `source_sha256` and `sfx_exclusions` in clean cache keys — byte-identical to legacy chapters.
#[allow(clippy::too_many_arguments)]
pub fn prepare_page_canvas(
    state: &AppState,
    label: &str,
    source_path: Option<&Path>,
    output_dir: Option<&Path>,
    page_meta: Option<&Value>,
    original_rgb: &RgbImage,
    blocks: &[TextBlock],
    mut clean_opts: CleanOptions,
) -> Result<PreparedCanvas, String> {
    let source_sha256 = if let Some(sp) = source_path {
        file_sha256(sp).map_err(|e| format!("Не удалось прочитать исходник для хеша: {e}"))?
    } else {
        compute_rgb_pixels_sha256(
            original_rgb.as_raw(),
            original_rgb.width(),
            original_rgb.height(),
        )
    };

    if let (Some(out_dir), Some(meta)) = (output_dir, page_meta) {
        let (clean_base_opt, layers, sfx_exclusions) = parse_page_layer_meta(meta)?;
        let sfx_hash = compute_sfx_exclusion_hash(&sfx_exclusions);

        // If the page has layers OR a pinned clean base matching current SFX exclusions,
        // compose directly from immutable `.miko/redraw/` artifacts WITHOUT calling ONNX!
        if clean_base_opt.is_some() || !layers.is_empty() {
            let verif = inspect_page_layers(out_dir, meta, Some(&source_sha256))?;
            match verif.state.as_str() {
                "stale_source" => {
                    return Err(
                        "Конфликт: оригинал страницы изменился относительно принятых слоёв".into(),
                    );
                }
                "missing_ref" => {
                    return Err(format!(
                        "Конфликт: потеряны файлы слоёв ({})",
                        verif.missing_refs.join("; ")
                    ));
                }
                "blocked_tail" => {
                    return Err(format!(
                        "Конфликт: зависимые слои заблокированы после изменения раннего слоя ({})",
                        verif.blocked_layer_ids.join(", ")
                    ));
                }
                _ => {}
            }
            let base = clean_base_opt.ok_or_else(|| {
                "Конфликт: слои есть, но отсутствует закреплённая основа B".to_string()
            })?;
            if base.sfx_exclusion_hash == sfx_hash {
                let base_rgb = load_verified_clean_base(out_dir, &base, Some(&source_sha256))?;
                let mut loaded = Vec::with_capacity(layers.len());
                for layer in &layers {
                    if !layer.enabled {
                        continue;
                    }
                    let (patch, mask) = load_verified_layer(out_dir, layer, &base)?;
                    loaded.push((layer.clone(), patch, mask));
                }
                let layers_applied = loaded.len();
                let composed = if loaded.is_empty() {
                    base_rgb
                } else {
                    compose_layers(&base_rgb, &loaded)
                };
                let composite_hash = compute_composite_hash(&base.pixels_sha256, &layers);
                return Ok(PreparedCanvas {
                    canvas: Arc::new(composed),
                    source_sha256,
                    composite_hash,
                    used_pinned_base: true,
                    layers_applied,
                    clean_timings: CleanTimings {
                        ep: "PinnedBase(no-onnx)".to_string(),
                        seg_ms: 0,
                        mask_ms: 0,
                        inpaint_ms: 0,
                        total_ms: 0,
                        cache_hit: true,
                    },
                });
            }
            if !layers.is_empty() {
                return Err(
                    "Конфликт: изменились исключения SFX — требуется пересборка основы и новое сравнение слоёв"
                        .into(),
                );
            }
        }
        if !sfx_exclusions.is_empty() && clean_opts.sfx_exclusions.is_empty() {
            clean_opts.sfx_exclusions = sfx_exclusions;
        }
    }

    // Standard cleaning path (empty layer list or one-off web image).
    // Include source_sha256 and sfx_exclusions in clean cache keys (MA-10.2).
    clean_opts.source_sha256 = Some(source_sha256.clone());
    let src_str = source_path.map(|p| p.to_string_lossy().to_string());
    let mtime = source_path.map(file_stamp_ns).unwrap_or(0);
    let blocks_for_clean = blocks.to_vec();
    let rgb_clone = original_rgb.clone();

    let clean_res = state.with_cleaner_engine(label, move |eng| {
        eng.clean_image(
            &rgb_clone,
            &blocks_for_clean,
            &clean_opts,
            src_str.as_deref(),
            mtime,
        )
        .map_err(|e| e.to_string())
    })?;
    let base_px_sha = compute_rgb_pixels_sha256(
        clean_res.cleaned.as_raw(),
        clean_res.cleaned.width(),
        clean_res.cleaned.height(),
    );
    let composite_hash = compute_composite_hash(&base_px_sha, &[]);
    Ok(PreparedCanvas {
        canvas: clean_res.cleaned,
        source_sha256,
        composite_hash,
        used_pinned_base: false,
        layers_applied: 0,
        clean_timings: clean_res.timings,
    })
}

/// Helper to check whether a manifest page has any accepted layers or pinned clean base.
pub fn page_has_layers(page: &Value) -> bool {
    page.get("redraw_layers")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
}

/// Collects every `.miko/redraw/` filename referenced by a manifest (active pages + all history).
fn collect_manifest_refs(manifest: &Value, out: &mut HashSet<String>) {
    let mut inspect_page = |p: &Value| {
        if let Some(f) = p
            .get("clean_base")
            .and_then(|b| b.get("file"))
            .and_then(Value::as_str)
        {
            out.insert(f.to_string());
        }
        if let Some(arr) = p.get("redraw_layers").and_then(Value::as_array) {
            for item in arr {
                if let Some(f) = item.get("pixels_file").and_then(Value::as_str) {
                    out.insert(f.to_string());
                }
                if let Some(f) = item.get("mask_file").and_then(Value::as_str) {
                    out.insert(f.to_string());
                }
            }
        }
    };

    if let Some(pages) = manifest.get("pages").and_then(Value::as_object) {
        for p in pages.values() {
            inspect_page(p);
        }
    }
    if let Some(history) = manifest.get("history").and_then(Value::as_object) {
        for entries in history.values() {
            if let Some(arr) = entries.as_array() {
                for p in arr {
                    inspect_page(p);
                }
            }
        }
    }
}

/// Strictly reads `.translation_state.json` AND `.translation_state.json.bak` (if present).
/// On ANY parse/structural corruption, returns `Err` so GC and writes halt immediately (MA-10.4 / X10).
fn collect_all_live_refs(
    output_dir: &Path,
    extra_protected: &HashSet<String>,
) -> Result<HashSet<String>, String> {
    let manifest = page_store::read(output_dir)
        .map_err(|e| format!("GC остановлена: повреждён манифест ({e})"))?;
    let mut refs = HashSet::new();
    collect_manifest_refs(&manifest, &mut refs);

    let bak_path = output_dir.join(".translation_state.json.bak");
    if bak_path.exists() {
        let bak_bytes =
            fs::read(&bak_path).map_err(|e| format!("GC остановлена: не читается .bak ({e})"))?;
        let bak_val: Value = serde_json::from_slice(&bak_bytes)
            .map_err(|e| format!("GC остановлена: повреждён .translation_state.json.bak ({e})"))?;
        if !bak_val["pages"].is_object() {
            return Err("GC остановлена: повреждена структура .translation_state.json.bak".into());
        }
        collect_manifest_refs(&bak_val, &mut refs);
    }

    for f in extra_protected {
        refs.insert(f.clone());
    }
    Ok(refs)
}

fn is_own_redraw_artifact(name: &str) -> bool {
    validate_redraw_artifact_name(name) && (name.starts_with("base_") || name.starts_with("layer_"))
}

#[derive(Debug, Clone, Serialize)]
pub struct GcReport {
    pub scanned: usize,
    pub kept_referenced: usize,
    pub kept_foreign: usize,
    pub removed: usize,
    pub freed_bytes: u64,
    pub removed_files: Vec<String>,
}

/// Safe two-phase garbage collection for `<output_dir>/.miko/redraw/` (MA-10.4 / R06):
/// 1. Validates manifest and `.bak` (halts immediately on any corruption).
/// 2. Marks own `base_*.png` / `layer_*.png` files unreferenced by active pages, history, `.bak`,
///    and pending operations/drafts/previews. Never touches foreign files.
/// 3. Acquires chapter lock (`.translation_state.lock`), re-checks all references, and deletes
///    only confirmed orphan artifacts.
pub fn gc_redraw_artifacts(
    output_dir: &Path,
    pending_protected: &HashSet<String>,
) -> Result<GcReport, String> {
    gc_redraw_artifacts_with(output_dir, || pending_protected.clone())
}

/// Safe two-phase garbage collection that re-snapshots `pending_protected` inside Phase 2
/// under `.translation_state.lock` (eliminating TOCTOU races with concurrent layer commits).
pub fn gc_redraw_artifacts_with<F>(
    output_dir: &Path,
    mut snapshot_pending: F,
) -> Result<GcReport, String>
where
    F: FnMut() -> HashSet<String>,
{
    let dir = redraw_dir(output_dir);
    // Always validate manifest + .bak first, even if redraw dir is empty (halt on corruption!).
    let initial_pending = snapshot_pending();
    let initial_refs = collect_all_live_refs(output_dir, &initial_pending)?;
    if !dir.is_dir() {
        return Ok(GcReport {
            scanned: 0,
            kept_referenced: 0,
            kept_foreign: 0,
            removed: 0,
            freed_bytes: 0,
            removed_files: Vec::new(),
        });
    }

    let mut candidates = Vec::new();
    let mut scanned = 0usize;
    let mut kept_referenced = 0usize;
    let mut kept_foreign = 0usize;

    let rd = fs::read_dir(&dir).map_err(|e| format!("Ошибка чтения .miko/redraw: {e}"))?;
    for entry in rd.flatten() {
        let path = entry.path();
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if is_reparse_or_symlink(&meta) || !meta.is_file() {
            kept_foreign += 1;
            continue;
        }
        scanned += 1;
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            kept_foreign += 1;
            continue;
        };
        if !is_own_redraw_artifact(name) {
            kept_foreign += 1;
            continue;
        }
        if initial_refs.contains(name) {
            kept_referenced += 1;
        } else {
            candidates.push((name.to_string(), path, meta.len()));
        }
    }

    if candidates.is_empty() {
        return Ok(GcReport {
            scanned,
            kept_referenced,
            kept_foreign,
            removed: 0,
            freed_bytes: 0,
            removed_files: Vec::new(),
        });
    }

    // Phase 2: acquire chapter lock and re-verify both disk manifest and live pending pins before unlinking.
    let lock_path = output_dir.join(".translation_state.lock");
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("Не удалось открыть блокировку главы для GC: {e}"))?;
    lock.lock()
        .map_err(|e| format!("Не удалось захватить блокировку главы для GC: {e}"))?;

    let fresh_pending = snapshot_pending();
    let live_refs = collect_all_live_refs(output_dir, &fresh_pending)?;
    let mut removed = 0usize;
    let mut freed_bytes = 0u64;
    let mut removed_files = Vec::new();

    for (name, path, size) in candidates {
        if live_refs.contains(&name) {
            kept_referenced += 1;
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            removed += 1;
            freed_bytes = freed_bytes.saturating_add(size);
            removed_files.push(name);
        }
    }

    Ok(GcReport {
        scanned,
        kept_referenced,
        kept_foreign,
        removed,
        freed_bytes,
        removed_files,
    })
}

/// Builds a JSON backup inventory including manifest, `.bak`, and all pinned clean bases + layer PNGs.
pub fn backup_inventory(output_dir: &Path) -> Result<Value, String> {
    let manifest = page_store::read(output_dir).map_err(|e| e.to_string())?;
    let mut refs = HashSet::new();
    collect_manifest_refs(&manifest, &mut refs);
    let mut files: Vec<String> = refs.into_iter().collect();
    files.sort();
    let dir = redraw_dir(output_dir);
    let mut total_bytes = 0u64;
    let mut missing = Vec::new();
    for f in &files {
        match fs::metadata(dir.join(f)) {
            Ok(m) if m.is_file() => total_bytes = total_bytes.saturating_add(m.len()),
            _ => missing.push(f.clone()),
        }
    }
    Ok(json!({
        "redraw_files": files,
        "redraw_total_bytes": total_bytes,
        "missing_files": missing,
        "includes_pinned_bases": true,
    }))
}
