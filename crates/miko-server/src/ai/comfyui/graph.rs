//! MA-14.2: Single pinned inpainting API graph (`sdxl_inpaint_v1`) without weights, secrets,
//! or absolute paths, strict Rust graph validator (rejecting forbidden/network nodes and LLM graphs),
//! ComfyUI `LoadImage` mask polarity (`1 - alpha`), multiple-of-8 padding for `InpaintModelConditioning`,
//! inverse transform, and strict outside-mask-A invariance (`changed_outside_a == 0`).

use image::{imageops, GrayImage, ImageFormat, RgbImage, Rgba, RgbaImage};
use miko_cleaner::{
    analyze_art_ring, blend_candidate_strict_a, compute_r035_metrics, inpaint_laplace_sor,
    R035Metrics,
};
use miko_core::validate_comfyui_checkpoint_id;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{collections::HashSet, io::Cursor};

pub(crate) const PROFILE_SDXL_INPAINT_V1: &str = "sdxl_inpaint_v1";
pub(crate) const EXPECTED_OUTPUT_NODE_ID: &str = "9";
pub(crate) const MAX_COMFY_PADDED_DIM: u32 = 1536;
pub(crate) const CONTEXT_MARGIN_PX: u32 = 64;

/// Required standard ComfyUI nodes for `sdxl_inpaint_v1`.
pub(crate) const REQUIRED_GRAPH_NODES: &[&str] = &[
    "CheckpointLoaderSimple",
    "LoadImage",
    "CLIPTextEncode",
    "InpaintModelConditioning",
    "KSampler",
    "VAEDecode",
    "SaveImage",
];

/// Optional ComfyUI core & community inpaint nodes that dramatically improve SDXL/Illustrious
/// inpainting when installed (never required on legacy/minimal ComfyUI builds or mock servers).
pub(crate) const OPTIONAL_ENHANCE_NODES: &[&str] = &[
    "DifferentialDiffusion",
    "CLIPSetLastLayer",
    "INPAINT_LoadFooocusInpaint",
    "INPAINT_ApplyFooocusInpaint",
    "INPAINT_VAEEncodeInpaintConditioning",
    "LoraLoader",
    "ModelSamplingDiscrete",
    "ControlNetLoader",
    "ControlNetApplyAdvanced",
    "LanPaint_KSampler",
    "VAEDecodeTiled",
];

pub(crate) const WD14_TAGGER_NODE: &str = "WD14Tagger|pysssss";

#[derive(Debug, Clone)]
pub(crate) struct FooocusInpaintFiles {
    pub head: String,
    pub patch: String,
}

/// RT-8.1: Optional LoRA slot wired right after `CheckpointLoaderSimple` (nodes "14" / "15").
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct LoraSlot {
    pub name: String,
    pub strength_model: f32,
    pub strength_clip: f32,
}

/// RT-8.2: Optional ControlNet (Tile/Blur for mosaic or Lineart Anime) wired on nodes "17" / "18".
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ControlNetOpt {
    pub model_name: String,
    pub strength: f32,
    pub start_percent: f32,
    pub end_percent: f32,
}

/// Detects NoobAI-XL / SDXL v-prediction checkpoints by filename so `ModelSamplingDiscrete`
/// (`v_prediction`, `zsnr=true`) is automatically attached when available in ComfyUI.
pub(crate) fn is_vpred_checkpoint(checkpoint: &str) -> bool {
    let low = checkpoint.to_ascii_lowercase();
    low.contains("v-pred")
        || low.contains("v_pred")
        || low.contains("vpred")
        || low.contains("noobai-xl-v")
        || low.contains("noobai_v")
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SdxlGraphOptions {
    pub use_differential_diffusion: bool,
    pub use_clip_skip_2: bool,
    pub fooocus: Option<FooocusInpaintFiles>,
    pub loras: Vec<LoraSlot>,
    pub use_vpred_sampling: bool,
    pub controlnet: Option<ControlNetOpt>,
    pub use_lanpaint: bool,
    pub vae_decode_tiled_keys: Option<Vec<String>>,
}

/// Network / arbitrary-IO nodes strictly forbidden inside any validated graph (R06 / MA-14.1).
pub(crate) const FORBIDDEN_NETWORK_NODES: &[&str] = &[
    "LoadImageFromUrl",
    "LoadImageByUrl",
    "SaveImageWebsocket",
    "HTTPRequest",
    "HttpRequest",
    "WebhookNode",
    "FetchImage",
    "DownloadModel",
    "PythonEval",
    "ShellExec",
];

pub(crate) const ALLOWED_SAMPLERS: &[&str] = &[
    "euler",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_sde",
];

pub(crate) const ALLOWED_SCHEDULERS: &[&str] = &["normal", "karras", "exponential", "sgm_uniform"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ComfyInpaintParams {
    pub profile_id: String,
    pub checkpoint: String,
    pub positive_prompt: String,
    pub negative_prompt: String,
    pub steps: u32,
    pub cfg: f32,
    pub denoise: f32,
    pub seed: u64,
    pub sampler_name: String,
    pub scheduler: String,
    pub feather_px: u32,
}

impl Default for ComfyInpaintParams {
    fn default() -> Self {
        Self {
            profile_id: PROFILE_SDXL_INPAINT_V1.into(),
            checkpoint: String::new(),
            positive_prompt:
                "masterpiece, best quality, amazing quality, clean manga art, consistent ink lineart, natural shading, uncensored, seamless continuation"
                    .into(),
            negative_prompt:
                "bad quality, worst quality, worst detail, sketch, bad anatomy, deformed, ugly, blurry, jpeg artifacts, bar censor, black bar, white bar, mosaic censoring, censor, text, watermark"
                    .into(),
            steps: 28,
            cfg: 5.5,
            denoise: 0.90,
            seed: 42,
            sampler_name: "euler_ancestral".into(),
            scheduler: "normal".into(),
            feather_px: 4,
        }
    }
}

impl ComfyInpaintParams {
    pub(crate) fn validate(&self) -> Result<(), String> {
        if self.profile_id != PROFILE_SDXL_INPAINT_V1 {
            return Err(format!(
                "Неподдерживаемый логический профиль графа '{}' (разрешён только '{PROFILE_SDXL_INPAINT_V1}')",
                self.profile_id
            ));
        }
        let ckpt = validate_comfyui_checkpoint_id(&self.checkpoint)?;
        if ckpt.is_empty() {
            return Err("Выберите проверенный чекпоинт ComfyUI перед запуском".into());
        }
        if self.positive_prompt.len() > 1000 || self.negative_prompt.len() > 1000 {
            return Err("Промпт превышает лимит 1000 байт".into());
        }
        if !(8..=50).contains(&self.steps) {
            return Err("Параметр steps должен быть в пределах 8..=50".into());
        }
        if !self.cfg.is_finite() || !(1.0..=12.0).contains(&self.cfg) {
            return Err("Параметр cfg должен быть в пределах 1.0..=12.0".into());
        }
        if !self.denoise.is_finite() || !(0.2..=1.0).contains(&self.denoise) {
            return Err("Параметр denoise должен быть в пределах 0.2..=1.0".into());
        }
        if !ALLOWED_SAMPLERS.contains(&self.sampler_name.as_str()) {
            return Err(format!("Запрещённый sampler_name '{}'", self.sampler_name));
        }
        if !ALLOWED_SCHEDULERS.contains(&self.scheduler.as_str()) {
            return Err(format!("Запрещённый scheduler '{}'", self.scheduler));
        }
        if self.feather_px > 16 {
            return Err("Параметр feather_px должен быть в пределах 0..=16".into());
        }
        Ok(())
    }
}

/// Builds the single built-in pinned `sdxl_inpaint_v1` API graph (MA-14.2).
/// Zero weights, zero secrets, zero absolute paths, zero network nodes.
pub(crate) fn build_sdxl_inpaint_graph(
    params: &ComfyInpaintParams,
    uploaded_image_name: &str,
    uploaded_mask_name: &str,
    output_prefix: &str,
) -> Result<Value, String> {
    build_sdxl_inpaint_graph_with_opts(
        params,
        uploaded_image_name,
        uploaded_mask_name,
        output_prefix,
        false,
        false,
    )
}

/// Builds `sdxl_inpaint_v1` with optional core quality nodes (`DifferentialDiffusion` on node "10"
/// and `CLIPSetLastLayer(-2)` on node "11") when confirmed available in ComfyUI `/object_info`.
pub(crate) fn build_sdxl_inpaint_graph_with_opts(
    params: &ComfyInpaintParams,
    uploaded_image_name: &str,
    uploaded_mask_name: &str,
    output_prefix: &str,
    use_differential_diffusion: bool,
    use_clip_skip_2: bool,
) -> Result<Value, String> {
    build_sdxl_inpaint_graph_full(
        params,
        uploaded_image_name,
        uploaded_mask_name,
        output_prefix,
        &SdxlGraphOptions {
            use_differential_diffusion,
            use_clip_skip_2,
            ..Default::default()
        },
    )
}

/// Builds `sdxl_inpaint_v1` with optional `DifferentialDiffusion`, `CLIPSetLastLayer(-2)`,
/// and Acly's Fooocus Inpaint (`INPAINT_VAEEncodeInpaintConditioning` + `INPAINT_LoadFooocusInpaint`
/// + `INPAINT_ApplyFooocusInpaint`) when verified available in ComfyUI `/object_info`.
pub(crate) fn build_sdxl_inpaint_graph_full(
    params: &ComfyInpaintParams,
    uploaded_image_name: &str,
    uploaded_mask_name: &str,
    output_prefix: &str,
    opts: &SdxlGraphOptions,
) -> Result<Value, String> {
    params.validate()?;
    if uploaded_image_name.trim().is_empty() || uploaded_mask_name.trim().is_empty() {
        return Err("Имена загруженного фрагмента и маски не могут быть пустыми".into());
    }
    if output_prefix.is_empty()
        || output_prefix.len() > 64
        || !output_prefix
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("Некорректный префикс выходного файла".into());
    }
    if let Some(ref f) = opts.fooocus {
        if !super::transport::is_safe_flat_filename(&f.head)
            || !super::transport::is_safe_flat_filename(&f.patch)
        {
            return Err("Некорректные имена файлов Fooocus Inpaint (head/patch)".into());
        }
    }
    if opts.loras.len() > 2 {
        return Err("Поддерживается не более 2 слотов LoRA в графе ComfyUI".into());
    }
    for l in &opts.loras {
        validate_comfyui_checkpoint_id(&l.name)?;
        if !l.strength_model.is_finite()
            || !(0.1..=1.2).contains(&l.strength_model)
            || !l.strength_clip.is_finite()
            || !(0.1..=1.2).contains(&l.strength_clip)
        {
            return Err("Сила LoRA должна быть в пределах 0.1..=1.2".into());
        }
    }
    if let Some(ref cn) = opts.controlnet {
        validate_comfyui_checkpoint_id(&cn.model_name)?;
        if !cn.strength.is_finite()
            || !(0.1..=1.0).contains(&cn.strength)
            || !cn.start_percent.is_finite()
            || !cn.end_percent.is_finite()
            || cn.start_percent < 0.0
            || cn.end_percent > 1.0
            || cn.start_percent >= cn.end_percent
        {
            return Err("Некорректные параметры ControlNet (strength 0.1..=1.0)".into());
        }
    }
    let use_fooocus = opts.fooocus.is_some();
    let use_lanpaint = opts.use_lanpaint && !use_fooocus;

    // Linear model & clip chain: Checkpoint("1") -> LoRA1("14") -> LoRA2("15") -> [CLIPSkip("11"), v-pred("16") -> Fooocus("13") -> DiffDiff("10")]
    let after_lora_model_id = match opts.loras.len() {
        0 => "1",
        1 => "14",
        _ => "15",
    };
    let after_lora_clip_id = after_lora_model_id;
    let clip_src = if opts.use_clip_skip_2 {
        json!(["11", 0])
    } else {
        json!([after_lora_clip_id, 1])
    };
    let after_vpred_model_id = if opts.use_vpred_sampling {
        "16"
    } else {
        after_lora_model_id
    };
    let after_fooocus_model_id = if use_fooocus {
        "13"
    } else {
        after_vpred_model_id
    };
    let model_src = if opts.use_differential_diffusion {
        json!(["10", 0])
    } else {
        json!([after_fooocus_model_id, 0])
    };

    let node6 = if use_fooocus {
        json!({
            "class_type": "INPAINT_VAEEncodeInpaintConditioning",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["1", 2],
                "pixels": ["2", 0],
                "mask": ["3", 1]
            }
        })
    } else {
        json!({
            "class_type": "InpaintModelConditioning",
            "inputs": {
                "positive": ["4", 0],
                "negative": ["5", 0],
                "vae": ["1", 2],
                "pixels": ["2", 0],
                "mask": ["3", 1],
                "noise_mask": true
            }
        })
    };
    let (pos_for_sampler, neg_for_sampler) = if opts.controlnet.is_some() {
        (json!(["18", 0]), json!(["18", 1]))
    } else {
        (json!(["6", 0]), json!(["6", 1]))
    };
    let latent_src = if use_fooocus {
        json!(["6", 3])
    } else {
        json!(["6", 2])
    };
    let node7 = if use_lanpaint {
        json!({
            "class_type": "LanPaint_KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": params.sampler_name,
                "scheduler": params.scheduler,
                "denoise": params.denoise,
                "model": model_src,
                "positive": pos_for_sampler,
                "negative": neg_for_sampler,
                "latent_image": latent_src,
                "LanPaint_NumSteps": 5,
                "LanPaint_PromptMode": "Image First",
                "LanPaint_Info": "Miko Studio",
                "Inpainting_mode": "🖼️ Image Inpainting"
            }
        })
    } else {
        json!({
            "class_type": "KSampler",
            "inputs": {
                "seed": params.seed,
                "steps": params.steps,
                "cfg": params.cfg,
                "sampler_name": params.sampler_name,
                "scheduler": params.scheduler,
                "denoise": params.denoise,
                "model": model_src,
                "positive": pos_for_sampler,
                "negative": neg_for_sampler,
                "latent_image": latent_src
            }
        })
    };
    let node8 = if let Some(ref req_keys) = opts.vae_decode_tiled_keys {
        let mut inp = serde_json::Map::new();
        inp.insert("samples".into(), json!(["7", 0]));
        inp.insert("vae".into(), json!(["1", 2]));
        inp.insert("tile_size".into(), json!(512));
        for k in req_keys {
            match k.as_str() {
                "overlap" => {
                    inp.insert("overlap".into(), json!(64));
                }
                "temporal_size" => {
                    inp.insert("temporal_size".into(), json!(64));
                }
                "temporal_overlap" => {
                    inp.insert("temporal_overlap".into(), json!(8));
                }
                _ => {}
            }
        }
        json!({
            "class_type": "VAEDecodeTiled",
            "inputs": Value::Object(inp)
        })
    } else {
        json!({
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["7", 0],
                "vae": ["1", 2]
            }
        })
    };
    let mut g = json!({
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": params.checkpoint }
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": { "image": uploaded_image_name }
        },
        "3": {
            "class_type": "LoadImage",
            "inputs": { "image": uploaded_mask_name }
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": params.positive_prompt,
                "clip": clip_src
            }
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": params.negative_prompt,
                "clip": clip_src
            }
        },
        "6": node6,
        "7": node7,
        "8": node8,
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": output_prefix,
                "images": ["8", 0]
            }
        }
    });
    if let Some(map) = g.as_object_mut() {
        if let Some(l1) = opts.loras.first() {
            map.insert(
                "14".into(),
                json!({
                    "class_type": "LoraLoader",
                    "inputs": {
                        "model": ["1", 0],
                        "clip": ["1", 1],
                        "lora_name": l1.name,
                        "strength_model": l1.strength_model,
                        "strength_clip": l1.strength_clip
                    }
                }),
            );
        }
        if let Some(l2) = opts.loras.get(1) {
            map.insert(
                "15".into(),
                json!({
                    "class_type": "LoraLoader",
                    "inputs": {
                        "model": ["14", 0],
                        "clip": ["14", 1],
                        "lora_name": l2.name,
                        "strength_model": l2.strength_model,
                        "strength_clip": l2.strength_clip
                    }
                }),
            );
        }
        if opts.use_vpred_sampling {
            map.insert(
                "16".into(),
                json!({
                    "class_type": "ModelSamplingDiscrete",
                    "inputs": {
                        "model": [after_lora_model_id, 0],
                        "sampling": "v_prediction",
                        "zsnr": true
                    }
                }),
            );
        }
        if let Some(ref f) = opts.fooocus {
            map.insert(
                "12".into(),
                json!({
                    "class_type": "INPAINT_LoadFooocusInpaint",
                    "inputs": {
                        "head": f.head,
                        "patch": f.patch
                    }
                }),
            );
            map.insert(
                "13".into(),
                json!({
                    "class_type": "INPAINT_ApplyFooocusInpaint",
                    "inputs": {
                        "model": [after_vpred_model_id, 0],
                        "patch": ["12", 0],
                        "latent": ["6", 2]
                    }
                }),
            );
        }
        if opts.use_differential_diffusion {
            map.insert(
                "10".into(),
                json!({
                    "class_type": "DifferentialDiffusion",
                    "inputs": { "model": [after_fooocus_model_id, 0] }
                }),
            );
        }
        if opts.use_clip_skip_2 {
            map.insert(
                "11".into(),
                json!({
                    "class_type": "CLIPSetLastLayer",
                    "inputs": {
                        "clip": [after_lora_clip_id, 1],
                        "stop_at_clip_layer": -2
                    }
                }),
            );
        }
        if let Some(ref cn) = opts.controlnet {
            map.insert(
                "17".into(),
                json!({
                    "class_type": "ControlNetLoader",
                    "inputs": { "control_net_name": cn.model_name }
                }),
            );
            map.insert(
                "18".into(),
                json!({
                    "class_type": "ControlNetApplyAdvanced",
                    "inputs": {
                        "positive": ["6", 0],
                        "negative": ["6", 1],
                        "control_net": ["17", 0],
                        "image": ["2", 0],
                        "strength": cn.strength,
                        "start_percent": cn.start_percent,
                        "end_percent": cn.end_percent
                    }
                }),
            );
        }
    }
    Ok(g)
}

/// Builds a strictly 2-node local ComfyUI API graph for automatic Danbooru tagging via `WD14Tagger|pysssss`.
pub(crate) fn build_wd14_tagger_graph(
    uploaded_image_name: &str,
    wd14_model: &str,
) -> Result<Value, String> {
    if uploaded_image_name.trim().is_empty()
        || uploaded_image_name.contains("..")
        || uploaded_image_name.contains(':')
        || uploaded_image_name.starts_with('/')
        || uploaded_image_name.starts_with('\\')
    {
        return Err("Некорректное имя изображения для WD14 Tagger".into());
    }
    if !super::transport::is_safe_flat_filename(wd14_model) {
        return Err("Некорректное имя модели WD14 Tagger".into());
    }
    Ok(json!({
        "1": {
            "class_type": "LoadImage",
            "inputs": { "image": uploaded_image_name }
        },
        "2": {
            "class_type": WD14_TAGGER_NODE,
            "inputs": {
                "image": ["1", 0],
                "model": wd14_model,
                "threshold": 0.35,
                "character_threshold": 0.85,
                "replace_underscore": true,
                "trailing_comma": false,
                "exclude_tags": ""
            }
        }
    }))
}

/// Independent strict validator for the 2-node WD14 Tagger mini-graph.
pub(crate) fn validate_wd14_tagger_graph(graph: &Value) -> Result<(), String> {
    let obj = graph
        .as_object()
        .ok_or_else(|| "Граф WD14 должен быть JSON-объектом".to_string())?;
    let expected: HashSet<&str> = ["1", "2"].into_iter().collect();
    let actual: HashSet<&str> = obj.keys().map(String::as_str).collect();
    if actual != expected {
        return Err("Граф WD14 должен содержать строго узлы 1 и 2".into());
    }
    if obj["1"]["class_type"].as_str() != Some("LoadImage")
        || obj["2"]["class_type"].as_str() != Some(WD14_TAGGER_NODE)
    {
        return Err("Недопустимые типы узлов в графе WD14".into());
    }
    let link = obj["2"]["inputs"]["image"]
        .as_array()
        .ok_or_else(|| "Отсутствует связь image в WD14".to_string())?;
    if link.len() != 2 || link[0].as_str() != Some("1") || link[1].as_u64() != Some(0) {
        return Err("Неверная связь image в WD14".into());
    }
    let model = obj["2"]["inputs"]["model"].as_str().unwrap_or("");
    if !super::transport::is_safe_flat_filename(model) {
        return Err("Небезопасное имя модели WD14".into());
    }
    Ok(())
}

/// Filters WD14 Tagger Danbooru tags strictly for inpainting / uncensoring.
/// Keeps ONLY body/anatomy/pose/clothing-surface tags that help Fooocus Inpaint + Illustrious
/// continue the masked region naturally, while stripping ALL character counts (`1girl`, `2boys`),
/// faces/expressions (`blush`, `open mouth`, `glasses`, `hair`, `eyes`), and unrelated props
/// (`hood`, `belt`, `hat`, `ball`) that would otherwise cause SDXL to hallucinate faces, glasses,
/// hoods, or extra people inside the censored mask!
pub(crate) fn clean_wd14_tags_for_decensor(raw_tags: &str) -> String {
    const ALLOWED_INPAINT_TAGS: &[&str] = &[
        "uncensored",
        "nude",
        "completely nude",
        "topless",
        "bottomless",
        "sex",
        "hetero",
        "yuri",
        "yaoi",
        "vaginal",
        "anal",
        "anus",
        "fellatio",
        "oral",
        "licking",
        "licking penis",
        "paizuri",
        "titfuck",
        "footjob",
        "handjob",
        "fingering",
        "cunnilingus",
        "penis",
        "pussy",
        "spread pussy",
        "pussy juice",
        "clitoris",
        "labia",
        "cameltoe",
        "vagina",
        "penetration",
        "deep penetration",
        "cross-section",
        "testicles",
        "scrotum",
        "erection",
        "ejaculation",
        "cum",
        "cumdrip",
        "cum in pussy",
        "cum on body",
        "pubic hair",
        "male pubic hair",
        "breasts",
        "small breasts",
        "medium breasts",
        "large breasts",
        "huge breasts",
        "breast grab",
        "groping",
        "nipples",
        "erect nipples",
        "areolae",
        "dark areolae",
        "cleavage",
        "ass",
        "spread ass",
        "ass grab",
        "buttocks",
        "thighs",
        "thigh sex",
        "hips",
        "stomach",
        "navel",
        "waist",
        "midriff",
        "armpits",
        "collarbone",
        "back",
        "skin",
        "sweat",
        "veins",
        "hand",
        "hands",
        "fingers",
        "legs",
        "spread legs",
        "knees",
        "feet",
        "lying",
        "on back",
        "from behind",
        "sex from behind",
        "doggystyle",
        "missionary",
        "cowgirl position",
        "straddling",
        "bent over",
        "squatting",
        "sitting",
        "standing",
        "pov",
        "close-up",
        "panties",
        "underwear",
        "lingerie",
        "bra",
        "bikini",
        "swimsuit",
        "thighhighs",
        "stockings",
        "skirt",
        "shorts",
        "pants",
        "bed",
        "sheet",
        "futon",
        "water",
        "wet",
        "screentone",
        "hatching",
        "lineart",
    ];
    let mut kept = Vec::new();
    let mut seen = HashSet::new();
    let mut total_len = 0usize;
    for part in raw_tags.split(',') {
        let cleaned = part.trim().replace('_', " ");
        if cleaned.is_empty() || cleaned.len() > 64 {
            continue;
        }
        let low = cleaned.to_ascii_lowercase();
        if low.contains("censor") || !ALLOWED_INPAINT_TAGS.contains(&low.as_str()) {
            continue;
        }
        if !seen.insert(low) {
            continue;
        }
        if total_len + cleaned.len() + 2 > 360 || kept.len() >= 18 {
            break;
        }
        total_len += cleaned.len() + 2;
        kept.push(cleaned);
    }
    kept.join(", ")
}

/// Independent strict Rust validator for ComfyUI API graphs (MA-14.2).
/// Validates exact node set, allowed class types, wiring, single SaveImage output,
/// verified checkpoint membership, parameter bounds, and rejects any forbidden/network nodes
/// or absolute paths. Never accepts untrusted LLM-authored graphs!
pub(crate) fn validate_comfy_graph(
    graph: &Value,
    allowed_checkpoints: &[String],
) -> Result<(), String> {
    let obj = graph
        .as_object()
        .ok_or_else(|| "Граф ComfyUI должен быть JSON-объектом узлов".to_string())?;
    let required_ids: HashSet<&str> = ["1", "2", "3", "4", "5", "6", "7", "8", "9"]
        .into_iter()
        .collect();
    let allowed_ids: HashSet<&str> = [
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16",
        "17", "18",
    ]
    .into_iter()
    .collect();
    let actual_ids: HashSet<&str> = obj.keys().map(String::as_str).collect();
    if !required_ids.is_subset(&actual_ids) || !actual_ids.is_subset(&allowed_ids) {
        return Err(
            "Состав узлов графа не совпадает с единственным разрешённым шаблоном sdxl_inpaint_v1"
                .into(),
        );
    }
    let has_diff_diff = obj.contains_key("10");
    let has_clip_skip = obj.contains_key("11");
    let has_fooocus_12 = obj.contains_key("12");
    let has_fooocus_13 = obj.contains_key("13");
    if has_fooocus_12 != has_fooocus_13 {
        return Err(
            "Узлы Fooocus Inpaint (12 и 13) должны присутствовать одновременно".into(),
        );
    }
    let has_fooocus = has_fooocus_12;
    let has_lora1 = obj.contains_key("14");
    let has_lora2 = obj.contains_key("15");
    if has_lora2 && !has_lora1 {
        return Err("Второй узел LoRA (15) не может присутствовать без первого (14)".into());
    }
    let has_vpred = obj.contains_key("16");
    let has_cn_17 = obj.contains_key("17");
    let has_cn_18 = obj.contains_key("18");
    if has_cn_17 != has_cn_18 {
        return Err(
            "Узлы ControlNet (17 и 18) должны присутствовать одновременно".into(),
        );
    }
    let has_cn = has_cn_17;

    let mut allowed_types: HashSet<&str> = REQUIRED_GRAPH_NODES.iter().copied().collect();
    allowed_types.extend(OPTIONAL_ENHANCE_NODES.iter().copied());
    let forbidden_types: HashSet<&str> = FORBIDDEN_NETWORK_NODES.iter().copied().collect();

    let expected_node_6 = if has_fooocus {
        "INPAINT_VAEEncodeInpaintConditioning"
    } else {
        "InpaintModelConditioning"
    };
    let node7_ct = obj["7"]["class_type"].as_str().unwrap_or("");
    let is_lanpaint = node7_ct == "LanPaint_KSampler";
    if is_lanpaint && has_fooocus {
        return Err("LanPaint_KSampler несовместим с Fooocus Inpaint в одном графе".into());
    }
    let expected_node_7 = if is_lanpaint {
        "LanPaint_KSampler"
    } else {
        "KSampler"
    };
    let node8_ct = obj["8"]["class_type"].as_str().unwrap_or("");
    let expected_node_8 = if node8_ct == "VAEDecodeTiled" {
        "VAEDecodeTiled"
    } else {
        "VAEDecode"
    };
    let expected_node_types = [
        ("1", "CheckpointLoaderSimple"),
        ("2", "LoadImage"),
        ("3", "LoadImage"),
        ("4", "CLIPTextEncode"),
        ("5", "CLIPTextEncode"),
        ("6", expected_node_6),
        ("7", expected_node_7),
        ("8", expected_node_8),
        ("9", "SaveImage"),
    ];

    let mut save_count = 0usize;
    for (nid, node_val) in obj {
        let ct = node_val["class_type"]
            .as_str()
            .ok_or_else(|| format!("Узел '{nid}' не имеет class_type"))?;
        if forbidden_types.contains(ct) || !allowed_types.contains(ct) {
            return Err(format!(
                "Запрещённый тип узла '{ct}' в узле '{nid}' (разрешён только встроенный граф sdxl_inpaint_v1)"
            ));
        }
        if ct == "SaveImage" {
            save_count += 1;
        }
        // Reject absolute paths or URLs anywhere in string inputs
        if let Some(inputs) = node_val["inputs"].as_object() {
            for (k, v) in inputs {
                if let Some(s) = v.as_str() {
                    let low = s.to_ascii_lowercase();
                    if low.contains("http://")
                        || low.contains("https://")
                        || low.contains("file://")
                        || low.contains("\\\\")
                        || (k != "text"
                            && (s.starts_with('/')
                                || s.contains("..")
                                || s.as_bytes().get(1) == Some(&b':')))
                    {
                        return Err(format!(
                            "Запрещённый путь или URL в входе '{k}' узла '{nid}'"
                        ));
                    }
                }
            }
        }
    }
    if save_count != 1 {
        return Err("Граф должен содержать ровно один выходной узел SaveImage".into());
    }
    for (nid, exp_ct) in expected_node_types {
        let got = obj[nid]["class_type"].as_str().unwrap_or("");
        if got != exp_ct {
            return Err(format!(
                "Узел '{nid}' должен иметь тип '{exp_ct}', получено '{got}'"
            ));
        }
    }
    if has_diff_diff && obj["10"]["class_type"].as_str() != Some("DifferentialDiffusion") {
        return Err("Узел '10' должен иметь тип 'DifferentialDiffusion'".into());
    }
    if has_clip_skip && obj["11"]["class_type"].as_str() != Some("CLIPSetLastLayer") {
        return Err("Узел '11' должен иметь тип 'CLIPSetLastLayer'".into());
    }
    if has_fooocus {
        if obj["12"]["class_type"].as_str() != Some("INPAINT_LoadFooocusInpaint") {
            return Err("Узел '12' должен иметь тип 'INPAINT_LoadFooocusInpaint'".into());
        }
        if obj["13"]["class_type"].as_str() != Some("INPAINT_ApplyFooocusInpaint") {
            return Err("Узел '13' должен иметь тип 'INPAINT_ApplyFooocusInpaint'".into());
        }
        let head = obj["12"]["inputs"]["head"].as_str().unwrap_or("");
        let patch = obj["12"]["inputs"]["patch"].as_str().unwrap_or("");
        if !super::transport::is_safe_flat_filename(head)
            || !super::transport::is_safe_flat_filename(patch)
        {
            return Err("Некорректные имена файлов Fooocus Inpaint в узле 12".into());
        }
    }
    if has_lora1 {
        if obj["14"]["class_type"].as_str() != Some("LoraLoader") {
            return Err("Узел '14' должен иметь тип 'LoraLoader'".into());
        }
        let ln = obj["14"]["inputs"]["lora_name"].as_str().unwrap_or("");
        validate_comfyui_checkpoint_id(ln)?;
    }
    if has_lora2 {
        if obj["15"]["class_type"].as_str() != Some("LoraLoader") {
            return Err("Узел '15' должен иметь тип 'LoraLoader'".into());
        }
        let ln = obj["15"]["inputs"]["lora_name"].as_str().unwrap_or("");
        validate_comfyui_checkpoint_id(ln)?;
    }
    if has_vpred && obj["16"]["class_type"].as_str() != Some("ModelSamplingDiscrete") {
        return Err("Узел '16' должен иметь тип 'ModelSamplingDiscrete'".into());
    }
    if has_cn {
        if obj["17"]["class_type"].as_str() != Some("ControlNetLoader") {
            return Err("Узел '17' должен иметь тип 'ControlNetLoader'".into());
        }
        if obj["18"]["class_type"].as_str() != Some("ControlNetApplyAdvanced") {
            return Err("Узел '18' должен иметь тип 'ControlNetApplyAdvanced'".into());
        }
        let cn_name = obj["17"]["inputs"]["control_net_name"].as_str().unwrap_or("");
        validate_comfyui_checkpoint_id(cn_name)?;
    }

    // Verify checkpoint is in probed allowed_checkpoints
    let ckpt = obj["1"]["inputs"]["ckpt_name"]
        .as_str()
        .ok_or_else(|| "Отсутствует ckpt_name в узле 1".to_string())?;
    validate_comfyui_checkpoint_id(ckpt)?;
    if !allowed_checkpoints.iter().any(|c| c == ckpt) {
        return Err(format!(
            "Чекпоинт '{ckpt}' отсутствует в проверенном списке моделей ComfyUI"
        ));
    }

    // Verify critical wiring (no swapped mask/image/VAE/SaveImage links!)
    let expect_link = |nid: &str, field: &str, src_id: &str, slot: u64| -> Result<(), String> {
        let arr = obj[nid]["inputs"][field]
            .as_array()
            .ok_or_else(|| format!("Ожидалась связь в узле '{nid}.{field}'"))?;
        if arr.len() != 2 || arr[0].as_str() != Some(src_id) || arr[1].as_u64() != Some(slot) {
            return Err(format!(
                "Неверная связь в узле '{nid}.{field}': ожидалось [{src_id}, {slot}]"
            ));
        }
        Ok(())
    };
    if has_lora1 {
        expect_link("14", "model", "1", 0)?;
        expect_link("14", "clip", "1", 1)?;
    }
    if has_lora2 {
        expect_link("15", "model", "14", 0)?;
        expect_link("15", "clip", "14", 1)?;
    }
    let after_lora = if has_lora2 {
        "15"
    } else if has_lora1 {
        "14"
    } else {
        "1"
    };
    if has_clip_skip {
        expect_link("11", "clip", after_lora, 1)?;
        expect_link("4", "clip", "11", 0)?;
        expect_link("5", "clip", "11", 0)?;
    } else {
        expect_link("4", "clip", after_lora, 1)?;
        expect_link("5", "clip", after_lora, 1)?;
    }
    expect_link("6", "positive", "4", 0)?;
    expect_link("6", "negative", "5", 0)?;
    expect_link("6", "vae", "1", 2)?;
    expect_link("6", "pixels", "2", 0)?;
    expect_link("6", "mask", "3", 1)?;
    if has_vpred {
        expect_link("16", "model", after_lora, 0)?;
    }
    let after_vpred = if has_vpred { "16" } else { after_lora };
    if has_fooocus {
        expect_link("13", "model", after_vpred, 0)?;
        expect_link("13", "patch", "12", 0)?;
        expect_link("13", "latent", "6", 2)?;
    }
    let after_fooocus = if has_fooocus { "13" } else { after_vpred };
    if has_diff_diff {
        expect_link("10", "model", after_fooocus, 0)?;
        expect_link("7", "model", "10", 0)?;
    } else {
        expect_link("7", "model", after_fooocus, 0)?;
    }
    if has_cn {
        expect_link("18", "positive", "6", 0)?;
        expect_link("18", "negative", "6", 1)?;
        expect_link("18", "control_net", "17", 0)?;
        expect_link("18", "image", "2", 0)?;
        expect_link("7", "positive", "18", 0)?;
        expect_link("7", "negative", "18", 1)?;
    } else {
        expect_link("7", "positive", "6", 0)?;
        expect_link("7", "negative", "6", 1)?;
    }
    expect_link("7", "latent_image", "6", if has_fooocus { 3 } else { 2 })?;
    expect_link("8", "samples", "7", 0)?;
    expect_link("8", "vae", "1", 2)?;
    expect_link("9", "images", "8", 0)?;

    // Verify KSampler parameter bounds
    let ks = &obj["7"]["inputs"];
    let steps = ks["steps"].as_u64().unwrap_or(0);
    let cfg = ks["cfg"].as_f64().unwrap_or(0.0);
    let denoise = ks["denoise"].as_f64().unwrap_or(0.0);
    let sampler = ks["sampler_name"].as_str().unwrap_or("");
    let scheduler = ks["scheduler"].as_str().unwrap_or("");
    if !(8..=50).contains(&steps) {
        return Err(format!("Параметр steps={steps} вне пределов 8..=50"));
    }
    if !(1.0..=12.0).contains(&cfg) {
        return Err(format!("Параметр cfg={cfg} вне пределов 1.0..=12.0"));
    }
    if !(0.2..=1.0).contains(&denoise) {
        return Err(format!("Параметр denoise={denoise} вне пределов 0.2..=1.0"));
    }
    if !ALLOWED_SAMPLERS.contains(&sampler) {
        return Err(format!("Недопустимый sampler_name '{sampler}'"));
    }
    if !ALLOWED_SCHEDULERS.contains(&scheduler) {
        return Err(format!("Недопустимый scheduler '{scheduler}'"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Mask Polarity (`1 - alpha`), Multiple-of-8 Padding & Inverse Transform
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ComfyCropTransform {
    /// Visible A-mask bounding rect `[x1, y1, x2, y2]` in page coordinates.
    pub mask_rect: [u32; 4],
    /// Context crop rect `[x1, y1, x2, y2]` in page coordinates (before multiple-of-8 padding).
    pub crop_rect: [u32; 4],
    pub crop_w: u32,
    pub crop_h: u32,
    pub pad_left: u32,
    pub pad_top: u32,
    pub pad_right: u32,
    pub pad_bottom: u32,
    /// Exact dimensions after padding (guaranteed divisible by 8).
    pub padded_w: u32,
    pub padded_h: u32,
    /// Dimensions actually uploaded to / downloaded from ComfyUI (upscaled to SDXL native ~1024px
    /// on full-size manga pages; equals `(padded_w, padded_h)` on small test/calibration crops).
    #[serde(default)]
    pub send_w: u32,
    #[serde(default)]
    pub send_h: u32,
}

impl ComfyCropTransform {
    pub(crate) fn expected_comfy_dims(&self) -> (u32, u32) {
        if self.send_w > 0 && self.send_h > 0 {
            (self.send_w, self.send_h)
        } else {
            (self.padded_w, self.padded_h)
        }
    }
}

fn box_blur_mask_u8_passes(
    src: &[u8],
    w: usize,
    h: usize,
    radius: usize,
    passes: usize,
) -> Vec<u8> {
    if radius == 0 || passes == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut cur = src.to_vec();
    let mut tmp = vec![0u8; w * h];
    for _ in 0..passes {
        // Horizontal pass
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius).min(w - 1);
                let mut sum = 0u32;
                for xi in x0..=x1 {
                    sum += cur[row + xi] as u32;
                }
                tmp[row + x] = (sum / (x1 - x0 + 1) as u32) as u8;
            }
        }
        // Vertical pass
        for y in 0..h {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(h - 1);
            let cnt = (y1 - y0 + 1) as u32;
            for x in 0..w {
                let mut sum = 0u32;
                for yi in y0..=y1 {
                    sum += tmp[yi * w + x] as u32;
                }
                cur[y * w + x] = (sum / cnt) as u8;
            }
        }
    }
    cur
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CensorPrepMode {
    /// Solid opaque black/white censor bars: erase inside mask with Laplace SOR before VAE encoding
    /// so bar pigment does not bleed through latents.
    #[default]
    OpaqueBar,
    /// Pixelated mosaic: preserves true low-frequency color & silhouette! Never wipe with Laplace;
    /// apply mask-local Gaussian-like smoothing to destroy square grid edges while keeping colors/shapes.
    Mosaic,
    /// Semi-transparent bar or white light-beam (manhwa): underlying lineart is partially visible!
    /// Never wipe or blur — preserve pixels for moderate-denoise refinement.
    Translucent,
}

impl CensorPrepMode {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::OpaqueBar => "opaque_bar",
            Self::Mosaic => "mosaic",
            Self::Translucent => "translucent",
        }
    }
}

/// Mask-local 3-pass separable box blur (Gaussian approximation, radius ~4 px) applied strictly
/// inside `mask_bin > 0`. Destroys hard mosaic square edges while preserving true underlying
/// skin tones, shadows, and silhouettes without altering any unmasked pixel!
fn smooth_mosaic_inside_mask(rgb: &mut [u8], mask_bin: &[u8], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 || radius == 0 || rgb.len() < w * h * 3 || mask_bin.len() < w * h {
        return;
    }
    let mut cur = rgb.to_vec();
    let mut tmp = vec![0u8; w * h * 3];
    for _pass in 0..3 {
        // Horizontal pass (only reading & writing pixels where mask_bin > 0)
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if mask_bin[idx] == 0 {
                    let o = idx * 3;
                    tmp[o] = cur[o];
                    tmp[o + 1] = cur[o + 1];
                    tmp[o + 2] = cur[o + 2];
                    continue;
                }
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius).min(w - 1);
                let mut sums = [0u32; 3];
                let mut cnt = 0u32;
                for nx in x0..=x1 {
                    let ni = row + nx;
                    if mask_bin[ni] > 0 {
                        let o = ni * 3;
                        sums[0] += cur[o] as u32;
                        sums[1] += cur[o + 1] as u32;
                        sums[2] += cur[o + 2] as u32;
                        cnt += 1;
                    }
                }
                let o = idx * 3;
                let denom = cnt.max(1);
                tmp[o] = ((sums[0] + denom / 2) / denom) as u8;
                tmp[o + 1] = ((sums[1] + denom / 2) / denom) as u8;
                tmp[o + 2] = ((sums[2] + denom / 2) / denom) as u8;
            }
        }
        // Vertical pass
        for y in 0..h {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if mask_bin[idx] == 0 {
                    continue;
                }
                let mut sums = [0u32; 3];
                let mut cnt = 0u32;
                for ny in y0..=y1 {
                    let ni = ny * w + x;
                    if mask_bin[ni] > 0 {
                        let o = ni * 3;
                        sums[0] += tmp[o] as u32;
                        sums[1] += tmp[o + 1] as u32;
                        sums[2] += tmp[o + 2] as u32;
                        cnt += 1;
                    }
                }
                let o = idx * 3;
                let denom = cnt.max(1);
                cur[o] = ((sums[0] + denom / 2) / denom) as u8;
                cur[o + 1] = ((sums[1] + denom / 2) / denom) as u8;
                cur[o + 2] = ((sums[2] + denom / 2) / denom) as u8;
            }
        }
    }
    for (i, &m) in mask_bin.iter().enumerate().take(w * h) {
        if m > 0 {
            let o = i * 3;
            rgb[o] = cur[o];
            rgb[o + 1] = cur[o + 1];
            rgb[o + 2] = cur[o + 2];
        }
    }
}

pub(crate) struct PreparedComfyInputs {
    pub transform: ComfyCropTransform,
    /// Pre-filled RGB crop sent to ComfyUI inpainting graph.
    pub crop_rgb_png: Vec<u8>,
    /// Un-erased original RGB context crop (used strictly for WD14 Tagger so it sees real surrounding art).
    pub raw_crop_rgb_png: Vec<u8>,
    /// ComfyUI `LoadImage` RGBA mask PNG where `alpha = 255 - mask_g` (`1 - alpha == mask_g`).
    pub comfy_mask_rgba_png: Vec<u8>,
    pub active_a_pixels: usize,
    /// Nonzero soft generator mask pixels on the padded grid before SDXL scaling.
    pub active_g_pixels: usize,
    pub generator_dilate_px: u8,
    pub soft_blur_px: u8,
    /// Un-erased panel crop rect used for WD14 (may be wider than SDXL `transform.crop_rect` when
    /// tight zooming inside a large manual panel frame!).
    pub wd14_crop_rect: [u32; 4],
}

/// Computes outward context crop + multiple-of-8 padding + ComfyUI `1 - alpha` RGBA mask PNG.
/// Rejects empty mask `A` or crops exceeding `MAX_COMFY_PADDED_DIM`.
pub(crate) fn prepare_comfy_inputs(
    base_full: &RgbImage,
    mask_a_full: &GrayImage,
    feather_px: u32,
) -> Result<PreparedComfyInputs, String> {
    prepare_comfy_inputs_with_context(base_full, mask_a_full, feather_px, None, false)
}

/// Keep the entire mask and user frame. Only the extra context may be trimmed to fit.
fn comfy_context_axis(
    mask_start: u32,
    mask_end: u32,
    page_size: u32,
    frame: Option<(u32, u32)>,
    target_side: u32,
) -> (u32, u32) {
    let (required_start, required_end, margin) = if let Some((start, end)) = frame {
        let start = start.min(page_size - 1);
        let end = end.clamp(start + 1, page_size);
        (start.min(mask_start), end.max(mask_end), 8)
    } else {
        (mask_start, mask_end, CONTEXT_MARGIN_PX)
    };
    let start = required_start.min(mask_start.saturating_sub(margin));
    let end = required_end.max(mask_end.saturating_add(margin).min(page_size));
    let required = required_end - required_start;
    if end - start > MAX_COMFY_PADDED_DIM && required <= MAX_COMFY_PADDED_DIM {
        let spare = MAX_COMFY_PADDED_DIM - required;
        let origin = required_start
            .saturating_sub(spare / 2)
            .clamp(start, end - MAX_COMFY_PADDED_DIM);
        return (origin, origin + MAX_COMFY_PADDED_DIM);
    }
    let target = target_side.min(page_size);
    if frame.is_none() && end - start < target {
        let extra = target - (end - start);
        let end = end.saturating_add(extra.div_ceil(2)).min(page_size);
        return (end.saturating_sub(target), end);
    }
    // Oversized required regions reach the usual dimension check without clipping.
    (start, end)
}

/// Extended input builder supporting:
/// - `explicit_context_rect`: optional user-drawn panel frame `[x0, y0, x1, y1]` so WD14 and SDXL
///   see strictly the chosen manga panel without neighboring panels bleeding into context/tags.
/// - adaptive auto-crop on full-size pages (`288..640 px` scaled to SDXL native `~1024 px`, up to `3.5x`)
///   so narrow censor bars get 3x–5x more SDXL latent resolution than a fixed `640x640` crop.
/// - `soft_diff_mask`: when `DifferentialDiffusion` / Fooocus is active and `feather_px == 0`,
///   gives the generator mask a subtle 2 px gradient while keeping `prefill_bin` and strict-A stitch untouched.
pub(crate) fn prepare_comfy_inputs_with_context(
    base_full: &RgbImage,
    mask_a_full: &GrayImage,
    feather_px: u32,
    explicit_context_rect: Option<[u32; 4]>,
    soft_diff_mask: bool,
) -> Result<PreparedComfyInputs, String> {
    prepare_comfy_inputs_for_mode(
        base_full,
        mask_a_full,
        feather_px,
        explicit_context_rect,
        soft_diff_mask,
        CensorPrepMode::OpaqueBar,
    )
}

/// RT-4: Mode-aware ComfyUI input preparation (`OpaqueBar`, `Mosaic`, `Translucent`).
/// - `OpaqueBar`: erases solid bars inside `mask_g` via Laplace SOR so bar pigment doesn't bleed.
/// - `Mosaic`: NEVER erases with Laplace; applies mask-local Gaussian smoothing to remove square grid
///   artifacts while keeping exact skin/shadow colors and silhouettes intact.
/// - `Translucent`: preserves underlying semi-transparent pixels untouched for moderate-denoise refinement.
pub(crate) fn prepare_comfy_inputs_for_mode(
    base_full: &RgbImage,
    mask_a_full: &GrayImage,
    feather_px: u32,
    explicit_context_rect: Option<[u32; 4]>,
    soft_diff_mask: bool,
    prep_mode: CensorPrepMode,
) -> Result<PreparedComfyInputs, String> {
    prepare_comfy_inputs_detailed(
        base_full,
        mask_a_full,
        feather_px,
        explicit_context_rect,
        soft_diff_mask,
        prep_mode,
        false,
    )
}

/// P0-2: Extended ComfyUI input builder that optionally separates the **WD14 panel crop** (using
/// full `explicit_context_rect` so the tagger sees the scene without adjacent panels) from a
/// **tight zoomed SDXL crop** clipped inside `explicit_context_rect` when `mask_a` covers `< 2.5%`
/// of a large manual frame (`> 420 px`), giving small bars 2.5×–3.5× latent resolution!
pub(crate) fn prepare_comfy_inputs_detailed(
    base_full: &RgbImage,
    mask_a_full: &GrayImage,
    feather_px: u32,
    explicit_context_rect: Option<[u32; 4]>,
    soft_diff_mask: bool,
    prep_mode: CensorPrepMode,
    tight_sdxl_zoom_within_panel: bool,
) -> Result<PreparedComfyInputs, String> {
    let (img_w, img_h) = base_full.dimensions();
    if mask_a_full.dimensions() != (img_w, img_h) {
        return Err("Размеры маски A не совпадают с размерами страницы".into());
    }
    // Find tight bounding box of non-zero mask A
    let mut min_x = img_w;
    let mut min_y = img_h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut active = 0usize;
    for y in 0..img_h {
        for x in 0..img_w {
            if mask_a_full.get_pixel(x, y)[0] > 0 {
                active += 1;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if active == 0 || min_x >= max_x || min_y >= max_y {
        return Err("Пустая маска A: нечего передавать в ComfyUI".into());
    }

    let target_side = if img_w >= 512 && img_h >= 512 {
        let mask_max = (max_x - min_x).max(max_y - min_y);
        mask_max.saturating_mul(5).clamp(288, 640)
    } else {
        0
    };
    let (panel_x1, panel_x2) = comfy_context_axis(
        min_x,
        max_x,
        img_w,
        explicit_context_rect.map(|r| (r[0], r[2])),
        target_side,
    );
    let (panel_y1, panel_y2) = comfy_context_axis(
        min_y,
        max_y,
        img_h,
        explicit_context_rect.map(|r| (r[1], r[3])),
        target_side,
    );
    let panel_w = panel_x2 - panel_x1;
    let panel_h = panel_y2 - panel_y1;
    let panel_area = (panel_w as usize).saturating_mul(panel_h as usize).max(1);
    let wd14_crop_rect = [panel_x1, panel_y1, panel_x2, panel_y2];

    // P0-2: When user drew a wide panel frame (`> 420 px`) around tiny bars (`< 2.5%` coverage),
    // keep the full panel for WD14, but zoom SDXL tightly around the mask clipped inside the panel!
    let (cx1, cy1, cx2, cy2) = if tight_sdxl_zoom_within_panel
        && explicit_context_rect.is_some()
        && img_w >= 512
        && img_h >= 512
        && panel_w.max(panel_h) > 420
        && active.saturating_mul(40) < panel_area
    {
        let mask_max = (max_x - min_x).max(max_y - min_y);
        let zoom_side = mask_max.saturating_mul(5).clamp(288, 448);
        let clamp_zoom = |m0: u32, m1: u32, p0: u32, p1: u32| -> (u32, u32) {
            let pspan = p1.saturating_sub(p0);
            let target = zoom_side.max(m1.saturating_sub(m0).saturating_add(96)).min(pspan);
            let mid = (m0 + m1) / 2;
            let mut z0 = mid.saturating_sub(target / 2).max(p0);
            let mut z1 = z0.saturating_add(target).min(p1);
            if z1 - z0 < target {
                z0 = z1.saturating_sub(target).max(p0);
            }
            z0 = z0.min(m0);
            z1 = z1.max(m1).min(p1);
            (z0, z1)
        };
        let (zx1, zx2) = clamp_zoom(min_x, max_x, panel_x1, panel_x2);
        let (zy1, zy2) = clamp_zoom(min_y, max_y, panel_y1, panel_y2);
        (zx1, zy1, zx2, zy2)
    } else {
        (panel_x1, panel_y1, panel_x2, panel_y2)
    };
    let crop_w = cx2 - cx1;
    let crop_h = cy2 - cy1;

    // Pad outwards to exact multiple of 8 (InpaintModelConditioning crops non-multiple-of-8!)
    let padded_w = crop_w.div_ceil(8).max(8) * 8;
    let padded_h = crop_h.div_ceil(8).max(8) * 8;
    if padded_w > MAX_COMFY_PADDED_DIM || padded_h > MAX_COMFY_PADDED_DIM {
        return Err(format!(
            "Кроп с полями ({padded_w}×{padded_h}) превышает предел {MAX_COMFY_PADDED_DIM}×{MAX_COMFY_PADDED_DIM} — уменьшите область маски"
        ));
    }
    let pad_total_x = padded_w - crop_w;
    let pad_total_y = padded_h - crop_h;
    let pad_left = pad_total_x / 2;
    let pad_right = pad_total_x - pad_left;
    let pad_top = pad_total_y / 2;
    let pad_bottom = pad_total_y - pad_top;

    // Extract base_crop and mask_a_crop
    let mut base_crop = RgbImage::new(crop_w, crop_h);
    let mut mask_a_crop = GrayImage::new(crop_w, crop_h);
    for y in 0..crop_h {
        for x in 0..crop_w {
            base_crop.put_pixel(x, y, *base_full.get_pixel(cx1 + x, cy1 + y));
            mask_a_crop.put_pixel(x, y, *mask_a_full.get_pixel(cx1 + x, cy1 + y));
        }
    }

    // Build edge-replicated padded RGB image + generator mask
    let mut padded_rgb = RgbImage::new(padded_w, padded_h);
    let mut gen_mask_padded = vec![0u8; (padded_w as usize) * (padded_h as usize)];
    let mut raw_a_padded = vec![0u8; (padded_w as usize) * (padded_h as usize)];
    let g_dilate = feather_px.clamp(0, 8) as i32;

    for py in 0..padded_h {
        let src_y = py.saturating_sub(pad_top).min(crop_h.saturating_sub(1));
        let in_y = py >= pad_top && py < pad_top + crop_h;
        for px in 0..padded_w {
            let src_x = px.saturating_sub(pad_left).min(crop_w.saturating_sub(1));
            let in_x = px >= pad_left && px < pad_left + crop_w;
            let rgb = *base_crop.get_pixel(src_x, src_y);
            padded_rgb.put_pixel(px, py, rgb);

            let raw_m: u8 = if in_x && in_y {
                mask_a_crop.get_pixel(src_x, src_y)[0]
            } else {
                0
            };
            let idx = (py as usize) * (padded_w as usize) + (px as usize);
            raw_a_padded[idx] = raw_m;

            let mut g_val = raw_m;
            if in_x && in_y && g_val == 0 && g_dilate > 0 {
                let sx = src_x as i32;
                let sy = src_y as i32;
                'ring: for dy in -g_dilate..=g_dilate {
                    for dx in -g_dilate..=g_dilate {
                        if dx * dx + dy * dy > g_dilate * g_dilate {
                            continue;
                        }
                        let nx = sx + dx;
                        let ny = sy + dy;
                        if nx >= 0 && ny >= 0 && (nx as u32) < crop_w && (ny as u32) < crop_h {
                            let nv = mask_a_crop.get_pixel(nx as u32, ny as u32)[0];
                            if nv > 0 {
                                g_val = nv;
                                break 'ring;
                            }
                        }
                    }
                }
            }
            gen_mask_padded[idx] = g_val;
        }
    }

    // P0-3: Smooth outward mask blur for DifferentialDiffusion.
    // When feather_px == 0 & soft_diff_mask == true, use a single 1-pass radius=1 blur (~1px halo)
    // instead of 3-pass radius=2 (±6px bloat!) so narrow bars don't double in generator mask size!
    let (blur_r, blur_passes) = if feather_px > 0 {
        (feather_px.clamp(2, 6) as usize, 3usize)
    } else if soft_diff_mask {
        (1usize, 1usize)
    } else {
        (0usize, 0usize)
    };
    let soft_blur_px = (blur_r * blur_passes).min(255) as u8;
    let soft_mask_padded = if blur_r > 0 {
        let mut blurred = box_blur_mask_u8_passes(
            &gen_mask_padded,
            padded_w as usize,
            padded_h as usize,
            blur_r,
            blur_passes,
        );
        for i in 0..blurred.len() {
            if raw_a_padded[i] > 0 {
                blurred[i] = blurred[i].max(raw_a_padded[i]);
            }
        }
        blurred
    } else {
        gen_mask_padded.clone()
    };

    // Encode un-erased panel crop for WD14 Tagger BEFORE Laplace prefill wipes the center
    let mut raw_crop_rgb_png = Vec::new();
    let wd14_crop = imageops::crop_imm(
        base_full,
        wd14_crop_rect[0],
        wd14_crop_rect[1],
        wd14_crop_rect[2] - wd14_crop_rect[0],
        wd14_crop_rect[3] - wd14_crop_rect[1],
    )
    .to_image();
    wd14_crop
        .write_to(&mut Cursor::new(&mut raw_crop_rgb_png), ImageFormat::Png)
        .map_err(|e| format!("Ошибка кодирования сырого кропа PNG: {e}"))?;

    // RT-4: Prepare masked pixels strictly according to censor type (unmasked pixels ALWAYS stay 100% untouched!).
    let prefill_bin: Vec<u8> = gen_mask_padded
        .iter()
        .map(|&v| if v > 0 { 255 } else { 0 })
        .collect();
    match prep_mode {
        CensorPrepMode::OpaqueBar => {
            // Pre-erase solid black/white censor bars strictly inside the masked region before VAE encoding
            // so dark/white bar pigment does not bleed through starting latents when denoise < 1.0.
            inpaint_laplace_sor(
                padded_rgb.as_mut(),
                &prefill_bin,
                padded_w as usize,
                padded_h as usize,
                120,
                1.75,
            );
        }
        CensorPrepMode::Mosaic => {
            // Preserve true low-frequency colors & shapes inside mosaic; smooth only the square grid edges!
            let mask_span = (max_x - min_x).max(max_y - min_y) as usize;
            let blur_radius = (mask_span / 40).clamp(3, 6);
            smooth_mosaic_inside_mask(
                padded_rgb.as_mut(),
                &prefill_bin,
                padded_w as usize,
                padded_h as usize,
                blur_radius,
            );
        }
        CensorPrepMode::Translucent => {
            // Keep semi-transparent bar / white light-beam pixels intact so SDXL refines faint lines underneath.
        }
    }

    // ComfyUI `LoadImage` computes `mask = 1.0 - alpha`!
    // mask=0 (keep untouched) -> alpha=255 (opaque); mask=255 (inpaint) -> alpha=0 (transparent).
    let mut padded_mask_rgba = RgbaImage::new(padded_w, padded_h);
    for py in 0..padded_h {
        for px in 0..padded_w {
            let rgb = *padded_rgb.get_pixel(px, py);
            let mv = soft_mask_padded[(py as usize) * (padded_w as usize) + (px as usize)];
            let alpha = 255u8.saturating_sub(mv);
            padded_mask_rgba.put_pixel(px, py, Rgba([rgb[0], rgb[1], rgb[2], alpha]));
        }
    }

    // Native SDXL 1024px Crop-and-Stitch upscaling on full-size manga pages (>= 512px) so
    // Illustrious/SDXL samples at its native ~1.05 MP sweet spot (up to 3.5x for compact crops!).
    let (send_w, send_h) = if img_w >= 512 && img_h >= 512 {
        let area = (padded_w as f64) * (padded_h as f64);
        let target_area = 1024.0 * 1024.0;
        if area < 920_000.0 {
            // Cap the common scale before rounding either axis to avoid stretching thin panels.
            let max_scale = f64::from(MAX_COMFY_PADDED_DIM) / f64::from(padded_w.max(padded_h));
            let s = (target_area / area).sqrt().min(3.5).min(max_scale);
            let sw = (((padded_w as f64 * s).round() as u32).div_ceil(8) * 8)
                .clamp(padded_w, MAX_COMFY_PADDED_DIM);
            let sh = (((padded_h as f64 * s).round() as u32).div_ceil(8) * 8)
                .clamp(padded_h, MAX_COMFY_PADDED_DIM);
            (sw, sh)
        } else {
            (padded_w, padded_h)
        }
    } else {
        (padded_w, padded_h)
    };

    let upload_rgb = if (send_w, send_h) != (padded_w, padded_h) {
        imageops::resize(&padded_rgb, send_w, send_h, imageops::FilterType::Lanczos3)
    } else {
        padded_rgb
    };
    let upload_mask = if (send_w, send_h) != (padded_w, padded_h) {
        imageops::resize(
            &padded_mask_rgba,
            send_w,
            send_h,
            imageops::FilterType::Triangle,
        )
    } else {
        padded_mask_rgba
    };

    let mut crop_rgb_png = Vec::new();
    upload_rgb
        .write_to(&mut Cursor::new(&mut crop_rgb_png), ImageFormat::Png)
        .map_err(|e| format!("Ошибка кодирования кропа PNG: {e}"))?;
    let mut comfy_mask_rgba_png = Vec::new();
    upload_mask
        .write_to(&mut Cursor::new(&mut comfy_mask_rgba_png), ImageFormat::Png)
        .map_err(|e| format!("Ошибка кодирования RGBA-маски PNG: {e}"))?;

    Ok(PreparedComfyInputs {
        transform: ComfyCropTransform {
            mask_rect: [min_x, min_y, max_x, max_y],
            crop_rect: [cx1, cy1, cx2, cy2],
            crop_w,
            crop_h,
            pad_left,
            pad_top,
            pad_right,
            pad_bottom,
            padded_w,
            padded_h,
            send_w,
            send_h,
        },
        crop_rgb_png,
        raw_crop_rgb_png,
        comfy_mask_rgba_png,
        active_a_pixels: active,
        active_g_pixels: soft_mask_padded.iter().filter(|&&v| v > 0).count(),
        generator_dilate_px: g_dilate as u8,
        soft_blur_px,
        wd14_crop_rect,
    })
}

/// Splits distant mask components (e.g., censor bars in top & bottom panels of one page whose combined
/// bounding box exceeds `512×512`) into up to 6 disjoint per-panel clusters so each cluster gets its
/// own high-resolution `~1024×1024` SDXL crop and accurate WD14 tags without hitting `MAX_COMFY_PADDED_DIM`.
/// If `explicit_context_rect` is set or the whole mask fits inside `512×512`, returns a single cluster.
pub(crate) fn split_mask_into_comfy_clusters(
    mask_full: &GrayImage,
    explicit_context_rect: Option<[u32; 4]>,
) -> Vec<GrayImage> {
    if explicit_context_rect.is_some() {
        return vec![mask_full.clone()];
    }
    let (w, h) = mask_full.dimensions();
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for y in 0..h {
        for x in 0..w {
            if mask_full.get_pixel(x, y)[0] > 0 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return vec![mask_full.clone()];
    }
    if (max_x - min_x) <= 512 && (max_y - min_y) <= 512 {
        return vec![mask_full.clone()];
    }

    // 8-connected components inside the tight bounding box
    let bw = (max_x - min_x) as usize;
    let bh = (max_y - min_y) as usize;
    let mut labels = vec![0u32; bw * bh];
    let mut comp_boxes: Vec<[u32; 4]> = Vec::new();
    let mut queue: Vec<(usize, usize)> = Vec::new();
    for ly in 0..bh {
        for lx in 0..bw {
            let idx = ly * bw + lx;
            if labels[idx] != 0 || mask_full.get_pixel(min_x + lx as u32, min_y + ly as u32)[0] == 0
            {
                continue;
            }
            let cid = (comp_boxes.len() + 1) as u32;
            labels[idx] = cid;
            queue.clear();
            queue.push((lx, ly));
            let mut bx0 = min_x + lx as u32;
            let mut by0 = min_y + ly as u32;
            let mut bx1 = bx0 + 1;
            let mut by1 = by0 + 1;
            let mut head = 0usize;
            while head < queue.len() {
                let (cx, cy) = queue[head];
                head += 1;
                let gx = min_x + cx as u32;
                let gy = min_y + cy as u32;
                bx0 = bx0.min(gx);
                by0 = by0.min(gy);
                bx1 = bx1.max(gx + 1);
                by1 = by1.max(gy + 1);
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = cx as i32 + dx;
                        let ny = cy as i32 + dy;
                        if nx < 0 || ny < 0 || nx as usize >= bw || ny as usize >= bh {
                            continue;
                        }
                        let nidx = ny as usize * bw + nx as usize;
                        if labels[nidx] == 0
                            && mask_full.get_pixel(min_x + nx as u32, min_y + ny as u32)[0] > 0
                        {
                            labels[nidx] = cid;
                            queue.push((nx as usize, ny as usize));
                        }
                    }
                }
            }
            comp_boxes.push([bx0, by0, bx1, by1]);
        }
    }
    if comp_boxes.len() <= 1 {
        return vec![mask_full.clone()];
    }

    // Greedily merge components within 80 px gap while merged cluster stays <= 512×512
    const GAP: u32 = 80;
    const MAX_DIM: u32 = 512;
    let n = comp_boxes.len();
    let mut comp_to_cluster = vec![0usize; n];
    let mut cluster_boxes: Vec<[u32; 4]> = Vec::new();
    let mut assigned = vec![false; n];
    for i in 0..n {
        if assigned[i] {
            continue;
        }
        let cl_idx = cluster_boxes.len();
        assigned[i] = true;
        comp_to_cluster[i] = cl_idx;
        let mut ubox = comp_boxes[i];
        loop {
            let mut changed = false;
            for j in 0..n {
                if assigned[j] {
                    continue;
                }
                let b = comp_boxes[j];
                let near_x =
                    b[0] <= ubox[2].saturating_add(GAP) && b[2].saturating_add(GAP) >= ubox[0];
                let near_y =
                    b[1] <= ubox[3].saturating_add(GAP) && b[3].saturating_add(GAP) >= ubox[1];
                if !near_x || !near_y {
                    continue;
                }
                let merged = [
                    ubox[0].min(b[0]),
                    ubox[1].min(b[1]),
                    ubox[2].max(b[2]),
                    ubox[3].max(b[3]),
                ];
                if (merged[2] - merged[0]) <= MAX_DIM && (merged[3] - merged[1]) <= MAX_DIM {
                    assigned[j] = true;
                    comp_to_cluster[j] = cl_idx;
                    ubox = merged;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        cluster_boxes.push(ubox);
    }

    if cluster_boxes.len() <= 1 || cluster_boxes.len() > 6 {
        return vec![mask_full.clone()];
    }

    let mut out: Vec<GrayImage> = (0..cluster_boxes.len())
        .map(|_| GrayImage::new(w, h))
        .collect();
    for ly in 0..bh {
        for lx in 0..bw {
            let cid = labels[ly * bw + lx];
            if cid > 0 {
                let cl_idx = comp_to_cluster[(cid - 1) as usize];
                let gx = min_x + lx as u32;
                let gy = min_y + ly as u32;
                out[cl_idx].put_pixel(gx, gy, *mask_full.get_pixel(gx, gy));
            }
        }
    }
    out
}

pub(crate) struct ComposedComfyResult {
    pub composed_full: RgbImage,
    pub changed_outside_a: usize,
    pub changed_inside_a: usize,
    pub metrics: R035Metrics,
}

/// RT-5.1: Harmonic low-frequency (Wavelet/Poisson-style) VAE color & luminance matcher.
/// Measures exact per-channel VAE drift `base - gen` on the unmasked ring immediately outside
/// mask `A` (1..=4 px), smoothly diffuses that low-frequency drift field inward across `A`, and
/// applies it strictly inside `A` — eliminating SDXL VAE tint/graying seams while preserving 100%
/// of sharp high-frequency ink lines. Automatically skips when the unmasked ring does not match
/// `base` (MAD > 28, e.g. synthetic constant-fill test buffers).
pub(crate) fn apply_vae_lowfreq_color_match(
    base_crop: &RgbImage,
    gen_crop: &mut RgbImage,
    mask_a_crop: &GrayImage,
) {
    let (cw_u, ch_u) = base_crop.dimensions();
    if cw_u < 3 || ch_u < 3 || gen_crop.dimensions() != (cw_u, ch_u) || mask_a_crop.dimensions() != (cw_u, ch_u) {
        return;
    }
    let cw = cw_u as usize;
    let ch = ch_u as usize;
    let mask_raw = mask_a_crop.as_raw();
    let base_raw = base_crop.as_raw();
    let gen_raw = gen_crop.as_raw();

    // Tight bbox of mask_a inside crop
    let mut mx0 = cw;
    let mut my0 = ch;
    let mut mx1 = 0usize;
    let mut my1 = 0usize;
    for y in 0..ch {
        let row = y * cw;
        for x in 0..cw {
            if mask_raw[row + x] > 0 {
                mx0 = mx0.min(x);
                my0 = my0.min(y);
                mx1 = mx1.max(x + 1);
                my1 = my1.max(y + 1);
            }
        }
    }
    if mx0 >= mx1 || my0 >= my1 {
        return;
    }

    // P0-3: Collect unmasked reference ring at distance 4..=10 px outside mask_a so we skip any
    // 1..=3 px soft-diff/feather halo and measure pure VAE color/luminance drift (`base - gen`)!
    // Falls back to 1..=4 px on tiny crops (< 32 px).
    let (d_min, d_max) = if cw >= 48 && ch >= 48 { (4usize, 10usize) } else { (1usize, 4usize) };
    let rx0 = mx0.saturating_sub(d_max);
    let ry0 = my0.saturating_sub(d_max);
    let rx1 = (mx1 + d_max).min(cw);
    let ry1 = (my1 + d_max).min(ch);
    let mut ring_abs_sum = 0.0f64;
    let mut ring_diff_sum = [0.0f64; 3];
    let mut ring_cnt = 0usize;

    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let idx = y * cw + x;
            if mask_raw[idx] > 0 {
                continue;
            }
            // Verify within d_max of mask_a AND outside inner halo (< d_min)
            let nx0 = x.saturating_sub(d_max).max(mx0);
            let nx1 = (x + d_max + 1).min(mx1);
            let ny0 = y.saturating_sub(d_max).max(my0);
            let ny1 = (y + d_max + 1).min(my1);
            let mut min_cheb = usize::MAX;
            for ny in ny0..ny1 {
                let nrow = ny * cw;
                let dy = ny.abs_diff(y);
                for nx in nx0..nx1 {
                    if mask_raw[nrow + nx] > 0 {
                        min_cheb = min_cheb.min(dy.max(nx.abs_diff(x)));
                    }
                }
            }
            if min_cheb < d_min || min_cheb > d_max {
                continue;
            }
            let o = idx * 3;
            for c in 0..3 {
                let d = base_raw[o + c] as f64 - gen_raw[o + c] as f64;
                ring_abs_sum += d.abs();
                ring_diff_sum[c] += d;
            }
            ring_cnt += 1;
        }
    }
    if ring_cnt < 8 {
        return;
    }
    let ring_mad = ring_abs_sum / (ring_cnt as f64 * 3.0);
    // Only apply when unmasked pixels genuinely come from VAE-encoding base_crop (skip unrelated buffers!)
    if ring_mad > 28.0 || ring_mad < 0.75 {
        return;
    }

    const MAX_SHIFT: f32 = 24.0;
    let mean_delta = [
        (ring_diff_sum[0] / ring_cnt as f64).clamp(-MAX_SHIFT as f64, MAX_SHIFT as f64) as f32,
        (ring_diff_sum[1] / ring_cnt as f64).clamp(-MAX_SHIFT as f64, MAX_SHIFT as f64) as f32,
        (ring_diff_sum[2] / ring_cnt as f64).clamp(-MAX_SHIFT as f64, MAX_SHIFT as f64) as f32,
    ];

    // Harmonic (Laplace SOR) diffusion of the 3-channel drift field strictly inside bbox [bx0..bx1) x [by0..by1)
    let bx0 = mx0.saturating_sub(1);
    let by0 = my0.saturating_sub(1);
    let bx1 = (mx1 + 1).min(cw);
    let by1 = (my1 + 1).min(ch);
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let mut drift = [vec![0.0f32; bw * bh], vec![0.0f32; bw * bh], vec![0.0f32; bw * bh]];
    let mut is_masked = vec![false; bw * bh];

    for ly in 0..bh {
        let gy = by0 + ly;
        for lx in 0..bw {
            let gx = bx0 + lx;
            let gidx = gy * cw + gx;
            let lidx = ly * bw + lx;
            if mask_raw[gidx] > 0 {
                is_masked[lidx] = true;
                for c in 0..3 {
                    drift[c][lidx] = mean_delta[c];
                }
            } else {
                let o = gidx * 3;
                for c in 0..3 {
                    let d = (base_raw[o + c] as f32 - gen_raw[o + c] as f32)
                        .clamp(-MAX_SHIFT, MAX_SHIFT);
                    drift[c][lidx] = d;
                }
            }
        }
    }

    let omega = 1.65f32;
    for _iter in 0..28 {
        for ly in 0..bh {
            for lx in 0..bw {
                let lidx = ly * bw + lx;
                if !is_masked[lidx] {
                    continue;
                }
                let mut cnt = 0.0f32;
                let mut sums = [0.0f32; 3];
                if lx > 0 {
                    cnt += 1.0;
                    for c in 0..3 {
                        sums[c] += drift[c][lidx - 1];
                    }
                }
                if lx + 1 < bw {
                    cnt += 1.0;
                    for c in 0..3 {
                        sums[c] += drift[c][lidx + 1];
                    }
                }
                if ly > 0 {
                    cnt += 1.0;
                    for c in 0..3 {
                        sums[c] += drift[c][lidx - bw];
                    }
                }
                if ly + 1 < bh {
                    cnt += 1.0;
                    for c in 0..3 {
                        sums[c] += drift[c][lidx + bw];
                    }
                }
                if cnt > 0.0 {
                    for c in 0..3 {
                        let target = sums[c] / cnt;
                        drift[c][lidx] = (drift[c][lidx] + omega * (target - drift[c][lidx]))
                            .clamp(-MAX_SHIFT, MAX_SHIFT);
                    }
                }
            }
        }
    }

    let gen_mut = gen_crop.as_mut();
    for ly in 0..bh {
        let gy = by0 + ly;
        for lx in 0..bw {
            let lidx = ly * bw + lx;
            if !is_masked[lidx] {
                continue;
            }
            let o = (gy * cw + (bx0 + lx)) * 3;
            for c in 0..3 {
                let v = (gen_mut[o + c] as f32 + drift[c][lidx])
                    .clamp(0.0, 255.0)
                    .round() as u8;
                gen_mut[o + c] = v;
            }
        }
    }
}

/// RT-5.2: Monochrome desaturation + gentle paper-white / ink-black anchor calibration strictly
/// inside `mask_full > 0` for black-and-white manga pages (leaving all pixels outside `mask_full`
/// 100% byte-identical!).
pub(crate) fn enforce_monochrome_inside_mask(
    composed_full: &mut RgbImage,
    base_full: &RgbImage,
    mask_full: &GrayImage,
) {
    let (pw, ph) = composed_full.dimensions();
    if base_full.dimensions() != (pw, ph) || mask_full.dimensions() != (pw, ph) {
        return;
    }
    let mut min_x = pw;
    let mut min_y = ph;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for y in 0..ph {
        for x in 0..pw {
            if mask_full.get_pixel(x, y)[0] > 0 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return;
    }

    // Measure reference paper white (p92) and ink black (p08) on the surrounding unmasked ring
    let rx0 = min_x.saturating_sub(16);
    let ry0 = min_y.saturating_sub(16);
    let rx1 = (max_x + 16).min(pw);
    let ry1 = (max_y + 16).min(ph);
    let mut ring_lums = Vec::new();
    let mut gen_lums = Vec::new();
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            if mask_full.get_pixel(x, y)[0] == 0 {
                let p = base_full.get_pixel(x, y);
                let l = ((77u32 * p[0] as u32 + 150u32 * p[1] as u32 + 29u32 * p[2] as u32) >> 8)
                    as u8;
                ring_lums.push(l);
            } else {
                let p = composed_full.get_pixel(x, y);
                let l = ((77u32 * p[0] as u32 + 150u32 * p[1] as u32 + 29u32 * p[2] as u32) >> 8)
                    as u8;
                gen_lums.push(l);
            }
        }
    }

    let mut white_lift = 0.0f32;
    let mut black_pull = 0.0f32;
    if ring_lums.len() >= 32 && gen_lums.len() >= 16 {
        ring_lums.sort_unstable();
        gen_lums.sort_unstable();
        let ring_p08 = ring_lums[(ring_lums.len() * 8) / 100];
        let ring_p92 = ring_lums[(ring_lums.len() * 92) / 100];
        let gen_p08 = gen_lums[(gen_lums.len() * 8) / 100];
        let gen_p92 = gen_lums[(gen_lums.len() * 92) / 100];
        if ring_p92 >= 210 && ring_p92.saturating_sub(ring_p08) >= 120 {
            if gen_p92 < ring_p92 && ring_p92.saturating_sub(gen_p92) <= 24 {
                white_lift = (ring_p92 - gen_p92).min(16) as f32;
            }
            if gen_p08 > ring_p08 && gen_p08.saturating_sub(ring_p08) <= 24 {
                black_pull = (gen_p08 - ring_p08).min(16) as f32;
            }
        }
    }

    for y in min_y..max_y {
        for x in min_x..max_x {
            if mask_full.get_pixel(x, y)[0] == 0 {
                continue;
            }
            let p = composed_full.get_pixel_mut(x, y);
            let lum =
                ((77u32 * p[0] as u32 + 150u32 * p[1] as u32 + 29u32 * p[2] as u32) >> 8) as f32;
            let mut adj = lum;
            if white_lift > 0.0 && lum > 160.0 {
                let t = ((lum - 160.0) / 80.0).clamp(0.0, 1.0);
                adj += white_lift * t;
            }
            if black_pull > 0.0 && lum < 96.0 {
                let t = ((96.0 - lum) / 80.0).clamp(0.0, 1.0);
                adj -= black_pull * t;
            }
            let out_l = adj.clamp(0.0, 255.0).round() as u8;
            p[0] = out_l;
            p[1] = out_l;
            p[2] = out_l;
        }
    }
}

/// Applies inverse transform (downscales from SDXL 1024px if upscaled, strips multiple-of-8 padding),
/// runs harmonic low-frequency VAE color matching (RT-5.1), and blends ComfyUI generated pixels
/// strictly inside allowed mask `A` using `blend_candidate_strict_a` (guaranteeing `changed_outside_a == 0`).
pub(crate) fn compose_comfy_output(
    base_full: &RgbImage,
    mask_a_full: &GrayImage,
    transform: &ComfyCropTransform,
    returned_padded: &RgbImage,
    feather_px: u32,
) -> Result<ComposedComfyResult, String> {
    let (exp_w, exp_h) = transform.expected_comfy_dims();
    if returned_padded.dimensions() != (exp_w, exp_h) {
        return Err(format!(
            "Размеры выхода ComfyUI {:?} не совпадают с ожидаемыми {exp_w}×{exp_h}",
            returned_padded.dimensions(),
        ));
    }
    let scaled_back;
    let padded_ref = if (exp_w, exp_h) != (transform.padded_w, transform.padded_h) {
        scaled_back = imageops::resize(
            returned_padded,
            transform.padded_w,
            transform.padded_h,
            imageops::FilterType::Lanczos3,
        );
        &scaled_back
    } else {
        returned_padded
    };
    // 1. Inverse transform: strip multiple-of-8 padding back to exact crop_w × crop_h
    let mut unpadded = RgbImage::new(transform.crop_w, transform.crop_h);
    let mut base_crop = RgbImage::new(transform.crop_w, transform.crop_h);
    let mut mask_a_crop = GrayImage::new(transform.crop_w, transform.crop_h);
    let [cx1, cy1, _, _] = transform.crop_rect;
    for y in 0..transform.crop_h {
        for x in 0..transform.crop_w {
            unpadded.put_pixel(
                x,
                y,
                *padded_ref.get_pixel(transform.pad_left + x, transform.pad_top + y),
            );
            base_crop.put_pixel(x, y, *base_full.get_pixel(cx1 + x, cy1 + y));
            mask_a_crop.put_pixel(x, y, *mask_a_full.get_pixel(cx1 + x, cy1 + y));
        }
    }

    // 1.5. RT-5.1: Harmonic low-frequency VAE color & luminance alignment strictly inside mask A
    apply_vae_lowfreq_color_match(&base_crop, &mut unpadded, &mask_a_crop);

    // 2. Strict A-mask blend (zero feather outside A; holes stay byte-identical to base_full!)
    let (fw, fh) = base_full.dimensions();
    let crop_rect_i32 = [
        cx1 as i32,
        cy1 as i32,
        (cx1 + transform.crop_w) as i32,
        (cy1 + transform.crop_h) as i32,
    ];
    let (blended_bytes, outside_crop) = blend_candidate_strict_a(
        base_crop.as_raw(),
        unpadded.as_raw(),
        mask_a_crop.as_raw(),
        crop_rect_i32,
        fw as usize,
        fh as usize,
        feather_px.min(12) as u8,
    );
    if outside_crop != 0 {
        return Err(format!(
            "Нарушение инварианта маски A: {outside_crop} пикселей изменено вне A"
        ));
    }

    // 3. Paste strictly back into an independent copy of base_full and verify full-page invariance
    let mut composed_full = base_full.clone();
    let cw = transform.crop_w as usize;
    let ch = transform.crop_h as usize;
    for y in 0..transform.crop_h {
        for x in 0..transform.crop_w {
            if mask_a_crop.get_pixel(x, y)[0] > 0 {
                let off = (y as usize * cw + x as usize) * 3;
                composed_full.put_pixel(
                    cx1 + x,
                    cy1 + y,
                    image::Rgb([
                        blended_bytes[off],
                        blended_bytes[off + 1],
                        blended_bytes[off + 2],
                    ]),
                );
            }
        }
    }

    let mut changed_outside_a = 0usize;
    let mut changed_inside_a = 0usize;
    for y in 0..fh {
        for x in 0..fw {
            let diff = composed_full.get_pixel(x, y) != base_full.get_pixel(x, y);
            if diff {
                if mask_a_full.get_pixel(x, y)[0] == 0 {
                    changed_outside_a += 1;
                } else {
                    changed_inside_a += 1;
                }
            }
        }
    }
    if changed_outside_a != 0 {
        return Err(format!(
            "Нарушение инварианта полной страницы: {changed_outside_a} изменённых пикселей вне A"
        ));
    }
    let analysis = analyze_art_ring(base_crop.as_raw(), mask_a_crop.as_raw(), cw, ch);
    let metrics = compute_r035_metrics(
        &blended_bytes,
        mask_a_crop.as_raw(),
        cw,
        ch,
        changed_outside_a,
        &analysis,
    );
    Ok(ComposedComfyResult {
        composed_full,
        changed_outside_a,
        changed_inside_a,
        metrics,
    })
}

#[cfg(test)]
fn simulate_comfy_load_image_mask(mask_rgba_png: &[u8]) -> Result<GrayImage, String> {
    let rgba = image::load_from_memory_with_format(mask_rgba_png, ImageFormat::Png)
        .map_err(|e| e.to_string())?
        .to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = GrayImage::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let alpha = rgba.get_pixel(x, y)[3];
            // Exact ComfyUI LoadImage formula: mask = 1 - alpha
            out.put_pixel(x, y, image::Luma([255u8.saturating_sub(alpha)]));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};

    #[test]
    fn ma14_2_grid_mask_polarity_alpha_mult8_and_inverse_transform() {
        // Asymmetric grid with non-multiple-of-8 size (93×61), corner mark at (2,2),
        // interior hole [44..50, 20..28], and 0 / 128 / 255 mask values!
        let mut base = RgbImage::from_pixel(93, 61, Rgb([220, 218, 214]));
        // Unique asymmetric corner marker outside A
        base.put_pixel(2, 2, Rgb([15, 240, 30]));
        // Interior hole marker
        for y in 20..28 {
            for x in 44..50 {
                base.put_pixel(x, y, Rgb([250, 10, 250]));
            }
        }
        let mut mask_a = GrayImage::new(93, 61);
        for y in 12..46 {
            for x in 20..72 {
                if (44..50).contains(&x) && (20..28).contains(&y) {
                    continue; // hole stays 0!
                }
                let val = if x < 30 { 128 } else { 255 };
                mask_a.put_pixel(x, y, Luma([val]));
            }
        }

        let prep = prepare_comfy_inputs(&base, &mask_a, 0).unwrap();
        // Padded dimensions MUST be exact multiples of 8!
        assert_eq!(prep.transform.padded_w % 8, 0);
        assert_eq!(prep.transform.padded_h % 8, 0);

        // Verify ComfyUI LoadImage polarity (`1 - alpha`) recovers 0, 128, 255 at exact coordinates!
        let decoded_mask = simulate_comfy_load_image_mask(&prep.comfy_mask_rgba_png).unwrap();
        let [cx1, cy1, _, _] = prep.transform.crop_rect;
        let to_pad = |px: u32, py: u32| {
            (
                prep.transform.pad_left + (px - cx1),
                prep.transform.pad_top + (py - cy1),
            )
        };
        // Corner outside A -> 0
        let (c_x, c_y) = to_pad(2, 2);
        assert_eq!(decoded_mask.get_pixel(c_x, c_y)[0], 0);
        // Interior hole -> 0
        let (h_x, h_y) = to_pad(46, 23);
        assert_eq!(decoded_mask.get_pixel(h_x, h_y)[0], 0);
        // Half-weight region -> 128
        let (m_x, m_y) = to_pad(25, 30);
        assert_eq!(decoded_mask.get_pixel(m_x, m_y)[0], 128);
        // Full-weight region -> 255
        let (f_x, f_y) = to_pad(60, 30);
        assert_eq!(decoded_mask.get_pixel(f_x, f_y)[0], 255);

        // Simulate aggressive ComfyUI generator repainting EVERY pixel of padded image to [40, 80, 120]
        let fake_comfy_out = RgbImage::from_pixel(
            prep.transform.padded_w,
            prep.transform.padded_h,
            Rgb([40, 80, 120]),
        );
        let composed =
            compose_comfy_output(&base, &mask_a, &prep.transform, &fake_comfy_out, 2).unwrap();
        assert_eq!(composed.changed_outside_a, 0);
        assert!(composed.changed_inside_a > 0);
        // Asymmetric corner mark & hole pixel MUST remain byte-identical!
        assert_eq!(*composed.composed_full.get_pixel(2, 2), Rgb([15, 240, 30]));
        assert_eq!(
            *composed.composed_full.get_pixel(46, 23),
            Rgb([250, 10, 250])
        );
        // Inside A pixel changed
        assert_ne!(
            *composed.composed_full.get_pixel(60, 30),
            *base.get_pixel(60, 30)
        );
    }

    #[test]
    fn ma14_2_validator_rejects_bad_node_unlisted_checkpoint_and_urls() {
        let params = ComfyInpaintParams {
            checkpoint: "sdxl_inpaint_v1.safetensors".into(),
            ..Default::default()
        };
        let mut g = build_sdxl_inpaint_graph(&params, "in.png", "mask.png", "miko_out").unwrap();
        let allowed = vec!["sdxl_inpaint_v1.safetensors".to_string()];
        validate_comfy_graph(&g, &allowed).unwrap();

        // Unlisted checkpoint -> rejected
        assert!(validate_comfy_graph(&g, &["other.safetensors".to_string()]).is_err());

        // Forbidden network node -> rejected
        let mut g_net = g.clone();
        g_net["2"]["class_type"] = json!("LoadImageFromUrl");
        assert!(validate_comfy_graph(&g_net, &allowed).is_err());

        // Absolute path injection -> rejected
        let mut g_path = g.clone();
        g_path["2"]["inputs"]["image"] = json!("C:\\secret\\file.png");
        assert!(validate_comfy_graph(&g_path, &allowed).is_err());

        // Swapped wiring -> rejected
        g["6"]["inputs"]["mask"] = json!(["2", 0]);
        assert!(validate_comfy_graph(&g, &allowed).is_err());
    }

    #[test]
    fn separated_bars_keep_original_pixels_between_them_despite_generator_expansion() {
        let mut base = RgbImage::from_pixel(128, 128, Rgb([210, 220, 230]));
        let mut mask = GrayImage::new(128, 128);
        for y in (48..54).chain(58..64) {
            for x in 20..108 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        base.put_pixel(60, 55, Rgb([1, 2, 3]));
        let prep = prepare_comfy_inputs(&base, &mask, 3).unwrap();
        let g = simulate_comfy_load_image_mask(&prep.comfy_mask_rgba_png).unwrap();
        assert_eq!(prep.generator_dilate_px, 3);
        assert_eq!(prep.active_a_pixels, 88 * 12);
        assert_eq!(prep.active_g_pixels, g.pixels().filter(|p| p[0] > 0).count());
        assert!(prep.active_g_pixels > prep.active_a_pixels);
        assert!(g.get_pixel(60, 55)[0] > 0);
        // Even a generator that repaints all of G must never change the gap.
        let fake = RgbImage::from_pixel(128, 128, Rgb([90, 80, 70]));
        let out = compose_comfy_output(&base, &mask, &prep.transform, &fake, 3).unwrap();
        assert_eq!(out.changed_outside_a, 0);
        assert!(out.changed_inside_a > 0);
        assert_eq!(out.composed_full.get_pixel(60, 55), base.get_pixel(60, 55));
    }

    #[test]
    fn sdxl_small_censor_bar_on_full_page_gets_rich_context_with_zero_outside_changes() {
        let base = RgbImage::from_pixel(1000, 1400, Rgb([230, 228, 224]));
        let mut mask_a = GrayImage::new(1000, 1400);
        for y in 650..710 {
            for x in 420..560 {
                mask_a.put_pixel(x, y, Luma([255]));
            }
        }
        let prep = prepare_comfy_inputs(&base, &mask_a, 3).unwrap();
        assert!(prep.transform.padded_w >= 640);
        assert!(prep.transform.padded_h >= 640);
        let (sw, sh) = prep.transform.expected_comfy_dims();
        assert!(sw >= 960 && sh >= 960, "expected SDXL native ~1024 upscale, got {sw}x{sh}");
        assert_eq!(sw % 8, 0);
        assert_eq!(sh % 8, 0);
        let fake = RgbImage::from_pixel(sw, sh, Rgb([90, 80, 70]));
        let comp = compose_comfy_output(&base, &mask_a, &prep.transform, &fake, 3).unwrap();
        assert_eq!(comp.changed_outside_a, 0);
        assert!(comp.changed_inside_a > 0);
    }

    #[test]
    fn enhanced_graph_with_differential_diffusion_and_clip_skip_validates() {
        let params = ComfyInpaintParams {
            checkpoint: "SDXL\\waiIllustriousSDXL_v170.safetensors".into(),
            ..Default::default()
        };
        let g = build_sdxl_inpaint_graph_with_opts(&params, "in.png", "mask.png", "miko_out", true, true).unwrap();
        let allowed = vec!["SDXL\\waiIllustriousSDXL_v170.safetensors".to_string()];
        validate_comfy_graph(&g, &allowed).unwrap();
        assert_eq!(g["10"]["class_type"].as_str(), Some("DifferentialDiffusion"));
        assert_eq!(g["11"]["class_type"].as_str(), Some("CLIPSetLastLayer"));
        assert_eq!(g["7"]["inputs"]["model"], json!(["10", 0]));
        assert_eq!(g["4"]["inputs"]["clip"], json!(["11", 0]));
    }

    #[test]
    fn fooocus_inpaint_graph_validates_and_rejects_partial_nodes() {
        let params = ComfyInpaintParams {
            checkpoint: "SDXL\\waiIllustriousSDXL_v170.safetensors".into(),
            denoise: 0.9,
            ..Default::default()
        };
        let opts = SdxlGraphOptions {
            use_differential_diffusion: true,
            use_clip_skip_2: true,
            fooocus: Some(FooocusInpaintFiles {
                head: "fooocus_inpaint_head.pth".into(),
                patch: "inpaint_v26.fooocus.patch".into(),
            }),
            ..Default::default()
        };
        let g = build_sdxl_inpaint_graph_full(&params, "in.png", "mask.png", "miko_out", &opts)
            .unwrap();
        let allowed = vec!["SDXL\\waiIllustriousSDXL_v170.safetensors".to_string()];
        validate_comfy_graph(&g, &allowed).unwrap();
        assert_eq!(
            g["6"]["class_type"].as_str(),
            Some("INPAINT_VAEEncodeInpaintConditioning")
        );
        assert_eq!(g["12"]["class_type"].as_str(), Some("INPAINT_LoadFooocusInpaint"));
        assert_eq!(g["13"]["class_type"].as_str(), Some("INPAINT_ApplyFooocusInpaint"));
        assert_eq!(g["13"]["inputs"]["latent"], json!(["6", 2]));
        assert_eq!(g["7"]["inputs"]["latent_image"], json!(["6", 3]));
        assert_eq!(g["7"]["inputs"]["denoise"], json!(params.denoise));
        assert_eq!(g["10"]["inputs"]["model"], json!(["13", 0]));
        assert_eq!(g["7"]["inputs"]["model"], json!(["10", 0]));

        // Partial Fooocus (missing node 13) MUST be rejected
        let mut partial = g.clone();
        partial.as_object_mut().unwrap().remove("13");
        assert!(validate_comfy_graph(&partial, &allowed).is_err());
    }

    #[test]
    fn wd14_tagger_graph_and_tag_cleaner_strip_censor_noise() {
        let g = build_wd14_tagger_graph("miko_wd14.png", "wd-swinv2-tagger-v3").unwrap();
        validate_wd14_tagger_graph(&g).unwrap();
        assert_eq!(g["2"]["class_type"].as_str(), Some("WD14Tagger|pysssss"));

        let cleaned = clean_wd14_tags_for_decensor(
            "1girl, solo, blush, open_mouth, 1boy, hetero, multiple_boys, glasses, belt, hood, 2boys, bar_censor, censored, mosaic_censoring, hand, breasts, speech_bubble, monochrome, greyscale, japanese_text, thighs, lying, black_bar",
        );
        assert!(cleaned.contains("hetero"));
        assert!(cleaned.contains("hand"));
        assert!(cleaned.contains("breasts"));
        assert!(cleaned.contains("thighs"));
        assert!(cleaned.contains("lying"));
        // Face/crowd/prop/censor tags MUST be stripped so SDXL never draws faces/glasses/hoods/extra people inside the mask!
        for banned in [
            "1girl",
            "1boy",
            "2boys",
            "multiple boys",
            "blush",
            "open mouth",
            "glasses",
            "belt",
            "hood",
            "censor",
            "black bar",
            "speech bubble",
            "monochrome",
        ] {
            assert!(
                !cleaned.contains(banned),
                "inpaint-unsafe tag '{banned}' leaked into: {cleaned}"
            );
        }
    }

    #[test]
    fn adaptive_small_bar_crop_uses_compact_window_and_soft_diff_mask() {
        let base = RgbImage::from_pixel(1000, 1400, Rgb([232, 230, 226]));
        let mut mask_a = GrayImage::new(1000, 1400);
        // Tiny 24x9 censor bar
        for y in 700..709 {
            for x in 480..504 {
                mask_a.put_pixel(x, y, Luma([255]));
            }
        }
        let prep = prepare_comfy_inputs_with_context(&base, &mask_a, 0, None, true).unwrap();
        assert_eq!(prep.transform.crop_w, 288);
        assert_eq!(prep.transform.crop_h, 288);
        let (sw, sh) = prep.transform.expected_comfy_dims();
        assert!(sw >= 960 && sh >= 960, "expected ~1024 SDXL upscale, got {sw}x{sh}");
        // Soft diff mask adds subtle blurred gradient around mask A while strict-A stitching keeps outside_a == 0
        assert!(prep.active_g_pixels > prep.active_a_pixels);
        let fake = RgbImage::from_pixel(sw, sh, Rgb([110, 100, 95]));
        let comp = compose_comfy_output(&base, &mask_a, &prep.transform, &fake, 0).unwrap();
        assert_eq!(comp.changed_outside_a, 0);
        assert_eq!(comp.changed_inside_a, 24 * 9);
    }

    #[test]
    fn tall_mask_trims_context_without_losing_any_selected_pixels() {
        // Recorded failure: 592×1448 with 2119 marked pixels became 720×1568 after margins.
        let base = RgbImage::new(900, 1604);
        let mut mask = GrayImage::new(900, 1604);
        for y in 100..1548 {
            mask.put_pixel(100, y, Luma([255]));
        }
        for x in 101..692 {
            mask.put_pixel(x, 1547, Luma([255]));
        }
        for x in 101..181 {
            mask.put_pixel(x, 1546, Luma([255]));
        }
        let prep = prepare_comfy_inputs(&base, &mask, 0).unwrap();
        assert_eq!(prep.transform.mask_rect, [100, 100, 692, 1548]);
        assert_eq!(prep.transform.crop_rect, [36, 56, 756, 1592]);
        assert_eq!(prep.transform.expected_comfy_dims(), (720, 1536));
        assert_eq!(prep.active_a_pixels, 2119);
        assert_eq!(prep.active_g_pixels, 2119);
        let fake = RgbImage::from_pixel(720, 1536, Rgb([255; 3]));
        let out = compose_comfy_output(&base, &mask, &prep.transform, &fake, 0).unwrap();
        assert_eq!(out.changed_inside_a, 2119);
        assert_eq!(out.changed_outside_a, 0);
    }

    #[test]
    fn full_size_frame_keeps_its_edges_and_oversized_regions_are_rejected() {
        // The optional 8 px safety margin cannot displace either edge of a 1536 px frame.
        assert_eq!(
            comfy_context_axis(101, 130, 1800, Some((100, 1636)), 288),
            (100, 1636)
        );
        let base = RgbImage::new(16, 1600);
        let mut mask = GrayImage::new(16, 1600);
        mask.put_pixel(8, 10, Luma([255]));
        let frame = Some([0, 20, 16, 1556]);
        assert!(prepare_comfy_inputs_with_context(&base, &mask, 0, frame, false).is_err());
        mask.put_pixel(8, 1546, Luma([255]));
        assert!(prepare_comfy_inputs(&base, &mask, 0).is_err());
    }

    #[test]
    fn thin_manual_frame_uses_one_scale_for_both_axes() {
        let base = RgbImage::new(640, 1200);
        let mut mask = GrayImage::new(640, 1200);
        mask.put_pixel(140, 240, Luma([255]));
        let frame = [100, 100, 228, 1124];
        let prep = prepare_comfy_inputs_with_context(&base, &mask, 0, Some(frame), false).unwrap();
        assert_eq!(prep.transform.crop_rect, frame);
        assert_eq!(prep.transform.expected_comfy_dims(), (192, 1536));
    }

    #[test]
    fn explicit_context_rect_limits_crop_and_unions_mask_safely() {
        let base = RgbImage::from_pixel(1000, 1400, Rgb([220, 220, 220]));
        let mut mask_a = GrayImage::new(1000, 1400);
        for y in 200..220 {
            for x in 300..360 {
                mask_a.put_pixel(x, y, Luma([255]));
            }
        }
        // User drew exact panel [100, 100, 480, 500]
        let prep = prepare_comfy_inputs_with_context(
            &base,
            &mask_a,
            0,
            Some([100, 100, 480, 500]),
            true,
        )
        .unwrap();
        assert_eq!(prep.transform.crop_rect, [100, 100, 480, 500]);
        assert_eq!(prep.transform.crop_w, 380);
        assert_eq!(prep.transform.crop_h, 400);
    }

    #[test]
    fn split_mask_into_comfy_clusters_splits_distant_panels_and_preserves_manual_context() {
        let mut mask = GrayImage::new(1000, 1500);
        // Top panel bar
        for y in 120..140 {
            for x in 200..360 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Bottom panel bar (>1000 px away)
        for y in 1200..1220 {
            for x in 500..660 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let clusters = split_mask_into_comfy_clusters(&mask, None);
        assert_eq!(clusters.len(), 2, "distant panels must split into 2 independent clusters");
        let total_orig: usize = mask.pixels().filter(|p| p[0] > 0).count();
        let mut union_count = 0usize;
        for y in 0..1500 {
            for x in 0..1000 {
                let c0 = clusters[0].get_pixel(x, y)[0] > 0;
                let c1 = clusters[1].get_pixel(x, y)[0] > 0;
                assert!(!(c0 && c1), "clusters must be strictly disjoint");
                if c0 || c1 {
                    union_count += 1;
                }
            }
        }
        assert_eq!(union_count, total_orig);

        // When user explicitly draws a context_rect, keep single cluster
        let single = split_mask_into_comfy_clusters(&mask, Some([100, 100, 700, 1300]));
        assert_eq!(single.len(), 1);
    }

    #[test]
    fn rt4_mosaic_and_translucent_preserve_signal_instead_of_laplace_erasing() {
        // White paper around a masked region containing a distinct red/pink mosaic block + faint line!
        let mut base = RgbImage::from_pixel(128, 128, Rgb([235, 235, 235]));
        let mut mask = GrayImage::new(128, 128);
        for y in 40..88 {
            for x in 40..88 {
                mask.put_pixel(x, y, Luma([255]));
                // Checkerboard mosaic blocks of warm skin & rose shadow (strongly distinct from gray 235!)
                let bx = (x - 40) / 8;
                let by = (y - 40) / 8;
                let px = if (bx + by) % 2 == 0 {
                    Rgb([220, 140, 130])
                } else {
                    Rgb([180, 90, 95])
                };
                base.put_pixel(x, y, px);
            }
        }
        // Faint dark contour line inside region (simulating visible lineart under translucent bar)
        for x in 44..84 {
            base.put_pixel(x, 64, Rgb([70, 50, 55]));
        }

        let prep_bar = prepare_comfy_inputs_for_mode(&base, &mask, 0, None, false, CensorPrepMode::OpaqueBar).unwrap();
        let prep_mos = prepare_comfy_inputs_for_mode(&base, &mask, 0, None, false, CensorPrepMode::Mosaic).unwrap();
        let prep_trn = prepare_comfy_inputs_for_mode(&base, &mask, 0, None, false, CensorPrepMode::Translucent).unwrap();

        let img_bar = image::load_from_memory(&prep_bar.crop_rgb_png).unwrap().to_rgb8();
        let img_mos = image::load_from_memory(&prep_mos.crop_rgb_png).unwrap().to_rgb8();
        let img_trn = image::load_from_memory(&prep_trn.crop_rgb_png).unwrap().to_rgb8();

        let cx = prep_bar.transform.pad_left + (64 - prep_bar.transform.crop_rect[0]);
        let cy = prep_bar.transform.pad_top + (64 - prep_bar.transform.crop_rect[1]);
        let p_bar = img_bar.get_pixel(cx, cy);
        let p_mos = img_mos.get_pixel(cx, cy);
        let p_trn = img_trn.get_pixel(cx, cy);

        // OpaqueBar wipes everything to near-white background (235, 235, 235) -> zero red chroma!
        assert!(p_bar[0].abs_diff(p_bar[2]) <= 4, "OpaqueBar Laplace wipes color to paper: {p_bar:?}");
        // Mosaic preserves warm pink/rose chroma (R >> B) while smoothing hard block steps!
        assert!(p_mos[0] > p_mos[2] + 50, "Mosaic MUST preserve underlying skin/rose chroma: {p_mos:?}");
        // Translucent keeps the exact faint dark contour line pixel (70, 50, 55) intact!
        assert_eq!(*p_trn, Rgb([70, 50, 55]), "Translucent MUST preserve visible contour pixel untouched");
        // Unmasked corner stays byte-identical across all 3 modes
        assert_eq!(*img_mos.get_pixel(2, 2), Rgb([235, 235, 235]));
        assert_eq!(*img_trn.get_pixel(2, 2), Rgb([235, 235, 235]));
    }

    #[test]
    fn rt5_harmonic_vae_color_match_removes_yellow_tint_and_preserves_sharp_ink() {
        // Original clean white paper (248, 248, 248) with a masked region in the middle
        let base = RgbImage::from_pixel(64, 64, Rgb([248, 248, 248]));
        let mut mask = GrayImage::new(64, 64);
        for y in 20..44 {
            for x in 20..44 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        // Simulate SDXL VAE decoded crop with yellowish/gray shift (-12 R, -14 G, -20 B) + crisp black ink line inside mask
        let mut gen = RgbImage::from_pixel(64, 64, Rgb([236, 234, 228]));
        for x in 24..40 {
            gen.put_pixel(x, 32, Rgb([14, 14, 14]));
        }

        apply_vae_lowfreq_color_match(&base, &mut gen, &mask);

        // Paper inside mask snaps cleanly back to original white (248, 248, 248)!
        let paper_px = *gen.get_pixel(30, 26);
        assert!(
            paper_px[0].abs_diff(248) <= 2
                && paper_px[1].abs_diff(248) <= 2
                && paper_px[2].abs_diff(248) <= 2,
            "expected paper inside mask to match (248,248,248), got {paper_px:?}"
        );
        // Sharp ink line remains dark and crisp (high frequency preserved!)
        let ink_px = *gen.get_pixel(32, 32);
        assert!(ink_px[0] <= 40 && ink_px[1] <= 40 && ink_px[2] <= 40, "ink stayed dark: {ink_px:?}");
        // Outside mask pixels were not modified by apply_vae_lowfreq_color_match
        assert_eq!(*gen.get_pixel(4, 4), Rgb([236, 234, 228]));
    }

    #[test]
    fn rt5_monochrome_enforcer_strips_color_and_calibrates_paper_and_ink_anchors() {
        // High-contrast B&W manga page: 252 white paper + 10 black ink lines outside mask
        let mut base = RgbImage::from_pixel(80, 80, Rgb([252, 252, 252]));
        for y in 0..80 {
            for x in 0..12 {
                base.put_pixel(x, y, Rgb([10, 10, 10]));
            }
        }
        let mut mask = GrayImage::new(80, 80);
        for y in 24..56 {
            for x in 24..56 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let mut composed = base.clone();
        // Muddy warm-tinted generated output inside mask: paper ~238, ink ~26 with sepia tint
        for y in 24..56 {
            for x in 24..56 {
                let px = if y < 30 {
                    Rgb([34, 24, 20]) // muddy sepia ink
                } else {
                    Rgb([242, 237, 228]) // muddy cream paper
                };
                composed.put_pixel(x, y, px);
            }
        }

        enforce_monochrome_inside_mask(&mut composed, &base, &mask);

        // Inside mask: strictly R==G==B, paper lifted closer to 252, ink pulled darker toward 10!
        let p_paper = *composed.get_pixel(40, 40);
        assert_eq!(p_paper[0], p_paper[1]);
        assert_eq!(p_paper[1], p_paper[2]);
        assert!(p_paper[0] >= 248, "muddy paper lifted toward 252: {p_paper:?}");

        let p_ink = *composed.get_pixel(40, 26);
        assert_eq!(p_ink[0], p_ink[1]);
        assert_eq!(p_ink[1], p_ink[2]);
        assert!(p_ink[0] <= 18, "washed ink pulled darker toward 10: {p_ink:?}");

        // Outside mask: 100% byte-identical!
        assert_eq!(*composed.get_pixel(5, 5), Rgb([10, 10, 10]));
        assert_eq!(*composed.get_pixel(70, 70), Rgb([252, 252, 252]));
    }

    #[test]
    fn rt8_modular_graph_supports_loras_vpred_controlnet_and_lanpaint_strictly() {
        assert!(is_vpred_checkpoint("SDXL\\NoobAI-XL-Vpred-1.0.safetensors"));
        assert!(!is_vpred_checkpoint("SDXL\\waiIllustriousSDXL_v170.safetensors"));

        let ckpt = "SDXL\\NoobAI-XL-Vpred-1.0.safetensors";
        let params = ComfyInpaintParams {
            checkpoint: ckpt.into(),
            cfg: 4.5,
            denoise: 0.72,
            ..Default::default()
        };
        let opts = SdxlGraphOptions {
            use_differential_diffusion: true,
            use_clip_skip_2: true,
            fooocus: None,
            loras: vec![
                LoraSlot {
                    name: "SDXL\\decensor_v2.safetensors".into(),
                    strength_model: 0.8,
                    strength_clip: 0.8,
                },
                LoraSlot {
                    name: "SDXL\\screentone_fix.safetensors".into(),
                    strength_model: 0.5,
                    strength_clip: 0.5,
                },
            ],
            use_vpred_sampling: true,
            controlnet: Some(ControlNetOpt {
                model_name: "xinsir-controlnet-tile-sdxl-1.0.safetensors".into(),
                strength: 0.55,
                start_percent: 0.0,
                end_percent: 0.65,
            }),
            use_lanpaint: true,
            vae_decode_tiled_keys: None,
        };
        let g = build_sdxl_inpaint_graph_full(&params, "in.png", "mask.png", "miko_out", &opts)
            .unwrap();
        let allowed = vec![ckpt.to_string()];
        validate_comfy_graph(&g, &allowed).unwrap();

        assert_eq!(g["14"]["class_type"].as_str(), Some("LoraLoader"));
        assert_eq!(g["15"]["class_type"].as_str(), Some("LoraLoader"));
        assert_eq!(g["11"]["inputs"]["clip"], json!(["15", 1]));
        assert_eq!(g["16"]["class_type"].as_str(), Some("ModelSamplingDiscrete"));
        assert_eq!(g["16"]["inputs"]["model"], json!(["15", 0]));
        assert_eq!(g["10"]["inputs"]["model"], json!(["16", 0]));
        assert_eq!(g["17"]["class_type"].as_str(), Some("ControlNetLoader"));
        assert_eq!(g["18"]["class_type"].as_str(), Some("ControlNetApplyAdvanced"));
        assert_eq!(g["7"]["class_type"].as_str(), Some("LanPaint_KSampler"));
        assert_eq!(g["7"]["inputs"]["positive"], json!(["18", 0]));
        assert_eq!(g["7"]["inputs"]["negative"], json!(["18", 1]));

        // Partial ControlNet (missing node 18) MUST be rejected
        let mut bad_cn = g.clone();
        bad_cn.as_object_mut().unwrap().remove("18");
        assert!(validate_comfy_graph(&bad_cn, &allowed).is_err());

        // Path traversal in LoRA name MUST be rejected
        let mut bad_lora = g.clone();
        bad_lora["14"]["inputs"]["lora_name"] = json!("..\\secret.safetensors");
        assert!(validate_comfy_graph(&bad_lora, &allowed).is_err());
    }

    #[test]
    fn tight_sdxl_zoom_within_large_manual_panel_keeps_full_wd14_crop_and_sharp_soft_blur() {
        let base = RgbImage::from_pixel(1000, 1400, Rgb([240, 240, 240]));
        let mut mask = GrayImage::new(1000, 1400);
        // Tiny bar cluster 52x40 inside a large 546x569 manual frame (0.3% coverage!)
        for y in 420..460 {
            for x in 320..372 {
                mask.put_pixel(x, y, Luma([255]));
            }
        }
        let panel = [100, 150, 646, 719];
        let prep = prepare_comfy_inputs_detailed(
            &base,
            &mask,
            0,
            Some(panel),
            true,
            CensorPrepMode::OpaqueBar,
            true,
        )
        .unwrap();
        // WD14 must keep the full manual panel for rich scene context
        assert_eq!(prep.wd14_crop_rect, panel);
        // SDXL crop must zoom tightly inside the manual panel (never exceeding panel bounds!)
        assert!(prep.transform.crop_rect[0] >= panel[0]);
        assert!(prep.transform.crop_rect[1] >= panel[1]);
        assert!(prep.transform.crop_rect[2] <= panel[2]);
        assert!(prep.transform.crop_rect[3] <= panel[3]);
        assert!(
            prep.transform.crop_w < 460 && prep.transform.crop_h < 460,
            "expected tight SDXL zoom inside large panel, got {}x{}",
            prep.transform.crop_w,
            prep.transform.crop_h
        );
        // P0-3: feather=0 + soft_diff_mask=true must use 1-pass radius-1 blur (not ±6 px bloat!)
        assert_eq!(prep.soft_blur_px, 1);
        assert!(
            prep.active_g_pixels < prep.active_a_pixels * 3 / 2,
            "1-pass blur should not bloat mask G excessively: A={}, G={}",
            prep.active_a_pixels,
            prep.active_g_pixels
        );
    }

    #[test]
    fn vae_decode_tiled_and_expanded_wd14_anatomy_tags_work() {
        let ckpt = "SDXL\\waiIllustriousSDXL_v170.safetensors";
        let params = ComfyInpaintParams {
            checkpoint: ckpt.into(),
            ..Default::default()
        };
        let opts = SdxlGraphOptions {
            vae_decode_tiled_keys: Some(vec![
                "tile_size".into(),
                "overlap".into(),
                "temporal_size".into(),
                "temporal_overlap".into(),
            ]),
            ..Default::default()
        };
        let g = build_sdxl_inpaint_graph_full(&params, "in.png", "mask.png", "miko_out", &opts)
            .unwrap();
        validate_comfy_graph(&g, &[ckpt.to_string()]).unwrap();
        assert_eq!(g["8"]["class_type"].as_str(), Some("VAEDecodeTiled"));
        assert_eq!(g["8"]["inputs"]["tile_size"], json!(512));

        let cleaned = clean_wd14_tags_for_decensor(
            "1girl, spread pussy, anus, sex from behind, censored, bar censor, text, speech bubble",
        );
        assert!(cleaned.contains("spread pussy"), "got: {cleaned}");
        assert!(cleaned.contains("anus"), "got: {cleaned}");
        assert!(cleaned.contains("sex from behind"), "got: {cleaned}");
        assert!(!cleaned.contains("censored"), "got: {cleaned}");
        assert!(!cleaned.contains("speech bubble"), "got: {cleaned}");
    }
}
