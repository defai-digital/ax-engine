use super::*;

pub(crate) struct ModelFamily {
    pub(crate) family_name: &'static str,
    pub(crate) tensor_map: &'static [(&'static str, TensorMapping)],
    pub(crate) extra_tensor_map: Option<&'static [(&'static str, TensorMapping)]>,
    pub(crate) uses_language_model_prefix: bool,
    /// DiffusionGemma stores tensors under `model.decoder.*` instead of `model.*`.
    pub(crate) uses_decoder_prefix: bool,
}

pub(crate) fn config_has_moe_experts(config: &serde_json::Value, model_type: &str) -> bool {
    arch_u64(config, model_type, "num_experts")
        .or_else(|| arch_u64(config, model_type, "num_local_experts"))
        .or_else(|| arch_u64(config, model_type, "n_routed_experts"))
        .is_some_and(|n| n > 0)
}

pub(crate) fn model_family_for_type(
    model_type: &str,
    config: &serde_json::Value,
) -> Result<ModelFamily, ConvertError> {
    match model_type {
        "qwen3" => Ok(ModelFamily {
            family_name: "qwen3",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // `qwen3_5_moe_text` is the Qwen 3.8 text MoE alias. It maps onto the
        // same qwen3_5 family forward as `qwen3_5_moe`; identity gating for
        // 2.4T-class packs happens at the artifact/manifest layer (expert
        // stream manifest), never by silently reclassifying the certified
        // Qwen 3.6 35B-A3B config signature.
        "qwen3_5" | "qwen3.5" | "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_5_text" => {
            Ok(ModelFamily {
                family_name: "qwen3_5",
                tensor_map: HF_STANDARD_TENSOR_MAP,
                extra_tensor_map: if matches!(
                    model_type,
                    "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_5_text"
                ) || config_has_moe_experts(config, model_type)
                {
                    Some(QWEN3_MOE_EXTRA_TENSOR_MAP)
                } else {
                    None
                },
                uses_language_model_prefix: true,
                uses_decoder_prefix: false,
            })
        }
        "qwen3_next" | "qwen3.6" | "qwen3_6" => Ok(ModelFamily {
            family_name: "qwen3_next",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(QWEN3_MOE_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        "qwen3_moe" => Ok(ModelFamily {
            family_name: "qwen3",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(QWEN3_MOE_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // Hy-MT2. Keep a distinct family: the router, expert bias, shared
        // expert, and scaling-factor config keys are not Qwen3-MoE names.
        // The standard layer path still owns the forward (QK-norm, dense
        // layer 0, sigmoid MoE on later layers).
        "hy_v3" => Ok(ModelFamily {
            family_name: "hy_v3",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(HY_V3_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // Keep family_name distinct: standard Gemma 4 is Certified; unified
        // multimodal packages are Compatible until they earn their own cert
        // evidence (DI-W0-002: never inherit gemma4 Certified via rename).
        "gemma4" => Ok(ModelFamily {
            family_name: "gemma4",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        "gemma4_unified" | "gemma4_unified_text" => Ok(ModelFamily {
            family_name: "gemma4_unified",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(GEMMA4_UNIFIED_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        // Gemma 4 E2B/E4B encoder-based VL (WS-V1): text backbone + ViT/Conformer.
        // Until dedicated tower roles land, tower tensors are fail-loud via
        // DroppedTensorLedger; family label is gemma4_vl for capability gating.
        "gemma4_vl" | "gemma4-vl" => Ok(ModelFamily {
            family_name: "gemma4_vl",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(GEMMA4_UNIFIED_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        "gemma4_assistant" => Ok(ModelFamily {
            family_name: "gemma4_assistant",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(GEMMA4_ASSISTANT_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // Qwen3-VL dense / MoE (WS-V2): nested text_config + vision tower.
        "qwen3_vl" | "qwen3-vl" | "qwen3_vl_text" => Ok(ModelFamily {
            family_name: "qwen3_vl",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(QWEN3_VL_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        "qwen3_vl_moe" | "qwen3-vl-moe" => Ok(ModelFamily {
            family_name: "qwen3_vl_moe",
            // MoE expert maps; vision globals/layers resolved via match_qwen3_vl_vision_layer
            // and QWEN3_VL_EXTRA_TENSOR_MAP in resolve_tensor_mapping.
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(QWEN3_MOE_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        // MiniCPM-V 4.6: Qwen3.5 hybrid text backbone plus a SigLIP tower,
        // mid-tower VitMerger, and final pixel-shuffle merger.
        "minicpmv4_6" => Ok(ModelFamily {
            family_name: "minicpmv4_6",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        // EmbeddingGemma 2 has a distinct projection-only PLE encoder.
        "embedding_gemma2" | "embedding_gemma2_text" => Ok(ModelFamily {
            family_name: "embedding_gemma2",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // EmbeddingGemma-300m: Gemma3 text backbone (model.layers.* standard map)
        // with a sentence-transformers Dense head (dense.0/dense.1).
        "gemma3_text" | "embeddinggemma" => Ok(ModelFamily {
            family_name: "embeddinggemma",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(EMBEDDINGGEMMA_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        "diffusion_gemma" => Ok(ModelFamily {
            family_name: "diffusion_gemma",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: true,
            uses_decoder_prefix: true,
        }),
        "glm4_moe_lite" => Ok(ModelFamily {
            family_name: "glm4_moe_lite",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(GLM4_MOE_LITE_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        "llama" => Ok(ModelFamily {
            family_name: "llama3",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // Classic Mistral dense (Ministral, Devstral, Nemo) uses model.layers.*.
        // Mistral 3 multimodal text towers (Mistral Small 3.x) use language_model.model.*.
        // Enable both maps via uses_language_model_prefix; standard map is always tried first.
        "mistral" | "mistral3" | "ministral3" => Ok(ModelFamily {
            family_name: "mistral3",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        // Nemotron 3 Embed: Ministral-3 encoder, bare or model.-prefixed layers,
        // mean-pool embed path (no Dense head). Detected via resolve_model_type.
        "nemotron_embed" | "nemotron3_embed" => Ok(ModelFamily {
            family_name: "nemotron_embed",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        "mixtral" => Ok(ModelFamily {
            family_name: "mixtral",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(MIXTRAL_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        "deepseek_v3" | "deepseek_v32" => Ok(ModelFamily {
            family_name: "deepseek_v3",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(DEEPSEEK_V3_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // DeepSeek V4 (Flash): bare `layers.N.…` HF layout with hyper-connection,
        // compressor/indexer, and hash-routing tensors (see
        // match_deepseek_v4_tensor for the prefix handling).
        "deepseek_v4" => Ok(ModelFamily {
            family_name: "deepseek_v4",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(DEEPSEEK_V4_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        "llama4" => Ok(ModelFamily {
            family_name: "llama4",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(LLAMA4_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        "gpt_oss" => Ok(ModelFamily {
            family_name: "gpt_oss",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(GPT_OSS_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // Nemotron-H hybrid Mamba-2 + GQA + ReLU² MoE (Nemotron 3 Nano, …).
        // Weights live under `backbone.layers.*.mixer.*` (see NEMOTRON_H_TENSOR_MAP).
        "nemotron_h" | "nemotron_h_nano_omni" => Ok(ModelFamily {
            family_name: "nemotron_h",
            tensor_map: NEMOTRON_H_TENSOR_MAP,
            extra_tensor_map: None,
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // Unlimited-OCR / DeepSeek-OCR: language_model.* MoE SWA tower + vision/sam/projector.
        "unlimited_ocr" | "unlimited-ocr" | "deepseekocr" => Ok(ModelFamily {
            family_name: if unlimited_ocr2_config_from_hf(config, model_type)?.is_some() {
                "unlimited_ocr2"
            } else {
                "unlimited_ocr"
            },
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(UNLIMITED_OCR_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        // OpenAI/MLX Whisper uses a dedicated encoder-decoder runtime. Tensor
        // names are preserved as `Other` by `match_tensor` instead of being
        // forced through the decoder-only language-model role schema.
        "whisper" => Ok(ModelFamily {
            family_name: "whisper",
            tensor_map: &[],
            extra_tensor_map: None,
            uses_language_model_prefix: false,
            uses_decoder_prefix: false,
        }),
        // Muse-Glimmer: dense Gemma-like text tower under language_model.* plus
        // a Perception Encoder. Convert maps the language path including the
        // separate attention output gate; the dedicated muse_glimmer route
        // implements gated attention, centered sandwich norms, iRoPE, and
        // softcapped scaled logits.
        "minimax_m3" | "minimax_m3_vl" => Ok(ModelFamily {
            family_name: "minimax_m3",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(MINIMAX_M3_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        "muse_glimmer" | "muse_glimmer_text" => Ok(ModelFamily {
            family_name: "muse_glimmer",
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(MUSE_GLIMMER_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        // Qwen 3.8 Flash Next (`qwen4_exp`): convert maps tensors and n-gram
        // contract notes. Runtime stays not-ready until a dedicated trunk exists.
        // Never remap onto qwen3_5 / Super-class 2.4T.
        "qwen4_exp" | "qwen4_exp_text" | "qwen4_moe" => Ok(ModelFamily {
            family_name: if model_type == "qwen4_moe" {
                "qwen4_moe"
            } else {
                "qwen4_exp"
            },
            tensor_map: HF_STANDARD_TENSOR_MAP,
            extra_tensor_map: Some(QWEN3_MOE_EXTRA_TENSOR_MAP),
            uses_language_model_prefix: true,
            uses_decoder_prefix: false,
        }),
        other => Err(ConvertError::UnsupportedModelType {
            model_type: other.to_string(),
        }),
    }
}
