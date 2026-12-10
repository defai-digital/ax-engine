use super::*;

// ---------------------------------------------------------------------------
// Config parsing
// ---------------------------------------------------------------------------

pub(crate) fn load_hf_config(model_dir: &Path) -> Result<serde_json::Value, ConvertError> {
    let config_path = model_dir.join("config.json");
    let bytes = fs::read(&config_path).map_err(|source| ConvertError::ReadFile {
        path: config_path.clone(),
        source,
    })?;
    // Some HF / mlx-community configs emit non-JSON tokens (Infinity, NaN) for
    // time_step_limit and similar fields. Sanitize before serde_json parse.
    let text = String::from_utf8_lossy(&bytes);
    let sanitized = sanitize_nonstandard_json_numbers(&text);
    serde_json::from_str(&sanitized).map_err(|source| ConvertError::ParseJson {
        path: config_path,
        source,
    })
}

/// Replace bare `Infinity` / `-Infinity` / `NaN` tokens with null so serde_json
/// can parse HF configs that use Python-style float literals.
pub(crate) fn sanitize_nonstandard_json_numbers(text: &str) -> String {
    // Word-boundary replacements avoid touching strings that merely contain
    // those substrings as identifiers. Iteration is by char (never bytes) so
    // multi-byte UTF-8 survives, and string-state tracking keeps quoted values
    // like "NaN" verbatim.
    let mut out = String::with_capacity(text.len());
    let mut in_string = false;
    let mut chars = text.char_indices().peekable();
    while let Some((i, ch)) = chars.next() {
        if in_string {
            out.push(ch);
            match ch {
                // Escapes pass through verbatim so an escaped quote does not
                // end the string early.
                '\\' => {
                    if let Some((_, escaped)) = chars.next() {
                        out.push(escaped);
                    }
                }
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        if ch == '"' {
            in_string = true;
            out.push(ch);
            continue;
        }
        let rest = &text[i..];
        let token = ["-Infinity", "Infinity", "NaN"].iter().find(|token| {
            if !rest.starts_with(**token) {
                return false;
            }
            let before_ok = i == 0
                || !text[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c: char| c.is_ascii_alphanumeric());
            let after_ok = rest[token.len()..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_ascii_alphanumeric());
            before_ok && after_ok
        });
        if let Some(token) = token {
            out.push_str("null");
            for _ in 0..token.len() - 1 {
                chars.next();
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub(crate) fn resolve_model_type(config: &serde_json::Value) -> Result<String, ConvertError> {
    let raw = config
        .get("model_type")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or(ConvertError::MissingConfigField {
            field: "model_type",
        })?;
    // Normalize hyphenated HF types to snake_case family labels.
    let normalized = match raw.as_str() {
        "unlimited-ocr" => "unlimited_ocr".to_string(),
        "NemotronH_Nano_Omni_Reasoning_V3" => "nemotron_h_nano_omni".to_string(),
        "nemotron3_embed" | "nemotron_embed" => "nemotron_embed".to_string(),
        model_type if model_type != "qwen4_exp_text" && is_qwen4_exp_family(model_type) => {
            "qwen4_exp".to_string()
        }
        other => other.to_string(),
    };
    // Nemotron 3 Embed ships as Ministral3Model with encoder-embedding signals.
    if is_nemotron_embed_config(config, &normalized) {
        return Ok("nemotron_embed".to_string());
    }
    Ok(normalized)
}

pub(crate) struct ArchitectureParams {
    pub(crate) layer_count: u32,
    pub(crate) hidden_size: u32,
    pub(crate) intermediate_size: u32,
    pub(crate) attention_head_count: u32,
    pub(crate) attention_head_dim: u32,
    pub(crate) kv_head_count: u32,
    pub(crate) vocab_size: u32,
}

/// Whether this model type nests architecture params under `text_config`.
pub(crate) fn uses_text_config(model_type: &str) -> bool {
    matches!(
        model_type,
        "embedding_gemma2" | "embedding_gemma2_text" | "gemma4"
            | "gemma4_unified"
            | "gemma4_unified_text"
            | "gemma4_vl"
            | "gemma4-vl"
            | "gemma4_assistant"
            | "diffusion_gemma"
            | "llama4"
            | "qwen3_5"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen3_5_text"
            | "qwen3_next"
            | "qwen3_6"
            | "qwen3.5"
            | "qwen3.6"
            | "qwen3_vl"
            | "qwen3-vl"
            | "qwen3_vl_moe"
            | "qwen3-vl-moe"
            | "minicpmv4_6"
            | "nemotron_h_nano_omni"
            | "mistral3"
            // Unlimited-OCR nests language fields under language_config (alias text_config).
            | "unlimited-ocr"
            | "unlimited_ocr"
            | "deepseekocr"
            | "muse_glimmer"
            | "muse_glimmer_text"
            | "minimax_m3"
            | "minimax_m3_vl"
            | "qwen4_exp"
            | "qwen4_exp_text"
            | "qwen4_moe"
    )
}

pub(crate) fn is_minimax_m3(model_type: &str) -> bool {
    matches!(model_type, "minimax_m3" | "minimax_m3_vl")
}

/// Count leading dense (0) entries in MiniMax `moe_layer_freq`.
pub(crate) fn minimax_first_dense_layers(
    config: &serde_json::Value,
    model_type: &str,
) -> Option<u32> {
    let freq = config.get("moe_layer_freq").or_else(|| {
        if uses_text_config(model_type) {
            config
                .get("text_config")
                .and_then(|tc| tc.get("moe_layer_freq"))
        } else {
            None
        }
    })?;
    if let Some(n) = freq.as_u64().and_then(u64_to_u32) {
        return Some(n);
    }
    let arr = freq.as_array()?;
    let n = arr.iter().take_while(|v| v.as_u64() == Some(0)).count();
    u32::try_from(n).ok()
}

pub(crate) fn is_muse_glimmer_model_type(model_type: &str) -> bool {
    matches!(model_type, "muse_glimmer" | "muse_glimmer_text")
}

/// Unlimited-OCR / DeepSeek-OCR multimodal MoE language tower.
pub(crate) fn is_unlimited_ocr(model_type: &str) -> bool {
    matches!(
        model_type,
        "unlimited-ocr" | "unlimited_ocr" | "deepseekocr"
    )
}

/// Resolve the released sparse attention contract using the converter's layer count.
pub fn unlimited_ocr2_config_from_hf(
    config: &serde_json::Value,
    model_type: &str,
) -> Result<Option<crate::unlimited_ocr2::UnlimitedOcr2Config>, ConvertError> {
    let layers = arch_u64(config, model_type, "num_hidden_layers")
        .and_then(|layers| usize::try_from(layers).ok())
        .unwrap_or(0);
    crate::unlimited_ocr2::UnlimitedOcr2Config::from_hf(config, layers).map_err(|message| {
        ConvertError::InvalidModelContract {
            model_type: model_type.into(),
            message: format!("Unlimited-OCR-2 SR-SWA: {message}"),
        }
    })
}

/// Reject second-generation sparse attention before the v1 mapper can drop
/// routing weights and produce a plausible but semantically different graph.
pub(crate) fn validate_unlimited_ocr_attention(
    config: &serde_json::Value,
    model_type: &str,
    tensor_names: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<(), ConvertError> {
    if !is_unlimited_ocr(model_type) {
        return Ok(());
    }
    if unlimited_ocr2_config_from_hf(config, model_type)?.is_some() {
        return Ok(());
    }
    let sparse_weights = tensor_names.into_iter().any(|name| {
        let name = name.as_ref();
        name.contains(".self_attn.dash_router.") || name.contains(".self_attn.indexer.")
    });
    if sparse_weights {
        return Err(ConvertError::InvalidModelContract {
            model_type: model_type.into(),
            message:
                "Unlimited-OCR-2 SR-SWA routing tensors require an explicit supported sparse config"
                    .into(),
        });
    }
    Ok(())
}

pub(crate) fn is_qwen3_5_family(model_type: &str) -> bool {
    matches!(
        model_type,
        "qwen3_5" | "qwen3.5" | "qwen3_5_moe" | "qwen3_5_moe_text" | "qwen3_5_text" | "minicpmv4_6"
    )
}

/// Recognize the Qwen4Exp trunk's canonical and legacy Hugging Face model types.
pub fn is_qwen4_exp_family(model_type: &str) -> bool {
    matches!(
        model_type,
        "qwen4_exp"
            | "qwen4_exp_text"
            | "qwen4-exp"
            | "qwen3.8-flash-next"
            | "qwen3_8_flash_next"
            | "qwen38_flash_next"
            | "qwen38-flash-next"
    )
}

/// Match the published Flash Next text geometry across its MLX weight formats.
pub fn has_qwen38_flash_next_geometry(config: &serde_json::Value) -> bool {
    [
        ("num_hidden_layers", 48),
        ("hidden_size", 2560),
        ("num_experts", 512),
        ("num_experts_per_tok", 10),
        ("ngram_size", 3),
    ]
    .into_iter()
    .all(|(field, expected)| arch_u64(config, "qwen4_exp", field) == Some(expected))
}

pub(crate) fn is_qwen_gated_delta_family(model_type: &str) -> bool {
    is_qwen3_5_family(model_type)
        || is_qwen4_exp_family(model_type)
        || model_type == "qwen4_moe"
        || matches!(model_type, "qwen3_next" | "qwen3_6" | "qwen3.6")
}

pub(crate) fn is_gemma4_target_model_type(model_type: &str) -> bool {
    // gemma4_vl / gemma4-vl share the standard Gemma 4 text backbone (dual
    // RoPE, layer_types SWA, hidden_states_scale, optional KV-shared layers).
    // Excluding them here left parse_layer_types empty and skipped dual rope
    // + sqrt(H) embedding scale on convert — broken SWA and wrong magnitude.
    matches!(
        model_type,
        "gemma4"
            | "gemma4_unified"
            | "gemma4_unified_text"
            | "gemma4_vl"
            | "gemma4-vl"
            | "diffusion_gemma"
    )
}

pub(crate) fn is_gemma4_text_model_type(model_type: &str) -> bool {
    is_gemma4_target_model_type(model_type) || model_type == "gemma4_assistant"
}

pub(crate) fn is_gemma4_unified_model_type(model_type: &str) -> bool {
    matches!(model_type, "gemma4_unified" | "gemma4_unified_text")
}

/// EmbeddingGemma (Gemma3 text backbone served as a bidirectional + mean-pooled
/// embedding model). HF `model_type` is `gemma3_text`; the config is flat (no
/// `text_config` wrapper), uses `rope_local_base_freq` for sliding layers, and
/// ships a `layer_types` array.
pub(crate) fn is_embeddinggemma_model_type(model_type: &str) -> bool {
    matches!(model_type, "gemma3_text" | "embeddinggemma")
}

pub(crate) fn is_qwen_family_model_type(model_type: &str) -> bool {
    model_type.starts_with("qwen3")
}

pub(crate) fn is_glm4_moe_lite(model_type: &str) -> bool {
    model_type == "glm4_moe_lite"
}

/// NVIDIA Nemotron-H hybrid (`model_type: nemotron_h`): Mamba-2 + GQA + MoE.
pub(crate) fn is_nemotron_h(model_type: &str) -> bool {
    matches!(model_type, "nemotron_h" | "nemotron_h_nano_omni")
}

/// NVIDIA Nemotron 3 Embed: Ministral-3 encoder with mean pooling (not chat).
///
/// HF checkpoints use `model_type: "ministral3"` plus `is_causal: false` and
/// `pooling: "avg"`. Explicit `nemotron_embed` / `nemotron3_embed` aliases also
/// resolve here. Must not steal causal Ministral/Mistral3 chat models.
pub(crate) fn is_nemotron_embed_model_type(model_type: &str) -> bool {
    matches!(model_type, "nemotron_embed" | "nemotron3_embed")
}

/// Config-level encoder-embedding detection for Nemotron 3 Embed checkpoints.
pub(crate) fn is_nemotron_embed_config(config: &serde_json::Value, model_type: &str) -> bool {
    if is_nemotron_embed_model_type(model_type) {
        return true;
    }
    if !matches!(model_type, "ministral3" | "mistral3") {
        return false;
    }
    let is_causal = config.get("is_causal").and_then(|v| v.as_bool());
    let pooling = config
        .get("pooling")
        .and_then(|v| v.as_str())
        .map(|s| s.to_ascii_lowercase());
    let pooling_ok = matches!(pooling.as_deref(), Some("avg" | "mean" | "average"));
    is_causal == Some(false) && pooling_ok
}

/// Parse diffusion-specific config fields from config.json.
///
/// DiffusionGemma may expose these at the top level, nested under a
/// `diffusion_config` key, under `text_config`, or under `generation_config`
/// / `sampler_config`. This helper checks all relevant locations.
pub(crate) fn parse_diffusion_config(
    config: &serde_json::Value,
    model_type: &str,
) -> NativeDiffusionConfig {
    if model_type != "diffusion_gemma" {
        return NativeDiffusionConfig::default();
    }

    let diffusion = config
        .get("diffusion_config")
        .cloned()
        .unwrap_or_else(|| serde_json::Value::Object(serde_json::Map::new()));

    let generation_config = config.get("generation_config");
    let top_level_sampler_config = config.get("sampler_config");
    let generation_sampler_config = generation_config.and_then(|gc| gc.get("sampler_config"));

    // Every u32 diffusion field treats 0 as "not specified", so a zero in one
    // scope must fall through to the next scope rather than end the lookup.
    let positive = |value: Option<&serde_json::Value>| -> Option<u32> {
        value
            .and_then(|v| v.as_u64())
            .and_then(u64_to_u32)
            .filter(|&v| v > 0)
    };
    let get_u32 = |key: &str| -> Option<u32> {
        positive(diffusion.get(key))
            .or_else(|| positive(config.get(key)))
            .or_else(|| {
                // `arch_u64` stops at a top-level zero; consult each nested
                // architecture scope itself.
                uses_text_config(model_type)
                    .then(|| {
                        ["text_config", "language_config", "llm_config"]
                            .into_iter()
                            .find_map(|scope| positive(config.get(scope)?.get(key)))
                    })
                    .flatten()
            })
    };

    // Helper for u32 fields that may also be under generation_config.
    let get_u32_gen = |key: &str| -> Option<u32> {
        get_u32(key).or_else(|| generation_config.and_then(|gc| positive(gc.get(key))))
    };

    // Helper for f32 fields that may also be under sampler_config or generation_config.
    let get_f32_sampler = |key: &str| -> Option<f32> {
        diffusion
            .get(key)
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .or_else(|| arch_f64(config, model_type, key).map(|v| v as f32))
            .or_else(|| {
                top_level_sampler_config
                    .and_then(|sc| sc.get(key))
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
            })
            .or_else(|| {
                generation_sampler_config
                    .and_then(|sc| sc.get(key))
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
            })
            .or_else(|| {
                generation_config
                    .and_then(|gc| gc.get(key))
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
            })
    };

    let get_bool = |key: &str| -> Option<bool> {
        diffusion
            .get(key)
            .and_then(|v| v.as_bool())
            .or_else(|| arch_bool(config, model_type, key))
    };

    // canvas_size: check both "canvas_size" and "canvas_length" (real config uses canvas_length).
    // Reject canvas_size=0 (malformed manifest) — treat as not specified.
    let canvas_size = get_u32("canvas_size")
        .filter(|&v| v > 0)
        .or_else(|| get_u32("canvas_length"))
        .filter(|&v| v > 0);

    // Temperature schedule: real config uses t_max/t_min inside generation_config.
    let temperature_start =
        get_f32_sampler("temperature_start").or_else(|| get_f32_sampler("t_max"));
    let temperature_end = get_f32_sampler("temperature_end").or_else(|| get_f32_sampler("t_min"));

    // Convergence steps: real config uses stability_threshold (integer) inside generation_config.
    // Reject 0 — would cause instant convergence trigger in the denoise loop.
    let convergence_steps = get_u32("convergence_steps")
        .filter(|&v| v > 0)
        .or_else(|| get_u32_gen("stability_threshold"))
        .filter(|&v| v > 0);

    NativeDiffusionConfig {
        canvas_size,
        // Reject max_denoise_steps=0 — a denoise loop with zero iterations
        // produces degenerate output.
        max_denoise_steps: get_u32_gen("max_denoise_steps")
            .filter(|&v| v > 0)
            .or_else(|| get_u32_gen("max_denoising_steps"))
            .filter(|&v| v > 0),
        self_conditioning: get_bool("self_conditioning"),
        entropy_bound: get_f32_sampler("entropy_bound"),
        entropy_threshold: get_f32_sampler("entropy_threshold")
            .or_else(|| get_f32_sampler("confidence_threshold")),
        convergence_steps,
        temperature_start,
        temperature_end,
        convergence_check_interval: None,
        acceptance_rate_threshold: None,
        sampler: None,
        confidence_threshold: None,
    }
}

pub(crate) fn is_mla_family(model_type: &str) -> bool {
    is_glm4_moe_lite(model_type) || matches!(model_type, "deepseek_v3" | "deepseek_v32")
}

pub(crate) fn defaults_attn_output_gate(model_type: &str) -> bool {
    is_qwen3_5_family(model_type)
        || is_qwen4_exp_family(model_type)
        || model_type == "qwen4_moe"
        || matches!(model_type, "qwen3_next" | "qwen3_6" | "qwen3.6")
}

pub(crate) fn default_moe_norm_topk_prob(model_type: &str) -> bool {
    // mlx_lm / Transformers default norm_topk_prob to true for Qwen MoE hybrids
    // (qwen3_5 MoE and qwen3_next / Qwen3.6-35B-A3B). Nemotron-H likewise.
    // Omitting qwen3_next left converted 35B manifests with false and wrong
    // expert routing weights when config.json had no explicit field.
    // MiniMax M3's mlx-vlm router always L1-normalizes the selected sigmoid
    // scores before `routed_scaling_factor`, even when config omits the field.
    is_qwen3_5_family(model_type)
        || is_qwen4_exp_family(model_type)
        || model_type == "qwen4_moe"
        || matches!(model_type, "qwen3_next" | "qwen3_6" | "qwen3.6")
        || is_nemotron_h(model_type)
        || is_minimax_m3(model_type)
}

pub(crate) fn runtime_status_for_model_type(model_type: &str) -> NativeRuntimeStatus {
    if model_type == "qwen4_moe" {
        return NativeRuntimeStatus {
            ready: false,
            blockers: vec!["qwen4_moe_experimental_session_only".into()],
            notes: vec!["Single-request greedy inference with external Qwen4 token IDs".into()],
        };
    }
    if is_qwen4_exp_family(model_type) {
        return NativeRuntimeStatus {
            ready: true,
            blockers: Vec::new(),
            notes: vec![
                "n-gram embedding table must not be eval'd at load_weights".to_string(),
                "qualification standard: MacBook Pro M5 Max 128 GB, single-stream resident, MXFP4 MTP; target qualification pending"
                    .to_string(),
            ],
        };
    }
    NativeRuntimeStatus::default()
}

/// Get a u64 field, checking both the top-level config and a nested `text_config`
/// (Gemma4 and Qwen3.5+ nest architecture params under `text_config`).
pub(crate) fn arch_u64(config: &serde_json::Value, model_type: &str, field: &str) -> Option<u64> {
    config.get(field).and_then(|v| v.as_u64()).or_else(|| {
        if uses_text_config(model_type) {
            config
                .get("text_config")
                .or_else(|| config.get("language_config"))
                .or_else(|| config.get("llm_config"))
                .and_then(|tc| tc.get(field))
                .and_then(|v| v.as_u64())
        } else {
            None
        }
    })
}

pub(crate) fn arch_bool(config: &serde_json::Value, model_type: &str, field: &str) -> Option<bool> {
    config.get(field).and_then(|v| v.as_bool()).or_else(|| {
        if uses_text_config(model_type) {
            config
                .get("text_config")
                .or_else(|| config.get("language_config"))
                .or_else(|| config.get("llm_config"))
                .and_then(|tc| tc.get(field))
                .and_then(|v| v.as_bool())
        } else {
            None
        }
    })
}

pub(crate) fn arch_f64(config: &serde_json::Value, model_type: &str, field: &str) -> Option<f64> {
    config.get(field).and_then(|v| v.as_f64()).or_else(|| {
        if uses_text_config(model_type) {
            config
                .get("text_config")
                .or_else(|| config.get("language_config"))
                .or_else(|| config.get("llm_config"))
                .and_then(|tc| tc.get(field))
                .and_then(|v| v.as_f64())
        } else {
            None
        }
    })
}

pub(crate) fn parse_rms_norm_eps(config: &serde_json::Value, model_type: &str) -> Option<f32> {
    ["rms_norm_eps", "rms_norm_epsilon", "layer_norm_epsilon"]
        .into_iter()
        .find_map(|field| arch_f64(config, model_type, field))
        .map(|value| value as f32)
}

pub(crate) fn linear_attention_config(
    config: &serde_json::Value,
    model_type: &str,
) -> NativeLinearAttentionConfig {
    // Nemotron-H Mamba-2 reuses the linear_attention config block for SSM dims.
    // full_attention_interval=1 makes is_linear_attention_layer() always false so
    // the Qwen gated-delta path never steals Nemotron layers; layer kind comes
    // from hybrid_override_pattern → layer_types instead.
    if is_nemotron_h(model_type) {
        let mamba_num_heads = arch_u64(config, model_type, "mamba_num_heads").and_then(u64_to_u32);
        let mamba_head_dim = arch_u64(config, model_type, "mamba_head_dim").and_then(u64_to_u32);
        let n_groups = arch_u64(config, model_type, "n_groups").and_then(u64_to_u32);
        let ssm_state_size = arch_u64(config, model_type, "ssm_state_size").and_then(u64_to_u32);
        let conv_kernel = arch_u64(config, model_type, "conv_kernel").and_then(u64_to_u32);
        return NativeLinearAttentionConfig {
            full_attention_interval: Some(1),
            num_value_heads: mamba_num_heads,
            num_key_heads: n_groups,
            key_head_dim: ssm_state_size,
            value_head_dim: mamba_head_dim,
            conv_kernel_dim: conv_kernel,
        };
    }

    if !is_qwen_gated_delta_family(model_type) {
        return NativeLinearAttentionConfig::default();
    }

    NativeLinearAttentionConfig {
        full_attention_interval: arch_u64(config, model_type, "full_attention_interval")
            .and_then(u64_to_u32),
        num_value_heads: arch_u64(config, model_type, "linear_num_value_heads")
            .and_then(u64_to_u32),
        num_key_heads: arch_u64(config, model_type, "linear_num_key_heads").and_then(u64_to_u32),
        key_head_dim: arch_u64(config, model_type, "linear_key_head_dim").and_then(u64_to_u32),
        value_head_dim: arch_u64(config, model_type, "linear_value_head_dim").and_then(u64_to_u32),
        conv_kernel_dim: arch_u64(config, model_type, "linear_conv_kernel_dim")
            .and_then(u64_to_u32),
    }
}

pub(crate) fn mla_attention_config(
    config: &serde_json::Value,
    model_type: &str,
) -> NativeMlaAttentionConfig {
    if !is_mla_family(model_type) {
        return NativeMlaAttentionConfig::default();
    }

    NativeMlaAttentionConfig {
        q_lora_rank: arch_u64(config, model_type, "q_lora_rank").and_then(u64_to_u32),
        kv_lora_rank: arch_u64(config, model_type, "kv_lora_rank").and_then(u64_to_u32),
        qk_nope_head_dim: arch_u64(config, model_type, "qk_nope_head_dim").and_then(u64_to_u32),
        qk_rope_head_dim: arch_u64(config, model_type, "qk_rope_head_dim").and_then(u64_to_u32),
        value_head_dim: arch_u64(config, model_type, "v_head_dim").and_then(u64_to_u32),
    }
}

pub(crate) fn is_deepseek_v4(model_type: &str) -> bool {
    model_type == "deepseek_v4"
}

pub(crate) fn qwen4_exp_config(
    config: &serde_json::Value,
    model_type: &str,
) -> Result<NativeQwen4ExpConfig, ConvertError> {
    if !is_qwen4_exp_family(model_type) && model_type != "qwen4_moe" {
        return Ok(NativeQwen4ExpConfig::default());
    }
    let error = |field: &str| ConvertError::InvalidModelContract {
        model_type: model_type.to_string(),
        message: format!("invalid qwen4_exp field {field}"),
    };
    let field = |name: &str| {
        config
            .get(name)
            .or_else(|| config.get("text_config").and_then(|text| text.get(name)))
    };
    let integer = |name: &str| -> Result<Option<u32>, ConvertError> {
        field(name)
            .filter(|value| !value.is_null())
            .map(|value| {
                value
                    .as_u64()
                    .and_then(u64_to_u32)
                    .ok_or_else(|| error(name))
            })
            .transpose()
    };
    let ple_layer_ids = field("ple_layer_ids")
        .filter(|value| !value.is_null())
        .map(|value| {
            value
                .as_array()
                .ok_or_else(|| error("ple_layer_ids"))?
                .iter()
                .map(|value| {
                    value
                        .as_u64()
                        .and_then(u64_to_u32)
                        .filter(|id| *id > 0)
                        .ok_or_else(|| error("ple_layer_ids"))
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .unwrap_or_default();
    let ngram_seed = field("seed")
        .filter(|value| !value.is_null())
        .map(|value| value.as_u64().ok_or_else(|| error("seed")))
        .transpose()?
        .unwrap_or(1234);
    Ok(NativeQwen4ExpConfig {
        // Reference config: `output_gate_type or hidden_act`, and hidden_act
        // defaults to silu. A missing gate type is not sigmoid.
        output_gate_type: Some(
            field("output_gate_type")
                .filter(|value| !value.is_null())
                .map(|value| value.as_str().ok_or_else(|| error("output_gate_type")))
                .transpose()?
                .filter(|gate| !gate.is_empty())
                .or(field("hidden_act")
                    .filter(|value| !value.is_null())
                    .map(|value| value.as_str().ok_or_else(|| error("hidden_act")))
                    .transpose()?)
                .unwrap_or("silu")
                .to_string(),
        ),
        ple_layer_ids,
        ple_embed_dim: integer("ple_embed_dim")?.or(integer("hidden_size")?),
        ple_conv_kernel_size: integer("ple_conv_kernel_size")?.or(Some(4)),
        ngram_vocab_divisor: integer("make_ngram_vocab_size_divisible_by")?.or(Some(128)),
        ngram_seed: Some(ngram_seed),
        ngram_size: integer("ngram_size")?.or(Some(3)),
        ngram_vocab_size_base: integer("ngram_vocab_size_base")?.or(Some(20_000_000)),
        split_ngram_parts: integer("split_ngram_parts")?.or(Some(128)),
        heads_per_ngram: integer("heads_per_ngram")?.or(Some(8)),
        hc_count: integer("hc_count")?,
        hc_lowrank: integer("hc_lowrank")?,
        indexer_budget: integer("indexer_budget")?,
        indexer_head_dim: integer("indexer_head_dim")?,
        indexer_n_heads: integer("indexer_n_heads")?,
        indexer_kv_heads: integer("indexer_kv_heads")?,
        indexer_compress_ratio: integer("indexer_compress_ratio")?,
        never_eval_ngram_at_load: true,
    })
}

/// Parse DeepSeek V4 (Flash) architecture parameters from config.json.
///
/// V4 drops the V3 MLA keys and carries its own attention geometry
/// (`head_dim` per head, single KV head, grouped output LoRA) plus
/// hyper-connection constants, per-layer compressor ratios, and hash
/// routing. V4 tensors always include a learned attention sink, so
/// `has_attn_sinks` is set unconditionally for the family.
pub(crate) fn deepseek_v4_config(
    config: &serde_json::Value,
    model_type: &str,
) -> NativeDeepseekV4Config {
    if !is_deepseek_v4(model_type) {
        return NativeDeepseekV4Config::default();
    }

    // AXQuant/mlx-lm configs append one ratio per nextn (MTP) predictor
    // layer after the main layers; the manifest records main-layer ratios
    // only and the contract enforces exactly `layer_count` entries.
    let layer_count = arch_u64(config, model_type, "num_hidden_layers")
        .and_then(u64_to_u32)
        .and_then(|count| usize::try_from(count).ok())
        .unwrap_or(usize::MAX);
    let compress_ratios: Vec<u32> = config
        .get("compress_ratios")
        .and_then(|v| v.as_array())
        .map(|arr| {
            // Ratios are positional: a malformed main-layer entry must not
            // shift later layers, so it empties the list and fails the length
            // validation. Discarded nextn entries are not parsed.
            arr.iter()
                .take(layer_count)
                .map(|v| v.as_u64().and_then(u64_to_u32))
                .collect::<Option<Vec<_>>>()
                .unwrap_or_default()
        })
        .unwrap_or_default();

    NativeDeepseekV4Config {
        attention: NativeDeepseekV4AttentionConfig {
            head_dim: arch_u64(config, model_type, "head_dim").and_then(u64_to_u32),
            qk_rope_head_dim: arch_u64(config, model_type, "qk_rope_head_dim").and_then(u64_to_u32),
            q_lora_rank: arch_u64(config, model_type, "q_lora_rank").and_then(u64_to_u32),
            o_lora_rank: arch_u64(config, model_type, "o_lora_rank").and_then(u64_to_u32),
            o_groups: arch_u64(config, model_type, "o_groups").and_then(u64_to_u32),
            index_topk: arch_u64(config, model_type, "index_topk").and_then(u64_to_u32),
            index_n_heads: arch_u64(config, model_type, "index_n_heads").and_then(u64_to_u32),
            index_head_dim: arch_u64(config, model_type, "index_head_dim").and_then(u64_to_u32),
            compress_rope_theta: arch_f64(config, model_type, "compress_rope_theta")
                .and_then(f64_to_u32),
            has_attn_sinks: true,
        },
        compress_ratios,
        hc_mult: arch_u64(config, model_type, "hc_mult").and_then(u64_to_u32),
        hc_sinkhorn_iters: arch_u64(config, model_type, "hc_sinkhorn_iters").and_then(u64_to_u32),
        hc_eps: arch_f64(config, model_type, "hc_eps").map(|v| v as f32),
        num_hash_layers: arch_u64(config, model_type, "num_hash_layers").and_then(u64_to_u32),
        num_nextn_predict_layers: arch_u64(config, model_type, "num_nextn_predict_layers")
            .and_then(u64_to_u32),
        scoring_func: config
            .get("scoring_func")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        swiglu_limit: arch_f64(config, model_type, "swiglu_limit").map(|v| v as f32),
    }
}

pub(crate) fn glm_router_config(
    config: &serde_json::Value,
    model_type: &str,
) -> NativeGlmRouterConfig {
    if !is_glm4_moe_lite(model_type) {
        return NativeGlmRouterConfig::default();
    }

    NativeGlmRouterConfig {
        first_dense_layer_count: arch_u64(config, model_type, "first_k_dense_replace")
            .and_then(u64_to_u32),
        routed_scaling_factor: arch_f64(config, model_type, "routed_scaling_factor")
            .map(|value| value as f32),
        n_group: arch_u64(config, model_type, "n_group")
            .and_then(u64_to_u32)
            .or(Some(1)),
        topk_group: arch_u64(config, model_type, "topk_group")
            .and_then(u64_to_u32)
            .or(Some(1)),
        has_shared_experts: arch_u64(config, model_type, "n_shared_experts").unwrap_or(0) > 0,
    }
}

pub(crate) fn moe_config(config: &serde_json::Value, model_type: &str) -> NativeMoeConfig {
    let is_gemma4_moe = arch_bool(config, model_type, "enable_moe_block").unwrap_or(false);
    let is_diffusion_gemma_moe =
        model_type == "diffusion_gemma" && config_has_moe_experts(config, model_type);
    // qwen3_vl_moe is a vision+language MoE; expert counts nest under text_config
    // (uses_text_config) and tensors map via QWEN3_MOE_EXTRA_TENSOR_MAP.
    // DI-W2-001: moe_config must classify it as MoE so manifest.moe is populated
    // and validate_native_model_manifest accepts those roles.
    let is_qwen3_moe = matches!(
        model_type,
        "qwen3_moe"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "qwen3_5_text"
            | "qwen3_vl_moe"
            | "qwen3-vl-moe"
            | "qwen4_exp"
            | "qwen4_exp_text"
            | "qwen4_moe"
    ) || (is_qwen3_5_family(model_type)
        && config_has_moe_experts(config, model_type));
    let is_qwen3_next_moe = matches!(model_type, "qwen3_next" | "qwen3_6" | "qwen3.6");
    let is_glm_moe = is_glm4_moe_lite(model_type);
    let is_mixtral = model_type == "mixtral";
    let is_deepseek_v3 = matches!(model_type, "deepseek_v3" | "deepseek_v32");
    let is_deepseek_v4 = is_deepseek_v4(model_type);
    let is_llama4 = model_type == "llama4";
    // GPT-OSS is always MoE (num_local_experts + num_experts_per_tok).
    let is_gpt_oss = model_type == "gpt_oss";
    let is_nemotron = is_nemotron_h(model_type);
    let is_ocr = is_unlimited_ocr(model_type);
    let is_minimax = is_minimax_m3(model_type);
    let is_hy_v3 = model_type == "hy_v3";
    if !is_gemma4_moe
        && !is_diffusion_gemma_moe
        && !is_qwen3_moe
        && !is_qwen3_next_moe
        && !is_glm_moe
        && !is_mixtral
        && !is_deepseek_v3
        && !is_deepseek_v4
        && !is_llama4
        && !is_gpt_oss
        && !is_nemotron
        && !is_ocr
        && !is_minimax
        && !is_hy_v3
    {
        return NativeMoeConfig::default();
    }

    let expert_count = arch_u64(config, model_type, "num_experts")
        .or_else(|| arch_u64(config, model_type, "num_local_experts"))
        .or_else(|| arch_u64(config, model_type, "n_routed_experts"))
        .and_then(u64_to_u32);
    let experts_per_token = arch_u64(config, model_type, "top_k_experts")
        .or_else(|| arch_u64(config, model_type, "num_experts_per_tok"))
        .or_else(|| arch_u64(config, model_type, "experts_per_token"))
        .and_then(u64_to_u32);

    let layer_freq = if is_deepseek_v3 || is_ocr {
        arch_u64(config, model_type, "moe_layer_freq")
            .and_then(u64_to_u32)
            .or(Some(1))
    } else if is_llama4 {
        arch_u64(config, model_type, "interleave_moe_layer_step").and_then(u64_to_u32)
    } else {
        None
    };

    let first_dense_layers = if is_deepseek_v3 || is_ocr || is_hy_v3 {
        arch_u64(config, model_type, "first_k_dense_replace").and_then(u64_to_u32)
    } else if is_minimax {
        minimax_first_dense_layers(config, model_type)
    } else {
        None
    };

    let shared_expert_count =
        if is_deepseek_v3 || is_deepseek_v4 || is_nemotron || is_ocr || is_minimax {
            arch_u64(config, model_type, "n_shared_experts").and_then(u64_to_u32)
        } else if is_llama4 {
            // LLaMA 4 always has 1 shared expert when MoE is active
            Some(1)
        } else if is_hy_v3 {
            arch_u64(config, model_type, "num_shared_experts").and_then(u64_to_u32)
        } else if is_qwen3_moe || is_qwen3_next_moe {
            // Official Flash Next / Qwen 3.5 MoE configs often omit
            // `n_shared_experts` and only set `shared_expert_intermediate_size`.
            arch_u64(config, model_type, "n_shared_experts")
                .and_then(u64_to_u32)
                .or_else(|| {
                    let width = arch_u64(config, model_type, "shared_expert_intermediate_size")
                        .unwrap_or(0);
                    (width > 0).then_some(1)
                })
        } else {
            None
        };

    // GPT-OSS and Llama 4 expose dense `intermediate_size` for the expert FFN
    // width rather than a separate `moe_intermediate_size`.
    let expert_intermediate_size = arch_u64(config, model_type, "moe_intermediate_size")
        .or_else(|| {
            if is_gpt_oss || is_llama4 || is_minimax {
                arch_u64(config, model_type, "intermediate_size")
            } else {
                None
            }
        })
        .and_then(u64_to_u32);

    NativeMoeConfig {
        expert_count,
        experts_per_token,
        expert_intermediate_size,
        layer_freq,
        first_dense_layers,
        shared_expert_count,
        // Nemotron-H MoE gate matches DeepSeek-style sigmoid + correction bias.
        // DeepSeek V4 routes via `scoring_func` (see NativeDeepseekV4Config),
        // not sigmoid routing, so it must not set this flag.
        sigmoid_routing: is_deepseek_v3 || is_nemotron || is_minimax || is_hy_v3,
        routed_scaling_factor: if is_hy_v3 {
            // Hy-MT2 stores the post-renorm multiplier as `router_scaling_factor`.
            arch_f64(config, model_type, "router_scaling_factor").map(|v| v as f32)
        } else if is_deepseek_v3 || is_deepseek_v4 || is_nemotron || is_minimax {
            arch_f64(config, model_type, "routed_scaling_factor").map(|v| v as f32)
        } else {
            None
        },
        n_group: if is_deepseek_v3 || is_nemotron {
            arch_u64(config, model_type, "n_group").and_then(u64_to_u32)
        } else {
            None
        },
        topk_group: if is_deepseek_v3 || is_deepseek_v4 || is_nemotron {
            arch_u64(config, model_type, "topk_group").and_then(u64_to_u32)
        } else {
            None
        },
    }
}

/// Parse per-model rope theta (main + SWA) and partial_rotary_factor.
///
/// Returns `(rope_theta, rope_theta_swa, partial_rotary_factor)`.
/// Gemma4 stores these nested under `text_config.rope_parameters.{full,sliding}_attention`.
/// Qwen3.5/Next stores them flat inside `text_config.rope_parameters`.
///
/// The gemma4 assistant drafter (`gemma4_assistant`) carries the identical
/// nested `rope_parameters` layout and must share the target's RoPE geometry,
/// so it takes the same parsing branch — otherwise `rope_theta` / `rope_theta_swa`
/// / `partial_rotary_factor` fall through to None and the drafter's Q rotation
/// stops matching the target's cached K.
pub(crate) fn parse_rope_params(
    config: &serde_json::Value,
    model_type: &str,
) -> (Option<u32>, Option<u32>, Option<f32>) {
    if is_gemma4_text_model_type(model_type) || model_type.starts_with("embedding_gemma2") {
        let rp = config
            .get("text_config")
            .and_then(|tc| tc.get("rope_parameters"))
            .or_else(|| config.get("rope_parameters"));
        let full_theta = rp
            .and_then(|rp| rp.get("full_attention"))
            .and_then(|fa| fa.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .or_else(|| arch_f64(config, model_type, "rope_theta"))
            .and_then(f64_to_u32);
        let sliding_theta = rp
            .and_then(|rp| rp.get("sliding_attention"))
            .and_then(|sa| sa.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .or_else(|| arch_f64(config, model_type, "rope_theta"))
            .and_then(f64_to_u32);
        let partial_rotary = rp
            .and_then(|rp| rp.get("full_attention"))
            .and_then(|fa| fa.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .or_else(|| arch_f64(config, model_type, "partial_rotary_factor"))
            .map(|v| v as f32)
            .filter(|&v| v <= 1.0);
        return (full_theta, sliding_theta, partial_rotary);
    }

    if is_embeddinggemma_model_type(model_type) {
        // Gemma3 dual-RoPE: global (full-attention) layers use `rope_theta`;
        // sliding layers use `rope_local_base_freq`. Stored as rope_theta /
        // rope_theta_swa respectively (same convention as gemma4).
        let full_theta = arch_f64(config, model_type, "rope_theta").and_then(f64_to_u32);
        let sliding_theta = arch_f64(config, model_type, "rope_local_base_freq")
            .or_else(|| arch_f64(config, model_type, "rope_theta"))
            .and_then(f64_to_u32);
        return (full_theta, sliding_theta, None);
    }

    if is_muse_glimmer_model_type(model_type) {
        // Muse Glimmer: sliding layers rotate at `rope_parameters.rope_theta`
        // (full layers are NoPE, decided purely by `layer_types`). Store the
        // same theta in both slots so the sliding LayerConfig branch reads
        // the real value; `validate_muse_layer_rope_theta` rejects per-layer
        // divergence at convert time.
        let theta = arch_f64(config, model_type, "rope_theta")
            .or_else(|| {
                config
                    .get("text_config")
                    .and_then(|tc| tc.get("rope_parameters"))
                    .and_then(|rp| rp.get("rope_theta"))
                    .and_then(|v| v.as_f64())
            })
            .and_then(f64_to_u32);
        return (theta, theta, None);
    }

    let theta = arch_f64(config, model_type, "rope_theta")
        .or_else(|| {
            let text_config = config.get("text_config")?;
            text_config
                .get("rope_parameters")
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(|v| v.as_f64())
        })
        .and_then(f64_to_u32);

    let partial_rotary = arch_f64(config, model_type, "partial_rotary_factor")
        .or_else(|| {
            let text_config = config.get("text_config")?;
            text_config
                .get("rope_parameters")
                .and_then(|rp| rp.get("partial_rotary_factor"))
                .and_then(|v| v.as_f64())
        })
        .map(|v| v as f32)
        .filter(|&v| v <= 1.0)
        // Official Qwen 3.8 Flash Next rotates 0.25 of head_dim. Omitting the
        // field would silently full-rotate GDN/QSA when the trunk lands.
        .or_else(|| is_qwen4_exp_family(model_type).then_some(0.25));

    (theta, None, partial_rotary)
}

/// The rope scaling dict: `rope_scaling`, or the transformers v5
/// `rope_parameters` block (Nemotron 3 Embed, Ministral 3 `text_config`).
/// A `rope_type: "default"` block is plain RoPE and counts as absent.
fn rope_scaling_dict<'a>(
    config: &'a serde_json::Value,
    model_type: &str,
) -> Option<&'a serde_json::Value> {
    let scope = if uses_text_config(model_type) {
        config
            .get("text_config")
            .or_else(|| config.get("language_config"))
            .or_else(|| config.get("llm_config"))
    } else {
        Some(config)
    };
    let rs = scope
        .and_then(|scope| scope.get("rope_scaling"))
        .filter(|value| !value.is_null())
        .or_else(|| scope.and_then(|scope| scope.get("rope_parameters")))
        .or_else(|| {
            (is_nemotron_embed_model_type(model_type)
                || is_nemotron_embed_config(config, model_type))
            .then(|| config.get("rope_parameters"))
            .flatten()
        })?;
    let rope_type = rs
        .get("rope_type")
        .or_else(|| rs.get("type"))
        .and_then(|v| v.as_str());
    (rs.is_object() && rope_type != Some("default")).then_some(rs)
}

/// YaRN `mscale` / `mscale_all_dim` from the rope scaling dict. The attention
/// scale is `get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)`
/// (mlx-lm `YarnRoPE`); Nemotron 3 Embed ships `mscale_all_dim: 1`, which
/// makes it 1.0 rather than the `0.1 ln(factor) + 1` the absent keys give.
pub(crate) fn parse_rope_mscale(
    config: &serde_json::Value,
    model_type: &str,
) -> (Option<f32>, Option<f32>) {
    let Some(rs) = rope_scaling_dict(config, model_type) else {
        return (None, None);
    };
    let read = |key: &str| rs.get(key).and_then(|v| v.as_f64()).map(|f| f as f32);
    (read("mscale"), read("mscale_all_dim"))
}

/// Parse LLaMA 3 / LLaMA 4 / YaRN rope_scaling dict from config.json.
#[allow(clippy::type_complexity)]
pub(crate) fn parse_rope_scaling(
    config: &serde_json::Value,
    model_type: &str,
) -> (
    Option<String>,
    Option<f32>,
    Option<f32>,
    Option<f32>,
    Option<u32>,
    Option<f32>,
    Option<f32>,
) {
    let Some(rs) = rope_scaling_dict(config, model_type) else {
        return (None, None, None, None, None, None, None);
    };
    let rope_type = rs
        .get("rope_type")
        .or_else(|| rs.get("type"))
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let factor = rs.get("factor").and_then(|v| v.as_f64()).map(|f| f as f32);
    let low_freq_factor = rs
        .get("low_freq_factor")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32);
    let high_freq_factor = rs
        .get("high_freq_factor")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32);
    let original_context_len = rs
        .get("original_max_position_embeddings")
        .and_then(|v| v.as_u64())
        .and_then(u64_to_u32);
    let beta_fast = rs
        .get("beta_fast")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32);
    let beta_slow = rs
        .get("beta_slow")
        .and_then(|v| v.as_f64())
        .map(|f| f as f32);
    (
        rope_type,
        factor,
        low_freq_factor,
        high_freq_factor,
        original_context_len,
        beta_fast,
        beta_slow,
    )
}

/// Parse per-layer type list from config (e.g. Gemma4 / GPT-OSS `layer_types`).
///
/// - **Gemma4 / EmbeddingGemma:** use `layer_types` when present; otherwise
///   derive from `sliding_window_pattern` (default period 5).
/// - **GPT-OSS:** use `layer_types` when present (openai ships the full list);
///   otherwise alternate `sliding_attention` / `full_attention` matching
///   mlx-lm `gpt_oss.GptOssMoeModel` defaults.
/// - **Qwen gated-delta hybrids:** preserve explicit linear/full layer types.
///   Qwen4 derives the interval pattern when the list is absent; earlier Qwen
///   hybrids keep it empty and use interval dispatch directly.
pub(crate) fn parse_layer_types(
    config: &serde_json::Value,
    model_type: &str,
    layer_count: u32,
) -> Vec<String> {
    let is_gpt_oss = model_type == "gpt_oss";
    let is_nemotron = is_nemotron_h(model_type);
    if !is_gemma4_text_model_type(model_type)
        && !model_type.starts_with("embedding_gemma2")
        && !is_embeddinggemma_model_type(model_type)
        && !is_muse_glimmer_model_type(model_type)
        && !is_gpt_oss
        && !is_nemotron
        && !is_qwen_gated_delta_family(model_type)
    {
        return Vec::new();
    }
    if let Some(layer_types) = config
        .get("layer_types")
        .or_else(|| {
            config
                .get("text_config")
                .or_else(|| config.get("llm_config"))
                .and_then(|tc| tc.get("layer_types"))
        })
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|v| {
                    v.as_str()
                        .map(String::from)
                        .unwrap_or_else(|| v.to_string())
                })
                .collect()
        })
    {
        return layer_types;
    }

    // Nemotron-H: hybrid_override_pattern is a string like "MEMEM*EMEM…" or a
    // char list. Map M→mamba, E→moe, *→attention, -→mlp.
    if is_nemotron {
        return parse_nemotron_hybrid_pattern(config, layer_count);
    }

    if is_gpt_oss {
        // mlx-lm: ["sliding_attention", "full_attention"] * (n_layers // 2)
        return (0..layer_count)
            .map(|i| {
                if i % 2 == 0 {
                    "sliding_attention".to_string()
                } else {
                    "full_attention".to_string()
                }
            })
            .collect();
    }

    // qwen4_exp layers are linear / full / sparse attention; the sliding
    // window fallback below would synthesize types its own validator
    // rejects. Without an explicit `layer_types`, derive the Qwen hybrid
    // pattern from `full_attention_interval` (layer i is full attention when
    // (i + 1) is a multiple of it, as in Qwen3-Next / Qwen3.5); a config
    // with neither yields no types and fails the validator's length check.
    if is_qwen4_exp_family(model_type) {
        let interval = config
            .get("full_attention_interval")
            .or_else(|| {
                config
                    .get("text_config")
                    .and_then(|tc| tc.get("full_attention_interval"))
            })
            .and_then(|v| v.as_u64())
            .filter(|&interval| interval > 0);
        return interval.map_or_else(Vec::new, |interval| {
            (0..layer_count)
                .map(|i| {
                    if (u64::from(i) + 1).is_multiple_of(interval) {
                        "full_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect()
        });
    }

    if is_qwen_gated_delta_family(model_type) {
        return Vec::new();
    }

    let pattern = arch_u64(config, model_type, "sliding_window_pattern")
        .filter(|&pattern| pattern > 0)
        .unwrap_or(5);
    (0..layer_count)
        .map(|i| {
            if (u64::from(i) + 1).is_multiple_of(pattern) {
                "full_attention".to_string()
            } else {
                "sliding_attention".to_string()
            }
        })
        .collect()
}

/// Expand Nemotron-H `hybrid_override_pattern` / `layers_block_type` into
/// layer_types strings (`mamba` / `attention` / `moe` / `mlp`).
pub(crate) fn parse_nemotron_hybrid_pattern(
    config: &serde_json::Value,
    layer_count: u32,
) -> Vec<String> {
    let config = config.get("llm_config").unwrap_or(config);
    let chars: Option<Vec<char>> = if let Some(s) = config
        .get("hybrid_override_pattern")
        .and_then(|v| v.as_str())
    {
        Some(s.chars().filter(|c| !c.is_whitespace()).collect())
    } else if let Some(arr) = config
        .get("hybrid_override_pattern")
        .and_then(|v| v.as_array())
    {
        Some(
            arr.iter()
                .filter_map(|v| v.as_str())
                .flat_map(|s| s.chars())
                .filter(|c| !c.is_whitespace())
                .collect(),
        )
    } else {
        config
            .get("layers_block_type")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .map(|s| match s {
                        "mamba" => 'M',
                        "attention" => '*',
                        "moe" => 'E',
                        "mlp" => '-',
                        other => other.chars().next().unwrap_or('?'),
                    })
                    .collect()
            })
    };

    let Some(chars) = chars else {
        return Vec::new();
    };
    let mapped: Vec<String> = chars
        .into_iter()
        .map(|c| match c {
            'M' | 'm' => "mamba".to_string(),
            'E' | 'e' => "moe".to_string(),
            '*' => "attention".to_string(),
            '-' => "mlp".to_string(),
            other => other.to_string(),
        })
        .collect();
    if layer_count > 0 && mapped.len() != layer_count as usize {
        // Prefer the pattern length when it disagrees with num_hidden_layers
        // (mlx-lm overrides layer count from the pattern).
        return mapped;
    }
    mapped
}

/// Compute the KV-source mapping for KV-shared layers (Gemma4).
///
/// The last `num_kv_shared_layers` layers reuse K/V from the last non-shared
/// layer of the same type (sliding vs. full).
pub(crate) fn compute_kv_shared_sources(
    config: &serde_json::Value,
    model_type: &str,
    layer_types: &[String],
    layer_count: u32,
) -> BTreeMap<u32, u32> {
    if !is_gemma4_target_model_type(model_type) || layer_types.is_empty() {
        return BTreeMap::new();
    }
    // Standard Gemma 4 text towers (including encoder-VL packages) default to
    // 20 KV-shared trailing layers when config omits num_kv_shared_layers.
    // gemma4_unified / diffusion_gemma keep 0 unless the field is present.
    let default_shared_layers = if matches!(model_type, "gemma4" | "gemma4_vl" | "gemma4-vl") {
        20
    } else {
        0
    };
    let num_shared = arch_u64(config, model_type, "num_kv_shared_layers")
        .unwrap_or(default_shared_layers)
        .min(u64::from(layer_count)) as usize;
    let non_shared_count = layer_count as usize - num_shared;

    let mut last_full: Option<u32> = None;
    let mut last_sliding: Option<u32> = None;
    let mut sources = BTreeMap::new();

    for (i, lt) in layer_types.iter().enumerate() {
        if i < non_shared_count {
            if lt == "full_attention" {
                last_full = Some(i as u32);
            } else {
                last_sliding = Some(i as u32);
            }
        } else if let Some(src) = if lt == "full_attention" {
            last_full
        } else {
            last_sliding
        } {
            sources.insert(i as u32, src);
        }
    }
    sources
}

pub(crate) fn compute_attention_value_from_key_layers(
    config: &serde_json::Value,
    model_type: &str,
    layer_types: &[String],
    kv_shared_source_layers: &BTreeMap<u32, u32>,
    layer_count: u32,
) -> Vec<u32> {
    // The reference config dataclasses default this field differently per model
    // type: standard gemma4 (27B) defaults False, while gemma4_unified (12B)
    // and diffusion_gemma default True (full attention layers share V from K).
    // AX reads config.json directly without a dataclass to supply
    // the default, so we mirror the per-type default when the field is absent.
    let default_k_eq_v =
        is_gemma4_unified_model_type(model_type) || model_type == "diffusion_gemma";
    if !is_gemma4_target_model_type(model_type)
        || !arch_bool(config, model_type, "attention_k_eq_v").unwrap_or(default_k_eq_v)
    {
        return Vec::new();
    }

    (0..layer_count)
        .filter(|&i| {
            layer_types
                .get(i as usize)
                .is_some_and(|layer_type| layer_type == "full_attention")
                && !kv_shared_source_layers.contains_key(&i)
        })
        .collect()
}

pub(crate) fn f64_to_u32(value: f64) -> Option<u32> {
    // A fractional value in an integer field is a malformed config, not a
    // number to truncate toward zero.
    if value.is_finite() && value >= 0.0 && value <= f64::from(u32::MAX) && value.fract() == 0.0 {
        Some(value as u32)
    } else {
        None
    }
}

pub(crate) fn u64_to_u32(value: u64) -> Option<u32> {
    u32::try_from(value).ok()
}

pub(crate) fn require_arch_u64(
    config: &serde_json::Value,
    model_type: &str,
    field: &'static str,
) -> Result<u64, ConvertError> {
    arch_u64(config, model_type, field).ok_or(ConvertError::MissingConfigField { field })
}

/// `require_arch_u64` narrowed to `u32`; a value above `u32::MAX` is a
/// malformed config, reported as a missing/invalid field instead of wrapping.
pub(crate) fn require_arch_u32(
    config: &serde_json::Value,
    model_type: &str,
    field: &'static str,
) -> Result<u32, ConvertError> {
    u64_to_u32(require_arch_u64(config, model_type, field)?)
        .ok_or(ConvertError::MissingConfigField { field })
}

fn optional_arch_u32(
    config: &serde_json::Value,
    model_type: &str,
    field: &'static str,
) -> Result<Option<u32>, ConvertError> {
    arch_u64(config, model_type, field)
        .map(|value| u64_to_u32(value).ok_or(ConvertError::MissingConfigField { field }))
        .transpose()
}

pub(crate) fn resolve_architecture(
    config: &serde_json::Value,
    model_type: &str,
) -> Result<ArchitectureParams, ConvertError> {
    if model_type == "whisper" {
        let hidden_size = require_arch_u32(config, model_type, "n_audio_state")?;
        let attention_head_count = require_arch_u32(config, model_type, "n_audio_head")?;
        let layer_count = require_arch_u32(config, model_type, "n_audio_layer")?;
        let vocab_size = require_arch_u32(config, model_type, "n_vocab")?;
        let attention_head_dim = hidden_size
            .checked_div(attention_head_count)
            .unwrap_or_default();
        return Ok(ArchitectureParams {
            layer_count,
            hidden_size,
            intermediate_size: hidden_size.saturating_mul(4),
            attention_head_count,
            attention_head_dim,
            kv_head_count: attention_head_count,
            vocab_size,
        });
    }

    let hidden_size = require_arch_u32(config, model_type, "hidden_size")?;
    let attention_head_count = require_arch_u32(config, model_type, "num_attention_heads")?;
    let kv_head_count = optional_arch_u32(config, model_type, "num_key_value_heads")?
        .unwrap_or(attention_head_count);
    let attention_head_dim = if is_mla_family(model_type) {
        let qk_nope = require_arch_u64(config, model_type, "qk_nope_head_dim")?;
        let qk_rope = require_arch_u64(config, model_type, "qk_rope_head_dim")?;
        qk_nope.checked_add(qk_rope).and_then(u64_to_u32).ok_or(
            ConvertError::MissingConfigField {
                field: "qk_nope_head_dim + qk_rope_head_dim",
            },
        )?
    } else {
        optional_arch_u32(config, model_type, "head_dim")?
            .unwrap_or_else(|| hidden_size.checked_div(attention_head_count).unwrap_or(0))
    };
    let mut layer_count = require_arch_u32(config, model_type, "num_hidden_layers")?;
    // Nemotron-H: hybrid pattern length is the authoritative layer count (mlx-lm).
    if is_nemotron_h(model_type) {
        let pattern_len = parse_nemotron_hybrid_pattern(config, layer_count).len() as u32;
        if pattern_len > 0 {
            layer_count = pattern_len;
        }
    }
    let vocab_size = require_arch_u32(config, model_type, "vocab_size")?;
    let intermediate_size =
        optional_arch_u32(config, model_type, "intermediate_size")?.unwrap_or(0);

    Ok(ArchitectureParams {
        layer_count,
        hidden_size,
        intermediate_size,
        attention_head_count,
        attention_head_dim,
        kv_head_count,
        vocab_size,
    })
}
