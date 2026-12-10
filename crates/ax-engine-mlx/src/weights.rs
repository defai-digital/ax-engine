use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use mlx_sys::{
    MlxArray, MlxDtype, MlxQuantizationMode, add, astype, broadcast_to, concatenate, contiguous,
    dequantize, dequantize_with_mode, eval, flatten, from_fp8, load_safetensors,
    load_safetensors_mmap, multiply, quantize, reshape, slice, stack, take, transpose, view,
};

use ax_engine_core::{
    NativeLinearAttentionConfig, NativeMlaAttentionConfig, NativeModelArtifacts,
    NativeTensorQuantization, NativeTensorRole, NativeTensorSpec, PipelineRankAssignment,
    WeightSanitize,
};

use crate::fastpath::{
    dense_attention_qkv_packing_enabled, dense_ffn_gate_up_packing_enabled,
    linear_attention_projection_packing_enabled, mtp_sidecar_loading_disabled,
};
use crate::gemma4_assistant_mtp::{Gemma4AssistantMtpStatus, load_gemma4_assistant_mtp_status};
use crate::model::MlaAttentionConfig;
use crate::sampling::MlxSamplingParams;

pub(crate) mod qwen4_exp;
pub(crate) mod qwen4_exp_mtp;

/// All weight arrays for one model.
pub struct ModelWeights {
    pub token_embedding: QuantizedWeight,
    /// `None` for Flash Next (`qwen4_exp`), whose trunk ends in a
    /// hyper-connection mixer rather than a generic final RMSNorm. Every
    /// other family populates this. Generic forward code should read it
    /// through [`ModelWeights::final_norm`] rather than matching directly.
    pub final_norm: Option<MlxArray>,
    pub lm_head: QuantizedWeight,
    pub layers: Vec<LayerWeights>,
    /// Per-layer token embedding table (Gemma4 2B/4B, shape [vocab_per_layer, num_layers*per_layer_dim]).
    pub per_layer_embed: Option<QuantizedWeight>,
    /// Global projection hidden → num_layers*per_layer_dim (Gemma4 2B/4B).
    pub per_layer_model_proj: Option<QuantizedWeight>,
    /// RMSNorm weight over per_layer_dim applied after model projection (Gemma4 2B/4B).
    pub per_layer_proj_norm: Option<MlxArray>,
    /// MTP (Multi-Token Prediction) weights loaded from a `mtp.safetensors` sidecar.
    /// `None` when the checkpoint has no MTP sidecar.
    pub mtp: Option<MtpWeights>,
    /// Gemma 4 Assistant MTP contract/validation status. The assistant forward
    /// path is intentionally separate from the Qwen3-Next `MtpWeights` path.
    pub gemma4_assistant_mtp: Gemma4AssistantMtpStatus,
    /// Gemma4 Assistant pre-projection from target embedding+hidden to assistant hidden.
    pub assistant_pre_projection: Option<QuantizedWeight>,
    /// Gemma4 Assistant post-projection from assistant hidden back to target hidden.
    pub assistant_post_projection: Option<QuantizedWeight>,
    /// EmbeddingGemma sentence-transformers Dense head, projection 1 (hidden →
    /// 4*hidden, no bias, identity). Applied after mean pooling, before L2 norm.
    pub embedding_dense_0: Option<QuantizedWeight>,
    /// EmbeddingGemma sentence-transformers Dense head, projection 2 (4*hidden →
    /// hidden, no bias, identity). Applied after `embedding_dense_0`, before L2 norm.
    pub embedding_dense_1: Option<QuantizedWeight>,
    /// Gemma4 Unified encoder-free vision embedder + connector.
    pub gemma4_unified_vision: Option<Gemma4UnifiedVisionWeights>,
    /// Gemma4 Unified encoder-free audio connector.
    pub gemma4_unified_audio: Option<Gemma4UnifiedAudioWeights>,
    /// Standard Gemma 4 ViT tower + vision-to-language projection.
    pub gemma4_vl_vision: Option<crate::gemma4_vl::Gemma4VlVisionWeights>,
    pub diffusion_self_conditioning: Option<DiffusionSelfConditioningWeights>,
    /// MTP weights for GLM 4.7 Flash: separate sidecar with MLA-based head.
    pub glm_mtp: Option<GlmMtpWeights>,
    /// Root-level DeepSeek V4 hyper-connection head (`hc_head_*`).
    pub deepseek_v4_head: Option<DeepseekV4HeadWeights>,
    /// DeepSeek V4 MTP (nextn) predictor tensors, loaded for a deferred
    /// runtime-MTP phase; not consumed by the forward path yet.
    pub deepseek_v4_nextn: Option<DeepseekV4NextnWeights>,
    /// Unlimited-OCR dual vision (SAM-ViT-B + CLIP-L) + projector.
    pub unlimited_ocr_vision: Option<crate::unlimited_ocr::UnlimitedOcrVisionWeights>,
    /// Qwen3-VL portable ViT tower (WS-V2). `None` until HF vision weights are
    /// mapped for the checkpoint; image prefill fail-closes when media is present.
    pub qwen3_vl_vision: Option<crate::qwen3_vl::Qwen3VlVisionWeights>,
    /// MiniCPM-V 4.6 SigLIP + VitMerger + pixel-shuffle merger.
    pub minicpm_v46_vision: Option<crate::minicpm_v::MiniCpmV46VisionWeights>,
    /// Nemotron H Nano Omni RADIO vision and Parakeet media towers.
    pub nemotron_omni: Option<crate::nemotron_omni::NemotronOmniWeights>,
    /// SSD expert-streaming pager (`ax_expert_stream.json` layer-stack mode).
    /// `None` for the default fully-resident load; when set, MoE expert
    /// stacks are paged per layer instead of resident.
    pub expert_stream: Option<std::sync::Arc<crate::expert_stream::ExpertStackPager>>,
    /// Flash Next (`qwen4_exp`) dedicated trunk weights, loaded through
    /// [`qwen4_exp::load`]. `Some` only for `model_family == "qwen4_exp"`;
    /// every other field above that is family-specific to the generic
    /// trunk (`layers`, per-layer embed/proj, MTP, vision towers, …) stays
    /// at its empty/`None` default on the qwen4_exp load path.
    pub(crate) qwen4_exp: Option<Box<qwen4_exp::Qwen4ExpWeights>>,
    /// Flash Next MTP draft sidecar. Attached when enabled and `mtp.safetensors`
    /// is present next to a `qwen4_exp` trunk; kept separate from the generic
    /// `mtp` head, which stays `None` for this family. Attachment never makes
    /// this route default-on (`certified_default_on` stays false).
    pub(crate) qwen4_exp_mtp: Option<Box<qwen4_exp_mtp::Qwen4ExpMtpWeights>>,
}

const FLASH_NEXT_MTP_SIDECAR_FILE: &str = "mtp.safetensors";

pub(crate) fn flash_next_mtp_sidecar_expected(root: &Path) -> bool {
    flash_next_mtp_sidecar_expected_for(root, mtp_sidecar_loading_disabled())
}

fn flash_next_mtp_sidecar_expected_for(root: &Path, skip: bool) -> bool {
    !skip && root.join(FLASH_NEXT_MTP_SIDECAR_FILE).is_file()
}

/// Load the Flash Next sidecar when enabled and present. Report an invalid
/// sidecar and leave it detached so an explicit `Required` session fails
/// activation.
fn load_flash_next_mtp_candidate(
    artifacts: &NativeModelArtifacts,
    trunk: &qwen4_exp::Qwen4ExpWeights,
) -> Option<Box<qwen4_exp_mtp::Qwen4ExpMtpWeights>> {
    if !flash_next_mtp_sidecar_expected(artifacts.root_dir()) {
        return None;
    }
    match load_flash_next_mtp_for_schedule(&trunk.target_schedule, || {
        qwen4_exp_mtp::load(artifacts.root_dir(), artifacts.manifest(), trunk)
    }) {
        Ok(head) => Some(Box::new(head)),
        Err(error) => {
            tracing::error!(
                target: "ax_engine_mlx::weights",
                %error,
                "Flash Next MTP sidecar failed to attach; MTP is unavailable for this model"
            );
            None
        }
    }
}

fn load_flash_next_mtp_for_schedule<T>(
    schedule: &qwen4_exp::Qwen4ExpTargetSchedule,
    load: impl FnOnce() -> Result<T, WeightLoadError>,
) -> Result<T, WeightLoadError> {
    if let qwen4_exp::Qwen4ExpTargetSchedule::Unavailable(reason) = schedule {
        return Err(WeightLoadError::InvalidLayer(format!(
            "Flash Next target schedule is unavailable: {reason}"
        )));
    }
    load()
}

impl ModelWeights {
    /// The generic final RMSNorm. Populated for every family except Flash
    /// Next (`qwen4_exp`), whose trunk ends in a hyper-connection mixer
    /// instead of a generic norm.
    ///
    /// # Panics
    ///
    /// Panics if called on a `qwen4_exp` load, where `final_norm` is `None`
    /// by construction: that family's forward path must read `qwen4_exp`
    /// weights directly rather than going through this generic accessor.
    pub(crate) fn final_norm(&self) -> &MlxArray {
        self.final_norm.as_ref().expect(
            "ModelWeights::final_norm() called with final_norm == None: this checkpoint has no \
             generic final norm (Flash Next `qwen4_exp` ends in a hyper-connection mixer, not a \
             final RMSNorm); the caller must route qwen4_exp models through their dedicated \
             trunk instead of the generic final_norm accessor",
        )
    }
}

/// The exact weights owned by one static pipeline rank.
///
/// The initial distributed runtime deliberately supports the dense Llama 3
/// family only. Endpoint tensors are optional because only rank 0 embeds
/// tokens and only the final rank applies normalization and the LM head.
pub struct PipelineStageWeights {
    pub assignment: PipelineRankAssignment,
    pub token_embedding: Option<QuantizedWeight>,
    pub final_norm: Option<MlxArray>,
    pub lm_head: Option<QuantizedWeight>,
    /// Layer weights ordered by global layer index in `assignment.layers`.
    pub layers: Vec<LayerWeights>,
}

impl PipelineStageWeights {
    pub(crate) fn global_layer_index(&self, local_index: usize) -> Option<usize> {
        let local = u32::try_from(local_index).ok()?;
        let global = self.assignment.layers.start.checked_add(local)?;
        (global < self.assignment.layers.end).then_some(global as usize)
    }
}

/// Gemma4 Unified vision path, matching vLLM's
/// `Gemma4UnifiedVisionEmbedder` followed by `Gemma4MultimodalEmbedder`.
pub struct Gemma4UnifiedVisionWeights {
    pub patch_ln1_weight: MlxArray,
    pub patch_ln1_bias: MlxArray,
    pub patch_dense: QuantizedWeight,
    pub patch_dense_bias: MlxArray,
    pub patch_ln2_weight: MlxArray,
    pub patch_ln2_bias: MlxArray,
    pub pos_embedding: MlxArray,
    pub pos_norm_weight: MlxArray,
    pub pos_norm_bias: MlxArray,
    pub projection: QuantizedWeight,
}

/// Gemma4 Unified audio path, matching vLLM's direct
/// `Gemma4MultimodalEmbedder` projection.
pub struct Gemma4UnifiedAudioWeights {
    pub projection: QuantizedWeight,
}

pub struct DiffusionSelfConditioningWeights {
    pub pre_norm: MlxArray,
    pub gate_proj: QuantizedWeight,
    pub up_proj: QuantizedWeight,
    pub down_proj: QuantizedWeight,
}

/// Weights for a recurrent MTP (Multi-Token Prediction) draft head.
///
/// The single transformer layer is applied up to `max_depth` times to produce
/// up to `max_depth` speculative draft tokens per decode step.
///
/// Input combination: `fc(cat([rms_norm(embed(prev_token), pre_fc_norm_embedding),
///                              rms_norm(main_hidden, pre_fc_norm_hidden)], dim=-1))`
/// Draft logits: `rms_norm(h, mtp_norm) @ main_model.lm_head`
pub struct MtpWeights {
    /// FC projection: concat(enorm, hnorm) [2*hidden] → hidden.  Plain BF16.
    pub fc: QuantizedWeight,
    /// Final RMSNorm before applying the shared lm_head (mtp.norm.weight).
    pub mtp_norm: MlxArray,
    /// Optional draft-only LM head, re-quantized from the main `lm_head` using
    /// the MTPLX runtime recommendation or an explicit AX override.
    pub draft_lm_head: Option<QuantizedWeight>,
    /// Pre-FC RMSNorm applied to the embedded token (mtp.pre_fc_norm_embedding.weight).
    pub pre_fc_norm_embedding: MlxArray,
    /// Pre-FC RMSNorm applied to the main model hidden state (mtp.pre_fc_norm_hidden.weight).
    pub pre_fc_norm_hidden: MlxArray,
    // Transformer layer norms.
    pub attn_norm: MlxArray,
    pub ffn_norm: MlxArray,
    /// Optional per-head QK norms (Qwen3-style).
    pub q_norm: Option<MlxArray>,
    pub k_norm: Option<MlxArray>,
    // Attention projections.
    pub q_proj: QuantizedWeight,
    pub k_proj: QuantizedWeight,
    pub v_proj: QuantizedWeight,
    pub o_proj: QuantizedWeight,
    // FFN projections.
    pub ffn_layer: LayerWeights,
    /// Number of query heads (inferred from q_proj shape).
    pub n_heads: usize,
    /// Number of KV heads (inferred from k_proj shape).
    pub n_kv_heads: usize,
    /// Per-head dimension (inferred from q_proj / n_heads).
    pub head_dim: usize,
    /// Maximum speculative depth: how many times to apply this head recurrently.
    pub max_depth: usize,
    /// Sampling parameters for draft token generation.
    /// From `mtplx_runtime.json` `recommended_draft_sampler` (default: temp=0.7, top_k=20, top_p=0.95).
    /// Temperature > 0 enables rejection-sampling acceptance instead of greedy argmax comparison.
    pub draft_sampling: MlxSamplingParams,
}

/// Weights for GLM 4.7 Flash MTP head.
///
/// Layout diverges from `MtpWeights` (Qwen3): uses GLM MLA attention (not
/// standard q/k/v/o), fuses tokens via `eh_proj` (not `mtp.fc`), and projects
/// draft logits through a private `shared_head` rather than the shared `lm_head`.
pub struct GlmMtpWeights {
    /// enorm: RMSNorm applied to embedded prev token before concat.
    pub enorm: MlxArray,
    /// hnorm: RMSNorm applied to main hidden state before concat.
    pub hnorm: MlxArray,
    /// eh_proj: [2*hidden → hidden] linear projection.
    pub eh_proj: QuantizedWeight,
    /// shared_head.norm: RMSNorm before draft logit projection.
    pub shared_head_norm: MlxArray,
    /// shared_head.head: [hidden → vocab] draft logit projection.
    pub shared_head: QuantizedWeight,
    /// Full GLM transformer layer (MLA attention + MoE FFN).
    pub layer: LayerWeights,
    /// MLA attention config cloned from main model config at load time.
    pub mla_config: MlaAttentionConfig,
    /// Maximum speculative depth (from `glm_mtp_runtime.json` or default 1).
    pub max_depth: usize,
    /// Draft sampling parameters.
    pub draft_sampling: MlxSamplingParams,
}

/// Weights (and optional quantization data) for one transformer layer.
pub struct LayerWeights {
    pub unlimited_ocr2: Option<crate::unlimited_ocr2::Ocr2LayerWeights>,
    pub attn_norm: MlxArray,
    /// post_attention_layernorm for models that apply it to attention output
    /// before the residual add (for example Gemma4). Qwen3 and GLM4MoELite use
    /// post_attention_layernorm as the pre-FFN norm after the residual instead.
    pub attn_post_norm: Option<MlxArray>,
    pub q_norm: Option<MlxArray>,
    pub k_norm: Option<MlxArray>,
    // Split Q/K/V projections (None for KV-shared layers that reuse a source layer's KV).
    pub q_proj: Option<QuantizedWeight>,
    pub k_proj: Option<QuantizedWeight>,
    pub v_proj: Option<QuantizedWeight>,
    // Packed QKV projection (some architectures).
    pub qkv_packed: Option<QuantizedWeight>,
    /// Separate attention output gate projection (Muse Glimmer):
    /// `sigmoid(normed_x · W_gate)` multiplies the attention output per
    /// head/dim before `o_proj`. Distinct from the Qwen3.5 gate interleaved
    /// into `q_proj`.
    pub attn_out_gate: Option<QuantizedWeight>,
    pub o_proj: Option<QuantizedWeight>,
    // Linear attention (Qwen3.5 hybrid layers). Present instead of full-attention QKV/O.
    pub linear_attn: Option<LinearAttentionWeights>,
    // GLM4MoELite MLA attention. Present instead of standard full-attention Q/K/V.
    pub glm_mla_attn: Option<GlmMlaAttentionWeights>,
    // DeepSeek V4 (Flash) attention + hyper-connection tensors. Present instead
    // of standard full-attention Q/K/V/O for deepseek_v4 manifests.
    pub deepseek_v4: Option<DeepseekV4LayerWeights>,
    // Dense FFN norms and weights.
    pub ffn_norm: MlxArray,
    pub ffn_post_norm: Option<MlxArray>,
    pub gate_proj: Option<QuantizedWeight>,
    pub up_proj: Option<QuantizedWeight>,
    pub gate_up_packed: Option<QuantizedWeight>,
    pub down_proj: Option<QuantizedWeight>,
    // MoE: extra norms (present when this layer has a MoE block).
    pub ffn_norm2: Option<MlxArray>,
    pub ffn_post_norm1: Option<MlxArray>,
    pub ffn_post_norm2: Option<MlxArray>,
    // MoE: router weights.
    pub router_proj: Option<QuantizedWeight>,
    pub router_correction_bias: Option<MlxArray>,
    pub router_scale: Option<MlxArray>,
    /// Precomputed `router_scale * hidden_size^-0.5` for Gemma4 MoE router RMSNorm.
    pub router_combined_scale: Option<MlxArray>,
    /// Per-expert output scale (Gemma4 MoE): multiply top-k weights by this after softmax.
    pub router_expert_scale: Option<MlxArray>,
    /// Per-layer scalar applied to hidden states after the FFN residual (Gemma4).
    pub layer_scalar: Option<MlxArray>,
    /// Per-layer input gate projection: hidden → per_layer_dim (Gemma4 2B/4B).
    pub per_layer_gate: Option<QuantizedWeight>,
    /// Per-layer output projection: per_layer_dim → hidden (Gemma4 2B/4B).
    pub per_layer_proj_w: Option<QuantizedWeight>,
    /// Post-gating RMSNorm weight (Gemma4 2B/4B).
    pub per_layer_post_norm: Option<MlxArray>,
    // MoE: expert weights (shape [num_experts, expert_size, hidden] / packed).
    pub shared_expert_gate: Option<QuantizedWeight>,
    pub shared_gate_up_proj: Option<QuantizedWeight>,
    pub shared_gate_proj: Option<QuantizedWeight>,
    pub shared_up_proj: Option<QuantizedWeight>,
    pub shared_down_proj: Option<QuantizedWeight>,
    pub gate_up_exps_packed: Option<QuantizedWeight>,
    pub gate_exps: Option<QuantizedWeight>,
    pub up_exps: Option<QuantizedWeight>,
    pub down_exps: Option<QuantizedWeight>,
    /// GPT-OSS per-head learned attention sink weight. Shape: `[num_attention_heads]`.
    pub attn_sink: Option<MlxArray>,
    /// Per-layer AWQ-lite smoothing reciprocal `1/s` of shape `[hidden_size]`.
    /// Populated by `apply_rotated_checkpoint` when the rotated checkpoint was
    /// generated with `--smoothing weight_mag`. The forward path multiplies
    /// the rotated activation by this vector before the gate/up matmul so
    /// the per-channel scaling baked into the rotated weights cancels.
    pub rotation_smoothing_inverse: Option<MlxArray>,
    /// SSD expert-streaming source for this layer. When set, the packed
    /// expert fields above stay `None` until the MoE forward pages the
    /// layer's fused expert stack in through this handle.
    pub expert_stream: Option<std::sync::Arc<crate::expert_stream::ExpertLayerSource>>,
}

/// Weights for a GLM4MoELite MLA attention layer.
pub struct GlmMlaAttentionWeights {
    /// q_a_proj and kv_a_proj fused into one `[q_lora_rank + kv_lora_rank + qk_rope_head_dim, hidden]`
    /// weight. Eliminates one matmul kernel launch per layer during prefill.
    pub qa_kva_fused: QuantizedWeight,
    pub q_a_norm: MlxArray,
    pub q_b_proj: QuantizedWeight,
    pub kv_a_norm: MlxArray,
    pub embed_q: QuantizedWeight,
    pub unembed_out: QuantizedWeight,
}

/// Weights for a DeepSeek V4 (Flash) sliding-window compressor
/// (`attn.compressor.*`). Present on layers whose compress ratio is 4 or 128.
pub struct DeepseekV4CompressorWeights {
    /// Fused KV projection (`compressor.wkv`).
    pub kv: QuantizedWeight,
    /// Compressor gate (`compressor.wgate`).
    pub gate: QuantizedWeight,
    /// Absolute positional embedding (`compressor.ape`,
    /// `[coff*head_dim, ratio]` with `coff = 1 + (ratio == 4)`).
    pub ape: MlxArray,
    /// Compressor RMSNorm (`compressor.norm`).
    pub norm: MlxArray,
}

/// Weights for a DeepSeek V4 (Flash) sparse indexer (`attn.indexer.*`).
/// Present only on ratio-4 layers.
pub struct DeepseekV4IndexerWeights {
    /// Per-token score projection (`indexer.weights_proj`).
    pub proj: QuantizedWeight,
    /// Query up-projection (`indexer.wq_b`).
    pub qb: QuantizedWeight,
    /// Indexer compressor KV projection (`indexer.compressor.wkv`).
    pub compressor_kv: QuantizedWeight,
    /// Indexer compressor gate (`indexer.compressor.wgate`).
    pub compressor_gate: QuantizedWeight,
    /// Indexer compressor positional embedding (`indexer.compressor.ape`).
    pub compressor_ape: MlxArray,
    /// Indexer compressor RMSNorm (`indexer.compressor.norm`).
    pub compressor_norm: MlxArray,
}

/// Weights for a DeepSeek V4 (Flash) layer's attention + hyper-connection
/// tensors. The MoE router gate, expert stacks, and shared experts use the
/// generic `LayerWeights` fields (`router_proj`, `gate_exps`, …).
pub struct DeepseekV4LayerWeights {
    /// Q LoRA down-projection (`attn.wq_a`).
    pub wq_a: QuantizedWeight,
    /// RMSNorm over the Q latent (`attn.q_a_norm`).
    pub q_a_norm: MlxArray,
    /// Q LoRA up-projection (`attn.wq_b`).
    pub wq_b: QuantizedWeight,
    /// Fused KV projection (`attn.wkv`) feeding the single latent KV head.
    pub wkv: QuantizedWeight,
    /// RMSNorm over the `wkv` output (`attn.kv_norm`).
    pub kv_norm: MlxArray,
    /// Grouped output down-projection (`attn.wo_a`, per `o_groups`;
    /// `[H*D/G, R_o, G]`).
    pub wo_a: QuantizedWeight,
    /// Output LoRA up-projection (`attn.wo_b`, `o_lora_rank → hidden`).
    pub wo_b: QuantizedWeight,
    /// Learned per-head attention sink (`attn.attn_sink`), `[n_heads]` f32.
    pub attn_sink: Option<MlxArray>,
    /// Hyper-connection attention-branch coefficients (`hc_attn_fn`).
    pub hc_attn_fn: MlxArray,
    /// Hyper-connection attention-branch base (`hc_attn_base`).
    pub hc_attn_base: MlxArray,
    /// Hyper-connection attention-branch scale (`hc_attn_scale`).
    pub hc_attn_scale: MlxArray,
    /// Hyper-connection FFN-branch coefficients (`hc_ffn_fn`).
    pub hc_ffn_fn: MlxArray,
    /// Hyper-connection FFN-branch base (`hc_ffn_base`).
    pub hc_ffn_base: MlxArray,
    /// Hyper-connection FFN-branch scale (`hc_ffn_scale`).
    pub hc_ffn_scale: MlxArray,
    /// Sliding-window compressor (ratio-4/128 layers only).
    pub compressor: Option<DeepseekV4CompressorWeights>,
    /// Sparse indexer (ratio-4 layers only).
    pub indexer: Option<DeepseekV4IndexerWeights>,
    /// Hash-routing token→expert table (`ffn.gate.tid2eid`, `[vocab, topk]`
    /// I32/U32) on the first `num_hash_layers` MoE layers; mutually exclusive
    /// with the generic `router_correction_bias`.
    pub tid2eid: Option<MlxArray>,
}

/// Root-level DeepSeek V4 hyper-connection head (`hc_head_*`), applied before
/// the final norm to collapse the packed residual stream.
pub struct DeepseekV4HeadWeights {
    pub hc_head_fn: MlxArray,
    pub hc_head_base: MlxArray,
    pub hc_head_scale: MlxArray,
}

/// DeepSeek V4 MTP (nextn) predictor tensors. Loaded from manifest-side
/// nextn roles (GGUF layout `layers.N.nextn.*` / raw HF `mtp.N.*`) and/or the
/// `mtp.safetensors` sidecar. The block itself (`layer`) is one full V4
/// transformer layer: GGUF-layout manifests carry it at layer index
/// `num_hidden_layers`, raw-HF packages ship it in the sidecar.
#[derive(Default)]
pub struct DeepseekV4NextnWeights {
    /// MTP embedding projection (`nextn.e_proj` / `mtp.N.e_proj`).
    pub e_proj: Option<QuantizedWeight>,
    /// MTP hidden projection (`nextn.h_proj` / `mtp.N.h_proj`).
    pub h_proj: Option<QuantizedWeight>,
    /// MTP fused embedding+hidden projection (`nextn.eh_proj`).
    pub eh_proj: Option<QuantizedWeight>,
    /// MTP embedding RMSNorm (`nextn.enorm`).
    pub enorm: Option<MlxArray>,
    /// MTP hidden RMSNorm (`nextn.hnorm`).
    pub hnorm: Option<MlxArray>,
    /// MTP shared-head RMSNorm (`nextn.shared_head_norm` / `mtp.N.norm`).
    pub shared_head_norm: Option<MlxArray>,
    /// MTP shared token embedding (`nextn.embed_tokens`).
    pub embed_tokens: Option<QuantizedWeight>,
    /// MTP shared LM head (`nextn.shared_head_head`).
    pub shared_head_head: Option<QuantizedWeight>,
    /// MTP-specific hyper-connection head (`mtp.N.hc_head_*`). When absent the
    /// draft path falls back to the target root head (legacy packs only).
    pub hc_head: Option<DeepseekV4HeadWeights>,
    /// The nextn transformer block (raw-path attention + learned-router MoE,
    /// never hash-routed). `None` when the artifact ships only the
    /// manifest-side sidecar roles (deferred runtime-MTP phase).
    pub layer: Option<Box<LayerWeights>>,
}

impl DeepseekV4NextnWeights {
    fn is_empty(&self) -> bool {
        self.e_proj.is_none()
            && self.h_proj.is_none()
            && self.eh_proj.is_none()
            && self.enorm.is_none()
            && self.hnorm.is_none()
            && self.shared_head_norm.is_none()
            && self.embed_tokens.is_none()
            && self.shared_head_head.is_none()
            && self.hc_head.is_none()
            && self.layer.is_none()
    }

    /// Fill every missing piece from `sidecar` (manifest-side tensors win).
    fn merged_with(mut self, sidecar: DeepseekV4NextnWeights) -> DeepseekV4NextnWeights {
        self.e_proj = self.e_proj.or(sidecar.e_proj);
        self.h_proj = self.h_proj.or(sidecar.h_proj);
        self.eh_proj = self.eh_proj.or(sidecar.eh_proj);
        self.enorm = self.enorm.or(sidecar.enorm);
        self.hnorm = self.hnorm.or(sidecar.hnorm);
        self.shared_head_norm = self.shared_head_norm.or(sidecar.shared_head_norm);
        self.embed_tokens = self.embed_tokens.or(sidecar.embed_tokens);
        self.shared_head_head = self.shared_head_head.or(sidecar.shared_head_head);
        self.hc_head = self.hc_head.or(sidecar.hc_head);
        self.layer = self.layer.or(sidecar.layer);
        self
    }
}

/// Weights for a Qwen3.5 GatedDelta linear-attention layer.
///
/// Also carries Nemotron-H Mamba-2 mixer tensors when `in_proj_qkvz` is the
/// packed Mamba `in_proj` (gate | conv_input | dt) and `d` / `conv1d_bias` are set.
pub struct LinearAttentionWeights {
    pub in_proj_qkv: Option<QuantizedWeight>,
    pub in_proj_z: Option<QuantizedWeight>,
    pub in_proj_a: Option<QuantizedWeight>,
    pub in_proj_b: Option<QuantizedWeight>,
    pub in_proj_qkvz: Option<QuantizedWeight>,
    pub in_proj_ba: Option<QuantizedWeight>,
    /// Load-time row-concat of matching-bit `in_proj_qkvz` + `in_proj_ba`.
    /// Prefill `qw`s this once instead of concatenating packed weights every
    /// layer/chunk. Mixed-bit AXQ layers leave this `None`.
    pub fused_qkvz_ba: Option<QuantizedWeight>,
    /// Prefill-only 2-bit gs32 overlay of `in_proj_qkvz`. Checkpoint files
    /// stay 4/6-bit; decode keeps the original pack. Not a Hub requant.
    pub prefill_q2_qkvz: Option<QuantizedWeight>,
    /// Prefill-only 2-bit gs32 overlay of `in_proj_ba`.
    pub prefill_q2_ba: Option<QuantizedWeight>,
    /// Conv1d kernel dequantized at load time so `linear_attention_forward` never
    /// re-dequantizes per step. Shape: `[conv_dim, conv_kernel_dim, 1]`.
    pub conv1d_dense: MlxArray,
    /// Optional conv1d bias (Nemotron-H Mamba-2 `use_conv_bias=true`).
    pub conv1d_bias: Option<MlxArray>,
    pub dt_bias: MlxArray,
    pub a_log: MlxArray,
    /// Mamba-2 skip residual `D` (per head). Qwen gated-delta leaves this `None`.
    pub d: Option<MlxArray>,
    pub norm: MlxArray,
    pub out_proj: QuantizedWeight,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LinearAttentionProjectionRowSource {
    Qkv(usize),
    Z(usize),
    B(usize),
    A(usize),
}

/// Lazily built `[in, out]` transposed *view* (no copy) of an unquantized
/// `[out, in]` weight, reused by every matmul instead of rebuilding the view
/// per call.
///
/// A clone starts EMPTY on purpose: code that clones a weight and then swaps
/// the clone's `weight` must never inherit a view of the old tensor. Replacing
/// `weight` in place on a weight that may already have served a projection
/// requires [`QuantizedWeight::invalidate_weight_t_view`].
///
/// The view is evaluated before it is cached. Weights are shared across worker
/// threads, and an unevaluated view stays bound to the creating thread's
/// stream: another thread that evaluates a graph holding it fails with "There
/// is no Stream(gpu, N) in current thread".
#[derive(Default)]
pub struct WeightViewCell(std::sync::OnceLock<MlxArray>);

impl Clone for WeightViewCell {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl WeightViewCell {
    pub(crate) fn get_or_build(&self, build: impl FnOnce() -> MlxArray) -> MlxArray {
        if let Some(view) = self.0.get() {
            return view.clone();
        }
        let view = build();
        // Inside a function transformation (compile trace) eval is refused;
        // use the view uncached rather than publish a traced array.
        if mlx_sys::transforms::try_eval(&[&view]).is_err() {
            return view;
        }
        self.0.get_or_init(|| view).clone()
    }

    fn reset(&mut self) {
        self.0 = std::sync::OnceLock::new();
    }
}

/// A weight matrix plus optional MLX affine quantization metadata.
///
/// When `scales` is `Some`, the weight tensor contains packed affine-quantized
/// integers and must be multiplied via `mlx_quantized_matmul` rather than
/// regular matmul.
///
/// `Clone` is implemented because `MlxArray` clones are cheap refcount bumps
/// (`mlx_array_set`), and per-layer compiled closures (e.g. the compiled
/// shared-expert forward) need to capture cloned `QuantizedWeight`s as graph
/// constants.
#[derive(Clone)]
pub struct QuantizedWeight {
    pub weight: MlxArray,
    pub scales: Option<MlxArray>,
    /// Affine (or mode-specific) **group** quant biases, shape tied to groups —
    /// **not** the dense per-expert Linear bias.
    pub biases: Option<MlxArray>,
    pub group_size: i32,
    pub bits: i32,
    /// Quantization mode string from the manifest (`affine`, `mxfp4`, …).
    /// Defaults to affine for legacy checkpoints.
    pub mode: String,
    /// Dense Linear bias for switch/expert layers, shape `[num_experts, out]`.
    /// Matches mlx-lm `SwitchLinear.bias` / `QuantizedSwitchLinear.bias`, applied
    /// as `y += bias[indices]` after `gather_qmm` (see switch_layers.py).
    pub linear_bias: Option<MlxArray>,
    /// Contiguous `[in, out]` view of an unquantized `[out, in]` weight,
    /// materialized once at load. Decode `qw` uses this so each token does a
    /// coalesced `x @ W_t` instead of a lazy strided transpose of a multi-GB
    /// `lm_head`. Quantized tensors leave this `None`.
    pub decode_weight_t: Option<MlxArray>,
    /// Load-time affine decode cache of an unquantized `lm_head`.
    /// Decode `qw` prefers this (2-bit gs=64) so each token streams ~0.4 GB
    /// instead of 2.54 GB BF16. Prefill keeps the BF16 `W_t` GEMM. Not a Hub
    /// requant; the checkpoint files are unchanged.
    pub decode_q2_weight: Option<MlxArray>,
    pub decode_q2_scales: Option<MlxArray>,
    pub decode_q2_biases: Option<MlxArray>,
    /// Lazily built `[in, out]` transposed *view* of an unquantized `[out, in]`
    /// weight (no copy); reused by every decode/prefill matmul instead of
    /// rebuilding the view per call.
    ///
    /// An MLX transpose is metadata only, so this cached view is bit-identical
    /// to a per-call transpose: `matmul` sees the same strided operand either
    /// way. Quantized weights never take that path and leave the lock empty.
    pub weight_t_view: WeightViewCell,
}

/// Decode-only `lm_head` cache. 2-bit gs64 cuts ~2.14 GB/token vs BF16
/// (q4 left ~0.8 tok/s on the 1.20 bar). Prefill must not use this cache.
pub(crate) const DECODE_LM_HEAD_QUANT_BITS: i32 = 2;
pub(crate) const DECODE_LM_HEAD_QUANT_GROUP_SIZE: i32 = 64;

impl QuantizedWeight {
    pub(crate) fn new(
        weight: MlxArray,
        scales: Option<MlxArray>,
        biases: Option<MlxArray>,
    ) -> Self {
        Self::with_quantization(weight, scales, biases, None)
    }

    pub(crate) fn with_quantization(
        weight: MlxArray,
        scales: Option<MlxArray>,
        biases: Option<MlxArray>,
        quantization: Option<&NativeTensorQuantization>,
    ) -> Self {
        let quantization = quantization.cloned().unwrap_or_default();
        Self {
            weight,
            scales,
            biases,
            group_size: quantization.group_size as i32,
            bits: quantization.bits as i32,
            mode: if quantization.mode.is_empty() {
                "affine".to_string()
            } else {
                quantization.mode
            },
            linear_bias: None,
            decode_weight_t: None,
            decode_q2_weight: None,
            decode_q2_scales: None,
            decode_q2_biases: None,
            weight_t_view: WeightViewCell::default(),
        }
    }

    /// Output rows `start..end` of a quantized `[out, ...]` weight as views of
    /// the same buffers: a projection through it yields those output columns
    /// of the full projection. `None` for an unquantized weight, one with a
    /// dense bias, or a range outside the weight.
    pub(crate) fn row_range(&self, start: i32, end: i32) -> Option<Self> {
        let rows = *self.weight.shape().first()?;
        if self.linear_bias.is_some() || start < 0 || start >= end || end > rows {
            return None;
        }
        let rows_of = |array: &MlxArray| {
            let shape = array.shape();
            (shape.len() == 2 && shape[0] == rows)
                .then(|| mlx_sys::slice(array, &[start, 0], &[end, shape[1]], &[1, 1], None))
        };
        Some(Self {
            weight: rows_of(&self.weight)?,
            scales: Some(rows_of(self.scales.as_ref()?)?),
            biases: match self.biases.as_ref() {
                Some(biases) => Some(rows_of(biases)?),
                None => None,
            },
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            linear_bias: None,
            decode_weight_t: None,
            decode_q2_weight: None,
            decode_q2_scales: None,
            decode_q2_biases: None,
            weight_t_view: WeightViewCell::default(),
        })
    }

    pub(crate) fn with_linear_bias(mut self, linear_bias: Option<MlxArray>) -> Self {
        self.linear_bias = linear_bias;
        self
    }

    /// Drop the cached `[in, out]` transposed view.
    ///
    /// Required whenever `weight` is replaced in place after a projection could
    /// already have cached the view: a cached transpose is a view of the old
    /// tensor, so it must never outlive it.
    pub(crate) fn invalidate_weight_t_view(&mut self) {
        self.weight_t_view.reset();
    }

    /// Keep the checkpoint's target head identical across prefill, decode, and verification.
    pub(crate) fn prepare_lm_head_for_inference(&mut self) {
        // A lossy cache belongs to a draft head, never the target distribution.
        self.decode_q2_weight = None;
        self.decode_q2_scales = None;
        self.decode_q2_biases = None;
        self.prepare_contiguous_decode_weight_t();
    }

    /// Materialize a contiguous `[in, out]` copy of an unquantized weight.
    ///
    /// Intended for the decode `lm_head` only. After the copy is resident,
    /// `weight` is replaced with a lazy `[out, in]` transpose *of that copy*
    /// so decode does not keep a second 2.54 GB buffer in the Metal
    /// residency set. No-ops when the tensor is quantized, not rank-2, or
    /// already prepared.
    pub(crate) fn prepare_contiguous_decode_weight_t(&mut self) {
        if self.decode_weight_t.is_some() || self.scales.is_some() {
            return;
        }
        let shape = self.weight.shape();
        if shape.len() != 2 || shape[0] <= 0 || shape[1] <= 0 {
            return;
        }
        let transposed = contiguous(&transpose(&self.weight, &[1, 0], None), None);
        eval(&[&transposed]);
        // Drop the original [out, in] allocation. Readers that still want
        // that layout go through a lazy view of the single W_t buffer.
        self.weight = transpose(&transposed, &[1, 0], None);
        self.invalidate_weight_t_view();
        self.decode_weight_t = Some(transposed);
    }

    #[cfg(test)]
    /// Explicitly build a lossy 2-bit gs64 affine cache for experiments.
    /// Target-head loading must use `prepare_lm_head_for_inference` instead.
    ///
    /// Same `mlx_sys::quantize` path as MTP `draft_lm_head`. No-ops when the
    /// tensor is already quantized, not rank-2, or last dim is not a
    /// multiple of 64.
    pub(crate) fn prepare_decode_q2_lm_head(&mut self) {
        if self.decode_q2_weight.is_some() || self.scales.is_some() {
            return;
        }
        let shape = self.weight.shape();
        if shape.len() != 2 || shape[0] <= 0 || shape[1] <= 0 {
            return;
        }
        if shape[1] % DECODE_LM_HEAD_QUANT_GROUP_SIZE != 0 {
            return;
        }
        let dense = astype(&self.weight, MlxDtype::Bfloat16, None);
        eval(&[&dense]);
        let quantized = quantize(
            &dense,
            Some(DECODE_LM_HEAD_QUANT_GROUP_SIZE),
            Some(DECODE_LM_HEAD_QUANT_BITS),
            MlxQuantizationMode::Affine,
            None,
            None,
        );
        if quantized.len() < 3 {
            return;
        }
        eval(&[&quantized[0], &quantized[1], &quantized[2]]);
        self.decode_q2_weight = Some(quantized[0].clone());
        self.decode_q2_scales = Some(quantized[1].clone());
        self.decode_q2_biases = Some(quantized[2].clone());
    }

    pub(crate) fn is_quantized(&self) -> bool {
        self.scales.is_some()
    }

    pub(crate) fn mlx_quantization_mode(&self) -> MlxQuantizationMode {
        match self.mode.as_str() {
            "mxfp4" => MlxQuantizationMode::Mxfp4,
            "mxfp8" => MlxQuantizationMode::Mxfp8,
            "nvfp4" => MlxQuantizationMode::Nvfp4,
            // Some MXFP4 packs label tensors `affine` but ship no group-bias
            // channel. Affine dequant panics without biases; treat the 4/32
            // no-bias contract as MXFP4.
            _ if self.scales.is_some()
                && self.biases.is_none()
                && self.bits == 4
                && self.group_size == 32 =>
            {
                MlxQuantizationMode::Mxfp4
            }
            _ => MlxQuantizationMode::Affine,
        }
    }

    /// Affine group-quantized linear (has scales **and** group biases).
    ///
    /// MXFP4/MXFP8/NVFP4 keep scales but have no group-bias channel. Affine-only
    /// fused qmm helpers must not treat those modes as affine or MLX panics
    /// (`Biases must be provided for affine quantization`).
    pub(crate) fn is_affine_quantized(&self) -> bool {
        self.scales.is_some()
            && self.biases.is_some()
            && matches!(self.mlx_quantization_mode(), MlxQuantizationMode::Affine)
    }

    /// Scales-only MXFP4 linear (4-bit, group 32, no group-bias channel).
    pub(crate) fn is_mxfp4_quantized(&self) -> bool {
        self.scales.is_some()
            && self.biases.is_none()
            && matches!(self.mlx_quantization_mode(), MlxQuantizationMode::Mxfp4)
    }

    /// Quantized linear the fused C++ qmm helpers can host: affine with group
    /// biases, or scales-only MXFP4 (the shim infers the mode from the absent
    /// bias channel). MXFP8/NVFP4 stay excluded — their Metal kernels cannot
    /// shapeless-compile and no fused path has measured evidence on them.
    pub(crate) fn is_fused_qmm_quantized(&self) -> bool {
        self.is_affine_quantized() || self.is_mxfp4_quantized()
    }

    pub(crate) fn matching_affine_quant(&self, other: &Self) -> bool {
        self.is_affine_quantized()
            && other.is_affine_quantized()
            && self.bits == other.bits
            && self.group_size == other.group_size
            && self.mode == other.mode
            && self.bits > 0
            && self.group_size > 0
    }

    /// Matching MXFP4 pair (scales, no group biases, same gs/bits).
    pub(crate) fn matching_mxfp4_quant(&self, other: &Self) -> bool {
        matches!(self.mlx_quantization_mode(), MlxQuantizationMode::Mxfp4)
            && matches!(other.mlx_quantization_mode(), MlxQuantizationMode::Mxfp4)
            && self.bits == other.bits
            && self.group_size == other.group_size
            && self.scales.is_some()
            && other.scales.is_some()
            && self.biases.is_none()
            && other.biases.is_none()
            && self.bits > 0
            && self.group_size > 0
    }

    /// Concatenate two matching affine or MXFP4 projections along the output axis.
    pub(crate) fn concat_output_rows(&self, other: &Self) -> Option<Self> {
        if !self.matching_affine_quant(other) && !self.matching_mxfp4_quant(other) {
            return None;
        }
        // The fused result carries no dense bias; keep biased pairs split.
        if self.linear_bias.is_some() || other.linear_bias.is_some() {
            return None;
        }
        let a_shape = self.weight.shape();
        let b_shape = other.weight.shape();
        if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[1] != b_shape[1] {
            return None;
        }
        let weight = concatenate(&[&self.weight, &other.weight], 0, None);
        let scales = concatenate(&[self.scales.as_ref()?, other.scales.as_ref()?], 0, None);
        let biases = match (&self.biases, &other.biases) {
            (Some(ab), Some(bb)) => Some(concatenate(&[ab, bb], 0, None)),
            (None, None) => None,
            _ => return None,
        };
        Some(Self {
            weight,
            scales: Some(scales),
            biases,
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
            linear_bias: None,
            decode_weight_t: None,
            decode_q2_weight: None,
            decode_q2_scales: None,
            decode_q2_biases: None,
            // `weight` is a brand-new concatenated array, so its transposed view
            // must be rebuilt rather than inherited from either input.
            weight_t_view: WeightViewCell::default(),
        })
    }

    /// One word of bits / group size / resolved mode / explicit-input layout.
    ///
    /// Compiled S=2 verify graphs take weights as explicit inputs, so layers
    /// that share this contract can reuse one closure. Distinct contracts must
    /// not share: `bits`/`group_size`/`mode` are captured in the traced qmm,
    /// while optional tensor presence changes the positional input schema.
    pub(crate) fn compile_contract_word(&self) -> u64 {
        let mode = match self.mlx_quantization_mode() {
            MlxQuantizationMode::Affine => 0u64,
            MlxQuantizationMode::Mxfp4 => 1,
            MlxQuantizationMode::Mxfp8 => 2,
            MlxQuantizationMode::Nvfp4 => 3,
        };
        let bits = (self.bits as u32 as u64) & 0xff;
        let gs = (self.group_size as u32 as u64) & 0xffff;
        let scales = u64::from(self.scales.is_some());
        let group_bias = u64::from(self.biases.is_some());
        let linear_bias = u64::from(self.linear_bias.is_some());
        bits | (gs << 8) | (mode << 24) | (scales << 28) | (group_bias << 29) | (linear_bias << 30)
    }
}

/// Fold several quant contracts into a compile-cache salt.
pub(crate) fn compile_quant_contract_salt(weights: &[&QuantizedWeight]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15;
    for w in weights {
        h ^= w.compile_contract_word();
        h = h.rotate_left(13);
        h = h.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    }
    h
}

/// Shared layer slot for identity-safe verify compiles whose weights are
/// function inputs. Pair with [`compile_quant_contract_salt`] on the compile id.
pub(crate) const SHARED_VERIFY_COMPILE_LAYER: usize = 0;

impl LinearAttentionWeights {
    /// Materialize matching-bit QKVZ+BA into one packed weight at load.
    pub(crate) fn prepare_fused_qkvz_ba_prefill(&mut self) {
        if self.fused_qkvz_ba.is_some() {
            return;
        }
        let (Some(qkvz), Some(ba)) = (&self.in_proj_qkvz, &self.in_proj_ba) else {
            return;
        };
        let Some(fused) = qkvz.concat_output_rows(ba) else {
            return;
        };
        eval_packed_projection(&fused);
        self.fused_qkvz_ba = Some(fused);
    }

    /// Build 2-bit gs32 prefill overlays of packed QKVZ/BA.
    ///
    /// Dequantizes the checkpoint affine pack and requants to 2-bit. No-ops
    /// when either projection is missing, not affine-quantized, or already
    /// 2-bit. Decode keeps `in_proj_qkvz` / `in_proj_ba`.
    pub(crate) fn prepare_prefill_q2_projections(&mut self) {
        if self.prefill_q2_qkvz.is_some() || self.prefill_q2_ba.is_some() {
            return;
        }
        self.prefill_q2_qkvz = self
            .in_proj_qkvz
            .as_ref()
            .and_then(requant_affine_to_prefill_q2);
        self.prefill_q2_ba = self
            .in_proj_ba
            .as_ref()
            .and_then(requant_affine_to_prefill_q2);
    }
}

/// Prefill-only LA projection overlay. Same `mlx_sys::quantize` path as the
/// decode 2-bit `lm_head`, but gs32 to match the packed QKVZ/BA group size.
pub(crate) const PREFILL_LA_Q2_BITS: i32 = 2;
pub(crate) const PREFILL_LA_Q2_GROUP_SIZE: i32 = 32;
/// Prefill-only FFN overlay: keep checkpoint bits, requant gs32→gs64.
pub(crate) const PREFILL_FFN_GS64_GROUP_SIZE: i32 = 64;
/// Prefill-only FFN overlay: 3-bit gs32 (between washed 2-bit and steel 4/6-bit).
pub(crate) const PREFILL_FFN_Q3_BITS: i32 = 3;
pub(crate) const PREFILL_FFN_Q3_GROUP_SIZE: i32 = 32;

pub(crate) fn requant_affine_to_prefill_q2(src: &QuantizedWeight) -> Option<QuantizedWeight> {
    let scales = src.scales.as_ref()?;
    // `is_affine_quantized`, not the mode string: an "affine"-labelled
    // scales-only 4-bit/g32 weight runs as MXFP4, and an affine dequantize
    // without biases panics at load.
    if src.bits <= PREFILL_LA_Q2_BITS || src.group_size <= 0 || !src.is_affine_quantized() {
        return None;
    }
    let dense = dequantize(
        &src.weight,
        scales,
        src.biases.as_ref(),
        Some(src.group_size),
        Some(src.bits),
        None,
    );
    let last = *dense.shape().last()?;
    if last <= 0 || last % PREFILL_LA_Q2_GROUP_SIZE != 0 {
        return None;
    }
    let quantized = quantize(
        &dense,
        Some(PREFILL_LA_Q2_GROUP_SIZE),
        Some(PREFILL_LA_Q2_BITS),
        MlxQuantizationMode::Affine,
        None,
        None,
    );
    if quantized.len() < 3 {
        return None;
    }
    eval(&[&quantized[0], &quantized[1], &quantized[2]]);
    Some(QuantizedWeight {
        weight: quantized[0].clone(),
        scales: Some(quantized[1].clone()),
        biases: Some(quantized[2].clone()),
        group_size: PREFILL_LA_Q2_GROUP_SIZE,
        bits: PREFILL_LA_Q2_BITS,
        mode: "affine".to_string(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

/// Prefill-only FFN overlay: dequant then requant affine at gs64, same bits.
///
/// Not Hub requant, not 2-bit (washed). Targets the isolated 1.314 s FFN
/// `quantized_matmul` wall by selecting MLX's gs64 kernel.
pub(crate) fn requant_affine_to_prefill_gs64(src: &QuantizedWeight) -> Option<QuantizedWeight> {
    let scales = src.scales.as_ref()?;
    if src.bits <= 0
        || src.group_size <= 0
        || src.group_size == PREFILL_FFN_GS64_GROUP_SIZE
        || !src.is_affine_quantized()
    {
        return None;
    }
    let dense = dequantize(
        &src.weight,
        scales,
        src.biases.as_ref(),
        Some(src.group_size),
        Some(src.bits),
        None,
    );
    let last = *dense.shape().last()?;
    if last <= 0 || last % PREFILL_FFN_GS64_GROUP_SIZE != 0 {
        return None;
    }
    let quantized = quantize(
        &dense,
        Some(PREFILL_FFN_GS64_GROUP_SIZE),
        Some(src.bits),
        MlxQuantizationMode::Affine,
        None,
        None,
    );
    if quantized.len() < 3 {
        return None;
    }
    eval(&[&quantized[0], &quantized[1], &quantized[2]]);
    Some(QuantizedWeight {
        weight: quantized[0].clone(),
        scales: Some(quantized[1].clone()),
        biases: Some(quantized[2].clone()),
        group_size: PREFILL_FFN_GS64_GROUP_SIZE,
        bits: src.bits,
        mode: "affine".to_string(),
        linear_bias: src.linear_bias.clone(),
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

/// Prefill-only FFN overlay: dequant then requant affine at 3-bit gs32.
///
/// Not Hub requant, not 2-bit (washed), not gs64 (regressed). Targets the
/// isolated 1.314 s FFN `quantized_matmul` wall via a different MLX bits
/// specialization. No-ops when the source is already ≤3-bit.
pub(crate) fn requant_affine_to_prefill_q3(src: &QuantizedWeight) -> Option<QuantizedWeight> {
    let scales = src.scales.as_ref()?;
    if src.bits <= PREFILL_FFN_Q3_BITS || src.group_size <= 0 || !src.is_affine_quantized() {
        return None;
    }
    let dense = dequantize(
        &src.weight,
        scales,
        src.biases.as_ref(),
        Some(src.group_size),
        Some(src.bits),
        None,
    );
    let last = *dense.shape().last()?;
    if last <= 0 || last % PREFILL_FFN_Q3_GROUP_SIZE != 0 {
        return None;
    }
    let quantized = quantize(
        &dense,
        Some(PREFILL_FFN_Q3_GROUP_SIZE),
        Some(PREFILL_FFN_Q3_BITS),
        MlxQuantizationMode::Affine,
        None,
        None,
    );
    if quantized.len() < 3 {
        return None;
    }
    eval(&[&quantized[0], &quantized[1], &quantized[2]]);
    Some(QuantizedWeight {
        weight: quantized[0].clone(),
        scales: Some(quantized[1].clone()),
        biases: Some(quantized[2].clone()),
        group_size: PREFILL_FFN_Q3_GROUP_SIZE,
        bits: PREFILL_FFN_Q3_BITS,
        mode: "affine".to_string(),
        linear_bias: src.linear_bias.clone(),
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

/// Materialize contiguous `weight` / `scales` / `biases` for prefill qmm.
///
/// Does not change bits or group size. Not the closed activation
/// `contiguous([B,S,H])` FFN path.
pub(crate) fn contiguous_affine_weight(src: &QuantizedWeight) -> QuantizedWeight {
    let weight = contiguous(&src.weight, None);
    let scales = src.scales.as_ref().map(|s| contiguous(s, None));
    let biases = src.biases.as_ref().map(|b| contiguous(b, None));
    let mut refs: Vec<&MlxArray> = vec![&weight];
    if let Some(s) = scales.as_ref() {
        refs.push(s);
    }
    if let Some(b) = biases.as_ref() {
        refs.push(b);
    }
    eval(&refs);
    QuantizedWeight {
        weight,
        scales,
        biases,
        group_size: src.group_size,
        bits: src.bits,
        mode: src.mode.clone(),
        linear_bias: src.linear_bias.clone(),
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    }
}

/// Tensors above this size bust MLX's default per-command-buffer byte cap
/// (40–50 MB depending on GPU architecture) on their own.
const BUFFER_CAP_BIG_TENSOR_BYTES: u64 = 48 * 1024 * 1024;
/// Minimum count of cap-busting tensors before the checkpoint is treated as
/// MoE-class for buffer-cap purposes. Dense checkpoints carry ~2 (embedding
/// + lm_head); MoE expert stacks push this to ~90–150.
pub(crate) const BUFFER_CAP_MIN_BIG_TENSORS: usize = 16;
const BUFFER_CAP_TARGET_MB: u32 = 1024;
const BUFFER_CAP_TARGET_OPS: u32 = 1000;

/// Whether a model family may use the optimistic MLX command-buffer caps.
///
/// Unlimited-OCR is a compact MXFP8 MoE whose vision-prefill/decode mix does
/// not benefit from the Qwen gather-QMM overlap tuning. On MLX 0.32 / M5 Max,
/// setting both 1024 MB and 1000 ops regresses its end-to-end generation by
/// roughly 26%, so retain MLX's defaults for this family. Explicitly supplied
/// `MLX_MAX_*_PER_BUFFER` variables remain untouched and still take precedence.
///
/// Gemma is excluded for the same reason with direct A/B evidence: the caps
/// were promoted on Qwen3-Coder-Next decode (70.19 vs 54.88 tok/s), but on
/// MLX 0.32.0 / M5 Max the adjacent-commit pair around 6cf02b11 (the commit
/// that made the raise effective on the server path) measures Gemma 4
/// 26B-A4B 4-bit at p2048 prefill 4164 -> 2829 tok/s (-32%) and decode
/// 141.8 -> 128.5 tok/s (-9%): giant command buffers stop `async_eval` from
/// overlapping host graph build with GPU execution on the dual-path
/// dense+MoE layer shape. A pure loss both ways, so Gemma keeps MLX's
/// defaults.
///
/// `qwen3_5` (Qwen3.5/Qwen3.6 hybrids) is excluded on the same mechanism with
/// server-path A/B evidence on Qwen3.6-35B-A3B-6bit-MTP (M3 Max, 2 warmups +
/// 5 reps, 273-token prompt, sampled decode): with the raise, prefill
/// degrades one-way across requests (816 -> 579 tok/s and still falling,
/// warmups 856-890); with MLX defaults it stays flat (937 -> 895, mean
/// +26%). The published 6-bit MTP matrix shows the same signature on M5 Max
/// (35B-A3B prefill 971 -> 517 tok/s from the pre-caps 6.9.0 build to the
/// capped 6.12.1 build) while MTP decode stayed flat (143-145 tok/s), so the
/// decode win the raise was promoted on does not materialize for this family
/// on the server path. `qwen3_next` (Coder-Next) keeps the raise despite a
/// measured ~5-6% prefill cost (interleaved A/B, sampled decode parity): its
/// promotion evidence is the greedy server decode path (+28%), which
/// dominates the coding workload. `glm4_moe_lite` measured parity.
///
/// On Neural Accelerator hosts (M5+, macOS 26.2+) the raise is additionally
/// restricted to `qwen3_next`. mlxcel leaves MLX defaults on M5+; AX keeps
/// the Coder-Next decode win and otherwise matches that leave-default
/// policy. Pre-M5 eligible families still raise.
fn auto_buffer_caps_supported_for_family(model_family: &str) -> bool {
    !matches!(
        model_family,
        "unlimited_ocr" | "unlimited-ocr" | "deepseekocr" | "qwen3_5"
    ) && !model_family.contains("gemma")
}

/// Whether this family should auto-raise Metal command-buffer caps on the
/// current host. Family exclusions always win. On an active Neural
/// Accelerator the raise is `qwen3_next` only.
pub(crate) fn should_auto_raise_metal_buffer_caps(model_family: &str) -> bool {
    should_auto_raise_metal_buffer_caps_for(
        crate::fastpath::auto_buffer_caps_enabled(),
        auto_buffer_caps_supported_for_family(model_family),
        crate::hardware::neural_accelerator_active(),
        model_family,
    )
}

pub(crate) fn should_auto_raise_metal_buffer_caps_for(
    auto_enabled: bool,
    family_supported: bool,
    neural_accelerator_active: bool,
    model_family: &str,
) -> bool {
    if !auto_enabled || !family_supported {
        return false;
    }
    if neural_accelerator_active {
        return model_family.eq_ignore_ascii_case("qwen3_next");
    }
    true
}

/// The byte cap [`should_raise_metal_buffer_byte_cap_for`] families get.
/// Decode gains nothing at 100 MB and all of it from 200 MB up; the cap stays
/// near the low end of that plateau because prefill gives a little back as
/// it grows (see below).
const BUFFER_BYTE_CAP_ONLY_TARGET_MB: u32 = 256;

/// Whether this family raises only the byte cap on the current host.
///
/// `qwen4_exp` (Flash Next) on a Neural Accelerator host: one decode step
/// reads more weight bytes than MLX's default byte cap admits per command
/// buffer, so the step is split into many of them. On the MacBook Pro M5 Max
/// 128 GB with the Qwen 3.8 Flash Next MXFP4 pack, greedy decode measures
/// 58.0 to 58.2 tok/s at the default and at 100 MB, and 60.0 to 60.3 tok/s at
/// 200, 400, 512, 1000, 4000 MB and unlimited (interleaved arms of one
/// binary, identical output). Effective prefill over a 1.5k-token prompt is
/// 3190 to 3255 tok/s at the default, 3059 at 200 MB and 2940 to 3005 from
/// 400 MB up; over a 16k-token prompt 926 to 947 at the default against 886
/// to 932 with the cap raised. Raising the op-count cap as well gives no
/// further decode gain and costs prefill (2235 tok/s at 1000 ops over the
/// 1.5k prompt), so the op cap stays at MLX's default.
pub(crate) fn should_raise_metal_buffer_byte_cap_for(
    auto_enabled: bool,
    neural_accelerator_active: bool,
    model_family: &str,
) -> bool {
    auto_enabled && neural_accelerator_active && model_family == "qwen4_exp"
}

/// How often MLX re-requests residency of the wired allocations when
/// `AX_MLX_RESIDENCY_REFRESH` is on. The penalty of a dropped residency was
/// measured to start between 1 and 3 seconds of idle on the MacBook Pro M5
/// Max 128 GB; 250 ms and 1,000 ms remove it equally.
pub(crate) const RESIDENCY_REFRESH_INTERVAL_MS: u32 = 1000;

/// Sets MLX's residency refresh interval for the process
/// ([`crate::fastpath::residency_refresh_enabled`]). MLX reads the variable
/// once at Metal device init, so this shares the timing rule of
/// [`maybe_raise_metal_buffer_caps`], which calls it.
fn maybe_refresh_metal_residency() {
    let Some(interval_ms) =
        residency_refresh_interval_for(crate::fastpath::residency_refresh_enabled())
    else {
        return;
    };
    let applied = mlx_sys::set_metal_residency_refresh_env(interval_ms);
    tracing::info!(
        target = "ax_engine_mlx",
        applied,
        interval_ms,
        "asked MLX to keep wired allocations GPU-resident while idle. \
         AX_MLX_RESIDENCY_REFRESH=0 to disable; a pre-set \
         MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS wins."
    );
}

/// The interval AX asks MLX for, or `None` when the switch is off and MLX's
/// own default (no refresh) stays.
fn residency_refresh_interval_for(enabled: bool) -> Option<u32> {
    enabled.then_some(RESIDENCY_REFRESH_INTERVAL_MS)
}

/// Auto-raise MLX's Metal command-buffer caps so `async_eval` keeps overlapping
/// host graph build with GPU execution on MoE-class checkpoints
/// (`docs/performance/gather-qmm-async-serialization.md`).
///
/// **Decides once per process** — MLX reads `MLX_MAX_*_PER_BUFFER` a single
/// time at Metal device init, so later loads cannot change the outcome.
///
/// **Optimistic raise when auto is ON:** for eligible pre-M5 families, caps
/// are raised on the first decision regardless of whether the first checkpoint
/// is MoE-class. On an active Neural Accelerator the raise is `qwen3_next`
/// only. Pre-set env vars still win.
///
/// Must run before the process's first MLX Metal init.
/// `MlxRunner::from_artifacts_inner` calls this ahead of `set_wired_limit`;
/// `load_weights` covers direct consumers (decode-trace, probes, benches).
pub(crate) fn maybe_raise_metal_buffer_caps(artifacts: &NativeModelArtifacts) {
    static DECIDED: OnceLock<()> = OnceLock::new();
    DECIDED.get_or_init(|| {
        maybe_refresh_metal_residency();
        let model_family = artifacts.manifest().model_family.as_str();
        let na_active = crate::hardware::neural_accelerator_active();
        // Resolve the M5+ skinny-NAX gate (version + metallib probe) at load,
        // not inside the first verify step.
        let _ = crate::hardware::skinny_qmv_nax_active();
        if should_raise_metal_buffer_byte_cap_for(
            crate::fastpath::auto_buffer_caps_enabled(),
            na_active,
            model_family,
        ) {
            let mb_applied = mlx_sys::set_metal_buffer_byte_cap_env(BUFFER_BYTE_CAP_ONLY_TARGET_MB);
            tracing::info!(
                target = "ax_engine_mlx",
                model_family,
                mb_applied,
                target_mb = BUFFER_BYTE_CAP_ONLY_TARGET_MB,
                "raised MLX's Metal command-buffer byte cap and kept its op-count \
                 cap (applies to all subsequent models in this process). \
                 AX_MLX_AUTO_BUFFER_CAPS=0 to disable; a pre-set \
                 MLX_MAX_MB_PER_BUFFER wins."
            );
            return;
        }
        if !should_auto_raise_metal_buffer_caps(model_family) {
            tracing::info!(
                target = "ax_engine_mlx",
                model_family,
                neural_accelerator_active = na_active,
                "retained MLX default command-buffer caps for this host/family; \
                 explicit MLX_MAX_*_PER_BUFFER values remain authoritative"
            );
            return;
        }
        let big_tensors = artifacts
            .tensor_specs()
            .iter()
            .filter(|spec| spec.length_bytes > BUFFER_CAP_BIG_TENSOR_BYTES)
            .count();
        let is_moe_class = big_tensors >= BUFFER_CAP_MIN_BIG_TENSORS;
        // Eligible families under auto-ON. On M5+ this is qwen3_next only.
        let (mb_applied, ops_applied) =
            mlx_sys::set_metal_buffer_caps_env(BUFFER_CAP_TARGET_MB, BUFFER_CAP_TARGET_OPS);
        tracing::info!(
            target = "ax_engine_mlx",
            model_family,
            big_tensors,
            is_moe_class,
            neural_accelerator_active = na_active,
            mb_applied,
            ops_applied,
            target_mb = BUFFER_CAP_TARGET_MB,
            target_ops = BUFFER_CAP_TARGET_OPS,
            "auto-raised MLX Metal command-buffer caps (optimistic; applies to \
             all subsequent models in this process). AX_MLX_AUTO_BUFFER_CAPS=0 \
             to disable; pre-set MLX_MAX_*_PER_BUFFER wins. First-model-wins: \
             MLX freezes these at Metal device init."
        );
    });
}

fn mmap_weights_env_value_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|value| !value.is_empty() && value != "0")
}

/// Whether the opt-in memory-mapped safetensors loader is enabled for this process.
pub fn mmap_weights_enabled() -> bool {
    let value = std::env::var("AX_MMAP_WEIGHTS").ok();
    mmap_weights_env_value_enabled(value.as_deref())
}

fn merge_weight_file_tensors(
    name_map: &mut HashMap<String, MlxArray>,
    source_files: &mut HashMap<String, PathBuf>,
    path: &Path,
    tensors: HashMap<String, MlxArray>,
) -> Result<(), WeightLoadError> {
    for (name, tensor) in tensors {
        if let Some(previous_path) = source_files.get(&name) {
            return Err(WeightLoadError::DuplicateTensor(format!(
                "{name} appears in {} and {}",
                previous_path.display(),
                path.display()
            )));
        }
        source_files.insert(name.clone(), path.to_path_buf());
        name_map.insert(name, tensor);
    }
    Ok(())
}

pub fn load_weights(artifacts: &NativeModelArtifacts) -> Result<ModelWeights, WeightLoadError> {
    load_weights_with_session_budget(artifacts, None)
}

pub(crate) fn load_weights_with_session_budget(
    artifacts: &NativeModelArtifacts,
    session_budget: Option<crate::expert_stream::SessionResidencyBudget>,
) -> Result<ModelWeights, WeightLoadError> {
    if artifacts.manifest().model_family == "qwen4_moe" {
        return Err(WeightLoadError::InvalidLayer(
            "qwen4_moe requires Qwen4MoeSession".into(),
        ));
    }
    maybe_raise_metal_buffer_caps(artifacts);
    // New weights invalidate the address-keyed prefill dense-weight cache, so
    // a freshly loaded model cannot reuse a recycled weight address's entry.
    crate::model::shared::clear_prefill_dequant_dense_cache();
    if artifacts.manifest().model_family == "qwen4_exp" {
        let dedicated = qwen4_exp::load_artifacts(artifacts, session_budget)?;
        let token_embedding = dedicated.token_embedding.clone();
        let lm_head = dedicated.lm_head.clone();
        let expert_stream = dedicated.expert_stream.clone();
        let mut startup = qwen4_exp::StartupTrace::new();
        let qwen4_exp_mtp = load_flash_next_mtp_candidate(artifacts, &dedicated);
        startup.phase("mtp_sidecar");
        // The tower only serves image requests: a pack whose tower does not
        // load keeps serving text, and image requests then fail with a
        // missing-tower error.
        let qwen3_vl_vision = match qwen4_exp::load_vision_tower(artifacts.root_dir()) {
            Ok(tower) => tower,
            Err(error) => {
                tracing::warn!(
                    target: "ax_engine_mlx::weights",
                    error = %error,
                    "qwen4_exp vision tower not loaded; serving text only",
                );
                None
            }
        };
        startup.phase("vision_tower");
        return Ok(ModelWeights {
            token_embedding,
            final_norm: None,
            lm_head,
            layers: Vec::new(),
            per_layer_embed: None,
            per_layer_model_proj: None,
            per_layer_proj_norm: None,
            mtp: None,
            gemma4_assistant_mtp: Gemma4AssistantMtpStatus::default(),
            assistant_pre_projection: None,
            assistant_post_projection: None,
            embedding_dense_0: None,
            embedding_dense_1: None,
            gemma4_unified_vision: None,
            gemma4_unified_audio: None,
            gemma4_vl_vision: None,
            diffusion_self_conditioning: None,
            glm_mtp: None,
            deepseek_v4_head: None,
            deepseek_v4_nextn: None,
            unlimited_ocr_vision: None,
            qwen3_vl_vision,
            minicpm_v46_vision: None,
            nemotron_omni: None,
            expert_stream,
            qwen4_exp: Some(Box::new(dedicated)),
            qwen4_exp_mtp,
        });
    }
    let root = artifacts.root_dir().to_path_buf();
    // Resolve explicit modes and required/optional plans before any tensor load.
    // Auto normally uses the physical-capacity reserve; an admitted session may
    // apply the scoped Tiel residency exception below. Off rejects required packs.
    // An invalid AX_STREAM_EXPERTS fails closed here instead of degrading to
    // Auto, so a typo cannot silently drop an operator's residency intent.
    let stream_mode = crate::expert_stream::stream_experts_mode_checked()?;
    let file_manifest = crate::expert_stream::ExpertStreamManifest::read_from_dir(&root)
        .map_err(WeightLoadError::ExpertStream)?;
    let experts_per_tok = artifacts
        .manifest()
        .moe
        .experts_per_token
        .unwrap_or(1)
        .max(1);
    let specs = artifacts.tensor_specs();
    let mut expert_stream_manifest = crate::expert_stream::resolve_expert_stream(
        stream_mode,
        file_manifest,
        || crate::expert_stream::infer_layer_stack_manifest(specs, experts_per_tok),
        crate::expert_stream::unified_memory_bytes(),
    )
    .map_err(WeightLoadError::ExpertStream)?;
    // A session supplies its admitted KV/prefill bounds before the first tensor
    // load. Required and explicit modes always retain resolver precedence.
    if stream_mode == crate::expert_stream::StreamExpertsMode::Auto
        && let (Some(budget), Some(manifest)) = (session_budget, expert_stream_manifest.as_ref())
        && crate::expert_stream::session_auto_resident_fits(artifacts, budget, manifest)
    {
        expert_stream_manifest = None;
    }
    let expert_stream_skip: Option<std::collections::HashSet<String>> = expert_stream_manifest
        .as_ref()
        .map(crate::expert_stream::streamed_skip_names);
    let mut load_skip: std::collections::HashSet<String> = expert_stream_skip.unwrap_or_default();
    load_skip.extend(ax_engine_core::tensor_names_skipped_at_load(
        artifacts.manifest(),
    ));
    let expert_stream_skip = if load_skip.is_empty() {
        None
    } else {
        Some(load_skip)
    };
    // AX_MMAP_WEIGHTS=1 uses the memory-mapped safetensors path. No bytes
    // are read into a heap buffer up front; pages are pulled in by the
    // OS on first access (CPU touch or GPU dispatch). On warm page cache
    // this is roughly equivalent to the C loader; on cold disk it lets
    // the kernel decide when to read what, which can roughly halve cold
    // startup time for large models. The default remains the C loader
    // until the mmap path has wider integration test coverage. Note that
    // neither loader is a substitute for expert streaming: both still
    // materialize every tensor in a file, which is why streaming uses the
    // name-filtered loader below.
    let use_mmap = mmap_weights_enabled();
    let mut file_cache: HashMap<PathBuf, HashMap<String, MlxArray>> = HashMap::new();
    for spec in artifacts.tensor_specs() {
        // Streamed tensors never enter the resident map and are never eval'd
        // here; a safetensors file whose specs are all streamed is never
        // opened at init because nothing below requests it.
        if expert_stream_skip
            .as_ref()
            .is_some_and(|skip| skip.contains(&spec.name))
        {
            continue;
        }
        let full = root.join(&spec.file);
        if let Entry::Vacant(entry) = file_cache.entry(full) {
            let path = entry.key().clone();
            let tensors = if let Some(skip) = expert_stream_skip.as_ref() {
                mlx_sys::load_safetensors_filtered(
                    &path,
                    mlx_sys::SafetensorsNameFilter::Exclude(skip),
                )
                .map_err(WeightLoadError::FileMissing)?
            } else if use_mmap {
                mlx_sys::load_safetensors_mmap(&path).map_err(WeightLoadError::FileMissing)?
            } else {
                load_safetensors(&path, None).map_err(WeightLoadError::FileMissing)?
            };
            if tensors.is_empty() {
                return Err(WeightLoadError::FileMissing(path.display().to_string()));
            }
            // Both loaders need an explicit eval here. The C loader path
            // builds in-memory MLX arrays that haven't been routed
            // through the lazy graph yet; the mmap path needs the eval
            // to wire the page-backed buffers into MLX's working set so
            // GPU dispatches see initialised data. (Without it, GPU
            // reads return uninitialised memory → NaN outputs.)
            let refs: Vec<&MlxArray> = tensors.values().collect();
            mlx_sys::eval(&refs);
            entry.insert(tensors);
        }
    }

    // Merge all tensors from all files into one flat map. Safetensors shards
    // must partition names; accepting duplicates would select a random value.
    let mut name_map: HashMap<String, MlxArray> = HashMap::new();
    let mut source_files = HashMap::new();
    for (path, tensors) in file_cache {
        merge_weight_file_tensors(&mut name_map, &mut source_files, &path, tensors)?;
    }

    // AXQuant protected vision sidecar: when the quantizer extracted the
    // vision tower into `vision.safetensors`, merge it here (provenance
    // verified against `axquant_vision_sidecar_manifest.json`) so the vision
    // loaders below can find the tensors. Main-file tensors always win over
    // sidecar duplicates.
    load_vision_sidecar(&root, &mut name_map)?;

    let specs = artifacts.tensor_specs();
    let layer_count = artifacts.manifest().layer_count as usize;
    // Family-specific towers need geometry that is intentionally kept in the
    // source config rather than duplicated into the language manifest.
    let source_config = std::fs::read(artifacts.root_dir().join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());

    // Raw HuggingFace checkpoints store RMSNorm weights as zero-centered deltas
    // and conv1d weights in a different axis order than MLX expects. The MLX
    // community fork pre-applies these transforms; raw HF checkpoints need them
    // applied here. The manifest's `weight_sanitize` field selects the path.
    //
    // When the manifest leaves `weight_sanitize=None` (the default emitted by
    // `convert_hf_model_dir`), auto-detection samples a block-level norm so raw
    // HF snapshots still load correctly: some mlx-community quantized hybrid
    // models (e.g. `Qwen3-Coder-Next-4bit`) ship unsanitized norm weights
    // because mlx_lm runs `sanitize()` at load time rather than persisting the
    // +1.0 baseline on disk, and raw HF snapshots of dense families (Qwen3,
    // Gemma 4) keep the zero-centered deltas as well. Re-running
    // `mlx_lm.convert` on an already quantized checkpoint dequantizes →
    // normalizes → re-quantizes and produces garbage weights, so
    // auto-detection here is the only viable recovery path.
    let effective_sanitize = effective_weight_sanitize(
        artifacts.manifest().model_family.as_str(),
        artifacts.manifest().weight_sanitize,
        specs,
        &name_map,
    );
    match effective_sanitize {
        WeightSanitize::HfToMlx => {
            apply_hf_sanitize_transforms(specs, &mut name_map, true, true, true)
        }
        WeightSanitize::HfNormOnly => {
            apply_hf_sanitize_transforms(specs, &mut name_map, false, true, true)
        }
        WeightSanitize::HfConvOnly => {
            apply_hf_sanitize_transforms(specs, &mut name_map, true, false, false)
        }
        WeightSanitize::HfLayerNormsOnly => {
            apply_hf_sanitize_transforms(specs, &mut name_map, false, true, false)
        }
        WeightSanitize::None => {}
        WeightSanitize::Folded => return Err(folded_weight_sanitize_unsupported()),
    }
    normalize_f32_pack_to_bf16(
        artifacts.manifest().model_family.as_str(),
        specs,
        &mut name_map,
    );
    normalize_activation_dtype(artifacts.manifest().model_family.as_str(), &mut name_map);

    let token_embedding = take_weight(
        specs,
        &mut name_map,
        NativeTensorRole::TokenEmbedding,
        None,
        "token_embedding",
    )?;
    let final_norm = take_weight(
        specs,
        &mut name_map,
        NativeTensorRole::FinalNorm,
        None,
        "final_norm",
    )?
    .weight;
    // Encoder-only families (EmbeddingGemma, Nemotron Embed) have no LM head;
    // reuse the token embedding as a placeholder `lm_head` (never consumed on
    // the embedding-only forward path) so the shared ModelWeights shape stays
    // non-optional.
    let lm_head = if artifacts.manifest().tie_word_embeddings
        || artifacts.manifest().model_family == "embeddinggemma"
        || artifacts.manifest().model_family == "embedding_gemma2"
        || artifacts.manifest().model_family == "nemotron_embed"
    {
        let mut tied = QuantizedWeight::new(
            token_embedding.weight.clone(),
            token_embedding.scales.clone(),
            token_embedding.biases.clone(),
        );
        tied.group_size = token_embedding.group_size;
        tied.bits = token_embedding.bits;
        // Keep the embedding's quantization mode: an MXFP8/NVFP4 embedding
        // has scales but no group biases, and defaulting the head to affine
        // would make the first matmul demand biases that do not exist.
        tied.mode.clone_from(&token_embedding.mode);
        tied.linear_bias = token_embedding.linear_bias.clone();
        tied
    } else {
        take_weight(
            specs,
            &mut name_map,
            NativeTensorRole::LmHead,
            None,
            "lm_head",
        )?
    };

    // Global per-layer input gating weights (Gemma4 2B/4B, optional).
    let per_layer_embed = if has_role(specs, NativeTensorRole::PerLayerEmbedding, None) {
        Some(take_weight(
            specs,
            &mut name_map,
            NativeTensorRole::PerLayerEmbedding,
            None,
            "per_layer_embed",
        )?)
    } else {
        None
    };
    let per_layer_model_proj = if has_role(specs, NativeTensorRole::PerLayerModelProjection, None) {
        Some(take_weight(
            specs,
            &mut name_map,
            NativeTensorRole::PerLayerModelProjection,
            None,
            "per_layer_model_proj",
        )?)
    } else {
        None
    };
    let per_layer_proj_norm = if has_role(specs, NativeTensorRole::PerLayerProjectionNorm, None) {
        let w = take_weight(
            specs,
            &mut name_map,
            NativeTensorRole::PerLayerProjectionNorm,
            None,
            "per_layer_proj_norm",
        )?;
        Some(w.weight)
    } else {
        None
    };
    let assistant_pre_projection =
        if has_role(specs, NativeTensorRole::AssistantPreProjection, None) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::AssistantPreProjection,
                None,
                "assistant_pre_projection",
            )?)
        } else {
            None
        };
    let assistant_post_projection =
        if has_role(specs, NativeTensorRole::AssistantPostProjection, None) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::AssistantPostProjection,
                None,
                "assistant_post_projection",
            )?)
        } else {
            None
        };
    let embedding_dense_0 = if has_role(specs, NativeTensorRole::EmbeddingDense0, None) {
        Some(take_weight(
            specs,
            &mut name_map,
            NativeTensorRole::EmbeddingDense0,
            None,
            "embedding_dense_0",
        )?)
    } else {
        None
    };
    let embedding_dense_1 = if has_role(specs, NativeTensorRole::EmbeddingDense1, None) {
        Some(take_weight(
            specs,
            &mut name_map,
            NativeTensorRole::EmbeddingDense1,
            None,
            "embedding_dense_1",
        )?)
    } else {
        None
    };
    let gemma4_unified_vision = load_gemma4_unified_vision_weights(specs, &mut name_map)?;
    let gemma4_unified_audio = load_gemma4_unified_audio_weights(specs, &mut name_map)?;
    let gemma4_vl_vision = crate::gemma4_vl::load_gemma4_vl_vision_weights(
        specs,
        &mut name_map,
        source_config.as_ref(),
    )?;
    let diffusion_self_conditioning =
        load_diffusion_self_conditioning_weights(specs, &mut name_map)?;
    // Unlimited-OCR: projector roles + leftover sam_model.*/vision_model.* keys.
    // Load before layer loop so language tensors are still present for layers,
    // but vision keys are independent and safe to consume early.
    if artifacts.manifest().unlimited_ocr2.is_some() {
        crate::unlimited_ocr2::normalize_vision_layout(&mut name_map);
    }
    let unlimited_ocr_vision =
        crate::unlimited_ocr::load_unlimited_ocr_vision_weights(specs, &mut name_map)?;
    // Qwen3-VL vision tower (WS-V2): roles + visual.* leftovers → Some when present.
    let qwen3_vl_vision = crate::qwen3_vl::load_qwen3_vl_vision_weights(
        specs,
        &mut name_map,
        source_config.as_ref(),
    )?;
    let minicpm_v46_vision =
        crate::minicpm_v::load_minicpm_v46_vision_weights(&mut name_map, source_config.as_ref())?;
    let nemotron_omni =
        crate::nemotron_omni::load_nemotron_omni_weights(&mut name_map, source_config.as_ref())?;

    let mut layers = Vec::with_capacity(layer_count);
    // DeepSeek V4 layers carry attention/hyper-connection tensors that must
    // not be routed through the standard/GLM-MLA projection loaders.
    let is_deepseek_v4 = artifacts.manifest().deepseek_v4.is_enabled();
    // GGUF-layout manifests place the nextn (MTP) block's per-layer tensors at
    // layer index `layer_count`; load them through the same per-layer path and
    // detach the extra layer into `DeepseekV4NextnWeights` below.
    let nextn_block_in_manifest =
        is_deepseek_v4 && has_role(specs, NativeTensorRole::HcAttnFn, Some(layer_count as u32));
    let load_layer_total = layer_count + usize::from(nextn_block_in_manifest);
    for li in 0..load_layer_total {
        let idx = Some(li as u32);
        let uses_shared_kv = artifacts.manifest().model_family == "gemma4_assistant"
            || artifacts
                .manifest()
                .kv_shared_source_layers
                .contains_key(&(li as u32));
        let uses_value_from_key = artifacts
            .manifest()
            .attention_value_from_key_layers
            .contains(&(li as u32));
        let attention_layout = attention_layout_for_layer(specs, idx)?;
        let is_nemotron_h = artifacts.manifest().model_family == "nemotron_h";

        let attn_norm = take_weight(
            specs,
            &mut name_map,
            NativeTensorRole::AttentionNorm,
            idx,
            "attn_norm",
        )?
        .weight;
        let o_proj = match attention_layout {
            // V4 uses the grouped wo_a/wo_b output LoRA, loaded below.
            AttentionLayout::Full if !is_deepseek_v4 => Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::AttentionO,
                idx,
                "o_proj",
            )?),
            AttentionLayout::Full | AttentionLayout::Linear | AttentionLayout::None => None,
        };
        // Muse Glimmer separate attention output gate (sigmoid, pre-o_proj).
        let attn_out_gate = if has_role(specs, NativeTensorRole::AttentionOutputGate, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::AttentionOutputGate,
                idx,
                "attn_out_gate",
            )?)
        } else {
            None
        };
        let linear_attn = match attention_layout {
            AttentionLayout::Full | AttentionLayout::None => None,
            AttentionLayout::Linear => Some(load_linear_attention_weights(
                specs,
                &mut name_map,
                idx,
                &artifacts.manifest().linear_attention,
            )?),
        };
        // Nemotron-H has a single pre-mixer norm; reuse it as ffn_norm placeholder.
        let (attn_post_norm, ffn_norm) = if is_nemotron_h {
            (None, attn_norm.clone())
        } else {
            take_layer_norms(specs, &mut name_map, idx)?
        };
        let down_proj = if has_role(specs, NativeTensorRole::FfnDown, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnDown,
                idx,
                "down_proj",
            )?)
        } else {
            None
        };

        let ffn_post_norm =
            try_take_plain(specs, &mut name_map, NativeTensorRole::FfnPostNorm, idx)?;
        let ffn_norm2 = try_take_plain(specs, &mut name_map, NativeTensorRole::FfnNorm2, idx)?;
        let ffn_post_norm1 =
            try_take_plain(specs, &mut name_map, NativeTensorRole::FfnPostNorm1, idx)?;
        let ffn_post_norm2 =
            try_take_plain(specs, &mut name_map, NativeTensorRole::FfnPostNorm2, idx)?;

        let router_proj = if has_role(specs, NativeTensorRole::FfnGateInp, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnGateInp,
                idx,
                "router_proj",
            )?)
        } else {
            None
        };
        let router_scale =
            try_take_plain(specs, &mut name_map, NativeTensorRole::FfnGateInpScale, idx)?;
        // Gemma4 MoE router scale applies to the Gemma4 backbone including
        // DiffusionGemma (same architecture, BlockDiffusion generation — ADR-038),
        // gemma4_vl (encoder-VL packaging of the same text tower), and
        // gemma4_unified (same language tower — DI-W1-001). Excluding unified
        // while `gemma4_moe_router` includes it would panic the first MoE
        // forward on a missing router_combined_scale.
        let router_combined_scale = if matches!(
            artifacts.manifest().model_family.as_str(),
            "gemma4" | "gemma4_vl" | "gemma4_assistant" | "diffusion_gemma" | "gemma4_unified"
        ) || artifacts.manifest().generation_kind()
            == ax_engine_core::GenerationKind::BlockDiffusion
        {
            router_scale
                .as_ref()
                .map(|scale| gemma4_router_combined_scale(artifacts.manifest().hidden_size, scale))
        } else {
            None
        };
        let router_expert_scale = try_take_plain(
            specs,
            &mut name_map,
            NativeTensorRole::FfnGateInpExpertScale,
            idx,
        )?;
        let layer_scalar =
            try_take_plain(specs, &mut name_map, NativeTensorRole::LayerScalar, idx)?;
        let per_layer_gate = if has_role(specs, NativeTensorRole::PerLayerInputGate, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::PerLayerInputGate,
                idx,
                "per_layer_gate",
            )?)
        } else {
            None
        };
        let per_layer_proj_w = if has_role(specs, NativeTensorRole::PerLayerInputProjection, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::PerLayerInputProjection,
                idx,
                "per_layer_proj_w",
            )?)
        } else {
            None
        };
        let per_layer_post_norm = try_take_plain(
            specs,
            &mut name_map,
            NativeTensorRole::PerLayerInputPostNorm,
            idx,
        )?;

        let shared_expert_gate = if has_role(specs, NativeTensorRole::FfnSharedExpertGateInp, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnSharedExpertGateInp,
                idx,
                "shared_expert_gate",
            )?)
        } else {
            None
        };
        let shared_gate_proj = if has_role(specs, NativeTensorRole::FfnSharedExpertGate, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnSharedExpertGate,
                idx,
                "shared_gate_proj",
            )?)
        } else {
            None
        };
        let shared_up_proj = if has_role(specs, NativeTensorRole::FfnSharedExpertUp, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnSharedExpertUp,
                idx,
                "shared_up_proj",
            )?)
        } else {
            None
        };
        let shared_down_proj = if has_role(specs, NativeTensorRole::FfnSharedExpertDown, idx) {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnSharedExpertDown,
                idx,
                "shared_down_proj",
            )?)
        } else {
            None
        };
        let (shared_gate_up_proj, shared_gate_proj, shared_up_proj) =
            match (shared_gate_proj, shared_up_proj) {
                // Keep shared experts on split gate/up projections. Qwen3.6
                // A3B's shared-expert packed path diverges from mlx_lm output,
                // while the split path is token-exact against the reference.
                (Some(gate), Some(up)) => (None, Some(gate), Some(up)),
                (gate, up) => (None, gate, up),
            };

        // Expert streaming: streamed tensor names are absent from the
        // resident name map, so their expert slots stay None here until the
        // MoE forward pages the layer stack in via its ExpertLayerSource.
        let expert_streamed_role = |role: NativeTensorRole| {
            expert_stream_skip.as_ref().is_some_and(|skip| {
                specs
                    .iter()
                    .any(|s| s.role == role && s.layer_index == idx && skip.contains(&s.name))
            })
        };
        let gate_up_exps_packed = if has_role(specs, NativeTensorRole::FfnGateUpExpsPacked, idx)
            && !expert_streamed_role(NativeTensorRole::FfnGateUpExpsPacked)
        {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnGateUpExpsPacked,
                idx,
                "gate_up_exps",
            )?)
        } else {
            None
        };
        let gate_exps = if has_role(specs, NativeTensorRole::FfnGateExps, idx)
            && !expert_streamed_role(NativeTensorRole::FfnGateExps)
        {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnGateExps,
                idx,
                "gate_exps",
            )?)
        } else {
            None
        };
        let up_exps = if has_role(specs, NativeTensorRole::FfnUpExps, idx)
            && !expert_streamed_role(NativeTensorRole::FfnUpExps)
        {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnUpExps,
                idx,
                "up_exps",
            )?)
        } else {
            None
        };
        let down_exps = if has_role(specs, NativeTensorRole::FfnDownExps, idx)
            && !expert_streamed_role(NativeTensorRole::FfnDownExps)
        {
            Some(take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FfnDownExps,
                idx,
                "down_exps",
            )?)
        } else {
            None
        };

        let (gate_exps, up_exps, down_exps) =
            if artifacts.manifest().unlimited_ocr2.is_some() && li > 0 {
                (
                    Some(crate::unlimited_ocr2::load_experts(
                        specs,
                        &mut name_map,
                        li,
                        "gate_proj",
                    )?),
                    Some(crate::unlimited_ocr2::load_experts(
                        specs,
                        &mut name_map,
                        li,
                        "up_proj",
                    )?),
                    Some(crate::unlimited_ocr2::load_experts(
                        specs,
                        &mut name_map,
                        li,
                        "down_proj",
                    )?),
                )
            } else {
                (gate_exps, up_exps, down_exps)
            };

        // GPT-OSS openai native MXFP4: fused gate_up_proj_blocks → de-interleave
        // into split gate/up experts (matches mlx-lm gpt_oss.Model.sanitize).
        // mlx-community product checkpoints already ship split gate/up/down and
        // are loaded above via FfnGateExps / FfnUpExps / FfnDownExps.
        let (gate_exps, up_exps, down_exps) = if gate_exps.is_none()
            && has_role(specs, NativeTensorRole::FfnGateUpExpsMxfp4Blocks, idx)
        {
            let (gate, up, down) =
                load_gpt_oss_openai_mxfp4_split_experts(specs, &mut name_map, idx)?;
            (Some(gate), Some(up), Some(down))
        } else {
            (gate_exps, up_exps, down_exps)
        };

        // Flash-0731 AXQ ships split `switch_mlp.{gate,up}_proj`. One packed
        // gather_qmm is the decode-critical path; mlx-lm SwitchGLU still
        // launches two. Fuse only V4 here — GPT-OSS stays on the split
        // sanitize that matches mlx-lm token-exact.
        let (gate_up_exps_packed, gate_exps, up_exps) = if is_deepseek_v4 {
            fuse_resident_split_moe_experts(gate_up_exps_packed, gate_exps, up_exps)
        } else {
            (gate_up_exps_packed, gate_exps, up_exps)
        };

        // GPT-OSS per-head attention sink. V4 owns its sink inside
        // `DeepseekV4LayerWeights` (loaded below), so skip the generic slot here.
        let attn_sink = if is_deepseek_v4 {
            None
        } else {
            try_take_plain(specs, &mut name_map, NativeTensorRole::AttnSink, idx)?
        };

        let q_norm = try_take_plain(specs, &mut name_map, NativeTensorRole::AttentionQNorm, idx)?;
        let k_norm = try_take_plain(specs, &mut name_map, NativeTensorRole::AttentionKNorm, idx)?;

        let (qkv_packed, q_proj, k_proj, v_proj, glm_mla_attn) = if matches!(
            attention_layout,
            AttentionLayout::Linear | AttentionLayout::None
        ) || is_deepseek_v4
        {
            // V4 projections load into `DeepseekV4LayerWeights` below; never
            // through the standard/GLM-MLA layout detection (its Qa/QaNorm/Qb
            // roles would otherwise misdetect as GLM MLA and hit the V3-only
            // `split_deepseek_kv_b_projection`).
            (None, None, None, None, None)
        } else {
            match full_attention_projection_layout(specs, idx, uses_shared_kv, uses_value_from_key)?
            {
                FullAttentionProjectionLayout::GlmMla => {
                    let glm = load_glm_mla_attention_weights(
                        specs,
                        &mut name_map,
                        idx,
                        &artifacts.manifest().mla_attention,
                        artifacts.manifest().attention_head_count,
                    )?;
                    (None, None, None, None, Some(glm))
                }
                FullAttentionProjectionLayout::QOnly => {
                    let q = take_weight(
                        specs,
                        &mut name_map,
                        NativeTensorRole::AttentionQ,
                        idx,
                        "q_proj",
                    )?;
                    (None, Some(q), None, None, None)
                }
                FullAttentionProjectionLayout::PackedQkv => {
                    let p = take_weight(
                        specs,
                        &mut name_map,
                        NativeTensorRole::AttentionQkvPacked,
                        idx,
                        "qkv",
                    )?;
                    (Some(p), None, None, None, None)
                }
                FullAttentionProjectionLayout::SplitQkValueFromKey => {
                    let q = take_weight(
                        specs,
                        &mut name_map,
                        NativeTensorRole::AttentionQ,
                        idx,
                        "q_proj",
                    )?;
                    let k = take_weight(
                        specs,
                        &mut name_map,
                        NativeTensorRole::AttentionK,
                        idx,
                        "k_proj",
                    )?;
                    (None, Some(q), Some(k), None, None)
                }
                FullAttentionProjectionLayout::SplitQkv => {
                    let q = take_weight(
                        specs,
                        &mut name_map,
                        NativeTensorRole::AttentionQ,
                        idx,
                        "q_proj",
                    )?;
                    let k = take_weight(
                        specs,
                        &mut name_map,
                        NativeTensorRole::AttentionK,
                        idx,
                        "k_proj",
                    )?;
                    let v = take_weight(
                        specs,
                        &mut name_map,
                        NativeTensorRole::AttentionV,
                        idx,
                        "v_proj",
                    )?;
                    // W6 (mlx-lm-prefill-parity PRD §7): materialize a packed
                    // QKV at load time so single-request runtime paths dispatch
                    // one quantized matmul + last-dim slice instead of three
                    // separate matmuls. Keep the split weights too: batched
                    // embedding workloads can select the mlx-lm-shaped split
                    // projections, which are faster for B > 1 on Qwen3
                    // embedding models.
                    if dense_attention_qkv_packing_enabled() {
                        if let Ok(qk) = concat_quantized_weight_rows(&q, &k)
                            && let Ok(qkv) = concat_quantized_weight_rows(&qk, &v)
                        {
                            eval_packed_projection(&qkv);
                            (Some(qkv), Some(q), Some(k), Some(v), None)
                        } else {
                            (None, Some(q), Some(k), Some(v), None)
                        }
                    } else {
                        (None, Some(q), Some(k), Some(v), None)
                    }
                }
            }
        };

        let deepseek_v4 = if is_deepseek_v4 {
            Some(load_deepseek_v4_layer_weights(specs, &mut name_map, idx)?)
        } else {
            None
        };

        let (gate_up_packed, gate_proj, up_proj) =
            if has_role(specs, NativeTensorRole::FfnGateUpPacked, idx) {
                let p = take_weight(
                    specs,
                    &mut name_map,
                    NativeTensorRole::FfnGateUpPacked,
                    idx,
                    "gate_up",
                )?;
                (Some(p), None, None)
            } else if has_role(specs, NativeTensorRole::FfnGate, idx) {
                let g = take_weight(
                    specs,
                    &mut name_map,
                    NativeTensorRole::FfnGate,
                    idx,
                    "gate_proj",
                )?;
                let u = take_weight(
                    specs,
                    &mut name_map,
                    NativeTensorRole::FfnUp,
                    idx,
                    "up_proj",
                )?;
                if dense_ffn_gate_up_packing_enabled()
                    && dense_ffn_gate_up_packing_supported(
                        artifacts.manifest().model_family.as_str(),
                        &g,
                        &u,
                    )
                {
                    let packed = pack_dense_ffn_gate_up_projection(&g, &u)?;
                    (Some(packed), Some(g), Some(u))
                } else {
                    (None, Some(g), Some(u))
                }
            } else {
                (None, None, None)
            };

        layers.push(LayerWeights {
            attn_norm,
            attn_post_norm,
            q_norm,
            k_norm,
            q_proj,
            k_proj,
            v_proj,
            qkv_packed,
            attn_out_gate,
            o_proj,
            linear_attn,
            glm_mla_attn,
            deepseek_v4,
            ffn_norm,
            ffn_post_norm,
            gate_proj,
            up_proj,
            gate_up_packed,
            down_proj,
            ffn_norm2,
            ffn_post_norm1,
            ffn_post_norm2,
            router_proj,
            router_correction_bias: try_take_plain(
                specs,
                &mut name_map,
                NativeTensorRole::FfnGateInpCorrectionBias,
                idx,
            )?,
            router_scale,
            router_combined_scale,
            router_expert_scale,
            layer_scalar,
            per_layer_gate,
            per_layer_proj_w,
            per_layer_post_norm,
            shared_expert_gate,
            shared_gate_up_proj,
            shared_gate_proj,
            shared_up_proj,
            shared_down_proj,
            gate_up_exps_packed,
            gate_exps,
            up_exps,
            down_exps,
            attn_sink,
            unlimited_ocr2: crate::unlimited_ocr2::load_layer(
                artifacts.manifest(),
                specs,
                &mut name_map,
                li,
            )?,
            rotation_smoothing_inverse: None,
            expert_stream: None,
        });
    }

    // Expert streaming: attach the pager to layers whose fused expert stacks
    // are streamed. Their resident expert fields stay None; the MoE forward
    // resolves them through the handle, which pages the layer stack in.
    let expert_stream_pager = expert_stream_manifest.as_ref().map(|manifest| {
        let pager = std::sync::Arc::new(crate::expert_stream::ExpertStackPager::new_with_fuse(
            std::sync::Arc::new(manifest.clone()),
            root.clone(),
            crate::expert_stream::expert_layer_budget(),
            // Resident load fuses split experts only for DeepSeek V4. MiniMax-M3
            // mlxcel keeps split SwitchLinear; these Super-class packs stream.
            artifacts.manifest().model_family == "deepseek_v4",
        ));
        let streamed_layers: std::collections::HashSet<u32> =
            manifest.layer_indices().into_iter().collect();
        for (li, layer) in layers.iter_mut().enumerate() {
            if streamed_layers.contains(&(li as u32)) {
                layer.expert_stream = Some(std::sync::Arc::new(
                    crate::expert_stream::ExpertLayerSource::new(pager.clone(), li as u32),
                ));
            }
        }
        tracing::info!(
            target = "ax_engine_mlx",
            layers = streamed_layers.len(),
            budget = pager.budget_layers(),
            required = manifest.required,
            "expert streaming active: layer-stack paging replaces resident expert loads"
        );
        pager
    });

    // Conv1d remains the reliable fail-closed check for raw HF linear-attention
    // layout. LinearAttentionNorm is a gated-norm scale in Qwen3-Next-style
    // models and can legitimately be near zero, so do not require a +1.0
    // baseline for that tensor.
    for (idx, layer) in layers.iter().enumerate() {
        if let Some(la) = layer.linear_attn.as_ref() {
            ensure_conv1d_mlx_layout(idx, &la.conv1d_dense)?;
        }
    }

    crate::weight_rotation::shadow_log_rotation_candidates(specs);

    // Root-level DeepSeek V4 hyper-connection head and deferred MTP (nextn)
    // tensors; both are global (non-layer-indexed) roles. Detach the nextn
    // block layer first so `layers` keeps exactly `layer_count` entries.
    let nextn_block_layer = if nextn_block_in_manifest {
        Some(
            layers
                .pop()
                .expect("nextn block layer loaded with the extended layer loop"),
        )
    } else {
        None
    };
    let deepseek_v4_head = load_deepseek_v4_head_weights(specs, &mut name_map)?;
    let mut deepseek_v4_nextn =
        load_deepseek_v4_nextn_weights(specs, &mut name_map, nextn_block_layer)?;
    // Raw-HF packages ship the nextn block in an `mtp.safetensors` sidecar;
    // fill any missing piece from it (manifest-side tensors win).
    if artifacts.manifest().deepseek_v4.is_enabled() {
        let nextn_incomplete = deepseek_v4_nextn.as_ref().is_none_or(|n| {
            n.layer.is_none()
                || n.enorm.is_none()
                || n.hnorm.is_none()
                || (n.eh_proj.is_none() && (n.e_proj.is_none() || n.h_proj.is_none()))
        });
        if nextn_incomplete
            && let Some(sidecar) =
                load_deepseek_v4_mtp_sidecar(&root, &mut name_map, artifacts.manifest())
        {
            deepseek_v4_nextn = Some(match deepseek_v4_nextn {
                Some(base) => base.merged_with(sidecar),
                None => sidecar,
            });
        }
    }

    // Load MTP sidecar if present (e.g. `mtp.safetensors` alongside the main files).
    let (
        mtp_max_depth,
        mtp_draft_sampling,
        mtp_sidecar_bits,
        mtp_draft_lm_head_spec,
        mtp_norm_layout,
    ) = load_mtp_sidecar(&root, &mut name_map, artifacts.manifest());
    normalize_activation_dtype(artifacts.manifest().model_family.as_str(), &mut name_map);
    let mtp = load_mtp(
        &mut name_map,
        &lm_head,
        mtp_max_depth,
        mtp_draft_sampling,
        mtp_sidecar_bits,
        mtp_draft_lm_head_spec,
        mtp_norm_layout,
    );
    let gemma4_assistant_mtp = load_gemma4_assistant_mtp_status(&root, artifacts.manifest());
    let glm_mtp = load_glm_mtp_sidecar(&root, &mut name_map, artifacts.manifest());

    let mut lm_head = lm_head;
    lm_head.prepare_lm_head_for_inference();
    let mut model = ModelWeights {
        token_embedding,
        final_norm: Some(final_norm),
        lm_head,
        layers,
        per_layer_embed,
        per_layer_model_proj,
        per_layer_proj_norm,
        mtp,
        gemma4_assistant_mtp,
        assistant_pre_projection,
        assistant_post_projection,
        embedding_dense_0,
        embedding_dense_1,
        gemma4_unified_vision,
        gemma4_unified_audio,
        gemma4_vl_vision,
        diffusion_self_conditioning,
        glm_mtp,
        deepseek_v4_head,
        deepseek_v4_nextn,
        unlimited_ocr_vision,
        qwen3_vl_vision,
        minicpm_v46_vision,
        nemotron_omni,
        expert_stream: expert_stream_pager,
        qwen4_exp: None,
        qwen4_exp_mtp: None,
    };

    apply_rotated_checkpoint(&mut model, artifacts)?;

    Ok(model)
}

/// Load only the safetensor files and tensors required by one dense Llama 3
/// pipeline stage.
///
/// Selection happens before `load_safetensors`, avoiding whole-model peak
/// memory. Safetensor files remain the smallest independently loadable unit:
/// if a checkpoint file contains tensors for adjacent stages, both ranks may
/// map that boundary file, but neither rank opens unrelated files.
pub fn load_pipeline_stage_weights(
    artifacts: &NativeModelArtifacts,
    assignment: PipelineRankAssignment,
) -> Result<PipelineStageWeights, WeightLoadError> {
    let manifest = artifacts.manifest();
    if manifest.model_family != "llama3" {
        return Err(WeightLoadError::UnsupportedPipelineFamily(
            manifest.model_family.clone(),
        ));
    }
    let range = assignment.layers;
    if range.start >= range.end || range.end > manifest.layer_count {
        return Err(WeightLoadError::InvalidPipelineAssignment(format!(
            "rank {} layer range [{}, {}) is outside model layer_count {}",
            assignment.rank, range.start, range.end, manifest.layer_count
        )));
    }
    if assignment.owns_embeddings != (range.start == 0)
        || assignment.owns_output_head != (range.end == manifest.layer_count)
    {
        return Err(WeightLoadError::InvalidPipelineAssignment(format!(
            "rank {} endpoint ownership does not match layer range [{}, {})",
            assignment.rank, range.start, range.end
        )));
    }
    if manifest.moe.is_enabled()
        || manifest.linear_attention.is_enabled()
        || manifest.mla_attention.is_enabled()
    {
        return Err(WeightLoadError::UnsupportedPipelineFamily(
            "llama3 pipeline requires dense full-attention weights".into(),
        ));
    }

    maybe_raise_metal_buffer_caps(artifacts);
    let specs = artifacts.tensor_specs();
    let tied_output_embedding = assignment.owns_output_head && manifest.tie_word_embeddings;
    let selected_files = pipeline_stage_required_files(artifacts, &assignment);
    if selected_files.is_empty() {
        return Err(WeightLoadError::InvalidPipelineAssignment(
            "stage selected no weight files".into(),
        ));
    }

    let root = artifacts.root_dir();
    let use_mmap = mmap_weights_enabled();
    let mut name_map = HashMap::<String, MlxArray>::new();
    let mut source_files = HashMap::new();
    for relative in selected_files {
        let path = root.join(&relative);
        let tensors = if use_mmap {
            mlx_sys::load_safetensors_mmap(&path).map_err(WeightLoadError::FileMissing)?
        } else {
            load_safetensors(&path, None).map_err(WeightLoadError::FileMissing)?
        };
        if tensors.is_empty() {
            return Err(WeightLoadError::FileMissing(path.display().to_string()));
        }
        let refs = tensors.values().collect::<Vec<_>>();
        eval(&refs);
        merge_weight_file_tensors(&mut name_map, &mut source_files, &path, tensors)?;
    }

    let effective_sanitize = effective_weight_sanitize(
        manifest.model_family.as_str(),
        manifest.weight_sanitize,
        specs,
        &name_map,
    );
    match effective_sanitize {
        WeightSanitize::HfToMlx => {
            apply_hf_sanitize_transforms(specs, &mut name_map, true, true, true)
        }
        WeightSanitize::HfNormOnly => {
            apply_hf_sanitize_transforms(specs, &mut name_map, false, true, true)
        }
        WeightSanitize::HfConvOnly => {
            apply_hf_sanitize_transforms(specs, &mut name_map, true, false, false)
        }
        WeightSanitize::HfLayerNormsOnly => {
            apply_hf_sanitize_transforms(specs, &mut name_map, false, true, false)
        }
        WeightSanitize::None => {}
        WeightSanitize::Folded => return Err(folded_weight_sanitize_unsupported()),
    }

    let token_embedding = (assignment.owns_embeddings || tied_output_embedding)
        .then(|| {
            take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::TokenEmbedding,
                None,
                "token_embedding",
            )
        })
        .transpose()?;
    let final_norm = assignment
        .owns_output_head
        .then(|| {
            take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::FinalNorm,
                None,
                "final_norm",
            )
            .map(|weight| weight.weight)
        })
        .transpose()?;
    let lm_head = if assignment.owns_output_head {
        if manifest.tie_word_embeddings {
            let embedding = token_embedding.as_ref().ok_or_else(|| {
                WeightLoadError::InvalidPipelineAssignment(
                    "tied output head requires token embedding".into(),
                )
            })?;
            let mut tied = QuantizedWeight::new(
                embedding.weight.clone(),
                embedding.scales.clone(),
                embedding.biases.clone(),
            );
            tied.group_size = embedding.group_size;
            tied.bits = embedding.bits;
            tied.mode.clone_from(&embedding.mode);
            tied.prepare_lm_head_for_inference();
            Some(tied)
        } else {
            let mut head = take_weight(
                specs,
                &mut name_map,
                NativeTensorRole::LmHead,
                None,
                "lm_head",
            )?;
            head.prepare_lm_head_for_inference();
            Some(head)
        }
    } else {
        None
    };

    let mut layers = Vec::with_capacity(range.len() as usize);
    for layer_index in range.start..range.end {
        layers.push(load_dense_llama3_layer(specs, &mut name_map, layer_index)?);
    }

    let stage_token_embedding = assignment
        .owns_embeddings
        .then_some(token_embedding)
        .flatten();
    Ok(PipelineStageWeights {
        assignment,
        token_embedding: stage_token_embedding,
        final_norm,
        lm_head,
        layers,
    })
}

/// Return the smallest set of checkpoint files that the assigned stage will
/// open. Callers can use this before loading to enforce an artifact allowlist.
pub fn pipeline_stage_required_files(
    artifacts: &NativeModelArtifacts,
    assignment: &PipelineRankAssignment,
) -> std::collections::BTreeSet<PathBuf> {
    let tied_output_embedding =
        assignment.owns_output_head && artifacts.manifest().tie_word_embeddings;
    pipeline_stage_files(artifacts.tensor_specs(), assignment, tied_output_embedding)
}

fn pipeline_stage_files(
    specs: &[NativeTensorSpec],
    assignment: &PipelineRankAssignment,
    tied_output_embedding: bool,
) -> std::collections::BTreeSet<PathBuf> {
    specs
        .iter()
        .filter(|spec| {
            spec.layer_index
                .is_some_and(|layer| assignment.layers.contains(layer))
                || (assignment.owns_embeddings && spec.role == NativeTensorRole::TokenEmbedding)
                || (assignment.owns_output_head
                    && matches!(
                        spec.role,
                        NativeTensorRole::FinalNorm | NativeTensorRole::LmHead
                    ))
                || (tied_output_embedding && spec.role == NativeTensorRole::TokenEmbedding)
        })
        .map(|spec| spec.file.clone())
        .collect()
}

fn load_dense_llama3_layer(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: u32,
) -> Result<LayerWeights, WeightLoadError> {
    let idx = Some(layer_index);
    let attn_norm = take_weight(
        specs,
        name_map,
        NativeTensorRole::AttentionNorm,
        idx,
        "attn_norm",
    )?
    .weight;
    let (attn_post_norm, ffn_norm) = take_layer_norms(specs, name_map, idx)?;
    let q_norm = try_take_plain(specs, name_map, NativeTensorRole::AttentionQNorm, idx)?;
    let k_norm = try_take_plain(specs, name_map, NativeTensorRole::AttentionKNorm, idx)?;
    let q_proj = take_weight(specs, name_map, NativeTensorRole::AttentionQ, idx, "q_proj")?;
    let k_proj = take_weight(specs, name_map, NativeTensorRole::AttentionK, idx, "k_proj")?;
    let v_proj = take_weight(specs, name_map, NativeTensorRole::AttentionV, idx, "v_proj")?;
    let o_proj = take_weight(specs, name_map, NativeTensorRole::AttentionO, idx, "o_proj")?;
    let gate_proj = take_weight(specs, name_map, NativeTensorRole::FfnGate, idx, "gate_proj")?;
    let up_proj = take_weight(specs, name_map, NativeTensorRole::FfnUp, idx, "up_proj")?;
    let down_proj = take_weight(specs, name_map, NativeTensorRole::FfnDown, idx, "down_proj")?;

    Ok(LayerWeights {
        attn_norm,
        attn_post_norm,
        q_norm,
        k_norm,
        q_proj: Some(q_proj),
        k_proj: Some(k_proj),
        v_proj: Some(v_proj),
        qkv_packed: None,
        attn_out_gate: None,
        o_proj: Some(o_proj),
        linear_attn: None,
        glm_mla_attn: None,
        deepseek_v4: None,
        ffn_norm,
        ffn_post_norm: None,
        gate_proj: Some(gate_proj),
        up_proj: Some(up_proj),
        gate_up_packed: None,
        down_proj: Some(down_proj),
        ffn_norm2: None,
        ffn_post_norm1: None,
        ffn_post_norm2: None,
        router_proj: None,
        router_correction_bias: None,
        router_scale: None,
        router_combined_scale: None,
        router_expert_scale: None,
        layer_scalar: None,
        per_layer_gate: None,
        per_layer_proj_w: None,
        per_layer_post_norm: None,
        shared_expert_gate: None,
        shared_gate_up_proj: None,
        shared_gate_proj: None,
        shared_up_proj: None,
        shared_down_proj: None,
        gate_up_exps_packed: None,
        gate_exps: None,
        up_exps: None,
        down_exps: None,
        attn_sink: None,
        unlimited_ocr2: None,
        rotation_smoothing_inverse: None,
        expert_stream: None,
    })
}

fn load_diffusion_self_conditioning_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<Option<DiffusionSelfConditioningWeights>, WeightLoadError> {
    if !has_role(specs, NativeTensorRole::DiffusionSelfConditionPreNorm, None) {
        return Ok(None);
    }

    Ok(Some(DiffusionSelfConditioningWeights {
        pre_norm: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::DiffusionSelfConditionPreNorm,
            None,
            "diffusion_self_conditioning.pre_norm",
        )?,
        gate_proj: take_weight(
            specs,
            name_map,
            NativeTensorRole::DiffusionSelfConditionGate,
            None,
            "diffusion_self_conditioning.gate_proj",
        )?,
        up_proj: take_weight(
            specs,
            name_map,
            NativeTensorRole::DiffusionSelfConditionUp,
            None,
            "diffusion_self_conditioning.up_proj",
        )?,
        down_proj: take_weight(
            specs,
            name_map,
            NativeTensorRole::DiffusionSelfConditionDown,
            None,
            "diffusion_self_conditioning.down_proj",
        )?,
    }))
}

fn load_gemma4_unified_vision_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<Option<Gemma4UnifiedVisionWeights>, WeightLoadError> {
    if !has_role(specs, NativeTensorRole::Gemma4UnifiedVisionPatchDense, None)
        && !has_role(specs, NativeTensorRole::Gemma4UnifiedVisionProjection, None)
    {
        return Ok(None);
    }

    let mut patch_dense = take_weight(
        specs,
        name_map,
        NativeTensorRole::Gemma4UnifiedVisionPatchDense,
        None,
        "gemma4_unified.patch_dense",
    )?;
    // `take_weight` recognizes the conventional `.bias` sibling and consumes
    // it as a dense linear bias. The unified vision path applies that bias
    // explicitly after its patch projection, so move it back out here to
    // avoid both a missing-role error and adding it twice in `qw`.
    let patch_dense_bias = match patch_dense.linear_bias.take() {
        Some(bias) => bias,
        None => take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPatchDenseBias,
            None,
            "gemma4_unified.patch_dense.bias",
        )?,
    };

    Ok(Some(Gemma4UnifiedVisionWeights {
        patch_ln1_weight: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPatchNorm1,
            None,
            "gemma4_unified.patch_ln1.weight",
        )?,
        patch_ln1_bias: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPatchNorm1Bias,
            None,
            "gemma4_unified.patch_ln1.bias",
        )?,
        patch_dense,
        patch_dense_bias,
        patch_ln2_weight: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPatchNorm2,
            None,
            "gemma4_unified.patch_ln2.weight",
        )?,
        patch_ln2_bias: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPatchNorm2Bias,
            None,
            "gemma4_unified.patch_ln2.bias",
        )?,
        pos_embedding: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPositionEmbedding,
            None,
            "gemma4_unified.pos_embedding",
        )?,
        pos_norm_weight: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPositionNorm,
            None,
            "gemma4_unified.pos_norm.weight",
        )?,
        pos_norm_bias: take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionPositionNormBias,
            None,
            "gemma4_unified.pos_norm.bias",
        )?,
        projection: take_weight(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedVisionProjection,
            None,
            "gemma4_unified.embed_vision.embedding_projection",
        )?,
    }))
}

fn load_gemma4_unified_audio_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<Option<Gemma4UnifiedAudioWeights>, WeightLoadError> {
    if !has_role(specs, NativeTensorRole::Gemma4UnifiedAudioProjection, None) {
        return Ok(None);
    }

    Ok(Some(Gemma4UnifiedAudioWeights {
        projection: take_weight(
            specs,
            name_map,
            NativeTensorRole::Gemma4UnifiedAudioProjection,
            None,
            "gemma4_unified.embed_audio.embedding_projection",
        )?,
    }))
}

fn take_plain_required(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    role: NativeTensorRole,
    layer_index: Option<u32>,
    label: &str,
) -> Result<MlxArray, WeightLoadError> {
    try_take_plain(specs, name_map, role, layer_index)?
        .ok_or_else(|| WeightLoadError::RoleMissing(format!("{label}[{layer_index:?}]")))
}

/// Take a plain (non-quantized) tensor from `name_map` by exact key.
/// Returns `None` if the key is absent (does not require the key to be present).
fn mtp_take_plain(name_map: &mut HashMap<String, MlxArray>, key: &str) -> Option<MlxArray> {
    name_map.remove(key)
}

/// Take a (possibly quantized) weight from `name_map` by base key.
/// Looks for `{key}.weight` (or `{key}` directly) plus optional `.scales` / `.biases`.
/// Returns `None` if the base weight is absent.
///
/// `bits_hint`: when `Some(b)`, use `b` as the quantization bits (overrides inference).
/// Pass `None` to infer; inferred bits default to 4 when ambiguous.
fn mtp_take_weight(
    name_map: &mut HashMap<String, MlxArray>,
    base: &str,
    bits_hint: Option<i32>,
) -> Option<QuantizedWeight> {
    let weight_key = format!("{base}.weight");
    let weight = name_map
        .remove(&weight_key)
        .or_else(|| name_map.remove(base))?;
    let scales = name_map.remove(&format!("{base}.scales"));
    let biases = name_map.remove(&format!("{base}.biases"));
    let (group_size, bits) = if let Some(ref s) = scales {
        let w_shape = weight.shape();
        let s_shape = s.shape();
        let bits = bits_hint.unwrap_or(4);
        let gs = if w_shape.len() == 2 && s_shape.len() == 2 && s_shape[1] > 0 {
            // packed_cols = ceil(cols * bits / 32), so cols = packed_cols * 32 / bits.
            // This holds for both power-of-two (4, 8) and non-power-of-two (3, 5, 6) bit widths.
            let real_cols = (w_shape[1] as usize) * 32 / bits as usize;
            let scale_cols = s_shape[1] as usize;
            // The group size must divide the logical width exactly; a
            // remainder means the sidecar does not match the weight.
            if real_cols == 0 || !real_cols.is_multiple_of(scale_cols) {
                return None;
            }
            (real_cols / scale_cols) as i32
        } else {
            return None;
        };
        (gs, bits)
    } else {
        (1, 32)
    };
    Some(QuantizedWeight {
        weight,
        scales,
        biases,
        group_size,
        bits,

        mode: "affine".to_string(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

/// 256-entry f32 lookup table for E8M0 scale bytes: `2^(b - 127)`.
///
/// `0xFF` is NaN by the OCP MX spec; the entry carries `f32::NAN` so an
/// out-of-range scale byte propagates NaN instead of silently mis-scaling.
fn mtp_e8m0_lut() -> Vec<f32> {
    (0..=255u32)
        .map(|b| {
            if b == 0xFF {
                f32::NAN
            } else {
                2f32.powi(b as i32 - 127)
            }
        })
        .collect()
}

/// Take an FP8 block-scaled weight pair (`{base}.weight` E4M3 bytes +
/// `{base}.scale` E8M0 bytes) and dequantize to a dense BF16 tensor.
///
/// This is the AXQuant DeepSeek V4 sidecar layout: standard DeepSeek
/// blockwise FP8 where the scale shape is the weight shape divided by the
/// block size per dim (128×128 in the published artifact). The block size
/// is derived per-dim from the shapes, not hardcoded. Returns `None` —
/// leaving both tensors in `name_map` — when the pair is absent or the
/// weight is not the FP8 byte container, so callers can fall back to
/// [`mtp_take_weight`] for raw-HF BF16 / MLX-packed sidecars. A malformed
/// FP8 pair (byte-container weight with an inconsistent scale grid) is
/// consumed before returning `None`, so the dense fallback cannot mistake
/// the raw E4M3 bytes for a dense weight; the sidecar is then reported
/// incomplete (fail closed).
fn mtp_take_fp8_blockscaled(
    name_map: &mut HashMap<String, MlxArray>,
    base: &str,
) -> Option<QuantizedWeight> {
    let weight_key = format!("{base}.weight");
    let scale_key = format!("{base}.scale");
    let (w_shape, s_shape) = {
        let weight = name_map.get(&weight_key)?;
        // Only the FP8 byte-container layout belongs to this helper; a dense
        // (e.g. BF16 raw-HF) weight falls through to `mtp_take_weight` even
        // when a `.scale` tensor happens to share the prefix.
        if weight.dtype() != MlxDtype::Uint8 {
            return None;
        }
        let Some(scale) = name_map.get(&scale_key) else {
            // Byte-container weight without its scale grid: the dense
            // fallback would read the raw E4M3 bytes as a dense weight, so
            // consume the weight and fail closed (the sidecar is then
            // reported incomplete).
            name_map.remove(&weight_key);
            return None;
        };
        (weight.shape(), scale.shape())
    };
    if w_shape.len() != 2
        || s_shape.len() != 2
        || s_shape[0] == 0
        || s_shape[1] == 0
        || w_shape[0] % s_shape[0] != 0
        || w_shape[1] % s_shape[1] != 0
    {
        // Malformed FP8 pair: consume both so the dense fallback cannot read
        // the raw E4M3 bytes as a dense weight (fail closed).
        name_map.remove(&weight_key);
        name_map.remove(&scale_key);
        return None;
    }
    let block_rows = w_shape[0] / s_shape[0];
    let block_cols = w_shape[1] / s_shape[1];
    let weight = name_map.remove(&weight_key)?;
    let scale = name_map.remove(&scale_key)?;

    // E4M3 bytes → f32 via MLX's fp8 cast (the shim exposes fp8 payloads as
    // uint8 containers, the same contract as `to_fp8`'s output).
    let w_f32 = from_fp8(&weight, MlxDtype::Float32, None);
    // E8M0 bytes → f32 scales through the 256-entry LUT.
    let lut = MlxArray::from_f32_slice(&mtp_e8m0_lut());
    let scale_idx = astype(&scale, MlxDtype::Int32, None);
    let s_flat = take(&lut, &reshape(&scale_idx, &[-1], None), 0, None);
    let s_f32 = reshape(&s_flat, &s_shape, None);
    // Block broadcast: [so, si] → [so, 1, si, 1] → [so, bo, si, bi] → [out, in].
    let s4 = reshape(&s_f32, &[s_shape[0], 1, s_shape[1], 1], None);
    let s_block = broadcast_to(&s4, &[s_shape[0], block_rows, s_shape[1], block_cols], None);
    let s_full = reshape(&s_block, &w_shape, None);
    let dequantized = multiply(&w_f32, &s_full, None);
    Some(QuantizedWeight::new(
        astype(&dequantized, MlxDtype::Bfloat16, None),
        None,
        None,
    ))
}

/// Sanitize one expert's packed MXFP4 byte tensor (`[out, in/2]` u8/i8) into
/// MLX's packed-u32 quantized weight layout (`[out, in*4/32]` u32), mirroring
/// `load_mxfp4_blocks_scales` (u8→u32 view, then flatten the trailing dims
/// when the payload carries an explicit per-group axis; a 2-D payload is
/// already in the target layout after the view).
fn mxfp4_bytes_to_packed_u32(blocks: &MlxArray) -> Option<MlxArray> {
    let last = *blocks.shape().last()?;
    if last == 0 || last % 4 != 0 {
        return None;
    }
    let blocks_u32 = view(blocks, MlxDtype::Uint32, None);
    let ndim = blocks_u32.ndim();
    if ndim > 2 {
        Some(flatten(
            &blocks_u32,
            (ndim - 2) as i32,
            (ndim - 1) as i32,
            None,
        ))
    } else {
        Some(blocks_u32)
    }
}

/// Take per-expert MXFP4 routed experts from an AXQuant DeepSeek V4 sidecar
/// (`{bp}.ffn.experts.{N}.w{1,2,3}.{weight,scale}`) and stack them into the
/// packed SwitchGLU layout the V4 MoE forward consumes.
///
/// The checkpoint's "I8" expert tensors are MXFP4 payloads: E2M1 values
/// nibbled two-per-byte with E8M0 scales on group_size 32 — the exact byte
/// layout MLX's mxfp4 `gather_qmm` expects after the same u8→u32 view
/// sanitize as `load_mxfp4_blocks_scales`. Gate (`w1`) and up (`w3`) are
/// fused along the out dim into `gate_up_exps_packed`; down (`w2`) becomes
/// `down_exps`. Returns `None` when the per-expert naming is absent or any
/// expert tensor is missing; the caller then falls back to the stacked
/// `ffn.experts.{gate,up,down}` triple or treats the sidecar as incomplete.
fn mtp_take_mxfp4_experts(
    name_map: &mut HashMap<String, MlxArray>,
    bp: &str,
    expert_count: u32,
) -> Option<(QuantizedWeight, QuantizedWeight)> {
    if !name_map.contains_key(&format!("{bp}.ffn.experts.0.w1.weight")) {
        return None;
    }
    // Pre-flight: verify every expert tensor exists before consuming any, so
    // a partially-present per-expert set leaves `name_map` intact for the
    // stacked fallback and the leftover-tensor diagnostics.
    for expert in 0..expert_count {
        let prefix = format!("{bp}.ffn.experts.{expert}");
        for suffix in [
            "w1.weight",
            "w1.scale",
            "w2.weight",
            "w2.scale",
            "w3.weight",
            "w3.scale",
        ] {
            if !name_map.contains_key(&format!("{prefix}.{suffix}")) {
                return None;
            }
        }
    }
    let mut gate_up_weights = Vec::with_capacity(expert_count as usize);
    let mut gate_up_scales = Vec::with_capacity(expert_count as usize);
    let mut down_weights = Vec::with_capacity(expert_count as usize);
    let mut down_scales = Vec::with_capacity(expert_count as usize);
    for expert in 0..expert_count {
        let prefix = format!("{bp}.ffn.experts.{expert}");
        let w1 = name_map.remove(&format!("{prefix}.w1.weight"))?;
        let s1 = name_map.remove(&format!("{prefix}.w1.scale"))?;
        let w2 = name_map.remove(&format!("{prefix}.w2.weight"))?;
        let s2 = name_map.remove(&format!("{prefix}.w2.scale"))?;
        let w3 = name_map.remove(&format!("{prefix}.w3.weight"))?;
        let s3 = name_map.remove(&format!("{prefix}.w3.scale"))?;
        // Fuse gate (w1) + up (w3) along the out dim before packing so the
        // forward's last-dim split recovers the two halves.
        let gate_up = concatenate(&[&w1, &w3], 0, None);
        gate_up_weights.push(mxfp4_bytes_to_packed_u32(&gate_up)?);
        gate_up_scales.push(concatenate(&[&s1, &s3], 0, None));
        down_weights.push(mxfp4_bytes_to_packed_u32(&w2)?);
        down_scales.push(s2);
    }
    let gate_up_weight_refs: Vec<&MlxArray> = gate_up_weights.iter().collect();
    let gate_up_scale_refs: Vec<&MlxArray> = gate_up_scales.iter().collect();
    let down_weight_refs: Vec<&MlxArray> = down_weights.iter().collect();
    let down_scale_refs: Vec<&MlxArray> = down_scales.iter().collect();
    let gate_up = QuantizedWeight {
        weight: stack(&gate_up_weight_refs, 0, None),
        scales: Some(stack(&gate_up_scale_refs, 0, None)),
        biases: None,
        group_size: 32,
        bits: 4,
        mode: "mxfp4".to_string(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    };
    let down = QuantizedWeight {
        weight: stack(&down_weight_refs, 0, None),
        scales: Some(stack(&down_scale_refs, 0, None)),
        biases: None,
        group_size: 32,
        bits: 4,
        mode: "mxfp4".to_string(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    };
    Some((gate_up, down))
}

/// Stack HF-style per-expert Qwen MTP tensors
/// (`{mlp}.experts.{N}.{gate,up,down}_proj`) into packed `gate_up_exps` +
/// `down_exps`.
///
/// AXQuant Qwen3.5-MoE sidecars (including Ornith 1.5 and Tiel) ship one BF16
/// projection per expert instead of stacked `mlp.gate_proj` or fused
/// `mlp.experts.gate_up_proj`. Layout 1/2 miss that naming and previously
/// dropped the whole MTP head (`return None`). Fail closed on a gap in the
/// expert index, mixed quantization, or a count that does not match the
/// router. Does not consume tensors unless the full set is present.
fn mtp_take_per_expert_qwen_moe(
    name_map: &mut HashMap<String, MlxArray>,
    mlp_prefix: &str,
    bits_hint: Option<i32>,
    expected_experts: Option<usize>,
) -> Option<(QuantizedWeight, QuantizedWeight)> {
    let first_weight = format!("{mlp_prefix}.experts.0.gate_proj.weight");
    let first_alt = format!("{mlp_prefix}.experts.0.gate_proj");
    if !name_map.contains_key(&first_weight) && !name_map.contains_key(&first_alt) {
        return None;
    }

    let mut expert_count = 0usize;
    loop {
        let weight = format!("{mlp_prefix}.experts.{expert_count}.gate_proj.weight");
        let alt = format!("{mlp_prefix}.experts.{expert_count}.gate_proj");
        if name_map.contains_key(&weight) || name_map.contains_key(&alt) {
            expert_count += 1;
            if expert_count > 4096 {
                return None;
            }
        } else {
            break;
        }
    }
    if expert_count == 0 {
        return None;
    }
    if expected_experts.is_some_and(|expected| expected != expert_count) {
        return None;
    }

    for expert in 0..expert_count {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let weight = format!("{mlp_prefix}.experts.{expert}.{proj}.weight");
            let alt = format!("{mlp_prefix}.experts.{expert}.{proj}");
            if !name_map.contains_key(&weight) && !name_map.contains_key(&alt) {
                return None;
            }
        }
    }

    let mut gate_up_weights = Vec::with_capacity(expert_count);
    let mut gate_up_scales = Vec::with_capacity(expert_count);
    let mut gate_up_biases = Vec::with_capacity(expert_count);
    let mut down_weights = Vec::with_capacity(expert_count);
    let mut down_scales = Vec::with_capacity(expert_count);
    let mut down_biases = Vec::with_capacity(expert_count);
    let mut bits = 0i32;
    let mut group_size = 0i32;
    let mut mode = String::new();
    let mut saw_scales: Option<bool> = None;
    let mut saw_biases: Option<bool> = None;

    for expert in 0..expert_count {
        let gate = mtp_take_weight(
            name_map,
            &format!("{mlp_prefix}.experts.{expert}.gate_proj"),
            bits_hint,
        )?;
        let up = mtp_take_weight(
            name_map,
            &format!("{mlp_prefix}.experts.{expert}.up_proj"),
            bits_hint,
        )?;
        let down = mtp_take_weight(
            name_map,
            &format!("{mlp_prefix}.experts.{expert}.down_proj"),
            bits_hint,
        )?;
        let expert_has_scales =
            gate.scales.is_some() && up.scales.is_some() && down.scales.is_some();
        let expert_no_scales =
            gate.scales.is_none() && up.scales.is_none() && down.scales.is_none();
        if !expert_has_scales && !expert_no_scales {
            return None;
        }
        match saw_scales {
            None => {
                saw_scales = Some(expert_has_scales);
                bits = gate.bits;
                group_size = gate.group_size;
                mode = gate.mode.clone();
                // The first expert's up/down must share gate's descriptor too.
                if [&up, &down]
                    .iter()
                    .any(|w| w.bits != bits || w.group_size != group_size || w.mode != mode)
                {
                    return None;
                }
            }
            Some(previous) if previous != expert_has_scales => return None,
            // Every expert must share the full descriptor, not just bits: the
            // stacked tensor carries one group size and mode for all rows.
            Some(_)
                if [&gate, &up, &down]
                    .iter()
                    .any(|w| w.bits != bits || w.group_size != group_size || w.mode != mode) =>
            {
                return None;
            }
            Some(_) => {}
        }
        if gate.weight.shape() != up.weight.shape() {
            return None;
        }
        gate_up_weights.push(concatenate(&[&gate.weight, &up.weight], 0, None));
        down_weights.push(down.weight);
        if expert_has_scales {
            let gate_scale = gate.scales.as_ref()?;
            let up_scale = up.scales.as_ref()?;
            if gate_scale.shape() != up_scale.shape() {
                return None;
            }
            gate_up_scales.push(concatenate(&[gate_scale, up_scale], 0, None));
            down_scales.push(down.scales?);
            // Affine group biases travel with the scales; dropping them
            // would leave a scales-only affine weight that panics on use.
            let expert_has_biases =
                gate.biases.is_some() && up.biases.is_some() && down.biases.is_some();
            let expert_no_biases =
                gate.biases.is_none() && up.biases.is_none() && down.biases.is_none();
            if !expert_has_biases && !expert_no_biases {
                return None;
            }
            match saw_biases {
                None => saw_biases = Some(expert_has_biases),
                Some(previous) if previous != expert_has_biases => return None,
                Some(_) => {}
            }
            if expert_has_biases {
                let gate_bias = gate.biases.as_ref()?;
                let up_bias = up.biases.as_ref()?;
                if gate_bias.shape() != up_bias.shape() {
                    return None;
                }
                gate_up_biases.push(concatenate(&[gate_bias, up_bias], 0, None));
                down_biases.push(down.biases?);
            }
        }
    }

    let gate_up_refs: Vec<&MlxArray> = gate_up_weights.iter().collect();
    let down_refs: Vec<&MlxArray> = down_weights.iter().collect();
    let packed = QuantizedWeight {
        weight: stack(&gate_up_refs, 0, None),
        scales: if saw_scales == Some(true) {
            let refs: Vec<&MlxArray> = gate_up_scales.iter().collect();
            Some(stack(&refs, 0, None))
        } else {
            None
        },
        biases: if saw_biases == Some(true) {
            let refs: Vec<&MlxArray> = gate_up_biases.iter().collect();
            Some(stack(&refs, 0, None))
        } else {
            None
        },
        group_size,
        bits,
        mode: mode.clone(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    };
    let down = QuantizedWeight {
        weight: stack(&down_refs, 0, None),
        scales: if saw_scales == Some(true) {
            let refs: Vec<&MlxArray> = down_scales.iter().collect();
            Some(stack(&refs, 0, None))
        } else {
            None
        },
        biases: if saw_biases == Some(true) {
            let refs: Vec<&MlxArray> = down_biases.iter().collect();
            Some(stack(&refs, 0, None))
        } else {
            None
        },
        group_size,
        bits,
        mode,
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    };
    tracing::info!(
        target: "ax_mlx::weights",
        expert_count,
        "MTP sidecar attached via HF per-expert Qwen MoE packing"
    );
    Some((packed, down))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct DraftLmHeadSpec {
    bits: i32,
    group_size: i32,
}

fn draft_lm_head_spec_from_runtime(v: &serde_json::Value) -> Option<DraftLmHeadSpec> {
    let spec = v.get("recommended_draft_lm_head")?;
    let mode = spec
        .get("mode")
        .and_then(|x| x.as_str())
        .unwrap_or("affine");
    if mode != "affine" {
        return None;
    }
    let bits = i32::try_from(spec.get("bits").and_then(|x| x.as_i64())?).ok()?;
    let group_size = i32::try_from(
        spec.get("group_size")
            .and_then(|x| x.as_i64())
            .unwrap_or(64),
    )
    .ok()?;
    valid_draft_lm_head_spec(bits, group_size)
}

fn draft_lm_head_spec_from_env() -> Option<DraftLmHeadSpec> {
    let bits = std::env::var("AX_MLX_MTP_DRAFT_LM_HEAD_BITS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())?;
    let group_size = std::env::var("AX_MLX_MTP_DRAFT_LM_HEAD_GROUP_SIZE")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .unwrap_or(64);
    valid_draft_lm_head_spec(bits, group_size)
}

fn runtime_draft_lm_head_spec_enabled() -> bool {
    std::env::var("AX_MLX_MTP_USE_RUNTIME_DRAFT_LM_HEAD")
        .map(|v| v != "0")
        .unwrap_or(false)
}

/// Width of the automatically derived draft-only lm_head, or `None` to draft
/// on the target head itself. `quantized_bits` is `None` for a dense head.
/// A dense head is requantized when `dense_enabled`; a quantized head only
/// when `quantized_enabled`, it is at least [`MIN_REQUANTIZED_HEAD_BITS`]
/// wide, and wider than `draft_bits`. The 8-bit 27B head gained +9.8% MTP
/// decode; the 4-bit 35B-A3B head gained nothing measurable (M5 Max), so
/// narrow heads keep drafting on themselves. The logical input width must
/// divide the draft group size (64).
fn default_draft_lm_head_bits(
    quantized_bits: Option<i32>,
    input_dim: i32,
    is_matrix: bool,
    dense_enabled: bool,
    quantized_enabled: bool,
    draft_bits: i32,
) -> Option<i32> {
    if !is_matrix || input_dim <= 0 || input_dim % 64 != 0 {
        return None;
    }
    match quantized_bits {
        None => dense_enabled.then_some(draft_bits),
        Some(bits) => (quantized_enabled && bits >= MIN_REQUANTIZED_HEAD_BITS && bits > draft_bits)
            .then_some(draft_bits),
    }
}

/// Narrowest quantized target head worth requantizing for drafting.
const MIN_REQUANTIZED_HEAD_BITS: i32 = 6;

fn valid_draft_lm_head_spec(bits: i32, group_size: i32) -> Option<DraftLmHeadSpec> {
    // Keep this in lockstep with MLX's affine quantizer. Passing an unsupported
    // width or group size through the C API turns bad configuration into an
    // MLX FFI panic instead of a recoverable fallback.
    if matches!(bits, 2 | 3 | 4 | 5 | 6 | 8) && matches!(group_size, 32 | 64 | 128) {
        Some(DraftLmHeadSpec { bits, group_size })
    } else {
        None
    }
}

fn draft_lm_head_dequantization_contract(
    lm_head: &QuantizedWeight,
) -> (MlxQuantizationMode, Option<&MlxArray>) {
    let mode = lm_head.mlx_quantization_mode();
    let quant_biases = match mode {
        MlxQuantizationMode::Affine => lm_head.biases.as_ref(),
        _ => None,
    };
    (mode, quant_biases)
}

fn build_draft_lm_head(
    lm_head: &QuantizedWeight,
    spec: DraftLmHeadSpec,
) -> Option<QuantizedWeight> {
    let spec = valid_draft_lm_head_spec(spec.bits, spec.group_size)?;
    if lm_head.is_quantized() && lm_head.bits == spec.bits && lm_head.group_size == spec.group_size
    {
        return Some(lm_head.clone());
    }
    let dense = if let Some(scales) = &lm_head.scales {
        let (mode, quant_biases) = draft_lm_head_dequantization_contract(lm_head);
        dequantize_with_mode(
            &lm_head.weight,
            scales,
            quant_biases,
            Some(lm_head.group_size),
            Some(lm_head.bits),
            mode,
            None,
            Some(MlxDtype::Bfloat16),
            None,
        )
    } else {
        lm_head.weight.clone()
    };
    let shape = dense.shape();
    if shape.len() != 2 || shape[0] <= 0 || shape[1] <= 0 || shape[1] % spec.group_size != 0 {
        return None;
    }
    let dense = astype(&dense, MlxDtype::Bfloat16, None);
    eval(&[&dense]);
    let mut quantized = quantize(
        &dense,
        Some(spec.group_size),
        Some(spec.bits),
        MlxQuantizationMode::Affine,
        None,
        None,
    );
    if quantized.len() < 3 {
        return None;
    }
    let weight = quantized.remove(0);
    let scales = quantized.remove(0);
    let biases = quantized.remove(0);
    eval(&[&weight, &scales, &biases]);
    Some(QuantizedWeight {
        weight,
        scales: Some(scales),
        biases: Some(biases),
        group_size: spec.group_size,
        bits: spec.bits,
        mode: "affine".to_string(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

/// `AX_MLX_SKIP_VISION_SIDECAR=1` — do not merge `vision.safetensors`.
///
/// Text-only `--ax-direct` does not read the vision tower. Skipping the
/// sidecar avoids eval-ing ~0.9 GB of unused buffers into the Metal
/// residency set. Default off (load when present).
fn skip_vision_sidecar() -> bool {
    crate::fastpath::env_flag("AX_MLX_SKIP_VISION_SIDECAR")
}

/// AXQuant protected vision sidecar file and provenance manifest names.
const VISION_SIDECAR_FILE: &str = "vision.safetensors";
const VISION_SIDECAR_MANIFEST_FILE: &str = "axquant_vision_sidecar_manifest.json";
const VISION_SIDECAR_SCHEMA: &str = "axquant.protected-tensor-sidecar.v1";

/// Provenance summary of a loaded AXQuant vision sidecar, surfaced via tracing.
#[derive(Debug)]
struct VisionSidecarInfo {
    tensor_count: usize,
    parameters: u64,
    source_model_id: String,
}

/// Streaming SHA-256 of a file as lowercase hex (sidecars can be large; avoid
/// reading them into memory just to hash).
fn file_sha256_hex(path: &std::path::Path) -> Result<String, std::io::Error> {
    use sha2::Digest as _;
    use std::fmt::Write as _;

    let mut file = std::fs::File::open(path)?;
    let mut hasher = sha2::Sha256::new();
    std::io::copy(&mut file, &mut hasher)?;
    let digest = hasher.finalize();
    let mut output = String::with_capacity(64);
    for byte in digest {
        let _ = write!(output, "{byte:02x}");
    }
    Ok(output)
}

/// Load the AXQuant protected vision sidecar (`vision.safetensors`) if present.
///
/// AXQuant extracts vision towers into a sidecar plus a strict provenance
/// manifest (`axquant_vision_sidecar_manifest.json`). The sidecar file on its
/// own is not trusted: the manifest is required and its `output` binding
/// (path, size, SHA-256) must match the actual file, and `tensor_count` must
/// match the number of tensors the file yields. Sidecar tensors are merged
/// into `name_map` without overwriting tensors already loaded from the main
/// safetensors files (main file wins; duplicates are skipped with a debug
/// log).
///
/// Returns `Ok(None)` when neither the sidecar nor the manifest exists
/// (unchanged behavior for checkpoints without an extracted vision tower).
/// Every other inconsistency fails closed with
/// `WeightLoadError::VisionSidecarInvalid`.
fn load_vision_sidecar(
    root: &std::path::Path,
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<Option<VisionSidecarInfo>, WeightLoadError> {
    if skip_vision_sidecar() {
        return Ok(None);
    }
    let sidecar = root.join(VISION_SIDECAR_FILE);
    let manifest_path = root.join(VISION_SIDECAR_MANIFEST_FILE);
    if !sidecar.exists() {
        return if manifest_path.exists() {
            Err(WeightLoadError::VisionSidecarInvalid(format!(
                "provenance manifest {} exists but {VISION_SIDECAR_FILE} is missing",
                manifest_path.display()
            )))
        } else {
            Ok(None)
        };
    }

    // The sidecar file requires its provenance manifest.
    let invalid = |message: String| WeightLoadError::VisionSidecarInvalid(message);
    let manifest_bytes = std::fs::read(&manifest_path).map_err(|_| {
        invalid(format!(
            "{VISION_SIDECAR_FILE} requires provenance manifest {} (missing or unreadable)",
            manifest_path.display()
        ))
    })?;
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes).map_err(|error| {
        invalid(format!(
            "vision sidecar manifest {} is not valid JSON: {error}",
            manifest_path.display()
        ))
    })?;
    let schema_version = manifest.get("schema_version").and_then(|v| v.as_str());
    if schema_version != Some(VISION_SIDECAR_SCHEMA) {
        return Err(invalid(format!(
            "vision sidecar manifest schema_version must be {VISION_SIDECAR_SCHEMA:?}, \
             found {schema_version:?}"
        )));
    }
    let role = manifest.get("role").and_then(|v| v.as_str());
    if role != Some("vision") {
        return Err(invalid(format!(
            "vision sidecar manifest role must be \"vision\", found {role:?}"
        )));
    }

    // Verify the manifest's output binding against the actual file.
    let output = manifest
        .get("output")
        .ok_or_else(|| invalid("vision sidecar manifest missing output binding".to_string()))?;
    let output_path = output.get("path").and_then(|v| v.as_str());
    if output_path
        .and_then(|p| std::path::Path::new(p).file_name())
        .and_then(|n| n.to_str())
        != Some(VISION_SIDECAR_FILE)
    {
        return Err(invalid(format!(
            "vision sidecar manifest output.path must name {VISION_SIDECAR_FILE}, \
             found {output_path:?}"
        )));
    }
    let actual_size = std::fs::metadata(&sidecar)
        .map_err(|error| invalid(format!("cannot stat {VISION_SIDECAR_FILE}: {error}")))?
        .len();
    let expected_size = output.get("size_bytes").and_then(|v| v.as_u64());
    if expected_size != Some(actual_size) {
        return Err(invalid(format!(
            "vision sidecar size mismatch: manifest output.size_bytes {expected_size:?}, \
             actual {actual_size}"
        )));
    }
    let expected_sha = output.get("sha256").and_then(|v| v.as_str());
    let actual_sha = file_sha256_hex(&sidecar)
        .map_err(|error| invalid(format!("cannot hash {VISION_SIDECAR_FILE}: {error}")))?;
    if expected_sha != Some(actual_sha.as_str()) {
        return Err(invalid(format!(
            "vision sidecar sha256 mismatch: manifest output.sha256 {expected_sha:?}, \
             actual {actual_sha:?}"
        )));
    }

    let tensors = load_safetensors(&sidecar, None)
        .map_err(|error| invalid(format!("cannot load {VISION_SIDECAR_FILE}: {error}")))?;
    let tensor_count = manifest
        .get("tensor_count")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| invalid("vision sidecar manifest missing tensor_count".to_string()))?;
    if tensor_count != tensors.len() as u64 {
        return Err(invalid(format!(
            "vision sidecar tensor_count mismatch: manifest {tensor_count}, \
             file yields {}",
            tensors.len()
        )));
    }
    let parameters = manifest
        .get("parameters")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| invalid("vision sidecar manifest missing parameters".to_string()))?;
    let source_model_id = manifest
        .get("source_model")
        .and_then(|v| v.get("model_id"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| {
            invalid("vision sidecar manifest missing source_model.model_id".to_string())
        })?
        .to_string();

    // Same eval contract as the main-file loader: route the freshly built
    // arrays through the lazy graph before anything consumes them.
    if !tensors.is_empty() {
        let refs: Vec<&MlxArray> = tensors.values().collect();
        eval(&refs);
    }
    let mut skipped = 0usize;
    for (name, array) in tensors {
        match name_map.entry(name) {
            Entry::Occupied(_) => skipped += 1,
            Entry::Vacant(entry) => {
                entry.insert(array);
            }
        }
    }
    if skipped > 0 {
        tracing::debug!(
            target = "ax_engine_mlx",
            skipped,
            "vision sidecar tensors already present from main files; main file wins"
        );
    }

    let info = VisionSidecarInfo {
        tensor_count: tensor_count as usize,
        parameters,
        source_model_id,
    };
    tracing::info!(
        target = "ax_engine_mlx",
        tensor_count = info.tensor_count,
        parameters = info.parameters,
        source_model_id = info.source_model_id.as_str(),
        "loaded AXQuant vision sidecar (provenance verified)"
    );
    Ok(Some(info))
}

/// Normalize the namespace emitted by Qwen3.5-MoE HF MTP sidecars.
fn normalize_mtp_sidecar_namespace(
    tensors: HashMap<String, MlxArray>,
) -> Option<HashMap<String, MlxArray>> {
    let mut normalized = HashMap::with_capacity(tensors.len());
    for (name, tensor) in tensors {
        let normalized_name = name
            .strip_prefix("language_model.mtp.")
            .map(|suffix| format!("mtp.{suffix}"))
            .unwrap_or(name);
        if normalized.insert(normalized_name.clone(), tensor).is_some() {
            tracing::error!(
                target = "ax_engine_mlx",
                tensor = normalized_name,
                "MTP sidecar namespace normalization produced a duplicate tensor"
            );
            return None;
        }
    }
    Some(normalized)
}

/// Load the MTP sidecar file (`mtp.safetensors`) if present alongside the main model.
///
/// Adds sidecar tensors into `name_map` and returns
/// `(max_depth, draft_sampling, sidecar_bits)`:
/// - `max_depth`: from `mtplx_runtime.json` `mtp_depth_max`, capped by local depth policy
///   (default 1, 0 when no sidecar).
/// - `draft_sampling`: from `mtplx_runtime.json` `recommended_draft_sampler`
///   (defaults: temperature=0.7, top_k=20, top_p=0.95).
/// - `sidecar_bits`: `Some(8)` for INT8 sidecars, `Some(4)` for INT4, or
///   `None` (default 4).
/// - `norm_layout`: from `mtplx_runtime.json` `mtp_norm_layout`
///   (`"raw_hf_delta"` / `"mlx_multiplier"`, default auto-detection).
fn load_mtp_sidecar(
    root: &std::path::Path,
    name_map: &mut HashMap<String, MlxArray>,
    manifest: &ax_engine_core::NativeModelManifest,
) -> (
    usize,
    MlxSamplingParams,
    Option<i32>,
    Option<DraftLmHeadSpec>,
    MtpNormLayout,
) {
    // MTPLX default draft sampler: temperature slightly above target (0.6) to
    // ensure rejection-sampling acceptance rates ≥97%.
    // AX_MLX_MTP_DRAFT_TEMPERATURE overrides the draft temperature from the
    // sidecar config or this default.  Lightning-MLX uses 0.5 for code/tool-call
    // workloads where tighter draft distributions lift acceptance.
    let default_draft = MlxSamplingParams::new(0.7, 0.95, 20);

    // DeepSeek V4 packages also ship their nextn block in `mtp.safetensors`;
    // the Qwen layout (`mtp.layers.N.*`) must never consume those tensors —
    // V4 nextn weights load via `load_deepseek_v4_mtp_sidecar`.
    if manifest.deepseek_v4.is_enabled() {
        return (0, default_draft, None, None, MtpNormLayout::Auto);
    }
    if mtp_sidecar_loading_disabled() {
        return (0, default_draft, None, None, MtpNormLayout::Auto);
    }

    let sidecar = root.join("mtp.safetensors");
    if !sidecar.exists() {
        return (0, default_draft, None, None, MtpNormLayout::Auto);
    }
    let sidecar_before_load = std::fs::metadata(&sidecar).ok();
    let loaded = match load_safetensors(&sidecar, None) {
        Ok(tensors) => tensors,
        Err(error) => {
            // A present-but-unreadable sidecar must not look like "no
            // sidecar": the operator would otherwise lose MTP silently.
            tracing::error!(
                target: "ax_mlx::weights",
                path = %sidecar.display(),
                error = %error,
                "MTP sidecar exists but failed to load; continuing without MTP"
            );
            return (0, default_draft, None, None, MtpNormLayout::Auto);
        }
    };
    let Some(tensors) = normalize_mtp_sidecar_namespace(loaded) else {
        tracing::error!(
            target: "ax_mlx::weights",
            path = %sidecar.display(),
            "MTP sidecar has no recognizable tensor namespace; continuing without MTP"
        );
        return (0, default_draft, None, None, MtpNormLayout::Auto);
    };
    if !tensors.is_empty() {
        let refs: Vec<&MlxArray> = tensors.values().collect();
        eval(&refs);
    }
    let sidecar_tensor_names: Vec<String> = tensors.keys().cloned().collect();
    name_map.extend(tensors);

    // Parse depth, draft sampling, and sidecar quantization bits from MTPLX runtime config.
    let runtime_path = root.join("mtplx_runtime.json");
    if let Ok(bytes) = std::fs::read(&runtime_path)
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes)
    {
        let raw_depth = v.get("mtp_depth_max").and_then(|x| x.as_u64()).unwrap_or(1) as usize;
        let draft_sampling = if let Some(ds) = v.get("recommended_draft_sampler") {
            let temp = ds
                .get("temperature")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.7) as f32;
            let top_k = ds.get("top_k").and_then(|x| x.as_u64()).unwrap_or(20) as u32;
            let top_p = ds.get("top_p").and_then(|x| x.as_f64()).unwrap_or(0.95) as f32;
            MlxSamplingParams::new(temp, top_p, top_k)
        } else {
            default_draft
        };
        let sidecar_bits = parse_mtp_sidecar_bits_hint(&v);
        let depth = apply_mtp_depth_policy(raw_depth, sidecar_bits);
        let declared_layout = parse_mtp_norm_layout(&v);
        let norm_layout = resolve_mtp_norm_layout(root, &v);
        // The compatibility digest is computed from the on-disk file after the
        // tensors were materialized. If the file changed in between, the digest
        // no longer describes the loaded tensors, whether or not it matched:
        // a skipped override on the audited export would double-shift the
        // norms just like an applied override on a genuine raw-HF export.
        if mtp_sidecar_verification_is_stale(
            declared_layout,
            sidecar_before_load.as_ref(),
            std::fs::metadata(&sidecar).ok().as_ref(),
        ) {
            tracing::error!(target: "ax_mlx::weights", "MTP sidecar changed during load and verification; refusing compatibility override");
            for name in &sidecar_tensor_names {
                name_map.remove(name);
            }
            return (0, default_draft, None, None, MtpNormLayout::Auto);
        }
        return (
            depth,
            apply_draft_temperature_override(draft_sampling),
            sidecar_bits,
            if runtime_draft_lm_head_spec_enabled() {
                draft_lm_head_spec_from_runtime(&v).or_else(draft_lm_head_spec_from_env)
            } else {
                draft_lm_head_spec_from_env()
            },
            norm_layout,
        );
    }
    (
        apply_mtp_max_depth_cap(1),
        apply_draft_temperature_override(default_draft),
        None,
        draft_lm_head_spec_from_env(),
        MtpNormLayout::Auto,
    )
}

/// Load the GLM MTP sidecar (`glm_mtp.safetensors`) if present alongside the main model.
///
/// Returns `Some(GlmMtpWeights)` when the sidecar is found and all required tensors are present.
/// Returns `None` gracefully (no MTP head active) when the sidecar is absent or incomplete.
fn load_glm_mtp_sidecar(
    root: &std::path::Path,
    name_map: &mut HashMap<String, MlxArray>,
    manifest: &ax_engine_core::NativeModelManifest,
) -> Option<GlmMtpWeights> {
    let default_draft = MlxSamplingParams::new(0.7, 0.95, 20);

    // DeepSeek V4 manifests carry nextn (MTP) tensors but no V3 MLA dims, so
    // the kv_b split below (which hard-requires V3 MLA dims) must never run
    // for them; V4 nextn weights load via `load_deepseek_v4_nextn_weights`.
    if manifest.deepseek_v4.is_enabled() {
        return None;
    }

    let sidecar = root.join("glm_mtp.safetensors");
    if !sidecar.exists() {
        return None;
    }
    let tensors = match load_safetensors(&sidecar, None) {
        Ok(t) => t,
        Err(error) => {
            // A present-but-unreadable sidecar must not look like "no
            // sidecar": the operator would otherwise lose MTP silently.
            tracing::error!(
                target: "ax_mlx::weights",
                path = %sidecar.display(),
                error = %error,
                "GLM MTP sidecar exists but failed to load; continuing without MTP"
            );
            return None;
        }
    };
    if !tensors.is_empty() {
        let refs: Vec<&MlxArray> = tensors.values().collect();
        eval(&refs);
    }
    name_map.extend(tensors);

    // Parse depth, draft sampling, and sidecar quantization bits from runtime config.
    let runtime_path = root.join("glm_mtp_runtime.json");
    let (max_depth, draft_sampling, bits) = if let Ok(bytes) = std::fs::read(&runtime_path)
        && let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes)
    {
        let raw_depth = v.get("mtp_depth_max").and_then(|x| x.as_u64()).unwrap_or(1) as usize;
        let draft_sampling = if let Some(ds) = v.get("recommended_draft_sampler") {
            let temp = ds
                .get("temperature")
                .and_then(|x| x.as_f64())
                .unwrap_or(0.7) as f32;
            let top_k = ds.get("top_k").and_then(|x| x.as_u64()).unwrap_or(20) as u32;
            let top_p = ds.get("top_p").and_then(|x| x.as_f64()).unwrap_or(0.95) as f32;
            MlxSamplingParams::new(temp, top_p, top_k)
        } else {
            default_draft
        };
        // Without this hint, every 2-D projection below fell back to
        // `bits=4` in `mtp_take_weight`, silently mis-inferring `group_size`
        // (~2x too large) for INT8 sidecars produced by
        // `scripts/prepare_glm_mtp_sidecar.py --quantize 8` — the packed
        // integers get unpacked as 8x4-bit values instead of 4x8-bit values,
        // producing wrong dequantized weights with no validation error.
        let sidecar_bits = parse_mtp_sidecar_bits_hint(&v);
        (
            apply_mtp_max_depth_cap(raw_depth),
            apply_draft_temperature_override(draft_sampling),
            sidecar_bits,
        )
    } else {
        (
            apply_mtp_max_depth_cap(1),
            apply_draft_temperature_override(default_draft),
            None,
        )
    };

    if max_depth == 0 {
        return None;
    }

    let p = "glm_mtp";

    // Resolve MLA attention config from the manifest.
    let mla_config = MlaAttentionConfig::from_manifest(manifest)?;

    // Scalar norms for the MTP head.
    let enorm = mtp_take_plain(name_map, &format!("{p}.enorm.weight"))?;
    let hnorm = mtp_take_plain(name_map, &format!("{p}.hnorm.weight"))?;
    let shared_head_norm = mtp_take_plain(name_map, &format!("{p}.shared_head.norm.weight"))?;

    // eh_proj: [2*hidden → hidden] linear.
    let eh_proj = mtp_take_weight(name_map, &format!("{p}.eh_proj"), bits)?;
    // shared_head.head: [hidden → vocab] draft logit projection.
    let shared_head = mtp_take_weight(name_map, &format!("{p}.shared_head.head"), bits)?;

    // Layer norms for the transformer block.
    let attn_norm = mtp_take_plain(name_map, &format!("{p}.layer.input_layernorm.weight"))?;
    let ffn_norm = mtp_take_plain(
        name_map,
        &format!("{p}.layer.post_attention_layernorm.weight"),
    )?;

    // MLA attention projections.
    let q_a_proj = mtp_take_weight(name_map, &format!("{p}.layer.self_attn.q_a_proj"), bits)?;
    let kv_a_proj = mtp_take_weight(name_map, &format!("{p}.layer.self_attn.kv_a_proj"), bits)
        .or_else(|| {
            mtp_take_weight(
                name_map,
                &format!("{p}.layer.self_attn.kv_a_proj_with_mqa"),
                bits,
            )
        })?;
    let q_a_norm = mtp_take_plain(
        name_map,
        &format!("{p}.layer.self_attn.q_a_layernorm.weight"),
    )?;
    let kv_a_norm = mtp_take_plain(
        name_map,
        &format!("{p}.layer.self_attn.kv_a_layernorm.weight"),
    )?;
    let q_b_proj = mtp_take_weight(name_map, &format!("{p}.layer.self_attn.q_b_proj"), bits)?;
    let (embed_q, unembed_out) = if let Some(kv_b) =
        mtp_take_weight(name_map, &format!("{p}.layer.self_attn.kv_b_proj"), bits)
    {
        split_deepseek_kv_b_projection(kv_b, &manifest.mla_attention, manifest.attention_head_count)
            .ok()?
    } else {
        (
            mtp_take_weight(name_map, &format!("{p}.layer.self_attn.embed_q"), bits)?,
            mtp_take_weight(name_map, &format!("{p}.layer.self_attn.unembed_out"), bits)?,
        )
    };
    let o_proj = mtp_take_weight(name_map, &format!("{p}.layer.self_attn.o_proj"), bits)?;

    // Fuse q_a_proj + kv_a_proj into a single matmul weight.
    let qa_kva_fused = pack_glm_mla_qa_kva_projection(&q_a_proj, &kv_a_proj).ok()?;

    let glm_mla_attn = Some(GlmMlaAttentionWeights {
        qa_kva_fused,
        q_a_norm,
        q_b_proj,
        kv_a_norm,
        embed_q,
        unembed_out,
    });

    // MoE FFN: router + expert stacks.
    let router_proj = mtp_take_weight(name_map, &format!("{p}.layer.mlp.gate"), bits);
    let router_correction_bias = mtp_take_plain(
        name_map,
        &format!("{p}.layer.mlp.gate.e_score_correction_bias"),
    );
    let shared_gate_proj = mtp_take_weight(
        name_map,
        &format!("{p}.layer.mlp.shared_expert.gate_proj"),
        bits,
    )
    .or_else(|| {
        mtp_take_weight(
            name_map,
            &format!("{p}.layer.mlp.shared_experts.gate_proj"),
            bits,
        )
    });
    let shared_up_proj = mtp_take_weight(
        name_map,
        &format!("{p}.layer.mlp.shared_expert.up_proj"),
        bits,
    )
    .or_else(|| {
        mtp_take_weight(
            name_map,
            &format!("{p}.layer.mlp.shared_experts.up_proj"),
            bits,
        )
    });
    let shared_down_proj = mtp_take_weight(
        name_map,
        &format!("{p}.layer.mlp.shared_expert.down_proj"),
        bits,
    )
    .or_else(|| {
        mtp_take_weight(
            name_map,
            &format!("{p}.layer.mlp.shared_experts.down_proj"),
            bits,
        )
    });
    let gate_exps = mtp_take_weight(name_map, &format!("{p}.layer.mlp.gate_proj"), bits);
    let up_exps = mtp_take_weight(name_map, &format!("{p}.layer.mlp.up_proj"), bits);
    let down_exps = mtp_take_weight(name_map, &format!("{p}.layer.mlp.down_proj"), bits);

    let has_moe_ffn = router_proj.is_some();
    if has_moe_ffn
        && (gate_exps.is_none()
            || up_exps.is_none()
            || down_exps.is_none()
            || shared_gate_proj.is_none()
            || shared_up_proj.is_none()
            || shared_down_proj.is_none())
    {
        tracing::warn!(
            target: "ax_mlx::weights",
            "GLM MTP sidecar: found router but missing MoE expert tensors — skipping MTP"
        );
        return None;
    }

    let layer = LayerWeights {
        attn_norm,
        attn_post_norm: None,
        q_norm: None,
        k_norm: None,
        q_proj: None,
        k_proj: None,
        v_proj: None,
        qkv_packed: None,
        attn_out_gate: None,
        o_proj: Some(o_proj),
        linear_attn: None,
        glm_mla_attn,
        deepseek_v4: None,
        ffn_norm,
        ffn_post_norm: None,
        gate_proj: None,
        up_proj: None,
        gate_up_packed: None,
        down_proj: None,
        ffn_norm2: None,
        ffn_post_norm1: None,
        ffn_post_norm2: None,
        router_proj,
        router_correction_bias,
        router_scale: None,
        router_combined_scale: None,
        router_expert_scale: None,
        layer_scalar: None,
        per_layer_gate: None,
        per_layer_proj_w: None,
        per_layer_post_norm: None,
        shared_expert_gate: None,
        shared_gate_up_proj: None,
        shared_gate_proj,
        shared_up_proj,
        shared_down_proj,
        gate_up_exps_packed: None,
        gate_exps,
        up_exps,
        down_exps,
        attn_sink: None,
        unlimited_ocr2: None,
        rotation_smoothing_inverse: None,
        expert_stream: None,
    };

    Some(GlmMtpWeights {
        enorm,
        hnorm,
        eh_proj,
        shared_head_norm,
        shared_head,
        layer,
        mla_config,
        max_depth,
        draft_sampling,
    })
}

/// Override the MTP draft sampling temperature from `AX_MLX_MTP_DRAFT_TEMPERATURE`.
///
/// Lightning-MLX defaults to draft temperature 0.5 for code/tool-call workloads
/// where tighter draft distributions lift MTP acceptance.  Our sidecar default
/// is 0.7 (from `mtplx_runtime.json` or the hardcoded fallback).  This env var
/// lets benchmark runs tune the draft temperature without rebuilding the sidecar.
fn apply_draft_temperature_override(params: MlxSamplingParams) -> MlxSamplingParams {
    static CACHED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    let override_temp = CACHED.get_or_init(|| {
        std::env::var("AX_MLX_MTP_DRAFT_TEMPERATURE")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|&t| (0.0..=2.0).contains(&t))
    });
    if let Some(temp) = override_temp {
        MlxSamplingParams::new(*temp, params.top_p, params.top_k)
    } else {
        params
    }
}

/// Detect sidecar quantization bits from an MTP runtime JSON config
/// (`mtplx_runtime.json` for Qwen, `glm_mtp_runtime.json` for GLM).
///
/// The structured `mtp_sidecar_bits` field wins when present: integer values
/// in {2, 4, 6, 8, 16} are used directly; a present-but-malformed value (wrong
/// type or outside the set) logs a warning and falls through to the free-text
/// heuristic. The heuristic substring-matches the `mtp_sidecar` description:
/// `"INT8"`/`"8BIT"` → 8-bit; anything else present → 4-bit; the field absent
/// entirely → `None` (caller infers from tensor shapes, defaulting to 4-bit
/// in `mtp_take_weight`).
/// Sidecar quantization bit widths the MTP loaders accept. Shared with the
/// `ax-engine mtp-capability` CLI contract so capability reporting can never
/// drift from what `mtp_take_weight` actually executes.
pub const MTP_SIDECAR_SUPPORTED_BITS: [i32; 5] = [2, 4, 6, 8, 16];

/// Layout id AXQuant stamps in `mtplx_runtime.json` for Qwen 3.6 MTP sidecars
/// consumed by this loader (byte-preserved or MLX-packed quantized).
pub const MTP_SIDECAR_QWEN36_LAYOUT: &str = "ax-engine-qwen36-v1";

fn parse_mtp_sidecar_bits_hint(runtime_config: &serde_json::Value) -> Option<i32> {
    if let Some(structured) = runtime_config.get("mtp_sidecar_bits") {
        match structured
            .as_i64()
            .and_then(|bits| i32::try_from(bits).ok())
        {
            Some(bits) if MTP_SIDECAR_SUPPORTED_BITS.contains(&bits) => return Some(bits),
            _ => tracing::warn!(
                target: "ax_mlx::weights",
                value = %structured,
                "malformed mtp_sidecar_bits in MTP runtime config; \
                 falling back to the mtp_sidecar free-text heuristic"
            ),
        }
    }
    runtime_config
        .get("mtp_sidecar")
        .and_then(|s| s.as_str())
        .map(|s| {
            let upper = s.to_ascii_uppercase();
            let bits = if upper.contains("INT8") || upper.contains("8BIT") {
                8
            } else {
                4
            };
            tracing::debug!(
                target: "ax_mlx::weights",
                bits,
                "guessed MTP sidecar bits from mtp_sidecar free text; \
                 declare mtp_sidecar_bits to make this explicit"
            );
            bits
        })
}

fn mtp_router_bits_hint(sidecar_bits: Option<i32>) -> Option<i32> {
    // prepare_mtp_sidecar.py keeps the MoE router at INT8 even when the other
    // eligible 2-D projections use INT4. Without this tensor-specific hint,
    // the packed router columns are interpreted as INT4 and expand to twice
    // the model hidden size.
    sidecar_bits.map(|_| 8)
}

fn apply_mtp_depth_policy(depth: usize, sidecar_bits: Option<i32>) -> usize {
    if std::env::var("AX_MLX_MTP_MAX_DEPTH").is_ok() {
        return apply_mtp_max_depth_cap(depth);
    }

    default_mtp_depth_without_env(depth, sidecar_bits)
}

fn default_mtp_depth_without_env(depth: usize, sidecar_bits: Option<i32>) -> usize {
    default_mtp_depth_without_env_with_throughput(
        depth,
        sidecar_bits,
        crate::fastpath::qwen_linear_throughput_mtp_enabled(),
    )
}

pub(crate) fn default_mtp_depth_without_env_with_throughput(
    depth: usize,
    _sidecar_bits: Option<i32>,
    throughput: bool,
) -> usize {
    if depth == 0 {
        return 0;
    }
    if throughput {
        crate::fastpath::qwen_linear_throughput_mtp_depth()
    } else {
        depth
    }
}

fn apply_mtp_max_depth_cap(depth: usize) -> usize {
    let Ok(raw) = std::env::var("AX_MLX_MTP_MAX_DEPTH") else {
        return depth;
    };
    match parse_mtp_max_depth_cap(&raw) {
        Some(cap) => depth.min(cap),
        None => depth,
    }
}

fn parse_mtp_max_depth_cap(raw: &str) -> Option<usize> {
    raw.trim().parse::<usize>().ok()
}

/// Declared representation of the MTP sidecar's 1-D RMSNorm tensors, from the
/// optional `mtp_norm_layout` field of `mtplx_runtime.json`.
///
/// Third-party converters (e.g. AXQuant byte-preserved sidecars) can declare
/// the layout explicitly so the loader never has to guess from tensor
/// statistics. Absent or unknown values fall back to auto-detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MtpNormLayout {
    /// Norms are raw HF zero-centred deltas; the loader applies `+1.0` to every norm.
    RawHfDelta,
    /// Norms are already shifted MLX multipliers; the loader leaves them unchanged.
    MlxMultiplier,
    /// No declaration; decide from whole-sidecar `mean_abs` statistics.
    Auto,
}

fn parse_mtp_norm_layout(v: &serde_json::Value) -> MtpNormLayout {
    match v.get("mtp_norm_layout").and_then(|x| x.as_str()) {
        Some("raw_hf_delta") => MtpNormLayout::RawHfDelta,
        Some("mlx_multiplier") => MtpNormLayout::MlxMultiplier,
        Some(other) => {
            tracing::warn!(
                target: "ax_mlx::weights",
                value = other,
                "unknown mtp_norm_layout in mtplx_runtime.json; using auto-detection"
            );
            MtpNormLayout::Auto
        }
        None => MtpNormLayout::Auto,
    }
}

/// Whether the post-load digest check in [`resolve_mtp_norm_layout`] may have
/// inspected different bytes than the tensors already in memory. Only the
/// declared raw-HF layout consults the digest, so only that layout can be
/// misdescribed by a file replaced mid-load; the result is independent of
/// whether the override ended up applied.
fn mtp_sidecar_verification_is_stale(
    declared: MtpNormLayout,
    before: Option<&std::fs::Metadata>,
    after: Option<&std::fs::Metadata>,
) -> bool {
    declared == MtpNormLayout::RawHfDelta && !mtp_sidecar_file_unchanged(before, after)
}

fn mtp_sidecar_file_unchanged(
    before: Option<&std::fs::Metadata>,
    after: Option<&std::fs::Metadata>,
) -> bool {
    before
        .zip(after)
        .is_some_and(|(before, after)| mlx_sys::io::file_metadata_unchanged(before, after))
}

/// Repair the two byte-identical-to-audited Tiel exports whose AXQuant runtime
/// metadata incorrectly labels already converted MLX norms as raw HF deltas.
/// Do not infer a convention from a model name, source format, or norm magnitude.
/// A content hash binds this compatibility exception to the inspected sidecar;
/// every other artifact retains its declared layout, including genuine raw HF.
/// Audit: all seven stored norms equal BF16(raw + 1) from Ornith revision
/// 10fbf86fed7ecee4a061f8b499a618f46001cac1. Remove after corrected pack
/// revisions replace these pinned exports in supported client catalogs.
fn resolve_mtp_norm_layout(root: &std::path::Path, runtime: &serde_json::Value) -> MtpNormLayout {
    let declared = parse_mtp_norm_layout(runtime);
    if declared != MtpNormLayout::RawHfDelta {
        return declared;
    }
    let manifest = std::fs::read(root.join("axquant_mtp_sidecar_manifest.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
    let Some(expected) = manifest.as_ref().and_then(known_tiel_mtp_export_digest) else {
        return declared;
    };
    match file_sha256_hex(&root.join("mtp.safetensors")) {
        Ok(actual) if actual == expected => {
            tracing::warn!(
                target: "ax_mlx::weights",
                sha256 = expected,
                "Correcting known AXQuant Tiel MTP norm metadata: using existing MLX multipliers; artifact files unchanged"
            );
            MtpNormLayout::MlxMultiplier
        }
        _ => {
            tracing::warn!(target: "ax_mlx::weights", "Known Tiel MTP export identity has different sidecar bytes; retaining declared norm layout, repack with corrected metadata");
            declared
        }
    }
}

fn known_tiel_mtp_export_digest(manifest: &serde_json::Value) -> Option<&str> {
    if manifest.get("schema_version")?.as_str()? != "axquant.protected-tensor-sidecar.v1"
        || manifest.get("role")?.as_str()? != "mtp"
        || manifest.get("tensor_count")?.as_u64()? != 785
        || manifest.pointer("/source_model/format")?.as_str()? != "mlx"
        || manifest.pointer("/source_model/architecture")?.as_str()?
            != "Qwen3_5MoeForConditionalGeneration"
        || manifest.pointer("/output/path")?.as_str()? != "mtp.safetensors"
        || manifest.pointer("/output/size_bytes")?.as_u64()? != 1_689_387_928
    {
        return None;
    }
    let source = manifest.pointer("/source_model/model_id")?.as_str()?;
    let revision = manifest.pointer("/source_model/revision")?.as_str()?;
    let digest = manifest.pointer("/output/sha256")?.as_str()?;
    match (source, revision, digest) {
        (
            "peculiar-ragdoll/Tiel-Coder-35B-A3B-MLX-oQ6e-MTP",
            "88625754ac91b542280a5602239ce6b2166366f0",
            "0ced87b0462269a98bd393a808e1c9c02ace7054801c0e2745dd9dd9a4077915",
        )
        | (
            "peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-MLX-oQ6e-MTP",
            "a443d4e30fd5228942cb7695f916f4b14a88fae9",
            "590e87c9c3fbbaa370c8dddbcc22611f00bbc78019d28e3192f180841c030527",
        ) => Some(digest),
        _ => None,
    }
}

/// Decide whether the sidecar's norm tensors need the `+1.0` raw-HF-delta lift.
///
/// The decision is per-sidecar, not per-tensor: all norms come from one export
/// path, so either every norm is a raw delta or every norm is a shifted
/// multiplier. Raw deltas are not uniformly small — Qwen 3.6's raw
/// `q_norm`/`k_norm`/`mtp.norm` deltas have `mean_abs` between 0.21 and 1.27
/// while its raw input-layernorm sits at 0.08 — so a single sub-threshold norm
/// marks the entire sidecar raw. Deciding per tensor instead leaves the sidecar
/// in a silently mixed state that collapses draft acceptance to zero.
fn mtp_norms_need_shift(layout: MtpNormLayout, mean_abs_values: &[Option<f32>]) -> bool {
    match layout {
        MtpNormLayout::RawHfDelta => true,
        MtpNormLayout::MlxMultiplier => false,
        MtpNormLayout::Auto => mean_abs_values
            .iter()
            .flatten()
            .any(|m| *m < SANITIZED_NORM_MIN_MEAN_ABS),
    }
}

/// Apply the `+1.0` HF-delta → MLX-multiplier conversion, preserving dtype.
fn shift_mtp_norm(w: MlxArray) -> MlxArray {
    let one = MlxArray::from_f32(1.0_f32);
    let corrected = add(&astype(&w, MlxDtype::Float32, None), &one, None);
    astype(&corrected, w.dtype(), None)
}

/// The first (sorted) tensor of an MTP layer other than `mtp.layers.0`.
fn extra_mtp_layer_tensor(name_map: &HashMap<String, MlxArray>) -> Option<String> {
    name_map
        .keys()
        .filter(|name| {
            name.strip_prefix("mtp.layers.")
                .and_then(|rest| rest.split_once('.'))
                .is_some_and(|(index, _)| index != "0")
        })
        .min()
        .cloned()
}

/// Try to load MTP weights from `mtp.*` keys in `name_map`.
///
/// Returns `None` when no MTP keys are found, allowing graceful fallback to
/// n-gram speculative decoding.
fn load_mtp(
    name_map: &mut HashMap<String, MlxArray>,
    lm_head: &QuantizedWeight,
    max_depth: usize,
    draft_sampling: MlxSamplingParams,
    sidecar_bits: Option<i32>,
    draft_lm_head_spec: Option<DraftLmHeadSpec>,
    norm_layout: MtpNormLayout,
) -> Option<MtpWeights> {
    if max_depth == 0 {
        return None;
    }
    // This head applies `mtp.layers.0` recurrently at every draft depth. A
    // multi-layer MTP pack (one layer per depth) would load and silently
    // reuse layer 0 for later depths, collapsing acceptance, so decline MTP
    // rather than run the wrong layers.
    if let Some(tensor) = extra_mtp_layer_tensor(name_map) {
        tracing::warn!(
            target: "ax_mlx::weights",
            tensor = tensor.as_str(),
            "multi-layer MTP heads are not supported; MTP is disabled for this pack"
        );
        return None;
    }

    let bits = sidecar_bits; // propagated to all mtp_take_weight calls

    // Global norms and FC projection (required).
    let pre_fc_norm_embedding = mtp_take_plain(name_map, "mtp.pre_fc_norm_embedding.weight")?;
    let pre_fc_norm_hidden = mtp_take_plain(name_map, "mtp.pre_fc_norm_hidden.weight")?;
    let mtp_norm = mtp_take_plain(name_map, "mtp.norm.weight")?;
    let fc = mtp_take_weight(name_map, "mtp.fc", bits)?;

    // Layer-0 weights (the single transformer layer applied recurrently).
    let p = "mtp.layers.0";
    let attn_norm = mtp_take_plain(name_map, &format!("{p}.input_layernorm.weight"))?;
    let ffn_norm = mtp_take_plain(name_map, &format!("{p}.post_attention_layernorm.weight"))?;
    let q_norm = mtp_take_plain(name_map, &format!("{p}.self_attn.q_norm.weight"));
    let k_norm = mtp_take_plain(name_map, &format!("{p}.self_attn.k_norm.weight"));
    let q_proj = mtp_take_weight(name_map, &format!("{p}.self_attn.q_proj"), bits)?;
    let k_proj = mtp_take_weight(name_map, &format!("{p}.self_attn.k_proj"), bits)?;
    let v_proj = mtp_take_weight(name_map, &format!("{p}.self_attn.v_proj"), bits)?;
    let o_proj = mtp_take_weight(name_map, &format!("{p}.self_attn.o_proj"), bits)?;
    let router_proj = mtp_take_weight(
        name_map,
        &format!("{p}.mlp.gate"),
        mtp_router_bits_hint(bits),
    );
    let shared_expert_gate =
        mtp_take_weight(name_map, &format!("{p}.mlp.shared_expert_gate"), bits);
    let shared_gate_proj =
        mtp_take_weight(name_map, &format!("{p}.mlp.shared_expert.gate_proj"), bits);
    let shared_up_proj = mtp_take_weight(name_map, &format!("{p}.mlp.shared_expert.up_proj"), bits);
    let shared_down_proj =
        mtp_take_weight(name_map, &format!("{p}.mlp.shared_expert.down_proj"), bits);
    // Routed-expert layouts (prefer split, fall back to MLX fused packing):
    //   1) mlp.{gate,up,down}_proj stacked experts (legacy / HF-style)
    //   2) mlp.experts.gate_up_proj + mlp.experts.down_proj (Qwen3.5/3.6 MoE
    //      A3B sidecars from axquant; matches main-model FfnGateUpExpsPacked)
    //   3) mlp.experts.{N}.{gate,up,down}_proj (HF per-expert Qwen3.5 MoE)
    let mut gate_exps = mtp_take_weight(name_map, &format!("{p}.mlp.gate_proj"), bits);
    let mut up_exps = mtp_take_weight(name_map, &format!("{p}.mlp.up_proj"), bits);
    let mut down_exps = mtp_take_weight(name_map, &format!("{p}.mlp.down_proj"), bits)
        .or_else(|| mtp_take_weight(name_map, &format!("{p}.mlp.experts.down_proj"), bits));
    let mut gate_up_exps_packed = if gate_exps.is_none() && up_exps.is_none() {
        mtp_take_weight(name_map, &format!("{p}.mlp.experts.gate_up_proj"), bits)
    } else {
        None
    };
    let has_moe_ffn = router_proj.is_some();
    if has_moe_ffn {
        let packed_complete = down_exps.is_some()
            && (gate_up_exps_packed.is_some() || (gate_exps.is_some() && up_exps.is_some()));
        if !packed_complete {
            let expected_experts = router_proj
                .as_ref()
                .and_then(|router| router.weight.shape().first().copied())
                .map(|dim| dim as usize);
            if let Some((packed, down)) =
                mtp_take_per_expert_qwen_moe(name_map, &format!("{p}.mlp"), bits, expected_experts)
            {
                gate_up_exps_packed = Some(packed);
                down_exps = Some(down);
                gate_exps = None;
                up_exps = None;
            }
        }
    }
    let (gate_proj, up_proj, down_proj, gate_exps, up_exps, down_exps) = if has_moe_ffn {
        (None, None, None, gate_exps, up_exps, down_exps)
    } else {
        (gate_exps, up_exps, down_exps, None, None, None)
    };
    let moe_experts_complete = down_exps.is_some()
        && (gate_up_exps_packed.is_some() || (gate_exps.is_some() && up_exps.is_some()));
    if has_moe_ffn
        && (!moe_experts_complete
            || shared_gate_proj.is_none()
            || shared_up_proj.is_none()
            || shared_down_proj.is_none())
    {
        return None;
    }
    if !has_moe_ffn && (gate_proj.is_none() || up_proj.is_none() || down_proj.is_none()) {
        return None;
    }

    // Convert unshifted MTP norm weights produced by sidecars that omitted the
    // `+1.0` HF-delta → MLX-multiplier transform. Raw HF delta norms cause all
    // MTP activations to collapse to near-zero, which makes every draft token
    // the same garbage token (typically `!`). The shift decision is made once
    // for the whole sidecar — from the declared `mtp_norm_layout` when present,
    // otherwise from the norms' combined mean_abs statistics — and then applied
    // to every norm, matching what `prepare_mtp_sidecar.py` produces.
    // Must run before `ffn_layer` is built so that `attn_norm`/`ffn_norm` clones
    // inside `ffn_layer` also receive the corrected values.
    let mean_abs_values: Vec<Option<f32>> = [
        Some(&pre_fc_norm_embedding),
        Some(&pre_fc_norm_hidden),
        Some(&mtp_norm),
        Some(&attn_norm),
        Some(&ffn_norm),
        q_norm.as_ref(),
        k_norm.as_ref(),
    ]
    .into_iter()
    .flatten()
    .map(norm_mean_abs)
    .collect();
    let shift_norms = mtp_norms_need_shift(norm_layout, &mean_abs_values);
    let (pre_fc_norm_embedding, pre_fc_norm_hidden, mtp_norm, attn_norm, ffn_norm, q_norm, k_norm) =
        if shift_norms {
            if norm_layout == MtpNormLayout::Auto {
                tracing::warn!(
                    target: "ax_mlx::weights",
                    "MTP sidecar norms detected as raw HF deltas; applying the +1.0 shift to all \
                     norm tensors. Declare `mtp_norm_layout` in mtplx_runtime.json or regenerate \
                     the sidecar with scripts/prepare_mtp_sidecar.py to make this explicit."
                );
                eprintln!(
                    "[ax_mlx::weights] MTP sidecar norms auto-corrected (+1.0 shift applied to all \
                 norm tensors). Declare `mtp_norm_layout` in mtplx_runtime.json or regenerate \
                 the sidecar with scripts/prepare_mtp_sidecar.py to make this explicit."
                );
            }
            (
                shift_mtp_norm(pre_fc_norm_embedding),
                shift_mtp_norm(pre_fc_norm_hidden),
                shift_mtp_norm(mtp_norm),
                shift_mtp_norm(attn_norm),
                shift_mtp_norm(ffn_norm),
                q_norm.map(shift_mtp_norm),
                k_norm.map(shift_mtp_norm),
            )
        } else {
            (
                pre_fc_norm_embedding,
                pre_fc_norm_hidden,
                mtp_norm,
                attn_norm,
                ffn_norm,
                q_norm,
                k_norm,
            )
        };

    let ffn_layer = LayerWeights {
        attn_norm: attn_norm.clone(),
        attn_post_norm: None,
        q_norm: None,
        k_norm: None,
        q_proj: None,
        k_proj: None,
        v_proj: None,
        qkv_packed: None,
        attn_out_gate: None,
        o_proj: None,
        linear_attn: None,
        glm_mla_attn: None,
        deepseek_v4: None,
        ffn_norm: ffn_norm.clone(),
        ffn_post_norm: None,
        gate_proj,
        up_proj,
        gate_up_packed: None,
        down_proj,
        ffn_norm2: None,
        ffn_post_norm1: None,
        ffn_post_norm2: None,
        router_proj,
        router_correction_bias: None,
        router_scale: None,
        router_combined_scale: None,
        router_expert_scale: None,
        layer_scalar: None,
        per_layer_gate: None,
        per_layer_proj_w: None,
        per_layer_post_norm: None,
        shared_expert_gate,
        shared_gate_up_proj: None,
        shared_gate_proj,
        shared_up_proj,
        shared_down_proj,
        gate_up_exps_packed,
        gate_exps,
        up_exps,
        down_exps,
        attn_sink: None,
        unlimited_ocr2: None,
        rotation_smoothing_inverse: None,
        expert_stream: None,
    };

    // Infer n_heads, n_kv_heads, head_dim from projection weight shapes.
    //
    // Qwen3-next-MTP attention (Qwen3NextAttention) produces queries AND a gating
    // signal from a single q_proj: output = n_heads * head_dim * 2 (first half =
    // queries, second half = gate applied after attention with a sigmoid).
    // So q_rows = n_heads * head_dim * 2 → n_heads = q_rows / (head_dim * 2).
    //
    // head_dim is inferred from q_norm weight shape when available (most reliable),
    // otherwise probed from candidate values.
    let q_shape = q_proj.weight.shape();
    let k_shape = k_proj.weight.shape();
    let q_rows = q_shape.first().copied()? as usize;
    let k_rows = k_shape.first().copied()? as usize;
    // q_norm weight is a 1-D array of size [head_dim].
    let head_dim = q_norm
        .as_ref()
        .and_then(|qn| qn.shape().first().copied())
        .map(|d| d as usize)
        // A zero-length q_norm would make the divisions below divide by zero;
        // treat it as absent and probe instead.
        .filter(|d| *d > 0)
        .or_else(|| {
            // Fallback: probe common head_dims assuming q_rows = n_heads * head_dim * 2.
            [256usize, 128, 64, 96]
                .iter()
                .copied()
                .find(|&d| (q_rows / 2).is_multiple_of(d))
        })?;
    // q_proj rows = n_heads * head_dim * 2 (queries + gate).
    let n_heads = q_rows / (head_dim * 2);
    let n_kv_heads = k_rows / head_dim;

    Some(MtpWeights {
        fc,
        mtp_norm,
        draft_lm_head: draft_lm_head_spec
            .or_else(|| {
                // A dense bf16 head costs a full-weight read per draft step
                // (2.54 GB on Qwen3.8-27B - the dominant term of the 6bit-MTP
                // draft wall). Default a 3-bit gs64 draft head for dense
                // targets (width via AX_MLX_MTP_DENSE_HEAD_DRAFT_BITS): draft
                // logits only propose (verify decides on the target head), and
                // 3-bit argmax tracks bf16 closely (measured +1.7% flappy /
                // +1.6% long_code / +1.8% python_modules_long vs 4-bit with
                // accepted tokens per cycle and greedy identity unchanged),
                // unlike the 2-bit decode overlay whose acceptance collapse
                // tripped the MTP bypass gate in the 2026-08-19 M5 A/B.
                // A quantized head wider than the draft width (the 8-bit
                // head of the 27B MXFP4 pack) gets the same treatment; see
                // `mtp_quantized_head_draft_enabled`.
                let head_shape = lm_head.weight.shape();
                let input_dim = head_shape.last().copied().unwrap_or(0);
                let logical_input_dim = match &lm_head.scales {
                    None => input_dim,
                    Some(scales) => {
                        // Packed uint32 columns and per-group scales must agree
                        // on the logical width; a head whose recorded bits or
                        // group size are only defaults fails this and keeps
                        // drafting on itself.
                        let from_packed = input_dim.saturating_mul(32) / lm_head.bits.max(1);
                        let from_scales = scales
                            .shape()
                            .last()
                            .copied()
                            .unwrap_or(0)
                            .saturating_mul(lm_head.group_size);
                        if from_packed == from_scales {
                            from_packed
                        } else {
                            0
                        }
                    }
                };
                default_draft_lm_head_bits(
                    lm_head.scales.is_some().then_some(lm_head.bits),
                    logical_input_dim,
                    head_shape.len() == 2,
                    crate::fastpath::mtp_dense_head_draft_q4_enabled(),
                    crate::fastpath::mtp_quantized_head_draft_enabled(),
                    crate::fastpath::mtp_dense_head_draft_bits(),
                )
                .and_then(|bits| valid_draft_lm_head_spec(bits, 64))
            })
            .and_then(|spec| build_draft_lm_head(lm_head, spec)),
        pre_fc_norm_embedding,
        pre_fc_norm_hidden,
        attn_norm,
        ffn_norm,
        q_norm,
        k_norm,
        q_proj,
        k_proj,
        v_proj,
        o_proj,
        ffn_layer,
        n_heads,
        n_kv_heads,
        head_dim,
        max_depth,
        draft_sampling,
    })
}

/// Detect a sibling `model.rotated.safetensors` and, when the runtime is in
/// `WeightRotationMode::Apply`, replace each layer's `gate_proj` / `up_proj`
/// with the rotated f32 version produced offline by
/// `scripts/quantize_rotated_weights.py --apply`. Fail-closed: if Apply mode
/// is selected but the rotated checkpoint is missing / incomplete / not
/// applicable, return an error rather than silently running with broken math.
/// The activation-side rotation (`maybe_apply_rotation_identity`) is an
/// identity for inner dims that are not a power of two, so a rotated weight
/// on such a dim would compute `x @ (W R)^T` with no matching `x R`. Fail
/// closed instead of silently transforming every FFN output.
fn require_rotation_eligible_dim(key: &str, inner_dim: i64) -> Result<(), WeightLoadError> {
    let eligible = usize::try_from(inner_dim).is_ok_and(|dim| dim >= 2 && dim.is_power_of_two());
    if eligible {
        return Ok(());
    }
    Err(WeightLoadError::RotatedCheckpointInvalid(format!(
        "{key}: inner dim {inner_dim} is not a power of two, so the activation-side rotation cannot be applied; rotation is unsupported for this model"
    )))
}

fn apply_rotated_checkpoint(
    model: &mut ModelWeights,
    artifacts: &NativeModelArtifacts,
) -> Result<(), WeightLoadError> {
    use crate::weight_rotation::{WeightRotationMode, weight_rotation_mode};
    if weight_rotation_mode() != WeightRotationMode::Apply {
        return Ok(());
    }
    let rotated_path = artifacts.root_dir().join("model.rotated.safetensors");
    if !rotated_path.is_file() {
        return Err(WeightLoadError::RotatedCheckpointInvalid(format!(
            "AX_MLX_EXPERIMENTAL_WEIGHT_ROTATION=apply requires {} (run scripts/quantize_rotated_weights.py --apply first)",
            rotated_path.display()
        )));
    }
    let rotated = load_safetensors(&rotated_path, None).map_err(|e| {
        WeightLoadError::RotatedCheckpointInvalid(format!("{}: {}", rotated_path.display(), e))
    })?;
    if rotated.is_empty() {
        return Err(WeightLoadError::RotatedCheckpointInvalid(format!(
            "{} is empty",
            rotated_path.display()
        )));
    }

    let mut replaced = 0usize;
    let mut smoothing_loaded = 0usize;
    let mut missing_layers: Vec<usize> = Vec::new();
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        // Per-layer AWQ-lite smoothing vector, if the offline tool produced
        // one. Stored as `ax_smoothing.layers.{idx}` of shape [hidden_size]
        // holding 1/s already (so the forward path multiplies, not divides).
        let smoothing_key = format!("ax_smoothing.layers.{}", layer_idx);
        if let Some(smoothing) = rotated.get(&smoothing_key) {
            layer.rotation_smoothing_inverse = Some(smoothing.clone());
            smoothing_loaded += 1;
        }
        for (suffix, slot) in [
            ("gate_proj", &mut layer.gate_proj),
            ("up_proj", &mut layer.up_proj),
        ] {
            let Some(target) = slot.as_mut() else {
                continue;
            };
            // Standard MLX-community Qwen naming. Other families would need
            // alternative key probes added here as P2a expands beyond Qwen.
            let key = format!(
                "language_model.model.layers.{}.mlp.{}.weight",
                layer_idx, suffix
            );
            let Some(rotated_w) = rotated.get(&key) else {
                // `target` (from `slot.as_mut()` above) is already `Some`,
                // so this layer is rotation-eligible regardless of whether
                // its gate/up got packed into `gate_up_packed` — track every
                // eligible-but-missing layer, not just the unpacked case,
                // or a partial checkpoint silently corrupts the packed
                // (i.e. the common dense-FFN) layers instead of failing.
                missing_layers.push(layer_idx);
                continue;
            };
            // Rotated tensors are EITHER stored as f32 (P2a baseline) or
            // re-quantized as u32-packed plus sibling .scales / .biases (P2b).
            // Detect by weight dtype: u32 => quantized path; anything else
            // => plain f32 path with cast to bf16.
            let stem = format!("language_model.model.layers.{}.mlp.{}", layer_idx, suffix);
            let scales_key = format!("{stem}.scales");
            let biases_key = format!("{stem}.biases");
            if rotated_w.dtype() == MlxDtype::Uint32 {
                let scales = rotated.get(&scales_key).ok_or_else(|| {
                    WeightLoadError::RotatedCheckpointInvalid(format!(
                        "missing {scales_key} for u32-packed rotated weight"
                    ))
                })?;
                let biases = rotated.get(&biases_key).ok_or_else(|| {
                    WeightLoadError::RotatedCheckpointInvalid(format!(
                        "missing {biases_key} for u32-packed rotated weight"
                    ))
                })?;
                // Infer bits from packed shape vs logical dim. For u32 packing
                // with `bits` bits per element: packed_inner = logical_inner * bits / 32.
                // logical_inner is the dim the activation rotation acts on; we
                // know the original weight's logical inner was rotation_dim,
                // which equals `original.weight` last-axis * 8 (4-bit packed)
                // or equivalent. Compute from this checkpoint's shape directly.
                let packed_shape = rotated_w.shape();
                let scales_shape = scales.shape();
                // logical_inner = group_size * groups_per_row, with groups_per_row
                // = scales last axis. Hardcoded group_size 64 (matches script).
                let groups_per_row = *scales_shape.last().unwrap_or(&0) as i64;
                let logical_inner = groups_per_row * 64;
                let packed_inner = *packed_shape.last().unwrap_or(&0) as i64;
                if logical_inner <= 0 || packed_inner <= 0 {
                    return Err(WeightLoadError::RotatedCheckpointInvalid(format!(
                        "{key}: cannot infer bits from shapes packed={packed_shape:?} scales={scales_shape:?}"
                    )));
                }
                let bits_calc = packed_inner * 32 / logical_inner;
                if !(2..=8).contains(&bits_calc) {
                    return Err(WeightLoadError::RotatedCheckpointInvalid(format!(
                        "{key}: inferred bits={bits_calc} outside 2..=8"
                    )));
                }
                require_rotation_eligible_dim(&key, logical_inner)?;
                target.weight = rotated_w.clone();
                target.invalidate_weight_t_view();
                target.scales = Some(scales.clone());
                target.biases = Some(biases.clone());
                target.bits = bits_calc as i32;
                target.group_size = 64;
                // The rotated tensors are affine-packed; a leftover mxfp4 /
                // mxfp8 mode would read them as microscaled data.
                target.mode = "affine".to_string();
            } else {
                // f32 path: cast to bf16, drop scales/biases, forward picks
                // the plain matmul branch.
                let inner = i64::from(*rotated_w.shape().last().unwrap_or(&0));
                require_rotation_eligible_dim(&key, inner)?;
                let cast = astype(rotated_w, MlxDtype::Bfloat16, None);
                target.weight = cast;
                target.invalidate_weight_t_view();
                target.scales = None;
                target.biases = None;
            }
            replaced += 1;
        }
        // A packed layer keeps its FFN in `gate_up_packed` with no per-suffix
        // slots, so the probe loop above never touches it: it would keep its
        // original un-rotated weights while Apply mode rotates its activation
        // input. Its rotated tensors arrive through the same unpacked
        // gate_proj/up_proj keys (filling the slots), so flag it as missing
        // only when neither slot was filled this pass.
        if layer.gate_up_packed.is_some() && layer.gate_proj.is_none() && layer.up_proj.is_none() {
            missing_layers.push(layer_idx);
            continue;
        }
        if layer.gate_up_packed.is_some()
            && let (Some(gate), Some(up)) = (&layer.gate_proj, &layer.up_proj)
        {
            layer.gate_up_packed = Some(pack_dense_ffn_gate_up_projection(gate, up)?);
        }
    }

    if replaced == 0 {
        return Err(WeightLoadError::RotatedCheckpointInvalid(format!(
            "{} contained 0 matching tensors for this model (key format mismatch?)",
            rotated_path.display()
        )));
    }
    // Apply mode rotates every eligible layer's activations unconditionally
    // (`maybe_apply_rotation_identity` in model/shared/mlp.rs has no
    // per-layer knowledge of checkpoint completeness): a layer whose weight
    // was NOT found above still gets `x @ R` applied to its input while
    // keeping its original, un-rotated `W`, producing `(x @ R) @ W^T`
    // instead of `x @ W^T` — not merely unrotated, but an actively wrong
    // orthogonal transform baked into that layer's output. A partial
    // checkpoint (e.g. `--max-tensors N` from a first-run validation pass)
    // must fail closed here rather than silently corrupting those layers.
    if !missing_layers.is_empty() {
        return Err(WeightLoadError::RotatedCheckpointInvalid(format!(
            "{} is missing rotated gate/up projections for layers {:?}; Apply mode requires \
             every eligible layer to be present, or activation-side rotation will be applied \
             against un-rotated weights for those layers",
            rotated_path.display(),
            missing_layers
        )));
    }

    tracing::info!(
        target: "ax_mlx::weight_rotation",
        replaced_tensor_count = replaced,
        smoothing_loaded = smoothing_loaded,
        rotated_checkpoint = %rotated_path.display(),
        "loaded rotated checkpoint"
    );
    eprintln!(
        "[ax_mlx::weight_rotation apply] loaded {}: {} tensors replaced, {} layers with smoothing",
        rotated_path.display(),
        replaced,
        smoothing_loaded,
    );
    Ok(())
}

/// Apply the `hf_to_mlx` weight transforms in place on a freshly loaded
/// safetensors `name_map`.
///
/// Raw HuggingFace checkpoints store ordinary RMSNorm weights as zero-centered
/// deltas (the "+1.0" is folded into the model's runtime forward pass). MLX
/// expects the weight to already be the multiplier. We add 1.0 only to the
/// RMSNorm roles that match mlx_lm's sanitize convention. Linear-attention gated
/// norms are excluded because Qwen3-Next consumes those trained scales directly.
///
/// HF also stores conv1d projection weights with axes (out, in, kernel)
/// while MLX expects (out, kernel, in). The `transpose(_, [0, 2, 1])` swap
/// brings them into MLX layout.
///
/// The companion `ensure_conv1d_mlx_layout` check downstream remains as the
/// safety net for the `WeightSanitize::None` path where a manifest mis-declares
/// raw HF conv1d layout.
/// Cast stray F32 floating tensors to BF16 for quantized qwen3_5-class packs.
///
/// The runtime's qwen3_5 graphs are tuned for the mlx-community layout where
/// every non-quantized tensor (norms, quantization scales/biases, embeddings)
/// is BF16. Some AXQ packs (Holo3 35B 6bit) store them in F32, which promotes
/// the entire activation stream to f32: M5 Max measurements were ~25% slower
/// at p2048 prefill and ~5% slower at decode than its BF16 sibling (Ornith
/// 6bit, same 35B-A3B graph). Quantized integer payloads are untouched — this
/// is a dtype normalization, not a requant. Dense F32 checkpoints must remain
/// F32. Kill switch: `AX_MLX_F32_PACK_BF16_NORMALIZE=0`.
/// Cast every BF16 tensor still in `name_map` to the selected activation
/// dtype when `AX_MLX_ACTIVATION_DTYPE` resolves to fp16 (see
/// `fastpath::activation_dtype`). Runs after [`normalize_f32_pack_to_bf16`]
/// so F32-shipped sidecars take the same path, and again after the MTP
/// sidecar is merged so the draft head matches the trunk. Quantized integer
/// payloads and MXFP e8m0 scales are not floating tensors and stay as-is;
/// per-layer `a_log` / `dt_bias` are re-promoted to F32 by the
/// linear-attention loader regardless of this pass.
fn normalize_activation_dtype(model_family: &str, name_map: &mut HashMap<String, MlxArray>) {
    if !crate::fastpath::activation_dtype_policy_applies(model_family) {
        return;
    }
    let target = crate::fastpath::activation_dtype();
    if target != MlxDtype::Float16 {
        return;
    }
    let mut casted = 0usize;
    for tensor in name_map.values_mut() {
        if tensor.dtype() == MlxDtype::Bfloat16 {
            *tensor = astype(tensor, target, None);
            casted += 1;
        }
    }
    if casted > 0 {
        tracing::info!(
            target: "ax_mlx::weights",
            casted,
            "cast BF16 pack tensors to Float16 (AX_MLX_ACTIVATION_DTYPE)"
        );
    }
}

fn normalize_f32_pack_to_bf16(
    model_family: &str,
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) {
    let is_runtime_quantized = specs.iter().any(|spec| spec.quantization.is_some());
    if !matches!(
        model_family.to_ascii_lowercase().as_str(),
        "qwen3_5" | "qwen3_next"
    ) || !is_runtime_quantized
        || !crate::fastpath::f32_pack_bf16_normalize_enabled()
    {
        return;
    }
    let mut casted = 0usize;
    for tensor in name_map.values_mut() {
        if tensor.dtype() == MlxDtype::Float32 {
            *tensor = astype(tensor, MlxDtype::Bfloat16, None);
            casted += 1;
        }
    }
    if casted > 0 {
        tracing::info!(
            target: "ax_mlx::weights",
            casted,
            "normalized F32 pack tensors to BF16 (AX_MLX_F32_PACK_BF16_NORMALIZE=0 restores)"
        );
    }
}

fn apply_hf_sanitize_transforms(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    swap_conv1d: bool,
    lift_norms: bool,
    lift_final_norm: bool,
) {
    let one = MlxArray::from_f32_slice(&[1.0_f32]);
    for spec in specs {
        if !name_map.contains_key(&spec.name) {
            continue;
        }
        let transformed = match spec.role {
            // `HfLayerNormsOnly` (Muse Glimmer): the final `model.norm` is a
            // plain gain in the checkpoint and must not be lifted.
            NativeTensorRole::FinalNorm if !lift_final_norm => None,
            role if lift_norms && is_hf_rmsnorm_lift_role(role) => {
                let tensor = name_map.get(&spec.name).expect("checked via contains_key");
                // MLX promotes (bf16/f16 + f32) to f32, which would silently
                // change the stored dtype of the norm weight. Cast back to the
                // original dtype so downstream consumers see the same shape
                // and dtype they would have for an already-sanitized
                // mlx-community weight.
                let original_dtype = tensor.dtype();
                Some(astype(&add(tensor, &one, None), original_dtype, None))
            }
            NativeTensorRole::LinearAttentionConv1d if swap_conv1d => {
                let tensor = name_map.get(&spec.name).expect("checked via contains_key");
                // `transpose` returns a stride-only view; consumers that read
                // the raw buffer (e.g. the conv1d kernel) need a contiguous
                // layout, so materialize here.
                Some(contiguous(&transpose(tensor, &[0, 2, 1], None), None))
            }
            _ => None,
        };
        if let Some(new_tensor) = transformed {
            name_map.insert(spec.name.clone(), new_tensor);
        }
    }
    // Force evaluation so subsequent inspection (e.g.
    // ensure_sanitized_linear_attention_norm) sees materialised values rather
    // than the lazy MLX op graph.
    let refs: Vec<&MlxArray> = name_map.values().collect();
    eval(&refs);
}

fn is_hf_rmsnorm_lift_role(role: NativeTensorRole) -> bool {
    matches!(
        role,
        NativeTensorRole::AttentionNorm
            | NativeTensorRole::AttentionPostNorm
            | NativeTensorRole::AttentionQNorm
            | NativeTensorRole::AttentionKNorm
            | NativeTensorRole::AttentionQaNorm
            | NativeTensorRole::AttentionKvANorm
            | NativeTensorRole::FfnNorm
            | NativeTensorRole::FfnNorm2
            | NativeTensorRole::FfnPostNorm
            | NativeTensorRole::FfnPostNorm1
            | NativeTensorRole::FfnPostNorm2
            | NativeTensorRole::PerLayerProjectionNorm
            | NativeTensorRole::PerLayerInputPostNorm
            | NativeTensorRole::DiffusionSelfConditionPreNorm
            | NativeTensorRole::FinalNorm
    )
}

/// Lower bound on `mean_abs` of a sanitized RMSNorm weight (post `+1.0` lift).
///
/// mlx_lm-sanitized norms cluster tightly around `1.0` (typically `1.0 ± 0.1`);
/// the raw HF zero-centred-delta form clusters around `0.0` (typically `< 0.05`).
/// `0.15` is comfortably between both modes — well above the deltas yet far
/// below any plausible sanitized weight, so it doubles as the auto-detect
/// trigger and the post-load fail-closed assertion.
const SANITIZED_NORM_MIN_MEAN_ABS: f32 = 0.15;

/// Compute mean_abs of a norm tensor as f32, or `None` if the sample is too
/// small to draw a conclusion. Shared by load-time auto-detection and the
/// post-sanitize verification.
fn norm_mean_abs(norm: &MlxArray) -> Option<f32> {
    let f32_norm = astype(norm, MlxDtype::Float32, None);
    eval(&[&f32_norm]);
    let data = f32_norm.data_f32();
    if data.len() < 8 {
        return None;
    }
    Some(data.iter().map(|v| v.abs()).sum::<f32>() / data.len() as f32)
}

fn folded_weight_sanitize_unsupported() -> WeightLoadError {
    WeightLoadError::UnsanitizedWeights(
        "weight_sanitize \"folded\" is accepted only for model_family \"qwen4_exp\"".to_string(),
    )
}

/// When the manifest sets `weight_sanitize=None`, peek at the lowest-indexed
/// block-level RMSNorm tensor (and, for hybrid models, the conv1d layout) to
/// decide whether the weights on disk are actually pre-sanitized.
///
/// Returns the sanitize mode to apply:
/// - `None`: weights look sanitized (ordinary norm baseline near 1.0, conv1d in MLX layout)
/// - `HfNormOnly`: ordinary norm needs +1.0 but conv1d is already MLX layout (mlx-community
///   quantized hybrid models: Qwen3-Coder-Next-4bit, Qwen3.5-9B-4bit, …) or the model
///   has no conv1d at all (raw HF Gemma checkpoints)
/// - `HfToMlx`: ordinary norm and conv1d are raw HF (rare for distributed mlx checkpoints)
/// - `HfConvOnly`: raw Nemotron-H conv1d needs an axis swap, while its norm gains stay unchanged
///
/// The norm sample is restricted to block-level roles (`AttentionNorm` /
/// `FfnNorm` / `FinalNorm`): per-layer norms exist in every supported dense
/// and hybrid family, so raw zero-centered HF deltas (mean_abs near 0) are
/// detected uniformly. Family-specific adapter norms (MLA q/kv layernorms,
/// per-layer projection norms, gated linear-attention scales) are excluded —
/// several of those legitimately cluster near zero even in fully sanitized
/// checkpoints, so sampling them would false-positive.
///
/// The +1.0 norm lift only exists for two checkpoint conventions: hybrid
/// linear-attention families (mlx-community quantized hybrids ship raw norms
/// on disk) and Gemma families (HF stores zero-centered gamma deltas). For
/// every other dense family (Qwen, Llama, Mistral, …) HF and MLX store the
/// same trained RMSNorm weights, which legitimately cluster near zero — a
/// small mean_abs there carries no signal, so the probe is skipped entirely
/// rather than risking a false-positive double lift.
///
/// The conv1d layout check only applies to hybrid linear-attention models:
/// dense manifests carry no `LinearAttentionConv1d` specs, so the probe is
/// structurally a no-op for them.
fn auto_detect_weight_sanitize(
    model_family: &str,
    specs: &[NativeTensorSpec],
    name_map: &HashMap<String, MlxArray>,
) -> WeightSanitize {
    // EmbeddingGemma 2 stores multiplicative gains, not Gemma gamma deltas.
    if model_family == "embedding_gemma2" {
        return WeightSanitize::None;
    }
    let has_linear_attention = specs
        .iter()
        .any(|s| matches!(s.role, NativeTensorRole::LinearAttentionConv1d));
    if !has_linear_attention && !model_family.contains("gemma") {
        return WeightSanitize::None;
    }
    // Sample the lowest-indexed block-level RMSNorm rather than adapter norms:
    // Qwen3-Next's linear_attn.norm is a gated scale consumed raw by mlx_lm,
    // and MLA q/kv adapter norms legitimately have small mean_abs — both can
    // sit near zero in fully sanitized checkpoints.
    let norm_spec = specs
        .iter()
        .filter(|s| {
            matches!(
                s.role,
                NativeTensorRole::AttentionNorm
                    | NativeTensorRole::FfnNorm
                    | NativeTensorRole::FinalNorm
            )
        })
        .min_by_key(|s| s.layer_index.unwrap_or(u32::MAX));
    let Some(norm_spec) = norm_spec else {
        return WeightSanitize::None;
    };
    let Some(norm) = name_map.get(&norm_spec.name) else {
        return WeightSanitize::None;
    };
    let Some(mean_abs) = norm_mean_abs(norm) else {
        return WeightSanitize::None;
    };
    let norm_needs_sanitize = mean_abs < SANITIZED_NORM_MIN_MEAN_ABS;

    let sample_layer = norm_spec.layer_index;
    let conv1d_spec = specs
        .iter()
        .find(|s| {
            matches!(s.role, NativeTensorRole::LinearAttentionConv1d)
                && s.layer_index == sample_layer
        })
        .or_else(|| {
            specs
                .iter()
                .filter(|s| matches!(s.role, NativeTensorRole::LinearAttentionConv1d))
                .min_by_key(|s| s.layer_index.unwrap_or(u32::MAX))
        });
    let conv1d_needs_swap = conv1d_spec
        .and_then(|spec| name_map.get(&spec.name))
        .map(|conv1d| {
            let shape = conv1d.shape();
            // HF layout: [conv_dim, in=1, kernel]. MLX layout: [conv_dim, kernel, in=1].
            // Detect HF by `shape[1] == 1 && shape[2] != 1` to avoid the
            // ambiguous all-ones edge case (a 1x1 conv has shape [_, 1, 1]).
            shape.len() == 3 && shape[1] == 1 && shape[2] != 1
        })
        .unwrap_or(false);

    let chosen = match (norm_needs_sanitize, conv1d_needs_swap) {
        (false, false) => WeightSanitize::None,
        (true, false) => WeightSanitize::HfNormOnly,
        (true, true) => WeightSanitize::HfToMlx,
        // Raw Nemotron-H stores multiplicative norms and HF convolution axes.
        // Other families keep the partial-checkpoint failure below.
        (false, true) if model_family == "nemotron_h" => WeightSanitize::HfConvOnly,
        // Elsewhere, a partially transformed checkpoint should not be silently
        // patched — let `ensure_conv1d_mlx_layout` fire with its diagnostic.
        (false, true) => WeightSanitize::None,
    };

    if !matches!(chosen, WeightSanitize::None) {
        tracing::warn!(
            target: "ax_mlx::weights",
            mean_abs = mean_abs,
            conv1d_needs_swap = conv1d_needs_swap,
            sanitize = ?chosen,
            "manifest weight_sanitize=None but on-disk weights look unsanitized; \
             applying {chosen:?}. Set weight_sanitize explicitly in model-manifest.json to silence \
             this warning."
        );
        eprintln!(
            "[ax_mlx::weights] auto-detected unsanitized weights \
             (norm mean_abs={mean_abs:.6}, conv1d_hf_layout={conv1d_needs_swap}); \
             applying {chosen:?} sanitize transform. Set weight_sanitize in \
             model-manifest.json to silence this warning."
        );
    }

    chosen
}

/// Resolve the sanitize transform to apply for a loaded `name_map`.
///
/// An explicit manifest `weight_sanitize` always wins; when it conflicts with
/// what the on-disk weights look like (e.g. manifest declares `HfNormOnly`
/// but the norms are still raw HF deltas *and* the conv1d is in HF layout),
/// log a warning but honor the manifest. `None` delegates to
/// `auto_detect_weight_sanitize`.
fn effective_weight_sanitize(
    model_family: &str,
    manifest_mode: WeightSanitize,
    specs: &[NativeTensorSpec],
    name_map: &HashMap<String, MlxArray>,
) -> WeightSanitize {
    match manifest_mode {
        WeightSanitize::None => auto_detect_weight_sanitize(model_family, specs, name_map),
        explicit => {
            let detected = auto_detect_weight_sanitize(model_family, specs, name_map);
            if !matches!(detected, WeightSanitize::None) && detected != explicit {
                tracing::warn!(
                    target: "ax_mlx::weights",
                    manifest = ?explicit,
                    detected = ?detected,
                    "manifest weight_sanitize conflicts with on-disk weight probe; \
                     honoring the manifest setting"
                );
            }
            explicit
        }
    }
}

/// Verify conv1d is in MLX layout `[conv_dim, kernel, 1]` (last dim = 1).
///
/// Catches manifests that mis-declare `weight_sanitize` and leave conv1d in
/// HuggingFace layout `[conv_dim, 1, kernel]`, which would produce silently
/// wrong conv outputs without any other runtime error.
fn ensure_conv1d_mlx_layout(layer_index: usize, conv1d: &MlxArray) -> Result<(), WeightLoadError> {
    let shape = conv1d.shape();
    if shape.len() != 3 || shape[2] != 1 {
        return Err(WeightLoadError::UnsanitizedWeights(format!(
            "linear attention layer {layer_index} conv1d shape {shape:?}: expected \
             [conv_dim, kernel, 1] (MLX layout). Raw HuggingFace checkpoints store conv1d as \
             [conv_dim, 1, kernel]; set weight_sanitize to \"hf_to_mlx\" or run \
             mlx_lm.convert on the unquantized source weights first \
             (re-running mlx_lm.convert on an already-quantized checkpoint corrupts the weights)."
        )));
    }
    Ok(())
}

fn gemma4_router_combined_scale(hidden_size: u32, router_scale: &MlxArray) -> MlxArray {
    let root_factor = 1.0_f32 / (hidden_size as f32).sqrt();
    let scale_arr = MlxArray::from_raw_data(
        &root_factor as *const f32 as *const u8,
        std::mem::size_of::<f32>(),
        &[1_i32],
        MlxDtype::Float32,
    );
    let scale_arr = astype(&scale_arr, MlxDtype::Bfloat16, None);
    multiply(router_scale, &scale_arr, None)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AttentionLayout {
    Full,
    Linear,
    /// MoE-only or dense-MLP residual mixer with no attention (Nemotron-H `E`/`-`).
    None,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FullAttentionProjectionLayout {
    /// GLM4MoELite MLA attention uses q_a/q_b + latent KV projections.
    GlmMla,
    /// KV-shared layers compute only Q and reuse a source layer's K/V.
    QOnly,
    PackedQkv,
    /// K=V full-attention layers compute Q/K and reuse K as V (Gemma4 full attention).
    SplitQkValueFromKey,
    SplitQkv,
}

fn attention_layout_for_layer(
    specs: &[NativeTensorSpec],
    layer_index: Option<u32>,
) -> Result<AttentionLayout, WeightLoadError> {
    let has_full = has_full_attention_role(specs, layer_index);
    let has_linear = has_linear_attention_role(specs, layer_index);
    let has_moe = has_role(specs, NativeTensorRole::FfnGateInp, layer_index)
        || has_role(specs, NativeTensorRole::FfnUpExps, layer_index)
        || has_role(specs, NativeTensorRole::FfnDown, layer_index);

    if has_full && has_linear {
        return Err(WeightLoadError::InvalidLayer(format!(
            "layer {layer_index:?} mixes full-attention and linear-attention tensor roles"
        )));
    }
    if has_linear {
        Ok(AttentionLayout::Linear)
    } else if has_full {
        Ok(AttentionLayout::Full)
    } else if has_moe {
        // Nemotron-H MoE / dense MLP residual mixers have no attention tensors.
        Ok(AttentionLayout::None)
    } else {
        Ok(AttentionLayout::Full)
    }
}

fn full_attention_projection_layout(
    specs: &[NativeTensorSpec],
    layer_index: Option<u32>,
    uses_shared_kv: bool,
    uses_value_from_key: bool,
) -> Result<FullAttentionProjectionLayout, WeightLoadError> {
    let has_glm_mla = has_glm_mla_attention_role(specs, layer_index);
    let has_standard_full = has_standard_full_attention_projection_role(specs, layer_index);
    if has_glm_mla {
        if uses_shared_kv || uses_value_from_key || has_standard_full {
            return Err(WeightLoadError::InvalidLayer(format!(
                "layer {layer_index:?} mixes GLM MLA attention with standard full-attention layout"
            )));
        }
        return Ok(FullAttentionProjectionLayout::GlmMla);
    }

    let has_packed = has_role(specs, NativeTensorRole::AttentionQkvPacked, layer_index);
    if uses_shared_kv {
        if has_packed {
            return Err(WeightLoadError::InvalidLayer(format!(
                "layer {layer_index:?} is KV-shared but provides packed QKV weights"
            )));
        }
        return Ok(FullAttentionProjectionLayout::QOnly);
    }
    if has_packed {
        if uses_value_from_key {
            return Err(WeightLoadError::InvalidLayer(format!(
                "layer {layer_index:?} is marked value-from-key but provides packed QKV weights"
            )));
        }
        Ok(FullAttentionProjectionLayout::PackedQkv)
    } else if uses_value_from_key {
        Ok(FullAttentionProjectionLayout::SplitQkValueFromKey)
    } else {
        Ok(FullAttentionProjectionLayout::SplitQkv)
    }
}

fn has_any_role(
    specs: &[NativeTensorSpec],
    layer_index: Option<u32>,
    roles: &[NativeTensorRole],
) -> bool {
    roles
        .iter()
        .copied()
        .any(|role| has_role(specs, role, layer_index))
}

fn has_full_attention_role(specs: &[NativeTensorSpec], layer_index: Option<u32>) -> bool {
    has_any_role(
        specs,
        layer_index,
        &[
            NativeTensorRole::AttentionO,
            NativeTensorRole::AttentionQ,
            NativeTensorRole::AttentionK,
            NativeTensorRole::AttentionV,
            NativeTensorRole::AttentionQkvPacked,
            NativeTensorRole::AttentionQa,
            NativeTensorRole::AttentionQaNorm,
            NativeTensorRole::AttentionQb,
            NativeTensorRole::AttentionKvA,
            NativeTensorRole::AttentionKvB,
            NativeTensorRole::AttentionKvANorm,
            NativeTensorRole::AttentionEmbedQ,
            NativeTensorRole::AttentionUnembedOut,
        ],
    )
}

fn has_standard_full_attention_projection_role(
    specs: &[NativeTensorSpec],
    layer_index: Option<u32>,
) -> bool {
    has_any_role(
        specs,
        layer_index,
        &[
            NativeTensorRole::AttentionQ,
            NativeTensorRole::AttentionK,
            NativeTensorRole::AttentionV,
            NativeTensorRole::AttentionQkvPacked,
        ],
    )
}

fn has_glm_mla_attention_role(specs: &[NativeTensorSpec], layer_index: Option<u32>) -> bool {
    has_any_role(
        specs,
        layer_index,
        &[
            NativeTensorRole::AttentionQa,
            NativeTensorRole::AttentionQaNorm,
            NativeTensorRole::AttentionQb,
            NativeTensorRole::AttentionKvA,
            NativeTensorRole::AttentionKvB,
            NativeTensorRole::AttentionKvANorm,
            NativeTensorRole::AttentionEmbedQ,
            NativeTensorRole::AttentionUnembedOut,
        ],
    )
}

fn has_linear_attention_role(specs: &[NativeTensorSpec], layer_index: Option<u32>) -> bool {
    has_any_role(
        specs,
        layer_index,
        &[
            NativeTensorRole::LinearAttentionInProjQkv,
            NativeTensorRole::LinearAttentionInProjQkvz,
            NativeTensorRole::LinearAttentionInProjZ,
            NativeTensorRole::LinearAttentionInProjA,
            NativeTensorRole::LinearAttentionInProjB,
            NativeTensorRole::LinearAttentionInProjBa,
            NativeTensorRole::LinearAttentionConv1d,
            NativeTensorRole::LinearAttentionDtBias,
            NativeTensorRole::LinearAttentionALog,
            NativeTensorRole::LinearAttentionNorm,
            NativeTensorRole::LinearAttentionOutProj,
        ],
    )
}

fn load_linear_attention_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
    config: &NativeLinearAttentionConfig,
) -> Result<LinearAttentionWeights, WeightLoadError> {
    let mut in_proj_qkv = try_take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjQkv,
        layer_index,
        "linear_attention_in_proj_qkv",
    )?;
    let mut in_proj_z = try_take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjZ,
        layer_index,
        "linear_attention_in_proj_z",
    )?;
    let mut in_proj_a = try_take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjA,
        layer_index,
        "linear_attention_in_proj_a",
    )?;
    let mut in_proj_b = try_take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjB,
        layer_index,
        "linear_attention_in_proj_b",
    )?;
    let mut in_proj_qkvz = try_take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjQkvz,
        layer_index,
        "linear_attention_in_proj_qkvz",
    )?;
    let mut in_proj_ba = try_take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjBa,
        layer_index,
        "linear_attention_in_proj_ba",
    )?;

    if linear_attention_projection_packing_enabled()
        && in_proj_qkvz.is_none()
        && in_proj_ba.is_none()
        && let (Some(qkv), Some(z), Some(a), Some(b)) =
            (&in_proj_qkv, &in_proj_z, &in_proj_a, &in_proj_b)
        && linear_attention_projection_packing_supported(qkv, z, a, b)
    {
        let (qkvz, ba) = pack_split_linear_attention_projections(config, qkv, z, a, b)?;
        in_proj_qkvz = Some(qkvz);
        in_proj_ba = Some(ba);
        in_proj_qkv = None;
        in_proj_z = None;
        in_proj_a = None;
        in_proj_b = None;
    }

    let conv1d_raw = take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionConv1d,
        layer_index,
        "linear_attention_conv1d",
    )?;
    let conv1d_dense = if let Some(scales) = &conv1d_raw.scales {
        let mode = conv1d_raw.mlx_quantization_mode();
        let quant_biases = match mode {
            MlxQuantizationMode::Affine => conv1d_raw.biases.as_ref(),
            _ => None,
        };
        dequantize_with_mode(
            &conv1d_raw.weight,
            scales,
            quant_biases,
            Some(conv1d_raw.group_size),
            Some(conv1d_raw.bits),
            mode,
            None,
            Some(MlxDtype::Bfloat16),
            None,
        )
    } else {
        conv1d_raw.weight
    };
    // Nemotron-H Mamba-2 uses conv1d bias (`use_conv_bias=true`). `take_weight`
    // already lifts `.bias` (singular) into `QuantizedWeight.linear_bias` when
    // co-located with `.weight` — do not re-fetch by name (it would be gone).
    let conv1d_bias = conv1d_raw.linear_bias.or_else(|| {
        layer_index.and_then(|li| {
            let candidates = [
                format!("backbone.layers.{li}.mixer.conv1d.bias"),
                format!("model.layers.{li}.linear_attn.conv1d.bias"),
            ];
            candidates
                .into_iter()
                .find_map(|name| name_map.remove(&name))
        })
    });
    // Mamba-2 D residual (mapped to LayerScalar at convert time).
    let d = try_take_plain(specs, name_map, NativeTensorRole::LayerScalar, layer_index)?
        .map(|arr| astype(&arr, MlxDtype::Float32, None));

    let mut linear_attn = LinearAttentionWeights {
        in_proj_qkv,
        in_proj_z,
        in_proj_a,
        in_proj_b,
        in_proj_qkvz,
        in_proj_ba,
        fused_qkvz_ba: None,
        prefill_q2_qkvz: None,
        prefill_q2_ba: None,
        conv1d_dense,
        conv1d_bias,
        // Cast at load time so the per-step linear_attention_forward does not
        // pay an astype dispatch for each layer. `gated_delta_kernel` expects
        // both as f32, matching mlx_lm's reference behaviour. For a 12-layer
        // hybrid model this removes ~24 small astype ops per decode step.
        dt_bias: astype(
            &take_weight(
                specs,
                name_map,
                NativeTensorRole::LinearAttentionDtBias,
                layer_index,
                "linear_attention_dt_bias",
            )?
            .weight,
            MlxDtype::Float32,
            None,
        ),
        a_log: astype(
            &take_weight(
                specs,
                name_map,
                NativeTensorRole::LinearAttentionALog,
                layer_index,
                "linear_attention_a_log",
            )?
            .weight,
            MlxDtype::Float32,
            None,
        ),
        d,
        norm: take_weight(
            specs,
            name_map,
            NativeTensorRole::LinearAttentionNorm,
            layer_index,
            "linear_attention_norm",
        )?
        .weight,
        out_proj: take_weight(
            specs,
            name_map,
            NativeTensorRole::LinearAttentionOutProj,
            layer_index,
            "linear_attention_out_proj",
        )?,
    };
    linear_attn.prepare_fused_qkvz_ba_prefill();
    linear_attn.prepare_prefill_q2_projections();
    Ok(linear_attn)
}

fn load_glm_mla_attention_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
    mla_attention: &NativeMlaAttentionConfig,
    attention_head_count: u32,
) -> Result<GlmMlaAttentionWeights, WeightLoadError> {
    let q_a_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::AttentionQa,
        layer_index,
        "glm_q_a_proj",
    )?;
    let kv_a_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::AttentionKvA,
        layer_index,
        "glm_kv_a_proj",
    )?;
    let (embed_q, unembed_out) = load_mla_kv_b_weights(
        specs,
        name_map,
        layer_index,
        mla_attention,
        attention_head_count,
    )?;
    Ok(GlmMlaAttentionWeights {
        qa_kva_fused: pack_glm_mla_qa_kva_projection(&q_a_proj, &kv_a_proj)?,
        q_a_norm: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionQaNorm,
            layer_index,
            "glm_q_a_norm",
        )?
        .weight,
        q_b_proj: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionQb,
            layer_index,
            "glm_q_b_proj",
        )?,
        kv_a_norm: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionKvANorm,
            layer_index,
            "glm_kv_a_norm",
        )?
        .weight,
        embed_q,
        unembed_out,
    })
}

/// Load one DeepSeek V4 (Flash) layer's attention + hyper-connection tensors.
///
/// V4 reuses the `AttentionQa`/`AttentionQaNorm`/`AttentionQb` roles but
/// replaces the V3 MLA kv_a/kv_b pair with a fused `AttentionKv` projection
/// and a grouped `AttentionOutA`/`AttentionOutB` output LoRA, so it must NOT
/// route through `load_glm_mla_attention_weights` /
/// `split_deepseek_kv_b_projection` (which hard-require V3 MLA dims).
fn load_deepseek_v4_layer_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
) -> Result<DeepseekV4LayerWeights, WeightLoadError> {
    let compressor = if has_role(specs, NativeTensorRole::CompressorKv, layer_index) {
        Some(DeepseekV4CompressorWeights {
            kv: take_weight(
                specs,
                name_map,
                NativeTensorRole::CompressorKv,
                layer_index,
                "dsv4_compressor_kv",
            )?,
            gate: take_weight(
                specs,
                name_map,
                NativeTensorRole::CompressorGate,
                layer_index,
                "dsv4_compressor_gate",
            )?,
            ape: take_weight(
                specs,
                name_map,
                NativeTensorRole::CompressorApe,
                layer_index,
                "dsv4_compressor_ape",
            )?
            .weight,
            norm: take_weight(
                specs,
                name_map,
                NativeTensorRole::CompressorNorm,
                layer_index,
                "dsv4_compressor_norm",
            )?
            .weight,
        })
    } else {
        None
    };
    let indexer = if has_role(specs, NativeTensorRole::IndexerProj, layer_index) {
        Some(DeepseekV4IndexerWeights {
            proj: take_weight(
                specs,
                name_map,
                NativeTensorRole::IndexerProj,
                layer_index,
                "dsv4_indexer_proj",
            )?,
            qb: take_weight(
                specs,
                name_map,
                NativeTensorRole::IndexerQb,
                layer_index,
                "dsv4_indexer_qb",
            )?,
            compressor_kv: take_weight(
                specs,
                name_map,
                NativeTensorRole::IndexerCompressorKv,
                layer_index,
                "dsv4_indexer_compressor_kv",
            )?,
            compressor_gate: take_weight(
                specs,
                name_map,
                NativeTensorRole::IndexerCompressorGate,
                layer_index,
                "dsv4_indexer_compressor_gate",
            )?,
            compressor_ape: take_weight(
                specs,
                name_map,
                NativeTensorRole::IndexerCompressorApe,
                layer_index,
                "dsv4_indexer_compressor_ape",
            )?
            .weight,
            compressor_norm: take_weight(
                specs,
                name_map,
                NativeTensorRole::IndexerCompressorNorm,
                layer_index,
                "dsv4_indexer_compressor_norm",
            )?
            .weight,
        })
    } else {
        None
    };
    Ok(DeepseekV4LayerWeights {
        wq_a: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionQa,
            layer_index,
            "dsv4_wq_a",
        )?,
        q_a_norm: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionQaNorm,
            layer_index,
            "dsv4_q_a_norm",
        )?
        .weight,
        wq_b: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionQb,
            layer_index,
            "dsv4_wq_b",
        )?,
        wkv: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionKv,
            layer_index,
            "dsv4_wkv",
        )?,
        kv_norm: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionKvNorm,
            layer_index,
            "dsv4_kv_norm",
        )?
        .weight,
        wo_a: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionOutA,
            layer_index,
            "dsv4_wo_a",
        )?,
        wo_b: take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionOutB,
            layer_index,
            "dsv4_wo_b",
        )?,
        attn_sink: try_take_plain(specs, name_map, NativeTensorRole::AttnSink, layer_index)?,
        hc_attn_fn: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcAttnFn,
            layer_index,
            "dsv4_hc_attn_fn",
        )?
        .weight,
        hc_attn_base: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcAttnBase,
            layer_index,
            "dsv4_hc_attn_base",
        )?
        .weight,
        hc_attn_scale: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcAttnScale,
            layer_index,
            "dsv4_hc_attn_scale",
        )?
        .weight,
        hc_ffn_fn: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcFfnFn,
            layer_index,
            "dsv4_hc_ffn_fn",
        )?
        .weight,
        hc_ffn_base: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcFfnBase,
            layer_index,
            "dsv4_hc_ffn_base",
        )?
        .weight,
        hc_ffn_scale: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcFfnScale,
            layer_index,
            "dsv4_hc_ffn_scale",
        )?
        .weight,
        compressor,
        indexer,
        tid2eid: try_take_plain(
            specs,
            name_map,
            NativeTensorRole::FfnGateTid2Eid,
            layer_index,
        )?,
    })
}

/// Load the root-level DeepSeek V4 hyper-connection head (`hc_head_*`).
fn load_deepseek_v4_head_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<Option<DeepseekV4HeadWeights>, WeightLoadError> {
    if !has_role(specs, NativeTensorRole::HcHeadFn, None) {
        return Ok(None);
    }
    Ok(Some(DeepseekV4HeadWeights {
        hc_head_fn: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcHeadFn,
            None,
            "dsv4_hc_head_fn",
        )?
        .weight,
        hc_head_base: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcHeadBase,
            None,
            "dsv4_hc_head_base",
        )?
        .weight,
        hc_head_scale: take_weight(
            specs,
            name_map,
            NativeTensorRole::HcHeadScale,
            None,
            "dsv4_hc_head_scale",
        )?
        .weight,
    }))
}

/// Load any DeepSeek V4 MTP (nextn) predictor tensors present in the
/// manifest. All roles are optional; returns `None` when none exist.
/// `block_layer` is the nextn transformer block detached from the layer loop
/// (GGUF-layout manifests carry it at layer index `layer_count`); the block
/// must never be hash-routed (llama.cpp asserts MTP layers sit beyond the
/// hash layers), so a `tid2eid` table on it is a hard error.
fn load_deepseek_v4_nextn_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    block_layer: Option<LayerWeights>,
) -> Result<Option<DeepseekV4NextnWeights>, WeightLoadError> {
    if let Some(layer) = block_layer.as_ref()
        && let Some(v4) = layer.deepseek_v4.as_ref()
        && v4.tid2eid.is_some()
    {
        return Err(WeightLoadError::InvalidLayer(
            "DeepSeek V4 nextn (MTP) block must not carry a hash-routing tid2eid table".to_string(),
        ));
    }
    let nextn = DeepseekV4NextnWeights {
        e_proj: try_take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnEproj,
            None,
            "dsv4_nextn_e_proj",
        )?,
        h_proj: try_take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnHproj,
            None,
            "dsv4_nextn_h_proj",
        )?,
        eh_proj: try_take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnEhProj,
            None,
            "dsv4_nextn_eh_proj",
        )?,
        enorm: try_take_plain(specs, name_map, NativeTensorRole::NextnEnorm, None)?,
        hnorm: try_take_plain(specs, name_map, NativeTensorRole::NextnHnorm, None)?,
        shared_head_norm: try_take_plain(
            specs,
            name_map,
            NativeTensorRole::NextnSharedHeadNorm,
            None,
        )?,
        embed_tokens: try_take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnEmbedTokens,
            None,
            "dsv4_nextn_embed_tokens",
        )?,
        shared_head_head: try_take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnSharedHeadHead,
            None,
            "dsv4_nextn_shared_head",
        )?,
        hc_head: load_deepseek_v4_nextn_hc_head(specs, name_map)?,
        layer: block_layer.map(Box::new),
    };
    Ok((!nextn.is_empty()).then_some(nextn))
}

/// Load the MTP-specific HC head from dedicated `NextnHcHead*` roles when all
/// three tensors are present. Partial sets fail closed as `None` (draft falls
/// back to the target root head with a one-shot warning at first use).
fn load_deepseek_v4_nextn_hc_head(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<Option<DeepseekV4HeadWeights>, WeightLoadError> {
    let has_fn = has_role(specs, NativeTensorRole::NextnHcHeadFn, None);
    let has_base = has_role(specs, NativeTensorRole::NextnHcHeadBase, None);
    let has_scale = has_role(specs, NativeTensorRole::NextnHcHeadScale, None);
    if !(has_fn || has_base || has_scale) {
        return Ok(None);
    }
    if !(has_fn && has_base && has_scale) {
        tracing::warn!(
            target: "ax_mlx::weights",
            "DeepSeek V4 MTP hc_head_* is incomplete in the manifest — draft will fall back to the target head"
        );
        return Ok(None);
    }
    Ok(Some(DeepseekV4HeadWeights {
        hc_head_fn: take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnHcHeadFn,
            None,
            "dsv4_nextn_hc_head_fn",
        )?
        .weight,
        hc_head_base: take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnHcHeadBase,
            None,
            "dsv4_nextn_hc_head_base",
        )?
        .weight,
        hc_head_scale: take_weight(
            specs,
            name_map,
            NativeTensorRole::NextnHcHeadScale,
            None,
            "dsv4_nextn_hc_head_scale",
        )?
        .weight,
    }))
}

/// Load the DeepSeek V4 MTP sidecar (`mtp.safetensors`) if present alongside
/// the main model. Mirrors `load_glm_mtp_sidecar`: returns `Some` only when
/// the sidecar carries a complete nextn block — input norms, an input
/// projection (fused `eh_proj` or the separate `e_proj`/`h_proj` pair), and
/// one full raw-path V4 layer (no compressor/indexer, learned-router MoE —
/// `tid2eid` is never read here). V4 manifests are gated out of the Qwen and
/// GLM sidecar loaders, so sharing the `mtp.safetensors` filename with the
/// Qwen layout is safe.
///
/// Two on-disk layouts are accepted:
/// - AXQuant (the published `AX-DeepSeek-V4-Flash-MLX-AXQ-*` artifact): all
///   block tensors under `mtp.0.*`; attention LoRA trio, `e_proj`/`h_proj`
///   and shared experts as FP8 blockwise pairs (`{base}.weight` E4M3 bytes +
///   `{base}.scale` E8M0 bytes on a 128×128 block grid), dequantized to dense
///   BF16 at load; routed experts as per-expert MXFP4
///   (`ffn.experts.{N}.w{1,2,3}.{weight,scale}`, "I8" byte payloads nibbled
///   two-per-byte, group_size 32), fused/stacked into `gate_up_exps_packed`
///   + `down_exps`.
/// - Raw-HF fallback: dense BF16 (or MLX-packed affine) tensors via
///   `mtp_take_weight`, with the stacked `ffn.experts.{gate,up,down}` triple.
///
/// `mtplx_runtime.json` is optional; AXQuant's runtime JSON carries no
/// `mtp_sidecar_bits` key, so `bits` stays `None` (shape inference in
/// `mtp_take_weight`) without warning.
fn load_deepseek_v4_mtp_sidecar(
    root: &std::path::Path,
    name_map: &mut HashMap<String, MlxArray>,
    manifest: &ax_engine_core::NativeModelManifest,
) -> Option<DeepseekV4NextnWeights> {
    if !manifest.deepseek_v4.is_enabled() {
        return None;
    }
    let sidecar = root.join("mtp.safetensors");
    if !sidecar.exists() {
        return None;
    }
    // The Rust mmap parser maps FP8 payloads (`F8_E4M3`/`F8_E8M0`) to byte
    // containers; the C `mlx_load_safetensors` rejects `F8_E8M0` scales,
    // which would skip the whole AXQuant sidecar.
    let tensors = match load_safetensors_mmap(&sidecar) {
        Ok(t) => t,
        Err(error) => {
            // A present-but-unreadable sidecar must not look like "no
            // sidecar": the operator would otherwise lose MTP silently.
            tracing::error!(
                target: "ax_mlx::weights",
                path = %sidecar.display(),
                error = %error,
                "DeepSeek V4 MTP sidecar exists but failed to load; continuing without MTP"
            );
            return None;
        }
    };
    if !tensors.is_empty() {
        let refs: Vec<&MlxArray> = tensors.values().collect();
        eval(&refs);
    }
    name_map.extend(tensors);

    let bits = std::fs::read(root.join("mtplx_runtime.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|v| parse_mtp_sidecar_bits_hint(&v));

    // Tensor prefixes: raw-HF extractions keep the `mtp.N.*` layout; a
    // GGUF-style extraction would keep the block at `layers.<N>.` with the
    // sidecar tensors under `layers.<N>.nextn.`. Both coincide for raw HF.
    let layer_count = manifest.layer_count;
    let bp = [
        "mtp.0".to_string(),
        "mtp.1".to_string(),
        format!("layers.{layer_count}"),
        "nextn".to_string(),
    ]
    .into_iter()
    .find(|p| name_map.contains_key(&format!("{p}.attn.wq_a.weight")));
    let np = [
        "mtp.0".to_string(),
        "mtp.1".to_string(),
        format!("layers.{layer_count}.nextn"),
        "nextn".to_string(),
    ]
    .into_iter()
    .find(|p| name_map.contains_key(&format!("{p}.enorm.weight")));
    let (Some(bp), Some(np)) = (bp, np) else {
        return None;
    };
    let bp = bp.as_str();
    let np = np.as_str();

    // Nextn input/output sidecar tensors. AXQuant sidecars store the
    // projections as FP8 blockwise (`{base}.weight` E4M3 + `{base}.scale`
    // E8M0); raw-HF fallbacks are dense BF16 handled by `mtp_take_weight`.
    let enorm = mtp_take_plain(name_map, &format!("{np}.enorm.weight"));
    let hnorm = mtp_take_plain(name_map, &format!("{np}.hnorm.weight"));
    let eh_proj = mtp_take_weight(name_map, &format!("{np}.eh_proj"), bits);
    let e_proj = mtp_take_fp8_blockscaled(name_map, &format!("{np}.e_proj"))
        .or_else(|| mtp_take_weight(name_map, &format!("{np}.e_proj"), bits));
    let h_proj = mtp_take_fp8_blockscaled(name_map, &format!("{np}.h_proj"))
        .or_else(|| mtp_take_weight(name_map, &format!("{np}.h_proj"), bits));
    let shared_head_norm = mtp_take_plain(name_map, &format!("{np}.shared_head_norm.weight"))
        .or_else(|| mtp_take_plain(name_map, &format!("{np}.norm.weight")))
        .or_else(|| mtp_take_plain(name_map, &format!("{np}.shared_head.norm.weight")));
    let embed_tokens = mtp_take_weight(name_map, &format!("{np}.embed_tokens"), bits);
    let shared_head_head = mtp_take_weight(name_map, &format!("{np}.shared_head_head"), bits)
        .or_else(|| mtp_take_weight(name_map, &format!("{np}.shared_head.head"), bits))
        .or_else(|| mtp_take_weight(name_map, &format!("{np}.head"), bits));
    // MTP HC head (vLLM DeepSeekV4MultiTokenPredictorLayer owns per-layer
    // hc_head_*). Accept both underscore and dotted AXQ naming.
    let hc_head_fn = mtp_take_plain(name_map, &format!("{np}.hc_head_fn"))
        .or_else(|| mtp_take_plain(name_map, &format!("{np}.hc_head.fn")));
    let hc_head_base = mtp_take_plain(name_map, &format!("{np}.hc_head_base"))
        .or_else(|| mtp_take_plain(name_map, &format!("{np}.hc_head.base")));
    let hc_head_scale = mtp_take_plain(name_map, &format!("{np}.hc_head_scale"))
        .or_else(|| mtp_take_plain(name_map, &format!("{np}.hc_head.scale")));
    let hc_head = match (hc_head_fn, hc_head_base, hc_head_scale) {
        (Some(hc_head_fn), Some(hc_head_base), Some(hc_head_scale)) => {
            Some(DeepseekV4HeadWeights {
                hc_head_fn,
                hc_head_base,
                hc_head_scale,
            })
        }
        (None, None, None) => None,
        _ => {
            tracing::warn!(
                target: "ax_mlx::weights",
                "DeepSeek V4 MTP sidecar hc_head_* is incomplete — draft will fall back to the target head"
            );
            None
        }
    };

    // Block: raw-path attention (q LoRA trio + fused KV + grouped output LoRA).
    let attn_norm = mtp_take_plain(name_map, &format!("{bp}.attn_norm.weight"));
    let ffn_norm = mtp_take_plain(name_map, &format!("{bp}.ffn_norm.weight"));
    let wq_a = mtp_take_fp8_blockscaled(name_map, &format!("{bp}.attn.wq_a"))
        .or_else(|| mtp_take_weight(name_map, &format!("{bp}.attn.wq_a"), bits));
    let q_a_norm = mtp_take_plain(name_map, &format!("{bp}.attn.q_norm.weight"));
    let wq_b = mtp_take_fp8_blockscaled(name_map, &format!("{bp}.attn.wq_b"))
        .or_else(|| mtp_take_weight(name_map, &format!("{bp}.attn.wq_b"), bits));
    let wkv = mtp_take_fp8_blockscaled(name_map, &format!("{bp}.attn.wkv"))
        .or_else(|| mtp_take_weight(name_map, &format!("{bp}.attn.wkv"), bits));
    let kv_norm = mtp_take_plain(name_map, &format!("{bp}.attn.kv_norm.weight"));
    // Dense FP8-dequantized `wo_a` keeps the 2-D `[o_groups*o_lora_rank, H*D/o_groups]`
    // layout; the forward's dense branch reshapes it per group itself.
    let wo_a = mtp_take_fp8_blockscaled(name_map, &format!("{bp}.attn.wo_a"))
        .or_else(|| mtp_take_weight(name_map, &format!("{bp}.attn.wo_a"), bits));
    let wo_b = mtp_take_fp8_blockscaled(name_map, &format!("{bp}.attn.wo_b"))
        .or_else(|| mtp_take_weight(name_map, &format!("{bp}.attn.wo_b"), bits));
    let attn_sink = mtp_take_plain(name_map, &format!("{bp}.attn.attn_sink"));

    // Hyper-connection branch parameters (raw `nn.Parameter`s, no `.weight`).
    let hc_attn_fn = mtp_take_plain(name_map, &format!("{bp}.hc_attn_fn"));
    let hc_attn_base = mtp_take_plain(name_map, &format!("{bp}.hc_attn_base"));
    let hc_attn_scale = mtp_take_plain(name_map, &format!("{bp}.hc_attn_scale"));
    let hc_ffn_fn = mtp_take_plain(name_map, &format!("{bp}.hc_ffn_fn"));
    let hc_ffn_base = mtp_take_plain(name_map, &format!("{bp}.hc_ffn_base"));
    let hc_ffn_scale = mtp_take_plain(name_map, &format!("{bp}.hc_ffn_scale"));

    // Learned-router MoE + shared experts (never the hash-routing table).
    let router_proj = mtp_take_weight(name_map, &format!("{bp}.ffn.gate"), bits);
    let router_correction_bias = mtp_take_plain(name_map, &format!("{bp}.ffn.gate.bias"))
        .or_else(|| mtp_take_plain(name_map, &format!("{bp}.ffn.gate.e_score_correction_bias")));
    // Routed experts: AXQuant sidecars store per-expert MXFP4 tensors
    // (`ffn.experts.{N}.w{1,2,3}`); raw-HF fallbacks store the stacked
    // `ffn.experts.{gate,up,down}` triple.
    let mxfp4_experts = manifest
        .moe
        .expert_count
        .and_then(|count| mtp_take_mxfp4_experts(name_map, bp, count));
    let (gate_up_exps_packed, gate_exps, up_exps, down_exps) =
        if let Some((gate_up, down)) = mxfp4_experts {
            (Some(gate_up), None, None, Some(down))
        } else {
            (
                None,
                mtp_take_weight(name_map, &format!("{bp}.ffn.experts.gate"), bits),
                mtp_take_weight(name_map, &format!("{bp}.ffn.experts.up"), bits),
                mtp_take_weight(name_map, &format!("{bp}.ffn.experts.down"), bits),
            )
        };
    let shared_gate_proj =
        mtp_take_fp8_blockscaled(name_map, &format!("{bp}.ffn.shared_experts.w1"))
            .or_else(|| mtp_take_weight(name_map, &format!("{bp}.ffn.shared_experts.w1"), bits));
    let shared_down_proj =
        mtp_take_fp8_blockscaled(name_map, &format!("{bp}.ffn.shared_experts.w2"))
            .or_else(|| mtp_take_weight(name_map, &format!("{bp}.ffn.shared_experts.w2"), bits));
    let shared_up_proj = mtp_take_fp8_blockscaled(name_map, &format!("{bp}.ffn.shared_experts.w3"))
        .or_else(|| mtp_take_weight(name_map, &format!("{bp}.ffn.shared_experts.w3"), bits));

    let experts_complete = down_exps.is_some()
        && (gate_up_exps_packed.is_some() || (gate_exps.is_some() && up_exps.is_some()));
    let complete = enorm.is_some()
        && hnorm.is_some()
        && (eh_proj.is_some() || (e_proj.is_some() && h_proj.is_some()))
        && experts_complete
        && [
            &attn_norm,
            &ffn_norm,
            &q_a_norm,
            &kv_norm,
            &hc_attn_fn,
            &hc_attn_base,
            &hc_attn_scale,
            &hc_ffn_fn,
            &hc_ffn_base,
            &hc_ffn_scale,
        ]
        .into_iter()
        .all(Option::is_some)
        && [
            &wq_a,
            &wq_b,
            &wkv,
            &wo_a,
            &wo_b,
            &router_proj,
            &shared_gate_proj,
            &shared_down_proj,
            &shared_up_proj,
        ]
        .into_iter()
        .all(Option::is_some);
    if !complete {
        tracing::warn!(
            target: "ax_mlx::weights",
            "DeepSeek V4 MTP sidecar is incomplete — skipping nextn block"
        );
        return None;
    }

    let layer = LayerWeights {
        attn_norm: attn_norm?,
        attn_post_norm: None,
        q_norm: None,
        k_norm: None,
        q_proj: None,
        k_proj: None,
        v_proj: None,
        qkv_packed: None,
        attn_out_gate: None,
        o_proj: None,
        linear_attn: None,
        glm_mla_attn: None,
        deepseek_v4: Some(DeepseekV4LayerWeights {
            wq_a: wq_a?,
            q_a_norm: q_a_norm?,
            wq_b: wq_b?,
            wkv: wkv?,
            kv_norm: kv_norm?,
            wo_a: wo_a?,
            wo_b: wo_b?,
            attn_sink,
            hc_attn_fn: hc_attn_fn?,
            hc_attn_base: hc_attn_base?,
            hc_attn_scale: hc_attn_scale?,
            hc_ffn_fn: hc_ffn_fn?,
            hc_ffn_base: hc_ffn_base?,
            hc_ffn_scale: hc_ffn_scale?,
            compressor: None,
            indexer: None,
            tid2eid: None,
        }),
        ffn_norm: ffn_norm?,
        ffn_post_norm: None,
        gate_proj: None,
        up_proj: None,
        gate_up_packed: None,
        down_proj: None,
        ffn_norm2: None,
        ffn_post_norm1: None,
        ffn_post_norm2: None,
        router_proj,
        router_correction_bias,
        router_scale: None,
        router_combined_scale: None,
        router_expert_scale: None,
        layer_scalar: None,
        per_layer_gate: None,
        per_layer_proj_w: None,
        per_layer_post_norm: None,
        shared_expert_gate: None,
        shared_gate_up_proj: None,
        shared_gate_proj,
        shared_up_proj,
        shared_down_proj,
        gate_up_exps_packed,
        gate_exps,
        up_exps,
        down_exps,
        attn_sink: None,
        unlimited_ocr2: None,
        rotation_smoothing_inverse: None,
        expert_stream: None,
    };

    Some(DeepseekV4NextnWeights {
        e_proj,
        h_proj,
        eh_proj,
        enorm,
        hnorm,
        shared_head_norm,
        embed_tokens,
        shared_head_head,
        hc_head,
        layer: Some(Box::new(layer)),
    })
}

fn load_mla_kv_b_weights(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
    mla_attention: &NativeMlaAttentionConfig,
    attention_head_count: u32,
) -> Result<(QuantizedWeight, QuantizedWeight), WeightLoadError> {
    if has_role(specs, NativeTensorRole::AttentionKvB, layer_index) {
        let kv_b = take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionKvB,
            layer_index,
            "deepseek_kv_b_proj",
        )?;
        return split_deepseek_kv_b_projection(kv_b, mla_attention, attention_head_count);
    }

    Ok((
        take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionEmbedQ,
            layer_index,
            "glm_embed_q",
        )?,
        take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionUnembedOut,
            layer_index,
            "glm_unembed_out",
        )?,
    ))
}

fn split_deepseek_kv_b_projection(
    kv_b: QuantizedWeight,
    mla_attention: &NativeMlaAttentionConfig,
    attention_head_count: u32,
) -> Result<(QuantizedWeight, QuantizedWeight), WeightLoadError> {
    let qk_nope_head_dim = mla_attention.qk_nope_head_dim.ok_or_else(|| {
        WeightLoadError::InvalidLayer("mla_attention.qk_nope_head_dim missing".to_string())
    })? as i32;
    let value_head_dim = mla_attention.value_head_dim.ok_or_else(|| {
        WeightLoadError::InvalidLayer("mla_attention.value_head_dim missing".to_string())
    })? as i32;
    let kv_lora_rank = mla_attention.kv_lora_rank.ok_or_else(|| {
        WeightLoadError::InvalidLayer("mla_attention.kv_lora_rank missing".to_string())
    })? as i32;
    let head_count = attention_head_count as i32;
    let head_dim = qk_nope_head_dim + value_head_dim;
    let expected_shape = vec![head_count * head_dim, kv_lora_rank];
    let was_quantized = kv_b.scales.is_some();
    let group_size = kv_b.group_size;
    let bits = kv_b.bits;

    let dense = if let Some(scales) = &kv_b.scales {
        let mode = kv_b.mlx_quantization_mode();
        let quant_biases = match mode {
            MlxQuantizationMode::Affine => kv_b.biases.as_ref(),
            _ => None,
        };
        dequantize_with_mode(
            &kv_b.weight,
            scales,
            quant_biases,
            Some(group_size),
            Some(bits),
            mode,
            None,
            None,
            None,
        )
    } else {
        kv_b.weight
    };
    if dense.shape() != expected_shape {
        return Err(WeightLoadError::InvalidLayer(format!(
            "deepseek_kv_b_proj must have shape {expected_shape:?}, got {:?}",
            dense.shape()
        )));
    }

    let kv_b_heads = reshape(&dense, &[head_count, head_dim, kv_lora_rank], None);
    let k_nope = slice(
        &kv_b_heads,
        &[0, 0, 0],
        &[head_count, qk_nope_head_dim, kv_lora_rank],
        &[1, 1, 1],
        None,
    );
    let embed_q = contiguous(&transpose(&k_nope, &[0, 2, 1], None), None);
    let unembed_out = contiguous(
        &slice(
            &kv_b_heads,
            &[0, qk_nope_head_dim, 0],
            &[head_count, head_dim, kv_lora_rank],
            &[1, 1, 1],
            None,
        ),
        None,
    );
    eval(&[&embed_q, &unembed_out]);

    if was_quantized {
        Ok((
            requantize_affine_weight(embed_q, group_size, bits, "deepseek_embed_q")?,
            requantize_affine_weight(unembed_out, group_size, bits, "deepseek_unembed_out")?,
        ))
    } else {
        Ok((
            QuantizedWeight {
                weight: embed_q,
                scales: None,
                biases: None,
                group_size,
                bits,

                mode: "affine".to_string(),
                linear_bias: None,
                decode_weight_t: None,
                decode_q2_weight: None,
                decode_q2_scales: None,
                decode_q2_biases: None,
                weight_t_view: Default::default(),
            },
            QuantizedWeight {
                weight: unembed_out,
                scales: None,
                biases: None,
                group_size,
                bits,

                mode: "affine".to_string(),
                linear_bias: None,
                decode_weight_t: None,
                decode_q2_weight: None,
                decode_q2_scales: None,
                decode_q2_biases: None,
                weight_t_view: Default::default(),
            },
        ))
    }
}

fn requantize_affine_weight(
    weight: MlxArray,
    group_size: i32,
    bits: i32,
    label: &str,
) -> Result<QuantizedWeight, WeightLoadError> {
    let mut parts = quantize(
        &weight,
        Some(group_size),
        Some(bits),
        MlxQuantizationMode::Affine,
        None,
        None,
    );
    if parts.len() != 3 {
        return Err(WeightLoadError::InvalidLayer(format!(
            "{label} quantization returned {} arrays, expected packed weight, scales, biases",
            parts.len()
        )));
    }
    let packed = parts.remove(0);
    let scales = parts.remove(0);
    let biases = parts.remove(0);
    Ok(QuantizedWeight {
        weight: packed,
        scales: Some(scales),
        biases: Some(biases),
        group_size,
        bits,

        mode: "affine".to_string(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

/// Concatenate two weight matrices along the output-feature axis.
///
/// 2-D `[out, packed_in]` concatenates on axis 0 (dense FFN / GLM MLA).
/// 3-D `[experts, out, packed_in]` concatenates on axis 1 (MoE SwitchGLU).
/// Used to fuse parallel projections that read the same input, replacing
/// multiple matmul / gather_qmm launches with one.
fn concat_quantized_weight_rows(
    a: &QuantizedWeight,
    b: &QuantizedWeight,
) -> Result<QuantizedWeight, WeightLoadError> {
    let axis = quantized_out_feature_axis(&a.weight)?;
    validate_concat_shapes("projection weights", &a.weight, &b.weight, axis)?;
    if a.mode != b.mode {
        return Err(WeightLoadError::InvalidLayer(format!(
            "cannot fuse projections with different quant modes: {} vs {}",
            a.mode, b.mode
        )));
    }
    let (scales, biases) = match (&a.scales, &b.scales) {
        (Some(sa), Some(sb)) => {
            if a.group_size != b.group_size {
                return Err(WeightLoadError::InvalidLayer(format!(
                    "cannot fuse quantized projections with different group sizes: {} vs {}",
                    a.group_size, b.group_size
                )));
            }
            if a.bits != b.bits {
                return Err(WeightLoadError::InvalidLayer(format!(
                    "cannot fuse quantized projections with different bit widths: {} vs {}",
                    a.bits, b.bits
                )));
            }
            let scale_axis = quantized_out_feature_axis(sa)?;
            validate_concat_shapes("quantization scales", sa, sb, scale_axis)?;
            let biases = match (a.biases.as_ref(), b.biases.as_ref()) {
                (Some(ba), Some(bb)) => {
                    let bias_axis = quantized_out_feature_axis(ba)?;
                    validate_concat_shapes("quantization biases", ba, bb, bias_axis)?;
                    Some(concatenate(&[ba, bb], bias_axis, None))
                }
                (None, None) => None,
                _ => {
                    return Err(WeightLoadError::InvalidLayer(
                        "cannot fuse projections where only one has quantization biases"
                            .to_string(),
                    ));
                }
            };
            (Some(concatenate(&[sa, sb], scale_axis, None)), biases)
        }
        (None, None) => (None, None),
        _ => {
            return Err(WeightLoadError::InvalidLayer(
                "cannot fuse projections where only one has quantization scales".to_string(),
            ));
        }
    };
    let linear_bias = match (a.linear_bias.as_ref(), b.linear_bias.as_ref()) {
        (Some(ba), Some(bb)) => {
            let bias_axis = linear_bias_output_feature_axis(ba)?;
            validate_concat_shapes("dense linear biases", ba, bb, bias_axis)?;
            Some(concatenate(&[ba, bb], bias_axis, None))
        }
        (None, None) => None,
        _ => {
            return Err(WeightLoadError::InvalidLayer(
                "cannot fuse projections where only one has dense linear bias".to_string(),
            ));
        }
    };
    Ok(QuantizedWeight {
        weight: concatenate(&[&a.weight, &b.weight], axis, None),
        scales,
        biases,
        group_size: a.group_size,
        bits: a.bits,
        mode: a.mode.clone(),
        linear_bias,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

fn validate_concat_shapes(
    label: &str,
    a: &MlxArray,
    b: &MlxArray,
    axis: i32,
) -> Result<(), WeightLoadError> {
    let a_shape = a.shape();
    let b_shape = b.shape();
    if a_shape.len() != b_shape.len() {
        return Err(WeightLoadError::InvalidLayer(format!(
            "cannot fuse {label} with ranks {} vs {}",
            a_shape.len(),
            b_shape.len()
        )));
    }
    let axis = usize::try_from(axis)
        .ok()
        .filter(|axis| *axis < a_shape.len())
        .ok_or_else(|| {
            WeightLoadError::InvalidLayer(format!(
                "cannot fuse {label} on invalid axis {axis} for rank {}",
                a_shape.len()
            ))
        })?;
    for (dim, (left, right)) in a_shape.iter().zip(b_shape.iter()).enumerate() {
        if dim != axis && left != right {
            return Err(WeightLoadError::InvalidLayer(format!(
                "cannot fuse {label} with mismatched dim {dim}: {left} vs {right}"
            )));
        }
    }
    Ok(())
}

/// Output-feature axis of a quantized weight: last-but-one dim.
/// 2-D `[out, packed_in]` → 0; 3-D `[experts, out, packed_in]` → 1.
fn quantized_out_feature_axis(weight: &MlxArray) -> Result<i32, WeightLoadError> {
    let ndim = weight.ndim();
    if ndim < 2 {
        return Err(WeightLoadError::InvalidLayer(format!(
            "cannot fuse rank-{ndim} quantized projection"
        )));
    }
    Ok((ndim as i32) - 2)
}

/// Output-feature axis of a dense linear bias: the final dimension.
/// 1-D `[out]` → 0; 2-D `[experts, out]` → 1.
fn linear_bias_output_feature_axis(bias: &MlxArray) -> Result<i32, WeightLoadError> {
    let ndim = bias.ndim();
    if ndim == 0 {
        return Err(WeightLoadError::InvalidLayer(
            "cannot fuse rank-0 dense linear bias".to_string(),
        ));
    }
    Ok((ndim as i32) - 1)
}

type MoeExpertProjectionSet = (
    Option<QuantizedWeight>,
    Option<QuantizedWeight>,
    Option<QuantizedWeight>,
);

fn fuse_split_moe_experts(
    packed: Option<QuantizedWeight>,
    gate: Option<QuantizedWeight>,
    up: Option<QuantizedWeight>,
) -> (MoeExpertProjectionSet, bool) {
    if packed.is_some() {
        return ((packed, gate, up), false);
    }
    match (gate, up) {
        (Some(gate), Some(up)) => match concat_quantized_weight_rows(&gate, &up) {
            Ok(fused) => ((Some(fused), None, None), true),
            Err(_) => ((None, Some(gate), Some(up)), false),
        },
        (gate, up) => ((None, gate, up), false),
    }
}

/// Fuse split MoE `gate_exps` + `up_exps` into `gate_up_exps_packed`.
///
/// Leaves an already-packed layout alone. On metadata mismatch keeps the
/// split pair so decode still works (two gather_qmm).
pub(crate) fn fuse_resident_split_moe_experts(
    packed: Option<QuantizedWeight>,
    gate: Option<QuantizedWeight>,
    up: Option<QuantizedWeight>,
) -> MoeExpertProjectionSet {
    let (projections, fused) = fuse_split_moe_experts(packed, gate, up);
    if fused && let Some(packed) = projections.0.as_ref() {
        eval_packed_projection(packed);
    }
    projections
}

/// Fuse a just-paged split MoE layer without turning an MLX evaluation error
/// into a process panic. Metadata incompatibility still keeps the split pair.
pub(crate) fn try_fuse_paged_split_moe_experts(
    packed: Option<QuantizedWeight>,
    gate: Option<QuantizedWeight>,
    up: Option<QuantizedWeight>,
) -> Result<MoeExpertProjectionSet, String> {
    let (projections, fused) = fuse_split_moe_experts(packed, gate, up);
    if fused && let Some(packed) = projections.0.as_ref() {
        try_eval_packed_projection(packed)?;
    }
    Ok(projections)
}

/// Split a packed gate+up projection back into two row-halves.
///
/// Packed FFN concatenates gate then up on axis 0. Slicing that axis is
/// exact for affine / matching-quant packs and lets prefill run two steel
/// `quantized_matmul`s instead of one 2×-wide qmm.
pub(crate) fn split_packed_ffn_gate_up(
    packed: &QuantizedWeight,
) -> Option<(QuantizedWeight, QuantizedWeight)> {
    let rows = packed.weight.shape().first().copied()?;
    if rows < 2 || rows % 2 != 0 {
        return None;
    }
    let half = rows / 2;
    Some((
        slice_quantized_weight_rows(packed, 0, half)?,
        slice_quantized_weight_rows(packed, half, rows)?,
    ))
}

fn slice_quantized_weight_rows(
    src: &QuantizedWeight,
    start: i32,
    stop: i32,
) -> Option<QuantizedWeight> {
    let weight = slice_leading_rows(&src.weight, start, stop)?;
    let scales = match src.scales.as_ref() {
        Some(s) => Some(slice_leading_rows(s, start, stop)?),
        None => None,
    };
    let biases = match src.biases.as_ref() {
        Some(b) => Some(slice_leading_rows(b, start, stop)?),
        None => None,
    };
    let linear_bias = match src.linear_bias.as_ref() {
        Some(b) => Some(slice_leading_rows(b, start, stop)?),
        None => None,
    };
    Some(QuantizedWeight {
        weight,
        scales,
        biases,
        group_size: src.group_size,
        bits: src.bits,
        mode: src.mode.clone(),
        linear_bias,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

fn slice_leading_rows(array: &MlxArray, start: i32, stop: i32) -> Option<MlxArray> {
    let shape = array.shape();
    if shape.is_empty() || start < 0 || stop <= start || stop > shape[0] {
        return None;
    }
    let rank = shape.len();
    let mut begin = vec![0i32; rank];
    let mut end = shape.clone();
    begin[0] = start;
    end[0] = stop;
    let strides = vec![1i32; rank];
    Some(slice(array, &begin, &end, &strides, None))
}

fn pack_dense_ffn_gate_up_projection(
    gate: &QuantizedWeight,
    up: &QuantizedWeight,
) -> Result<QuantizedWeight, WeightLoadError> {
    let packed = concat_quantized_weight_rows(gate, up)?;
    eval_packed_projection(&packed);
    Ok(packed)
}

fn dense_ffn_gate_up_packing_supported(
    model_family: &str,
    gate: &QuantizedWeight,
    up: &QuantizedWeight,
) -> bool {
    // Qwen dense FFNs keep 4/5-bit projections split: the split runtime owns
    // the decode matvec fast path. 4-bit packing regressed Qwen3.5-9B S0
    // (81 → 24 tok/s, 2026-07-24), AXQ 27B 4-bit gs32 prefill p128 (347 vs
    // 403, 2026-08-12), and seq-gated p2048 pack+compile (881 vs 889 q4,
    // 2026-08-13). Six-bit Qwen keeps both layouts so multi-token prefill
    // can use one packed gate/up while decode stays split. GLM MLA MoE
    // lite stays split.
    if model_family == "glm4_moe_lite"
        || (model_family.starts_with("qwen") && (gate.bits != 6 || up.bits != 6))
    {
        return false;
    }
    if gate.bits == 5 || up.bits == 5 || gate.mode != up.mode {
        return false;
    }
    if gate.linear_bias.is_some() != up.linear_bias.is_some() {
        return false;
    }
    match (gate.scales.as_ref(), up.scales.as_ref()) {
        (Some(_), Some(_)) => {
            gate.group_size == up.group_size
                && gate.bits == up.bits
                && gate.biases.is_some() == up.biases.is_some()
        }
        (None, None) => true,
        _ => false,
    }
}

fn pack_glm_mla_qa_kva_projection(
    q_a: &QuantizedWeight,
    kv_a: &QuantizedWeight,
) -> Result<QuantizedWeight, WeightLoadError> {
    let packed = concat_quantized_weight_rows(q_a, kv_a)?;
    eval_packed_projection(&packed);
    Ok(packed)
}

fn linear_attention_projection_packing_supported(
    qkv: &QuantizedWeight,
    z: &QuantizedWeight,
    a: &QuantizedWeight,
    b: &QuantizedWeight,
) -> bool {
    validate_linear_attention_pack_compatibility(
        "linear_attention_in_proj_qkvz",
        &[Some(qkv), Some(z)],
    )
    .is_ok()
        && validate_linear_attention_pack_compatibility(
            "linear_attention_in_proj_ba",
            &[Some(b), Some(a)],
        )
        .is_ok()
}

fn pack_split_linear_attention_projections(
    config: &NativeLinearAttentionConfig,
    qkv: &QuantizedWeight,
    z: &QuantizedWeight,
    a: &QuantizedWeight,
    b: &QuantizedWeight,
) -> Result<(QuantizedWeight, QuantizedWeight), WeightLoadError> {
    let num_key_heads = usize::try_from(config.num_key_heads.ok_or_else(|| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack requires num_key_heads".to_string(),
        )
    })?)
    .map_err(|_| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack num_key_heads does not fit usize".to_string(),
        )
    })?;
    let key_head_dim = usize::try_from(config.key_head_dim.ok_or_else(|| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack requires key_head_dim".to_string(),
        )
    })?)
    .map_err(|_| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack key_head_dim does not fit usize".to_string(),
        )
    })?;
    let num_value_heads = usize::try_from(config.num_value_heads.ok_or_else(|| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack requires num_value_heads".to_string(),
        )
    })?)
    .map_err(|_| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack num_value_heads does not fit usize".to_string(),
        )
    })?;
    let value_head_dim = usize::try_from(config.value_head_dim.ok_or_else(|| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack requires value_head_dim".to_string(),
        )
    })?)
    .map_err(|_| {
        WeightLoadError::InvalidLayer(
            "linear attention projection pack value_head_dim does not fit usize".to_string(),
        )
    })?;

    let qkvz_sources = linear_attention_qkvz_row_sources(
        num_key_heads,
        key_head_dim,
        num_value_heads,
        value_head_dim,
    )?;
    let ba_sources = linear_attention_ba_row_sources(num_key_heads, num_value_heads)?;
    let qkvz = pack_linear_attention_projection_rows(
        "linear_attention_in_proj_qkvz",
        &qkvz_sources,
        Some(qkv),
        Some(z),
        None,
        None,
    )?;
    let ba = pack_linear_attention_projection_rows(
        "linear_attention_in_proj_ba",
        &ba_sources,
        None,
        None,
        Some(b),
        Some(a),
    )?;
    eval_packed_projection(&qkvz);
    eval_packed_projection(&ba);
    Ok((qkvz, ba))
}

fn eval_packed_projection(weight: &QuantizedWeight) {
    if let Err(message) = try_eval_packed_projection(weight) {
        panic!("{message}");
    }
}

fn try_eval_packed_projection(weight: &QuantizedWeight) -> Result<(), String> {
    let mut arrays = vec![&weight.weight];
    if let Some(scales) = &weight.scales {
        arrays.push(scales);
    }
    if let Some(biases) = &weight.biases {
        arrays.push(biases);
    }
    mlx_sys::try_eval(&arrays)
}

fn pack_linear_attention_projection_rows(
    label: &str,
    sources: &[LinearAttentionProjectionRowSource],
    qkv: Option<&QuantizedWeight>,
    z: Option<&QuantizedWeight>,
    b: Option<&QuantizedWeight>,
    a: Option<&QuantizedWeight>,
) -> Result<QuantizedWeight, WeightLoadError> {
    let first = qkv.or(z).or(b).or(a).ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!("cannot pack {label} without source projections"))
    })?;
    validate_linear_attention_pack_compatibility(label, &[qkv, z, b, a])?;

    let scales = if first.scales.is_some() {
        Some(gather_linear_attention_projection_arrays(
            label,
            sources,
            qkv.and_then(|weight| weight.scales.as_ref()),
            z.and_then(|weight| weight.scales.as_ref()),
            b.and_then(|weight| weight.scales.as_ref()),
            a.and_then(|weight| weight.scales.as_ref()),
        )?)
    } else {
        None
    };
    let biases = if first.biases.is_some() {
        Some(gather_linear_attention_projection_arrays(
            label,
            sources,
            qkv.and_then(|weight| weight.biases.as_ref()),
            z.and_then(|weight| weight.biases.as_ref()),
            b.and_then(|weight| weight.biases.as_ref()),
            a.and_then(|weight| weight.biases.as_ref()),
        )?)
    } else {
        None
    };

    Ok(QuantizedWeight {
        weight: gather_linear_attention_projection_arrays(
            label,
            sources,
            qkv.map(|weight| &weight.weight),
            z.map(|weight| &weight.weight),
            b.map(|weight| &weight.weight),
            a.map(|weight| &weight.weight),
        )?,
        scales,
        biases,
        group_size: first.group_size,
        bits: first.bits,
        mode: first.mode.clone(),
        linear_bias: None,
        decode_weight_t: None,
        decode_q2_weight: None,
        decode_q2_scales: None,
        decode_q2_biases: None,
        weight_t_view: Default::default(),
    })
}

fn validate_linear_attention_pack_compatibility(
    label: &str,
    weights: &[Option<&QuantizedWeight>],
) -> Result<(), WeightLoadError> {
    let first = weights.iter().flatten().next().ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!("cannot pack {label} without source projections"))
    })?;
    for weight in weights.iter().flatten().skip(1) {
        if weight.group_size != first.group_size {
            return Err(WeightLoadError::InvalidLayer(format!(
                "cannot pack {label} projections with different group sizes: {} vs {}",
                first.group_size, weight.group_size
            )));
        }
        if weight.bits != first.bits {
            return Err(WeightLoadError::InvalidLayer(format!(
                "cannot pack {label} projections with different bit widths: {} vs {}",
                first.bits, weight.bits
            )));
        }
        if weight.scales.is_some() != first.scales.is_some() {
            return Err(WeightLoadError::InvalidLayer(format!(
                "cannot pack {label} projections where only one has quantization scales"
            )));
        }
        if weight.biases.is_some() != first.biases.is_some() {
            return Err(WeightLoadError::InvalidLayer(format!(
                "cannot pack {label} projections where only one has quantization biases"
            )));
        }
        if weight.mode != first.mode {
            return Err(WeightLoadError::InvalidLayer(format!(
                "cannot pack {label} projections with different quantization modes: {} vs {}",
                first.mode, weight.mode
            )));
        }
    }
    Ok(())
}

fn gather_linear_attention_projection_arrays(
    label: &str,
    sources: &[LinearAttentionProjectionRowSource],
    qkv: Option<&MlxArray>,
    z: Option<&MlxArray>,
    b: Option<&MlxArray>,
    a: Option<&MlxArray>,
) -> Result<MlxArray, WeightLoadError> {
    if sources.is_empty() {
        return Err(WeightLoadError::InvalidLayer(format!(
            "cannot pack {label} with empty row sources"
        )));
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < sources.len() {
        let source_kind = sources[start].kind();
        let slice_start = sources[start].index();
        let mut next_index = slice_start + 1;
        let mut end = start;
        while end < sources.len()
            && sources[end].kind() == source_kind
            && sources[end].index() == next_index - 1
        {
            next_index += 1;
            end += 1;
        }
        let source_array = match source_kind {
            LinearAttentionProjectionRowKind::Qkv => qkv,
            LinearAttentionProjectionRowKind::Z => z,
            LinearAttentionProjectionRowKind::B => b,
            LinearAttentionProjectionRowKind::A => a,
        }
        .ok_or_else(|| {
            WeightLoadError::InvalidLayer(format!(
                "cannot pack {label}; missing {source_kind:?} source projection"
            ))
        })?;
        chunks.push(slice_linear_attention_projection_rows(
            label,
            source_array,
            slice_start,
            next_index - 1,
        )?);
        start = end;
    }
    let refs = chunks.iter().collect::<Vec<_>>();
    Ok(concatenate(&refs, 0, None))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LinearAttentionProjectionRowKind {
    Qkv,
    Z,
    B,
    A,
}

impl LinearAttentionProjectionRowSource {
    fn kind(self) -> LinearAttentionProjectionRowKind {
        match self {
            Self::Qkv(_) => LinearAttentionProjectionRowKind::Qkv,
            Self::Z(_) => LinearAttentionProjectionRowKind::Z,
            Self::B(_) => LinearAttentionProjectionRowKind::B,
            Self::A(_) => LinearAttentionProjectionRowKind::A,
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Qkv(index) | Self::Z(index) | Self::B(index) | Self::A(index) => index,
        }
    }
}

fn slice_linear_attention_projection_rows(
    label: &str,
    array: &MlxArray,
    start: usize,
    end: usize,
) -> Result<MlxArray, WeightLoadError> {
    let shape = array.shape();
    let Some(&row_count) = shape.first() else {
        return Err(WeightLoadError::InvalidLayer(format!(
            "cannot pack {label}; source projection has no row dimension"
        )));
    };
    let row_count = usize::try_from(row_count).map_err(|_| {
        WeightLoadError::InvalidLayer(format!(
            "cannot pack {label}; source projection row count is negative"
        ))
    })?;
    if start >= end || end > row_count {
        return Err(WeightLoadError::InvalidLayer(format!(
            "cannot pack {label}; row source exceeded input rows"
        )));
    }
    let start_i32 = i32::try_from(start).map_err(|_| {
        WeightLoadError::InvalidLayer(format!(
            "cannot pack {label}; row slice start does not fit i32"
        ))
    })?;
    let end_i32 = i32::try_from(end).map_err(|_| {
        WeightLoadError::InvalidLayer(format!(
            "cannot pack {label}; row slice end does not fit i32"
        ))
    })?;
    let mut starts = vec![0; shape.len()];
    let mut stops = shape;
    let strides = vec![1; stops.len()];
    starts[0] = start_i32;
    stops[0] = end_i32;
    Ok(slice(array, &starts, &stops, &strides, None))
}

fn linear_attention_qkvz_row_sources(
    num_key_heads: usize,
    key_head_dim: usize,
    num_value_heads: usize,
    value_head_dim: usize,
) -> Result<Vec<LinearAttentionProjectionRowSource>, WeightLoadError> {
    if num_key_heads == 0 || key_head_dim == 0 || num_value_heads == 0 || value_head_dim == 0 {
        return Err(WeightLoadError::InvalidLayer(
            "linear attention projection pack dimensions must be non-zero".to_string(),
        ));
    }
    if !num_value_heads.is_multiple_of(num_key_heads) {
        return Err(WeightLoadError::InvalidLayer(format!(
            "linear attention projection pack requires value heads divisible by key heads: {num_value_heads} vs {num_key_heads}"
        )));
    }

    let key_dim = num_key_heads * key_head_dim;
    let value_heads_per_key = num_value_heads / num_key_heads;
    let value_dim_per_key = value_heads_per_key * value_head_dim;
    let q_base = 0;
    let k_base = key_dim;
    let v_base = key_dim * 2;
    let mut rows = Vec::with_capacity(key_dim * 2 + num_value_heads * value_head_dim * 2);

    for key_head in 0..num_key_heads {
        let q_start = q_base + key_head * key_head_dim;
        let k_start = k_base + key_head * key_head_dim;
        let value_start = key_head * value_dim_per_key;
        rows.extend((q_start..q_start + key_head_dim).map(LinearAttentionProjectionRowSource::Qkv));
        rows.extend((k_start..k_start + key_head_dim).map(LinearAttentionProjectionRowSource::Qkv));
        rows.extend(
            (v_base + value_start..v_base + value_start + value_dim_per_key)
                .map(LinearAttentionProjectionRowSource::Qkv),
        );
        rows.extend(
            (value_start..value_start + value_dim_per_key)
                .map(LinearAttentionProjectionRowSource::Z),
        );
    }
    Ok(rows)
}

fn linear_attention_ba_row_sources(
    num_key_heads: usize,
    num_value_heads: usize,
) -> Result<Vec<LinearAttentionProjectionRowSource>, WeightLoadError> {
    if num_key_heads == 0 || num_value_heads == 0 {
        return Err(WeightLoadError::InvalidLayer(
            "linear attention BA pack dimensions must be non-zero".to_string(),
        ));
    }
    if !num_value_heads.is_multiple_of(num_key_heads) {
        return Err(WeightLoadError::InvalidLayer(format!(
            "linear attention BA pack requires value heads divisible by key heads: {num_value_heads} vs {num_key_heads}"
        )));
    }

    let value_heads_per_key = num_value_heads / num_key_heads;
    let mut rows = Vec::with_capacity(num_value_heads * 2);
    for key_head in 0..num_key_heads {
        let value_start = key_head * value_heads_per_key;
        rows.extend(
            (value_start..value_start + value_heads_per_key)
                .map(LinearAttentionProjectionRowSource::B),
        );
        rows.extend(
            (value_start..value_start + value_heads_per_key)
                .map(LinearAttentionProjectionRowSource::A),
        );
    }
    Ok(rows)
}

#[cfg(test)]
fn gather_linear_attention_projection_rows<T: Copy>(
    sources: &[LinearAttentionProjectionRowSource],
    qkv: &[T],
    z: &[T],
    b: &[T],
    a: &[T],
) -> Result<Vec<T>, WeightLoadError> {
    sources
        .iter()
        .map(|source| match *source {
            LinearAttentionProjectionRowSource::Qkv(index) => qkv.get(index).copied(),
            LinearAttentionProjectionRowSource::Z(index) => z.get(index).copied(),
            LinearAttentionProjectionRowSource::B(index) => b.get(index).copied(),
            LinearAttentionProjectionRowSource::A(index) => a.get(index).copied(),
        })
        .collect::<Option<Vec<T>>>()
        .ok_or_else(|| {
            WeightLoadError::InvalidLayer(
                "linear attention projection pack row source exceeded input rows".to_string(),
            )
        })
}

/// Load a weight tensor together with its `.scales` and `.biases` siblings
/// if they exist in the safetensors map (MLX affine quantization format).
fn take_weight(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    role: NativeTensorRole,
    layer_index: Option<u32>,
    label: &str,
) -> Result<QuantizedWeight, WeightLoadError> {
    let spec = specs
        .iter()
        .find(|s| s.role == role && s.layer_index == layer_index)
        .ok_or_else(|| WeightLoadError::RoleMissing(format!("{label}[{layer_index:?}]")))?;
    take_weight_spec(name_map, spec)
}

/// Load a quantized or dense linear by its exact checkpoint tensor name.
///
/// Multimodal towers are intentionally retained as `Other` manifest roles, so
/// their loaders resolve the original names while still honoring each
/// tensor's manifest quantization metadata.
pub(crate) fn take_named_weight(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    name: &str,
) -> Result<QuantizedWeight, WeightLoadError> {
    let spec = specs
        .iter()
        .find(|spec| spec.name == name)
        .ok_or_else(|| WeightLoadError::TensorMissing(name.to_string()))?;
    take_weight_spec(name_map, spec)
}

fn take_weight_spec(
    name_map: &mut HashMap<String, MlxArray>,
    spec: &NativeTensorSpec,
) -> Result<QuantizedWeight, WeightLoadError> {
    let name = spec.name.clone();
    let weight = name_map
        .remove(&name)
        .ok_or_else(|| WeightLoadError::TensorMissing(name.clone()))?;

    // Co-located sidecars:
    // - `.scales` / `.biases` (plural): MLX group-quant metadata
    // - `.bias` (singular): dense Linear bias (e.g. SwitchLinear.bias [E, out])
    //   — must NOT be treated as affine group biases (mlx-lm switch_layers.py).
    let base = name.strip_suffix(".weight").unwrap_or(&name);
    let scales = name_map.remove(&format!("{base}.scales"));
    let quant_biases = name_map.remove(&format!("{base}.biases"));
    let linear_bias = name_map.remove(&format!("{base}.bias"));
    let has_quantization_sidecars = scales.is_some() || quant_biases.is_some();

    if !spec.source_quantized && has_quantization_sidecars {
        return Err(WeightLoadError::InvalidLayer(format!(
            "tensor {name} has MLX quantization sidecar tensors but source_quantized is false"
        )));
    }

    if spec.source_quantized && scales.is_none() {
        return Err(WeightLoadError::QuantizationMissing(format!(
            "{base}.scales"
        )));
    }
    if let Some(quantization) = spec.quantization.as_ref() {
        // These narrow to i32 for the MLX FFI; reject values that would wrap
        // or that no kernel supports instead of carrying garbage forward.
        if !(1..=32).contains(&quantization.bits)
            || quantization.group_size == 0
            || i32::try_from(quantization.group_size).is_err()
        {
            return Err(WeightLoadError::InvalidLayer(format!(
                "tensor {name} has unsupported quantization descriptor bits={} group_size={}",
                quantization.bits, quantization.group_size
            )));
        }
        // Affine dequantization needs group biases; a scales-only affine
        // tensor loads fine and then panics inside MLX on first use. The one
        // tolerated shape is the 4/32 pack that labels MXFP4 as affine.
        let affine = quantization.mode.is_empty() || quantization.mode == "affine";
        let mxfp4_compat = quantization.bits == 4 && quantization.group_size == 32;
        if affine && scales.is_some() && quant_biases.is_none() && !mxfp4_compat {
            return Err(WeightLoadError::QuantizationMissing(format!(
                "{base}.biases"
            )));
        }
    }

    Ok(
        QuantizedWeight::with_quantization(
            weight,
            scales,
            quant_biases,
            spec.quantization.as_ref(),
        )
        .with_linear_bias(linear_bias),
    )
}

fn try_take_weight(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    role: NativeTensorRole,
    layer_index: Option<u32>,
    label: &str,
) -> Result<Option<QuantizedWeight>, WeightLoadError> {
    if has_role(specs, role, layer_index) {
        take_weight(specs, name_map, role, layer_index, label).map(Some)
    } else {
        Ok(None)
    }
}

/// Load a plain (non-quantized) weight tensor or return None if not present.
fn try_take_plain(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    role: NativeTensorRole,
    layer_index: Option<u32>,
) -> Result<Option<MlxArray>, WeightLoadError> {
    let Some(spec) = specs
        .iter()
        .find(|s| s.role == role && s.layer_index == layer_index)
    else {
        return Ok(None);
    };
    // A plain role must not be backed by a quantized tensor: the packed
    // bytes would be consumed as dense values and the sidecars orphaned.
    if spec.source_quantized || spec.quantization.is_some() {
        return Err(WeightLoadError::InvalidLayer(format!(
            "tensor {} is quantized but role {role:?} is loaded as a plain tensor",
            spec.name
        )));
    }
    Ok(name_map.remove(&spec.name))
}

/// Load openai/gpt-oss native fused MXFP4 experts and sanitize to split
/// `gate_proj` / `up_proj` / `down_proj` — matching mlx-lm `gpt_oss.Model.sanitize`.
///
/// OpenAI tensors:
///   mlp.experts.gate_up_proj_blocks/scales  (fused, even/odd rows = gate/up)
///   mlp.experts.down_proj_blocks/scales
/// After sanitize (view u32 + flatten last two dims + de-interleave), weights
/// stay packed MXFP4 (`mode=mxfp4`) for `gather_qmm` — no BF16 expand.
fn load_gpt_oss_openai_mxfp4_split_experts(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
) -> Result<(QuantizedWeight, QuantizedWeight, QuantizedWeight), WeightLoadError> {
    let (gate_up_w, gate_up_s) = load_mxfp4_blocks_scales(
        specs,
        name_map,
        layer_index,
        NativeTensorRole::FfnGateUpExpsMxfp4Blocks,
        NativeTensorRole::FfnGateUpExpsMxfp4Scales,
        "gate_up_exps",
    )?;
    let (down_w, down_s) = load_mxfp4_blocks_scales(
        specs,
        name_map,
        layer_index,
        NativeTensorRole::FfnDownExpsMxfp4Blocks,
        NativeTensorRole::FfnDownExpsMxfp4Scales,
        "down_exps",
    )?;

    // De-interleave fused gate_up along the out-feature axis (dim -2):
    // even rows → gate, odd rows → up (mlx-lm gpt_oss.sanitize).
    let gate_w = contiguous(&slice_even_odd_out_rows(&gate_up_w, /*even=*/ true), None);
    let up_w = contiguous(&slice_even_odd_out_rows(&gate_up_w, /*even=*/ false), None);
    let gate_s = contiguous(&slice_even_odd_out_rows(&gate_up_s, /*even=*/ true), None);
    let up_s = contiguous(&slice_even_odd_out_rows(&gate_up_s, /*even=*/ false), None);

    // Optional dense expert biases (openai: gate_up_proj_bias / down_proj_bias).
    // mlx-lm renames and de-interleaves these to gate_proj.bias / up_proj.bias.
    let (gate_b, up_b, down_b) = take_gpt_oss_openai_expert_biases(specs, name_map, layer_index);

    eval(&[&gate_w, &up_w, &down_w, &gate_s, &up_s, &down_s]);
    if let Some(b) = &gate_b {
        eval(&[b]);
    }
    if let Some(b) = &up_b {
        eval(&[b]);
    }
    if let Some(b) = &down_b {
        eval(&[b]);
    }

    let mxfp4 = NativeTensorQuantization {
        mode: "mxfp4".to_string(),
        group_size: 32,
        bits: 4,
    };
    Ok((
        QuantizedWeight::with_quantization(gate_w, Some(gate_s), None, Some(&mxfp4))
            .with_linear_bias(gate_b),
        QuantizedWeight::with_quantization(up_w, Some(up_s), None, Some(&mxfp4))
            .with_linear_bias(up_b),
        QuantizedWeight::with_quantization(down_w, Some(down_s), None, Some(&mxfp4))
            .with_linear_bias(down_b),
    ))
}

/// Pull openai fused expert bias tensors and de-interleave gate_up bias.
fn take_gpt_oss_openai_expert_biases(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
) -> (Option<MlxArray>, Option<MlxArray>, Option<MlxArray>) {
    // Discover names from the blocks tensors we already mapped (same layer).
    let gate_up_blocks = specs.iter().find(|s| {
        s.role == NativeTensorRole::FfnGateUpExpsMxfp4Blocks && s.layer_index == layer_index
    });
    let down_blocks = specs.iter().find(|s| {
        s.role == NativeTensorRole::FfnDownExpsMxfp4Blocks && s.layer_index == layer_index
    });

    let mut gate_b = None;
    let mut up_b = None;
    if let Some(spec) = gate_up_blocks {
        // model.layers.N.mlp.experts.gate_up_proj_blocks → gate_up_proj_bias
        let bias_name = spec
            .name
            .replace("gate_up_proj_blocks", "gate_up_proj_bias");
        if let Some(bias) = name_map.remove(&bias_name) {
            // even/odd on last axis for bias [E, 2*inter] → [E, inter]
            let gate = contiguous(&slice_even_odd_last_axis(&bias, true), None);
            let up = contiguous(&slice_even_odd_last_axis(&bias, false), None);
            gate_b = Some(gate);
            up_b = Some(up);
        }
    }
    let down_b = down_blocks.and_then(|spec| {
        let bias_name = spec.name.replace("down_proj_blocks", "down_proj_bias");
        name_map.remove(&bias_name)
    });
    (gate_b, up_b, down_b)
}

/// Even/odd slice on the last axis (bias de-interleave: [..., 2*I] → [..., I]).
fn slice_even_odd_last_axis(x: &MlxArray, even: bool) -> MlxArray {
    let shape = x.shape();
    let ndim = shape.len();
    assert!(ndim >= 1);
    let last = ndim - 1;
    let n = shape[last];
    let start = if even { 0 } else { 1 };
    let mut starts = vec![0i32; ndim];
    let mut stops: Vec<i32> = shape.to_vec();
    let mut strides = vec![1i32; ndim];
    starts[last] = start;
    stops[last] = n;
    strides[last] = 2;
    slice(x, &starts, &stops, &strides, None)
}

fn load_mxfp4_blocks_scales(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
    blocks_role: NativeTensorRole,
    scales_role: NativeTensorRole,
    label: &str,
) -> Result<(MlxArray, MlxArray), WeightLoadError> {
    let blocks_name = specs
        .iter()
        .find(|s| s.role == blocks_role && s.layer_index == layer_index)
        .map(|s| s.name.clone())
        .ok_or_else(|| WeightLoadError::RoleMissing(format!("{label}_blocks[{layer_index:?}]")))?;
    let scales_name = specs
        .iter()
        .find(|s| s.role == scales_role && s.layer_index == layer_index)
        .map(|s| s.name.clone())
        .ok_or_else(|| WeightLoadError::RoleMissing(format!("{label}_scales[{layer_index:?}]")))?;

    let blocks = name_map
        .remove(&blocks_name)
        .ok_or(WeightLoadError::TensorMissing(blocks_name))?;
    let scales = name_map
        .remove(&scales_name)
        .ok_or(WeightLoadError::TensorMissing(scales_name))?;

    // Sanitize: u8 blocks → u32 view, flatten last two dims (mlx-lm gpt_oss.sanitize).
    let blocks_shape = blocks.shape();
    let last = blocks_shape.last().copied().unwrap_or(0);
    if blocks.dtype() != MlxDtype::Uint8 || blocks_shape.len() < 2 || last <= 0 || last % 4 != 0 {
        return Err(WeightLoadError::InvalidLayer(format!(
            "{label}_blocks[{layer_index:?}] must be a u8 tensor of rank >= 2 whose last dim is a multiple of 4, got {:?} {blocks_shape:?}",
            blocks.dtype()
        )));
    }
    let blocks_u32 = view(&blocks, MlxDtype::Uint32, None);
    let ndim = blocks_u32.ndim();
    let blocks_flat = flatten(&blocks_u32, (ndim - 2) as i32, (ndim - 1) as i32, None);
    Ok((blocks_flat, scales))
}

/// Slice even or odd rows along the expert out-feature axis (dim = ndim-2).
fn slice_even_odd_out_rows(x: &MlxArray, even: bool) -> MlxArray {
    let shape = x.shape();
    let ndim = shape.len();
    assert!(
        ndim >= 2,
        "gpt-oss expert tensor must be at least 2D, got {ndim}"
    );
    let out_axis = ndim - 2;
    let out = shape[out_axis];
    let start = if even { 0 } else { 1 };
    let mut starts = vec![0i32; ndim];
    let mut stops: Vec<i32> = shape.to_vec();
    let mut strides = vec![1i32; ndim];
    starts[out_axis] = start;
    stops[out_axis] = out;
    strides[out_axis] = 2;
    slice(x, &starts, &stops, &strides, None)
}

fn take_layer_norms(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer_index: Option<u32>,
) -> Result<(Option<MlxArray>, MlxArray), WeightLoadError> {
    // When FfnNorm (pre_feedforward_layernorm) is present, AttentionPostNorm
    // is a genuine post-attention norm applied before the residual add. When
    // FfnNorm is absent (Qwen3 and GLM4MoELite), AttentionPostNorm is the
    // pre-FFN norm applied after the attention residual.
    if has_role(specs, NativeTensorRole::FfnNorm, layer_index) {
        let attn_post_norm = try_take_plain(
            specs,
            name_map,
            NativeTensorRole::AttentionPostNorm,
            layer_index,
        )?;
        let ffn_norm = take_weight(
            specs,
            name_map,
            NativeTensorRole::FfnNorm,
            layer_index,
            "ffn_norm",
        )?
        .weight;
        Ok((attn_post_norm, ffn_norm))
    } else {
        let ffn_norm = take_weight(
            specs,
            name_map,
            NativeTensorRole::AttentionPostNorm,
            layer_index,
            "attention_post_norm",
        )?
        .weight;
        Ok((None, ffn_norm))
    }
}

fn has_role(specs: &[NativeTensorSpec], role: NativeTensorRole, layer_index: Option<u32>) -> bool {
    specs
        .iter()
        .any(|s| s.role == role && s.layer_index == layer_index)
}

#[derive(Debug, thiserror::Error)]
pub enum WeightLoadError {
    #[error("weight file not found or empty: {0}")]
    FileMissing(String),
    #[error("tensor not found: {0}")]
    TensorMissing(String),
    #[error("duplicate tensor across weight files: {0}")]
    DuplicateTensor(String),
    #[error("required tensor role missing: {0}")]
    RoleMissing(String),
    #[error("quantized tensor metadata missing: {0}")]
    QuantizationMissing(String),
    #[error("invalid layer tensor layout: {0}")]
    InvalidLayer(String),
    #[error("unsanitized weights: {0}")]
    UnsanitizedWeights(String),
    #[error("rotated checkpoint required but invalid: {0}")]
    RotatedCheckpointInvalid(String),
    #[error("pipeline weight loading does not support model family: {0}")]
    UnsupportedPipelineFamily(String),
    #[error("invalid pipeline rank assignment: {0}")]
    InvalidPipelineAssignment(String),
    #[error("invalid AXQuant vision sidecar: {0}")]
    VisionSidecarInvalid(String),
    #[error(transparent)]
    ExpertStream(#[from] crate::expert_stream::ExpertStreamError),
}

#[cfg(test)]
mod tests;
