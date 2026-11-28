pub(super) mod attention;
pub(super) mod deepseek_v4_attention;
pub(super) mod deepseek_v4_compressor;
pub(super) mod hyper_connection;
pub(super) mod linear_attention;
pub(super) mod mla;
pub(super) mod mlp;
pub(super) mod norm;
pub(crate) mod qwen4_exp_attention;
pub(crate) mod qwen4_exp_attention_gather;
pub(crate) mod qwen4_exp_attention_indexed;
pub(crate) mod qwen4_exp_fused;
pub(crate) mod qwen4_exp_gdn;
pub(crate) mod qwen4_exp_gdn_metal;
pub(crate) mod qwen4_exp_kv_history;
pub(crate) mod qwen4_exp_moe;
pub(crate) mod qwen4_exp_native_gdn;
pub(crate) mod qwen4_exp_native_hc_gemv;
pub(crate) mod qwen4_exp_native_hc_prefill;
pub(crate) mod qwen4_exp_native_moe_sum;
pub(crate) mod qwen4_exp_ple;
pub(crate) mod qwen4_exp_residual;
pub(super) mod rope;
pub(super) mod utils;
pub(crate) mod verify_qmm;

// Re-exports for model/mod.rs and families/ modules.
#[cfg(test)]
pub(crate) use attention::build_layer_masks;
pub(crate) use attention::{
    KVConcatBuffer, apply_neox_rope_cos_sin, attention_mask_array, attention_with_sinks,
    bidirectional_attention, build_layer_masks_for_forward, build_layer_masks_with_media_ranges,
    build_neox_rope_cos_sin, direct_qk_norm_rope_route_enabled_for_family,
    fixed_capacity_causal_mask, flatten_attention_output_bhsd, full_precision_attention,
    full_precision_attention_with_window, gemma4_prefill_maybe_async_first_kv, prepare_value_bhsd,
    prepare_value_bhsd_from_proj, prepare_value_bhsd_from_proj_flat, qk_norm_bhsd_from_proj,
    qk_norm_rope_bhsd_from_proj, qk_norm_rope_bhsd_from_proj_flat,
    qk_norm_rope_bhsd_from_proj_with_route, qwen_prefill_maybe_async_sdpa,
    qwen_prefill_maybe_eval_attn_input, qwen_prefill_maybe_last_query_q,
    qwen_prefill_maybe_last_token_bsh, qwen_prefill_maybe_last_token_flat, qwen_prefill_query_seq,
    rope_bhsd_batch_offset_safe, set_qwen_prefill_reuse_rope_active,
};
pub(crate) use deepseek_v4_attention::deepseek_v4_attention_forward;
pub(crate) use hyper_connection::{hc_head, hc_post, hc_pre};
pub(crate) use linear_attention::{
    LinearAttentionVerifyOutput, linear_attention_forward, linear_attention_forward_batched,
    linear_attention_forward_tree, linear_attention_forward_verify_functional,
    replay_linear_attention_mtp_prefix, set_qwen_la_exact_attn_norm,
    set_qwen_la_norm_qkvz_fuse_weights,
};
pub(crate) use mla::glm_mla_attention_forward;
pub(crate) use mlp::clear_worker_mlp_compile_caches;
pub(crate) use mlp::moe_router_deepseek_v4;
#[cfg(test)]
pub(crate) use mlp::per_layer_input_gate;
pub(crate) use mlp::switch_gather_inputs;
pub(crate) use mlp::{
    attention_output_projection, attention_output_projection_batched,
    attention_output_projection_with_post_norm, attention_output_projection_with_post_norm_policy,
    combine_gemma4_dual_path_outputs, ffn_swiglu, ffn_swiglu_batched, ffn_swiglu_plus_residual,
    ffn_swiglu_row_exact, flatten_compiled_moe_inputs, flatten_gemma4_dual_path_inputs,
    moe_experts_forward, moe_experts_forward_gemma4, moe_experts_forward_with_cloned_weights,
    moe_experts_forward_with_shared, moe_router_deepseek_v3, moe_router_gemma4, moe_router_glm,
    moe_router_gpt_oss, moe_router_qwen3, per_layer_input_gate_project, qkv_project,
    qkv_project_batched, qkv_project_embed, qkv_project_last_query,
    qkv_project_pos0_exact_rest_shared, qkv_project_row_exact, qkv_project_with_input_norm,
    qwen_compiled_split_verify_fa_o_proj_ffn, qwen_compiled_split_verify_ffn_plus_residual,
    shared_expert_forward,
};
pub(crate) use norm::rms_norm_opt;
pub(super) use rope::{build_linear_rope_freqs, build_llama3_rope_freqs, build_yarn_rope_freqs};
pub use utils::AxDraftMxfp4Projection;
pub(crate) use utils::Gemma4PrefillSkipLastFfnPackedGuard;
pub(crate) use utils::{
    ProjectionBatchPolicy, add_then_multiply_scalar, apply_final_logit_softcap,
    clear_prefill_dequant_dense_cache, packed_qkv_kv_head_count, qw, qw_gather, qw_with_policy,
    scale_hidden, set_qwen_prefill_dequant_dense_family, shape_element_count,
    squeeze_switch_singleton,
};
pub(crate) use utils::{
    ax_draft_gdn_input_graphs, scale_hidden_pub, with_ax_draft_selective_mxfp4,
};

// Additional re-exports used by test code (via `use super::*` in #[cfg(test)] mod).
#[cfg(test)]
pub(super) use attention::{attention_mask_key_len, bhsd_view_from_proj, qk_norm_bshd};
#[cfg(test)]
pub(super) use mla::{
    glm_mla_embed_q_decode, glm_mla_embed_q_prefill, glm_mla_project_and_cache_inputs,
    glm_mla_project_inputs, glm_mla_unembed_out,
};
#[cfg(test)]
pub(super) use mlp::{geglu, moe_router_glm_from_logits, swiglu};
#[cfg(test)]
pub(super) use utils::{QkvSlices, qkv_slices, scalar_like};
