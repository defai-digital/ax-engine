pub(crate) mod artifact_identity;
pub(crate) use ax_engine_core::artifact_path;
pub(crate) mod attention_mask;
pub mod batched_decode_certification;
pub mod batched_decode_policy;
pub mod batched_decode_session;
pub mod batched_kv_cache;
pub mod batched_linear_state;
pub mod batched_sampling;
mod dflash2;
mod dflash2_tree;
pub use dflash2::{DrafterPreview, drafter_preview};
pub(crate) mod diffusion;
mod disk_page_store;
pub mod disk_prefix_cache;
pub mod expert_stream;
pub mod fastpath;
pub mod gemma4_assistant_mtp;
pub(crate) mod gemma4_unified;
pub mod gemma4_vl;
pub mod generate;
pub(crate) mod hardware;
pub mod host_pressure;
pub mod idle_residency;
pub mod kv_block_pool;
pub mod kv_cache;
pub(crate) mod minicpm_v;
pub mod ncm;
pub(crate) mod nemotron_omni;
mod nemotron_omni_audio;
pub mod ngram_table;
pub mod qwen3_vl;
pub mod qwen4_exp_ngram;
pub mod qwen4_exp_qsa;
pub mod qwen4_moe;
#[cfg(any(test, feature = "qwen-replay-diagnostics"))]
#[doc(hidden)]
#[path = "qwen_mtp_logit_probe_tests.rs"]
pub mod qwen_mtp_logit_probe;
pub mod unlimited_ocr;
pub mod unlimited_ocr2;
mod unlimited_ocr_page_guard;
pub mod whisper;
mod whisper_mel;
mod whisper_tokenizer;

#[cfg(test)]
mod test_support;
#[cfg(test)]
mod vl_fixture_tests;
// Public for the kernel-dispatch probe binaries (`src/bin/`), like the
// sibling modules; not a stable external API.
pub mod flash_next_gdn;
pub mod linear_attention_ops;
pub mod mlx_gated_delta;
pub mod model;
pub mod mtp;
pub mod mtp_adaptive_gate;
pub mod ngram_accel;
pub(crate) mod paged_attention;
pub(crate) mod per_layer_compile;
pub mod pipeline;
#[doc(hidden)]
pub mod probes;
pub mod runner;
pub mod sampling;
pub mod speculation_profile;
mod tiel_memory_policy;
mod tiel_resident_budget;
pub mod weight_rotation;
pub mod weights;

pub mod diagnostics {
    pub use crate::model::profile::{
        EmbedProfileSnapshot, LinearAttentionProfileSnapshot, MoeProfileSnapshot,
        MoeRouterFusedSnapshot, take_embed_profile_snapshot,
        take_linear_attention_profile_snapshot, take_moe_profile_snapshot,
        take_moe_router_fused_snapshot,
    };
}

pub use fastpath::{MlxNumericsPreset, install_mlx_numerics_preset, mlx_numerics_preset_name};
pub use hardware::{
    NaxVerifyKernelStatus, nax_verify_kernel_status, nax_verify_kernel_status_with_port,
};
pub use runner::{MlxPrefixCacheStore, MlxRunner, MlxSharedWeightsCell, MtpSessionPolicy};
pub use whisper::{WhisperError, WhisperModel, WhisperTranscription};

/// Clear process-global compiled graphs and MLX allocator caches.
pub fn clear_process_caches() {
    per_layer_compile::clear_all_layer_decode_caches();
    mtp::clear_fixed_draft_compile_cache();
    mlx_sys::clear_cache();
}

/// Release compiled graphs owned by the calling worker after its sessions drop.
/// Sibling workers retain their graphs; thread-local tensors drop on thread exit.
pub fn clear_worker_compile_caches() {
    let thread = std::thread::current().id();
    per_layer_compile::clear_worker_layer_compile_caches(thread);
    mtp::clear_worker_draft_compile_cache(thread);
}
