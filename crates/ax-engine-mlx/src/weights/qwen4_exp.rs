//! Bounded dedicated weight loader for Qwen 3.8 Flash Next (`qwen4_exp`).
//!
//! Loads every resident tensor (everything except the n-gram lexical table)
//! through a name-filtered safetensors reader, so the 51B n-gram table
//! never enters this crate's resident working set. The table itself is
//! opened separately through [`crate::ngram_table::NgramTable`], which serves
//! bounded row gathers instead of a whole-tensor load. Construction never
//! reads a full n-gram row block; it only reads the small per-head hash
//! metadata buffers (`multipliers`, `head_offsets`, `head_vocab_sizes`).
//!
//! This module owns tensor resolution, path containment, checkpoint sanitize
//! transforms, and per-component construction. It does not own trunk
//! composition, request state, or top-level `ModelWeights` dispatch.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ax_engine_core::convert::qwen4_exp_layout::{
    Qwen4ExpAxquantNormClaim, Qwen4ExpNormClaim as NormClaim, Qwen4ExpNormGainForm as GainForm,
    qwen4_exp_axquant_norm_claim,
};
use ax_engine_core::{
    NativeModelArtifacts, NativeModelManifest, NativeTensorRole, NativeTensorSpec, WeightSanitize,
};
#[cfg(test)]
use mlx_sys::eval;
use mlx_sys::{
    DEFAULT_MAX_GATHER_BYTES, MlxArray, MlxDtype, SafetensorsNameFilter, add, astype, contiguous,
    load_safetensors_filtered, slice, transpose,
};

use crate::expert_stream::{ExpertQuantizationMode, ExpertQuantizationModes};
use crate::model::LinearAttentionConfig;
use crate::model::shared::qwen4_exp_attention::{
    Qwen4ExpAttention, Qwen4ExpAttentionConfig, Qwen4ExpAttentionWeights,
};
use crate::model::shared::qwen4_exp_gdn::{GdnGateActivation, Qwen4ExpGdn, Qwen4ExpGdnWeights};
use crate::model::shared::qwen4_exp_moe::{
    Qwen4ExpExpertWeights, Qwen4ExpMoe, Qwen4ExpMoeWeights, Qwen4ExpResidentExperts,
};
use crate::model::shared::qwen4_exp_ple::{Qwen4ExpPle, Qwen4ExpPleWeights};
use crate::model::shared::qwen4_exp_residual::{
    Qwen4ExpGatedResidual, Qwen4ExpGatedResidualWeights, Qwen4ExpStreamLayout,
};
use crate::ngram_table::NgramTable;
use crate::qwen4_exp_ngram::NgramLayout;
use crate::qwen4_exp_qsa::{QsaConfig, QsaIndexer, QsaIndexerWeights};

use super::{QuantizedWeight, WeightLoadError, take_weight, take_weight_spec, try_take_plain};

#[cfg(target_os = "macos")]
mod buffered_reader_policy;

const STARTUP_TRACE_TARGET: &str = "ax_engine_mlx::flash_next_startup";

pub(super) struct StartupTrace(Option<Instant>);

impl StartupTrace {
    pub(super) fn new() -> Self {
        Self(
            tracing::enabled!(target: STARTUP_TRACE_TARGET, tracing::Level::DEBUG)
                .then(Instant::now),
        )
    }

    fn elapsed(&mut self) -> Option<Duration> {
        let started = self.0.as_mut()?;
        let now = Instant::now();
        let elapsed = now.duration_since(*started);
        *started = now;
        Some(elapsed)
    }

    pub(super) fn phase(&mut self, phase: &'static str) {
        if let Some(elapsed) = self.elapsed() {
            tracing::debug!(target: STARTUP_TRACE_TARGET, phase,
                elapsed_us = elapsed.as_micros() as u64, "Flash Next startup phase");
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Qwen4ExpTargetSchedule {
    CanonicalSingleton,
    LegacyBatched,
    /// One target forward verifies up to three drafted tokens. Only the
    /// explicit `block` verifier selects this, and only for audited MXFP4.
    LegacyBlock,
    Unavailable(String),
}

/// Operator selection of the MTP target verifier for an audited MXFP4 trunk.
pub(crate) const MTP_VERIFIER_ENV: &str = "AX_FLASH_NEXT_MTP_VERIFIER";

/// `Canonical` (the default) verifies with two sequential one-token target
/// forwards, so output and retained state match direct decoding, but a round
/// reads the weights twice and cannot beat direct decoding. `Batched` verifies
/// with one two-token target forward and replays the primary on rejection.
/// `Block` verifies up to three drafted tokens in one target forward and
/// replays the accepted prefix when the block is not fully accepted. Both
/// opt-ins can retain batch-rounded state on a fully accepted round, so the
/// stream can diverge from direct decoding at near-tied logits. Neither grants
/// qualification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Qwen4ExpMtpVerifierSelection {
    #[default]
    Canonical,
    Batched,
    Block,
}

/// Unset or empty selects `Canonical`. Any other unrecognized value is an
/// error: an operator who asked for a verifier must not silently get another.
pub(crate) fn parse_mtp_verifier_selection(
    raw: Option<&str>,
) -> Result<Qwen4ExpMtpVerifierSelection, String> {
    match raw.map(str::trim) {
        None | Some("") | Some("canonical") => Ok(Qwen4ExpMtpVerifierSelection::Canonical),
        Some("batched") => Ok(Qwen4ExpMtpVerifierSelection::Batched),
        Some("block") => Ok(Qwen4ExpMtpVerifierSelection::Block),
        Some(other) => Err(format!(
            "invalid {MTP_VERIFIER_ENV} {other:?} (expected canonical, batched, or block)"
        )),
    }
}

/// Apply the operator selection to a format-derived schedule. `Batched` and
/// `Block` only relax an audited MXFP4 canonical schedule; affine trunks
/// already batch and stay on the length-2 verifier, and an unavailable
/// schedule stays unavailable.
fn select_target_schedule(
    schedule: Qwen4ExpTargetSchedule,
    selection: Result<Qwen4ExpMtpVerifierSelection, String>,
) -> Qwen4ExpTargetSchedule {
    match (schedule, selection) {
        (Qwen4ExpTargetSchedule::Unavailable(reason), _) => {
            Qwen4ExpTargetSchedule::Unavailable(reason)
        }
        (_, Err(reason)) => Qwen4ExpTargetSchedule::Unavailable(reason),
        (Qwen4ExpTargetSchedule::CanonicalSingleton, Ok(Qwen4ExpMtpVerifierSelection::Batched)) => {
            tracing::warn!(
                target: "ax_engine_mlx::weights",
                env = MTP_VERIFIER_ENV,
                "Flash Next MTP uses the batched verifier: output can diverge from direct \
                 decoding at near-tied logits; no qualification is granted"
            );
            Qwen4ExpTargetSchedule::LegacyBatched
        }
        (Qwen4ExpTargetSchedule::CanonicalSingleton, Ok(Qwen4ExpMtpVerifierSelection::Block)) => {
            tracing::warn!(
                target: "ax_engine_mlx::weights",
                env = MTP_VERIFIER_ENV,
                "Flash Next MTP uses the block verifier: up to three drafted tokens share one \
                 target forward; a fully accepted round retains batch-rounded state and can \
                 diverge from direct decoding at near-tied logits; no qualification is granted"
            );
            Qwen4ExpTargetSchedule::LegacyBlock
        }
        (schedule, Ok(_)) => schedule,
    }
}

/// All Flash Next weights: shared trunk pieces plus one entry per layer.
///
/// Bounded by construction: the n-gram table inside each [`Qwen4ExpPleBundle`]
/// serves rows on demand and is never materialized whole here.
pub(crate) struct Qwen4ExpWeights {
    pub(crate) target_schedule: Qwen4ExpTargetSchedule,
    pub(crate) token_embedding: QuantizedWeight,
    pub(crate) lm_head: QuantizedWeight,
    pub(crate) layout: Qwen4ExpStreamLayout,
    pub(crate) mixer: Qwen4ExpGatedResidual,
    pub(crate) layers: Vec<Qwen4ExpLayerWeights>,
    pub(crate) expert_stream: Option<Arc<crate::expert_stream::ExpertStackPager>>,
}

pub(crate) struct Qwen4ExpLayerWeights {
    pub(crate) attention_hc: Qwen4ExpGatedResidual,
    pub(crate) mlp_hc: Qwen4ExpGatedResidual,
    pub(crate) attention: Qwen4ExpAttentionBranch,
    pub(crate) moe: Qwen4ExpMoe,
    pub(crate) ple: Option<Qwen4ExpPleBundle>,
}

pub(crate) enum Qwen4ExpAttentionBranch {
    Gdn(Qwen4ExpGdn),
    Qsa(Qwen4ExpAttention),
}

impl Qwen4ExpWeights {
    /// Longest context at which a prefill chunk of `rows` tokens fits the
    /// index-score workspace of every sparse-attention layer.
    pub(crate) fn monolithic_score_context_limit(&self, rows: usize) -> usize {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.attention {
                Qwen4ExpAttentionBranch::Qsa(attention) => Some(
                    attention
                        .indexer()
                        .config()
                        .monolithic_score_context_limit(rows),
                ),
                Qwen4ExpAttentionBranch::Gdn(_) => None,
            })
            .min()
            .unwrap_or(usize::MAX)
    }
}

/// One PLE layer's injection operator plus its bounded n-gram row source.
pub(crate) struct Qwen4ExpPleBundle {
    pub(crate) operator: Qwen4ExpPle,
    pub(crate) table: NgramTable,
    pub(crate) layout: NgramLayout,
    /// Full PLE embedding width (`ple_embed_dim`), not the table's per-head
    /// row width used by [`NgramTable::open`].
    pub(crate) embedding_width: usize,
}

#[cfg(test)]
pub(crate) fn load(
    root: &Path,
    manifest: &NativeModelManifest,
) -> Result<Qwen4ExpWeights, WeightLoadError> {
    load_with_paging_policy(
        root,
        manifest,
        // Fail closed on an invalid AX_STREAM_EXPERTS rather than paging under
        // a silently substituted Auto.
        crate::expert_stream::stream_experts_mode_checked()?,
        crate::expert_stream::expert_layer_budget(),
    )
}

pub(crate) fn load_artifacts(
    artifacts: &NativeModelArtifacts,
    session_budget: Option<crate::expert_stream::SessionResidencyBudget>,
) -> Result<Qwen4ExpWeights, WeightLoadError> {
    load_with_schedule_admission(
        artifacts.root_dir(),
        artifacts.manifest(),
        // Admission path: an invalid AX_STREAM_EXPERTS must fail closed, not
        // silently page (or not) under a substituted Auto.
        crate::expert_stream::stream_experts_mode_checked()?,
        crate::expert_stream::expert_layer_budget(),
        audited_mx_format(artifacts),
        session_budget,
    )
}

fn audited_mx_format(artifacts: &NativeModelArtifacts) -> Option<ExpertQuantizationMode> {
    if artifacts.audited_qwen4_exp_mxfp4() {
        Some(ExpertQuantizationMode::Mxfp4)
    } else if artifacts.audited_qwen4_exp_mxfp8() {
        Some(ExpertQuantizationMode::Mxfp8)
    } else {
        None
    }
}

#[cfg(test)]
pub(crate) fn load_with_paging_policy(
    root: &Path,
    manifest: &NativeModelManifest,
    mode: crate::expert_stream::StreamExpertsMode,
    budget_layers: usize,
) -> Result<Qwen4ExpWeights, WeightLoadError> {
    // Lower-level callers include synthetic fixtures without product admission.
    // They may preserve legacy arithmetic without an audited MX envelope.
    let audited_mx =
        NativeModelArtifacts::from_manifest_and_root(root.to_path_buf(), manifest.clone())
            .ok()
            .and_then(|artifacts| audited_mx_format(&artifacts));
    load_with_schedule_admission(root, manifest, mode, budget_layers, audited_mx, None)
}

/// Bytes of the whole n-gram lexical table, which this loader never makes
/// resident.
///
/// The table is quantized per shard, so it reaches the manifest as several
/// specs: the `...ngram_embedding.shards.N.weight` entries carry the
/// [`NativeTensorRole::NgramEmbedding`] role, while their `.scales`/`.biases`
/// sidecars do not. Matching the name segment as well as the role prices the
/// whole table (57.6 GB on the Flash Next 6-bit pack, not the 51.2 GB of
/// weights alone), which is what Auto admission must discount to keep a pack
/// that fits residency-resident.
pub(crate) fn never_loaded_ngram_bytes(tensors: &[NativeTensorSpec]) -> u64 {
    tensors
        .iter()
        .filter(|spec| is_ngram_table_tensor(spec))
        .map(|spec| spec.length_bytes)
        .fold(0u64, u64::saturating_add)
}

/// Whether `spec` belongs to the disk-served n-gram table.
///
/// PLE head metadata (`ngram_heads_offsets`, `ngram_heads_vocab_sizes`) is
/// resident and deliberately does not match.
pub(crate) fn is_ngram_table_tensor(spec: &NativeTensorSpec) -> bool {
    spec.role == NativeTensorRole::NgramEmbedding || spec.name.contains("ngram_embedding")
}

fn load_with_schedule_admission(
    root: &Path,
    manifest: &NativeModelManifest,
    mode: crate::expert_stream::StreamExpertsMode,
    budget_layers: usize,
    audited_mx: Option<ExpertQuantizationMode>,
    session_budget: Option<crate::expert_stream::SessionResidencyBudget>,
) -> Result<Qwen4ExpWeights, WeightLoadError> {
    let mut startup = StartupTrace::new();
    if !matches!(manifest.model_family.as_str(), "qwen4_exp" | "qwen4_moe") {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp loader requires model_family qwen4_exp, got {:?}",
            manifest.model_family
        )));
    }
    if matches!(manifest.weight_sanitize, WeightSanitize::HfLayerNormsOnly) {
        return Err(WeightLoadError::UnsanitizedWeights(
            "qwen4_exp does not support weight_sanitize=HfLayerNormsOnly".to_string(),
        ));
    }
    // Metadata only, and before any safetensors read. Kill switch
    // `AX_FLASH_NEXT_NORM_CONTRACT=0` (process restart) restores the legacy
    // loader, which treated an omitted weight_sanitize as already folded.
    let norm_contract = resolve_norm_gain_contract(
        root,
        manifest,
        manifest.model_family == "qwen4_moe" || norm_contract_enforced(),
    )?;
    // The n-gram table is served by row gathers and never loaded, so
    // admission prices only what is resident (ADR-044; see the fastpath flag).
    let never_loaded_bytes = if crate::fastpath::expert_stream_discount_ngram_enabled() {
        never_loaded_ngram_bytes(&manifest.tensors)
    } else {
        0
    };
    // Priced Auto admission: the session's admitted KV pool, hybrid state and
    // prefill chunk, plus this pack's disk-served table. `AX_MLX_PRICED_MEMORY=0`
    // restores the legacy fixed-headroom formula inside the resolver.
    let residency_context = crate::expert_stream::session_auto_residency_context(
        crate::expert_stream::auto_residency_context(),
        never_loaded_bytes,
    );
    let stream_manifest = crate::expert_stream::resolve_expert_stream_with_plan(
        mode,
        crate::expert_stream::ExpertStreamManifest::read_from_dir(root)?.map(|file| {
            crate::expert_stream::discount_never_loaded_bytes(file, never_loaded_bytes)
        }),
        || {
            crate::expert_stream::infer_layer_stack_manifest(
                &manifest.tensors,
                manifest.moe.experts_per_token.unwrap_or(1),
            )
            .map(|inferred| {
                crate::expert_stream::discount_never_loaded_bytes(inferred, never_loaded_bytes)
            })
        },
        crate::expert_stream::unified_memory_bytes(),
        Some(&residency_context),
    )?;
    let canonical_root = root.canonicalize().map_err(|e| {
        WeightLoadError::FileMissing(format!("cannot resolve root {}: {e}", root.display()))
    })?;
    // One parse of model.safetensors.index.json serves paging validation,
    // resident selection and the schedule step below.
    let weight_index = read_weight_index(root, &canonical_root)?;

    let (streamed_layers, quantization_modes) = stream_manifest
        .as_ref()
        .map(|stream| {
            validate_expert_paging_contract(
                root,
                &canonical_root,
                weight_index.as_ref(),
                &manifest.tensors,
                manifest.moe.experts_per_token.unwrap_or(1),
                stream,
            )
        })
        .transpose()?
        .unwrap_or_default();
    let stream_skip = stream_manifest
        .as_ref()
        .map(crate::expert_stream::streamed_skip_names)
        .unwrap_or_default();
    let schedule_modes = quantization_modes.clone();
    let expert_stream = stream_manifest
        .map(|stream| {
            crate::expert_stream::ExpertStackPager::new_with_quantization_modes(
                Arc::new(stream),
                root.to_path_buf(),
                budget_layers,
                quantization_modes,
            )
            .map(Arc::new)
        })
        .transpose()?;
    startup.phase("trunk_admission");
    let specs = manifest.tensors.as_slice();
    let resident_reader = select_resident_reader(
        audited_mx,
        expert_stream.is_some(),
        crate::fastpath::flash_next_aligned_buffered_override(),
        crate::fastpath::flash_next_aligned_nocache(),
        session_budget,
    );
    let mut name_map = load_resident_tensors(
        root,
        &canonical_root,
        weight_index.as_ref(),
        manifest,
        &stream_skip,
        resident_reader,
    )?;
    startup.phase("resident_tensors");
    let mut schedule_index = weight_index.unwrap_or_default();
    let verifier = parse_mtp_verifier_selection(std::env::var(MTP_VERIFIER_ENV).ok().as_deref())
        .and_then(|selection| {
            if audited_mx == Some(ExpertQuantizationMode::Mxfp8)
                && selection != Qwen4ExpMtpVerifierSelection::Canonical
            {
                Err("Flash Next MXFP8 requires the canonical MTP verifier".into())
            } else {
                Ok(selection)
            }
        });
    let target_schedule = match admit_implicit_affine_sidecars(
        root,
        &canonical_root,
        specs,
        &streamed_layers,
        &schedule_modes,
        &mut schedule_index,
    ) {
        Ok(_header_readers) => select_target_schedule(
            classify_target_schedule(
                audited_mx,
                specs,
                &name_map,
                &streamed_layers,
                &schedule_modes,
                Some(&schedule_index),
            ),
            verifier,
        ),
        Err(reason) => Qwen4ExpTargetSchedule::Unavailable(reason),
    };
    apply_norm_gain_contract(norm_contract, &manifest.tensors, &mut name_map)?;
    startup.phase("trunk_weight_contract");

    let hidden = as_usize(manifest.hidden_size, "hidden_size")?;
    let query_heads = as_usize(manifest.attention_head_count, "attention_head_count")?;
    let kv_heads = as_usize(manifest.kv_head_count, "kv_head_count")?;
    let head_dim = as_usize(manifest.attention_head_dim, "attention_head_dim")?;
    let rope_base = manifest.rope_theta.map(|v| v as f32).unwrap_or(10_000.0);
    let rms_eps = manifest.rms_norm_eps.unwrap_or(1e-6);
    let factor = require_f32(manifest.partial_rotary_factor, "partial_rotary_factor")?;
    let rotary_dim = as_usize(
        (manifest.attention_head_dim as f32 * factor) as u32,
        "rotary_dim",
    )?;

    let cfg = &manifest.qwen4_exp;
    let gate_activation = GdnGateActivation::from_name(cfg.output_gate_type.as_deref())
        .map_err(WeightLoadError::InvalidLayer)?;
    let hc_count = as_usize(require_u32(cfg.hc_count, "hc_count")?, "hc_count")?;
    let hc_lowrank = as_usize(require_u32(cfg.hc_lowrank, "hc_lowrank")?, "hc_lowrank")?;
    let layout = Qwen4ExpStreamLayout::new(hc_count, hidden)
        .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp stream layout: {e}")))?;

    let indexer_budget = as_usize(
        require_u32(cfg.indexer_budget, "indexer_budget")?,
        "indexer_budget",
    )?;
    let indexer_ratio = as_usize(
        require_u32(cfg.indexer_compress_ratio, "indexer_compress_ratio")?,
        "indexer_compress_ratio",
    )?;
    let indexer_head_dim = as_usize(
        require_u32(cfg.indexer_head_dim, "indexer_head_dim")?,
        "indexer_head_dim",
    )?;
    let indexer_n_heads = as_usize(
        require_u32(cfg.indexer_n_heads, "indexer_n_heads")?,
        "indexer_n_heads",
    )?;
    let indexer_kv_heads = as_usize(
        require_u32(cfg.indexer_kv_heads, "indexer_kv_heads")?,
        "indexer_kv_heads",
    )?;

    let qsa_config = QsaConfig::new(
        indexer_n_heads,
        indexer_kv_heads,
        indexer_head_dim,
        rotary_dim,
        indexer_ratio,
        indexer_budget,
        hidden,
        rms_eps,
        rope_base,
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp qsa config: {e}")))?;

    let main_attn_config = Qwen4ExpAttentionConfig::new(
        hidden,
        query_heads,
        kv_heads,
        head_dim,
        rotary_dim,
        rope_base,
        rms_eps,
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp attention config: {e}")))?;

    let la = &manifest.linear_attention;
    let key_head_dim = as_usize(
        require_u32(la.key_head_dim, "linear_attention.key_head_dim")?,
        "linear_attention.key_head_dim",
    )?;
    let (q_scale, k_scale) = crate::linear_attention_ops::linear_attention_qk_scale(key_head_dim);
    let la_config = LinearAttentionConfig {
        full_attention_interval: as_usize(
            require_u32(
                la.resolved_full_attention_interval(&manifest.model_family),
                "linear_attention.full_attention_interval",
            )?,
            "linear_attention.full_attention_interval",
        )?,
        num_value_heads: as_usize(
            require_u32(la.num_value_heads, "linear_attention.num_value_heads")?,
            "linear_attention.num_value_heads",
        )?,
        num_key_heads: as_usize(
            require_u32(la.num_key_heads, "linear_attention.num_key_heads")?,
            "linear_attention.num_key_heads",
        )?,
        key_head_dim,
        value_head_dim: as_usize(
            require_u32(la.value_head_dim, "linear_attention.value_head_dim")?,
            "linear_attention.value_head_dim",
        )?,
        conv_kernel_dim: as_usize(
            require_u32(la.conv_kernel_dim, "linear_attention.conv_kernel_dim")?,
            "linear_attention.conv_kernel_dim",
        )?,
        q_scale,
        k_scale,
    };

    let expert_count = as_usize(
        require_u32(manifest.moe.expert_count, "moe.expert_count")?,
        "moe.expert_count",
    )?;
    let top_k = as_usize(
        require_u32(manifest.moe.experts_per_token, "moe.experts_per_token")?,
        "moe.experts_per_token",
    )?;
    let expert_intermediate = as_usize(
        require_u32(
            manifest.moe.expert_intermediate_size,
            "moe.expert_intermediate_size",
        )?,
        "moe.expert_intermediate_size",
    )?;
    let normalize_top_k = manifest.moe_norm_topk_prob;

    let ple_layer_ids = &cfg.ple_layer_ids;
    let eos = if ple_layer_ids.is_empty() {
        None
    } else {
        Some(resolve_eos_token(root, manifest.vocab_size)?)
    };
    // PLE / n-gram geometry is only required when some layer carries a PLE
    // bundle; a checkpoint with an empty `ple_layer_ids` needs none of it.
    let ple_params = if ple_layer_ids.is_empty() {
        None
    } else {
        Some((
            require_u32(cfg.ple_embed_dim, "ple_embed_dim")?,
            as_usize(
                require_u32(cfg.ple_conv_kernel_size, "ple_conv_kernel_size")?,
                "ple_conv_kernel_size",
            )?,
            require_u32(cfg.ngram_size, "ngram_size")?,
            require_u32(cfg.heads_per_ngram, "heads_per_ngram")?,
        ))
    };

    let token_embedding = take_weight(
        specs,
        &mut name_map,
        NativeTensorRole::TokenEmbedding,
        None,
        "token_embedding",
    )?;
    let has_explicit_lm_head = spec_present(specs, NativeTensorRole::LmHead, None);
    let lm_head = if manifest.tie_word_embeddings && !has_explicit_lm_head {
        let mut tied = QuantizedWeight::new(
            token_embedding.weight.clone(),
            token_embedding.scales.clone(),
            token_embedding.biases.clone(),
        );
        tied.group_size = token_embedding.group_size;
        tied.bits = token_embedding.bits;
        tied.mode = token_embedding.mode.clone();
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

    let mixer = take_gated_residual(
        specs,
        &mut name_map,
        None,
        layout,
        hc_lowrank,
        rms_eps,
        NativeTensorRole::Qwen4ExpHcMixerNorm,
        NativeTensorRole::Qwen4ExpHcMixerMixDown,
        NativeTensorRole::Qwen4ExpHcMixerMixUp,
        None,
        "hc_mixer",
    )?;

    let mut layers = Vec::with_capacity(as_usize(manifest.layer_count, "layer_count")?);
    for layer in 0..manifest.layer_count {
        let attention_hc = take_gated_residual(
            specs,
            &mut name_map,
            Some(layer),
            layout,
            hc_lowrank,
            rms_eps,
            NativeTensorRole::Qwen4ExpAttnHcNorm,
            NativeTensorRole::Qwen4ExpAttnHcMixDown,
            NativeTensorRole::Qwen4ExpAttnHcMixUp,
            Some(NativeTensorRole::Qwen4ExpAttnHcInject),
            "attn_hc",
        )?;
        let mlp_hc = take_gated_residual(
            specs,
            &mut name_map,
            Some(layer),
            layout,
            hc_lowrank,
            rms_eps,
            NativeTensorRole::Qwen4ExpMlpHcNorm,
            NativeTensorRole::Qwen4ExpMlpHcMixDown,
            NativeTensorRole::Qwen4ExpMlpHcMixUp,
            Some(NativeTensorRole::Qwen4ExpMlpHcInject),
            "mlp_hc",
        )?;

        let attention = match layer_kind(manifest, layer)? {
            Qwen4ExpLayerKind::LinearAttention => Qwen4ExpAttentionBranch::Gdn(build_gdn(
                specs,
                &mut name_map,
                layer,
                hidden,
                la_config.clone(),
                rms_eps,
                gate_activation,
            )?),
            Qwen4ExpLayerKind::Attention => Qwen4ExpAttentionBranch::Qsa(build_qsa_attention(
                specs,
                &mut name_map,
                layer,
                main_attn_config,
                qsa_config,
            )?),
        };

        let moe = build_moe(
            specs,
            &mut name_map,
            layer,
            hidden,
            expert_count,
            expert_intermediate,
            top_k,
            normalize_top_k,
            expert_stream
                .as_ref()
                .filter(|_| streamed_layers.contains(&layer)),
        )?;

        let ple = if ple_layer_ids.contains(&(layer + 1)) {
            let (ple_embed_dim, ple_kernel, ngram_size, heads_per_ngram) =
                ple_params.ok_or_else(|| {
                    WeightLoadError::InvalidLayer(format!(
                        "qwen4_exp layer {layer}: ple layer has no PLE geometry"
                    ))
                })?;
            let eos = eos.ok_or_else(|| {
                WeightLoadError::InvalidLayer(format!(
                    "qwen4_exp layer {layer}: ple layer requires an eos token but none was resolved"
                ))
            })?;
            Some(build_ple_bundle(
                root,
                specs,
                &mut name_map,
                layer,
                manifest.vocab_size,
                eos,
                hc_count,
                hidden,
                ple_embed_dim,
                ple_kernel,
                ngram_size,
                heads_per_ngram,
                rms_eps,
            )?)
        } else {
            None
        };

        layers.push(Qwen4ExpLayerWeights {
            attention_hc,
            mlp_hc,
            attention,
            moe,
            ple,
        });
    }

    startup.phase("trunk_assembly");
    Ok(Qwen4ExpWeights {
        target_schedule,
        token_embedding,
        lm_head,
        layout,
        mixer,
        layers,
        expert_stream,
    })
}

/// Preserve legacy colocated affine sidecars without loading expert payloads.
/// Open each needed shard header once, selecting only the affected projections.
fn admit_implicit_affine_sidecars(
    root: &Path,
    canonical_root: &Path,
    specs: &[NativeTensorSpec],
    streamed_layers: &HashSet<u32>,
    modes: &ExpertQuantizationModes,
    index: &mut HashMap<String, PathBuf>,
) -> Result<Vec<mlx_sys::SafetensorsRowReader>, String> {
    let indexed =
        |name: &str| index.contains_key(name) || specs.iter().any(|spec| spec.name == name);
    let affected: Vec<_> = specs
        .iter()
        .filter(|spec| {
            let base = spec.name.strip_suffix(".weight").unwrap_or(&spec.name);
            spec.layer_index
                .is_some_and(|layer| streamed_layers.contains(&layer))
                && modes.get(&spec.name) == Some(&ExpertQuantizationMode::Affine)
                && spec.quantization.is_some()
                && (!indexed(&format!("{base}.scales")) || !indexed(&format!("{base}.biases")))
        })
        .collect();
    let mut shards = std::collections::BTreeMap::<PathBuf, HashSet<String>>::new();
    let mut bindings = HashMap::new();
    for spec in &affected {
        let base = spec.name.strip_suffix(".weight").unwrap_or(&spec.name);
        for name in [
            spec.name.clone(),
            format!("{base}.scales"),
            format!("{base}.biases"),
        ] {
            let file = if let Some(file) = index.get(&name) {
                file.clone()
            } else {
                let file = specs
                    .iter()
                    .find(|entry| entry.name == name)
                    .map_or(&spec.file, |entry| &entry.file);
                resolve_in_root(root, canonical_root, file).map_err(|error| error.to_string())?
            };
            shards.entry(file.clone()).or_default().insert(name.clone());
            bindings.insert(name, file);
        }
    }
    let mut readers = HashMap::new();
    for (file, names) in shards {
        let mut names: Vec<_> = names.iter().map(String::as_str).collect();
        names.sort_unstable();
        readers.insert(
            file.clone(),
            mlx_sys::SafetensorsRowReader::open_selected_stacks(
                &file,
                &names,
                DEFAULT_MAX_GATHER_BYTES,
            )?,
        );
    }
    let metadata = |name: &str| {
        bindings
            .get(name)
            .and_then(|file| readers.get(file))
            .and_then(|reader| reader.tensor_meta(name))
            .ok_or_else(|| format!("missing affine expert header {name}"))
    };
    for spec in affected {
        let base = spec.name.strip_suffix(".weight").unwrap_or(&spec.name);
        let weight = metadata(&spec.name)?;
        let scales = metadata(&format!("{base}.scales"))?;
        let biases = metadata(&format!("{base}.biases"))?;
        let quant = spec
            .quantization
            .as_ref()
            .ok_or("missing affine expert quantization")?;
        let columns_per_group = u64::from(quant.bits) * u64::from(quant.group_size);
        let packed_bits = spec
            .shape
            .last()
            .copied()
            .unwrap_or(0)
            .checked_mul(32)
            .ok_or("affine expert width overflow")?;
        if weight.dtype != MlxDtype::Uint32
            || quant.mode != "affine"
            || !matches!(quant.bits, 2 | 4 | 6 | 8)
            || columns_per_group == 0
            || packed_bits == 0
            || packed_bits % columns_per_group != 0
            || weight
                .shape
                .iter()
                .map(|&dim| dim as u64)
                .collect::<Vec<_>>()
                != spec.shape
        {
            return Err(format!(
                "{} has a discordant affine expert header",
                spec.name
            ));
        }
        let mut expected = weight.shape;
        let last = expected
            .last_mut()
            .ok_or("affine expert header has no columns")?;
        *last = i32::try_from(packed_bits / columns_per_group)
            .map_err(|_| "affine scale width overflow")?;
        if scales.shape != expected
            || biases.shape != expected
            || scales.dtype != biases.dtype
            || !matches!(
                scales.dtype,
                MlxDtype::Float16 | MlxDtype::Bfloat16 | MlxDtype::Float32
            )
        {
            return Err(format!(
                "{} has discordant affine scales/group biases",
                spec.name
            ));
        }
    }
    index.extend(bindings);
    Ok(readers.into_values().collect())
}

/// Inspect resolved metadata and array handles only. Expert payloads and n-gram
/// rows must not be loaded or evaluated to choose the target schedule.
fn classify_target_schedule(
    audited_mx: Option<ExpertQuantizationMode>,
    specs: &[NativeTensorSpec],
    resident: &HashMap<String, MlxArray>,
    streamed_layers: &HashSet<u32>,
    streamed_modes: &ExpertQuantizationModes,
    index: Option<&HashMap<String, PathBuf>>,
) -> Qwen4ExpTargetSchedule {
    let classify = || -> Result<bool, String> {
        let mut has_mx = false;
        let matches_audited =
            |mode: &str| audited_mx.is_some_and(|expected| expected.as_str() == mode);
        // AXQuant 3.x stores 8-bit protection floors beside MXFP4 experts as
        // MXFP8/group32 (AXQ-070); expert tensors must still match the pack.
        let admits = |role: NativeTensorRole, mode: &str| {
            matches_audited(mode)
                || (audited_mx == Some(ExpertQuantizationMode::Mxfp4)
                    && mode == "mxfp8"
                    && !role.is_routed_expert_projection())
        };
        let indexed = |name: &str| {
            index.is_some_and(|map| map.contains_key(name))
                || specs.iter().any(|spec| spec.name == name)
        };
        for spec in specs.iter().filter(|spec| {
            is_trunk_resident_role(spec.role) || spec.role == NativeTensorRole::NgramEmbedding
        }) {
            if let Some(quant) = &spec.quantization
                && quant.mode != "affine"
            {
                if !admits(spec.role, &quant.mode) {
                    return Err(format!(
                        "{} has an unsupported target quantization mode",
                        spec.name
                    ));
                }
                has_mx = true;
            }
            if spec.role == NativeTensorRole::NgramEmbedding {
                // The bounded table loader and core protected-format contract
                // own this role. Never open its data to classify the verifier.
                continue;
            }
            let base = spec.name.strip_suffix(".weight").unwrap_or(&spec.name);
            let expert = spec.role.is_routed_expert_projection();
            if expert
                && spec
                    .layer_index
                    .is_some_and(|layer| streamed_layers.contains(&layer))
            {
                let mode = streamed_modes
                    .get(&spec.name)
                    .ok_or_else(|| format!("{} lacks a validated pager mode", spec.name))?;
                if let Some(quant) = &spec.quantization {
                    let scales = indexed(&format!("{base}.scales"));
                    let biases = indexed(&format!("{base}.biases"));
                    let consistent = match mode {
                        ExpertQuantizationMode::Mxfp4 | ExpertQuantizationMode::Mxfp8 => {
                            let bits = if *mode == ExpertQuantizationMode::Mxfp4 {
                                4
                            } else {
                                8
                            };
                            quant.mode == mode.as_str()
                                && quant.bits == bits
                                && quant.group_size == 32
                                && scales
                                && !biases
                        }
                        ExpertQuantizationMode::Affine => {
                            quant.mode == "affine" && scales && biases
                        }
                    };
                    if !consistent {
                        return Err(format!(
                            "{} has incomplete or discordant pager sidecars",
                            spec.name
                        ));
                    }
                } else if spec.source_quantized || *mode != ExpertQuantizationMode::Affine {
                    return Err(format!("{} has a discordant dense pager mode", spec.name));
                }
                continue;
            }
            // Use the same resolver as component construction on shallow array
            // handles, including its scales/group-bias/dense-bias distinction.
            let mut parts = HashMap::new();
            for name in [
                spec.name.clone(),
                format!("{base}.scales"),
                format!("{base}.biases"),
                format!("{base}.bias"),
            ] {
                if let Some(array) = resident.get(&name) {
                    parts.insert(name, array.clone());
                }
            }
            let resolved = take_weight_spec(&mut parts, spec).map_err(|error| error.to_string())?;
            if !resolved.is_quantized() {
                continue;
            }
            if resolved.weight.dtype() != MlxDtype::Uint32 {
                return Err(format!("{} has non-U32 quantized storage", spec.name));
            }
            let mx = match resolved.mlx_quantization_mode() {
                mlx_sys::MlxQuantizationMode::Mxfp4 => Some(("mxfp4", 4)),
                mlx_sys::MlxQuantizationMode::Mxfp8 => Some(("mxfp8", 8)),
                _ => None,
            };
            if let Some((mode, bits)) = mx {
                has_mx = true;
                let shape = resolved.weight.shape();
                let mut scale_shape = shape.clone();
                let packed_cols = scale_shape
                    .last_mut()
                    .ok_or_else(|| format!("{} has no quantized columns", spec.name))?;
                let aligned = *packed_cols > 0 && *packed_cols % bits == 0;
                *packed_cols /= bits;
                if !admits(spec.role, mode)
                    || resolved.mode != mode
                    || resolved.bits != bits
                    || resolved.group_size != 32
                    || resolved.biases.is_some()
                    || resolved.scales.as_ref().map(MlxArray::dtype) != Some(MlxDtype::Uint8)
                    || !aligned
                    || !matches!(shape.len(), 2 | 3)
                    || resolved.scales.as_ref().map(MlxArray::shape) != Some(scale_shape)
                {
                    return Err(format!(
                        "{} resolves outside the admitted {mode} contract",
                        spec.name
                    ));
                }
            } else if !resolved.is_affine_quantized() {
                return Err(format!(
                    "{} has an unclassified resolved target mode",
                    spec.name
                ));
            }
        }
        Ok(has_mx)
    };
    match classify() {
        Ok(true) if audited_mx.is_some() => Qwen4ExpTargetSchedule::CanonicalSingleton,
        Ok(false) if audited_mx.is_none() => Qwen4ExpTargetSchedule::LegacyBatched,
        Ok(_) => Qwen4ExpTargetSchedule::Unavailable(
            "Flash Next resolved target format does not match audited MX admission".into(),
        ),
        Err(reason) => Qwen4ExpTargetSchedule::Unavailable(reason),
    }
}

pub(super) enum Qwen4ExpLayerKind {
    LinearAttention,
    Attention,
}

pub(super) fn layer_kind(
    manifest: &NativeModelManifest,
    layer: u32,
) -> Result<Qwen4ExpLayerKind, WeightLoadError> {
    let kind = manifest.layer_types.get(layer as usize).ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!(
            "qwen4_exp layer {layer}: missing layer_types entry"
        ))
    })?;
    match kind.as_str() {
        "linear_attention" => Ok(Qwen4ExpLayerKind::LinearAttention),
        "full_attention" | "qwen_sparse_attention" => Ok(Qwen4ExpLayerKind::Attention),
        other => Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp layer {layer}: unsupported layer_types entry {other:?}"
        ))),
    }
}

fn spec_present(specs: &[NativeTensorSpec], role: NativeTensorRole, layer: Option<u32>) -> bool {
    specs
        .iter()
        .any(|s| s.role == role && s.layer_index == layer)
}

pub(super) fn as_usize(value: u32, field: &str) -> Result<usize, WeightLoadError> {
    usize::try_from(value)
        .map_err(|_| WeightLoadError::InvalidLayer(format!("qwen4_exp {field} does not fit usize")))
}

pub(super) fn require_u32(value: Option<u32>, field: &str) -> Result<u32, WeightLoadError> {
    value.ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp manifest is missing {field}"))
    })
}

pub(super) fn require_f32(value: Option<f32>, field: &str) -> Result<f32, WeightLoadError> {
    value.ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp manifest is missing {field}"))
    })
}

/// Read `config.json` and resolve `text_config.eos_token_id` (a plain integer
/// or a single-element list). The manifest carries no tokenizer/EOS field for
/// `qwen4_exp`, so this is the only source; a missing or out-of-vocab value
/// fails closed rather than defaulting to token 0.
fn resolve_eos_token(root: &Path, vocab: u32) -> Result<u32, WeightLoadError> {
    let config_path = root.join("config.json");
    let bytes = std::fs::read(&config_path).map_err(|e| {
        WeightLoadError::FileMissing(format!("cannot read {}: {e}", config_path.display()))
    })?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
        WeightLoadError::InvalidLayer(format!("cannot parse {}: {e}", config_path.display()))
    })?;
    let text_config = value.get("text_config").ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!("{} is missing text_config", config_path.display()))
    })?;
    let eos_field = text_config.get("eos_token_id").ok_or_else(|| {
        WeightLoadError::InvalidLayer(
            "qwen4_exp config.json text_config.eos_token_id is required".to_string(),
        )
    })?;
    let invalid_value = || {
        WeightLoadError::InvalidLayer(
            "qwen4_exp eos_token_id must be a nonnegative integer or a single-element list"
                .to_string(),
        )
    };
    let eos_u64 = match eos_field {
        serde_json::Value::Number(n) => n.as_u64().ok_or_else(invalid_value)?,
        serde_json::Value::Array(items) => {
            if items.len() != 1 {
                return Err(WeightLoadError::InvalidLayer(format!(
                    "qwen4_exp eos_token_id list must have exactly one entry, got {}",
                    items.len()
                )));
            }
            items[0].as_u64().ok_or_else(invalid_value)?
        }
        _ => return Err(invalid_value()),
    };
    let eos = u32::try_from(eos_u64).map_err(|_| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp eos_token_id {eos_u64} exceeds u32"))
    })?;
    if eos >= vocab {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp eos_token_id {eos} exceeds vocab_size {vocab}"
        )));
    }
    Ok(eos)
}

pub(super) fn resolve_in_root(
    root: &Path,
    canonical_root: &Path,
    relative: &Path,
) -> Result<PathBuf, WeightLoadError> {
    crate::artifact_path::resolve_file(root, canonical_root, relative).map_err(|error| {
        WeightLoadError::FileMissing(format!(
            "cannot resolve {} inside {}: {error}",
            relative.display(),
            root.display()
        ))
    })
}

/// Load the Qwen3-VL style `vision_tower.*` tensors a qwen4_exp pack ships
/// next to the trunk. They are not listed in `model-manifest.json`, so they
/// are read from the safetensors index directly. `None` when the pack has no
/// tower or `AX_MLX_QWEN4_EXP_VISION` is not set. A tower that needs DeepStack fails
/// closed: the qwen4_exp forward has no DeepStack injection.
pub(crate) fn load_vision_tower(
    root: &Path,
) -> Result<Option<crate::qwen3_vl::Qwen3VlVisionWeights>, WeightLoadError> {
    if !crate::fastpath::qwen4_exp_vision_enabled() {
        return Ok(None);
    }
    load_indexed_vision_tower(root)
}

pub(crate) fn load_indexed_vision_tower(
    root: &Path,
) -> Result<Option<crate::qwen3_vl::Qwen3VlVisionWeights>, WeightLoadError> {
    let canonical_root = root.canonicalize().map_err(|e| {
        WeightLoadError::FileMissing(format!("cannot resolve root {}: {e}", root.display()))
    })?;
    let Some(index) = read_weight_index(root, &canonical_root)? else {
        return Ok(None);
    };
    let mut files: HashMap<PathBuf, HashSet<String>> = HashMap::new();
    for (name, file) in &index {
        // Published HF checkpoints name the tower `model.visual.*`;
        // `qwen3_vl::take_visual` resolves all three spellings.
        if ["vision_tower.", "visual.", "model.visual."]
            .iter()
            .any(|prefix| name.starts_with(prefix))
        {
            files.entry(file.clone()).or_default().insert(name.clone());
        }
    }
    if files.is_empty() {
        return Ok(None);
    }
    let config_path = root.join("config.json");
    let config: serde_json::Value = std::fs::read(&config_path)
        .map_err(|e| {
            WeightLoadError::FileMissing(format!("cannot read {}: {e}", config_path.display()))
        })
        .and_then(|bytes| {
            serde_json::from_slice(&bytes).map_err(|e| {
                WeightLoadError::InvalidLayer(format!(
                    "cannot parse {}: {e}",
                    config_path.display()
                ))
            })
        })?;
    let deepstack = config
        .get("vision_config")
        .and_then(|vision| vision.get("deepstack_visual_indexes"))
        .and_then(serde_json::Value::as_array)
        .is_some_and(|indexes| !indexes.is_empty());
    if deepstack {
        return Err(WeightLoadError::InvalidLayer(
            "qwen4_exp vision tower declares deepstack_visual_indexes; DeepStack injection \
             is not implemented for qwen4_exp"
                .to_string(),
        ));
    }
    let mut name_map = HashMap::new();
    for (path, names) in files {
        let tensors = load_safetensors_filtered(&path, SafetensorsNameFilter::Keep(&names))
            .map_err(WeightLoadError::FileMissing)?;
        mlx_sys::try_eval(&tensors.values().collect::<Vec<_>>()).map_err(|e| {
            WeightLoadError::InvalidLayer(format!("qwen4_exp vision tower evaluation: {e}"))
        })?;
        name_map.extend(tensors);
    }
    crate::qwen3_vl::load_qwen3_vl_vision_weights(&[], &mut name_map, Some(&config))
}

/// `model.safetensors.index.json` `weight_map`, resolved to in-root absolute
/// paths. `None` for single-file checkpoints (no index present).
pub(super) fn read_weight_index(
    root: &Path,
    canonical_root: &Path,
) -> Result<Option<HashMap<String, PathBuf>>, WeightLoadError> {
    let index_path = root.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return Ok(None);
    }
    let bytes = std::fs::read(&index_path).map_err(|e| {
        WeightLoadError::FileMissing(format!("cannot read {}: {e}", index_path.display()))
    })?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| {
        WeightLoadError::InvalidLayer(format!("cannot parse {}: {e}", index_path.display()))
    })?;
    let map = value
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            WeightLoadError::InvalidLayer(format!(
                "{} is missing a weight_map object",
                index_path.display()
            ))
        })?;
    let mut out = HashMap::with_capacity(map.len());
    for (name, file) in map {
        let file_str = file.as_str().ok_or_else(|| {
            WeightLoadError::InvalidLayer(format!(
                "{}: weight_map entry {name:?} is not a string",
                index_path.display()
            ))
        })?;
        out.insert(
            name.clone(),
            resolve_in_root(root, canonical_root, Path::new(file_str))?,
        );
    }
    Ok(Some(out))
}

/// Bind the paging sidecar to the already validated native tensor contract.
/// Preserve each projection mode separately from the v1 bits/group fields.
fn validate_expert_paging_contract(
    root: &Path,
    canonical_root: &Path,
    weight_index: Option<&HashMap<String, PathBuf>>,
    specs: &[NativeTensorSpec],
    expected_top_k: u32,
    stream: &crate::expert_stream::ExpertStreamManifest,
) -> Result<(HashSet<u32>, ExpertQuantizationModes), WeightLoadError> {
    use crate::expert_stream::ExpertProj;
    let invalid = |message: String| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp expert paging: {message}"))
    };
    if stream.tensors.is_empty() || stream.experts_per_tok != expected_top_k {
        return Err(invalid(
            "empty plan or experts_per_tok disagrees with model".into(),
        ));
    }
    let projection = |role| match role {
        NativeTensorRole::FfnGateUpExpsPacked => Some(ExpertProj::GateUp),
        NativeTensorRole::FfnGateExps => Some(ExpertProj::Gate),
        NativeTensorRole::FfnUpExps => Some(ExpertProj::Up),
        NativeTensorRole::FfnDownExps => Some(ExpertProj::Down),
        _ => None,
    };
    let by_name: HashMap<&str, &NativeTensorSpec> = specs
        .iter()
        .filter(|spec| projection(spec.role).is_some())
        .map(|spec| (spec.name.as_str(), spec))
        .collect();
    let mut declared = HashSet::new();
    let mut layers = HashSet::new();
    let mut modes = ExpertQuantizationModes::new();
    for entry in &stream.tensors {
        if !declared.insert(entry.name.clone()) {
            return Err(invalid(format!("duplicate tensor {}", entry.name)));
        }
        let sidecar_base = entry
            .name
            .strip_suffix(".scales")
            .or_else(|| entry.name.strip_suffix(".biases"));
        let candidate = sidecar_base.map(|name| format!("{name}.weight"));
        let spec = by_name
            .get(entry.name.as_str())
            .copied()
            .or_else(|| {
                candidate
                    .as_ref()
                    .and_then(|name| by_name.get(name.as_str()).copied())
            })
            .or_else(|| sidecar_base.and_then(|name| by_name.get(name).copied()))
            .ok_or_else(|| {
                invalid(format!(
                    "{} is not a declared expert projection or quantization sidecar",
                    entry.name
                ))
            })?;
        if spec.layer_index != Some(entry.layer)
            || entry.expert_axis != 0
            || spec.shape.first().copied() != Some(u64::from(entry.num_experts))
            || entry.num_experts != stream.num_experts
            || entry.parsed_proj != projection(spec.role)
        {
            return Err(invalid(format!(
                "{} disagrees with native layer/projection/expert geometry",
                entry.name
            )));
        }
        let (bits, group_size, quantization_mode) = match &spec.quantization {
            Some(quant) if quant.mode == "affine" => {
                (quant.bits, quant.group_size, ExpertQuantizationMode::Affine)
            }
            Some(quant)
                if quant.mode == "mxfp4"
                    && quant.bits == 4
                    && quant.group_size == 32
                    && spec.dtype == ax_engine_core::NativeTensorDataType::U32 =>
            {
                (4, 32, ExpertQuantizationMode::Mxfp4)
            }
            Some(quant)
                if quant.mode == "mxfp8"
                    && (quant.bits, quant.group_size) == (8, 32)
                    && spec.dtype == ax_engine_core::NativeTensorDataType::U32 =>
            {
                (8, 32, ExpertQuantizationMode::Mxfp8)
            }
            Some(quant) => {
                return Err(invalid(format!(
                    "{} uses unsupported paging quantization {}",
                    spec.name, quant.mode
                )));
            }
            None if matches!(
                spec.dtype,
                ax_engine_core::NativeTensorDataType::F16
                    | ax_engine_core::NativeTensorDataType::Bf16
                    | ax_engine_core::NativeTensorDataType::F32
            ) && !spec.source_quantized =>
            {
                (4, 64, ExpertQuantizationMode::Affine)
            }
            None => {
                return Err(invalid(format!(
                    "{} lacks a supported dense or quantized contract",
                    spec.name
                )));
            }
        };
        modes.insert(spec.name.clone(), quantization_mode);
        if (entry.bits, entry.group_size) != (bits, group_size) {
            return Err(invalid(format!(
                "{} disagrees with native bits/group_size",
                entry.name
            )));
        }
        let base_file = resolve_in_root(root, canonical_root, &spec.file)?;
        let expected_file = weight_index
            .and_then(|map| map.get(&entry.name))
            .unwrap_or(&base_file);
        let actual_file = resolve_in_root(root, canonical_root, &entry.file)?;
        if &actual_file != expected_file || (sidecar_base.is_none() && actual_file != base_file) {
            return Err(invalid(format!(
                "{} disagrees with native file/index",
                entry.name
            )));
        }
        layers.insert(entry.layer);
    }
    for spec in by_name.values().filter(|spec| {
        spec.layer_index
            .is_some_and(|layer| layers.contains(&layer))
    }) {
        if !declared.contains(&spec.name) {
            return Err(invalid(format!(
                "streamed layer is missing expert projection {}",
                spec.name
            )));
        }
        let base = spec.name.strip_suffix(".weight").unwrap_or(&spec.name);
        let linear_bias = format!("{base}.bias");
        if weight_index.is_some_and(|map| map.contains_key(&linear_bias))
            || specs.iter().any(|tensor| tensor.name == linear_bias)
        {
            return Err(invalid(format!(
                "unsupported dense expert bias {linear_bias}"
            )));
        }
        let group_bias = format!("{base}.biases");
        if let Some(mode @ (ExpertQuantizationMode::Mxfp4 | ExpertQuantizationMode::Mxfp8)) =
            modes.get(&spec.name)
            && (declared.contains(&group_bias)
                || weight_index.is_some_and(|map| map.contains_key(&group_bias))
                || specs.iter().any(|tensor| tensor.name == group_bias))
        {
            return Err(invalid(format!(
                "{} must not declare group bias {group_bias}",
                mode.as_str().to_ascii_uppercase()
            )));
        }
        // The pager automatically reads colocated sidecars. Cross-file sidecars
        // must also appear in its plan so their shard is opened on a cache miss.
        if spec.quantization.is_some() {
            let base_file = resolve_in_root(root, canonical_root, &spec.file)?;
            for suffix in ["scales", "biases"] {
                let name = format!("{base}.{suffix}");
                if let Some(file) = weight_index.and_then(|map| map.get(&name))
                    && file != &base_file
                    && !declared.contains(&name)
                {
                    return Err(invalid(format!(
                        "cross-file sidecar {name} is missing from the paging plan"
                    )));
                }
            }
        }
    }
    Ok((layers, modes))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidentReader {
    Mapped,
    AlignedBuffered,
    AlignedNoCache,
    Automatic,
}

fn select_resident_reader(
    audited_mx: Option<ExpertQuantizationMode>,
    streaming: bool,
    buffered: Option<bool>,
    nocache: bool,
    session_budget: Option<crate::expert_stream::SessionResidencyBudget>,
) -> ResidentReader {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64"))
        || streaming
        || audited_mx != Some(ExpertQuantizationMode::Mxfp4)
    {
        ResidentReader::Mapped
    } else if nocache {
        ResidentReader::AlignedNoCache
    } else {
        match buffered {
            Some(true) => ResidentReader::AlignedBuffered,
            Some(false) => ResidentReader::Mapped,
            None if session_budget.is_some_and(|budget| {
                budget.kv_pool_tokens == 32_768
                    && budget.max_live_sequences == Some(1)
                    && budget.prefill_chunk == 2_048
            }) =>
            {
                ResidentReader::Automatic
            }
            None => ResidentReader::Mapped,
        }
    }
}

/// Select the exact trunk tensors and their named sidecars before opening
/// payloads. Unknown tensors and table-only files never enter MLX storage.
fn load_resident_tensors(
    root: &Path,
    canonical_root: &Path,
    weight_index: Option<&HashMap<String, PathBuf>>,
    manifest: &NativeModelManifest,
    stream_skip: &HashSet<String>,
    reader: ResidentReader,
) -> Result<HashMap<String, MlxArray>, WeightLoadError> {
    let mut startup = StartupTrace::new();
    let mut files = std::collections::BTreeMap::<PathBuf, HashSet<String>>::new();
    let mut declared = HashSet::new();
    for spec in &manifest.tensors {
        if !is_trunk_resident_role(spec.role) || stream_skip.contains(&spec.name) {
            continue;
        }
        if !declared.insert(spec.name.clone()) {
            return Err(WeightLoadError::InvalidLayer(format!(
                "duplicate qwen4_exp tensor {}",
                spec.name
            )));
        }
        let file = resolve_in_root(root, canonical_root, &spec.file)?;
        if weight_index
            .and_then(|index| index.get(&spec.name))
            .is_some_and(|indexed| indexed != &file)
        {
            return Err(WeightLoadError::InvalidLayer(format!(
                "qwen4_exp tensor {} conflicts with its file index",
                spec.name
            )));
        }
        files
            .entry(file.clone())
            .or_default()
            .insert(spec.name.clone());
        if let Some(base) = spec.name.strip_suffix(".weight") {
            for suffix in [".scales", ".biases", ".bias"] {
                let name = format!("{base}{suffix}");
                let sidecar_file = weight_index
                    .and_then(|index| index.get(&name))
                    .unwrap_or(&file);
                files.entry(sidecar_file.clone()).or_default().insert(name);
            }
        }
    }
    startup.phase("resident_selection");
    #[cfg(target_os = "macos")]
    let reader = match reader {
        ResidentReader::Automatic
            if buffered_reader_policy::eligible(
                root,
                canonical_root,
                files.keys().map(PathBuf::as_path),
            ) =>
        {
            ResidentReader::AlignedBuffered
        }
        ResidentReader::Automatic => ResidentReader::Mapped,
        explicit => explicit,
    };
    #[cfg(target_os = "macos")]
    let load = match reader {
        ResidentReader::Mapped | ResidentReader::Automatic => load_safetensors_filtered,
        ResidentReader::AlignedBuffered => mlx_sys::load_safetensors_filtered_aligned_buffered,
        ResidentReader::AlignedNoCache => mlx_sys::load_safetensors_filtered_aligned_nocache,
    };
    #[cfg(not(target_os = "macos"))]
    let load = load_safetensors_filtered;
    tracing::debug!(target: STARTUP_TRACE_TARGET,
        aligned_nocache = reader == ResidentReader::AlignedNoCache,
        ?reader, "Flash Next resident reader");
    let mut result = HashMap::new();
    for (path, names) in files {
        let mut shard = StartupTrace(startup.0.map(|_| Instant::now()));
        let tensors = load(&path, SafetensorsNameFilter::Keep(&names))
            .map_err(WeightLoadError::FileMissing)?;
        let read = shard.elapsed();
        mlx_sys::try_eval(&tensors.values().collect::<Vec<_>>()).map_err(|e| {
            WeightLoadError::InvalidLayer(format!("qwen4_exp weight evaluation: {e}"))
        })?;
        if let (Some(read), Some(eval)) = (read, shard.elapsed()) {
            tracing::debug!(target: STARTUP_TRACE_TARGET,
                shard = ?path.file_name(), tensor_count = tensors.len(),
                read_us = read.as_micros() as u64, eval_us = eval.as_micros() as u64,
                "Flash Next resident shard");
        }
        for (name, array) in tensors {
            if result.insert(name.clone(), array).is_some() {
                return Err(WeightLoadError::InvalidLayer(format!(
                    "qwen4_exp tensor {name} appears in multiple files"
                )));
            }
        }
    }
    Ok(result)
}

fn is_trunk_resident_role(role: NativeTensorRole) -> bool {
    matches!(
        role,
        NativeTensorRole::AttentionK
            | NativeTensorRole::AttentionKNorm
            | NativeTensorRole::AttentionO
            | NativeTensorRole::AttentionQ
            | NativeTensorRole::AttentionQNorm
            | NativeTensorRole::AttentionV
            | NativeTensorRole::FfnDownExps
            | NativeTensorRole::FfnGateExps
            | NativeTensorRole::FfnGateInp
            | NativeTensorRole::FfnGateUpExpsPacked
            | NativeTensorRole::FfnSharedExpertDown
            | NativeTensorRole::FfnSharedExpertGate
            | NativeTensorRole::FfnSharedExpertGateInp
            | NativeTensorRole::FfnSharedExpertUp
            | NativeTensorRole::FfnUpExps
            | NativeTensorRole::LinearAttentionALog
            | NativeTensorRole::LinearAttentionConv1d
            | NativeTensorRole::LinearAttentionDtBias
            | NativeTensorRole::LinearAttentionInProjA
            | NativeTensorRole::LinearAttentionInProjB
            | NativeTensorRole::LinearAttentionInProjQkv
            | NativeTensorRole::LinearAttentionInProjZ
            | NativeTensorRole::LinearAttentionNorm
            | NativeTensorRole::LinearAttentionOutProj
            | NativeTensorRole::LmHead
            | NativeTensorRole::Qwen4ExpAttnHcInject
            | NativeTensorRole::Qwen4ExpAttnHcMixDown
            | NativeTensorRole::Qwen4ExpAttnHcMixUp
            | NativeTensorRole::Qwen4ExpAttnHcNorm
            | NativeTensorRole::Qwen4ExpHcMixerMixDown
            | NativeTensorRole::Qwen4ExpHcMixerMixUp
            | NativeTensorRole::Qwen4ExpHcMixerNorm
            | NativeTensorRole::Qwen4ExpIndexerKNorm
            | NativeTensorRole::Qwen4ExpIndexerQNorm
            | NativeTensorRole::Qwen4ExpIndexerQkProj
            | NativeTensorRole::Qwen4ExpMlpHcInject
            | NativeTensorRole::Qwen4ExpMlpHcMixDown
            | NativeTensorRole::Qwen4ExpMlpHcMixUp
            | NativeTensorRole::Qwen4ExpMlpHcNorm
            | NativeTensorRole::Qwen4ExpPleConv1d
            | NativeTensorRole::Qwen4ExpPleHeadOffsets
            | NativeTensorRole::Qwen4ExpPleHeadVocabSizes
            | NativeTensorRole::Qwen4ExpPleKeyProj
            | NativeTensorRole::Qwen4ExpPleMultipliers
            | NativeTensorRole::Qwen4ExpPleNormConv
            | NativeTensorRole::Qwen4ExpPleNormKey
            | NativeTensorRole::Qwen4ExpPleNormQuery
            | NativeTensorRole::Qwen4ExpPleValueProj
            | NativeTensorRole::TokenEmbedding
    )
}

/// Kill switch for the Flash Next norm-weight contract. Unset keeps the
/// strict contract (refuse a missing or contradictory declaration). `0`,
/// `false`, `off`, `no`, empty, or any other non-truthy value restores the
/// legacy loader. Parsed once per process.
const NORM_CONTRACT_ENV: &str = "AX_FLASH_NEXT_NORM_CONTRACT";

/// Serializes the process env read with tests that set
/// [`NORM_CONTRACT_ENV`]. The cached flag takes this lock only on its first
/// call.
static NORM_CONTRACT_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn norm_contract_enforced() -> bool {
    static ENFORCED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENFORCED.get_or_init(|| {
        let _guard = NORM_CONTRACT_ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        norm_contract_enforced_from_env()
    })
}

/// Uncached reader. Tests call this with the documented env name so a
/// misspelled [`NORM_CONTRACT_ENV`] fails without touching the process cache.
fn norm_contract_enforced_from_env() -> bool {
    crate::fastpath::env_flag_default_on(NORM_CONTRACT_ENV)
}

/// How Flash Next RMSNorm gains are stored. Convolution swap is independent
/// and only happens when the same metadata asks for raw HF conv axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NormGainContract {
    /// Stored value is `effective - 1`. Add 1 once, in fp32, to the roles
    /// this model offsets. GDN norms stay untouched.
    Delta { swap_conv: bool },
    /// Stored value is already the effective gain.
    Folded { swap_conv: bool },
}

fn norm_contract_error(message: String) -> WeightLoadError {
    WeightLoadError::UnsanitizedWeights(message)
}

fn gain_label(gains: GainForm) -> &'static str {
    match gains {
        GainForm::Delta => "delta (effective gain = 1 + stored weight)",
        GainForm::Folded => "folded (effective gain already stored)",
    }
}

/// Decide delta versus folded from pack metadata only.
///
/// Sources, in combination rather than by priority of tensor contents:
/// `manifest.weight_sanitize`, the audited AXQuant exporter identity (or the
/// declared `raw_delta` + `hf_norm_only` + MLX conv layout), and an explicit
/// `norm_weights` / `weight_sanitize` field. `WeightSanitize::None` is not a
/// declaration. When `enforced` is false the legacy mapping is used and an
/// omitted mode means folded gains, which is the pre-contract loader.
fn resolve_norm_gain_contract(
    root: &Path,
    manifest: &NativeModelManifest,
    enforced: bool,
) -> Result<NormGainContract, WeightLoadError> {
    if !enforced {
        return Ok(match manifest.weight_sanitize {
            WeightSanitize::HfToMlx => NormGainContract::Delta { swap_conv: true },
            WeightSanitize::HfNormOnly => NormGainContract::Delta { swap_conv: false },
            WeightSanitize::HfConvOnly => NormGainContract::Folded { swap_conv: true },
            WeightSanitize::None | WeightSanitize::HfLayerNormsOnly | WeightSanitize::Folded => {
                NormGainContract::Folded { swap_conv: false }
            }
        });
    }
    let manifest_claim = manifest_norm_claim(manifest.weight_sanitize);
    let exporter_claim = read_axquant_norm_claim(root)?;
    let claim = match (manifest_claim, exporter_claim) {
        (None, None) => {
            return Err(norm_contract_error(
                "Flash Next norm-weight contract is missing. Set the model-manifest.json field \
weight_sanitize to \"hf_norm_only\", \"hf_to_mlx\", \"hf_conv_only\", or \"folded\", or set the \
axquant_manifest.json field runtime.ax_engine.weight_layout.norm_weights to \"raw_delta\" or \
\"folded\". The axquant_manifest.json field runtime.ax_engine.weight_sanitize (or the field \
weight_sanitize) may be \"hf_norm_only\", \"hf_to_mlx\", \"hf_conv_only\", or \"folded\". An omitted \
weight_sanitize does not mean folded. The loader does not infer this from tensor values or \
file names."
                    .to_string(),
            ));
        }
        (Some(claim), None) | (None, Some(claim)) => claim,
        (Some(manifest_claim), Some(exporter_claim)) => merge_norm_claims(
            manifest_claim,
            "model-manifest.json weight_sanitize",
            exporter_claim,
            "axquant_manifest.json",
        )?,
    };
    Ok(contract_from_claim(claim))
}

fn manifest_norm_claim(mode: WeightSanitize) -> Option<NormClaim> {
    match mode {
        WeightSanitize::None | WeightSanitize::HfLayerNormsOnly => None,
        WeightSanitize::HfNormOnly => Some(NormClaim {
            gains: GainForm::Delta,
            swap_conv: Some(false),
        }),
        WeightSanitize::HfToMlx => Some(NormClaim {
            gains: GainForm::Delta,
            swap_conv: Some(true),
        }),
        WeightSanitize::HfConvOnly => Some(NormClaim {
            gains: GainForm::Folded,
            swap_conv: Some(true),
        }),
        WeightSanitize::Folded => Some(NormClaim {
            gains: GainForm::Folded,
            swap_conv: None,
        }),
    }
}

fn contract_from_claim(claim: NormClaim) -> NormGainContract {
    let swap_conv = claim.swap_conv.unwrap_or(false);
    match claim.gains {
        GainForm::Delta => NormGainContract::Delta { swap_conv },
        GainForm::Folded => NormGainContract::Folded { swap_conv },
    }
}

fn merge_norm_claims(
    left: NormClaim,
    left_source: &str,
    right: NormClaim,
    right_source: &str,
) -> Result<NormClaim, WeightLoadError> {
    if left.gains != right.gains {
        return Err(norm_contract_error(format!(
            "Flash Next norm-weight contract is contradictory: {left_source} says {} but \
{right_source} says {}. Refusing to load rather than guess.",
            gain_label(left.gains),
            gain_label(right.gains),
        )));
    }
    let swap_conv = match (left.swap_conv, right.swap_conv) {
        (Some(left_swap), Some(right_swap)) if left_swap != right_swap => {
            return Err(norm_contract_error(format!(
                "Flash Next norm-weight contract is contradictory: {left_source} and \
{right_source} disagree on conv1d axis order. Refusing to load rather than guess."
            )));
        }
        (Some(swap), _) | (_, Some(swap)) => Some(swap),
        (None, None) => None,
    };
    Ok(NormClaim {
        gains: left.gains,
        swap_conv,
    })
}

fn read_axquant_norm_claim(root: &Path) -> Result<Option<NormClaim>, WeightLoadError> {
    let path = root.join("axquant_manifest.json");
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(norm_contract_error(format!(
                "Flash Next norm-weight contract cannot be read from {}: {error}",
                path.display()
            )));
        }
    };
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
        norm_contract_error(format!(
            "Flash Next norm-weight contract: {} is not valid JSON ({error})",
            path.display()
        ))
    })?;
    interpret_axquant_norm_claim(&value)
}

fn interpret_axquant_norm_claim(
    value: &serde_json::Value,
) -> Result<Option<NormClaim>, WeightLoadError> {
    // The audited identity is resolved before a partial explicit field can
    // fail. A lone conv1d_axes value merges onto that identity.
    explicit_norm_claim(value, qwen4_exp_axquant_norm_claim(value))
}

fn explicit_norm_claim(
    value: &serde_json::Value,
    identity: Option<Qwen4ExpAxquantNormClaim>,
) -> Result<Option<NormClaim>, WeightLoadError> {
    let norm_weights = optional_string_field(
        value,
        &["runtime", "ax_engine", "weight_layout", "norm_weights"],
    )?;
    let runtime_sanitize =
        optional_string_field(value, &["runtime", "ax_engine", "weight_sanitize"])?;
    let top_sanitize = optional_string_field(value, &["weight_sanitize"])?;
    let conv_axes = optional_string_field(
        value,
        &["runtime", "ax_engine", "weight_layout", "conv1d_axes"],
    )?;
    if norm_weights.is_none()
        && runtime_sanitize.is_none()
        && top_sanitize.is_none()
        && conv_axes.is_none()
    {
        return Ok(identity.map(|identity| identity.claim));
    }
    let mut claim = match norm_weights {
        Some("raw_delta") => Some(NormClaim {
            gains: GainForm::Delta,
            swap_conv: None,
        }),
        Some("folded") => Some(NormClaim {
            gains: GainForm::Folded,
            swap_conv: None,
        }),
        Some(other) => {
            return Err(norm_contract_error(format!(
                "Flash Next norm-weight contract field runtime.ax_engine.weight_layout.norm_weights \
must be \"raw_delta\" or \"folded\", got {other:?}"
            )));
        }
        None => None,
    };
    for (field, token) in [
        ("runtime.ax_engine.weight_sanitize", runtime_sanitize),
        ("weight_sanitize", top_sanitize),
    ] {
        let Some(token) = token else {
            continue;
        };
        let next = claim_from_sanitize_token(field, token)?;
        claim = Some(match claim {
            Some(claim) => merge_norm_claims(claim, "norm_weights", next, field)?,
            None => next,
        });
    }
    if let Some(conv_axes) = conv_axes {
        let swap_conv = match conv_axes {
            "mlx" => false,
            "hf" => true,
            other => {
                return Err(norm_contract_error(format!(
                    "Flash Next norm-weight contract field \
runtime.ax_engine.weight_layout.conv1d_axes must be \"mlx\" or \"hf\", got {other:?}"
                )));
            }
        };
        if claim.is_none() {
            claim = identity.map(|identity| identity.claim);
        }
        let Some(current) = claim else {
            return Err(norm_contract_error(
                "Flash Next norm-weight contract declares conv1d axes without saying whether \
norm gains are raw_delta or folded. Set runtime.ax_engine.weight_layout.norm_weights to \
\"raw_delta\" or \"folded\", or set weight_sanitize. Refusing to load rather than guess."
                    .to_string(),
            ));
        };
        claim = Some(merge_norm_claims(
            current,
            "the norm-gain declaration",
            NormClaim {
                gains: current.gains,
                swap_conv: Some(swap_conv),
            },
            "runtime.ax_engine.weight_layout.conv1d_axes",
        )?);
    }
    let Some(claim) = claim else {
        return Ok(identity.map(|identity| identity.claim));
    };
    match identity {
        Some(identity) => merge_norm_claims(
            identity.claim,
            identity.source,
            claim,
            "an explicit axquant_manifest.json norm field",
        )
        .map(Some),
        None => Ok(Some(claim)),
    }
}

fn claim_from_sanitize_token(field: &str, token: &str) -> Result<NormClaim, WeightLoadError> {
    match token {
        "hf_norm_only" => Ok(NormClaim {
            gains: GainForm::Delta,
            swap_conv: Some(false),
        }),
        "hf_to_mlx" => Ok(NormClaim {
            gains: GainForm::Delta,
            swap_conv: Some(true),
        }),
        "hf_conv_only" => Ok(NormClaim {
            gains: GainForm::Folded,
            swap_conv: Some(true),
        }),
        "folded" => Ok(NormClaim {
            gains: GainForm::Folded,
            swap_conv: None,
        }),
        other => Err(norm_contract_error(format!(
            "Flash Next norm-weight contract field {field} must be \"hf_norm_only\", \
\"hf_to_mlx\", or \"folded\" when present, got {other:?}"
        ))),
    }
}

fn optional_string_field<'a>(
    value: &'a serde_json::Value,
    path: &[&str],
) -> Result<Option<&'a str>, WeightLoadError> {
    let mut current = value;
    for (index, key) in path.iter().enumerate() {
        match current.get(*key) {
            None => return Ok(None),
            Some(child) if index + 1 == path.len() => {
                return match child.as_str() {
                    Some(text) => Ok(Some(text)),
                    None => Err(norm_contract_error(format!(
                        "Flash Next norm-weight contract field {} must be a string",
                        path.join(".")
                    ))),
                };
            }
            Some(child) => current = child,
        }
    }
    Ok(None)
}

/// Historical `WeightSanitize` mapping, including `None` as a no-op.
/// Test and replay callers that already hold a mode use this. The load path
/// resolves metadata first and does not treat an omitted mode as folded.
#[cfg(test)]
fn sanitize_norms_and_convs(
    mode: WeightSanitize,
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<(), WeightLoadError> {
    let contract = match mode {
        WeightSanitize::HfToMlx => NormGainContract::Delta { swap_conv: true },
        WeightSanitize::HfNormOnly => NormGainContract::Delta { swap_conv: false },
        WeightSanitize::HfConvOnly => NormGainContract::Folded { swap_conv: true },
        WeightSanitize::None | WeightSanitize::HfLayerNormsOnly | WeightSanitize::Folded => {
            NormGainContract::Folded { swap_conv: false }
        }
    };
    apply_norm_gain_contract(contract, specs, name_map)
}

fn apply_norm_gain_contract(
    contract: NormGainContract,
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
) -> Result<(), WeightLoadError> {
    let (lift_norms, swap_conv) = match contract {
        NormGainContract::Delta { swap_conv } => (true, swap_conv),
        NormGainContract::Folded { swap_conv } => (false, swap_conv),
    };
    if !lift_norms && !swap_conv {
        return Ok(());
    }
    let one = MlxArray::from_f32_slice(&[1.0_f32]);
    for spec in specs {
        let Some(tensor) = name_map.get(&spec.name).cloned() else {
            continue;
        };
        if lift_norms && is_qwen4_exp_norm_lift_role(spec.role) {
            // Raw HF norms add the delta in FP32 before the activation cast.
            // Keeping this gain in FP32 avoids rounding small BF16 deltas away.
            // The add runs once; folded contracts never enter this branch.
            let lifted = add(&astype(&tensor, MlxDtype::Float32, None), &one, None);
            name_map.insert(spec.name.clone(), lifted);
        } else if swap_conv
            && matches!(
                spec.role,
                NativeTensorRole::LinearAttentionConv1d | NativeTensorRole::Qwen4ExpPleConv1d
            )
        {
            let swapped = contiguous(&transpose(&tensor, &[0, 2, 1], None), None);
            name_map.insert(spec.name.clone(), swapped);
        }
    }
    let refs: Vec<&MlxArray> = name_map.values().collect();
    mlx_sys::try_eval(&refs)
        .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp sanitation evaluation: {e}")))
}

fn is_qwen4_exp_norm_lift_role(role: NativeTensorRole) -> bool {
    matches!(
        role,
        NativeTensorRole::AttentionQNorm
            | NativeTensorRole::AttentionKNorm
            | NativeTensorRole::Qwen4ExpHcMixerNorm
            | NativeTensorRole::Qwen4ExpAttnHcNorm
            | NativeTensorRole::Qwen4ExpMlpHcNorm
            | NativeTensorRole::Qwen4ExpPleNormQuery
            | NativeTensorRole::Qwen4ExpPleNormKey
            | NativeTensorRole::Qwen4ExpPleNormConv
            | NativeTensorRole::Qwen4ExpIndexerQNorm
            | NativeTensorRole::Qwen4ExpIndexerKNorm
    )
}

fn take_plain_required(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    role: NativeTensorRole,
    layer: Option<u32>,
    label: &str,
) -> Result<MlxArray, WeightLoadError> {
    try_take_plain(specs, name_map, role, layer)?
        .ok_or_else(|| WeightLoadError::RoleMissing(format!("{label}[{layer:?}]")))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn take_gated_residual(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer: Option<u32>,
    layout: Qwen4ExpStreamLayout,
    low_rank: usize,
    eps: f32,
    norm_role: NativeTensorRole,
    down_role: NativeTensorRole,
    up_role: NativeTensorRole,
    inject_role: Option<NativeTensorRole>,
    label: &str,
) -> Result<Qwen4ExpGatedResidual, WeightLoadError> {
    let norm_gain = take_plain_required(specs, name_map, norm_role, layer, label)?;
    let read_down = take_weight(specs, name_map, down_role, layer, label)?;
    let read_up = take_weight(specs, name_map, up_role, layer, label)?;
    let write_inject = match inject_role {
        Some(role) => Some(take_weight(specs, name_map, role, layer, label)?),
        None => None,
    };
    Qwen4ExpGatedResidual::new(
        layout,
        low_rank,
        eps,
        Qwen4ExpGatedResidualWeights {
            norm_gain,
            read_down,
            read_up,
            write_inject,
        },
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp {label}[{layer:?}]: {e}")))
}

fn build_gdn(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer: u32,
    hidden: usize,
    config: LinearAttentionConfig,
    eps: f32,
    activation: GdnGateActivation,
) -> Result<Qwen4ExpGdn, WeightLoadError> {
    let qkv = take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjQkv,
        Some(layer),
        "linear_attention_in_proj_qkv",
    )?;
    let gate = take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjZ,
        Some(layer),
        "linear_attention_in_proj_z",
    )?;
    let decay = take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjA,
        Some(layer),
        "linear_attention_in_proj_a",
    )?;
    let beta = take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionInProjB,
        Some(layer),
        "linear_attention_in_proj_b",
    )?;
    let output = take_weight(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionOutProj,
        Some(layer),
        "linear_attention_out_proj",
    )?;
    let conv = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionConv1d,
        Some(layer),
        "linear_attention_conv1d",
    )?;
    let a_log = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionALog,
        Some(layer),
        "linear_attention_a_log",
    )?;
    let dt_bias = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionDtBias,
        Some(layer),
        "linear_attention_dt_bias",
    )?;
    let norm_gain = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::LinearAttentionNorm,
        Some(layer),
        "linear_attention_norm",
    )?;
    Qwen4ExpGdn::new(
        config,
        hidden,
        eps,
        activation,
        Qwen4ExpGdnWeights {
            qkv,
            gate,
            decay,
            beta,
            output,
            conv,
            a_log,
            dt_bias,
            norm_gain,
        },
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp layer {layer} gdn: {e}")))
}

pub(super) fn build_qsa_attention(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer: u32,
    main_config: Qwen4ExpAttentionConfig,
    qsa_config: QsaConfig,
) -> Result<Qwen4ExpAttention, WeightLoadError> {
    let qk_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpIndexerQkProj,
        Some(layer),
        "indexer_qk_proj",
    )?;
    let indexer_q_norm = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpIndexerQNorm,
        Some(layer),
        "indexer_q_norm",
    )?;
    let indexer_k_norm = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpIndexerKNorm,
        Some(layer),
        "indexer_k_norm",
    )?;
    let indexer = QsaIndexer::new(
        qsa_config,
        QsaIndexerWeights {
            qk_proj,
            q_norm: indexer_q_norm,
            k_norm: indexer_k_norm,
        },
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp layer {layer} indexer: {e}")))?;

    let q_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::AttentionQ,
        Some(layer),
        "attention_q",
    )?;
    let k_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::AttentionK,
        Some(layer),
        "attention_k",
    )?;
    let v_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::AttentionV,
        Some(layer),
        "attention_v",
    )?;
    let o_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::AttentionO,
        Some(layer),
        "attention_o",
    )?;
    let q_norm = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::AttentionQNorm,
        Some(layer),
        "attention_q_norm",
    )?;
    let k_norm = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::AttentionKNorm,
        Some(layer),
        "attention_k_norm",
    )?;

    Qwen4ExpAttention::new(
        main_config,
        Qwen4ExpAttentionWeights {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
        },
        indexer,
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp layer {layer} attention: {e}")))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_moe(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer: u32,
    hidden: usize,
    expert_count: usize,
    expert_intermediate: usize,
    top_k: usize,
    normalize_top_k: bool,
    pager: Option<&Arc<crate::expert_stream::ExpertStackPager>>,
) -> Result<Qwen4ExpMoe, WeightLoadError> {
    let router = take_weight(
        specs,
        name_map,
        NativeTensorRole::FfnGateInp,
        Some(layer),
        "ffn_gate_inp",
    )?;

    let experts = if let Some(pager) = pager {
        Qwen4ExpExpertWeights::Streamed(Arc::new(crate::expert_stream::ExpertLayerSource::new(
            pager.clone(),
            layer,
        )))
    } else {
        let expert_intermediate_i32 = i32::try_from(expert_intermediate).map_err(|_| {
            WeightLoadError::InvalidLayer(format!(
                "qwen4_exp layer {layer}: expert_intermediate_size exceeds i32"
            ))
        })?;

        let has_packed = spec_present(specs, NativeTensorRole::FfnGateUpExpsPacked, Some(layer));
        let (expert_gate, expert_up) = if has_packed {
            let packed = take_weight(
                specs,
                name_map,
                NativeTensorRole::FfnGateUpExpsPacked,
                Some(layer),
                "ffn_gate_up_exps_packed",
            )?;
            reject_expert_linear_bias(&packed, layer, "ffn_gate_up_exps_packed")?;
            split_packed_expert_gate_up(
                &packed,
                expert_intermediate_i32,
                "ffn_gate_up_exps_packed",
            )?
        } else {
            let gate = take_weight(
                specs,
                name_map,
                NativeTensorRole::FfnGateExps,
                Some(layer),
                "ffn_gate_exps",
            )?;
            let up = take_weight(
                specs,
                name_map,
                NativeTensorRole::FfnUpExps,
                Some(layer),
                "ffn_up_exps",
            )?;
            reject_expert_linear_bias(&gate, layer, "ffn_gate_exps")?;
            reject_expert_linear_bias(&up, layer, "ffn_up_exps")?;
            (gate, up)
        };

        let expert_down = take_weight(
            specs,
            name_map,
            NativeTensorRole::FfnDownExps,
            Some(layer),
            "ffn_down_exps",
        )?;
        reject_expert_linear_bias(&expert_down, layer, "ffn_down_exps")?;

        Qwen4ExpExpertWeights::Resident(Box::new(Qwen4ExpResidentExperts {
            gate: expert_gate,
            up: expert_up,
            down: expert_down,
        }))
    };

    let shared_gate = take_weight(
        specs,
        name_map,
        NativeTensorRole::FfnSharedExpertGate,
        Some(layer),
        "ffn_shared_expert_gate",
    )?;
    let shared_up = take_weight(
        specs,
        name_map,
        NativeTensorRole::FfnSharedExpertUp,
        Some(layer),
        "ffn_shared_expert_up",
    )?;
    let shared_down = take_weight(
        specs,
        name_map,
        NativeTensorRole::FfnSharedExpertDown,
        Some(layer),
        "ffn_shared_expert_down",
    )?;
    let shared_router = take_weight(
        specs,
        name_map,
        NativeTensorRole::FfnSharedExpertGateInp,
        Some(layer),
        "ffn_shared_expert_gate_inp",
    )?;

    // Shared-expert width is not assumed equal to the routed width: it is
    // read back from the loaded matrix's own output-row count.
    let shared_rows = shared_gate.weight.shape().first().copied().ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!(
            "qwen4_exp layer {layer}: ffn_shared_expert_gate has no rows"
        ))
    })?;
    let shared_intermediate = usize::try_from(shared_rows).map_err(|_| {
        WeightLoadError::InvalidLayer(format!(
            "qwen4_exp layer {layer}: ffn_shared_expert_gate row count {shared_rows} is invalid"
        ))
    })?;

    Qwen4ExpMoe::new(
        hidden,
        expert_intermediate,
        shared_intermediate,
        expert_count,
        top_k,
        normalize_top_k,
        Qwen4ExpMoeWeights {
            router,
            experts,
            shared_gate,
            shared_up,
            shared_down,
            shared_router,
        },
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp layer {layer} moe: {e}")))
}

fn reject_expert_linear_bias(
    weight: &QuantizedWeight,
    layer: u32,
    label: &str,
) -> Result<(), WeightLoadError> {
    if weight.linear_bias.is_some() {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp layer {layer}: {label} must not carry a dense linear bias"
        )));
    }
    Ok(())
}

/// Split a packed `[experts, 2*intermediate, hidden]` gate/up projection into
/// two `[experts, intermediate, hidden]` views on the output axis (axis 1),
/// including quantized scales/biases. Any other orientation is rejected
/// rather than guessed.
pub(crate) fn split_packed_expert_gate_up(
    packed: &QuantizedWeight,
    expert_intermediate: i32,
    label: &str,
) -> Result<(QuantizedWeight, QuantizedWeight), WeightLoadError> {
    let width = expert_intermediate.checked_mul(2).ok_or_else(|| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp {label}: width overflow"))
    })?;
    let weight_shape = packed.weight.shape();
    if weight_shape.len() != 3 || weight_shape[1] != width {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp {label}: packed weight shape {weight_shape:?} does not match [experts, {width}, hidden]"
        )));
    }
    let build = |start: i32| -> Result<QuantizedWeight, WeightLoadError> {
        let weight =
            slice_expert_output_axis(&packed.weight, width, start, expert_intermediate, label)?;
        let scales = packed
            .scales
            .as_ref()
            .map(|s| slice_expert_output_axis(s, width, start, expert_intermediate, label))
            .transpose()?;
        let biases = packed
            .biases
            .as_ref()
            .map(|b| slice_expert_output_axis(b, width, start, expert_intermediate, label))
            .transpose()?;
        Ok(QuantizedWeight {
            weight,
            scales,
            biases,
            group_size: packed.group_size,
            bits: packed.bits,
            mode: packed.mode.clone(),
            linear_bias: None,
            decode_weight_t: None,
            decode_q2_weight: None,
            decode_q2_scales: None,
            decode_q2_biases: None,
            weight_t_view: Default::default(),
        })
    };
    Ok((build(0)?, build(expert_intermediate)?))
}

fn slice_expert_output_axis(
    array: &MlxArray,
    expected_width: i32,
    start: i32,
    len: i32,
    label: &str,
) -> Result<MlxArray, WeightLoadError> {
    let shape = array.shape();
    if shape.len() != 3 || shape[1] != expected_width {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp {label}: sidecar shape {shape:?} does not match packed orientation width {expected_width}"
        )));
    }
    let stop = start + len;
    Ok(contiguous(
        &slice(
            array,
            &[0, start, 0],
            &[shape[0], stop, shape[2]],
            &[1, 1, 1],
            None,
        ),
        None,
    ))
}

#[allow(clippy::too_many_arguments)]
fn build_ple_operator(
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer: u32,
    stream_count: usize,
    hidden: usize,
    embed_dim: usize,
    kernel: usize,
    dilation: usize,
    eps: f32,
) -> Result<Qwen4ExpPle, WeightLoadError> {
    let norm_key_gain = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpPleNormKey,
        Some(layer),
        "ple_norm_key",
    )?;
    let norm_query_gain = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpPleNormQuery,
        Some(layer),
        "ple_norm_query",
    )?;
    let norm_conv_gain = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpPleNormConv,
        Some(layer),
        "ple_norm_conv",
    )?;
    let key_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpPleKeyProj,
        Some(layer),
        "ple_key_proj",
    )?;
    let value_proj = take_weight(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpPleValueProj,
        Some(layer),
        "ple_value_proj",
    )?;
    let conv_weight = take_plain_required(
        specs,
        name_map,
        NativeTensorRole::Qwen4ExpPleConv1d,
        Some(layer),
        "ple_conv1d",
    )?;
    Qwen4ExpPle::new(
        stream_count,
        hidden,
        embed_dim,
        kernel,
        dilation,
        eps,
        Qwen4ExpPleWeights {
            norm_key_gain,
            norm_query_gain,
            norm_conv_gain,
            key_proj,
            value_proj,
            conv_weight,
        },
    )
    .map_err(|e| WeightLoadError::InvalidLayer(format!("qwen4_exp layer {layer} ple: {e}")))
}

/// Sum the checkpoint's exact I64 metadata buffer to a nonnegative `Vec<u64>`.
/// Evaluates and materializes the array first, per [`MlxArray::data_i64`]'s
/// contract, and rejects a non-Int64 dtype instead of panicking.
fn read_nonneg_i64_vec(array: &MlxArray, label: &str) -> Result<Vec<u64>, WeightLoadError> {
    let array = contiguous(array, None);
    mlx_sys::try_eval(&[&array]).map_err(|e| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp metadata evaluation: {e}"))
    })?;
    if array.dtype() != MlxDtype::Int64 {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp {label}: expected an int64 metadata tensor, got {:?}",
            array.dtype()
        )));
    }
    let data = array.data_i64();
    let mut out = Vec::new();
    out.try_reserve_exact(data.len()).map_err(|_| {
        WeightLoadError::InvalidLayer(format!(
            "qwen4_exp {label}: cannot allocate {} entries",
            data.len()
        ))
    })?;
    for &value in data {
        let v = u64::try_from(value).map_err(|_| {
            WeightLoadError::InvalidLayer(format!(
                "qwen4_exp {label}: value {value} is negative or unrepresentable"
            ))
        })?;
        out.push(v);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn build_ple_bundle(
    root: &Path,
    specs: &[NativeTensorSpec],
    name_map: &mut HashMap<String, MlxArray>,
    layer: u32,
    vocab: u32,
    eos: u32,
    hc_count: usize,
    hidden: usize,
    ple_embed_dim: u32,
    ple_kernel: usize,
    ngram_size: u32,
    heads_per_ngram: u32,
    eps: f32,
) -> Result<Qwen4ExpPleBundle, WeightLoadError> {
    if ngram_size < 2 {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp layer {layer}: ngram_size must be >= 2"
        )));
    }
    let orders = u64::from(ngram_size - 1);
    let ple_heads = orders
        .checked_mul(u64::from(heads_per_ngram))
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| {
            WeightLoadError::InvalidLayer(format!(
                "qwen4_exp layer {layer}: ple head count overflow"
            ))
        })?;
    if ple_heads == 0 || !u64::from(ple_embed_dim).is_multiple_of(u64::from(ple_heads)) {
        return Err(WeightLoadError::InvalidLayer(format!(
            "qwen4_exp layer {layer}: ple_embed_dim {ple_embed_dim} is not divisible by head count {ple_heads}"
        )));
    }
    let row_width = as_usize(ple_embed_dim / ple_heads, "ple ngram row width")?;

    let expected_shards = specs
        .iter()
        .filter(|s| s.role == NativeTensorRole::NgramEmbedding && s.layer_index == Some(layer))
        .count();
    let table = NgramTable::open(
        root,
        specs,
        layer,
        expected_shards,
        row_width,
        DEFAULT_MAX_GATHER_BYTES,
    )
    .map_err(|e| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp layer {layer} ngram table: {e}"))
    })?;

    let multipliers = read_nonneg_i64_vec(
        &take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Qwen4ExpPleMultipliers,
            Some(layer),
            "ple_multipliers",
        )?,
        "ple_multipliers",
    )?;
    let head_offsets = read_nonneg_i64_vec(
        &take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Qwen4ExpPleHeadOffsets,
            Some(layer),
            "ple_head_offsets",
        )?,
        "ple_head_offsets",
    )?;
    let head_sizes = read_nonneg_i64_vec(
        &take_plain_required(
            specs,
            name_map,
            NativeTensorRole::Qwen4ExpPleHeadVocabSizes,
            Some(layer),
            "ple_head_vocab_sizes",
        )?,
        "ple_head_vocab_sizes",
    )?;

    let layout = NgramLayout::new(
        vocab,
        eos,
        multipliers,
        heads_per_ngram as usize,
        head_sizes,
        head_offsets,
        table.rows(),
    )
    .map_err(|e| {
        WeightLoadError::InvalidLayer(format!("qwen4_exp layer {layer} ngram layout: {e}"))
    })?;

    let operator = build_ple_operator(
        specs,
        name_map,
        layer,
        hc_count,
        hidden,
        ple_embed_dim as usize,
        ple_kernel,
        ngram_size as usize,
        eps,
    )?;

    Ok(Qwen4ExpPleBundle {
        operator,
        table,
        layout,
        embedding_width: ple_embed_dim as usize,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// Loads the real Qwen3-VL style tower of the pinned Flash Next pack when
    /// `AX_ENGINE_FLASH_NEXT_PACK_DIR` points at it (skipped otherwise).
    #[test]
    fn pinned_flash_next_pack_vision_tower_loads() {
        let Some(pack) = std::env::var_os("AX_ENGINE_FLASH_NEXT_PACK_DIR") else {
            return;
        };
        let tower = load_vision_tower(Path::new(&pack))
            .expect("vision tower loads")
            .expect("the pinned pack ships a tower");
        assert_eq!(tower.layers.len(), 27);
        assert!(tower.config.deepstack_visual_indexes.is_empty());
        assert_eq!(tower.mrope_section, vec![11, 11, 10]);
    }

    fn test_index(root: &Path, canonical: &Path) -> Option<HashMap<String, PathBuf>> {
        read_weight_index(root, canonical).unwrap()
    }

    #[test]
    fn ngram_discount_covers_scales_and_biases() {
        use ax_engine_core::{NativeTensorDataType, NativeTensorQuantization};
        fn table_spec(name: &str, role: NativeTensorRole) -> NativeTensorSpec {
            NativeTensorSpec {
                name: name.into(),
                role,
                layer_index: Some(1),
                dtype: NativeTensorDataType::U32,
                source_tensor_type: None,
                source_quantized: true,
                quantization: Some(NativeTensorQuantization {
                    bits: 8,
                    group_size: 32,
                    mode: "affine".into(),
                }),
                quantized_source: None,
                shape: vec![1024, 2],
                file: "ngram.safetensors".into(),
                offset_bytes: 0,
                length_bytes: 0,
            }
        }
        // The measured Flash Next table: 51,200,245,760 bytes of weights,
        // 57,600,276,480 bytes with the scales/biases planes. Discounting only
        // the NgramEmbedding role under-prices the table by 6.4 GB.
        let weights = 51_200_245_760u64;
        let scales = 6_000_000_000u64;
        let biases = 400_030_720u64;
        let mut specs = vec![
            table_spec(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
                NativeTensorRole::NgramEmbedding,
            ),
            // Quantization sidecars do not carry the n-gram role.
            table_spec(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales",
                NativeTensorRole::Other,
            ),
            table_spec(
                "model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases",
                NativeTensorRole::Other,
            ),
        ];
        specs[0].length_bytes = weights;
        specs[1].length_bytes = scales;
        specs[2].length_bytes = biases;
        // PLE head metadata and resident projections are not table bytes.
        specs.push(table_spec(
            "model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            NativeTensorRole::Qwen4ExpPleHeadOffsets,
        ));
        specs.push(table_spec(
            "model.layers.1.mlp.shared_expert.down_proj.weight",
            NativeTensorRole::FfnSharedExpertDown,
        ));
        specs[3].length_bytes = 24;
        specs[4].length_bytes = 7;
        assert_eq!(weights + scales + biases, 57_600_276_480);
        assert_eq!(
            never_loaded_ngram_bytes(&specs),
            weights + scales + biases,
            "the discount must price the whole table, not just the weight shards"
        );
    }

    fn schedule_projection(
        mode: &str,
        biases: bool,
    ) -> (NativeTensorSpec, HashMap<String, MlxArray>) {
        use ax_engine_core::{NativeTensorDataType, NativeTensorQuantization};
        let bits = if mode == "mxfp8" { 8 } else { 4 };
        let packed = 2 * bits as i32;
        let spec = NativeTensorSpec {
            name: "layers.0.gate.weight".into(),
            role: NativeTensorRole::FfnGateExps,
            layer_index: Some(0),
            dtype: NativeTensorDataType::U32,
            source_tensor_type: None,
            source_quantized: true,
            quantization: Some(NativeTensorQuantization {
                bits,
                group_size: 32,
                mode: mode.into(),
            }),
            quantized_source: None,
            shape: vec![2, 16, packed as u64],
            file: "experts.safetensors".into(),
            offset_bytes: 0,
            length_bytes: 2 * 16 * packed as u64 * 4,
        };
        let mut arrays = HashMap::from([
            (
                spec.name.clone(),
                mlx_sys::zeros(&[2, 16, packed], MlxDtype::Uint32, None),
            ),
            (
                "layers.0.gate.scales".into(),
                mlx_sys::zeros(
                    &[2, 16, 2],
                    if matches!(mode, "mxfp4" | "mxfp8") {
                        MlxDtype::Uint8
                    } else {
                        MlxDtype::Bfloat16
                    },
                    None,
                ),
            ),
        ]);
        if biases {
            arrays.insert(
                "layers.0.gate.biases".into(),
                mlx_sys::zeros(&[2, 16, 2], MlxDtype::Bfloat16, None),
            );
        }
        (spec, arrays)
    }

    #[test]
    fn mxfp8_target_schedule_agrees_for_resident_and_streamed_pairs() {
        let (spec, arrays) = schedule_projection("mxfp8", false);
        let specs = [spec];
        let classify = |mode, streamed: bool| {
            let (layers, modes, index, resident) = if streamed {
                (
                    HashSet::from([0]),
                    ExpertQuantizationModes::from([(
                        specs[0].name.clone(),
                        ExpertQuantizationMode::Mxfp8,
                    )]),
                    Some(HashMap::from([(
                        "layers.0.gate.scales".to_string(),
                        PathBuf::from("experts.safetensors"),
                    )])),
                    HashMap::new(),
                )
            } else {
                (
                    HashSet::new(),
                    ExpertQuantizationModes::new(),
                    None,
                    arrays.clone(),
                )
            };
            classify_target_schedule(mode, &specs, &resident, &layers, &modes, index.as_ref())
        };
        for streamed in [false, true] {
            assert_eq!(
                classify(Some(ExpertQuantizationMode::Mxfp8), streamed),
                Qwen4ExpTargetSchedule::CanonicalSingleton
            );
            for other in [None, Some(ExpertQuantizationMode::Mxfp4)] {
                assert!(matches!(
                    classify(other, streamed),
                    Qwen4ExpTargetSchedule::Unavailable(_)
                ));
            }
        }
    }

    #[test]
    fn mxfp4_target_schedule_admits_mxfp8_protection_floors() {
        let (expert, mut arrays) = schedule_projection("mxfp4", false);
        let (mut router, router_arrays) = schedule_projection("mxfp8", false);
        router.name = "layers.0.router.weight".into();
        router.role = NativeTensorRole::FfnGateInp;
        arrays.extend(
            router_arrays
                .into_iter()
                .map(|(name, array)| (name.replace("layers.0.gate.", "layers.0.router."), array)),
        );
        let mut mxfp8_expert = router.clone();
        mxfp8_expert.role = NativeTensorRole::FfnUpExps;
        let classify = |mode, specs: &[NativeTensorSpec]| {
            classify_target_schedule(
                mode,
                specs,
                &arrays,
                &HashSet::new(),
                &ExpertQuantizationModes::new(),
                None,
            )
        };
        let floors = [expert.clone(), router];
        assert_eq!(
            classify(Some(ExpertQuantizationMode::Mxfp4), &floors),
            Qwen4ExpTargetSchedule::CanonicalSingleton
        );
        // Without an audited MX envelope the floors do not schedule.
        assert!(matches!(
            classify(None, &floors),
            Qwen4ExpTargetSchedule::Unavailable(_)
        ));
        // An MXFP8 expert inside an audited MXFP4 pack is not a floor.
        assert!(matches!(
            classify(Some(ExpertQuantizationMode::Mxfp4), &[expert, mxfp8_expert]),
            Qwen4ExpTargetSchedule::Unavailable(_)
        ));
    }

    #[test]
    fn target_schedule_binds_resolved_modes_and_preserves_affine() {
        let (spec, mut arrays) = schedule_projection("mxfp4", false);
        let classify =
            |admitted: bool, spec: &NativeTensorSpec, arrays: &HashMap<String, MlxArray>| {
                classify_target_schedule(
                    admitted.then_some(ExpertQuantizationMode::Mxfp4),
                    std::slice::from_ref(spec),
                    arrays,
                    &HashSet::new(),
                    &ExpertQuantizationModes::new(),
                    None,
                )
            };
        assert_eq!(
            classify(true, &spec, &arrays),
            Qwen4ExpTargetSchedule::CanonicalSingleton
        );
        assert!(matches!(
            classify(false, &spec, &arrays),
            Qwen4ExpTargetSchedule::Unavailable(_)
        ));
        for violation in [
            "bias",
            "missing_scale",
            "scale_dtype",
            "scale_shape",
            "unknown",
        ] {
            let mut changed = spec.clone();
            let mut bad = arrays.clone();
            match violation {
                "bias" => {
                    bad.insert(
                        "layers.0.gate.biases".into(),
                        mlx_sys::zeros(&[2, 16, 2], MlxDtype::Bfloat16, None),
                    );
                }
                "missing_scale" => {
                    bad.remove("layers.0.gate.scales");
                }
                "scale_dtype" => {
                    bad.insert(
                        "layers.0.gate.scales".into(),
                        mlx_sys::zeros(&[2, 16, 2], MlxDtype::Bfloat16, None),
                    );
                }
                "scale_shape" => {
                    bad.insert(
                        "layers.0.gate.scales".into(),
                        mlx_sys::zeros(&[2, 16, 1], MlxDtype::Uint8, None),
                    );
                }
                "unknown" => changed.quantization.as_mut().unwrap().mode = "mxfp8".into(),
                _ => unreachable!(),
            }
            assert!(
                matches!(
                    classify(true, &changed, &bad),
                    Qwen4ExpTargetSchedule::Unavailable(_)
                ),
                "accepted {violation}"
            );
        }
        let (affine, affine_arrays) = schedule_projection("affine", true);
        assert_eq!(
            classify(false, &affine, &affine_arrays),
            Qwen4ExpTargetSchedule::LegacyBatched
        );
        let (fallback, fallback_arrays) = schedule_projection("affine", false);
        for admitted in [false, true] {
            assert!(
                matches!(
                    classify(admitted, &fallback, &fallback_arrays),
                    Qwen4ExpTargetSchedule::Unavailable(_)
                ),
                "scales-only fallback must not become affine or override admission"
            );
        }
        // The real mixed pack's protected affine companion stays ordinary, but
        // its sequence schedule follows the admitted MXFP4 trunk.
        let mut companion = affine;
        companion.name = "router.weight".into();
        companion.role = NativeTensorRole::FfnGateInp;
        companion.shape = vec![16, 16];
        companion.quantization.as_mut().unwrap().bits = 8;
        for (name, shape, dtype) in [
            ("router.weight", vec![16, 16], MlxDtype::Uint32),
            ("router.scales", vec![16, 2], MlxDtype::Bfloat16),
            ("router.biases", vec![16, 2], MlxDtype::Bfloat16),
        ] {
            arrays.insert(name.into(), mlx_sys::zeros(&shape, dtype, None));
        }
        assert_eq!(
            classify_target_schedule(
                Some(ExpertQuantizationMode::Mxfp4),
                &[spec, companion],
                &arrays,
                &HashSet::new(),
                &ExpertQuantizationModes::new(),
                None
            ),
            Qwen4ExpTargetSchedule::CanonicalSingleton
        );
    }

    #[test]
    fn implicit_affine_expert_sidecars_use_headers_without_payload_reads() {
        use std::io::Write;
        let root = std::env::temp_dir().join(format!(
            "ax-flash-affine-header-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::create_dir(&root).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(root.clone());
        let canonical = root.canonicalize().unwrap();
        let (spec, _) = schedule_projection("affine", true);
        let modes =
            ExpertQuantizationModes::from([(spec.name.clone(), ExpertQuantizationMode::Affine)]);
        let write_header = |with_bias: bool| {
            let mut header = serde_json::json!({
                "layers.0.gate.weight": {"dtype": "U32", "shape": [2,16,8], "data_offsets": [0,1024]},
                "layers.0.gate.scales": {"dtype": "BF16", "shape": [2,16,2], "data_offsets": [1024,1152]},
                "ignored": {"dtype": "I64", "shape": [1], "data_offsets": [0,8]},
            });
            if with_bias {
                header["layers.0.gate.biases"] = serde_json::json!({
                    "dtype": "BF16", "shape": [2,16,2], "data_offsets": [1152,1280],
                });
            }
            let header = serde_json::to_vec(&header).unwrap();
            let mut file = std::fs::File::create(root.join("experts.safetensors")).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(&header).unwrap();
            // Sparse payload extent: the test never writes or reads weight data.
            file.set_len(8 + header.len() as u64 + 1280).unwrap();
        };
        write_header(true);
        let mut index = HashMap::new();
        let readers = admit_implicit_affine_sidecars(
            &root,
            &canonical,
            std::slice::from_ref(&spec),
            &HashSet::from([0]),
            &modes,
            &mut index,
        )
        .unwrap();
        assert_eq!(readers.len(), 1);
        assert!(
            readers
                .iter()
                .all(|reader| reader.payload_bytes_read() == 0)
        );
        assert_eq!(
            classify_target_schedule(
                None,
                std::slice::from_ref(&spec),
                &HashMap::new(),
                &HashSet::from([0]),
                &modes,
                Some(&index)
            ),
            Qwen4ExpTargetSchedule::LegacyBatched
        );
        drop(readers);
        write_header(false);
        let mut index = HashMap::new();
        assert!(
            admit_implicit_affine_sidecars(
                &root,
                &canonical,
                std::slice::from_ref(&spec),
                &HashSet::from([0]),
                &modes,
                &mut index
            )
            .is_err()
        );
        assert!(
            index.is_empty(),
            "failed header admission must not publish partial bindings"
        );
        assert!(matches!(
            classify_target_schedule(
                None,
                &[spec],
                &HashMap::new(),
                &HashSet::from([0]),
                &modes,
                Some(&index)
            ),
            Qwen4ExpTargetSchedule::Unavailable(_)
        ));
    }

    #[test]
    fn mtp_verifier_selection_is_explicit_and_only_relaxes_audited_mxfp4() {
        use Qwen4ExpMtpVerifierSelection::{Batched, Block, Canonical};
        for unset in [
            None,
            Some(""),
            Some("  "),
            Some("canonical"),
            Some(" canonical\n"),
        ] {
            assert_eq!(parse_mtp_verifier_selection(unset), Ok(Canonical));
        }
        assert_eq!(parse_mtp_verifier_selection(Some("batched")), Ok(Batched));
        assert_eq!(parse_mtp_verifier_selection(Some("block")), Ok(Block));
        for bad in ["batch", "1", "true", "BATCHED", "legacy", "BLOCK"] {
            let reason = parse_mtp_verifier_selection(Some(bad)).unwrap_err();
            assert!(reason.contains(MTP_VERIFIER_ENV) && reason.contains(bad));
        }

        let select = select_target_schedule;
        assert_eq!(
            select(Qwen4ExpTargetSchedule::CanonicalSingleton, Ok(Canonical)),
            Qwen4ExpTargetSchedule::CanonicalSingleton
        );
        assert_eq!(
            select(Qwen4ExpTargetSchedule::CanonicalSingleton, Ok(Batched)),
            Qwen4ExpTargetSchedule::LegacyBatched
        );
        assert_eq!(
            select(Qwen4ExpTargetSchedule::CanonicalSingleton, Ok(Block)),
            Qwen4ExpTargetSchedule::LegacyBlock
        );
        for selection in [Canonical, Batched, Block] {
            assert_eq!(
                select(Qwen4ExpTargetSchedule::LegacyBatched, Ok(selection)),
                Qwen4ExpTargetSchedule::LegacyBatched
            );
        }
        // An unclassified or rejected format is never relaxed into a schedule.
        for selection in [Canonical, Batched, Block] {
            assert_eq!(
                select(
                    Qwen4ExpTargetSchedule::Unavailable("format".into()),
                    Ok(selection)
                ),
                Qwen4ExpTargetSchedule::Unavailable("format".into())
            );
        }
        assert_eq!(
            select(
                Qwen4ExpTargetSchedule::Unavailable("format".into()),
                Err("selection".into())
            ),
            Qwen4ExpTargetSchedule::Unavailable("format".into())
        );
        // A malformed request fails closed instead of falling back silently.
        for schedule in [
            Qwen4ExpTargetSchedule::CanonicalSingleton,
            Qwen4ExpTargetSchedule::LegacyBatched,
            Qwen4ExpTargetSchedule::LegacyBlock,
        ] {
            assert_eq!(
                select(schedule, Err("selection".into())),
                Qwen4ExpTargetSchedule::Unavailable("selection".into())
            );
        }
    }

    #[test]
    fn target_schedule_streamed_and_resident_agree_without_expert_payloads() {
        let (spec, arrays) = schedule_projection("mxfp4", false);
        let specs = [spec];
        let index: HashMap<_, _> = arrays
            .keys()
            .map(|name| (name.clone(), PathBuf::from("missing-expert-payload")))
            .collect();
        let modes =
            ExpertQuantizationModes::from([(specs[0].name.clone(), ExpertQuantizationMode::Mxfp4)]);
        let resident = classify_target_schedule(
            Some(ExpertQuantizationMode::Mxfp4),
            &specs,
            &arrays,
            &HashSet::new(),
            &ExpertQuantizationModes::new(),
            Some(&index),
        );
        let streamed = classify_target_schedule(
            Some(ExpertQuantizationMode::Mxfp4),
            &specs,
            &HashMap::new(),
            &HashSet::from([0]),
            &modes,
            Some(&index),
        );
        assert_eq!(resident, Qwen4ExpTargetSchedule::CanonicalSingleton);
        assert_eq!(streamed, resident);
        for violation in ["mode", "scale", "bias", "missing_mode"] {
            let mut changed_modes = modes.clone();
            let mut changed_index = index.clone();
            match violation {
                "mode" => {
                    changed_modes.insert(specs[0].name.clone(), ExpertQuantizationMode::Affine);
                }
                "scale" => {
                    changed_index.remove("layers.0.gate.scales");
                }
                "bias" => {
                    changed_index.insert(
                        "layers.0.gate.biases".into(),
                        "missing-expert-payload".into(),
                    );
                }
                "missing_mode" => changed_modes.clear(),
                _ => unreachable!(),
            }
            assert!(
                matches!(
                    classify_target_schedule(
                        Some(ExpertQuantizationMode::Mxfp4),
                        &specs,
                        &HashMap::new(),
                        &HashSet::from([0]),
                        &changed_modes,
                        Some(&changed_index)
                    ),
                    Qwen4ExpTargetSchedule::Unavailable(_)
                ),
                "accepted {violation}"
            );
        }
        let (affine, affine_arrays) = schedule_projection("affine", true);
        let affine_index = affine_arrays
            .keys()
            .map(|name| (name.clone(), PathBuf::from("missing-expert-payload")))
            .collect();
        let modes =
            ExpertQuantizationModes::from([(affine.name.clone(), ExpertQuantizationMode::Affine)]);
        assert_eq!(
            classify_target_schedule(
                None,
                &[affine],
                &HashMap::new(),
                &HashSet::from([0]),
                &modes,
                Some(&affine_index)
            ),
            Qwen4ExpTargetSchedule::LegacyBatched
        );
    }

    #[test]
    #[ignore = "requires a real Flash Next pack and captured QSA inputs"]
    fn qsa_real_pack_same_input_replay() {
        use crate::model::qwen4_exp::profiling;
        use crate::model::shared::ProjectionBatchPolicy;
        use crate::model::shared::qwen4_exp_attention::Qwen4ExpAttentionCache;
        use sha2::{Digest, Sha256};

        let root = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_CANDIDATE_PACK_DIR").unwrap());
        let replay = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_QSA_REPLAY_DIR").unwrap());
        let output = PathBuf::from(std::env::var_os("AX_FLASH_NEXT_SMOKE_OUTPUT").unwrap());
        let mut manifest: NativeModelManifest =
            serde_json::from_slice(&std::fs::read(root.join("model-manifest.json")).unwrap())
                .unwrap();
        assert_eq!(manifest.model_family, "qwen4_exp");
        let roles = [
            NativeTensorRole::AttentionQ,
            NativeTensorRole::AttentionK,
            NativeTensorRole::AttentionV,
            NativeTensorRole::AttentionO,
            NativeTensorRole::AttentionQNorm,
            NativeTensorRole::AttentionKNorm,
            NativeTensorRole::Qwen4ExpIndexerQkProj,
            NativeTensorRole::Qwen4ExpIndexerQNorm,
            NativeTensorRole::Qwen4ExpIndexerKNorm,
        ];
        manifest
            .tensors
            .retain(|spec| spec.layer_index == Some(3) && roles.contains(&spec.role));
        assert_eq!(manifest.tensors.len(), roles.len());
        for role in roles {
            assert_eq!(
                manifest.tensors.iter().filter(|s| s.role == role).count(),
                1
            );
        }
        let canonical = root.canonicalize().unwrap();
        let index = read_weight_index(&root, &canonical).unwrap();
        let mut name_map = load_resident_tensors(
            &root,
            &canonical,
            index.as_ref(),
            &manifest,
            &HashSet::new(),
            ResidentReader::Mapped,
        )
        .unwrap();
        let loaded_names: Vec<_> = {
            let mut names: Vec<_> = name_map.keys().cloned().collect();
            names.sort();
            names
        };
        sanitize_norms_and_convs(manifest.weight_sanitize, &manifest.tensors, &mut name_map)
            .unwrap();
        let hidden = manifest.hidden_size as usize;
        let rotary =
            (manifest.attention_head_dim as f32 * manifest.partial_rotary_factor.unwrap()) as usize;
        let rope = manifest.rope_theta.unwrap() as f32;
        let eps = manifest.rms_norm_eps.unwrap();
        let cfg = &manifest.qwen4_exp;
        let main = Qwen4ExpAttentionConfig::new(
            hidden,
            manifest.attention_head_count as usize,
            manifest.kv_head_count as usize,
            manifest.attention_head_dim as usize,
            rotary,
            rope,
            eps,
        )
        .unwrap();
        let indexer = QsaConfig::new(
            cfg.indexer_n_heads.unwrap() as usize,
            cfg.indexer_kv_heads.unwrap() as usize,
            cfg.indexer_head_dim.unwrap() as usize,
            rotary,
            cfg.indexer_compress_ratio.unwrap() as usize,
            cfg.indexer_budget.unwrap() as usize,
            hidden,
            eps,
            rope,
        )
        .unwrap();
        let attention =
            build_qsa_attention(&manifest.tensors, &mut name_map, 3, main, indexer).unwrap();
        assert!(name_map.is_empty());
        let inputs: serde_json::Value =
            serde_json::from_slice(&std::fs::read(replay.join("manifest.json")).unwrap()).unwrap();
        let tokens = inputs["input_ids"].as_array().unwrap().len();
        let chunk = inputs["prefill_chunk_size"].as_u64().unwrap() as usize;
        let singles = 1 + inputs["teacher_force_ids"].as_array().unwrap().len();
        assert!((2..=4096).contains(&tokens) && (1..=128).contains(&chunk));
        assert!(tokens + singles - 1 <= 4096);
        let prefix_steps = (tokens - 1).div_ceil(chunk);
        let stages = replay.join("native-observed/stages");
        let bytes = |array: &MlxArray| {
            let array = astype(array, MlxDtype::Float32, None);
            mlx_sys::try_eval(&[&array]).unwrap();
            array
                .data_f32()
                .iter()
                .flat_map(|value| {
                    assert!(value.is_finite());
                    value.to_le_bytes()
                })
                .collect::<Vec<_>>()
        };
        let fingerprint = |array: &MlxArray| {
            serde_json::json!({"shape": array.shape(), "dtype": format!("{:?}", array.dtype()),
                "sha256": format!("{:x}", Sha256::digest(bytes(array)))})
        };
        let mut cache = Qwen4ExpAttentionCache::empty();
        let mut position = 0;
        let mut records = Vec::new();
        for step in 0..prefix_steps + singles {
            let name = format!("forward-{}", step + 1);
            let meta: serde_json::Value = serde_json::from_slice(
                &std::fs::read(stages.join(format!("{name}-attention_hc_read.json"))).unwrap(),
            )
            .unwrap();
            assert_eq!(meta["layer"], 3);
            assert_eq!(meta["dtype"], "Bfloat16");
            let seq = if step < prefix_steps {
                chunk.min(tokens - 1 - position)
            } else {
                1
            };
            assert_eq!(meta["shape"], serde_json::json!([1, seq, hidden]));
            let payload =
                std::fs::read(stages.join(format!("{name}-attention_hc_read.f32le"))).unwrap();
            assert_eq!(payload.len(), seq * hidden * 4);
            let values: Vec<f32> = payload
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            let input = mlx_sys::reshape(
                &MlxArray::from_f32_slice(&values),
                &[1, seq as i32, hidden as i32],
                None,
            );
            let input = astype(&input, MlxDtype::Bfloat16, None);
            assert_eq!(bytes(&input), payload);
            profiling::begin_forward_dump();
            profiling::layer(3);
            let result = attention
                .forward(&input, &cache, position, ProjectionBatchPolicy::Shared)
                .unwrap();
            let delta = bytes(result.delta());
            assert_eq!(
                delta,
                std::fs::read(stages.join(format!("{name}-qsa_output.f32le"))).unwrap(),
                "full-model output at step {step}"
            );
            position += seq;
            cache = result.into_next_state();
            assert_eq!(cache.token_count().unwrap(), position);
            assert_eq!(cache.index().token_count().unwrap(), position);
            records.push(serde_json::json!({"step": step, "position": position,
                "output_sha256": format!("{:x}", Sha256::digest(&delta)),
                "input_sha256": format!("{:x}", Sha256::digest(&payload)),
                "cache": [fingerprint(&cache.flat_keys().unwrap()),
                    fingerprint(&cache.flat_values().unwrap()),
                    fingerprint(cache.index().keys().unwrap())]}));
            eprintln!("qsa replay position={position}");
        }
        assert_eq!(position, tokens + singles - 1);
        std::fs::write(
            output,
            serde_json::to_vec_pretty(&serde_json::json!({"completed": true,
                "qualification": false, "loaded_names": loaded_names, "records": records,
                "full_model_outputs_exact": true, "peak_mlx_bytes": mlx_sys::get_peak_memory()}))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn paging_plan_binds_native_metadata_without_reading_payloads() {
        use ax_engine_core::{NativeTensorDataType, NativeTensorQuantization};
        let root = std::env::temp_dir().join(format!(
            "ax-flash-paging-contract-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&root).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(root.clone());
        for name in ["experts.safetensors", "other.safetensors"] {
            // Admission must not attempt to parse or evaluate these payloads.
            std::fs::write(root.join(name), b"metadata-only fixture").unwrap();
        }
        let canonical = root.canonicalize().unwrap();
        let specs: Vec<_> = [
            ("gate", NativeTensorRole::FfnGateExps),
            ("up", NativeTensorRole::FfnUpExps),
            ("down", NativeTensorRole::FfnDownExps),
        ]
        .into_iter()
        .map(|(name, role)| NativeTensorSpec {
            name: format!("layers.0.mlp.{name}.weight"),
            role,
            layer_index: Some(0),
            dtype: NativeTensorDataType::U32,
            source_tensor_type: None,
            source_quantized: true,
            quantization: Some(NativeTensorQuantization {
                bits: 4,
                group_size: 32,
                mode: "affine".into(),
            }),
            quantized_source: None,
            shape: vec![4, 64, 8],
            file: "experts.safetensors".into(),
            offset_bytes: 0,
            length_bytes: 8192,
        })
        .collect();
        let plan = crate::expert_stream::infer_layer_stack_manifest(&specs, 2).unwrap();
        assert_eq!(
            validate_expert_paging_contract(
                &root,
                &canonical,
                test_index(&root, &canonical).as_ref(),
                &specs,
                2,
                &plan
            )
            .unwrap()
            .0,
            HashSet::from([0])
        );
        let mut mxfp4_specs = specs.clone();
        for spec in &mut mxfp4_specs {
            spec.quantization.as_mut().unwrap().mode = "mxfp4".into();
        }
        let (layers, modes) = validate_expert_paging_contract(
            &root,
            &canonical,
            test_index(&root, &canonical).as_ref(),
            &mxfp4_specs,
            2,
            &plan,
        )
        .unwrap();
        assert_eq!(layers, HashSet::from([0]));
        assert_eq!(modes.len(), 3);
        assert!(
            modes
                .values()
                .all(|mode| *mode == ExpertQuantizationMode::Mxfp4)
        );
        let index = mxfp4_specs
            .iter()
            .flat_map(|spec| {
                let base = spec.name.strip_suffix(".weight").unwrap();
                [spec.name.clone(), format!("{base}.scales")]
                    .map(|name| (name, canonical.join("experts.safetensors")))
            })
            .collect();
        assert_eq!(
            classify_target_schedule(
                Some(ExpertQuantizationMode::Mxfp4),
                &mxfp4_specs,
                &HashMap::new(),
                &layers,
                &modes,
                Some(&index),
            ),
            Qwen4ExpTargetSchedule::CanonicalSingleton,
            "validated pager metadata must classify without parsing placeholder payloads"
        );
        for violation in [
            "bits",
            "group",
            "layer",
            "count",
            "projection",
            "partial",
            "duplicate",
            "file",
            "unknown",
            "mode",
            "topk",
        ] {
            let mut changed = plan.clone();
            let mut changed_specs = specs.clone();
            match violation {
                "bits" => changed.tensors[0].bits = 8,
                "group" => changed.tensors[0].group_size = 64,
                "layer" => changed.tensors[0].layer = 1,
                "count" => changed.tensors[0].num_experts = 8,
                "projection" => {
                    changed.tensors[0].parsed_proj = Some(crate::expert_stream::ExpertProj::Up)
                }
                "partial" => {
                    changed.tensors.pop();
                }
                "duplicate" => changed.tensors.push(changed.tensors[0].clone()),
                "file" => changed.tensors[0].file = "other.safetensors".into(),
                "unknown" => changed.tensors[0].name = "unrecognized.weight".into(),
                "mode" => changed_specs[0].quantization.as_mut().unwrap().mode = "mxfp8".into(),
                "topk" => changed.experts_per_tok = 1,
                _ => unreachable!(),
            }
            assert!(
                validate_expert_paging_contract(
                    &root,
                    &canonical,
                    test_index(&root, &canonical).as_ref(),
                    &changed_specs,
                    2,
                    &changed
                )
                .is_err(),
                "accepted {violation}"
            );
        }
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {"layers.0.mlp.gate.scales": "other.safetensors"}
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(
            validate_expert_paging_contract(
                &root,
                &canonical,
                test_index(&root, &canonical).as_ref(),
                &specs,
                2,
                &plan
            )
            .is_err(),
            "cross-file scale needs an explicit paging entry"
        );
        let mut explicit = plan;
        let mut sidecar = explicit.tensors[0].clone();
        sidecar.name = "layers.0.mlp.gate.scales".into();
        sidecar.file = "other.safetensors".into();
        explicit.tensors.push(sidecar);
        assert!(
            validate_expert_paging_contract(
                &root,
                &canonical,
                test_index(&root, &canonical).as_ref(),
                &specs,
                2,
                &explicit
            )
            .is_ok()
        );
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": {"layers.0.mlp.gate.bias": "other.safetensors"}
            }))
            .unwrap(),
        )
        .unwrap();
        explicit.tensors.pop();
        assert!(
            validate_expert_paging_contract(
                &root,
                &canonical,
                test_index(&root, &canonical).as_ref(),
                &specs,
                2,
                &explicit
            )
            .is_err(),
            "an unsupported indexed dense bias must not be silently skipped"
        );
    }

    fn conv_contract_spec(name: &str) -> NativeTensorSpec {
        let mut spec = norm_contract_spec(name, NativeTensorRole::LinearAttentionConv1d);
        spec.shape = vec![2, 3, 1];
        spec
    }

    fn norm_contract_spec(name: &str, role: NativeTensorRole) -> NativeTensorSpec {
        use ax_engine_core::NativeTensorDataType;
        NativeTensorSpec {
            name: name.into(),
            // The file name looks like a third-party folded pack. The contract
            // must ignore it.
            role,
            layer_index: Some(0),
            dtype: NativeTensorDataType::F32,
            source_tensor_type: None,
            source_quantized: false,
            quantization: None,
            quantized_source: None,
            shape: vec![2],
            file: "optiq-community-folded-2bit.safetensors".into(),
            offset_bytes: 0,
            length_bytes: 8,
        }
    }

    fn norm_contract_manifest(sanitize: WeightSanitize) -> NativeModelManifest {
        let mut manifest: NativeModelManifest = serde_json::from_value(serde_json::json!({
            "schema_version": "ax.native_model.v1",
            "model_family": "qwen4_exp",
            "tensor_format": "safetensors",
            "layer_count": 1,
            "hidden_size": 4,
            "attention_head_count": 1,
            "attention_head_dim": 4,
            "kv_head_count": 1,
            "vocab_size": 8,
            "tensors": [{
                "name": "layers.0.self_attn.q_norm.weight",
                "role": "attention_q_norm",
                "dtype": "f32",
                "shape": [2],
                "file": "optiq-community-folded-2bit.safetensors",
                "offset_bytes": 0,
                "length_bytes": 8
            }]
        }))
        .unwrap();
        manifest.weight_sanitize = sanitize;
        manifest
    }

    #[test]
    fn aligned_reader_requires_a_requested_resident_mxfp4_trunk() {
        use ResidentReader::{AlignedBuffered, AlignedNoCache, Mapped};
        let mx = Some(ExpertQuantizationMode::Mxfp4);
        for (buffered, nocache, aligned) in [
            (false, false, Mapped),
            (true, false, AlignedBuffered),
            (false, true, AlignedNoCache),
            (true, true, AlignedNoCache),
        ] {
            let expected = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                aligned
            } else {
                Mapped
            };
            assert_eq!(
                select_resident_reader(mx, false, Some(buffered), nocache, None),
                expected
            );
            assert_eq!(
                select_resident_reader(mx, true, Some(buffered), nocache, None),
                Mapped
            );
            assert_eq!(
                select_resident_reader(
                    Some(ExpertQuantizationMode::Mxfp8),
                    false,
                    Some(buffered),
                    nocache,
                    None,
                ),
                Mapped
            );
            assert_eq!(
                select_resident_reader(None, false, Some(buffered), nocache, None),
                Mapped
            );
        }
    }

    #[test]
    fn automatic_buffered_reader_requires_an_exact_session_budget() {
        use crate::expert_stream::SessionResidencyBudget;
        use ResidentReader::{AlignedBuffered, AlignedNoCache, Automatic, Mapped};

        let format = Some(ExpertQuantizationMode::Mxfp4);
        let budget = SessionResidencyBudget {
            kv_pool_tokens: 32_768,
            max_live_sequences: Some(1),
            prefill_chunk: 2_048,
        };
        let cases = [
            (None, false, Some(budget), Automatic),
            (Some(false), false, Some(budget), Mapped),
            (Some(true), false, None, AlignedBuffered),
            (Some(false), true, Some(budget), AlignedNoCache),
            (None, true, Some(budget), AlignedNoCache),
            (None, false, None, Mapped),
            (
                None,
                false,
                Some(SessionResidencyBudget {
                    prefill_chunk: 512,
                    ..budget
                }),
                Mapped,
            ),
            (
                None,
                false,
                Some(SessionResidencyBudget {
                    kv_pool_tokens: 65_536,
                    ..budget
                }),
                Mapped,
            ),
            (
                None,
                false,
                Some(SessionResidencyBudget {
                    max_live_sequences: Some(2),
                    ..budget
                }),
                Mapped,
            ),
            (
                None,
                false,
                Some(SessionResidencyBudget {
                    max_live_sequences: None,
                    ..budget
                }),
                Mapped,
            ),
        ];
        for (buffered, nocache, budget, expected) in cases {
            let expected = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                expected
            } else {
                Mapped
            };
            assert_eq!(
                select_resident_reader(format, false, buffered, nocache, budget),
                expected
            );
        }
        assert_eq!(
            select_resident_reader(format, true, None, false, Some(budget)),
            Mapped
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn aligned_reader_keeps_the_mapped_resident_tensor_selection() {
        let root = norm_contract_dir("resident-reader");
        let canonical = root.canonicalize().unwrap();
        let manifest = norm_contract_manifest(WeightSanitize::None);
        let tensor = &manifest.tensors[0];
        let name = &tensor.name;
        let header = serde_json::to_vec(&serde_json::json!({
            name: {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "unused": {"dtype": "UNSUPPORTED", "shape": [2], "data_offsets": [8, 16]},
        }))
        .unwrap();
        let values: [f32; 2] = [1.25, -2.5];
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend(header);
        shard.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        shard.extend([0; 8]);
        std::fs::write(root.join(&tensor.file), shard).unwrap();
        for reader in [
            ResidentReader::Mapped,
            ResidentReader::AlignedBuffered,
            ResidentReader::AlignedNoCache,
        ] {
            let loaded =
                load_resident_tensors(&root, &canonical, None, &manifest, &HashSet::new(), reader)
                    .unwrap();
            assert_eq!(loaded.len(), 1);
            assert_eq!(loaded[name].data_f32(), &values);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    pub(super) fn norm_contract_dir(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "ax-qwen4-norm-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn write_json(dir: &Path, name: &str, value: &serde_json::Value) {
        std::fs::write(dir.join(name), serde_json::to_vec(value).unwrap()).unwrap();
    }

    fn audited_flash_next_axquant() -> serde_json::Value {
        serde_json::json!({
            "schema_version": "axquant.artifact.v2",
            "axquant_version": "1.9.0",
            "quantizer": "axquant",
            "format": "mlx",
            "source_model": {
                "architecture": "Qwen4ExpForConditionalGeneration",
                "model_id": "Qwen/Qwen3.8-Flash-Next",
                "revision": "de4b8e4d43b917e7706784d8bb445c9af86a3540",
            },
            "runtime": {
                "primary_runtime": {
                    "name": "mlx-vlm",
                    "standard_mlx_weights": true,
                },
            },
        })
    }

    fn f32_view(array: &MlxArray) -> Vec<f32> {
        let array = astype(array, MlxDtype::Float32, None);
        eval(&[&array]);
        array.data_f32().to_vec()
    }

    #[test]
    fn folded_gain_not_lifted_twice() {
        let root = norm_contract_dir("folded");
        write_json(
            &root,
            "axquant_manifest.json",
            &serde_json::json!({
                "runtime": {"ax_engine": {"weight_layout": {"norm_weights": "folded"}}}
            }),
        );
        // Values sit on both sides of 1. A value probe would treat 0 as a
        // delta and 1.25 as already folded. Metadata says folded for both.
        let stored = astype(
            &MlxArray::from_f32_slice(&[1.25, 0.0]),
            MlxDtype::Bfloat16,
            None,
        );
        eval(&[&stored]);
        let before = f32_view(&stored);
        let specs = vec![norm_contract_spec(
            "layers.0.self_attn.q_norm.weight",
            NativeTensorRole::AttentionQNorm,
        )];
        let manifest = norm_contract_manifest(WeightSanitize::None);
        let contract = resolve_norm_gain_contract(&root, &manifest, true).unwrap();
        let mut tensors = HashMap::from([("layers.0.self_attn.q_norm.weight".into(), stored)]);
        apply_norm_gain_contract(contract, &specs, &mut tensors).unwrap();
        let gained = &tensors["layers.0.self_attn.q_norm.weight"];
        assert_eq!(gained.dtype(), MlxDtype::Bfloat16);
        assert_eq!(f32_view(gained), before);
        assert_ne!(f32_view(gained)[0], 2.25);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn delta_gain_lifted_once_in_f32() {
        let root = norm_contract_dir("delta");
        let specs = vec![
            norm_contract_spec(
                "layers.0.self_attn.q_norm.weight",
                NativeTensorRole::AttentionQNorm,
            ),
            norm_contract_spec("gdn", NativeTensorRole::LinearAttentionNorm),
        ];
        let manifest = norm_contract_manifest(WeightSanitize::HfNormOnly);
        let contract = resolve_norm_gain_contract(&root, &manifest, true).unwrap();
        // 1.5 already looks like an effective gain. Metadata still says delta,
        // so it is lifted once, in fp32, and not a second time.
        let mut tensors = HashMap::from([(
            "layers.0.self_attn.q_norm.weight".into(),
            MlxArray::from_f32_slice(&[0.25, 1.5]),
        )]);
        apply_norm_gain_contract(contract, &specs, &mut tensors).unwrap();
        let gained = &tensors["layers.0.self_attn.q_norm.weight"];
        assert_eq!(gained.dtype(), MlxDtype::Float32);
        assert_eq!(gained.data_f32(), &[1.25, 2.5]);

        // The audited MXFP4 exporter identity selects the same one-time fp32
        // lift as an explicit hf_norm_only manifest, including the historical
        // BF16 delta bits.
        write_json(
            &root,
            "axquant_manifest.json",
            &audited_flash_next_axquant(),
        );
        let from_identity =
            resolve_norm_gain_contract(&root, &norm_contract_manifest(WeightSanitize::None), true)
                .unwrap();
        let from_manifest = resolve_norm_gain_contract(
            &root,
            &norm_contract_manifest(WeightSanitize::HfNormOnly),
            true,
        )
        .unwrap();
        assert_eq!(from_identity, from_manifest);
        let raw = astype(
            &MlxArray::from_f32_slice(&[0.003, -0.003]),
            MlxDtype::Bfloat16,
            None,
        );
        let mut legacy = HashMap::from([("layers.0.self_attn.q_norm.weight".into(), raw.clone())]);
        let mut via_identity = legacy.clone();
        sanitize_norms_and_convs(WeightSanitize::HfNormOnly, &specs, &mut legacy).unwrap();
        apply_norm_gain_contract(from_identity, &specs, &mut via_identity).unwrap();
        assert_eq!(
            via_identity["layers.0.self_attn.q_norm.weight"].dtype(),
            MlxDtype::Float32
        );
        assert_eq!(
            via_identity["layers.0.self_attn.q_norm.weight"].data_f32(),
            legacy["layers.0.self_attn.q_norm.weight"].data_f32()
        );
        assert_eq!(
            via_identity["layers.0.self_attn.q_norm.weight"].data_f32(),
            &[f32::from_bits(0x3f806280), f32::from_bits(0x3f7f3b00)]
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn gdn_norm_unchanged() {
        let root = norm_contract_dir("gdn");
        let specs = vec![
            norm_contract_spec("q", NativeTensorRole::AttentionQNorm),
            norm_contract_spec("gdn", NativeTensorRole::LinearAttentionNorm),
        ];
        let gdn = MlxArray::from_f32_slice(&[0.2, 1.7]);
        let q = MlxArray::from_f32_slice(&[0.25, -0.5]);
        let mut delta_tensors =
            HashMap::from([("q".into(), q.clone()), ("gdn".into(), gdn.clone())]);
        let delta = resolve_norm_gain_contract(
            &root,
            &norm_contract_manifest(WeightSanitize::HfNormOnly),
            true,
        )
        .unwrap();
        apply_norm_gain_contract(delta, &specs, &mut delta_tensors).unwrap();
        assert_eq!(delta_tensors["q"].data_f32(), &[1.25, 0.5]);
        assert_eq!(delta_tensors["gdn"].data_f32(), &[0.2, 1.7]);

        write_json(
            &root,
            "axquant_manifest.json",
            &serde_json::json!({
                "runtime": {"ax_engine": {"weight_sanitize": "folded"}}
            }),
        );
        let mut folded_tensors =
            HashMap::from([("q".into(), q.clone()), ("gdn".into(), gdn.clone())]);
        let folded =
            resolve_norm_gain_contract(&root, &norm_contract_manifest(WeightSanitize::None), true)
                .unwrap();
        apply_norm_gain_contract(folded, &specs, &mut folded_tensors).unwrap();
        assert_eq!(folded_tensors["q"].data_f32(), q.data_f32());
        assert_eq!(folded_tensors["gdn"].data_f32(), gdn.data_f32());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn missing_norm_contract_refused() {
        let root = norm_contract_dir("missing");
        let weight = root.join("optiq-community-folded-2bit.safetensors");
        std::fs::write(&weight, b"not-a-safetensor").unwrap();
        let manifest = norm_contract_manifest(WeightSanitize::None);
        let missing = load_with_schedule_admission(
            &root,
            &manifest,
            crate::expert_stream::StreamExpertsMode::Off,
            0,
            None,
            None,
        )
        .err()
        .expect("missing norm contract")
        .to_string();
        assert!(
            missing.contains("norm-weight contract is missing"),
            "{missing}"
        );
        assert!(
            missing.contains(
                "model-manifest.json field weight_sanitize to \"hf_norm_only\", \"hf_to_mlx\", \"hf_conv_only\", or \"folded\""
            ),
            "{missing}"
        );
        assert!(
            missing.contains(
                "axquant_manifest.json field runtime.ax_engine.weight_layout.norm_weights to \"raw_delta\" or \"folded\""
            ),
            "{missing}"
        );
        assert!(
            !missing.to_ascii_lowercase().contains("safetensor"),
            "{missing}"
        );
        assert_eq!(std::fs::read(&weight).unwrap(), b"not-a-safetensor");

        write_json(
            &root,
            "axquant_manifest.json",
            &serde_json::json!({
                "runtime": {"ax_engine": {"weight_layout": {"norm_weights": "folded"}}}
            }),
        );
        let contradictory = load_with_schedule_admission(
            &root,
            &norm_contract_manifest(WeightSanitize::HfNormOnly),
            crate::expert_stream::StreamExpertsMode::Off,
            0,
            None,
            None,
        )
        .err()
        .expect("contradictory norm contract")
        .to_string();
        assert!(contradictory.contains("contradictory"), "{contradictory}");
        assert!(
            !contradictory.to_ascii_lowercase().contains("safetensor"),
            "{contradictory}"
        );
        assert_eq!(std::fs::read(&weight).unwrap(), b"not-a-safetensor");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_norm_contract_kill_switch_keeps_unspecified_gains() {
        let root = norm_contract_dir("legacy");
        let manifest = norm_contract_manifest(WeightSanitize::None);
        let err = resolve_norm_gain_contract(&root, &manifest, true).unwrap_err();
        assert!(err.to_string().contains("missing"));
        let contract = resolve_norm_gain_contract(&root, &manifest, false).unwrap();
        let specs = vec![norm_contract_spec(
            "layers.0.self_attn.q_norm.weight",
            NativeTensorRole::AttentionQNorm,
        )];
        let mut tensors = HashMap::from([(
            "layers.0.self_attn.q_norm.weight".into(),
            MlxArray::from_f32_slice(&[0.25, 1.25]),
        )]);
        apply_norm_gain_contract(contract, &specs, &mut tensors).unwrap();
        assert_eq!(
            tensors["layers.0.self_attn.q_norm.weight"].data_f32(),
            &[0.25, 1.25]
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn norm_contract_kill_switch_reads_the_documented_env_name() {
        let documented = "AX_FLASH_NEXT_NORM_CONTRACT";
        assert_eq!(NORM_CONTRACT_ENV, documented);
        let _guard = NORM_CONTRACT_ENV_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = std::env::var(documented).ok();
        // SAFETY: the lock above is held until this test returns, and the
        // previous value is restored before the lock drops. The cached
        // reader takes the same lock on its first call.
        unsafe { std::env::set_var(documented, "0") };
        assert!(
            !norm_contract_enforced_from_env(),
            "setting {documented}=0 must disable enforcement through {NORM_CONTRACT_ENV}"
        );
        unsafe { std::env::set_var(documented, "not-a-flag") };
        assert!(!norm_contract_enforced_from_env());
        unsafe {
            match &previous {
                Some(value) => std::env::set_var(documented, value),
                None => std::env::remove_var(documented),
            }
        }
        if previous.is_none() {
            assert!(norm_contract_enforced_from_env());
        }
    }

    #[test]
    fn audited_identity_precedes_a_partial_conv1d_axes_field() {
        let root = norm_contract_dir("audited-partial-conv");
        let mut value = audited_flash_next_axquant();
        value["runtime"]["ax_engine"]["weight_layout"]["conv1d_axes"] = serde_json::json!("mlx");
        write_json(&root, "axquant_manifest.json", &value);
        let contract =
            resolve_norm_gain_contract(&root, &norm_contract_manifest(WeightSanitize::None), true)
                .unwrap();
        assert_eq!(contract, NormGainContract::Delta { swap_conv: false });

        value["runtime"]["ax_engine"]["weight_layout"]["conv1d_axes"] = serde_json::json!("hf");
        write_json(&root, "axquant_manifest.json", &value);
        let contradictory =
            resolve_norm_gain_contract(&root, &norm_contract_manifest(WeightSanitize::None), true)
                .unwrap_err()
                .to_string();
        assert!(
            contradictory.contains("disagree on conv1d axis order"),
            "{contradictory}"
        );
        assert!(
            !contradictory.contains("without saying whether"),
            "{contradictory}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn conv1d_axes_hf_swaps_convolution_and_lifts_raw_delta() {
        let root = norm_contract_dir("conv-hf");
        write_json(
            &root,
            "axquant_manifest.json",
            &serde_json::json!({
                "runtime": {"ax_engine": {"weight_layout": {
                    "norm_weights": "raw_delta",
                    "conv1d_axes": "hf"
                }}}
            }),
        );
        let specs = vec![
            norm_contract_spec("q", NativeTensorRole::AttentionQNorm),
            conv_contract_spec("conv"),
        ];
        let contract =
            resolve_norm_gain_contract(&root, &norm_contract_manifest(WeightSanitize::None), true)
                .unwrap();
        assert_eq!(contract, NormGainContract::Delta { swap_conv: true });
        let mut tensors = HashMap::from([
            ("q".into(), MlxArray::from_f32_slice(&[0.25, 1.5])),
            (
                "conv".into(),
                mlx_sys::reshape(
                    &MlxArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    &[2, 3, 1],
                    None,
                ),
            ),
        ]);
        apply_norm_gain_contract(contract, &specs, &mut tensors).unwrap();
        assert_eq!(tensors["q"].data_f32(), &[1.25, 2.5]);
        assert_eq!(tensors["conv"].shape(), [2, 1, 3]);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn hf_conv_only_token_selects_folded_gains_and_conv_swap() {
        let claim = claim_from_sanitize_token("weight_sanitize", "hf_conv_only")
            .expect("hf_conv_only is a declared norm contract");
        assert_eq!(
            contract_from_claim(claim),
            NormGainContract::Folded { swap_conv: true }
        );
    }

    #[test]
    fn folded_manifest_with_hf_conv_axes_swaps_convolution_only() {
        let root = norm_contract_dir("folded-swap");
        write_json(
            &root,
            "axquant_manifest.json",
            &serde_json::json!({
                "runtime": {"ax_engine": {"weight_layout": {
                    "norm_weights": "folded",
                    "conv1d_axes": "hf"
                }}}
            }),
        );
        let manifest = norm_contract_manifest(WeightSanitize::Folded);
        let contract = resolve_norm_gain_contract(&root, &manifest, true).unwrap();
        assert_eq!(contract, NormGainContract::Folded { swap_conv: true });
        let specs = vec![
            norm_contract_spec("q", NativeTensorRole::AttentionQNorm),
            conv_contract_spec("conv"),
        ];
        let mut tensors = HashMap::from([
            ("q".into(), MlxArray::from_f32_slice(&[0.25, 1.25])),
            (
                "conv".into(),
                mlx_sys::reshape(
                    &MlxArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                    &[2, 3, 1],
                    None,
                ),
            ),
        ]);
        apply_norm_gain_contract(contract, &specs, &mut tensors).unwrap();
        assert_eq!(tensors["q"].data_f32(), &[0.25, 1.25]);
        assert_eq!(tensors["conv"].shape(), [2, 1, 3]);

        let bare = norm_contract_dir("folded-bare");
        let bare_contract = resolve_norm_gain_contract(
            &bare,
            &norm_contract_manifest(WeightSanitize::Folded),
            true,
        )
        .unwrap();
        assert_eq!(bare_contract, NormGainContract::Folded { swap_conv: false });
        std::fs::remove_dir_all(root).unwrap();
        std::fs::remove_dir_all(bare).unwrap();
    }

    #[test]
    fn hf_to_mlx_manifest_contradicts_audited_exporter() {
        let root = norm_contract_dir("hf-to-mlx-audited");
        write_json(
            &root,
            "axquant_manifest.json",
            &audited_flash_next_axquant(),
        );
        let err = resolve_norm_gain_contract(
            &root,
            &norm_contract_manifest(WeightSanitize::HfToMlx),
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("contradictory"), "{err}");
        assert!(err.contains("disagree on conv1d axis order"), "{err}");
        assert!(err.contains("model-manifest.json weight_sanitize"), "{err}");
        assert!(err.contains("axquant_manifest.json"), "{err}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn hf_norm_only_preserves_small_bf16_deltas_and_convolution_layout() {
        use ax_engine_core::NativeTensorDataType;
        let specs: Vec<_> = [
            ("hc", NativeTensorRole::Qwen4ExpAttnHcNorm, vec![2]),
            ("gdn", NativeTensorRole::LinearAttentionNorm, vec![2]),
            (
                "conv",
                NativeTensorRole::LinearAttentionConv1d,
                vec![2, 3, 1],
            ),
        ]
        .into_iter()
        .map(|(name, role, shape)| NativeTensorSpec {
            name: name.into(),
            role,
            layer_index: Some(0),
            dtype: NativeTensorDataType::Bf16,
            source_tensor_type: None,
            source_quantized: false,
            quantization: None,
            quantized_source: None,
            shape,
            file: "unused.safetensors".into(),
            offset_bytes: 0,
            length_bytes: 0,
        })
        .collect();
        let raw = astype(
            &MlxArray::from_f32_slice(&[0.003, -0.003]),
            MlxDtype::Bfloat16,
            None,
        );
        let gdn = astype(
            &MlxArray::from_f32_slice(&[0.75, 1.25]),
            MlxDtype::Bfloat16,
            None,
        );
        let conv = mlx_sys::reshape(
            &MlxArray::from_f32_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            &[2, 3, 1],
            None,
        );
        let mut tensors = HashMap::from([
            ("hc".into(), raw.clone()),
            ("gdn".into(), gdn.clone()),
            ("conv".into(), conv),
        ]);
        sanitize_norms_and_convs(WeightSanitize::HfNormOnly, &specs, &mut tensors).unwrap();
        assert_eq!(tensors["hc"].dtype(), MlxDtype::Float32);
        // These exact BF16 deltas would disappear or change if +1 were
        // rounded back into BF16 during loading.
        assert_eq!(
            tensors["hc"].data_f32(),
            &[f32::from_bits(0x3f806280), f32::from_bits(0x3f7f3b00)]
        );
        assert_eq!(tensors["conv"].shape(), [2, 3, 1]);
        let actual_gdn = astype(&tensors["gdn"], MlxDtype::Float32, None);
        eval(&[&actual_gdn]);
        assert_eq!(actual_gdn.data_f32(), &[0.75, 1.25]);
        let mut untouched = HashMap::from([("hc".into(), raw)]);
        sanitize_norms_and_convs(WeightSanitize::None, &specs, &mut untouched).unwrap();
        assert_eq!(untouched["hc"].dtype(), MlxDtype::Bfloat16);
    }

    #[test]
    fn ple_eos_uses_text_contract_instead_of_generation_stop_list() {
        let root = std::env::temp_dir().join(format!(
            "ax-qwen4-eos-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("config.json"),
            br#"{"eos_token_id":[248046,248044],"text_config":{"eos_token_id":248044}}"#,
        )
        .unwrap();
        assert_eq!(resolve_eos_token(&root, 248320).unwrap(), 248044);
        assert!(resolve_eos_token(&root, 248044).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
