//! Experimental AX drafter and its native MLX verification round.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use mlx_sys::ops::silu;
use mlx_sys::{
    MlxArray, MlxDtype, add, arange, argmax, argpartition_axis, astype, concatenate, contiguous,
    equal, expand_dims, load_safetensors, matmul, max_axis, multiply, reshape, rms_norm, slice,
    slice_last_dim, take, take_along_axis, topk_axis, transpose, try_eval, where_cond, zeros,
};
use serde::{Deserialize, Serialize};

use crate::dflash2_tree::{TreeLayout, accepted_path, build_tree_layout};
use crate::kv_cache::MlxKVCache;
use crate::model::draft_tree::{commit_tree_path, forward_tree_verify, model_takes_tree};
use crate::model::layer_capture;
use crate::model::{
    ModelConfig, forward_all_positions_with_post_norm_ids, forward_greedy_with_hidden_and_schedule,
    replay_linear_attention_mtp_prefix,
};
use crate::weights::ModelWeights;

pub use crate::model::shared::AxDraftMxfp4Projection;

#[cfg(target_os = "macos")]
mod cpu_proposal;

pub(crate) mod resident;
mod resident_adapter;
pub(crate) mod resident_gate;
mod resident_width;
pub(crate) mod suffix;

const TOP_K: i32 = 8;
pub const AX_DRAFT_MAX_NGRAM_DEPTH: usize = 4;

#[derive(Deserialize)]
struct Config {
    version: u32,
    hidden_size: i32,
    target_vocab_size: usize,
    width: i32,
    depth: i32,
    rank: i32,
    vocabulary: Vec<u32>,
    #[serde(default)]
    tap_layers: Vec<usize>,
    #[serde(default = "default_proposal_margin")]
    proposal_margin: f32,
}

fn default_proposal_margin() -> f32 {
    1.0
}

/// Intermediate post-layer rows followed by the final post-norm row.
#[derive(Clone, Default)]
pub struct AxDraftFeatures(Vec<usize>);

impl AxDraftFeatures {
    pub fn new(layers: Vec<usize>, target: &ModelConfig) -> Result<Self, String> {
        if layers.windows(2).any(|pair| pair[0] >= pair[1])
            || layers.iter().any(|&layer| layer >= target.layer_count)
        {
            return Err("AX Draft taps must be unique, increasing target layer indices".into());
        }
        Ok(Self(layers))
    }

    pub fn layers(&self) -> &[usize] {
        &self.0
    }

    pub fn capture<T>(
        &self,
        forward: impl FnOnce() -> Result<(T, MlxArray), String>,
    ) -> Result<(T, MlxArray), String> {
        if self.0.is_empty() {
            return forward();
        }
        let _guard = layer_capture::capture_layers(&self.0);
        let (value, final_hidden) = forward()?;
        let features = layer_capture::take().ok_or("AX Draft target omitted a required tap")?;
        Ok((value, self.pack(features, final_hidden)?))
    }

    /// Return an uncombined tap so a benchmark can synchronize it independently.
    #[doc(hidden)]
    pub fn capture_single<T>(&self, forward: impl FnOnce() -> T) -> Result<(T, MlxArray), String> {
        if self.0.len() != 1 {
            return Err("independent tap capture requires exactly one target layer".into());
        }
        let _guard = layer_capture::capture_layers(&self.0);
        let value = forward();
        let tap = layer_capture::take()
            .and_then(|mut taps| taps.pop())
            .ok_or("AX Draft target omitted the timed tap")?;
        Ok((value, tap))
    }

    pub fn capture_last<T>(
        &self,
        expected_rows: usize,
        forward: impl FnOnce() -> Result<(T, MlxArray), String>,
    ) -> Result<(T, MlxArray), String> {
        let last = |array: &MlxArray| {
            let shape = array.shape();
            slice(array, &[0, shape[1] - 1, 0], &shape, &[1, 1, 1], None)
        };
        if self.0.is_empty() {
            let (value, hidden) = forward()?;
            return Ok((value, last(&hidden)));
        }
        // Count every layer's rows to reject stale taps from earlier chunks.
        let _guard = layer_capture::capture_layers_accumulating(&self.0, 1);
        let (value, final_hidden) = forward()?;
        let (features, rows) =
            layer_capture::take_accumulated().ok_or("AX Draft target omitted prefill tap rows")?;
        if usize::try_from(rows).ok() != Some(expected_rows) {
            return Err("AX Draft tap rows do not cover the complete prefill".into());
        }
        Ok((value, self.pack(features, last(&final_hidden))?))
    }

    fn pack(
        &self,
        mut features: Vec<MlxArray>,
        final_hidden: MlxArray,
    ) -> Result<MlxArray, String> {
        if features.len() != self.0.len()
            || features
                .iter()
                .any(|feature| feature.shape() != final_hidden.shape())
        {
            return Err("AX Draft tap and final hidden rows have different dimensions".into());
        }
        features.push(final_hidden);
        let arrays: Vec<_> = features.iter().collect();
        Ok(concatenate(&arrays, 2, None))
    }
}

#[cfg(test)]
mod feature_tests {
    use super::*;

    fn rows(values: &[f32]) -> MlxArray {
        MlxArray::from_raw_data(
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
            &[1, values.len() as i32, 1],
            MlxDtype::Float32,
        )
    }

    #[test]
    fn last_prefill_row_keeps_tap_order_across_chunks() -> Result<(), String> {
        let features = AxDraftFeatures(vec![2, 5]);
        let (_, hidden) = features.capture_last(3, || {
            layer_capture::observe(2, &rows(&[1., 2.]));
            layer_capture::observe(5, &rows(&[3., 4.]));
            layer_capture::observe(2, &rows(&[5.]));
            layer_capture::observe(5, &rows(&[6.]));
            Ok(((), rows(&[7., 8., 9.])))
        })?;
        try_eval(&[&hidden])?;
        assert_eq!(hidden.shape(), vec![1, 1, 3]);
        assert_eq!(hidden.data_f32(), &[5., 6., 9.]);
        Ok(())
    }

    #[test]
    fn missing_tap_does_not_fall_back_to_unrelated_features() {
        let features = AxDraftFeatures(vec![2, 5]);
        let result = features.capture(|| {
            layer_capture::observe(2, &rows(&[1.]));
            Ok(((), rows(&[2.])))
        });
        assert!(result.is_err());
    }

    #[test]
    fn verify_rows_keep_their_features_on_the_same_paths() -> Result<(), String> {
        let features = AxDraftFeatures(vec![2, 5]);
        let (_, hidden) = features.capture(|| {
            layer_capture::observe(2, &rows(&[1., 2.]));
            layer_capture::observe(5, &rows(&[3., 4.]));
            Ok(((), rows(&[5., 6.])))
        })?;
        let accepted = take(&hidden, &ids(&[1]), 1, None);
        try_eval(&[&accepted])?;
        assert_eq!(accepted.shape(), vec![1, 1, 3]);
        assert_eq!(accepted.data_f32(), &[2., 4., 6.]);
        Ok(())
    }

    #[test]
    fn rejects_prefill_taps_left_by_an_earlier_chunk() {
        let features = AxDraftFeatures(vec![2]);
        let result = features.capture_last(3, || {
            layer_capture::observe(2, &rows(&[1., 2.]));
            Ok(((), rows(&[3., 4., 5.])))
        });
        assert!(result.is_err());
    }
}

pub struct AxDraft {
    config: Config,
    features: AxDraftFeatures,
    class_ids: HashMap<u32, u32>,
    verify_margin: Option<f32>,
    recheck_pair_tail: bool,
    pub(crate) suffix_table: Option<suffix::SuffixTable>,
    pub(crate) resident: Option<resident::ResidentDraft>,
    pub(crate) resident_copy: Option<WindowArithmetic>,
    pub(crate) resident_prefix_recheck: bool,
    pub(crate) context_direct_decode: bool,
    pub(crate) resident_gate: Option<resident_gate::ResidentGate>,
    selective_pair_config: Option<(u64, ModelConfig, AxDraftMxfp4Projection)>,
    vocabulary: MlxArray,
    context: MlxArray,
    anchor: MlxArray,
    mix: MlxArray,
    mix_bias: MlxArray,
    depth: MlxArray,
    output: MlxArray,
    output_bias: MlxArray,
    parent: MlxArray,
    child: MlxArray,
    depth_adapter: Option<DepthAdapter>,
    #[cfg(target_os = "macos")]
    cpu_proposal: Option<cpu_proposal::CpuProposal>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowArithmetic {
    Throughput,
    Exact,
}

struct CausalVerifyOptions<'a> {
    minimum_margin: Option<f32>,
    started: Option<Instant>,
    timing: Option<&'a mut AxDraftTiming>,
    window: Option<WindowArithmetic>,
}

struct DepthAdapter {
    down: MlxArray,
    gate: MlxArray,
    up: MlxArray,
}

fn verifier_top_two(logits: &MlxArray, predicted: &MlxArray) -> MlxArray {
    // Remove just the winning column. Other equal scores must remain visible
    // so ties still trigger the singleton fallback.
    let best = expand_dims(predicted, -1, None);
    let columns = arange(
        0.0,
        f64::from(logits.shape()[1]),
        1.0,
        MlxDtype::Uint32,
        None,
    );
    let negative_infinity = astype(&MlxArray::from_f32(f32::NEG_INFINITY), logits.dtype(), None);
    let rest = where_cond(
        &equal(&columns, &best, None),
        &negative_infinity,
        logits,
        None,
    );
    contiguous(
        &astype(
            &concatenate(
                &[
                    &take_along_axis(logits, &best, -1, None),
                    &max_axis(&rest, -1, true, None),
                ],
                -1,
                None,
            ),
            MlxDtype::Float32,
            None,
        ),
        None,
    )
}

#[cfg(test)]
fn needs_singleton(scores: &[f32], accepted: usize, minimum: f32) -> bool {
    first_uncertain_row(scores, accepted, minimum).is_some()
}

fn first_uncertain_row(scores: &[f32], accepted: usize, minimum: f32) -> Option<usize> {
    // Check only emitted rows, up to and including the correction or bonus.
    scores.chunks_exact(2).take(accepted + 1).position(|pair| {
        let margin = (pair[0] - pair[1]).abs();
        !margin.is_finite() || margin <= minimum
    })
}

pub struct AxDraftRound {
    pub tokens: Vec<u32>,
    pub next_hidden: MlxArray,
    pub rows: usize,
    pub accepted: usize,
    pub verify_fallback: bool,
    pub rechecked_tail: bool,
    pub pair_proposal: Option<u32>,
}

#[derive(Default)]
pub struct AxDraftTiming {
    pub proposal: Duration,
    pub verify: Duration,
    pub commit: Duration,
    pub direct: Duration,
}

#[derive(Serialize)]
pub struct AxDraftCacheDelta {
    layer: usize,
    state: &'static str,
    values: usize,
    changed: usize,
    nonfinite: usize,
    max_abs: f32,
    rms_error: f64,
}

#[derive(Clone, Copy)]
pub enum AxDraftCacheComponent {
    Attention,
    Convolution,
    Recurrent,
    Gdn,
    All,
}

/// Build a disposable cache for an intervention at an aligned text prefix.
/// The caller must ensure both caches describe the same committed token IDs.
pub fn audit_mix_cache(
    config: &ModelConfig,
    base: &MlxKVCache,
    donor: &MlxKVCache,
    layers: std::ops::Range<usize>,
    component: AxDraftCacheComponent,
) -> Result<MlxKVCache, String> {
    use AxDraftCacheComponent::{All, Attention, Convolution, Gdn, Recurrent};

    if base.seq_len() != donor.seq_len()
        || base.rope_offset != donor.rope_offset
        || base.mrope_position_delta() != donor.mrope_position_delta()
        || base.has_fa_pool()
        || donor.has_fa_pool()
        || base.audit_cache_layer_count() != config.layer_count
        || donor.audit_cache_layer_count() != config.layer_count
        || layers.start > layers.end
        || layers.end > config.layer_count
    {
        return Err(
            "AX Draft audit cache intervention requires aligned prefixes and layers".into(),
        );
    }
    let mut mixed = base.clone();
    for layer in layers {
        if config.is_linear_attention_layer(layer) {
            if matches!(component, Attention) {
                continue;
            }
            let (base_conv, base_recurrent) = base.linear_state(layer);
            let (donor_conv, donor_recurrent) = donor.linear_state(layer);
            let (Some(base_conv), Some(base_recurrent), Some(donor_conv), Some(donor_recurrent)) =
                (base_conv, base_recurrent, donor_conv, donor_recurrent)
            else {
                return Err(format!(
                    "AX Draft audit is missing GDN state at layer {layer}"
                ));
            };
            if base_conv.shape() != donor_conv.shape()
                || base_conv.dtype() != donor_conv.dtype()
                || base_recurrent.shape() != donor_recurrent.shape()
                || base_recurrent.dtype() != donor_recurrent.dtype()
            {
                return Err(format!(
                    "AX Draft audit has incompatible GDN state at layer {layer}"
                ));
            }
            let conv = if matches!(component, Convolution | Gdn | All) {
                donor_conv
            } else {
                base_conv
            };
            let recurrent = if matches!(component, Recurrent | Gdn | All) {
                donor_recurrent
            } else {
                base_recurrent
            };
            mixed.set_linear_state(layer, conv.clone(), recurrent.clone());
        } else if matches!(component, Attention | All) {
            mixed.audit_copy_contiguous_attention_layer(donor, layer)?;
        }
    }
    Ok(mixed)
}

/// Compare aligned logical cache contents in a diagnostic shadow decode.
pub fn audit_cache_delta(
    config: &ModelConfig,
    canonical: &MlxKVCache,
    speculative: &MlxKVCache,
) -> Result<Vec<AxDraftCacheDelta>, String> {
    if canonical.seq_len() != speculative.seq_len() {
        return Err("AX Draft audit caches have different prefix lengths".into());
    }
    let mut deltas = Vec::new();
    let mut compare = |layer, state, left: Option<&MlxArray>, right: Option<&MlxArray>| {
        let (left, right) = match (left, right) {
            (None, None) => return Ok(()),
            (Some(left), Some(right)) if left.shape() == right.shape() => (left, right),
            _ => {
                return Err(format!(
                    "AX Draft audit {state} differs in shape for layer {layer}"
                ));
            }
        };
        let left = contiguous(&astype(left, MlxDtype::Float32, None), None);
        let right = contiguous(&astype(right, MlxDtype::Float32, None), None);
        try_eval(&[&left, &right])?;
        let values = left.data_f32();
        let (mut changed, mut nonfinite, mut max_abs, mut square_sum) = (0, 0, 0_f32, 0_f64);
        for (&a, &b) in values.iter().zip(right.data_f32()) {
            if !a.is_finite() || !b.is_finite() {
                nonfinite += 1;
            } else if a != b {
                changed += 1;
                let delta = f64::from(a) - f64::from(b);
                max_abs = max_abs.max(delta.abs().min(f64::from(f32::MAX)) as f32);
                square_sum += delta * delta;
            }
        }
        deltas.push(AxDraftCacheDelta {
            layer,
            state,
            values: values.len(),
            changed,
            nonfinite,
            max_abs,
            rms_error: (square_sum / values.len().saturating_sub(nonfinite).max(1) as f64).sqrt(),
        });
        Ok(())
    };
    for layer in 0..config.layer_count {
        let (left_conv, left_recurrent) = canonical.linear_state(layer);
        let (right_conv, right_recurrent) = speculative.linear_state(layer);
        if config.is_linear_attention_layer(layer)
            && (left_conv.is_none() || left_recurrent.is_none())
        {
            return Err(format!(
                "AX Draft audit is missing canonical GDN state for layer {layer}"
            ));
        }
        compare(layer, "gdn_conv", left_conv, right_conv)?;
        compare(layer, "gdn_recurrent", left_recurrent, right_recurrent)?;
        let left_kv = canonical.peek_layer_full_kv(layer);
        let right_kv = speculative.peek_layer_full_kv(layer);
        if !config.is_linear_attention_layer(layer) && left_kv.is_none() {
            return Err(format!(
                "AX Draft audit is missing canonical KV state for layer {layer}"
            ));
        }
        compare(
            layer,
            "key",
            left_kv.as_ref().map(|pair| &pair.0),
            right_kv.as_ref().map(|pair| &pair.0),
        )?;
        compare(
            layer,
            "value",
            left_kv.as_ref().map(|pair| &pair.1),
            right_kv.as_ref().map(|pair| &pair.1),
        )?;
    }
    Ok(deltas)
}

fn ids(values: &[u32]) -> MlxArray {
    MlxArray::from_raw_data(
        values.as_ptr().cast(),
        std::mem::size_of_val(values),
        &[values.len() as i32],
        MlxDtype::Uint32,
    )
}

impl AxDraft {
    pub fn load(directory: &Path, target: &ModelConfig) -> Result<Self, String> {
        let raw = std::fs::read(directory.join("config.json")).map_err(|e| e.to_string())?;
        let config: Config = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if !config.proposal_margin.is_finite() || config.proposal_margin < 0.0 {
            return Err("AX Draft proposal_margin must be finite and nonnegative".into());
        }
        let features = AxDraftFeatures::new(config.tap_layers.clone(), target)?;
        let classes = i32::try_from(config.vocabulary.len()).map_err(|e| e.to_string())?;
        let class_ids: HashMap<_, _> = config
            .vocabulary
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, index as u32))
            .collect();
        if !matches!(
            (config.version, features.layers().is_empty()),
            (1, true) | (2, false) | (3, _)
        ) || target.hidden_size.checked_mul(features.layers().len() + 1)
            != usize::try_from(config.hidden_size).ok()
            || config.target_vocab_size != target.vocab_size
            || !(2..=7).contains(&config.depth)
            || config.width <= 0
            || config.rank <= 0
            || classes < 4
            || class_ids.len() != classes as usize
            || class_ids.keys().any(|&id| id as usize >= target.vocab_size)
        {
            return Err("invalid AX Draft config or incompatible verifier dimensions".into());
        }
        let mut tensors = load_safetensors(&directory.join("model.safetensors"), None)?;
        let mut tensor = |name: &str, shape: &[i32]| {
            tensors
                .remove(name)
                .filter(|value| value.shape() == shape && value.dtype() == MlxDtype::Float32)
                .ok_or_else(|| format!("missing or incompatible AX Draft tensor {name}"))
        };
        let width = config.width;
        let context = transpose(
            &tensor("context.weight", &[width, config.hidden_size])?,
            &[1, 0],
            None,
        );
        let mix = transpose(&tensor("mix.weight", &[width, width])?, &[1, 0], None);
        let output = transpose(&tensor("output.weight", &[classes, width])?, &[1, 0], None);
        let depth_adapter = if config.version == 3 {
            let down = transpose(&tensor("depth_down.weight", &[64, width])?, &[1, 0], None);
            let gate = tensor("depth_gate", &[config.depth, 64])?;
            let up = transpose(&tensor("depth_up.weight", &[width, 64])?, &[1, 0], None);
            try_eval(&[&down, &gate, &up])?;
            Some(DepthAdapter { down, gate, up })
        } else {
            None
        };
        #[allow(unused_mut)]
        let mut model = Self {
            context,
            anchor: tensor("anchor.weight", &[classes + 1, width])?,
            mix,
            mix_bias: tensor("mix.bias", &[width])?,
            depth: tensor("depth", &[config.depth, width])?,
            output,
            output_bias: tensor("output.bias", &[classes])?,
            parent: tensor("parent.weight", &[classes, config.rank])?,
            child: tensor("child", &[classes, config.rank])?,
            depth_adapter,
            #[cfg(target_os = "macos")]
            cpu_proposal: None,
            vocabulary: ids(&config.vocabulary),
            config,
            features,
            class_ids,
            verify_margin: None,
            recheck_pair_tail: false,
            suffix_table: None,
            resident: None,
            resident_copy: None,
            resident_prefix_recheck: false,
            context_direct_decode: false,
            resident_gate: None,
            selective_pair_config: None,
        };
        try_eval(&[
            &model.context,
            &model.anchor,
            &model.mix,
            &model.mix_bias,
            &model.depth,
            &model.output,
            &model.output_bias,
            &model.parent,
            &model.child,
            &model.vocabulary,
        ])?;
        #[cfg(target_os = "macos")]
        if model.depth_adapter.is_some()
            && std::env::var_os("AX_DRAFT_EXPERIMENT_CPU_PROPOSAL")
                .is_some_and(|value| value == "1")
        {
            model.cpu_proposal = Some(cpu_proposal::CpuProposal::new(&model)?);
        }
        Ok(model)
    }

    pub fn features(&self) -> &AxDraftFeatures {
        &self.features
    }

    fn scores(&self, hidden: &MlxArray, anchor: u32, rows: i32) -> MlxArray {
        let prefix;
        let depth = if rows == self.config.depth {
            &self.depth
        } else {
            prefix = slice(
                &self.depth,
                &[0, 0],
                &[rows, self.config.width],
                &[1, 1],
                None,
            );
            &prefix
        };
        let classes = self.config.vocabulary.len() as u32;
        let anchor_class = self.class_ids.get(&anchor).copied().unwrap_or(classes);
        let blocks = (self.features.layers().len() + 1) as i32;
        let hidden = reshape(
            &astype(hidden, MlxDtype::Float32, None),
            &[blocks, self.config.hidden_size / blocks],
            None,
        );
        let normalized = reshape(
            &rms_norm(&hidden, None, 1e-5, None),
            &[1, self.config.hidden_size],
            None,
        );
        let context = add(
            &matmul(&normalized, &self.context, None),
            &take(&self.anchor, &ids(&[anchor_class]), 0, None),
            None,
        );
        let residual = silu(
            &add(&matmul(&context, &self.mix, None), &self.mix_bias, None),
            None,
        );
        let shared = add(&context, &residual, None);
        let mut queries = add(&shared, depth, None);
        if let Some(adapter) = &self.depth_adapter {
            let gate = slice(&adapter.gate, &[0, 0], &[rows, 64], &[1, 1], None);
            let bottleneck = silu(&matmul(&shared, &adapter.down, None), None);
            let residual = matmul(&multiply(&bottleneck, &gate, None), &adapter.up, None);
            queries = add(&queries, &residual, None);
        }
        let queries = silu(&queries, None);
        add(
            &matmul(&queries, &self.output, None),
            &self.output_bias,
            None,
        )
    }

    fn proposal(&self, hidden: &MlxArray, anchor: u32, rows: i32) -> Option<TreeLayout> {
        let classes = self.config.vocabulary.len() as i32;
        let base = self.scores(hidden, anchor, self.config.depth);
        let top_k = TOP_K.min(classes);
        let partition = argpartition_axis(&base, classes - top_k, 1, None);
        let shortlisted = slice_last_dim(&partition, classes - top_k, classes, None);
        let logits = take_along_axis(&base, &shortlisted, 1, None);
        let previous = slice(
            &shortlisted,
            &[0, 0],
            &[self.config.depth - 1, top_k],
            &[1, 1],
            None,
        );
        let following = slice(
            &shortlisted,
            &[1, 0],
            &[self.config.depth, top_k],
            &[1, 1],
            None,
        );
        let transition = matmul(
            &take(&self.parent, &previous, 0, None),
            &transpose(&take(&self.child, &following, 0, None), &[0, 2, 1], None),
            None,
        );
        let scale = MlxArray::from_f32((self.config.rank as f32).sqrt().recip());
        build_tree_layout(
            &expand_dims(&take(&self.vocabulary, &shortlisted, 0, None), 0, None),
            &expand_dims(&logits, 0, None),
            &zeros(&[1, top_k], MlxDtype::Float32, None),
            &expand_dims(&multiply(&transition, &scale, None), 0, None),
            &ids(&[anchor]),
            rows,
        )
    }

    /// Re-run a singleton target forward when the pair verifier has a close result.
    pub fn with_verify_margin(mut self, minimum: f32) -> Result<Self, String> {
        if !minimum.is_finite() || minimum < 0.0 {
            return Err("AX Draft verifier margin must be finite and nonnegative".into());
        }
        self.verify_margin = Some(minimum);
        Ok(self)
    }

    /// Use the measured selective projection route in the Qwen 3.8 27B pair probe.
    pub fn with_selective_mxfp4(
        self,
        target: (&ModelConfig, &ModelWeights),
    ) -> Result<Self, String> {
        self.with_selective_mxfp4_profile(target, AxDraftMxfp4Projection::Selective)
    }

    pub fn with_selective_mxfp4_profile(
        mut self,
        (target, weights): (&ModelConfig, &ModelWeights),
        profile: AxDraftMxfp4Projection,
    ) -> Result<Self, String> {
        if let AxDraftMxfp4Projection::InvariantGdnInput { first_layer } = profile
            && first_layer >= target.layer_count
        {
            return Err("invariant GDN input first layer must be within the target".into());
        }
        if target.model_family != "qwen3_5"
            || target.hidden_size != 5120
            || target.layer_count != 64
            || target.intermediate_size != 17408
        {
            return Err("selective MXFP4 is scoped to Qwen 3.8 27B projection dimensions".into());
        }
        if weights.layers.len() != target.layer_count
            || !weights.layers.iter().all(|layer| {
                let output = layer
                    .linear_attn
                    .as_ref()
                    .map(|linear| &linear.out_proj)
                    .or(layer.o_proj.as_ref());
                output.is_some_and(|weight| weight.is_mxfp4_quantized())
            })
        {
            return Err("selective MXFP4 requires MXFP4 attention output projections".into());
        }
        if !crate::fastpath::qwen_linear_mtp_exact_enabled()
            || !crate::fastpath::invariant_mxfp4_qmv_fast_enabled()
        {
            return Err("selective MXFP4 requires the exact and invariant MXFP4 profiles".into());
        }
        if let AxDraftMxfp4Projection::InvariantGdnInput { first_layer } = profile
            && !weights.layers[first_layer..]
                .iter()
                .filter_map(|layer| layer.linear_attn.as_ref())
                .filter_map(|linear| linear.in_proj_qkvz.as_ref())
                .any(|input| input.is_mxfp4_quantized() && input.weight.shape() == [16384, 640])
        {
            return Err(
                "invariant GDN input requires a packed MXFP4 QKVZ layer in the selected range"
                    .into(),
            );
        }
        self.selective_pair_config = Some((
            target.compile_cache_identity,
            target.fork_compile_identity(),
            profile,
        ));
        Ok(self)
    }

    pub fn verify_margin(&self) -> Option<f32> {
        self.verify_margin
    }

    /// Recheck only the tail of an accepted exact pair when its first row
    /// passed the margin guard. Restricted to the selective two-row verifier.
    pub fn with_pair_tail_recheck(mut self) -> Result<Self, String> {
        if self.verify_margin.is_none() || self.selective_pair_config.is_none() {
            return Err("pair tail recheck requires a selective verifier and target margin".into());
        }
        self.recheck_pair_tail = true;
        Ok(self)
    }

    /// Constructed Metal graph nodes on this thread, in QKVZ and QKVZ+BA order.
    /// Replays of a compiled graph are counted only when the graph is created.
    pub fn invariant_gdn_input_graphs(&self) -> [u64; 2] {
        crate::model::shared::ax_draft_gdn_input_graphs()
    }

    pub(crate) fn proposal_margin(&self) -> f32 {
        self.config.proposal_margin
    }

    pub fn selective_mxfp4_profile(&self) -> Option<AxDraftMxfp4Projection> {
        self.selective_pair_config
            .as_ref()
            .map(|(_, _, profile)| *profile)
    }

    pub fn selective_mxfp4_enabled(&self) -> bool {
        self.selective_mxfp4_profile().is_some()
    }

    fn prepare_proposal_hidden(&self, hidden: MlxArray) -> MlxArray {
        #[cfg(target_os = "macos")]
        if self.cpu_proposal.is_some() {
            return contiguous(&astype(&hidden, MlxDtype::Float32, None), None);
        }
        hidden
    }

    pub(crate) fn singleton(
        &self,
        (cfg, weights): (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        verify_fallback: bool,
    ) -> Result<AxDraftRound, String> {
        let _verify = crate::fastpath::scoped_qwen_linear_mtp_target_verify(false);
        let _qmm = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(false);
        let offset = cache.seq_len();
        let mut direct = cache.clone();
        let (logits, next_hidden) = self.features.capture(|| {
            Ok(forward_greedy_with_hidden_and_schedule(
                cfg,
                weights,
                &[anchor],
                &mut direct,
                offset,
                std::env::var_os("AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT").is_some(),
            ))
        })?;
        let next_hidden = self.prepare_proposal_hidden(next_hidden);
        let predicted = argmax(&logits, None);
        try_eval(&[&predicted, &next_hidden])?;
        direct.advance(1);
        if direct.hard_cap_exhausted() {
            return Err("AX Draft fallback exceeded the KV capacity".into());
        }
        *cache = direct;
        Ok(AxDraftRound {
            tokens: vec![predicted.data_u32()[0]],
            next_hidden,
            rows: 1 + 2 * usize::from(verify_fallback),
            accepted: 0,
            verify_fallback,
            rechecked_tail: false,
            pair_proposal: None,
        })
    }

    fn decode_two_rows(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        hidden: &MlxArray,
        anchor: u32,
        minimum_margin: Option<f32>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let (cfg, weights) = target;
        if !model_takes_tree(cfg, weights) {
            return Err("AX Draft requires a supported dense Qwen target".into());
        }
        let started = timing.as_ref().map(|_| Instant::now());
        #[cfg(target_os = "macos")]
        if let (Some(cpu), Some(minimum)) = (&self.cpu_proposal, minimum_margin)
            && let Some(decision) = cpu.decide(
                hidden,
                self.class_ids
                    .get(&anchor)
                    .copied()
                    .map_or(self.config.vocabulary.len(), |id| id as usize),
                self.features.layers().len() + 1,
                minimum,
            )?
        {
            if let Some(class) = decision {
                return self.verify_causal_block(
                    target,
                    cache,
                    anchor,
                    &ids(&[self.config.vocabulary[class]]),
                    CausalVerifyOptions {
                        minimum_margin: self.verify_margin,
                        started,
                        timing,
                        window: None,
                    },
                );
            }
            return self.proposal_abstention(target, cache, anchor, started, timing);
        }
        let scores = self.scores(hidden, anchor, 1);
        let proposal_token = || take(&self.vocabulary, &argmax(&scores, None), 0, None);
        let mut token = None;
        if let Some(minimum) = minimum_margin {
            let top = topk_axis(&scores, 2, -1, None);
            if self.selective_pair_config.is_some() {
                // Reuse the draft score eval to materialize the proposed ID.
                let proposal = proposal_token();
                try_eval(&[&top, &proposal])?;
                token = Some(proposal);
            } else {
                try_eval(&[&top])?;
            }
            let values = top.data_f32();
            let margin = (values[0] - values[1]).abs();
            if !margin.is_finite() || margin < minimum {
                return self.proposal_abstention(target, cache, anchor, started, timing);
            }
        }
        let token = token.unwrap_or_else(proposal_token);
        self.verify_causal_block(
            target,
            cache,
            anchor,
            &token,
            CausalVerifyOptions {
                minimum_margin: self.verify_margin,
                started,
                timing,
                window: None,
            },
        )
    }

    fn proposal_abstention(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        started: Option<Instant>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let direct_start = started.map(|_| Instant::now());
        let round = self.singleton(target, cache, anchor, false)?;
        if let (Some(timing), Some(started), Some(direct_start)) = (timing, started, direct_start) {
            timing.proposal += direct_start.duration_since(started);
            timing.direct += direct_start.elapsed();
        }
        Ok(round)
    }

    /// Verify a causal pair with a single proposal from a request-local source.
    pub fn verify_proposed_pair(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposal: u32,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        self.verify_ngram(target, cache, anchor, &[proposal], timing)
    }

    /// Verify an n-gram continuation with the target, retaining its accepted prefix.
    pub fn verify_ngram(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        self.verify_ngram_with_margin(target, cache, anchor, proposals, self.verify_margin, timing)
    }

    /// Run the pair verifier without the margin fallback for a cache audit.
    pub fn audit_proposed_pair(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposal: u32,
    ) -> Result<AxDraftRound, String> {
        self.verify_ngram_with_margin(target, cache, anchor, &[proposal], None, None)
    }

    fn verify_ngram_with_margin(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
        minimum_margin: Option<f32>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let (cfg, weights) = target;
        if !model_takes_tree(cfg, weights) {
            return Err("AX Draft requires a supported dense Qwen target".into());
        }
        if !(1..=AX_DRAFT_MAX_NGRAM_DEPTH).contains(&proposals.len()) {
            return Err("AX Draft received an unsupported n-gram length".into());
        }
        if std::iter::once(anchor)
            .chain(proposals.iter().copied())
            .any(|token| token as usize >= cfg.vocab_size)
        {
            return Err("AX Draft n-gram contains an out-of-range token".into());
        }
        let started = timing.as_ref().map(|_| Instant::now());
        self.verify_causal_block(
            target,
            cache,
            anchor,
            &ids(proposals),
            CausalVerifyOptions {
                minimum_margin,
                started,
                timing,
                window: None,
            },
        )
    }

    pub(crate) fn verify_relaxed_suffix(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
    ) -> Result<AxDraftRound, String> {
        if !(2..=suffix::MAX_SUFFIX_DEPTH).contains(&proposals.len()) {
            return Err("AX Draft received an unsupported suffix width".into());
        }
        self.verify_resident_window(
            target,
            cache,
            anchor,
            proposals,
            WindowArithmetic::Throughput,
        )
    }

    pub(crate) fn verify_resident_window(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &[u32],
        arithmetic: WindowArithmetic,
    ) -> Result<AxDraftRound, String> {
        if !(2..=resident::MAX_RESIDENT_DEPTH).contains(&proposals.len()) {
            return Err("AX Draft received an unsupported resident width".into());
        }
        self.verify_causal_block(
            target,
            cache,
            anchor,
            &ids(proposals),
            CausalVerifyOptions {
                minimum_margin: self.verify_margin,
                started: None,
                timing: None,
                window: Some(arithmetic),
            },
        )
    }

    fn verify_causal_block(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        anchor: u32,
        proposals: &MlxArray,
        CausalVerifyOptions {
            minimum_margin,
            started,
            timing,
            window,
        }: CausalVerifyOptions<'_>,
    ) -> Result<AxDraftRound, String> {
        let (cfg, weights) = target;
        let block = concatenate(&[&ids(&[anchor]), proposals], 0, None);
        let rows = block.shape()[0] as usize;
        let clock = if let Some(started) = started {
            try_eval(&[&block])?;
            Some((started.elapsed(), Instant::now()))
        } else {
            None
        };

        let offset = cache.seq_len();
        let mut verified = cache.clone();
        verified.begin_linear_prefix_capture(1);
        let window_scope = window.map(|mode| {
            crate::fastpath::scoped_qwen_linear_mtp_exact(mode == WindowArithmetic::Exact)
        });
        let relaxed = !crate::fastpath::qwen_linear_mtp_exact_enabled();
        let verify_guard = crate::fastpath::scoped_qwen_linear_mtp_target_verify(relaxed);
        let qmm_guard = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(relaxed);
        let (logits, post_norm) = self.features.capture(|| {
            let mut forward = |config| {
                forward_all_positions_with_post_norm_ids(
                    config,
                    weights,
                    &block,
                    rows,
                    &mut verified,
                    offset,
                    true,
                )
            };
            if window.is_some() {
                Ok(forward(cfg))
            } else if let Some((identity, variant, profile)) = &self.selective_pair_config {
                if *identity != cfg.compile_cache_identity || relaxed {
                    return Err(
                        "selective MXFP4 requires its configured target and exact profile".into(),
                    );
                }
                Ok(crate::model::shared::with_ax_draft_selective_mxfp4(
                    *profile,
                    || forward(variant),
                ))
            } else {
                Ok(forward(cfg))
            }
        })?;
        verified.advance(rows);
        if verified.hard_cap_exhausted() {
            return Err("AX Draft exceeded the KV capacity".into());
        }
        let predicted = argmax(&logits, None);
        let top = minimum_margin.map(|_| verifier_top_two(&logits, &predicted));
        let early_commit = rows == 2 && !relaxed && self.selective_pair_config.is_some();
        let select_hidden =
            |row| self.prepare_proposal_hidden(take(&post_norm, &ids(&[row]), 1, None));
        let first_hidden = early_commit.then(|| select_hidden(0));
        let second_hidden = early_commit.then(|| select_hidden(1));
        if early_commit {
            // Either row may be committed. Materialize both GDN outcomes
            // and hidden rows with the token decision before choosing on CPU.
            let mut refs = verified.collect_eval_refs();
            verified.append_linear_prefix_eval_refs(&mut refs);
            refs.extend([&predicted, &block]);
            refs.extend(top.as_ref());
            refs.extend(first_hidden.as_ref());
            refs.extend(second_hidden.as_ref());
            try_eval(&refs)?;
        } else if let Some(top) = &top {
            try_eval(&[&predicted, &block, top])?;
        } else {
            try_eval(&[&predicted, &block])?;
        }
        let clock = clock.map(|(proposal, verify)| (proposal, verify.elapsed(), Instant::now()));
        let proposals = &block.data_u32()[1..];
        let pair_proposal = (rows == 2).then(|| proposals[0]);
        let (accepted, tokens) =
            ax_engine_core::speculation::greedy_verify(proposals, predicted.data_u32())
                .map_err(|error| error.to_string())?;
        let mut recheck_prefix = None;
        if let (Some(minimum), Some(top)) = (minimum_margin, top.as_ref()) {
            let scores = top.data_f32();
            let uncertain = first_uncertain_row(scores, accepted, minimum);
            recheck_prefix = uncertain.filter(|&row| {
                row > 0
                    && ((self.recheck_pair_tail && early_commit)
                        || (self.resident_prefix_recheck && window.is_some()))
            });
            if uncertain.is_some() && recheck_prefix.is_none() {
                drop(verified);
                drop(qmm_guard);
                drop(verify_guard);
                drop(window_scope);
                let direct_start = timing.as_ref().map(|_| Instant::now());
                let mut round = self.singleton(target, cache, anchor, true)?;
                round.rows = rows + 1;
                round.pair_proposal = pair_proposal;
                if let (Some(timing), Some((proposal, verify, _)), Some(direct_start)) =
                    (timing, clock, direct_start)
                {
                    timing.proposal += proposal;
                    timing.verify += verify;
                    timing.direct += direct_start.elapsed();
                }
                return Ok(round);
            }
        }
        let keep = recheck_prefix.unwrap_or(accepted + 1);
        let mut commit_ready = early_commit;
        if keep < rows {
            // The captured GDN checkpoint covers only the anchor. Longer
            // partial accepts rebuild their state from the kept projections.
            let checkpoint = keep == 1 && verified.restore_linear_prefix_checkpoint();
            // Projection replay produces fresh state and needs its own eval.
            commit_ready &= checkpoint;
            let restored = checkpoint
                || weights
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|(_, layer)| layer.linear_attn.is_some())
                    .all(|(index, layer)| {
                        replay_linear_attention_mtp_prefix(
                            cfg,
                            layer,
                            cache,
                            &mut verified,
                            index,
                            keep,
                        )
                    });
            if !restored || !verified.trim_to(offset + keep) {
                return Err("AX Draft could not restore the causal verifier prefix".into());
            }
        }
        let next_hidden = if keep == 1 {
            first_hidden
        } else {
            second_hidden
        }
        .unwrap_or_else(|| select_hidden((keep - 1) as u32));
        if !commit_ready {
            let mut ready = verified.collect_eval_refs();
            ready.push(&next_hidden);
            try_eval(&ready)?;
        }
        verified.clear_linear_prefix_checkpoint();
        if let Some(prefix) = recheck_prefix {
            // Kept state covers the anchor and the first prefix - 1 proposals.
            // The exact singleton consumes the last trusted proposal, and owns
            // both the new hidden row and the token at the first uncertain row.
            drop(qmm_guard);
            drop(verify_guard);
            drop(window_scope);
            let direct_start = timing.as_ref().map(|_| Instant::now());
            let mut round = self.singleton(target, &mut verified, tokens[prefix - 1], true)?;
            round.tokens.splice(0..0, tokens[..prefix].iter().copied());
            round.rows = rows + 1;
            round.accepted = prefix;
            tracing::debug!(target: "ax_engine_mlx::ax_draft", prefix, rows, "AX Draft retained prefix before singleton");
            round.rechecked_tail = true;
            round.pair_proposal = pair_proposal;
            *cache = verified;
            if let (Some(timing), Some((proposal, verify, commit)), Some(direct_start)) =
                (timing, clock, direct_start)
            {
                timing.proposal += proposal;
                timing.verify += verify;
                timing.commit += direct_start.duration_since(commit);
                timing.direct += direct_start.elapsed();
            }
            return Ok(round);
        }
        *cache = verified;
        if let (Some(timing), Some((proposal, verify, commit))) = (timing, clock) {
            timing.proposal += proposal;
            timing.verify += verify;
            timing.commit += commit.elapsed();
        }
        Ok(AxDraftRound {
            tokens,
            next_hidden,
            rows,
            accepted,
            verify_fallback: false,
            rechecked_tail: false,
            pair_proposal,
        })
    }

    /// Verify a causal pair or a packed tree, then commit only the accepted prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_round(
        &self,
        target: (&ModelConfig, &ModelWeights),
        cache: &mut MlxKVCache,
        hidden: &MlxArray,
        anchor: u32,
        rows: i32,
        remaining: usize,
        minimum_margin: Option<f32>,
        timing: Option<&mut AxDraftTiming>,
    ) -> Result<AxDraftRound, String> {
        let rows = rows.min(i32::try_from(remaining).unwrap_or(i32::MAX));
        if hidden.shape() != [1, 1, self.config.hidden_size] {
            return Err("AX Draft received an incompatible pre-anchor feature row".into());
        }
        if minimum_margin.is_some_and(|margin| rows != 2 || margin < 0.0 || !margin.is_finite()) {
            return Err("AX Draft margin requires two rows and a finite nonnegative value".into());
        }
        if self.verify_margin.is_some() && rows != 2 {
            return Err("AX Draft verifier margin requires two rows".into());
        }
        if rows == 2 {
            return self.decode_two_rows(target, cache, hidden, anchor, minimum_margin, timing);
        }
        let start = timing.as_ref().map(|_| Instant::now());
        let tree = self
            .proposal(hidden, anchor, rows)
            .ok_or("unsupported AX Draft proposal shape")?;
        let verify_start = if let Some(start) = start {
            // MLX builds lazy graphs. Materialize the layout only in the profiling run.
            try_eval(&[
                &tree.ids,
                &tree.parent,
                &tree.depth,
                &tree.tail_src,
                &tree.visible,
            ])?;
            Some((start.elapsed(), Instant::now()))
        } else {
            None
        };
        let mut verified = cache.clone();
        verified.begin_linear_prefix_capture(1);
        let offset = cache.seq_len();
        let (cfg, weights) = target;
        let _verify = crate::fastpath::scoped_qwen_linear_mtp_target_verify(true);
        let _qmm = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(true);
        let (forward, features) = self.features.capture(|| {
            let forward = forward_tree_verify(cfg, weights, &tree, &mut verified, offset)
                .ok_or("target declined the AX Draft tree")?;
            let post_norm = forward.post_norm.clone();
            Ok((forward, post_norm))
        })?;
        verified.advance(rows as usize);
        if verified.hard_cap_exhausted() {
            return Err("AX Draft exceeded the KV capacity".into());
        }
        let predictions = argmax(&forward.logits, None);
        let parents = astype(&tree.parent, MlxDtype::Float32, None);
        try_eval(&[&predictions, &tree.ids, &parents])?;
        let commit_start =
            verify_start.map(|(proposal, start)| (proposal, start.elapsed(), Instant::now()));
        let parents: Vec<_> = parents
            .data_f32()
            .iter()
            .map(|&value| value as i32)
            .collect();
        let walk = accepted_path(tree.ids.data_u32(), &parents, predictions.data_u32())
            .ok_or("invalid AX Draft verifier output")?;
        let mut tokens = walk.tokens;
        tokens.truncate(remaining);
        let accepted = tokens.len().min(walk.path.len() - 1);
        let path = &walk.path[..=accepted];
        if !commit_tree_path(cfg, weights, cache, &mut verified, &forward, offset, path) {
            return Err("AX Draft could not commit the verified prefix".into());
        }
        let next_hidden = take(&features, &ids(&[path[accepted] as u32]), 1, None);
        let mut ready = verified.collect_eval_refs();
        ready.push(&next_hidden);
        try_eval(&ready)?;
        verified.clear_linear_prefix_checkpoint();
        *cache = verified;
        if let (Some(timing), Some((proposal, verify, start))) = (timing, commit_start) {
            timing.proposal += proposal;
            timing.verify += verify;
            timing.commit += start.elapsed();
        }
        Ok(AxDraftRound {
            tokens,
            next_hidden,
            rows: rows as usize,
            accepted,
            verify_fallback: false,
            rechecked_tail: false,
            pair_proposal: None,
        })
    }
}

#[cfg(test)]
#[test]
fn checkpoint_proposal_margin_defaults_to_previous_serving_value() {
    let mut config = serde_json::json!({
        "version": 3, "hidden_size": 5120, "target_vocab_size": 248320,
        "width": 256, "depth": 7, "rank": 16, "vocabulary": [0, 1, 2, 3],
    });
    let legacy: Config = serde_json::from_value(config.clone()).unwrap();
    assert_eq!(legacy.proposal_margin, 1.0);
    config["proposal_margin"] = serde_json::json!(1.75);
    let tuned: Config = serde_json::from_value(config.clone()).unwrap();
    assert_eq!(tuned.proposal_margin, 1.75);
    config["proposal_margin"] = serde_json::json!("NaN");
    assert!(serde_json::from_value::<Config>(config).is_err());
}

#[cfg(test)]
#[path = "ax_draft/branch_probe.rs"]
mod branch_probe;

#[cfg(test)]
#[path = "ax_draft/small_probe.rs"]
mod small_probe;

#[cfg(test)]
mod verify_margin_tests {
    use super::{
        MlxArray, MlxDtype, argmax, astype, first_uncertain_row, needs_singleton, reshape,
        topk_axis, try_eval, verifier_top_two,
    };

    #[test]
    fn top_two_is_contiguous_across_f32_rows() -> Result<(), String> {
        let logits = reshape(
            &MlxArray::from_f32_slice(&[3.0, 0.0, 1.0, 2.0, 0.25, 0.125, 0.0, -1.0]),
            &[2, 4],
            None,
        );
        let top = verifier_top_two(&logits, &argmax(&logits, None));
        try_eval(&[&top])?;
        assert!(!needs_singleton(top.data_f32(), 0, 0.125));
        assert!(needs_singleton(top.data_f32(), 1, 0.125));
        Ok(())
    }

    #[test]
    fn checks_only_rows_that_supply_output_tokens() {
        let scores = [3.0, 1.0, 0.25, 0.125];
        assert!(!needs_singleton(&scores, 0, 0.125));
        assert!(needs_singleton(&scores, 1, 0.125));
        assert!(!needs_singleton(&scores, 1, 0.0625));
    }

    #[test]
    fn uncertain_row_bounds_prefix_and_includes_the_bonus() {
        let mut scores = [2.0, 0.0].repeat(8);
        assert_eq!(first_uncertain_row(&scores, 7, 0.125), None);
        for row in (0..8).rev() {
            scores[row * 2] = 0.125;
            assert_eq!(first_uncertain_row(&scores, 7, 0.125), Some(row));
            if row > 0 {
                assert_eq!(first_uncertain_row(&scores, row - 1, 0.125), None);
            }
        }
    }

    #[test]
    fn rechecks_ties_and_nonfinite_margins() {
        assert!(needs_singleton(&[1.0, 1.0, 1.0, 0.0], 0, 0.0));
        assert!(needs_singleton(&[f32::INFINITY, 0.0, 1.0, 0.0], 0, 0.0));
    }

    #[test]
    fn verifier_reduction_preserves_sort_margins() -> Result<(), String> {
        let width = 248_320;
        let cases = [
            [0.0, 5.0, 1.0, 4.875],
            [-1.0, 2.0, 2.0, 1.0],
            [f32::NAN, 1.0, 2.0, 3.0],
            [f32::NEG_INFINITY, 1.0, 2.0, 3.0],
            [f32::INFINITY, 1.0, 2.0, 3.0],
            [f32::NEG_INFINITY; 4],
        ];
        let mut values = vec![f32::NEG_INFINITY; cases.len() * width];
        for (row, scores) in values.chunks_exact_mut(width).zip(cases) {
            for (index, score) in [0, 127, 8192, width - 1].into_iter().zip(scores) {
                row[index] = score;
            }
        }
        let rows = reshape(
            &MlxArray::from_f32_slice(&values),
            &[cases.len() as i32, width as i32],
            None,
        );
        for dtype in [MlxDtype::Float16, MlxDtype::Bfloat16, MlxDtype::Float32] {
            let logits = astype(&rows, dtype, None);
            let actual = verifier_top_two(&logits, &argmax(&logits, None));
            let expected = super::contiguous(
                &astype(&topk_axis(&logits, 2, -1, None), MlxDtype::Float32, None),
                None,
            );
            try_eval(&[&actual, &expected])?;
            for (actual, expected) in actual
                .data_f32()
                .chunks_exact(2)
                .zip(expected.data_f32().chunks_exact(2))
            {
                let fallback = needs_singleton(actual, 0, 0.125);
                let actual = actual[0] - actual[1];
                let expected = (expected[0] - expected[1]).abs();
                assert_eq!(actual.is_finite(), expected.is_finite());
                assert_eq!(fallback, !expected.is_finite() || expected <= 0.125);
                if expected.is_finite() {
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
        Ok(())
    }
}
