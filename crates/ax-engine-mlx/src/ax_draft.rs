//! Experimental AX drafter and its native MLX verification round.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use mlx_sys::ops::silu;
use mlx_sys::{
    MlxArray, MlxDtype, add, argmax, argpartition_axis, astype, concatenate, contiguous,
    expand_dims, load_safetensors, matmul, multiply, reshape, rms_norm, slice, slice_last_dim,
    take, take_along_axis, topk_axis, transpose, try_eval, zeros,
};
use serde::{Deserialize, Serialize};

use crate::dflash2_tree::{TreeLayout, accepted_path, build_tree_layout};
use crate::kv_cache::MlxKVCache;
use crate::model::draft_tree::{commit_tree_path, forward_tree_verify, model_takes_tree};
use crate::model::{
    ModelConfig, forward_all_positions_with_post_norm_greedy,
    forward_all_positions_with_post_norm_ids, replay_linear_attention_mtp_prefix,
};
use crate::weights::ModelWeights;

const TOP_K: i32 = 8;

#[derive(Deserialize)]
struct Config {
    version: u32,
    hidden_size: i32,
    target_vocab_size: usize,
    width: i32,
    depth: i32,
    rank: i32,
    vocabulary: Vec<u32>,
}

pub struct AxDraft {
    config: Config,
    class_ids: HashMap<u32, u32>,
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
}

pub struct AxDraftRound {
    pub tokens: Vec<u32>,
    pub next_hidden: MlxArray,
    pub rows: usize,
    pub accepted: usize,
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
        let classes = i32::try_from(config.vocabulary.len()).map_err(|e| e.to_string())?;
        let class_ids: HashMap<_, _> = config
            .vocabulary
            .iter()
            .enumerate()
            .map(|(index, &id)| (id, index as u32))
            .collect();
        if config.version != 1
            || config.hidden_size as usize != target.hidden_size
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
        let model = Self {
            context,
            anchor: tensor("anchor.weight", &[classes + 1, width])?,
            mix,
            mix_bias: tensor("mix.bias", &[width])?,
            depth: tensor("depth", &[config.depth, width])?,
            output,
            output_bias: tensor("output.bias", &[classes])?,
            parent: tensor("parent.weight", &[classes, config.rank])?,
            child: tensor("child", &[classes, config.rank])?,
            vocabulary: ids(&config.vocabulary),
            config,
            class_ids,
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
        Ok(model)
    }

    fn scores(&self, hidden: &MlxArray, anchor: u32, depth: &MlxArray) -> MlxArray {
        let classes = self.config.vocabulary.len() as u32;
        let anchor_class = self.class_ids.get(&anchor).copied().unwrap_or(classes);
        let hidden = reshape(
            &astype(hidden, MlxDtype::Float32, None),
            &[1, self.config.hidden_size],
            None,
        );
        let normalized = rms_norm(&hidden, None, 1e-5, None);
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
        let queries = silu(&add(&shared, depth, None), None);
        add(
            &matmul(&queries, &self.output, None),
            &self.output_bias,
            None,
        )
    }

    fn proposal(&self, hidden: &MlxArray, anchor: u32, rows: i32) -> Option<TreeLayout> {
        let classes = self.config.vocabulary.len() as i32;
        let base = self.scores(hidden, anchor, &self.depth);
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
        let depth = slice(&self.depth, &[0, 0], &[1, self.config.width], &[1, 1], None);
        let scores = self.scores(hidden, anchor, &depth);
        if let Some(minimum) = minimum_margin {
            let top = topk_axis(&scores, 2, -1, None);
            try_eval(&[&top])?;
            let values = top.data_f32();
            let margin = (values[0] - values[1]).abs();
            if !margin.is_finite() || margin < minimum {
                let offset = cache.seq_len();
                let direct_start = started.map(|_| Instant::now());
                let mut direct = cache.clone();
                let (logits, next_hidden) = forward_all_positions_with_post_norm_greedy(
                    cfg,
                    weights,
                    &[anchor],
                    &mut direct,
                    offset,
                );
                let predicted = argmax(&logits, None);
                try_eval(&[&predicted, &next_hidden])?;
                direct.advance(1);
                if direct.hard_cap_exhausted() {
                    return Err("AX Draft fallback exceeded the KV capacity".into());
                }
                *cache = direct;
                if let (Some(timing), Some(started), Some(direct_start)) =
                    (timing, started, direct_start)
                {
                    timing.proposal += direct_start.duration_since(started);
                    timing.direct += direct_start.elapsed();
                }
                return Ok(AxDraftRound {
                    tokens: vec![predicted.data_u32()[0]],
                    next_hidden,
                    rows: 1,
                    accepted: 0,
                });
            }
        }
        let token = take(&self.vocabulary, &argmax(&scores, None), 0, None);
        let block = concatenate(&[&ids(&[anchor]), &token], 0, None);
        let clock = if let Some(started) = started {
            try_eval(&[&block])?;
            Some((started.elapsed(), Instant::now()))
        } else {
            None
        };

        let offset = cache.seq_len();
        let mut verified = cache.clone();
        verified.begin_linear_prefix_capture(1);
        let _verify = crate::fastpath::scoped_qwen_linear_mtp_target_verify(true);
        let _qmm = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(true);
        let (logits, post_norm) = forward_all_positions_with_post_norm_ids(
            cfg,
            weights,
            &block,
            2,
            &mut verified,
            offset,
            true,
        );
        verified.advance(2);
        if verified.hard_cap_exhausted() {
            return Err("AX Draft exceeded the KV capacity".into());
        }
        let predicted = argmax(&logits, None);
        try_eval(&[&predicted, &block])?;
        let clock = clock.map(|(proposal, verify)| (proposal, verify.elapsed(), Instant::now()));
        let (accepted, tokens) = ax_engine_core::speculation::greedy_verify(
            &block.data_u32()[1..],
            predicted.data_u32(),
        )
        .map_err(|error| error.to_string())?;
        if accepted == 0 {
            let restored = verified.restore_linear_prefix_checkpoint()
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
                            1,
                        )
                    });
            if !restored || !verified.trim_to(offset + 1) {
                return Err("AX Draft could not restore the causal verifier prefix".into());
            }
        }
        let next_hidden = take(&post_norm, &ids(&[accepted as u32]), 1, None);
        let mut ready = verified.collect_eval_refs();
        ready.push(&next_hidden);
        try_eval(&ready)?;
        verified.clear_linear_prefix_checkpoint();
        *cache = verified;
        if let (Some(timing), Some((proposal, verify, commit))) = (timing, clock) {
            timing.proposal += proposal;
            timing.verify += verify;
            timing.commit += commit.elapsed();
        }
        Ok(AxDraftRound {
            tokens,
            next_hidden,
            rows: 2,
            accepted,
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
        if minimum_margin.is_some_and(|margin| rows != 2 || margin < 0.0 || !margin.is_finite()) {
            return Err("AX Draft margin requires two rows and a finite nonnegative value".into());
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
        let forward = forward_tree_verify(cfg, weights, &tree, &mut verified, offset)
            .ok_or("target declined the AX Draft tree")?;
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
        let next_hidden = take(&forward.post_norm, &ids(&[path[accepted] as u32]), 1, None);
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
        })
    }
}
