//! Explicit, bounded RadixArk Qwen4 BF16 proposals. The target owns every committed token.

use super::{
    Dflash2Config, Dflash2Weights, DrafterArtifact, DrafterPrecision, GroupedConv, Projection,
    Selector,
};
use crate::{
    attention_mask::create_causal_mask,
    model::{embed_tokens, qwen4_exp, shared::qw},
    weights::qwen4_exp::Qwen4ExpWeights,
};
use mlx_sys::{
    MlxArray, MlxDtype, ScaledDotProductAttentionMask, add, argmax, argsort_axis, astype,
    concatenate, matmul, multiply, negative, reshape, rms_norm, rope, silu_mul, slice, split, take,
    take_along_axis, transpose, try_eval, try_scaled_dot_product_attention,
};
use std::path::Path;

const REPO_REV: &str = "RadixArk/Qwen4-35B-A3B-Dflash2@cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7";
const CONFIG_SHA: &str = "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f";
const WEIGHT_SHA: &str = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d";
const TAPS: [usize; 5] = [19, 23, 27, 31, 35];
const BLOCK: usize = 8;

// The Qwen4 day-zero DFlash interface maps target layer k to the prepared attention
// input at layer k+1. PLE and the following layer's learned HC read precede capture.
fn is_tap_input(layer: usize) -> bool {
    layer
        .checked_sub(1)
        .is_some_and(|previous| TAPS.contains(&previous))
}

pub(crate) struct CausalDrafter(Dflash2Weights);

impl CausalDrafter {
    pub(crate) fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join("model.safetensors");
        let open =
            |path: &Path| std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()));
        let config_sha256 = DrafterArtifact::digest(&open(&dir.join("config.json"))?)?;
        let file = open(&path)?;
        let modified = || {
            file.metadata()
                .and_then(|m| m.modified())
                .map_err(|e| e.to_string())
        };
        let before = modified()?;
        let identity = DrafterArtifact {
            config_sha256,
            weights_sha256: DrafterArtifact::digest(&file)?,
        };
        verify_identity(&identity)?;
        mlx_sys::gpu_device_architecture()
            .map_err(|e| format!("Qwen4 DFlash2 requires Metal: {e}"))?;
        // Load from the same open descriptor that supplied the digest, including HF snapshot symlinks.
        let tensors = mlx_sys::io::load_safetensors_filtered_from_file(
            &path,
            &file,
            mlx_sys::SafetensorsNameFilter::Exclude(&Default::default()),
        )?;
        if modified()? != before {
            return Err("Qwen4 DFlash2 weights changed during validation".into());
        }
        Ok(Self(Dflash2Weights::from_projections(
            tensors,
            pinned_config(),
            identity,
            DrafterPrecision::Bf16,
        )?))
    }

    /// Project only verified target rows. The block's masks and provisional K/V never enter history.
    fn context(&self, taps: &[MlxArray]) -> Result<MlxArray, String> {
        let w = &self.0;
        if taps.len() != TAPS.len() {
            return Err("incomplete Qwen4 DFlash2 target capture".into());
        }
        let refs: Vec<_> = taps.iter().collect();
        let joined = astype(&concatenate(&refs, 2, None), MlxDtype::Bfloat16, None);
        let hidden = rms_norm(
            &w.fc.project(&joined),
            Some(&w.hidden_norm),
            w.cfg.rms_norm_eps,
            None,
        );
        let projected = w.context_kv.project(&hidden);
        try_eval(&[&projected])?;
        Ok(projected)
    }

    fn propose(
        &self,
        target: &Qwen4ExpWeights,
        prefix_kv: &MlxArray,
        position: usize,
        anchor: u32,
    ) -> Result<Vec<u32>, String> {
        let w = &self.0;
        let cfg = &w.cfg;
        let mut ids = [cfg.mask_token_id; BLOCK];
        ids[0] = anchor;
        let embedded = embed_tokens(&ids, &target.token_embedding, cfg.hidden_size as usize);
        let hidden = self.decode_embedded(&embedded, prefix_kv, position)?;
        let head_input = match target.lm_head.scales.as_ref().map(MlxArray::dtype) {
            Some(MlxDtype::Float16) => astype(&hidden, MlxDtype::Float16, None),
            _ => hidden.clone(),
        };
        let logits = qw(&head_input, &target.lm_head);
        select_v1(&w.selector, &hidden, &logits, anchor, cfg.selector_top_k)
    }

    fn decode_embedded(
        &self,
        embedded: &MlxArray,
        prefix_kv: &MlxArray,
        position: usize,
    ) -> Result<MlxArray, String> {
        let w = &self.0;
        let cfg = &w.cfg;
        if prefix_kv.shape()
            != [
                1,
                position as i32,
                (cfg.num_layers as i32) * 2 * cfg.num_kv_heads * cfg.head_dim,
            ]
        {
            return Err("Qwen4 DFlash2 prefix and target cursor disagree".into());
        }
        let mut x = astype(embedded, MlxDtype::Bfloat16, None);
        let start = position.saturating_sub(cfg.sliding_window as usize - 1);
        let context = rows(prefix_kv, start as i32, position as i32);
        let kv = split(&context, 2 * cfg.num_layers as i32, 2, None);
        let mask = create_causal_mask(BLOCK, position - start, Some(cfg.sliding_window as usize));
        for (layer, pair) in w.layers.iter().zip(kv.as_chunks::<2>().0) {
            let norm = rms_norm(&x, Some(&layer.input_norm), cfg.rms_norm_eps, None);
            let (prepared, taps) = prepare_conv(&layer.attention_conv, cfg, &norm);
            let (q, k, v) = layer.qkv.apply(cfg, &prepared, Projection::project);
            let k = concatenate(&[&pair[0], &k], 1, None);
            let v = concatenate(&[&pair[1], &v], 1, None);
            let attended = causal_attention(
                cfg,
                [&layer.q_norm, &layer.k_norm],
                [&q, &k, &v],
                position as i32,
                &mask,
            )?;
            x = add(
                &x,
                &apply_conv(
                    &layer.attention_conv,
                    cfg,
                    &layer.o.project(&attended),
                    &taps,
                    1,
                ),
                None,
            );
            let norm = rms_norm(&x, Some(&layer.post_norm), cfg.rms_norm_eps, None);
            let (prepared, taps) = prepare_conv(&layer.mlp_conv, cfg, &norm);
            let gates = split(&layer.gate_up.project(&prepared), 2, 2, None);
            let mlp = layer.down.project(&silu_mul(&gates[0], &gates[1], None));
            x = add(&x, &apply_conv(&layer.mlp_conv, cfg, &mlp, &taps, 1), None);
        }
        Ok(rms_norm(
            &rows(&x, 1, BLOCK as i32),
            Some(&w.final_norm),
            cfg.rms_norm_eps,
            None,
        ))
    }
}

// SGLang accumulates the base-plus-dynamic grouped filter in FP32 and rounds once.
fn apply_conv(
    conv: &GroupedConv,
    cfg: &Dflash2Config,
    x: &MlxArray,
    taps: &MlxArray,
    half: i32,
) -> MlxArray {
    let filtered = conv.convolve(cfg, &astype(x, MlxDtype::Float32, None), taps, half);
    astype(&filtered, x.dtype(), None)
}

fn prepare_conv(conv: &GroupedConv, cfg: &Dflash2Config, x: &MlxArray) -> (MlxArray, MlxArray) {
    let taps = astype(
        &matmul(x, &conv.projection_t, None),
        MlxDtype::Float32,
        None,
    );
    (apply_conv(conv, cfg, x, &taps, 0), taps)
}

fn pinned_config() -> Dflash2Config {
    // Geometry of the byte-pinned config. No tuning or decoder-mode overrides.
    Dflash2Config {
        hidden_size: 2048,
        num_layers: 5,
        num_heads: 16,
        num_kv_heads: 2,
        head_dim: 128,
        intermediate_size: 6144,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000_000.,
        sliding_window: 2048,
        block_size: BLOCK as i32,
        mask_token_id: 248077,
        target_layer_ids: TAPS.to_vec(),
        conv_group_size: 16,
        conv_kernel_size: 2,
        selector_rank: 256,
        selector_top_k: 16,
        vocab_size: 248320,
        input_embedding_scale: 1.,
        output_multiplier: 1.,
    }
}

fn verify_identity(identity: &DrafterArtifact) -> Result<(), String> {
    if identity.config_sha256 == CONFIG_SHA && identity.weights_sha256 == WEIGHT_SHA {
        Ok(())
    } else {
        Err(format!(
            "expected exact config and BF16 weights for {REPO_REV}"
        ))
    }
}

fn rows(x: &MlxArray, start: i32, end: i32) -> MlxArray {
    slice(x, &[0, start, 0], &[1, end, x.shape()[2]], &[1, 1, 1], None)
}

fn causal_attention(
    cfg: &Dflash2Config,
    [q_norm, k_norm]: [&MlxArray; 2],
    [q, k, v]: [&MlxArray; 3],
    anchor_position: i32,
    mask: &MlxArray,
) -> Result<MlxArray, String> {
    let dim = cfg.head_dim;
    let heads = |x: &MlxArray, n| {
        transpose(
            &reshape(x, &[1, x.shape()[1], n, dim], None),
            &[0, 2, 1, 3],
            None,
        )
    };
    let rotated = |x: &MlxArray, n, gain, offset| {
        let norm = rms_norm(&heads(x, n), Some(gain), cfg.rms_norm_eps, None);
        rope(
            &norm,
            dim,
            false,
            Some(cfg.rope_theta),
            1.,
            offset,
            None,
            None,
        )
    };
    let block = q.shape()[1];
    let first_key = anchor_position - (k.shape()[1] - block);
    let result = try_scaled_dot_product_attention(
        &rotated(q, cfg.num_heads, q_norm, anchor_position),
        &rotated(k, cfg.num_kv_heads, k_norm, first_key),
        &heads(v, cfg.num_kv_heads),
        (dim as f32).sqrt().recip(),
        ScaledDotProductAttentionMask::Array(mask),
        None,
        false,
        None,
    )?;
    Ok(reshape(
        &transpose(&result, &[0, 2, 1, 3], None),
        &[1, block, cfg.num_heads * dim],
        None,
    ))
}

/// The SGLang v1 greedy lattice walks the best edge out of the selected predecessor.
/// Each row's unary score comes from the full shared target head. Only its top K enter the lattice.
fn select_v1(
    selector: &Selector,
    hidden: &MlxArray,
    logits: &MlxArray,
    anchor: u32,
    top_k: i32,
) -> Result<Vec<u32>, String> {
    let slots = logits.shape()[1];
    let logits = astype(logits, MlxDtype::Float32, None);
    let descending = argsort_axis(&negative(&logits, None), 2, None);
    let candidates = slice(
        &descending,
        &[0, 0, 0],
        &[1, slots, top_k],
        &[1, 1, 1],
        None,
    );
    let unaries = take_along_axis(&logits, &candidates, 2, None);
    let projected = matmul(hidden, &selector.hidden_projection_t, None);
    let rank = projected.shape()[2];
    let mut pred =
        MlxArray::from_raw_data((&anchor as *const u32).cast(), 4, &[1], MlxDtype::Uint32);
    let mut path = Vec::new();
    for pos in 0..slots {
        let ids = reshape(&rows(&candidates, pos, pos + 1), &[top_k], None);
        let a = take(&selector.predecessor_codebook, &pred, 0, None);
        let h = reshape(&rows(&projected, pos, pos + 1), &[1, rank], None);
        let b = take(&selector.successor_codebook, &ids, 0, None);
        let edges = matmul(&multiply(&a, &h, None), &transpose(&b, &[1, 0], None), None);
        let scores = add(
            &reshape(&rows(&unaries, pos, pos + 1), &[1, top_k], None),
            &edges,
            None,
        );
        pred = take(&ids, &argmax(&scores, None), 0, None);
        path.push(pred.clone());
    }
    let refs: Vec<_> = path.iter().collect();
    let ids = astype(&concatenate(&refs, 0, None), MlxDtype::Uint32, None);
    try_eval(&[&ids])?;
    Ok(ids.data_u32().to_vec())
}

struct VerifiedPrefix {
    target: qwen4_exp::Qwen4ExpState,
    context_kv: MlxArray,
}

impl CausalDrafter {
    fn target_step(
        &self,
        trunk: &Qwen4ExpWeights,
        tokens: &[u32],
        state: &qwen4_exp::Qwen4ExpState,
    ) -> Result<(u32, VerifiedPrefix), String> {
        let mut taps = Vec::with_capacity(TAPS.len());
        let output = qwen4_exp::forward_observing_attention_inputs(
            trunk,
            tokens,
            state,
            0,
            |index, hidden| {
                if is_tap_input(index) {
                    if hidden.shape() != [1, tokens.len() as i32, self.0.cfg.hidden_size] {
                        return Err(format!(
                            "Qwen4 DFlash2 attention input at layer {index} has invalid shape"
                        ));
                    }
                    taps.push(hidden.clone());
                }
                Ok(())
            },
        )?;
        let next = crate::qwen4_moe::greedy_id(output.logits.data_f32())?;
        let context_kv = self.context(&taps)?;
        Ok((
            next,
            VerifiedPrefix {
                target: output.state,
                context_kv,
            },
        ))
    }

    pub(crate) fn generate(
        &self,
        trunk: &Qwen4ExpWeights,
        prompt: &[u32],
        limit: usize,
    ) -> Result<(Vec<u32>, crate::qwen4_moe::Dflash2Stats), String> {
        let (anchor, prefix) =
            self.target_step(trunk, prompt, &qwen4_exp::Qwen4ExpState::new(trunk, 0))?;
        verify_greedy(
            prefix,
            anchor,
            limit,
            |p, id| self.propose(trunk, &p.context_kv, p.target.position(), id),
            |prefix, id| {
                let (next, step) = self.target_step(trunk, &[id], &prefix.target)?;
                prefix.context_kv = concatenate(&[&prefix.context_kv, &step.context_kv], 1, None);
                prefix.target = step.target;
                Ok(next)
            },
        )
    }
}

/// The unconsumed anchor always came from the target. Advance singleton recurrent state
/// through the matched prefix only. On rejection the correction becomes the next anchor.
fn verify_greedy<S>(
    mut state: S,
    mut anchor: u32,
    limit: usize,
    mut propose: impl FnMut(&S, u32) -> Result<Vec<u32>, String>,
    mut advance: impl FnMut(&mut S, u32) -> Result<u32, String>,
) -> Result<(Vec<u32>, crate::qwen4_moe::Dflash2Stats), String> {
    let mut stats = crate::qwen4_moe::Dflash2Stats::default();
    let mut output = Vec::with_capacity(limit);
    while output.len() < limit && !matches!(anchor, 248044 | 248046) {
        output.push(anchor);
        if output.len() == limit {
            break;
        }
        let proposals = propose(&state, anchor)?;
        if proposals.len() != BLOCK - 1 {
            return Err("Qwen4 DFlash2 requires seven proposal IDs".into());
        }
        stats.rounds += 1;
        // After seven matches the extra target step yields the next round's bonus anchor.
        for candidate in proposals.into_iter().map(Some).chain(std::iter::once(None)) {
            anchor = advance(&mut state, anchor)?;
            let Some(proposal) = candidate else { break };
            stats.compared += 1;
            if proposal != anchor {
                break;
            }
            stats.accepted += 1;
            if matches!(anchor, 248044 | 248046) {
                return Ok((output, stats));
            }
            output.push(anchor);
            if output.len() == limit {
                return Ok((output, stats));
            }
        }
    }
    Ok((output, stats))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn both_pins_are_required_and_the_legacy_decoder_refuses_the_config() {
        let config =
            include_str!("../../../ax-engine-core/tests/fixtures/qwen4_35b/dflash2-config.json");
        let identity = DrafterArtifact {
            config_sha256: format!("{:x}", Sha256::digest(config.as_bytes())),
            weights_sha256: WEIGHT_SHA.to_string(),
        };
        verify_identity(&identity).unwrap();
        assert!(Dflash2Config::from_json(config).is_err());
        assert!(
            verify_identity(&DrafterArtifact {
                config_sha256: CONFIG_SHA.into(),
                weights_sha256: "invalid".into()
            })
            .is_err()
        );
        assert!(
            verify_identity(&DrafterArtifact {
                config_sha256: "invalid".into(),
                weights_sha256: WEIGHT_SHA.into()
            })
            .is_err()
        );
        assert_eq!(pinned_config().target_hidden_width(), 10_240);
        let reads: Vec<_> = (0..40).filter(|&layer| is_tap_input(layer)).collect();
        assert_eq!(reads, [20, 24, 28, 32, 36]);
    }

    #[test]
    fn every_rejection_boundary_and_full_acceptance_preserve_target_history() {
        for mismatch in 0..=7 {
            for limit in 1..=21 {
                let (ids, stats) = verify_greedy(
                    Vec::new(),
                    1,
                    limit,
                    |prefix, anchor| {
                        assert_eq!(prefix.as_slice(), &(1..anchor).collect::<Vec<_>>());
                        let mut draft: Vec<_> = (anchor + 1..=anchor + 7).collect();
                        draft[mismatch..].fill(999);
                        Ok(draft)
                    },
                    |prefix, token| {
                        assert_eq!(token as usize, prefix.len() + 1);
                        prefix.push(token);
                        Ok(token + 1)
                    },
                )
                .unwrap();
                assert_eq!(ids, (1..=limit as u32).collect::<Vec<_>>());
                assert!(stats.accepted <= stats.compared);
                assert_eq!(stats.rounds, (limit - 1).div_ceil(mismatch + 1));
            }
        }
    }

    #[test]
    fn accepted_and_rejected_stops_never_enter_output_or_target_cache() {
        for eos in [248044, 248046] {
            let (ids, stats) = verify_greedy(
                (),
                eos,
                8,
                |_, _| Err("unexpected draft".into()),
                |_, _| Err("unexpected target step".into()),
            )
            .unwrap();
            assert!(ids.is_empty());
            assert_eq!(stats.rounds, 0);
            for proposal in [eos, 7] {
                let (ids, stats) = verify_greedy(
                    (),
                    9,
                    16,
                    |_, _| Ok(vec![proposal; 7]),
                    |_, id| {
                        assert_eq!(id, 9);
                        Ok(eos)
                    },
                )
                .unwrap();
                assert_eq!(ids, [9]);
                assert_eq!(stats.accepted, usize::from(proposal == eos));
            }
        }
        assert!(verify_greedy((), 1, 8, |_, _| Ok(vec![]), |_, _| Ok(2)).is_err());
        assert!(
            verify_greedy(
                (),
                1,
                8,
                |_, _| Ok(vec![2; 7]),
                |_, _| Err("target eval".into())
            )
            .is_err()
        );
    }

    fn array(data: &[f32], shape: &[i32]) -> MlxArray {
        reshape(&MlxArray::from_f32_slice(data), shape, None)
    }

    /// With only the official drafter on disk, exercise all five layers and the v1
    /// selector against the independently generated PyTorch CPU vector.
    #[test]
    #[ignore = "requires Metal and AX_QWEN4_DFLASH2_DIR pointing to the pinned BF16 draft"]
    fn official_drafter_matches_cpu_reference_with_synthetic_target_features() {
        let dir = std::env::var_os("AX_QWEN4_DFLASH2_DIR").unwrap();
        let draft = CausalDrafter::open(Path::new(&dir)).unwrap();
        let grid = |count: i32, seed: i32| {
            let values: Vec<_> = (0..count * 2048)
                .map(|i| (((i * (2 * seed + 1) + i / 19 + 73 * seed) % 251) - 125) as f32 / 256.)
                .collect();
            astype(&array(&values, &[1, count, 2048]), MlxDtype::Bfloat16, None)
        };
        let taps: Vec<_> = (1..=5).map(|seed| grid(3, seed)).collect();
        let prefix = draft.context(&taps).unwrap();
        let masks = mlx_sys::repeat_axis(&grid(1, 13), 7, 1, None);
        let embedded = concatenate(&[&grid(1, 11), &masks], 1, None);
        let hidden = draft.decode_embedded(&embedded, &prefix, 3).unwrap();
        let head = transpose(&reshape(&grid(32, 23), &[32, 2048], None), &[1, 0], None);
        let logits = matmul(&hidden, &head, None);
        #[derive(serde::Deserialize)]
        struct Fixture {
            weights_sha256: String,
            anchor: u32,
            proposals: Vec<u32>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../tests/fixtures/qwen4_dflash2/expected.json"
        ))
        .unwrap();
        assert_eq!(fixture.weights_sha256, WEIGHT_SHA);
        let actual = select_v1(&draft.0.selector, &hidden, &logits, fixture.anchor, 16).unwrap();
        assert_eq!(actual, fixture.proposals);
    }

    #[test]
    fn causal_window_matches_scalar_rotary_gqa_at_nonzero_offset() {
        let mut cfg = pinned_config();
        cfg.num_heads = 2;
        cfg.num_kv_heads = 1;
        cfg.head_dim = 2;
        cfg.sliding_window = 3;
        // Query/key vectors rotate from (1,0) at every position. Dot products
        // depend on relative absolute positions, including the two prefix keys.
        let q = array(&[1., 0.].repeat(6), &[1, 3, 4]);
        let k = array(&[1., 0.].repeat(5), &[1, 5, 2]);
        let v = array(&[2., 2., 5., 5., 11., 11., 29., 29., 71., 71.], &[1, 5, 2]);
        let gain = array(&[1., 1.], &[2]);
        let mask = create_causal_mask(3, 2, Some(3));
        let got = causal_attention(&cfg, [&gain, &gain], [&q, &k, &v], 19, &mask).unwrap();
        try_eval(&[&got]).unwrap();
        let values = [2., 5., 11., 29., 71.];
        let scale = (0.5 + cfg.rms_norm_eps).recip() / 2f32.sqrt();
        let scores: Vec<_> = (0..3)
            .map(|i| (scale * ((2 - i) as f32).cos()).exp())
            .collect();
        for (i, row) in got.data_f32().as_chunks::<4>().0.iter().enumerate() {
            let expected = scores
                .iter()
                .zip(&values[i..i + 3])
                .map(|(s, v)| s * v)
                .sum::<f32>()
                / scores.iter().sum::<f32>();
            assert!(
                row.iter().all(|v| (v - expected).abs() < 2e-4),
                "row {i} {row:?} != {expected}"
            );
        }
    }

    #[test]
    fn v1_selector_walk_uses_anchor_then_chosen_predecessor_and_only_top_k() {
        let selector = Selector {
            predecessor_codebook: array(&[1., -1., 1., 0.], &[4, 1]),
            successor_codebook: array(&[0., -2., 2., 100.], &[4, 1]),
            hidden_projection_t: array(&[1.], &[1, 1]),
        };
        let logits = array(&[-20., 3., 2., -21.].repeat(3), &[1, 3, 4]);
        let hidden = array(&[1., 1., -1.], &[1, 3, 1]);
        assert_eq!(
            select_v1(&selector, &hidden, &logits, 0, 2).unwrap(),
            [2, 2, 1]
        );
        assert_eq!(
            select_v1(&selector, &hidden, &logits, 1, 2).unwrap(),
            [1, 1, 2]
        );
    }
}
