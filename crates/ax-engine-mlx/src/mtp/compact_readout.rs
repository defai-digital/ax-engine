//! Experimental greedy draft vocabulary fitted on teacher continuations.
use super::*;
use crate::weights::QuantizedWeight;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Vocabulary {
    schema: String,
    tokens: Vec<u32>,
    bias: Vec<f32>,
}

pub(crate) struct CompactReadout {
    pub(crate) gate: Option<crate::ax_draft::resident_gate::ResidentGate>,
    weight: QuantizedWeight,
    tokens: MlxArray,
    bias: MlxArray,
}

impl CompactReadout {
    pub(crate) fn load(
        path: &Path,
        pack_dir: &Path,
        head: &QuantizedWeight,
        cfg: &ModelConfig,
    ) -> Result<Self, String> {
        // Token IDs and fit statistics belong to this target export.
        for (name, expected) in [
            (
                "tokenizer.json",
                "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
            ),
            (
                "axquant_manifest.json",
                "ee704531cca3bbe083f8acb3e65d34c972d24b95b076aa51b77f21b01cd62bb1",
            ),
        ] {
            let bytes = std::fs::read(pack_dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
            if format!("{:x}", Sha256::digest(bytes)) != expected {
                return Err(format!("AX MTP vocabulary requires the pinned 27B {name}"));
            }
        }
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let v: Vocabulary =
            serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
        let rows = cfg.vocab_size as i32;
        let width = cfg.hidden_size as i32;
        if v.schema != "ax-qwen38-27b-mtp-readout-v1"
            || cfg.model_family != "qwen3_5"
            || cfg.vocab_size != 248320
            || cfg.hidden_size != 5120
            || !matches!(head.bits, 3 | 4 | 6 | 8)
            || head.group_size != 64
            || head.mode != "affine"
            || head.linear_bias.is_some()
            || head.weight.shape() != [rows, width * head.bits / 32]
            || !head
                .scales
                .as_ref()
                .is_some_and(|a| a.shape() == [rows, width / 64])
            || !head
                .biases
                .as_ref()
                .is_some_and(|a| a.shape() == [rows, width / 64])
            || v.tokens.len() < 2
            || v.tokens.len() != v.bias.len()
            || v.tokens.windows(2).any(|p| p[0] >= p[1])
            || v.tokens.iter().any(|&t| t as usize >= cfg.vocab_size)
            || [248044, 248046]
                .iter()
                .any(|end| v.tokens.binary_search(end).is_err())
            || v.bias.iter().any(|b| !b.is_finite() || b.abs() > 8.0)
        {
            return Err("incompatible AX MTP draft vocabulary or target pack".into());
        }
        let tokens = MlxArray::from_raw_data(
            v.tokens.as_ptr().cast(),
            std::mem::size_of_val(v.tokens.as_slice()),
            &[v.tokens.len() as i32],
            MlxDtype::Uint32,
        );
        let bias = MlxArray::from_f32_slice(&v.bias);
        let gather = |a: &MlxArray| mlx_sys::contiguous(&take(a, &tokens, 0, None), None);
        let mut weight = QuantizedWeight::new(
            gather(&head.weight),
            head.scales.as_ref().map(gather),
            head.biases.as_ref().map(gather),
        );
        weight.bits = head.bits;
        weight.group_size = head.group_size;
        let mut arrays = vec![&tokens, &bias, &weight.weight];
        arrays.extend(weight.scales.as_ref());
        arrays.extend(weight.biases.as_ref());
        mlx_sys::try_eval(&arrays)?;
        tracing::info!(
            rows = v.tokens.len(),
            "loaded AX compact greedy MTP readout"
        );
        Ok(Self {
            gate: std::env::var_os("AX_MLX_EXPERIMENT_MTP_READOUT_GATE")
                .map(|path| crate::ax_draft::resident_gate::ResidentGate::load(Path::new(&path)))
                .transpose()?,
            weight,
            tokens,
            bias,
        })
    }

    fn scores(&self, hidden: &MlxArray, cfg: &ModelConfig) -> MlxArray {
        let raw = qw(hidden, &self.weight);
        let compact = add(
            &reshape(
                &astype(&raw, MlxDtype::Float32, None),
                &self.tokens.shape(),
                None,
            ),
            &self.bias,
            None,
        );
        apply_final_logit_softcap(cfg, &compact)
    }
}

pub(super) fn greedy_token(
    hidden: &MlxArray,
    head: &MtpWeights,
    weights: &ModelWeights,
    cfg: &ModelConfig,
) -> MlxArray {
    match head.compact_readout.as_ref() {
        Some(readout) => take(
            &readout.tokens,
            &lazy_argmax_logits(&readout.scores(hidden, cfg)),
            0,
            None,
        ),
        None => lazy_argmax_logits(&mtp_post_norm_to_logits(hidden, head, weights, cfg)),
    }
}
