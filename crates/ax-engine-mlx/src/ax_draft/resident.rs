//! Separate resident model and request-local cache for verified AX Draft proposals.

use super::resident_width::WidthModel;
use super::*;
use crate::generate::chunked_prefill;
use crate::model::forward_ids_with_draft_readout;
use crate::sampling::{MlxSamplingParams, MlxSamplingRequest, Xorshift64};
use crate::weights::QuantizedWeight;
use ax_engine_core::NativeModelArtifacts;
use std::fs::File;
use std::io::BufReader;

type Model<'a> = (&'a ModelConfig, &'a ModelWeights);
pub(crate) const MAX_RESIDENT_DEPTH: usize = 8;

struct DraftReadout {
    tokens: Option<MlxArray>,
    weight: QuantizedWeight,
}

impl DraftReadout {
    fn requantize(head: &QuantizedWeight, bits: i32) -> Result<Self, String> {
        if !matches!(bits, 4 | 6)
            || head.mode != "affine"
            || head.linear_bias.is_some()
            || head.bits != 8
            || head.group_size != 64
        {
            return Err("resident readout requantization requires an affine 8-bit group-64 head and a 4- or 6-bit destination".into());
        }
        let scales = head
            .scales
            .as_ref()
            .ok_or("resident readout lacks scales")?;
        let biases = head
            .biases
            .as_ref()
            .ok_or("resident readout lacks biases")?;
        let dense = astype(
            &mlx_sys::dequantize(&head.weight, scales, Some(biases), Some(64), Some(8), None),
            MlxDtype::Float16,
            None,
        );
        let parts = mlx_sys::quantize(
            &dense,
            Some(64),
            Some(bits),
            mlx_sys::MlxQuantizationMode::Affine,
            None,
            None,
        );
        let [packed, scales, biases]: [MlxArray; 3] = parts
            .try_into()
            .map_err(|_| "resident readout requantization returned unexpected tensors")?;
        try_eval(&[&packed, &scales, &biases])?;
        let mut weight = QuantizedWeight::new(packed, Some(scales), Some(biases));
        weight.group_size = 64;
        weight.bits = bits;
        Ok(Self {
            tokens: None,
            weight,
        })
    }

    fn load(
        path: &Path,
        head: &QuantizedWeight,
        vocab: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let mut tokens: Vec<u32> = serde_json::from_reader(BufReader::new(File::open(path)?))?;
        if tokens.len() < 2
            || tokens.iter().any(|&t| t as usize >= vocab)
            || head.linear_bias.is_some()
        {
            return Err("invalid or unsupported resident AX Draft shortlist".into());
        }
        tokens.sort_unstable();
        if tokens.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err("resident AX Draft shortlist contains duplicate IDs".into());
        }
        let tokens = ids(&tokens);
        let gather = |array: &MlxArray| contiguous(&take(array, &tokens, 0, None), None);
        let weight = QuantizedWeight {
            weight: gather(&head.weight),
            scales: head.scales.as_ref().map(gather),
            biases: head.biases.as_ref().map(gather),
            group_size: head.group_size,
            bits: head.bits,
            mode: head.mode.clone(),
            linear_bias: None,
            decode_weight_t: None,
            decode_q2_weight: None,
            decode_q2_scales: None,
            decode_q2_biases: None,
            weight_t_view: Default::default(),
        };
        let mut ready = vec![&tokens, &weight.weight];
        ready.extend(weight.scales.as_ref());
        ready.extend(weight.biases.as_ref());
        try_eval(&ready)?;
        Ok(Self {
            tokens: Some(tokens),
            weight,
        })
    }
}

#[cfg(test)]
pub(super) fn lazy_draft(
    (cfg, weights): Model<'_>,
    cache: &mut MlxKVCache,
    input: &[u32],
    width: usize,
    eos: &[u32],
    policy: Option<(&WidthModel, usize)>,
) -> Result<(Vec<u32>, Vec<MlxKVCache>), String> {
    lazy_draft_with_readout((cfg, weights), cache, input, width, eos, policy, None)
}

fn lazy_draft_with_readout(
    (cfg, weights): Model<'_>,
    cache: &mut MlxKVCache,
    input: &[u32],
    width: usize,
    eos: &[u32],
    policy: Option<(&WidthModel, usize)>,
    readout: Option<&DraftReadout>,
) -> Result<(Vec<u32>, Vec<MlxKVCache>), String> {
    let mut token_ids = ids(input);
    let mut input_len = input.len();
    let mut predictions = Vec::with_capacity(width);
    let mut snapshots = Vec::with_capacity(width);
    let mut selected = width;
    for step in 0..width {
        let offset = cache.seq_len();
        let tail = readout.filter(|r| step > 0 || (r.tokens.is_none() && policy.is_none()));
        let (logits, _) = forward_ids_with_draft_readout(
            cfg,
            weights,
            &token_ids,
            input_len,
            cache,
            offset,
            true,
            tail.map(|head| &head.weight),
        );
        let winners = argmax(&logits, None);
        token_ids = if let Some(head) = tail {
            head.tokens
                .as_ref()
                .map_or_else(|| winners.clone(), |tokens| take(tokens, &winners, 0, None))
        } else if input_len == 1 {
            winners
        } else {
            take(&winners, &ids(&[input_len as u32 - 1]), 0, None)
        };
        cache.advance(input_len);
        if cache.hard_cap_exhausted() {
            return Err("lazy small draft exceeded KV capacity".into());
        }
        snapshots.push(cache.clone());
        predictions.push(token_ids.clone());
        if step == 0
            && let Some((policy, position)) = policy
        {
            let last = take(&logits, &ids(&[input_len as u32 - 1]), 0, None);
            let row = astype(&last, MlxDtype::Float32, None);
            let scores = topk_axis(&row, 2, -1, None);
            let probs = mlx_sys::softmax_precise(&row, -1, None);
            let probability = mlx_sys::max_axis(&probs, -1, false, None);
            try_eval(&[&scores, &probability, &token_ids])?;
            if eos.contains(&token_ids.data_u32()[0]) {
                break;
            }
            let scores = scores.data_f32();
            selected = policy.width(
                (scores[0] - scores[1]).abs(),
                probability.data_f32()[0],
                position,
                width,
            );
        }
        if predictions.len() == selected {
            break;
        }
        input_len = 1;
    }
    let mut ready: Vec<_> = predictions.iter().collect();
    ready.extend(cache.collect_eval_refs());
    try_eval(&ready)?;
    let proposals = predictions
        .iter()
        .map(|token| token.data_u32()[0])
        .take_while(|token| !eos.contains(token))
        .collect();
    Ok((proposals, snapshots))
}

pub(super) fn tokenizer_ids(
    path: &Path,
) -> Result<(serde_json::Value, HashMap<String, u32>), Box<dyn std::error::Error>> {
    #[derive(Deserialize)]
    struct TokenizerIds {
        added_tokens: Vec<Added>,
        model: Vocabulary,
    }
    #[derive(Deserialize)]
    struct Added {
        content: String,
        id: u32,
    }
    #[derive(Deserialize)]
    struct Vocabulary {
        vocab: serde_json::Value,
    }
    let t: TokenizerIds =
        serde_json::from_reader(BufReader::new(File::open(path.join("tokenizer.json"))?))?;
    Ok((
        t.model.vocab,
        t.added_tokens
            .into_iter()
            .map(|item| (item.content, item.id))
            .collect(),
    ))
}

pub(crate) struct ResidentDraft {
    cfg: ModelConfig,
    weights: ModelWeights,
    width: usize,
    policy: Option<WidthModel>,
    readout: Option<DraftReadout>,
}

pub(crate) struct ResidentState {
    cache: MlxKVCache,
    pending: Option<u32>,
    origin: usize,
}

pub(crate) struct ResidentRound {
    pub(crate) proposals: Vec<u32>,
    snapshots: Vec<MlxKVCache>,
}

impl ResidentDraft {
    pub(crate) fn load(
        target: &Path,
        small: &Path,
        target_vocab: usize,
        width: usize,
        policy: Option<&Path>,
        shortlist: Option<&Path>,
        readout_bits: Option<i32>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if !(1..=MAX_RESIDENT_DEPTH).contains(&width) || (policy.is_some() && width > 4) {
            return Err(
                "resident AX Draft width must be between one and eight (four with a policy)".into(),
            );
        }
        let artifacts = NativeModelArtifacts::from_dir(small)?;
        let cfg = ModelConfig::from_manifest(artifacts.manifest());
        if cfg.vocab_size != target_vocab || tokenizer_ids(target)? != tokenizer_ids(small)? {
            return Err("resident AX Draft and target require matching tokenizer IDs".into());
        }
        let weights = crate::weights::load_weights(&artifacts)?;
        if !model_takes_tree(&cfg, &weights) {
            return Err("resident AX Draft requires a dense Qwen drafter".into());
        }
        let readout = match (shortlist, readout_bits) {
            (Some(_), Some(_)) => {
                return Err("resident shortlist and requantization are mutually exclusive".into());
            }
            (Some(path), None) => Some(DraftReadout::load(path, &weights.lm_head, cfg.vocab_size)?),
            (None, Some(bits)) => Some(DraftReadout::requantize(&weights.lm_head, bits)?),
            (None, None) => None,
        };
        Ok(Self {
            cfg,
            weights,
            width,
            policy: policy.map(WidthModel::load).transpose()?,
            readout,
        })
    }

    pub(crate) fn prefill(
        &self,
        prompt: &[u32],
        chunk_size: usize,
    ) -> Result<ResidentState, String> {
        let mut cache = MlxKVCache::new(self.cfg.layer_count);
        let mut rng = Xorshift64::new(0);
        chunked_prefill(
            &self.cfg,
            &self.weights,
            prompt,
            &mut cache,
            chunk_size,
            MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt),
            &mut rng,
        );
        try_eval(&cache.collect_eval_refs())?;
        if cache.seq_len() != prompt.len() || cache.hard_cap_exhausted() {
            return Err("resident AX Draft prefill did not cover the prompt".into());
        }
        Ok(ResidentState {
            cache,
            pending: None,
            origin: prompt.len(),
        })
    }

    pub(crate) fn propose(
        &self,
        state: &ResidentState,
        anchor: u32,
        offset: usize,
        remaining: usize,
        eos: &[u32],
    ) -> Result<ResidentRound, String> {
        if state.cache.seq_len() + usize::from(state.pending.is_some()) != offset {
            return Err("resident AX Draft cache is out of sync with the target".into());
        }
        let mut input = Vec::from_iter(state.pending);
        input.push(anchor);
        let mut staged = state.cache.clone();
        let width = self.width.min(remaining.saturating_sub(1));
        let (proposals, snapshots) = lazy_draft_with_readout(
            (&self.cfg, &self.weights),
            &mut staged,
            &input,
            width,
            eos,
            self.policy.as_ref().map(|p| (p, offset - state.origin)),
            self.readout.as_ref(),
        )?;
        Ok(ResidentRound {
            proposals,
            snapshots,
        })
    }
}

impl ResidentRound {
    pub(crate) fn commit(
        mut self,
        state: &mut ResidentState,
        accepted: usize,
    ) -> Result<(), String> {
        if accepted > self.proposals.len() {
            return Err("resident AX Draft acceptance exceeds proposal count".into());
        }
        let (cache, pending) = if accepted < self.snapshots.len() {
            (self.snapshots.swap_remove(accepted), None)
        } else if let Some(cache) = self.snapshots.pop() {
            (cache, self.proposals.last().copied())
        } else {
            // The last output slot only needs target verification.
            return Ok(());
        };
        try_eval(&cache.collect_eval_refs())?;
        state.cache = cache;
        state.pending = pending;
        Ok(())
    }
}
