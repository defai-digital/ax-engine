//! Separate resident model and request-local cache for verified AX Draft proposals.

use super::resident_width::WidthModel;
use super::*;
use crate::generate::chunked_prefill;
use crate::sampling::{MlxSamplingParams, MlxSamplingRequest, Xorshift64};
use ax_engine_core::NativeModelArtifacts;
use std::fs::File;
use std::io::BufReader;

type Model<'a> = (&'a ModelConfig, &'a ModelWeights);

pub(super) fn lazy_draft(
    (cfg, weights): Model<'_>,
    cache: &mut MlxKVCache,
    input: &[u32],
    width: usize,
    eos: &[u32],
    policy: Option<(&WidthModel, usize)>,
) -> Result<(Vec<u32>, Vec<MlxKVCache>), String> {
    let mut token_ids = ids(input);
    let mut input_len = input.len();
    let mut predictions = Vec::with_capacity(width);
    let mut snapshots = Vec::with_capacity(width);
    let mut selected = width;
    for step in 0..width {
        let offset = cache.seq_len();
        let (logits, _) = forward_all_positions_with_post_norm_ids(
            cfg, weights, &token_ids, input_len, cache, offset, true,
        );
        let winners = argmax(&logits, None);
        token_ids = if input_len == 1 {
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
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if !(1..=suffix::MAX_SUFFIX_DEPTH).contains(&width) {
            return Err("resident AX Draft width must be between one and four".into());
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
        Ok(Self {
            cfg,
            weights,
            width,
            policy: policy.map(WidthModel::load).transpose()?,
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
        let (proposals, snapshots) = lazy_draft(
            (&self.cfg, &self.weights),
            &mut staged,
            &input,
            width,
            eos,
            self.policy.as_ref().map(|p| (p, offset - state.origin)),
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
