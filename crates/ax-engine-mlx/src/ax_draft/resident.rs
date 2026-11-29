//! Separate resident model and request-local cache for verified AX Draft proposals.

use super::resident_adapter::ResidentAdapter;
use super::resident_width::WidthModel;
use super::*;
use crate::generate::{chunked_prefill, chunked_prefill_with_mtp_history};
use crate::model::forward_ids_with_draft_readout;
use crate::model::shared::qw;
use crate::mtp::{mtp_head_forward, mtp_hidden_post_norm, mtp_post_norm_to_logits};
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
        Self::gather(head, &tokens).map_err(Into::into)
    }

    fn gather(head: &QuantizedWeight, tokens: &[u32]) -> Result<Self, String> {
        let tokens = ids(tokens);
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

    fn winner(&self, logits: &MlxArray) -> MlxArray {
        let winner = argmax(logits, None);
        self.tokens
            .as_ref()
            .map_or_else(|| winner.clone(), |tokens| take(tokens, &winner, 0, None))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CandidateVocabulary {
    tokens: Vec<u32>,
    include_prompt_tokens: bool,
    #[serde(default)]
    pad: bool,
}

impl CandidateVocabulary {
    fn rows(&self, prompt: &[u32], vocab: usize) -> Result<Vec<u32>, String> {
        let mut ids = self.tokens.clone();
        if self.include_prompt_tokens {
            if prompt.iter().any(|&t| t as usize >= vocab) {
                return Err("resident vocabulary received an out-of-range prompt token".into());
            }
            ids.extend_from_slice(prompt);
            ids.sort_unstable();
            ids.dedup();
        }
        // Repeating the largest ID preserves the winner and tie order.
        if self.pad {
            let length = ids.len().next_multiple_of(256);
            ids.resize(length, *ids.last().ok_or("empty resident vocabulary")?);
        }
        Ok(ids)
    }
}

#[derive(Clone)]
struct ResidentMtp {
    cache: MlxKVCache,
    last_hidden: MlxArray,
}

impl ResidentMtp {
    fn hidden_range(hidden: &MlxArray, start: usize, end: usize) -> MlxArray {
        slice(
            hidden,
            &[0, start as i32, 0],
            &[1, end as i32, hidden.shape()[2]],
            &[1, 1, 1],
            None,
        )
    }

    fn catch_up(&mut self, (cfg, weights): Model<'_>, tokens: &MlxArray, hidden: &MlxArray) {
        let head = weights.mtp.as_ref().expect("validated resident MTP head");
        for i in 0..hidden.shape()[1] as usize {
            let token = take(tokens, &ids(&[i as u32]), 0, None);
            mtp_head_forward(
                head,
                &self.last_hidden,
                &token,
                weights,
                &mut self.cache,
                cfg,
                None,
            );
            self.last_hidden = Self::hidden_range(hidden, i, i + 1);
        }
    }

    fn predict(
        &mut self,
        (cfg, weights): Model<'_>,
        token: &MlxArray,
        readout: Option<&DraftReadout>,
    ) -> MlxArray {
        let head = weights.mtp.as_ref().expect("validated resident MTP head");
        let hidden = mtp_head_forward(
            head,
            &self.last_hidden,
            token,
            weights,
            &mut self.cache,
            cfg,
            None,
        );
        let normalized = mtp_hidden_post_norm(&hidden, head, cfg);
        let token = match readout {
            Some(readout) => readout.winner(&reshape(
                &qw(&normalized, &readout.weight),
                &[1, readout.weight.weight.shape()[0]],
                None,
            )),
            None => argmax(
                &mtp_post_norm_to_logits(&normalized, head, weights, cfg),
                None,
            ),
        };
        reshape(&token, &[1], None)
    }
}

struct DraftSnapshot {
    cache: MlxKVCache,
    mtp: Option<ResidentMtp>,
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
    let (proposals, snapshots) = lazy_draft_with_readout(
        (cfg, weights),
        cache,
        input,
        width,
        eos,
        policy,
        None,
        None,
        None,
    )?;
    Ok((
        proposals,
        snapshots.into_iter().map(|state| state.cache).collect(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn lazy_draft_with_readout(
    (cfg, weights): Model<'_>,
    cache: &mut MlxKVCache,
    input: &[u32],
    width: usize,
    eos: &[u32],
    policy: Option<(&WidthModel, usize)>,
    readout: Option<&DraftReadout>,
    mut mtp: Option<ResidentMtp>,
    adapter: Option<(&ResidentAdapter, &MlxArray)>,
) -> Result<(Vec<u32>, Vec<DraftSnapshot>), String> {
    let mut token_ids = ids(input);
    let mut input_len = input.len();
    let mut predictions = Vec::with_capacity(width);
    let mut snapshots = Vec::with_capacity(width);
    let mut selected = width;
    for step in 0..width {
        if step == 2
            && let Some(mtp) = &mut mtp
        {
            predictions.push(mtp.predict((cfg, weights), &token_ids, readout));
            break;
        }
        let offset = cache.seq_len();
        let tail = readout.filter(|r| {
            step > 0 || (policy.is_none() && (r.tokens.is_none() || adapter.is_some()))
        });
        let (logits, hidden) = forward_ids_with_draft_readout(
            cfg,
            weights,
            &token_ids,
            input_len,
            cache,
            offset,
            true,
            tail.map(|head| &head.weight),
        );
        if let Some(mtp) = &mut mtp {
            mtp.catch_up((cfg, weights), &token_ids, &hidden);
        }
        token_ids = if let (Some((adapter, context)), Some(head)) = (adapter, tail) {
            let row = ResidentMtp::hidden_range(&hidden, input_len - 1, input_len);
            let row = reshape(&row, &[1, cfg.hidden_size as i32], None);
            head.winner(&qw(&adapter.adjust(&row, context, step), &head.weight))
        } else if let Some(head) = tail {
            head.winner(&logits)
        } else if input_len == 1 {
            argmax(&logits, None)
        } else {
            let winners = argmax(&logits, None);
            take(&winners, &ids(&[input_len as u32 - 1]), 0, None)
        };
        cache.advance(input_len);
        if cache.hard_cap_exhausted() {
            return Err("lazy small draft exceeded KV capacity".into());
        }
        snapshots.push(DraftSnapshot {
            cache: cache.clone(),
            mtp: mtp.clone(),
        });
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
    context_gate: Option<super::resident_gate::ContextGate>,
    cfg: ModelConfig,
    weights: ModelWeights,
    width: usize,
    policy: Option<WidthModel>,
    vocabulary: Option<CandidateVocabulary>,
    readout: Option<DraftReadout>,
    mtp_tail: bool,
    adapter: Option<ResidentAdapter>,
}

pub(crate) struct ResidentState {
    readout: Option<DraftReadout>,
    cache: MlxKVCache,
    mtp: Option<ResidentMtp>,
    pending: Vec<u32>,
    origin: usize,
}

/// Only a positive context-gate decision can construct this prepared state.
pub(crate) struct ContextAdmission(ResidentState);

impl ContextAdmission {
    pub(crate) fn into_state(self) -> ResidentState {
        self.0
    }
}

impl ResidentState {
    // Limit the next backbone catch-up batch during a long run of copies.
    pub(crate) fn can_defer(&self, offset: usize) -> bool {
        self.pending.len() < 32 && self.cache.seq_len() + self.pending.len() == offset
    }

    // The correction or bonus is the next round's anchor.
    pub(crate) fn defer_verified(&mut self, anchor: u32, accepted: &[u32]) {
        self.pending.push(anchor);
        self.pending.extend_from_slice(accepted);
    }
}

pub(crate) struct ResidentRound {
    pub(crate) proposals: Vec<u32>,
    snapshots: Vec<DraftSnapshot>,
}

impl ResidentDraft {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        (target, target_cfg): (&Path, &ModelConfig),
        small: &Path,
        width: usize,
        policy: Option<&Path>,
        shortlist: Option<&Path>,
        readout_bits: Option<i32>,
        mtp_tail: bool,
        adapter_path: Option<&Path>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if !(1..=MAX_RESIDENT_DEPTH).contains(&width) || (policy.is_some() && width > 4) {
            return Err(
                "resident AX Draft width must be between one and eight (four with a policy)".into(),
            );
        }
        if mtp_tail && (width != 3 || policy.is_some() || shortlist.is_some()) {
            return Err(
                "resident MTP tail requires fixed width three without the tail-only shortlist"
                    .into(),
            );
        }
        if adapter_path.is_some() && (width != 3 || policy.is_some() || readout_bits != Some(6)) {
            return Err(
                "resident adapter requires fixed width three and affine 6-bit readout".into(),
            );
        }
        let artifacts = NativeModelArtifacts::from_dir(small)?;
        let cfg = ModelConfig::from_manifest(artifacts.manifest());
        if cfg.vocab_size != target_cfg.vocab_size
            || tokenizer_ids(target)? != tokenizer_ids(small)?
        {
            return Err("resident AX Draft and target require matching tokenizer IDs".into());
        }
        let weights = crate::weights::load_weights(&artifacts)?;
        if !model_takes_tree(&cfg, &weights) {
            return Err("resident AX Draft requires a dense Qwen drafter".into());
        }
        if mtp_tail && weights.mtp.is_none() {
            return Err("resident MTP tail requires a small model with a Qwen MTP head".into());
        }
        let readout = match (shortlist, readout_bits) {
            (Some(_), Some(_)) => {
                return Err("resident shortlist and requantization are mutually exclusive".into());
            }
            (Some(path), None) => Some(DraftReadout::load(path, &weights.lm_head, cfg.vocab_size)?),
            (None, Some(bits)) => Some(DraftReadout::requantize(&weights.lm_head, bits)?),
            (None, None) => None,
        };
        let adapter = adapter_path
            .map(|path| ResidentAdapter::load(path, cfg.hidden_size, target_cfg.hidden_size))
            .transpose()?;
        let vocabulary =
            if let Some(path) = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_VOCABULARY") {
                if adapter.is_none() || !mtp_tail || readout_bits != Some(6) {
                    return Err(
                        "resident prompt vocabulary requires the 6-bit adapter and MTP tail".into(),
                    );
                }
                if readout.as_ref().is_none_or(|head| {
                    head.tokens.is_some() || head.weight.weight.shape()[0] != cfg.vocab_size as i32
                }) {
                    return Err("resident vocabulary requires a full source projection".into());
                }
                let vocabulary: CandidateVocabulary =
                    serde_json::from_reader(BufReader::new(File::open(path)?))?;
                if vocabulary.tokens.len() < 2
                    || vocabulary.tokens.windows(2).any(|pair| pair[0] >= pair[1])
                    || vocabulary
                        .tokens
                        .iter()
                        .any(|&t| t as usize >= cfg.vocab_size)
                {
                    return Err("invalid resident candidate vocabulary".into());
                }
                Some(vocabulary)
            } else {
                None
            };
        Ok(Self {
            cfg,
            weights,
            context_gate: None,
            width,
            policy: policy.map(WidthModel::load).transpose()?,
            readout,
            mtp_tail,
            adapter,
            vocabulary,
        })
    }

    pub(crate) fn with_context_gate(mut self, path: Option<&Path>) -> Result<Self, String> {
        if let Some(path) = path {
            if !self.mtp_tail {
                return Err("resident context gate requires resident MTP prefill".into());
            }
            self.context_gate = Some(super::resident_gate::ContextGate::load(
                path,
                self.cfg.hidden_size,
            )?);
        }
        Ok(self)
    }

    pub(crate) fn route(
        &self,
        gate: &super::resident_gate::ResidentGate,
        prompt: &[u32],
        chunk_size: usize,
        prepared: &mut Option<ContextAdmission>,
    ) -> bool {
        let Some(context_gate) = &self.context_gate else {
            return gate.use_resident(prompt);
        };
        let mut score = gate.score(prompt);
        if !prompt.is_empty() && score < 0.0 {
            // Match normal resident prefill and retain its cache only when admitted.
            let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
            let mut context_score = score;
            let probe = self.prefill_if(prompt, chunk_size, |last_hidden| {
                context_score = context_gate.score(last_hidden)?;
                Ok(context_score >= 0.0)
            });
            match probe {
                Ok(state) => {
                    score = score.max(context_score);
                    *prepared = state.map(ContextAdmission);
                }
                Err(error) => {
                    tracing::warn!(%error, "Resident context gate fell back to direct decode")
                }
            }
        }
        let resident = !prompt.is_empty() && score >= 0.0;
        tracing::info!(target: "ax_engine_mlx::runner", resident, score, context_admitted = prepared.is_some(), "AX Draft prefill route");
        resident
    }

    pub(crate) fn prefill(
        &self,
        prompt: &[u32],
        chunk_size: usize,
    ) -> Result<ResidentState, String> {
        self.prefill_if(prompt, chunk_size, |_| Ok(true))?
            .ok_or_else(|| "unconditional resident prefill declined".into())
    }

    fn prefill_if(
        &self,
        prompt: &[u32],
        chunk_size: usize,
        admit_mtp: impl FnOnce(&MlxArray) -> Result<bool, String>,
    ) -> Result<Option<ResidentState>, String> {
        let mut cache = MlxKVCache::new(self.cfg.layer_count);
        let mut rng = Xorshift64::new(0);
        let sampling = MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt);
        let mtp = if self.mtp_tail {
            let head = self
                .weights
                .mtp
                .as_ref()
                .ok_or("missing resident MTP head")?;
            let (_, hidden, tokens) = chunked_prefill_with_mtp_history(
                &self.cfg,
                &self.weights,
                prompt,
                &mut cache,
                chunk_size,
                sampling,
                &mut rng,
            );
            let count = tokens
                .len()
                .checked_sub(1)
                .ok_or("resident MTP prefill requires a prompt")?;
            let last_hidden = ResidentMtp::hidden_range(&hidden, count, count + 1);
            // Rejected prompts need neither an MTP cache nor a gathered vocabulary.
            if !admit_mtp(&last_hidden)? {
                return Ok(None);
            }
            let offset = prompt.len() - tokens.len();
            let mut mtp_cache = MlxKVCache::new(1);
            mtp_cache.rope_offset = offset;
            if count > 0 {
                crate::mtp::mtp_warmup_cache_kv_batched(
                    head,
                    &ResidentMtp::hidden_range(&hidden, 0, count),
                    &tokens[..count],
                    &self.weights,
                    &mut mtp_cache,
                    &self.cfg,
                    offset,
                );
            }
            Some(ResidentMtp {
                cache: mtp_cache,
                last_hidden,
            })
        } else {
            chunked_prefill(
                &self.cfg,
                &self.weights,
                prompt,
                &mut cache,
                chunk_size,
                sampling,
                &mut rng,
            );
            None
        };
        let mut ready = cache.collect_eval_refs();
        if let Some(mtp) = &mtp {
            ready.extend(mtp.cache.collect_eval_refs());
            ready.push(&mtp.last_hidden);
        }
        try_eval(&ready)?;
        if cache.seq_len() != prompt.len() || cache.hard_cap_exhausted() {
            return Err("resident AX Draft prefill did not cover the prompt".into());
        }
        let readout = self
            .vocabulary
            .as_ref()
            .map(|v| {
                let ids = v.rows(prompt, self.cfg.vocab_size)?;
                let head = self
                    .readout
                    .as_ref()
                    .ok_or("missing 6-bit resident projection")?;
                DraftReadout::gather(&head.weight, &ids)
            })
            .transpose()?;
        Ok(Some(ResidentState {
            readout,
            cache,
            mtp,
            pending: Vec::new(),
            origin: prompt.len(),
        }))
    }

    pub(crate) fn propose(
        &self,
        state: &ResidentState,
        anchor: u32,
        offset: usize,
        remaining: usize,
        eos: &[u32],
        target_history: &MlxArray,
    ) -> Result<ResidentRound, String> {
        if state.cache.seq_len() + state.pending.len() != offset {
            return Err("resident AX Draft cache is out of sync with the target".into());
        }
        let mut input = state.pending.clone();
        input.push(anchor);
        let mut staged = state.cache.clone();
        let width = self.width.min(remaining.saturating_sub(1));
        let context = self
            .adapter
            .as_ref()
            .map(|adapter| adapter.context(target_history));
        let (proposals, snapshots) = lazy_draft_with_readout(
            (&self.cfg, &self.weights),
            &mut staged,
            &input,
            width,
            eos,
            self.policy.as_ref().map(|p| (p, offset - state.origin)),
            state.readout.as_ref().or(self.readout.as_ref()),
            state.mtp.clone(),
            self.adapter.as_ref().zip(context.as_ref()),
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
        if self.snapshots.is_empty() {
            // The last output slot only needs target verification.
            return Ok(());
        }
        // A snapshot owns the last token the backbone actually consumed.
        // An accepted MTP tail can leave two inputs for the next backbone call.
        let consumed = accepted.min(self.snapshots.len() - 1);
        let checkpoint = self.snapshots.swap_remove(consumed);
        let mut ready = checkpoint.cache.collect_eval_refs();
        if let Some(mtp) = &checkpoint.mtp {
            ready.extend(mtp.cache.collect_eval_refs());
            ready.push(&mtp.last_hidden);
        }
        try_eval(&ready)?;
        state.cache = checkpoint.cache;
        state.mtp = checkpoint.mtp;
        state.pending = self.proposals[consumed..accepted].to_vec();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_vocabulary_sorts_prompt_ids_and_preserves_padding_ties() {
        let mut vocabulary = CandidateVocabulary {
            tokens: vec![2, 8],
            include_prompt_tokens: true,
            pad: false,
        };
        assert_eq!(vocabulary.rows(&[8, 5, 1, 5], 10).unwrap(), [1, 2, 5, 8]);
        assert!(vocabulary.rows(&[10], 10).is_err());
        vocabulary.pad = true;
        let rows = vocabulary.rows(&[1], 10).unwrap();
        assert_eq!(rows.len(), 256);
        assert_eq!(rows[..3], [1, 2, 8]);
        assert!(rows[3..].iter().all(|&id| id == 8));
        vocabulary.include_prompt_tokens = false;
        vocabulary.pad = false;
        assert_eq!(vocabulary.rows(&[1], 10).unwrap(), [2, 8]);
    }

    #[test]
    fn candidate_vocabulary_quantized_projection_matches_selected_full_rows() {
        let values: Vec<f32> = (0..32 * 1024)
            .map(|i| ((i * 19 % 113) as f32 - 50.0) / 16.0)
            .collect();
        let half = |x: &MlxArray| astype(x, MlxDtype::Float16, None);
        let dense = half(&reshape(
            &MlxArray::from_f32_slice(&values),
            &[32, 1024],
            None,
        ));
        let [packed, scales, biases]: [MlxArray; 3] = mlx_sys::quantize(
            &dense,
            Some(64),
            Some(6),
            mlx_sys::MlxQuantizationMode::Affine,
            None,
            None,
        )
        .try_into()
        .ok()
        .unwrap();
        let mut head = QuantizedWeight::new(packed, Some(scales), Some(biases));
        head.group_size = 64;
        head.bits = 6;
        for pad in [false, true] {
            let vocabulary = CandidateVocabulary {
                tokens: vec![1, 5, 9, 19, 23, 27, 31],
                include_prompt_tokens: false,
                pad,
            };
            let tokens = vocabulary.rows(&[], 32).unwrap();
            let compact = DraftReadout::gather(&head, &tokens).unwrap();
            for col in [11, 291, 1001] {
                let mut activation = vec![0.0; 1024];
                activation[col] = 1.0;
                let x = half(&reshape(
                    &MlxArray::from_f32_slice(&activation),
                    &[1, 1024],
                    None,
                ));
                let reference = astype(
                    &take(&qw(&x, &head), &ids(&tokens), -1, None),
                    MlxDtype::Float32,
                    None,
                );
                let result = astype(&qw(&x, &compact.weight), MlxDtype::Float32, None);
                let pick = compact.winner(&result);
                let expected_index = argmax(&reference, None);
                try_eval(&[&reference, &result, &pick, &expected_index]).unwrap();
                assert_eq!(reference.data_f32(), result.data_f32());
                assert_eq!(
                    pick.data_u32(),
                    &[tokens[expected_index.data_u32()[0] as usize]]
                );
            }
        }
    }

    #[test]
    fn deferred_copy_queues_anchors_and_only_verified_tokens() {
        let mut state = ResidentState {
            readout: None,
            cache: MlxKVCache::new(1),
            mtp: None,
            pending: vec![8, 9],
            origin: 0,
        };
        assert!(state.can_defer(2));
        assert!(!state.can_defer(3));
        state.defer_verified(10, &[]);
        state.defer_verified(11, &[12, 13]);
        assert_eq!(state.pending, [8, 9, 10, 11, 12, 13]);
        assert!(state.can_defer(6));
        for _ in 0..4 {
            state.defer_verified(14, &[15, 16, 17, 18, 19, 20, 21]);
        }
        assert!(!state.can_defer(38));
    }

    #[test]
    fn mtp_tail_commit_retains_backbone_history_and_queues_unconsumed_tokens() {
        let at = |tokens| {
            let mut cache = MlxKVCache::new(1);
            cache.advance(tokens);
            cache
        };
        let proposals = [10, 11, 12];
        for count in 0..=proposals.len() {
            for accepted in 0..=count {
                let snapshots = (0..2)
                    .map(|consumed| DraftSnapshot {
                        cache: at(21 + consumed),
                        mtp: Some(ResidentMtp {
                            cache: at(20 + consumed),
                            last_hidden: MlxArray::from_f32(consumed as f32),
                        }),
                    })
                    .collect();
                let mut state = ResidentState {
                    readout: None,
                    cache: at(20),
                    mtp: None,
                    pending: Vec::new(),
                    origin: 10,
                };
                ResidentRound {
                    proposals: proposals[..count].to_vec(),
                    snapshots,
                }
                .commit(&mut state, accepted)
                .expect("valid verified prefix");
                let consumed = accepted.min(1);
                assert_eq!(state.pending, proposals[consumed..accepted]);
                assert_eq!(state.cache.seq_len() + state.pending.len(), 21 + accepted);
                let mtp = state.mtp.expect("saved MTP state");
                assert_eq!(mtp.cache.seq_len() + 1, state.cache.seq_len());
                assert_eq!(mtp.last_hidden.data_f32()[0], consumed as f32);
            }
        }
    }

    #[test]
    #[ignore = "requires the resident and target benchmark packs"]
    fn mtp_tail_native_catch_up_after_capped_or_single_token_prefill() {
        let small = std::env::var_os("AX_DRAFT_TEST_SMALL").expect("small pack");
        let target = std::env::var_os("AX_DRAFT_TEST_TARGET").expect("target pack");
        let target_artifacts =
            NativeModelArtifacts::from_dir(Path::new(&target)).expect("target manifest");
        let target_cfg = ModelConfig::from_manifest(target_artifacts.manifest());
        let draft = ResidentDraft::load(
            (Path::new(&target), &target_cfg),
            Path::new(&small),
            3,
            None,
            None,
            Some(6),
            true,
            None,
        )
        .expect("resident MTP pack");
        let cap = crate::fastpath::mtp_warmup_cap();
        assert!(cap > 0, "test requires a finite warmup cap");
        let _exact = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
        for size in [1, cap + 13] {
            let mut state = draft
                .prefill(&vec![755; size], 128)
                .expect("resident prefill");
            assert_eq!(
                state.mtp.as_ref().unwrap().cache.rope_offset,
                size.saturating_sub(cap)
            );
            let mut offset = size;
            for accepted in [3, 0, 2, 1, 3] {
                let candidate = draft
                    .propose(&state, 755, offset, 8, &[], &MlxArray::from_f32(0.0))
                    .expect("three proposals");
                assert_eq!(candidate.proposals.len(), 3);
                candidate
                    .commit(&mut state, accepted)
                    .expect("verified prefix");
                offset += accepted + 1;
                assert_eq!(state.cache.seq_len() + state.pending.len(), offset);
                let mtp = state.mtp.as_ref().expect("saved MTP state");
                assert_eq!(
                    mtp.cache.rope_offset + mtp.cache.seq_len() + 1,
                    state.cache.seq_len()
                );
            }
        }
    }
}
