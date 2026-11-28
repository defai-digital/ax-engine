use super::*;
use crate::generate::{DEFAULT_PREFILL_CHUNK, chunked_prefill, chunked_prefill_with_final_hidden};
use crate::model::forward_argmax;
use crate::sampling::{MlxSamplingParams, MlxSamplingRequest, Xorshift64};
use ax_engine_core::NativeModelArtifacts;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

#[path = "resident_width.rs"]
mod resident_width;
use resident_width::WidthModel;

type Model<'a> = (&'a ModelConfig, &'a ModelWeights);
const QWEN_TERMINAL: [u32; 2] = [248044, 248046];

#[derive(Deserialize)]
struct Prompt {
    id: String,
    input_ids: Vec<u32>,
}

#[derive(Default, Serialize)]
struct Stats {
    rounds: usize,
    proposed: usize,
    accepted: usize,
    rechecks: usize,
    draft_steps: usize,
    proposal_us: u128,
    verify_us: u128,
    commit_us: u128,
    target_prefill_us: u128,
    small_prefill_us: u128,
    widths: [usize; 5],
}

fn prefill((cfg, weights): Model<'_>, prompt: &[u32]) -> Result<(MlxKVCache, u32), String> {
    let mut cache = MlxKVCache::new(cfg.layer_count);
    let mut rng = Xorshift64::new(0);
    if std::env::var_os("AX_DRAFT_SMALL_PLAIN_PREFILL").is_some() {
        let anchor = chunked_prefill(
            cfg,
            weights,
            prompt,
            &mut cache,
            DEFAULT_PREFILL_CHUNK,
            MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt),
            &mut rng,
        );
        try_eval(&cache.collect_eval_refs())?;
        return Ok((cache, anchor));
    }
    let (anchor, hidden) = chunked_prefill_with_final_hidden(
        cfg,
        weights,
        prompt,
        &mut cache,
        DEFAULT_PREFILL_CHUNK,
        MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt),
        &mut rng,
    );
    let mut ready = cache.collect_eval_refs();
    ready.push(&hidden);
    try_eval(&ready)?;
    Ok((cache, anchor))
}

fn next_token(
    (cfg, weights): Model<'_>,
    cache: &mut MlxKVCache,
    input: &[u32],
) -> Result<u32, String> {
    let offset = cache.seq_len();
    let logits = forward_argmax(cfg, weights, input, cache, offset);
    let prediction = argmax(&logits, None);
    let mut ready = cache.collect_eval_refs();
    ready.push(&prediction);
    try_eval(&ready)?;
    cache.advance(input.len());
    if cache.hard_cap_exhausted() {
        return Err("small draft probe exceeded KV capacity".into());
    }
    Ok(prediction.data_u32()[0])
}

fn lazy_draft(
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

fn direct(
    target: Model<'_>,
    tokens: &[u32],
    cap: usize,
    eos: &[u32],
) -> Result<(Vec<u32>, u128, u128), String> {
    let prefill_started = Instant::now();
    let (mut cache, mut anchor) = prefill(target, tokens)?;
    let prefill_us = prefill_started.elapsed().as_micros();
    let mut output = vec![anchor];
    let start = Instant::now();
    while output.len() < cap && !eos.contains(&anchor) {
        anchor = next_token(target, &mut cache, &[anchor])?;
        output.push(anchor);
    }
    Ok((output, start.elapsed().as_micros(), prefill_us))
}

fn speculate(
    target: Model<'_>,
    small: Model<'_>,
    verifier: &AxDraft,
    tokens: &[u32],
    cap: usize,
    eos: &[u32],
    max_proposals: usize,
    lazy: bool,
    policy: Option<&WidthModel>,
) -> Result<(Vec<u32>, u128, Stats), String> {
    let target_started = Instant::now();
    let (mut target_cache, mut anchor) = prefill(target, tokens)?;
    let target_prefill_us = target_started.elapsed().as_micros();
    let draft_started = Instant::now();
    let (mut draft_cache, _) = prefill(small, tokens)?;
    let mut pending = None;
    let mut output = vec![anchor];
    let mut stats = Stats {
        target_prefill_us,
        small_prefill_us: draft_started.elapsed().as_micros(),
        ..Stats::default()
    };
    let total = Instant::now();
    while output.len() < cap && !eos.contains(&anchor) {
        if draft_cache.seq_len() + usize::from(pending.is_some()) != target_cache.seq_len() {
            return Err("small draft cache does not share the committed target prefix".into());
        }
        let start = Instant::now();
        let width = max_proposals.min(cap - output.len() - 1);
        let mut small_input = Vec::from_iter(pending.take());
        small_input.push(anchor);
        let (proposals, mut snapshots) = if lazy && width > 0 {
            lazy_draft(
                small,
                &mut draft_cache,
                &small_input,
                width,
                eos,
                policy.map(|p| (p, output.len() - 1)),
            )?
        } else {
            let mut snapshots = Vec::with_capacity(width);
            let mut proposals = Vec::with_capacity(width);
            for _ in 0..width {
                let token = next_token(small, &mut draft_cache, &small_input)?;
                snapshots.push(draft_cache.clone());
                if eos.contains(&token) {
                    break;
                }
                proposals.push(token);
                small_input.clear();
                small_input.push(token);
            }
            (proposals, snapshots)
        };
        stats.draft_steps += snapshots.len();
        stats.proposal_us += start.elapsed().as_micros();
        let verify_start = Instant::now();
        let round = match proposals.len() {
            0 => verifier.singleton(target, &mut target_cache, anchor, false),
            1 => {
                verifier.verify_proposed_pair(target, &mut target_cache, anchor, proposals[0], None)
            }
            _ => verifier.verify_relaxed_suffix(target, &mut target_cache, anchor, &proposals),
        }?;
        stats.verify_us += verify_start.elapsed().as_micros();
        let commit_start = Instant::now();
        if round.tokens.len() != round.accepted + 1 || round.accepted > proposals.len() {
            return Err("invalid target acceptance in small draft probe".into());
        }
        stats.rounds += 1;
        stats.widths[proposals.len()] += 1;
        stats.proposed += proposals.len();
        stats.accepted += round.accepted;
        stats.rechecks += usize::from(round.verify_fallback || round.rechecked_tail);
        output.extend_from_slice(&round.tokens);
        anchor = *round
            .tokens
            .last()
            .ok_or("target verifier produced no token")?;
        if let Some(cache) = snapshots.get_mut(round.accepted) {
            // Snapshot j has consumed the anchor and j draft tokens.
            std::mem::swap(&mut draft_cache, cache);
            if lazy {
                try_eval(&draft_cache.collect_eval_refs())?;
            }
        } else if let Some(&last) = proposals.last() {
            // A fully accepted block leaves one draft token to feed next round.
            pending = Some(last);
        }
        stats.commit_us += commit_start.elapsed().as_micros();
    }
    Ok((output, total.elapsed().as_micros(), stats))
}

fn tokenizer_ids(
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

#[test]
#[ignore = "requires the pinned 27B target, small drafter, AX Draft verifier and MLX"]
fn small_resident_draft_native_decode() -> Result<(), Box<dyn std::error::Error>> {
    let target_path = std::env::var("AX_DRAFT_TEST_TARGET")?;
    let small_path = std::env::var("AX_DRAFT_TEST_SMALL")?;
    let checkpoint = std::env::var("AX_DRAFT_TEST_CHECKPOINT")?;
    let prompts = std::env::var("AX_DRAFT_ORACLE_PROMPTS")?;
    let output = std::env::var("AX_DRAFT_ORACLE_OUTPUT")?;
    let cap = std::env::var("AX_DRAFT_SMALL_MAX_TOKENS").map_or(Ok(128), |s| s.parse::<usize>())?;
    let widths = std::env::var("AX_DRAFT_SMALL_WIDTHS")
        .unwrap_or_else(|_| "1,2,4".into())
        .split(',')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    if cap < 2
        || widths
            .iter()
            .any(|w| !(1..=suffix::MAX_SUFFIX_DEPTH).contains(w))
    {
        return Err("invalid native draft benchmark width or token cap".into());
    }
    let eos: &[u32] = if std::env::var_os("AX_DRAFT_SMALL_IGNORE_EOS").is_some() {
        &[]
    } else {
        &QWEN_TERMINAL
    };
    let lazy = std::env::var_os("AX_DRAFT_SMALL_LAZY").is_some();
    let policy = std::env::var_os("AX_DRAFT_SMALL_WIDTH_MODEL")
        .map(|path| WidthModel::load(Path::new(&path)))
        .transpose()?;
    if policy.is_some() && !lazy {
        return Err("resident width model requires the lazy draft schedule".into());
    }
    let target_path = Path::new(&target_path);
    let small_path = Path::new(&small_path);
    if tokenizer_ids(target_path)? != tokenizer_ids(small_path)? {
        return Err("small drafter and target use different token IDs".into());
    }
    let target_pack = NativeModelArtifacts::from_dir(target_path)?;
    let small_pack = NativeModelArtifacts::from_dir(small_path)?;
    let cfg = ModelConfig::from_manifest(target_pack.manifest());
    let small_cfg = ModelConfig::from_manifest(small_pack.manifest());
    if cfg.vocab_size != small_cfg.vocab_size {
        return Err("small drafter and target have different vocabulary sizes".into());
    }
    let weights = crate::weights::load_weights(&target_pack)?;
    let small_weights = crate::weights::load_weights(&small_pack)?;
    let target = (&cfg, &weights);
    let small = (&small_cfg, &small_weights);
    let _exact = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
    let verifier = AxDraft::load(Path::new(&checkpoint), &cfg)?
        .with_verify_margin(0.125)?
        .with_selective_mxfp4_profile(target, AxDraftMxfp4Projection::BatchedAttentionOutput)?;
    mlx_sys::enable_compile();
    let mut report = BufWriter::new(File::create_new(output)?);
    let mut warm = false;
    for (i, line) in BufReader::new(File::open(prompts)?).lines().enumerate() {
        let prompt: Prompt = serde_json::from_str(&line?)?;
        if prompt.input_ids.is_empty()
            || prompt
                .input_ids
                .iter()
                .any(|&t| t as usize >= cfg.vocab_size)
        {
            return Err("invalid small-draft benchmark prompt".into());
        }
        if !warm {
            direct(target, &prompt.input_ids, cap.min(16), eos)?;
            for &width in &widths {
                speculate(
                    target,
                    small,
                    &verifier,
                    &prompt.input_ids,
                    cap.min(16),
                    eos,
                    width,
                    lazy,
                    policy.as_ref(),
                )?;
            }
            warm = true;
        }
        let (reference, baseline_us, direct_prefill_us) =
            direct(target, &prompt.input_ids, cap, eos)?;
        let mut arms = Vec::new();
        for index in 0..widths.len() {
            let width = widths[(index + i) % widths.len()];
            let (tokens, elapsed_us, stats) = speculate(
                target,
                small,
                &verifier,
                &prompt.input_ids,
                cap,
                eos,
                width,
                lazy,
                policy.as_ref(),
            )?;
            let first_diff = tokens
                .iter()
                .zip(&reference)
                .position(|(a, b)| a != b)
                .or_else(|| {
                    (tokens.len() != reference.len()).then_some(tokens.len().min(reference.len()))
                });
            arms.push(serde_json::json!({
                "width": width, "lazy": lazy, "adaptive": policy.is_some(), "tokens": tokens, "elapsed_us": elapsed_us,
                "stats": stats, "first_different_index": first_diff
            }));
        }
        serde_json::to_writer(
            &mut report,
            &serde_json::json!({
            "id": prompt.id, "direct_tokens": reference, "direct_us": baseline_us,
            "direct_prefill_us": direct_prefill_us, "arms": arms
            }),
        )?;
        report.write_all(b"\n")?;
        report.flush()?;
    }
    if !warm {
        return Err("the native draft benchmark needs at least one prompt".into());
    }
    Ok(())
}
