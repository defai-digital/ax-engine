use super::*;
use crate::generate::{DEFAULT_PREFILL_CHUNK, chunked_prefill_with_final_hidden};
use crate::model::forward_all_positions_with_post_norm_greedy;
use crate::sampling::{MlxSamplingParams, MlxSamplingRequest, Xorshift64};
use ax_engine_core::NativeModelArtifacts;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};

#[derive(Deserialize)]
struct Prompt {
    id: String,
    input_ids: Vec<u32>,
}

fn singleton(
    cfg: &ModelConfig,
    weights: &ModelWeights,
    cache: &mut MlxKVCache,
    token: u32,
) -> Result<u32, String> {
    let offset = cache.seq_len();
    let (logits, _) =
        forward_all_positions_with_post_norm_greedy(cfg, weights, &[token], cache, offset);
    let prediction = argmax(&logits, None);
    let mut ready = cache.collect_eval_refs();
    ready.push(&prediction);
    try_eval(&ready)?;
    cache.advance(1);
    Ok(prediction.data_u32()[0])
}

/// A chain plus one different root child. Put the child first to test row movement.
fn fork(anchor: u32, chain: &[u32], sibling: u32, sibling_first: bool) -> (Vec<u32>, Vec<i32>) {
    let mut tokens = vec![anchor];
    let mut parents = vec![-1];
    if sibling_first {
        tokens.push(sibling);
        parents.push(0);
    }
    let chain_start = tokens.len();
    for (index, &token) in chain.iter().enumerate() {
        tokens.push(token);
        parents.push(if index == 0 {
            0
        } else {
            (chain_start + index - 1) as i32
        });
    }
    if !sibling_first {
        tokens.push(sibling);
        parents.push(0);
    }
    (tokens, parents)
}

#[test]
#[ignore = "requires MLX, pinned Qwen 3.8 27B target and benchmark prompts"]
fn branch_verifier_at_fixed_prefixes() -> Result<(), Box<dyn std::error::Error>> {
    let pack = std::env::var("AX_DRAFT_TEST_TARGET")?;
    let prompts = std::env::var("AX_DRAFT_ORACLE_PROMPTS")?;
    let output = std::env::var("AX_DRAFT_ORACLE_OUTPUT")?;
    let artifacts = NativeModelArtifacts::from_dir(Path::new(&pack))?;
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    let weights = crate::weights::load_weights(&artifacts)?;
    mlx_sys::enable_compile();
    let mut report = BufWriter::new(File::create_new(output)?);
    for line in BufReader::new(File::open(prompts)?).lines() {
        let prompt: Prompt = serde_json::from_str(&line?)?;
        let mut canonical = MlxKVCache::new(cfg.layer_count);
        let (mut anchor, _) = chunked_prefill_with_final_hidden(
            &cfg,
            &weights,
            &prompt.input_ids,
            &mut canonical,
            DEFAULT_PREFILL_CHUNK,
            MlxSamplingRequest::new(MlxSamplingParams::greedy(), &prompt.input_ids),
            &mut Xorshift64::new(0),
        );
        for sample in 0..=8 {
            let mut next = canonical.clone();
            let mut expected = Vec::new();
            let mut token = anchor;
            for _ in 0..5 {
                token = singleton(&cfg, &weights, &mut next, token)?;
                expected.push(token);
            }
            for depth in 1..=3 {
                for accept in 0..=depth {
                    for sibling_first in [false, true] {
                        let mut chain = expected[..depth].to_vec();
                        let sibling = (expected[0] + 2) % cfg.vocab_size as u32;
                        if accept < depth {
                            chain[accept] = (chain[accept] + 1) % cfg.vocab_size as u32;
                        }
                        let (tokens, parents) = fork(anchor, &chain, sibling, sibling_first);
                        let offset = canonical.seq_len();
                        let mut cache = canonical.clone();
                        cache.begin_linear_prefix_capture(1);
                        let start = Instant::now();
                        let tree = TreeLayout::from_parents(&tokens, &parents);
                        let _verify = crate::fastpath::scoped_qwen_linear_mtp_target_verify(true);
                        let _qmm =
                            crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(true);
                        let forward =
                            forward_tree_verify(&cfg, &weights, &tree, &mut cache, offset)
                                .ok_or("target refused the fork")?;
                        cache.advance(tokens.len());
                        let predictions = argmax(&forward.logits, None);
                        try_eval(&[&predictions])?;
                        let walk = accepted_path(&tokens, &parents, predictions.data_u32())
                            .ok_or("invalid fork verifier outputs")?;
                        if !commit_tree_path(
                            &cfg, &weights, &canonical, &mut cache, &forward, offset, &walk.path,
                        ) {
                            return Err("branch probe could not commit the selected path".into());
                        }
                        try_eval(&cache.collect_eval_refs())?;
                        cache.clear_linear_prefix_checkpoint();
                        let elapsed = start.elapsed();
                        let next_token = singleton(
                            &cfg,
                            &weights,
                            &mut cache,
                            walk.tokens[walk.tokens.len() - 1],
                        )?;
                        let stable = walk.tokens == expected[..=accept]
                            && next_token == expected[accept + 1];
                        if sample > 0 {
                            serde_json::to_writer(
                                &mut report,
                                &serde_json::json!({
                                    "id": prompt.id, "sample": sample, "rows": tokens.len(),
                                    "accepted_prefix": accept, "sibling_first": sibling_first,
                                    "matches_singleton_and_next": stable, "microseconds": elapsed.as_micros(),
                                }),
                            )?;
                            report.write_all(b"\n")?;
                        }
                    }
                }
            }
            report.flush()?;
            canonical = next;
            anchor = expected[4];
        }
    }
    Ok(())
}
