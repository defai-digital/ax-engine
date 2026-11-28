//! Compare the direct decoder and prefill routes used by AX Draft and serving.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use ax_engine_core::NativeModelArtifacts;
use ax_engine_mlx::{
    generate::{
        DEFAULT_PREFILL_CHUNK, advance_direct_pipeline, chunked_prefill,
        chunked_prefill_with_final_hidden, start_direct_pipeline,
    },
    kv_cache::MlxKVCache,
    model::{ModelConfig, forward_all_positions_with_post_norm_greedy, forward_argmax},
    sampling::{MlxSamplingParams, MlxSamplingRequest, Xorshift64},
    weights::{ModelWeights, load_weights},
};
use mlx_sys::{argmax, try_eval};
use serde::Deserialize;

#[derive(Deserialize)]
struct Prompt {
    id: String,
    input_ids: Vec<u32>,
}

fn decode(
    target: (&ModelConfig, &ModelWeights),
    mut cache: MlxKVCache,
    anchor: u32,
    limit: usize,
    route: &str,
) -> Result<Vec<u32>, String> {
    let (config, weights) = target;
    let mut tokens = vec![anchor];
    if route == "pipeline" {
        let first = start_direct_pipeline(config, weights, anchor, &mut cache);
        try_eval(&[&first])?;
        tokens.push(first.data_u32()[0]);
        let mut pending = start_direct_pipeline(config, weights, tokens[1], &mut cache);
        while tokens.len() + 1 < limit {
            let (token, next) = advance_direct_pipeline(config, weights, &pending, &mut cache);
            tokens.push(token);
            pending = next;
        }
        try_eval(&[&pending])?;
        tokens.push(pending.data_u32()[0]);
        return Ok(tokens);
    }
    while tokens.len() < limit {
        let offset = cache.seq_len();
        let input = &tokens[tokens.len() - 1..];
        let logits = if route == "argmax" {
            forward_argmax(config, weights, input, &mut cache, offset)
        } else {
            forward_all_positions_with_post_norm_greedy(config, weights, input, &mut cache, offset)
                .0
        };
        let next = argmax(&logits, None);
        try_eval(&[&next])?;
        tokens.push(next.data_u32()[0]);
        cache.advance(1);
    }
    Ok(tokens)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let [pack, inputs, output, limit] = args.as_slice() else {
        return Err("usage: ax_draft_reference_matrix PACK PROMPTS OUTPUT MAX_TOKENS".into());
    };
    let limit: usize = limit.to_string_lossy().parse()?;
    if limit < 3 {
        return Err("MAX_TOKENS must be at least three".into());
    }
    let model = NativeModelArtifacts::from_dir(Path::new(pack))?;
    let config = ModelConfig::from_manifest(model.manifest());
    let weights = load_weights(&model)?;
    mlx_sys::enable_compile();
    let mut out = BufWriter::new(File::create_new(output)?);
    for line in BufReader::new(File::open(inputs)?).lines() {
        let prompt: Prompt = serde_json::from_str(&line?)?;
        if prompt.input_ids.is_empty()
            || prompt
                .input_ids
                .iter()
                .any(|&id| id as usize >= config.vocab_size)
        {
            return Err(format!("invalid token IDs for {}", prompt.id).into());
        }
        for with_hidden in [true, false] {
            let mut cache = MlxKVCache::new(config.layer_count);
            let request = MlxSamplingRequest::new(MlxSamplingParams::greedy(), &prompt.input_ids);
            let mut rng = Xorshift64::new(0);
            let anchor = if with_hidden {
                let (anchor, hidden) = chunked_prefill_with_final_hidden(
                    &config,
                    &weights,
                    &prompt.input_ids,
                    &mut cache,
                    DEFAULT_PREFILL_CHUNK,
                    request,
                    &mut rng,
                );
                try_eval(&[&hidden])?;
                anchor
            } else {
                chunked_prefill(
                    &config,
                    &weights,
                    &prompt.input_ids,
                    &mut cache,
                    DEFAULT_PREFILL_CHUNK,
                    request,
                    &mut rng,
                )
            };
            for route in ["probe", "argmax", "pipeline"] {
                let start = Instant::now();
                let tokens = decode((&config, &weights), cache.clone(), anchor, limit, route)?;
                serde_json::to_writer(
                    &mut out,
                    &serde_json::json!({
                        "id": prompt.id, "with_hidden": with_hidden, "decode": route,
                        "tokens": tokens, "decode_seconds": start.elapsed().as_secs_f64(),
                    }),
                )?;
                writeln!(out)?;
                out.flush()?;
            }
        }
    }
    Ok(())
}
