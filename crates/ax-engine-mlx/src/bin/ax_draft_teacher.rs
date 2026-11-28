//! Record greedy target continuations and the pre-anchor hidden state for AX Draft.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use ax_engine_core::NativeModelArtifacts;
use ax_engine_mlx::{
    ax_draft::{
        AxDraft, AxDraftFeatures, AxDraftMxfp4Projection, AxDraftTiming, audit_cache_delta,
    },
    generate::{DEFAULT_PREFILL_CHUNK, chunked_prefill_with_final_hidden},
    kv_cache::MlxKVCache,
    model::{ModelConfig, forward_all_positions_with_post_norm_greedy},
    ngram_accel::NgramTable,
    sampling::{MlxSamplingParams, MlxSamplingRequest, Xorshift64},
    weights::{ModelWeights, load_weights},
};
use mlx_sys::{MlxArray, MlxDtype, argmax, astype, contiguous, topk_axis, try_eval};
use serde::Deserialize;

#[derive(Deserialize)]
struct Prompt {
    id: String,
    input_ids: Vec<u32>,
}

enum Mode<'a> {
    Capture,
    Direct,
    Draft(&'a Path, i32, Option<f32>),
}

#[derive(Clone, Copy)]
enum ProbeDetails {
    None,
    Profile,
    Audit(Option<usize>),
}

fn prefill(
    target: (&ModelConfig, &ModelWeights),
    prompt: &[u32],
    features: &AxDraftFeatures,
) -> Result<(MlxKVCache, u32, MlxArray), String> {
    let (cfg, weights) = target;
    let mut cache = MlxKVCache::new(cfg.layer_count);
    let mut rng = Xorshift64::new(0);
    let (anchor, hidden) = features.capture_last(prompt.len(), || {
        Ok(chunked_prefill_with_final_hidden(
            cfg,
            weights,
            prompt,
            &mut cache,
            DEFAULT_PREFILL_CHUNK,
            MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt),
            &mut rng,
        ))
    })?;
    Ok((cache, anchor, hidden))
}

fn greedy_step(
    target: (&ModelConfig, &ModelWeights),
    cache: &mut MlxKVCache,
    anchor: u32,
) -> Result<(u32, MlxArray), String> {
    let (cfg, weights) = target;
    let offset = cache.seq_len();
    let (logits, _) =
        forward_all_positions_with_post_norm_greedy(cfg, weights, &[anchor], cache, offset);
    let predicted = argmax(&logits, None);
    try_eval(&[&predicted])?;
    cache.advance(1);
    Ok((predicted.data_u32()[0], logits))
}

fn top_two_margin(logits: &MlxArray) -> Result<f32, String> {
    let top = astype(&topk_axis(logits, 2, -1, None), MlxDtype::Float32, None);
    try_eval(&[&top])?;
    let values = top.data_f32();
    Ok((values[0] - values[1]).abs())
}

#[derive(Clone, Copy)]
enum GdnState {
    Convolution,
    Recurrent,
}

fn audit_first_gdn_state(
    direct: &MlxKVCache,
    speculative: &MlxKVCache,
    layer: usize,
    output_tokens: usize,
    state: GdnState,
) -> Result<Option<serde_json::Value>, String> {
    if direct.seq_len() != speculative.seq_len() {
        return Err("AX Draft GDN audit requires the same committed prefix length".into());
    }
    let cache_tokens = direct.seq_len();
    let left = direct.linear_state(layer);
    let right = speculative.linear_state(layer);
    let states = match state {
        GdnState::Convolution => (left.0, right.0),
        GdnState::Recurrent => (left.1, right.1),
    };
    let (direct, speculative) = match states {
        (None, None) => return Ok(None),
        (Some(direct), Some(speculative)) if direct.shape() == speculative.shape() => {
            (direct, speculative)
        }
        _ => return Err("AX Draft GDN audit found incompatible states".into()),
    };
    let direct = contiguous(&astype(direct, MlxDtype::Float32, None), None);
    let speculative = contiguous(&astype(speculative, MlxDtype::Float32, None), None);
    try_eval(&[&direct, &speculative])?;
    let changed = direct
        .data_f32()
        .iter()
        .zip(speculative.data_f32())
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    Ok((changed > 0).then(|| {
        serde_json::json!({
            "layer": layer,
            "after_output_tokens": output_tokens,
            "cache_tokens": cache_tokens,
            "changed": changed,
            "values": direct.data_f32().len(),
        })
    }))
}

fn audit_round(
    target: (&ModelConfig, &ModelWeights),
    serial: &mut MlxKVCache,
    mut before_verify: MlxKVCache,
    start: usize,
    round_anchor: u32,
    tokens: &[u32],
    pair: Option<(&AxDraft, u32, bool)>,
) -> Result<Option<serde_json::Value>, String> {
    let mut direct_round_start = pair.map(|_| serial.clone());
    let inputs = std::iter::once(round_anchor).chain(tokens.iter().copied());
    for (index, (anchor, &actual)) in inputs.zip(tokens).enumerate() {
        let canonical_prefix = serial.clone();
        let (expected, logits) = greedy_step(target, serial, anchor)?;
        if expected != actual {
            // Reproduce the same prefix with a singleton forward from the actual
            // speculative cache, separating prior state drift from row-width effects.
            for input in std::iter::once(round_anchor)
                .chain(tokens.iter().copied())
                .take(index)
            {
                greedy_step(target, &mut before_verify, input)?;
            }
            let cache_delta = audit_cache_delta(target.0, &canonical_prefix, &before_verify);
            let (from_spec_cache, cached_logits) = greedy_step(target, &mut before_verify, anchor)?;
            let relation = if from_spec_cache == expected {
                "matches_direct"
            } else if from_spec_cache == actual {
                "matches_verifier"
            } else {
                "matches_neither"
            };
            let mut difference = serde_json::json!({
                "position": start + index + 1, "expected": expected, "actual": actual,
                "direct_from_spec_cache": from_spec_cache,
                "first_divergent_row": index,
                "same_prefix_singleton_relation": relation,
                "serial_logit_margin": top_two_margin(&logits)?,
                "spec_cache_logit_margin": top_two_margin(&cached_logits)?,
            });
            match cache_delta {
                Ok(delta) => difference["cache_delta"] = serde_json::json!(delta),
                Err(error) => difference["cache_delta_error"] = serde_json::json!(error),
            }
            if let (Some((draft, proposal, rechecked)), Some(clean)) =
                (pair, direct_round_start.as_mut())
            {
                difference["pair_proposal"] = serde_json::json!(proposal);
                difference["original_pair_rechecked"] = serde_json::json!(rechecked);
                match draft.audit_proposed_pair(target, clean, round_anchor, proposal) {
                    Ok(result) => {
                        difference["pair_from_direct_cache"] = serde_json::json!(result.tokens);
                    }
                    Err(error) => {
                        difference["pair_from_direct_cache_error"] = serde_json::json!(error)
                    }
                }
            }
            return Ok(Some(difference));
        }
    }
    Ok(None)
}

fn probe(
    target: (&ModelConfig, &ModelWeights),
    draft: Option<(&AxDraft, i32, Option<f32>)>,
    prompts: &[Prompt],
    limit: usize,
    output: &Path,
    details: ProbeDetails,
    ngram_confidence: Option<f32>,
) -> Result<(), Box<dyn std::error::Error>> {
    let verify_margin = draft.and_then(|(draft, _, _)| draft.verify_margin());
    let selective_mxfp4 = draft.and_then(|(draft, _, _)| draft.selective_mxfp4_profile());
    let profile = matches!(details, ProbeDetails::Profile);
    let audit = matches!(details, ProbeDetails::Audit(_));
    let final_only = AxDraftFeatures::default();
    let features = draft.map_or(&final_only, |(draft, _, _)| draft.features());
    let mut report = BufWriter::new(File::create_new(output)?);
    for prompt in prompts {
        let prefill_start = Instant::now();
        let (mut cache, anchor, mut hidden) = prefill(target, &prompt.input_ids, features)?;
        try_eval(&[&hidden])?;
        let prefill_time = prefill_start.elapsed();
        let mut tokens = vec![anchor];
        let mut ngram = ngram_confidence.map(|confidence| {
            let mut table = NgramTable::new();
            table.feed(&prompt.input_ids);
            table.feed(&[anchor]);
            (table, confidence)
        });
        let mut verify_fallbacks = 0;
        let mut ngram_rounds = 0;
        let mut ngram_accepts = 0;
        let mut rounds = 0;
        let mut accepted = 0;
        let mut verified_rows = 0;
        let mut timing = AxDraftTiming::default();
        let mut direct_time = Duration::ZERO;
        let mut draft_rounds = 0;
        let mut serial = audit.then(|| cache.clone());
        let gdn_layer = match details {
            ProbeDetails::Audit(Some(layer)) => {
                if cache.linear_state(layer).0.is_none() {
                    return Err(format!("no GDN state captured at layer {layer}").into());
                }
                Some(layer)
            }
            ProbeDetails::Audit(None) => {
                (0..target.0.layer_count).find(|&layer| cache.linear_state(layer).0.is_some())
            }
            _ => None,
        };
        let mut first_gdn_conv_difference = None;
        let mut gdn_conv_checks = 0;
        let mut first_gdn_recurrent_difference = None;
        let mut gdn_recurrent_checks = 0;
        let mut audit_difference = None;
        let start = Instant::now();
        while tokens.len() < limit {
            let anchor = tokens[tokens.len() - 1];
            let remaining = limit - tokens.len();
            let start_index = tokens.len();
            let before_verify = serial.as_ref().map(|_| cache.clone());
            let mut audited_pair = None;
            if let Some((draft, rows, margin)) = draft.filter(|_| remaining > 1) {
                let ngram_proposal = ngram.as_ref().and_then(|(table, confidence)| {
                    table
                        .predict_with_confidence(1, 1, *confidence)
                        .into_iter()
                        .next()
                });
                let round = if let Some(proposal) = ngram_proposal {
                    let round = draft.verify_proposed_pair(
                        target,
                        &mut cache,
                        anchor,
                        proposal,
                        profile.then_some(&mut timing),
                    )?;
                    ngram_rounds += 1;
                    ngram_accepts += round.accepted;
                    round
                } else {
                    draft.decode_round(
                        target,
                        &mut cache,
                        &hidden,
                        anchor,
                        rows,
                        remaining,
                        margin,
                        profile.then_some(&mut timing),
                    )?
                };
                verify_fallbacks += usize::from(round.verify_fallback);
                audited_pair = round
                    .pair_proposal
                    .map(|token| (draft, token, round.verify_fallback));
                tokens.extend(round.tokens);
                hidden = round.next_hidden;
                accepted += round.accepted;
                verified_rows += round.rows;
                draft_rounds += usize::from(round.rows > 1);
            } else {
                let direct_start = profile.then(Instant::now);
                tokens.push(greedy_step(target, &mut cache, anchor)?.0);
                verified_rows += 1;
                if let Some(start) = direct_start {
                    direct_time += start.elapsed();
                }
            }
            if let Some((table, _)) = &mut ngram {
                table.feed(&tokens[start_index..]);
            }
            if let (Some(canonical), Some(before)) = (serial.as_mut(), before_verify) {
                audit_difference = audit_round(
                    target,
                    canonical,
                    before,
                    start_index,
                    anchor,
                    &tokens[start_index..],
                    audited_pair,
                )?;
                if audit_difference.is_some() {
                    // After the first token mismatch the two caches need not
                    // describe the same accepted prefix.
                    serial = None;
                } else if let Some(layer) = gdn_layer {
                    for (state, difference, checks) in [
                        (
                            GdnState::Convolution,
                            &mut first_gdn_conv_difference,
                            &mut gdn_conv_checks,
                        ),
                        (
                            GdnState::Recurrent,
                            &mut first_gdn_recurrent_difference,
                            &mut gdn_recurrent_checks,
                        ),
                    ] {
                        if difference.is_none() {
                            *checks += 1;
                            *difference = audit_first_gdn_state(
                                canonical,
                                &cache,
                                layer,
                                tokens.len(),
                                state,
                            )?;
                        }
                    }
                }
            }
            rounds += 1;
        }
        let mut row = serde_json::json!({
            "id": prompt.id, "tokens": tokens, "rounds": rounds, "accepted": accepted,
            "draft_rounds": draft_rounds, "verify_rows": verified_rows,
            "prefill_seconds": prefill_time.as_secs_f64(),
            "decode_seconds": start.elapsed().as_secs_f64(),
        });
        if profile {
            row["profile"] = serde_json::json!({
                "proposal_seconds": timing.proposal.as_secs_f64(),
                "verify_seconds": timing.verify.as_secs_f64(),
                "commit_seconds": timing.commit.as_secs_f64(),
                "direct_seconds": (direct_time + timing.direct).as_secs_f64(),
            });
        }
        if let Some((_, _, Some(margin))) = draft {
            row["minimum_margin"] = serde_json::json!(margin);
        }
        if let Some(minimum) = verify_margin {
            row["verify_margin"] = serde_json::json!(minimum);
            row["verify_fallbacks"] = serde_json::json!(verify_fallbacks);
        }
        if let Some(profile) = selective_mxfp4 {
            row["selective_mxfp4"] = serde_json::json!(true);
            if profile == AxDraftMxfp4Projection::BatchedAttentionOutput {
                row["selective_mxfp4_stock_output"] = serde_json::json!(true);
            }
        }
        if let Some(confidence) = ngram_confidence {
            row["ngram_rounds"] = serde_json::json!(ngram_rounds);
            row["ngram_accepted"] = serde_json::json!(ngram_accepts);
            if confidence > 0.0 {
                row["ngram_confidence"] = serde_json::json!(confidence);
            }
        }
        if audit {
            row["gdn_audited_layer"] = serde_json::json!(gdn_layer);
            row["first_audit_difference"] = audit_difference.unwrap_or(serde_json::Value::Null);
            row["gdn_conv_checks"] = serde_json::json!(gdn_conv_checks);
            row["first_gdn_conv_difference"] =
                first_gdn_conv_difference.unwrap_or(serde_json::Value::Null);
            row["gdn_recurrent_checks"] = serde_json::json!(gdn_recurrent_checks);
            row["first_gdn_recurrent_difference"] =
                first_gdn_recurrent_difference.unwrap_or(serde_json::Value::Null);
        }
        serde_json::to_writer(&mut report, &row)?;
        report.write_all(b"\n")?;
        report.flush()?;
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = std::env::args_os().skip(1).collect();
    let tap_layers = if args.len() == 6 && args[4] == "--taps" {
        let layers = args[5]
            .to_string_lossy()
            .split(',')
            .map(str::parse)
            .collect::<Result<Vec<usize>, _>>()?;
        args.truncate(4);
        layers
    } else {
        Vec::new()
    };
    let details = if args.len() >= 2 && args[args.len() - 2] == "--audit-layer" {
        let layer = args[args.len() - 1]
            .to_string_lossy()
            .parse()
            .map_err(|_| "--audit-layer requires a nonnegative transformer layer index")?;
        args.truncate(args.len() - 2);
        ProbeDetails::Audit(Some(layer))
    } else {
        match args.last().and_then(|arg| arg.to_str()) {
            Some("--profile") => {
                args.pop();
                ProbeDetails::Profile
            }
            Some("--audit") => {
                args.pop();
                ProbeDetails::Audit(None)
            }
            _ => ProbeDetails::None,
        }
    };
    let selective_mxfp4 = match args.last().and_then(|arg| arg.to_str()) {
        Some("--selective-mxfp4") => Some(AxDraftMxfp4Projection::Selective),
        Some("--selective-mxfp4-stock-output") => {
            Some(AxDraftMxfp4Projection::BatchedAttentionOutput)
        }
        _ => None,
    };
    if selective_mxfp4.is_some() {
        args.pop();
    }
    let verify_margin = if args.len() >= 2 && args[args.len() - 2] == "--verify-margin" {
        let value: f32 = args
            .pop()
            .ok_or("missing verifier margin")?
            .to_string_lossy()
            .parse()?;
        args.pop();
        if !value.is_finite() || value < 0.0 {
            return Err("--verify-margin requires a finite nonnegative value".into());
        }
        Some(value)
    } else {
        None
    };
    let ngram_confidence = if args.last().is_some_and(|arg| arg == "--ngram") {
        args.pop();
        Some(0.0)
    } else if args.len() >= 2 && args[args.len() - 2] == "--ngram-confidence" {
        let value: f32 = args
            .pop()
            .ok_or("missing n-gram confidence")?
            .to_string_lossy()
            .parse()?;
        args.pop();
        if !(0.0..=1.0).contains(&value) {
            return Err("--ngram-confidence requires a finite value in [0, 1]".into());
        }
        Some(value)
    } else {
        None
    };
    let margin = if args.len() == 8 && args[6] == "--min-margin" {
        let margin: f32 = args
            .pop()
            .ok_or("missing minimum margin")?
            .to_string_lossy()
            .parse()?;
        args.pop();
        if !margin.is_finite() || margin < 0.0 {
            return Err("--min-margin requires a finite nonnegative value".into());
        }
        Some(margin)
    } else {
        None
    };
    let (model, prompts, output, max_tokens, mode) = match args.as_slice() {
        [model, prompts, output, max_tokens] => (model, prompts, output, max_tokens, Mode::Capture),
        [model, prompts, output, max_tokens, flag] if flag == "--direct" => {
            (model, prompts, output, max_tokens, Mode::Direct)
        }
        [model, prompts, output, max_tokens, draft, rows] => {
            let rows = rows.to_string_lossy().parse::<i32>()?;
            if !(2..=16).contains(&rows) {
                return Err("TREE_ROWS must be between 2 and 16".into());
            }
            if margin.is_some() && rows != 2 {
                return Err("--min-margin requires a two-row draft probe".into());
            }
            (model, prompts, output, max_tokens, Mode::Draft(Path::new(draft), rows, margin))
        }
        _ => return Err("usage: ax_draft_teacher MODEL_DIR PROMPTS.jsonl OUTPUT MAX_TOKENS [--taps LAYER,LAYER | --direct | DRAFT_DIR TREE_ROWS [--min-margin VALUE] [--ngram | --ngram-confidence VALUE] [--verify-margin VALUE] [--selective-mxfp4 | --selective-mxfp4-stock-output]] [--profile | --audit | --audit-layer INDEX]".into()),
    };
    if selective_mxfp4.is_some() && !matches!(&mode, Mode::Draft(_, 2, _)) {
        return Err(
            "--selective-mxfp4 and --selective-mxfp4-stock-output require a two-row draft probe"
                .into(),
        );
    }
    if verify_margin.is_some() && !matches!(&mode, Mode::Draft(_, 2, _)) {
        return Err("--verify-margin requires a two-row draft probe".into());
    }
    if ngram_confidence.is_some() && !matches!(&mode, Mode::Draft(_, 2, _)) {
        return Err("--ngram and --ngram-confidence require a two-row draft probe".into());
    }
    if matches!(details, ProbeDetails::Profile) && matches!(&mode, Mode::Capture) {
        return Err("--profile requires a decode probe".into());
    }
    if matches!(details, ProbeDetails::Audit(_)) && !matches!(&mode, Mode::Draft(..)) {
        return Err("--audit and --audit-layer require a draft probe".into());
    }
    let max_tokens: usize = max_tokens.to_string_lossy().parse()?;
    if max_tokens < 5 {
        return Err("MAX_TOKENS must cover the anchor and at least four labels".into());
    }
    let prompts = BufReader::new(File::open(prompts)?)
        .lines()
        .map(|line| -> Result<Prompt, Box<dyn std::error::Error>> {
            Ok(serde_json::from_str(&line?)?)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let model = Path::new(model);
    let artifacts = NativeModelArtifacts::from_dir(model)?;
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    if let ProbeDetails::Audit(Some(layer)) = details
        && layer >= cfg.layer_count
    {
        return Err(format!(
            "--audit-layer {layer} is out of range for a target with {} layers",
            cfg.layer_count
        )
        .into());
    }
    let features = AxDraftFeatures::new(tap_layers, &cfg)?;
    if prompts.is_empty()
        || prompts.iter().any(|prompt| {
            prompt.input_ids.is_empty()
                || prompt
                    .input_ids
                    .iter()
                    .any(|&id| id as usize >= cfg.vocab_size)
        })
    {
        return Err("expected nonempty prompts with valid target token IDs".into());
    }
    let weights = load_weights(&artifacts)?;
    if let ProbeDetails::Audit(Some(layer)) = details
        && weights
            .layers
            .get(layer)
            .is_none_or(|layer| layer.linear_attn.is_none())
    {
        return Err(format!("--audit-layer {layer} does not select a GDN layer").into());
    }
    mlx_sys::enable_compile();

    let output = Path::new(output);
    let target = (&cfg, &weights);
    match mode {
        Mode::Capture => {}
        Mode::Direct => {
            return probe(target, None, &prompts, max_tokens, output, details, None);
        }
        Mode::Draft(path, rows, margin) => {
            let draft = AxDraft::load(path, &cfg)?;
            let draft = match verify_margin {
                Some(minimum) => draft.with_verify_margin(minimum)?,
                None => draft,
            };
            let draft = if let Some(profile) = selective_mxfp4 {
                draft.with_selective_mxfp4_profile(target, profile)?
            } else {
                draft
            };
            return probe(
                target,
                Some((&draft, rows, margin)),
                &prompts,
                max_tokens,
                output,
                details,
                ngram_confidence,
            );
        }
    }
    fs::create_dir(output)?;
    let mut states = BufWriter::new(File::create(output.join("states.f32"))?);
    let mut sequences = BufWriter::new(File::create(output.join("sequences.jsonl"))?);
    let mut row = 0usize;
    let feature_size = cfg.hidden_size * (features.layers().len() + 1);
    for prompt in prompts {
        let (mut cache, mut anchor, mut hidden) = prefill(target, &prompt.input_ids, &features)?;
        let mut tokens = Vec::with_capacity(max_tokens);
        for index in 0..max_tokens {
            let state = astype(&hidden, MlxDtype::Float32, None);
            try_eval(&[&state])?;
            let values = state.data_f32();
            if values.len() != feature_size || values.iter().any(|value| !value.is_finite()) {
                return Err(format!("invalid hidden row for {} at {index}", prompt.id).into());
            }
            for value in values {
                states.write_all(&value.to_le_bytes())?;
            }
            tokens.push(anchor);
            if index + 1 < max_tokens {
                let offset = cache.seq_len();
                let (logits, next_hidden) = features.capture(|| {
                    Ok(forward_all_positions_with_post_norm_greedy(
                        &cfg,
                        &weights,
                        &[anchor],
                        &mut cache,
                        offset,
                    ))
                })?;
                cache.advance(1);
                let predicted = argmax(&logits, None);
                try_eval(&[&predicted, &next_hidden])?;
                anchor = predicted.data_u32()[0];
                hidden = next_hidden;
            }
        }
        serde_json::to_writer(
            &mut sequences,
            &serde_json::json!({"id": prompt.id, "row": row, "tokens": tokens}),
        )?;
        sequences.write_all(b"\n")?;
        sequences.flush()?;
        states.flush()?;
        row += max_tokens;
        eprintln!("{}: {max_tokens} teacher tokens", prompt.id);
    }
    fs::write(
        output.join("metadata.json"),
        serde_json::to_vec(&serde_json::json!({
            "version": if features.layers().is_empty() { 1 } else { 2 },
            "hidden_size": feature_size, "rows": row, "tap_layers": features.layers(),
            "vocab_size": cfg.vocab_size,
        }))?,
    )?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("ax_draft_teacher: {error}");
            ExitCode::FAILURE
        }
    }
}
