//! Record greedy target continuations and the pre-anchor hidden state for AX Draft.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use ax_engine_core::NativeModelArtifacts;
use ax_engine_mlx::{
    ax_draft::{
        AX_DRAFT_MAX_NGRAM_DEPTH, AxDraft, AxDraftCacheComponent, AxDraftFeatures,
        AxDraftMxfp4Projection, AxDraftTiming, audit_cache_delta, audit_mix_cache,
    },
    generate::{DEFAULT_PREFILL_CHUNK, chunked_prefill_with_final_hidden},
    kv_cache::MlxKVCache,
    model::{ModelConfig, forward_all_positions_with_post_norm_greedy},
    ngram_accel::NgramTable,
    sampling::{MlxSamplingParams, MlxSamplingRequest, Xorshift64},
    weights::{ModelWeights, load_weights},
};
use mlx_sys::{MlxArray, MlxDtype, argmax, astype, contiguous, take, topk_axis, try_eval};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Prompt {
    id: String,
    input_ids: Vec<u32>,
}

#[derive(Deserialize)]
struct TeacherShortlist {
    target_vocab_size: usize,
    vocabulary: Vec<u32>,
}

enum Mode<'a> {
    Capture,
    Direct,
    ProfileExits,
    Draft(&'a Path, i32, Option<f32>),
}

#[derive(Clone, Copy)]
enum ProbeDetails {
    None,
    Profile,
    TraceRounds,
    Audit(Option<usize>),
    AuditCacheMix,
}

#[derive(Clone, Copy)]
struct NgramProbe {
    confidence: f32,
    depth: usize,
}

#[derive(Serialize)]
struct RoundTrace {
    first_output_index: usize,
    source: &'static str,
    forward_rows: usize,
    accepted: usize,
    emitted: usize,
    singleton_recheck: bool,
    rechecked_tail: bool,
    elapsed_us: u128,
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

fn profile_exits(
    target: (&ModelConfig, &ModelWeights),
    prompts: &[Prompt],
    layers: &[usize],
    max_tokens: usize,
    output: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut report = BufWriter::new(File::create(output)?);
    for prompt in prompts {
        let mut canonical = Vec::new();
        let mut control = Vec::new();
        let (mut cache, mut anchor, hidden) =
            prefill(target, &prompt.input_ids, &AxDraftFeatures::default())?;
        try_eval(&[&hidden])?;
        let first_anchor = anchor;
        for _ in 1..max_tokens {
            let start = Instant::now();
            (anchor, _) = greedy_step(target, &mut cache, anchor)?;
            control.push(start.elapsed().as_micros());
            canonical.push(anchor);
        }
        let mut splits = Vec::new();
        for &layer in layers {
            let tap = AxDraftFeatures::new(vec![layer], target.0)?;
            let (mut cache, mut anchor, hidden) =
                prefill(target, &prompt.input_ids, &AxDraftFeatures::default())?;
            try_eval(&[&hidden])?;
            if anchor != first_anchor {
                return Err(
                    format!("repeated prefill changed the anchor for {}", prompt.id).into(),
                );
            }
            let mut rows = Vec::new();
            for (index, &expected) in canonical.iter().enumerate() {
                let offset = cache.seq_len();
                let start = Instant::now();
                let (predicted, early) = tap.capture_single(|| {
                    let (logits, _) = forward_all_positions_with_post_norm_greedy(
                        target.0,
                        target.1,
                        &[anchor],
                        &mut cache,
                        offset,
                    );
                    argmax(&logits, None)
                })?;
                let built = Instant::now();
                try_eval(&[&early])?;
                let prefix = Instant::now();
                try_eval(&[&predicted])?;
                let end = Instant::now();
                anchor = predicted.data_u32()[0];
                if anchor != expected {
                    return Err(format!(
                        "synchronized exit changed {} at token {}",
                        prompt.id,
                        index + 1
                    )
                    .into());
                }
                cache.advance(1);
                rows.push(serde_json::json!({
                    "build_us": (built - start).as_micros(),
                    "prefix_eval_us": (prefix - built).as_micros(),
                    "tail_eval_us": (end - prefix).as_micros(),
                }));
            }
            splits.push(serde_json::json!({"depth": layer + 1, "rows": rows}));
        }
        serde_json::to_writer(
            &mut report,
            &serde_json::json!({
                "id": prompt.id, "direct_us": control, "splits": splits,
            }),
        )?;
        report.write_all(b"\n")?;
        report.flush()?;
    }
    Ok(())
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

fn audit_cache_interventions(
    target: (&ModelConfig, &ModelWeights),
    canonical: &MlxKVCache,
    speculative: &MlxKVCache,
    anchor: u32,
) -> Result<serde_json::Value, String> {
    use AxDraftCacheComponent::{All, Attention, Convolution, Gdn, Recurrent};

    let end = target.0.layer_count;
    let mid = end / 2;
    let mut result = serde_json::Map::new();
    for (name, layers, component) in [
        ("attention", 0..end, Attention),
        ("convolution", 0..end, Convolution),
        ("recurrent", 0..end, Recurrent),
        ("gdn", 0..end, Gdn),
        ("early_layers", 0..mid, All),
        ("late_layers", mid..end, All),
        ("early_convolution", 0..mid, Convolution),
        ("late_convolution", mid..end, Convolution),
        ("first_quarter_convolution", 0..end / 4, Convolution),
        ("second_quarter_convolution", end / 4..mid, Convolution),
        ("third_quarter_convolution", mid..mid + end / 4, Convolution),
        ("last_quarter_convolution", mid + end / 4..end, Convolution),
        ("all_layers", 0..end, All),
    ] {
        let mut clean =
            audit_mix_cache(target.0, canonical, speculative, layers.clone(), component)?;
        let mut drifted = audit_mix_cache(target.0, speculative, canonical, layers, component)?;
        let (from_speculative, clean_logits) = greedy_step(target, &mut clean, anchor)?;
        let (from_direct, drifted_logits) = greedy_step(target, &mut drifted, anchor)?;
        result.insert(
            name.into(),
            serde_json::json!({
                "speculative_donor_token": from_speculative,
                "direct_donor_token": from_direct,
                "speculative_donor_margin": top_two_margin(&clean_logits)?,
                "direct_donor_margin": top_two_margin(&drifted_logits)?,
            }),
        );
    }
    Ok(serde_json::Value::Object(result))
}

struct AuditedRound<'a> {
    start: usize,
    anchor: u32,
    tokens: &'a [u32],
    pair: Option<(&'a AxDraft, u32, bool)>,
}

fn audit_round(
    target: (&ModelConfig, &ModelWeights),
    serial: &mut MlxKVCache,
    mut before_verify: MlxKVCache,
    AuditedRound {
        start,
        anchor: round_anchor,
        tokens,
        pair,
    }: AuditedRound<'_>,
    mix_cache: bool,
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
            let (from_spec_cache, cached_logits) =
                greedy_step(target, &mut before_verify.clone(), anchor)?;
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
            if mix_cache {
                // Earlier emitted IDs matched the shadow. At row zero both
                // caches are the real round-start states for that token prefix.
                if index != 0 {
                    difference["cache_interventions_skipped"] =
                        serde_json::json!("later row requires a reconstructed speculative prefix");
                } else if from_spec_cache == expected {
                    difference["cache_interventions_skipped"] =
                        serde_json::json!("singleton agrees on both original caches");
                } else {
                    difference["cache_interventions"] = audit_cache_interventions(
                        target,
                        &canonical_prefix,
                        &before_verify,
                        anchor,
                    )?;
                }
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
    ngram_probe: Option<NgramProbe>,
) -> Result<(), Box<dyn std::error::Error>> {
    let verify_margin = draft.and_then(|(draft, _, _)| draft.verify_margin());
    let selective_mxfp4 = draft.and_then(|(draft, _, _)| draft.selective_mxfp4_profile());
    let profile = matches!(details, ProbeDetails::Profile);
    let trace_rounds = matches!(details, ProbeDetails::TraceRounds);
    let mix_cache = matches!(details, ProbeDetails::AuditCacheMix);
    let audit = mix_cache || matches!(details, ProbeDetails::Audit(_));
    let final_only = AxDraftFeatures::default();
    let features = draft.map_or(&final_only, |(draft, _, _)| draft.features());
    let mut report = BufWriter::new(File::create_new(output)?);
    for prompt in prompts {
        let prefill_start = Instant::now();
        let (mut cache, anchor, mut hidden) = prefill(target, &prompt.input_ids, features)?;
        try_eval(&[&hidden])?;
        let prefill_time = prefill_start.elapsed();
        let mut tokens = vec![anchor];
        let mut ngram = ngram_probe.map(|policy| {
            let mut table = NgramTable::new();
            table.feed(&prompt.input_ids);
            table.feed(&[anchor]);
            (table, policy)
        });
        let mut verify_fallbacks = 0;
        let mut pair_tail_rechecks = 0;
        let mut ngram_rounds = 0;
        let mut ngram_accepts = 0;
        let mut ngram_proposals = 0;
        let mut ngram_multi_rounds = 0;
        let mut ngram_partial_prefix_rounds = 0;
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
            ProbeDetails::Audit(None) | ProbeDetails::AuditCacheMix => {
                (0..target.0.layer_count).find(|&layer| cache.linear_state(layer).0.is_some())
            }
            _ => None,
        };
        let mut first_gdn_conv_difference = None;
        let mut gdn_conv_checks = 0;
        let mut first_gdn_recurrent_difference = None;
        let mut gdn_recurrent_checks = 0;
        let mut audit_difference = None;
        let mut traces = Vec::new();
        let start = Instant::now();
        while tokens.len() < limit {
            let anchor = tokens[tokens.len() - 1];
            let remaining = limit - tokens.len();
            let start_index = tokens.len();
            let round_start = trace_rounds.then(Instant::now);
            let before_verify = serial.as_ref().map(|_| cache.clone());
            let mut audited_pair = None;
            let source;
            let (forward_rows, accepted_this_round, singleton_recheck, rechecked_tail);
            if let Some((draft, rows, margin)) = draft.filter(|_| remaining > 1) {
                let ngram_proposals_this_round =
                    ngram.as_ref().map_or_else(Vec::new, |(table, policy)| {
                        table.predict_with_confidence(
                            policy.depth.min(remaining - 1),
                            1,
                            policy.confidence,
                        )
                    });
                let round = if !ngram_proposals_this_round.is_empty() {
                    source = "ngram";
                    let round = draft.verify_ngram(
                        target,
                        &mut cache,
                        anchor,
                        &ngram_proposals_this_round,
                        profile.then_some(&mut timing),
                    )?;
                    ngram_rounds += 1;
                    ngram_accepts += round.accepted;
                    let proposed = ngram_proposals_this_round.len();
                    ngram_proposals += proposed;
                    ngram_multi_rounds += usize::from(proposed > 1);
                    ngram_partial_prefix_rounds +=
                        usize::from(round.accepted > 0 && round.accepted < proposed);
                    round
                } else {
                    let round = draft.decode_round(
                        target,
                        &mut cache,
                        &hidden,
                        anchor,
                        rows,
                        remaining,
                        margin,
                        profile.then_some(&mut timing),
                    )?;
                    source = if round.rows == 1 {
                        "draft_abstained"
                    } else {
                        "draft"
                    };
                    round
                };
                (
                    forward_rows,
                    accepted_this_round,
                    singleton_recheck,
                    rechecked_tail,
                ) = (
                    round.rows,
                    round.accepted,
                    round.verify_fallback,
                    round.rechecked_tail,
                );
                verify_fallbacks += usize::from(round.verify_fallback);
                pair_tail_rechecks += usize::from(round.rechecked_tail);
                audited_pair = round
                    .pair_proposal
                    .map(|token| (draft, token, round.verify_fallback));
                tokens.extend(round.tokens);
                hidden = round.next_hidden;
                accepted += round.accepted;
                verified_rows += round.rows;
                draft_rounds += usize::from(round.rows > 1);
            } else {
                source = if draft.is_some() {
                    "draft_terminal"
                } else {
                    "direct"
                };
                (
                    forward_rows,
                    accepted_this_round,
                    singleton_recheck,
                    rechecked_tail,
                ) = (1, 0, false, false);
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
            if let Some(started) = round_start {
                traces.push(RoundTrace {
                    first_output_index: start_index,
                    source,
                    forward_rows,
                    accepted: accepted_this_round,
                    emitted: tokens.len() - start_index,
                    singleton_recheck,
                    rechecked_tail,
                    elapsed_us: started.elapsed().as_micros(),
                });
            }
            if let (Some(canonical), Some(before)) = (serial.as_mut(), before_verify) {
                audit_difference = audit_round(
                    target,
                    canonical,
                    before,
                    AuditedRound {
                        start: start_index,
                        anchor,
                        tokens: &tokens[start_index..],
                        pair: audited_pair,
                    },
                    mix_cache,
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
        if trace_rounds {
            row["round_trace"] = serde_json::to_value(traces)?;
        }
        if let Some((_, _, Some(margin))) = draft {
            row["minimum_margin"] = serde_json::json!(margin);
        }
        if let Some(minimum) = verify_margin {
            row["verify_margin"] = serde_json::json!(minimum);
            row["verify_fallbacks"] = serde_json::json!(verify_fallbacks);
        }
        if pair_tail_rechecks > 0 {
            row["pair_tail_rechecks"] = serde_json::json!(pair_tail_rechecks);
        }
        if let Some(profile) = selective_mxfp4 {
            row["selective_mxfp4"] = serde_json::json!(true);
            if profile != AxDraftMxfp4Projection::Selective {
                row["selective_mxfp4_stock_output"] = serde_json::json!(true);
            }
            if let AxDraftMxfp4Projection::InvariantGdnInput { first_layer } = profile {
                row["invariant_gdn_input_from_layer"] = serde_json::json!(first_layer);
                if let Some((draft, _, _)) = draft {
                    let [qkvz, qkvz_ba] = draft.invariant_gdn_input_graphs();
                    row["invariant_gdn_input_graphs"] =
                        serde_json::json!({"qkvz": qkvz, "qkvz_ba": qkvz_ba});
                }
            }
        }
        if let Some(policy) = ngram_probe {
            row["ngram_rounds"] = serde_json::json!(ngram_rounds);
            row["ngram_accepted"] = serde_json::json!(ngram_accepts);
            if policy.confidence > 0.0 {
                row["ngram_confidence"] = serde_json::json!(policy.confidence);
            }
            if policy.depth > 1 {
                row["ngram_depth"] = serde_json::json!(policy.depth);
                row["ngram_proposed"] = serde_json::json!(ngram_proposals);
                row["ngram_multi_rounds"] = serde_json::json!(ngram_multi_rounds);
                row["ngram_partial_prefix_rounds"] = serde_json::json!(ngram_partial_prefix_rounds);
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
    let mut shortlist_config = None;
    let mut tap_layers = Vec::new();
    while args.len() >= 6 {
        let index = args.len() - 2;
        match args[index].to_str() {
            Some("--shortlist-logits") if shortlist_config.is_none() => {
                let file = File::open(&args[index + 1])?;
                shortlist_config = Some(serde_json::from_reader::<_, TeacherShortlist>(file)?);
            }
            Some("--taps") if tap_layers.is_empty() => {
                tap_layers = args[index + 1]
                    .to_string_lossy()
                    .split(',')
                    .map(str::parse)
                    .collect::<Result<Vec<usize>, _>>()?;
            }
            Some("--shortlist-logits" | "--taps") => {
                return Err("duplicate teacher capture option".into());
            }
            _ => break,
        }
        args.truncate(index);
    }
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
            Some("--trace-rounds") => {
                args.pop();
                ProbeDetails::TraceRounds
            }
            Some("--audit") => {
                args.pop();
                ProbeDetails::Audit(None)
            }
            Some("--audit-cache-mix") => {
                args.pop();
                ProbeDetails::AuditCacheMix
            }
            _ => ProbeDetails::None,
        }
    };
    let recheck_pair_tail = args.last().is_some_and(|arg| arg == "--recheck-pair-tail");
    if recheck_pair_tail {
        args.pop();
    }
    let selective_mxfp4 = if args.len() >= 2 && args[args.len() - 2] == "--invariant-gdn-input-from"
    {
        let first_layer = args[args.len() - 1]
            .to_string_lossy()
            .parse()
            .map_err(|_| "--invariant-gdn-input-from requires a nonnegative layer index")?;
        args.truncate(args.len() - 2);
        Some(AxDraftMxfp4Projection::InvariantGdnInput { first_layer })
    } else {
        let profile = match args.last().and_then(|arg| arg.to_str()) {
            Some("--selective-mxfp4") => Some(AxDraftMxfp4Projection::Selective),
            Some("--selective-mxfp4-stock-output") => {
                Some(AxDraftMxfp4Projection::BatchedAttentionOutput)
            }
            _ => None,
        };
        if profile.is_some() {
            args.pop();
        }
        profile
    };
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
    let ngram_depth = if args.len() >= 2 && args[args.len() - 2] == "--ngram-depth" {
        let depth = args[args.len() - 1]
            .to_string_lossy()
            .parse::<usize>()
            .ok()
            .filter(|depth| (1..=AX_DRAFT_MAX_NGRAM_DEPTH).contains(depth))
            .ok_or_else(|| {
                format!("--ngram-depth must be between 1 and {AX_DRAFT_MAX_NGRAM_DEPTH}")
            })?;
        args.truncate(args.len() - 2);
        Some(depth)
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
        [model, prompts, output, max_tokens, flag] if flag == "--profile-exits" => {
            (model, prompts, output, max_tokens, Mode::ProfileExits)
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
        _ => return Err("usage: ax_draft_teacher MODEL_DIR PROMPTS.jsonl OUTPUT MAX_TOKENS [--taps LAYER,LAYER | --shortlist-logits CONFIG.json | --profile-exits --taps LAYER,LAYER | --direct | DRAFT_DIR TREE_ROWS [--min-margin VALUE] [--ngram | --ngram-confidence VALUE] [--ngram-depth TOKENS] [--verify-margin VALUE] [--selective-mxfp4 | --selective-mxfp4-stock-output | --invariant-gdn-input-from INDEX] [--recheck-pair-tail]] [--profile | --trace-rounds | --audit | --audit-layer INDEX | --audit-cache-mix]".into()),
    };
    if matches!(&mode, Mode::ProfileExits) {
        if tap_layers.is_empty()
            || shortlist_config.is_some()
            || !matches!(details, ProbeDetails::None)
        {
            return Err(
                "--profile-exits requires --taps and no additional capture or probe options".into(),
            );
        }
    } else if (!tap_layers.is_empty() || shortlist_config.is_some())
        && !matches!(&mode, Mode::Capture)
    {
        return Err("--taps and --shortlist-logits require teacher capture mode".into());
    }
    if selective_mxfp4.is_some() && !matches!(&mode, Mode::Draft(_, 2, _)) {
        return Err("selective MXFP4 projection profiles require a two-row draft probe".into());
    }
    if verify_margin.is_some() && !matches!(&mode, Mode::Draft(_, 2, _)) {
        return Err("--verify-margin requires a two-row draft probe".into());
    }
    if recheck_pair_tail && (verify_margin.is_none() || selective_mxfp4.is_none()) {
        return Err(
            "--recheck-pair-tail requires a selective two-row verifier and --verify-margin".into(),
        );
    }
    if ngram_confidence.is_some() && !matches!(&mode, Mode::Draft(_, 2, _)) {
        return Err("--ngram and --ngram-confidence require a two-row draft probe".into());
    }
    if ngram_depth.is_some() && ngram_confidence.is_none() {
        return Err("--ngram-depth requires --ngram or --ngram-confidence".into());
    }
    let ngram_probe = ngram_confidence.map(|confidence| NgramProbe {
        confidence,
        depth: ngram_depth.unwrap_or(1),
    });
    if matches!(details, ProbeDetails::Profile) && matches!(&mode, Mode::Capture) {
        return Err("--profile requires a decode probe".into());
    }
    if matches!(details, ProbeDetails::TraceRounds)
        && (!matches!(&mode, Mode::Draft(_, 2, _) | Mode::Direct)
            || ngram_probe.is_some_and(|policy| policy.depth != 1))
    {
        return Err("--trace-rounds requires a direct or one-proposal draft probe".into());
    }
    if matches!(details, ProbeDetails::Audit(_)) && !matches!(&mode, Mode::Draft(..)) {
        return Err("--audit and --audit-layer require a draft probe".into());
    }
    if matches!(details, ProbeDetails::AuditCacheMix) && !matches!(&mode, Mode::Draft(_, 2, _)) {
        return Err("--audit-cache-mix requires a two-row draft probe".into());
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
    let shortlist_ids = if let Some(shortlist) = &shortlist_config {
        let tokens = &shortlist.vocabulary;
        if shortlist.target_vocab_size != cfg.vocab_size
            || tokens.len() < 2
            || tokens.iter().any(|&token| token as usize >= cfg.vocab_size)
            || tokens
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != tokens.len()
        {
            return Err("invalid teacher shortlist for target vocabulary".into());
        }
        Some(MlxArray::from_raw_data(
            tokens.as_ptr().cast(),
            std::mem::size_of_val(tokens.as_slice()),
            &[tokens.len() as i32],
            MlxDtype::Uint32,
        ))
    } else {
        None
    };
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
        Mode::ProfileExits => {
            return profile_exits(target, &prompts, features.layers(), max_tokens, output);
        }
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
            let draft = if recheck_pair_tail {
                draft.with_pair_tail_recheck()?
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
                ngram_probe,
            );
        }
    }
    fs::create_dir(output)?;
    let mut states = BufWriter::new(File::create(output.join("states.f32"))?);
    let mut sequences = BufWriter::new(File::create(output.join("sequences.jsonl"))?);
    let mut shortlist_file = shortlist_ids
        .as_ref()
        .map(|_| File::create(output.join("shortlist-next.f32")).map(BufWriter::new))
        .transpose()?;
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
                if let Some((ids, writer)) = shortlist_ids.as_ref().zip(shortlist_file.as_mut()) {
                    // Row index predicts the token after this row's anchor.
                    let scores = contiguous(
                        &astype(&take(&logits, ids, -1, None), MlxDtype::Float32, None),
                        None,
                    );
                    try_eval(&[&predicted, &next_hidden, &scores])?;
                    let values = scores.data_f32();
                    if values.len() != ids.shape()[0] as usize
                        || values.iter().any(|score| !score.is_finite())
                    {
                        return Err(format!(
                            "invalid shortlist logits for {} at {index}",
                            prompt.id
                        )
                        .into());
                    }
                    for score in values {
                        writer.write_all(&score.to_le_bytes())?;
                    }
                } else {
                    try_eval(&[&predicted, &next_hidden])?;
                }
                anchor = predicted.data_u32()[0];
                hidden = next_hidden;
            } else if let Some((ids, writer)) = shortlist_ids.as_ref().zip(shortlist_file.as_mut())
            {
                // Keep alignment with states.f32; this row has no successor.
                for _ in 0..ids.shape()[0] {
                    writer.write_all(&f32::NAN.to_le_bytes())?;
                }
            }
        }
        serde_json::to_writer(
            &mut sequences,
            &serde_json::json!({"id": prompt.id, "row": row, "tokens": tokens}),
        )?;
        sequences.write_all(b"\n")?;
        sequences.flush()?;
        states.flush()?;
        if let Some(writer) = &mut shortlist_file {
            writer.flush()?;
        }
        row += max_tokens;
        eprintln!("{}: {max_tokens} teacher tokens", prompt.id);
    }
    let mut metadata = serde_json::json!({
        "version": if features.layers().is_empty() { 1 } else { 2 },
        "hidden_size": feature_size, "rows": row, "tap_layers": features.layers(),
        "vocab_size": cfg.vocab_size,
    });
    if let Some(shortlist) = shortlist_config {
        metadata["shortlist_next_vocabulary"] = serde_json::json!(shortlist.vocabulary);
    }
    fs::write(output.join("metadata.json"), serde_json::to_vec(&metadata)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the pinned Qwen 3.8 27B MXFP4 pack, AX Draft checkpoint and Metal"]
    fn oracle_verifier_width_at_fixed_prefixes() -> Result<(), Box<dyn std::error::Error>> {
        use ax_engine_mlx::model::{
            take_linear_attention_profile_snapshot, take_prefill_profile_snapshot,
        };

        let pack = std::env::var("AX_DRAFT_TEST_TARGET")?;
        let checkpoint = std::env::var("AX_DRAFT_TEST_CHECKPOINT")?;
        let prompts = std::env::var("AX_DRAFT_ORACLE_PROMPTS")?;
        let output = std::env::var("AX_DRAFT_ORACLE_OUTPUT")?;
        let prompts = BufReader::new(File::open(prompts)?)
            .lines()
            .map(|line| -> Result<Prompt, Box<dyn std::error::Error>> {
                Ok(serde_json::from_str(&line?)?)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if prompts.is_empty() {
            return Err("the width benchmark needs at least one prompt".into());
        }

        let artifacts = NativeModelArtifacts::from_dir(Path::new(&pack))?;
        let cfg = ModelConfig::from_manifest(artifacts.manifest());
        let weights = load_weights(&artifacts)?;
        mlx_sys::enable_compile();
        let target = (&cfg, &weights);
        let profile = std::env::var("AX_DRAFT_ORACLE_PROFILE").ok();
        let draft = AxDraft::load(Path::new(&checkpoint), &cfg)?.with_verify_margin(0.125)?;
        let draft = match profile.as_deref() {
            None | Some("selective") => draft.with_selective_mxfp4_profile(
                target,
                AxDraftMxfp4Projection::BatchedAttentionOutput,
            )?,
            Some("stock") => draft,
            Some(value) => return Err(format!("unknown verifier profile {value}").into()),
        };
        let mut report = BufWriter::new(File::create_new(output)?);
        // Sweep causal widths with a known continuation and controls that
        // reject at each draft position. This also prices partial commits.
        let mut cases = [
            (1, None),
            (2, None),
            (3, None),
            (4, None),
            (1, Some(0)),
            (2, Some(0)),
            (2, Some(1)),
            (3, Some(0)),
            (3, Some(1)),
            (3, Some(2)),
            (4, Some(0)),
            (4, Some(1)),
            (4, Some(2)),
            (4, Some(3)),
        ];
        for prompt in prompts {
            if prompt.input_ids.is_empty()
                || prompt
                    .input_ids
                    .iter()
                    .any(|&id| id as usize >= cfg.vocab_size)
            {
                return Err(format!("invalid oracle input for {}", prompt.id).into());
            }
            let (mut canonical, mut anchor, _) =
                prefill(target, &prompt.input_ids, draft.features())?;
            for sample in 0..=16 {
                let mut next = canonical.clone();
                let mut expected = [0; 5];
                let mut input = anchor;
                let mut singleton_seconds = 0.0;
                for (row, expected_token) in expected.iter_mut().enumerate() {
                    let start = Instant::now();
                    input = greedy_step(target, &mut next, input)?.0;
                    try_eval(&next.collect_eval_refs())?;
                    if row == 0 {
                        singleton_seconds = start.elapsed().as_secs_f64();
                    }
                    *expected_token = input;
                }
                let anchor_position = 1 + sample * expected.len();
                if sample > 0 {
                    serde_json::to_writer(
                        &mut report,
                        &serde_json::json!({
                            "id": prompt.id, "anchor_position": anchor_position, "rows": 1,
                            "wrong_at": null, "accepted": 0, "committed": 1,
                            "matches_singleton": true, "rechecked": false,
                            "seconds": singleton_seconds,
                            "tokens": &expected[..1],
                        }),
                    )?;
                    report.write_all(b"\n")?;
                }
                for (count, wrong_at) in cases {
                    let mut proposed = expected[..count].to_vec();
                    if let Some(index) = wrong_at {
                        proposed[index] = ((proposed[index] as usize + 1) % cfg.vocab_size) as u32;
                    }
                    let mut trial = canonical.clone();
                    take_prefill_profile_snapshot();
                    take_linear_attention_profile_snapshot();
                    let start = Instant::now();
                    let result = draft.verify_ngram(target, &mut trial, anchor, &proposed, None)?;
                    let seconds = start.elapsed().as_secs_f64();
                    let prefill = take_prefill_profile_snapshot();
                    let gdn = take_linear_attention_profile_snapshot();
                    assert_eq!(trial.seq_len(), canonical.seq_len() + result.tokens.len());
                    assert_eq!(result.tokens.len(), result.accepted + 1);
                    if sample > 0 {
                        let mut row = serde_json::json!({
                                "id": prompt.id, "anchor_position": anchor_position, "rows": count + 1,
                                "wrong_at": wrong_at, "accepted": result.accepted,
                                "committed": result.tokens.len(), "evaluated_rows": result.rows,
                                "matches_singleton": result.tokens == expected[..result.tokens.len()],
                                "rechecked": result.verify_fallback, "seconds": seconds,
                                    "tokens": result.tokens,
                        });
                        if prefill.enabled != 0 {
                            row["prefill_us"] = serde_json::json!({
                                "head": prefill.lm_head_wall_us,
                                "attention_ffn": prefill.post_attn_ffn_wall_us,
                                "attention_qkv": prefill.pre_sdpa_qkv_proj_wall_us,
                                "attention_sdpa": prefill.sdpa_wall_us,
                                "attention_out": prefill.post_attn_output_proj_wall_us,
                            });
                        }
                        if gdn.enabled != 0 {
                            row["gdn_us"] = serde_json::json!({
                                "layers": gdn.layers, "inputs": gdn.projection_wall_us,
                                "conv": gdn.conv_wall_us, "norm": gdn.qk_norm_wall_us,
                                "recurrent": gdn.recurrent_wall_us, "output": gdn.output_wall_us,
                            });
                        }
                        serde_json::to_writer(&mut report, &row)?;
                        report.write_all(b"\n")?;
                    }
                }
                cases.rotate_left(1);
                canonical = next;
                anchor = input;
            }
            report.flush()?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Qwen 3.8 27B MXFP4 pack, AX Draft checkpoint and Metal"]
    fn ngram_partial_commit_is_independent_of_rejected_suffix()
    -> Result<(), Box<dyn std::error::Error>> {
        let pack = std::env::var("AX_DRAFT_TEST_TARGET")?;
        let checkpoint = std::env::var("AX_DRAFT_TEST_CHECKPOINT")?;
        let artifacts = NativeModelArtifacts::from_dir(Path::new(&pack))?;
        let cfg = ModelConfig::from_manifest(artifacts.manifest());
        let weights = load_weights(&artifacts)?;
        mlx_sys::enable_compile();
        let target = (&cfg, &weights);
        let draft = AxDraft::load(Path::new(&checkpoint), &cfg)?
            .with_selective_mxfp4_profile(target, AxDraftMxfp4Projection::BatchedAttentionOutput)?;
        let prompt: Prompt = serde_json::from_str(
            include_str!("../../../../benchmarks/results/ax-draft-scale/hybrid-holdout.jsonl")
                .lines()
                .next()
                .unwrap(),
        )?;
        let (base, anchor, _) = prefill(target, &prompt.input_ids, draft.features())?;
        let mut direct = base.clone();
        let (first, _) = greedy_step(target, &mut direct, anchor)?;
        let (second, _) = greedy_step(target, &mut direct, first)?;
        let (correction, _) = greedy_step(target, &mut direct, second)?;
        let alternative = |offset| ((correction as usize + offset) % cfg.vocab_size) as u32;

        // Each two-row outcome must publish the matching hidden row and
        // continuation after the commit has been evaluated with predictions.
        let wrong_first = ((first as usize + 1) % cfg.vocab_size) as u32;
        for (proposal, expected, next) in [
            (first, vec![first, second], correction),
            (wrong_first, vec![first], second),
        ] {
            let mut pair = base.clone();
            let round = draft.verify_ngram(target, &mut pair, anchor, &[proposal], None)?;
            assert_eq!(round.rows, 2);
            assert_eq!(round.tokens, expected);
            assert_eq!(pair.seq_len(), base.seq_len() + expected.len());
            assert_eq!(round.next_hidden.shape(), [1, 1, cfg.hidden_size as i32]);
            assert_eq!(
                greedy_step(target, &mut pair, *expected.last().unwrap())?.0,
                next
            );
        }

        let mut left = base.clone();
        let mut right = base.clone();
        let left_round = draft.verify_ngram(
            target,
            &mut left,
            anchor,
            &[first, second, alternative(1), alternative(2)],
            None,
        )?;
        let right_round = draft.verify_ngram(
            target,
            &mut right,
            anchor,
            &[first, second, alternative(3), alternative(4)],
            None,
        )?;
        for (round, cache) in [(&left_round, &left), (&right_round, &right)] {
            assert_eq!(round.rows, 5);
            assert_eq!(round.accepted, 2);
            assert_eq!(round.tokens, [first, second, correction]);
            assert_eq!(cache.seq_len(), base.seq_len() + 3);
        }
        assert_eq!(
            left_round.next_hidden.shape(),
            right_round.next_hidden.shape()
        );
        let left_hidden = contiguous(
            &astype(&left_round.next_hidden, MlxDtype::Float32, None),
            None,
        );
        let right_hidden = contiguous(
            &astype(&right_round.next_hidden, MlxDtype::Float32, None),
            None,
        );
        try_eval(&[&left_hidden, &right_hidden])?;
        assert_eq!(left_hidden.data_f32(), right_hidden.data_f32());
        let deltas = audit_cache_delta(&cfg, &left, &right)?;
        assert!(!deltas.is_empty());
        for delta in deltas {
            let delta = serde_json::to_value(delta)?;
            assert_eq!(delta["changed"], 0, "{delta}");
            assert_eq!(delta["nonfinite"], 0, "{delta}");
        }
        assert_eq!(
            greedy_step(target, &mut left, correction)?.0,
            greedy_step(target, &mut right, correction)?.0,
        );

        let margin_draft = draft.with_verify_margin(f32::MAX)?;
        let mut pair_fallback = base.clone();
        let result =
            margin_draft.verify_ngram(target, &mut pair_fallback, anchor, &[first], None)?;
        assert!(result.verify_fallback);
        assert_eq!(result.rows, 3);
        assert_eq!(result.tokens, [first]);
        assert_eq!(pair_fallback.seq_len(), base.seq_len() + 1);
        assert_eq!(greedy_step(target, &mut pair_fallback, first)?.0, second);

        let mut fallback = base.clone();
        let result = margin_draft.verify_ngram(
            target,
            &mut fallback,
            anchor,
            &[first, second, alternative(1), alternative(2)],
            None,
        )?;
        assert!(result.verify_fallback);
        assert_eq!(result.rows, 6);
        assert_eq!(result.accepted, 0);
        assert_eq!(result.tokens, [first]);
        assert_eq!(fallback.seq_len(), base.seq_len() + 1);
        assert_eq!(greedy_step(target, &mut fallback, first)?.0, second);
        Ok(())
    }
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
