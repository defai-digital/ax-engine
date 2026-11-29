//! Explicit single-request AX Draft serving experiment.

use std::path::Path;

use ax_engine_core::runner::RunnerRequestContext;
use mlx_sys::{MlxArray, try_eval};

use crate::ax_draft::resident::{
    ContextAdmission, MAX_RESIDENT_DEPTH, ResidentDraft, ResidentState,
};
use crate::ax_draft::resident_gate::ResidentGate;
use crate::ax_draft::suffix::{SuffixHistory, SuffixTable};
use crate::ax_draft::{AxDraft, AxDraftMxfp4Projection, WindowArithmetic};
use crate::generate::chunked_prefill_with_final_hidden;
use crate::model::ModelConfig;
use crate::ngram_accel::NgramTable;
use crate::sampling::{MlxSamplingParams, MlxSamplingRequest};
use crate::weights::ModelWeights;

use super::{MlxRunner, MlxRunnerError, MtpDraftSource, RequestState, apply_decode_result};

const TARGET_MARGIN: f32 = 0.125;

pub(super) struct AxDraftRequest {
    anchor: u32,
    hidden: MlxArray,
    ngram: NgramTable,
    suffix_history: Option<SuffixHistory>,
    resident: Option<ResidentState>,
    context_direct_decode: bool,
}

pub(super) fn load_ax_draft(
    config: &ModelConfig,
    weights: &ModelWeights,
    target_root: &Path,
    speculation_disabled: bool,
) -> Result<Option<AxDraft>, MlxRunnerError> {
    let Some(directory) =
        std::env::var_os("AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR").filter(|_| !speculation_disabled)
    else {
        return Ok(None);
    };
    let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
    let pair_tail_recheck =
        std::env::var_os("AX_DRAFT_EXPERIMENT_PAIR_TAIL_RECHECK").is_some_and(|value| value == "1");
    let mut draft = AxDraft::load(Path::new(&directory), config)
        .and_then(|draft| draft.with_verify_margin(TARGET_MARGIN))
        .and_then(|draft| {
            draft.with_selective_mxfp4_profile(
                (config, weights),
                AxDraftMxfp4Projection::BatchedAttentionOutput,
            )
        })
        .and_then(|draft| {
            if pair_tail_recheck {
                draft.with_pair_tail_recheck()
            } else {
                Ok(draft)
            }
        })
        .map_err(MlxRunnerError::UnsupportedFeature)?;
    if let Some(path) = std::env::var_os("AX_DRAFT_EXPERIMENT_SUFFIX_TABLE") {
        draft.suffix_table = Some(
            SuffixTable::load(Path::new(&path), config.vocab_size)
                .map_err(MlxRunnerError::UnsupportedFeature)?,
        );
    }
    let policy = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_POLICY");
    let shortlist = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_SHORTLIST");
    let readout_bits = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_READOUT_BITS");
    let mtp_tail =
        std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_MTP_TAIL").is_some_and(|value| value == "1");
    let adapter = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_ADAPTER");
    let gate = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_GATE");
    let context_gate = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_CONTEXT_GATE");
    draft.context_direct_decode = std::env::var_os("AX_DRAFT_EXPERIMENT_CONTEXT_DIRECT_DECODE")
        .is_some_and(|value| value == "1");
    if draft.context_direct_decode && context_gate.is_none() {
        return Err(MlxRunnerError::UnsupportedFeature(
            "AX Draft context direct decode requires the resident context gate".into(),
        ));
    }
    if context_gate.is_some() && (gate.is_none() || !mtp_tail) {
        return Err(MlxRunnerError::UnsupportedFeature(
            "resident context gate requires the prompt gate and resident MTP tail".into(),
        ));
    }
    if adapter.is_some() && !draft.features().layers().is_empty() {
        return Err(MlxRunnerError::UnsupportedFeature(
            "resident adapter requires the target's final hidden row without layer taps".into(),
        ));
    }
    let copy = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_COPY").is_some_and(|v| v == "1");
    let exact_copy =
        std::env::var_os("AX_DRAFT_EXPERIMENT_EXACT_COPY_VERIFY").is_some_and(|v| v == "1");
    if exact_copy && !copy {
        return Err(MlxRunnerError::UnsupportedFeature(
            "AX Draft exact copy verification requires resident history copies".into(),
        ));
    }
    draft.resident_copy = copy.then_some(if exact_copy {
        WindowArithmetic::Exact
    } else {
        WindowArithmetic::Throughput
    });
    draft.resident_prefix_recheck = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_PREFIX_RECHECK")
        .is_some_and(|value| value == "1");
    if let Some(path) = std::env::var_os("AX_DRAFT_EXPERIMENT_RESIDENT_DIR") {
        if draft.suffix_table.is_some() {
            return Err(MlxRunnerError::UnsupportedFeature(
                "AX Draft resident and suffix-table routes require separate runs".into(),
            ));
        }
        let width = std::env::var("AX_DRAFT_EXPERIMENT_RESIDENT_WIDTH")
            .map_or(Ok(3), |value| value.parse::<usize>())
            .map_err(|_| {
                MlxRunnerError::UnsupportedFeature("invalid resident AX Draft width".into())
            })?;
        draft.resident_gate = gate
            .as_deref()
            .map(|path| ResidentGate::load(Path::new(path)))
            .transpose()
            .map_err(MlxRunnerError::UnsupportedFeature)?;
        draft.resident = Some(
            ResidentDraft::load(
                (target_root, config),
                Path::new(&path),
                width,
                policy.as_deref().map(Path::new),
                shortlist.as_deref().map(Path::new),
                readout_bits
                    .as_ref()
                    .map(|v| {
                        v.to_str()
                            .and_then(|s| s.parse::<i32>().ok())
                            .ok_or_else(|| {
                                MlxRunnerError::UnsupportedFeature(
                                    "invalid resident readout bit width".into(),
                                )
                            })
                    })
                    .transpose()?,
                mtp_tail,
                adapter.as_deref().map(Path::new),
            )
            .map_err(|err| MlxRunnerError::UnsupportedFeature(err.to_string()))?
            .with_context_gate(context_gate.as_deref().map(Path::new))
            .map_err(MlxRunnerError::UnsupportedFeature)?,
        );
    } else if policy.is_some()
        || shortlist.is_some()
        || readout_bits.is_some()
        || mtp_tail
        || adapter.is_some()
        || gate.is_some()
        || draft.resident_copy.is_some()
        || draft.resident_prefix_recheck
    {
        return Err(MlxRunnerError::UnsupportedFeature(
            "AX Draft resident policy, readout, MTP tail, adapter, gate, copy and prefix recheck options require a resident model"
                .into(),
        ));
    }
    tracing::info!(target: "ax_engine_mlx::runner", pair_tail_recheck,
                   resident_mtp_tail = mtp_tail,
                   resident_adapter = adapter.is_some(),
                   resident = draft.resident.is_some(),
                   suffix_table = draft.suffix_table.is_some(), "Experimental AX Draft loaded");
    Ok(Some(draft))
}

pub(super) fn eligible(
    context: Option<&RunnerRequestContext>,
    sampling: MlxSamplingParams,
    is_greedy: bool,
) -> bool {
    is_greedy
        && !sampling.uses_logits_processors()
        && context.is_some_and(|ctx| {
            !ctx.tool_call_mode
                && !ctx.structured_output_mode
                && ctx.max_think_tokens.is_none()
                && ctx.answer_reserve_tokens.is_none()
        })
}

impl MlxRunner {
    pub(super) fn prefill_ax_draft(
        &self,
        draft: &AxDraft,
        state: &mut RequestState,
        prompt: &[u32],
        chunk_size: usize,
        prepared: Option<ContextAdmission>,
    ) -> Result<u32, String> {
        let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
        let (anchor, hidden) = draft.features().capture_last(prompt.len(), || {
            Ok(chunked_prefill_with_final_hidden(
                &self.cfg,
                &self.weights,
                prompt,
                &mut state.cache,
                chunk_size,
                MlxSamplingRequest::new(MlxSamplingParams::greedy(), prompt),
                &mut state.rng,
            ))
        })?;
        try_eval(&[&hidden])?;
        let mut ngram = NgramTable::new();
        ngram.feed(prompt);
        ngram.feed(&[anchor]);
        let suffix_history =
            (draft.suffix_table.is_some() || draft.resident_copy.is_some()).then(|| {
                let mut history = SuffixHistory::default();
                history.feed(prompt);
                history.feed(&[anchor]);
                history
            });
        let context_direct_decode = draft.context_direct_decode && prepared.is_some();
        let resident = match prepared {
            Some(admission) => Some(admission.into_state()),
            None => draft
                .resident
                .as_ref()
                .map(|small| small.prefill(prompt, chunk_size))
                .transpose()?,
        };
        if draft.context_direct_decode {
            tracing::info!(target: "ax_engine_mlx::runner", direct_scope = context_direct_decode,
                           "AX Draft request decode profile");
        }
        state.ax_draft = Some(AxDraftRequest {
            anchor,
            hidden,
            ngram,
            suffix_history,
            resident,
            context_direct_decode,
        });
        Ok(anchor)
    }

    pub(super) fn decode_ax_draft(
        &self,
        state: &mut RequestState,
        input_tokens: &[u32],
        expected_offset: usize,
        remaining: usize,
        terminal_ids: &[u32],
    ) -> Result<Vec<u32>, String> {
        let draft = self.ax_draft.as_ref().ok_or("missing AX Draft model")?;
        let request = state.ax_draft.as_mut().ok_or("missing AX Draft state")?;
        let scheduled_anchor = state
            .next_model_last_token
            .or_else(|| input_tokens.last().copied())
            .ok_or("missing AX Draft anchor token")?;
        let anchor = request.anchor;
        if scheduled_anchor != anchor || state.cache.seq_len() != expected_offset {
            return Err("AX Draft cache or anchor is out of sync with the request".into());
        }
        let target = (&self.cfg, self.weights.as_ref());
        // Resident proposals, singletons and partial-block rechecks inherit this
        // scope. Multi-row resident verification selects its arithmetic explicitly.
        let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(
            !(request.context_direct_decode && request.resident.is_some()),
        );
        let final_step = remaining <= 1;
        let ngram = (!final_step && request.resident.is_none())
            .then(|| request.ngram.predict(1).into_iter().next())
            .flatten();
        let suffix = (|| {
            let table = draft.suffix_table.as_ref()?;
            let history = request.suffix_history.as_mut()?;
            let mut proposals =
                table.propose(history.tokens(), ngram, remaining.saturating_sub(1))?;
            if let Some(stop) = proposals
                .iter()
                .position(|token| terminal_ids.contains(token))
            {
                proposals.truncate(stop);
            }
            (proposals.len() >= 2).then_some(proposals)
        })();
        let wide = suffix.and_then(|proposals| {
            // Publish the wide route only after verification and any exact
            // recheck succeed. The pair fallback still owns the original KV.
            let mut staged = state.cache.clone();
            match draft.verify_relaxed_suffix(target, &mut staged, anchor, &proposals) {
                Ok(round) => {
                    state.cache = staged;
                    Some((round, proposals.len()))
                }
                Err(error) => {
                    tracing::debug!(%error, "AX Draft suffix verification declined");
                    None
                }
            }
        });
        let mut proposed_block = 0;
        let mut copied = false;
        let round = if let (Some(small), Some(small_state)) =
            (&draft.resident, &mut request.resident)
        {
            let mut staged = state.cache.clone();
            let copy = draft
                .resident_copy
                .filter(|_| small_state.can_defer(expected_offset))
                .and_then(|mode| {
                    request
                        .suffix_history
                        .as_mut()?
                        .copied_continuation(remaining, terminal_ids)
                        .map(|proposals| (mode, proposals))
                });
            let round = if let Some((mode, proposals)) = copy {
                let verified =
                    draft.verify_resident_window(target, &mut staged, anchor, proposals, mode)?;
                small_state.defer_verified(anchor, &proposals[..verified.accepted]);
                proposed_block = proposals.len();
                copied = true;
                verified
            } else {
                let candidate = small.propose(
                    small_state,
                    anchor,
                    expected_offset,
                    remaining,
                    terminal_ids,
                    &request.hidden,
                )?;
                proposed_block = candidate.proposals.len();
                let round = match candidate.proposals.as_slice() {
                    [] => draft.singleton(target, &mut staged, anchor, false),
                    [proposal] => {
                        // The selective two-row MXFP4 verifier requires the exact profile.
                        // EOS can truncate even a width-three resident to one proposal.
                        let _pair_scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
                        draft.verify_proposed_pair(target, &mut staged, anchor, *proposal, None)
                    }
                    block => draft.verify_resident_window(
                        target,
                        &mut staged,
                        anchor,
                        block,
                        WindowArithmetic::Throughput,
                    ),
                }?;
                candidate.commit(small_state, round.accepted)?;
                round
            };
            state.cache = staged;
            round
        } else if let Some((round, width)) = wide {
            proposed_block = width;
            round
        } else if final_step {
            draft.singleton(target, &mut state.cache, anchor, false)?
        } else if let Some(proposal) = ngram {
            draft.verify_proposed_pair(target, &mut state.cache, anchor, proposal, None)?
        } else {
            draft.decode_round(
                target,
                &mut state.cache,
                &request.hidden,
                anchor,
                2,
                2,
                Some(draft.proposal_margin()),
                None,
            )?
        };
        request.hidden = round.next_hidden;
        let output = apply_decode_result(state, &round.tokens, terminal_ids);
        let accepted = round.accepted.min(output.len());
        let proposed = proposed_block.max(usize::from(round.rows > 1));
        let source =
            if copied || ngram.is_some() || (proposed_block > 0 && draft.resident.is_none()) {
                MtpDraftSource::Ngram
            } else {
                MtpDraftSource::Mtp
            };
        state.mtp_telemetry.record_step(
            proposed,
            accepted,
            &[source; MAX_RESIDENT_DEPTH][..proposed],
            None,
            accepted,
        );
        if proposed == 0 && !final_step {
            state.mtp_telemetry.record_direct_fallback();
        }
        if let Some(request) = &mut state.ax_draft {
            if let Some(&anchor) = output.last() {
                request.anchor = anchor;
            }
            request.ngram.feed(&output);
            if let Some(history) = request.suffix_history.as_mut() {
                history.feed(&output);
            }
        }
        Ok(output)
    }
}
