//! Explicit single-request AX Draft serving experiment.

use std::path::Path;

use ax_engine_core::runner::RunnerRequestContext;
use mlx_sys::{MlxArray, try_eval};

use crate::ax_draft::{AxDraft, AxDraftMxfp4Projection};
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
}

pub(super) fn load_ax_draft(
    config: &ModelConfig,
    weights: &ModelWeights,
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
    let draft = AxDraft::load(Path::new(&directory), config)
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
    tracing::info!(target: "ax_engine_mlx::runner", pair_tail_recheck, "Experimental AX Draft loaded");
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
        state.ax_draft = Some(AxDraftRequest {
            anchor,
            hidden,
            ngram,
        });
        Ok(anchor)
    }

    pub(super) fn decode_ax_draft(
        &self,
        state: &mut RequestState,
        input_tokens: &[u32],
        expected_offset: usize,
        final_step: bool,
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
        let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
        let ngram = (!final_step)
            .then(|| request.ngram.predict(1).into_iter().next())
            .flatten();
        let round = if final_step {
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
        let proposed = usize::from(round.rows > 1);
        let source = if ngram.is_some() {
            MtpDraftSource::Ngram
        } else {
            MtpDraftSource::Mtp
        };
        state
            .mtp_telemetry
            .record_step(proposed, accepted, &[source][..proposed], None, accepted);
        if proposed == 0 && !final_step {
            state.mtp_telemetry.record_direct_fallback();
        }
        if let Some(request) = &mut state.ax_draft {
            if let Some(&anchor) = output.last() {
                request.anchor = anchor;
            }
            request.ngram.feed(&output);
        }
        Ok(output)
    }
}
