//! Explicit single-request AX Draft serving experiment.

use std::path::Path;

use ax_engine_core::runner::RunnerRequestContext;
use mlx_sys::{MlxArray, try_eval};

use crate::ax_draft::suffix::{MAX_SUFFIX_DEPTH, SuffixHistory, SuffixTable};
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
    suffix_history: Option<SuffixHistory>,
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
    tracing::info!(target: "ax_engine_mlx::runner", pair_tail_recheck,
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
        let suffix_history = draft.suffix_table.as_ref().map(|_| {
            let mut history = SuffixHistory::default();
            history.feed(prompt);
            history.feed(&[anchor]);
            history
        });
        state.ax_draft = Some(AxDraftRequest {
            anchor,
            hidden,
            ngram,
            suffix_history,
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
        let _scope = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
        let final_step = remaining <= 1;
        let ngram = (!final_step)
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
        let mut proposed_suffix = 0;
        let round = if let Some((round, width)) = wide {
            proposed_suffix = width;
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
        let proposed = proposed_suffix.max(usize::from(round.rows > 1));
        let source = if ngram.is_some() || proposed_suffix > 0 {
            MtpDraftSource::Ngram
        } else {
            MtpDraftSource::Mtp
        };
        state.mtp_telemetry.record_step(
            proposed,
            accepted,
            &[source; MAX_SUFFIX_DEPTH][..proposed],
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
