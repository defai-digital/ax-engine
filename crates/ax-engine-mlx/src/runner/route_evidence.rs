//! Opt-in request-local counters for DFlash2 measurement clients.

use ax_engine_core::{RequestExecutionUpdate, RequestId, scheduler::ROUTE_EVIDENCE_REQUEST_PREFIX};

use super::RequestState;

pub(super) fn enabled() -> bool {
    crate::fastpath::route_evidence_enabled()
}

#[derive(Default)]
pub(super) struct Counters {
    decode_rounds: u32,
    dflash2_rounds: u32,
    mtp_drafted: u32,
    mtp_accepted: u32,
    handoffs: [u32; 2],
    decline: Option<&'static str>,
}

impl Counters {
    pub(super) fn begin(state: &mut RequestState) -> Option<Self> {
        enabled().then(|| {
            state.dflash2_decline_reason = None;
            Self::from_state(state)
        })
    }

    pub(super) fn direct_round() -> Self {
        Self {
            decode_rounds: 1,
            ..Self::default()
        }
    }

    fn from_state(state: &RequestState) -> Self {
        let mtp = &state.mtp_telemetry;
        Self {
            decode_rounds: state.decode_telemetry.decode_steps,
            dflash2_rounds: mtp.dflash2_rounds,
            mtp_drafted: mtp
                .draft_source_mtp_tokens
                .saturating_sub(mtp.draft_source_dflash2_tokens),
            mtp_accepted: mtp
                .accepted_source_mtp_tokens
                .saturating_sub(mtp.accepted_source_dflash2_tokens),
            handoffs: mtp.dflash2_handoffs,
            decline: state.dflash2_decline_reason,
        }
    }

    pub(super) fn finish(self, state: &RequestState) -> Self {
        Self::from_state(state).since(self)
    }

    fn since(self, before: Self) -> Self {
        let dflash2_rounds = self.dflash2_rounds.saturating_sub(before.dflash2_rounds);
        Self {
            decode_rounds: self.decode_rounds.saturating_sub(before.decode_rounds),
            dflash2_rounds,
            mtp_drafted: self.mtp_drafted.saturating_sub(before.mtp_drafted),
            mtp_accepted: self.mtp_accepted.saturating_sub(before.mtp_accepted),
            handoffs: std::array::from_fn(|i| self.handoffs[i].saturating_sub(before.handoffs[i])),
            decline: if dflash2_rounds == 0 {
                self.decline
            } else {
                None
            },
        }
    }

    pub(super) fn append(&self, request: RequestId, decisions: &mut Vec<(String, u32)>) {
        if self.decode_rounds == 0 {
            return;
        }
        let request = request.0;
        for (key, value) in [
            ("decode_rounds", self.decode_rounds),
            ("dflash2_rounds", self.dflash2_rounds),
            ("mtp_drafted", self.mtp_drafted),
            ("mtp_accepted", self.mtp_accepted),
            ("handoff_mtp", self.handoffs[0]),
            ("handoff_direct", self.handoffs[1]),
        ] {
            decisions.push((
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}{request}:{key}"),
                value,
            ));
        }
        if let Some(reason) = self.decline {
            let label = reason.replace(' ', "-");
            decisions.push((
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}{request}:decline_{label}"),
                1,
            ));
        }
    }
}

/// Tensor batches (including the pipeline drain that seeds them) return one
/// update per direct round and do not advance the private decode counters.
pub(super) fn append_direct_updates(
    updates: &[RequestExecutionUpdate],
    decisions: &mut Vec<(String, u32)>,
) {
    if enabled() {
        let round = Counters::direct_round();
        for update in updates {
            if update.error.is_none() && update.tokens_executed > 0 {
                round.append(update.request_id, decisions);
            }
        }
    }
}
