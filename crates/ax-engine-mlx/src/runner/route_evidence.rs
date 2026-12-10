//! Opt-in request-local counters for DFlash2 measurement clients.

use ax_engine_core::{RequestId, scheduler::ROUTE_EVIDENCE_REQUEST_PREFIX};

use super::RequestState;

pub(super) fn enabled() -> bool {
    crate::fastpath::route_evidence_enabled()
}

pub(super) struct Counters {
    decode_rounds: u32,
    dflash2_rounds: u32,
    mtp_drafted: u32,
    mtp_accepted: u32,
    handoffs: [u32; 2],
    decline: Option<&'static str>,
}

impl Counters {
    pub(super) fn from_state(state: &RequestState) -> Self {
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

    pub(super) fn since(self, before: Self) -> Self {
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

    pub(super) fn append(self, request: RequestId, decisions: &mut Vec<(String, u32)>) {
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
