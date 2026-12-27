// SPDX-License-Identifier: Apache-2.0

//! DFlash2 speculative decode (ADR-045 increment (c)): the round loop around the
//! block drafter in `crate::dflash2`.
//!
//! One round drafts seven tokens from the target hidden states of the tokens
//! committed since the previous round, verifies `[anchor, drafts...]` in one
//! eight-row target forward on a clone of the cache while capturing the hidden
//! states of layers 5/19/33/47/61, accepts the longest matching prefix, commits
//! the rows that survive the EOS and output-budget cuts (adopting the clone,
//! restoring a checkpoint, or replaying the hybrid model's linear state from
//! the verify tape) and feeds the captured rows of those tokens to the next round.
//!
//! Greedy requests on the Qwen 3.8 hybrid dense model only. Anything else, and
//! any request whose captured hidden states stop matching its cache, takes the
//! normal decode routes: `try_dflash2_decode` returns `None` rather than failing.
//!
//! `AX_MLX_TREE_VERIFY` (default off) verifies a four-node tree of the first two
//! draft positions on separate cache clones instead of the single linear window.
//! Unset or `0` keeps the linear path.

use std::cell::RefCell;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use mlx_sys::{MlxArray, MlxDtype, argmax, astype, concatenate, contiguous, reshape, slice};

use super::*;
use crate::dflash2::{CandidateTraceCapture, Dflash2Drafter, Dflash2Weights, HandoffCosts};
use crate::dflash2_tree::TreeLayout;
use crate::fastpath::dflash2_logit_probe;
use crate::model::layer_capture;

/// RAM-only BF16 prompt tail: an evaluated, contiguous array (no pending
/// graph, immutable). Capture and restore share the buffer instead of copying
/// it through host memory (about 100 MB at the 2047-row window on the 27B).
#[derive(Clone)]
pub(crate) struct Dflash2PrefixSnapshot {
    hidden: MlxArray,
    offset: usize,
    rows: usize,
    width: usize,
    target_identity: u64,
    drafter_identity: String,
}

impl Dflash2PrefixSnapshot {
    pub(crate) fn same_contract(&self, other: &Self) -> bool {
        self.offset == other.offset
            && self.target_identity == other.target_identity
            && self.drafter_identity == other.drafter_identity
    }
    pub(crate) fn bytes(&self) -> u64 {
        (self.hidden.nbytes() as u64)
            .saturating_add(self.drafter_identity.len() as u64)
            .saturating_add(std::mem::size_of::<Self>() as u64)
    }

    fn capture(
        state: &Dflash2RequestState,
        weights: &Dflash2Weights,
        target_identity: u64,
    ) -> Option<Self> {
        if state.started || state.disabled {
            return None;
        }
        let hidden = state.pending_hidden.as_ref()?;
        let shape = hidden.shape();
        let width = weights.config().target_hidden_width() as usize;
        let rows = state
            .captured_rows
            .min((weights.config().sliding_window - 1) as usize);
        if rows == 0
            || !width.is_multiple_of(2)
            || shape != [1, rows as i32, width as i32]
            || hidden.dtype() != MlxDtype::Bfloat16
        {
            return None;
        }
        let hidden = contiguous(hidden, None);
        mlx_sys::try_eval(&[&hidden]).ok()?;
        Some(Self {
            hidden,
            offset: state.captured_rows,
            rows,
            width,
            target_identity,
            drafter_identity: weights.identity(),
        })
    }

    fn restore(
        &self,
        weights: Arc<Dflash2Weights>,
        target_identity: u64,
        offset: usize,
    ) -> Option<Dflash2RequestState> {
        let cfg = weights.config();
        if self.target_identity != target_identity
            || self.drafter_identity != weights.identity()
            || self.offset != offset
            || self.rows == 0
            || self.rows != offset.min((cfg.sliding_window - 1) as usize)
            || self.width != cfg.target_hidden_width() as usize
            || self.hidden.shape() != [1, self.rows as i32, self.width as i32]
            || self.hidden.dtype() != MlxDtype::Bfloat16
            || offset > i32::MAX as usize
        {
            return None;
        }
        let hidden = self.hidden.clone();
        let mut state = Dflash2RequestState::new(weights);
        state.pending_hidden = Some(hidden);
        state.captured_rows = offset;
        state.skipped_rows = offset - self.rows;
        Some(state)
    }
}

/// Per-request DFlash2 state.
pub(super) struct Dflash2RequestState {
    drafter: Dflash2Drafter,
    /// Target hidden states (`[1, n, width]`, bf16) of committed tokens the
    /// drafter has not consumed yet. Before the first round it holds the
    /// trailing prompt rows.
    pending_hidden: Option<MlxArray>,
    /// Tokens fed through the target (and captured), cumulatively.
    captured_rows: usize,
    /// Prompt rows dropped from the front of `pending_hidden` by the window cap
    /// before the drafter first saw them.
    skipped_rows: usize,
    /// The drafter has run at least once.
    started: bool,
    /// The captured rows stopped matching the cache; this request decodes normally.
    disabled: bool,
    window_stats: WindowStats,
    /// Consecutive rounds after which the handoff target looked faster.
    handoff_votes: u32,
    /// The route the request decodes on while it is parked off DFlash2.
    handed_off: Option<HandoffTarget>,
    /// Cache length at which a parked request probes DFlash2 again; `None`
    /// keeps it parked for the rest of the request.
    resume_at: Option<usize>,
    /// Tokens the next handoff parks the request for.
    cooldown: usize,
    /// Rounds since the request last (re)entered DFlash2, and the warm-up that
    /// stint needs before it may hand off.
    stint_rounds: u32,
    stint_warmup: u32,
    /// The request has probed DFlash2 again at least once.
    probed: bool,
    parked_rows: ParkedRows,
    mtp_gap: MtpGap,
    /// The next round's draft, submitted before this round's bookkeeping.
    predraft: Option<Dflash2PreDraft>,
    /// Round trace: when this round's plan was made and when the previous
    /// round's commit returned.
    trace_entry: Option<Instant>,
    trace_last_end: Option<Instant>,
    /// Candidate trace: cache length the last traced round left. A round that
    /// starts anywhere else opens a new trace segment.
    trace_next_offset: Option<usize>,
    pub(super) rounds: u32,
    pub(super) drafted: u32,
    pub(super) accepted: u32,
    /// Last tree-verify round. Zero while [`crate::fastpath::tree_verify_enabled`]
    /// is off, which is the default.
    pub(super) tree_nodes_verified: u32,
    pub(super) tree_accepted_length: u32,
    /// `0` is the drafter's primary branch.
    pub(super) tree_branch_chosen: u32,
}

impl Dflash2RequestState {
    pub(super) fn new(weights: Arc<Dflash2Weights>) -> Self {
        Self {
            drafter: Dflash2Drafter::new(weights)
                .with_selector(crate::fastpath::dflash2_selector_enabled()),
            pending_hidden: None,
            captured_rows: 0,
            skipped_rows: 0,
            started: false,
            disabled: false,
            window_stats: WindowStats::new(),
            handoff_votes: 0,
            handed_off: None,
            resume_at: None,
            cooldown: PROBE_COOLDOWN_MIN,
            stint_rounds: 0,
            stint_warmup: HANDOFF_WARMUP_ROUNDS,
            probed: false,
            parked_rows: ParkedRows::default(),
            mtp_gap: MtpGap::default(),
            predraft: None,
            trace_entry: None,
            trace_last_end: None,
            trace_next_offset: None,
            rounds: 0,
            drafted: 0,
            accepted: 0,
            tree_nodes_verified: 0,
            tree_accepted_length: 0,
            tree_branch_chosen: 0,
        }
    }

    fn restore_drafter_cursor(&mut self, cursor: crate::dflash2::DrafterCursor) {
        self.drafter.restore_cursor(cursor);
        if self.drafter.cache_offset() == 0 && self.drafter.cache_rows() == 0 {
            self.started = false;
        }
    }

    fn discard_uncommitted_round(&mut self, staged: Option<crate::dflash2::DrafterCursor>) {
        drop_dflash2_predraft(self);
        if let Some(cursor) = staged {
            self.restore_drafter_cursor(cursor);
        }
    }

    /// The cursor is already restored. Capture the target's fallback work
    /// before the next speculative round.
    fn park_for_retry(&mut self, target: HandoffTarget) {
        self.handed_off = Some(target);
        self.resume_at = Some(self.captured_rows.saturating_add(1));
        self.parked_rows = ParkedRows::default();
    }

    fn skip_unseen_rows(&mut self, rows: i32) {
        if !self.started {
            self.drafter.seed_offset(self.skipped_rows as i32);
            self.started = true;
        }
        self.drafter.skip_rows(rows);
    }

    /// The request left DFlash2 for plain decode: it should take the direct
    /// double buffer, not the n-gram route, which finds no drafts here and
    /// costs more per token than direct decode.
    pub(super) fn handed_off_to_direct(&self) -> bool {
        self.handed_off == Some(HandoffTarget::Direct)
    }

    /// A parked request whose next step should probe DFlash2 again. The
    /// direct double buffer finishes its pending token instead of starting
    /// another, so the probe finds the cache one row behind the anchor.
    pub(super) fn resume_due(&self, cache_rows: usize) -> bool {
        !self.disabled
            && self.handed_off.is_some()
            && self.resume_at.is_some_and(|at| cache_rows >= at)
    }

    /// Test setup: hidden rows the next linear verify round will draft from.
    #[cfg(test)]
    pub(super) fn stage_pending_hidden_for_test(&mut self, hidden: MlxArray, captured_rows: usize) {
        self.pending_hidden = Some(hidden);
        self.captured_rows = captured_rows;
        self.disabled = false;
    }

    #[cfg(test)]
    pub(super) fn profile_draft_for_test(&mut self) {
        self.drafter.set_stage_timing(true);
    }

    fn reset(&mut self) {
        self.drafter.reset();
        self.pending_hidden = None;
        self.captured_rows = 0;
        self.skipped_rows = 0;
        self.started = false;
        self.disabled = false;
        self.window_stats = WindowStats::new();
        self.handoff_votes = 0;
        self.handed_off = None;
        self.resume_at = None;
        self.cooldown = PROBE_COOLDOWN_MIN;
        self.stint_rounds = 0;
        self.stint_warmup = HANDOFF_WARMUP_ROUNDS;
        self.probed = false;
        self.parked_rows = ParkedRows::default();
        self.mtp_gap = MtpGap::default();
        self.predraft = None;
        self.trace_entry = None;
        self.trace_last_end = None;
        self.trace_next_offset = None;
        self.tree_nodes_verified = 0;
        self.tree_accepted_length = 0;
        self.tree_branch_chosen = 0;
    }

    /// Appends captured prompt rows (`tail`: the trailing rows of an item whose
    /// `item_rows` tokens were fed through the target) and keeps the last
    /// `window` rows.
    fn append_prompt_rows(&mut self, tail: MlxArray, item_rows: usize, window: i32) {
        let combined = match self.pending_hidden.take() {
            Some(old) => concatenate(&[&old, &tail], 1, None),
            None => tail,
        };
        let shape = combined.shape();
        let rows = shape[1];
        self.pending_hidden = Some(if rows > window {
            contiguous(
                &slice(
                    &combined,
                    &[0, rows - window, 0],
                    &[shape[0], rows, shape[2]],
                    &[1, 1, 1],
                    None,
                ),
                None,
            )
        } else {
            combined
        });
        self.captured_rows += item_rows;
        // The accumulating capture may already have discarded leading rows.
        self.skipped_rows = self.captured_rows - rows.min(window) as usize;
    }
}

/// Smallest verify window: the anchor and two drafts.
const MIN_WINDOW: usize = 3;

/// An operator-pinned verify window, kept inside the drafter's block. A block
/// below `MIN_WINDOW` must not invert the clamp (which panics).
fn pinned_window(rows: usize, block: usize) -> usize {
    rows.clamp(MIN_WINDOW.min(block), block)
}
/// Prior weight and rate for the per-position acceptance estimate, and the
/// per-observation decay that lets the estimate follow a change of content.
const PRIOR_WEIGHT: f64 = 2.0;
const PRIOR_RATE: f64 = 0.85;
const DECAY: f64 = 0.92;

/// Wall time (ms) of one round that verifies `window` rows: the drafter, the
/// target forward and the rollback. Measured on the M5 Max with the 27B MXFP4
/// pack (pinned windows, 7 prompts): 40.0 ms at four rows, 50.2 at six and 60.3
/// at eight. The fused matmul makes up to four rows cost the same; each row
/// after that adds about 5 ms.
fn round_cost_ms_classic(window: usize) -> f64 {
    40.0 + 5.07 * window.saturating_sub(4) as f64
}

/// The same round on M5 or later with the NAX verify hand-off
/// (`verify_qmm::nax_verify_handoff_active`): NAX QMM serves 6..=8 rows
/// for about the cost of four. Measured on the M5 Max, 27B MXFP4, MLX 0.32.5,
/// pinned windows over 7 prompts: 39.2 ms at four rows, 42.1 at six and 43.0
/// at eight; pinned eight then decoded 1.31x pinned four and 1.10x the
/// classic-cost adaptive policy.
fn round_cost_ms_nax(window: usize) -> f64 {
    39.2 + 0.95 * window.saturating_sub(4) as f64
}

/// The same round where AX's port of `qmv_nax` serves the projections on an
/// MLX without its own (the 0.32.4 wheel). Measured on the M5 Max, 27B MXFP4,
/// pinned windows over 3 prompts x 2, whole round: 36.7 ms at three rows, 39.0
/// at four, 39.6 at five, 40.2 at six, 40.5 at seven and 40.8 at eight. Rows
/// past eight are extrapolated.
fn round_cost_ms_nax_port(window: usize) -> f64 {
    match window {
        0..=3 => 36.7,
        _ => 39.0 + 0.47 * window.saturating_sub(4) as f64,
    }
}

/// Which measured round-cost curve a target's verify follows on this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VerifyCost {
    /// AX's verify kernels at every row count.
    Classic,
    /// Stock MLX NAX QMM and NAX verify attention (MLX 0.32.5+ on M5+).
    Nax,
    /// AX's `qmv_nax` port for the projections, AX's verify attention.
    NaxPort,
}

/// Whether a dense target verifies the whole drafter block every round.
///
/// With the stock NAX verify hand-offs a dense target's round costs about the
/// same at any window: on the M5 Max, 27B MXFP4, MLX 0.32.5, the adaptive
/// policy's 4-5 row prose rounds took 43.6-47.5 ms against 45.1 ms for eight
/// rows (the 2-5 row routes are slower than stock NAX at 6-8), so narrowing
/// only lost accepted tokens. Pinning eight rows decoded the 17-prompt suite
/// 2.6% faster (prose 70.7 -> 73.1 tok/s, code 155.2 -> 158.9). MoE targets
/// route experts per row and keep the adaptive window. AX's port is flatter
/// still (eight rows cost 4.7% more than four), and pinning eight rows there
/// decoded 3 prompts x 2 5% faster than the adaptive policy (97.2 against
/// 92.5 tok/s).
fn dense_full_window(moe_expert_count: usize, cost: VerifyCost) -> bool {
    moe_expert_count == 0
        && crate::fastpath::dflash2_dense_full_window_enabled()
        && cost != VerifyCost::Classic
}

/// Round cost on this host for a target every hand-off serves.
#[cfg(test)]
fn round_cost_ms(window: usize) -> f64 {
    use crate::model::shared::verify_qmm;
    let cost = match (
        verify_qmm::nax_verify_handoff_active(),
        verify_qmm::nax_verify_handoff_is_port(),
    ) {
        (false, _) => VerifyCost::Classic,
        (true, false) => VerifyCost::Nax,
        (true, true) => VerifyCost::NaxPort,
    };
    round_cost_ms_for(cost, window)
}

/// Round cost of a `window`-row verify on the given curve.
fn round_cost_ms_for(cost: VerifyCost, window: usize) -> f64 {
    match cost {
        VerifyCost::Classic => round_cost_ms_classic(window),
        VerifyCost::Nax => round_cost_ms_nax(window),
        VerifyCost::NaxPort => round_cost_ms_nax_port(window),
    }
}

/// Per-position acceptance of one request's drafts, as decayed counts.
///
/// Position `j` is reached when the `j` drafts before it were accepted, so a
/// round that accepted `a` drafts of a window with `n` drafts observed
/// positions `0..=min(a, n - 1)`.
#[derive(Clone, Debug)]
struct WindowStats {
    seen: [f64; 8],
    hit: [f64; 8],
}

impl WindowStats {
    fn new() -> Self {
        Self {
            seen: [0.0; 8],
            hit: [0.0; 8],
        }
    }

    fn record(&mut self, verified_drafts: usize, accepted: usize) {
        for position in 0..verified_drafts.min(accepted + 1).min(self.seen.len()) {
            self.seen[position] = self.seen[position] * DECAY + 1.0;
            self.hit[position] =
                self.hit[position] * DECAY + if position < accepted { 1.0 } else { 0.0 };
        }
    }

    /// Smoothed acceptance rate per position. Each position is shrunk towards
    /// the rate of the position before it (the first towards `PRIOR_RATE`), so
    /// a position the request has not reached yet carries the last observed
    /// rate: drafts that keep being accepted earn the wider window, drafts that
    /// are not never do.
    fn rates(&self) -> [f64; 8] {
        let mut rates = [0.0; 8];
        let mut prior = PRIOR_RATE;
        for (position, rate) in rates.iter_mut().enumerate() {
            *rate =
                (self.hit[position] + prior * PRIOR_WEIGHT) / (self.seen[position] + PRIOR_WEIGHT);
            prior = *rate;
        }
        rates
    }

    /// Expected tokens committed by a round that verifies `window` rows: the
    /// anchor's successor plus each draft that survives every earlier one.
    fn expected_tokens(&self, window: usize) -> f64 {
        let rates = self.rates();
        let mut survival = 1.0;
        let mut tokens = 1.0;
        for rate in rates.iter().take(window.saturating_sub(1)) {
            survival *= rate;
            tokens += survival;
        }
        tokens
    }

    /// The window in `MIN_WINDOW..=max_window` with the best expected tokens
    /// per millisecond under `cost` (ms per round by window); the smaller
    /// window wins a tie.
    fn best_window(&self, max_window: usize, cost: impl Fn(usize) -> f64) -> usize {
        let mut best = MIN_WINDOW.min(max_window);
        let mut best_rate = 0.0;
        for window in MIN_WINDOW.min(max_window)..=max_window {
            let rate = self.expected_tokens(window) / cost(window);
            if rate > best_rate * 1.005 {
                best = window;
                best_rate = rate;
            }
        }
        best
    }
}

/// Milliseconds of one cohort round of `lanes` lanes verifying `total_rows`
/// rows in one row-packed forward. Fixed fit, never wall time: M5 Max, 27B
/// MXFP4, MLX 0.32.5 NAX, target verify at 512-4K context
/// (`dflash2-cohort-probe` sweep, 2026-11-03): 44.9 ms for 4 lanes x 4
/// rows, 67.1 for 4 x 5, 45.7 for 3 x 5, 64.9 for 3 x 6, 43.8 for 2 x 8.
/// Past 16 rows the projections leave the cheap NAX tile and the round
/// costs about 21 ms more; below that each lane adds about 3.5 ms and each
/// row about 0.4 ms. Only hosts with the NAX hand-off use it.
fn cohort_round_cost(lanes: usize, total_rows: usize) -> f64 {
    let step = if total_rows > 16 { 21.0 } else { 0.0 };
    31.0 + 3.5 * lanes.saturating_sub(1) as f64 + 0.4 * total_rows as f64 + step
}

/// Per-lane windows for one cohort round: the windows that maximize the
/// expected tokens all lanes commit per millisecond of `cost(lanes,
/// total_rows)`. Searched exhaustively for up to four lanes (the cost has a
/// step that one lane at a time cannot cross), by coordinate ascent from the
/// full window beyond that. A lane without statistics keeps the full window.
/// Deterministic for the same statistics; wider windows win ties.
fn cohort_windows(
    stats: &[Option<&WindowStats>],
    block: usize,
    cost: impl Fn(usize, usize) -> f64,
) -> Vec<usize> {
    let min = MIN_WINDOW.min(block);
    let lanes = stats.len();
    let expected: Vec<Vec<f64>> = stats
        .iter()
        .map(|s| {
            (0..=block)
                .map(|w| s.map_or(w as f64, |s| s.expected_tokens(w)))
                .collect()
        })
        .collect();
    let rate = |windows: &[usize]| {
        let tokens: f64 = windows
            .iter()
            .enumerate()
            .map(|(l, &w)| expected[l][w])
            .sum();
        tokens / cost(lanes, windows.iter().sum())
    };
    let choices = |lane: usize| if stats[lane].is_some() { min } else { block };
    let mut best = vec![block; lanes];
    let mut best_rate = rate(&best);
    if lanes <= 4 {
        let mut windows = vec![block; lanes];
        loop {
            let r = rate(&windows);
            if r > best_rate * 1.005 {
                best.clone_from(&windows);
                best_rate = r;
            }
            // Odometer from the full window down.
            let mut lane = 0;
            loop {
                if lane == lanes {
                    return best;
                }
                if windows[lane] > choices(lane) {
                    windows[lane] -= 1;
                    break;
                }
                windows[lane] = block;
                lane += 1;
            }
        }
    }
    for _ in 0..4 {
        let mut changed = false;
        for lane in 0..lanes {
            let current = best[lane];
            let mut pick = current;
            for window in choices(lane)..=block {
                best[lane] = window;
                let r = rate(&best);
                if r > best_rate * 1.005 {
                    pick = window;
                    best_rate = r;
                }
            }
            best[lane] = pick;
            changed |= pick != current;
        }
        if !changed {
            break;
        }
    }
    best
}

/// Rounds a request runs before it may leave DFlash2: the acceptance estimate
/// starts at `PRIOR_RATE`.
const HANDOFF_WARMUP_ROUNDS: u32 = 6;
/// How much faster the alternative route must look, on consecutive rounds,
/// before the request leaves DFlash2.
const HANDOFF_MARGIN: f64 = 1.05;
/// Tokens a request decodes on its handoff route before it probes DFlash2
/// again (`AX_MLX_DFLASH2_PROBE`). A probe that hands off again within
/// [`PROBE_FAILED_STINT_ROUNDS`] doubles the wait, up to the maximum; a longer
/// stint resets it.
const PROBE_COOLDOWN_MIN: usize = 128;
const PROBE_COOLDOWN_MAX: usize = 4096;
/// Warm-up of a probe. Its acceptance estimate starts fresh, so the content
/// now being written decides, not the content that caused the handoff.
const PROBE_WARMUP_ROUNDS: u32 = 3;
const PROBE_FAILED_STINT_ROUNDS: u32 = 16;
/// Rows one parked step may run through the target. A step past it cannot
/// show which rows were committed, so the parked capture is given up.
pub(super) const PARKED_STEP_MAX_ROWS: i32 = 64;
/// Per-step parked rows joined into one block.
const PARKED_BLOCK_STEPS: usize = 64;
const HANDOFF_VOTES: u32 = 3;
/// Rows of one MTP step at depth three: the anchor and three drafts.
const MTP_VERIFY_ROWS: usize = 4;
/// Share of a wide round that each row it drops at most saves. Measured: 6.2%
/// (35B-A3B, M5 Max), 8.2% (35B-A3B, M4 Pro), 8.4% (27B, M5 Max).
const MAX_ROW_SAVING: f64 = 0.05;

/// The route a request takes after it leaves DFlash2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HandoffTarget {
    /// The session's model MTP head runs the next steps.
    Mtp,
    /// No MTP for this request: the session's other routes (direct decode, or
    /// n-gram drafts when they find any).
    Direct,
}

impl HandoffTarget {
    /// Whether a request parked here probes DFlash2 again. Only direct decode:
    /// on code DFlash2 is 2.5x direct but only about 1.25x MTP, which does not
    /// repay the probes that fail on prose (M5 Max, 35B-A3B: probing from MTP
    /// measured 0.99x, from direct up to 1.5x with no prompt below 0.998x).
    pub(super) fn probes_back(self) -> bool {
        matches!(self, Self::Direct)
    }

    /// Telemetry code: 1 for MTP, 2 for direct.
    pub(super) fn code(self) -> u32 {
        match self {
            Self::Mtp => 1,
            Self::Direct => 2,
        }
    }
}

/// Cost of a round that verifies `window` rows relative to a four-row round,
/// for the handoff. Up to four rows cost the same; past four, each row a round
/// drops saves at most [`MAX_ROW_SAVING`] of the wider round, so wide rounds
/// are priced no higher than on any measured chip or model and code that keeps
/// its wide windows stays on DFlash2.
fn relative_round_cost(window: usize) -> f64 {
    let extra = window.saturating_sub(MTP_VERIFY_ROWS) as f64;
    1.0 / (1.0 - MAX_ROW_SAVING * extra).max(0.2)
}

/// Counts one round's vote and reports whether a request that has run
/// `rounds` rounds of its stint (`warmup` of them before any vote), the last
/// verifying `window` rows, should leave DFlash2 for
/// `target`, whose step costs `costs` gives. The decision reads only the
/// request's acceptance and the target's fixed cost ratios, never wall time: a
/// greedy request takes the same routes, and so produces the same tokens, on
/// every run. MTP is credited with DFlash2's own per-position acceptance,
/// which it matched or beat in every measured workload, so the estimate errs
/// towards staying.
fn handoff_due(
    stats: &WindowStats,
    votes: &mut u32,
    rounds: u32,
    warmup: u32,
    window: usize,
    target: HandoffTarget,
    costs: HandoffCosts,
) -> bool {
    if rounds < warmup {
        return false;
    }
    let dflash2 = stats.expected_tokens(window) / relative_round_cost(window);
    let alternative = match target {
        HandoffTarget::Mtp => stats.expected_tokens(MTP_VERIFY_ROWS) / costs.mtp_step,
        HandoffTarget::Direct => 1.0 / costs.direct_step,
    };
    if alternative > dflash2 * HANDOFF_MARGIN {
        *votes += 1;
    } else {
        *votes = 0;
    }
    *votes >= HANDOFF_VOTES
}

/// Most committed rows kept for the MTP head, as for the prefill warmup
/// (`mtp_warmup_cap`): the head's one attention layer gains little beyond.
const MTP_GAP_CAP_ROWS: usize = 256;

/// Committed rows the MTP head has not seen: the post-norm target hidden of
/// each committed position and the token that followed it. When MTP takes
/// over, [`MlxRunner::sync_mtp_after_dflash2`] appends them to the head cache
/// the prefill warmed, so the head resumes with its history instead of cold.
#[derive(Default)]
pub(super) struct MtpGap {
    /// Absolute position of the first kept row.
    start: usize,
    rows: usize,
    /// Per round: `[1, n, hidden]` evaluated rows and their `n` next tokens.
    rounds: std::collections::VecDeque<(MlxArray, Vec<u32>)>,
    /// Rows were lost (the cap, or a round without post-norm rows): rebuild
    /// the head cache from the kept rows instead of appending to it.
    broken: bool,
}

impl MtpGap {
    fn push(&mut self, position: usize, hidden: MlxArray, tokens: Vec<u32>) {
        if self.rows == 0 {
            self.start = position;
        } else if self.start + self.rows != position {
            self.mark_broken();
            self.start = position;
        }
        self.rows += tokens.len();
        self.rounds.push_back((hidden, tokens));
        while self.rows > MTP_GAP_CAP_ROWS && self.rounds.len() > 1 {
            if let Some((_, dropped)) = self.rounds.pop_front() {
                self.rows -= dropped.len();
                self.start += dropped.len();
                self.broken = true;
            }
        }
    }

    /// Rows committed without post-norm hidden (the tree verify path).
    fn mark_broken(&mut self) {
        self.rounds.clear();
        self.rows = 0;
        self.broken = true;
    }

    fn is_clean(&self) -> bool {
        self.rows == 0 && !self.broken
    }
}

/// The cooldown after a handoff: a probe that handed off again soon doubles
/// the previous one, anything else starts over.
fn next_cooldown(previous: usize, probed: bool, stint_rounds: u32) -> usize {
    if probed && stint_rounds <= PROBE_FAILED_STINT_ROUNDS {
        previous.saturating_mul(2).min(PROBE_COOLDOWN_MAX)
    } else {
        PROBE_COOLDOWN_MIN
    }
}

/// Target hidden rows of the tokens a parked request commits on its handoff
/// route, so a probe resumes the drafter with current context. Only the last
/// drafter window (plus one block) is kept; rows dropped from the front are
/// counted so the drafter's positions stay right.
#[derive(Default)]
pub(super) struct ParkedRows {
    /// Joined steps, oldest first.
    blocks: std::collections::VecDeque<MlxArray>,
    /// `[1, n, width]` bf16 rows of the steps since the last join.
    steps: Vec<MlxArray>,
    rows: usize,
    dropped: usize,
    /// A step's rows could not be told apart: the request stays parked.
    lost: bool,
}

impl ParkedRows {
    fn push(&mut self, rows: MlxArray, count: usize, keep: usize) {
        self.steps.push(rows);
        self.rows += count;
        if self.steps.len() >= PARKED_BLOCK_STEPS {
            let refs: Vec<&MlxArray> = self.steps.iter().collect();
            let block = contiguous(&concatenate(&refs, 1, None), None);
            // Materialize the block so the steps' layer outputs are released.
            if mlx_sys::try_async_eval(&[&block]).is_err() {
                self.lost = true;
                return;
            }
            self.blocks.push_back(block);
            self.steps.clear();
        }
        while let Some(front) = self.blocks.front() {
            let len = front.shape()[1] as usize;
            if self.rows - len < keep {
                break;
            }
            self.blocks.pop_front();
            self.rows -= len;
            self.dropped += len;
        }
    }

    /// All kept rows, oldest first.
    fn joined(&self) -> Option<MlxArray> {
        let refs: Vec<&MlxArray> = self.blocks.iter().chain(self.steps.iter()).collect();
        match refs.len() {
            0 => None,
            1 => Some(refs[0].clone()),
            _ => Some(concatenate(&refs, 1, None)),
        }
    }
}

/// A committed round moves past the MTP head's pending draft and skip state.
/// The head's KV cache is kept: the round's rows wait in [`MtpGap`].
/// What one DFlash2 round verifies: the anchor, its position and the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Dflash2RoundPlan {
    pub(super) primary: u32,
    pub(super) token_offset: usize,
    pub(super) window: usize,
    /// Output tokens the request may still emit when the round starts.
    pub(super) remaining: usize,
    ignore_eos: bool,
}

/// A round drafted ahead of its plan (`AX_MLX_DFLASH2_PREDRAFT`): the whole
/// lazy draft block for `primary` at `token_offset`, already submitted to the
/// GPU, and the drafter cursor to put back if the plan does not use it. The
/// verify window is cut from the block when the round runs.
pub(super) struct Dflash2PreDraft {
    primary: u32,
    token_offset: usize,
    drafted: MlxArray,
    cursor: crate::dflash2::DrafterCursor,
    draft_wall_us: u32,
    /// Candidate trace and tree verify: the draft's candidate table.
    candidates: Option<CandidateTraceCapture>,
    /// Tree verify: the draft tree over that table, already submitted.
    tree: Option<TreeLayout>,
}

/// `AX_MLX_DFLASH2_ROUND_TRACE=1`: one stderr line per DFlash2 round with the
/// host-side split of the round, for the host-overlap work.
fn round_trace_enabled() -> bool {
    crate::fastpath::dflash2_round_trace_enabled()
}

fn verifier_logit_pair(logits: &MlxArray, row: usize, ids: [u32; 2]) -> Option<[f32; 2]> {
    let shape = logits.shape();
    if shape.len() != 2 || row >= shape[0] as usize || ids.iter().any(|&id| id >= shape[1] as u32) {
        return None;
    }
    let row = row as i32;
    let logits = slice(logits, &[row, 0], &[row + 1, shape[1]], &[1, 1], None);
    let ids = MlxArray::from_raw_data(ids.as_ptr().cast(), 8, &[2], MlxDtype::Uint32);
    let pair = astype(
        &mlx_sys::take(&logits, &ids, 1, None),
        MlxDtype::Float32,
        None,
    );
    mlx_sys::try_eval(&[&pair]).ok()?;
    let scores = <[f32; 2]>::try_from(pair.data_f32()).ok()?;
    scores
        .iter()
        .all(|score| score.is_finite())
        .then_some(scores)
}

/// Cuts a drafted block to the round's verify window (lazy slice).
fn dflash2_window_ids(drafted: &MlxArray, window: usize) -> MlxArray {
    reshape(
        &slice(drafted, &[0, 0], &[1, window as i32 - 1], &[1, 1], None),
        &[window as i32 - 1],
        None,
    )
}

/// A verified round waiting for its commit: the verify clone, the evaluated
/// row argmax, the drafts and the captured hidden rows. A cohort pre-pass
/// stages one per request; `try_dflash2_decode` commits it when the request's
/// plan for the step still matches.
pub(super) struct Dflash2StagedVerify {
    plan: Dflash2RoundPlan,
    cursor: crate::dflash2::DrafterCursor,
    draft_wall_us: u32,
    clone_wall_us: u32,
    verify_wall_us: u32,
    /// Round trace only: verify graph build and eval wait inside `verify_wall_us`.
    verify_build_us: u32,
    eval_wall_us: u32,
    predrafted: bool,
    cohort_lanes: usize,
    probe_logits: Option<MlxArray>,
    verify_cache: MlxKVCache,
    predicted: Vec<u32>,
    drafts: Vec<u32>,
    hidden_all: MlxArray,
    post_norm: Option<MlxArray>,
    /// Candidate trace only: the candidate table of a solo draft.
    candidates: Option<CandidateTraceCapture>,
    /// A one-forward tree verify: `predicted` then holds every tree row's
    /// argmax and `drafts` the accepted path's draft tokens.
    tree: Option<Dflash2StagedTree>,
}

/// The verified tree of a solo round and the path its walk accepted.
pub(super) struct Dflash2StagedTree {
    rows: usize,
    forward: crate::model::draft_tree::TreeVerifyForward,
    /// Rows from the anchor down the accepted path.
    path: Vec<usize>,
    /// The accepted draft tokens, then the target's token after the path.
    tokens: Vec<u32>,
    /// Draft positions the candidate table offered.
    proposed: usize,
}

/// The lazy draft tree of a round and its submission to the GPU. `None` when
/// the table cannot carry a tree; the round then verifies its chain.
fn dflash2_submit_tree(
    rows: Option<i32>,
    candidates: Option<&CandidateTraceCapture>,
    drafted: &MlxArray,
) -> Option<TreeLayout> {
    let tree = candidates?.tree_layout(rows?)?;
    mlx_sys::try_async_eval(&[
        drafted,
        &tree.ids,
        &tree.depth,
        &tree.parent,
        &tree.tail_src,
        &tree.visible,
    ])
    .ok()?;
    Some(tree)
}

/// True when the last [`crate::dflash2::DRAFT_HEAD_RECENT_TOKENS`] tokens of
/// the request (prompt, output, then `next`) all lie in the draft head's
/// rows, so the next draft can skip the rest of the LM head.
fn dflash2_recent_text_in_draft_head(state: &RequestState, next: &[u32], vocab: i32) -> bool {
    let mut left = crate::dflash2::DRAFT_HEAD_RECENT_TOKENS;
    for part in [
        next,
        state.generated_tokens.as_slice(),
        state.prompt_prefix_tokens.as_slice(),
    ] {
        for &token in part.iter().rev().take(left) {
            if !crate::dflash2::draft_head_covers(token, vocab) {
                return false;
            }
        }
        left = left.saturating_sub(part.len());
        if left == 0 {
            break;
        }
    }
    true
}

/// A round's draft: the window ids, the drafter cursor before it, its build
/// time, and (when recorded) its candidate table and the tree grown from it.
type Dflash2TakenDraft = (
    MlxArray,
    crate::dflash2::DrafterCursor,
    u32,
    Option<CandidateTraceCapture>,
    Option<TreeLayout>,
);

/// What a tree verify left for the round.
enum TreeVerify {
    /// Verified and walked: commit it.
    Staged(Box<Dflash2StagedVerify>),
    /// The round ended here (declined or failed).
    Done(Option<Vec<u32>>),
    /// The model does not take a tree; nothing was written.
    Unsupported,
}

fn clear_mtp_proposal_after_dflash2_round(state: &mut RequestState) {
    clear_pending_mtp_proposal(state);
}

/// Logs why a step left the DFlash2 route and hands the step to the generic
/// routes.
fn decline(state: &mut RequestState, reason: &'static str) -> Option<Vec<u32>> {
    if super::route_evidence::enabled() {
        state.dflash2_decline_reason = Some(reason);
    }
    tracing::debug!(target: "ax_engine_mlx::dflash2", reason, "DFlash2 step declined");
    None
}

/// The linear verify fence already rebound the request cache. A failed read
/// cannot restore that cache, so this request fails instead of declining.
fn fail_linear_verify_fence(state: &mut RequestState, error: String) -> Option<Vec<u32>> {
    tracing::error!(
        target: "ax_engine_mlx::dflash2",
        %error,
        "DFlash2 linear verify fence failed; failing this request"
    );
    state.dflash2_verify_fence_error = Some(format!("DFlash2 linear verify fence failed: {error}"));
    None
}

/// Records the first MLX eval failure of a speculative step and logs it once.
fn note_mlx_eval_failure(slot: &RefCell<Option<String>>, error: &str) {
    if slot.borrow().is_some() {
        return;
    }
    tracing::warn!(
        target: "ax_engine_mlx::dflash2",
        error,
        "DFlash2 speculative evaluation failed; declining speculation"
    );
    *slot.borrow_mut() = Some(error.to_owned());
}

/// The greedy speculative walk, delegated to the shared core rule:
/// `drafts[i]` is checked against `predicted[i]`, the target's choice after
/// row `i` of the verify window. Returns how many drafts were accepted and the
/// committed tokens, or `None` (in release builds too) unless there is exactly
/// one prediction per draft plus the bonus prediction.
pub(crate) fn greedy_walk(drafts: &[u32], predicted: &[u32]) -> Option<(usize, Vec<u32>)> {
    ax_engine_core::speculation::greedy_verify(drafts, predicted).ok()
}

/// Cut a linear verify window the way the tree path does, before anything is
/// committed. `keep` is the anchor plus the emitted drafts, so the cache,
/// captured rows, and pending hidden stop at the tokens the caller emits.
fn linear_window_commit(
    new_tokens: &[u32],
    accepted: usize,
    budget: usize,
    eos: &[u32],
) -> (Vec<u32>, usize) {
    let (emitted, emitted_drafts) =
        ax_engine_core::speculation::limit_commit(new_tokens, accepted, budget, eos);
    (emitted, 1 + emitted_drafts)
}

/// Emit the opening marker as the next anchor, leaving it out of retained KV.
fn cut_at_think_entry(tokens: &mut Vec<u32>, accepted: usize, think_start: Option<u32>) -> usize {
    if let Some(index) = think_start.and_then(|open| tokens.iter().position(|&token| token == open))
    {
        tokens.truncate(index + 1);
        accepted.min(index)
    } else {
        accepted
    }
}

/// Draft rows that survive the EOS and output-budget cut. Acceptance telemetry
/// counts these, not the pre-cut greedy match, so it never credits a draft
/// past the cut. The emitted count is one higher (the target's bonus token).
fn committed_draft_count(pre_cut_accepted: usize, keep: usize) -> usize {
    keep.saturating_sub(1).min(pre_cut_accepted)
}

/// `AX_MLX_DFLASH2_TRACE_ACCEPT_CAP`: keeps at most `cap` accepted drafts of a
/// greedy walk (`tokens`: the accepted drafts, then the target's token) and
/// returns the new accepted count. An accepted draft is the target's choice
/// for its row, so the token left at the cut is still the target's own and
/// the round commits as if draft `cap` had been rejected.
fn cap_accepted_drafts(tokens: &mut Vec<u32>, accepted: usize, cap: Option<usize>) -> usize {
    match cap {
        Some(cap) if accepted > cap => {
            tokens.truncate(cap + 1);
            cap
        }
        _ => accepted,
    }
}

/// The `{"kind":"commit",...}` line of `AX_MLX_DFLASH2_CANDIDATE_TRACE`,
/// without a newline: the tokens a round emitted in order, how many of them
/// are committed drafts, how many drafts the verify matched before any cut,
/// and the rows it verified.
fn candidate_trace_commit_line(
    request: u64,
    tokens: &[u32],
    accepted_drafts: usize,
    matched_drafts: usize,
    window: usize,
) -> String {
    let tokens = tokens
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"kind\":\"commit\",\"request\":{request},\"tokens\":[{tokens}],\
         \"accepted_drafts\":{accepted_drafts},\"matched_drafts\":{matched_drafts},\
         \"window\":{window}}}"
    )
}

/// The append-mode file of `AX_MLX_DFLASH2_CANDIDATE_TRACE`, opened on the
/// first traced round. `None` when it cannot be opened (logged once).
fn candidate_trace_file(path: &str) -> Option<&'static Mutex<std::fs::File>> {
    static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    FILE.get_or_init(|| {
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            Ok(file) => Some(Mutex::new(file)),
            Err(error) => {
                tracing::warn!(
                    target: "ax_engine_mlx::dflash2",
                    path,
                    %error,
                    "cannot open AX_MLX_DFLASH2_CANDIDATE_TRACE; tracing is off"
                );
                None
            }
        }
    })
    .as_ref()
}

/// Logs the first candidate-trace failure of the process; later ones are
/// dropped. A trace failure never affects decoding.
fn warn_candidate_trace_once(error: &dyn std::fmt::Display) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            target: "ax_engine_mlx::dflash2",
            %error,
            "AX_MLX_DFLASH2_CANDIDATE_TRACE record failed; later failures are not logged"
        );
    }
}

/// Appends one committed round to the candidate trace as one write: a
/// `request_start` line when the round does not continue the request's
/// previous traced round, the draft's candidate table when the round has one
/// (solo drafts), and the commit line.
#[allow(clippy::too_many_arguments)]
fn record_candidate_trace_round(
    path: &str,
    request: u64,
    segment_start: bool,
    candidates: Option<&CandidateTraceCapture>,
    tokens: &[u32],
    accepted_drafts: usize,
    matched_drafts: usize,
    window: usize,
) {
    let Some(file) = candidate_trace_file(path) else {
        return;
    };
    let mut lines = String::new();
    if segment_start {
        lines.push_str(&format!(
            "{{\"kind\":\"request_start\",\"request\":{request}}}\n"
        ));
    }
    match candidates.map(CandidateTraceCapture::read) {
        Some(Ok(record)) => {
            lines.push_str(&record.json_line(request));
            lines.push('\n');
        }
        Some(Err(error)) => warn_candidate_trace_once(&error),
        None => {}
    }
    lines.push_str(&candidate_trace_commit_line(
        request,
        tokens,
        accepted_drafts,
        matched_drafts,
        window,
    ));
    lines.push('\n');
    match file.lock() {
        Ok(mut file) => {
            if let Err(error) = file.write_all(lines.as_bytes()) {
                warn_candidate_trace_once(&error);
            }
        }
        Err(error) => warn_candidate_trace_once(&error),
    }
}

fn cohort_predraft_anchor(
    drafts: &[u32],
    predicted: &[u32],
    remaining: usize,
    terminal_ids: &[u32],
) -> Option<(u32, usize)> {
    let (accepted, new_tokens) = greedy_walk(drafts, predicted)?;
    let (emitted, keep) = linear_window_commit(&new_tokens, accepted, remaining, terminal_ids);
    if remaining.saturating_sub(emitted.len()) < 2
        || emitted.iter().any(|token| terminal_ids.contains(token))
    {
        return None;
    }
    Some((*emitted.last()?, keep))
}

/// How the draft ids are read before verify.
#[derive(Clone, Copy)]
enum Dflash2DraftRead {
    /// Linear verify. The draft stays lazy so one later eval runs it with the
    /// target forward.
    Lazy,
    /// Tree verify. Runner-up ids are captured and the draft ids are read
    /// before any branch forward.
    Tree,
    /// Test-only: read the draft ids without runner-up capture.
    #[cfg(test)]
    EvalOnly,
}

/// Records the drafts that were actually committed, after the EOS and budget cut.
fn record_dflash2_committed_drafts(
    telemetry: &mut MtpTelemetry,
    drafted: usize,
    committed_drafts: usize,
) {
    telemetry.record_step(
        drafted,
        committed_drafts,
        &vec![MtpDraftSource::Mtp; drafted],
        None,
        committed_drafts,
    );
    telemetry.record_dflash2_drafts(drafted, committed_drafts);
}

/// Drafts one window. `pending_hidden` stays in place until the caller commits
/// a verified prefix. A failed capture or draft read restores the drafter cursor.
fn dflash2_draft_window(
    dflash: &mut Dflash2RequestState,
    primary: u32,
    target: &ModelWeights,
    block: i32,
    window: usize,
    read: Dflash2DraftRead,
) -> Result<(MlxArray, crate::dflash2::DrafterCursor), &'static str> {
    let Some(hidden) = dflash.pending_hidden.clone() else {
        return Err("no pending hidden rows");
    };
    let cursor = dflash.drafter.snapshot_cursor();
    if !dflash.started {
        dflash.drafter.seed_offset(dflash.skipped_rows as i32);
        dflash.started = true;
    }
    let capture_alternatives = matches!(read, Dflash2DraftRead::Tree);
    let drafted = if capture_alternatives {
        match dflash
            .drafter
            .draft_block_capturing_alternatives(primary, &hidden, target, block)
        {
            Ok(tokens) => tokens,
            // The drafter restored its own cursor. Restore again from the
            // pre-call snapshot so a partial runner-up write cannot stick.
            Err(_) => {
                dflash.restore_drafter_cursor(cursor);
                return Err("runner-up capture failed");
            }
        }
    } else {
        match dflash.drafter.draft_block(primary, &hidden, target, block) {
            Ok(tokens) => tokens,
            // Opt-in stage timing is the only read on this path. The drafter
            // restored its cursor; restore the pre-call snapshot too.
            // `pending_hidden` was cloned, not taken.
            Err(_) => {
                dflash.restore_drafter_cursor(cursor);
                return Err("linear draft evaluation failed");
            }
        }
    };
    let draft_arr = reshape(
        &slice(&drafted, &[0, 0], &[1, window as i32 - 1], &[1, 1], None),
        &[window as i32 - 1],
        None,
    );
    if !matches!(read, Dflash2DraftRead::Lazy) {
        // Fallible read of the draft ids. The request cache has not been written.
        // The drafter cursor has, so put it back when the read fails.
        if let Some(error) = crate::dflash2::take_dflash2_capture_verify_eval_error() {
            tracing::warn!(
                target: "ax_engine_mlx::dflash2",
                %error,
                "DFlash2 draft evaluation failed; declining speculation"
            );
            dflash.restore_drafter_cursor(cursor);
            return Err("tree verify evaluation failed");
        }
        if let Err(error) = mlx_sys::try_eval(&[&draft_arr]) {
            tracing::warn!(
                target: "ax_engine_mlx::dflash2",
                %error,
                "DFlash2 draft evaluation failed; declining speculation"
            );
            dflash.restore_drafter_cursor(cursor);
            return Err("tree verify evaluation failed");
        }
    }
    Ok((draft_arr, cursor))
}

/// Drafts one full block lazily from explicit context rows (the committed rows
/// of the round that just ended), for a pre-draft. Returns the block and the
/// pre-draft cursor; a failure leaves the drafter where it was.
fn dflash2_draft_block_from(
    dflash: &mut Dflash2RequestState,
    hidden: &MlxArray,
    primary: u32,
    target: &ModelWeights,
    block: i32,
) -> Option<(MlxArray, crate::dflash2::DrafterCursor)> {
    let cursor = dflash.drafter.snapshot_cursor();
    match dflash.drafter.draft_block(primary, hidden, target, block) {
        Ok(drafted) => Some((drafted, cursor)),
        Err(_) => {
            dflash.restore_drafter_cursor(cursor);
            None
        }
    }
}

/// Rolls a pre-draft back: the drafter cursor returns to where the round that
/// made it left off, and `pending_hidden` still holds the rows it consumed.
fn drop_dflash2_predraft(dflash: &mut Dflash2RequestState) {
    if let Some(predraft) = dflash.predraft.take() {
        dflash.restore_drafter_cursor(predraft.cursor);
    }
}

/// Drafts every cohort lane in one packed drafter graph
/// ([`crate::dflash2::Dflash2Drafter::draft_blocks_packed`]). Returns each
/// lane's lazy window ids with its pre-round cursor, or nothing (and no
/// change) when the lanes cannot share a graph; the caller then drafts each
/// lane alone.
fn dflash2_cohort_packed_drafts(
    lanes: &mut [(&mut RequestState, Dflash2RoundPlan)],
    target: &ModelWeights,
    block: i32,
) -> Vec<(usize, MlxArray, crate::dflash2::DrafterCursor)> {
    let eligible = lanes.len() >= 2
        && lanes.iter().all(|(state, _)| {
            state
                .dflash2
                .as_ref()
                .is_some_and(|dflash| dflash.pending_hidden.is_some())
        });
    if !eligible {
        return Vec::new();
    }
    let mut cursors = Vec::with_capacity(lanes.len());
    let mut started = Vec::with_capacity(lanes.len());
    let mut packed: Vec<(&mut crate::dflash2::Dflash2Drafter, u32, MlxArray)> =
        Vec::with_capacity(lanes.len());
    let mut windows = Vec::with_capacity(lanes.len());
    for (state, plan) in lanes.iter_mut() {
        let Some(dflash) = state.dflash2.as_mut() else {
            return Vec::new();
        };
        let Some(hidden) = dflash.pending_hidden.clone() else {
            return Vec::new();
        };
        cursors.push(dflash.drafter.snapshot_cursor());
        started.push(dflash.started);
        if !dflash.started {
            dflash.drafter.seed_offset(dflash.skipped_rows as i32);
            dflash.started = true;
        }
        windows.push(plan.window);
        packed.push((&mut dflash.drafter, plan.primary, hidden));
    }
    let Some(drafts) =
        crate::dflash2::Dflash2Drafter::draft_blocks_packed(&mut packed, target, block)
    else {
        drop(packed);
        for (((state, _), cursor), was_started) in lanes.iter_mut().zip(cursors).zip(started) {
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.restore_drafter_cursor(cursor);
                dflash.started = was_started;
            }
        }
        return Vec::new();
    };
    drafts
        .into_iter()
        .zip(windows)
        .zip(cursors)
        .enumerate()
        .map(|(idx, ((drafted, window), cursor))| {
            let draft_arr = reshape(
                &slice(&drafted, &[0, 0], &[1, window as i32 - 1], &[1, 1], None),
                &[window as i32 - 1],
                None,
            );
            (idx, draft_arr, cursor)
        })
        .collect()
}

/// Materialize a linear-verify cache clone. The request cache is not this clone.
fn try_linear_cache_eval(refs: &[&MlxArray]) -> Result<(), String> {
    if let Some(error) = crate::dflash2::take_dflash2_capture_verify_eval_error() {
        tracing::warn!(
            target: "ax_engine_mlx::dflash2",
            %error,
            "DFlash2 linear verify evaluation failed; declining speculation"
        );
        return Err(error);
    }
    if let Err(error) = mlx_sys::try_eval(refs) {
        tracing::warn!(
            target: "ax_engine_mlx::dflash2",
            %error,
            "DFlash2 linear verify evaluation failed; declining speculation"
        );
        return Err(error);
    }
    Ok(())
}

/// A draft was produced, then the verify outputs had the wrong shape.
/// Disable DFlash2 for the request and rewind the drafter cursor.
fn disable_dflash2_shape_mismatch(
    dflash: &mut Dflash2RequestState,
    cursor: crate::dflash2::DrafterCursor,
) {
    dflash.restore_drafter_cursor(cursor);
    dflash.disabled = true;
}

impl RequestState {
    /// False once DFlash2 gave up on this request.
    pub(super) fn dflash2_prefill_open(&self) -> bool {
        self.dflash2.as_ref().is_none_or(|state| !state.disabled)
    }
}

impl MlxRunner {
    pub(super) fn dflash2_prompt_ready(&self, state: &RequestState) -> bool {
        state.dflash2.as_ref().is_some_and(|dflash| {
            !dflash.disabled
                && !dflash.started
                && dflash.pending_hidden.is_some()
                && dflash.captured_rows == state.cache.seq_len()
        })
    }

    /// Capture at the exact trunk boundary, before later prompt forwards move it.
    pub(super) fn capture_dflash2_prefix(&self, state: &mut RequestState) {
        if !layer_capture::active() {
            return;
        }
        self.dflash2_finish_prefill_capture(state);
        if !self.prefix_cache.lock().enabled() {
            return;
        }
        let Some((dflash, weights)) = state.dflash2.as_ref().zip(self.dflash2.as_deref()) else {
            return;
        };
        if dflash.captured_rows != state.cache.seq_len() {
            return;
        }
        let hidden_bytes = dflash
            .pending_hidden
            .as_ref()
            .map_or(0, |hidden| hidden.nbytes() as u64);
        if hidden_bytes > self.prefix_cache.lock().policy.max_bytes {
            return;
        }
        if let Some(snapshot) =
            Dflash2PrefixSnapshot::capture(dflash, weights, self.cfg.compile_cache_identity)
        {
            state
                .dflash2_prefix_snapshots
                .insert(snapshot.offset, Arc::new(snapshot));
        }
    }

    pub(super) fn restore_dflash2_prefix(
        &self,
        state: &mut RequestState,
        snapshot: Option<&Dflash2PrefixSnapshot>,
    ) {
        state.dflash2 = snapshot
            .zip(self.dflash2.as_ref())
            .and_then(|(snapshot, weights)| {
                snapshot.restore(
                    weights.clone(),
                    self.cfg.compile_cache_identity,
                    state.cache.seq_len(),
                )
            });
    }

    /// Whether this request may use DFlash2: greedy, no logits processors, text
    /// only, and a drafter is loaded.
    pub(super) fn dflash2_request_eligible(
        &self,
        sampling: MlxSamplingParams,
        is_greedy: bool,
        has_media: bool,
    ) -> bool {
        self.dflash2.is_some()
            && !has_media
            && is_greedy
            && sampling.temperature <= 0.0
            && !sampling.uses_logits_processors()
            && !sampling.json_grammar_active
            && self.cfg.linear_attention.is_some()
    }

    /// Layers whose outputs the drafter conditions on.
    pub(super) fn dflash2_capture_layers(&self) -> Option<Vec<usize>> {
        self.dflash2
            .as_ref()
            .map(|weights| weights.config().target_layer_ids.clone())
    }

    /// Starts the accumulating capture for one prefill item.
    pub(super) fn dflash2_begin_prefill_capture(&self) -> Option<layer_capture::LayerCaptureGuard> {
        let layers = self.dflash2_capture_layers()?;
        Some(layer_capture::capture_layers_accumulating(
            &layers,
            self.dflash2_window_rows(),
        ))
    }

    pub(super) fn dflash2_window_rows(&self) -> i32 {
        self.dflash2
            .as_ref()
            .map_or(0, |weights| weights.config().sliding_window - 1)
    }

    /// Called at the end of a prefill item run under an accumulating capture
    /// scope: stores the captured rows, or disables DFlash2 for the request when
    /// they do not account for exactly the tokens in the cache.
    pub(super) fn dflash2_finish_prefill_capture(&self, state: &mut RequestState) {
        let Some(weights) = self.dflash2.as_ref() else {
            return;
        };
        let captured = layer_capture::take_accumulated();
        let cache_rows = state.cache.seq_len();
        let dflash = state
            .dflash2
            .get_or_insert_with(|| Dflash2RequestState::new(weights.clone()));
        let Some((tails, item_rows)) = captured else {
            // No forward ran under the scope: only a cache that did not move
            // (an empty quantum) leaves the request intact.
            if cache_rows != dflash.captured_rows {
                tracing::debug!(
                    target: "ax_engine_mlx::dflash2",
                    cache_rows,
                    captured = dflash.captured_rows,
                    "DFlash2 prefill item captured no rows for a cache that moved; disabled"
                );
                dflash.disabled = true;
            }
            return;
        };
        let item_rows = item_rows as usize;
        if item_rows == cache_rows {
            // The item covered the whole cache: a first item, or a recompute.
            dflash.reset();
        } else if dflash.disabled || dflash.captured_rows + item_rows != cache_rows {
            tracing::debug!(
                target: "ax_engine_mlx::dflash2",
                item_rows,
                cache_rows,
                captured = dflash.captured_rows,
                "DFlash2 prefill rows do not account for the cache; disabled"
            );
            dflash.disabled = true;
            return;
        }
        let refs: Vec<&MlxArray> = tails.iter().collect();
        let joined = astype(&concatenate(&refs, 2, None), MlxDtype::Bfloat16, None);
        dflash.append_prompt_rows(joined, item_rows, self.dflash2_window_rows());
    }

    /// One DFlash2 round, or `None` when this step must take another route.
    pub(super) fn try_dflash2_decode(
        &self,
        state: &mut RequestState,
        input_tokens: &[u32],
        sampling: MlxSamplingParams,
        is_greedy: bool,
        options: &DecodeOneOptions<'_>,
    ) -> Option<Vec<u32>> {
        // A failed cohort fence left this cache untrustworthy; decode_one
        // fails the request.
        if state.dflash2_verify_fence_error.is_some() {
            return None;
        }
        let plan = match self.dflash2_plan_round(state, input_tokens, sampling, is_greedy, options)
        {
            Ok(plan) => plan,
            Err(declined) => {
                let staged = state.dflash2_staged.take().map(|staged| staged.cursor);
                if let Some(dflash) = state.dflash2.as_mut() {
                    dflash.discard_uncommitted_round(staged);
                    if state.ngram_in_think
                        && self.dflash2_budget_active(options)
                        && dflash.handed_off.is_none()
                        && !dflash.disabled
                        && dflash.pending_hidden.is_some()
                        && dflash.captured_rows == state.cache.seq_len()
                    {
                        dflash.park_for_retry(self.dflash2_handoff_target());
                    }
                }
                return declined;
            }
        };
        if round_trace_enabled()
            && let Some(dflash) = state.dflash2.as_mut()
        {
            dflash.trace_entry = Some(Instant::now());
        }
        // A cohort pre-pass already verified this round with other requests.
        if let Some(staged) = state.dflash2_staged.take() {
            // The cohort may have picked another window for this round.
            if staged.plan.primary == plan.primary && staged.plan.token_offset == plan.token_offset
            {
                return self.commit_dflash2_round(state, staged, options);
            }
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.discard_uncommitted_round(Some(staged.cursor));
            }
        }
        let verify_len = plan.window;
        let primary = plan.primary;
        let token_offset = plan.token_offset;
        let window = plan.window;
        let cfg = self.dflash2.as_ref().map(|weights| weights.config())?;
        let handoff_target = self.dflash2_handoff_target();

        // --- Draft (lazy) ---------------------------------------------------
        // `pending_hidden` is cloned, not taken. A failed capture or verify
        // restores the drafter cursor and leaves the hidden rows for the next
        // round. Only a committed prefix replaces them.
        let draft_started = Instant::now();
        let tree = crate::fastpath::tree_verify_enabled();
        // The previous round may have drafted this one already (and submitted
        // it); a pre-draft for another anchor or position is rolled back.
        let predrafted = if tree {
            if let Some(dflash) = state.dflash2.as_mut() {
                drop_dflash2_predraft(dflash);
            }
            None
        } else {
            Self::take_dflash2_predraft(state, &plan)
        };
        let was_predrafted = predrafted.is_some();
        let (draft_arr, cursor, draft_wall_us, candidates, draft_tree) = match predrafted {
            Some(predrafted) => predrafted,
            None => {
                let head_subset = dflash2_recent_text_in_draft_head(
                    state,
                    &[primary],
                    self.cfg.vocab_size as i32,
                );
                let dflash = state.dflash2.as_mut()?;
                dflash.drafter.set_head_subset(head_subset);
                let read = if tree {
                    Dflash2DraftRead::Tree
                } else {
                    Dflash2DraftRead::Lazy
                };
                let (draft_arr, cursor) = match dflash2_draft_window(
                    dflash,
                    primary,
                    &self.weights,
                    cfg.block_size,
                    window,
                    read,
                ) {
                    Ok(drafted) => drafted,
                    Err(reason) => {
                        dflash.park_for_retry(handoff_target);
                        return decline(state, reason);
                    }
                };
                // Hand the drafter to the GPU now: the verify graph below
                // chains on the lazy draft tokens, so the GPU drafts while the
                // host builds and MLX encodes the 64-layer verify forward. The
                // round's eval then only waits for the verify. Off the fast
                // path (tree verify) the draft is read eagerly anyway. A
                // submission error surfaces at that eval.
                let candidates = dflash.drafter.take_candidate_trace();
                let draft_tree = if tree {
                    None
                } else {
                    dflash2_submit_tree(self.dflash2_tree_rows(), candidates.as_ref(), &draft_arr)
                };
                if !tree
                    && draft_tree.is_none()
                    && crate::fastpath::dflash2_async_draft_enabled()
                    && let Err(error) = mlx_sys::try_async_eval(&[&draft_arr])
                {
                    // Nothing of this round reached the request cache yet.
                    tracing::warn!(
                        target: "ax_engine_mlx::dflash2",
                        %error,
                        "DFlash2 draft submission failed; declining speculation"
                    );
                    dflash.restore_drafter_cursor(cursor);
                    dflash.park_for_retry(handoff_target);
                    return decline(state, "draft submission failed");
                }
                (
                    draft_arr,
                    cursor,
                    elapsed_us(draft_started),
                    candidates,
                    draft_tree,
                )
            }
        };

        // --- Verify (one target forward over [anchor, drafts] with hidden capture)
        let anchor_data = [primary];
        let anchor_arr = MlxArray::from_raw_data(
            anchor_data.as_ptr() as *const u8,
            4,
            &[1_i32],
            MlxDtype::Uint32,
        );
        let ids_1d = concatenate(&[&anchor_arr, &draft_arr], 0, None);

        let _target_verify_fast_scope = crate::fastpath::scoped_qwen_linear_mtp_target_verify(true);
        let _target_verify_scope = crate::fastpath::scoped_qwen_linear_mtp_exact(false);
        let _verify_qmm_scope = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(true);

        if crate::fastpath::tree_verify_enabled() {
            match self.try_dflash2_tree_verify(
                state,
                primary,
                &draft_arr,
                token_offset,
                options,
                draft_wall_us,
            ) {
                Ok(Some(tokens)) => {
                    self.finish_dflash2_round(state, window);
                    return Some(tokens);
                }
                Ok(None) => {}
                // Logged once at the eval site. Request KV was not written.
                // Restore the drafter and capture the generic fallback step.
                Err(()) => {
                    if let Some(dflash) = state.dflash2.as_mut() {
                        dflash.restore_drafter_cursor(cursor);
                        dflash.park_for_retry(handoff_target);
                    }
                    return decline(state, "tree verify evaluation failed");
                }
            }
        }

        // The MTP head can only take over warm if it gets these rows.
        let keep_post_norm = handoff_target == HandoffTarget::Mtp;
        // A tree spends the whole block's rows: a round whose plan cut the
        // window (output budget, context cap, window policy) verifies the
        // chain of that window instead.
        if let Some(tree_layout) = draft_tree.filter(|_| window == cfg.block_size as usize) {
            match self.verify_dflash2_tree(
                state,
                &plan,
                tree_layout,
                &draft_arr,
                cursor.clone(),
                draft_wall_us,
                was_predrafted,
                keep_post_norm,
                candidates.clone(),
            ) {
                TreeVerify::Staged(staged) => {
                    return self.commit_dflash2_round(state, *staged, options);
                }
                TreeVerify::Done(result) => return result,
                // The model or a layer does not take a tree: verify the chain.
                TreeVerify::Unsupported => {}
            }
        }

        // Linear-attention state cannot be trimmed: verify on a clone that
        // records the prefix tape, then adopt, restore or replay it.
        let clone_started = Instant::now();
        let mut verify_cache = state.cache.clone();
        verify_cache.begin_linear_prefix_capture(1);
        let clone_wall_us = elapsed_us(clone_started);

        let verify_started = Instant::now();
        let capture = layer_capture::capture_layers(&cfg.target_layer_ids);
        let (logits_all, post_norm) = crate::model::forward_all_positions_with_post_norm_ids(
            &self.cfg,
            &self.weights,
            &ids_1d,
            verify_len,
            &mut verify_cache,
            token_offset,
            false,
        );
        let captured = layer_capture::take();
        drop(capture);
        verify_cache.advance(verify_len);
        if verify_cache.hard_cap_exhausted() {
            // The clone can need a copy-on-write or draft page that the
            // committed singleton does not. Keep the live cache and retry
            // after capturing the fallback step.
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.restore_drafter_cursor(cursor);
                dflash.park_for_retry(handoff_target);
            }
            return decline(state, "linear verify exceeds the KV block cap");
        }
        let Some(captured) = captured else {
            // The layers ran outside `layer_forward`: nothing was captured, so
            // the drafter cannot continue. Decode normally from here.
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.disabled = true;
            }
            return None;
        };
        let cache_rebound = crate::fastpath::mtp_rebind_verify_fa_enabled()
            && state
                .cache
                .rebind_contiguous_attention_storage_from(&verify_cache);
        let predicted_arr = argmax(&logits_all, None);
        let refs: Vec<&MlxArray> = captured.iter().collect();
        let hidden_all = astype(&concatenate(&refs, 2, None), MlxDtype::Bfloat16, None);
        // A successful rebind published verifier K/V into the request cache, so
        // a fence failure then leaves it untrustworthy and must fail the request.
        // Without a rebind the request cache is untouched and the round can decline.
        // The logits come from `post_norm`, so evaluating it costs nothing and
        // keeps no part of the verify graph alive.
        let verify_build_us = elapsed_us(verify_started);
        let eval_started = Instant::now();
        let fence_error = crate::dflash2::take_dflash2_capture_verify_eval_error().or_else(|| {
            if keep_post_norm {
                mlx_sys::try_eval(&[&predicted_arr, &hidden_all, &draft_arr, &post_norm]).err()
            } else {
                mlx_sys::try_eval(&[&predicted_arr, &hidden_all, &draft_arr]).err()
            }
        });
        if let Some(error) = fence_error {
            if cache_rebound {
                return fail_linear_verify_fence(state, error);
            }
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.restore_drafter_cursor(cursor);
                dflash.park_for_retry(handoff_target);
            }
            return decline(state, "linear verify evaluation failed");
        }
        let eval_wall_us = elapsed_us(eval_started);
        let verify_wall_us = elapsed_us(verify_started);
        let predicted: Vec<u32> = predicted_arr.data_u32().to_vec();
        let drafts_owned: Vec<u32> = draft_arr.data_u32().to_vec();

        let staged = Dflash2StagedVerify {
            plan,
            cursor,
            draft_wall_us,
            clone_wall_us,
            verify_wall_us,
            verify_build_us,
            eval_wall_us,
            predrafted: was_predrafted,
            cohort_lanes: 1,
            probe_logits: dflash2_logit_probe().map(|_| logits_all),
            verify_cache,
            predicted,
            drafts: drafts_owned,
            hidden_all,
            post_norm: keep_post_norm.then_some(post_norm),
            candidates,
            tree: None,
        };
        self.commit_dflash2_round(state, staged, options)
    }

    /// Verifies a solo round's draft tree in one target forward and walks it.
    /// The request cache is written only by the K/V rebind, as in the chain
    /// round.
    #[allow(clippy::too_many_arguments)]
    fn verify_dflash2_tree(
        &self,
        state: &mut RequestState,
        plan: &Dflash2RoundPlan,
        tree: TreeLayout,
        draft_arr: &MlxArray,
        cursor: crate::dflash2::DrafterCursor,
        draft_wall_us: u32,
        predrafted: bool,
        keep_post_norm: bool,
        candidates: Option<CandidateTraceCapture>,
    ) -> TreeVerify {
        let Some(cfg) = self.dflash2.as_ref().map(|weights| weights.config()) else {
            return TreeVerify::Unsupported;
        };
        let handoff_target = self.dflash2_handoff_target();
        let token_offset = plan.token_offset;
        let rows = tree.rows as usize;
        let park_cursor = cursor.clone();
        let park = move |state: &mut RequestState| {
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.restore_drafter_cursor(park_cursor);
                dflash.park_for_retry(handoff_target);
            }
        };

        let clone_started = Instant::now();
        let mut verify_cache = state.cache.clone();
        verify_cache.begin_linear_prefix_capture(1);
        let clone_wall_us = elapsed_us(clone_started);

        let verify_started = Instant::now();
        let capture = layer_capture::capture_layers(&cfg.target_layer_ids);
        let forward = crate::model::draft_tree::forward_tree_verify(
            &self.cfg,
            &self.weights,
            &tree,
            &mut verify_cache,
            token_offset,
        );
        let captured = layer_capture::take();
        drop(capture);
        let (Some(forward), Some(captured)) = (forward, captured) else {
            // Nothing reached the request cache; the clone is dropped.
            return TreeVerify::Unsupported;
        };
        verify_cache.advance(rows);
        if verify_cache.hard_cap_exhausted() {
            park(state);
            return TreeVerify::Done(decline(state, "tree verify exceeds the KV block cap"));
        }
        let cache_rebound = crate::fastpath::mtp_rebind_verify_fa_enabled()
            && state
                .cache
                .rebind_contiguous_attention_storage_from(&verify_cache);
        let predicted_arr = argmax(&forward.logits, None);
        let refs: Vec<&MlxArray> = captured.iter().collect();
        let hidden_all = astype(&concatenate(&refs, 2, None), MlxDtype::Bfloat16, None);
        let verify_build_us = elapsed_us(verify_started);
        let eval_started = Instant::now();
        let fence_error = crate::dflash2::take_dflash2_capture_verify_eval_error().or_else(|| {
            let mut targets = vec![
                &predicted_arr,
                &hidden_all,
                draft_arr,
                &tree.ids,
                &tree.parent,
            ];
            if keep_post_norm {
                targets.push(&forward.post_norm);
            }
            mlx_sys::try_eval(&targets).err()
        });
        if let Some(error) = fence_error {
            if cache_rebound {
                return TreeVerify::Done(fail_linear_verify_fence(state, error));
            }
            park(state);
            return TreeVerify::Done(decline(state, "tree verify evaluation failed"));
        }
        let eval_wall_us = elapsed_us(eval_started);
        let verify_wall_us = elapsed_us(verify_started);
        let predicted: Vec<u32> = predicted_arr.data_u32().to_vec();
        let ids: Vec<u32> = tree.ids.data_u32().to_vec();
        let parent_f32 = astype(&tree.parent, MlxDtype::Float32, None);
        if let Err(error) = mlx_sys::try_eval(&[&parent_f32]) {
            if cache_rebound {
                return TreeVerify::Done(fail_linear_verify_fence(state, error));
            }
            park(state);
            return TreeVerify::Done(decline(state, "tree verify evaluation failed"));
        }
        let parent: Vec<i32> = parent_f32.data_f32().iter().map(|v| *v as i32).collect();
        let Some(walk) = crate::dflash2_tree::accepted_path(&ids, &parent, &predicted) else {
            if cache_rebound {
                return TreeVerify::Done(fail_linear_verify_fence(
                    state,
                    "tree verify returned mismatched rows".to_owned(),
                ));
            }
            park(state);
            return TreeVerify::Done(decline(state, "tree verify returned mismatched rows"));
        };
        let proposed = candidates.as_ref().map_or(
            plan.window.saturating_sub(1),
            CandidateTraceCapture::positions,
        );
        let drafts: Vec<u32> = walk.tokens[..walk.tokens.len() - 1].to_vec();
        TreeVerify::Staged(Box::new(Dflash2StagedVerify {
            plan: Dflash2RoundPlan {
                primary: plan.primary,
                token_offset: plan.token_offset,
                window: plan.window,
                remaining: plan.remaining,
                ignore_eos: plan.ignore_eos,
            },
            cursor,
            draft_wall_us,
            clone_wall_us,
            verify_wall_us,
            verify_build_us,
            eval_wall_us,
            predrafted,
            cohort_lanes: 1,
            probe_logits: None,
            verify_cache,
            predicted,
            drafts,
            hidden_all,
            post_norm: keep_post_norm.then(|| forward.post_norm.clone()),
            candidates,
            tree: Some(Dflash2StagedTree {
                rows,
                forward,
                path: walk.path,
                tokens: walk.tokens,
                proposed,
            }),
        }))
    }

    /// The checks, window and anchor of the next DFlash2 round. `Err` carries
    /// what `try_dflash2_decode` returns when the step takes another route.
    pub(super) fn dflash2_plan_round(
        &self,
        state: &mut RequestState,
        input_tokens: &[u32],
        sampling: MlxSamplingParams,
        is_greedy: bool,
        options: &DecodeOneOptions<'_>,
    ) -> Result<Dflash2RoundPlan, Option<Vec<u32>>> {
        let Some(weights) = self.dflash2.as_ref() else {
            return Err(None);
        };
        let Some(ctx) = options.request_context else {
            return Err(decline(state, "no request context"));
        };
        if !self.dflash2_request_eligible(sampling, is_greedy, false) {
            return Err(decline(state, "request not eligible"));
        }
        if state.think_soft_close_armed || state.pending_direct.is_some() {
            return Err(decline(state, "think close armed or direct token pending"));
        }
        if !(crate::fastpath::mtp_relaxed_target_verify_enabled()
            && crate::fastpath::mtp_linear_projected_replay_enabled())
        {
            return Err(decline(state, "relaxed projected-replay verify is off"));
        }
        let cfg = weights.config();
        let block = cfg.block_size as usize;
        let remaining = ctx.max_output_tokens.saturating_sub(ctx.generated_len) as usize;
        // The last tokens of the budget decode directly: a round commits several.
        if remaining < 2 {
            return Err(decline(state, "output budget exhausted"));
        }
        if state.ngram_in_think && self.dflash2_budget_active(options) {
            return Err(decline(state, "think budget requires single-token decode"));
        }
        let Some(primary) = state
            .next_model_last_token
            .or_else(|| input_tokens.last().copied())
        else {
            return Err(decline(state, "no anchor token"));
        };
        let token_offset = state.cache.seq_len();
        if state
            .dflash2
            .as_ref()
            .is_some_and(|dflash| dflash.handed_off.is_some())
            && !self.resume_dflash2(state)
        {
            return Err(decline(state, "parked on the handoff route"));
        }
        match state.dflash2.as_ref() {
            None => return Err(decline(state, "no captured prompt state")),
            Some(dflash) if dflash.disabled => {
                return Err(decline(state, "disabled for this request"));
            }
            Some(dflash) if dflash.pending_hidden.is_none() => {
                return Err(decline(state, "no pending hidden rows"));
            }
            Some(dflash) if dflash.captured_rows != token_offset => {
                tracing::debug!(
                    target: "ax_engine_mlx::dflash2",
                    captured = dflash.captured_rows,
                    cache = token_offset,
                    "DFlash2 captured rows disagree with the cache"
                );
                return Err(decline(state, "captured rows disagree with the cache"));
            }
            Some(_) => {}
        }

        // How many rows to verify: pinned, or the policy's pick for this request.
        let window = state
            .dflash2
            .as_ref()
            .map_or(block, |dflash| self.dflash2_next_window(dflash, block));
        Ok(Dflash2RoundPlan {
            primary,
            token_offset,
            window,
            remaining,
            ignore_eos: ctx.ignore_eos,
        })
    }

    fn dflash2_budget_active(&self, options: &DecodeOneOptions<'_>) -> bool {
        options.request_context.is_some_and(|ctx| {
            think_budget_single_token_required(
                self.cfg.think_end_token_id,
                ctx.max_think_tokens,
                ctx.answer_reserve_tokens,
            )
        })
    }

    /// The round-cost curve of this target's verify: the NAX curves apply
    /// when the hand-off (stock MLX `qmv_nax`, or AX's port for MX-format
    /// packs) serves its projections. The port leaves affine projections on
    /// AX's kernels, where the classic curve still holds.
    fn dflash2_verify_cost(&self) -> VerifyCost {
        use crate::model::shared::verify_qmm;
        if !verify_qmm::nax_verify_handoff_active() {
            return VerifyCost::Classic;
        }
        if !verify_qmm::nax_verify_handoff_is_port() {
            return VerifyCost::Nax;
        }
        // Every layer's output projection must take the port, or part of the
        // forward still pays the classic per-row cost.
        let mut projections = self
            .weights
            .layers
            .iter()
            .filter_map(|layer| layer.down_proj.as_ref().or(layer.o_proj.as_ref()))
            .peekable();
        if projections.peek().is_some() && projections.all(verify_qmm::nax_verify_handoff_serves) {
            VerifyCost::NaxPort
        } else {
            VerifyCost::Classic
        }
    }

    /// Verify window a round at this point would take: pinned, the dense full
    /// block, or the policy's pick for the request's acceptance so far.
    fn dflash2_next_window(&self, dflash: &Dflash2RequestState, block: usize) -> usize {
        match crate::fastpath::dflash2_window_override() {
            Some(rows) => pinned_window(rows, block),
            None => {
                let cost = self.dflash2_verify_cost();
                if dense_full_window(self.cfg.moe_expert_count, cost) {
                    block
                } else {
                    dflash
                        .window_stats
                        .best_window(block, |window| round_cost_ms_for(cost, window))
                }
            }
        }
    }

    /// Drafts the next round from the rows this round committed and submits
    /// the drafter graph now, so it runs while the commit, the engine step and
    /// the next step's planning happen on the host (`AX_MLX_DFLASH2_PREDRAFT`).
    /// Nothing is pre-drafted when the request is leaving DFlash2, its budget
    /// ends, or a cohort pre-pass already drafted it.
    /// Rows of the draft tree a round of this model verifies, or `None` for
    /// the chain.
    fn dflash2_tree_rows(&self) -> Option<i32> {
        crate::dflash2_tree::tree_rows()
            .filter(|_| crate::model::draft_tree::model_takes_tree(&self.cfg, &self.weights))
    }

    fn predraft_dflash2_round(
        &self,
        state: &mut RequestState,
        hidden: &MlxArray,
        next_primary: u32,
        next_offset: usize,
        remaining_after: usize,
        // Tokens emitted since `state.generated_tokens` was last extended,
        // ending with `next_primary`; `None` when the caller does not have
        // them, which keeps the draft on the whole LM head.
        emitted: Option<&[u32]>,
    ) {
        if !crate::fastpath::dflash2_predraft_enabled()
            || crate::fastpath::tree_verify_enabled()
            || remaining_after < 2
            || state.think_soft_close_armed
            || state.pending_direct.is_some()
        {
            return;
        }
        let Some(cfg) = self.dflash2.as_ref().map(|weights| weights.config()) else {
            return;
        };
        let head_subset = emitted.is_some_and(|emitted| {
            dflash2_recent_text_in_draft_head(state, emitted, self.cfg.vocab_size as i32)
        });
        let tree_rows = self.dflash2_tree_rows();
        let Some(dflash) = state.dflash2.as_mut() else {
            return;
        };
        if dflash.disabled || dflash.handed_off.is_some() || dflash.predraft.is_some() {
            return;
        }
        dflash.drafter.set_head_subset(head_subset);
        let started = Instant::now();
        let Some((drafted, cursor)) =
            dflash2_draft_block_from(dflash, hidden, next_primary, &self.weights, cfg.block_size)
        else {
            return;
        };
        let candidates = dflash.drafter.take_candidate_trace();
        let tree = dflash2_submit_tree(tree_rows, candidates.as_ref(), &drafted);
        if tree.is_none() && mlx_sys::try_async_eval(&[&drafted]).is_err() {
            dflash.restore_drafter_cursor(cursor);
            return;
        }
        dflash.predraft = Some(Dflash2PreDraft {
            primary: next_primary,
            token_offset: next_offset,
            drafted,
            cursor,
            draft_wall_us: elapsed_us(started),
            candidates,
            tree,
        });
    }

    /// Takes the pre-draft that matches `plan`, cut to its window; any other
    /// pre-draft is rolled back. Returns the window ids, the pre-draft cursor,
    /// its build time and (candidate trace only) its candidate table.
    fn take_dflash2_predraft(
        state: &mut RequestState,
        plan: &Dflash2RoundPlan,
    ) -> Option<Dflash2TakenDraft> {
        let dflash = state.dflash2.as_mut()?;
        let predraft = dflash.predraft.take()?;
        if predraft.primary == plan.primary && predraft.token_offset == plan.token_offset {
            let ids = dflash2_window_ids(&predraft.drafted, plan.window);
            Some((
                ids,
                predraft.cursor,
                predraft.draft_wall_us,
                predraft.candidates,
                predraft.tree,
            ))
        } else {
            dflash.restore_drafter_cursor(predraft.cursor);
            None
        }
    }

    /// Accepts and commits one verified round (solo or cohort).
    fn commit_dflash2_round(
        &self,
        state: &mut RequestState,
        staged: Dflash2StagedVerify,
        options: &DecodeOneOptions<'_>,
    ) -> Option<Vec<u32>> {
        let Dflash2StagedVerify {
            plan,
            cursor,
            draft_wall_us,
            clone_wall_us,
            verify_wall_us,
            verify_build_us,
            eval_wall_us,
            predrafted,
            cohort_lanes,
            probe_logits,
            mut verify_cache,
            predicted,
            drafts: drafts_owned,
            hidden_all,
            post_norm,
            candidates,
            tree,
        } = staged;
        let Dflash2RoundPlan {
            primary,
            token_offset,
            window,
            ..
        } = plan;
        let verify_len = window;
        let remaining = options.request_context.map_or(0, |ctx| {
            ctx.max_output_tokens.saturating_sub(ctx.generated_len) as usize
        });
        let drafts: &[u32] = &drafts_owned;
        // Draft positions the round offered: a tree commits one of its paths,
        // so its `drafts` is only what the walk accepted.
        let proposed = tree.as_ref().map_or(drafts.len(), |tree| tree.proposed);
        let walk = match tree.as_ref() {
            // The walk ran when the tree was verified: `drafts` is the path.
            Some(tree) => Some((drafts.len(), tree.tokens.clone())),
            None if predicted.len() == verify_len => greedy_walk(drafts, &predicted),
            None => None,
        };
        let Some((accepted, mut new_tokens)) = walk else {
            // Cannot happen for a well-formed verify. Rewind the drafter and
            // leave DFlash2. Full-attention rebind, when it ran, stays.
            if let Some(dflash) = state.dflash2.as_mut() {
                disable_dflash2_shape_mismatch(dflash, cursor);
            }
            return None;
        };
        // Measurement aid (solo rounds): commit fewer drafts than the verify
        // matched. Everything below sees a round whose draft `cap` missed.
        let matched_drafts = accepted;
        let accepted = if cohort_lanes == 1 && tree.is_none() {
            cap_accepted_drafts(
                &mut new_tokens,
                accepted,
                crate::fastpath::dflash2_trace_accept_cap(),
            )
        } else {
            accepted
        };
        let accept_capped = accepted < matched_drafts;
        let think_start = self
            .cfg
            .think_start_token_id
            .filter(|_| self.dflash2_budget_active(options));
        let accepted = cut_at_think_entry(&mut new_tokens, accepted, think_start);

        // --- Accept and commit ---------------------------------------------
        // Cut at EOS and the output budget before commit. Adopting the full
        // window would leave KV, GDN state, and captured rows for drafts the
        // caller never emits. `keep == verify_len` is the only full adopt.
        let (emitted, keep) =
            linear_window_commit(&new_tokens, accepted, remaining, options.terminal_token_ids);
        let trace_enabled = round_trace_enabled();
        let tape_layers = if trace_enabled {
            (0..self.weights.layers.len())
                .filter(|&layer| verify_cache.linear_mtp_tape_stash(layer).is_some())
                .count()
        } else {
            0
        };
        let rollback_started = Instant::now();
        let mut replay_graph_us = 0;
        let mut replay_eval_us = 0;
        let mut cache_eval_failed = false;
        let adopted = if let Some(tree) = tree.as_ref() {
            // A tree keeps one path of its rows: rewrite the K/V the path
            // moved and replay the gated-delta state along it.
            let committed = crate::model::draft_tree::commit_tree_path(
                &self.cfg,
                &self.weights,
                &state.cache,
                &mut verify_cache,
                &tree.forward,
                token_offset,
                &tree.path[..keep.min(tree.path.len())],
            );
            // The request cache still holds the K/V the verify wrote. Hand it
            // the path's rewrite too, so MLX can update that storage in place.
            let rewrite_rebound = committed
                && crate::fastpath::mtp_rebind_verify_fa_enabled()
                && state
                    .cache
                    .rebind_contiguous_attention_storage_from(&verify_cache);
            if committed && !crate::fastpath::mtp_lazy_adopt_state_enabled() {
                let refs = verify_cache.collect_eval_refs();
                match try_linear_cache_eval(&refs) {
                    Ok(()) => true,
                    // The request cache now holds the rewrite that could not
                    // be read: there is no K/V left to continue from.
                    Err(error) if rewrite_rebound => {
                        return fail_linear_verify_fence(state, error);
                    }
                    Err(_) => {
                        cache_eval_failed = true;
                        false
                    }
                }
            } else {
                committed
            }
        } else if keep == verify_len {
            if !crate::fastpath::mtp_lazy_adopt_state_enabled() {
                let refs = verify_cache.collect_eval_refs();
                if try_linear_cache_eval(&refs).is_err() {
                    cache_eval_failed = true;
                    false
                } else {
                    verify_cache.trim_to(token_offset + keep)
                }
            } else {
                verify_cache.trim_to(token_offset + keep)
            }
        } else if keep == 1 {
            // The capture point is the committed anchor, so a complete miss
            // restores it; a tape-based verifier replays one row instead.
            (verify_cache.restore_linear_prefix_checkpoint()
                || self.dflash2_replay_prefix(&state.cache, &mut verify_cache, keep))
                && verify_cache.trim_to(token_offset + keep)
        } else {
            // The verifier produced every linear layer's inputs: rebuild the
            // gated-delta state of the emitted prefix, then trim the K/V.
            let replayed = self.dflash2_replay_prefix(&state.cache, &mut verify_cache, keep);
            if trace_enabled {
                replay_graph_us = elapsed_us(rollback_started);
            }
            if replayed && trace_enabled && crate::fastpath::dflash2_profile_replay_enabled() {
                let refs: Vec<_> = (0..self.weights.layers.len())
                    .flat_map(|layer| {
                        let (conv, recurrent) = verify_cache.linear_state(layer);
                        conv.into_iter().chain(recurrent)
                    })
                    .collect();
                let eval_started = Instant::now();
                cache_eval_failed = try_linear_cache_eval(&refs).is_err();
                replay_eval_us = elapsed_us(eval_started);
            }
            if cache_eval_failed {
                false
            } else if replayed && !crate::fastpath::mtp_lazy_adopt_state_enabled() {
                let refs = verify_cache.collect_eval_refs();
                if try_linear_cache_eval(&refs).is_err() {
                    cache_eval_failed = true;
                    false
                } else {
                    verify_cache.trim_to(token_offset + keep)
                }
            } else {
                replayed && verify_cache.trim_to(token_offset + keep)
            }
        };
        if cache_eval_failed {
            // Rebind already dropped the superseded K/V so the fence could
            // donate them. Logical length is still the pre-round length.
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.restore_drafter_cursor(cursor);
                dflash.park_for_retry(self.dflash2_handoff_target());
            }
            return decline(state, "linear verify evaluation failed");
        }
        if adopted {
            verify_cache.clear_linear_prefix_checkpoint();
            state.cache = verify_cache;
        } else {
            // Release the verifier's pages before rebuilding the emitted
            // prefix in the live cache's shared physical budget.
            drop(verify_cache);
            let kept = keep.saturating_sub(1).min(accepted).min(drafts.len());
            let after = recompute_committed_prefix_with_argmax(
                &self.cfg,
                &self.weights,
                &mut state.cache,
                primary,
                &drafts[..kept],
                token_offset,
            );
            debug_assert_eq!(
                after,
                match tree.as_ref() {
                    Some(tree) => predicted[tree.path[kept]],
                    None => predicted[kept],
                }
            );
        }
        let rollback_wall_us = elapsed_us(rollback_started);

        // The rows of the committed tokens condition the next round.
        let width = hidden_all.shape()[2];
        // A tree's committed rows are its path's, which need not be leading.
        let path_rows = tree.as_ref().and_then(|tree| {
            let path = &tree.path[..keep.min(tree.path.len())];
            path.iter()
                .enumerate()
                .any(|(slot, row)| slot != *row)
                .then(|| {
                    let rows: Vec<u32> = path.iter().map(|row| *row as u32).collect();
                    MlxArray::from_raw_data(
                        rows.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(rows.as_slice()),
                        &[rows.len() as i32],
                        MlxDtype::Uint32,
                    )
                })
        });
        let leading_rows = |rows_all: &MlxArray, rows: usize, width: i32| match path_rows.as_ref() {
            Some(path) if rows == keep => mlx_sys::take(rows_all, path, 1, None),
            Some(path) => mlx_sys::take(
                rows_all,
                &slice(path, &[0], &[rows as i32], &[1], None),
                1,
                None,
            ),
            None => slice(
                rows_all,
                &[0, 0, 0],
                &[1, rows as i32, width],
                &[1, 1, 1],
                None,
            ),
        };
        let committed_hidden = leading_rows(&hidden_all, keep, width);
        let committed_drafts = committed_draft_count(accepted, keep);
        if let Some(dflash) = state.dflash2.as_mut() {
            // Row `j` processed `ids[j]`; the token after it is `emitted[j]`.
            let rows = keep.min(emitted.len());
            if let Some(post_norm) = post_norm.as_ref().filter(|_| rows > 0) {
                let hidden = leading_rows(post_norm, rows, self.cfg.hidden_size as i32);
                dflash
                    .mtp_gap
                    .push(token_offset, hidden, emitted[..rows].to_vec());
            }
            dflash.pending_hidden = Some(committed_hidden.clone());
            dflash.captured_rows = token_offset + keep;
            dflash.rounds += 1;
            dflash.stint_rounds += 1;
            dflash.drafted += proposed as u32;
            dflash.accepted += committed_drafts as u32;
            // A capped round still tells the window policy and the hand-off
            // what the verify matched, so the request stays on DFlash2.
            let observed_drafts = if accept_capped {
                matched_drafts
            } else {
                committed_drafts
            };
            dflash.window_stats.record(proposed, observed_drafts);
        }
        // A draft made before this route took over (the MTP head's first
        // proposal) no longer matches the position.
        state.mtp_pending_draft.clear();
        state.mtp_pending_draft_lazy = None;
        state.mtp_pending_draft_sources.clear();
        record_dflash2_committed_drafts(&mut state.mtp_telemetry, proposed, committed_drafts);
        state.mtp_telemetry.record_timings(MtpStepTimings {
            cache_clone_wall_us: clone_wall_us,
            verify_forward_wall_us: verify_wall_us,
            rollback_wall_us,
            draft_wall_us,
            mtp_draft_wall_us: draft_wall_us,
            verify_tokens: saturating_u32(tree.as_ref().map_or(verify_len, |tree| tree.rows)),
            emitted_tokens: saturating_u32(emitted.len()),
            ..MtpStepTimings::default()
        });
        // The budget and terminal cuts already happened. This latches the
        // last emitted token for the next step.
        let tokens = apply_decode_result(state, &emitted, options.terminal_token_ids);
        if let Some(path) = crate::fastpath::dflash2_candidate_trace_path() {
            let continues = state
                .dflash2
                .as_ref()
                .is_some_and(|dflash| dflash.trace_next_offset == Some(token_offset));
            record_candidate_trace_round(
                path,
                options.request_context.map_or(0, |ctx| ctx.request_id.0),
                !continues,
                candidates.as_ref(),
                &tokens,
                committed_drafts,
                matched_drafts,
                window,
            );
            if let Some(dflash) = state.dflash2.as_mut() {
                dflash.trace_next_offset = Some(token_offset + keep);
            }
        }
        if let (Some((position, ids)), Some(logits), Some(ctx)) = (
            dflash2_logit_probe(),
            probe_logits.as_ref(),
            options.request_context,
        ) && let Some(row) = position.checked_sub(ctx.generated_len as usize)
            && let Some(token) = tokens.get(row).filter(|token| ids.contains(token))
            && let Some([left, right]) = verifier_logit_pair(logits, row, ids)
        {
            eprintln!(
                "dflash2_margin request_id={} position={position} token={token} \
                 left_id={} right_id={} left_bits={} right_bits={}",
                ctx.request_id.0,
                ids[0],
                ids[1],
                left.to_bits(),
                right.to_bits(),
            );
        }
        self.finish_dflash2_round(state, window);
        // Draft the next round now, while the GPU is idle and before this
        // step's bookkeeping. The anchor is the last token emitted; the
        // context rows are the ones committed above.
        let ended = emitted
            .iter()
            .any(|token| options.terminal_token_ids.contains(token));
        if !ended
            && let Some(next_primary) = state.next_model_last_token
            && Some(next_primary) != think_start
        {
            self.predraft_dflash2_round(
                state,
                &committed_hidden,
                next_primary,
                token_offset + keep,
                remaining.saturating_sub(emitted.len()),
                Some(&emitted),
            );
        }
        if trace_enabled
            && let (Some(dflash), Some(ctx)) = (state.dflash2.as_mut(), options.request_context)
        {
            let now = Instant::now();
            let gap_us = match (dflash.trace_last_end, dflash.trace_entry) {
                (Some(last_end), Some(entry)) => {
                    entry.saturating_duration_since(last_end).as_micros()
                }
                _ => 0,
            };
            let commit_us = dflash
                .trace_entry
                .map_or(0, |entry| now.saturating_duration_since(entry).as_micros())
                .saturating_sub(u128::from(draft_wall_us + clone_wall_us + verify_wall_us));
            eprintln!(
                "dflash2_round gap_us={gap_us} draft_us={draft_wall_us} clone_us={clone_wall_us} \
                 vbuild_us={verify_build_us} eval_us={eval_wall_us} commit_us={commit_us} \
                 rollback_us={rollback_wall_us} replay_graph_us={replay_graph_us} \
                 replay_eval_us={replay_eval_us} keep={keep} window={window} predrafted={} \
                 predraft_next={} request_id={} generated={} cohort_lanes={cohort_lanes} \
                 proposed={} accepted={committed_drafts} emitted={} recomputed={} tree_rows={} \
                 tape_layers={tape_layers} mlx_peak_bytes={}",
                predrafted as u8,
                dflash.predraft.is_some() as u8,
                ctx.request_id.0,
                ctx.generated_len,
                proposed,
                tokens.len(),
                u8::from(!adopted),
                tree.as_ref().map_or(0, |tree| tree.rows),
                mlx_sys::get_peak_memory(),
            );
            dflash.trace_last_end = Some(now);
        }
        Some(tokens)
    }

    /// Drafts and verifies one DFlash2 round for every lane in one row-packed
    /// target forward and one evaluation, and stages each verified round on
    /// its request (see `MlxRunner::stage_dflash2_cohort`). A lane whose
    /// draft declines is left for its solo path. Returns the lanes staged and
    /// their total verify rows; nothing is staged when fewer than two remain.
    pub(super) fn dflash2_cohort_verify(
        &self,
        lanes: &mut [(&mut RequestState, Dflash2RoundPlan)],
    ) -> (usize, usize) {
        let Some(weights) = self.dflash2.as_ref() else {
            return (0, 0);
        };
        let cfg = weights.config();
        let block = cfg.block_size as usize;
        if crate::fastpath::dflash2_window_override().is_none()
            && crate::fastpath::dflash2_cohort_window_enabled()
            && self.dflash2_verify_cost() == VerifyCost::Nax
        {
            let stats: Vec<Option<&WindowStats>> = lanes
                .iter()
                .map(|(state, _)| state.dflash2.as_ref().map(|d| &d.window_stats))
                .collect();
            let windows = cohort_windows(&stats, block, cohort_round_cost);
            for ((_, plan), window) in lanes.iter_mut().zip(windows) {
                plan.window = window;
            }
        }
        if crate::fastpath::dflash2_window_override().is_none()
            && let Some(rows) = crate::fastpath::dflash2_cohort_max_rows()
        {
            let cap = pinned_window(rows, block);
            for (_, plan) in lanes.iter_mut() {
                plan.window = plan.window.min(cap);
            }
        }
        let draft_started = Instant::now();
        // Every lane pre-drafted by the previous cohort round: those drafts
        // are already on the GPU. Otherwise roll back whatever was pre-drafted
        // and draft the cohort together.
        let mut predrafted: Vec<(usize, MlxArray, crate::dflash2::DrafterCursor)> = Vec::new();
        let mut predraft_wall_us = 0u32;
        if lanes.iter().all(|(state, plan)| {
            state.dflash2.as_ref().is_some_and(|dflash| {
                dflash.predraft.as_ref().is_some_and(|predraft| {
                    predraft.primary == plan.primary && predraft.token_offset == plan.token_offset
                })
            })
        }) {
            for (idx, (state, plan)) in lanes.iter_mut().enumerate() {
                if let Some((ids, cursor, wall_us, _, _)) = Self::take_dflash2_predraft(state, plan)
                {
                    predrafted.push((idx, ids, cursor));
                    predraft_wall_us = predraft_wall_us.max(wall_us);
                }
            }
        } else {
            for (state, _) in lanes.iter_mut() {
                if let Some(dflash) = state.dflash2.as_mut() {
                    drop_dflash2_predraft(dflash);
                }
            }
        }
        let used_predraft = predrafted.len() == lanes.len();
        if !used_predraft && !predrafted.is_empty() {
            // Cannot happen (every lane matched above); keep the drafter sane.
            for (idx, _, cursor) in predrafted.drain(..) {
                if let Some(dflash) = lanes[idx].0.dflash2.as_mut() {
                    dflash.restore_drafter_cursor(cursor);
                }
            }
        }
        let mut drafted: Vec<(usize, MlxArray, crate::dflash2::DrafterCursor)> = if used_predraft {
            predrafted
        } else if crate::fastpath::dflash2_cohort_packed_draft_enabled() {
            dflash2_cohort_packed_drafts(lanes, &self.weights, cfg.block_size)
        } else {
            Vec::new()
        };
        let packed_drafted = !drafted.is_empty();
        for (idx, (state, plan)) in lanes.iter_mut().enumerate().filter(|_| !packed_drafted) {
            let Some(dflash) = state.dflash2.as_mut() else {
                continue;
            };
            if let Ok((draft_arr, cursor)) = dflash2_draft_window(
                dflash,
                plan.primary,
                &self.weights,
                cfg.block_size,
                plan.window,
                Dflash2DraftRead::Lazy,
            ) {
                drafted.push((idx, draft_arr, cursor));
            }
        }
        let restore =
            |lanes: &mut [(&mut RequestState, Dflash2RoundPlan)],
             drafted: Vec<(usize, MlxArray, crate::dflash2::DrafterCursor)>| {
                for (idx, _, cursor) in drafted {
                    if let Some(dflash) = lanes[idx].0.dflash2.as_mut() {
                        dflash.restore_drafter_cursor(cursor);
                    }
                }
            };
        if drafted.len() < 2 {
            restore(lanes, drafted);
            return (0, 0);
        }
        // Same as the solo round: the packed drafter runs on the GPU while the
        // host builds the packed verify forward for every lane.
        if !used_predraft && crate::fastpath::dflash2_async_draft_enabled() {
            let draft_refs: Vec<&MlxArray> = drafted.iter().map(|(_, arr, _)| arr).collect();
            if let Err(error) = mlx_sys::try_async_eval(&draft_refs) {
                tracing::warn!(
                    target: "ax_engine_mlx::dflash2",
                    %error,
                    "DFlash2 cohort draft submission failed; lanes draft alone"
                );
                restore(lanes, drafted);
                return (0, 0);
            }
        }
        let draft_wall_us = if used_predraft {
            predraft_wall_us
        } else {
            elapsed_us(draft_started)
        };

        let mut id_parts: Vec<MlxArray> = Vec::with_capacity(drafted.len() * 2);
        for (idx, draft_arr, _) in &drafted {
            let anchor = [lanes[*idx].1.primary];
            id_parts.push(MlxArray::from_raw_data(
                anchor.as_ptr() as *const u8,
                4,
                &[1_i32],
                MlxDtype::Uint32,
            ));
            id_parts.push(draft_arr.clone());
        }
        let id_refs: Vec<&MlxArray> = id_parts.iter().collect();
        let ids = concatenate(&id_refs, 0, None);

        let _target_verify_fast_scope = crate::fastpath::scoped_qwen_linear_mtp_target_verify(true);
        let _target_verify_scope = crate::fastpath::scoped_qwen_linear_mtp_exact(false);
        let _verify_qmm_scope = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(true);

        let clone_started = Instant::now();
        let mut verify_caches: Vec<MlxKVCache> = drafted
            .iter()
            .map(|(idx, _, _)| {
                let mut cache = lanes[*idx].0.cache.clone();
                cache.begin_linear_prefix_capture(1);
                cache
            })
            .collect();
        let clone_wall_us = elapsed_us(clone_started);

        let verify_started = Instant::now();
        let keep_post_norm = self.dflash2_handoff_target() == HandoffTarget::Mtp;
        let capture = layer_capture::capture_layers(&cfg.target_layer_ids);
        let mut packed: Vec<crate::model::packed_verify::PackedLane<'_>> = verify_caches
            .iter_mut()
            .zip(&drafted)
            .map(
                |(cache, (idx, _, _))| crate::model::packed_verify::PackedLane {
                    token_offset: lanes[*idx].1.token_offset,
                    rows: lanes[*idx].1.window,
                    cache,
                },
            )
            .collect();
        let (logits_all, post_norm) = crate::model::packed_verify::packed_verify_forward(
            &self.cfg,
            &self.weights,
            &ids,
            &mut packed,
        );
        drop(packed);
        let captured = layer_capture::take();
        drop(capture);
        let Some(captured) = captured.filter(|c| !c.is_empty()) else {
            restore(lanes, drafted);
            return (0, 0);
        };
        for (cache, (idx, _, _)) in verify_caches.iter_mut().zip(&drafted) {
            cache.advance(lanes[*idx].1.window);
        }
        if verify_caches.iter().any(MlxKVCache::hard_cap_exhausted) {
            // Each lane can retry from its original cache in its own step.
            restore(lanes, drafted);
            return (0, 0);
        }
        let mut cache_rebound = vec![false; drafted.len()];
        if crate::fastpath::mtp_rebind_verify_fa_enabled() {
            for (lane, (cache, (idx, _, _))) in verify_caches.iter().zip(&drafted).enumerate() {
                cache_rebound[lane] = lanes[*idx]
                    .0
                    .cache
                    .rebind_contiguous_attention_storage_from(cache);
            }
        }
        let predicted_arr = argmax(&logits_all, None);
        let refs: Vec<&MlxArray> = captured.iter().collect();
        let hidden_all = astype(&concatenate(&refs, 2, None), MlxDtype::Bfloat16, None);
        let verify_build_us = elapsed_us(verify_started);
        let eval_started = Instant::now();
        let fence_error = crate::dflash2::take_dflash2_capture_verify_eval_error().or_else(|| {
            let mut eval_refs: Vec<&MlxArray> = vec![&predicted_arr, &hidden_all];
            eval_refs.extend(drafted.iter().map(|(_, draft_arr, _)| draft_arr));
            if keep_post_norm {
                eval_refs.push(&post_norm);
            }
            mlx_sys::try_eval(&eval_refs).err()
        });
        if let Some(error) = fence_error {
            for (lane, (idx, _, cursor)) in drafted.iter().enumerate() {
                if cache_rebound[lane] {
                    let _ = fail_linear_verify_fence(lanes[*idx].0, error.clone());
                } else if let Some(dflash) = lanes[*idx].0.dflash2.as_mut() {
                    dflash.restore_drafter_cursor(cursor.clone());
                }
            }
            return (0, 0);
        }
        let eval_wall_us = elapsed_us(eval_started);
        let verify_wall_us = elapsed_us(verify_started);
        let predicted_all: Vec<u32> = predicted_arr.data_u32().to_vec();
        if round_trace_enabled() {
            let plans = drafted.iter().map(|(idx, _, _)| &lanes[*idx].1);
            let verified_lanes = drafted.len();
            let rows = predicted_all.len();
            eprintln!(
                "dflash2_cohort lanes={verified_lanes} rows={rows} planned_lanes={} planned_rows={} \
                 draft_rows={} lane_rows_min={} lane_rows_max={} predrafted={} \
                 draft_us={draft_wall_us} vbuild_us={verify_build_us} eval_us={eval_wall_us} \
                 context_min={} context_max={} context_total={}",
                lanes.len(),
                lanes.iter().map(|(_, plan)| plan.window).sum::<usize>(),
                rows.saturating_sub(verified_lanes),
                plans.clone().map(|plan| plan.window).min().unwrap_or(0),
                plans.clone().map(|plan| plan.window).max().unwrap_or(0),
                used_predraft as u8,
                plans
                    .clone()
                    .map(|plan| plan.token_offset)
                    .min()
                    .unwrap_or(0),
                plans
                    .clone()
                    .map(|plan| plan.token_offset)
                    .max()
                    .unwrap_or(0),
                plans.map(|plan| plan.token_offset).sum::<usize>(),
            );
        }
        let width = hidden_all.shape()[2];
        let hidden_size = self.cfg.hidden_size as i32;
        let mut start = 0usize;
        let lanes_staged = drafted.len();
        let mut next_rounds: Vec<(usize, u32, usize, MlxArray)> = Vec::with_capacity(lanes_staged);
        for ((idx, draft_arr, cursor), verify_cache) in drafted.into_iter().zip(verify_caches) {
            let (state, plan) = &mut lanes[idx];
            let rows = plan.window;
            let end = start + rows;
            let row_slice = |x: &MlxArray, w: i32| {
                slice(
                    x,
                    &[0, start as i32, 0],
                    &[1, end as i32, w],
                    &[1, 1, 1],
                    None,
                )
            };
            let drafts = draft_arr.data_u32().to_vec();
            // What this lane's commit will keep, so its next round can be
            // drafted now (the commit itself runs in the lane's own step).
            // A malformed window skips the pre-draft; the lane's own commit
            // step rejects the same shape and leaves DFlash2.
            let terminal_ids = if plan.ignore_eos {
                &[][..]
            } else {
                self.terminal_token_ids.as_slice()
            };
            let predraft = cohort_predraft_anchor(
                &drafts,
                &predicted_all[start..end],
                plan.remaining,
                terminal_ids,
            );
            if let Some((next_primary, keep)) = predraft {
                next_rounds.push((
                    idx,
                    next_primary,
                    plan.token_offset + keep,
                    slice(
                        &hidden_all,
                        &[0, start as i32, 0],
                        &[1, (start + keep) as i32, width],
                        &[1, 1, 1],
                        None,
                    ),
                ));
            }
            state.dflash2_staged = Some(Dflash2StagedVerify {
                candidates: None,
                plan: *plan,
                cursor,
                draft_wall_us,
                clone_wall_us,
                verify_wall_us,
                verify_build_us,
                eval_wall_us,
                predrafted: used_predraft,
                cohort_lanes: lanes_staged,
                probe_logits: dflash2_logit_probe().map(|_| {
                    slice(
                        &logits_all,
                        &[start as i32, 0],
                        &[end as i32, self.cfg.vocab_size as i32],
                        &[1, 1],
                        None,
                    )
                }),
                verify_cache,
                predicted: predicted_all[start..end].to_vec(),
                drafts,
                hidden_all: row_slice(&hidden_all, width),
                post_norm: keep_post_norm.then(|| row_slice(&post_norm, hidden_size)),
                tree: None,
            });
            start = end;
        }
        self.predraft_dflash2_cohort(lanes, next_rounds, cfg.block_size);
        (lanes_staged, start)
    }

    /// Drafts the next round of every lane that continues, in one packed
    /// drafter graph, and submits it before the lanes commit
    /// (`AX_MLX_DFLASH2_PREDRAFT`). One lane drafts alone; a failed packing
    /// or submission leaves every drafter where it was.
    fn predraft_dflash2_cohort(
        &self,
        lanes: &mut [(&mut RequestState, Dflash2RoundPlan)],
        next_rounds: Vec<(usize, u32, usize, MlxArray)>,
        block: i32,
    ) {
        if !crate::fastpath::dflash2_predraft_enabled() || crate::fastpath::tree_verify_enabled() {
            return;
        }
        let mut next_rounds: Vec<_> = next_rounds
            .into_iter()
            .filter(|(idx, ..)| {
                let state = &lanes[*idx].0;
                !state.think_soft_close_armed
                    && state.pending_direct.is_none()
                    && state.dflash2.as_ref().is_some_and(|dflash| {
                        !dflash.disabled && dflash.handed_off.is_none() && dflash.predraft.is_none()
                    })
            })
            .collect();
        next_rounds.sort_by_key(|(idx, ..)| *idx);
        if next_rounds.len() == 1 {
            if let Some((idx, primary, offset, hidden)) = next_rounds.pop() {
                // The lane's tokens of this round are not committed yet.
                self.predraft_dflash2_round(lanes[idx].0, &hidden, primary, offset, 2, None);
            }
            return;
        }
        if next_rounds.len() < 2 {
            return;
        }
        let started = Instant::now();
        let chosen: Vec<usize> = next_rounds.iter().map(|(idx, ..)| *idx).collect();
        let mut rounds = next_rounds.into_iter();
        let mut pending = rounds.next();
        let mut cursors = Vec::with_capacity(chosen.len());
        let mut meta: Vec<(u32, usize)> = Vec::with_capacity(chosen.len());
        let mut packed: Vec<(&mut crate::dflash2::Dflash2Drafter, u32, MlxArray)> =
            Vec::with_capacity(chosen.len());
        for (idx, (state, _)) in lanes.iter_mut().enumerate() {
            let Some((next_idx, ..)) = pending.as_ref() else {
                break;
            };
            if *next_idx != idx {
                continue;
            }
            let Some((_, primary, offset, hidden)) = pending.take() else {
                break;
            };
            pending = rounds.next();
            let Some(dflash) = state.dflash2.as_mut() else {
                continue;
            };
            cursors.push(dflash.drafter.snapshot_cursor());
            meta.push((primary, offset));
            packed.push((&mut dflash.drafter, primary, hidden));
        }
        if packed.len() != chosen.len() {
            // A lane lost its drafter between staging and here: nothing drafted.
            return;
        }
        let drafts =
            crate::dflash2::Dflash2Drafter::draft_blocks_packed(&mut packed, &self.weights, block);
        drop(packed);
        let submitted = drafts.as_ref().is_some_and(|drafts| {
            let refs: Vec<&MlxArray> = drafts.iter().collect();
            mlx_sys::try_async_eval(&refs).is_ok()
        });
        let draft_wall_us = elapsed_us(started);
        let mut drafts = drafts.filter(|_| submitted).map(Vec::into_iter);
        let mut cursors = cursors.into_iter();
        let mut meta = meta.into_iter();
        let mut chosen = chosen.into_iter().peekable();
        for (idx, (state, _)) in lanes.iter_mut().enumerate() {
            if chosen.peek() != Some(&idx) {
                continue;
            }
            chosen.next();
            let (Some(cursor), Some((primary, token_offset))) = (cursors.next(), meta.next())
            else {
                break;
            };
            let Some(dflash) = state.dflash2.as_mut() else {
                continue;
            };
            match drafts.as_mut().and_then(Iterator::next) {
                Some(drafted) => {
                    dflash.predraft = Some(Dflash2PreDraft {
                        primary,
                        token_offset,
                        drafted,
                        cursor,
                        draft_wall_us,
                        candidates: None,
                        tree: None,
                    });
                }
                // Packing or submission failed: the lane drafts in its own round.
                None => dflash.restore_drafter_cursor(cursor),
            }
        }
    }

    /// Brings the MTP head up to date before a non-DFlash2 step: appends the
    /// rows DFlash2 committed to the head cache (positions continue from the
    /// prefill warmup), or rebuilds the cache from the kept rows when rows were
    /// lost or the positions do not line up. Cheap when nothing is pending.
    pub(super) fn sync_mtp_after_dflash2(&self, state: &mut RequestState) {
        let Some(dflash) = state.dflash2.as_mut() else {
            return;
        };
        if dflash.mtp_gap.is_clean() {
            return;
        }
        let gap = std::mem::take(&mut dflash.mtp_gap);
        clear_pending_mtp_proposal(state);
        let Some(head) = self.weights.mtp.as_ref().filter(|_| gap.rows > 0) else {
            state.mtp_cache = None;
            state.mtp_decode_count = 0;
            return;
        };
        let parts: Vec<&MlxArray> = gap.rounds.iter().map(|(hidden, _)| hidden).collect();
        let hidden = concatenate(&parts, 1, None);
        let tokens: Vec<u32> = gap
            .rounds
            .iter()
            .flat_map(|(_, tokens)| tokens.iter().copied())
            .collect();
        // An entry's index plus the cache's RoPE base is its absolute position,
        // so the committed prefix ends where the gap starts. That also drops
        // draft entries the head chained before DFlash2 took over.
        let appended = !gap.broken
            && state.mtp_cache.as_mut().is_some_and(|cache| {
                gap.start
                    .checked_sub(cache.rope_offset)
                    .is_some_and(|retain| {
                        crate::mtp::mtp_refold_accepted_cache_kv_batched(
                            head,
                            &hidden,
                            &tokens,
                            &self.weights,
                            cache,
                            &self.cfg,
                            retain,
                        )
                    })
            });
        if !appended {
            let mut cache = MlxKVCache::new(1);
            crate::mtp::mtp_warmup_cache_kv_batched(
                head,
                &hidden,
                &tokens,
                &self.weights,
                &mut cache,
                &self.cfg,
                gap.start,
            );
            cache.rope_offset = gap.start;
            state.mtp_cache = Some(cache);
        }
        if let Some(cache) = state.mtp_cache.as_ref() {
            let refs = cache.collect_eval_refs();
            if mlx_sys::try_eval(&refs).is_err() {
                state.mtp_cache = None;
                state.mtp_decode_count = 0;
                return;
            }
            state.mtp_decode_count = cache.seq_len();
        }
    }

    /// The route a request would take if it left DFlash2.
    fn dflash2_handoff_target(&self) -> HandoffTarget {
        if self.mtp_requested && self.has_generic_mtp() {
            HandoffTarget::Mtp
        } else {
            HandoffTarget::Direct
        }
    }

    /// Books a committed round: clears the MTP head's stale proposal and parks
    /// the request on MTP or direct decode once DFlash2 stops paying for
    /// itself. Only admitted drafters whose target has measured handoff costs
    /// hand off (`AX_MLX_DFLASH2_HANDOFF=0` keeps every request on DFlash2).
    /// A parked request probes DFlash2 again after a cooldown
    /// (`AX_MLX_DFLASH2_PROBE=0` makes the first handoff final).
    fn finish_dflash2_round(&self, state: &mut RequestState, window: usize) {
        clear_mtp_proposal_after_dflash2_round(state);
        let target = self.dflash2_handoff_target();
        let costs = self
            .dflash2
            .as_ref()
            .and_then(|weights| weights.admitted())
            .and_then(|drafter| drafter.handoff);
        let Some(dflash) = state.dflash2.as_mut() else {
            return;
        };
        let Some(costs) = costs.filter(|_| crate::fastpath::dflash2_handoff_enabled()) else {
            return;
        };
        if !handoff_due(
            &dflash.window_stats,
            &mut dflash.handoff_votes,
            dflash.stint_rounds,
            dflash.stint_warmup,
            window,
            target,
            costs,
        ) {
            return;
        }
        drop_dflash2_predraft(dflash);
        dflash.handed_off = Some(target);
        dflash.handoff_votes = 0;
        dflash.cooldown = next_cooldown(dflash.cooldown, dflash.probed, dflash.stint_rounds);
        dflash.resume_at = (crate::fastpath::dflash2_probe_enabled() && target.probes_back())
            .then(|| dflash.captured_rows + dflash.cooldown);
        dflash.parked_rows = ParkedRows::default();
        let round = dflash.rounds;
        tracing::debug!(
            target: "ax_engine_mlx::dflash2",
            round,
            ?target,
            "DFlash2 hands the request off"
        );
        state
            .mtp_telemetry
            .record_dflash2_handoff(round, target.code());
    }

    /// Layers to capture on a step a parked request decodes off DFlash2, when
    /// it may still probe DFlash2 again.
    pub(super) fn dflash2_parked_capture_layers(&self, state: &RequestState) -> Option<Vec<usize>> {
        let dflash = state.dflash2.as_ref()?;
        if dflash.disabled
            || dflash.handed_off.is_none()
            || dflash.resume_at.is_none()
            || dflash.parked_rows.lost
        {
            return None;
        }
        self.dflash2_capture_layers()
    }

    /// Keeps the rows of the tokens a parked step committed: the first
    /// `committed` rows its forwards ran, in order. Every route runs the
    /// committed tokens first (a verify window's prefix, or one direct row),
    /// so later rows of a rejected draft or a replay are never kept. Anything
    /// that does not add up gives the capture up and the request stays parked.
    pub(super) fn record_dflash2_parked_rows(
        &self,
        state: &mut RequestState,
        start: usize,
        captured: Option<(Vec<MlxArray>, i64)>,
    ) {
        let window = self.dflash2_window_rows().max(1) as usize;
        let block = self
            .dflash2
            .as_ref()
            .map_or(1, |weights| weights.config().block_size.max(1) as usize);
        let end = state.cache.seq_len();
        let Some(dflash) = state.dflash2.as_mut() else {
            return;
        };
        let committed = end.checked_sub(start);
        let contiguous_start =
            dflash.captured_rows + dflash.parked_rows.dropped + dflash.parked_rows.rows == start;
        let parked = &mut dflash.parked_rows;
        let rows = match (committed, captured) {
            (Some(0), _) if contiguous_start => return,
            (Some(committed), Some((tails, total)))
                if contiguous_start
                    && total >= committed as i64
                    && total <= i64::from(PARKED_STEP_MAX_ROWS) =>
            {
                let refs: Vec<MlxArray> = tails
                    .iter()
                    .map(|tail| {
                        let shape = tail.shape();
                        slice(
                            tail,
                            &[0, 0, 0],
                            &[1, committed as i32, shape[2]],
                            &[1, 1, 1],
                            None,
                        )
                    })
                    .collect();
                let refs: Vec<&MlxArray> = refs.iter().collect();
                Some((
                    astype(&concatenate(&refs, 2, None), MlxDtype::Bfloat16, None),
                    committed,
                ))
            }
            _ => None,
        };
        match rows {
            Some((rows, committed)) => parked.push(rows, committed, window + block),
            None => parked.lost = true,
        }
        if parked.lost {
            tracing::debug!(
                target: "ax_engine_mlx::dflash2",
                start,
                end,
                "DFlash2 parked capture lost; the request stays parked"
            );
            *parked = ParkedRows {
                lost: true,
                ..ParkedRows::default()
            };
            dflash.resume_at = None;
            state.mtp_telemetry.record_dflash2_parked_capture_lost();
        }
    }

    /// Moves a parked request back onto DFlash2 when its cooldown is over:
    /// the rows its handoff route committed become the drafter's next context,
    /// and the acceptance estimate starts fresh. `false` keeps it parked.
    fn resume_dflash2(&self, state: &mut RequestState) -> bool {
        let cache_rows = state.cache.seq_len();
        let Some(dflash) = state.dflash2.as_mut() else {
            return false;
        };
        if !dflash.resume_due(cache_rows) || dflash.parked_rows.lost {
            return false;
        }
        let parked = std::mem::take(&mut dflash.parked_rows);
        if dflash.captured_rows + parked.dropped + parked.rows != cache_rows {
            dflash.resume_at = None;
            return false;
        }
        let Some(rows) = parked.joined() else {
            dflash.resume_at = None;
            return false;
        };
        let pending_rows = dflash
            .pending_hidden
            .as_ref()
            .map_or(0, |hidden| hidden.shape()[1] as usize);
        // Rows the drafter will never see move its positions on.
        let hidden = match dflash.pending_hidden.take() {
            Some(pending) if parked.dropped == 0 => concatenate(&[&pending, &rows], 1, None),
            _ => {
                dflash.skip_unseen_rows((pending_rows + parked.dropped) as i32);
                rows
            }
        };
        dflash.pending_hidden = Some(hidden);
        dflash.captured_rows = cache_rows;
        dflash.handed_off = None;
        dflash.resume_at = None;
        dflash.window_stats = WindowStats::new();
        dflash.handoff_votes = 0;
        dflash.stint_rounds = 0;
        dflash.stint_warmup = PROBE_WARMUP_ROUNDS;
        dflash.probed = true;
        dflash.mtp_gap = MtpGap::default();
        state.mtp_telemetry.record_dflash2_probe();
        true
    }

    /// Rebuilds every linear-attention layer's state for the first `keep` rows of
    /// the verify window from the tape the verify forward recorded.
    fn dflash2_replay_prefix(
        &self,
        source: &MlxKVCache,
        verify_cache: &mut MlxKVCache,
        keep: usize,
    ) -> bool {
        self.weights
            .layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| layer.linear_attn.is_some())
            .all(|(layer_idx, layer)| {
                replay_linear_attention_mtp_prefix(
                    &self.cfg,
                    layer,
                    source,
                    verify_cache,
                    layer_idx,
                    keep,
                )
            })
    }

    /// Greedy tree verify for one request. Each branch clones `state.cache`
    /// (KV, linear/GDN, and QSA/PLE state) and runs the same singleton forward
    /// as the linear path. Only the winning branch is written back.
    fn try_dflash2_tree_verify(
        &self,
        state: &mut RequestState,
        anchor: u32,
        draft_arr: &MlxArray,
        token_offset: usize,
        options: &DecodeOneOptions<'_>,
        draft_wall_us: u32,
    ) -> Result<Option<Vec<u32>>, ()> {
        use super::tree_verify::{CommitLimits, DraftTree, verify_draft_tree};

        let remaining = options.request_context.map_or(0, |ctx| {
            ctx.max_output_tokens.saturating_sub(ctx.generated_len) as usize
        });
        let Some(capture_layers) = self
            .dflash2
            .as_ref()
            .map(|weights| weights.config().target_layer_ids.clone())
        else {
            return Ok(None);
        };
        // Draft ids were read in `dflash2_draft_window` before this call.
        // The request cache is still the pre-round snapshot.
        let drafted = draft_arr.data_u32();
        if drafted.is_empty() {
            return Ok(None);
        }
        let primary_len = drafted.len().min(2);
        let primary = drafted[..primary_len].to_vec();
        let Some(alternatives) = state
            .dflash2
            .as_ref()
            .map(|dflash| dflash.drafter.tree_alternatives)
        else {
            return Ok(None);
        };
        let Ok(tree) = DraftTree::from_top2(&primary, &alternatives) else {
            return Ok(None);
        };
        let hiddens: RefCell<Vec<Option<MlxArray>>> = RefCell::new(Vec::new());
        let eval_error: RefCell<Option<String>> = RefCell::new(None);
        let think_start = self
            .cfg
            .think_start_token_id
            .filter(|_| self.dflash2_budget_active(options));
        let verify_started = Instant::now();
        let decision = {
            let base = &state.cache;
            verify_draft_tree(
                &tree,
                base,
                CommitLimits {
                    budget: remaining,
                    eos: options.terminal_token_ids,
                },
                |cache, branch| {
                    if eval_error.borrow().is_some() {
                        return super::tree_verify::BranchVerification {
                            accepted_drafts: 0,
                            committed: Vec::new(),
                            state: cache,
                            usable: false,
                        };
                    }
                    let (verification, hidden) = self.forward_tree_branch(
                        cache,
                        anchor,
                        branch,
                        token_offset,
                        &capture_layers,
                        think_start,
                        CommitLimits {
                            budget: remaining,
                            eos: options.terminal_token_ids,
                        },
                        &eval_error,
                    );
                    hiddens.borrow_mut().push(hidden);
                    verification
                },
            )
        };
        // A branch clone failed to evaluate. Do not adopt any branch.
        if eval_error.borrow().is_some() {
            return Err(());
        }
        let Ok(decision) = decision else {
            return Ok(None);
        };
        if decision.tokens.is_empty() {
            return Ok(None);
        }
        let Some(hidden) = hiddens
            .into_inner()
            .get(decision.branch_index)
            .and_then(Clone::clone)
        else {
            return Ok(None);
        };
        let verify_wall_us = elapsed_us(verify_started);
        state.cache = decision.state;
        if let Some(dflash) = state.dflash2.as_mut() {
            // Tree verify keeps no post-norm rows for the MTP head.
            dflash.mtp_gap.mark_broken();
            dflash.pending_hidden = Some(hidden);
            dflash.captured_rows = token_offset + 1 + decision.cache_draft_rows;
            dflash.rounds = dflash.rounds.saturating_add(1);
            dflash.drafted = dflash
                .drafted
                .saturating_add(saturating_u32(decision.draft_len));
            // `cache_draft_rows` is the post-cut draft count. `accepted_drafts`
            // is the pre-cut greedy match and can include tokens never emitted.
            let committed_drafts = decision.cache_draft_rows;
            dflash.accepted = dflash
                .accepted
                .saturating_add(saturating_u32(committed_drafts));
            dflash
                .window_stats
                .record(decision.draft_len, committed_drafts);
            dflash.tree_nodes_verified = saturating_u32(decision.nodes_verified);
            dflash.tree_accepted_length = saturating_u32(committed_drafts);
            dflash.tree_branch_chosen = saturating_u32(decision.branch_index);
        }
        // `accepted_length` is the post-cut draft count, matching
        // `tree_accepted_length` and telemetry. `greedy_accepted` is the
        // pre-cut match on the chosen branch.
        tracing::debug!(
            target: "ax_engine_mlx::dflash2",
            tree_nodes_verified = decision.nodes_verified,
            accepted_length = decision.cache_draft_rows,
            greedy_accepted = decision.accepted_drafts,
            branch_chosen = decision.branch_index,
            "DFlash2 tree verify round"
        );
        state.mtp_pending_draft.clear();
        state.mtp_pending_draft_lazy = None;
        state.mtp_pending_draft_sources.clear();
        // `cache_draft_rows` is the post-cut draft count. `accepted_drafts` is
        // the pre-cut greedy match and can include tokens never emitted.
        record_dflash2_committed_drafts(
            &mut state.mtp_telemetry,
            decision.draft_len,
            decision.cache_draft_rows,
        );
        state.mtp_telemetry.record_timings(MtpStepTimings {
            verify_forward_wall_us: verify_wall_us,
            draft_wall_us,
            mtp_draft_wall_us: draft_wall_us,
            verify_tokens: saturating_u32(decision.nodes_verified),
            emitted_tokens: saturating_u32(decision.tokens.len()),
            ..MtpStepTimings::default()
        });
        Ok(Some(apply_decode_result(
            state,
            &decision.tokens,
            options.terminal_token_ids,
        )))
    }

    /// One linear greedy verify of `drafts` on a clone of `source`. The clone
    /// is the only cache this branch writes.
    #[allow(clippy::too_many_arguments)]
    fn forward_tree_branch(
        &self,
        source: MlxKVCache,
        anchor: u32,
        drafts: &[u32],
        token_offset: usize,
        capture_layers: &[usize],
        think_start: Option<u32>,
        limits: super::tree_verify::CommitLimits<'_>,
        eval_error: &RefCell<Option<String>>,
    ) -> (
        super::tree_verify::BranchVerification<MlxKVCache>,
        Option<MlxArray>,
    ) {
        use super::tree_verify::BranchVerification;
        use ax_engine_core::speculation::limit_commit;

        let failed = |cache: MlxKVCache| {
            (
                BranchVerification {
                    accepted_drafts: 0,
                    committed: Vec::new(),
                    state: cache,
                    usable: false,
                },
                None,
            )
        };
        if drafts.is_empty() {
            return failed(source);
        }
        let mut ids = Vec::with_capacity(drafts.len() + 1);
        ids.push(anchor);
        ids.extend_from_slice(drafts);
        let verify_len = ids.len();
        let Ok(verify_len_i) = i32::try_from(verify_len) else {
            return failed(source);
        };
        let ids_1d = MlxArray::from_raw_data(
            ids.as_ptr().cast::<u8>(),
            ids.len() * std::mem::size_of::<u32>(),
            &[verify_len_i],
            MlxDtype::Uint32,
        );
        let mut verify_cache = source.clone();
        verify_cache.begin_linear_prefix_capture(1);
        let capture = layer_capture::capture_layers(capture_layers);
        let (logits_all, _post_norm) = crate::model::forward_all_positions_with_post_norm_ids(
            &self.cfg,
            &self.weights,
            &ids_1d,
            verify_len,
            &mut verify_cache,
            token_offset,
            false,
        );
        let captured = layer_capture::take();
        drop(capture);
        verify_cache.advance(verify_len);
        if verify_cache.hard_cap_exhausted() {
            return failed(source);
        }
        let Some(captured) = captured else {
            return failed(source);
        };
        let predicted_arr = argmax(&logits_all, None);
        let refs: Vec<&MlxArray> = captured.iter().collect();
        let hidden_all = astype(&concatenate(&refs, 2, None), MlxDtype::Bfloat16, None);
        // `verify_cache` is a clone. The request cache is written only if a
        // branch is adopted after every branch returns.
        if let Some(error) = crate::dflash2::take_dflash2_capture_verify_eval_error() {
            note_mlx_eval_failure(eval_error, &error);
            return failed(source);
        }
        if let Err(error) = mlx_sys::try_eval(&[&predicted_arr, &hidden_all]) {
            note_mlx_eval_failure(eval_error, &error);
            return failed(source);
        }
        let predicted = predicted_arr.data_u32().to_vec();
        if predicted.len() != verify_len {
            return failed(source);
        }
        let Some((accepted, mut committed)) = greedy_walk(drafts, &predicted) else {
            return failed(source);
        };
        let accepted = cut_at_think_entry(&mut committed, accepted, think_start);
        let (_emitted, cache_draft_rows) =
            limit_commit(&committed, accepted, limits.budget, limits.eos);
        let retained = 1 + cache_draft_rows;
        let shape = hidden_all.shape();
        let (Some(&rows), Some(&width)) = (shape.get(1), shape.get(2)) else {
            return failed(source);
        };
        let Ok(retained_i) = i32::try_from(retained) else {
            return failed(source);
        };
        if width <= 0 || rows < retained_i {
            return failed(source);
        }
        let hidden = slice(
            &hidden_all,
            &[0, 0, 0],
            &[1, retained_i, width],
            &[1, 1, 1],
            None,
        );
        let (cache, eval_failed) = self.commit_tree_branch(
            source,
            verify_cache,
            anchor,
            drafts,
            cache_draft_rows,
            token_offset,
            eval_error,
        );
        if eval_failed || cache.hard_cap_exhausted() {
            return failed(cache);
        }
        (
            BranchVerification {
                accepted_drafts: accepted,
                committed,
                state: cache,
                usable: true,
            },
            Some(hidden),
        )
    }

    /// Adopt, restore, or replay `source` so the cache keeps the anchor plus
    /// `cache_draft_rows` accepted drafts. `source` itself is not modified
    /// unless adoption fails and the committed prefix is recomputed on it.
    ///
    /// The bool is set when materializing the clone fails. The returned cache
    /// is then the untouched `source`, and the request cache is not this clone.
    #[allow(clippy::too_many_arguments)]
    fn commit_tree_branch(
        &self,
        source: MlxKVCache,
        mut verify_cache: MlxKVCache,
        anchor: u32,
        drafts: &[u32],
        cache_draft_rows: usize,
        token_offset: usize,
        eval_error: &RefCell<Option<String>>,
    ) -> (MlxKVCache, bool) {
        let retained = 1 + cache_draft_rows;
        let verify_len = drafts.len() + 1;
        let adopted = if retained == verify_len {
            if !crate::fastpath::mtp_lazy_adopt_state_enabled() {
                let refs = verify_cache.collect_eval_refs();
                // Full-window adopt still holds only the branch clone.
                if let Some(error) = crate::dflash2::take_dflash2_capture_verify_eval_error() {
                    note_mlx_eval_failure(eval_error, &error);
                    return (source, true);
                }
                if let Err(error) = mlx_sys::try_eval(&refs) {
                    note_mlx_eval_failure(eval_error, &error);
                    return (source, true);
                }
            }
            verify_cache.trim_to(token_offset + retained)
        } else if retained == 1 {
            (verify_cache.restore_linear_prefix_checkpoint()
                || self.dflash2_replay_prefix(&source, &mut verify_cache, 1))
                && verify_cache.trim_to(token_offset + 1)
        } else {
            let replayed = self.dflash2_replay_prefix(&source, &mut verify_cache, retained);
            if replayed && !crate::fastpath::mtp_lazy_adopt_state_enabled() {
                let refs = verify_cache.collect_eval_refs();
                // Replay wrote this clone, not the request cache. Drop it on failure.
                if let Some(error) = crate::dflash2::take_dflash2_capture_verify_eval_error() {
                    note_mlx_eval_failure(eval_error, &error);
                    return (source, true);
                }
                if let Err(error) = mlx_sys::try_eval(&refs) {
                    note_mlx_eval_failure(eval_error, &error);
                    return (source, true);
                }
            }
            replayed && verify_cache.trim_to(token_offset + retained)
        };
        if adopted {
            verify_cache.clear_linear_prefix_checkpoint();
            (verify_cache, false)
        } else {
            drop(verify_cache);
            let mut rebuilt = source;
            let kept = cache_draft_rows.min(drafts.len());
            let _after = recompute_committed_prefix_with_argmax(
                &self.cfg,
                &self.weights,
                &mut rebuilt,
                anchor,
                &drafts[..kept],
                token_offset,
            );
            (rebuilt, false)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn verifier_logit_pair_uses_the_requested_row_and_rivals() {
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let logits =
            MlxArray::from_raw_data(values.as_ptr().cast(), 24, &[2, 3], MlxDtype::Float32);
        assert_eq!(verifier_logit_pair(&logits, 1, [2, 0]), Some([6.0, 4.0]));
        assert_eq!(verifier_logit_pair(&logits, 0, [3, 0]), None);
    }

    #[test]
    fn cohort_predraft_uses_the_requests_terminal_policy() {
        let drafts = [10, 11];
        let predicted = [10, 11, 12];
        assert_eq!(cohort_predraft_anchor(&drafts, &predicted, 10, &[11]), None);
        assert_eq!(
            cohort_predraft_anchor(&drafts, &predicted, 10, &[]),
            Some((12, 3))
        );
        assert_eq!(cohort_predraft_anchor(&drafts, &predicted, 4, &[]), None);
    }

    #[test]
    fn dflash2_replay_reuses_the_abandoned_verifier_page() {
        use crate::kv_block_pool::FaBlockPoolConfig;
        use crate::model::forward_all_positions_with_post_norm;
        use crate::runner::tests::{ctx_with_argmax, tiny_qwen_hybrid_runner};

        let (mut runner, artifacts) = tiny_qwen_hybrid_runner();
        let (drafter, _) = crate::dflash2::dflash2_tiny_fixture();
        let width = drafter.config().target_hidden_width();
        runner.dflash2 = Some(drafter.clone());
        std::fs::remove_dir_all(artifacts.root_dir()).unwrap();

        let cap = FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 2,
            hard_cap: true,
        };
        let anchor = 3;
        let seed = |cache: &mut MlxKVCache| {
            let (logits, hidden) = forward_all_positions_with_post_norm(
                &runner.cfg,
                &runner.weights,
                &[1, 2, 3, 4],
                cache,
                0,
            );
            cache.advance(4);
            mlx_sys::eval(&[&logits, &hidden]);
        };
        let mut direct = MlxKVCache::new(2);
        seed(&mut direct);
        let expected = recompute_committed_prefix_with_argmax(
            &runner.cfg,
            &runner.weights,
            &mut direct,
            anchor,
            &[],
            4,
        );
        let bad_draft = (expected + 1) % 16;

        for tree in [false, true] {
            let mut state = RequestState::new(2, 41, Some(cap));
            seed(&mut state.cache);
            assert_eq!(state.cache.fa_block_pool_available(), Some(1));
            let mut trial = state.cache.clone();
            // This copy has full verified K/V but no usable recurrent prefix
            // checkpoint or replay tape. Commit must rebuild the anchor on the
            // pre-round cache without keeping the speculative page reserved.
            let (logits, hidden) = forward_all_positions_with_post_norm(
                &runner.cfg,
                &runner.weights,
                &[anchor, bad_draft],
                &mut trial,
                4,
            );
            trial.advance(2);
            mlx_sys::eval(&[&logits, &hidden]);
            assert_eq!(trial.fa_block_pool_available(), Some(0));
            assert!(!trial.hard_cap_exhausted());
            assert!(!trial.restore_linear_prefix_checkpoint());
            assert!(!runner.dflash2_replay_prefix(&state.cache, &mut trial, 1));

            let committed = if tree {
                let (committed, failed) = runner.commit_tree_branch(
                    state.cache,
                    trial,
                    anchor,
                    &[bad_draft],
                    0,
                    4,
                    &RefCell::new(None),
                );
                assert!(!failed);
                committed
            } else {
                let dflash = Dflash2RequestState::new(drafter.clone());
                let cursor = dflash.drafter.snapshot_cursor();
                state.dflash2 = Some(dflash);
                let ctx = ctx_with_argmax(true);
                let staged = Dflash2StagedVerify {
                    plan: Dflash2RoundPlan {
                        primary: anchor,
                        token_offset: 4,
                        window: 2,
                        remaining: 16,
                        ignore_eos: ctx.ignore_eos,
                    },
                    cursor,
                    draft_wall_us: 0,
                    clone_wall_us: 0,
                    verify_wall_us: 0,
                    verify_build_us: 0,
                    eval_wall_us: 0,
                    predrafted: false,
                    cohort_lanes: 1,
                    probe_logits: None,
                    verify_cache: trial,
                    predicted: vec![expected; 2],
                    drafts: vec![bad_draft],
                    hidden_all: mlx_sys::zeros(&[1, 2, width], MlxDtype::Bfloat16, None),
                    post_norm: None,
                    candidates: None,
                    tree: None,
                };
                let options = DecodeOneOptions {
                    terminal_token_ids: &[],
                    final_by_max_output: false,
                    request_context: Some(&ctx),
                };
                assert_eq!(
                    runner.commit_dflash2_round(&mut state, staged, &options),
                    Some(vec![expected])
                );
                state.cache
            };
            assert_eq!(committed.seq_len(), 5);
            assert!(
                !committed.hard_cap_exhausted(),
                "tree={tree} lost the committed slot"
            );
            assert_eq!(committed.fa_block_pool_available(), Some(0));
        }
    }

    #[test]
    fn failed_first_draft_restores_the_preseed_cursor() {
        let (weights, target) = crate::dflash2::dflash2_tiny_fixture();
        let width = weights.config().target_hidden_width();
        let block = weights.config().block_size;
        let mut state = Dflash2RequestState::new(weights);
        state.pending_hidden = Some(mlx_sys::zeros(&[1, 2, width], MlxDtype::Bfloat16, None));
        state.skipped_rows = 12;
        crate::dflash2::fail_next_dflash2_capture_verify_eval_for_test(
            "injected first draft failure",
        );

        let failed = dflash2_draft_window(
            &mut state,
            3,
            &target,
            block,
            MIN_WINDOW,
            Dflash2DraftRead::EvalOnly,
        );

        assert!(failed.is_err());
        assert!(!state.started);
        assert_eq!(state.drafter.cache_offset(), 0);
        state.drafter.seed_offset(state.skipped_rows as i32);
        assert_eq!(state.drafter.cache_offset(), 12);
    }

    #[test]
    fn cancelling_a_cohort_round_restores_the_oldest_cursor() {
        let (weights, _) = crate::dflash2::dflash2_tiny_fixture();
        let mut state = Dflash2RequestState::new(weights);
        let before_round = state.drafter.snapshot_cursor();
        state.drafter.skip_rows(5);
        let before_predraft = state.drafter.snapshot_cursor();
        state.drafter.skip_rows(3);
        state.predraft = Some(Dflash2PreDraft {
            primary: 3,
            token_offset: 8,
            drafted: mlx_sys::zeros(&[1, 1], MlxDtype::Uint32, None),
            cursor: before_predraft,
            draft_wall_us: 0,
            candidates: None,
            tree: None,
        });

        state.discard_uncommitted_round(Some(before_round));

        assert_eq!(state.drafter.cache_offset(), 0);
        assert!(state.predraft.is_none());
    }

    #[test]
    fn clone_only_verify_failure_captures_one_generic_step_before_retry() {
        let (weights, _) = crate::dflash2::dflash2_tiny_fixture();
        let mut state = Dflash2RequestState::new(weights);
        state.captured_rows = 5;
        let cursor = state.drafter.snapshot_cursor();
        state.drafter.skip_rows(2);

        state.restore_drafter_cursor(cursor);
        state.park_for_retry(HandoffTarget::Direct);

        assert_eq!(state.drafter.cache_offset(), 0);
        assert_eq!(state.handed_off, Some(HandoffTarget::Direct));
        assert_eq!(state.resume_at, Some(6));
        assert!(state.resume_due(6));
        assert!(!state.parked_rows.lost);
    }

    #[test]
    fn retry_seed_composes_with_rows_dropped_while_parked() {
        let (weights, target) = crate::dflash2::dflash2_tiny_fixture();
        let width = weights.config().target_hidden_width();
        let block = weights.config().block_size;
        let mut state = Dflash2RequestState::new(weights);
        state.skipped_rows = 12;

        state.skip_unseen_rows(66);

        assert!(state.started);
        assert_eq!(state.drafter.cache_offset(), 78);
        state.pending_hidden = Some(mlx_sys::zeros(&[1, 2, width], MlxDtype::Bfloat16, None));
        let (drafted, _) = dflash2_draft_window(
            &mut state,
            3,
            &target,
            block,
            MIN_WINDOW,
            Dflash2DraftRead::EvalOnly,
        )
        .expect("retry drafts without seeding twice");
        mlx_sys::eval(&[&drafted]);
        assert_eq!(state.drafter.cache_offset(), 80);
    }

    #[test]
    fn pinned_window_stays_inside_small_drafter_blocks() {
        assert_eq!(pinned_window(5, 8), 5);
        assert_eq!(pinned_window(1, 8), MIN_WINDOW);
        assert_eq!(pinned_window(12, 8), 8);
        // Blocks below MIN_WINDOW used to invert the clamp and panic.
        assert_eq!(pinned_window(4, 2), 2);
        assert_eq!(pinned_window(1, 1), 1);
    }

    #[test]
    fn prompt_sidecar_round_trips_a_truncated_tail_and_rejects_wrong_identity() {
        let (weights, _) = crate::dflash2::dflash2_tiny_fixture();
        let width = weights.config().target_hidden_width();
        let rows = weights.config().sliding_window - 1;
        let data: Vec<f32> = (0..rows * width).map(|n| n as f32 / 16.0).collect();
        let hidden = astype(
            &reshape(&MlxArray::from_f32_slice(&data), &[1, rows, width], None),
            MlxDtype::Bfloat16,
            None,
        );
        let mut cold = Dflash2RequestState::new(weights.clone());
        cold.append_prompt_rows(hidden.clone(), 19, rows);
        assert_eq!(cold.skipped_rows, 19 - rows as usize);
        let sidecar = Dflash2PrefixSnapshot::capture(&cold, &weights, 42).unwrap();
        assert_eq!(sidecar.hidden.nbytes(), hidden.nbytes());
        let mut warm = sidecar.restore(weights.clone(), 42, 19).unwrap();
        assert_eq!(warm.skipped_rows, cold.skipped_rows);
        let restored = astype(
            warm.pending_hidden.as_ref().unwrap(),
            MlxDtype::Float32,
            None,
        );
        mlx_sys::eval(&[&restored]);
        assert_eq!(restored.data_f32(), data.as_slice());
        // A warm suffix must advance the same tail and absolute offset.
        let suffix = mlx_sys::zeros(&[1, 3, width], MlxDtype::Bfloat16, None);
        cold.append_prompt_rows(suffix.clone(), 3, rows);
        warm.append_prompt_rows(suffix, 3, rows);
        let a = Dflash2PrefixSnapshot::capture(&cold, &weights, 42).unwrap();
        let b = Dflash2PrefixSnapshot::capture(&warm, &weights, 42).unwrap();
        let (a, b) = (
            astype(&a.hidden, MlxDtype::Float32, None),
            astype(&b.hidden, MlxDtype::Float32, None),
        );
        mlx_sys::eval(&[&a, &b]);
        assert_eq!(a.data_f32(), b.data_f32());
        assert_eq!(warm.captured_rows, 22);
        assert!(sidecar.restore(weights.clone(), 43, 19).is_none());
        assert!(sidecar.restore(weights.clone(), 42, 18).is_none());
        let mut invalid = sidecar.clone();
        invalid.drafter_identity.push_str("-changed");
        assert!(invalid.restore(weights.clone(), 42, 19).is_none());
        invalid = sidecar.clone();
        invalid.hidden = mlx_sys::zeros(&[1, rows - 1, width], MlxDtype::Bfloat16, None);
        assert!(invalid.restore(weights.clone(), 42, 19).is_none());
        cold.started = true;
        assert!(Dflash2PrefixSnapshot::capture(&cold, &weights, 42).is_none());
    }

    #[test]
    fn prompt_sidecar_is_charged_and_released_by_cache_eviction() {
        let (weights, _) = crate::dflash2::dflash2_tiny_fixture();
        let mut state = Dflash2RequestState::new(weights.clone());
        state.append_prompt_rows(
            mlx_sys::zeros(
                &[1, 4, weights.config().target_hidden_width()],
                MlxDtype::Bfloat16,
                None,
            ),
            4,
            7,
        );
        let sidecar = Arc::new(Dflash2PrefixSnapshot::capture(&state, &weights, 42).unwrap());
        let weak = Arc::downgrade(&sidecar);
        let bytes = sidecar.bytes();
        let snapshot =
            MlxPrefixSnapshot::from_shared_payload(Arc::from([0u8; 8]), vec![1; 4], 4, None, None)
                .with_dflash2(Some(sidecar));
        assert_eq!(snapshot.bytes, 8 + 16 + bytes);
        let key = MlxPrefixCacheKey {
            model_id: "test".into(),
            route_policy: "test".into(),
            layer_layout: "test".into(),
            block_size_tokens: 4,
            token_count: 4,
            token_hash: 1,
            media_key: String::new(),
        };
        let mut too_small = MlxPrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: snapshot.bytes - 1,
            max_entries: 1,
        });
        assert!(!too_small.insert(key.clone(), snapshot.clone()).stored);
        let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: snapshot.bytes,
            max_entries: 1,
        });
        assert!(cache.insert(key.clone(), snapshot).stored);
        assert_eq!(Arc::strong_count(&weak.upgrade().unwrap()), 2);
        let mut other = key;
        other.token_hash = 2;
        assert!(
            cache
                .insert(
                    other,
                    MlxPrefixSnapshot::from_shared_payload(
                        Arc::from([0u8; 8]),
                        vec![2; 4],
                        4,
                        None,
                        None
                    )
                )
                .stored
        );
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn window_follows_the_acceptance_of_the_request() {
        // Drafts that are always right earn the full window.
        let mut code = WindowStats::new();
        for _ in 0..12 {
            code.record(7, 7);
        }
        assert_eq!(code.best_window(8, round_cost_ms_classic), 8);
        // Drafts that are always wrong shrink it to the four rows a round costs
        // the same as three.
        let mut noise = WindowStats::new();
        for _ in 0..12 {
            noise.record(3, 0);
        }
        assert!(
            noise.best_window(8, round_cost_ms_classic) <= 4,
            "{}",
            noise.best_window(8, round_cost_ms_classic)
        );
        // Prose-like acceptance (one or two drafts per round) stays narrow.
        let mut prose = WindowStats::new();
        for round in 0..40 {
            prose.record(
                prose.best_window(8, round_cost_ms_classic) - 1,
                1 + round % 2,
            );
        }
        assert!(
            prose.best_window(8, round_cost_ms_classic) <= 5,
            "{}",
            prose.best_window(8, round_cost_ms_classic)
        );
        // A request that turns into code widens again.
        for _ in 0..40 {
            let window = prose.best_window(8, round_cost_ms_classic);
            prose.record(window - 1, window - 1);
        }
        assert_eq!(prose.best_window(8, round_cost_ms_classic), 8);
    }

    #[test]
    fn cohort_windows_stay_under_the_nax_row_step_only_for_low_acceptance() {
        let nax_cost = |lanes: usize, rows: usize| {
            31.0 + 3.5 * (lanes - 1) as f64 + 0.4 * rows as f64 + if rows > 16 { 21.0 } else { 0.0 }
        };
        let observed = |accept: usize| {
            let mut stats = WindowStats::new();
            for _ in 0..40 {
                stats.record(7, accept);
            }
            stats
        };
        // Code-like lanes accept nearly everything: keep the full window.
        let code = observed(7);
        let lanes = [Some(&code); 4];
        assert_eq!(cohort_windows(&lanes, 8, nax_cost), vec![8; 4]);
        // Prose-like lanes accept two drafts: fit the cohort under 16 rows.
        let prose = observed(2);
        let lanes = [Some(&prose); 4];
        let windows = cohort_windows(&lanes, 8, nax_cost);
        assert!(windows.iter().sum::<usize>() <= 16, "{windows:?}");
        // Two code lanes fit 16 rows at the full window.
        assert_eq!(cohort_windows(&[Some(&code); 2], 8, nax_cost), vec![8; 2]);
        // No statistics: full window.
        assert_eq!(cohort_windows(&[None, None, None], 8, nax_cost), vec![8; 3]);
    }

    #[test]
    fn nax_round_cost_widens_mid_acceptance_windows() {
        assert!(round_cost_ms_nax(8) < round_cost_ms_classic(6));
        assert!((round_cost_ms_nax(3) - round_cost_ms_nax(4)).abs() < 1e-9);
        // Mid acceptance observed over full eight-row windows (per-position
        // rate about 0.7): the classic fit stops short of the block, the NAX
        // fit takes the nearly free extra rows.
        let mut stats = WindowStats::new();
        for round in 0..48 {
            stats.record(7, [7, 2, 5, 1, 7, 3, 4, 2][round % 8]);
        }
        let (classic, nax) = (
            stats.best_window(8, round_cost_ms_classic),
            stats.best_window(8, round_cost_ms_nax),
        );
        assert!(nax > classic, "nax {nax} classic {classic}");
        assert_eq!(nax, 8);
        // Drafts that are always wrong still shrink the window.
        let mut noise = WindowStats::new();
        for _ in 0..12 {
            noise.record(3, 0);
        }
        assert!(noise.best_window(8, round_cost_ms_nax) <= 4);
    }

    fn gap_rows(n: usize) -> MlxArray {
        let data = vec![0.0f32; n * 2];
        MlxArray::from_raw_data(
            data.as_ptr().cast(),
            data.len() * 4,
            &[1, n as i32, 2],
            MlxDtype::Float32,
        )
    }

    #[test]
    fn mtp_gap_keeps_contiguous_rows_and_marks_losses() {
        let mut gap = MtpGap::default();
        assert!(gap.is_clean());
        gap.push(100, gap_rows(3), vec![1, 2, 3]);
        gap.push(103, gap_rows(2), vec![4, 5]);
        assert_eq!((gap.start, gap.rows, gap.broken), (100, 5, false));
        // A round that does not continue the last one restarts the gap.
        gap.push(200, gap_rows(1), vec![6]);
        assert_eq!((gap.start, gap.rows, gap.broken), (200, 1, true));
        // Past the cap the oldest rounds go, and the head must be rebuilt.
        let mut long = MtpGap::default();
        let mut position = 0;
        while position < MTP_GAP_CAP_ROWS + 16 {
            long.push(position, gap_rows(8), vec![0; 8]);
            position += 8;
        }
        assert!(long.rows <= MTP_GAP_CAP_ROWS);
        assert_eq!(long.start + long.rows, position);
        assert!(long.broken);
        // The tree path commits rows the gap cannot hold.
        let mut tree = MtpGap::default();
        tree.push(0, gap_rows(2), vec![1, 2]);
        tree.mark_broken();
        assert!(!tree.is_clean());
        assert_eq!(tree.rows, 0);
    }

    #[test]
    fn wide_rounds_are_priced_no_higher_than_measured() {
        assert_eq!(relative_round_cost(3), 1.0);
        assert_eq!(relative_round_cost(4), 1.0);
        // Eight rows: 1.25 against 1.33 (35B-A3B, M5 Max) and 1.49 (M4 Pro).
        assert!((relative_round_cost(8) - 1.25).abs() < 1e-12);
        assert!(relative_round_cost(16).is_finite());
    }

    /// The admitted Qwen 3.6 35B-A3B handoff costs.
    const MOE_COSTS: HandoffCosts = HandoffCosts {
        mtp_step: 0.82,
        direct_step: 0.47,
    };

    #[test]
    fn only_targets_with_measured_costs_hand_off() {
        let costs: Vec<_> = crate::dflash2::ADMITTED_DRAFTERS
            .iter()
            .map(|drafter| drafter.handoff)
            .collect();
        // Qwen 3.8 27B (dense) stays on DFlash2; Qwen 3.6 35B-A3B hands off.
        assert_eq!(costs, vec![None, None, Some(MOE_COSTS)]);
    }

    /// Rounds that each verify `window` rows and accept `accepted(round)` drafts.
    fn run_pattern(
        rounds: u32,
        window: usize,
        target: HandoffTarget,
        accepted: impl Fn(u32) -> usize,
    ) -> Option<u32> {
        let mut stats = WindowStats::new();
        let mut votes = 0;
        for round in 1..=rounds {
            stats.record(window - 1, accepted(round));
            if handoff_due(
                &stats,
                &mut votes,
                round,
                HANDOFF_WARMUP_ROUNDS,
                window,
                target,
                MOE_COSTS,
            ) {
                return Some(round);
            }
        }
        None
    }

    fn run_rounds(
        rounds: u32,
        window: usize,
        accepted: usize,
        target: HandoffTarget,
    ) -> Option<u32> {
        run_pattern(rounds, window, target, |_| accepted)
    }

    #[test]
    fn only_requests_parked_on_direct_decode_probe_back() {
        assert!(HandoffTarget::Direct.probes_back());
        assert!(!HandoffTarget::Mtp.probes_back());
    }

    #[test]
    fn failed_probes_double_the_cooldown_and_a_long_stint_resets_it() {
        // The first handoff is not a probe.
        assert_eq!(
            next_cooldown(PROBE_COOLDOWN_MIN, false, 6),
            PROBE_COOLDOWN_MIN
        );
        assert_eq!(next_cooldown(128, true, 6), 256);
        assert_eq!(next_cooldown(2048, true, PROBE_FAILED_STINT_ROUNDS), 4096);
        assert_eq!(next_cooldown(4096, true, 4), PROBE_COOLDOWN_MAX);
        assert_eq!(
            next_cooldown(1024, true, PROBE_FAILED_STINT_ROUNDS + 1),
            PROBE_COOLDOWN_MIN
        );
    }

    #[test]
    fn a_probe_hands_off_again_after_its_shorter_warm_up() {
        let mut stats = WindowStats::new();
        let mut votes = 0;
        let round = (1..=20)
            .find(|&round| {
                stats.record(3, 0);
                handoff_due(
                    &stats,
                    &mut votes,
                    round,
                    PROBE_WARMUP_ROUNDS,
                    4,
                    HandoffTarget::Mtp,
                    MOE_COSTS,
                )
            })
            .expect("hands off");
        assert!(round >= PROBE_WARMUP_ROUNDS + HANDOFF_VOTES - 1, "{round}");
        assert!(round < HANDOFF_WARMUP_ROUNDS + HANDOFF_VOTES - 1, "{round}");
    }

    fn parked_step(rows: i32) -> MlxArray {
        mlx_sys::zeros(&[1, rows, 2], MlxDtype::Bfloat16, None)
    }

    #[test]
    fn parked_rows_keep_the_window_and_count_what_they_drop() {
        let mut parked = ParkedRows::default();
        assert!(parked.joined().is_none());
        // 200 one-row steps, keeping at least 100 rows: whole joined blocks of
        // 64 steps leave from the front.
        for _ in 0..200 {
            parked.push(parked_step(1), 1, 100);
        }
        assert!(!parked.lost);
        assert_eq!(parked.rows + parked.dropped, 200);
        assert!(parked.rows >= 100, "{}", parked.rows);
        assert!(parked.rows < 100 + PARKED_BLOCK_STEPS, "{}", parked.rows);
        let joined = parked.joined().expect("rows");
        assert_eq!(joined.shape(), vec![1, parked.rows as i32, 2]);
    }

    #[test]
    fn code_with_scattered_rejections_stays_on_dflash2() {
        // The M5 Max regression: an eight-row code request (220 of 250 drafts
        // accepted) whose clustered partial rounds handed it to MTP and cost
        // 26%. Rejections every few rounds, two in a row, must not.
        let pattern = |round: u32| match round % 6 {
            2 => 2,
            3 => 3,
            _ => 7,
        };
        assert_eq!(run_pattern(60, 8, HandoffTarget::Mtp, pattern), None);
        assert_eq!(run_pattern(60, 8, HandoffTarget::Direct, pattern), None);
    }

    #[test]
    fn code_with_full_acceptance_stays_on_dflash2() {
        // Eight rows, all accepted, at 1.25 four-row rounds: 6.4 tokens per
        // unit against MTP's 4.9 and direct's 2.1.
        assert_eq!(run_rounds(40, 8, 7, HandoffTarget::Mtp), None);
        assert_eq!(run_rounds(40, 8, 7, HandoffTarget::Direct), None);
    }

    #[test]
    fn low_acceptance_hands_off_to_mtp_after_warm_up() {
        // Four rows, one draft accepted per round: MTP verifies the same rows
        // for less, so it wins, but only after the warm-up and three votes.
        let round = run_rounds(40, 4, 1, HandoffTarget::Mtp).expect("hands off");
        assert!(round > HANDOFF_WARMUP_ROUNDS, "{round}");
        assert!(
            round <= HANDOFF_WARMUP_ROUNDS + HANDOFF_VOTES + 2,
            "{round}"
        );
    }

    #[test]
    fn direct_decode_wins_only_when_dflash2_falls_below_it() {
        // Direct decode yields 1 / 0.47 = 2.1 tokens per four-row round. Two
        // drafts per round (about 3) stay on DFlash2, and so does one (about
        // 2.1, inside the margin)...
        assert_eq!(run_rounds(40, 4, 2, HandoffTarget::Direct), None);
        assert_eq!(run_rounds(40, 4, 1, HandoffTarget::Direct), None);
        // ...a round that commits only the anchor does not.
        assert!(run_rounds(40, 4, 0, HandoffTarget::Direct).is_some());
    }

    #[test]
    fn unreached_positions_inherit_the_last_observed_rate() {
        // Only four-row windows were verified and every draft was accepted: the
        // positions beyond them are assumed to behave the same way.
        let mut stats = WindowStats::new();
        for _ in 0..6 {
            stats.record(3, 3);
        }
        let rates = stats.rates();
        assert!(rates[2] > 0.9);
        assert!((rates[5] - rates[2]).abs() < 1e-9);
        assert_eq!(stats.best_window(8, round_cost_ms), 8);
        // Mostly rejected drafts do not extrapolate into a wide window.
        let mut weak = WindowStats::new();
        for _ in 0..6 {
            weak.record(3, 1);
        }
        assert!(weak.best_window(8, round_cost_ms) <= 4);
    }

    #[test]
    fn only_reached_positions_are_observed() {
        let mut stats = WindowStats::new();
        // Two drafts accepted in a window of seven drafts: positions 0, 1 hit,
        // position 2 reached and missed, positions 3.. never reached.
        stats.record(7, 2);
        assert_eq!(stats.seen[..4], [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(stats.hit[..4], [1.0, 1.0, 0.0, 0.0]);
        // A window that verifies two drafts never reaches a third position.
        let mut narrow = WindowStats::new();
        narrow.record(2, 2);
        assert_eq!(narrow.seen[..3], [1.0, 1.0, 0.0]);
    }

    #[test]
    fn expected_tokens_grow_with_the_window() {
        let stats = WindowStats::new();
        let mut previous = 0.0;
        for window in MIN_WINDOW..=8 {
            let tokens = stats.expected_tokens(window);
            assert!(tokens > previous);
            previous = tokens;
        }
        assert!(round_cost_ms_classic(8) > round_cost_ms_classic(4));
        assert!((round_cost_ms_classic(3) - round_cost_ms_classic(4)).abs() < 1e-9);
    }

    #[test]
    fn walk_accepts_the_longest_matching_prefix_and_adds_the_target_token() {
        // All seven drafts match: seven accepted plus the bonus token.
        let drafts = [1, 2, 3, 4, 5, 6, 7];
        let predicted = [1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(
            greedy_walk(&drafts, &predicted),
            Some((7, vec![1, 2, 3, 4, 5, 6, 7, 8]))
        );
        // The third draft differs: two accepted, then the target's own token.
        let predicted = [1, 2, 9, 4, 5, 6, 7, 8];
        assert_eq!(greedy_walk(&drafts, &predicted), Some((2, vec![1, 2, 9])));
        // The first draft differs: nothing accepted, one token committed.
        let predicted = [9, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(greedy_walk(&drafts, &predicted), Some((0, vec![9])));
        // A later match does not count after a mismatch.
        let predicted = [1, 9, 3, 4, 5, 6, 7, 8];
        assert_eq!(greedy_walk(&drafts, &predicted), Some((1, vec![1, 9])));
    }

    #[test]
    fn accept_cap_commits_the_targets_token_at_the_cut() {
        let drafts = [1_u32, 2, 3, 4, 5, 6, 7];
        // Three drafts match, then the target picks 9.
        let predicted = [1, 2, 3, 9, 5, 6, 7, 8];
        let (accepted, walked) = greedy_walk(&drafts, &predicted).unwrap();
        assert_eq!((accepted, walked.clone()), (3, vec![1, 2, 3, 9]));
        for (cap, expected_accepted) in [(None, 3), (Some(7), 3), (Some(3), 3), (Some(2), 2)] {
            let mut tokens = walked.clone();
            assert_eq!(
                cap_accepted_drafts(&mut tokens, accepted, cap),
                expected_accepted
            );
            // Kept drafts, then the target's choice for the next row.
            let mut expected = drafts[..expected_accepted].to_vec();
            expected.push(predicted[expected_accepted]);
            assert_eq!(tokens, expected, "cap {cap:?}");
            // The capped round keeps the anchor row and the kept drafts.
            let (emitted, keep) = linear_window_commit(&tokens, expected_accepted, 16, &[]);
            assert_eq!((emitted, keep), (expected, expected_accepted + 1));
        }
        // Cap zero: every round emits exactly the target's token after the anchor.
        let mut tokens = walked;
        assert_eq!(cap_accepted_drafts(&mut tokens, accepted, Some(0)), 0);
        assert_eq!(tokens, vec![predicted[0]]);
        let mut missed = vec![9_u32];
        assert_eq!(cap_accepted_drafts(&mut missed, 0, Some(0)), 0);
        assert_eq!(missed, vec![9]);
    }

    #[test]
    fn candidate_trace_commit_line_is_one_json_object() {
        let line = candidate_trace_commit_line(5, &[10, 20, 30], 2, 4, 8);
        assert_eq!(
            line,
            "{\"kind\":\"commit\",\"request\":5,\"tokens\":[10,20,30],\
             \"accepted_drafts\":2,\"matched_drafts\":4,\"window\":8}"
        );
        let parsed: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(parsed["tokens"].as_array().map(Vec::len), Some(3));
        assert!(candidate_trace_commit_line(0, &[], 0, 0, 3).contains("\"tokens\":[]"));
    }

    #[test]
    fn linear_commit_cuts_mid_window_by_budget_and_eos() {
        let drafts = [10_u32, 20, 30, 40, 50, 60, 70];
        let predicted = [10, 20, 30, 40, 50, 60, 70, 80];
        let (accepted, new_tokens) = greedy_walk(&drafts, &predicted).unwrap();
        assert_eq!(new_tokens, vec![10, 20, 30, 40, 50, 60, 70, 80]);
        let token_offset = 16usize;
        let verify_len = drafts.len() + 1;

        let (budget_tokens, budget_keep) = linear_window_commit(&new_tokens, accepted, 3, &[]);
        assert_eq!(budget_tokens, tokens_emitted_today(&new_tokens, 3, &[]));
        assert_eq!(budget_tokens, vec![10, 20, 30]);
        let (cache_len, captured_rows, hidden_rows) =
            committed_lengths(token_offset, verify_len, budget_keep);
        assert_eq!(cache_len, captured_rows);
        assert_eq!(hidden_rows, cache_len - token_offset);
        assert_eq!(budget_keep, 1 + budget_tokens.len().min(accepted));
        assert_eq!(cache_len - token_offset, 1 + budget_tokens.len());
        assert!(cache_len < token_offset + verify_len);

        let (eos_tokens, eos_keep) = linear_window_commit(&new_tokens, accepted, 8, &[40]);
        assert_eq!(eos_tokens, tokens_emitted_today(&new_tokens, 8, &[40]));
        assert_eq!(eos_tokens, vec![10, 20, 30, 40]);
        let (cache_len, captured_rows, hidden_rows) =
            committed_lengths(token_offset, verify_len, eos_keep);
        assert_eq!(cache_len, captured_rows);
        assert_eq!(hidden_rows, cache_len - token_offset);
        assert_eq!(eos_keep, 1 + eos_tokens.len().min(accepted));
        assert_eq!(cache_len - token_offset, 1 + eos_tokens.len());
        assert!(cache_len < token_offset + verify_len);

        let (full, full_keep) = linear_window_commit(&new_tokens, accepted, 8, &[]);
        assert_eq!(full, new_tokens);
        assert_eq!(full_keep, accepted + 1);
    }

    /// The production linear commit (walk, then window cut) against the shared
    /// cross-runtime corpus, not only the core oracle.
    #[test]
    fn linear_commit_matches_the_shared_speculation_corpus() {
        let corpus: serde_json::Value = serde_json::from_str(include_str!(
            "../../../ax-engine-core/tests/fixtures/speculation-v1.json"
        ))
        .unwrap();
        assert_eq!(corpus["schema_version"], "ax.engine.speculation.v1");
        let tokens = |value: &serde_json::Value| -> Vec<u32> {
            value
                .as_array()
                .unwrap()
                .iter()
                .map(|token| u32::try_from(token.as_u64().unwrap()).unwrap())
                .collect()
        };
        let cases = corpus["cases"].as_array().unwrap();
        assert!(!cases.is_empty());
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let drafts = tokens(&case["drafts"]);
            let predicted = tokens(&case["predicted"]);
            let budget = case["budget"].as_u64().unwrap() as usize;
            let eos = tokens(&case["eos"]);
            let walk = greedy_walk(&drafts, &predicted);
            if case.get("error").is_some() {
                assert_eq!(case["error"], "prediction_count", "{name}");
                assert_eq!(walk, None, "{name}");
                continue;
            }
            let (accepted, new_tokens) = walk.unwrap();
            assert_eq!(
                Some(accepted as u64),
                case["accepted_drafts"].as_u64(),
                "{name}"
            );
            let (emitted, keep) = linear_window_commit(&new_tokens, accepted, budget, &eos);
            assert_eq!(emitted, tokens(&case["emitted"]), "{name}");
            let retained = case["retained_draft_rows"].as_u64().unwrap() as usize;
            assert_eq!(keep, 1 + retained, "{name}");
        }
    }

    #[test]
    fn acceptance_telemetry_counts_post_cut_drafts() {
        let drafts = [10_u32, 20, 30, 40, 50, 60, 70];
        let predicted = [10, 20, 30, 40, 50, 60, 70, 80];
        let (accepted, new_tokens) = greedy_walk(&drafts, &predicted).unwrap();
        assert_eq!(accepted, 7);

        let (budget_tokens, budget_keep) = linear_window_commit(&new_tokens, accepted, 3, &[]);
        let budget_counted = committed_draft_count(accepted, budget_keep);
        assert_eq!(budget_counted, 3);
        assert_eq!(budget_counted, budget_tokens.len().min(accepted));
        assert!(budget_counted < accepted);
        let mut stats = WindowStats::new();
        stats.record(drafts.len(), budget_counted);
        assert_eq!(stats.hit[2], 1.0);
        assert_eq!(stats.hit[3], 0.0, "a draft past the budget is not a hit");

        let (eos_tokens, eos_keep) = linear_window_commit(&new_tokens, accepted, 8, &[40]);
        assert_eq!(eos_tokens, vec![10, 20, 30, 40]);
        assert_eq!(committed_draft_count(accepted, eos_keep), 4);

        let (_, full_keep) = linear_window_commit(&new_tokens, accepted, 8, &[]);
        assert_eq!(committed_draft_count(accepted, full_keep), accepted);

        let mut telemetry = MtpTelemetry::default();
        record_dflash2_committed_drafts(&mut telemetry, drafts.len(), budget_counted);
        assert_eq!(telemetry.accepted_tokens, budget_counted as u32);
        assert_ne!(telemetry.accepted_tokens, accepted as u32);
        record_dflash2_committed_drafts(
            &mut telemetry,
            drafts.len(),
            committed_draft_count(accepted, eos_keep),
        );
        assert_eq!(telemetry.accepted_tokens, 3 + 4);
        // The DFlash2 share is split out for metrics but still counts as MTP.
        assert_eq!(telemetry.accepted_source_dflash2_tokens, 3 + 4);
        assert_eq!(
            telemetry.draft_source_dflash2_tokens,
            2 * drafts.len() as u32
        );
        assert_eq!(
            telemetry.draft_source_mtp_tokens,
            telemetry.draft_source_dflash2_tokens
        );
        let mut decisions: Vec<(String, u32)> = Vec::new();
        telemetry.append_route_decisions(&mut decisions);
        assert!(decisions.contains(&("ax_mtp_accepted_source_dflash2_tokens".into(), 7)));
    }

    #[test]
    fn verify_eval_failure_keeps_the_request_ready_to_draft_again() {
        let (weights, target) = crate::dflash2::dflash2_tiny_fixture();
        let mut state = Dflash2RequestState::new(weights.clone());
        let width = weights.config().target_hidden_width();
        let hidden = mlx_sys::zeros(&[1, 2, width], MlxDtype::Bfloat16, None);
        mlx_sys::eval(&[&hidden]);
        let pending_ptr = hidden.data_raw();
        let pending_rows = hidden.shape()[1];
        state.pending_hidden = Some(hidden);
        state.captured_rows = 5;
        let block = weights.config().block_size;
        let window = MIN_WINDOW;

        crate::dflash2::fail_next_dflash2_capture_verify_eval_for_test(
            "injected capture/verify eval failure",
        );
        let failed = dflash2_draft_window(
            &mut state,
            3,
            &target,
            block,
            window,
            Dflash2DraftRead::EvalOnly,
        );
        assert!(
            matches!(failed, Err("tree verify evaluation failed")),
            "eval failure must decline the round"
        );
        let pending = state.pending_hidden.as_ref().expect("pending hidden");
        assert_eq!(pending.data_raw(), pending_ptr);
        assert_eq!(pending.shape()[1], pending_rows);
        assert_eq!(state.captured_rows, 5);
        assert_eq!(state.drafter.cache_offset(), 0);
        assert_eq!(state.drafter.cache_rows(), 0);

        let (drafts, _cursor) = dflash2_draft_window(
            &mut state,
            3,
            &target,
            block,
            window,
            Dflash2DraftRead::EvalOnly,
        )
        .expect("next round drafts");
        mlx_sys::eval(&[&drafts]);
        assert_eq!(drafts.data_u32().len(), window - 1);
        assert!(state.drafter.cache_offset() > 0);
        assert!(state.drafter.cache_rows() > 0);
        assert_eq!(state.captured_rows, 5);
        assert_eq!(
            state
                .pending_hidden
                .as_ref()
                .expect("pending hidden")
                .data_raw(),
            pending_ptr
        );
    }

    #[test]
    fn shape_mismatch_rewinds_the_drafter_after_a_successful_draft() {
        let (weights, target) = crate::dflash2::dflash2_tiny_fixture();
        let mut state = Dflash2RequestState::new(weights.clone());
        let width = weights.config().target_hidden_width();
        let hidden = mlx_sys::zeros(&[1, 2, width], MlxDtype::Bfloat16, None);
        mlx_sys::eval(&[&hidden]);
        let pending_ptr = hidden.data_raw();
        state.pending_hidden = Some(hidden);
        state.captured_rows = 5;
        let block = weights.config().block_size;
        let window = MIN_WINDOW;
        let (_draft_arr, cursor) = dflash2_draft_window(
            &mut state,
            3,
            &target,
            block,
            window,
            Dflash2DraftRead::Lazy,
        )
        .expect("draft");
        assert!(state.drafter.cache_offset() > 0);
        disable_dflash2_shape_mismatch(&mut state, cursor);
        assert!(state.disabled);
        assert_eq!(state.drafter.cache_offset(), 0);
        assert_eq!(state.drafter.cache_rows(), 0);
        assert_eq!(state.captured_rows, 5);
        assert_eq!(
            state
                .pending_hidden
                .as_ref()
                .expect("pending hidden")
                .data_raw(),
            pending_ptr
        );
    }

    /// EOS cut, then the output-budget cut, matching `apply_decode_result`
    /// followed by `truncate_sampled_tokens_for_stop`.
    fn tokens_emitted_today(tokens: &[u32], max_output: u32, eos: &[u32]) -> Vec<u32> {
        let mut output = Vec::new();
        for &token in tokens {
            output.push(token);
            if eos.contains(&token) {
                break;
            }
        }
        super::super::truncate_sampled_tokens_for_stop(output, 0, max_output, eos).0
    }

    /// Cache length, captured rows, and pending-hidden rows after a verify
    /// window is trimmed to `keep`.
    fn committed_lengths(
        token_offset: usize,
        verify_len: usize,
        keep: usize,
    ) -> (usize, usize, usize) {
        let mut cache = crate::kv_cache::MlxKVCache::new_contiguous(0);
        cache.set_seq_len(token_offset);
        cache.advance(verify_len);
        assert!(cache.trim_to(token_offset + keep));
        let captured_rows = token_offset + keep;
        let width = 2i32;
        let data = vec![0f32; verify_len * width as usize];
        let hidden = mlx_sys::MlxArray::from_raw_data(
            data.as_ptr().cast(),
            std::mem::size_of_val(data.as_slice()),
            &[1, verify_len as i32, width],
            mlx_sys::MlxDtype::Float32,
        );
        let pending = mlx_sys::slice(
            &hidden,
            &[0, 0, 0],
            &[1, keep as i32, width],
            &[1, 1, 1],
            None,
        );
        mlx_sys::eval(&[&pending]);
        let hidden_rows = pending.shape()[1] as usize;
        (cache.seq_len(), captured_rows, hidden_rows)
    }
}
