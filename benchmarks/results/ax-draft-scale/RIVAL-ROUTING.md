# AX Draft rival-ranker proposal margin

The [rival-only checkpoint](RIVAL-RANKER.md) reached 14/14
coding streams identical to direct greedy in native MLX serving.
This experiment changes only the margin for learned first-token
proposals. The runner still uses the request-local n-gram candidate
first and the target recheck margin stays at 0.125.

The checkpoint config accepts an optional `proposal_margin`. Older
checkpoints retain the default of 1.0. Loading rejects negative or
nonfinite values. The threshold is read per model and does not alter
the draft tensors or the target verification rules. The diagnostic
teacher still takes its separate `--min-margin` argument.

## Selection on teacher traces

The eight development coding traces select 1.75 by estimated
tokens per second from a twelve-value sweep. The replay assumes
the measured singleton, pair-hit and pair-miss costs, with an
estimated 0.9 ms for learned proposal work. Its fixed canonical
cache does not accumulate precision drift.

| Cohort | Margin 1 estimated tok/s | Margin 1.75 estimated tok/s | Learned attempts at 1 / 1.75 | Accepted at 1 / 1.75 |
| --- | ---: | ---: | ---: | ---: |
| Development code | 36.96 | 37.17 | 615 / 418 | 286 / 255 |
| Additional code | 37.59 | 37.61 | 497 / 381 | 264 / 240 |
| Chat | 33.62 | 33.90 | 250 / 146 | 81 / 66 |

The selection uses development code alone. Additional code and chat
are unchanged follow-up cohorts. A larger fraction of submitted
learned drafts is accepted, while fewer drafts are accepted overall.

## MLX measurements

Both margins ran on the Apple M2 Ultra using identical checkpoint
weights. The native streaming runs used the same release binary,
one pass per margin, and the saved direct greedy token streams as
the reference. The table reports aggregate decode throughput.

| Path | Cohort | Margin 1 tok/s | Exact | Margin 1.75 tok/s | Exact |
| --- | --- | ---: | ---: | ---: | ---: |
| Native serving | Code | 37.00 | 14/14 | 37.44 | 13/14 |
| Native serving | Additional code subset | 37.22 | 6/6 | 37.75 | 5/6 |
| Native serving | Chat | 33.87 | 5/6 | 34.08 | 3/6 |
| Library probe | Code | 36.81 | 14/14 | 37.57 | 13/14 |
| Library probe | Chat | 33.92 | 5/6 | 33.54 | 3/6 |

Both paths reproduce the same first differences at 1.75.
`projection-code-1` diverges at token 114, `chat-budget` at token 83,
and `chat-reading-zh` at token 23. `chat-shift` diverges at token 115
at both margins. The changed route therefore introduces token
differences that the fixed-cache replay cannot reveal. These runs
establish the differences by route, with the first causal numerical
difference still to be identified.

The checkpoint retains the 1.0 margin. The higher margin lifts the
single native code run by 1.2% and fails the token parity requirement.
The prior DFlash2 reference measured 45.90 tok/s on code and
36.99 tok/s on chat. DFlash2 and direct greedy were not rerun in
this experiment. Per-prompt streams, telemetry, and the replay
sweep are in [the run receipt](rival-routing-runs.json).

Eleven AX Draft Rust tests passed, including config compatibility,
and Ruff passed for the replay evaluator. Claude Opus 5.5,
Antigravity, and Qwen 4 Max reviewed the approach. The Grok CLI
returned HTTP 402.
