# AX Draft and DFlash2 on the same MLX serving endpoint

AX Draft can attach its independent checkpoint to the MLX native runner
in an opt-in experiment. A cold, complete eligible greedy text prefill
captures the target's final hidden row, seeds a request-local n-gram
table and returns the ordinary first token. Decode verifies the
anchor and native KV position against the scheduler before taking a
pair step. The request uses one target row at the last output position.
The benchmark uses the bias-calibrated model, a proposal margin of
1.0, a verifier margin of 0.125 and the selective MXFP4 projection
profile with a batched attention output.

The route is scoped to one concurrent request and a disabled native
prefix cache. The latter keeps the experimental prefill arithmetic
and hidden history out of ordinary prefix snapshots. Sampled,
processed-logit, tool-call, and structured requests are ineligible for
the route. Prefills requiring more than one scheduler item also use
the ordinary paths. This experiment covers a local M2 Ultra with
MLX 0.32.4 and graphs built with Rust 1.99.1.

## Matched serving results

Every measurement used the same optimized serving binary. Launches ran
sequentially in AX Draft, no-spec direct, then adaptive DFlash2 order,
with one untimed warmup per process. The binary SHA-256 is
`81cacaf932a4c7037050694324c8f1c3450f50d831fd525a3a73570fd742a66f`.
The local checkout included an independent DFlash2 branch-calibration
change and its opt-in calibration setting was unset.

| Cohort | Direct tok/s | AX Draft tok/s | DFlash2 tok/s | AX Draft exact vs direct | DFlash2 exact vs direct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 35.38 | 36.15 | 46.09 | 12/14 | 14/14 |
| Additional code | 35.79 | 36.32 | 45.93 | 5/6 | 6/6 |
| Chat | 35.99 | 33.23 | 37.06 | 4/6 | 4/6 |

On the 12 coding prompts where both output streams match the
same-build direct reference, AX Draft runs at 36.01 tok/s and DFlash2
at 45.96 tok/s. On the four chat prompts where both match, the rates are
33.89 and 36.30 tok/s. These selected subsets are diagnostic. On the full
coding cohort AX Draft commits 842 drafts and produces 1.31 post-anchor
tokens per decode step. DFlash2 commits 2,450 drafts and produces 3.20
post-anchor tokens per step. On chat the corresponding rates are 1.19
and 2.49 tokens per step.

AX Draft matches the earlier serving reference on all 20 inputs. The
same-build direct lane differs from that earlier reference on four
prompts. The matching table above uses the current no-spec serving
output as the reference. The AX Draft code differences are at
`tap-test-code-break` token 64 and `projection-code-1` token 114.
Both speculative lanes differ from current direct on `chat-budget`
token 83 and `chat-reading-zh` token 23.

A five-prompt direct control on the same binary restores the default
native memory prefix-cache budget. Core prefix reuse and disk prefix
caching stay disabled. The four differing prompts all return to
their earlier serving token sequences and the fifth prompt is stable.
The memory prefix-cache budget changes the observed direct baseline
under these settings. All three timed lanes use the same zero-budget
setting.

The serving edge control exercises one- and two-token budgets and a
temperature-0.8 request. These cases submit no drafts. The greedy
128-token continuation submits drafts and starts with the same first two
token IDs. Ten focused AX Draft tests also pass. Claude Code Opus 5.5
xhigh, Grok Build, Antigravity, and AX Code Qwen 4 Max reviewed the
serving experiment, with particular attention to the prefill anchor,
cache admission, and request budget.

[Native token IDs and timing receipts](ax-draft-serving-paired-runs.json).

## Reproduce

Run each route with the same server binary, Qwen 3.8 27B AXQ MXFP4
pack, and tokenized prompts. The harness starts the server on loopback
and shuts it down after each route. It disables prefix reuse and native
prefix caching for all three lanes. It measures generation after the
first emitted token with the same SDK timer, requires exact output
counts and verifies the stream matches the terminal response. The
benchmark counts 256 output tokens for code and 128 for chat, with
EOS ignored.

```sh
harness=benchmarks/results/ax-draft-scale/compare_dflash2.py
python "$harness" ax-draft --server "$server" --target "$pack" \
  --drafter "$ax_draft" --output-dir "$out"
python "$harness" direct --server "$server" --target "$pack" --output-dir "$out"
python "$harness" adaptive --server "$server" --target "$pack" \
  --drafter "$dflash2" --output-dir "$out"
```

AX Draft is selected with `AX_MLX_EXPERIMENTAL_AX_DRAFT_DIR`. Use
`AX_MLX_INVARIANT_MXFP4_QMV_FAST=1`,
`AX_MLX_PREFIX_CACHE_MAX_BYTES=0`,
`AX_MLX_PREFIX_CACHE_DISK_DISABLED=1` and one concurrent request.
The benchmark uses `--mlx-mtp-policy disabled` for AX Draft to keep
the packaged target head disabled. Its checkpoint is described in
[the bias calibration record](PAIR-ROUTING-REPLAY.md). The
[DFlash2 checkpoint and prompt set](DFLASH2-PAIRED.md) are unchanged
from the earlier probe-to-serving comparison.
