# AX Draft three-row verifier stage costs

The [matched-prefix benchmark](ORACLE-VERIFIER-WIDTH.md) found a
roughly 15 ms increase from two to three verified rows on the Apple M2
Ultra with MLX 0.32.4 and the Qwen 3.8 27B AXQ MXFP4 pack. This
follow-up attributes costs and tests an alternative FFN projection.

## Stage attribution

The two profiled prompts are `tap-test-code-heap` and `chat-budget`.
Each width receives 16 canonical prefixes per prompt. The trial resets
the prefill and GDN counters before verification. It synchronizes the
post-norm hidden rows before timing the affine8 vocabulary projection.

| Prompt | Rows | GDN input projections, ms | GDN recurrent update, ms | Full-attention-layer FFN, ms | Vocabulary head, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 2 | 38.05 | 36.69 | 15.12 | 2.09 |
| Code | 3 | 41.45 | 36.44 | 17.28 | 2.22 |
| Chat | 2 | 37.82 | 35.79 | 14.56 | 2.08 |
| Chat | 3 | 42.06 | 35.93 | 17.08 | 2.19 |

These are medians of synchronized diagnostic counters. The stage
barriers and profile-gated paths change overlap and fusion. The FFN
column covers the 16 full-attention layers. The remaining 48 layers
use the GDN layer implementation. The small vocabulary-head and
recurrence deltas point away from those stages as the main source of
the two-to-three-row increase.

A separate interleaved microbenchmark reuses the real quantized weights
from layer 0. It uses six distinct random BF16 rows with a fixed seed,
five discarded repetitions and 30 timed repetitions per shape.

| Stock projection | Two rows, ms | Three rows, ms |
| --- | ---: | ---: |
| Packed FFN gate/up | 0.376 | 0.468 |
| FFN down | 0.272 | 0.330 |
| Packed GDN QKV/Z | 0.248 | 0.296 |
| GDN output | 0.188 | 0.212 |

The four isolated projections account for about 13 ms of additional
time if their differences are multiplied by the corresponding layer
counts. This cross-check assumes the exact same measured shapes and
serial execution. Splitting three rows
into two plus one, or padding them to four, was slower on these stock
MLX projections. The raw results include the output-value comparisons.

## FFN projection experiment

The prototype uses the existing MXFP4 window QMM on three-row FFN
gate, up and down projections inside the selective AX Draft verifier.
The other projection groups, recurrent kernels and vocabulary head use
the regular route. The prototype's dispatch trace confirms that the
experimental kernel ran. Its reduction order can change logits, so
the model-level output checks include both fixed and rolling caches.

| Cohort | Baseline three-row median, ms | FFN-window median, ms | Canonical matches |
| --- | ---: | ---: | ---: |
| Code | 50.63 | 48.57 | 32/32 |
| Chat | 50.84 | 48.71 | 32/32 |

The matched-prefix experiment uses known drafts, excludes proposal
generation and runs with profiling disabled. The two-row controls
shift from 36.51 to 36.63 ms on code and from 36.69 to 36.84 ms on
chat. All 576 trials, including forced rejections, reproduce the
singleton tokens at their tested prefixes.

### Rolling output control

The same executable ran the standard two-draft n-gram probe with
the FFN experiment disabled and enabled. The four code prompts
generate 256 tokens and the six chat prompts generate 128. Values
count tokens after the anchor and compare full outputs against the
saved no-spec serving reference. Code runs baseline then experiment.
Chat runs experiment then baseline.

| Cohort | Baseline tok/s | FFN-window tok/s | Baseline exact | FFN-window exact |
| --- | ---: | ---: | ---: | ---: |
| Code | 35.27 | 36.33 | 4/4 | 3/4 |
| Chat | 32.12 | 31.15 | 4/6 | 4/6 |

The experiment changes `projection-code-1` at token 114. A singleton
evaluated on the speculative cache chooses the same alternate token
as the verifier, while the canonical cache chooses the reference
token with a margin of 0.015625. This supports accumulated numerical
drift as a contributor to the error. On chat the route recovers
`chat-budget` and changes `chat-shift`, leaving the same aggregate parity
with a different set of exact streams. The FFN prototype was removed
after measurement. The profiling hooks and benchmark remain available.
Ten focused AX Draft tests and the four-projection reproduction ran
successfully.

Claude Code Opus 5.5 xhigh and Antigravity reviewed the method.
They emphasized separate synchronized diagnostic and unprofiled
timing lanes, matched prefixes and token checks. Grok Build returned
HTTP 402 and AX Code Qwen 4 Max returned HTTP 403.

[Raw stage, projection, oracle and rolling receipts](verifier-width-stage-runs.json).
[Prior rolling n-gram experiment](NGRAM-DEPTH.md).
[Paired DFlash2 serving comparison](AX-DRAFT-SERVING.md).

## Reproduce

Use `probe_width_projections.py "$pack"` with the pinned target weights
and the existing [matched-prefix test](ORACLE-VERIFIER-WIDTH.md#reproduce).
For the stage timings, give it only `tap-test-code-heap` and
`chat-budget`, and add these variables to the test invocation.

```sh
AX_MLX_PREFILL_PROFILE=1 AX_MLX_LINEAR_ATTENTION_PROFILE=1
```

The FFN experiment temporarily armed the existing verify-QMM window
kernel in `qw_direct` only for width 3 when the AX Draft selective
scope is active. It admitted MXFP4 FFN shapes (5,120 × 17,408,
5,120 × 34,816, and 17,408 × 5,120) and used the existing kernel
eligibility checks and fallback. Reproduce the rolling control with
`--ngram-depth 2` and the standard [probe command](NGRAM-DEPTH.md#reproduce).
