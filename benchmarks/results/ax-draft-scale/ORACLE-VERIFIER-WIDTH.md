# AX Draft verifier cost at matched prefixes

The Metal benchmark uses the Qwen 3.8 27B AXQ MXFP4 pack, MLX 0.32.4,
and the first-token fine-tuned AX Draft checkpoint on Apple M2 Ultra.
The target runs the exact Qwen setting and the selective MXFP4 profile
with batched attention output and a 0.125 verifier margin.

The benchmark builds canonical prefixes with singleton greedy decode.
After one warmup prefix on each prompt, it samples 16 prefixes spaced
five tokens apart. Every verifier trial clones the same canonical
cache and receives the next tokens from that cache's singleton trace.
The matched rejection controls replace the first or last proposal.
The test rotates the verifier trial order. Each timer includes verifier
forward, readback, cache commit or rollback, and any singleton recheck.
The lookup of known proposals and the caller's cache clone sit outside
the timer. The singleton reference times greedy decode plus cache
materialization. The test deliberately starts each trial on a canonical
cache, so it measures local token parity without accumulated drift.

The two coding prompts are `tap-test-code-heap` and
`hybrid-code-cursor`. The two chat prompts are `chat-budget` and
`chat-reading-zh`. Each row in the tables pools 32 prefixes per
cohort. All 576 baseline trials emitted the canonical tokens at
their respective prefixes and advanced the cache by the emitted count.

## Baseline

| Cohort | Rows | Mean ms, known drafts | Mean ms, first miss | Mean ms, last miss | Committed tok/s, known drafts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 1 | 30.72 | — | — | 32.55 |
| Code | 2 | 37.68 | 36.74 | — | 52.25 |
| Code | 3 | 52.61 | 51.25 | 53.31 | 54.64 |
| Code | 5 | 90.88 | 89.10 | 92.49 | 52.27 |
| Chat | 1 | 30.90 | — | — | 32.37 |
| Chat | 2 | 39.55 | 36.90 | — | 48.20 |
| Chat | 3 | 53.88 | 51.38 | 55.24 | 52.20 |
| Chat | 5 | 94.88 | 89.14 | 93.53 | 44.80 |

The code mean for three rows is about 15 ms above two rows on both
the known proposal and first-miss controls. This cost persists for
both outcomes and limits the value of an extra draft. In the chat
five-row lane, the margin guard reruns a singleton at 6 of 32 prefixes,
even with canonical proposals. The known-draft rates exclude the
cost of producing a draft and use replayed prefixes.

Applying the measured code and chat latency by width and acceptance
path to the 20 previously recorded teacher traces estimates 37.17
code and 33.52 chat tok/s for the one-draft hybrid. Filtering the
second learned token at a 2.0 margin estimates 36.87 and 33.17
tok/s with the new checkpoint. This replay uses the existing
request-local n-gram routing and a 0.9 ms estimate for neural
proposal work. It assumes canonical cache state and charges no
additional neural work for the second token, so the projection is
optimistic about its cost. The training and replay evidence does
not support widening the learned route under the current verifier.

## Three-row MXFP4 projection control

A separate executable enabled the existing row-invariant MXFP4
projection for three rows inside the AX Draft selective projection
scope. That kernel accepts up to four rows, but the existing
dispatch only applies it to two. The experiment left shape exclusions
and all other widths intact.

| Cohort | Rows | Baseline median ms, known drafts | Experimental median ms, known drafts |
| --- | ---: | ---: | ---: |
| Code | 2 | 36.51 | 37.08 |
| Code | 3 | 50.63 | 51.64 |
| Chat | 2 | 36.69 | 37.10 |
| Chat | 3 | 50.84 | 51.81 |

Every acceptance count, recheck and parity result reproduced on
the same 576 trials. The extra route showed no speed gain, with
small run-to-run movement also present at the unchanged two-row
width. The projection also matched singleton output bits for two
and three distinct rows across the tested FP16 and BF16 shapes.
The experimental dispatch was removed. These results identify
a width cost in the native verifier and leave the specific dominant
kernel for further measurement.

Claude Code Opus 5.5 xhigh and Antigravity reviewed the matched-prefix
method. They emphasized separating the verifier timer from proposal
and end-to-end time, checking shape-specific warmup, and preserving
parity reporting. Grok Build returned HTTP 402 and AX Code Qwen 4
Max returned HTTP 403.

[Raw paired trials and fixed-trace estimates](oracle-verifier-width-runs.json).
[Same-server AX Draft and DFlash2 comparison](AX-DRAFT-SERVING.md).
[Second-token training](SECOND-TOKEN.md).

## Reproduce

Use the four tokenized prompts from the paired serving cohort, in the
order listed above, and the first-token fine-tuned draft checkpoint.
The ignored test requires an exclusive output file and the pinned
model pack.

```sh
AX_DRAFT_TEST_TARGET="$pack" AX_DRAFT_TEST_CHECKPOINT="$draft" \
AX_DRAFT_ORACLE_PROMPTS="$prompts" AX_DRAFT_ORACLE_OUTPUT="$out" \
AX_MLX_QWEN_LINEAR_MTP_EXACT=1 AX_MLX_INVARIANT_MXFP4_QMV_FAST=1 \
  cargo +1.99.1 test --release -p ax-engine-mlx --bin ax_draft_teacher \
    oracle_verifier_width_at_fixed_prefixes -- --ignored
```
