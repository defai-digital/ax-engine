# AX Draft multi-token n-gram verification

The probe can verify up to four chained n-gram proposals in a single
causal target pass. The independent neural drafter still proposes one
token on rounds without an n-gram hit. The target checks the margin on
every row that would contribute an emitted token. If any checked
margin is too small, the verifier discards the clone and decodes the
anchor as a singleton.

On a partial accept, the verifier retains the anchor and accepted
draft rows. It restores the one-row GDN checkpoint when only the
anchor survives, or rebuilds the GDN convolution and recurrent state
from the accepted projection prefix for longer commits. It then
trims the attention cache and takes the next hidden state from the
last retained row.

## Native MLX benchmark

The fixed Qwen 3.8 27B AXQ MXFP4 target and fine-tuned 5e-5 independent
AX Draft checkpoint ran on an Apple M2 Ultra with MLX 0.32.4.
All arms use the exact Qwen setting, the batched-attention-output
selective MXFP4 profile, proposal margin 1.0, and verifier margin
0.125. They use the same release binary, prompt order and output
budgets, measuring decode after the first output token.
The depth is the maximum number of proposed n-gram tokens, excluding
the anchor. Code runs 14 inputs at 256 output tokens and chat runs six
inputs at 128 tokens. The standalone probe fixes output length and
ignores EOS. The serving and singleton columns compare identical full
token sequences against the two saved reference lanes.

| Cohort | N-gram depth | Decode tok/s | Tokens/round | Exact vs serving | Exact vs singleton |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 1 | 36.45 | 1.314 | 10/14 | 10/14 |
| Code | 2 | 34.97 | 1.357 | 13/14 | 13/14 |
| Code | 4 | 30.67 | 1.381 | 11/14 | 11/14 |
| Chat | 1 | 31.81 | 1.181 | 5/6 | 5/6 |
| Chat | 2 | 30.84 | 1.196 | 4/6 | 4/6 |
| Chat | 4 | 29.65 | 1.204 | 5/6 | 5/6 |

Code at depth 2 had 472 multi-draft n-gram rounds, 89 longer
partial commits, and 409 accepted n-gram tokens from 946 proposals.
Depth 4 committed 446 of 1,704, with 427 multi-draft rounds and 149
longer partial commits. Code produced 5.1% more tokens per decode
round at depth 4 while mean wall time per round grew from 36.05 to
45.02 ms. Depth 2 improves code token parity at a 4.1% throughput cost.
These data support keeping the multi-draft route in the diagnostic
probe. Native serving keeps the one-token n-gram route.

In the archived runs, the `verify_rows` counter charges three rows
for every singleton recheck. This undercounts rechecks that discard a
wider block. Token IDs, proposal counts, and decode timers are measured
independently of that counter. The current probe charges the discarded
block width plus one singleton row.

Claude Code Opus 5.5 xhigh and Antigravity reviewed the causal
transaction and suggested testing state after a rejected suffix and
after a forced margin fallback. Grok Build returned HTTP 402 and the
AX Code Qwen 4 Max retry returned HTTP 403.

The Metal transaction test passed. Changing both rejected tokens
preserved the two accepted drafts, correction, aligned hidden state
and all logical cache tensors. The next target token also matched
between the two trimmed caches. Forcing the margin fallback committed
one singleton row and produced the expected continuation. Ten AX
Draft library tests and the workspace format check also passed.

[Raw tokens and timings](ngram-depth-runs.json).
[Native serving reference](AX-DRAFT-SERVING.md).
[Previous GDN scope experiment](GDN-LAYER-SCOPE.md).

## Reproduce

Use the [fine-tuned checkpoint](PAIR-RANKER-FINETUNE.md) and the
tokenized prompts for the paired serving cohort. Run each depth in a
fresh process. The measured order was 1, 4, 2, with code then chat at
each depth.

```sh
cargo +1.99.1 build --release -p ax-engine-mlx --bin ax_draft_teacher
AX_MLX_QWEN_LINEAR_MTP_EXACT=1 AX_MLX_INVARIANT_MXFP4_QMV_FAST=1 \
  target/release/ax_draft_teacher "$pack" "$prompts" "$out" "$budget" \
    "$draft" 2 --min-margin 1 --ngram --ngram-depth "$depth" \
    --verify-margin .125 --selective-mxfp4-stock-output
```

Use the same local model and checkpoint for the opt-in transaction test.

```sh
AX_DRAFT_TEST_TARGET="$pack" AX_DRAFT_TEST_CHECKPOINT="$draft" \
AX_MLX_QWEN_LINEAR_MTP_EXACT=1 AX_MLX_INVARIANT_MXFP4_QMV_FAST=1 \
  cargo +1.99.1 test -p ax-engine-mlx --bin ax_draft_teacher \
    ngram_partial_commit_is_independent_of_rejected_suffix -- --ignored
```
