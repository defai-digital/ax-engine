# AX Draft exact pair profile and learning-rate decay

## Pair verifier

AX Draft's two-row verifier now disables both the relaxed target
scope and verify QMM when the existing exact Qwen profile is selected.
This follows the same exclusivity as the Qwen MTP verifier. The
ordinary two-row route uses the relaxed kernels. These tests concern
the causal two-row verifier.

The three first-divergence controls use the 128-token cap without
timing claims. The MLX-trained fixed-shortlist checkpoint matches all
three direct streams both before and after the profile change. The
NVFP4-trained depth-adapter checkpoint matches two of three both
before and after. Its first divergence remains token 83 of
`chat-budget`. The singleton from its speculative cache reproduces the
wrong ID. At that prefix, both logical tensors are different in all
48 GDN layers, and all 16 attention layers have altered K and V.
The layer-0 convolution tail also differs, so a margin fix at the LM
head alone is insufficient.

Enabling the pre-existing `AX_MLX_INVARIANT_MXFP4_QMV_FAST=1` under
the corrected exact profile removes that divergence on the single
chat control. The full-cohort comparison below tests whether this
extends to the other prompts.

## Training

Both seeds use the fixed 3,080 token IDs, width 256, rank-64
depth adapter, 758 train prompts and 28 held-out prompts. Training uses
the same saved NVFP4 target recording and runs on CPU. The cosine
schedule starts at 1e-3 and sets 1e-4 after the final update. The
previous constant-rate training is the comparison.

| Training steps | Learning rate | Seed 0 tokens/round | Seed 1 tokens/round |
| ---: | --- | ---: | ---: |
| 2,500 | Constant | 1.4179 | 1.4378 |
| 2,500 | Cosine | 1.4464 | 1.4688 |
| 10,000 | Constant | 1.4394 | 1.4270 |
| 10,000 | Cosine | 1.4712 | 1.4894 |

The 2,500-step cosine arms average 1.344 tokens per round on the
10 code prompts. The 10,000-step cosine arms average 1.333 on code
and score higher on math and prose. The long-code online probe uses
seed 0 of the 2,500-step schedule. The checked-in trainer reproduced
the pilot seed-0 weights byte for byte. [Offline runs](schedule-offline.json)

## Native MLX probe

M2 Ultra 192 GB, MLX 0.32.4 and the Qwen 3.8 27B AXQ MXFP4 target.
All runs below use the exact Qwen profile, fixed prompts and greedy
decode. Code uses eight requests at 256 tokens. Chat uses six at
128 tokens. Each lane runs once on the same host after training has
finished. The mixed-profile lane uses the earlier binary that
armed relaxed kernels under the exact setting. All draft lanes use
proposal margin 1.0, verifier margin 0.125 and the request-local
n-gram path.

| Cohort | Lane | Decode tok/s | Accepted drafts | Exact vs direct |
| --- | --- | ---: | ---: | ---: |
| Code | Direct | 32.35 | 0 | 8/8 |
| Code | Earlier mixed profile | 37.10 | 502 | 6/8 |
| Code | Corrected exact profile | 37.11 | 502 | 6/8 |
| Code | Corrected exact profile with cosine weights | 37.21 | 507 | 7/8 |
| Code | Corrected exact profile and invariant MXFP4 projection | 28.73 | 471 | 8/8 |
| Chat | Direct | 32.45 | 0 | 6/6 |
| Chat | Corrected exact profile | 33.48 | 116 | 4/6 |
| Chat | Corrected exact profile and invariant MXFP4 projection | 27.49 | 117 | 6/6 |

The corrected profile reproduces the older code outputs on this host.
Both invariant lanes use the existing NVFP4-trained depth-adapter
checkpoint. The invariant projection restores all 14 output streams
on these prompts at a lower decode rate than direct. The cosine
checkpoint improves code parity and still differs at token 92 of
`tap-test-code-uri`. These single passes leave performance parity with
DFlash2 open. [Raw outputs](exact-pair-online.json)

Reproduce the training comparison with the v3 recipe from
[the accuracy study](ACCURACY.md), adding `--cosine-lr` and the
selected step count. For the runtime comparison, use
`AX_MLX_QWEN_LINEAR_MTP_EXACT=1` on direct and hybrid probes, with
`AX_MLX_INVARIANT_MXFP4_QMV_FAST=1` on the invariant lane. Reuse the
[code prompts](mlx-long-code-prompts.jsonl) and
[chat prompts](mlx-chat-prompts.jsonl) with the corresponding cap.
