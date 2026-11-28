# AX Draft prefill and singleton arithmetic

The rival-loss checkpoint matched native direct serving on 14 of
14 code prompts and five of six chat prompts. Its only chat
difference begins at token 115 of `chat-shift`.
[Checkpoint and prior serving measurements](RIVAL-ROUTING.md).

The GPU audit reproduced the full 128-token `chat-shift` stream
against an exact-profile singleton trace from the same prefill.
The first GDN convolution and recurrent state already differed
at output token 3, with 8 of 30,720 convolution values and 29,481 of
786,432 recurrent values changed. The audit establishes that these
cache differences coexist with parity against that singleton
reference. Native no-spec direct remains the reference for serving.

## Isolation

Run all four AX Draft arms and direct with a common server executable
on Apple M2 Ultra, MLX 0.32.4, and the pinned Qwen 3.8 27B MXFP4 pack.
The rival-loss weights, 1.0 proposal margin, 0.125 verifier margin,
batched attention output and request-local n-gram route stay fixed.
Run one request at a time, disable prefix caches, and warm each server
before the recorded requests. Use four known near-tie cases to screen
changes. The code request runs 256 tokens and each chat request 128.
Throughput uses the SDK decode timer and excludes the first token.

The prefill arm inherits the runner's native arithmetic inside
`prefill_ax_draft`. The singleton arm scopes `AxDraft::singleton`
to native arithmetic for standalone steps, last-token steps, and
margin fallbacks. Its guard is dropped before the next round. The
combined arm does both. The pair verifier keeps its own exact
arithmetic scope in all four arms.

The separate relaxed library probe uses native prefill and singleton
arithmetic and the stock relaxed pair verifier, with no selective
projection profile. It stops at 128 tokens on all four prompts.
This probe changes three settings together and uses a different
timing boundary from native serving.

## Serving results

| AX Draft arithmetic change | Exact vs direct | First differing output tokens | Decode tok/s |
| --- | ---: | --- | ---: |
| Baseline | 3/4 | `chat-shift` 115 | 35.95 |
| Native prefill | 1/4 | `projection-code-1` 114, `chat-budget` 83, `chat-reading-zh` 23 | 36.17 |
| Native singletons | 3/4 | `chat-reading-zh` 23 | 36.38 |
| Both | 2/4 | `projection-code-1` 114, `chat-reading-zh` 23 | 36.40 |

The same-build direct lane reproduces all four saved reference streams.
Every treatment recovers `chat-shift` at position 115 and introduces
at least one other difference. Both prefill and singleton arithmetic
are sufficient interventions for this specific trace. They do not isolate
the first causal rounding difference. The relaxed library probe also
recovers `chat-shift`, with differences at tokens 83 and 23 of
`chat-budget` and `chat-reading-zh`, respectively.

These are screening runs with one launch per arm. The small measured
speed differences are descriptive. The current code throughput gap also
has limited exposure to margin rechecks alone. The baseline code
probe recorded 68 rechecks in 3,570 post-anchor tokens. Eliminating
one estimated 31 ms singleton cost per recheck would save about
2.1 seconds, versus the roughly 19-second reduction needed to reach
the historical 45.90 tok/s DFlash2 rate from that probe. This
calculation mixes probe and serving boundaries and estimates scale only.

Claude Code Opus 5.5 xhigh, Antigravity, and AX Code Qwen 4 Max
reviewed the design. Reviews emphasized separate cache and arithmetic
scope controls, the no-spec reference, and checking every token
before advancing a treatment. Grok Build returned HTTP 402.

## Direct arithmetic control

A fresh direct launch overrides `AX_MLX_QWEN_LINEAR_MTP_EXACT=0`
while preserving the rest of the harness settings. All four streams
match the ordinary direct lane, whose override is 1. No-spec
decode disables the exact verifier scope in both cases. This
control checks that changing load-time resolution of the exact flag
does not account for the four reference streams.

## Split singleton probe

The follow-up splits normal singleton work from the singleton used
after a failed verifier-margin check. The same release probe and
exact prefill and pair profile run all four combinations. Each
request generates 128 tokens. The stage uses the fresh native direct
tokens as the reference, truncated to the probe budget.

| Native singleton scope | Exact vs direct | First differing output tokens |
| --- | ---: | --- |
| None | 3/4 | `chat-shift` 115 |
| Margin fallback only | 2/4 | `projection-code-1` 114, `chat-shift` 115 |
| Normal singleton only | 1/4 | `projection-code-1` 114, `chat-reading-zh` 23 |
| Both | 3/4 | `chat-reading-zh` 23 |

Changing normal singleton arithmetic alone is sufficient to recover
`chat-shift` in the probe. Changing only the margin fallback is
insufficient. Either change in isolation alters `projection-code-1`,
while both together reproduce its direct stream. The mode interactions
rule out advancing any tested arithmetic change to the full suite.
The temporary runtime switches were removed. The checkpoint and
serving defaults retain the [previously measured](RIVAL-ROUTING.md)
14/14 code and 5/6 chat configuration.

[Raw GPU receipts and executable hashes](arithmetic-scope-runs.json).

Qwen 4 Max also reviewed the recorded outcomes and the gap
calculation. The receipt regenerated byte-for-byte. Eleven focused
AX Draft Rust tests and the formatting check passed.
