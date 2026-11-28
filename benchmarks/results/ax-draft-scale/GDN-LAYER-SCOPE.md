# AX Draft GDN projection scope

This experiment measures whether invariant input projections can be
limited to early transformer layers while preserving greedy token
parity. The runs use the fine-tuned 5e-5 AX Draft checkpoint and
Qwen 3.8 27B AXQ MXFP4 on an Apple M2 Ultra GPU with MLX 0.32.4.

The prototype temporarily clears the selective MXFP4 projection policy
inside verifier GDN input projection calls on transformer layers with
indices below the chosen limit. It gives the invariant input projection
graph a separate compile-cache identity. Prefill, singleton steps,
and the rest of each verifier layer keep their usual projection policy.
The tests use two-row verification, n-gram proposals, a draft margin of
1.0, and a verifier margin of 0.125.

## Four regressions

Each prompt generates 128 tokens. The serving column uses the saved
native no-spec serving output. The probe column uses a separate saved
singleton probe output under an explicit exact profile. Decode rates
count tokens after the first emitted token and use the native library
probe timer.

| Transformer layer limit | Exact vs serving | Exact vs probe | Decode tok/s |
| --- | ---: | ---: | ---: |
| 0 | 0/4 | 1/4 | 36.19 |
| 1 | 2/4 | 3/4 | 35.94 |
| 4 | 2/4 | 3/4 | 36.19 |
| 16 | 3/4 | 2/4 | 35.02 |
| 32 | 2/4 | 3/4 | 35.47 |
| 64 | 3/4 | 4/4 | 34.52 |
| 0, repeat | 0/4 | 1/4 | 36.40 |

Layer 0 alone restores two of three coding outputs against the serving
reference. The 16-layer limit restores the Chinese reading output
against the serving reference but differs from the probe for the same
input. The all-layer limit restores all three coding outputs against
both references. The differences vary with layer scope.

## Full prompt sets

The 16-layer limit matched the most serving references among the
partial limits in the four-prompt screen. The expanded probe uses 256
tokens for code and 128 for chat, and includes the screening inputs.

| Cohort | Exact vs serving | Exact vs probe | Decode tok/s |
| --- | ---: | ---: | ---: |
| Code | 12/14 | 12/14 | 35.76 |
| Chat | 6/6 | 4/6 | 32.92 |

The 16-layer limit gives up two exact coding matches compared with the
earlier all-layer probe at 34.70 tok/s. The prototype was removed after
the measurement and the audit tool was retained. These runs use the
library probe timing boundary and the earlier saved serving reference.

## State audit

The new suffix `--audit-layer INDEX` selects a GDN transformer layer
for the same-prefix convolution and recurrent comparisons. The
existing `--audit` suffix selects the first available GDN layer.
The audit records its selection in `gdn_audited_layer`.

On `hybrid-code-cursor`, both the 1- and 64-layer limits preserve layer
0 convolution and recurrent state for all 93 checked commits. Layer 1
differs at the first comparable commit in both cases, after three
output tokens. With all GDN input projections invariant, 1,473 of
30,720 convolution values and 750,617 of 786,432 recurrent values
differ at layer 1. The final token sequence still matches both
references in these four audit runs, with and without auditing.
This comparison gives each path
its own incoming hidden rows. A layer-local replay would need identical
incoming hidden rows and GDN state to attribute the mismatch to an
operation at that layer.

Claude Code Opus 5.5 and Antigravity reviewed the experiment design.
Both identified same-input layer replay as the test for local
equivalence and called out compile-cache separation. Grok Build
returned HTTP 402 and AX Code Qwen 4 Max returned HTTP 403.
Claude Code also reviewed the diagnostic diff and the layer validation
messages were clarified. Ten focused AX Draft library tests passed.

[Previous invariant projection measurements](GDN-INPUT-INVARIANCE.md).
[Native serving reference](AX-DRAFT-SERVING.md).
[Token IDs and timing receipts](gdn-layer-scope-runs.json).
