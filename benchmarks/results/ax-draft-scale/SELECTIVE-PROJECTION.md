# Selective MXFP4 projection in the AX Draft pair probe

The AX Draft causal verifier can use the stock batched projection for
the Qwen 3.8 27B feed-forward and GDN input shapes while retaining the
singleton reduction order in other eligible MXFP4 projections. This
mode is scoped to the explicit two-row native probe and uses a distinct
model-config compile-cache identity. The direct reference does not
enter the selective scope.

## Root-cause controls

The frozen coding cohort has eight requests at 256 greedy tokens. The
NVFP4-trained v3 depth-adapter checkpoint uses proposal margin 1.0,
the request-local n-gram route, and target margin 0.125. All measurements
are local on M2 Ultra with MLX 0.32.4. Each coding lane measures 2,040
tokens after prefill.

| Projection experiment | Direct tok/s | AX Draft tok/s | Exact vs direct |
| --- | ---: | ---: | ---: |
| All eligible projections invariant | 32.30 | 28.45 | 8/8 |
| Reuse FP4 unpack across token rows | 32.30 | 21.03 | 8/8 |
| Selective, pair then direct | 32.27 | 35.01 | 8/8 |
| Selective, direct then pair | 32.50 | 34.81 | 8/8 |

The four AX Draft lanes above use the same checkpoint. The full invariant,
unpack-reuse and two selective runs each accept 471 proposals on the
coding cohort. This fixes the accepted-output workload for the speed
comparison. BF16 and FP16 unit cases preserve singleton bits at input
widths 512, 5120, 6144 and 17408 under the unpack-reuse rewrite. The
rewrite was discarded for its speed loss. GPU counters were not
collected, so pressure on registers or occupancy remains a hypothesis.

The full invariant coding lane attempted 1,003 pairs and issued 43
extra singleton rechecks. It had 566 ordinary singleton cycles,
1,569 total cycles, and 471 accepted drafts. If singleton and retry
steps cost the measured mean of about 31 ms, the estimated pair
cost including drafting and commit is 52.6 ms. This is a cost model,
with approximately 1.3 seconds attributable to rechecks. Eliminating
those rechecks alone would leave the lane slower than direct.

The three-prompt projection screening crosses which shapes use the
invariant kernel. Groups are A (FFN), B (GDN input), C (6,144-wide
input), and D (remaining eligible shapes). The following matches are
against each prompt's same-profile singleton outputs.

| Invariant groups | Exact prompts |
| --- | ---: |
| A | 3/3 |
| B | 3/3 |
| A + B | 2/3 |
| C | 1/3 |
| D | 3/3 |
| A + B + C | 2/3 |
| A + B + D | 2/3 |
| C + D | 3/3 |
| A + C + D | 1/3 |
| B + C + D | 2/3 |

The effects interact across projection groups. The screening supports
lower projection cost for the C + D candidate and does not isolate one
GDN operation as the origin of every mismatch. Grok Build, Claude Code
Opus 5.5 xhigh, and Antigravity reviewed the diagnostic. AX Code's
Qwen 4 Max request returned HTTP 403. Claude Code also reviewed
the scoped implementation and its compile-key isolation.

## Scoped implementation and new prompts

| Cohort | Direct tok/s | Selective tok/s | Exact vs direct |
| --- | ---: | ---: | ---: |
| Original eight coding prompts, scoped CLI | 32.33 | 34.88 | 8/8 |
| Six new coding prompts, scoped CLI | 32.13 | 35.02 | 5/6 |
| Six chat prompts, shape-screening build | 32.45 | 32.43 | 5/6 |

The two timing orders on the established code cohort show gains of 8.5%
and 7.1%, and the final scoped CLI gives a gain of 7.9%. The independent
coding inputs and the previously saved chat inputs both show a mismatch.
The selective mode remains an opt-in probe.

The new Python weather-station prompt first differs at output token 114.
The verifier did recheck. A singleton on the speculative state still
returns ID 57, while the raw pair on direct state returns the expected
ID 220. Full invariant verification matches the direct trace on this
prompt through the 128-token audit cap. The chat prompt first differs at
token 115. Its singleton on the accumulated speculative state also
returns the observed wrong token. Both findings support a history
component in the remaining errors. These runs do not establish which
stock projection first introduced the differences.

[Raw outputs](selective-projection-runs.json),
[new coding prompts](selective-projection-fresh-prompts.jsonl) and
[cache audits](selective-projection-audits.jsonl).

## Reproduce

Use the [code prompts](mlx-long-code-prompts.jsonl) and the NVFP4-trained
seed-0 v3 checkpoint described in [the accuracy study](ACCURACY.md).

```sh
export AX_MLX_QWEN_LINEAR_MTP_EXACT=1
export AX_MLX_INVARIANT_MXFP4_QMV_FAST=1
probe=target/release/ax_draft_teacher
"$probe" "$pack" "$prompts" direct.jsonl 256 --direct
"$probe" "$pack" "$prompts" selective.jsonl 256 "$draft" 2 \
  --min-margin 1 --ngram --verify-margin 0.125 --selective-mxfp4
python scripts/evaluate_ax_draft.py direct.jsonl selective.jsonl
```
