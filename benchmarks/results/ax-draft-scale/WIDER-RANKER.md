# AX Draft first-token ranker width

This experiment expands the [rival ranker](RIVAL-RANKER.md) from
width 256 to width 512 or 768, while preserving the v3 checkpoint
layout and 3,080-token shortlist. The expansion copies the old
parameters into the corresponding channels. A seeded random
projection activates the new channels, and a second random block
mixes only those channels. New outputs and connections back into
the old channels start at zero. The new activations can therefore
provide a gradient to the extra vocabulary projection columns
from the first update.

The two expansions reproduced all 128 sampled argmax IDs before
training. The maximum absolute logit difference was 0.000031 at
width 512 and 0.000042 at width 768. MLX can choose a different
reduction for the wider matrices. The seeded initialization was
byte-identical in a repeat. The new vocabulary projection columns
became nonzero during training.

All six arms use the same ranker start, seed, 25,401 in-shortlist
teacher rows, batch size 128, 1,200 updates, and learning rate
0.0001. The unexpanded arms continue training at 256. Each width
uses either cross-entropy or the hardest-rival loss. Parameters
shared with the first scorer can affect later draft positions, so
the experiment evaluates the opt-in native one-draft route. Training
prompts and the evaluation inputs are disjoint by ID and complete
token sequence.

## Teacher replay

The development and additional code cohorts have eight and six
requests, respectively. Chat has six. Replay uses a fixed proposal
margin of 1.0 to isolate the training arm, with mean verifier path
costs from the [per-layer microbenchmark](SCHEDULED-VERIFIER-WIDTH.md).
It estimates the same 0.9 ms proposal cost for each width.

| Width and objective | Development code tok/s | Additional code tok/s | Chat tok/s |
| --- | ---: | ---: | ---: |
| 256, source | 38.67 | 39.32 | 34.91 |
| 256, cross-entropy | 38.54 | 39.34 | 35.28 |
| 512, cross-entropy | 38.57 | 39.38 | 35.39 |
| 768, cross-entropy | 38.55 | 39.40 | 35.26 |
| 256, rival | 38.80 | 39.43 | 35.25 |
| 512, rival | 38.70 | 39.53 | 35.15 |
| 768, rival | 38.73 | 39.48 | 35.27 |

The largest width reduces the last-50-batch loss from 0.090 to
0.063 for the rival objective. The fixed-trace development
throughput is still below the width-256 continued control.
Native serving compares the best expanded arm by development code,
width 768 with rival loss, against the matched width-256 rival arm.
The fixed-cost replay does not model a wider scorer's actual
runtime cost or accumulating verifier cache differences.

## Native serving

Use M2 Ultra, MLX 0.32.4, the Qwen 3.8 27B MXFP4 pack, and the
same server from the [per-layer scheduling test](VERIFIER-SCHEDULING.md).
Run one process per checkpoint, with one warmup. Every new lane uses
per-layer GPU submission and proposal margin 1.0. Code requests emit
256 tokens and chat requests emit 128. The SDK decode timer excludes
the prefill anchor, and exactness uses the saved direct greedy IDs.
The source row comes from the preceding experiment, run with the same
server. Direct greedy and DFlash2 were not rerun.

| Ranker | Code exact | Code tok/s | Chat exact | Chat tok/s |
| --- | ---: | ---: | ---: | ---: |
| Source, width 256 | 14/14 | 37.80 | 5/6 | 34.39 |
| Continued rival, width 768 | 13/14 | 37.96 | 4/6 | 34.79 |
| Continued rival, width 256 | 13/14 | 38.13 | 5/6 | 34.77 |

The new runs are ordered width 768 and then width 256. The width-768
ranker accepts 868 coding drafts versus 881 for the continued control
and 842 for the source. The wider run differs from direct at token 170
of `hybrid-code-log` and tokens 83 and 23 of `chat-budget` and
`chat-reading-zh`. The continued control differs at token 114 of
`projection-code-1` and token 23 of `chat-reading-zh`. The source
differs at token 115 of `chat-shift`. These are sequential, single-seed
observations on a reused suite.

The secondary width-512 screen uses the same server and selects the
rival arm because it leads the six additional-code replays. The screen
uses three known code regressions and three known chat regressions.
Expansion would advance to the full suite only if all six streams match
direct. This is a regression screen, selected after the primary run.

The width-512 arm matches one of three code and zero of three chat
streams. The exact failing positions are 64 on `tap-test-code-break`,
170 on `hybrid-code-log`, 115 on `chat-shift`, 83 on `chat-budget`,
and 23 on `chat-reading-zh`. Its screen throughput is 37.80 code
and 34.09 chat tok/s. It did not advance to the full suite.

The measured widening does not provide a speed gain with preserved
token parity. The best existing native measurements remain the
source's 14/14 code at 37.80 tok/s and the separately tested
continued checkpoint's 6/6 chat at 34.84 tok/s. The prior DFlash2
reference is 45.90 code and 36.99 chat tok/s.

Ruff, invalid-width checks, initial-logit checks, frozen transition
and holdout checks, and replay reproduction passed. Claude Code
Opus 5.5 xhigh and Antigravity reviewed the design. Qwen 4 Max
reviewed the measured results after the initial design request
returned HTTP 403. Grok Build returned HTTP 402.

[Training, replay and native serving receipts](wider-ranker-runs.json).

## Reproduce

Use the rival warm start, combined MLX teacher, and benchmark
recordings from the [shortlist experiment](SHORTLIST-ABSTENTION.md).
Repeat with widths 512 and 768, or omit the expansion option for
the width-256 control. Choose rival weight 0 for cross-entropy or
1 for hardest-rival loss.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/finetune_pair_ranker.py" "$draft" "$training_teacher" "$candidate" \
  --exclude-prompts "$bench/mlx-long-code-prompts.jsonl" \
    "$bench/selective-projection-fresh-prompts.jsonl" "$bench/mlx-chat-prompts.jsonl" \
  --steps 1200 --learning-rate .0001 --rival-weight "$weight" --expand-width "$width"
python "$bench/evaluate_first_token.py" "$recordings" \
  "$bench/scheduled-verifier-width-runs.json" "$draft" "$candidate" --cost-arm layer
```

For the native benchmark use [the scheduling harness](VERIFIER-SCHEDULING.md#reproduce)
with `--ax-draft-pipeline layer`.
