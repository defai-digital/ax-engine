# AX Draft committed-parent proposal replay

AX Draft normally predicts the token after the committed anchor using
that anchor and the target hidden row immediately before it. This
experiment also computes logits from the preceding hidden row and
anchor, with the current committed anchor as the second-token parent.
Both inputs are available on the canonical teacher prefix before the
next token is observed. The first decode position and out-of-shortlist
parents use the ordinary first scorer.

The second scorer uses the [existing depth adapter and parent
transition](CONDITIONAL-SECOND-TOKEN.md). Four arms warm-start the
[rival-only checkpoint](RIVAL-RANKER.md), keep the first scorer
frozen, and train 600 steps on M2 Ultra with the combined MLX teacher
recording. The reachable control uses only the 19,115 examples where
the first scorer picks the recorded parent. Three committed-parent
arms use all 20,993 in-shortlist two-token windows. Their
parent-conditioned residual widths are 0, 32, and 64. Training and
evaluation share no prompt IDs or complete tokenized prompts.

## Scorer cost

The MLX Python microbenchmark uses 179 individual code teacher
positions with a shortlist parent. It samples every second prompt,
starting at position 1 and stepping seven tokens within that prompt.
It warms each branch on the first eight positions, then rotates the
order of four branches at each position. Each run builds fresh
single-position scoring graphs and materializes the top-two scores
and argmax before reading the results on the host.

The width-64 head and 0.25 blend are used in both passes. The cached
arm prepares the previous features outside the timer. The recomputed
arm uses the previous raw hidden row and applies the draft trunk inside
the timer. The serial rescue evaluates the first score and then the
second score in separate device submissions, using cached prior
features. Its timing assumes the rescue gate fires on the measured
position. Cached and recomputed blends agree on every measured argmax
and score gap.

| Branch | First pass median ms | Repeat median ms | Paired incremental ms, first / repeat |
| --- | ---: | ---: | ---: |
| First scorer | 0.437 | 0.452 | |
| Blend, cached features | 0.504 | 0.521 | 0.066 / 0.068 |
| Blend, recompute features | 0.514 | 0.528 | 0.079 / 0.075 |
| Serial rescue, cached features | 0.830 | 0.859 | 0.393 / 0.405 |

The cached arm measures the scoring cost with those features already
available. AX Draft skips the ranker on n-gram hits and can skip an
intermediate position on a fully accepted pair. A live implementation
would need to retain the appropriate committed hidden row and handle
skipped feature computations, without reusing state from a rejected
draft. These Python timings exclude that integration.

## Fixed-trace replay

Keep n-gram priority and use the [measured per-layer verifier
costs](SCHEDULED-VERIFIER-WIDTH.md). The blend combines current
and previous logits. The rescue policy consults the previous scorer
only when the current one abstains, then uses a separate margin for
the prior prediction. Both retain one draft per verification round.
The main replay charges 0.079 ms for each eligible recomputed blend
and 0.393 ms only when the serial rescue consults the prior scorer.
The replay applies the code scorer costs to each cohort and uses
fixed teacher features without rolling cache drift.

Development code selects a 0.25 blend of the width-64 scorer and a
1.25 proposal margin. The first-score control independently selects
the same margin. All rates are estimated tokens per second.

| Cohort | First scorer at 1.25 | Selected blend, free extra scorer | Selected blend, recompute cost |
| --- | ---: | ---: | ---: |
| Development code | 38.70 | 38.76 | 38.72 |
| Additional code | 39.14 | 39.30 | 39.25 |
| Chat | 34.94 | 35.02 | 34.98 |

The extra score's gains are small at the fixed development threshold.
The first scorer reaches 39.32 additional code and 35.03 chat tok/s
at the best tested thresholds for those cohorts. Those follow-up
thresholds are observations, rather than deployed settings. Serial
rescue also loses to first-score routing on development code at the
measured cost. The cached-feature estimate shifts development code
only to 38.72 tok/s for the selected blend. The replay evidence does
not justify adding a new native state path. The prior native
37.80 tok/s result and the 45.90 tok/s DFlash2 reference were not
rerun.

Synthetic controls passed for score alignment, unavailable parents,
threshold routing and supplemental cost accounting. Checkpoint
checks confirmed frozen first-score tensors and exclusions.
The replay output reproduced byte-for-byte. Claude Code Opus 5.5
xhigh and Antigravity reviewed the feature availability and timing
limits. Grok Build returned HTTP 402 and AX Code Qwen 4 Max
returned HTTP 403.

[Training, microbenchmarks and replay results](committed-parent-runs.json).

## Reproduce

Use the rival checkpoint, the combined teacher recording from the
[shortlist experiment](SHORTLIST-ABSTENTION.md), and the same
ordered code and chat recordings.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/finetune_second_token.py" "$rival" "$training_teacher" "$candidate" \
  --exclude-prompts "$bench/mlx-long-code-prompts.jsonl" \
    "$bench/selective-projection-fresh-prompts.jsonl" "$bench/mlx-chat-prompts.jsonl" \
  --steps 600 --conditional-width 64 --committed-parent
python "$bench/replay_committed_parent.py" "$recordings" \
  "$bench/scheduled-verifier-width-runs.json" "$rival" "$candidate" \
  --extra-proposal-ms .078917 --extra-rescue-ms .3925
```
