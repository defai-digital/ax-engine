# AX Draft second-token fine-tuning on MLX

Train the second draft position of the fine-tuned v3 checkpoint on an
Apple M2 Ultra with MLX 0.32.4. The first-position scorer, shared trunk,
and output projection are frozen. Updates affect only depth embedding
and gate row 1, and the parent and child transition tensors. The
transition adds a score conditioned on the first proposed token to each
second-position logit in the existing 3,080-token shortlist.

The train and holdout splits follow the [first-token fine-tuning
record](PAIR-RANKER-FINETUNE.md). The 758-request teacher split
contains 19,473 positions with two consecutive shortlist labels.
The frozen first scorer predicts the correct next token at 17,077
of these positions. Train on those reachable positions for 600 steps
with seed 0, batch size 128, AdamW at 3e-4, and an L2 penalty toward
the starting weights. The frozen checkpoint tensors and all other depth
rows match the starting checkpoint exactly.

## Canonical trace replay

Each second-token prediction uses the first token chosen by the
model. The first margin must be at least 1.0, and the second margin
must meet the threshold in the table. Evaluate all canonical positions
with enough output budget to emit two drafts and one target token.
The first draft prediction matches 1,194 of 3,570 code positions
and 178 of 762 chat positions for both checkpoints.

| Cohort | Second margin | Base double hits / eligible | Fine-tuned double hits / eligible |
| --- | ---: | ---: | ---: |
| Code | 0 | 297 / 1,949 | 291 / 1,949 |
| Code | 2.0 | 169 / 395 | 180 / 386 |
| Chat | 0 | 34 / 371 | 38 / 371 |
| Chat | 2.0 | 16 / 55 | 15 / 57 |

With a second margin of 2.0, the simulated code rate increases from
1.281 to 1.285 tokens per round. The chat rate is 1.167 for both
checkpoints. Using the earlier 31 ms singleton and 38 ms pair costs,
the fine-tuned checkpoint's estimated break-even cost for a three-row
attempt is 48.1 ms on code and 44.5 ms on chat at this margin. This
replay uses fixed canonical state, excludes n-grams and models neither
extra proposal time nor target rechecks. Break-even is relative to the
same replay with neural pairs only. The fine-tuned second token remains
an offline candidate.

## Native n-gram stage timings

A separate MLX probe uses the same checkpoint as the
[unprofiled n-gram depth experiment](NGRAM-DEPTH.md), with four
code prompts and 128 generated tokens. Profile mode synchronizes
stages for attribution. Its timing is for this subset and this timer.

| N-gram depth | Decode tok/s | Verify s | Commit s | Exact vs serving |
| --- | ---: | ---: | ---: | ---: |
| 1 | 31.91 | 8.58 | 0.26 | 4/4 |
| 2 | 33.91 | 8.19 | 0.13 | 4/4 |
| 4 | 30.32 | 9.90 | 0.17 | 4/4 |

At depth 4, the largest added time on this subset is in the target
verify phase. The depth 2 subset result warrants a control that holds
the input prefix and verify width fixed while changing the proposal
source. Claude Code Opus 5.5 xhigh and Antigravity reviewed the analysis
and suggested an oracle using known target tokens on the same prefixes.
Grok Build returned HTTP 402 and AX Code Qwen 4 Max returned HTTP 403.

[Training, replay, and profiling receipts](second-token-runs.json).

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/finetune_second_token.py" "$draft" "$training_teacher" "$candidate" \
  --exclude-prompts "$code_prompts" "$chat_prompts"
python "$bench/evaluate_second_token.py" "$code_teacher" "$draft" "$candidate"
python "$bench/evaluate_second_token.py" "$chat_teacher" "$draft" "$candidate"
```

For the stage timings, take the first four code prompts from the paired
serving cohort and append `--profile` to the probe command in
[NGRAM-DEPTH.md](NGRAM-DEPTH.md). Use an output budget of 128 and run
depths 1, 2, and 4 in that order.
