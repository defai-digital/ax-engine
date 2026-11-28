# AX Draft extra continuation sources

This replay searches for one-token proposals that the normal
request-local n-gram table and the current neural ranker miss. It
preserves the two-row verifier and existing n-gram priority. Both
extra sources run only where the existing n-gram lookup returns
no candidate.

The sparse request-local source matches the current anchor and
selected earlier offsets. It can bridge an intervening token that
differs between code fragments. A transition enters the table
after its continuation token becomes part of the prefix. A key
votes by observed count and breaks a tie by recency. The sweep
includes two- and three-token sparse contexts and anchor-only
backoff. The second source is a static table of exact contexts
of length two through six from the combined MLX training teacher.
Its 886 training prompts contribute 32,224 generated tokens and
87,009 contexts. Evaluation prompt IDs, exact tokenized evaluation
inputs, and the checkpoint's other held-out IDs are excluded.

The direct-lookup variant tests minimum context length, support,
and vote fraction. The reranking variant adds a weighted vote
to each eligible shortlist logit, using the strongest matching
context per token. It then applies the ordinary top-two margin
gate. The margin-only control independently selects its threshold
on development code. All reported selected configurations then
stay fixed on the other six code prompts and six chat prompts.

## Fixed-trace results

All rates are estimated tok/s using the same
[per-layer verifier costs](SCHEDULED-VERIFIER-WIDTH.md).
Replay advances by the matched draft and target token. It omits
new lookup and scoring overhead and accumulated cache drift.
The fixed-margin neural baseline uses 1.0. Each rerank arm compares
with the dev-selected margin-only baseline for the same checkpoint.

| Checkpoint and method | Development code | Additional code | Chat |
| --- | ---: | ---: | ---: |
| Rival, fixed-margin baseline | 38.67 | 39.32 | 34.91 |
| Rival, sparse lookup | 38.76 | 39.29 | 35.01 |
| Rival, static lookup | 38.73 | 39.21 | 35.03 |
| Rival, tuned margin only | 38.70 | 39.14 | 34.94 |
| Rival, sparse rerank | 38.84 | 39.10 | 34.96 |
| Rival, static rerank | 38.73 | 39.08 | 34.92 |
| Continued control, fixed-margin baseline | 38.75 | 39.48 | 35.21 |
| Continued control, sparse lookup | 38.84 | 39.47 | 35.29 |
| Continued control, static lookup | 38.82 | 39.47 | 35.35 |
| Continued control, tuned margin only | 38.85 | 39.38 | 35.11 |
| Continued control, sparse rerank | 38.95 | 39.46 | 35.09 |
| Continued control, static rerank | 38.91 | 39.39 | 35.11 |

Sparse lookup exposes useful candidates that the heuristic often
fails to select. The hindsight calculation knows the correct
proposal, can choose a singleton, and pays no proposal cost.
It enables the extra candidates at the same ordinary n-gram miss
positions. For the rival ranker, the sparse source covers 92
additional development and 66 additional follow-up code positions
before accounting for step skipping. The corresponding hindsight
estimates rise from 42.52 to 43.51 and from 43.51 to 44.53 tok/s.
The static table adds 20 and 17 positions. Even the sparse hindsight
values remain below the [45.97 tok/s native DFlash2
reference](MATCHED-RANKER-REFRESH.md) under these assumptions.

The best development gain is 0.15 estimated tok/s. On additional
code the rival checkpoint loses throughput under both selected
reranking policies. The continued checkpoint's sparse rerank improves
by 0.08 tok/s on additional code and loses a small amount on chat.
These changes omit real lookup cost. No configuration advances to
native serving in this campaign.

Synthetic checks cover prefix causality, holdout IDs and duplicated
evaluation inputs, unchanged ordinary n-gram priority, a zero-strength
control, and the final output budget in the hindsight calculation.
All four replay receipts reproduced byte-for-byte. The rival
no-extra baseline matches the existing evaluator. Claude Opus 5.5,
Antigravity, and Qwen 4 Max reviewed the protocol. Grok Build returned
HTTP 402.

[Policies, replay results, and hindsight bounds](sparse-ngram-replay-runs.json).

## Reproduce

Use the same code/chat recordings, checkpoints, and combined
teacher data from the [earlier shortlist experiment](SHORTLIST-ABSTENTION.md).
The default experiment uses sparse request-local keys. Append
`--training-recording "$training_teacher" --training-prompts
"$scale_prompts" "$chat_training_prompts"` for the exact static table.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/replay_sparse_ngram.py" "$recordings" \
  "$bench/scheduled-verifier-width-runs.json" "$draft"
```
