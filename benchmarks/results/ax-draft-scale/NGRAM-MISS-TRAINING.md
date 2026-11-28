# AX Draft training on n-gram misses

Native AX Draft queries the learned ranker only when the request-local
n-gram table returns no candidate. The trainer can now use this
condition to select both in-shortlist examples and examples for the
optional abstention loss. The filter replays prompt and teacher
tokens in prefix order using the existing 2-, 3-, and 4-token lookup.
It inspects candidate presence before observing the label. It uses the
bounded replay envelope of fewer than 4,096 total tokens.

The filter retains 19,219 of 25,401 in-shortlist rows and 4,529 of
5,937 outside-shortlist rows in the combined MLX training recording.
All arms exclude the evaluation prompt IDs. We also compare complete
tokenized inputs to rule out exact duplicates. A direct prefix-scan
control agrees with candidate presence on all 33,998 recorded
positions that have a training prompt and on exhaustive short binary
token sequences. These checks cover presence, while the replay's
candidate choice and latency model remain approximations.

A position is eligible for the learned branch in this teacher replay
even if a previous live pair would skip it. Live accumulated state
and emitted prefixes may also differ. The evaluator therefore reports
route-specific counts on all fixed teacher positions and separately
replays the actual progression of singletons and pairs. The native
harness remains the reference for full streams and speed.

## Fixed teacher traces

Four arms run 600 steps, batch size 128 and seed 0 on the Apple M2
Ultra GPU. The original rival checkpoint arms use learning rate
0.0001, and the continued-control checkpoint arms use 0.00003.
The second warm start matched all six chat reference streams on
two previous runs. Each pair trains with abstention loss weight 0
or 0.3. The different warm starts use different learning rates, so
comparisons across starts do not isolate initialization.

The second screen interpolates complete float32 tensors between
the original rival checkpoint and the continued control at 25%,
50%, and 75% of the continued-control update. It preserves the
layout and the frozen transition tensors.

| Checkpoint | Dev correct / proposed on n-gram misses | Dev est. tok/s | Additional code est. tok/s | Chat est. tok/s |
| --- | ---: | ---: | ---: | ---: |
| `mlx-pair-rival-3e-4-0` | 381 / 763 | 36.96 | 37.59 | 33.62 |
| `mlx-pair-abstain-control-0` | 398 / 828 | 36.98 | 37.68 | 33.98 |
| `mlx-pair-abstain-0.3-0` | 387 / 734 | 37.19 | 37.62 | 34.27 |
| `miss-chat-.3` | 389 / 787 | 37.04 | 37.79 | 33.96 |
| `miss-chat-0` | 399 / 837 | 37.02 | 37.68 | 34.00 |
| `miss-rival-.3` | 382 / 758 | 36.99 | 37.58 | 34.18 |
| `miss-rival-0` | 402 / 848 | 37.03 | 37.55 | 33.87 |
| `blend-25` | 384 / 773 | 37.00 | 37.65 | 33.93 |
| `blend-50` | 388 / 789 | 37.01 | 37.75 | 33.93 |
| `blend-75` | 398 / 800 | 37.03 | 37.76 | 33.99 |

The best new arm by estimated eight-prompt development code speed is
`miss-chat-.3` at 37.04 tok/s, compared with 36.98 for its warm start.
The previous all-position abstention arm still leads the offline development code
and chat replay among these checkpoints. The new winner improves
follow-up code replay to 37.79 tok/s while also producing nine fewer
confident correct development proposals than its warm start.

## Native serving

Use the same Apple M2 Ultra, MLX 0.32.4, optimized server binary,
Qwen 3.8 27B MXFP4 target and saved direct greedy reference as the
[shortlist experiment](SHORTLIST-ABSTENTION.md). The server process
restarts for each lane and performs an untimed warmup. Each code
request runs 256 output tokens, each chat request runs 128, and
the SDK timer excludes the prefill anchor. DFlash2 and direct
were not rerun.

Run the development winner on all 20 requests, then the best
interpolation by development speed and the lower-rate miss-only
continuation without abstention on chat. The secondary arms advance
to the code suite if their chat streams are all exact.

| Checkpoint | Code exact | Code tok/s | Chat exact | Chat tok/s |
| --- | ---: | ---: | ---: | ---: |
| Original rival | 14/14 | 37.00 | 5/6 | 33.87 |
| Prior continued control | 13/14 | 36.65 | 6/6 | 34.00 |
| `miss-chat-.3` | 13/14 | 37.10 | 4/6 | 34.31 |
| `blend-75` | | | 5/6 | 34.15 |
| `miss-chat-0` | | | 3/6 | 33.96 |

The selected arm accepts 869 coding drafts versus 842 for the
original rival. Its output differs at token 114 of
`projection-code-1`, token 83 of `chat-budget` and token 23 of
`chat-reading-zh`. The selected arm gains about 0.10 code tok/s
in a single run and reduces exactness on both cohorts. The two
secondary arms also miss the chat gate. The prior checkpoints
remain the serving choices. These results leave the speed gap to
the earlier 45.90 code and 36.99 chat DFlash2 measurements open.

Ruff, Python compilation, synthetic row-selection and counter
controls, and duplicate- and missing-prompt checks passed. The
offline output reproduced byte-for-byte. Claude Code Opus 5.5
xhigh, Antigravity, and AX Code Qwen 4 Max reviewed the selection
and its limitations. Grok Build returned HTTP 402.

[Native tokens, training and replay receipts](ngram-miss-training-runs.json).

## Reproduce

Use the [shortlist experiment inputs](SHORTLIST-ABSTENTION.md),
the expanded training prompts generated by the
[scale experiment](README.md#reproduction), and the chat training
fixtures. Use weight 0 or 0.3. Set the learning rate to 0.0001
with the rival-only warm start and 0.00003 with the continued control.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/finetune_pair_ranker.py" "$draft" "$training_teacher" "$candidate" \
  --exclude-prompts "$bench/mlx-long-code-prompts.jsonl" \
    "$bench/selective-projection-fresh-prompts.jsonl" "$bench/mlx-chat-prompts.jsonl" \
  --ngram-training-prompts "$scale_prompts" "$bench/mlx-chat-training-prompts.jsonl" \
  --steps 600 --learning-rate "$rate" --rival-weight 1 --abstention-weight "$weight"
python "$bench/evaluate_first_token.py" "$recordings" \
  "$bench/oracle-verifier-width-runs.json" "$candidate"
```

The interpolation tensors use `rival + float32(fraction) *
(continued - rival)` with the common checkpoint config. All three
native lanes use the [serving harness](AX-DRAFT-SERVING.md#reproduce).
