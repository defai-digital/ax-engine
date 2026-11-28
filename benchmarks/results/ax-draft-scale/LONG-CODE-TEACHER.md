# Longer code teacher continuations for AX Draft

This experiment tests adding later code supervision to the existing
one-token v3 draft model. Generate one target-only teacher capture
per request. Add either the first 24 captured tokens or up to 96,
including the first EOS when available. The two arms use the same
requests and identical initial tokens. A third arm uses only the
existing 886-request training scope.

The new corpus uses 120 HumanEval task statements with a deterministic
language rotation across Python, Rust, TypeScript, Go, Java and C++.
The teacher generates the continuation after the opening code fence.
The prompt builder reads the problem statement and task ID. It does
not run code, consume canonical solutions, or score tasks with the
HumanEval harness. Another 12 task IDs from the same permutation are
reserved for transfer evaluation. They are disjoint by task ID as
well as complete tokenized prompt. [Pinned HumanEval input](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz).

Training uses the same rival checkpoint, fixed shortlist, first-token
objective, batch size, update count, and two seeds for all data arms.
It scores only n-gram misses. The later rows in the 96-token arm
also increase the share of new code examples under uniform sampling.
The comparison measures the combined effect of the extra supervision
and its sampling share. It does not isolate the effect of longer
inference context.

The operating margin stays at 1.0 for every replay. Existing code
is evaluated on eight development and six followup requests. The
new 12-request code set uses the same two-row costs, stopping at the
first EOS. Chat uses its measured verifier costs and math uses the
code costs as a proxy. All replay rates use fixed teacher features
and exclude cache drift. Early and later top-1 counts exclude the
terminal singleton slot and split after the first 23 possible labels.

## Fixed-teacher replay

All training runs use MLX 0.32.4 on the M2 Ultra GPU. Each arm runs
1,200 updates with batch size 128. The short and long arms add 1,143
and 3,974 in-shortlist n-gram misses to the same 19,219-example
control. The 96-token cap extends 119 of the 120 added requests
beyond the 24-token version. Thirty teacher traces reach EOS within
the 96-token capture.

| Training rows | Existing code dev | Existing code followup | New code | Chat | Math |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm start | 38.67 | 39.32 | 40.91 | 34.91 | 39.15 |
| Continued base, seed 0 | 38.70 | 39.29 | 40.57 | 35.39 | 39.00 |
| Short, seed 0 | 38.79 | 39.34 | 42.17 | 35.48 | 39.16 |
| Long, seed 0 | 38.88 | 39.43 | 43.53 | 35.39 | 39.54 |
| Continued base, seed 1 | 38.50 | 39.35 | 40.45 | 35.52 | 38.85 |
| Short, seed 1 | 38.82 | 39.43 | 42.19 | 35.35 | 39.16 |
| Long, seed 1 | 38.83 | 39.13 | 43.75 | 35.25 | 39.47 |

Rates are estimated decode tokens per second. On 12 fresh HumanEval
tasks, long-minus-short is +1.36 and +1.56 tok/s. Paired resampling
by request gives 95% percentile intervals [0.86, 1.88] and
[0.99, 2.19] tok/s. On later n-gram misses in that cohort, the long
models predict 301 and 297 of 524 labels, versus 241 and 239 for
the short models. The first 23 positions differ by only two or
three correct predictions. The older six-code followup estimates
move in opposite directions across seeds. The positive result
is specific to this prompt format and topic family.

## Native serving on the 12 new code tasks

The clean server from the CPU proposer experiment evaluates direct,
the original rival checkpoint, the seed-0 short and long checkpoints,
and DFlash2 in that order. Each lane starts a fresh process and uses
an untimed warmup. The AX Draft lanes use Accelerate for proposal
scoring and Metal for the target. The requests stop at EOS or 128
tokens, and all arms emit the same 1,290 timed decode tokens.
[Same-server CPU proposer setup](PROPOSER-DEVICE.md).

| Route | Decode tok/s | Exact vs. direct | Accepted drafts | Reported decode steps |
| --- | ---: | ---: | ---: | ---: |
| Direct | 35.51 | 12/12 | 0 | — |
| AX Draft warm start | 41.31 | 12/12 | 375 | 923 |
| AX Draft short | 42.56 | 12/12 | 405 | 894 |
| AX Draft long | 43.87 | 12/12 | 442 | 863 |
| DFlash2 | 66.98 | 12/12 | 1,111 | 197 |

The long checkpoint runs 6.2% faster than the warm start and 3.1%
faster than the short control. It accepts 442 of 679 drafts instead
of 375 of 693. DFlash2 remains 23.11 tok/s ahead on this workload.
The corresponding output per reported decode step is 1.49 for AX
Draft long and 6.55 for DFlash2. Those counts are telemetry from
each route. They quantify why a one-proposal training improvement
leaves a large gap on continuously generated code.

## Existing code and chat regression screen

Fresh native direct streams were captured on the same server. The
code control uses the original rival model, and chat uses the
six-request specialist. The long checkpoint is the same seed-0
artifact that passed 12/12 on the new code suite.

| Cohort | Direct tok/s | Control tok/s | Control exact | Long tok/s | Long exact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 35.83 | 38.78 | 4/4 | 38.22 | 3/4 |
| Chat | 36.01 | 35.91 | 6/6 | 35.99 | 5/6 |

The existing serving checkpoints remain in use for their respective
workloads. The long-code checkpoint is preserved separately as
`mlx-long-code-teacher-96-0`.

## Verification

The generated requests reproduce byte for byte. The 1,006 short-arm
state and token slices match the corresponding long-arm prefixes.
All six trained checkpoints contain finite weights and preserve the
configuration and frozen transition tensors. The replay and serving
summaries each reproduce byte for byte from their saved inputs.
Claude Code Opus 5.5, Antigravity, and AX Code Qwen 4 Max reviewed
the experiment. Grok Build returned HTTP 402.

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/build_long_code_teacher_prompts.py" "$human_eval" \
  "$pack/tokenizer.json" "$prompts"
python "$bench/build_long_code_teacher_prompts.py" "$human_eval" \
  "$pack/tokenizer.json" "$fresh_prompts" --start 120 --count 12
export AX_MLX_QWEN_LINEAR_MTP_EXACT=1 AX_MLX_INVARIANT_MXFP4_QMV_FAST=1
export AX_MLX_PIPELINE_GRANULARITY=layer
"$teacher" "$pack" "$prompts" "$raw_teacher" 96
"$teacher" "$pack" "$fresh_prompts" "$fresh_teacher" 128
python "$bench/prepare_long_code_training.py" "$rival" "$scopes" \
  --base "$mixed_teacher" "$mixed_prompts" --added "$raw_teacher" "$prompts" \
  --exclude "$code_prompts" "$chat_prompts" "$math_prompts" "$chat_holdout" "$fresh_prompts" \
  --eos 248046 248044
for arm in base short long; do
  for seed in 0 1; do
    python "$bench/finetune_pair_ranker.py" "$rival" "$scopes/$arm" "$trained/$arm-$seed" \
      --exclude-prompts "$code_prompts" "$chat_prompts" "$math_prompts" "$chat_holdout" "$fresh_prompts" \
      --steps 1200 --seed "$seed" --learning-rate 0.0001 --rival-weight 0.5 \
      --abstention-weight 0.1 --ngram-training-prompts "$scopes/$arm/prompts.jsonl"
  done
done
python "$bench/replay_long_code_training.py" \
  --code "$code_teacher" "$code_prompts" --chat "$chat_teacher" "$chat_prompts" \
  --math "$math_teacher" "$math_prompts" --fresh-code "$fresh_teacher" "$fresh_prompts" \
  --fresh-eos 248046 248044 --warm-start "$rival" --trained "$trained" --prepared "$scopes"
```

The EOS-aware serving runs use `compare_dflash2.py --respect-eos`
with the fresh prompt file and `--output-tokens 128`.

[Training, replay and serving receipts](long-code-teacher-runs.json).
