# AX Draft parent-conditioned second-token adapter

This experiment extends the [frozen-first second-token trainer](SECOND-TOKEN.md).
The existing transition adds parent-dependent vocabulary scores. The
new residual also lets the first proposed token modulate the features
that feed the second position. A bottleneck of width 32 or 64 projects
the shared draft context, multiplies it by a gate derived from the
parent embedding, and projects it back into the draft width. The
residual starts at zero. The first scorer and shared trunk remain frozen.

Training uses the M2 Ultra GPU with MLX 0.32.4. The same warm-start
checkpoint, shortlist, reachable examples, excluded prompts, seed,
batch size and learning rate are used across the 600-step arms.
The longer width-64 run changes only the update budget. The frozen
tensors and all other depth rows are byte-identical to the base
checkpoint. The repeated width-32 run reproduces all code and chat
replay statistics.

| Adapter | Updates | Last-50 training loss | Code ungated double hits | Chat ungated double hits |
| --- | ---: | ---: | ---: | ---: |
| Existing transition control | 600 | 1.662 | 291 | 38 |
| Width 32 | 600 | 1.229 | 299 | 36 |
| Width 64 | 600 | 1.050 | 291 | 32 |
| Width 64 | 2,000 | 0.715 | 297 | 33 |

The first-token margin stays at 1.0 for all lanes. Ungated here means
the second-position margin is zero. The first predictions still match
1,194 of 3,570 code tokens and 178 of 762 chat tokens.

## Replay with measured verifier costs

The evaluator uses the one-, two-, and three-row means from the
[matched-prefix measurement](ORACLE-VERIFIER-WIDTH.md). It charges the
observed path for a full accept or first or second draft rejection.
The trace replay uses the frozen first scorer when the second margin
does not clear the threshold. It omits proposal time, the n-gram
route and accumulated numerical drift. The three-row figures choose
the highest estimated throughput across the six measured second
margins separately for each model and cohort.

| Checkpoint | Best code tok/s with three-row attempts | Best chat tok/s with three-row attempts |
| --- | ---: | ---: |
| First-token fine-tuned baseline | 36.62 | 33.70 |
| Existing transition control | 36.68 | 33.68 |
| Width 32 | 36.65 | 33.78 |
| Width 64 | 36.57 | 33.66 |
| Width 64, 2,000 updates | 36.47 | 33.35 |
| Neural pairs only | 36.75 | 33.81 |

The lower training loss provides little improvement on this reused
holdout, and no tested margin recovers the cost of widening neural
verification. Conditional weights use a distinct offline filename,
which prevents the existing serving loader from loading the base
model while silently ignoring the new tensors. No serving route
changes in this experiment.

Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max
reviewed the interpretation. Grok Build returned HTTP 402. Python
lint, frozen-weight checks, artifact isolation and training replay
reproduction passed.

[Raw training and replay results](conditional-second-token-runs.json).
[Contiguous suffix replay](SUFFIX-DRAFT-REPLAY.md).

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/finetune_second_token.py" "$draft" "$training_teacher" "$candidate" \
  --exclude-prompts "$code_prompts" "$chat_prompts" --steps 600 --conditional-width 32
python "$bench/evaluate_second_token.py" "$code_teacher" "$draft" "$candidate" \
  --measured-cohort code
python "$bench/evaluate_second_token.py" "$chat_teacher" "$draft" "$candidate" \
  --measured-cohort chat
```
