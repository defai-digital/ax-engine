# AX Draft MLX multi-layer feature ablation

This experiment evaluates independent AX Draft checkpoints trained from
scratch on Qwen 3.8 27B AXQ MXFP4 greedy traces on an M2 Ultra. A recorded
feature row pairs with the token it predicts. The draft uses that token
as the anchor and predicts tokens after it.

The multi-layer format concatenates target post-layer features at
zero-based indices 15, 31 and 47, followed by the final post-norm row.
The drafter normalizes each feature block independently before its
learned projection. The teacher and native MLX verifier share the tap
order. During verification the drafter retains features from the last
row on the accepted path.

The 166-prompt corpus contains 138 training and 28 held-out prompts.
Both arms see the same 96-token traces, shortlist, training objective
and optimizer steps. The final-row control has width 256. The
multi-layer width is chosen to minimize the parameter-count difference
with the control. The online probe uses the 12 fresh `tap-test-`
prompts within the held-out set.

## Recorded acceptance

The 4,096-token cap produced 2,783 train-observed token IDs and covered
69.8% of first labels on the held-out set. The seven-draft vocabulary
oracle was 3.009 output tokens per round. This bound assumes a perfect
ranker on the recorded traces.

| Features | Seed | Width | Parameters | First-token top-1 | First-token top-8 | Seven-draft tokens/round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final row | 0 | 256 | 2,895,295 | 16.88% | 33.38% | 1.196 |
| Final row | 1 | 256 | 2,895,295 | 17.52% | 33.08% | 1.200 |
| Three taps and final | 0 | 107 | 2,891,173 | 11.58% | 27.67% | 1.139 |
| Three taps and final | 1 | 107 | 2,891,173 | 12.33% | 28.46% | 1.146 |
| Three taps and final | 0 | 256 | 6,827,455 | 9.92% | 23.65% | 1.112 |

The parameter-matched multi-layer head lost on both seeds. Raising its
width to 256 also lost. The oracle and the achieved acceptance still
differ substantially.

## Native MLX decode

Each local pass uses the same 12 prompts and 1,140
decode tokens after prefill. Speed and exact token identity use direct
greedy as the reference. The margin threshold of 1.0 comes from the
earlier gated-draft experiment.

| Route | Decode tok/s | Accepted drafts | Exact prompts |
| --- | ---: | ---: | ---: |
| Direct greedy | 32.46 | 0 | 12/12 |
| Previous AX Draft, causal pair | 28.92 | 103 | 11/12 |
| Previous AX Draft, gated causal pair | 32.36 | 46 | 11/12 |
| Final row, causal pair | 30.70 | 152 | 11/12 |
| Final row, gated causal pair | 33.15 | 102 | 12/12 |
| Three taps and final, causal pair | 28.98 | 106 | 11/12 |
| Three taps and final, four-row tree | 20.50 | 164 | 11/12 |
| Three taps and final, gated causal pair | 32.77 | 58 | 10/12 |

Reversing the run order gave 32.97 tok/s for the final-row gated pair
and 33.01 tok/s for direct greedy, again with 12/12 exact outputs. The
larger final-row checkpoint accepts more drafts than the previous
1,024-token checkpoint. Its gated speed is near direct greedy and the
two passes do not establish a repeatable speedup. The tap candidates
remain diagnostic. [Raw probe outputs](online.json)

## Reproduction

```sh
cargo +1.99.1 build --release -p ax-engine-mlx --bin ax_draft_teacher
probe=target/release/ax_draft_teacher
data=benchmarks/results/ax-draft-mlx-multi-tap
"$probe" "$pack" "$data/prompts.jsonl" "$teacher" 96 --taps 15,31,47
python scripts/train_ax_draft.py "$teacher" "$final_checkpoint" --final-only \
  --width 256 --depth 7 --vocab 4096 --steps 1600 --seed 0 \
  --holdout $(cat "$data/holdout-ids.txt")
tap_width=107
python scripts/train_ax_draft.py "$teacher" "$tap_checkpoint" \
  --width "$tap_width" --depth 7 --vocab 4096 --steps 1600 --seed 0 \
  --holdout $(cat "$data/holdout-ids.txt")
rg '"id": "tap-test-' "$data/prompts.jsonl" > fresh.jsonl
"$probe" "$pack" fresh.jsonl direct.jsonl 96 --direct
"$probe" "$pack" fresh.jsonl final-pair.jsonl 96 "$final_checkpoint" 2
"$probe" "$pack" fresh.jsonl tap-pair.jsonl 96 "$tap_checkpoint" 2
"$probe" "$pack" fresh.jsonl tap-tree.jsonl 96 "$tap_checkpoint" 4
"$probe" "$pack" fresh.jsonl tap-gate.jsonl 96 "$tap_checkpoint" 2 --min-margin 1.0
python scripts/evaluate_ax_draft.py direct.jsonl final-pair.jsonl tap-pair.jsonl tap-tree.jsonl tap-gate.jsonl
```

The version-2 checkpoint's intermediate-layer feature contract is
exercised by the MLX diagnostic runner.
