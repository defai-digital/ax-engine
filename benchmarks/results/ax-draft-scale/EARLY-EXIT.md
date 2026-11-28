# AX Draft early target exits on MLX

The quickest tested target exit produces a better code proposal than the
later exits at their respective costs. Its estimated throughput is still
below the current AX Draft serving path. The early exit stays a benchmark.

The Qwen 3.8 27B MXFP4 target records the outputs after layers 16, 32, 48,
56, and 60, plus the final normalized state. After the target commits an
anchor, an exit projects that anchor's intermediate state into the next
token. The frozen readout applies the target RMSNorm and full vocabulary
head. The learned readout uses a 192-wide MLP with a 578-token output
vocabulary built from its 32 training-only HumanEval prompts. Each exit
gets 300 updates on the same 2,789 post-anchor labels. The frozen final
readout reproduces all 5,046 evaluated teacher tokens. The 12 earlier and
12 later held-out HumanEval requests stop at EOS or 128 tokens. The 14
legacy code requests and six chat requests use the fixed 128-token cap.
An audit found no duplicate input token arrays across the five cohorts.

| Target layers run | Earlier HumanEval learned top-1 | Later HumanEval learned top-1 | Chat learned top-1 | Prefix eval, ms | Tail eval, ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 48.2% | 44.0% | 4.1% | 7.09 | 22.59 |
| 32 | 45.1% | 40.5% | 3.8% | 13.90 | 15.90 |
| 48 | 48.6% | 44.7% | 5.4% | 20.67 | 9.04 |
| 56 | 59.9% | 55.4% | 8.4% | 24.12 | 5.62 |
| 60 | 65.4% | 61.1% | 10.5% | 25.80 | 3.91 |

The learned vocabulary covers 1,070/1,298 earlier HumanEval positions,
985/1,208 later HumanEval positions and 250/762 chat positions. The
untrained full readout reaches 47.2%, 46.0% and 34.5% respectively at
depth 60. Its isolated readout costs about 2.55 ms versus 0.27 ms for the
learned head. Those readout timings come from repeated, resident
single-row calls on the M2 Ultra with MLX 0.32.4.

## Cost and acceptance

The native probe measures three requests, two code and one chat. A split
run forces the lazy graph at the tap and then at the final greedy token.
The tail includes the full vocabulary head and argmax. All 465 timed
decode positions reproduce the unsplit singleton token sequence. Direct
median time is 30.59 ms. Split measurements include synchronization and
may defer some prefix cache work into the tail. The medians omit four
initial samples per request and depth.

The replay advances only through each candidate's contiguous exact prefix
and reserves a target correction or bonus token. Each attempted width
`d` pays for `d + 1` shallow evaluations, `d` readouts, one full graph
build and one tail evaluation. The tail is priced at its measured
singleton cost for every width. Extra shallow graph builds, cache
rollback and any incremental tail work for extra rows are omitted. The
values are conditional estimates from a forced split, with historical
native serving rates shown for the same prompt cohorts.

| Route | Earlier HumanEval tok/s | Later HumanEval tok/s |
| --- | ---: | ---: |
| Depth 16 learned, one draft, estimate | 37.01 | 35.87 |
| Depth 16 learned, four drafts, estimate | 29.68 | 28.25 |
| Depth 16 perfect four-token proposals with zero readout cost, estimate | 83.74 | 83.41 |
| Existing AX Draft native | 43.87 | 43.04 |
| DFlash2 native | 66.98 | 60.84 |

The four-draft schedule would need to emit about 3.67 tokens per full
round to reach 60.84 tok/s at the measured depth-16 costs. The learned
route emits 1.69 on the later cohort across all round widths. At depth
32 and beyond, even perfect proposals and free readout miss both DFlash2
references in this cost model. The measurements favor a separate
proposer that can predict a longer contiguous block without repeatedly
running the first 16 target layers.

The full GPU repeat reproduced all acceptance counts and final-readout
matches. The later one-draft estimate moved from 35.87 to 36.05 tok/s.
Claude Opus 5.5 xhigh, Antigravity, and AX Code Qwen 4 Max reviewed
causal alignment and cost accounting. Grok Build returned HTTP 402.

[Raw acceptance, coverage, timing and cost estimates](early-exit-runs.json).
[Earlier native comparison](LONG-CODE-TEACHER.md).
[Later native comparison](SUFFIX-INDEX-SERVING.md).

## Reproduce

Use the target pack and HumanEval archive from the earlier native
comparison. The legacy code and chat prompt files use their existing
token IDs and template. The train file uses HumanEval permutation
positions zero through 31, earlier code 120 through 131, and later
code 132 through 143.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/build_long_code_teacher_prompts.py" "$human_eval" \
  "$pack/tokenizer.json" "$train_prompts" --count 32
python "$bench/build_long_code_teacher_prompts.py" "$human_eval" \
  "$pack/tokenizer.json" "$fresh_prompts" --start 120 --count 12
python "$bench/build_long_code_teacher_prompts.py" "$human_eval" \
  "$pack/tokenizer.json" "$blind_prompts" --start 132 --count 12
export AX_MLX_QWEN_LINEAR_MTP_EXACT=1 AX_MLX_INVARIANT_MXFP4_QMV_FAST=1
export AX_MLX_PIPELINE_GRANULARITY=layer
taps=15,31,47,55,59
mkdir -p "$traces"
"$teacher" "$pack" "$train_prompts" "$traces/train" 96 --taps "$taps"
"$teacher" "$pack" "$code_prompts" "$traces/code" 128 --taps "$taps"
"$teacher" "$pack" "$fresh_prompts" "$traces/fresh" 128 --taps "$taps"
"$teacher" "$pack" "$blind_prompts" "$traces/blind" 128 --taps "$taps"
"$teacher" "$pack" "$chat_prompts" "$traces/chat" 128 --taps "$taps"
{ head -n 1 "$fresh_prompts"; head -n 1 "$blind_prompts"; head -n 1 "$chat_prompts"; } \
  > "$timing_prompts"
"$teacher" "$pack" "$timing_prompts" "$timings" 32 --profile-exits --taps "$taps"
python "$bench/evaluate_exit_head.py" "$pack" "$traces" --profile "$timings"
```
