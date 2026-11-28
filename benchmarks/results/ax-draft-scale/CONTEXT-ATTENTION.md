# AX Draft contextual attention

A residual draft head uses the eight most recent committed
state-and-anchor pairs. The target hidden row at position i is the
pre-anchor state. It produced the known anchor token i, and the draft
uses both to predict token i+1. Earlier rows are masked at request
boundaries. The full ranker retains the existing 3,080-token output
shortlist and adds a learned correction to its frozen base logits.
The point control uses the same input projections, value path,
initialization, and training batches, restricted to the current row.
This tests whether context helps before changing the native verifier.
[Feature and token alignment in EAGLE](https://proceedings.mlr.press/v235/li24bt.html).

A third arm predicts the next normalized target row's projected
feature change during training. Its auxiliary head contributes no
input or output at inference. The sampler uses n-gram misses and
excludes the last row per request. It optimizes cross-entropy and
hardest-rival loss on in-shortlist labels and penalizes large
proposal margins when the label is outside the shortlist.

## M2 Ultra results

All arms train on the Apple GPU with MLX 0.32.4. The first runs use
400 MXFP4 training prompts and compare 400 and 1,600 updates. The
expanded corpus has 886 prompts and 22,998 eligible rows. It combines
existing scale and chat prompts, excludes the original recorded
holdouts and all evaluation prompt IDs and token sequences, and
deduplicates complete tokenized prompts. The data-transfer comparison
keeps 758 shared prompts and 1,600 updates across the two backends.
The saved NVFP4 B200 continuations are longer on average, so that
comparison changes both the teacher backend and the number of rows.
Training and replay for every arm run on M2 Ultra.

The eight code development prompts select the proposal margin.
The six remaining code prompts, six chats, and four math requests
use that frozen value. The replay charges the measured incremental
proposer time on every learned routing attempt and uses the
measured two-row verifier costs. Math uses code timings as a proxy.
The isolated scorer timing starts from ready, normalized features.
Native history maintenance and precision drift are outside this
measurement. A fixed 1.0 comparison is also recorded for the final
runs because that is the base checkpoint's serving margin.

| Expanded MXFP4, seed 42 | Code development | Code followup | Chat | Math |
| --- | ---: | ---: | ---: | ---: |
| Base, margin 1.0 | 38.67 | 39.32 | 34.91 | 39.15 |
| Base, development-selected margin | 38.70 | 39.14 | 34.94 | 38.91 |
| Point, development-selected margin | 38.52 | 39.24 | 35.20 | 38.83 |
| Attention, development-selected margin | 38.77 | 39.30 | 35.07 | 38.78 |
| Attention with auxiliary training | 38.13 | 38.85 | 34.88 | 38.26 |

All rates are replay estimates in tokens per second. With the
expanded data, attention adds about 0.12 ms to the isolated scorer.
Its route makes more correct proposals at the selected operating
point, but the followup rate stays near the unchanged base model.
The smaller 400-prompt attention runs lose followup top-1 hits.
The auxiliary feature loss does not close the gap in these runs.

The second expanded seed estimates 38.37 on development code and
39.22 on followup code for attention at its own selected margin.
For the matched 758 prompts, the learned attention route estimates
39.06 tok/s from MXFP4 recordings and 39.15 from NVFP4 recordings
on followup code. These comparisons offer no evidence of a material
gain over the base checkpoint.

## Candidate coverage and verifier cost

A backward dynamic program computes the fastest ideal route at each
rank cutoff using the base ranker's teacher logits. The route can
always select a singleton. Where the first n-gram candidate exists,
only that candidate is eligible for a pair. At n-gram misses the
pair is available when the oracle can pick the true next token
within the specified prefix of the base shortlist. It charges
0.9 ms for each selected learned pair. Failed search, selector latency,
and target drift are excluded.

| Candidate rank cutoff | Code development | Code followup | Chat |
| --- | ---: | ---: | ---: |
| 1 | 41.56 | 42.41 | 37.99 |
| 4 | 43.75 | 45.11 | 39.27 |
| 8 | 44.28 | 46.00 | 39.96 |
| 32 | 45.45 | 46.96 | 40.92 |
| Entire shortlist | 48.24 | 49.66 | 43.33 |

These are optimistic fixed-trace estimates. Even perfect top-8 choice
leaves the development estimate below the prior full-code native
DFlash2 rate of 45.98 tok/s. The full shortlist leaves more room for
improvement under the same two-row cost model. The rates quantify the
headroom under these candidate and routing constraints.
[Historical native comparison](native-tail-recheck-runs.json).

There is no native deployment or new parity claim for these heads.
The recorded CPU-scorer route remains the tested AX Draft configuration.
[Matched native CPU and Metal runs](PROPOSER-DEVICE.md).

## Verification

Reapplying the target LM head predicts the recorded current anchor on
60 of 60 sampled code and chat rows, spanning all 20 requests. Three
inference checks perturb later states, labels, and previous requests
and reproduce the same logits. The oracle checks cover tied logits,
strict n-gram priority, and the final decode slot. All three expanded
seed-42 weight files reproduce byte for byte.

Claude Code Opus 5.5, Antigravity, and AX Code Qwen 4 Max reviewed
the experiment. Grok Build returned HTTP 402.

## Reproduce

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/train_context_attention.py" "$draft" "$output" \
  --training "$training_recording" "$training_prompts" \
  --code "$code_recording" "$code_prompts" \
  --chat "$chat_recording" "$chat_prompts" \
  --math "$math_recording" "$math_prompts" \
  --steps 1600 --seed 42
```

Use the existing final-state Qwen teacher captures and the original
rival checkpoint. Output consists of benchmark-only safetensors and
a JSON report written to stdout.

[Training and replay receipts](context-attention-runs.json).
