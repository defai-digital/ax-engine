# AX Draft CPU proposer experiment

AX Draft's first-token scorer consumes the evaluated pre-anchor hidden
row and the committed anchor. This experiment moves only that scorer
to the CPU. The n-gram route, target verifier, and target singleton
continue to run on the M2 Ultra GPU.

## Isolated scoring

Use MLX 0.32.4 and the v3 rival-only checkpoint. The script tests all
eligible n-gram misses in the 14 code and six chat teacher requests,
excluding the last decode slot where the verifier cannot speculate.
Each position is scored three times with rotating device order.
The hidden rows and checkpoint arrays are already resident, and the
timer includes the argmax and margin readback. NumPy in this run
uses Apple Accelerate for matrix-vector multiplication.

| Code scorer | Median µs | 90th percentile µs | Proposal decision changes |
| --- | ---: | ---: | ---: |
| MLX Metal | 430.88 | 468.84 | Reference |
| Compiled MLX Metal | 340.96 | 412.63 | 0 / 2,593 |
| MLX CPU | 257.00 | 273.83 | 0 / 2,593 |
| Accelerate via NumPy | 107.88 | 119.34 | 0 / 2,593 |

All four scorers also agree on the 643 chat decisions. The largest
observed CPU versus Metal margin difference is 0.000008. This measures
decision agreement at the selected cutoff on these fixed rows.
Differences near the cutoff can still change the native proposal route.

The earlier exact code round trace invoked the learned scorer 2,142
times, including abstentions. At 0.431 ms per invocation, making that
entire isolated operation free would save about 0.92 seconds if the
whole measured time were on the critical path. The most recent
same-build native AX Draft tail-recheck rate was 7.13 tok/s behind
DFlash2, or 14.24 extra decode seconds. The two measurements use
different timing boundaries. The proposer-only comparison provides a
scale estimate for that gap.

[Round trace](round-recheck-runs.json) and
[native DFlash2 comparison](native-tail-recheck-runs.json).

## Native decode probe

The CPU prototype copies the v3 scorer's Float32 weights to contiguous
host storage and uses Accelerate for five matrix-vector products.
It defers close winners, near-threshold margins, and nonfinite scores
to the existing Metal scorer. The two-row verifier stays on Metal
with the same target margins and per-layer submission settings.

Each comparison uses the same release binary for its four launches,
in Metal, CPU, CPU, Metal order. The first comparison converts the
hidden row on demand. The second moves that conversion into the
preceding target evaluation. Capture time, including the first
prefill anchor, is outside decode timing. The probe checks token IDs
and per-round source, width, accepted count, and recheck flags.
These trace fields do not include the rejected proposal token ID.

| Probe | First Metal | First CPU | Second CPU | Second Metal |
| --- | ---: | ---: | ---: | ---: |
| On-demand conversion, code (4) | 38.42 | 38.55 | 38.59 | 38.54 |
| On-demand conversion, chat (4) | 36.42 | 36.43 | 36.57 | 36.41 |
| Prepared hidden, code (4) | 38.55 | 38.79 | 38.85 | 38.46 |
| Prepared hidden, chat specialist (6) | 35.63 | 35.91 | 35.96 | 35.60 |

Rates are decode tokens per second. Each CPU run matches its Metal
control on every token and recorded route field. All six prepared
chat streams match the saved zero-prefix-budget native direct streams.
Four of the six match the separate standalone direct probe.
`chat-shift` and `chat-reading-zh` diverge at tokens 115 and 23 in
both Metal and CPU lanes against that probe. The two direct references
have different cache paths and prefill contracts.

The ten other code requests were run in CPU, Metal order on the same
prepared-hidden binary. CPU reached 38.90 tok/s and Metal 38.62 tok/s.
Both lanes matched all ten saved native direct streams and all recorded
route fields across devices. Pooling this extension with the first
prepared-hidden pass on the four screening requests gives
38.60 Metal and 38.87 CPU tok/s across 14/14 exact streams.
Those are partitioned probe runs. The DFlash2 rate comes from the
earlier serving comparison.

[Per-prompt timing, route parity and isolated scoring](proposer-device-runs.json).

The CPU variant is opt-in on macOS for v3 checkpoints. The measured
Float32 margin differences and the 0.001 threshold guard apply to this
experiment. The results do not establish cross-device equivalence for
arbitrary checkpoints or inputs. Claude Code Opus 5.5, Antigravity, and
AX Code Qwen 4 Max reviewed the numeric route and comparison scope.
Grok Build returned HTTP 402.

## Native serving confirmation

A clean server build at `b45486a81` repeated four code and six original
chat requests, with fresh zero-prefix-budget direct greedy streams.
Each speculative arm uses a fresh process and an untimed warmup.
The code screen uses the rival-only checkpoint and chat uses the
specialist checkpoint. The DFlash2 code lane uses the same server
binary, target and prompts in a separate launch after the repeats.

| Cohort | Direct | Metal | CPU | CPU repeat | Metal repeat | DFlash2 | AX Draft exact | DFlash2 exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 35.88 | 38.40 | 38.72 | 38.76 | 38.43 | 44.73 | 4/4 | 4/4 |
| Chat | 35.94 | 35.63 | 35.82 | 35.88 | 35.56 | — | 6/6 | — |

Rates are SDK decode tokens per second. Both CPU repeats match the
fresh direct streams and all Metal speculation counters on these ten
requests. The CPU lane is faster than either Metal AX Draft launch,
while the best CPU chat run remains just below direct decode. DFlash2
is 5.97 tok/s faster than the best CPU code run on the
same four prompts.

## Reproduce

Isolated scoring:


```sh
bench=benchmarks/results/ax-draft-scale
VECLIB_MAXIMUM_THREADS=1 python "$bench/measure_proposer_device.py" "$draft" \
  --cohort "$code_recording" "$code_prompts" \
  --cohort "$chat_recording" "$chat_prompts"
```

For the prepared-hidden native probe, use the same target, prompts, and
checkpoint for both lanes. Set the CPU option on the CPU lane.

```sh
export AX_MLX_QWEN_LINEAR_MTP_EXACT=1 AX_MLX_INVARIANT_MXFP4_QMV_FAST=1
export AX_MLX_PIPELINE_GRANULARITY=layer AX_DRAFT_EXPERIMENT_SINGLETON_SUBMIT=1
export VECLIB_MAXIMUM_THREADS=1
AX_DRAFT_EXPERIMENT_CPU_PROPOSAL=1 \
  "$probe" "$pack" "$prompts" "$output" "$limit" "$draft" 2 \
  --min-margin 1 --ngram --verify-margin 0.125 --selective-mxfp4-stock-output --trace-rounds
```

Use `--ax-draft-cpu-proposal` with `compare_dflash2.py` to select
the same opt-in scorer in the OpenAI-compatible serving harness.
