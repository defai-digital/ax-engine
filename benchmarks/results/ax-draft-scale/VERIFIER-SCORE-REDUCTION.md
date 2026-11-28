# AX Draft fused verifier score reduction

The two-row verifier gets the greedy token ID and checks the margin
between the two highest scores in each row. The existing MLX path
finds the argmax, masks that index, and finds the maximum remaining
value. The prototype splits the vocabulary into shards. Each Metal
SIMD group returns its top two values, smallest winning index, and
a NaN flag. A second pass merges the shards. Equal scores remain
eligible for runner-up, and equal maxima select the smaller index.
The native prototype uses the ordinary MLX scores if either row
contains a NaN. Infinite scores retain their ordering, and the
existing margin guard handles non-finite gaps.

## Isolated GPU measurement

Apple M2 Ultra, MLX 0.32.4, two rows by 248,320 scores. Each lane
runs 150 blocking evaluations on six seeded random matrices with
rotated order. It times argmax and top two values together. Fused
lanes also return the NaN flags. Both passes are included. Values
in the table are median microseconds.

| Score type | MLX | Fused, 256 | Fused, 512 | Fused, 1,024 | Fused, 2,048 | Fused, 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Float16 | 321.54 | 223.29 | 208.83 | 206.50 | 212.42 | 230.25 |
| Bfloat16 | 322.35 | 219.94 | 207.31 | 204.69 | 210.77 | 228.96 |
| Float32 | 296.67 | 206.60 | 192.79 | 189.69 | 195.75 | 214.85 |

All lanes reproduce MLX's indices and two score values on the
tested rows without NaNs. The controls cover repeated maxima,
a threshold-distance pair, positive and negative infinity, signed
zero, and NaNs at more than one position. The Metal unit test also
covers ties split between shards and a final partial shard.

The 1,024-column mode saves about 115 microseconds for Float16
and Bfloat16. If every one of the 1,697 native code pair attempts
saved that much, the reduction in decode time would be about
0.20 seconds. That extrapolation assumes the entire isolated
saving sits on the native critical path. It is small compared
with the [fixed-route speed budget](SINGLETON-SCHEDULING.md).

## Native serving screen

The off, fused and off-repeat processes use the same rebuilt server
and rival-only draft checkpoint. Both pair and singleton per-layer
submission stay enabled. The three code and three chat requests
include known parity regressions. Each process runs one untimed
warmup. Timings use the SDK generation timer and exclude the first
token.

| Arm | Code tok/s | Chat tok/s |
| --- | ---: | ---: |
| Off | 38.36 | 35.54 |
| Fused reduction | 38.36 | 35.55 |
| Off repeat | 38.34 | 35.46 |

All 18 streams and speculative counters reproduce the earlier
AX Draft results on these prompts. Each arm matches direct on all
three code prompts and two chat prompts. The remaining difference
is token 115 of `chat-shift`. The fused code rate exceeds the first
off run by about 0.008%, below the 0.5% threshold for full-suite
testing. The native screen provides no reproducible throughput
gain. The runtime prototype was removed, and the independent
Metal measurement remains reproducible.

Claude Code Opus 5.5, Antigravity and Qwen 4 Max reviewed numeric
handling and the limits of extrapolating isolated timings. Grok
Build returned HTTP 402.

[Raw serving and GPU timing receipts](verifier-score-reduction-runs.json).

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/measure_score_reduction.py" "$bench/score-reduction"
```
