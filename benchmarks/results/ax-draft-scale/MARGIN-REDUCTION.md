# AX Draft verifier margin and direct-reference controls

## Verifier margin

The two-row AX Draft verifier already computes an argmax for every
target row. The new margin path reuses that index to gather the winning
score and masks that column for a maximum reduction over the remaining
scores. The selected scores are cast to float32 and checked on the host.
A tied alternative still has zero margin. The same fallback threshold
and rejection/commit paths apply.

An isolated MLX 0.32.4 GPU test on M2 Ultra 192 GB used two rows and
248,320 scores per row. The table gives the median of 160 interleaved
blocking evaluations after warmup. Both arms include the same row argmax
and produce the same top-two values on the finite input. The production
Rust regression also covers ties and non-finite edge cases at full
vocabulary width in float16, bfloat16 and float32.

| Dtype | Argmax plus top-k, µs | Argmax plus masked max, µs |
| --- | ---: | ---: |
| Float16 | 526.8 | 327.3 |
| Bfloat16 | 536.6 | 335.2 |
| Float32 | 541.1 | 333.5 |

The real-model control ran four prompts at 128 tokens, in sort, reduce,
reduce, sort order. Use the seed-0 v3 NVFP4-trained draft, 27B MXFP4
target, minimum proposal margin 1.0, request-local n-grams, verify
margin 0.125, and batched attention output. Pool throughputs by dividing
generated tokens after the anchor by total decode time.

| Arm | First run tok/s | Second run tok/s | Pooled tok/s |
| --- | ---: | ---: | ---: |
| Sort | 34.57 | 35.13 | 34.85 |
| Masked max | 34.99 | 34.94 | 34.97 |

The 0.34% pooled increase is within the variation of the sort runs.
All arms agree on the full token IDs, accepted proposals and fallback
counts. The new path also reproduces the prior AX Draft results on all
14 coding prompts at 256 tokens and all six chat prompts at 128 tokens,
with the same 83 and 19 fallbacks. It measured 35.94 code tok/s and
33.08 chat tok/s in those standalone runs.

## Direct-reference controls

The original serving and library direct streams differ on four of the
20 prompts in the earlier comparison. Re-run those four to 128 tokens
with ordinary or hidden-capturing prefill, followed by one of three
greedy routes: the existing probe step, the serving argmax forward or
the serving asynchronous direct pipeline. Every cell uses a clone of
its corresponding prefilled cache, the same weight load and the same
token IDs and budget. Run the six cells with the exact Qwen environment
setting on and off, leaving the invariant MXFP4 switch enabled.

| Prompt | First difference vs serving, exact on | First difference vs serving, exact off |
| --- | ---: | ---: |
| `tap-test-code-break` | 64 | 64 |
| `projection-code-1` | 114 | 114 |
| `chat-shift` | 115 | Match |
| `chat-budget` | 83 | 83 |

All six API combinations agree within each arithmetic setting on these
prompts. Turning off standalone exact arithmetic reproduces the serving
output on `chat-shift`. Three differences remain under the API and
arithmetic combinations tested. A freshly rebuilt no-spec server
reproduces the original serving IDs on all four prompts. The rebuilt
binary SHA-256 is
`41ab0a529ec249ad443e6184c1333f2619c5b1fbeb225262f46714c3bcf31d9d`.
Grok Build, Claude Code Opus 5.5
xhigh, Antigravity, and AX Code Qwen 4 Max reviewed the isolation plan.

[Raw results](ax-draft-margin-reduction-runs.json).
[Original serving comparison](DFLASH2-PAIRED.md).

### Reproduce the reference matrix

Pass the four prompt rows from the code and chat fixtures to the probe.

```sh
cargo +1.99.1 build --release -p ax-engine-mlx --bin ax_draft_reference_matrix
for exact in 1 0; do
  AX_MLX_QWEN_LINEAR_MTP_EXACT="$exact" AX_MLX_INVARIANT_MXFP4_QMV_FAST=1 \
    target/release/ax_draft_reference_matrix "$pack" "$prompts" "ref-$exact.jsonl" 128
done
```
