# AX Draft GDN and output-projection screening

The profile starts with the bias-calibrated AX Draft checkpoint and the
two-row selective MXFP4 verifier. The target is Qwen 3.8 27B AXQ MXFP4
revision `b2c5354f779e430d0c1733143db848a72b71c16e`. All measurements
use M2 Ultra 192 GB, MLX 0.32.4, and Rust 1.99.1. The four inputs
are the same code and chat cases whose direct probe and serving
references diverged. Each lane generates 128 greedy tokens per prompt,
including the prefill anchor. Compare full output token IDs against the
first 128 IDs of the no-spec serving references.

The GDN prototypes activate only inside the explicitly scoped AX Draft
target call with batched attention output. The checkpoint mode keeps the
first causal row's recurrent state and convolution tail in the fused
kernel. The replay mode uses the existing fused no-checkpoint kernel and
reconstructs the retained prefix from the projected inputs on rejection.
The layer-range controls retain the checkpoint and apply fusion only in
the indicated zero-based interval. The output-head experiment uses
stock MLX batched projection only inside the two-row target call.
The separate relaxed verifier and row-loop controls use the existing
probe settings without the selective projection scope.

All draft lanes use minimum learned margin 1.0, request-local n-grams,
and target margin 0.125. The denominator is summed decode time. Each
lane measures 508 output tokens beyond the four prefill anchors.
Per-stage profiling adds barriers and is recorded separately from the
unprofiled controls.

| Configuration | Exact vs serving | Decode tok/s | Pair attempts |
| --- | ---: | ---: | ---: |
| Baseline, profiled | 4/4 | 33.02 | 226 |
| Fused GDN with checkpoint, profiled | 3/4 | 33.85 | 223 |
| Fused GDN with replay, profiled | 0/4 | 34.36 | 224 |
| Baseline repeat, profiled | 4/4 | 34.69 | 226 |
| Fuse layers 0–15 | 1/4 | 34.65 | 224 |
| Fuse layers 16–47 | 2/4 | 34.83 | 223 |
| Fuse layers 48–63 | 2/4 | 34.29 | 227 |
| Baseline, unprofiled | 4/4 | 34.90 | 226 |
| Relaxed verifier | 1/4 | 35.30 | 224 |
| Exact without invariant MXFP4 | 3/4 | 35.88 | 222 |
| Stock batched output projection | 4/4 | 33.98 | 226 |
| Baseline, head control | 4/4 | 34.82 | 226 |

The exact baseline matches all four prompts on both profiling passes.
Its pair verification averages 36.6–38.7 ms per attempt, with total
commit time of 0.13–0.21 seconds across the four requests. The
full fusion modes and all three layer ranges change one or more
greedy sequences. The output changes appear at the same positions
as the earlier probe/serving disagreement. This observation is
consistent with a change in arithmetic on a fragile trajectory.
The sweep does not establish which intermediate operation causes
the divergence. The stock output projection matches the serving
reference on all four prompts, with 33.98 tok/s against its matched
baseline at 34.82 tok/s. The experimental kernel routing was discarded
after the screen.

The checked-in 128-dimensional FP16 fixture checks output, final
recurrent state and convolution tail, and the row-0 rollback outputs
against the portable composition at widths 2, 4, 5, and 8. The companion
no-checkpoint kernel also matches the reference on that fixture. Both
the FP16 and BF16 synthetic tests pass at zero tolerance. The full-model
counterexamples bound what this synthetic fixture proves.

Claude Code Opus 5.5 xhigh, Grok Build, and Antigravity reviewed the
isolation and rollback checks. AX Code Qwen 4 Max returned HTTP 403.

[Per-prompt outputs and stage timers](gdn-verifier-screen.json).
[Earlier same-token-input DFlash2 and serving controls](DFLASH2-PAIRED.md).
[Bias calibration and frozen reference](PAIR-ROUTING-REPLAY.md).
