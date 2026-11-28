# Three-row singleton-invariant MXFP4 FFN on MLX

The earlier [three-row FFN window experiment](VERIFIER-WIDTH-STAGES.md)
saved about 2 ms per verifier step at matched prefixes. In rolling
generation it changed a coding output at token 114. This follow-up
tests whether an MXFP4 kernel that preserves the singleton arithmetic
can improve the FFN projections without that reduction change.

## Isolated projections

The Apple M2 Ultra and MLX 0.32.4 run used layer 0 weights from the
pinned Qwen 3.8 27B AXQ MXFP4 target. The same three BF16 rows feed
stock batched MLX, three independent singleton calls, and 24 Metal
variants. The grid varies one, two, four and eight SIMD groups per
threadgroup and one, two or four output columns per SIMD group.
Each layout uses the original nibble loop or decodes each group of
four nibbles once and reuses it across the three input rows. Both
forms preserve the per-output grouping and reduction order. The
harness interleaves 25 timed blocking evaluations per arm after
three warmups and repeats with two input seeds.

All 192 custom variant, shape and seed combinations match their
singleton output bits. The stock three-row projection differs on a
small number of values for each matrix. The fastest observed exact
result per matrix is descriptive and may select a different tiling
at each seed.

| Projection | Stock seed 81, ms | Best exact seed 81, ms | Stock seed 129, ms | Best exact seed 129, ms |
| --- | ---: | ---: | ---: | ---: |
| FFN packed gate/up | 0.493 | 0.551 | 0.552 | 0.571 |
| FFN down | 0.385 | 0.367 | 0.387 | 0.396 |
| GDN packed QKV/Z | 0.305 | 0.327 | 0.347 | 0.362 |
| GDN output | 0.238 | 0.235 | 0.248 | 0.253 |

The isolated winners give no consistent speed advantage over stock
across both seeds. These trials use fixed aligned model dimensions,
random BF16 activations and warm weights. The evidence applies to
these shapes, activations and GPU.

## Rolling decode

The prototype uses the original nibble loop with two SIMD groups per
threadgroup and one output column per group. It enables the kernel
only for three-row MXFP4 projections in the selective AX Draft
verifier. One arm replaces the FFN down projection. Another also
replaces the gate and up projections. Each route ran in its own
process using the same binary, model pack and fine-tuned AX Draft
checkpoint. The four code and six chat inputs are the same rolling
cohorts as the earlier FFN window experiment. Every lane uses two
n-gram drafts, a 1.0 proposal margin, and a 0.125 verifier margin.
Code runs stock, down, full FFN. Chat uses the reverse order.
The decode timer excludes prefill. A separate local workload was
active during part of the run, so small throughput differences are
indicative.

| Cohort | Route | Decode tok/s | Exact vs saved no-spec serving |
| --- | --- | ---: | ---: |
| Code | Stock | 34.06 | 4/4 |
| Code | Invariant down | 34.16 | 2/4 |
| Code | Invariant full FFN | 32.62 | 2/4 |
| Chat | Stock | 32.08 | 4/6 |
| Chat | Invariant down | 30.81 | 4/6 |
| Chat | Invariant full FFN | 30.49 | 3/6 |

Both changes diverge on the same two coding streams, at token 64 of
`tap-test-code-break` and token 114 of `projection-code-1`. The down
projection's local comparison holds its input activation constant.
A full verifier can still produce a different activation from earlier
operations and accumulate changes in its committed cache. Both
runtime prototypes were removed after measurement.

Claude Code Opus 5.5 xhigh, Antigravity and AX Code Qwen 4 Max
reviewed the numerical method. The reviews highlighted real
weight shapes, fixed reduction order, and end-to-end verification.
Grok Build returned HTTP 402.

[Raw projection and rolling decode receipts](invariant-ffn-runs.json).
[Prior verifier-stage measurements](VERIFIER-WIDTH-STAGES.md).
[Same-server comparison with DFlash2](AX-DRAFT-SERVING.md).

## Reproduce the projection screen

Use the repository MLX 0.32.4 environment and the pinned Qwen 3.8
27B MXFP4 pack.

```sh
bench=benchmarks/results/ax-draft-scale
python "$bench/probe_invariant_ffn.py" "$pack" --seed 81
python "$bench/probe_invariant_ffn.py" "$pack" --seed 129
```

The script reads the production kernel template. The measurements
use the template from commit `644553267`. If that template changes,
pass the saved Rust source via `--kernel-source`.
