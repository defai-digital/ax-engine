# AX Draft two-row MXFP4 projection screen

Two-row verification accounts for 1,697 projection stacks in the
[full native code run](SINGLETON-SCHEDULING.md). This screen checks
whether the repository's existing MXFP4 Metal kernels can replace
stock batched MLX projections within those stacks. It uses the
pinned Qwen 3.8 27B target pack, MLX 0.32.4, and an M2 Ultra.

Both probes use real layer-zero weights for packed FFN gate/up,
FFN down, packed GDN QKV/Z, and GDN output. Each call receives
two distinct rows and runs in FP16 or BF16. The measurements
include host dispatch and blocking evaluation.

## Reuse across two rows

The existing window verifier kernel supports three through eight
rows in the product. The benchmark specializes its existing source
to two rows and tries 16 tilings, pairing one, two, four, or eight
SIMD groups with the same set of output-column counts. It requires
complete output tiles and 256-aligned input dimensions. Each seed
uses six distinct activation matrices, five warmup rounds, and 40
timed rounds per tiling, with rotated execution order. The receipt
includes bit differences, maximum absolute errors, and interquartile
ranges.

The table shows median milliseconds. The best window tiling is
selected independently for each shape and seed. That selection
favors the window candidate in the comparison.

| Type | Projection | Seed 81 MLX / window | Seed 82 MLX / window |
| --- | --- | ---: | ---: |
| FP16 | FFN gate/up | 0.362 / 0.417 | 0.364 / 0.411 |
| FP16 | FFN down | 0.277 / 0.301 | 0.284 / 0.305 |
| FP16 | GDN QKV/Z | 0.263 / 0.287 | 0.268 / 0.289 |
| FP16 | GDN output | 0.209 / 0.219 | 0.212 / 0.222 |
| BF16 | FFN gate/up | 0.411 / 0.426 | 0.405 / 0.423 |
| BF16 | FFN down | 0.299 / 0.320 | 0.301 / 0.320 |
| BF16 | GDN QKV/Z | 0.289 / 0.298 | 0.281 / 0.296 |
| BF16 | GDN output | 0.222 / 0.227 | 0.224 / 0.228 |

The best window median is slower in all 16 comparisons. The
largest differences occur on FFN gate/up. The smallest gaps, on
BF16 GDN output, are around two percent and may reflect timing
variation. The best window tilings also change some output bits
relative to the current batch arithmetic in both seeds.

## Singleton-invariant projection

The existing invariant projection probe now accepts a row count
and activation dtype. Its two-row screen uses one seeded activation
matrix per shape and 25 rotated timing rounds after warmup. It
checks both the concatenated stock singleton reference and the
stock two-row result.

| Type | Projection | MLX / fastest invariant, ms | Different bits vs two-row MLX |
| --- | --- | ---: | ---: |
| FP16 | FFN gate/up | 0.350 / 0.409 | 32 |
| FP16 | FFN down | 0.281 / 0.304 | 10 |
| FP16 | GDN QKV/Z | 0.263 / 0.288 | 25 |
| FP16 | GDN output | 0.213 / 0.221 | 10 |
| BF16 | FFN gate/up | 0.402 / 0.448 | 6 |
| BF16 | FFN down | 0.297 / 0.323 | 0 |
| BF16 | GDN QKV/Z | 0.280 / 0.303 | 4 |
| BF16 | GDN output | 0.219 / 0.231 | 0 |

The fastest invariant candidate in every comparison reproduces
the singleton reference exactly on these matrices. None improves
over the current two-row stock median. No candidate advances to
native rolling decode. The measurements cover individual
projections on M2 Ultra. The serving rates and results on M5-class
hardware remain open for these kernels.

Ruff, Python compilation, and the invalid repetition count control
passed. Claude Opus 5.5, Antigravity, and Qwen 4 Max reviewed the
screen. Grok Build returned HTTP 402.

[Raw timings and bit comparisons](two-row-projection-runs.json).

```sh
bench=benchmarks/results/ax-draft-scale
for seed in 81 82; do
  python "$bench/probe_pair_window.py" "$pack" --seed "$seed"
done
for dtype in float16 bfloat16; do
  python "$bench/probe_invariant_ffn.py" "$pack" --rows 2 --dtype "$dtype"
done
```
