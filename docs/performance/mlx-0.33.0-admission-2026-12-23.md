# MLX 0.33.0 runtime admission — 2026-12-23

AX Engine pins the published PyPI `mlx==0.33.0` and `mlx-metal==0.33.0`
wheels through `mlx.version`. This admits a runtime dependency. Model
certificates, MTP-S/P/D, pack admission and default-path promotion remain
separate decisions. Historical benchmark rows retain their recorded runtimes.

**Status: M5 evidence pending.** The M5 Max was unreachable on 2026-12-23.
This record covers the M2 Ultra and the M4 Pro. The checks under
[M5 checks before the pin ships](#m5-checks-before-the-pin-ships) must pass
first. The 0.32.5 pin was also admitted without them, so no published wheel
after 0.32.4 has M5 evidence yet.

## Compatibility and scope

The [upstream release](https://github.com/ml-explore/mlx/releases/tag/v0.33.0)
(tag commit `e3bfb8322`, 135 commits after 0.32.5) changes two C++ signatures
that AX calls with a positional stream argument:

- `quantized_matmul` gains `global_scale` before the stream;
- `fast::gated_delta_update` gains `state_at` and `intermediate_states`.

The old calls do not compile against the new headers. AX now passes the
defaults explicitly when the headers are 0.33.0 or newer, so a 0.32.5 build
remains possible for comparisons.

Other upstream changes near AX's paths are smaller GEMM tiles for small row
counts, the split SDPA kernel from 9 rows before M3, float32 `gemv_wide`,
affine `qmv` with group-aligned K, a faster gated-delta NAX kernel, residency
lock and stream buffer lifetime fixes, compile-cache and custom-kernel cache
keys, and a fix for NaN outputs from MXFP4 NAX kernels. That NaN came from two
precompiled kernels sharing a symbol. AX's own NAX kernels are compiled at run
time as separate libraries and do not share it.

Release packaging is unchanged: the `macosx_26_0` wheel (`minos` 26.2) stages,
and the `macosx_27_0` wheel is refused. The 0.33.0 metallib still carries the
`qmv_nax` and `sdpa_split_reduce` kernels that AX's M5 gates look for.

## Numerical checks

`scripts/probe_mlx_runtime_upgrade.py` (23 checks) passes on both versions on
the M2 Ultra 192 GB and the M4 Pro 64 GB. These outputs differ from 0.32.5;
all others are bit-identical:

| Check | Host | Maximum difference |
| --- | --- | ---: |
| `sdpa_d256_s1`, `sdpa_d256_s4`, `sdpa_d256_s5` | both | 7.6e-6 |
| `foreign_buffer_exp` | both | 2.4e-7 |
| `gqa_sdpa` | M2 Ultra | 5.6e-9 |

BF16 MXFP4 matmuls at the Qwen 3.8 27B shapes for 1 to 64 rows
(`tools/qmm_shapes.py`) are bit-identical in all 33 cases on both hosts.

The probe's synchronized FP16 affine four-bit matmul (M=2048, K=4096,
N=16384) takes a median 40.325 ms on 0.32.5 and 40.330 ms on 0.33.0 on the
M4 Pro (one run each).

### Flash Next tiled scores

The opt-in `AX_MLX_FLASH_NEXT_QSA_TILED_SCORES` path runs only where tiled and
monolithic scores were proven bit-identical. The gate used to hold separate
lists of architectures and MLX versions, so admitting a version for one GPU
admitted it for all. It now holds (architecture, version) pairs. The proof
passes with 0.33.0 on the M2 Ultra, and only that pair is added. On M5 the
option therefore has no effect with this pin, and a prefill chunk over the
256 MiB score workspace is rejected as it is with the option off, until the
proof runs there:

```bash
AX_QSA_TILED_PROOF=1 cargo test -p ax-engine-mlx --lib \
  qsa_tiled_score_bits_match_monolithic -- --nocapture
```

## Real-model check: Qwen 3.8 27B MXFP4 on M4 Pro

Two `release-server` builds of the same source, one linked to each runtime,
served `AX-Qwen3.8-27B-MLX-AXQ-MXFP4` (`b2c5354f`): six greedy chat prompts of
at most 256 tokens after one warm-up, 150 s rest between runs. The server
sources predate only the change to the tiled-score gate, which is off by
default. Draft and accepted counts include the warm-up.

| Mode | Run | Median decode tok/s | Mean decode tok/s | Median TTFT ms | Accepted / drafted | Text equal to first 0.32.5 run |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.32.5 | 15.84 | 15.79 | 336 | — | 6 / 6 |
| Direct | 0.33.0 | 15.81 | 15.73 | 336 | — | 6 / 6 |
| Direct | 0.32.5 | 15.85 | 15.78 | 336 | — | 6 / 6 |
| MTP | 0.32.5 | 27.35 | 27.70 | 283 | 878 / 1254 | 6 / 6 |
| MTP | 0.33.0 | 27.22 | 27.49 | 284 | 878 / 1254 | 6 / 6 |
| MTP | 0.32.5 | 27.20 | 27.45 | 283 | 878 / 1254 | 6 / 6 |
| DFlash2 | 0.32.5 | 29.97 | 31.07 | 284 | 949 / 1463 | 6 / 6 |
| DFlash2 | 0.33.0 | 29.40 | 30.93 | 283 | 955 / 1460 | 4 / 6 |
| DFlash2 | 0.32.5 | 30.00 | 31.42 | 283 | 949 / 1463 | 6 / 6 |
| DFlash2 | 0.33.0 | 29.54 | 31.64 | 283 | 955 / 1460 | 4 / 6 |
| DFlash2 | 0.32.5 | 30.04 | 31.49 | 283 | 949 / 1463 | 6 / 6 |
| DFlash2 | 0.33.0 | 29.42 | 31.44 | 283 | 955 / 1460 | 4 / 6 |

Direct and MTP text is identical across versions and speed is unchanged within
noise. DFlash2 text changes for two of six prompts and is reproducible within
each version. Its median decode rate is repeatably about 1.8% lower, while the
mean over prompts is equal (31.33 and 31.34 tok/s). The lower median comes from
one prompt with identical text (32.3 to 31.9 tok/s) and one with changed text
(27.7 to 27.0); the other changed prompt is about 6% faster. The cause of the
first was not isolated.

## M5 checks before the pin ships

AX's M5 gates accept any MLX at or above 0.32.5, so stock NAX verify kernels
and native `sdpa_split` attention are on with this pin and have not been run
on it. On the M5 Max, against 0.32.4 and 0.32.5 where a comparison applies:

- the runtime probe and the 27B-shape probe;
- `ax-engine-bench doctor --json` (`nax_verify_kernels.active`,
  `native_sdpa_active`);
- the Rust workspace tests, then the tiled-score proof above;
- 27B direct, MTP and DFlash2 and Flash Next direct greedy A-B-A runs,
  including the DFlash2 window costs measured on 0.32.5;
- Flash Next prefill with the MLX gated-delta recurrence and the padded and
  ported expert gathers, which assume the stock kernels' rounding.

## Evidence and boundaries

[Raw reports, arrays, tools, logs and validation](../../benchmarks/results/mlx-runtime-admission/2026-12-23/)
hold every checked output. `sha256.json` binds the files.

On the M2 Ultra 192 GB, macOS 27.2.1, Rust 1.99.1: formatting, Clippy, the
script gate, exact-version gate, release staging, Metal contract, both Qwen
dry runs and the primary-claims checker pass; Rust workspace 4,945 passed, 120
ignored, zero failures; Python 352 passed, 7 skipped. The Rust workspace was
not run on the M4 Pro.

Batched-decode certification evidence binds the MLX version, so packs
certified under 0.32.5 report `MlxMismatch` until re-certified. Real-weight
qualification, MTP-S/P/D, Flash Next, long context and endurance are not
established by these tests. No M5 result is claimed.
