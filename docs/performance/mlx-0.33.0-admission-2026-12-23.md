# MLX 0.33.0 runtime admission — 2026-12-23

AX Engine pins the published PyPI `mlx==0.33.0` and `mlx-metal==0.33.0`
wheels through `mlx.version`. This admits a runtime dependency. Model
certificates, MTP-S/P/D, pack admission and default-path promotion remain
separate decisions. Historical benchmark rows retain their recorded runtimes.

**Follow-up on 2026-12-27.** Mac Mini M5 Pro 64G RAM completed the
[27B comparisons and GPU checks](#m5-checks-before-the-pin-ships).
The original review used the M2 Ultra and M4 Pro. The follow-up includes
streamed multi-token Flash Next comparisons.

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
passed on M2 Ultra. On Mac Mini M5 Pro 64G RAM, MLX 0.33.0 changed
the f32 dot products when two queries with four heads ran separately
from a four-query reference. Dispatching four queries for a short tile
and discarding overlap restored exact bits. The planner accounts for the
extra rows in both workspace checks. The expanded proof includes 1,026
and 1,027 queries, which leave two and three rows in the final tile.
It passed with the repository test settings and with the MLX defaults.
The opt-in now admits `applegpu_g17s` with 0.33.0. To test a new pair:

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

**Follow-up, 2026-12-27.** Mac Mini M5 Pro 64G RAM reproduced two failures
in the workspace suite on 0.33.0. The forced tiled-score proof also failed on
both repeats with the repository test settings. The same controls passed
on 0.32.5. After the short-tile correction, the forced score proof
and both regressions passed on 0.33.0. The bitwise requirement still applies.

The corrected workspace ran on Mac Mini M5 Pro 64G RAM with the repository
settings. Across 72 Rust test executables, 4,948 passed, none failed and
116 were ignored. The nine tiled-score checks including the forced proof
passed with both configured and stock arithmetic. The workspace run disabled
TF32. The old `GATED_DELTA_CHUNK` key had no effect on the 0.33.0 extreme-gate
check. With the corrected settings the MLX library rerun passed 2,388 tests
with 107 ignored. All five gated-delta tests passed with only the chunk set.

Fresh processes on Mac Mini M5 Pro 64G RAM isolated the two controls.
With stock settings or just the old name set to eight, the maximum absolute
error reached 0.000060407445 against a 0.00005 limit. Either
`MLX_ENABLE_TF32=0` alone or `MLX_GATED_DELTA_CHUNK=8` alone passed. Cargo
now uses the prefixed key and tests it separately with stock TF32.

A 27B Tendem prefill comparison generated eight greedy tokens after 128,
256, 512 and 1,024 synthetic input tokens. Stock runs before and after the
experiment matched at every length. The eight-row override first differed
at output token three for the 128-token input. Disabling TF32 alone matched
stock on all four inputs. The server keeps MLX's automatic chunk selection
and records explicit positive overrides in its cache identity.

The 27B direct, MTP and DFlash2 greedy A-B-A runs matched their respective
first runs on all six prompts. The runtime admission gate remains open.

| Greedy 27B route | A1 | B1 | A2 | B1 text matches vs A1 |
|---|---:|---:|---:|---:|
| Direct | 17.79 | 17.91 | 17.86 | 6/6 |
| MTP | 36.40 | 36.21 | 36.09 | 6/6 |
| Public DFlash2 | 51.53 | 50.89 | 51.54 | 6/6 |

A is 0.32.5 and B is 0.33.0. Values are median decode tokens per second
for six greedy requests after warmup using the 27B protocol above.
The two controls and B build use the same server sources. The M5 kernel
check reported active NAX verification and native SDPA on both builds.
The runtime probe passed all 23 checks on all three versions. All 33
shape digests matched across 0.32.5 and 0.33.0. Sixteen matched 0.32.4.

A separate B-only comparison measured the pinned
[AX Tendem and public MLX checkpoints](../mtp/tendem.md) in alternating
order on the same target. The two eight-row Tendem runs reached 53.63 and
54.06 tokens/s around the public checkpoint's 52.53 tokens/s. Both Tendem
runs produced the same text for all six prompts. Four matched the public
checkpoint. Each drafter matched direct decoding on three prompts.
The 16-row Tendem trial reached 53.34 tokens/s. The small sample leaves
exact-output and default-promotion gates open.

A separate synthetic check on Mac Mini M5 Pro 64G RAM used six input lengths
(16, 32, 127, 128, 129, 256), with 128 greedy outputs per case. Two direct
runs matched on all six inputs. Two Tendem runs and one public DFlash2 run
agreed with one another on all six but differed from direct at output token
66 for the 127-token input. Median request latencies across these inputs
were 7.41 and 7.66 seconds for direct, 2.74 and 2.99 seconds for Tendem and
2.94 seconds for public DFlash2. These include prefill and response transport.

A separate four-input replay disabled native verifier SDPA
(`AX_MLX_NAX_VERIFY_NATIVE_SDPA=0`) for both drafters. The 127-token case
still split at output token 66. Reducing the Tendem verification window from
eight to four or three preserved that split and added one at output token 32
for the 256-token input. These probes leave the source of the first divergence
open.

The [seven-input parity check](../mtp/tendem.md#greedy-parity-check) added a
512-token input. Both direct runs agreed on 7/7. Both Tendem runs and public
DFlash2 each matched direct on 6/7, with the same first difference at token
66. Median full-request latency was 7.33 and 7.41 seconds for direct, 2.86
and 2.87 seconds for Tendem and 2.92 seconds for public DFlash2. All draft
runs reported the expected checkpoint identity, MXFP4 precision and DFlash2
draft counts. The check returned status 1 for token divergence.

The live 27B development server passed the default, direct and explicit
MTP surface checks and all 32 QA cases on each route. The direct and MTP
raw probes matched for 64 output tokens on one shared input. The signed
release qualification and MTP certification gates remain separate.

Flash Next MXFP4 used streamed experts with selected decode and prefill on
Mac Mini M5 Pro 64G RAM. Four inputs repeated a word 32, 128, 256 and 512 times
and ended with the same instruction. Each request generated one token.
A1, B1, A2 and all three B controls produced matching first-token text
hashes at every length. The controls disabled the MLX gated delta path,
both gather padding and the port, then just the port. B1 first-token
latencies were 46.97, 59.56, 71.07 and 71.75 seconds.

A separate A-B-A run used eight output tokens per input, selected experts
for prefill and decode, one request at a time and direct greedy sampling.
The three clean launches repeated the same four input lengths. All four
text digests matched A1 in both B1 and A2. Median decode rates were 6.21,
6.30 and 6.09 tokens/s for A1, B1 and A2. Median first-token latency ranged
from 65.45 to 65.85 seconds.

The 8,192-token real-pack test compared monolithic and tiled host selection
on 0.33.0. The probe forced host selection in both arms and counted actual
tiled dispatches to prevent a false pass through device selection. The
1,026-query outer chunk exercised a two-query tail. The monolithic arm
used zero tiled calls and the tiled arm used 84. Every recorded block
index matched in order, and all final logits matched bit for bit. Both
arms used expert streaming. The 128 GB resident qualification remains open.

The original checklist follows.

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
