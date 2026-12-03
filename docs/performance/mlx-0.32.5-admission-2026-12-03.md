# MLX 0.32.5 runtime admission — 2026-12-03

AX Engine pins the published PyPI `mlx==0.32.5` and `mlx-metal==0.32.5`
wheels through `mlx.version`. This admits a runtime dependency. Model
certificates, MTP-S/P/D, pack admission and default-path promotion remain
separate decisions. Historical benchmark rows retain their recorded runtimes.

**Status: M5 evidence pending.** The M5 Max was unreachable on 2026-12-03.
This record covers the M2 Ultra and the M4 Pro. The M5 checks listed under
[M5 behavior change](#m5-behavior-change) must pass before the pin ships.

## Compatibility and scope

The [upstream release](https://github.com/ml-explore/mlx/releases/tag/v0.32.5)
(tag commit `cfc675e9e`, 148 commits after 0.32.4) adds the M5
neural-accelerator `qmv_nax` and `sdpa_split` kernels that AX measured on a
source build at `914732419`. It also adds `qmv_mma` kernels for 3-16 row
quantized matmuls, the affine all-negative group quantization fix (#4775),
float32 `g`/`beta` in `gated_delta_update`, and a range of bounds and
precision fixes. AX's C++ shims compile unchanged. The rebuilt workspace
passes against the new headers and dylib. As with every pin, rebuild native
binaries and Python extensions together with the runtime.

Both the `macosx_26_0` and `macosx_27_0` `mlx-metal` wheels carry the
`qmv_nax` and `sdpa_split` kernels. Their dylibs report `minos` 26.2 and
27.0. 0.32.5 is the first pin with a `macosx_27_0` wheel, so a build or
release staged on a macOS 27 host would bundle a runtime that does not load
on the macOS 26.2 product floor. `scripts/prepare-mlx-release-runtime.sh`
and `scripts/build-pypi-wheel.sh` now refuse a runtime above the release
floor (26.2; `AX_RELEASE_MACOS_FLOOR` retargets staging). The CI release jobs
run on macOS 26 and already resolve the `macosx_26_0` wheel.

## Numerical checks

`scripts/probe_mlx_runtime_upgrade.py` (23 checks, unchanged) passes on both
versions on the M2 Ultra 192 GB and the M4 Pro 64 GB, macOS 27. On each host,
all 23 outputs are bit-identical between 0.32.4 and 0.32.5.

Those probe shapes do not reach the new `qmv_mma` path, so a second probe
(`tools/qmm_shapes.py`) runs BF16 MXFP4 matmuls at the Qwen 3.8 27B shapes
(K x N = 5120 x 17408, 17408 x 5120, 5120 x 5120) for 1 to 64 rows against a
float64 reference of the dequantized weights:

- 21 of 33 cases are bit-identical: 1-4, 24, 32 and 64 rows.
- 12 cases differ: 6, 8, 12 and 16 rows at every shape, the range of the new
  kernel. Maximum and mean errors against the reference are equal across
  versions to the reported precision (for example 0.03124 / 0.002958 at
  17408 x 5120, 6 rows, against a mean output magnitude of 2.09). The changes
  are rounding-level reordering, not a precision loss.
- Both hosts give the same result.

The affine quantization tripwire test that pinned the 0.32.4 Metal
all-negative group defect now asserts GPU/CPU parity, since 0.32.5 fixes it.

## Qmm admission measurement

M4 Pro 64 GB, FP16 affine four-bit, group size 64, M=2048, K=4096, N=16384,
the probe's synchronized timing, A-B-A with 150 s rest between runs:

| Run | Median latency |
| --- | ---: |
| MLX 0.32.4 | 40.324 ms |
| MLX 0.32.5 | 40.329 ms |
| MLX 0.32.4 (repeat) | 40.323 ms |

The candidate is 0.01% slower, within run-to-run noise.

## Real-model check: Qwen 3.8 27B MXFP4 on M4 Pro

Two `release-server` builds of the same source, one linked to each runtime,
served `AX-Qwen3.8-27B-MLX-AXQ-MXFP4` (`b2c5354f`) direct greedy (MTP and
n-gram off), six chat prompts of 256 tokens after one warm-up, A-B-A with
150 s rest. The host ran a steady background load of about 1.9.

| Run | Median decode tok/s | Median TTFT ms | Text equal to first 0.32.4 run |
| --- | ---: | ---: | ---: |
| 0.32.4 | 15.93 | 614 | 6 / 6 |
| 0.32.5 | 15.85 | 407 | 1 / 6 |
| 0.32.4 (repeat) | 15.90 | 636 | 6 / 6 |

Decode is unchanged within noise (-0.4%). TTFT for these short chat prompts
falls by about a third. Greedy output is reproducible within a version but
changes for five of six prompts across versions, consistent with the
rounding change at 6-16 rows above. Greedy baselines recorded under 0.32.4 do
not carry over; re-record them under 0.32.5 before comparing.

### MTP and DFlash2 on M4 Pro

The same builds, pack, prompts and harness with speculative decoding on
(`--mlx-mtp-policy required`; n-gram acceleration at its default). The MTP
arms set `AX_MLX_DFLASH2=0`. The DFlash2 arms load the
`z-lab/Qwen3.8-27B-DFlash2` drafter (`50307d4c`, weights `67fc76d6`) through
`AX_MLX_DFLASH2_DIR`; the server log confirms the load in every arm and
`/metrics` attributes every accepted token to the expected draft source.
Each mode ran A-B-A with 150 s rest; draft and accepted counts include the
warm-up request.

| Mode | Run | Median decode tok/s | Median TTFT ms | Accepted / drafted | Text equal to first 0.32.4 run |
| --- | --- | ---: | ---: | ---: | ---: |
| MTP | 0.32.4 | 25.77 | 585 | 834 / 1281 (65.1%) | 6 / 6 |
| MTP | 0.32.5 | 26.11 | 353 | 838 / 1279 (65.5%) | 3 / 6 |
| MTP | 0.32.4 (repeat) | 25.71 | 585 | 834 / 1281 (65.1%) | 6 / 6 |
| DFlash2 | 0.32.4 | 29.01 | 580 | 920 / 1364 (67.4%) | 6 / 6 |
| DFlash2 | 0.32.5 | 29.73 | 353 | 933 / 1369 (68.2%) | 1 / 6 |
| DFlash2 | 0.32.4 (repeat) | 28.98 | 580 | 920 / 1364 (67.4%) | 6 / 6 |

Speculative decode is 1.4% faster with MTP and 2.5% faster with DFlash2,
acceptance is unchanged or slightly higher, and TTFT falls by about 40%.
Both modes are reproducible within a version. As with direct decode, greedy
text changes across versions. The M4 Pro has no neural accelerator, so none
of the M5 NAX verify paths below ran here.

## M5 behavior change

On M5 or later with macOS 26.2+, the 0.32.5 runtime switches AX from its own
MXFP4/MXFP8 `qmv_nax` port to stock NAX QMM for verify windows of 6+ rows
(`AX_MLX_MTP_VERIFY_QMM_NAX_STOCK_MIN_ROWS`), turns on native `sdpa_split`
verify attention for relaxed profiles (`AX_MLX_NAX_VERIFY_NATIVE_SDPA`), and
leaves the port (`AX_MLX_MTP_VERIFY_QMM_NAX_PORT`) inert. These paths were
measured on the `914732419` source build, not on the published wheel, which
carries later kernel changes. Before the pin ships, run on the M5 Max:

- the runtime probe and the 27B-shape probe against 0.32.4;
- `ax-engine-bench doctor --json` (`nax_verify_kernels.active`,
  `metallib_has_qmv_nax`);
- the Rust workspace tests;
- 27B direct, MTP and DFlash2 and Flash Next direct greedy A-B-A runs.

## Reproduction and evidence

```bash
/path/to/old/python scripts/probe_mlx_runtime_upgrade.py \
  --skip-timing --output /tmp/mlx-old.json
/path/to/candidate/python scripts/probe_mlx_runtime_upgrade.py \
  --skip-timing --output /tmp/mlx-candidate.json --compare-to /tmp/mlx-old.json
/path/to/candidate/python benchmarks/results/mlx-runtime-admission/2026-12-03/tools/qmm_shapes.py \
  /tmp/qmm-candidate.json
```

Omit `--skip-timing` for the qmm measurement. The 27B runs used
`tools/m4-aba.sh` (direct), `tools/m4-spec-aba.sh <mtp|dflash2>` and
`tools/greedy27.py`.

[Raw reports, arrays, logs and validation](../../benchmarks/results/mlx-runtime-admission/2026-12-03/)
hold every checked output. `sha256.json` binds the files.

## Validation and boundaries

Validation uses pinned Rust 1.99.1 and Python 3.12 on the M2 Ultra 192 GB,
macOS 27.2.1:

- Rust formatting and all-target/all-feature Clippy: passed.
- Rust workspace tests: 4,865 passed, 116 ignored, zero failures.
- Script gate: passed.
- Exact-version gate: passed. Release staging: the `macosx_26_0` wheel
  stages; the `macosx_27_0` wheel is refused as intended.
- Both Qwen qualification dry runs and the primary-claims checker: passed.
- Python extension rebuilt with `maturin develop`; Python suite: 349 passed,
  7 skipped, 613 subtests passed.
- Metal contract gate: passed (assets compiled).

On the M4 Pro 64 GB, macOS 27.0, the Rust workspace tests against the
0.32.5 wheel gave the same 4,865 passed, 116 ignored and zero failures. That
host has only Homebrew Rust 1.98.1, not the pinned 1.99.1.

After merging `main` at the v8.2.0 release (merged tree `d4b649b9e`),
formatting, Clippy and the Rust workspace tests pass again on the M2 Ultra
(4,923 passed, 118 ignored, zero failures), and the workspace tests pass on
the M4 Pro with the same counts. `main` adds bit-identity contracts tied to
the runtime, among them Flash Next tiled sparse-attention scores
(`QSA_TILED_MLX_VERSIONS` admits 0.32.4 and 0.32.5; the 0.32.5 M5 proof was
taken on the `914732419` source build). The M2 Ultra runs those
bit-identity tests and passes on the published wheel; the M4 Pro skips them;
the M5 Max must run them before the pin ships.

Batched-decode certification evidence binds both the engine version and the
MLX version, so packs certified under 0.32.4 report `MlxMismatch` until they
are re-certified under 0.32.5, as they would after any engine release.

Real-weight qualification, MTP-S/P/D, Flash Next, long-context and endurance
are not established by these tests. The M4 Pro MTP and DFlash2 runs are a
supported-tier non-regression check, not an MTP certification. No M5 result
is claimed.
