# AX Engine Repo-Owned MLX Runtime

## Current Direction

AX Engine uses three labeled user-facing inference paths:

- `mlx`: repo-owned MLX execution through `ax-engine-mlx`, selected explicitly
  with `--mlx` or Python `mlx=True`
- `mlx_lm_delegated`: explicit upstream `mlx-lm` text compatibility through a
  user-provided `mlx_lm.server`
- `llama_cpp`: delegated GGUF/non-MLX inference

`mlx_lm_delegated` is a compatibility route, not the repo-owned MLX runtime. It
must stay outside repo-owned MLX performance claims. `vLLM` and `mistral.rs`
are not shipping peer inference routes.

## Backend Design

The repo-owned MLX runtime uses a direct Rust ↔ MLX C++ integration through the
repo-owned `ax_shim` C ABI over `libmlx`. This mirrors the SwiftLM lesson that high-throughput Mac
inference needs direct MLX tensor execution, explicit GPU queue control, and an
AX-owned scheduler layer for batching and prefix reuse rather than a delegated
subprocess wrapper.

The admitted runtime is the exact PyPI MLX 0.33.0 wheel pinned by `mlx.version`.
The build rejects a different header or dylib version. Admission evidence is in
[the MLX 0.33.0 record](performance/mlx-0.33.0-admission-2026-12-23.md).
Release runtimes must come from the `macosx_26_0` wheel: the `macosx_27_0`
wheel's libmlx needs macOS 27, and the release scripts refuse it.

<a id="running-an-unreleased-mlx-locally"></a>

### Testing a newer MLX build locally

The pinned 0.33.0 wheel carries the `qmv_nax` and `sdpa_split` kernels that
the M5+ NAX verifier experiments first measured on a source build at commit
`914732419`, so stock NAX verify needs no source build any more. To test an
MLX revision that is not on PyPI, on M5 or later with macOS 26.2+ and Xcode,
build it from source and link AX against it:

```sh
scripts/build-mlx-source.sh            # default commit 914732419; --commit <sha> for another
# then, with the paths the script prints:
export MLX_LIB_DIR=... MLX_INCLUDE_DIR=... AX_MLX_VERSION_OVERRIDE=1
bash scripts/cargo-pinned.sh build --release -p ax-engine-bench
target/release/ax-engine-bench doctor --json   # nax_verify_kernels.active, native_sdpa_active
```

The script builds into `~/.ax-engine/mlx-src-<commit>` with deployment target
26.2 (a lower target compiles the NAX kernels out). It refuses to finish
unless the build loads from its own venv and its `mlx.metallib` carries the
`qmv_nax` and `sdpa_split_reduce` kernels. The binary embeds the source
build's library path. Benchmarks and bit-exactness gates are certified
against the `mlx.version` pin, not against a source build.

### MLX GDN prefill

On M5 and later, shared Qwen hybrid prefill (Qwen 3.5/3.8 dense and MoE
packs) runs its gated-delta recurrence through the published MLX gated-delta
operation. It applies to 128–2048-token calls with 128-dimensional key/value
heads and supported head pairs. Other shapes, single-token decode, and short
MTP verifier windows use the AX path. The dedicated Flash Next GDN path is
separate. `AX_MLX_QWEN_GATED_DELTA_PREFILL_MLX=0` restores AX's sequential
recurrence; `=1` turns the MLX operation on for M3/M4/M2 hosts, where it is
off by default.

The Cargo test environment sets `MLX_GATED_DELTA_CHUNK=8` independently of
`MLX_ENABLE_TF32=0`. For a standalone process, set the chunk before MLX
initializes to reproduce the eight-row experiment. An explicit positive chunk
adds `mlx_gdn_chunk=<rows>` to the cache's numerics tier. On Mac Mini M5 Pro 64G RAM,
eight rows passed the FP32 extreme-gate test and changed a greedy
27B output at the 128-token boundary. Keep the same setting across comparison
runs. [M5 numerical checks](performance/mlx-0.33.0-admission-2026-12-23.md#m5-checks-before-the-pin-ships)

The adapter preserves FP32 decay and recurrent state and returns the original
activation dtype. Chunked MLX arithmetic differs numerically from AX's
sequential recurrence (unit tests bound the difference at 5e-5 in FP32 and
5e-4 in BF16), so a host that deviates from its default carries a
numerics-tier token (`qwen_gdn_mlx` or `qwen_gdn_mlx=0`). A warm reply still
equals the cold reply: both runs call the same recurrence on the same rows.

On the MacBook Pro M5 Max 128 GB with Qwen 3.8 27B MXFP4, a 1,496-row prefill
takes 1,473 ms with the MLX operation and 1,534 ms with the sequential
recurrence. How far the operation moves the model was measured on the
next-token logits of 46 natural-text prompts (173 to 2,903 tokens), beside
the prefill schedule change that ships with it:

| Change | Top token kept | Largest logit difference, median / worst | KL, median / worst |
|---|---:|---:|---:|
| Prefill schedule only | 46 of 46 | 0.16 / 0.38 | 8.9e-5 / 1.9e-3 |
| Recurrence only | 46 of 46 | 0.24 / 1.06 | 1.6e-4 / 2.5e-3 |

The recurrence's largest differences sit on tokens ranked 18th or lower;
among tokens above 0.1% probability its worst difference is 0.38, and the
largest change of any token's probability is 0.030 for both changes. One of
the three 64-token greedy replies of the benchmark differs from the
sequential recurrence's. On 80 short scored questions behind natural-text
contexts both recurrences answer all correctly with identical replies. No
graded benchmark with hard items was run, and only the M5 Max was measured.
See the
[27B prefill schedule note](performance/qwen38-27b-prefill-schedule-2026-11-25.md).

See the [GDN prefill experiment](performance/mlx-gdn-prefill-2026-10-03.md)
for reproducible kernel measurements and their limits.

## Architecture

```text
ax-engine-sdk (Rust)
  └── MlxRunner (ExecutionRunner)
        ├── ax-engine-mlx (Rust)
        │     ├── generate.rs    — chunked prefill (2048 tok) + decode loop
        │     ├── model.rs       — Qwen3 transformer (attn + FFN + norm)
        │     ├── kv_cache.rs    — chunked KV cache with slice_update growth
        │     ├── ngram_accel.rs — n-gram acceleration + EMA gating
        │     └── weights.rs     — NativeTensorSpec → MlxArray loader
        └── mlx-sys (Rust FFI)
              ├── bindgen over crates/mlx-sys/native/ax_shim.h
              └── safe wrappers: MlxArray, MlxStream, ops, fast, transforms
```

### Layer responsibilities

| Layer | What it does |
|---|---|
| `mlx-sys` | Unsafe FFI + safe RAII wrappers. No logic. |
| `ax-engine-mlx` | Model graph, inference loop, KV cache, n-gram acceleration, DFlash2 block drafting, MTP, and the M5 NAX attention policy. All MLX ops live here. |
| `ax-engine-sdk` | Session routing: `mlx` → MlxRunner; `mlx_lm_delegated` → `mlx_lm.server`; `llama_cpp` → llama.cpp. |

## Key design decisions

### Graph compilation

`mlx_enable_compile()` is called once at runner startup before warmup.  This
enables MLX's compute-graph caching — equivalent to `mx.compile()` in Python
mlx_lm — so Metal shader compilation and graph dispatch are reused across decode
steps with the same shape.  Without this, every token step pays a fresh graph
build cost (~10–15% throughput regression vs mlx_lm).

### Dedicated GPU stream

A new GPU stream is created and set as the thread default (mirrors mlx_lm's
`mx.new_stream(mx.default_device())`).  This avoids implicit cross-stream
synchronization on the shared default stream.

### Wired weight memory

`mlx_set_wired_limit(...)` is called once at startup to wire model weights into
GPU memory, preventing Metal from paging them between requests. The default is
`0.9 x recommendedMaxWorkingSetSize` (96.8 GiB on a 128 GB Mac), the historical
share that avoids wiring the full recommendation. The share is raised only when
the priced plan says the pack needs it: a pack whose resident working set lands
between `0.9x` and `1.0x` of the recommendation gets the smallest share that
still covers it (up to `1.0x`), and a pack above the recommendation gets `1.0x`.
Packs under the default share — MXFP4 Flash Next, the 27B packs, denser models
— see exactly the wiring they had before. `AX_MLX_WIRED_LIMIT_SCALE` pins the
share explicitly.

The wired limit is reported, not enforced: the plan keeps its RAM-derived
placement decision and only states the gap. When a resident plan prices above
the wired limit, AX logs one warning with the shortfall and the exact remedy
(`sudo sysctl iogpu.wired_limit_mb=<MiB>`, whose value covers the priced
working set plus 4 GiB and is capped at `RAM - os reserve`), and `GET
/v1/memory` carries `memory_plan.wired_limit_bytes` and
`memory_plan.wired_shortfall_bytes` for later sampling. The kernel applies that
sysctl process-wide, needs root, and resets it on reboot; AX cannot set it.

macOS drops the GPU residency of wired allocations after a few seconds
without GPU work, although MLX's residency request stands, and the first
request after a pause then waits for the weights to become resident again
(0.5 to 0.9 s for Flash Next on a MacBook Pro M5 Max 128 GB). The loader
therefore sets MLX's `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` to 1000 before
the first GPU op, so MLX re-requests residency once a second.
`AX_MLX_RESIDENCY_REFRESH=0` turns that off, and a value of the MLX variable
already in the environment wins in both directions. On a host short of
memory the refresh works against the system's reclaim; turn it off there.
See the
[idle residency note](performance/idle-residency-refresh-2026-11-26.md).

### Chunked prefill

Process prompt in 2048-token windows by default (configurable). Between each
chunk, `mlx_async_eval` drains the GPU command queue without blocking the CPU.
The default matches `mlx_lm.generate`'s `prefill_step_size`; MLA warm-extend
requests use a smaller restore-safe chunk, and Qwen GatedDelta prefill clamps
to the long Metal specialization capacity.

### Chunked KV cache

Keys and values are stored in pre-allocated backing buffers sized to the next
256-token boundary.  New tokens are written with `mlx_slice_update` (no data
copy of existing entries).  When the buffer is full, a larger buffer is
allocated and the old data is copied once via `slice_update`.

This avoids the O(n) full-array `mlx_concatenate_axis` cost that the original
naive implementation paid on every append.  Draft rollback (`trim_to`) is
O(1) — only the logical sequence-length pointer changes; the backing buffer
retains its data.

After each decode step, all backing buffers are evaluated alongside the output
token (`mlx_eval([token, k0, v0, k1, v1, ...])`).  This materialises the
`slice_update` chain into a flat buffer, preventing computation-graph depth
from growing linearly with sequence length.  Mirrors mlx_lm's `mx.eval(y, cache)`.

### KV-cache quantization

Layers named by the manifest's `kv_cache_quantization` table
(`layer_bits` / `layer_group_sizes` / `basis` in `model-manifest.json`) store
K/V as affine-packed buffers instead of dense arrays: quantize-on-append for
the new token slice, dequantize-on-read back into the same dense
`[1, n_kv_heads, tokens, head_dim]` views every attention path already
consumes.  Supported widths are 4/6/8-bit with group sizes 32/64/128 (a
16-bit entry keeps that layer at full precision).  `generate-manifest` lifts
the table best-effort from a converted AXQuant checkpoint's sibling
`axquant_runtime.json` (`kv_cache` block, schema `axquant.runtime.v1`), so
runtimes that only read `model-manifest.json` see it; absent, malformed, or
inconsistent input is skipped, never fatal.  At 4-bit the packed store holds
~320 B/token (packed integers plus per-group scales and biases) versus 1024
B/token dense.  Grouping runs along `head_dim`, so appends quantize only the
new token slice.

Caveats: quantized layers never take the native paged decode route or repage;
engaging a rotating/protected-prefix ring demotes the layer back to dense
storage first; and cache serialization keeps the dense wire format, with
re-quantization on the first append after a restore.  Only full-attention
contiguous layers participate — MLA, linear-attention, and GLM caches are
unaffected.

`AX_KV_QUANT=0` disables the feature at injection (the single gate read in
`MlxKVCache::set_kv_quant_table`); the default is on whenever a manifest
table is present.

### N-gram acceleration

Runtime acceleration with a bigram/trigram n-gram table (no second model
required).  Up to 4 draft tokens per step; verified in one causal forward pass
over `[last_token, D1, D2, …, D_n]`.  EMA accept-rate gating (α=0.1, threshold
0.5) disables n-gram probing for 8 steps after the EMA drops below threshold,
letting the n-gram table recover before re-enabling.

The intended high-value product case is coding-shaped generation with repeated
local structure: completions, edits, structured diffs, imports, indentation,
repeated identifiers, JSON/tool payloads, tests, and config files. Those outputs
often have local token regularity, so AX can draft short spans cheaply and rely
on the target model to verify them. This is opportunistic acceleration, not a
universal coding guarantee: novel code, high-entropy explanations, very short
answers, or low-acceptance outputs can fall back toward direct decode. Random-token
benchmarks are useful for repeatable comparison, but real coding workloads are
the user-facing case where repeated local structure should be expected most
often.

Dense/full-attention models use the chunked KV cache's O(1) `trim_to` rollback.
Linear-attention models such as Qwen3.5 use a rollback-safe branch path instead:
verification mutates a cloned cache, all-accepted drafts commit that branch, and
rejected drafts recompute `[last_token + accepted_drafts]` from the original
cache so recurrent state stays aligned with the logical sequence.

N-gram acceleration throughput claims must be reproduced through
`scripts/bench_mlx_inference_stack.py --ax-compare-policies` before they are used in
release notes or architecture decisions. Measured results on Gemma4-e2b-it-4bit
(Apple M5 Max, 128 GB, batch=1, 3 trials) are recorded in the performance
docs ([Performance Results](PERFORMANCE-RESULTS.md) / historical n-gram notes):
1.83x mlx_lm at 128-token prompt and 1.89x at 512-token prompt.
Any prior unattributed `~1.96x mlx_lm` rows are investigation notes only; they
do not carry model, host, random-token prompt/decode shape, reference identity,
or AX decode mode provenance.

### Batch contract

The scheduler can submit multiple requests in one engine step. `MlxRunner`
contains an opt-in continuous dense-decode path behind
`AX_MLX_BATCHED_DECODE`; unsupported or uncertified rows remain on the per-item
path. Eligibility is resolved once at model load into typed structural
capabilities plus a separate numerical certification. Dense full-attention
Qwen 3 without MTP, diffusion, sliding attention, MoE, MLA, layer gating,
KV-shared layers, or KV compression is structurally supported, but it is not
numerically certified:
real-weight sequential-oracle probes diverge for some prompt lengths because
MLX batched and single-row numerical paths can select different greedy tokens.
Gemma 4 models with KV-shared layers are rejected with the `kv_shared_layers`
structural reason (the batched forward has no KV-source path), so they stay on
the per-item route rather than reaching the batched forward's backstop assert.
MoE models follow **Decision A** (`bit_exact_row_exact_fallback`): the batched
FFN runs experts per-row (RowExact) so B>1 stays bit-exact against the per-row
oracle — shared `gather_qmm` amortization is intentionally uncertified because
its reduction order differs from per-row at B>1
(`docs/performance/batched-hybrid-moe-linear-decode.md`). The scope is
MoE-aware, not family-string-only: hybrid Qwen 3.5 / 3.6 families, and plain
**Qwen3-MoE** (HF `qwen3_moe` maps to the same `qwen3` manifest family as dense
Qwen 3, so the manifest MoE config disambiguates — dense Qwen 3 is unaffected).
`AX_MLX_BATCHED_MOE_ROW_EXACT=0` opts out for uncertified throughput
experiments only. Decision A certification covers batches 2, 4, and 8; the
required scenario matrix includes a batch-8 greedy case alongside the batch-2/4
prompt-length, seed, and ragged cases.
Gemma 4 interleaved SWA is intentionally **not** that dense pilot; a separate
`gemma_swa_decode_structural_rejections` helper tracks a future SWA-aware pilot
(dense interleaved SWA only — MoE and per-layer gating still block). Assistant
MTP multi-depth freezes shared sliding/full target K/V (and any rotating ring
layout) once per draft attempt via `Gemma4AssistantDraftSession::bind_target_cache`,
so SWA ring masks stay consistent across depth steps without re-peeking.
Gemma 4 26B dual-path MoE fuses dense+expert residual with the shared post-norm
via `combine_gemma4_dual_path_outputs` when expert post-norm is absent.
Production routing therefore fails closed even when `AX_MLX_BATCHED_DECODE=1`.
At model load, the runner looks for `batched-decode-certification.json` beside
`model-manifest.json`. Evidence only certifies when it matches the
content-addressed tensor artifact, AX and MLX versions, batched runtime contract,
GPU architecture, numerical environment, and every required
batch/prompt/seed/ragged oracle case. The generator also requires telemetry
proving that each scenario actually entered the shared forward, so a
structurally rejected model cannot certify a vacuous sequential comparison.
Missing, failed, incomplete, or stale evidence remains on per-item decode.
The runtime contract is currently `ax.mlx.batched_decode.runtime.v4` (the
required matrix gained the batch-8 cohort and the Gemma SWA window-boundary
scenarios); evidence generated against an older contract reports
`certification_runtime_mismatch` in the route reason and must be regenerated
with the release probe below.
The diagnostic route is not tied to a Qwen-only allowlist: a future dense model
that passes the existing structural gates can exercise the oracle with the
uncertified override. It becomes production-eligible only after evidence for
that exact model family and artifact certifies.
Diagnostics may additionally set
`AX_MLX_BATCHED_DECODE_ALLOW_UNCERTIFIED=1`; this override is not a production
setting.

Qwen linear-attention packages that request depth-one MTP remain outside the
tensor cohort by default. `AX_MLX_MTP_MULTIROW_BATCH=1` enables an experimental,
greedy-only transition when at least two compatible decode rows are available:
the runner discards unverified draft-head state, seeds the cohort from the full
committed target KV cache, and keeps each joined request on direct decode for
the remainder of the request. A row normally remains resident in the tensor
cohort even when it becomes the only row. If the scheduler defers it for a
turn, the runner first writes its full-attention KV and linear-attention
recurrent state back to the private cache; this prevents an unscheduled row
from being advanced by a whole-cohort forward, and it may safely rejoin later.
Cold non-MTP joiners likewise transfer the full committed cache; only the
separate warm direct-pipeline bootstrap owns a cache containing its feed token.
The transition does not bypass the ordinary structural or numerical
certification gates; an uncertified artifact still requires the
diagnostic-only override above. Sampled rows, other model families, and MTP
depths greater than one fail closed to their existing route.

The 2026-08-21 M5 Max A/B measured 1.75–1.81x at concurrency 2 and
3.06–3.18x at concurrency 4, but only 31 of 32 multirow streams matched the
feature-off greedy token hash. That fails the numerical promotion bar: the
flag remains diagnostic/default-off. See the
[MLX 0.32.1 admission record](performance/mlx-0.32.1-admission-2026-08-21.md)
and its linked raw serving artifacts.

Generate evidence with the release probe. `--install` is accepted only when the
entire matrix passes:

```bash
cargo build -p ax-engine-mlx --release --bin batched_decode_e2e_probe
python3 scripts/certify_batched_decode.py \
  --model-dir /path/to/model \
  --output .internal/benchmarks/batched-decode-certification.json \
  --install
```

Promotion still requires KV/preemption and server-level throughput gates; the
certificate only proves the numerical sequential-oracle contract.

### Custom Metal kernels

The `mlx-sys` crate exposes `metal.rs` — safe wrappers around `mlx_fast_metal_kernel_new`
and `mlx_fast_metal_kernel_call` for injecting custom Metal shaders into the MLX
compute graph.  The `phase1_dense_path.metal` kernel and registration code exist
in `metal/` and `crates/ax-engine-core/src/metal/`.

**These kernels are not active in the current MLX model execution path.**  The
model forward pass in `model.rs` uses only MLX fast ops (`rms_norm`, `rope`,
`scaled_dot_product_attention`, `quantized_matmul`).  Custom-kernel work requires
profiling evidence on the production decode path before a kernel can be selected
and wired in.  Open an issue with before/after benchmark rows on the canonical
scenario matrix before proposing any custom-kernel code change; maintainers may
invite a scoped PR after the evidence and validation gate are agreed.

## Runtime controls

| Flag | Default | Description |
|---|---|---|
| `--mlx` | false | Route to the repo-owned MLX runtime |
| `--mlx-model-artifacts-dir <path>` | — | Path to safetensors artifacts dir |
| `--disable-ngram-acceleration` | false | Disable n-gram acceleration for direct comparison runs |

Use `--disable-ngram-acceleration` when a direct same-policy comparison row is
required. AX Engine does not expose deprecated decode-mode aliases.

### Environment switches

These process-environment keys are read from the environment, not from CLI
flags. Placement and scheduling keys change *which* memory or route a request
uses, never the model arithmetic; each row says what the default path is and
what the kill switch restores.

| Variable | Default | Effect |
|---|---|---|
| `AX_MLX_PRICED_MEMORY` | on (unset is on) | Auto placement is decided by the priced memory plan: non-expert weights, KV cache, GDN/QSA state, prefill scratch, and runtime reserves are priced separately from the expert weights and the never-resident n-gram table. `0`, `false`, `no`, or `off` restores the legacy 48 GiB fixed-headroom formula (and the flat prefill-scratch estimate that came with it). Placement only: the same weights and kernels run either way. |
| `AX_MLX_RESIDENCY_REFRESH` | on (unset is on) | Sets MLX's `MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS` to `1000` before the first GPU op, so the wired weights stay GPU-resident while the server is idle and the first request after a pause does not wait for them. `0` leaves MLX's default (no refresh). A value of the MLX variable already in the environment wins, including `0`. Arithmetic is unaffected. |
| `AX_MLX_WIRED_LIMIT_SCALE` | unset (working-set sized, `0.9` floor) | Explicit wired-limit share of Metal's `recommendedMaxWorkingSetSize`, clamped to `0.0..=1.0` (`0` leaves the weights unwired). When unset, the runner wires `0.9x` unless the priced plan says the pack needs more, in which case it wires the smallest share that covers the working set, up to `1.0x`. Setting it pins the historical behaviour exactly and also disables the Tiel auto-no-wire policy. Wiring only: placement, kernels and output are unchanged. |
| `AX_STREAM_EXPERT_CACHE_BYTES` | unset (no operator byte cap) | Explicit byte budget for resident expert layer stacks. A positive integer wins over the priced plan's remainder; blank, zero, and unparsable values mean "no byte cap", leaving `AX_STREAM_EXPERT_LAYERS` as the only limit. Placement only. |
| `AX_MLX_MEMORY_CEILING_BYTES` | unset (derived from host RAM) | Explicit load-admission ceiling in bytes. When RAM is known the value is clamped to `RAM - 4 GiB` so an override can never page the kernel out; when RAM is unknown it is used as is. Blank, zero, and unparsable values keep the derived ceiling. Placement only. |
| `AX_FLASH_NEXT_MTP_COST` | on | Enables the measured Flash Next MTP cost policy. Under the `auto` policy a head whose rounds lose to direct decode is parked for the rest of the request, which switches the mechanism to direct decode without changing the accepted greedy token stream. `0` restores the pre-WP03 gate order exactly: the machine never arms and `cost_direct` stays false. `AX_FLASH_NEXT_MTP_COST_POLICY` selects the policy; `required` reports `would_park` and never parks, `disabled` never measures. |
| `AX_MLX_BATCHED_STATE_MATERIALIZE` | on | Schedules the batched gated-delta conv/recurrent state for evaluation (`async_eval`, not a blocking `eval`) at the end of every batched decode step, so a long cohort does not keep one suspended graph per step alive. `0` restores the purely lazy state update. State bytes and logits are unchanged. |
| `AX_FLASH_NEXT_EAGER_DISPATCH` | 3 | Flash Next submits the layers built so far to the GPU every N layers of a one-row decode step, without waiting, so the GPU computes the early layers while the host builds the rest of the graph. Same arrays and tokens. `0` keeps the single submit at the end of the step. |
| `AX_FLASH_NEXT_FUSE_PROJECTIONS` | on | Flash Next concatenates the projections of one layer that read the same input (GDN qkv, gate, decay and beta; MoE router and shared-expert gate; MoE shared gate and up; attention q, k and v) along the output axis at load, so a one-row decode step launches one quantized matmul per group. Each member receives the bits of its own call. The fused copies add about 1.1 GiB of resident weights on the MXFP4 pack; `0` skips building them. |
| `AX_FLASH_NEXT_FUSE_PREFILL` | on (M5+) | Runs the compiled elementwise stretches of Flash Next (the chains between projections that single-token decode already runs as one kernel each) in prefill forwards of 64 rows or more as well. Same arrays: logits and state are bit-identical to the MLX op chains. Prefill uses its own compiled closures, rebuilt after 32 input shapes, and every new shape is evaluated once before its output is used; a stretch that fails falls back to the op chain for the rest of the process. `0` turns it off; `1` turns it on for hosts without a Neural Accelerator, where it has not been measured. `AX_FLASH_NEXT_FUSE=0` turns every stretch off, decode included. The native Metal stretches stay decode-only. |
| `AX_MLX_FLASH_NEXT_GDN_PREFILL_MLX_MIN_SEQ` | auto | Shortest Flash Next prefill chunk whose gated-delta recurrence runs MLX's `gated_delta_update` kernel instead of the sequential recurrence (32 to 128). Auto is 32 on M5 and later, 128 elsewhere. The two recurrences round differently, so a value other than auto is a numerics-tier token. `AX_MLX_FLASH_NEXT_GDN_PREFILL_MLX=0` still turns the MLX recurrence off. Verifier windows and one-row decode are below every admitted value. |
| `AX_MLX_FLASH_NEXT_MOE_PREFILL_PAD` | on (M5+) | Pads a sorted Flash Next prefill gather that holds fewer than four pairs per expert with zero rows on the last expert, so MLX runs its batched expert kernel instead of one matvec per pair. Applies from three pairs per two experts (77 rows for 512 experts, top 10). The padded outputs are dropped. The batched kernel accumulates in another order, so `0` is a numerics-tier token. Kill switch only: it cannot enable the padding before M5. |
| `AX_MLX_FLASH_NEXT_HC_PREFILL_KERNELS` | on (M5+) | Runs the hyper-connection grouped norm, stream mix and residual write of a Flash Next prefill chunk of at least 64 rows as one Metal kernel each instead of the MLX op chain. Each kernel reproduces the chain bit for bit and is checked against it once per process before first use; a kernel that fails to build or match leaves the MLX ops in place. Kill switch only. |
| `AX_MLX_FLASH_NEXT_MOE_PREFILL_SUM` | on (M5+) | Folds the unsort, the routing weights and the sum over the routed experts of a sorted Flash Next prefill gather (at least 64 rows) into one Metal kernel. Bit for bit the MLX op chain, with the same once-per-process check and fallback. Kill switch only. |
| `AX_MLX_FLASH_NEXT_MOE_GATHER_NAX_PREFILL` | on (M5+) | Runs the routed expert projections (gate, up, down) of a sorted Flash Next prefill gather through AX's port of MLX 914732419's `fp_gather_qmm_rhs_nax` ([notice](../THIRD_PARTY_NOTICES)) with 64-row tiles, where MLX takes 32-row tiles for a 512-expert stack. Applies where MLX would run its batched expert kernel (at least four pairs per expert, or the range `AX_MLX_FLASH_NEXT_MOE_PREFILL_PAD` pads, which the port serves without the padding) to MXFP4 group-32 stacks of at least eight experts with 16-bit activations. Bit for bit MLX's batched gather; each projection geometry is checked against it at model load (or before first use) and a kernel that fails to build, launch or match leaves the layer on MLX's gather. Kill switch only. [Measurements](performance/flash-next-moe-gather-tiles-2026-11-26.md). |
| `AX_FLASH_NEXT_NORM_CONTRACT` | on (strict) | The Flash Next loader refuses a pack whose RMSNorm gain contract (raw delta versus already folded) is omitted or contradictory, instead of guessing from tensor values or file names. `0` (read once, needs a process restart) restores the legacy loader that treated an omitted `weight_sanitize` as already folded. Metadata only; a correctly declared pack loads identically. |
| `AX_MLX_FLASH_NEXT_QSA_PREFILL_DEVICE_SELECT` | on | Chooses Flash Next QSA blocks for a prefill chunk on the device. The ordered indices match the host sort (score descending, lower block id first, signed zero collapsed, subnormals ordered from their IEEE bits), and the logits are bit-identical. On M5 Max 128 GB, Flash Next MXFP4, the 8192-token check matched host indices and logit bits. Stage `qsa_indexer` 1.775 s to 0.045 s; unsynchronized prefill 13.31 s to 11.79 s. Server TTFT 9k 13.64 s to 11.77 s, 39k 75.87 s to 58.06 s; greedy text identical at 2.2k, 9k, and 39k. `=0` restores the host sort exactly. A causal non-finite score, or a row with fewer finite causal blocks than the block budget, selects that chunk on the host and reports the same error the host sort would. When `AX_MLX_FLASH_NEXT_QSA_TILED_SCORES=1` and the monolithic score workspace exceeds 256 MiB, the tiled host path takes precedence over this switch. Single-query decode stays on `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT`. Short verifier windows stay on `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI`. The block-key kernel is compiled at model load (`AX_MLX_LOAD_KERNEL_WARMUP=0` skips that compile). Before that, the first 2.2k request after load paid the compile (2.37 s to 2.70 s) and the second request was already at parity (2.657 s versus 2.681 s). |
| `AX_MLX_FLASH_NEXT_QSA_DECODE_BLOCK_KEY` | off | Opts Flash Next QSA single-query decode and short verifier windows into a unique device block key (score descending, lower block id, signed zero collapsed, a causal NaN in the -inf class, future blocks after every causal key) instead of the negated-score argsort. Finite-score token order matches the host sort. The selection graph does not read the key back. Unset or `0` keeps that argsort and does not launch or compile the key kernel on the decode path. That default argsort compares floats. Metal flushes subnormals in the compare, so a subnormal score can tie with zero. Decode does not promise host parity for a subnormal score. `=1` opts in. On M5 Max, Flash Next MXFP4, 256 tokens, two interleaved rounds, the kernel changed decode 9k 45.72 to 45.38 tok/s and 39k 44.32 to 43.97 tok/s (-0.8% on every row; text identical), so the default stays off. Enable it when an MLX bump breaks the argsort tie and NaN order the default path relies on. This does not change prefill selection. Single-query steps still follow `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT`; short windows still follow `AX_MLX_FLASH_NEXT_QSA_DEVICE_SELECT_MULTI`. |
| `AX_MLX_FLASH_NEXT_QSA_TILED_SCORES` | off | Scores Flash Next QSA blocks in query tiles so a long prefill chunk is not rejected by the monolithic 256 MiB score workspace. Tiling runs only on a GPU and MLX pair whose tests match the monolithic score bits (M2 Ultra with MLX 0.32.4, 0.32.5 or 0.33.0; M5 Max with 0.32.4 or 0.32.5, Mac Mini M5 Pro 64G RAM with 0.33.0), and only for the tested GEMM shapes, so those gated shapes are bit-identical; every other shape keeps monolithic scores and the 256 MiB check. `1` opts in; unset or `0` keeps the default path. This does not by itself change the outer prefill chunk. It takes precedence over `AX_MLX_FLASH_NEXT_QSA_PREFILL_DEVICE_SELECT` when the monolithic score workspace exceeds 256 MiB: that chunk is scored in tiles and selected on the host, and device selection still runs when the monolithic scores fit. |
| `AX_MLX_FLASH_NEXT_QSA_TILED_PREFILL_CHUNK` | unset | With tiled scores on and the runtime gate open (GPU architecture, MLX version, production score contract), runs the outer Flash Next prefill at `2048`, `4096`, or `8192` instead of the long-prompt clamp. Any other value, or tiled scores off, keeps the current chunk. This changes the prefill partition, so it is a measurement configuration: compare same-chunk A/B, and treat a chunk the monolithic check would reject as not a baseline. |
| `AX_MLX_FLASH_NEXT_QSA_MASKED_DENSE_PREFILL` | on (M5+) | Attends a Flash Next prefill chunk whose queries select their tokens (context past 2,051 tokens) as one dense attention call over the whole K/V history, with a boolean mask that keeps each query's own selection, instead of copying every query's selected K/V rows into padded sub-batches. Each query attends to the same tokens; MLX's multi-query kernel sums them in cache order, so results differ from the padded call by rounding and greedy text can differ at a near-tie. Used for chunks of 64 or more queries up to 8,192 tokens of history and of 512 or more up to 32,768; other chunks, verifier windows and decode keep their paths. On the MacBook Pro M5 Max 128 GB cold first text fell from 1.87 s to 1.49 s at 2,986 input tokens and from 8.13 s to 4.99 s at 9,148. Applies on Neural Accelerator hosts only. `0` restores the padded sub-batches and is a numerics-tier token. [Measurements](performance/flash-next-qsa-masked-dense-2026-11-25.md). |
| `AX_MLX_FLASH_NEXT_QSA_INDEXED_NAX_PREFILL` | on (M5+) | Attends a Flash Next prefill chunk over 4,096 or more tokens of history with a Metal kernel on the GPU tensor units that reads each query's selected K/V rows in place, instead of the masked dense call or, past 32,768 tokens, the padded sub-batches. Its cost follows the selection (about 2,051 rows) and not the history: one layer of a 2,048-query chunk takes 5.7 to 5.9 ms at any history on the MacBook Pro M5 Max 128 GB, where the masked call takes 11.0 ms at 8,192 tokens and 16.7 at 12,288. Scores, softmax and accumulation are float32 and the output is rounded once; against float64 attention on the same bfloat16 inputs 99.9% of its output elements are the correctly rounded value (masked dense 23%, padded 58%), so results differ from both by rounding and greedy text can differ at a near-tie. Used for chunks of 64 or more queries with 16-bit activations; verifier windows and decode keep their paths. Cold first text fell from 6.75 s to 6.29 s at 13,023 input tokens. Applies on Neural Accelerator hosts only, and only after a self-test at model load reproduced attention computed on the CPU. `0` restores the previous paths and is the numerics-tier token `qsa_indexed_nax=0`. [Measurements](performance/flash-next-qsa-tensor-unit-2026-11-26.md). |
| `AX_MLX_FLASH_NEXT_QSA_INDEXED_PREFILL` | off | Attends a Flash Next QSA prefill chunk by reading each query's selected K/V rows straight out of the sealed prefix and tail of the request's K/V history in a custom Metal kernel, instead of gathering a padded `chunk × selected` K/V tile and running masked `scaled_dot_product_attention` over it. Unset or `0` runs the gathered path: no new ops, no kernel compile, no allocation. That gathered path is no longer byte-for-byte the pre-indexed one: it now caps each sub-batch's width by the *actual* padded gather, so a window whose longest selection exceeds the 512-query sizing probe can split into narrower sub-batches (the earlier path could exceed the 1 GiB limit for one gather tile there). The math and outputs are identical; only the sub-batch partition can differ. Relaxed, not bit-exact: selection order, causal membership, the softmax scale, the GQA mapping and the dtype transition are preserved, so it attends the same values, but the reduction order and the online softmax rescaling differ, so greedy text can differ at a near-tie (a step whose top-2 logits sit inside that rounding). On an M2-class host it measured -4.8% `qsa_d_attend`. It consumes the device-chosen block indices when `AX_MLX_FLASH_NEXT_QSA_PREFILL_DEVICE_SELECT` selected them, and the host-selected rows otherwise, without reading the index tile back to the host. Both arms skip an index outside `[0, total rows)` instead of reading past the K/V arrays. Decode, verifier windows, multi-batch calls and geometries the kernel does not cover keep the gathered path. Use it to cut the per-chunk prefill attention transient on a pack whose QSA selection is long, and keep it off wherever greedy output must match the gathered path bit for bit. When the switch is on, model load compiles the pipeline once with the model geometry (`AX_MLX_LOAD_KERNEL_WARMUP=0` skips that compile), so the first request does not pay it; with the switch unset or `0` nothing is compiled. |
| `AX_MLX_DFLASH2` | on | DFlash2 block drafting for greedy text on Qwen 3.8 27B and Qwen 3.6 35B-A3B when an admitted drafter checkpoint is already on disk. `0` keeps the normal MTP and direct routes. `--mlx-mtp-policy disabled`, `--disable-ngram-acceleration`, `AX_NO_SPEC`, and a missing or mismatched checkpoint also keep it off. The server does not download the drafter. This does not promote MTP. |
| `AX_MLX_DFLASH2_DIR` | unset | Explicit directory of a DFlash2 checkpoint (`config.json` and `model.safetensors`). Unset discovery looks in `dflash2/` inside the model directory, then the Hugging Face cache. |
| `AX_MLX_DFLASH2_HANDOFF` | on | On Qwen 3.6 35B-A3B, hands a DFlash2 request to MTP or direct decode after the acceptance estimate says that route is faster. `0` keeps the request on DFlash2. The 27B target does not hand off. |
| `AX_MLX_DFLASH2_PROBE` | on | After a handoff to direct decode, probes DFlash2 again later in the same request. A handoff to MTP stays final. `0` makes every handoff final. |
| `AX_MLX_DFLASH2_WINDOW` | unset | Pins the DFlash2 verify window to N rows (3 to the drafter block size). Unset or `0` lets acceptance choose the window. |
| `AX_MLX_DFLASH2_DENSE_FULL_WINDOW` | on | On hosts with the NAX verify hand-off (M5+), dense targets verify the whole drafter block every round; `0` restores the adaptive window. `AX_MLX_DFLASH2_WINDOW` takes precedence. |
| `AX_MLX_DFLASH2_COHORT` | on | When two or more requests take a DFlash2 round in the same engine step (Qwen 3.5/3.8 dense hybrid), verifies all of them in one row-packed target forward and one evaluation instead of one round after another. A request's verify logits can then differ in the last bits from a solo round, so greedy text can depend on how many requests run together. `0` restores per-request rounds. |
| `AX_MLX_DFLASH2_COHORT_WINDOW` | on | On hosts with the NAX verify hand-off (M5+), a batched DFlash2 round picks each request's window from its acceptance and a fixed cost curve of the packed round. Past 16 total rows the round costs about 21 ms more, so low-acceptance cohorts verify fewer rows per request (4-way prose +20% on the M5 Max). `0` keeps each request's own window. |
| `AX_MLX_DFLASH2_COHORT_PACKED_DRAFT` | on | In a batched DFlash2 round, drafts every request in one drafter graph: projections, convolutions, MLP and LM head run once over all requests' rows, and only each request's context attention runs on its own. The drafter weights are read once per round instead of once per request (4-way prose +15%, 4-way code +10% on the M5 Max). Drafts only choose which rows the target verifies. `0` drafts each request alone. |
| `AX_MLX_DFLASH2_ASYNC_DRAFT` | on | Submits the DFlash2 drafter graph to the GPU as soon as it is built, before the target verify graph is built, so the drafter runs while the host builds and MLX encodes the verify forward. Same graph, same tokens; `0` evaluates draft and verify in one call at the end of the round. |
| `AX_MLX_DFLASH2_PREDRAFT` | on | Drafts the next DFlash2 round as soon as a round's accepted tokens are known and submits that drafter graph before the round's commit bookkeeping, engine step and streaming delivery run, so the GPU no longer idles between rounds. A cohort pre-drafts all its lanes in one packed drafter graph. A pre-draft the next round does not use (hand-off, end of budget, another anchor) is rolled back. Same tokens; `0` drafts at the start of each round. |
| `AX_MLX_DFLASH2_TREE_ROWS` | unset | Verifies a draft tree of N rows (4 to 16) in one target forward instead of one chain of the round's window. The tree is grown best first from the drafter's top-16 candidate table (at most four children per node), so a round whose first choice misses can still accept a runner-up and what follows it. Unset is 8 rows where a NAX kernel serves the verify projections (M5 or later) and the chain elsewhere; `0` keeps the chain. Solo greedy rounds that verify the whole drafter block on the dense Qwen gated-delta stack; a cut window, a routed-expert model and a cohort keep the chain. The emitted tokens are the target's own choices, but off-chain rows see their keys in another order, so sums can differ in the last bits and a near-tie can resolve differently than under the chain. [M5 Max measurements](performance/qwen38-m5-tree-verify-and-flash-next-2026-11-25.md). |
| `AX_MLX_DFLASH2_TREE_CALIBRATION` | unset | Path to an experimental branch probability model fitted from DFlash2 candidate traces. It ranks draft-tree branches on Metal when it has one intercept per draft position; a model for another depth logs one warning and leaves branch scores uncalibrated. The target still verifies the output. [Training and evaluation](DFLASH2-TREE-VERIFY.md#train-a-branch-probability-calibrator). |
| `AX_MLX_DFLASH2_HEAD_SUBSET` | on | The solo DFlash2 drafter projects its draft positions through the first 148,288 and the last 320 rows of the target's quantized LM head (about 60% of its bytes) while the last 64 tokens of the request, prompt and output, all lie in those rows. Text that has used a token outside them drafts through the whole head. The target verify always reads the whole head, so the emitted tokens are unchanged in kind: only which drafts are proposed can differ. `0` drafts through the whole head. |
| `AX_MLX_DFLASH2_TOPK_KERNEL` | on | The DFlash2 candidate selector takes each position's top-16 logits with one Metal selection kernel instead of `argpartition`, which sorts the whole 248K-entry row (0.45 ms per round at one lane, 2 ms at four on the M5 Max). Same candidate set; ties at the 16th place take the lower token id. `0` restores `argpartition`. |
| `AX_MLX_DFLASH2_FUSED_GDN_VERIFY` | on | The fused gated-delta verify kernels (conv, Q/K norm and recurrence in one dispatch per linear layer) take verify windows up to 8 rows instead of stopping at the MTP draft depth (4 rows by default), so DFlash2's 8-row block no longer falls back to the separate kernels. Bit-identical to that fallback. `0` restores the MTP-depth ceiling. |
| `AX_MLX_DFLASH2_FUSED_QKV` | on | Each DFlash2 drafter layer's Q, K and V projections are stacked at load, so the block rows take one matmul instead of three. Bit-identical for the default MXFP4 drafter; with `AX_MLX_DFLASH2_BF16=1` a few outputs can differ by one bf16 ulp. Read at load; `0` keeps three projections. |
| `AX_MLX_DFLASH2_LANE_BATCHED_GDN` | on | In a packed DFlash2 cohort verify, consecutive lanes (up to 4) with the same row count run each linear layer's fused gated-delta conv and recurrence in one dispatch instead of one per lane. Each lane's state is read and written in place, so nothing is copied, and the result is bit-identical to one dispatch per lane. `0` restores one dispatch per lane. |
| `AX_MLX_DFLASH2_SELECTOR` | on | Picks each DFlash2 draft token with the checkpoint's trained candidate selector: each position's top-k logits are rescored by a low-rank pair score against the previous pick, as the drafter's reference runtime does. On the M5 Max 27B suite it accepts 2.9% more tokens per round for 0.3 ms more per round (decode +2.4%, prose +3.7%). Drafts only choose which rows the target verifies. `0` restores the plain argmax. |
| `AX_MLX_DFLASH2_FUSED_CONV` | on | Runs the DFlash2 drafter's grouped dynamic convolution as one Metal kernel instead of a chain of slice, multiply and add ops; same values as the op chain (tested), about 0.2 ms per draft on the M5 Max. `0` restores the op chain. |
| `AX_MLX_PREFIX_LIVE_SNAPSHOT` | on | On linear-attention models (Qwen 3.5/3.8 hybrids), the in-memory prefix store keeps a clone of the live cache instead of serializing it, and stores the end-of-prompt state for exact greedy replays. A hit then skips the deserialize and the partial-block replay (25K-token replay TTFT 39 ms instead of 190-270 ms on the M5 Max). The disk mirror still serializes. `0` restores serialized snapshots. |
| `AX_MLX_PREFIX_END_STATE_ONLY` | on | On linear-attention models with live snapshots, a text-only greedy request keeps the end of an unaligned prompt as its end-of-prompt state alone: the cold prefill runs the uncached schedule instead of stopping at the last block boundary to capture a snapshot there (55 to 106 ms of first-token latency on the M5 Max with Qwen 3.8 27B), and a replay restores the end-of-prompt state or a grid rung, never that boundary. A replay that misses the end-of-prompt state recomputes from the rung below. Requests that sample or use logits processors keep the boundary snapshot, and so does a prompt that ends 1 to 7 tokens past a multiple of 32 on a host without the Neural Accelerator (M3, M4, M2), where the split is the cheaper schedule. `0` restores the boundary split for every request. See [KV cache](KV-CACHE.md#exact-replay-on-linear-attention-models). |
| `AX_MLX_FLASH_NEXT_LONG_PROMPT_WIDE_CHUNK` | on (M5+) | A Flash Next prompt of 2,048 tokens or more keeps the 2,048-token prefill chunk instead of the 512-token long-prompt clamp while the whole prompt fits the index-score workspace at that chunk (32,768 tokens). Each forward streams every routed expert stack once, about 0.2 s whatever the row count, so fewer forwards are cheaper: on the M5 Max first text of a 2,233-token prompt went from 1.60 s to 1.35 s, of a 4,443-token prompt from 3.93 s to 3.56 s and of a 31,223-token prompt from 36.9 s to 33.3 s ([measurements](performance/flash-next-prefill-schedule-2026-11-25.md)). Longer prompts, expert streaming, the two-sequence prefill split and hosts without a Neural Accelerator keep the clamp. The chunk changes how rows are batched, so `0` is a numerics-tier token (`flash_next_wide_chunk=0`). |
| `AX_MLX_MTP_VERIFY_QMM_NAX_STOCK_MIN_ROWS` | 6 | On M5 or later (macOS 26.2+) with MLX 0.32.5 or newer, verify projections of at least this many rows (up to 8) use stock NAX QMM instead of AX's verify kernels. MXFP4/MXFP8 heads 100K or wider and affine 8-bit keep AX's kernels. `0` keeps AX's kernels for every row count. Inert on other hosts and older MLX. See [the 914732419 record](performance/mlx-nax-914732419-2026-11-02.md). |
| `AX_MLX_MTP_VERIFY_QMM_NAX_PORT` | on | On M5 or later (macOS 26.2+) when the linked MLX has no `qmv_nax` (0.32.4 and older; 0.32.5 and later have it), MXFP4/MXFP8 verify projections of 6-16 rows use AX's port of MLX 914732419's `fp_qmv_nax` ([ADR-053 notice](../THIRD_PARTY_NOTICES)) after a passing load-time probe against stock QMM, and the DFlash2 window uses the NAX round cost. Affine projections keep AX's kernels. `0` turns the port off. Inert on M4 and earlier and when stock `qmv_nax` is present. |
| `AX_MLX_MTP_VERIFY_QMM_NAX_PAD` | off | With the hand-off above active, pads 3 to 5 verify rows with zero rows to the cut-over and runs stock NAX QMM. `1` opts in; it ties on code and loses 3-6% on prose. |
| `AX_MLX_NAX_VERIFY_NATIVE_SDPA` | on | On M5 or later with MLX 0.32.5 or newer, a relaxed target verify (DFlash2, relaxed MTP) runs the whole 2 to 8 row window through native SDPA (NAX `sdpa_split`) instead of per-row singleton SDPA and the f32 upcast. Exact profiles keep the fold. `0` restores the fold. |
| `AX_MLX_DFLASH2_BF16` | off | Keeps the drafter in bf16. Unset quantizes its large matrices to MXFP4 at load. |
| `AX_MLX_TREE_VERIFY` | off | Verifies a DFlash2 draft as a tree of at most four nodes (top-2 tokens at the first two draft positions) instead of one linear chain. Each root-to-leaf branch runs the canonical greedy verify on its own cache clone; the longest accepted prefix wins and a tie keeps the primary branch, so only target-greedy-accepted tokens are emitted and greedy output is identical to the linear path. `1` opts in; unset or `0` keeps the linear DFlash2 path. |
| `AX_MLX_NAX_ATTENTION` | on when M5 or later and macOS 26.2 or newer | Keeps native causal SDPA for allowlisted full-attention prefill chunks of at least 1024 tokens, so MLX can use NAX fused attention. Gemma stays on its existing mask. `0` keeps the array-mask path. The switch cannot arm NAX on M4 or older, or on macOS older than 26.2. AX does not ship the NAX kernels. See [NAX attention](#nax-attention). |
| `AX_MLX_IDLE_TICK_MS` | `0` (off) | Positive interval in milliseconds (whitespace trimmed). After the last request the model worker submits one tiny GPU copy on that cadence so macOS keeps the model's buffers wired. The tick is skipped while a request runs, under memory pressure, and after shutdown; it never changes the wired, cache, or memory limit and does not affect model output. Unset, empty, non-numeric, or `0` leaves the worker on its blocking receive. Delegated builds ignore it. |
| `AX_MLX_IDLE_TICK_MAX_S` | `900` | Seconds to keep ticking after the last request. Unset, empty, or non-numeric values keep 900; `0` is a zero window. Only bounds the keep-warm episode. |
| `AGX_RELAX_CDM_CTXSTORE_TIMEOUT` | `1` when unset (macOS) | Apple Metal driver flag that relaxes the compute-preemption context-store timeout, so pre-M5 GPUs do not end long prefill command buffers with `kIOGPUCommandBufferCallbackErrorImpactingInteractivity`. `mlx-sys` sets it once, before its first MLX call and therefore before the Metal device exists, as llama.cpp and oMLX do. Any value already in the environment, including `0`, is left untouched. The driver reads it only at device creation, so it cannot change mid-process. Scheduling only: kernels and output are unchanged. |
| `MLX_LIB_DIR` / `AX_MLX_EXPERIMENT_COMMIT` | unset | Build-time only, experiment path. `MLX_LIB_DIR` (with `MLX_INCLUDE_DIR`) is the first resolution choice for the MLX include and library directories. A dev-suffixed MLX version header is linked only when `AX_MLX_EXPERIMENT_COMMIT` names the exact full 40-hex commit embedded in that header and in the built `libmlx` provenance bytes; otherwise the build fails. Production stays on the pinned MLX release, and no bit-exactness claim applies to a dev build. |

### NAX attention

On M5 or later with macOS 26.2 or newer, the admitted MLX wheel selects
Neural Accelerator GEMM and SDPA. AX does not ship those kernels. Its policy
gate, `AX_MLX_NAX_ATTENTION`, defaults on only when that hardware and OS are
both present.

When the gate is on, allowlisted full-attention families use native
`mask="causal"` SDPA for a prefill chunk of at least 1024 tokens. The
allowlist includes `qwen3`, `qwen3_5` (Qwen 3.8 27B and Qwen 3.6 35B-A3B),
`qwen3_next`, `qwen3_vl`, Llama, Mistral, Mixtral, and GLM. Gemma,
Unlimited-OCR, Whisper, and DeepSeek stay off it. Sliding-window layers still
materialize their own masks. M3 and M4 do not arm the policy.
`AX_MLX_NAX_ATTENTION=0` restores the array-mask path on an M5 host. This
policy does not change MTP defaults or DFlash2 discovery.

### `--mlx-numerics exact|fast`

`ax-engine-server --mlx-numerics` selects a process-level numerics preset.
`exact` (the default) changes no switch. `fast` turns on
`AX_MLX_FLASH_NEXT_QSA_INDEXED_PREFILL` for Flash Next when that variable is
unset. An explicit environment value wins, including `0`, empty, and junk, so
`fast` cannot override an operator who pinned the gathered path. There is no
per-request option. The choice is logged at startup and returned as
`mlx_numerics` from `GET /v1/memory`.

Indexed QSA prefill is relaxed, not bit-exact: it attends the same selected
values, but the reduction order and the online softmax differ, so greedy text
can differ at a near-tie. On an M5 Max with 128 GB, a 39k-token Flash Next
prefill measured 57.8 s on `exact` and 42.4 s on `fast`. Prefix snapshots are
keyed by the resolved numerics tier. The shipped default omits that component,
so an `exact` process with every other numerics switch at its default still
matches keys written before the tier existed. A snapshot written with `fast`
(or with any other non-default numerics switch) misses in both the in-memory
prefix cache and the disk prefix cache when restored by a process running the
default. The disk key domain stays `ax.mlx.disk_prefix_key.v4`.

On M5 Max 128 GB with the pinned Flash Next MXFP4 pack, indexed prefill
reduced median TTFT from 9.476 s to 8.924 s at 8,192 input tokens and from
21.071 s to 19.009 s at 16,384. The greedy token sequences differed in all
four measured long-prompt pairs. Those measurements predate masked dense
prefill attention (`AX_MLX_FLASH_NEXT_QSA_MASKED_DENSE_PREFILL`) and the
tensor-unit kernel (`AX_MLX_FLASH_NEXT_QSA_INDEXED_NAX_PREFILL`), which the
`exact` preset now uses on M5 and later: masked dense below 4,096 tokens of
history and the tensor-unit kernel from there up. Both are faster than the
indexed kernel, which under `fast` serves only the chunks neither covers. On
other hosts the gathered path remains the `exact` default. [M5 measurements](../benchmarks/results/flash-next-mxfp4-qsa-prefill-m5-20261121/README.md).

Memory rule: the usable ceiling is `RAM - max(8 GiB, 10% RAM)`, so a 128 GiB
host reserves 12.8 GiB and admits about 115.2 GiB. The Metal
`recommendedMaxWorkingSetSize` is reported but never bounds the ceiling: a
measured Flash Next session ran resident above it. The wired limit does bound
GPU residency, and it is normally below the recommendation's full value; a
resident plan that prices above the wired limit is what makes macOS page
weights out, so the plan warns with the gap and the `iogpu.wired_limit_mb`
value that closes it. With the priced plan on, Auto keeps the whole pack
resident when the priced working set fits under the ceiling, streams experts
with a byte-budgeted cache when only the fixed part fits, and refuses the load
when even the fixed part does not fit.

Concurrency is part of that pricing. Per-request gated-delta-net state is
charged once per live decode sequence, so a pack can fit at one row and not at
the generic eight-row cohort. The affine 6-bit Flash Next pack prices
116.17 GiB at eight rows and 115.15 GiB at one against the same 115.20 GiB
ceiling. When the configured live-sequence count `N` does not fit but some
smaller `L` does, the plan stays resident and publishes `live_sequence_cap = L`;
the engine admits at most `L` concurrently prefill/decode requests for that
model and leaves the rest in the scheduler's queue, in arrival order. Only when
even `L = 1` does not fit does the plan fall back to the stream/refuse ladder
unchanged. The effective admission is `min(explicit --max-concurrent-requests,
L)`, and the reduction is announced once with a `configured=N admitted=L`
warning. On the standard host, the ordinary server sets a one-request limit
for the pinned MXFP4 Flash Next pack. The memory planner uses the configured
count when it fits. `GET /v1/memory` reports `memory_plan.live_sequences`
(the configured count) and `memory_plan.live_sequence_cap` (the admitted one),
so lower parallelism than requested is diagnosable without reading logs. Both
fields are `null` when the configured count fits (no cap) or when priced memory
is off (`AX_MLX_PRICED_MEMORY=0` publishes no cap and keeps the historical
0.9 wired scale). A priced cache too small to hold one
layer stack is refused rather than thrashed. The prefill-scratch term is
shape-derived from the configured chunk — residual/attention copies, gated-delta
chunk intermediates, `chunk x top_k` MoE staging, the QSA score workspace and
selected-K/V gather, and hyper-connection buffers — instead of a flat
activation copy, because a profiled 8192-token Flash Next prefill peaked about
3.5 GiB above the flat estimate.

## Benchmarking

Repo-owned MLX runtime throughput is benchmarked through the MLX
inference-stack harness, not through `ax-engine-bench` scenario/replay manifests and not through
delegated llama.cpp manifests:

```text
python3 scripts/bench_mlx_inference_stack.py \
  --model-dir /path/to/local/mlx-model \
  --prompt-tokens 256,512,2048 \
  --generation-tokens 128 \
  --ax-compare-policies
```

The canonical reference is `mlx_lm.benchmark`, and the harness now treats it as
required. A run that cannot produce the matching `mlx_lm.benchmark` baseline
fails instead of emitting AX-only numbers. `mlx-swift-lm` numbers are valid only
when they come from a named `BenchmarkHelpers` / `MLXLMCommon` generation
adapter that reads the harness-emitted random-token prompt JSON. SwiftLM
application server measurements are retired and should not be used as a
baseline for this backend.

Use `ax-engine-bench scenario`, `replay`, `matrix`, `compare`, `matrix-compare`,
and `baseline` for workload-contract evidence: route identity, determinism,
prefix reuse, trace shape, regression comparison, and trusted baseline
snapshots.

`ax-engine-bench doctor` also emits structured `performance_advice`. This advice
does not replace benchmark rows; it turns the current MLX contract into local
next steps, including that N-gram acceleration is enabled by default, batch=1 is
the supported MLX performance shape today, `mlx-swift-lm` is a baseline adapter
rather than a hybrid prefill/decode path, and model-specific quantization claims
must be checked with `--mlx-model-artifacts-dir`.

Interpretation rule:

- `bench_mlx_inference_stack.py` supports repo-owned MLX model-inference claims only
  when the required matching `mlx_lm.benchmark` baseline is present.
- `ax-engine-bench` supports workload-contract and regression claims.
- llama.cpp manifests support delegated non-MLX route-contract claims only.
- `mlx_lm_delegated` checks support delegated MLX text route-contract claims
  only; they are not repo-owned MLX throughput evidence.

## Implementation phases

### Phase 1 — mlx-sys crate

- `bindgen` over `crates/mlx-sys/native/ax_shim.h`, originally linked against Homebrew `libmlx` (the build now links the pinned MLX wheel and refuses Homebrew unless `AX_MLX_ALLOW_HOMEBREW=1`)
- Safe `MlxArray` (RAII, `Drop` calls `mlx_array_free`)
- Core ops: matmul, add, multiply, softmax, reshape, transpose, astype, take,
  slice, slice_update, zeros, as_strided, repeat_axis, concatenate, argmax
- Fast ops: rms_norm, rope, scaled_dot_product_attention, dequantize, quantized_matmul
- Transforms: eval, async_eval, enable_compile, clear_cache, set_wired_limit
- IO: load_safetensors

### Phase 2 — ax-engine-mlx crate

- Weight loader: reads `NativeTensorSpec` offsets from safetensors → `MlxArray`
- Quantized weight binding: Q4_K_M → `mlx_quantized_matmul`
- Model graph: Qwen3 dense (GQA + SwiGLU), Qwen3.5 MoE (linear attention + MoE FFN + attn_output_gate), Gemma4 (per-layer embeddings, per-layer input gating, sliding-window + full attention, KV sharing, logit softcapping, sorted SwitchGLU expert gather for large MoE prefill batches; assistant-MTP multi-depth draft via `Gemma4AssistantDraftSession` with once-per-attempt frozen shared target K/V, `rope_dynamic` Q offset, + confidence gates; `AX_MLX_GEMMA4_ASSISTANT_COMPILE` still opt-in pending pure-graph MlxClosure + A/B)
- Chunked KV cache with slice_update growth and O(1) n-gram branch rollback
- N-gram acceleration with EMA gating
- Chunked prefill loop
- `MlxRunner` implementing `ExecutionRunner`

### Phase 3 — integration

- Both crates in workspace
- `SelectedBackend::Mlx` variant in `ax-engine-sdk`
- `SelectedBackend::MlxLmDelegated` for explicit upstream `mlx-lm` text
  compatibility through `mlx_lm.server`
- `--mlx` flag in `ax-engine-server`
- `--disable-ngram-acceleration` flag for direct comparison benchmarks
- Python binding: `mlx=True` routes to the repo-owned MLX runtime

### Phase 4 — future

- Prompt-prefix reuse (LRU cache for shared prefixes across requests)
- Sliding-window cache layouts (per-layer KV-cache quantization is shipped;
  see "KV-cache quantization" above)
- Custom Metal kernel integration (after profiling confirms a hot-path target)
- Multi-item batch execution with shared K/V primitives
- Expand model coverage to additional dense and MoE architectures

## MLX Stream / Thread Ownership Contract (I-3)

`mlx_stream` is the FFI handle for an MLX GPU compute stream. Upstream MLX
0.31 treats GPU streams as **thread-local** in two distinct
ways that AX Engine call sites must respect:

1. **One default stream per device per OS thread.**
   `mlx_default_gpu_stream_new` lazily creates the calling thread's
   default; another thread calling the same function gets its own,
   separate default. Two threads never share the same default by
   construction.

2. **Stream-index registration is thread-local at creation time.**
   `mlx_stream_new_device` registers the Metal command encoder for the
   stream index on the thread that called it. Passing the resulting
   handle to another thread and calling `mlx_set_default_stream` there
   does *not* register that index's encoder on the new thread.
   Subsequent MLX ops on the new thread fall back to that thread's own
   default — silently bypassing the dedicated stream's ordering
   guarantees.

`MlxStream` in `crates/mlx-sys/src/stream.rs` declares `Send + Sync`. The
type-level claim is correct in the narrow sense that the Rust struct is a
non-thread-affine pointer pair; **the thread affinity lives inside MLX,
not inside this struct.** Call sites that send a stream across threads are
responsible for ensuring the receiving thread has registered an encoder
for that stream's index.

### What `&MlxStream` does NOT promise across threads

- `set_as_default()` on thread B does not make a stream created on
  thread A use thread B's command encoder. Ops dispatched on thread B
  go through thread B's default.
- `mlx_eval`, `mlx_clear_cache`, and host buffer reads (`array.data()`
  and similar) do not take an explicit stream argument; they inherit the
  calling thread's current default. Mixing these calls across threads
  without explicit per-thread stream pinning produces undefined ordering
  relative to in-flight evaluation.

### Audit and probe coverage

- Module docs in `crates/mlx-sys/src/stream.rs` describe the contract
  inline so readers reaching the FFI boundary see the constraint before
  using `MlxStream`.
- A regression probe in `crates/mlx-sys/src/stream.rs` (test
  `cached_default_stream_wrappers_are_thread_local`) spawns a worker
  thread and asserts the default stream wrapper differs across OS threads,
  verifying the one-default-per-thread property holds against the live MLX
  runtime. The probe is self-contained and runs without an MLX model.
- **Call-site inventory.** The only runtime owner of a non-default stream
  is `MlxRunner`. It constructs exactly one stream at
  `crates/ax-engine-mlx/src/runner/mod.rs` (`MlxStream::new_gpu()` followed by
  `set_as_default()`) on the thread that builds the runner, stores it as a
  liveness-only `_stream` field, and never re-dispatches or sends it across
  threads. The server passes `EngineSessionConfig` into
  `NativeGenerationService`; the named generation worker constructs, executes,
  and drops the `EngineSession` on that same OS thread. Replacement-model cache
  clearing runs there before session construction. A service regression test
  asserts that construction and command execution observe the same thread ID.
  The only other spawned threads in `ax-engine-mlx` perform disk-prefix-cache
  I/O (`disk_prefix_cache.rs`). The handle therefore never legitimately crosses
  a thread at runtime today.
- **`!Send` blast radius.** With a single owner and a single construction
  site, a future `!Send`/owner-token migration touches just that one field
  and constructor. The cost is in re-proving the single-threaded execution
  assumption at the type level, not in chasing scattered call sites.

### Why no type-level migration yet

ADR-007 defers a `!Send` wrapper or owner-token migration to a follow-up
ADR. The current contract is documented and probed; a stricter type
model would close the gap structurally but at the cost of a workspace-
wide refactor. The audit captures the cost so a future ADR can argue
the tradeoff on AX-specific evidence rather than upstream comments.

## File map

```text
crates/mlx-sys/
  Cargo.toml
  build.rs
  src/lib.rs, array.rs, stream.rs, ops.rs, fast.rs, transforms.rs, io.rs, metal.rs

crates/ax-engine-mlx/
  Cargo.toml
  src/lib.rs, weights.rs, model.rs, kv_cache.rs, generate.rs, ngram_accel.rs, runner.rs

docs/MLX-BACKEND.md  (this file)
```

### DFlash2 artifact selection

Starting with 9.0.0, the pinned 27B AXQ MXFP4 pack prefers
[AX Tendem](mtp/tendem.md) in the local hub cache. The pinned snapshot of
`AutomatosX/AX-Qwen3.8-27B-Tendem-DFlash2` is
`b5e582a9f6ed344f71398deb2aa2a9bd6bc709e4`. The engine checks all cache roots for
this revision before searching for the public drafter. An explicit directory
takes precedence, followed by the pack's bundled `dflash2/` checkpoint.
A digest mismatch on the selected snapshot disables drafting for that session.

The baseline drafters are selected by the pack's source model: `z-lab/Qwen3.8-27B-DFlash2` at revision
`50307d4c4cde6860d4eee73e2547cd786fe8e8a4` for `Qwen/Qwen3.8-27B`, and
`incoai/Qwen3.6-35B-A3B-DFlash2` at revision
`51ef7b6923ad6c14cb1bb41c37a9041446496ab6` for `Qwen/Qwen3.6-35B-A3B`. Each
is verified against its pinned configuration and weights SHA-256 digests. Cache directory modification times do not select
a drafter. Bundled automatic discovery requires the same content pin. An explicit
drafter directory remains an operator override; its actual digests and precision
are reported in `drafter_identity`. A missing or mismatched automatic artifact
leaves DFlash2 unavailable. This artifact binding does not change MTP defaults
or constitute model/SKU qualification.
