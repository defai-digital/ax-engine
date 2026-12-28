# Roadmap

Qwen 3.8 27B and Flash Next target **MLX AXQ MXFP4 / MXFP8 with MTP**, and
Flash Next also supports **affine 6-bit MTP** as the quality/size balance point
(ADR-050). The 27B MXFP8 pack is a catalog Candidate. Flash Next MXFP8
admission is pending. Historical receipts apply to their recorded format.
See [format policy](QWEN38-FORMAT-POLICY.md).

The current development line is **8.3.0**. It carries forward the v7 serving
baseline, including:

- disk-backed L2 prefix cache
- MLA warm-extend correctness (default-on snapshot restore; kill switch
  `AX_DISABLE_MLA_PREFIX_RESTORE`)
- per-request MLA dual-path prefill chunks for GLM-4.7-Flash (large cold /
  block-aligned warm-extend) without losing warm-extend snapshot equivalence

Active plan for remaining KV weak surfaces (MLA cold throughput recovery,
fair multi-prefill progress, FA physical block-pool scaffold):
[`docs/designs/kv-weak-surfaces-2026-07-14.md`](designs/kv-weak-surfaces-2026-07-14.md).

The root README summarizes the current product shape; this page carries active
serving direction and evidence gates.

## AX Engine 9.0.0

Our goal is to bring most user-facing capabilities of AX Engine for SGLang
to Apple silicon. The primary tuning machine is **Mac Mini M5 Pro 64G RAM**.
M5 and later GPUs receive official support. Earlier M-series Macs can continue
in compatibility mode after a dismissible optimization notice.

1. Tune **Qwen 3.8 27B AXQ MXFP4 with AX Tendem** first. The target
   verifies proposals from the published Tendem checkpoint on MLX.
2. Keep **DFlash2 MLX** as the secondary route. Compare the public drafter
   on the same target, prompts, verification width and memory budget.
   [Checkpoint selection and controls](mtp/tendem.md)

| Capability in AX Engine for SGLang | MLX work for 9.0 | Acceptance check |
|---|---|---|
| Automatic model pairing and launch inspection | Prefer the pinned Tendem snapshot on the primary AXQ pack. Expose the selected checkpoint, precision and reason for fallback before loading weights. | Explicit overrides, absent snapshots, corrupt weights and mismatched targets each have a tested outcome. |
| Single and batched speculative verification | Exercise chains, trees and mixed request sizes against the same direct baseline. Tune verification width and batch policy on M5. | Compare greedy tokens, stop boundaries and cache rollback for each lane, both alone and grouped. |
| Route selection and recovery | Measure when to switch between drafting, MTP and direct decoding. Preserve per-request controls and cancellation. | Check route counters, TTFT, decode rate, peak memory and recovery after rejection or cancellation. |
| Operator diagnostics and repeatable benchmarks | Use the shared speculation contract and matched serving workloads. | Record the model and drafter digests, actual route, runtime and reproducible comparisons for each supported profile. |

The GPU backend stays MLX and Metal. Each profile needs its own correctness
and performance evidence before promotion. Flash Next has a separate
128 GB resident qualification profile.

## Serving Runtime Tracks

The next optimization tracks are:

| Track | Direction |
|---|---|
| KV cache memory layout | Paged or block-aligned KV storage, better per-layer locality, fewer KV copies or transposes, and cache reuse between speculative draft and target verification paths |
| Apple unified memory advantage | Zero-copy weight mapping, memory-mapped quantized weights, direct Metal buffer reuse, fewer temporary tensor materializations, and persistent request buffers to improve cold start, TTFT, and memory pressure |
| MoE expert locality optimization | Expert-weight cache scheduling, token grouping by expert, lower dispatch overhead, likely-expert prefetching, router/dispatch fusion, and top-k routing memory-pattern tuning |
| Speculative decoding software tuning | Adaptive n-gram length, dynamic draft windows, acceptance-rate prediction, fallback thresholds, prompt-pattern-aware speculation, and better cache sharing between draft and verify paths |
| Kernel fusion and quantization path | Fused RMSNorm/matmul, attention projection fusion, fused dequant/matmul, group-wise quantization kernels, Apple AMX/Metal mixed paths, and prepacked weight layouts |

## Serving Hardening Gates

A major version is a product claim, not a counter. The v7.0.0 release review
on 2026-08-15 kept exact-SHA CI as a publication gate and explicitly descoped
the remaining items below from binary publication. They remain claim-promotion
gates on the 8.x line: publishing a binary does not promote the documented
experimental, candidate, or non-production surfaces until their evidence lands.

| Area | Status | Gate |
|---|---|---|
| CI | Required at publish | `main` green, including the scripts/bench smoke gates |
| Multi-model | Ongoing claim gate | A CI or QA gate loads two real MLX models via `POST /v1/model/load` and serves both concurrently (today all co-residency tests use mock or delegated backends) |
| Multi-model | Implementation complete; real-model evidence pending | Unload/idle eviction retires workers and removes their compiled caches without a hidden parked-model cache. Repeated real-model load/unload still needs memory-footprint and sibling-latency soak evidence; see [Memory usage](MEMORY-USAGE.md). |
| Multi-model | Ongoing claim gate | Soak/SLO matrix from `designs/multimodel-execution-priorities-2026-07-23.md` "Next phases": p95/p99 stream gaps, load/unload churn, memory-pressure behavior |
| Multimodal | Ongoing claim gate | Numeric parity fixtures and at least one published benchmark for a P0 VLM family (Qwen3-VL or Qwen 3.6), beyond the existing Gemma 4 unified coverage |
| Multimodal | Ongoing claim gate | Multimodal prefix reuse (`AX_MLX_MULTIMODAL_PREFIX_REUSE`) promoted via fixtures or descoped; serving docs match actual wiring |
| AXQuant | Ongoing claim gate | Per-layer KV-cache quantization engages on the batched serving path (Gate 2 writeback wired into the runner) or is documented as single-sequence-only |
| AXQuant | Ongoing claim gate | KV-cache quantization has runtime telemetry and a generation-quality gate on a real artifact (current evidence is synthetic-tensor error bounds only) |
| AXQuant | Ongoing claim gate | AXQuant metadata integrity is verified at model load, or doctor-only verification is recorded as the explicit contract; MTP sidecar gains provenance parity with the vision sidecar |
| Primary pack | Ongoing claim gate | New Qwen 3.8 27B AXQ (`qwen3.8-27b:axq`) qualification runs on Mac Mini M5 Pro 64G RAM. The [certification record](model-certifications/qwen3.8-27b-axq.md) retains the prior Mac mini M4 Pro 64 GB evidence. Status remains Candidate with MTP Tier 2 pending. |
| AXQuant | Ongoing claim gate | The pinned Qwen 3.6 27B AXQ 6-bit **secondary** candidate clears the [checkpoint certification record](model-certifications/qwen3.6-27b-axq.md); architecture-prior evidence alone cannot promote it |
| Flash Next | Candidate | Qwen 3.8 Flash Next MXFP4 MTP (`qwen4_exp`, `qwen3.8-flash-next:axq`, ADR-049). Second SKU. Qualification and certification standard: MacBook Pro M5 Max 128 GB, single-stream resident (one request at a time, MTP off, contexts up to 32k). MXFP4 MTP target. The signed v7.9.0 release passed the direct-default gates on this standard. AX certification record: Candidate. Model MTP remains an experimental opt-in; MTP Tier 2 is pending. Record: [qwen3.8-flash-next.md](model-certifications/qwen3.8-flash-next.md) |
| Performance | Ongoing claim gate | The cross-family MTP prefill regression and the steady-state eval-wall drift are resolved or explicitly accepted in `PERFORMANCE-RESULTS.md` |
| Positioning | Ongoing claim gate | The `docs/SERVER.md` "not yet a production server surface" caveat can be removed honestly |

## Evidence Gates

Roadmap items become public support claims only after the matching evidence is
checked in and labeled with the right runtime path.

| Claim area | Expected evidence |
|---|---|
| Repo-owned MLX throughput | MLX inference-stack artifacts with matching `mlx_lm.benchmark` rows, prompt-token provenance, AX decode-policy labels, and route identity |
| Long-context behavior | Separate long-context artifacts for cold prefill, decode at depth, startup, concurrency, and prefix reuse |
| Serving behavior | `ax.serving_benchmark.v1` artifacts with TTFT, TPOT, E2E latency, queue delay, throughput, category summaries, and SLO goodput |
| Delegated compatibility | Explicit `mlx_lm_delegated` or `llama_cpp` route-contract artifacts, not AX-owned MLX throughput claims |

See [`BENCHMARKS.md`](BENCHMARKS.md),
[`PERFORMANCE-RESULTS.md`](PERFORMANCE-RESULTS.md),
[`PERFORMANCE.md`](PERFORMANCE.md), and
[`SERVING-BENCHMARKS.md`](SERVING-BENCHMARKS.md) for the benchmark contracts.
