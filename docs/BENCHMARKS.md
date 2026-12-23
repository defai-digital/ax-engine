# Benchmarks

Benchmark methodology and setup reference: which tools to run, how tests are
configured, what artifacts are produced, and how AX classifies evidence across
repo-owned MLX, delegated `mlx_lm`, delegated llama.cpp, serving, and
workload-contract paths.

| Need | Read |
| --- | --- |
| Claim boundaries | [Performance Docs Map](performance/README.md) |
| Published tables and charts | [Performance Results](PERFORMANCE-RESULTS.md) |
| Interpretation | [Performance](PERFORMANCE.md) |
| Workload-contract design | [Benchmark Design](BENCH-DESIGN.md) |
| Tiel / Cyber-Tiel vs MTPLX, M5 Max, M4 Pro, M2 Ultra and M3 Ultra | [Matched resident native API contract](../benchmarks/results/inference/tiel-mxfp4-mtp/2026-09-20-peer/README.md) |

The root `README.md` keeps **headline** takeaways only: single-client serving
vs peer MLX serving engine, multi-model S1, MTP peer decode, and same-package MTP acceleration.
Full session-mode tables and charts live in
[Performance Results](PERFORMANCE-RESULTS.md). Direct box plots, embedding
ingest scale, DiffusionGemma, and archives stay in docs (linked from the
README). The public snapshot is a provenance-tracked composite, not one
same-session run: serving peer rows, S1 multi-model, `mlx_lm` reference rows,
AX direct overlays, AX 6-bit MTP package rows,
Qwen3.6 peer MTP rows, and embedding ingest-scale rows are each labeled by
session mode and host. Older result sets, including n-gram overlay runs and
historical llama.cpp Metal sweeps, remain
diagnostic history and should not be described as the current public results
table unless that page is rolled back to those artifacts.

A result is useful only when the workload, runtime route, reference engine,
host, model, sampling policy, and artifact schema are explicit.

## Model Source Policy

Repo-owned MLX benchmark and download paths use Hugging Face `mlx-community/*`
repos and resolve them through the local Hugging Face hub snapshot cache
(`~/.cache/huggingface/hub/models--mlx-community--.../snapshots/<revision>`).
Shape-compatible GGUF baseline rows use Hugging Face `unsloth/*` repos and the
same hub snapshot layout. Do not add new GGUF benchmark inventory rows from
`bartowski/*`, `ggml-org/*`, or ad-hoc local model directories.

For llama.cpp Metal baseline rows, prefer standard root-level Unsloth K-quants
(`Q4_K_M`, `Q6_K`, `Q8_0`). Use Unsloth Dynamic `UD-*` files only when
the manifest explicitly says that Unsloth does not publish a standard
root-level K-quant for that model. Historical artifacts keep their recorded
provenance until the benchmark is rerun; do not rewrite old result JSON or
charts to imply a different model source.

## Which Tool To Use

| Question | Use | Evidence produced |
|---|---|---|
| How fast is the repo-owned MLX runtime against upstream MLX? | `scripts/bench_mlx_inference_stack.py` | Required `mlx_lm.benchmark` primary baseline rows, AX direct and n-gram acceleration rows, optional `mlx-swift-lm` secondary baseline adapter rows, canonical prompt-token artifacts, and ratio-to-baseline fields |
| Did a checked-in workload still pass route, correctness, determinism, replay, or regression gates? | `ax-engine-bench` | Workload-contract artifacts under `benchmarks/results` |
| How does AX behave as an online serving endpoint over a prompt mix? | `scripts/bench_ax_serving.py` | `ax.serving_benchmark.v1` artifacts with client-observed TTFT, TPOT, streaming step intervals, E2E latency, queue delay, throughput, category summaries, and SLO goodput |
| Which peer servers complete the pinned Qwen 3.8 MXFP4 workloads on M5 Max? | [M5 peer comparison](../benchmarks/results/qwen38-m5-peer-20261125/README.md) | One active raw HTTP completion at a time, visible output throughput, first-text latency and a recorded failure reason for each zero |
| Is the local host ready for repo-owned MLX benchmarking? | `ax-engine-bench doctor` | Human or JSON readiness report |
| Does the non-MLX delegated route still behave correctly? | llama.cpp manifests through `ax-engine-bench` | Delegated route-contract evidence only |
| Does upstream `mlx-lm` delegated text compatibility still behave correctly? | Explicit `mlx_lm_delegated` checks through SDK/server/CLI surfaces | Delegated route-contract evidence only |
| Which AX runtime path is best for a product endpoint on this host? | `scripts/bench_ax_engine_three_modes.py` against already-running AX servers | End-to-end AX API latency by mode; not raw model throughput |
| How does AX MTP perform on the recommended local-agent targets and against 4-bit peer comparisons? | Prepare models with `ax-engine download-mtp`; run the MTP harness in `mtp` mode only | MTP-only artifact with per-model decode tok/s, prefill tok/s, TTFT, MTP accept rate, quantization lane, and model/package provenance |
| What are the prefill rates and TTFT across MTP engines? | `scripts/bench_mtp_prefill_ttft_report.py --result-dir <fair-output-dir>` | `ax.mtp_prefill_ttft_report.v1` artifact with per-engine prefill tok/s and TTFT ms; generates `prefill-tok-s.svg`, `ttft-ms.svg`, and `prefill-ttft-report.md` |
| Did cold first-text latency regress at any prompt length? | `scripts/check_first_text_by_length.py measure` against a running server, then `compare --baseline` | `ax.first_text_by_length.v1` documents; [Flash Next M5 Max baseline](../benchmarks/results/flash-next-first-text-by-length-m5-20261125/README.md) |
| How does Gemma 4 12B handle image/audio/video inputs? | `scripts/bench_gemma4_multimodal.py` plus `scripts/check_gemma4_multimodal_benchmark_artifact.py` | `ax.gemma4_multimodal_benchmark.v1` artifacts with native runtime prefill, OpenAI chat E2E latency, modality coverage, and fail-closed llama.cpp peer rows |

Do not merge these rows into one unlabeled throughput table. Repo-owned
model-inference claims come from the MLX inference stack, and every such claim
must include a matching `mlx_lm.benchmark` baseline for the same random-token
prompt/decode shape, with prompt-token provenance recorded in the artifact.
`ax-engine-bench` owns workload contracts. llama.cpp manifests and
`mlx_lm_delegated` checks validate delegation behavior, not repo-owned MLX runtime
speed.

## Refreshing the README Benchmark Set

Run README refresh campaigns serially on one admitted Apple Silicon host.
Keep the default load/CPU gates, AC-power check, cooldowns, clean tracked
checkouts, and exact model snapshots. Use the benchmark virtual environment's
interpreter so the recorded MLX and peer-package versions are the versions that
actually ran.

Refresh the upstream `mlx-lm` reference first, then run AX direct against the
same resolved model snapshots:

```bash
RUN_DATE=2026-08-07
MLX_LM_VERSION=0.31.3
AX_VERSION=6.13.3
REFERENCE_ROOT=benchmarks/results/inference/mlx-lm-reference/${RUN_DATE}-mlx-lm-${MLX_LM_VERSION}-m5max
AX_ROOT=benchmarks/results/inference/ax-direct/${RUN_DATE}-v${AX_VERSION}-m5max-ax-direct-only

.venv/bin/python scripts/bench_ax_only_sweep.py \
  --output-root "$REFERENCE_ROOT" \
  --mlx-lm-reference-only

cargo build --release -p ax-engine-server

.venv/bin/python scripts/bench_ax_only_sweep.py \
  --output-root "$AX_ROOT" \
  --model-snapshot-reference-root "$REFERENCE_ROOT" \
  --ax-direct-only
```

These are separate dated snapshots, not a paired engine delta. The results
page must say so explicitly and point its `readme-mlx-lm-direct-snapshot` and
`readme-ax-direct-snapshot` markers at the two complete publication matrices.
Do not add llama.cpp rows to the current direct snapshot, tables, or charts.
Historical llama.cpp Metal artifacts remain under
`benchmarks/results/inference/llama-cpp-metal/` and can still be reproduced
with `scripts/bench_llama_cpp_metal_sweep.py` if an archive table needs a
refresh.

Refresh exact same-package MTP and the cross-engine Qwen3.6 peer campaign as
separate sessions:

```bash
MTP_EXACT_ROOT=benchmarks/results/speculative/mtp-6bit/2026-08-06-v6.13.1-m5max-supported-mtp-ax-only
MTP_PEER_ROOT=benchmarks/results/mtp-qwen36-matrix/2026-08-07-peer-comparison-apples-to-apples-refresh

.venv/bin/python scripts/bench_mtp_6bit_ax_refresh.py \
  --output-dir "$MTP_EXACT_ROOT"

.venv/bin/python scripts/bench_qwen36_mtp_matrix.py \
  --output-dir "$MTP_PEER_ROOT" \
  --benchmark-contract apples-to-apples \
  --execute
```

For sustained embedding claims, run same-session paired matrices. Qwen uses
`mlx_lm` with last-token pooling; EmbeddingGemma uses `mlx-embeddings` with
mean pooling:

```bash
RUN_DATE=2026-08-07

.venv/bin/python scripts/bench_embedding_ingest_scale.py \
  --model qwen3-embedding-0.6b-8bit=/path/to/qwen-0.6b-snapshot \
  --model qwen3-embedding-4b-4bit-dwq=/path/to/qwen-4b-snapshot \
  --model qwen3-embedding-8b-4bit-dwq=/path/to/qwen-8b-snapshot \
  --batch-sizes 8,32,64 \
  --chunk-tokens 256,512 \
  --total-chunks 512 \
  --warmup 2 \
  --trials 5 \
  --cooldown 15 \
  --output-dir benchmarks/results/embedding/embedding-scale/${RUN_DATE}-qwen-paired

.venv/bin/python scripts/bench_embedding_ingest_scale.py \
  --reference mlx_embeddings \
  --pooling mean \
  --model embeddinggemma-300m-8bit=/path/to/embeddinggemma-snapshot \
  --batch-sizes 8,32,64 \
  --chunk-tokens 256,512 \
  --total-chunks 512 \
  --warmup 2 \
  --trials 5 \
  --cooldown 15 \
  --output-dir benchmarks/results/embedding/embedding-scale/${RUN_DATE}-embeddinggemma-paired
```

Validate each timestamped embedding artifact with
`scripts/check_embedding_publish_gate.py` using
`--claim paired_delta --require-clean-tree`. Refresh the dense batched-decode
ceiling with:

```bash
RUN_DATE=2026-08-07

.venv/bin/python scripts/bench_batched_decode_ceiling.py \
  /path/to/Llama-3.1-8B-Instruct-4bit-snapshot \
  --output-dir benchmarks/results/inference/mlx-inference/${RUN_DATE}-batched-decode-ceiling-m5max-v6.13.5
```

The wrapper exits nonzero unless every batch/policy/repetition cell is unique,
its throughput fields are internally consistent, the stored summary exactly
recomputes from the raw trials, full-cohort greedy hashes agree, and the clean
build plus host-condition gates pass.

The current checked-in result is
`benchmarks/results/inference/mlx-inference/2026-08-07-batched-decode-ceiling-m5max-v6.13.5/`.

The single-client and S1 serving campaigns have additional process-order,
cache-isolation, and availability gates described in the next section. After
all artifacts are imported, regenerate charts and run the fail-closed checks:

```bash
MTP_PEER_ROOT=benchmarks/results/mtp-qwen36-matrix/2026-08-07-peer-comparison-apples-to-apples-refresh

.venv/bin/python scripts/render_qwen36_mtp_bandwidth_diagnostic.py \
  --summary "$MTP_PEER_ROOT/summary.json" \
  --json-output "$MTP_PEER_ROOT/bandwidth_diagnostic.json"
.venv/bin/python scripts/render_readme_performance_charts.py
.venv/bin/python scripts/check_readme_performance_artifacts.py
bash scripts/check-scripts.sh
```

## Online Serving Benchmark

Use the serving harness when the question is market-style endpoint behavior
over different question types, short and long prompts, concurrency, request
arrival rate, and latency percentiles:

```text
python3 scripts/bench_ax_serving.py \
  --base-url http://127.0.0.1:31418 \
  --model-id qwen3_dense \
  --corpus benchmarks/corpora/serving/smoke.jsonl \
  --input-kind tokens \
  --requests 12 \
  --warmup-requests 2 \
  --concurrency 2 \
  --slo-ttft-ms 2000 \
  --slo-tpot-ms 100 \
  --slo-e2e-ms 15000 \
  --output benchmarks/results/serving/$(date +%F)-qwen3-dense-smoke.json
```

Saved artifacts use schema `ax.serving_benchmark.v1`. They report
client-observed streaming TTFT, client TPOT, streaming step intervals, E2E
latency, queue delay, request throughput, output-token throughput, prompt
category summaries, and SLO goodput. `arrival_to_first_token_ms` and
`arrival_to_completion_ms` include any client wait after the scheduled
arrival. `max_stream_gap_per_request_ms` counts each measured stream with
at least two token-bearing events once. Use `--request-rate-rps` for
fixed-rate arrivals or `--corpus-arrivals` for a recorded timeline.
Without either option, the harness runs closed-loop concurrency.

The checked-in smoke corpus at `benchmarks/corpora/serving/smoke.jsonl` is a
harness validation corpus, not a production claim. Public serving claims should
use a larger corpus with a published prompt-mix table. See
[SERVING-BENCHMARKS.md](SERVING-BENCHMARKS.md) for the full contract and rollout plan.

### Single-client peer serving

Use `scripts/bench_single_client_mlx_serving.py` when the question is
single-client streaming chat performance against the pinned peer server. This
session is narrower than `bench_ax_serving.py`: it fixes four Qwen3.6
checkpoints, two prompt targets, one client, 256 completion tokens, and three
repetitions.

Publication requirements:

- launch a fresh server for every engine/model/repetition and balance
  engine-first order;
- send identical deterministic prompt text and seed to both engines;
- require authoritative streamed token usage, `[DONE]`, non-empty emitted
  content, and the full fixed-length completion;
- measure TTFT from request dispatch, not response-header receipt;
- retain per-process logs on the benchmark host and record the process audit,
  binary, model-snapshot, runner Git/blob, power, load, and thermal provenance;
- exclude machine serial numbers and hardware UUIDs from artifacts;
- keep effective prefill/TTFT separate from raw kernel-prefill claims.

The peer-specific invocation and pinned target revision live in
[the scripts guide](../scripts/README.md#benchmarking-rule). Current results
and full claim boundaries are in
[Performance Results](PERFORMANCE-RESULTS.md#session-mode-single-client-serving-ax-vs-peer-mlx).

### Multi-model S1 peer campaign

S1 compares one AX process co-serving Qwen3.5-9B and Gemma 4 12B against the
peer's one-process-per-model topology. Run at least three cache-isolated
repetitions with alternating target order and summarize with
`scripts/summarize_qwen_gemma_flip_campaign.py` plus the checked-in gate
manifest.

A publishable decision must pass the exact comparison contract, throughput
ratio, TTFT p95 ratio, interactive stream-gap ratio, absolute stream-gap, and
availability gates. Keep S1 separate from single-client rows: its 13.8k-token
Gemma replay intentionally measures AX exact-prefix restore in a multi-model
schedule.

## MTP Matrix

Use the MTP benchmark when the question is how Qwen3.6 MTP throughput,
prefill, TTFT, and acceptance behave across AX Engine and comparable peer MTP
lanes. The current benchmark design is intentionally Qwen-only: Qwen3.6 27B and
Qwen3.6 35B-A3B, each at 4-bit and 6-bit.

| Target | AX preparation / source | Benchmark mode |
|---|---|---|
| `qwen3.6-27b-4bit` | prepared Qwen fused sidecar | MTP |
| `qwen3.6-27b-6bit` | `ax-engine download-mtp qwen3.6-27b-6bit` | MTP |
| `qwen3.6-35b-a3b-4bit` | prepared Qwen fused sidecar | MTP |
| `qwen3.6-35b-a3b` | `ax-engine download-mtp qwen3.6-35b-a3b` | MTP |

Rules for the current matrix:

- Use MTP mode for all promoted runtime rows.
- For AX Qwen linear-attention rows, explicitly select the validated exact
  verifier profile with `--ax-qwen-linear-mtp-exact`. This profile preserves
  the invariant projection/reduction contract and enables the recurrent-state
  checkpoint; it does not enable optimistic acceptance. Current matrix runners
  add the flag and reject an AX artifact that does not record it. Production
  serving auto-selects the same profile per eligible Qwen3.5/Qwen3.6 model;
  benchmark publication keeps the explicit flag so provenance remains
  unambiguous.
- Report decode tok/s, prefill tok/s, TTFT ms, and MTP accept rate for every
  supported lane.
- Keep the default host-condition gates enabled. The matrix waits for an
  eligible load/CPU boundary before and after every peer lane, records both
  snapshots, and rejects artifacts with missing or relaxed gates.
- Run MTPLX from an explicit source checkout. Its artifact records that
  checkout's commit and tracked-file state, not the AX harness working tree.
- Include peer lanes only when the reference project has a matching Qwen3.6 MTP
  runner/artifact. Unsupported lanes stay in the plan with their support reason.
- Do not run, render, or promote `mtp-ngram` rows.
- Do not include Qwen3-Coder-Next, 5-bit, 8-bit, FFN-only, GGUF, Gemma, or GLM
  variants in the current MTP benchmark matrix.
- Direct rows are not cross-model speed evidence.

Plan the matrix without running inference:

```bash
python3 scripts/bench_qwen36_mtp_matrix.py
```

Run the supported lanes:

```bash
python3 scripts/bench_qwen36_mtp_matrix.py --execute
```

The runner writes `plan.json`, `plan.md`, and, after execution,
`summary.json` / `summary.md` under `benchmarks/results/mtp-qwen36-matrix/`.
Unsupported Rapid-MLX and oMLX Qwen3.6 MTP lanes remain listed in `plan.md`
with the current support reason instead of silently disappearing.

Run the complete same-package 6-bit AX direct/MTP matrix with:

```bash
python3 scripts/bench_mtp_6bit_ax_refresh.py \
  --output-dir benchmarks/results/speculative/mtp-6bit/<run-dir>
```

That runner covers Qwen 3.6 27B/35B-A3B and Gemma 4 12B/26B/31B across
`flappy`, `long_code`, and `python_modules_long`. It selects the exact Qwen
profile only for Qwen MTP rows, keeps Gemma assistant-MTP on its own contract,
and fails README rendering unless all 15 direct/MTP pairs pass the exactness,
coverage, no-fallback, no-ngram, warmup, repetition, and clean-build gates.

To generate prefill rate and TTFT tables and charts from an older fair
benchmark output directory:

```bash
python3 scripts/bench_mtp_prefill_ttft_report.py \
  --result-dir benchmarks/results/speculative/mtp-6bit/<run-dir>
```

This reads the existing per-engine artifact JSON files (no new inference required) and
emits `prefill-ttft-report.md`, `prefill-tok-s.svg`, `ttft-ms.svg`, and
per-model charts into the same directory, using schema
`ax.mtp_prefill_ttft_report.v1`.

**Measurement provenance**: MTPLX and AX Engine prefill rates and TTFT values are
runner-level measurements of pure GPU compute time (`prompt_eval_time_s` for MTPLX,
`ttft_source: ax_engine_runner_prefill_time` for AX).

Do not merge these rows with `bench_mlx_inference_stack.py` MLX throughput
tables. The MTP benchmark uses real prompt suites, not the `mlx_lm.benchmark`
random-token contract. It is MTP evidence, not a repo-owned MLX throughput
claim.

## AX Runtime-Mode Comparison

Use the three-mode harness when the question is product-path latency through AX
surfaces, for example comparing repo-owned MLX default, repo-owned MLX with
n-gram acceleration disabled, and `mlx_lm_delegated`.

Start each server mode separately, then run:

```text
python3 scripts/bench_ax_engine_three_modes.py \
  --model-id qwen3_dense \
  --prompt "Reply with just: ready." \
  --tokens-file /path/to/chat-template-token-ids.json \
  --max-output-tokens 32 \
  --mode preview_default,http://127.0.0.1:19091,tokens \
  --mode preview_direct,http://127.0.0.1:19092,tokens \
  --mode mlx_lm_delegated,http://127.0.0.1:19093,text \
  --output benchmarks/results/runtime-modes/$(date +%F)-qwen3-4b.json
```

This harness records warmup/measured observations, median wall time, p25/p75,
HTTP status, finish reason, and output token count. Its output is suitable for
product latency decisions, but it must be labeled as
`end_to_end_ax_generate_api_latency`. Keep it separate from
`bench_mlx_inference_stack.py`, which is the repo-owned MLX throughput evidence
path.

## MLX Model-Inference Comparison

### MLX runtime admission

Both AX Engine's native route and the `mlx_lm` reference run on the machine's
installed MLX, and both sides of every comparison must resolve the same MLX
build. The published v6.9.0 rows were measured on **MLX 0.31.2**; the affected
Homebrew 0.32.0 bottle and source builds targeting macOS below 26.2 omit the
M5 neural-accelerator GEMM path. The historical PyPI MLX 0.32.0 wheel was not
affected by that packaging defect and passed at 56.3 TFLOP/s. The current repo
pin is PyPI **MLX 0.33.0**; see the
[MLX 0.33.0 admission record](performance/mlx-0.33.0-admission-2026-12-23.md).
Its correctness probes and benchmark-host qmm measurements are runtime
admission evidence, not model throughput or SKU qualification. Historical
0.32.5, 0.32.4 and 0.32.3 comparisons retain their original runtime identity in
the [0.32.5 record](performance/mlx-0.32.5-admission-2026-12-03.md), the
[0.32.4 record](performance/mlx-0.32.4-admission-2026-10-16.md) and the
[0.32.3 record](performance/mlx-0.32.3-admission-2026-10-03.md).
The historical 0.32.2 factory admission measured 16.12 TFLOP/s on M2 Ultra
on 2026-08-29.
The 56 TFLOP/s expectation below is specific to M5 Max; do not use it as an M2
Ultra gate.
Never mix prefill or TTFT rows across different resolved `libmlx` builds, even
if their package version matches.

Minimal check before benchmarking after any MLX upgrade (expects roughly
56 TFLOP/s on an M5 Max at these shapes; ~15 TFLOP/s means the fast GEMM path
is gone):

```python
import time, mlx.core as mx
def bench(fn, n=30):
    for _ in range(5): mx.eval(fn())
    mx.synchronize()
    t = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t) / n * 1000

M, K, N = 2048, 4096, 16384
w = mx.random.normal((N, K)).astype(mx.float16)
wq, s, b = mx.quantize(w, group_size=64, bits=4)
x = mx.random.normal((M, K)).astype(mx.float16)
ms = bench(lambda: mx.quantized_matmul(x, wq, s, b, transpose=True, group_size=64, bits=4))
print(f"qmm 4-bit: {2*M*K*N/ms/1e9:.1f} TFLOP/s")
```

Benchmark artifacts record the runtime identity as
`host.toolchain.python_mlx` (the MLX the `mlx_lm` reference imports) and
`build.resolved_libmlx` (the libmlx the AX server binary actually links);
check both when auditing cross-session comparisons.

Use the MLX inference-stack harness when the question is performance versus an
MLX-family reference:

```text
python3 scripts/bench_mlx_inference_stack.py \
  --model-repo-id mlx-community/Qwen3.5-9B-MLX-4bit \
  --prompt-tokens 512,2048 \
  --generation-tokens 128 \
  --repetitions 5 \
  --cooldown 15
```

When `--model-dir` is omitted, the harness resolves `--model-repo-id` from the
local Hugging Face Hub cache, checking `HF_HUB_CACHE`, `HF_HOME/hub`,
`XDG_CACHE_HOME/huggingface/hub`, then `~/.cache/huggingface/hub`. Pass
`--hf-cache-root` to pin a cache root, or pass `--model-dir` for an explicit
AX-ready artifact directory. Legacy `.internal/models/<name>` symlinks are
acceptable for older commands, but the benchmark source of truth should be the
repo id plus the resolved cache snapshot.

Use `--ax-engine-server /path/to/ax-engine-server` to run an existing server
binary. The harness skips the Cargo build and records the executable SHA-256.
Add `--ax-engine-build-profile release-server` when that profile built the
executable. The Git fields describe the benchmark checkout.

For AX-only workload comparisons, pass `--prompt-source real`,
`--real-prompt-suite /path/to/suite.jsonl` and `--skip-mlx-lm`. The artifact
records the model-tokenized prompt suite and its input token hashes.

When a benchmark uses `--max-load-average` or
`--max-top-process-cpu-percent`, its artifact records the configured limits
and the host sample accepted before each measured AX trial. The sample
includes the one-minute load, highest non-server process CPU percentage,
and available power and warning indicators.

The random-token reference contract is:

1. `mlx_lm.benchmark` is mandatory and is the canonical upstream Python MLX
   baseline.
2. The harness mirrors the `mlx_lm.benchmark` prompt standard:
   `mx.random.seed(0)` followed by
   `mx.random.randint(0, vocab_size, (1, prompt_tokens))`.
3. The generated prompt token IDs are written as JSON artifacts and reused by
   AX Engine and any admitted `mlx-swift-lm` adapter.
4. Repo-owned MLX runtime is measured through `ax-engine-server` SSE
   `runner_time_us`.
5. `mlx-swift-lm` is optional and only admitted as a secondary reference
   through an explicit JSON-emitting adapter command built on the
   `mlx-swift-lm` `BenchmarkHelpers` / `MLXLMCommon` generation APIs.

The harness fails closed if `mlx_lm.benchmark` cannot run. It does not support
AX-only throughput tables. Every non-baseline row records the matching
`mlx_lm.benchmark` random-token prompt/decode shape plus prefill/decode ratios.
The AX user/server default is n-gram decode acceleration. Benchmark artifacts
still keep the direct same-policy comparison row separate from the default
n-gram row so that baseline decode throughput is not collapsed into
effective-throughput evidence. AX n-gram acceleration rows must not be treated
as the same decode policy as the primary MLX baseline.

The top-level `prefix_reuse_evidence` block summarizes only AX Engine rows. It
separates physical prefix snapshot hits, eligible misses, warmup tokens, stored
prefixes, evictions, cache size, and blocked reasons
(`blocked_policy_disabled_count`, `blocked_unsupported_layout_count`, and
`blocked_trim_failure_count`). Treat these fields as runtime evidence for the
MLX physical snapshot path, separate from scheduler/replay logical prefix
contracts. The same block also includes `physical_snapshot_coverage`, with
values such as `none_observed`, `hit_only`, `miss_warmup_only`, `blocked_only`,
and `hit_and_miss_warmup`, so readers do not have to infer coverage from raw
counters. The provenance checker recalculates this classification from the raw
counters and rejects artifacts whose flags, coverage label, or blocked-reason
totals are inconsistent.

The performance provenance checker treats `prefix_reuse` as a public
claim only when the artifact includes physical snapshot hit evidence. Artifacts
classified as `none_observed`, `blocked_only`, or `miss_warmup_only` can still
be useful diagnostics, but they do not prove a physical prefix-cache reuse
claim. Unknown `public_claims` entries are rejected; new public claim names must
first add an explicit evidence mapping and checker coverage.

The current W0-W4 MLX prefill claim cycle can be revalidated without loading a
model:

```text
python3 scripts/check_mlx_prefill_claim_cycle.py
```

This aggregate gate always runs the public results / narrative checker. Current
P1 long-context, P2 concurrent-prefill, and W4 forward-profile artifacts can be
supplied with `--prefill-scaling-artifact`, `--concurrent-prefill-artifact`,
and `--forward-profile-artifact`; omitted boundaries are reported as skipped
instead of falling back to stale checked-in results. It is a provenance and
claim-hygiene check, not a fresh benchmark run.

README hot-prefix product claims use a separate
`readme-hot-prefix-artifact` marker because the token-exact equivalence artifact
has schema `ax.prefix_reuse_equivalence.v1`, not the inference-stack table
schema. `scripts/check_readme_performance_artifacts.py` validates that marked
artifact as a `warm_repeat` PASS with token-exact parity, physical snapshot
hits, reused tokens, and zero warmup/miss/block counters before trusting the
README text.

README long-context and concurrent-prefill boundary sentences are marker-backed
too. `readme-long-context-boundary-artifact` points at the
`ax.mlx_prefill_scaling.v1` artifact that supplies the 8k AX/MLX prefill ratio,
and `readme-concurrent-prefill-boundary-artifact` points at the
`ax.mlx_concurrent_prefill.v1` artifact that supplies the 4-request overlap
classification. The README checker fails if either sentence drifts from the
marked artifact.

Older concurrent-prefill boundary artifacts may predate `scheduler_evidence`.
Use `check_mlx_concurrent_prefill_artifact.py --allow-missing-scheduler-evidence`
only to re-validate those historical boundary artifacts; fresh P2 gate artifacts
should keep the default scheduler-evidence requirement.

Physical prefix snapshot miss/warmup correctness uses a separate artifact
contract:

```text
python3 scripts/build_mlx_prefix_warmup_artifact.py \
  --result-dir benchmarks/results/<ax-engine-bench-run> \
  --manifest-root benchmarks/manifests/replay \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-prefix-warmup.json

python3 scripts/check_mlx_prefix_warmup_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-prefix-warmup.json
```

Saved artifacts use schema `ax.mlx_prefix_warmup.v1`. The builder reads
`ax-engine-bench` `manifest.json`, `metrics.json`, `routes.json`, and
`trace.json`, requires a replay manifest with MLX, prefix cache, deterministic
mode, `require_prefix_reuse` enabled, passing replay/churn status, and passing
correctness/determinism gates, then validates the output with the checker. The
checker requires an MLX route, logical prefix reuse, an eligible physical
snapshot miss, warmup tokens, zero physical snapshot hits, zero blocked snapshot
paths, and passed deterministic correctness evidence. This is correctness and
attribution evidence, not a throughput claim.

The same checker treats `continuous_batching` as a positive public claim only
when `concurrent_prefill_overlap_classification` has a recognized classification
and `continuous_batching_claim=true`. `single_request_no_overlap` and
`serialized` artifacts are useful boundary evidence, but they are not positive
continuous-batching evidence.

Long-context prefill and TTFT claims require a separate scaling artifact. For a
fresh run, use the repo-owned wrapper:

```text
scripts/run-mlx-prefill-scaling-artifact.sh \
  --model-dir /path/to/local/mlx-model \
  --prompt-tokens 1024,2048,4096,8192,16384 \
  --run-label qwen35-prefill-scaling
```

Saved artifacts use schema `ax.mlx_prefill_scaling.v1`. Build and validate
them from an already completed MLX inference-stack run with:

```text
python3 scripts/build_mlx_prefill_scaling_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>.json \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-prefill-scaling.json

python3 scripts/check_mlx_prefill_scaling_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-prefill-scaling.json

python3 scripts/render_mlx_prefill_scaling_report.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-prefill-scaling.json \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-prefill-scaling.md

python3 scripts/check_mlx_prefill_scaling_campaign.py \
  benchmarks/results/inference/mlx-inference/<date>/gemma-prefill-scaling.json \
  benchmarks/results/inference/mlx-inference/<date>/qwen-prefill-scaling.json \
  benchmarks/results/inference/mlx-inference/<date>/glm-prefill-scaling.json \
  --default-required-families \
  --output benchmarks/results/inference/mlx-inference/<date>/prefill-scaling-campaign.md
```

New AX rows from `bench_mlx_inference_stack.py` include runner-derived
`ttft_ms` and server-process RSS memory. The builder derives `mlx_lm` TTFT from
reported prefill throughput because the upstream benchmark does not emit a
separate first-token event in this artifact shape. The checker requires a
`mlx_lm` primary reference row and a direct `ax_engine_mlx` row for each
context/generation shape, shared prompt hashes,
`direct_no_ngram_acceleration` labeling on the AX row, median prefill tok/s,
median TTFT, peak memory, and ratios back to the matching `mlx_lm` row. Keep
these artifacts separate from n-gram decode-throughput rows so prefill wins are
not accidentally credited to a decode acceleration policy.
The renderer is intentionally downstream of the validator, so Markdown reports
cannot become the source of truth for unvalidated long-context claims.
Use the campaign checker when the claim is representative model-family coverage
rather than a single-model result. By default it can require Gemma/Qwen/GLM
coverage and one host identity, so mixed-host evidence must be labeled
explicitly with `--allow-mixed-host`.

When a historical long-prefill artifact also includes an optional
`llama.cpp Metal` row, build the separate cross-engine artifact instead of
extending the MLX parity scaling artifact:

```text
python3 scripts/build_long_context_comparison_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>.json \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-long-context-comparison.json \
  --require-llama-cpp

python3 scripts/check_long_context_comparison_artifact.py \
  --require-llama-cpp \
  benchmarks/results/inference/mlx-inference/<date>/<model>-long-context-comparison.json

python3 scripts/render_long_context_comparison_report.py \
  --require-llama-cpp \
  benchmarks/results/inference/mlx-inference/<date>/<model>-long-context-comparison.json \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-long-context-comparison.md
```

Saved artifacts use schema `ax.long_context_comparison.v1`. They enforce
AX-vs-`mlx_lm` prompt-hash parity while labeling `llama.cpp Metal` as a
shape-compatible external GGUF baseline. Use this artifact for cold long-prefill
comparison across AX, `mlx_lm`, and `llama.cpp`; use separate decode-at-depth
and serving artifacts for long-session decode or online concurrency claims.

Decode-at-depth claims use a second artifact:

```text
python3 scripts/build_long_context_decode_at_depth_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>.json \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-decode-at-depth.json

python3 scripts/check_long_context_decode_at_depth_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-decode-at-depth.json

python3 scripts/render_long_context_decode_at_depth_report.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-decode-at-depth.json \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-decode-at-depth.md
```

Saved artifacts use schema `ax.long_context_decode_at_depth.v1`. They compare
decode throughput after a context depth already exists. AX and `mlx_lm` rows
must share prompt hashes. Historical `llama.cpp Metal` rows are admitted only
when the source row already carries explicit `llama-bench n_depth` evidence.
New `bench_mlx_inference_stack.py` runs no longer emit llama.cpp rows.

Online long-prompt serving claims use `ax.serving_benchmark.v1`, not the
fixed-shape inference-stack artifacts. Validate them with:

```text
python3 scripts/check_ax_serving_benchmark_artifact.py \
  benchmarks/results/serving/<artifact>.json \
  --min-input-tokens-p95 8192 \
  --require-slo \
  --min-goodput-ratio 0.95

python3 scripts/render_ax_serving_benchmark_report.py \
  benchmarks/results/serving/<artifact>.json \
  --min-input-tokens-p95 8192 \
  --require-slo \
  --output benchmarks/results/serving/<artifact>.md
```

The latest checked-in real-model P1 example is:

- [Qwen3-4B-4bit prefill scaling, 2026-05-15](../benchmarks/results/inference/mlx-inference/2026-05-15-long-context/qwen3-4b-4bit-prefill-scaling/prefill-scaling.md)

This example is intentionally scoped evidence: AX beats `mlx_lm` at every
measured Qwen3-4B context in that run, including 1.154x at 8k. Do not cite it
as a broad family-wide or serving-concurrency win.

The latest checked-in decode-at-depth example is:

- [Qwen3-4B-4bit decode-at-depth, 2026-05-15](../benchmarks/results/inference/mlx-inference/2026-05-15-long-context/qwen3-4b-4bit-decode-at-depth.md)

It measures direct AX decode after 4k and 8k prompt depths with generation=128.
AX was 1.067x vs `mlx_lm` at 4k depth and 1.232x at 8k depth. This is still not
an online serving, prefix-cache reuse, or n-gram acceleration claim.

The latest checked-in n-gram depth diagnostic is:

- [Qwen3-4B-4bit n-gram depth diagnostic, 2026-05-15](../benchmarks/results/inference/mlx-inference/2026-05-15-long-context/qwen3-4b-4bit-ngram-depth.md)

It measures AX default n-gram decode after 4k and 8k prompt depths with
generation=128. AX n-gram was 2.225x vs `mlx_lm` at 4k depth and 2.686x at 8k
depth, with 100% draft acceptance in this run. This is a decode-policy
diagnostic, not a prefill or serving-concurrency claim.

Cold-start and warm-throughput claims require a separate startup-latency
artifact:

```text
python3 scripts/check_mlx_startup_latency_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-startup-latency.json
```

The repo-owned real-model runner can capture both P2 artifacts:

```text
scripts/run-mlx-p2-latency-artifacts.sh \
  --model-dir /path/to/local/mlx-model \
  --output-root benchmarks/results/inference/mlx-inference/<date> \
  --run-label <model>-p2-latency \
  --context-tokens 8192 \
  --startup-generation-tokens 128 \
  --concurrent-generation-tokens 1 \
  --concurrency-levels 1,2,4 \
  --host-label "Apple M5 Max"
```

It builds the release AX server, starts AX in direct MLX mode, writes
deterministic prompt-token artifacts, captures `startup-latency.json` and
`concurrent-prefill.json`, validates both outputs, and writes `p2-latency.md`
before returning. Use `--dry-run` first when preparing a long run. To
regenerate the report from saved artifacts:

```text
python3 scripts/render_mlx_p2_latency_report.py \
  --startup-artifact benchmarks/results/inference/mlx-inference/<date>/<model>-p2-latency/startup-latency.json \
  --concurrent-artifact benchmarks/results/inference/mlx-inference/<date>/<model>-p2-latency/concurrent-prefill.json \
  --output benchmarks/results/inference/mlx-inference/<date>/<model>-p2-latency/p2-latency.md
```

Saved artifacts use schema `ax.mlx_startup_latency.v1`. The checker requires
`process_cold`, `model_warm`, and `benchmark_warm` rows for the same model,
prompt hash, context, and generation shape. Cold rows carry server-ready,
model-load, first-request TTFT, TTFT, decode, and peak-memory metrics; the warm
row carries warm TTFT, warmed decode, and peak memory without startup/load
metrics mixed in. Ratios are checked against the benchmark-warm row so stale
cold/warm comparisons fail closed. Keep this evidence separate from the MLX
throughput table: a warm benchmark win is not a cold-start win.

Concurrent prefill claims require a separate concurrency artifact:

```text
python3 scripts/check_mlx_concurrent_prefill_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-concurrent-prefill.json
```

Saved artifacts use schema `ax.mlx_concurrent_prefill.v1`. The checker requires
a single-request baseline plus at least one multi-request row, one prompt hash
per concurrent request, direct AX policy labeling, route identity, per-request
TTFT, total wall time, queue delay, zero failures, peak memory, overlap
classification, and ratios back to the single-request baseline. Keep this
evidence separate from batch=1 throughput rows: concurrent long-prompt serving
needs server-path queueing and memory-pressure evidence, not only raw runner
throughput.

The latest checked-in real-model P2 example is:

- [Qwen3-4B-4bit startup and concurrent prefill, 2026-05-07](../benchmarks/results/inference/mlx-inference/2026-05-07-real-p2/qwen3-4b-4bit-p2-latency/p2-latency.md)

This report records the 8k cold/model-warm/benchmark-warm split and
concurrency 1/2/4 behavior. The 4-request row is classified as serialized, so
it should be used as a boundary on concurrent-prefill claims rather than a
positive continuous-batching claim. README/public claim validation enforces the
same boundary by rejecting `continuous_batching` claims without positive overlap
classification evidence.

Use `--ax-compare-policies` when n-gram acceleration is part of the question:

```text
python3 scripts/bench_mlx_inference_stack.py \
  --model-dir /path/to/local/mlx-model \
  --prompt-tokens 256,512,2048 \
  --generation-tokens 128 \
  --ax-compare-policies
```

The harness labels AX rows as `ax_engine_mlx` and
`ax_engine_mlx_ngram_accel`. Direct throughput and n-gram acceleration
throughput must not collapse into one AX number. AX rows also record
`ax_decode_policy`: `direct_no_ngram_acceleration` for the direct comparison
row, `ngram_acceleration_kv_trim` for dense/full-attention default n-gram
acceleration rows, and `ngram_acceleration_linear_attention_branch_recompute`
for Qwen3.5-style recurrent linear-attention rows, where repeated n-gram
evidence is required before probing and partial accepts trigger a longer
cooldown.

For Qwen3.5/Qwen3-Next GatedDelta prefill profiling, use the evidence-first
profile mode:

```text
scripts/run-gateddelta-prefill-profile.sh \
  --model-dir /path/to/qwen-linear-attention-mlx-model \
  --run-label qwen-gateddelta-profile
```

This mode requires a linear-attention MLX manifest, forces the direct AX row,
and records the 512, 2048, 8192, and 32768 prompt-token matrix in the artifact
under `gateddelta_prefill_profile`. It also starts AX with
`AX_MLX_LINEAR_ATTENTION_PROFILE=1`, which inserts diagnostic timing barriers
and emits projection/conv/QK-normalization/recurrent/output stage counters in
`ax_mlx_linear_attention_profile`. Treat these rows as prefill slope evidence
before GatedDelta scan or fusion kernel changes. Do not infer n-gram, learned
draft, tree-speculation, or KV-compression claims from this profile.

For W4 linear-attention projection-pack diagnostics, compare matched split and
packed direct AX rows only:

```text
python3 scripts/check_mlx_forward_profile_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/<model>-linear-profile.json \
  --require-pack-comparison
```

The checker treats `candidate win` as diagnostic evidence, not as a public
performance claim. It requires matched split/packed AX rows for the same prompt
shape, direct AX decode policy, linear-attention profile counters, and the
`ax_linear_attention_projection_pack_compare=true` artifact marker. It rejects
packed-projection public claim fields unless a future repeated, cooled promotion
artifact defines a separate public contract.

Use `--require-pack-candidate-win` only for a promotion/default-enable gate. It
keeps the diagnostic comparison contract above, and additionally fails the check
unless every matched split/packed comparison has a `candidate win` verdict.
Pair it with `--min-pack-candidate-wins <N>` when the promotion contract needs
more than one passing artifact, and `--min-pack-candidate-win-prompts <N>` when
it needs wins across multiple prompt-token lengths. Use
`--min-pack-candidate-win-shapes <N>` when generation length is part of the
promotion shape.

The wrapper preflights `config.json` and `model-manifest.json` before building
the release server. It fails closed unless the manifest is `qwen3_5` or
`qwen3_next`, has enabled `linear_attention`, and includes the gated-delta kernel
dimensions required by the runtime. Valid profile artifacts also record that
normalized `ax.gateddelta_prefill_model_preflight.v1` result under
`gateddelta_prefill_profile.model_preflight`, so the JSON evidence remains
auditable after logs are gone.

Validate saved GatedDelta profile artifacts with:

```text
python3 scripts/check_gateddelta_prefill_profile_artifact.py \
  benchmarks/results/inference/mlx-inference/<date>/gateddelta-prefill-profile.json
```

When `--gateddelta-prefill-profile` is combined with `--output`, the benchmark
harness runs this validator immediately after writing the JSON artifact.

The wrapper above also renders the Markdown report during capture. The lower
level harness command is:

```text
python3 scripts/bench_mlx_inference_stack.py \
  --model-dir /path/to/qwen-linear-attention-mlx-model \
  --gateddelta-prefill-profile \
  --generation-tokens 128 \
  --output benchmarks/results/inference/mlx-inference/<date>/gateddelta-prefill-profile.json \
  --gateddelta-prefill-profile-report-output \
    benchmarks/results/inference/mlx-inference/<date>/gateddelta-prefill-profile.md
```

If the report was not rendered during capture, render the validated profile with:

```text
python3 scripts/render_gateddelta_prefill_profile_report.py \
  benchmarks/results/inference/mlx-inference/<date>/gateddelta-prefill-profile.json \
  --output benchmarks/results/inference/mlx-inference/<date>/gateddelta-prefill-profile.md
```

For Gemma 4 26B A4B direct-decode investigation, enable the opt-in MoE profile:

```text
python3 scripts/bench_mlx_inference_stack.py \
  --model-dir /path/to/gemma-4-26b-a4b-it-4bit \
  --prompt-tokens 128,512 \
  --generation-tokens 128 \
  --ax-direct \
  --ax-gemma4-moe-profile
```

This sets `AX_MLX_GEMMA4_MOE_PROFILE=1` for the AX server and records
`ax_mlx_gemma4_moe_profile` counters in AX trial and summary rows. The profile
inserts eval barriers around Gemma4 MoE decode-layer attention, dense, router,
expert, and post-combine sections, so use it to localize bottlenecks, not as
headline throughput evidence.

For Gemma 4 E2B/E4B direct-decode investigation, enable the opt-in decode
stage profile:

```text
python3 scripts/bench_mlx_inference_stack.py \
  --model-dir /path/to/gemma-4-e2b-it-4bit \
  --prompt-tokens 128 \
  --generation-tokens 128 \
  --ax-direct \
  --ax-decode-profile
```

This sets `AX_MLX_DECODE_PROFILE=1` for the AX server and records
`ax_mlx_decode_profile` counters in AX trial and summary rows. The profile
separates Gemma per-layer-input construction, QKV projection, dense-attention
pre-SDPA work, SDPA, post-attention/FFN, and final lm-head work. It inserts
eval barriers between stages and disables production decode pipelining, so use
it to rank direct-decode hotspots before implementing cache or fusion work, not
as headline throughput evidence.

The experimental compressed-KV evidence modes were removed together with the
retired compressed-KV runtime path (ADR-002); the durable tiered prefix cache
is the supported KV direction, and native uncompressed KV is the only decode
behavior. Historical compressed-KV quality, microbench, and policy-search
artifacts remain under `benchmarks/results/` for provenance only.

Offline policy search remains a diagnostic planning layer for runtime policy
choices (for example n-gram speculation or prefix-cache retention). It writes
`ax.offline_policy_search.v1` artifacts under
`benchmarks/results/profiling/offline-policy-search/<date>/` without running a
model, benchmark, or kernel. Candidate rows must remain
`measurement_status=not_run` until a separate measurement harness supplies real
evidence. Validate checked-in search artifacts with:

```text
bash scripts/check-offline-policy-search-artifacts.sh
```

N-gram acceleration AX result objects also include `ngram_acceleration_telemetry` when the
runtime emits route counters. The stored counters cover draft attempts, draft
tokens, accepted/rejected draft tokens, full accepts, partial rejects, complete
misses, no-draft steps, cooldown steps, cooldown events, cooldown steps
scheduled, and an `ax_ngram_accept_rate_micros` derived from accepted/draft
tokens. Use these counters to audit whether an acceleration row came from
real n-gram acceptance or from timing noise.

The `mlx-swift-lm` reference checkout currently exposes `BenchmarkHelpers` for
loading, tokenization, decoding, download-cache timing, and shared integration
benchmark scaffolding, but not a repo-stable standalone LLM inference
benchmark CLI equivalent to `python3 -m mlx_lm.benchmark`. For AX Engine
inference comparisons, treat `mlx-swift-lm` as a secondary baseline only when
the adapter:

- is built against the reference `mlx-swift-lm` package, not a custom
  application server,
- uses `MLXLMCommon` generation APIs with `GenerateParameters(maxTokens: ...,
  temperature: 0, prefillStepSize: ...)`,
- reads the harness-emitted `{prompt_token_ids_path}`,
- reports prefill and decode throughput for the same random-token prompt/decode
  shape, and
- emits raw trial rows when possible so the harness can compute shared
  mean/median/min/max summaries.

The older SwiftLM application-server benchmark is retired for current AX Engine
decisions. It measures application/server behavior around MLX, not the
`mlx-swift-lm` library benchmark contract. Keep it as historical design input
only.

## Gemma 4 12B Multimodal Benchmark

Gemma 4 12B multimodal timing is reported separately from text direct-decode
benchmarks because media inputs expand into validated Gemma4 unified soft-token
spans before the MLX graph runs. The publication-grade timing artifact covers
all **17 AX Engine image/audio/video cases** through both the native
`/v1/generate/stream` prefill path and the OpenAI-compatible
`/v1/chat/completions` path. The llama.cpp Metal peer rows are cold OpenAI chat
endpoint rows for the supported image/audio cases, with prompt cache, slot
prompt reuse, and context checkpoints disabled and raw llama.cpp timing/cache
metadata recorded.

<table>
<tr>
<td>
<img width="100%"
  src="assets/perf-gemma4-12b-multimodal-ttft-ms.svg"
  alt="Gemma 4 12B multimodal prefill time to first token for AX MLX">
</td>
<td>
<img width="100%"
  src="assets/perf-gemma4-12b-multimodal-prefill-tok-s.svg"
  alt="Gemma 4 12B multimodal prefill throughput for AX MLX">
</td>
<td>
<img width="100%"
  src="assets/perf-gemma4-12b-multimodal-peer-chat-ms.svg"
  alt="Gemma 4 12B multimodal cold chat latency: AX MLX vs llama.cpp Metal">
</td>
</tr>
</table>

| Coverage | AX cases measured | Expanded input | Median runner prefill TTFT | Median prefill | Median AX chat E2E | llama.cpp peer endpoint |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Image | 5 | 275-535 tokens | 189.4-316.2 ms | 1,447.8-1,692.1 tok/s | 1,440.8-1,704.8 ms | 5 measured, 401.6-518.7 ms cold chat endpoint |
| Audio | 4 | 32-771 tokens | 75.8-419.4 ms | 422.1-1,838.4 tok/s | 1,466.5-1,819.2 ms | 3 measured, 338.0-464.5 ms cold chat endpoint; 1 skipped: llama.cpp audio cap unstable |
| Video | 4 | 92-2,355 tokens | 106.1-2,973.5 ms | 792.0-1,681.0 tok/s | 1,500.2-4,441.7 ms | 4 skipped: llama.cpp video path unsupported |
| Combined | 4 | 181-442 tokens | 133.2-256.7 ms | 1,359.1-1,721.6 tok/s | 1,532.4-1,771.6 ms | 1 measured, 507.9 ms cold chat endpoint; 3 skipped: video unsupported |

Rows use `/v1/generate/stream` with processed `multimodal_inputs.gemma4_unified`
for runner-time prefill and `/v1/chat/completions` with inline media for
client-wall E2E latency. This run used `max_output_tokens=8`, 1 warmup, 3
measured repetitions, `--max-batch-tokens 4096`, a release server binary, 128 GB
unified memory, and a clean tracked worktree at
`67ce2675a469cf5eecba687f348c649e663011b8`.

The llama.cpp peer rows use reference llama.cpp `19bba67c1` with Metal,
`gemma-4-12B-it-Q4_K_M.gguf`, and `mmproj-gemma-4-12B-it-Q8_0.gguf`. They are
OpenAI chat endpoint-latency rows for supported image/audio inputs, not native
prefill rows and not a throughput comparison. The fair-peer launch contract is
`--cache-ram 0 --no-cache-idle-slots --slot-prompt-similarity 0 --ctx-checkpoints 0`
plus `--llama-cache-policy prompt_cache_disabled`; the artifact records raw
llama.cpp `timings`, `prompt_tokens_details.cached_tokens`, server prompt token
counts, and cache counts.

Published peer rows require zero reported cached prompt tokens and server
prompt-eval token counts at least as large as the cold request's reported prompt
tokens. Video-containing peer rows are explicit skips because the local
llama.cpp Gemma 4 path does not expose a like-for-like video contract, and
`audio_cap` is skipped because this llama.cpp Gemma 4 audio path fails the
warmup-plus-three-repetition contract on the largest audio fixture. The peer
chart excludes one measured image case whose AX and llama.cpp output token
counts differ, so chart bars compare matched-output rows only. For this Gemma 4
llama.cpp build, most peer text appears in `reasoning_content` rather than
`message.content`, so the benchmark validates positive `response_chars`.

Full artifact:
[`2026-06-09-gemma4-12b-multimodal-cold-peer-matrix`](../benchmarks/results/inference/gemma4-multimodal/2026-06-09-gemma4-12b-multimodal-cold-peer-matrix.json).
Render charts with:

```bash
python3 scripts/render_gemma4_multimodal_charts.py \
  --artifact benchmarks/results/inference/gemma4-multimodal/2026-06-09-gemma4-12b-multimodal-cold-peer-matrix.json \
  --assets-dir docs/assets
```

To reproduce the supported-case image/audio/video timing matrix from a Gemma 4
12B AX Engine server, use the matrix runner and validate the resulting artifact
before publishing charts:

```bash
python3 scripts/bench_gemma4_multimodal.py \
  --url http://127.0.0.1:18080 \
  --model gemma-4-12B-it \
  --model-dir /path/to/gemma-4-12B-it-4bit \
  --cases all \
  --layers native_runtime_prefill,openai_chat_e2e \
  --warmup 1 \
  --repetitions 3 \
  --cooldown 1 \
  --max-output-tokens 8 \
  --server-command "target/release/ax-engine-server --model-id gemma-4-12B-it --mlx --mlx-model-artifacts-dir /path/to/gemma-4-12B-it-4bit --max-batch-tokens 4096 --port 18080" \
  --llama-url http://127.0.0.1:<peer-port> \
  --llama-binary /path/to/llama-server \
  --llama-gguf <path-to-gemma-4-12B-it-Q4_K_M.gguf> \
  --llama-mmproj <path-to-mmproj-gemma-4-12B-it-Q8_0.gguf> \
  --llama-cache-policy prompt_cache_disabled \
  --output benchmarks/results/inference/gemma4-multimodal/gemma4-12b-multimodal-cold-peer-matrix.json

python3 scripts/check_gemma4_multimodal_benchmark_artifact.py \
  benchmarks/results/inference/gemma4-multimodal/gemma4-12b-multimodal-cold-peer-matrix.json \
  --min-repetitions 3 \
  --require-modalities image,audio,video \
  --require-build-provenance \
  --readme-ready
```

For a fair llama.cpp peer rerun, launch `llama-server` with prompt cache, slot
prompt reuse, and context checkpoints disabled for the peer server, for example
`--cache-ram 0 --no-cache-idle-slots --slot-prompt-similarity 0 --ctx-checkpoints 0`,
then validate with `--readme-ready`. Peer rows with unknown cache policy,
reported cached prompt tokens, or server prompt-eval token counts that are too
low for a cold prompt are rejected by the artifact checker. Without a matching
Gemma 4 12B GGUF and multimodal projector, peer rows are explicit skips. Video
rows remain explicit skips until the peer server exposes a like-for-like video
path for Gemma 4 12B.

## AX Workload Contracts

`ax-engine-bench` is the repo-owned CLI for checked-in workload artifacts:

```text
ax-engine-bench scenario --manifest benchmarks/manifests/scenario/chat_qwen_short.json --output-root benchmarks/results
ax-engine-bench replay --manifest benchmarks/manifests/replay/shared_prefix_long_churn.json --output-root benchmarks/results
ax-engine-bench matrix --manifest benchmarks/manifests/matrix/mlx_dense_phase7.json --output-root benchmarks/results
ax-engine-bench compare --baseline benchmarks/results/<baseline> --candidate benchmarks/results/<candidate> --output-root benchmarks/results
ax-engine-bench matrix-compare --baseline benchmarks/results/<baseline-matrix> --candidate benchmarks/results/<candidate-matrix> --output-root benchmarks/results
ax-engine-bench baseline --source benchmarks/results/<run> --name "Dense Qwen Trusted" --output-root benchmarks/baselines
```

Canonical manifests live under:

- `benchmarks/manifests/scenario/`
- `benchmarks/manifests/replay/`
- `benchmarks/manifests/matrix/`

Successful execution emits structured artifacts such as:

- `manifest.json`
- `environment.json`
- `metrics.json`
- `routes.json`
- `trace.json`
- `summary.md`

Compare and matrix commands emit regression and roll-up artifacts. Baseline
commands copy a successful result into a named trusted baseline and fail closed
instead of overwriting an existing baseline.

Use this surface for:

- correctness and determinism gates
- route identity and support-tier reporting
- prefix-reuse and prompt-cache provenance
- replay and churn validation
- matrix roll-ups
- matrix-to-matrix regression review

## Delegated llama.cpp Checks

The repo carries delegated non-MLX examples:

- `benchmarks/manifests/scenario/llama_cpp_chat_qwen_short.json`
- `benchmarks/manifests/scenario/llama_cpp_shared_prefix_qwen_short.json`
- `benchmarks/manifests/replay/llama_cpp_submit_cancel_dual.json`
- `benchmarks/manifests/replay/llama_cpp_prompt_cache_reuse_dual.json`

These validate the SDK-owned llama.cpp adapter contract, submit/cancel behavior,
safe delegated preset metadata, and backend-reported prompt-cache evidence.
Each manifest records the delegated controls that must otherwise live in
llama.cpp launch flags: parallel slots, continuous batching, logical/physical
batch sizing, cache-prompt intent, slot save/restore path state, speculative
decode mode, and metrics endpoint capture. Run artifacts preserve that preset
under `runtime.llama_cpp_preset` and record delegated prompt/decode throughput,
KV usage when available, processing/deferred request events, and cache reuse
under `metrics.delegated_llama_cpp`. They must not be described as repo-owned
model-inference throughput benchmarks.

When running them directly, update `runtime.backend_adapter.server_url` for the
local llama.cpp server. The repo smoke path is:

```text
bash scripts/check-bench-preview.sh
```

## Delegated mlx-lm Checks

`mlx_lm_delegated` checks validate AX surface compatibility with a
user-provided `mlx_lm.server` for unsupported MLX text models. They must record
`selected_backend=mlx_lm_delegated` and `support_tier=mlx_lm_delegated`, and
they must not be described as repo-owned MLX throughput evidence.

Reference-only `mlx_lm.benchmark` checks are even narrower: they prove the
upstream Python reference can load and benchmark a downloaded model artifact,
but they do not prove AX route compatibility unless an AX server check is also
run. The 2026-05-06 DeepSeek community check is in this category. GLM has moved
out of this bucket because it now has a runtime-ready manifest, GLM graph
coverage, a server smoke, and AX benchmark rows. A partial reference that drops
architecture tensors must stay fail-closed: that was the right call for the
earlier partial DeepSeek V4 ports that dropped compressor/indexer and
hash-routing tensors. DeepSeek V4 now has a repo-owned AX-native graph and
limited smoke evidence, but remains excluded from decision-grade benchmark
claims until matching evidence rows land.

The delegated route supports text generation through upstream
`mlx_lm.server`, including AX SSE surfaces that forward upstream text deltas.
Those streams validate route compatibility only; they do not create repo-owned
MLX throughput evidence or AX-owned token/KV accounting. Token-array prompts,
stepwise lifecycle calls, and visual/multimodal contracts are intentionally
unsupported until a separate route and artifact contract exists.

## Readiness

Decision-grade repo-owned MLX benchmark claims require:

- Apple Silicon M2 Max-or-newer macOS 26+ aarch64 host with 32 GB RAM minimum.
- MLX runtime availability.
- Stable model, tokenizer, prompt shape, and sampling parameters.
- Prompt-token provenance matching the `mlx_lm.benchmark` random-token
  standard, including the saved prompt JSON path and SHA-256 hash.
- Explicit runtime identity: selected backend, support tier, resolution policy,
  feature flags, and AX decode mode.
- Enough repetitions and cooldown to avoid one-off thermal or startup noise.
- Raw JSON artifacts preserved next to any summarized table.

Inspect local readiness with:

```text
ax-engine-bench doctor --json
```

Delegated `mlx_lm_delegated` and llama.cpp adapters do not widen repo-owned
MLX host support. They are separate delegated runtime checks.

## Reproducible Community Runs

Use the reproduction wrapper when an external reviewer wants to rerun the public
MLX inference-stack procedure on an Apple Silicon host:

```text
scripts/reproduce-mlx-inference-benchmark.sh \
  --model-repo-id mlx-community/Qwen3.5-9B-MLX-4bit \
  --run-label qwen3-5-9b-m4-max
```

The wrapper keeps the existing benchmark contract intact. It runs
`ax-engine-bench doctor`, builds the release server binary, invokes
`scripts/bench_mlx_inference_stack.py`, and writes a bundle containing raw JSON,
prompt-token artifacts, doctor output, command logs, and host metadata under
`benchmarks/community-results/local/` by default.

By default, the wrapper resolves the model repo from the local Hugging Face Hub
cache. Use `--hf-cache-root` to pin the cache root, or `--model-dir` to override
with an explicit AX-ready artifact directory. A `.internal/models/<name>`
symlink to a cache snapshot can keep older scripts working, but it should point
at the prepared snapshot that contains `config.json`, `model-manifest.json`,
and safetensors.

Use `--direct-only` when the comparison should include only the direct
same-policy AX row. By default, the wrapper uses `--ax-compare-policies` so the
bundle includes both direct AX and n-gram effective-throughput rows, each with
its own decode-policy label.

Community runs reproduce the procedure, not identical numbers. Only compare
rows after checking model artifact identity, prompt-token hashes, generated
token count, repetitions, reference runtime, AX decode policy, host class, and
thermal context. See `benchmarks/community-results/README.md` for submission
rules.

## Smoke Checks

Use these repo-owned checks to validate the benchmark surfaces:

```text
python3 scripts/check_readme_performance_artifacts.py
bash scripts/check-bench-inference-stack.sh
bash scripts/check-bench-doctor.sh
bash scripts/check-bench-mlx.sh
bash scripts/check-bench-replay.sh
bash scripts/check-bench-preview.sh
bash scripts/check-bench-matrix.sh
bash scripts/check-bench-matrix-compare.sh
```

## Interpretation Rules

| Evidence | Can support | Cannot support |
|---|---|---|
| `bench_mlx_inference_stack.py` rows with matching `mlx_lm.benchmark` baseline | Repo-owned MLX model-inference performance claims against named MLX references | Scheduler/replay correctness claims |
| `ax-engine-bench scenario` / `replay` MLX artifacts | Workload-contract, route, correctness, determinism, replay, and regression claims | Direct upstream MLX comparison unless the MLX stack harness was also run |
| `mlx_lm_delegated` artifacts | Upstream mlx-lm text compatibility through AX surfaces | Repo-owned MLX throughput claims or visual/multimodal support |
| llama.cpp delegated artifacts | Non-MLX route-contract and backend prompt-cache claims | Repo-owned MLX throughput claims |
| `ax-engine-bench compare` / `matrix-compare` | Regression evidence inside the same manifest/runtime family | Cross-runtime ranking without matching reference contract |

If the reference identity or runtime route is unclear, treat the number as
exploratory only.
