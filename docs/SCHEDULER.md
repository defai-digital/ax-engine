# Scheduler

The scheduler decides which requests to run each step and how many tokens to
process. It is a pure function: `Scheduler.plan()` takes `&self` and returns
a new `SchedulePlan` without mutating any state. This makes scheduling
decisions deterministic and easy to test.

## Data Types

```text
SchedulerInput
├── step_id          StepId
├── request_snapshots  Vec<RequestSnapshot>  (Runnable requests only)
├── memory_pressure    Option<String>        (low → soft cap, exhausted → defer prefill)
└── global_token_budget  u32

SchedulePlan
├── step_id
├── selected_requests    Vec<RequestId>   (will run this step)
├── deferred_requests    Vec<RequestId>   (skipped this step)
├── memory_blocked_requests  Vec<RequestId>   (set by engine after KV failure)
└── execution_batch      Option<ExecutionBatch>
```

The scheduler only sees `RequestState::Runnable` snapshots. Requests in
`Waiting`, `Running`, `BlockedOnMemory`, `Finished`, `Cancelled`, and `Failed`
states are filtered out before `plan()` is called.

In multi-model server mode, every retained model owns a separate engine and
scheduler, so the core scheduler does not see requests from sibling models. A
process-wide execution arbiter sits above those sessions and rotates engine-step
turns among waiting model IDs before a session calls its runner. The model
anchor below remains the fail-safe when one engine is ever given snapshots for
more than one model; neither layer creates a mixed-model batch.

## Selection Algorithm

```text
1. Filter: keep only Runnable snapshots
2. Choose one model anchor by rotating first-arrival model order with `step_id`;
   keep only matching snapshots (multi-model batches remain unsupported and
   extras are deferred for this step)
3. Classify each request as Prefill or Decode
4. Sort by (execution_mode_priority, arrival_sequence, request_id)
           Decode = priority 0, Prefill = priority 1
           → decode-first ordering within the sorted list
5. Walk sorted list, for each candidate:
   a. Check token budget (remaining_budget > 0)
   b. If memory_pressure is kv_low_free_blocks:* and mode is Prefill,
      cap at the soft MEMORY_PRESSURE_SOFT_PREFILL_TOKENS_PER_STEP (= 256)
      budget with fair multi-prefill still active
      If memory_pressure is kv_exhausted and mode is Prefill,
      defer the prefill request
   c. Check batch route compatibility (route_seed_can_join_batch)
   d. If all checks pass: add to selected, deduct tokens from budget
      Otherwise: add to deferred
```

### Decode-first priority

All active decode requests are sorted ahead of all prefill requests. This
minimises time-to-completion for requests already generating tokens. A
prefill request only gets budget after every decode request is scheduled.

### Chunked prefill

When a prefill request's remaining prompt tokens exceed `remaining_budget`,
the scheduler schedules only `remaining_budget` tokens and marks the rest as
the next step's prefill work. The request stays `Runnable` and continues
prefill in subsequent steps.

### Fair multi-prefill progress (optional, default OFF)

Without fair mode, residual budget is greedy FIFO: the oldest prefill can
consume a large slice and starve peers until the next step. Fair multi-prefill
improves **progress fairness** under sequential MLX eval; it does **not**
create GPU-level continuous batching or imply concurrent-prefill
`partial_overlap`.

When `SchedulerInput.multi_prefill_fair` is true **and** there is no KV memory
pressure:

1. Each **text** prefill item is capped to
   `max_prefill_tokens_per_request_per_step` (or `block_size_tokens` when that
   field is 0).
2. At most `min(max_inflight_prefill_requests, headroom_cap)` prefills are
   admitted, where  
   `headroom_cap = available_kv_blocks / ceil(fair_chunk / block_size_tokens)`.
3. Multimodal prefills stay **atomic** (full remainder or defer) — they are
   not fair-split.
4. Fair mode is forced off under `memory_pressure`; the existing one-token /
   defer pressure policy remains the sole prefill throttle.

Fair multi-prefill **raises** concurrent live KV (more in-flight prefills hold
blocks). Headroom admission and pressure disable are required safety valves.
Engine plumbing: `EngineCore::set_multi_prefill_fair` → every `plan()` call
site refreshes `block_size_tokens` / `available_kv_blocks` / `total_kv_blocks`
from `KvManager`.

**Session / server surface (default OFF):**

| Knob | Session config | Server CLI |
|---|---|---|
| Enable fair multi-prefill | `multi_prefill_fair` / `with_multi_prefill_fair(...)` | `--multi-prefill-fair` |
| Per-request text cap | `max_prefill_tokens_per_request_per_step` (`0` → block size) | `--max-prefill-tokens-per-request-per-step` |
| In-flight admission | `max_inflight_prefill_requests` (`0` → unlimited + headroom) | `--max-inflight-prefill-requests` |

Fair mode raises concurrent live KV; keep it opt-in until I-1 + pressure
evidence is attached for the target workload.

Telemetry (on `RouteMetadata.crossover_decisions` when fair is active):

| Key | Meaning |
|---|---|
| `ax_scheduler_fair_multi_prefill_enabled` | 1 when fair engaged this step |
| `ax_scheduler_fair_multi_prefill_chunk_tokens` | Per-request text cap used |
| `ax_scheduler_fair_multi_prefill_admission_cap` | Effective max prefills (0 = unlimited telemetry encoding of `u32::MAX` path not used when headroom finite) |
| `ax_scheduler_fair_multi_prefill_admitted` | Prefills selected |
| `ax_scheduler_fair_multi_prefill_deferred_by_admission` | Prefills deferred solely by admission cap |

### Time-targeted prefill while decoding (optional, default OFF)

A long prompt that arrives while other requests decode stalls every decoding
request for each prefill step it takes. `--prefill-stall-target-ms <ms>`
(session `prefill_stall_target_ms`) bounds that stall:

1. While a decode is scheduled in the same step, each text prefill item is
   capped to `target / measured prefill cost per token`, at least 256 tokens.
   The cost is smoothed from prefill-only steps and from mixed steps net of
   a decode-only step (`ax_engine_core::prefill_stall`). Steps with fewer
   than 256 scheduled prefill tokens still count toward decode debt but do
   not update the cost estimate for bulk chunks. When MLX reports physical
   prefix reuse, warmup replay, a disk hit or a disk fallback, that step
   updates neither the prefill nor the decode cost estimate. Debt still
   accounts for the observed wall time.
2. Every mixed step adds half its wall time as decode debt; decode-only steps
   repay it, and prefills wait (`SchedulerInput.prefill_cap_while_decoding =
   Some(0)`) until the debt is gone. Steps without a decode clear the debt.
3. Multimodal prefills stay atomic: they are never capped, only deferred
   while debt is outstanding.

Telemetry: `ax_scheduler_prefill_cap_while_decoding_tokens` (cap applied this
step) and `ax_scheduler_prefill_deferred_for_decode_debt`.

Measured on an M5 Max (two streaming decodes, a ~7k-token prompt arriving
after 4 s, two runs each, `--mlx-mtp-policy disabled`): the trade is decode
smoothness for the long request's time to first token.

| Model | Target | Long-request TTFT | Decode gap p99 | Decode gap max |
|---|---:|---:|---:|---:|
| Qwen 3.8 27B MXFP4 | off | 11.8 s | 2.59 s | 2.59 s |
| Qwen 3.8 27B MXFP4 | 250 ms | 24.7 s | 0.43 s | 0.64 s |
| Qwen 3.8 27B MXFP4 | 500 ms | 26.8 s | 0.61 s | 0.63 s |
| Qwen 3.6 35B-A3B AXQ-4bit | off | 2.2 s | 0.47 s | 0.47 s |
| Qwen 3.6 35B-A3B AXQ-4bit | 250 ms | 6.0 s | 0.25 s | 0.27 s |
| Qwen 3.6 35B-A3B AXQ-4bit | 500 ms | 5.1 s | 0.33 s | 0.39 s |

It stays off by default: it suits interactive mixes where decode latency
matters more than how fast a long prompt starts answering.

### Memory pressure throttle

When `memory_pressure` is `Some("kv_low_free_blocks:<free>/<total>")`, prefill
is capped at a soft 256-token budget per step
(`MEMORY_PRESSURE_SOFT_PREFILL_TOKENS_PER_STEP`) and fair multi-prefill stays
active. This slows prompt ingestion to reduce new KV block demand while
existing decode requests drain, without stalling long prefills.

Reclaimable prefix cache (sole-owner cached blocks) counts as available
capacity: `SchedulerInput.available_kv_blocks` and `memory_pressure()` both
use the fused allocatable count, and `allocate()` evicts sole-owner cached
blocks on demand when raw free blocks run short. A pool that is full only
because of reclaimable cache therefore schedules normal budget-sized
prefill chunks instead of throttling.

When `memory_pressure` is `Some("kv_exhausted")` (no free blocks and nothing
evictable), prefill requests are deferred for the step. Decode requests are
still eligible, because they may be able to reuse existing partial block
capacity or finish and free memory. Concrete KV allocation remains the final
authority; if decode cannot allocate, the engine marks that request
`BlockedOnMemory` and retries without it.

### Preempt-and-recompute

When a step's allocation for a request returns `InsufficientCapacity` (KV is
full **and** the retained-prefix cache has nothing evictable), the engine looks
for an in-flight prefill request to preempt and re-attempts the allocation.

A candidate request must:

- hold KV blocks (`KvManager::block_count_for(rid) > 0`);
- be in prefill stage — `generated_tokens.is_empty()`. Decode-stage requests
  are **never** preempted in this phase; reconstructing partial decode state
  is out of scope;
- have a **strictly higher** `arrival_sequence` than the stalled request.
  Preemption only flows from newer requests to older ones. The oldest active
  request is never sacrificed.

Among eligible candidates the newest (highest `arrival_sequence`, then highest
`RequestId` as deterministic tiebreaker) is selected. Preemption:

1. calls `KvManager::free()` — the prompt prefix is promoted into the retained
   cache for cheap recompute (zero-copy refcount bookkeeping, no data motion);
2. re-registers the request with the same `prompt_tokens` so it can be
   re-scheduled later;
3. resets `processed_prompt_tokens` to 0 and clears `block_table`;
4. moves the preempted request into `memory_blocked_requests` so the next
   `step()` returns it to `Runnable` via `retry_memory_blocked()`.

When the preempted request is later re-admitted, `lookup_prefix()` will hit
the retained cache (keyed by content hash) for its full prompt prefix, so the
prefill rework is largely free. The metric cost of preemption is therefore
bounded even under tight memory.

Preemption is observed via `StepMetrics`:

| Field | Meaning |
|---|---|
| `preempted_requests` | Count of requests preempted in this step |
| `preempted_tokens` | Sum of `processed_prompt_tokens` forfeited (re-runnable from retained cache when present) |

These mirror through `EngineStepReport` (SDK), `RuntimeObservation` and
`StepTraceEntry` (bench), and the Python step dict.

Reference test:
`engine::tests::step_preempts_newer_in_flight_prefill_when_older_decode_needs_kv`.

---

## Adaptive Prefill, Pressure Requeue, and Cancel Handoff (Opt-In)

Three scheduling behaviours are opt-in. Each is enabled only when its
environment variable is exactly `1` at engine construction (tests use the
matching setter), and any other value, including unset, keeps the historical
path:

| Variable | Default | Effect |
|---|---|---|
| `AX_ENGINE_ADAPTIVE_PREFILL` | off | Chooses a per-request text-prefill quantum instead of one chunk for the whole remaining prompt. |
| `AX_MLX_PRESSURE_REQUEUE` | off | Spills an eligible prefill to restorable state when the MLX allocator nears its limit, then requeues it. |
| `AX_MLX_CANCEL_KEEP_PREFIX` | off | Keeps the accepted prompt prefix of a cancelled request so a resubmission can adopt it. |

### Per-request quantum

The default policy is 2048 tokens while the engine is idle and 512 while a
decode is executable in the same step. A prefill is not a decode competitor:
the 512 quantum is selected only when some *other* candidate is actually a
decode. An explicit prefill cap, fair share, pressure cap, global budget, and
the 2048-token model safety cap each take the minimum. Multimodal prefills are
never split.

The quantum the scheduler applied is published per request as
`ax_scheduler_adaptive_prefill_chunk_tokens.<request_id>`; the runner reads
that key, so its internal chunk cannot shrink or enlarge the scheduler's
choice. The unscoped `ax_scheduler_adaptive_prefill_chunk_tokens` key is the
first text prefill's quantum and is telemetry only.

### Frozen quantum for chunk-sensitive models

For linear/GDN, MLA, DeepSeek V4, and Flash Next QSA models the first text
quantum is frozen for the request and later steps reuse it: a decode or
pressure step must not shrink a chunk and invalidate the recurrent state the
model carries. A frozen quantum is never shrunk mid-request; when a step
cannot fund it, the whole remainder is deferred. After 64 consecutive defers a
partial chunk runs instead of starving, and that request's chunk history is
marked non-reusable so it is never adopted as a prefix.

### Pressure requeue

The runner samples MLX active bytes, idle cache bytes, the next chunk's
activation workspace, and the effective MLX limit `L`. The hard line is 90% of
`L` and the resume line is 80%; the projection is `active - idle_cache +
next_chunk_workspace`. Over the hard line the engine reclaims the idle cache
and spills an eligible victim; the victim is admitted again only while the
projection stays under the resume line.

An eligible victim is a text, MTP-off prefill with a committed cursor and no
output tokens. A request may be spilled at most twice; a request that still
cannot proceed falls to the existing 64-step memory-block failure bound.
Spill order is fixed: checkpoint, then release the restorable state. A failed
checkpoint releases the request for recomputation, and a failed spill
reservation writes no checkpoint at all.

### Checkpoints and exactness

Checkpoints go through the runner's prefix cache, and a cursor is adopted only
when the tier actually accepted the snapshot and the adopter's chunk history
matches the stored history and execution signature. A chunk-history mismatch
is a miss, including the non-reusable mark written after the 64-defer fallback.

Linear, GDN, and QSA models checkpoint only at exact positions: the runner
stores a snapshot only when the cache already sits at the cut. `trim_to`
cannot roll recurrent state back, so a longer cache is a counted miss rather
than a trimmed snapshot that would silently carry post-cut state.

Cancel handoff follows the same contract. Cancelling a request checkpoints
only its accepted prompt prefix, never unconfirmed tokens, and a later
resubmission of the same prefix restores it; the cancel checkpoint is
idempotent per request.

---

## Batch Routing and Route Compatibility

Each request carries a `RouteMetadata` that describes how the model runner
should execute it (execution plan name, KV mode, attention route, prefix cache
path, barrier mode). The scheduler enforces that all requests in one
`ExecutionBatch` are compatible.

### Same-mode batches

All-prefill or all-decode batches require full `RouteMetadata` equality plus
matching `execution_plan_ref`. Any mismatch defers the candidate.

### Mixed prefill+decode batches

When a batch already contains prefill requests and a decode candidate (or vice
versa), only a subset of fields must match:

```rust
fn mixed_route_metadata_compatible(anchor: &RouteMetadata, candidate: &RouteMetadata) -> bool {
    anchor.kv_mode == candidate.kv_mode
        && anchor.barrier_mode == candidate.barrier_mode
        && anchor.prefix_cache_path == candidate.prefix_cache_path
}
```

The execution plan is overridden to `"phase2.token_budget"` and the attention
route to `"mixed_prefill_decode"` for the combined batch.

### RouteMetadata source

`route_seed()` builds a request's `RouteMetadata` from its
`route_metadata_hint` (if non-empty) or falls back to just the
`execution_plan_ref`. The engine populates `route_metadata_hint` via
`DeterministicExecutionPlanResolver`, which maps model slug + phase to a
canonical execution plan name (e.g. `phase1.qwen3_5_9b.paged_decode`).

---

## TokenBudgetTelemetry

The scheduler accumulates per-step token counters and appends them to the
batch's `RouteMetadata.crossover_decisions`:

| Key | Meaning |
|---|---|
| `ax_scheduler_scheduled_prefill_tokens` | Prefill tokens dispatched this step |
| `ax_scheduler_scheduled_decode_tokens` | Decode tokens dispatched this step |
| `ax_scheduler_skipped_prefill_tokens` | Prefill tokens deferred due to budget |
| `ax_scheduler_skipped_decode_tokens` | Decode tokens deferred due to budget |
| `ax_scheduler_mixed_prefill_decode_batches` | 1 if this step mixed modes, else 0 |

These values appear in runner output and benchmark replay records.

Runner-owned prefix-cache counters may also be appended after execution. The
scheduler should treat them as telemetry, not planning input. In particular,
`ax_mlx_prefix_cache_hits`, `ax_mlx_prefix_cache_misses`,
`ax_mlx_prefix_cache_warmup_tokens`, and `ax_mlx_prefix_cache_blocked_*`
describe the physical MLX snapshot path after the scheduler's logical prefix
reuse decision has already been made.

---

## Three-Phase Scheduling Per Step

`engine.rs` may call `scheduler.plan()` up to three times per step:

```text
Phase 1 — Initial plan
  scheduler.plan(all Runnable requests)
  → SchedulePlan

Phase 2 — Prefix reuse re-plan (if any prefix hits found)
  apply_prefix_reuse() discovers shared prefixes from KvManager
  → triggers full re-plan with updated request snapshots
  scheduler.plan(all Runnable requests, updated snapshots)
  → SchedulePlan

Phase 3 — KV fallback re-plan (if KV allocation fails)
  resolve_kv_schedule_plan() fails to allocate blocks for some requests
  → attempts preempt-and-recompute on a newer in-flight prefill request
    (see "Preempt-and-recompute" above); retries the failed allocation
  → if still failing, marks the requester BlockedOnMemory
  → if all candidates blocked: scheduler.plan(excluding blocked requests)
  → SchedulePlan without the memory-blocked set
```

Phase 3 only fires when `InsufficientCapacity` is returned during KV block
allocation. Within Phase 3 the engine first tries preemption (cheap on Apple
UMA — no copy, only refcount bookkeeping). The fallback `scheduler.plan()`
re-plan runs only when preemption has no eligible candidate.

---

## Request State Machine

Requests move through states managed by `RequestManager` in
`crates/ax-engine-core/src/request_manager.rs`.

```text
            admit()
Waiting ──────────────→ Runnable
                            │
              scheduler.plan() selects
                            │
                            ↓
                         Running
                         /     \
               step OK  /       \  KV alloc fails
                        ↓       ↓
                     Runnable  BlockedOnMemory
                        │             │
              max_tokens │    memory   │ freed
              reached    ↓    freed    ↓
                      Finished     Runnable
                        │
              cancel_requested
                        ↓
                     Cancelled
                        │
              runner error
                        ↓
                      Failed
```

Key rules enforced by `transition_to()`:

- Only `Runnable → Running` is valid for the scheduler to select a request.
- `BlockedOnMemory` can only transition back to `Runnable`.
- Terminal states (`Finished`, `Cancelled`, `Failed`) have no outgoing
  transitions.
- `cancel_requested` is a flag, not an immediate transition — it is applied
  when the request exits `Running` at the end of the step.

### Prefill completion and sampling

A prefill request that completes its prompt in a given step becomes eligible
for token sampling only if it has **no generated tokens yet** and the step
**fully completes the prompt**. `prefill_completion_request_ids()` in
`engine.rs` enforces this. Partial-prefill steps (chunked prefill) do not
sample.

---

## Key Invariants

- `Scheduler.plan()` is `&self` — calling it never changes scheduler state.
  The engine can safely call it multiple times per step.
- All Runnable requests for the same model are candidates each step; none are
  silently skipped unless budget, routing, or memory pressure excludes them.
- The `execution_batch` in a `SchedulePlan` is `None` when no requests were
  selected, not an empty-item batch. Callers check `Option<ExecutionBatch>`.
- `deferred_requests` in the plan are still `Runnable`; the engine does not
  change their state. They will be candidates again next step.
- `memory_blocked_requests` in the plan are populated by `engine.rs` after
  KV allocation fails, not by the scheduler itself.

---

## Memory pressure observation (I-4)

The scheduler emits **observe-mode** memory-pressure telemetry alongside
its existing KV-pressure decisions. This surface is introduced by
ADR-007 / invariant I-4 and is intentionally non-enforcing: a future ADR
may turn it into an admission gate, but the current pass writes only
artifact rows.

### Where the signal lives

- `ax_engine_core::mempressure` defines `PressureLevel { Normal, Soft,
  Hard }`, `PressureObservation`, and the `PressureThresholds` classifier.
  Defaults are `Soft` at 75% and `Hard` at 90% of the configured budget;
  both are tunable via `PressureThresholds::new`.
- `crates/ax-engine-bench/src/harness/pressure_observer.rs` is the
  harness-side adapter that turns a `(host_rss_snapshot,
  device_resident_snapshot)` pair into a `PressureObservation` and
  records it onto a `WorkloadReport`.

### Route-decision keys

Workload artifacts carry the following decisions per observation:

| Key | Value | Semantics |
|---|---|---|
| `ax_mempressure_host_level` | 0 / 1 / 2 | Host RSS pressure level |
| `ax_mempressure_device_level` | 0 / 1 / 2 | Device resident-set pressure level |
| `ax_mempressure_combined_level` | 0 / 1 / 2 | max(host, device) — what downstream consumers should treat as the active level |
| `ax_mempressure_host_used_bytes` | `u64` | Present iff the host probe returned a snapshot |
| `ax_mempressure_host_budget_bytes` | `u64` | Same |
| `ax_mempressure_device_used_bytes` | `u64` | Present iff the device probe returned a snapshot |
| `ax_mempressure_device_budget_bytes` | `u64` | Same |

Absence of a `*_used_bytes` / `*_budget_bytes` key means the
corresponding probe was unavailable — distinct from a probe that
sampled zero. Levels always appear, defaulting to `Normal` when no
probe is wired.

### Boundary with scheduler enforcement

The existing scheduler still enforces KV capacity through `KvManager`,
and `engine.rs` still cascades `BlockedOnMemory` after a failed KV
allocation. The mempressure surface adds **observation** adjacent to
those mechanisms; it does not replace them and does not gate admission.
A follow-up ADR that introduces an enforce mode must:

- record observe-mode artifacts that show the new admission policy
  would not have regressed in-flight TTFT or ITL on the agent-workload
  fixtures, and
- specify a fallback behavior for the case where pressure flips to
  `Hard` mid-step (today the scheduler has no per-step pressure callback).

See [SERVING-INVARIANTS.md](SERVING-INVARIANTS.md) for the full invariant text and
`.internal/prd/engine-serving-invariants.md` §8 Phase 4 for the work
items.
