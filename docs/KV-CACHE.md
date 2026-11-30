# KV Cache and Memory System

AX Engine uses a two-layer KV cache architecture. The layers have separate
responsibilities and communicate through scheduling signals, not shared state.

## Architecture Overview

```text
ax-engine-core (scheduling / logical)
┌──────────────────────────────────────────────────────────┐
│  KvManager                                               │
│  ├── BlockTable per request (logical block IDs)          │
│  ├── block_ref_counts (cross-request prefix sharing)     │
│  └── cached_blocks (evictable prefix cache)              │
│        FNV-1a-chained hash keys, parent-linked tree      │
└──────────────────────────────────────────────────────────┘
             ↓  prefix hit signals + reused_block_count
ax-engine-mlx (GPU / physical)
┌──────────────────────────────────────────────────────────┐
│  MLX Runner                                              │
│  ├── prefix_cache: Mutex<LruCache<hash, CacheSnapshot>>  │
│  │     MlxKVCache snapshot per (model, block_size, len)  │
│  └── per-request: Mutex<HashMap<RequestId, RequestState>>│
│        └── MlxKVCache (GPU backing buffers)              │
│            ├── LayerKV    (standard / Gemma4 sliding)    │
│            ├── GlmMlaLayerCache  (latent + rope_key)     │
│            └── LinearLayerState  (conv + recurrent)      │
└──────────────────────────────────────────────────────────┘
```

`KvManager` never holds a GPU pointer. `MlxKVCache` never calls the scheduler.
The engine orchestrates them through the step loop in `engine.rs`.

---

## KvManager: Logical Block Ledger

`KvManager` (`crates/ax-engine-core/src/kv.rs`) tracks which tokens belong to
which logical blocks and which blocks are shared or evictable.

### Block lifecycle

```text
alloc_blocks(request_id, n)
  → assigns logical block IDs in BlockTable

apply_prefix_reuse(request_id, reused_block_count)
  → increments ref_count on each shared block

free(request_id)
  → promote_prompt_prefix_to_cache()   ← must run BEFORE removing block table
  → dec_ref_count on each block
  → remove BlockTable entry
```

The promotion step runs inside `free()` before the block table is removed.
Order is critical: `lookup_prefix` walks the live block table to check for
concurrent sharing; running promotion after removal would miss active refs.

The same `free()` primitive is used by the scheduler's preempt-and-recompute
path (see [SCHEDULER.md](SCHEDULER.md) § Preempt-and-recompute). Preemption frees a
newer in-flight prefill request to make room for an older stalled allocation;
because `free()` promotes the freed prompt prefix into the retained cache,
the preempted request hits its own cached prefix when it is re-admitted, so
recompute is largely refcount bookkeeping rather than re-running the prefill.

`KvManager::block_count_for(request_id)` is a small read-only accessor used
by the scheduler's preemption selector to identify candidates that actually
hold KV blocks. It returns 0 for unknown requests rather than erroring.

### Prefix hash chain

Block hashes use an FNV-1a-like chain:

```rust
hash = (hash ^ parent_block_hash) * FNV_PRIME;
for token in block_tokens {
    hash = (hash ^ token as u64) * FNV_PRIME;
}
hash ^= len as u64;  // redundant when block_size is fixed
```

Each block's hash incorporates its parent's hash, forming a linked key tree.
A child block can only be a cache hit if every ancestor also matches. This
prevents incorrect prefix sharing when two prompts diverge mid-sequence.

Hash keys are lookup accelerators, not the only correctness check. Retained
cache entries also store the full token payload for each cached block; lookup
and promotion verify that payload before treating a hash match as reusable. If
a parent hash collision is detected, promotion stops and descendant entries are
not refreshed.

### Prefix lookup order

`lookup_prefix` checks two sources in order:

1. **Live prefix**: another active request's block table shares the same
   leading tokens. Ref-count is incremented; no GPU work needed.
2. **Cached prefix**: a block retained in `cached_blocks` after its request
   completed. A cache hit signals the MLX runner to restore GPU state from its
   own snapshot cache.

Direct Flash Next (`qwen4_exp`, MTP off) admits only complete text-prompt
snapshots with a compatible cached greedy first token. Admission retains the
snapshot until execution, so an eviction cannot turn that hit into a different
prefill replay. Partial matches, unavailable snapshots, sampled or constrained
requests, and semantic-cut hints use cold prefill. This preserves repeatability
across interleaved prompt lengths; partial-prefix acceleration is unavailable
on this path. The experimental MTP path retains its separate cache policy.

### Eviction policy

`select_cached_block_eviction_candidate` uses a four-tier O(N) scan:

1. Leaf block (no cached descendants) with no live block sharing its physical
   buffer — evict this first.
2. Leaf block with live physical sharing — still safe to evict logical entry.
3. Non-leaf block with no sharing.
4. Any non-leaf block.

The `has_cached_descendant` map is rebuilt on every call. Under high eviction
pressure this is an O(N) pass per eviction event; acceptable at current
single-user batch sizes but worth revisiting if the retained cache grows large.

Evicting a non-leaf block cascades: all descendants are also evicted, because
their hash keys embed ancestor hashes.

---

## MlxKVCache: Per-Request GPU Buffers

`MlxKVCache` (`crates/ax-engine-mlx/src/kv_cache.rs`) holds the actual Metal
buffers for a single request's key-value state.

### Buffer growth strategy

Buffers are pre-allocated in 256-token chunks (`KV_CHUNK_TOKENS = 256`):

```text
capacity = ceil(seq_len / 256) * 256
```

`append()` compares `write_end` against the current capacity. When growth is
needed:

```rust
let new_buf = zeros([1, n_kv_heads, new_capacity, head_dim]);
let new_buf = slice_update(new_buf, &old_buf, [0,0,0,0]);
```

Without chunking, every token append would call `slice_update` and extend the
MLX lazy graph by one node. Over a 2048-token prefill that produces an
O(N²) computation graph. Chunked pre-allocation reduces graph depth to
O(N / 256) and amortizes Metal buffer allocation overhead.

### Lazy graph materialization

MLX operations are lazy: they return node handles in a computation graph.
The graph is only executed when `eval()` is called.

After each decode step, `collect_eval_refs()` gathers references to all
stateful arrays (K and V buffers, GLM latent and rope-key buffers, linear
conv and recurrent state arrays). The runner evaluates them alongside the
output token in a single `eval()` call:

```rust
let mut eval_refs = cache.collect_eval_refs();
eval_refs.push(&output_token);
mlx_eval(&eval_refs);
```

This flattens the graph after every step. Without it, deferred nodes
accumulate and the graph depth grows linearly with sequence length, causing
an O(N²) evaluation cost over long sequences.

When `temperature > 0`, logits are added to the same `eval()` call so
temperature sampling and KV materialization share one GPU dispatch.

### Sequence length management

`trim_to(prefix_len) -> bool` lowers the logical boundary without rewriting
KV data:

```rust
self.seq_len = prefix_len.min(self.seq_len);
```

With the chunked layout this is O(1): the backing buffers keep their
pre-allocated capacity and the next `append` overwrites the rejected draft
positions. It returns `true` when the trim point was valid, and enables
speculative decode rollback: if n-gram speculation is rejected, the cache is
trimmed back to the accepted position and decode resumes from there.

`trim_to` is **not** a universal rollback, and a refused trim is not an error:

- Flash Next (`qwen4_exp`) returns `false` for any non-zero backward trim,
  because its GDN and PLE state cannot be sliced. Only `trim_to(0)`, which
  resets the cache, is accepted.
- Physically rotated sliding-window layers accept a rollback only within their
  slack: a token is still resident iff the rollback does not exceed
  `capacity - window`. A protected prefix ring refuses every real trim.
- An invalid (larger) `prefix_len` is clamped to the current length and
  reported as invalid, so a release build cannot extend the cache and make
  attention read unwritten positions.
- A successful trim clears the retained fast-path views (they still span the
  pre-trim write end), releases fully-empty trailing paged blocks back to the
  pool, and rewinds DeepSeek V4 compressor bookkeeping to the new boundary.

**Limitation**: `trim_to` never resets `linear_layers`. Linear attention
recurrent state (Qwen3.5 GatedDeltaNet) is sequential and cannot be rolled
back, which is why a linear or GDN checkpoint is only stored when the cache
already sits at the cut. An ordered (non-rotating) sliding-window latch does
not block a checkpoint; an engaged rotating ring does. The speculative decode retry interval is adjusted for
linear-attention requests to compensate.

---

## Prefix Caching: Two-Cache Coordination

Two caches must agree for a prefix hit to save GPU work.

### KvManager cache (scheduling signal)

`KvManager.cached_blocks` tracks which prefix hashes were retained after
request completion. When `lookup_prefix` finds a hit, it returns a
`reused_block_count` signal that engine.rs passes to the scheduler and
then to the MLX runner via `ApplyPrefixReuseItem`.

### MLX runner prefix_cache (GPU state snapshot)

The runner maintains its own `Mutex<LruCache<PrefixCacheKey, CacheSnapshot>>`.
When a request completes, the runner saves a snapshot of its `MlxKVCache`.

On a prefix hit, `restore_reused_prefix_state` checks this cache:

```rust
if let Some(snapshot) = self.prefix_cache.lock().unwrap().get(&key) {
    state.cache = snapshot.cache.clone();  // CoW: shares Metal buffer
    state.prompt_prefix_tokens = reused_tokens.to_vec();
    return;
}
// Miss: full re-prefill of the shared prefix tokens
self.warm_reused_prefix_without_cache(state, ...);
```

### MLX copy-on-write semantics

`MlxArray::clone()` is reference-counted, not a buffer copy. Both the
snapshot and the new request's cache share the same Metal buffer until one
of them calls `slice_update` (which triggers divergence). A prefix cache hit
therefore costs only a ref-count increment for the shared prefix portion.

When the new request's decode phase appends beyond the shared prefix,
`slice_update` copies and diverges — subsequent writes are isolated.

### What happens on a KvManager hit but runner miss

If `KvManager` signals a prefix hit but the runner's `prefix_cache` has no
snapshot (LRU eviction, first-time warm-up, or restart), `restore_reused_prefix_state`
calls `warm_reused_prefix_without_cache`: a full re-prefill of just the
shared prefix tokens. The request still skips sampling for those tokens
(KvManager has already allocated them), but no GPU state shortcut is taken.

MLX runner route metadata keeps that distinction visible:

| Key | Meaning |
|---|---|
| `ax_mlx_prefix_cache_hits` | Physical prefix snapshot restored |
| `ax_mlx_prefix_cache_misses` | Cache was eligible but no snapshot was present |
| `ax_mlx_prefix_cache_blocked` | Aggregate count for blocked snapshot restore/store |
| `ax_mlx_prefix_cache_blocked_policy_disabled` | Prefix cache policy disabled by size/count limits |
| `ax_mlx_prefix_cache_blocked_unsupported_layout` | Model cache layout cannot be snapshot-restored safely |
| `ax_mlx_prefix_cache_blocked_trim_failure` | Snapshot trim failed while storing a prefix |
| `ax_mlx_prefix_cache_warmup_tokens` | Reused prefix tokens re-prefilled by the runner |
| `ax_mlx_prefix_cache_reused_tokens` | Tokens restored from a physical snapshot |
| `ax_mlx_prefix_cache_stores` | Prefix snapshots stored after request progress |
| `ax_mlx_prefix_cache_evictions` | Prefix snapshots evicted by the runner LRU policy |
| `ax_mlx_prefix_cache_entries` | Current runner prefix snapshot entries |
| `ax_mlx_prefix_cache_bytes_kib` | Current runner prefix snapshot footprint |
| `ax_mlx_prefix_cache_demotions` | Native L1 removals (evictions and same-key replacements) demoted (serialized) into the portable in-memory store instead of dropped (ADR-016) |
| `ax_mlx_prefix_cache_demoted_bytes_kib` | Serialized bytes retained via demote-on-evict, rounded to KiB |
| `ax_mlx_prefix_cache_demotion_skips` | Native removals that kept the drop behavior (kill switch off, portable policy disabled, oversized or unserializable snapshot, already-resident snapshot, or portable budget refusal) |

Native SDK route retention preserves the maximum observed prefix-cache hit,
native-hit and disk-hit counters across later steps, and keeps the latest
nonzero restore source. Repeated route snapshots do not add hits. Cache entry
and byte gauges retain the latest observation. Steps that already own request
KV do not emit another restore/value-decision event. These retained route
observations are not sums of batch-level deltas attributed to one request.

## Exact Replay on Linear-Attention Models

A cold prefill on a linear-attention model (Qwen 3.5/3.8 hybrids) splits the
prompt at its last block boundary, stores the cache captured there, and runs
the partial block after it as its final step. A later request with the same
prompt claims exactly that boundary. The runner restores the boundary snapshot
and runs only those last tokens, which repeats the cold final step at the same
position and shape, so the first token matches the cold run. Other warm
restores still floor onto the prefill-chunk grid and replay the claimed tokens
above the rung. On the M5 Max with Qwen 3.8 27B, replay TTFT of a 12K-token
prompt fell from about 1.6 s to about 0.2 s, and of a 25K-token prompt from
about 1.3 s to about 0.3 s, with replies identical to the cold run.
`AX_MLX_PREFIX_BOUNDARY_REPLAY=0` restores the grid floor for these replays.

The cold run also keeps its end-of-prompt state, keyed by the whole prompt,
with its greedy first token and the DFlash2 prompt rows. A greedy request with
the byte-identical prompt restores that state and emits the stored token
without running the partial block at all.

A text-only greedy request (temperature 0, no logits processors) keeps the end
of its prompt as that end-of-prompt state alone. Its cold prefill does not
split at the last block boundary: it runs the schedule of an uncached prefill,
still capturing the grid rungs it crosses, and stores no boundary snapshot.
Its replay restores the end-of-prompt state, or, when that state is missing,
floors onto a grid rung like any other warm restore; it never starts from a
block boundary, including one a sampled request stored, because its cold run
did not compute the partial block as a step of its own. Which schedule a
request takes depends only on the request, the model and the host, so its
warm run always repeats its cold run. Requests that sample or use logits
processors keep the split and the boundary replay described above.

The split cost a single-row step plus a forward of 1 to 15 rows on every cold
unaligned prompt. On the MacBook Pro M5 Max 128 GB with Qwen 3.8 27B MXFP4,
cold first-token time of a greedy request:

| Prompt tokens | Boundary split | End-of-prompt state only | Prefix cache off |
|---:|---:|---:|---:|
| 17 | 146 ms | 88 ms | 88 ms |
| 31 | 200 ms | 93 ms | 94 ms |
| 127 | 272 ms | 167 ms | 167 ms |
| 131 | 229 ms | 216 ms | 217 ms |
| 257 | 338 ms | 329 ms | 339 ms |
| 1,498 | 1,609 ms | 1,516 ms | 1,502 ms |

Hosts without the Neural Accelerator (M3, M4, M2) keep the split for a prompt
that ends 1 to 7 tokens past a multiple of 32. MLX's quantized matmul works in
32-row tiles there and a partly filled tile costs a whole one, so the split,
whose head ends on the tile, is the cheaper schedule for those prompts. On the
Mac mini M4 Pro 64 GB with the same pack:

| Prompt tokens | Boundary split | Shipped schedule | Schedule taken |
|---:|---:|---:|---|
| 17 | 379 ms | 264 ms | end-of-prompt state only |
| 31 | 573 ms | 271 ms | end-of-prompt state only |
| 33 | 388 ms | 388 ms | boundary split |
| 63 | 824 ms | 513 ms | end-of-prompt state only |
| 97 | 932 ms | 887 ms | boundary split |
| 127 | 1,352 ms | 1,049 ms | end-of-prompt state only |
| 143 | 1,374 ms | 1,266 ms | end-of-prompt state only |
| 257 | 2,166 ms | 2,108 ms | boundary split |

Rows that take the split differ only by run-to-run variation (that host
carried other work during the measurement). Without the rule the unsplit
schedule read 495 ms at 33 tokens and 2,253 ms at 257.

The cost of this choice is the replay that misses the end-of-prompt state: a
greedy prompt whose state was evicted, or one that changes only its last 1 to
15 tokens, now recomputes from the rung below (the whole prompt under 1,024
tokens) instead of the partial block. On the same host a 1,498-token greedy
prompt with its last three tokens changed replays in 518 to 557 ms from the
1,024-token rung where the boundary replay took 93 to 97 ms; the exact repeat
with its state resident still runs no forward (1 ms). Replies were compared on the real pack over 48 forced tokens for
exact repeats, tail edits, one-token tails, follow-up turns, a greedy request
after a sampled one stored a boundary snapshot and a sampled request after a
greedy one: every reply equals its cold reply. `AX_MLX_PREFIX_END_STATE_ONLY=0`
restores the split for every request.

On these models the in-memory store keeps both snapshots live: a clone of the
cache whose MLX buffers are shared and immutable, instead of a serialized
copy. A store no longer serializes the cache and a hit no longer deserializes
it, which was about 1.6 GB at 25K tokens on the 27B. The byte budget charges a
live entry the same as its serialized form, and the disk mirror still
serializes. Together, on the M5 Max with Qwen 3.8 27B, exact-replay TTFT is
22 ms at 1K tokens, 29 ms at 12K and 39 ms at 25K, with replies identical to
the cold run. `AX_MLX_PREFIX_LIVE_SNAPSHOT=0` restores serialized snapshots and
the partial-block replay.

### Flash Next

Flash Next without MTP (the default, and `--mlx-mtp-policy disabled`) reuses a
stored prefix only as a whole prompt with its greedy first token, so that a
warm reply is the cold reply. A snapshot inside a prompt could never be
restored there, and the runner does not stop a prefill to take one: a cold
prompt runs the schedule of an uncached prefill. Before 2026-11-25 it split
every unaligned prompt at its last block boundary and serialized the state
captured there (about 250 MB whatever the prompt length), which cost 65 to
150 ms of first-text latency on the M5 Max for a snapshot no request could
read.

With MTP requested the boundary snapshot is used, and the cold prompt is
split at the boundary as on the other linear-attention models, so that a warm
reply is the cold reply.

Taking that snapshot inside the forward that crosses the boundary, instead of
splitting the prompt there, was built and measured on 2026-11-25 and not
shipped. It saved 50 to 130 ms of cold first text on the M5 Max, and a
real-pack test showed it breaks the equality above:

- The cold request computes the rows after the boundary together with the
  rows before it, and a request that restores the snapshot computes them as a
  forward of their own. On a low-margin prompt the two pick different first
  tokens.
- The captured state equals the state of a prefill that stops at the boundary
  bit for bit only while both forwards use the same matmul tiling. MLX 0.32.4
  changes the tiling of a dense matmul when rows times output width reaches
  2^20, which for this model is at 103, 205, 1,639 and 2,048 rows; a prompt and
  its boundary on opposite sides of one of those differ by rounding.

## Value-Priced Restore and Semantic Cuts (Opt-In)

Two further prefix features are opt-in and both default off. They are resolved
once per process in `ax-engine-core` so the request edge and the MLX runner
agree: the edge must not pay to derive cut hints when the runner would ignore
them, and the runner must not build a cut plan for a request that carries none.
The truthy set is `1`, `true`, `yes`, or `on` (trimmed, case-insensitive);
unset, empty, `0`, `false`, `off`, `no`, and junk all keep the feature off.

| Variable | Default | Effect |
|---|---|---|
| `AX_MLX_PREFIX_RESTORE_VALUE` | off | Ranks restore candidates by the prefill time they save minus their incremental restore cost, and restores only a candidate that beats the prefix the scheduler claim would restore anyway. Candidates must be strictly longer than that baseline and must clear a 10 ms safety margin; unknown cost inputs fail closed to the baseline, and ties prefer the longer prefix. |
| `AX_MLX_PREFIX_SEMANTIC_CUTS` | off | Captures in-place snapshots at assistant-message starts supplied by the request edge, so a later turn can restore from a conversational boundary rather than only the terminal anchor or the block-aligned prefix. |

`AX_MLX_PREFIX_RESTORE_VALUE` compares the fresh prefill cost of the candidate
against the baseline (`benefit(p) = [C(p) - C(b)] - [restore_us(p) -
restore_us(b)]`), charging only the *incremental* restore cost because both
restores pay their own materialization. It only chooses among snapshots that
already exist, so it **never changes the emitted text**; with the switch off,
the historical longest-prefix decision is unchanged.

`AX_MLX_PREFIX_SEMANTIC_CUTS` is partition-changing and remains opt-in.
For linear-attention text prefill, accepted assistant-turn starts (at least
256 tokens apart) and fixed prefill-grid boundaries execute in increasing
order. Execution keeps earlier boundaries when a conversation grows; retention
keeps the three most recent semantic cuts and the last grid checkpoint. A
terminal anchor is a lookup candidate only when it was an execution boundary.
The disabled path keeps its existing prefill schedule.

Cache identity includes the partition version, configured chunk sizes and the
accepted boundaries through each checkpoint. Different turn hints therefore
miss instead of restoring recurrent state produced under a different partition.
A prefill handoff checkpoint publishes only when the request's last prefill
item ended at one of these boundaries with the partition intact; a scheduler
split elsewhere is a counted unsupported checkpoint.
Cold/warm comparisons must use the same execution settings; equality with a
switch-off run is not implied. Restore-value only selects existing snapshots.

Eligible DFlash2 requests also retain a detached BF16 prompt tail in RAM prefix
snapshots. The tail is bound to the target instance, drafter content identity
and exact token offset; its bytes count against the cache budget and eviction
releases it with the trunk. A compatible RAM hit resumes prompt capture and
DFlash2 decoding. Missing or incompatible tails, including disk-only restores,
keep the existing direct fallback. This does not enable MTP by default.

Both features ride the same durable identity. The disk key is canonical
schema **v4** (`ax.mlx.disk_prefix_key.v4`), which additionally commits to the
resolved KV quantization, the KV storage dtype, and the execution signature
(arithmetic route, prefill split strategy, MLX/GPU identity, and, when any
tracked switch leaves its shipped default, a numerics tier). A v3 key can
never alias a v4 key, so upgrading is a natural miss rather than a restore of
state produced under a different execution contract.

The numerics tier is a suffix, `;numerics=<tokens>`, appended to the execution
signature and to the in-memory L1 layer layout. Tokens name only deviations
from the shipped defaults (indexed QSA prefill, a tiled outer prefill chunk,
the decode block key, device-select kills whose float order can change a
subnormal or tie, fused prefill paths that are not bit-identical, the MoE
router and GeGLU expert block, a non-512 long-prompt chunk, batched-projection
row-exact mode, f32-attention kills, Gemma assistant-MTP exactness kills,
relaxed Qwen MTP, an explicit Qwen exact-profile kill, the Qwen3
narrow-softmax kill, the Flash Next prefill expert-sort kill, padded QSA
attention, GatedDelta and linear-attention chunk routes, MLA chunk overrides,
a dequant-dense or bit-width overlay, a NAX attention kill on a host that
would use it, native causal SDPA, fused FFN graphs that are not bit-identical, prefill
GEMM shape and dtype changes, decode kernels without a bit-exact proof,
the packed MoE SwiGLU kill, dense activation kills that lack a bit-exact test
(`AX_MLX_GEGLU_MUL_METAL`, `AX_MLX_DENSE_SWIGLU_PACKED_METAL`), projection-packing
kills, padded batched prefill, and an activation dtype that differs from the auto
policy). Packed GeGLU adds no token: the same kernel is bit-exact in
`packed_geglu_metal_matches_direct_geglu_for_bf16_packed_gate_up`. Switches with
a named bit-exact test, placement and scheduling switches, and
`AX_MLX_PREFIX_RESTORE_VALUE` (it never changes text), add no token. When
every tracked switch is at its shipped default the suffix is omitted, so the
signature bytes and the v4 key bytes stay the same as before the tier existed.
A process running `exact` therefore still hits a snapshot it wrote under the
default switches, and a snapshot written with any of those switches changed
misses in both L1 and on disk. `--mlx-numerics fast` turns indexed QSA prefill
on unless the environment sets that switch, which is itself a non-default
tier.

Telemetry: `ax_mlx_prefix_cache_semantic_cut_snapshots` counts stored
semantic cuts, and the value path reports each decision separately as
`ax_mlx_prefix_cache_restore_value_semantic_cut`,
`ax_mlx_prefix_cache_restore_value_priced_restore`, or
`ax_mlx_prefix_cache_restore_value_ram_baseline`.

## Disk-Durable Prefix Cache (Opt-In)

The MLX runner can add a second, file-backed prefix-cache tier below the
in-memory `prefix_cache`. This is disabled by default. When enabled, the runner
stores serialized `MlxKVCache` snapshots as `.axkv` files so a process restart
or another local process can restore a validated prompt prefix without repeating
the full cold prefill.

The disk layer is additive:

1. The scheduler still discovers logical prefix reuse through `KvManager`.
2. The runner first checks the in-memory snapshot cache.
3. If L1 misses and `AX_MLX_PREFIX_CACHE_DIR` is set, the runner probes the
   `.axkv` store.
4. A disk hit restores the KV snapshot, repopulates L1, and records disk-cache
   telemetry.
5. A miss, corrupt entry, version mismatch, unsupported layout, or disabled disk
   layer falls back to the existing L1-only or warmup path.

### Configuration

| Environment variable | Default | Meaning |
|---|---:|---|
| `AX_MLX_PREFIX_CACHE_MAX_BYTES` | model-aware | In-memory (L1) snapshot byte budget. Unset: room for six snapshots of an 8,192-token prompt for the loaded model (about 3.9 GiB for Qwen 3.8 27B: 64 KiB/token of KV plus ~147 MiB of linear state) or, once the session aligns the KV pool, two snapshots of the pool's full context if that is larger (65,536 tokens with `--total-blocks 4096`: about 8.3 GiB for the 27B), capped at one eighth of unified memory, never below 512 MiB. Without the context term a single 40k-token snapshot left no room for the previous turn's rung and every later agent turn re-prefilled (2026-10-31). Any explicit value, including `0`, is used as is. |
| `AX_MLX_PREFIX_CACHE_MAX_ENTRIES` | 64 | In-memory (L1) snapshot entry budget. |
| `AX_MLX_LINEAR_PREFIX_GRID_RUNG` | on | Linear-attention models also store a snapshot at the last prefill-chunk grid rung of every prefill item that starts on the grid, and a warm restore floored onto a rung with no snapshot steps down the grid to the nearest stored rung and replays the claimed tokens above it, so sibling prompts and follow-up turns hit. `0` disables both. |
| `AX_MLX_PREFIX_CACHE_DIR` | unset | Enables the disk tier and selects the local cache directory. Empty or unset disables the disk tier. |
| `AX_MLX_PREFIX_CACHE_DISK_DISABLED` | unset | Kill switch. When truthy, disables the disk tier even if `AX_MLX_PREFIX_CACHE_DIR` is set. |
| `AX_MLX_PREFIX_CACHE_DISK_MAX_BYTES` | 8 GiB | Aggregate byte budget. Invalid/blank → default; explicit `0` disables the tier. |
| `AX_MLX_PREFIX_CACHE_DISK_MAX_ENTRIES` | 1024 | Aggregate entry budget. Invalid/blank → default; explicit `0` disables the tier. |
| `AX_MLX_PREFIX_CACHE_DISK_ADMISSION` | `adaptive` | `adaptive`, `always` (diagnostic), or `disabled`. |
| `AX_MLX_PREFIX_CACHE_DISK_MIN_PREFIX_TOKENS` | 2048 | Adaptive hard floor on prefix length (provisional until promotion cost curves). |
| `AX_MLX_PREFIX_CACHE_DISK_MAX_ENTRY_BYTES` | `min(512 MiB, max_bytes/4)` | Reject one entry before write when estimate exceeds this. |
| `AX_MLX_PREFIX_CACHE_DISK_MIN_SAVINGS_US` | 10000 | Minimum predicted one-hit TTFT saving after lifecycle costs (provisional). |
| `AX_MLX_PREFIX_CACHE_DISK_IO_CHUNK_BYTES` | 4 MiB | Streaming outer-read staging chunk (clamped 64 KiB..16 MiB). |
| `AX_MLX_PREFIX_CACHE_DISK_WRITE_QUEUE_DEPTH` | 2 | Snapshot-sized background write jobs (clamped 1..8). |
| `AX_MLX_PREFIX_CACHE_DISK_SHUTDOWN_DRAIN_MS` | 5000 | Best-effort writer drain before detaching unfinished I/O. |
| `AX_MLX_PREFIX_CACHE_DISK_PAGE_STORE` | unset/off | Experimental: publish immutable content-addressed payload pages and an atomic `.axkv` manifest instead of one monolithic payload. New writes only; existing page manifests remain readable when turned off. |
| `AX_MLX_PREFIX_CACHE_DISK_PAGE_BYTES` | 4 MiB | Page payload size, clamped to 64 KiB..16 MiB when read from the environment. |
| `AX_MLX_PREFIX_CACHE_DISK_PAGE_GC_GRACE_MS` | 60000 | Grace before mark-and-sweep removes blobs not referenced by any validated manifest. |

The cache assumes a **local** filesystem with cooperative writers. Writers use a
directory-level advisory lock on `.axkv.lock`; readers remain lock-free and rely
on atomic rename plus entry checksum validation. Network filesystems and
hostile multi-tenant hosts are unsupported.

**Security note:** cache files hold prompt-derived activations (not raw prompt
text). New roots use owner-only modes (`0700` / `0600`). Treat the directory as
sensitive local state; encryption at rest is not yet provided.

### File and Integrity Contract

Each entry is named by the SHA-256 of canonical key schema **v4** bytes and uses
the `.axkv` extension. Outer file format **v3** stores:

- `AXKV` magic and file version `3` (v1/v2 are clean misses);
- fixed header with flags, lengths, entry SHA-256 (key + semantic fields + payload),
  optional greedy prefill token, and producer cost metadata;
- embedded canonical key bytes for collision detection;
- either serialized `MlxKVCache` payload **v4**, or (flag bit `1`) a validated
  page manifest naming domain-separated SHA-256 `.pages/*.axpg` blobs.

Page-mode writes publish and fsync missing immutable blobs before atomically
publishing the `.axkv` manifest. Identical blobs are stored once. The manifest
binds the complete canonical key, original payload length and hash, ordered page
hashes and lengths. Native restore streams those pages directly into the v4
deserializer and rejects missing, symlinked, truncated, reordered, corrupt, or
trailing data. GC derives reference counts by scanning validated manifests;
unreferenced blobs are removed only after the configured grace period. Byte
budgets count unique referenced page bytes once plus manifest bytes.

Readers fail closed. Truncation, stale version, mismatched key bytes, checksum
failure, or missing content-derived model artifact fingerprint yields a miss.
The runner never continues with partial KV state. Decode never performs
filesystem I/O against an `.axkv` file.

### Experimental hardware SHA-256 build

For an Apple Silicon comparison build, use
`cargo build --release -p ax-engine-server --features accelerated-sha2`.
This opt-in Cargo feature enables the hardware-dispatched SHA-2 backend of
the existing RustCrypto dependency. Cargo unifies that dependency feature
across the build. The default build uses the existing backend. Both compute
the same disk key and verify the same stored SHA-256 digest.

### Measuring a disk restore during active decode

Use a dedicated server with two request slots, a content-identified model pack
and a private disk cache directory. Prime the long input, wait for its durable
write, then restart the server with the same pack, cache directory and runtime
settings. Run the second command after the restart.

```sh
python scripts/probe_disk_prefix_overlap.py --model-id "$MODEL_ID" --prime --output prime.json
python scripts/probe_disk_prefix_overlap.py --model-id "$MODEL_ID" --primed prime.json --output mixed.json
```

The mixed trial submits the long request after the short request emits its
first output chunk. Its receipt includes the short request alone, both mixed
streams, the long request's time to first token, and the full lengths of the
short stream's chunk gaps intersecting that interval. Each gap also records
its portion inside the interval. A successful trial
requires matching control token IDs, a confirmed L2 restore and short-stream
output on both sides of the interval. These are client timings. Use a fresh
server per trial to clear L1. The OS may retain file pages across restarts.

To compare physical prefix correctness between two builds, run
`scripts/verify_prefix_reuse_equivalence.py` on a known-good build with
`--record-warm --output reference.json`. On the candidate build pass
`--warm-reference reference.json --output candidate.json` with the same
model, corpus, mode, token budget, seed and padding. Both invocations hash
the pack and check that the cold controls did no physical restore. Every warm prompt must hit the same physical tier and prefix length and
produce identical warm output token IDs. Use `--pad-to-block-size` to select
a restore boundary supported by the pack.

### Disk Telemetry

When the disk tier is active, route metadata can include:

| Key | Meaning |
|---|---|
| `ax_mlx_prefix_cache_disk_hits` | Disk entry restored successfully. |
| `ax_mlx_prefix_cache_disk_misses` | Disk tier was eligible but no valid entry was restored. |
| `ax_mlx_prefix_cache_disk_store_enqueued` | Background store accepted onto the write queue (not yet durable). |
| `ax_mlx_prefix_cache_disk_store_committed` | Durable publish completed (may be attributed to a later request). |
| `ax_mlx_prefix_cache_disk_store_commit_failed` | Background or inline durable write failed. |
| `ax_mlx_prefix_cache_disk_store_dropped` | Queue full; L2 store skipped without blocking prefill. |
| `ax_mlx_prefix_cache_disk_inserts` | **Durable** commits only (legacy name; same as committed). |
| `ax_mlx_prefix_cache_disk_insert_bytes_kib` | Durable serialized bytes, rounded to KiB. |
| `ax_mlx_prefix_cache_disk_evictions` | Files removed by post-insert eviction. |
| `ax_mlx_prefix_cache_disk_admitted` / `_admission_rejected` / `_admission_reason_code` | Closed admission decisions. |
| `ax_mlx_prefix_cache_disk_*_wall_us` / `_bytes_read_kib` | Restore stage timings when L2 is exercised. |

These counters are separate from the in-memory `ax_mlx_prefix_cache_hits` /
`misses` counters. A request can miss L1 and hit L2; that is the expected
cross-restart path. Enqueue is not a durable write: prefer
`disk_store_committed` / `disk_inserts` for commit evidence.

### Validation Evidence

Current checked-in disk-prefix-cache evidence (correctness only; not a
performance promotion gate):

| Artifact | Coverage | Result |
|---|---|---|
| `benchmarks/results/profiling/disk-prefix-cache-cross-restart/gemma4-e2b-2026-05-14.json` | Gemma 4 E2B, standard FA + sliding window | PASS, 2/2 token-exact, 2 phase-B disk hits |
| `benchmarks/results/profiling/disk-prefix-cache-cross-restart/qwen35-9b-2026-05-14.json` | Qwen3.5-9B, hybrid MLA + linear attention | PASS, 2/2 token-exact, 2 phase-B disk hits |
| `benchmarks/results/profiling/disk-prefix-cache-cross-restart/glm47-flash-2026-05-14.json` | GLM-4.7-Flash, pure MLA | PASS, 2/2 token-exact, 2 phase-B disk hits |
| `benchmarks/results/profiling/disk-prefix-cache-stress/2026-05-14-m3b-stress.json` | 4 worker processes over overlapping keys plus `max_entries=2` eviction pressure | PASS, zero corruption load failures, zero read misses, 3 evictions |

Reusable commands:

```bash
PYTHONPATH=python python3 scripts/verify_disk_prefix_cache_cross_restart.py \
  --model-id gemma-4-e2b-it-4bit \
  --mlx-artifacts-dir .internal/models/gemma-4-e2b-it-4bit \
  --output benchmarks/results/profiling/disk-prefix-cache-cross-restart/gemma4-e2b-2026-05-14.json

cargo run -p ax-engine-microbench --bin disk-prefix-cache-stress -- \
  --output benchmarks/results/profiling/disk-prefix-cache-stress/2026-05-14-m3b-stress.json
```

The stress artifact validates the cache primitive, not a long-running
multi-user AX server soak. Keep production-serving performance claims behind a
separate promotion artifact with cold/warm filesystem methodology, stage
timings, and model-family gates.

### Snapshot path support matrix

`restore_reused_prefix_state` and `store_prompt_prefix_snapshots` gate the
physical snapshot path by architecture and request mode. Coverage as of
ADR 0018 Strategies 1–3, the slice-8 MLA fix, and the default-on MLA
warm-extend restore path:

| Architecture        | Models                  | warm_repeat (Decode)        | warm_extend (Prefill)                      | store constraint           |
|---------------------|-------------------------|-----------------------------|--------------------------------------------|----------------------------|
| Standard FA         | (none in current tier)  | snapshot path               | snapshot path                              | every block boundary       |
| Linear attention    | Qwen3.5, Qwen3.6        | snapshot path               | snapshot path                              | full prefix, block-aligned |
| Sliding window      | Gemma 4 E2B             | snapshot path               | snapshot path                              | full prefix, block-aligned |
| MLA                 | GLM-4.7-Flash           | snapshot path               | **default snapshot path** (see notes)      | full prefix, block-aligned |

Two store-side constraints apply to all non-FA architectures:

- **Full prefix only.** Intermediate-block snapshots are unsound because
  `MlxKVCache::trim_to` cannot roll back per-layer recurrent state
  (linear), nor a rotated sliding window (sliding-window). A physically
  rotated cache is never a portable L1/L2 snapshot, even at the full logical
  length: a later warm extension may enter an ordered multi-token prefill
  route. Stores fall back to `record_blocked_trim_failure` when these are
  attempted.
- **Block-aligned prompts only.** When `available_tokens %
  block_size_tokens != 0`, the store is skipped (also as
  `blocked_trim_failure`) because `trim_to(full_block_tokens)` would
  otherwise leave `(seq_len, recurrent_state)` inconsistent.

Linear-attention models work around both constraints by capturing the cache
mid-prefill instead of trimming it. An unaligned prompt is split at its
largest block-aligned boundary. Every prefill item that starts on the
prefill-chunk grid is also split at the last grid rung strictly before its
end (`AX_MLX_LINEAR_PREFIX_GRID_RUNG`, default on). The rung is the length a
later multi-token warm extension restores: restore floors every such
extension to the cold chunk grid, and when the floored rung has no snapshot
(the longest probed prefix is usually the previous turn's end-of-prompt
boundary) it steps down the grid to the nearest stored rung and replays the
claimed tokens above it at their real positions. Without the rung, a sibling
prompt that shares a long prefix, or a follow-up chat turn, finds only the
boundary snapshot and misses; capturing it only in the item that completed
the prompt left multi-turn agent sessions re-prefilling every follow-up
after the first (27B, 2026-10-31). Both splits fall on boundaries the cold
prefill already crosses, so the chunk shapes and the cold result do not
change. The rung is skipped when the request chunk differs from the restore
grid (a clamped long-prompt chunk), when the item does not start on the grid,
when it equals the block-aligned boundary, or when it is the length the
request itself just restored.

**MLA warm_extend is default-on.** Historical fp drift on MLA + Prefill came
from shape-dependent SDPA kernel selection: a large cold chunk and smaller
warm-extend chunks could diverge at the same absolute positions. The fix is
**matched-trail chunking (R2)**:

- warm-extend after a restore uses `MLA_DEFAULT_PREFILL_CHUNK` (16, aligned
  to the prefix-cache block size) via `fastpath::resolve_prefill_chunk`;
- cold prefill defaults to the **same** chunk so store producers and cold
  baselines share one SDPA shape trail (see
  `fastpath::resolve_mla_cold_prefill_chunk`);
- optional `AX_MLX_MLA_COLD_PREFILL_CHUNK=N` re-enables a larger cold chunk
  for throughput experiments only — it can re-open warm_extend drift and
  must be re-validated with `check-prefix-reuse-equivalence.sh`.

MLA stores the **largest block-aligned** prefix even when the live prompt is
unaligned (`trim_to` is sound for MLA latent/k_pe), so multi-turn sessions
keep producing snapshots after the first turn. Linear attention still
requires exact full-prompt alignment (or a mid-prefill boundary capture).

Restore is enabled by default. The defensive kill switch
`AX_DISABLE_MLA_PREFIX_RESTORE=1` re-engages the historical
`mla_extend_unsafe` gate that refuses Prefill-mode snapshot restore and falls
through to warmup recompute. Do **not** document
`AX_ALLOW_MLA_PREFIX_RESTORE` as required for the default path.

Checked-in multiturn evidence:

- bugfix (blocked path):  
  `benchmarks/results/profiling/kv-long-context/glm47-flash-4bit-multiturn-fix-final-2026-05-14.json`
  — 0 physical hits, TTFT grows across turns;
- default-on fix:  
  `benchmarks/results/profiling/kv-long-context/glm47-flash-4bit-multiturn-mla-fixed-2026-05-14.json`
  — 10 physical hits, 18,496 reused tokens, last-turn TTFT drops.

Functional multi-turn reuse is supported on this GLM MLA path. That is **not**
a claim of cold-prefill latency parity with Qwen/Gemma; cold TTFT under the
aligned chunk path remains an active throughput surface (see
`docs/designs/kv-weak-surfaces-2026-07-14.md` Track A / PR2).

### Reading the telemetry — operator cheat sheet

For a single request, the (hits, misses, warmup_tokens,
blocked_*) tuple identifies which code path served the warm reuse:

| Observed                                                                 | Path taken                                                | Action |
|--------------------------------------------------------------------------|-----------------------------------------------------------|--------|
| `hits ≥ 1, misses = 0, warmup_tokens = 0, blocked = 0`                   | Snapshot restored (best case)                             | none — working as designed |
| `hits = 0, misses ≥ 1, warmup_tokens > 0, blocked = 0`                   | Snapshot was eligible but absent (LRU evicted or first encounter); warmup path replayed | normal in cold starts; investigate if persistent on hot prompts (cache may be undersized) |
| `hits = 0, blocked ≥ 1, blocked_unsupported_layout ≥ 1, warmup_tokens > 0` | Snapshot path refused for this layout/mode (kill switch, unsupported architecture, or residual gate) | With default env, **not** expected on GLM MLA warm_extend; check `AX_DISABLE_MLA_PREFIX_RESTORE` and model layout support |
| `hits = 0, blocked ≥ 1, blocked_policy_disabled ≥ 1`                     | Prefix cache disabled by size/count policy                | check policy config; either intentional or undersized cache |
| `hits = 0, blocked ≥ 1, blocked_trim_failure ≥ 1, stores = 0`             | Linear (exact-align) or trim refused (e.g. rotated ring); store skipped | Linear: pad/align prompts or use boundary capture. MLA should store largest aligned prefix — investigate if this fires often on GLM multi-turn |
| `hits = 0, misses = 0, warmup_tokens = 0, blocked = 0`                   | KvManager did not signal a logical prefix hit — engine had no matched prefix to forward to the runner | check `prefix_reused_blocks` (engine-level) — likely first encounter, or prompt is shorter than `block_size_tokens` (16) |

`prefix_cache_path` describes the core logical source:
`retained_prompt_prefix_cache`, `live_request_share`, or
`mixed_live_and_retained`; `metadata_lookup` means no logical share was
adopted. It does not by itself prove physical MLX restoration. Use
`ax_mlx_prefix_cache_native_hits`, `ax_mlx_prefix_cache_reused_tokens`, and
`ax_mlx_prefix_cache_warmup_tokens` for that distinction.

### Validated hot-prefix evidence

The current positive physical-reuse artifact is the Qwen3.5 9B warm-repeat
equivalence run:

- Artifact:
  `benchmarks/results/inference/mlx-inference/2026-05-13-hot-prefix-w2/equivalence-gate/warm_repeat/qwen3-5-9b-2026-05-13.json`
- Schema: `ax.prefix_reuse_equivalence.v1`
- Model: `Qwen3.5-9B-MLX-4bit`
- Result: PASS, 5/5 prompts matched token-exactly.
- Warm physical snapshot hits: 5.
- Warm physical reused tokens: 176.
- Warmup tokens on the claimed hit path: 0.
- Warm misses: 0.

This supports a positive product claim that AX Engine restores physical MLX
prefix snapshots on the Qwen warm-repeat path. It does not claim a long-prompt
TTFT win by itself: the equivalence corpus is intentionally short and
correctness-focused. Longer hot-prefix TTFT claims need a separate latency
artifact with the same physical-hit counters.

### Correctness regression gate

Any change that loosens `prefix_cache_supported()`, modifies
`store_prompt_prefix_snapshots`, or alters `restore_reused_prefix_state`
must keep this gate green:

```bash
AX_ENGINE_MLX_MODEL_ARTIFACTS_DIR=<model> \
  bash scripts/check-prefix-reuse-equivalence.sh
```

The wrapper builds a fresh `maturin develop` venv and runs
`scripts/verify_prefix_reuse_equivalence.py` in BOTH `--mode warm_repeat`
AND `--mode warm_extend` with `--pad-to-block-size 16`. Both must
produce 5/5 token-exact matches between a cold baseline and the warm
path. Exit 0 on full PASS, exit 3 on any divergence.

The gate is wired into `.github/workflows/ci.yml` as
`Run prefix-reuse equivalence regression gate`, gated on the same MLX
artifacts availability step as the other model-dependent smoke checks.
Rotating the mounted model across Qwen / Gemma / GLM rotates the
covered architecture (linear / sliding-window / MLA) automatically.

---

## Model-Specific Cache Variants

### Standard attention (most models)

`LayerKV`: full buffer `[1, n_kv_heads, capacity, head_dim]` with
`last_k_view` / `last_v_view` cached after each append to avoid duplicate
slice kernel dispatch on the same decode step.

### Gemma4 rotating sliding window

`append_rotating_retained_window` writes circularly into a window-sized buffer.
On the first decode call that exceeds the window size, the buffer is shrunk to
`[1, n_kv_heads, window_size, head_dim]` and subsequent writes wrap around.
This path is enabled by default for rollback-free direct greedy decode and can
be disabled with `AX_MLX_ROTATING_SLIDING_DECODE=0`.

`trim_to` refuses rollback when `rotating_window` is active — circular state
cannot be trivially restored to an earlier position. Prefix store/restore also
checks `has_rotated_sliding_layers()` and recomputes rather than serializing a
slot-ordered cache.

Gemma4 also has KV-shared layers (layers 24–41) that reuse the previous
layer's K and V. `peek_source_kv()` returns `last_k_view` / `last_v_view`
from the source layer's `LayerKV`, avoiding a duplicate slice kernel dispatch
for each shared layer (~0.5 ms/step at 42 shared layers).

Continuous batched decode has no KV-source path: a model with KV-shared
layers is rejected structurally at load (`kv_shared_layers`, see
`StructuralCapabilities::batched_decode_structural_rejections`) and stays on
the per-item path, so no request can reach the batched forward's
`kv_source.is_none()` backstop assert.

### GLM MLA (compressed cross-attention)

`GlmMlaLayerCache` stores:

- `kv_latent`: `[1, 1, T, latent_dim]`
- `k_pe`: `[1, 1, T, rope_dim]`

Standard MHA stores `[1, n_kv_heads, T, head_dim]` per layer. For a typical
128-head, 128-dim model with latent_dim=512 and rope_dim=64, MLA achieves
roughly 14× compression in KV memory.

`append_glm_mla` grows both buffers with the same 256-token chunk strategy.

### Linear attention (Qwen3.5 / Qwen3-Next GatedDeltaNet)

`LinearLayerState` holds `conv_state` and `recurrent_state` for each linear
layer. These are sequential: each token's output feeds the next step's input.

KV seeding therefore requires both an exact attention-cache physical length and
an exact linear-state snapshot. A logical token count alone cannot certify a
Qwen recurrent boundary.

## Runtime memory reporting

Native route telemetry reports logical bytes and physical storage separately:

- `ax_mlx_kv_logical_kib` is the represented logical KV;
- `ax_mlx_kv_capacity_kib` is contiguous attention capacity;
- `ax_mlx_kv_linear_state_kib` is recurrent/convolution state;
- `ax_mlx_kv_paged_pool_slab_kib` is real fixed-slab reservation;
- `ax_mlx_prefix_cache_bytes_kib` is portable in-memory prefix payload.

The server derives physical KV as paged slabs (when present) or contiguous
capacity, plus linear state. It never adds paged logical views to the slab
reservation. `/metrics` exposes this attribution alongside process-wide MLX
active/cache/peak bytes and current host RSS; see
[Server — Idle eviction and metrics](SERVER.md#idle-eviction-and-metrics).

`collect_eval_refs` includes these arrays so they are materialized every step.
`trim_to` deliberately does not reset them — there is no correct way to restore
an intermediate recurrent state from a token-index boundary alone.

---

## Compressed KV (retired)

The experimental compressed-KV runtime path (shadow storage plus the fused
compressed-decode route) was retired in favor of the durable tiered prefix
cache (ADR-002). Native uncompressed KV is the only decode behavior.
Historical quality and microbench artifacts remain under
`benchmarks/results/` for provenance only.

---

## Memory Pressure and Scheduling Interaction

`KvManager` surfaces memory pressure in two ways:

- `memory_pressure()` reports `kv_low_free_blocks:<allocatable>/<total>` when
  allocatable blocks drop below the low-water mark. The allocatable count is
  fused: raw free blocks plus sole-owner cached blocks that allocation can
  evict on demand, so a full-but-reclaimable pool does not report pressure.
- `memory_pressure()` reports `kv_exhausted` when nothing is allocatable —
  no free blocks and no evictable (sole-owner) cached blocks.
- `allocate()` evicts sole-owner cached blocks on demand when raw free blocks
  run short, and returns `InsufficientCapacity` if a concrete scheduled item
  still cannot obtain the blocks it needs.

`Scheduler.plan()` reads `SchedulerInput.memory_pressure`:

- `kv_low_free_blocks:*` preserves decode progress and caps new prefill to a
  soft 256-token budget per step, keeping fair multi-prefill active.
- `kv_exhausted` preserves decode progress but defers new prefill work.

This is a front-line throttle, not a complete admission guarantee: a decode or
capped prefill item can still fail concrete KV allocation if the current block
table shape needs more blocks than are available.

When `allocate()` returns `InsufficientCapacity`, the engine in `engine.rs`:

1. Rolls back any prefix sharing that was applied this step.
2. Rolls back any prefix reuse.
3. Marks all newly blocked requests as `BlockedOnMemory`.
4. Calls `scheduler.plan()` a third time, excluding blocked requests.

The practical effect is that the engine may call `scheduler.plan()` up to
three times per step under memory pressure: initial plan → prefix-reuse
re-plan → fallback re-plan after KV allocation failure. The fallback remains
important because scheduler pressure policy is conservative and does not inspect
per-request block-table allocation details.

---

## FA Physical Block Pool and Native Sharing (default OFF)

Track C of
[`docs/designs/kv-weak-surfaces-2026-07-14.md`](designs/kv-weak-surfaces-2026-07-14.md)
introduced the FA-only private block path. ADR-006 adds a second, independently
gated runner-local sharing experiment:

| Item | Status |
|---|---|
| Refcount/COW allocator (`FaBlockPool` / `SharedFaBlockPool`) | Implemented |
| Env opt-in `AX_MLX_FA_KV_BLOCK_POOL` | Present (**default OFF**) |
| Second opt-in `AX_MLX_FA_KV_BLOCK_SHARING` | Present (**default OFF**); requires the base pool flag |
| Third opt-in `AX_MLX_FA_NATIVE_PAGED_ATTENTION` | Present (**default OFF**); diagnostic single-slab decode kernel only, not the preferred serving path |
| Optional `AX_MLX_FA_KV_BLOCK_POOL_MAX_BLOCKS` | Explicit positive ID-slot cap |
| Session geometry align | `MlxRunner::align_fa_block_pool_to_kv(block_size, total_blocks)` from session bring-up |
| Private mode | One pool per request cache; clones share within that ownership domain and COW on write |
| Sharing mode | One pool per `MlxRunner`; pure standard-FA requests and native L1 entries share IDs |
| Native prefix adoption | Exact-token longest compatible prefix, partial matches block-floored, non-consuming clone + trim; serialized L1/L2 remains fallback |
| Pressure reclamation | Evicts runner-local native L1 entries before request-scoped exhaustion; evicted entries demote into the portable serialized store (below) instead of being dropped |
| Demote-on-evict `AX_MLX_PREFIX_DEMOTE_ON_EVICT` | Present (**default ON**); `=0` restores the pre-ADR-016 drop behavior for A/B measurement |
| Unsupported layouts | Sliding / rotating / MLA / linear / diffusion, KV-shared, specialized multimodal, and target-MTP/assistant configurations remain on existing paths |
| Decode attention | Fixed-slab row gather (`take` by same-slab run) feeds MLX SDPA; the third-flag kernel is attempted only for eligible one-slab decode |
| Peek / serialize | Gather dense logical K/V for portable contracts; sharing mode serializes only the largest aligned prefix per store event |
| Pool exhaustion | Demote the affected layer for graph safety, then fail only that request under the hard cap; never abort the process |
| Telemetry | Materialize, exhaustion, native hit/store/eviction, COW, used/shared blocks, fixed-slab count/KiB/grow events, native paged-attention calls/fallbacks |

The fixed-slab gauges are `ax_mlx_kv_paged_pool_slabs`,
`ax_mlx_kv_paged_pool_slab_kib`, and
`ax_mlx_kv_paged_pool_slab_grow_events`. They are max-merged across request
snapshots and benchmark repetitions; summing them would double-count one
runner-wide pool.

With the flag off (production default), all FA layers keep the historical
contiguous per-request buffers. With only the base flag on, each request uses an
isolated pool. With both flags on, eligible requests created by one runner use
one shared allocator and can adopt native prefix blocks with refcount increments;
the first divergent write allocates a unique block before updating its own array.

The compatibility representation allocates one ID per **layer-token block**.
When sharing is enabled and no explicit cap is set, runner alignment therefore
uses `KvManager.total_blocks × model_layer_count` ID slots. An explicit
`AX_MLX_FA_KV_BLOCK_POOL_MAX_BLOCKS` is interpreted directly in layer-block
slots in sharing mode. K/V storage is per layer in fixed arrays shaped
`[32, block_size, n_kv_heads, head_dim]`. Growth appends a slab and never
resizes or copies an existing slab to the configured ceiling. Refcount-zero
rows are reused; each layer cache carries only its ordered physical-ID table.

With an explicit hard cap, the direct pipeline completes the current token
before allocating KV for subsequent decoding. The final available slot can
produce a token or finish the request with EOS. A continuing request reports
exhaustion when its next step needs an unavailable page.

Private mode materializes its block arrays. Two-flag sharing maps IDs to slab
rows, groups the logical row list into maximal same-slab runs, applies one
`take(axis=0)` per run, and reshapes/transposes the lazy result to
`[1, n_kv_heads, T, head_dim]` for MLX SDPA. This is the preferred experimental
route: available Apple measurements and AX's own probe do not justify assuming
a custom page-reading kernel is faster. With the third flag, structurally
eligible single-token decode may attempt the diagnostic Metal kernel only if
all rows are in one slab; multi-slab and failed geometry use gather + SDPA. Disk
serialization emits portable contiguous tensor payloads (optionally split into
immutable L2 payload pages).
Native MLX handles never enter the cross-runner `MlxPrefixCacheStore` or the
disk writer directly. Instead, when a native L1 entry is evicted (LRU pressure
or reclaim-for-restore), demote-on-evict (ADR-016, default ON) serializes the
evicted snapshot and inserts it into the portable in-memory store, subject to
that store's existing `AX_MLX_PREFIX_CACHE_MAX_BYTES` / `_MAX_ENTRIES` budgets
and eviction policy. During scheduler-split prefills, insert-site demotion is
deferred to prompt completion under the same phase gate as portable stores,
and an entry larger than the portable byte budget is refused up front so it
cannot flush healthy entries. Rotated sliding rings and other unserializable
layouts keep the drop behavior. Restore is unchanged: the portable tier is
already consulted between native L1 and disk L2, so a demoted prefix is
restored from a host-RAM copy rather than recomputed on its next reference.
`AX_MLX_PREFIX_DEMOTE_ON_EVICT=0` restores the pre-ADR-016 drop behavior.

On a sharing-enabled store, only the largest block-aligned prompt prefix is
serialized and pinned. A later compatible shorter prompt can clone the larger
native entry and trim the clone at a block boundary; the source entry is not
consumed and remains available to concurrent siblings. This avoids the former
8K/block-16 behavior of constructing 512 progressively larger payloads.

If native L1 misses but serialized L1/L2 hits, an eligible sharing runner
transactionally repages the dense payload into the same shared pool before
adopting it. It reclaims native LRU entries first; if the payload still cannot
fit, the request uses pooled recomputation. A portable restore cannot bypass
the runner-wide block budget.

Do **not** generalize memory or paged-attention performance from allocator tests.
On one Llama-3.1-8B-Instruct-4bit 8K cold/hot/c4 run, fixed-slab sharing was
token-exact and the completed process peaked at 37.3 GiB macOS physical
footprint versus 74.4 GiB for the contiguous baseline. Warm c4 median TTFT was
287.7 ms with zero failures, native-cache warmup, or pool exhaustion. That is
positive one-model experimental evidence, not a default-on or cross-model claim;
the p95 matrix and 60-minute mixed soak still control promotion. Measure
Metal-aware physical footprint in addition to RSS. The native block-table
kernel is diagnostic and is not a promotion gate. Token-exact oracle tests
under `kv_cache::tests` compare paged vs contiguous append/trim/serialize and
clone-then-diverge behavior.

## Key Invariants

- `KvManager.free()` calls `promote_prompt_prefix_to_cache()` before removing
  the block table entry. Reversing this order breaks prefix lookup.
- `MlxKVCache.trim_to()` does not reset `linear_layers`. Callers must not
  expect recurrent state to match any earlier checkpoint.
- Never seed attention KV from a logical prefix unless the physical cache
  length is exact; never seed a linear family without exact recurrent state.
- Never persist or warm-extend a physically rotated sliding-ring snapshot.
- `collect_eval_refs()` + `eval()` must run after every decode step.
  Skipping this allows the MLX lazy graph to grow unboundedly.
- Evicting a cached block in `KvManager` cascade-evicts all descendants.
  Never evict a block without checking `select_cached_block_eviction_candidate`.
- Retained-prefix hash matches must be token-payload validated before reuse.
- A paged block with refcount greater than one must obtain a unique replacement
  ID before any divergent write; eviction releases only the native cache's own
  reference and cannot invalidate an active adopter.
- The MLX runner `prefix_cache` and `KvManager.cached_blocks` are independent.
  A hit in one does not guarantee a hit in the other.
- Treat `ax_mlx_prefix_cache_misses` differently from
  `ax_mlx_prefix_cache_blocked_*`: misses are eligible physical-cache lookups
  without a snapshot, while blocked counters mean the runner could not safely
  use the snapshot cache path.

---

## Disk Prefix Cache Restore Contract (I-2)

AX Engine commits to a fail-closed cross-restart cache (ADR-002 / durable
tiered prefix-cache package): any persisted prefix material must round-trip
through a canonical key and an integrity-checked file format, and **any
mismatch must fall back to recomputation**. Partial trust is forbidden.

### Canonical key encoding (schema v4)

`ax_engine_mlx::disk_prefix_cache::canonical_key_bytes` produces the byte
string used to derive each file's on-disk name (SHA-256 of the bytes, hex,
plus `.axkv` extension). Encoding is length-prefixed and domain-separated by
`ax.mlx.disk_prefix_key.v4`. A field addition is a **key-schema version
bump**, not a backwards-compatible extension, and a v3 key can never alias a
v4 key.

Committed fields (order fixed in code):

1. domain string `ax.mlx.disk_prefix_key.v4`
2. `model_id`
3. `artifact_fingerprint_sha256` (content-derived; path/mtime alone is not enough)
4. `route_policy`
5. `layer_layout`
6. `kv_quantization` (resolved per-layer quantization identity, never the raw request option)
7. `kv_dtype` (resolved KV storage dtype)
8. `execution_signature` (arithmetic route, prefill split strategy, the MLX/GPU identity that selects kernels, and a `;numerics=` suffix when a numerics or partition switch differs from its shipped default; the suffix is omitted at the defaults, so this is not a key-schema version bump)
9. `kv_payload_version` (`MlxKVCache::serialize_version()`, currently **4**)
10. `block_size_tokens`
11. `token_count`
12. `token_content_sha256` (SHA-256 over little-endian token IDs)

When a model source cannot supply a content fingerprint, L2 is ineligible and
telemetry reports `ArtifactIdentityUnavailable` (reason code 10). The disk
reader also re-validates the embedded key bytes against the request key.

### Outer file framing (file v3)

Per `crates/ax-engine-mlx/src/disk_prefix_cache.rs` (80-byte fixed header):

| Bytes | Field |
|---|---|
| 0..4 | magic `AXKV` (distinct from the inner payload's `AXKB`) |
| 4..8 | file-format version (**`3`**; 1–2 are clean misses) |
| 8..12 | header length |
| 12..16 | flags (`0` = inline v4 payload, `1` = content-addressed page manifest; all other bits reject) |
| 16..20 | embedded key length |
| 20..28 | payload length |
| 28..60 | entry SHA-256 (key + semantic header fields + payload) |
| 60..64 | greedy prefill output token (`u32::MAX` = absent) |
| 64..72 | producer cold-prefill microseconds (admission hint only) |
| 72..80 | producer serialization microseconds (accounting only) |
| 80.. | canonical key bytes, then KV payload |

Writes are atomic-rename (temp file, fsync, rename, directory sync). Page mode
publishes immutable owner-only blobs before the manifest and validates both the
outer entry checksum and nested page/payload hashes. Mutating operations take a
directory-level advisory lock; readers stay lock-free.
The request hot path streams the payload into native tensors under the entry
checksum (`get_restored_timed`) without retaining a full intermediate payload
`Vec` for deserialize. Decode never demand-pages `.axkv` files.

### Payload-level validation

The inner payload is `MlxKVCache::serialize_to_bytes` output (wire **v4**).
Its deserializer refuses to construct a cache on any of the following — each
produces a structured `MlxKVCacheSerializeError`, never a partial restore:

| Condition | Error |
|---|---|
| Wrong inner magic (`AXKB`) | `BadMagic` |
| Inner format version not equal to current `SERIALIZE_VERSION` (4) | `UnsupportedVersion(v)` |
| Payload ends before structure-required bytes | `UnexpectedEof` |
| Layer discriminator outside `EMPTY` / `FA` / `MLA` / `LINEAR` | `UnknownLayerKind(b)` |
| Tensor dtype tag not in `dtype_from_tag` | `UnknownDtype(b)` |
| Tensor rank == 0, > 4, negative dim, or `byte_count` < required | `BadShape(ndim)` |

### Reproducing the contract locally

```bash
# Session-free fixture: exercises every deviation class.
cargo run -p ax-engine-bench --bin ax-engine-bench -- serving-stress \
  --workload post_restart_cache_safety --json

# Unit tests for the payload-level validation contract.
cargo test -p ax-engine-mlx --quiet deserialize_rejects
```

Each deviation in the fixture's report appears under
`post_restart_cache.rejected_*` counters on the
`ax.serving_workload.report.v1` artifact; `rejected_other` covers
entry checksum rejections.
