use super::*;
use std::cell::Cell;

/// Full byte charge of one snapshot: the KV payload plus the token identity
/// (`4 * token_len`, one `u32` per token). Both the oversize pre-check
/// [`MlxNativePrefixCache::rejects_oversized`] and [`MlxNativePrefixCache::insert`]
/// must use the same charge so a snapshot refused by `insert` is also reported
/// as blocked instead of silently slipping past the telemetry.
pub(crate) fn snapshot_charge_bytes(payload_bytes: u64, token_len: usize) -> u64 {
    payload_bytes.saturating_add((token_len as u64).saturating_mul(size_of::<u32>() as u64))
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct MlxPrefixCacheKey {
    pub(crate) model_id: String,
    pub(crate) route_policy: String,
    pub(crate) layer_layout: String,
    pub(crate) block_size_tokens: u32,
    pub(crate) token_count: u32,
    pub(crate) token_hash: u64,
    /// Ordered media digests (WS-M3). Empty for text-only prefixes.
    pub(crate) media_key: String,
}

#[derive(Clone)]
pub(crate) struct MlxPrefixSnapshot {
    pub(crate) dflash2: Option<Arc<dflash2_decode::Dflash2PrefixSnapshot>>,
    pub(crate) kv_cache_payload: Arc<[u8]>,
    /// Live-cache form of the payload (`AX_MLX_PREFIX_LIVE_SNAPSHOT`): a
    /// clone of the cache at the stored boundary, whose MLX buffers are
    /// shared and immutable. When set, `kv_cache_payload` is empty and a
    /// restore clones this instead of deserializing.
    pub(crate) live_cache: Option<MlxKVCache>,
    pub(crate) tokens: Vec<u32>,
    pub(crate) token_count: usize,
    pub(crate) bytes: u64,
    pub(crate) greedy_prefill_output_token: Option<u32>,
    /// Model-config identity of the fixed 2,048-token direct prefill with a final singleton.
    /// The identity prevents a shared RAM store from carrying this proof into a new model load.
    pub(crate) flash_next_fixed_prefix_owner: Option<u64>,
    /// Optional Flash Next MTP draft-cursor sidecar, serialized by
    /// `MlxKVCache::serialize_qwen4_exp_draft_cursor`. `None` for every model
    /// family without a draft cursor, and for an unaligned cursor at store
    /// time (`prefix_snapshot_parts` refuses a cursor whose draft history does
    /// not span the stored trunk). A prefix-cache hit whose request still
    /// needs MTP restores it through `Qwen4ExpDraftCursor::from_prefix_snapshot`
    /// under the `ResumeWithRestoredCursor` prefill outcome. Its bytes are
    /// charged to the cache budget like the trunk payload, so it is never a
    /// free addition to the accounted size.
    pub(crate) mtp_cursor_payload: Option<Arc<[u8]>>,
}

impl MlxPrefixSnapshot {
    /// Build a snapshot around an already-shared payload buffer. The disk
    /// mirror path clones the same `Arc` into its background write job, so
    /// one serialization feeds both tiers without a byte copy.
    pub(crate) fn from_shared_payload(
        payload: Arc<[u8]>,
        tokens: Vec<u32>,
        token_count: usize,
        greedy_prefill_output_token: Option<u32>,
        mtp_cursor_payload: Option<Arc<[u8]>>,
    ) -> Self {
        // Charge the token vector against the byte budget too: a 32K-token
        // prefix carries 128 KiB of tokens per entry, which the payload-only
        // accounting silently exempted from `max_bytes`. The optional MTP
        // draft-cursor sidecar is charged the same way, so it cannot slip
        // past the budget by riding along free.
        let mtp_cursor_bytes = mtp_cursor_payload
            .as_ref()
            .map_or(0, |payload| payload.len() as u64);
        let bytes = snapshot_charge_bytes(payload.len() as u64, tokens.len())
            .saturating_add(mtp_cursor_bytes);
        Self {
            dflash2: None,
            kv_cache_payload: payload,
            live_cache: None,
            tokens,
            token_count,
            bytes,
            greedy_prefill_output_token,
            flash_next_fixed_prefix_owner: None,
            mtp_cursor_payload,
        }
    }

    /// Build a snapshot that keeps `cache` live instead of serialized.
    /// `logical_kv_bytes` is what the serialized payload would have been, so
    /// the byte budget charges the entry the same either way.
    pub(crate) fn from_live_cache(
        cache: MlxKVCache,
        logical_kv_bytes: u64,
        tokens: Vec<u32>,
        token_count: usize,
        greedy_prefill_output_token: Option<u32>,
        mtp_cursor_payload: Option<Arc<[u8]>>,
    ) -> Self {
        let mtp_cursor_bytes = mtp_cursor_payload
            .as_ref()
            .map_or(0, |payload| payload.len() as u64);
        let bytes =
            snapshot_charge_bytes(logical_kv_bytes, tokens.len()).saturating_add(mtp_cursor_bytes);
        Self {
            dflash2: None,
            kv_cache_payload: Arc::from([0u8; 0]),
            live_cache: Some(cache),
            tokens,
            token_count,
            bytes,
            greedy_prefill_output_token,
            flash_next_fixed_prefix_owner: None,
            mtp_cursor_payload,
        }
    }

    /// KV payload bytes, whether serialized or live.
    pub(crate) fn payload_bytes(&self) -> u64 {
        match &self.live_cache {
            Some(cache) => cache.usage_snapshot().logical_bytes,
            None => self.kv_cache_payload.len() as u64,
        }
    }

    pub(crate) fn with_dflash2(
        mut self,
        snapshot: Option<Arc<dflash2_decode::Dflash2PrefixSnapshot>>,
    ) -> Self {
        self.bytes = self
            .bytes
            .saturating_add(snapshot.as_ref().map_or(0, |s| s.bytes()));
        self.dflash2 = snapshot;
        self
    }

    pub(crate) fn rehydrate_cache(
        &self,
    ) -> Result<MlxKVCache, crate::kv_cache::MlxKVCacheSerializeError> {
        if let Some(cache) = &self.live_cache {
            return Ok(cache.clone());
        }
        MlxKVCache::try_deserialize_from_bytes(&self.kv_cache_payload)
    }
}

pub(crate) struct MlxPrefixCacheEntry {
    pub(crate) snapshot: Arc<MlxPrefixSnapshot>,
    /// Interior-mutable LRU clock: every cache handle sits behind a mutex, so
    /// a `Cell` lets a hit refresh recency through the shared `get_key_value`
    /// borrow instead of paying a second map lookup for `get_mut`.
    pub(crate) touch_tick: Cell<u64>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MlxPrefixCachePolicy {
    pub(crate) max_bytes: u64,
    pub(crate) max_entries: usize,
}

/// Snapshots a default-sized cache should be able to hold at once.
const MODEL_AWARE_PREFIX_CACHE_SNAPSHOTS: u64 = 6;
/// Context length the default-sized cache budgets each snapshot for: a long
/// agent preamble (system prompt + tool schemas + early turns).
const MODEL_AWARE_PREFIX_CACHE_CONTEXT_TOKENS: u64 = 8192;
/// Default capacity never exceeds this fraction of unified memory.
const MODEL_AWARE_PREFIX_CACHE_MEMORY_DIVISOR: u64 = 8;
/// Snapshots of the full serving context the default-sized cache should hold
/// once the KV pool size is known: the previous turn's rung and boundary
/// snapshots of a context-length agent prompt. The 2026-10-31 27B probe lost
/// every follow-up past ~26k tokens because one 40k snapshot (2.6 GiB) left
/// no room for a second under the six-8k-snapshot budget.
const MODEL_AWARE_PREFIX_CACHE_CONTEXT_SNAPSHOTS: u64 = 2;

/// Dimensions that decide the size of one portable prefix snapshot.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct PrefixSnapshotShape {
    /// Layers that keep a per-token KV cache.
    pub(crate) kv_layers: u64,
    pub(crate) kv_heads: u64,
    pub(crate) head_dim: u64,
    /// Bytes per K or V element (2 for bf16/fp16 caches).
    pub(crate) kv_elem_bytes: u64,
    /// Fixed-size recurrent + convolution state summed over all linear layers.
    pub(crate) linear_state_bytes: u64,
}

impl PrefixSnapshotShape {
    pub(crate) fn from_config(cfg: &ModelConfig) -> Self {
        let linear = cfg.linear_attention.as_ref();
        let linear_layers = (0..cfg.layer_count)
            .filter(|&layer| cfg.is_linear_attention_layer(layer))
            .count() as u64;
        let linear_state_per_layer = linear.map_or(0, |linear| {
            // Recurrent state is f32 [Hv, Dv, Dk]; the conv tail keeps
            // `kernel - 1` rows of `conv_dim` activations.
            let recurrent = (linear.num_value_heads as u64)
                .saturating_mul(linear.value_head_dim as u64)
                .saturating_mul(linear.key_head_dim as u64)
                .saturating_mul(size_of::<f32>() as u64);
            let conv = (linear.conv_kernel_dim.saturating_sub(1) as u64)
                .saturating_mul(linear.conv_dim() as u64)
                .saturating_mul(2);
            recurrent.saturating_add(conv)
        });
        Self {
            kv_layers: (cfg.layer_count as u64).saturating_sub(linear_layers),
            kv_heads: cfg.n_kv_heads as u64,
            head_dim: cfg.head_dim as u64,
            kv_elem_bytes: 2,
            linear_state_bytes: linear_state_per_layer.saturating_mul(linear_layers),
        }
    }

    /// Upper-bound payload bytes of one snapshot covering `tokens` positions
    /// (K and V for every KV layer plus the fixed linear state). Quantized or
    /// windowed KV only makes the real snapshot smaller.
    pub(crate) fn snapshot_bytes(self, tokens: u64) -> u64 {
        let kv_per_token = self
            .kv_layers
            .saturating_mul(self.kv_heads)
            .saturating_mul(self.head_dim)
            .saturating_mul(self.kv_elem_bytes)
            .saturating_mul(2);
        kv_per_token
            .saturating_mul(tokens)
            .saturating_add(self.linear_state_bytes)
    }
}

impl MlxPrefixCachePolicy {
    /// Capacity that lets a default-configured cache hold
    /// [`MODEL_AWARE_PREFIX_CACHE_SNAPSHOTS`] snapshots of an
    /// [`MODEL_AWARE_PREFIX_CACHE_CONTEXT_TOKENS`]-token prompt for this
    /// model, bounded above by a fraction of unified memory and below by the
    /// flat default. The flat 512 MiB default rejects every snapshot past
    /// ~6k tokens for a 27B hybrid (each token costs 64 KiB of KV plus
    /// ~147 MiB of fixed recurrent state), so multi-turn agent sessions never
    /// reused anything.
    pub(crate) fn model_aware_max_bytes(
        shape: PrefixSnapshotShape,
        unified_memory_bytes: Option<u64>,
    ) -> u64 {
        Self::model_aware_max_bytes_for_context(shape, unified_memory_bytes, 0)
    }

    /// [`Self::model_aware_max_bytes`] that also holds
    /// [`MODEL_AWARE_PREFIX_CACHE_CONTEXT_SNAPSHOTS`] snapshots of a
    /// `context_tokens`-token prompt (the KV pool capacity once the session
    /// aligns it), under the same memory ceiling and flat floor.
    pub(crate) fn model_aware_max_bytes_for_context(
        shape: PrefixSnapshotShape,
        unified_memory_bytes: Option<u64>,
        context_tokens: u64,
    ) -> u64 {
        let preamble = shape
            .snapshot_bytes(MODEL_AWARE_PREFIX_CACHE_CONTEXT_TOKENS)
            .saturating_mul(MODEL_AWARE_PREFIX_CACHE_SNAPSHOTS);
        let context = shape
            .snapshot_bytes(context_tokens)
            .saturating_mul(MODEL_AWARE_PREFIX_CACHE_CONTEXT_SNAPSHOTS);
        let wanted = preamble.max(context);
        let ceiling = unified_memory_bytes.map_or(DEFAULT_PREFIX_CACHE_MAX_BYTES, |memory| {
            memory / MODEL_AWARE_PREFIX_CACHE_MEMORY_DIVISOR
        });
        wanted.min(ceiling).max(DEFAULT_PREFIX_CACHE_MAX_BYTES)
    }

    /// Re-size a capacity the constructor derived (`previous_model_aware`)
    /// for the serving context, once the KV pool is aligned. An explicit
    /// `AX_MLX_PREFIX_CACHE_MAX_BYTES` or any capacity that is no longer the
    /// constructor's value is left alone.
    pub(crate) fn with_context_aware_default(
        self,
        shape: PrefixSnapshotShape,
        unified_memory_bytes: Option<u64>,
        context_tokens: u64,
        previous_model_aware: u64,
    ) -> Self {
        self.with_context_aware_default_unless(
            shape,
            unified_memory_bytes,
            context_tokens,
            previous_model_aware,
            std::env::var_os("AX_MLX_PREFIX_CACHE_MAX_BYTES").is_some(),
        )
    }

    fn with_context_aware_default_unless(
        mut self,
        shape: PrefixSnapshotShape,
        unified_memory_bytes: Option<u64>,
        context_tokens: u64,
        previous_model_aware: u64,
        capacity_explicit: bool,
    ) -> Self {
        if !capacity_explicit && self.max_bytes == previous_model_aware {
            self.max_bytes = Self::model_aware_max_bytes_for_context(
                shape,
                unified_memory_bytes,
                context_tokens,
            );
        }
        self
    }

    /// Replace the flat default capacity with the model-aware one. An explicit
    /// `AX_MLX_PREFIX_CACHE_MAX_BYTES` (any value, including 0) or a
    /// caller-supplied non-default policy is never touched.
    pub(crate) fn with_model_aware_default(
        self,
        shape: PrefixSnapshotShape,
        unified_memory_bytes: Option<u64>,
    ) -> Self {
        self.with_model_aware_default_unless(
            shape,
            unified_memory_bytes,
            std::env::var_os("AX_MLX_PREFIX_CACHE_MAX_BYTES").is_some(),
        )
    }

    fn with_model_aware_default_unless(
        mut self,
        shape: PrefixSnapshotShape,
        unified_memory_bytes: Option<u64>,
        capacity_explicit: bool,
    ) -> Self {
        if !capacity_explicit && self.max_bytes == DEFAULT_PREFIX_CACHE_MAX_BYTES {
            self.max_bytes = Self::model_aware_max_bytes(shape, unified_memory_bytes);
        }
        self
    }

    pub(crate) fn from_env() -> Self {
        Self {
            max_bytes: std::env::var("AX_MLX_PREFIX_CACHE_MAX_BYTES")
                .ok()
                .and_then(|raw| raw.parse::<u64>().ok())
                .unwrap_or(DEFAULT_PREFIX_CACHE_MAX_BYTES),
            max_entries: std::env::var("AX_MLX_PREFIX_CACHE_MAX_ENTRIES")
                .ok()
                .and_then(|raw| raw.parse::<usize>().ok())
                .unwrap_or(DEFAULT_PREFIX_CACHE_MAX_ENTRIES),
        }
    }

    pub(crate) fn enabled(self) -> bool {
        self.max_bytes > 0 && self.max_entries > 0
    }

    pub(crate) fn admits_lower_bound(self, bytes: u64) -> bool {
        self.enabled() && bytes <= self.max_bytes
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MlxPrefixCacheStats {
    pub(crate) entries: u32,
    pub(crate) bytes: u64,
}

#[derive(Default)]
pub(crate) struct MlxPrefixCache {
    pub(crate) policy: MlxPrefixCachePolicy,
    /// The map owns the single `Arc` allocation per key; the LRU journal
    /// shares it, so a touch costs a refcount bump instead of cloning the
    /// key's three heap strings on every hit and insert.
    pub(crate) entries: HashMap<Arc<MlxPrefixCacheKey>, MlxPrefixCacheEntry>,
    pub(crate) lru: VecDeque<(Arc<MlxPrefixCacheKey>, u64)>,
    pub(crate) bytes: u64,
    pub(crate) next_touch_tick: u64,
}

impl MlxPrefixCache {
    pub(crate) fn reclaim_unborrowed(&mut self) -> u32 {
        let before = self.entries.len();
        let mut reclaimed = 0u64;
        self.entries.retain(|_, entry| {
            if Arc::strong_count(&entry.snapshot) != 1 {
                return true;
            }
            reclaimed = reclaimed.saturating_add(entry.snapshot.bytes);
            false
        });
        self.bytes = self.bytes.saturating_sub(reclaimed);
        self.lru.retain(|(key, _)| self.entries.contains_key(key));
        saturating_u32(before - self.entries.len())
    }

    pub(crate) fn new(policy: MlxPrefixCachePolicy) -> Self {
        Self {
            policy,
            ..Self::default()
        }
    }

    pub(crate) fn get(
        &mut self,
        key: &MlxPrefixCacheKey,
        requested_tokens: &[u32],
    ) -> Option<Arc<MlxPrefixSnapshot>> {
        if !self.policy.enabled() {
            return None;
        }
        let touch_tick = self.allocate_touch_tick();
        let (stored_key, snapshot) = {
            let (stored_key, entry) = self.entries.get_key_value(key)?;
            if entry.snapshot.tokens.as_slice() != requested_tokens {
                return None;
            }
            entry.touch_tick.set(touch_tick);
            (Arc::clone(stored_key), Arc::clone(&entry.snapshot))
        };
        self.lru.push_back((stored_key, touch_tick));
        self.compact_stale_lru_if_needed();
        Some(snapshot)
    }

    pub(crate) fn get_flash_next_fixed_prefix(
        &mut self,
        key: &MlxPrefixCacheKey,
        tokens: &[u32],
        owner: u64,
    ) -> Option<Arc<MlxPrefixSnapshot>> {
        let entry = self.entries.get(key)?;
        if entry.snapshot.flash_next_fixed_prefix_owner != Some(owner) {
            return None;
        }
        self.get(key, tokens)
    }

    /// Non-mutating exact membership check. Used by the iterative-chat probe
    /// in `restore_reused_prefix_state` to ask "do we already have a snapshot
    /// for these tokens?" without changing LRU touch ordering. The actual hit
    /// (which does touch the entry) goes through `get`.
    pub(crate) fn contains_exact_tokens(&self, key: &MlxPrefixCacheKey, tokens: &[u32]) -> bool {
        self.policy.enabled()
            && self
                .entries
                .get(key)
                .is_some_and(|entry| entry.snapshot.tokens == tokens)
    }

    /// Non-mutating exact membership check that also returns the serialized
    /// KV payload size. Used to price a *resident* RAM snapshot as a restore
    /// candidate (semantic cuts live in L1 even when no disk layer is open).
    pub(crate) fn resident_payload_bytes(
        &self,
        key: &MlxPrefixCacheKey,
        tokens: &[u32],
    ) -> Option<u64> {
        if !self.policy.enabled() {
            return None;
        }
        let entry = self.entries.get(key)?;
        (entry.snapshot.tokens == tokens).then(|| entry.snapshot.payload_bytes())
    }

    /// True when an entry for `key` already holds exactly `tokens` and would
    /// lose nothing if a fresh store were skipped: either the new snapshot
    /// carries no prefill-output token, or the stored one already has one;
    /// and either the new snapshot carries no MTP draft-cursor payload, or
    /// the stored one already has one. The cursor clause keeps a resident
    /// trunk-only entry from permanently blocking the MTP-capable version of
    /// the same prefix: the resident entry supersedes only when it is at
    /// least as complete on this dimension too.
    /// Used by the snapshot store to avoid re-cloning and re-serializing the
    /// KV cache for prefixes that are already resident (warm same-prompt
    /// traffic would otherwise pay the full serialize cost every prefill).
    pub(crate) fn contains_superseding_snapshot(
        &self,
        key: &MlxPrefixCacheKey,
        tokens: &[u32],
        prefill_output_token: Option<u32>,
        has_mtp_cursor_payload: bool,
        dflash2: Option<&dflash2_decode::Dflash2PrefixSnapshot>,
    ) -> bool {
        self.policy.enabled()
            && self.entries.get(key).is_some_and(|entry| {
                entry.snapshot.tokens == tokens
                    && (prefill_output_token.is_none()
                        || entry.snapshot.greedy_prefill_output_token.is_some())
                    && (!has_mtp_cursor_payload || entry.snapshot.mtp_cursor_payload.is_some())
                    && dflash2.is_none_or(|required| {
                        entry
                            .snapshot
                            .dflash2
                            .as_ref()
                            .is_some_and(|stored| stored.same_contract(required))
                    })
            })
    }

    pub(crate) fn insert(
        &mut self,
        key: MlxPrefixCacheKey,
        snapshot: MlxPrefixSnapshot,
    ) -> MlxPrefixCacheInsertOutcome {
        if !self.policy.enabled() || snapshot.token_count == 0 {
            return MlxPrefixCacheInsertOutcome::default();
        }

        // Refuse an oversized snapshot up front, before replacing any resident
        // entry: its byte charge alone exceeds the budget, so admitting it
        // would let the eviction loop destroy every healthy entry before the
        // oversized one self-evicts (leaving the cache empty). Mirrors the
        // native cache's guard.
        if snapshot.bytes > self.policy.max_bytes {
            return MlxPrefixCacheInsertOutcome::default();
        }

        let key = Arc::new(key);
        if let Some(previous) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.snapshot.bytes);
        }

        let touch_tick = self.allocate_touch_tick();
        self.bytes = self.bytes.saturating_add(snapshot.bytes);
        self.entries.insert(
            Arc::clone(&key),
            MlxPrefixCacheEntry {
                snapshot: Arc::new(snapshot),
                touch_tick: Cell::new(touch_tick),
            },
        );
        self.lru.push_back((Arc::clone(&key), touch_tick));
        self.compact_stale_lru_if_needed();

        let evictions = self.evict_until_within_policy();
        MlxPrefixCacheInsertOutcome {
            stored: self.entries.contains_key(&key),
            evictions,
        }
    }

    /// Insert `snapshot` unless the entry already stored for `key` supersedes
    /// it (same tokens, and a greedy prefill-output token when the new
    /// snapshot carries none). Running the check inside the caller's lock
    /// acquisition keeps a concurrent full store from being overwritten by a
    /// staler snapshot (ADR-016 demote path). Returns `None` when the
    /// resident entry supersedes and nothing was inserted.
    pub(crate) fn insert_unless_superseded(
        &mut self,
        key: MlxPrefixCacheKey,
        mut snapshot: MlxPrefixSnapshot,
    ) -> Option<MlxPrefixCacheInsertOutcome> {
        if self.contains_superseding_snapshot(
            &key,
            &snapshot.tokens,
            snapshot.greedy_prefill_output_token,
            snapshot.mtp_cursor_payload.is_some(),
            snapshot.dflash2.as_deref(),
        ) {
            return None;
        }
        // The new snapshot is more complete on one dimension only: keep the
        // resident sidecars it lacks (same tokens, so they still describe
        // this prefix) instead of replacing an MTP/dflash2-capable entry
        // with a trunk-only one.
        let previous = self
            .entries
            .get(&key)
            .filter(|entry| entry.snapshot.tokens == snapshot.tokens)
            .map(|entry| Arc::clone(&entry.snapshot));
        if let Some(previous) = previous {
            if snapshot.greedy_prefill_output_token.is_none() {
                snapshot.greedy_prefill_output_token = previous.greedy_prefill_output_token;
            }
            if snapshot.mtp_cursor_payload.is_none()
                && let Some(cursor) = previous.mtp_cursor_payload.clone()
            {
                snapshot.bytes = snapshot.bytes.saturating_add(cursor.len() as u64);
                snapshot.mtp_cursor_payload = Some(cursor);
            }
            if snapshot.dflash2.is_none() && previous.dflash2.is_some() {
                snapshot = snapshot.with_dflash2(previous.dflash2.clone());
            }
        }
        Some(self.insert(key, snapshot))
    }

    pub(crate) fn stats(&self) -> MlxPrefixCacheStats {
        MlxPrefixCacheStats {
            entries: saturating_u32(self.entries.len()),
            bytes: self.bytes,
        }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.policy.enabled()
    }

    pub(crate) fn allocate_touch_tick(&mut self) -> u64 {
        let tick = self.next_touch_tick;
        self.next_touch_tick = self.next_touch_tick.wrapping_add(1);
        tick
    }

    pub(crate) fn stale_lru_compaction_limit(&self) -> usize {
        // Scale with the LIVE entry count, not the policy ceiling: with
        // `max_entries` set very large (byte budget doing the real
        // limiting), a policy-derived limit never triggers and the journal
        // grows by one record per get/insert forever. 4× live entries
        // keeps compaction amortized O(1) per operation; the +64 floor
        // avoids thrashing tiny caches.
        self.entries.len().saturating_mul(4).saturating_add(64)
    }

    pub(crate) fn compact_stale_lru_if_needed(&mut self) {
        if self.lru.len() <= self.stale_lru_compaction_limit() {
            return;
        }

        let entries = &self.entries;
        self.lru.retain(|(key, touch_tick)| {
            entries
                .get(key)
                .is_some_and(|entry| entry.touch_tick.get() == *touch_tick)
        });
    }

    pub(crate) fn evict_until_within_policy(&mut self) -> u32 {
        let mut evictions = 0u32;
        while self.bytes > self.policy.max_bytes || self.entries.len() > self.policy.max_entries {
            let Some((key, touch_tick)) = self.lru.pop_front() else {
                break;
            };
            let Some(entry) = self.entries.get(&key) else {
                continue;
            };
            if entry.touch_tick.get() != touch_tick {
                continue;
            }
            if let Some(removed) = self.entries.remove(&key) {
                self.bytes = self.bytes.saturating_sub(removed.snapshot.bytes);
                evictions = evictions.saturating_add(1);
            }
        }
        evictions
    }
}

/// Runner-local native prefix state. Unlike [`MlxPrefixSnapshot`], this never
/// enters [`MlxPrefixCacheStore`] or the disk tier: live MLX arrays stay bound
/// to the runner and stream that produced them.
pub(crate) struct MlxNativePrefixSnapshot {
    pub(crate) cache: MlxKVCache,
    pub(crate) tokens: Vec<u32>,
    pub(crate) token_count: usize,
    pub(crate) logical_bytes: u64,
    pub(crate) greedy_prefill_output_token: Option<u32>,
}

impl MlxNativePrefixSnapshot {
    pub(crate) fn new(
        cache: MlxKVCache,
        tokens: Vec<u32>,
        logical_kv_bytes: u64,
        greedy_prefill_output_token: Option<u32>,
    ) -> Self {
        let token_count = tokens.len();
        let logical_bytes = snapshot_charge_bytes(logical_kv_bytes, tokens.len());
        Self {
            cache,
            tokens,
            token_count,
            logical_bytes,
            greedy_prefill_output_token,
        }
    }
}

struct MlxNativePrefixCacheEntry {
    snapshot: Arc<MlxNativePrefixSnapshot>,
    /// Interior-mutable LRU clock; see `MlxPrefixCacheEntry::touch_tick`.
    touch_tick: Cell<u64>,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MlxNativePrefixCacheStats {
    pub(crate) entries: u32,
    pub(crate) logical_bytes: u64,
}

pub(crate) struct MlxNativePrefixCacheInsertOutcome {
    pub(crate) stored: bool,
    pub(crate) evictions: u32,
    /// Removed snapshots must be dropped after the caller releases the native
    /// cache lock because `MlxKVCache::drop` acquires the shared pool lock.
    pub(crate) retired: Vec<Arc<MlxNativePrefixSnapshot>>,
    /// Live entries this insert removed from the cache (same-key replacement
    /// or LRU pressure), with their keys, so the runner can demote them into
    /// the portable serialized store before dropping (ADR-016). Only the
    /// LRU-pressure kind bumps `evictions`; a same-key replacement does not.
    /// Subject to the same post-unlock drop contract as `retired`.
    pub(crate) evicted: Vec<(Arc<MlxPrefixCacheKey>, Arc<MlxNativePrefixSnapshot>)>,
}

pub(crate) struct MlxNativePrefixCache {
    policy: MlxPrefixCachePolicy,
    /// The map owns the single `Arc` allocation per key; the LRU journal
    /// shares it, so a touch costs a refcount bump instead of cloning the
    /// key's three heap strings on every hit and insert.
    entries: HashMap<Arc<MlxPrefixCacheKey>, MlxNativePrefixCacheEntry>,
    lru: VecDeque<(Arc<MlxPrefixCacheKey>, u64)>,
    logical_bytes: u64,
    next_touch_tick: u64,
}

impl MlxNativePrefixCache {
    /// Remove cache-owned snapshots only. The caller drops these after
    /// releasing this mutex because KV retirement locks the shared pool.
    pub(crate) fn reclaim_unborrowed(&mut self) -> Vec<Arc<MlxNativePrefixSnapshot>> {
        let keys: Vec<_> = self
            .entries
            .iter()
            .filter(|(_, entry)| Arc::strong_count(&entry.snapshot) == 1)
            .map(|(key, _)| Arc::clone(key))
            .collect();
        let mut retired = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(entry) = self.entries.remove(&key) {
                self.logical_bytes = self
                    .logical_bytes
                    .saturating_sub(entry.snapshot.logical_bytes);
                retired.push(entry.snapshot);
            }
        }
        self.lru.retain(|(key, _)| self.entries.contains_key(key));
        retired
    }

    pub(crate) fn new(policy: MlxPrefixCachePolicy) -> Self {
        Self {
            policy,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            logical_bytes: 0,
            next_touch_tick: 0,
        }
    }

    fn compatible_key(left: &MlxPrefixCacheKey, right: &MlxPrefixCacheKey) -> bool {
        left.model_id == right.model_id
            && left.route_policy == right.route_policy
            && left.layer_layout == right.layer_layout
            && left.block_size_tokens == right.block_size_tokens
            // Compare the media digests directly as well: `layer_layout` folds
            // them in as `{base};media={key}`, which is not injective when the
            // base embeds a path (the no-artifact-fingerprint case), so two
            // different media sets could otherwise share a KV payload.
            && left.media_key == right.media_key
    }

    /// Longest block-aligned token prefix available from any compatible live
    /// paged snapshot. A stored larger entry can serve a shorter request by
    /// clone + trim; the entry itself remains pinned for sibling adopters.
    pub(crate) fn longest_prefix_len(
        &self,
        requested_key: &MlxPrefixCacheKey,
        requested_tokens: &[u32],
    ) -> Option<usize> {
        if !self.policy.enabled() || requested_key.block_size_tokens == 0 {
            return None;
        }
        let block_size = requested_key.block_size_tokens as usize;
        self.entries
            .iter()
            .filter(|(key, _)| Self::compatible_key(key, requested_key))
            .filter_map(|(_, entry)| {
                let common = entry
                    .snapshot
                    .tokens
                    .iter()
                    .zip(requested_tokens)
                    .take_while(|(left, right)| left == right)
                    .count();
                // Exact snapshots remain valid even if a direct test/client
                // inserted an unaligned entry. Partial adoption is always
                // floored to a physical block boundary.
                let aligned =
                    if common == requested_tokens.len() && common == entry.snapshot.token_count {
                        common
                    } else {
                        common - (common % block_size)
                    };
                (aligned > 0).then_some(aligned)
            })
            .max()
    }

    pub(crate) fn get_longest_prefix(
        &mut self,
        requested_key: &MlxPrefixCacheKey,
        requested_tokens: &[u32],
    ) -> Option<(Arc<MlxNativePrefixSnapshot>, usize)> {
        if !self.policy.enabled() || requested_key.block_size_tokens == 0 {
            return None;
        }
        let block_size = requested_key.block_size_tokens as usize;
        // One scan: track the best block-aligned prefix length and, among the
        // entries reaching it, the largest donor (last one wins ties, matching
        // the previous two-pass `max` + `max_by_key` semantics). An entry whose
        // aligned length is the maximum necessarily matches the request on
        // that whole span, so the second pass's re-comparison was redundant.
        let mut best: Option<(usize, usize, Arc<MlxPrefixCacheKey>)> = None;
        for (key, entry) in &self.entries {
            if !Self::compatible_key(key, requested_key) {
                continue;
            }
            let common = entry
                .snapshot
                .tokens
                .iter()
                .zip(requested_tokens)
                .take_while(|(left, right)| left == right)
                .count();
            // Exact snapshots remain valid even if a direct test/client
            // inserted an unaligned entry. Partial adoption is always
            // floored to a physical block boundary.
            let aligned =
                if common == requested_tokens.len() && common == entry.snapshot.token_count {
                    common
                } else {
                    common - (common % block_size)
                };
            if aligned == 0 {
                continue;
            }
            let token_count = entry.snapshot.token_count;
            let replace = match &best {
                None => true,
                Some((best_aligned, best_token_count, _)) => {
                    aligned > *best_aligned
                        || (aligned == *best_aligned && token_count >= *best_token_count)
                }
            };
            if replace {
                best = Some((aligned, token_count, Arc::clone(key)));
            }
        }
        let (matched_len, _, best_key) = best?;
        let touch_tick = self.allocate_touch_tick();
        let snapshot = {
            let entry = self.entries.get(&best_key)?;
            entry.touch_tick.set(touch_tick);
            Arc::clone(&entry.snapshot)
        };
        self.lru.push_back((best_key, touch_tick));
        self.compact_stale_lru_if_needed();
        Some((snapshot, matched_len))
    }

    pub(crate) fn contains_exact_tokens(
        &self,
        key: &MlxPrefixCacheKey,
        requested_tokens: &[u32],
    ) -> bool {
        self.policy.enabled()
            && self
                .entries
                .get(key)
                .is_some_and(|entry| entry.snapshot.tokens == requested_tokens)
    }

    /// Whether a snapshot with this `payload_bytes` KV payload and `token_len`
    /// tokens is too large to be admitted. Uses the same full charge as
    /// [`Self::insert`] (`payload + 4 * token_len`) so a snapshot `insert`
    /// refuses is also reported as blocked. Callers record
    /// `blocked_entry_too_large` telemetry when this returns true.
    /// Adopt a new capacity policy. Only growth is expected (the serving
    /// context re-size); shrinking leaves resident entries until the next
    /// insert evicts them.
    pub(crate) fn set_policy(&mut self, policy: MlxPrefixCachePolicy) {
        self.policy = policy;
    }

    pub(crate) fn rejects_oversized(&self, payload_bytes: u64, token_len: usize) -> bool {
        snapshot_charge_bytes(payload_bytes, token_len) > self.policy.max_bytes
    }

    pub(crate) fn insert(
        &mut self,
        key: MlxPrefixCacheKey,
        snapshot: MlxNativePrefixSnapshot,
    ) -> MlxNativePrefixCacheInsertOutcome {
        let snapshot = Arc::new(snapshot);
        let mut retired = Vec::new();
        let mut evicted = Vec::new();
        if !self.policy.enabled()
            || snapshot.token_count == 0
            || snapshot.cache.seq_len() != snapshot.token_count
            || !snapshot.cache.is_native_fa_shareable()
        {
            retired.push(snapshot);
            return MlxNativePrefixCacheInsertOutcome {
                stored: false,
                evictions: 0,
                retired,
                evicted,
            };
        }

        // Refuse an oversized snapshot up front: its `logical_bytes` alone
        // exceeds the policy budget, so admitting it would let the LRU eviction
        // loop below destroy every healthy entry before the oversized one
        // self-evicts (leaving the cache empty). Mirror the invalid-snapshot
        // path: retire, stored=false, evictions=0, touch nothing else.
        if snapshot.logical_bytes > self.policy.max_bytes {
            retired.push(snapshot);
            return MlxNativePrefixCacheInsertOutcome {
                stored: false,
                evictions: 0,
                retired,
                evicted,
            };
        }

        let key = Arc::new(key);
        if let Some(previous) = self.entries.remove(&key) {
            self.logical_bytes = self
                .logical_bytes
                .saturating_sub(previous.snapshot.logical_bytes);
            evicted.push((Arc::clone(&key), previous.snapshot));
        }

        let touch_tick = self.allocate_touch_tick();
        self.logical_bytes = self.logical_bytes.saturating_add(snapshot.logical_bytes);
        self.entries.insert(
            Arc::clone(&key),
            MlxNativePrefixCacheEntry {
                snapshot,
                touch_tick: Cell::new(touch_tick),
            },
        );
        self.lru.push_back((Arc::clone(&key), touch_tick));
        self.compact_stale_lru_if_needed();

        let mut evictions = 0u32;
        while self.logical_bytes > self.policy.max_bytes
            || self.entries.len() > self.policy.max_entries
        {
            let Some(lru_evicted) = self.take_lru() else {
                break;
            };
            evicted.push(lru_evicted);
            evictions = evictions.saturating_add(1);
        }

        MlxNativePrefixCacheInsertOutcome {
            stored: self.entries.contains_key(&key),
            evictions,
            retired,
            evicted,
        }
    }

    /// Remove one live LRU entry, returning its key so the caller can demote
    /// the snapshot into the portable store (ADR-016). The caller drops the
    /// returned snapshot only after releasing the mutex that guards this
    /// cache.
    pub(crate) fn take_lru(
        &mut self,
    ) -> Option<(Arc<MlxPrefixCacheKey>, Arc<MlxNativePrefixSnapshot>)> {
        while let Some((key, touch_tick)) = self.lru.pop_front() {
            let Some(entry) = self.entries.get(&key) else {
                continue;
            };
            if entry.touch_tick.get() != touch_tick {
                continue;
            }
            let removed = self.entries.remove(&key)?;
            self.logical_bytes = self
                .logical_bytes
                .saturating_sub(removed.snapshot.logical_bytes);
            return Some((key, removed.snapshot));
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> MlxNativePrefixCacheStats {
        MlxNativePrefixCacheStats {
            entries: saturating_u32(self.entries.len()),
            logical_bytes: self.logical_bytes,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn allocate_touch_tick(&mut self) -> u64 {
        let tick = self.next_touch_tick;
        self.next_touch_tick = self.next_touch_tick.wrapping_add(1);
        tick
    }

    fn compact_stale_lru_if_needed(&mut self) {
        let limit = self.entries.len().saturating_mul(4).saturating_add(64);
        if self.lru.len() <= limit {
            return;
        }
        let entries = &self.entries;
        self.lru.retain(|(key, touch_tick)| {
            entries
                .get(key)
                .is_some_and(|entry| entry.touch_tick.get() == *touch_tick)
        });
    }
}

impl Default for MlxPrefixCachePolicy {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_PREFIX_CACHE_MAX_BYTES,
            max_entries: DEFAULT_PREFIX_CACHE_MAX_ENTRIES,
        }
    }
}

/// One queued L2 store: the canonical key plus the same shared payload the
/// L1 snapshot holds.
pub(crate) struct DiskPrefixWriteJob {
    pub(crate) key_bytes: Vec<u8>,
    pub(crate) payload: Arc<[u8]>,
    pub(crate) prefill_output_token: Option<u32>,
    /// Producing request's measured cold-prefill wall time (admission /
    /// load-versus-compute hint persisted in the entry header).
    pub(crate) producer_cold_prefill_us: u64,
    /// Producing request's snapshot serialization wall time.
    pub(crate) producer_serialize_us: u64,
}

/// EWMA smoothing for observed storage throughput (small alpha: single
/// observations are noisy, calibration seeds the baseline).
const COST_EWMA_ALPHA: f64 = 0.2;

/// Process-local disk throughput model for adaptive admission.
///
/// Seeded once by the worker's open-time calibration probe (without it,
/// `adaptive` could never bootstrap: admission needs cost data, but cost
/// data would only come from admitted stores). Refined by an EWMA over
/// observed background writes and validated restores. Never part of
/// correctness — only the admission decision reads it.
pub(crate) struct DiskCostModel {
    inner: Mutex<Option<crate::disk_prefix_cache::DiskThroughputSnapshot>>,
}

impl DiskCostModel {
    pub(crate) fn new() -> Self {
        Self {
            inner: Mutex::new(None),
        }
    }

    pub(crate) fn snapshot(&self) -> Option<crate::disk_prefix_cache::DiskThroughputSnapshot> {
        *self.inner.lock()
    }

    fn seed(&self, write_bytes_per_us: f64, restore_bytes_per_us: f64) {
        let mut inner = self.inner.lock();
        if inner.is_none() {
            *inner = Some(crate::disk_prefix_cache::DiskThroughputSnapshot {
                write_bytes_per_us,
                restore_bytes_per_us,
            });
        }
    }

    pub(crate) fn record_write(&self, bytes: u64, wall_us: u64) {
        if let Some(rate) = throughput(bytes, wall_us) {
            let mut inner = self.inner.lock();
            match inner.as_mut() {
                Some(snapshot) => {
                    snapshot.write_bytes_per_us = ewma(snapshot.write_bytes_per_us, rate);
                }
                None => {
                    // The first successful real background write seeds the model
                    // so adaptive admission can bootstrap even when the open-time
                    // calibration probe failed or raced with a sibling writer.
                    *inner = Some(crate::disk_prefix_cache::DiskThroughputSnapshot {
                        write_bytes_per_us: rate,
                        restore_bytes_per_us: rate,
                    });
                }
            }
        }
    }

    pub(crate) fn record_restore(&self, bytes: u64, wall_us: u64) {
        if let Some(rate) = throughput(bytes, wall_us) {
            let mut inner = self.inner.lock();
            if let Some(snapshot) = inner.as_mut() {
                snapshot.restore_bytes_per_us = ewma(snapshot.restore_bytes_per_us, rate);
            }
        }
    }
}

fn throughput(bytes: u64, wall_us: u64) -> Option<f64> {
    (bytes > 0 && wall_us > 0).then(|| bytes as f64 / wall_us as f64)
}

fn ewma(current: f64, observed: f64) -> f64 {
    current * (1.0 - COST_EWMA_ALPHA) + observed * COST_EWMA_ALPHA
}

/// Background writer for L2 disk prefix-cache inserts.
///
/// `DiskPrefixCache::insert` runs a full file write + `sync_all`
/// (`F_FULLFSYNC` on macOS) + directory eviction walk under the
/// cross-process lock — previously all inline on the prefill store path.
/// This worker moves that off the request path: `enqueue` is a bounded
/// `try_send` that never blocks, and a full queue drops the newest store
/// with a warning instead of stalling prefill.
///
/// Worker-side completion counters accumulate in atomics that the next
/// telemetry-recording request drains, so aggregate metrics stay accurate
/// even though attribution shifts to a later request (spec §8 / §11:
/// request route reports enqueue; durable commit is process-level).
pub(crate) struct DiskPrefixCacheWriter {
    sender: Option<std::sync::mpsc::SyncSender<DiskPrefixWriteJob>>,
    handle: Option<std::thread::JoinHandle<()>>,
    pending_evictions: Arc<std::sync::atomic::AtomicU32>,
    pending_commits: Arc<std::sync::atomic::AtomicU32>,
    pending_commit_bytes: Arc<std::sync::atomic::AtomicU64>,
    pending_commit_failures: Arc<std::sync::atomic::AtomicU32>,
    /// Set by the worker after its final job so shutdown can bound its
    /// drain wait instead of blocking on `join` indefinitely.
    worker_finished: Arc<std::sync::atomic::AtomicBool>,
    cost_model: Arc<DiskCostModel>,
    shutdown_drain: std::time::Duration,
}

impl DiskPrefixCacheWriter {
    pub(crate) fn spawn(disk: Arc<crate::disk_prefix_cache::DiskPrefixCache>) -> Option<Self> {
        let policy = *disk.policy();
        let (sender, receiver) =
            std::sync::mpsc::sync_channel::<DiskPrefixWriteJob>(policy.write_queue_depth.max(1));
        let pending_evictions = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let worker_evictions = Arc::clone(&pending_evictions);
        let pending_commits = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let worker_commits = Arc::clone(&pending_commits);
        let pending_commit_bytes = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let worker_commit_bytes = Arc::clone(&pending_commit_bytes);
        let pending_commit_failures = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let worker_commit_failures = Arc::clone(&pending_commit_failures);
        let worker_finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let finished = Arc::clone(&worker_finished);
        let cost_model = Arc::new(DiskCostModel::new());
        let worker_cost_model = Arc::clone(&cost_model);
        let handle = std::thread::Builder::new()
            .name("ax-mlx-disk-prefix-writer".into())
            .spawn(move || {
                // Calibrate before serving jobs: adaptive admission cannot
                // bootstrap otherwise (no stores -> no cost data -> no
                // stores). Off the request path by construction.
                calibrate_disk_throughput(&disk, &worker_cost_model, policy.io_chunk_bytes);
                while let Ok(job) = receiver.recv() {
                    let bytes = job.payload.len() as u64;
                    let write_started = std::time::Instant::now();
                    match disk.insert_parts(
                        &job.key_bytes,
                        &job.payload,
                        job.prefill_output_token,
                        job.producer_cold_prefill_us,
                        job.producer_serialize_us,
                    ) {
                        Ok(outcome) => {
                            worker_cost_model.record_write(bytes, elapsed_wall_us(write_started));
                            worker_evictions
                                .fetch_add(outcome.evictions, std::sync::atomic::Ordering::Relaxed);
                            worker_commits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            worker_commit_bytes
                                .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
                        }
                        Err(e) => {
                            worker_commit_failures
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            tracing::warn!(
                                target: "ax_engine_mlx::prefix_cache",
                                error = %e,
                                "background disk prefix-cache insert failed; entry skipped",
                            );
                        }
                    }
                }
                finished.store(true, std::sync::atomic::Ordering::Release);
            });
        match handle {
            Ok(handle) => Some(Self {
                sender: Some(sender),
                handle: Some(handle),
                pending_evictions,
                pending_commits,
                pending_commit_bytes,
                pending_commit_failures,
                worker_finished,
                cost_model,
                shutdown_drain: std::time::Duration::from_millis(policy.shutdown_drain_ms),
            }),
            Err(e) => {
                tracing::warn!(
                    target: "ax_engine_mlx::prefix_cache",
                    error = %e,
                    "failed to spawn disk prefix-cache writer; disk stores will run inline",
                );
                None
            }
        }
    }

    /// Storage throughput model for adaptive admission.
    pub(crate) fn cost_model(&self) -> &DiskCostModel {
        &self.cost_model
    }

    /// Queue a store without blocking. Returns `false` (with a warning)
    /// when the queue is full or the worker has exited; the caller treats
    /// that as a skipped store.
    pub(crate) fn enqueue(&self, job: DiskPrefixWriteJob) -> bool {
        let Some(sender) = self.sender.as_ref() else {
            return false;
        };
        match sender.try_send(job) {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!(
                    target: "ax_engine_mlx::prefix_cache",
                    error = %e,
                    "disk prefix-cache write queue rejected a store; entry skipped",
                );
                false
            }
        }
    }

    /// Evictions performed by the worker since the last drain.
    pub(crate) fn drain_evictions(&self) -> u32 {
        self.pending_evictions
            .swap(0, std::sync::atomic::Ordering::Relaxed)
    }

    /// Durable commit outcomes from the background worker since the last drain.
    ///
    /// These are process-level events: they may complete after the producing
    /// request ends, so route telemetry attributes them to a later request.
    pub(crate) fn drain_commits(&self) -> DiskWriterCommitDrain {
        DiskWriterCommitDrain {
            commits: self
                .pending_commits
                .swap(0, std::sync::atomic::Ordering::Relaxed),
            bytes: self
                .pending_commit_bytes
                .swap(0, std::sync::atomic::Ordering::Relaxed),
            failures: self
                .pending_commit_failures
                .swap(0, std::sync::atomic::Ordering::Relaxed),
            evictions: self.drain_evictions(),
        }
    }
}

/// Process-level background-writer outcomes drained into request telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DiskWriterCommitDrain {
    pub commits: u32,
    pub bytes: u64,
    pub failures: u32,
    pub evictions: u32,
}

impl Drop for DiskPrefixCacheWriter {
    fn drop(&mut self) {
        // Close the channel so the worker drains queued jobs and exits.
        // Wait a bounded time for in-flight writes, then detach: a stuck
        // filesystem must not stall process shutdown indefinitely
        // (spec §4, AX_MLX_PREFIX_CACHE_DISK_SHUTDOWN_DRAIN_MS).
        drop(self.sender.take());
        let Some(handle) = self.handle.take() else {
            return;
        };
        let deadline = std::time::Instant::now() + self.shutdown_drain;
        while !self
            .worker_finished
            .load(std::sync::atomic::Ordering::Acquire)
        {
            if std::time::Instant::now() >= deadline {
                tracing::warn!(
                    target: "ax_engine_mlx::prefix_cache",
                    "disk prefix-cache writer did not drain within the shutdown budget; \
                     detaching background write",
                );
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _ = handle.join();
    }
}

fn elapsed_wall_us(started: std::time::Instant) -> u64 {
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

/// Unique calibration probe filename for one writer.
///
/// Two `DiskPrefixCacheWriter` instances in one process (multi-model serving,
/// or a reload whose old writer detached) used to share `.calib.tmp.{pid}`,
/// so the loser read `NotFound` and never seeded its cost model. The process-
/// wide counter disambiguates concurrent writers on the same cache directory.
fn next_calibration_probe_filename() -> String {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!(".calib.tmp.{}.{}", std::process::id(), n)
}

/// One-shot storage calibration: write, fsync, read back, and checksum a
/// single io-chunk-sized probe file in the cache directory, seeding the
/// cost model's write/restore throughput. Best-effort — on any failure the
/// model stays empty and adaptive admission keeps reporting `NoCostModel`.
fn calibrate_disk_throughput(
    disk: &crate::disk_prefix_cache::DiskPrefixCache,
    cost_model: &DiskCostModel,
    chunk_bytes: usize,
) {
    use sha2::Digest;
    use std::io::{Read, Write};

    let path = disk.dir().join(next_calibration_probe_filename());
    let data = vec![0xA5u8; chunk_bytes.max(64 * 1024)];

    let write_started = std::time::Instant::now();
    let wrote = std::fs::File::create(&path)
        .and_then(|mut file| {
            file.write_all(&data)?;
            file.sync_all()
        })
        .is_ok();
    let write_us = elapsed_wall_us(write_started);
    if !wrote {
        let _ = std::fs::remove_file(&path);
        return;
    }

    let restore_started = std::time::Instant::now();
    let mut hasher = sha2::Sha256::new();
    let read_ok = std::fs::File::open(&path)
        .and_then(|mut file| {
            let mut buf = vec![0u8; 256 * 1024];
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
            }
            Ok(())
        })
        .is_ok();
    let restore_us = elapsed_wall_us(restore_started);
    let _ = std::fs::remove_file(&path);
    if !read_ok {
        return;
    }

    let bytes = data.len() as u64;
    if let (Some(write_rate), Some(restore_rate)) =
        (throughput(bytes, write_us), throughput(bytes, restore_us))
    {
        cost_model.seed(write_rate, restore_rate);
        tracing::debug!(
            target: "ax_engine_mlx::prefix_cache",
            write_bytes_per_us = write_rate,
            restore_bytes_per_us = restore_rate,
            "disk prefix-cache throughput calibrated",
        );
    }
}

/// Cloneable owner for MLX prefix-cache state.
///
/// `MlxRunner` keeps request KV state private, but callers that create a fresh
/// runner per request can pass the same store into each runner so block-aligned
/// prompt snapshots survive across requests.
#[derive(Clone)]
pub struct MlxPrefixCacheStore {
    pub(crate) prefix_cache: Arc<Mutex<MlxPrefixCache>>,
    pub(crate) disk_prefix_cache: Option<Arc<crate::disk_prefix_cache::DiskPrefixCache>>,
    pub(crate) disk_prefix_writer: Option<Arc<DiskPrefixCacheWriter>>,
}

/// Owned pieces of an [`MlxPrefixCacheStore`]: in-memory L1 cache, optional
/// durable L2 disk cache, and the optional L2 background writer.
pub(crate) type PrefixCacheStoreParts = (
    Arc<Mutex<MlxPrefixCache>>,
    Option<Arc<crate::disk_prefix_cache::DiskPrefixCache>>,
    Option<Arc<DiskPrefixCacheWriter>>,
);

impl fmt::Debug for MlxPrefixCacheStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlxPrefixCacheStore")
            .field(
                "disk_prefix_cache_enabled",
                &self.disk_prefix_cache.is_some(),
            )
            .finish_non_exhaustive()
    }
}

impl MlxPrefixCacheStore {
    /// Build a prefix-cache store from the documented environment policy.
    pub fn from_env() -> Self {
        let disk_prefix_cache = open_disk_prefix_cache_from_env().map(Arc::new);
        let disk_prefix_writer = disk_prefix_cache
            .as_ref()
            .and_then(|disk| DiskPrefixCacheWriter::spawn(Arc::clone(disk)))
            .map(Arc::new);
        Self {
            prefix_cache: Arc::new(Mutex::new(MlxPrefixCache::new(
                MlxPrefixCachePolicy::from_env(),
            ))),
            disk_prefix_cache,
            disk_prefix_writer,
        }
    }

    pub(crate) fn into_parts(self) -> PrefixCacheStoreParts {
        (
            self.prefix_cache,
            self.disk_prefix_cache,
            self.disk_prefix_writer,
        )
    }

    #[cfg(test)]
    pub(crate) fn memory_only_for_tests(policy: MlxPrefixCachePolicy) -> Self {
        Self {
            prefix_cache: Arc::new(Mutex::new(MlxPrefixCache::new(policy))),
            disk_prefix_cache: None,
            disk_prefix_writer: None,
        }
    }
}

pub(crate) fn open_disk_prefix_cache_from_env() -> Option<crate::disk_prefix_cache::DiskPrefixCache>
{
    // F3 M2 — Open the L2 disk prefix cache when an operator has
    // opted in via AX_MLX_PREFIX_CACHE_DIR (and not disabled the
    // disk path via the kill switch). Open failures are non-fatal:
    // we log and fall back to L1-only, since the disk layer is
    // strictly additive on top of the existing in-memory cache.
    match (
        crate::fastpath::prefix_cache_dir(),
        crate::fastpath::prefix_cache_disk_disabled(),
    ) {
        (Some(dir), false) => {
            let policy = crate::disk_prefix_cache::DiskPrefixCachePolicy::from_env();
            if !policy.enabled() {
                tracing::info!(
                    target: "ax_engine_mlx::prefix_cache",
                    "disk prefix cache disabled via zero byte/entry budget",
                );
                return None;
            }
            match crate::disk_prefix_cache::DiskPrefixCache::with_policy(&dir, policy) {
                Ok(c) => Some(c),
                Err(e) => {
                    tracing::warn!(
                        target: "ax_engine_mlx::prefix_cache",
                        error = %e,
                        dir = %dir.display(),
                        "failed to open disk prefix cache; falling back to in-memory only",
                    );
                    None
                }
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MlxPrefixCacheInsertOutcome {
    pub(crate) stored: bool,
    pub(crate) evictions: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct MlxPrefixCacheTelemetry {
    pub(crate) hits: u32,
    pub(crate) misses: u32,
    pub(crate) blocked: u32,
    pub(crate) blocked_policy_disabled: u32,
    pub(crate) blocked_unsupported_layout: u32,
    pub(crate) blocked_trim_failure: u32,
    pub(crate) blocked_snapshot_incomplete: u32,
    pub(crate) blocked_media_identity: u32,
    /// A cached payload was found but failed to restore (deserialize error
    /// or shared-pool admission failure) and was treated as a miss.
    pub(crate) blocked_restore_error: u32,
    /// Serialization was skipped because the live cache's raw byte count plus
    /// token identity already exceeded the portable entry budget.
    pub(crate) blocked_entry_too_large: u32,
    pub(crate) stores: u32,
    pub(crate) evictions: u32,
    pub(crate) reused_tokens: u32,
    /// Host wall from L1 rehydration through adoption on successful Flash Next direct restores.
    pub(crate) flash_next_restore_wall_us: u32,
    pub(crate) warmup_tokens: u32,
    pub(crate) entries: u32,
    pub(crate) bytes: u64,
    pub(crate) native_hits: u32,
    pub(crate) native_stores: u32,
    pub(crate) native_evictions: u32,
    // ADR-016 demote-on-evict counters. Native L1 removals are offered to
    // the portable host-RAM store instead of dropped. Offered removals are
    // LRU/pressure evictions (which also bump `native_evictions`) and
    // same-key replacements (which do not), so `demotions + demotion_skips`
    // can exceed `native_evictions`. `demotion_skips` counts removals that
    // kept the pre-change drop behavior: kill switch off, empty or rotated
    // snapshot, portable policy disabled, entry oversized for the portable
    // byte budget, an already-resident superseding snapshot, or the portable
    // budget refusing the demoted entry. Demotions suppressed by the
    // split-prefill portable-store phase gate are not counted either way.
    pub(crate) demotions: u32,
    pub(crate) demoted_bytes: u64,
    pub(crate) demotion_skips: u32,
    /// In-place prefix snapshots stored at a semantic (assistant-turn) cut.
    /// Zero without `AX_MLX_PREFIX_SEMANTIC_CUTS`.
    pub(crate) semantic_cut_snapshots: u32,
    /// Value-priced restore decisions, indexed by
    /// [`RestoreValueDecision::index`]. Counted only when one of the two
    /// pricing switches is on and the restore path prices candidates.
    pub(crate) restore_value_decisions: [u32; RESTORE_VALUE_DECISION_COUNT],
    // F3 M2 — L2 disk cache counters. These count operations performed
    // by the durable file-backed prefix-cache layer, distinct from the
    // in-memory counters above. `disk_*` events fire only when the
    // disk cache is opened (AX_MLX_PREFIX_CACHE_DIR set + not
    // disabled).
    pub(crate) disk_hits: u32,
    pub(crate) disk_misses: u32,
    pub(crate) disk_inserts: u32,
    pub(crate) disk_insert_bytes: u64,
    pub(crate) disk_evictions: u32,
    // Durable-tiered-prefix-cache stage telemetry (spec §11.1). Restore
    // sources: 0 = none recorded, 2 = memory L1, 3 = disk L2,
    // 4 = recomputed after an L2 candidate failed.
    pub(crate) restore_source_code: u32,
    pub(crate) disk_read_wall_us: u32,
    pub(crate) disk_checksum_wall_us: u32,
    pub(crate) disk_deserialize_wall_us: u32,
    pub(crate) disk_restore_total_wall_us: u32,
    pub(crate) disk_bytes_read_kib: u32,
    pub(crate) disk_admitted: u32,
    pub(crate) disk_admission_rejected: u32,
    /// Last-event scalar kept for route-decision compatibility; the
    /// per-variant truth lives in `disk_admission_reason_counts`.
    pub(crate) disk_admission_reason_code: u32,
    /// Per-reason event counts indexed by `DiskAdmissionReason::code() - 1`
    /// (slot 8 / code 9 is reserved by a deleted variant and stays zero).
    /// Unlike the scalar above, merges are element-wise adds, so a batched
    /// request cannot lose all but the last reason.
    pub(crate) disk_admission_reason_counts: [u32; 10],
    pub(crate) disk_store_enqueued: u32,
    pub(crate) disk_store_committed: u32,
    pub(crate) disk_store_commit_failed: u32,
    pub(crate) disk_store_dropped: u32,
    pub(crate) disk_fallback_recompute: u32,
}

/// Per-reason route-decision keys for `disk_admission_reason_counts`,
/// indexed by `DiskAdmissionReason::code() - 1`. Suffixes are pinned to
/// `DiskAdmissionReason::label()` by a unit test; slot 8 (code 9) is a
/// reserved placeholder that never emits.
const DISK_ADMISSION_REASON_ROUTE_KEYS: [&str; 10] = [
    "ax_mlx_prefix_cache_disk_reason_admitted_always",
    "ax_mlx_prefix_cache_disk_reason_admitted_positive_value",
    "ax_mlx_prefix_cache_disk_reason_disabled",
    "ax_mlx_prefix_cache_disk_reason_unsupported_layout",
    "ax_mlx_prefix_cache_disk_reason_prefix_too_short",
    "ax_mlx_prefix_cache_disk_reason_entry_too_large",
    "ax_mlx_prefix_cache_disk_reason_no_cost_model",
    "ax_mlx_prefix_cache_disk_reason_predicted_no_savings",
    "ax_mlx_prefix_cache_disk_reason_reserved_code_9",
    "ax_mlx_prefix_cache_disk_reason_artifact_identity_unavailable",
];

/// Stable route codes for `restore_source_code`.
pub(crate) const RESTORE_SOURCE_MEMORY_L1: u32 = 2;
pub(crate) const RESTORE_SOURCE_DISK_L2: u32 = 3;
pub(crate) const RESTORE_SOURCE_RECOMPUTED: u32 = 4;

/// Outcome of a value-priced restore decision.
///
/// The variant order is the on-the-wire order: the runner emits one
/// route-decision counter per variant, and the server's `/metrics` exporter
/// labels them `semantic_cut`, `priced_restore`, `ram_baseline`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RestoreValueDecision {
    /// The chosen prefix is a semantic cut (an assistant-turn start).
    SemanticCut,
    /// The chosen prefix is a priced non-cut prefix.
    PricedRestore,
    /// No candidate cleared the safety margin, so the historical resident
    /// RAM prefix stands.
    RamBaseline,
}

pub(crate) const RESTORE_VALUE_DECISION_COUNT: usize = 3;

impl RestoreValueDecision {
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

impl MlxPrefixCacheTelemetry {
    /// Count one value-priced restore decision.
    pub(crate) fn record_restore_value_decision(&mut self, decision: RestoreValueDecision) {
        let slot = &mut self.restore_value_decisions[decision.index()];
        *slot = slot.saturating_add(1);
    }

    pub(crate) fn record_stats(&mut self, stats: MlxPrefixCacheStats) {
        self.entries = stats.entries;
        self.bytes = stats.bytes;
    }

    pub(crate) fn merge_from(&mut self, other: Self) {
        self.hits = self.hits.saturating_add(other.hits);
        self.misses = self.misses.saturating_add(other.misses);
        self.blocked = self.blocked.saturating_add(other.blocked);
        self.blocked_policy_disabled = self
            .blocked_policy_disabled
            .saturating_add(other.blocked_policy_disabled);
        self.blocked_unsupported_layout = self
            .blocked_unsupported_layout
            .saturating_add(other.blocked_unsupported_layout);
        self.blocked_trim_failure = self
            .blocked_trim_failure
            .saturating_add(other.blocked_trim_failure);
        self.blocked_snapshot_incomplete = self
            .blocked_snapshot_incomplete
            .saturating_add(other.blocked_snapshot_incomplete);
        self.blocked_media_identity = self
            .blocked_media_identity
            .saturating_add(other.blocked_media_identity);
        self.blocked_restore_error = self
            .blocked_restore_error
            .saturating_add(other.blocked_restore_error);
        self.blocked_entry_too_large = self
            .blocked_entry_too_large
            .saturating_add(other.blocked_entry_too_large);
        self.stores = self.stores.saturating_add(other.stores);
        self.evictions = self.evictions.saturating_add(other.evictions);
        self.flash_next_restore_wall_us = self
            .flash_next_restore_wall_us
            .saturating_add(other.flash_next_restore_wall_us);
        self.reused_tokens = self.reused_tokens.saturating_add(other.reused_tokens);
        self.warmup_tokens = self.warmup_tokens.saturating_add(other.warmup_tokens);
        self.entries = self.entries.max(other.entries);
        self.bytes = self.bytes.max(other.bytes);
        self.native_hits = self.native_hits.saturating_add(other.native_hits);
        self.native_stores = self.native_stores.saturating_add(other.native_stores);
        self.native_evictions = self.native_evictions.saturating_add(other.native_evictions);
        self.demotions = self.demotions.saturating_add(other.demotions);
        self.demoted_bytes = self.demoted_bytes.saturating_add(other.demoted_bytes);
        self.demotion_skips = self.demotion_skips.saturating_add(other.demotion_skips);
        self.semantic_cut_snapshots = self
            .semantic_cut_snapshots
            .saturating_add(other.semantic_cut_snapshots);
        for (mine, theirs) in self
            .restore_value_decisions
            .iter_mut()
            .zip(other.restore_value_decisions.iter())
        {
            *mine = mine.saturating_add(*theirs);
        }
        self.disk_hits = self.disk_hits.saturating_add(other.disk_hits);
        self.disk_misses = self.disk_misses.saturating_add(other.disk_misses);
        self.disk_inserts = self.disk_inserts.saturating_add(other.disk_inserts);
        self.disk_insert_bytes = self
            .disk_insert_bytes
            .saturating_add(other.disk_insert_bytes);
        self.disk_evictions = self.disk_evictions.saturating_add(other.disk_evictions);
        if other.restore_source_code != 0 {
            self.restore_source_code = other.restore_source_code;
        }
        self.disk_read_wall_us = self
            .disk_read_wall_us
            .saturating_add(other.disk_read_wall_us);
        self.disk_checksum_wall_us = self
            .disk_checksum_wall_us
            .saturating_add(other.disk_checksum_wall_us);
        self.disk_deserialize_wall_us = self
            .disk_deserialize_wall_us
            .saturating_add(other.disk_deserialize_wall_us);
        self.disk_restore_total_wall_us = self
            .disk_restore_total_wall_us
            .saturating_add(other.disk_restore_total_wall_us);
        self.disk_bytes_read_kib = self
            .disk_bytes_read_kib
            .saturating_add(other.disk_bytes_read_kib);
        self.disk_admitted = self.disk_admitted.saturating_add(other.disk_admitted);
        self.disk_admission_rejected = self
            .disk_admission_rejected
            .saturating_add(other.disk_admission_rejected);
        if other.disk_admission_reason_code != 0 {
            self.disk_admission_reason_code = other.disk_admission_reason_code;
        }
        for (mine, theirs) in self
            .disk_admission_reason_counts
            .iter_mut()
            .zip(other.disk_admission_reason_counts.iter())
        {
            *mine = mine.saturating_add(*theirs);
        }
        self.disk_store_enqueued = self
            .disk_store_enqueued
            .saturating_add(other.disk_store_enqueued);
        self.disk_store_committed = self
            .disk_store_committed
            .saturating_add(other.disk_store_committed);
        self.disk_store_commit_failed = self
            .disk_store_commit_failed
            .saturating_add(other.disk_store_commit_failed);
        self.disk_store_dropped = self
            .disk_store_dropped
            .saturating_add(other.disk_store_dropped);
        self.disk_fallback_recompute = self
            .disk_fallback_recompute
            .saturating_add(other.disk_fallback_recompute);
    }

    pub(crate) fn append_route_decisions(&self, decisions: &mut impl RouteDecisionSink) {
        if *self == Self::default() {
            return;
        }

        let entries = [
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_HITS, self.hits),
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_MISSES, self.misses),
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED, self.blocked),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED_POLICY_DISABLED,
                self.blocked_policy_disabled,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED_UNSUPPORTED_LAYOUT,
                self.blocked_unsupported_layout,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED_TRIM_FAILURE,
                self.blocked_trim_failure,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED_SNAPSHOT_INCOMPLETE,
                self.blocked_snapshot_incomplete,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED_MEDIA_IDENTITY,
                self.blocked_media_identity,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED_RESTORE_ERROR,
                self.blocked_restore_error,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BLOCKED_ENTRY_TOO_LARGE,
                self.blocked_entry_too_large,
            ),
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_STORES, self.stores),
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_EVICTIONS, self.evictions),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_REUSED_TOKENS,
                self.reused_tokens,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_WARMUP_TOKENS,
                self.warmup_tokens,
            ),
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_ENTRIES, self.entries),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_BYTES_KIB,
                kib_ceil(self.bytes),
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_NATIVE_HITS,
                self.native_hits,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_NATIVE_STORES,
                self.native_stores,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_NATIVE_EVICTIONS,
                self.native_evictions,
            ),
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DEMOTIONS, self.demotions),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DEMOTED_BYTES_KIB,
                kib_ceil(self.demoted_bytes),
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DEMOTION_SKIPS,
                self.demotion_skips,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_SEMANTIC_CUT_SNAPSHOTS,
                self.semantic_cut_snapshots,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_RESTORE_VALUE_SEMANTIC_CUT,
                self.restore_value_decisions[RestoreValueDecision::SemanticCut.index()],
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_RESTORE_VALUE_PRICED_RESTORE,
                self.restore_value_decisions[RestoreValueDecision::PricedRestore.index()],
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_RESTORE_VALUE_RAM_BASELINE,
                self.restore_value_decisions[RestoreValueDecision::RamBaseline.index()],
            ),
            (ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_HITS, self.disk_hits),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_MISSES,
                self.disk_misses,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_INSERTS,
                self.disk_inserts,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_INSERT_BYTES_KIB,
                kib_ceil(self.disk_insert_bytes),
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_EVICTIONS,
                self.disk_evictions,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_RESTORE_SOURCE,
                self.restore_source_code,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_READ_WALL_US,
                self.disk_read_wall_us,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_CHECKSUM_WALL_US,
                self.disk_checksum_wall_us,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_DESERIALIZE_WALL_US,
                self.disk_deserialize_wall_us,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_RESTORE_TOTAL_WALL_US,
                self.disk_restore_total_wall_us,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_BYTES_READ_KIB,
                self.disk_bytes_read_kib,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_ADMITTED,
                self.disk_admitted,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_ADMISSION_REJECTED,
                self.disk_admission_rejected,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_ADMISSION_REASON_CODE,
                self.disk_admission_reason_code,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_STORE_ENQUEUED,
                self.disk_store_enqueued,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_STORE_COMMITTED,
                self.disk_store_committed,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_STORE_COMMIT_FAILED,
                self.disk_store_commit_failed,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_STORE_DROPPED,
                self.disk_store_dropped,
            ),
            (
                ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_FALLBACK_RECOMPUTE,
                self.disk_fallback_recompute,
            ),
        ];

        for (key, value) in entries {
            decisions.upsert_route_decision(key, value);
        }

        if self.flash_next_restore_wall_us > 0 {
            decisions.upsert_route_decision(
                "ax_mlx_prefix_cache_flash_next_restore_wall_us",
                self.flash_next_restore_wall_us,
            );
        }

        // Per-reason admission counters (emitted only when non-zero so the
        // route map stays compact). Keys are pinned to
        // `DiskAdmissionReason::label()` by a unit test.
        for (slot, count) in self.disk_admission_reason_counts.iter().enumerate() {
            if *count > 0 {
                decisions.upsert_route_decision(DISK_ADMISSION_REASON_ROUTE_KEYS[slot], *count);
            }
        }
    }

    pub(crate) fn record_blocked_policy_disabled(&mut self) {
        self.blocked = self.blocked.saturating_add(1);
        self.blocked_policy_disabled = self.blocked_policy_disabled.saturating_add(1);
    }

    pub(crate) fn record_blocked_unsupported_layout(&mut self) {
        self.blocked = self.blocked.saturating_add(1);
        self.blocked_unsupported_layout = self.blocked_unsupported_layout.saturating_add(1);
    }

    pub(crate) fn record_blocked_trim_failure(&mut self) {
        self.blocked = self.blocked.saturating_add(1);
        self.blocked_trim_failure = self.blocked_trim_failure.saturating_add(1);
    }

    pub(crate) fn record_blocked_snapshot_incomplete(&mut self) {
        self.blocked = self.blocked.saturating_add(1);
        self.blocked_snapshot_incomplete = self.blocked_snapshot_incomplete.saturating_add(1);
    }

    pub(crate) fn record_blocked_media_identity(&mut self) {
        self.blocked = self.blocked.saturating_add(1);
        self.blocked_media_identity = self.blocked_media_identity.saturating_add(1);
    }

    pub(crate) fn record_blocked_restore_error(&mut self) {
        self.blocked = self.blocked.saturating_add(1);
        self.blocked_restore_error = self.blocked_restore_error.saturating_add(1);
    }

    pub(crate) fn record_blocked_entry_too_large(&mut self) {
        self.blocked = self.blocked.saturating_add(1);
        self.blocked_entry_too_large = self.blocked_entry_too_large.saturating_add(1);
    }

    pub(crate) fn record_disk_hit(&mut self) {
        self.disk_hits = self.disk_hits.saturating_add(1);
    }

    pub(crate) fn record_disk_miss(&mut self) {
        self.disk_misses = self.disk_misses.saturating_add(1);
    }

    /// Record that a store was accepted onto the background write queue.
    /// Does **not** increment durable insert/commit counters (spec §8).
    pub(crate) fn record_disk_store_enqueued(&mut self, _bytes: u64) {
        self.disk_store_enqueued = self.disk_store_enqueued.saturating_add(1);
    }

    /// Record a durable L2 store success (inline write or drained worker commit).
    ///
    /// `disk_inserts` / `disk_insert_bytes` remain the historical "durable
    /// write" counters for compatibility with evidence scripts; they now
    /// advance only on commit, not on enqueue.
    pub(crate) fn record_disk_store_committed(&mut self, bytes: u64, evictions: u32) {
        self.disk_store_committed = self.disk_store_committed.saturating_add(1);
        self.disk_inserts = self.disk_inserts.saturating_add(1);
        self.disk_insert_bytes = self.disk_insert_bytes.saturating_add(bytes);
        self.disk_evictions = self.disk_evictions.saturating_add(evictions);
    }

    pub(crate) fn record_disk_store_commit_failed(&mut self) {
        self.disk_store_commit_failed = self.disk_store_commit_failed.saturating_add(1);
    }

    /// Drain process-level writer outcomes into this request's route telemetry.
    pub(crate) fn absorb_writer_commits(&mut self, drain: DiskWriterCommitDrain) {
        if drain.commits > 0 {
            self.disk_store_committed = self.disk_store_committed.saturating_add(drain.commits);
            self.disk_inserts = self.disk_inserts.saturating_add(drain.commits);
            self.disk_insert_bytes = self.disk_insert_bytes.saturating_add(drain.bytes);
        }
        if drain.failures > 0 {
            self.disk_store_commit_failed =
                self.disk_store_commit_failed.saturating_add(drain.failures);
        }
        if drain.evictions > 0 {
            self.disk_evictions = self.disk_evictions.saturating_add(drain.evictions);
        }
    }

    pub(crate) fn record_disk_store_dropped(&mut self) {
        self.disk_store_dropped = self.disk_store_dropped.saturating_add(1);
    }

    pub(crate) fn record_restore_source(&mut self, code: u32) {
        self.restore_source_code = code;
    }

    /// ADR-016: an evicted native snapshot was serialized into the portable
    /// host-RAM store. Portable-budget evictions triggered by the demote
    /// insert count as ordinary L1 evictions.
    pub(crate) fn record_demotion(&mut self, bytes: u64, portable_evictions: u32) {
        self.demotions = self.demotions.saturating_add(1);
        self.demoted_bytes = self.demoted_bytes.saturating_add(bytes);
        self.evictions = self.evictions.saturating_add(portable_evictions);
    }

    /// ADR-016: an evicted native snapshot kept the pre-change drop behavior.
    pub(crate) fn record_demotion_skip(&mut self) {
        self.demotion_skips = self.demotion_skips.saturating_add(1);
    }

    pub(crate) fn record_disk_admission(
        &mut self,
        reason: crate::disk_prefix_cache::DiskAdmissionReason,
    ) {
        if reason.admitted() {
            self.disk_admitted = self.disk_admitted.saturating_add(1);
        } else {
            self.disk_admission_rejected = self.disk_admission_rejected.saturating_add(1);
        }
        self.disk_admission_reason_code = reason.code();
        let slot = (reason.code() - 1) as usize;
        self.disk_admission_reason_counts[slot] =
            self.disk_admission_reason_counts[slot].saturating_add(1);
    }

    pub(crate) fn record_disk_restore_stages(
        &mut self,
        timings: crate::disk_prefix_cache::NativeRestoreTimings,
        restore_wall_us: u32,
    ) {
        self.disk_read_wall_us = self
            .disk_read_wall_us
            .saturating_add(saturating_u32_from_u64(timings.io.read_wall_us));
        self.disk_checksum_wall_us = self
            .disk_checksum_wall_us
            .saturating_add(saturating_u32_from_u64(timings.io.checksum_wall_us));
        self.disk_deserialize_wall_us = self
            .disk_deserialize_wall_us
            .saturating_add(saturating_u32_from_u64(timings.deserialize_wall_us));
        self.disk_restore_total_wall_us = self
            .disk_restore_total_wall_us
            .saturating_add(restore_wall_us);
        self.disk_bytes_read_kib = self
            .disk_bytes_read_kib
            .saturating_add(kib_ceil(timings.io.bytes_read));
    }

    /// The full-prefix fast path loaded state but could not return its first
    /// token. Keep physical hit and timing counters, clear credited token reuse.
    pub(crate) fn record_discarded_prefix(&mut self) {
        match self.restore_source_code {
            RESTORE_SOURCE_DISK_L2 => self.record_disk_fallback_recompute(),
            RESTORE_SOURCE_MEMORY_L1 => self.record_restore_source(RESTORE_SOURCE_RECOMPUTED),
            _ => return,
        }
        self.reused_tokens = 0;
    }

    pub(crate) fn record_disk_fallback_recompute(&mut self) {
        self.disk_fallback_recompute = self.disk_fallback_recompute.saturating_add(1);
        self.restore_source_code = RESTORE_SOURCE_RECOMPUTED;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discarded_prefix_keeps_physical_hit_and_removes_reuse_credit() {
        for source in [RESTORE_SOURCE_MEMORY_L1, RESTORE_SOURCE_DISK_L2] {
            let mut telemetry = MlxPrefixCacheTelemetry {
                reused_tokens: 2048,
                restore_source_code: source,
                disk_hits: u32::from(source == RESTORE_SOURCE_DISK_L2),
                ..Default::default()
            };
            telemetry.record_discarded_prefix();
            assert_eq!(telemetry.reused_tokens, 0);
            assert_eq!(telemetry.restore_source_code, RESTORE_SOURCE_RECOMPUTED);
            assert_eq!(
                telemetry.disk_hits,
                u32::from(source == RESTORE_SOURCE_DISK_L2)
            );
            assert_eq!(telemetry.disk_fallback_recompute, telemetry.disk_hits);
        }
    }

    #[test]
    fn disk_restore_total_includes_work_outside_the_measured_stages() {
        let stages = crate::disk_prefix_cache::NativeRestoreTimings {
            io: crate::disk_prefix_cache::DiskReadStageTimings {
                read_wall_us: 11,
                checksum_wall_us: 23,
                bytes_read: 4096,
            },
            deserialize_wall_us: 37,
        };
        let mut telemetry = MlxPrefixCacheTelemetry::default();
        telemetry.record_disk_restore_stages(stages, 100);
        telemetry.record_disk_restore_stages(stages, 120);
        assert_eq!(telemetry.disk_read_wall_us, 22);
        assert_eq!(telemetry.disk_checksum_wall_us, 46);
        assert_eq!(telemetry.disk_deserialize_wall_us, 74);
        assert_eq!(telemetry.disk_restore_total_wall_us, 220);
        assert_eq!(telemetry.disk_bytes_read_kib, 8);
    }

    #[test]
    fn portable_policy_rejects_oversized_lower_bound_before_serialization() {
        let policy = MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 2,
        };
        assert!(policy.admits_lower_bound(1024));
        assert!(!policy.admits_lower_bound(1025));
        assert!(
            !MlxPrefixCachePolicy {
                max_bytes: 0,
                max_entries: 2,
            }
            .admits_lower_bound(1)
        );
    }

    #[test]
    fn portable_insert_refuses_oversized_entry_without_flushing_healthy_entries() {
        let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 8,
        });
        let healthy_key = native_prefix_key(1);
        let healthy = MlxPrefixSnapshot::from_shared_payload(
            vec![0u8; 100].into(),
            vec![1, 2, 3, 4],
            4,
            None,
            None,
        );
        assert!(cache.insert(healthy_key.clone(), healthy).stored);

        // Charge (payload + tokens) exceeds the whole budget: before the
        // guard this inserted, evicted the healthy entry, then self-evicted.
        let oversized = MlxPrefixSnapshot::from_shared_payload(
            vec![0u8; 2048].into(),
            vec![5, 6, 7, 8],
            4,
            None,
            None,
        );
        let outcome = cache.insert(native_prefix_key(2), oversized);
        assert!(!outcome.stored);
        assert_eq!(outcome.evictions, 0);
        assert_eq!(cache.entries.len(), 1);
        assert!(cache.entries.contains_key(&healthy_key));
    }

    #[test]
    fn insert_unless_superseded_keeps_resident_sidecars_the_new_snapshot_lacks() {
        let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1 << 20,
            max_entries: 4,
        });
        let key = native_prefix_key(3);
        let tokens = vec![1u32, 2, 3, 4];
        let with_cursor = MlxPrefixSnapshot::from_shared_payload(
            vec![0u8; 16].into(),
            tokens.clone(),
            4,
            None,
            Some(vec![9u8; 8].into()),
        );
        assert!(cache.insert(key.clone(), with_cursor).stored);
        let greedy_only = MlxPrefixSnapshot::from_shared_payload(
            vec![0u8; 16].into(),
            tokens.clone(),
            4,
            Some(7),
            None,
        );
        let expected_bytes = greedy_only.bytes + 8;
        assert!(
            cache
                .insert_unless_superseded(key.clone(), greedy_only)
                .is_some_and(|outcome| outcome.stored)
        );
        let merged = cache.get(&key, &tokens).expect("merged entry");
        assert_eq!(merged.greedy_prefill_output_token, Some(7));
        assert_eq!(merged.mtp_cursor_payload.as_deref(), Some(&[9u8; 8][..]));
        assert_eq!(merged.bytes, expected_bytes);
        assert_eq!(cache.stats().bytes, expected_bytes);
    }

    /// Lookups decide from host metadata (the token vector), never from the KV
    /// payload. Empty payloads make that explicit: a lookup that rehydrated,
    /// evaluated or hashed the snapshot bytes would fail or miss, while a
    /// host-side token comparison still hits. Pins the no-GPU-read contract of
    /// `get` / `contains_exact_tokens` / `longest_prefix_len`.
    #[test]
    fn prefix_lookup_uses_host_tokens_not_the_kv_payload() {
        let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1 << 20,
            max_entries: 4,
        });
        let tokens = vec![7u32, 8, 9, 10];
        let key = native_prefix_key(9);
        let snapshot = MlxPrefixSnapshot::from_shared_payload(
            Arc::<[u8]>::from(Vec::new()),
            tokens.clone(),
            4,
            None,
            None,
        );
        assert!(cache.insert(key.clone(), snapshot).stored);

        let hit = cache.get(&key, &tokens).expect("host token match must hit");
        assert_eq!(hit.tokens, tokens);
        assert!(
            hit.kv_cache_payload.is_empty(),
            "a lookup must not need the snapshot payload bytes"
        );
        assert!(
            cache.get(&key, &[7, 8, 9, 11]).is_none(),
            "same key with different tokens must miss"
        );
        assert!(cache.contains_exact_tokens(&key, &tokens));
        assert!(!cache.contains_exact_tokens(&key, &[7, 8, 9, 11]));
    }

    /// A semantic cut is an assistant-turn start, so it is deliberately not
    /// block aligned. The planner must keep it, and the store must accept a
    /// snapshot captured at exactly that length: the restore side matches on
    /// the token vector, not on a block multiple.
    #[test]
    fn semantic_cut_snapshot_is_stored_at_a_non_aligned_boundary() {
        let cut = 300u32;
        let prompt_len = 400usize;
        let block_size = 16u32;
        let plan = crate::runner::snapshot_cut_plan(
            prompt_len,
            block_size as usize,
            &[cut, 900],
            true,
            "exec-signature",
        );
        assert!(
            plan.cuts.contains(&(cut as usize)),
            "the semantic cut must survive planning: {:?}",
            plan.cuts
        );
        assert_ne!(
            cut % block_size,
            0,
            "the case is only meaningful off a block boundary"
        );

        let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1 << 20,
            max_entries: 4,
        });
        let tokens: Vec<u32> = (0..cut).collect();
        let mut key = native_prefix_key(9);
        key.token_count = cut;
        key.token_hash = u64::from(cut);
        let snapshot = MlxPrefixSnapshot::from_shared_payload(
            Arc::<[u8]>::from(Vec::new()),
            tokens.clone(),
            cut.try_into().unwrap(),
            None,
            None,
        );
        assert!(cache.insert(key.clone(), snapshot).stored);
        assert!(cache.contains_exact_tokens(&key, &tokens));
    }

    fn native_prefix_key(token: u32) -> MlxPrefixCacheKey {
        MlxPrefixCacheKey {
            model_id: "native-test".to_string(),
            route_policy: "direct".to_string(),
            layer_layout: "standard-fa".to_string(),
            block_size_tokens: 4,
            token_count: 4,
            token_hash: u64::from(token),
            media_key: String::new(),
        }
    }

    fn native_test_cache(pool: &SharedFaBlockPool, value: f32) -> MlxKVCache {
        let mut cache = MlxKVCache::new_with_shared_fa_block_pool(1, pool.clone());
        let array = |fill: f32| {
            let data = vec![fill; 8];
            MlxArray::from_raw_data(
                data.as_ptr().cast(),
                std::mem::size_of_val(data.as_slice()),
                &[1, 1, 4, 2],
                mlx_sys::MlxDtype::Float32,
            )
        };
        let k = array(value);
        let v = array(value + 1.0);
        let _ = cache.append(0, k, v);
        cache.advance(4);
        cache
    }

    #[test]
    fn native_prefix_exact_lookup_adopts_shared_blocks() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 4,
            hard_cap: true,
        })
        .expect("pool");
        let producer = native_test_cache(&pool, 1.0);
        assert_eq!(pool.snapshot().allocated_blocks, 1);

        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 2,
        });
        let key = native_prefix_key(7);
        let tokens = vec![7; 4];
        let outcome = cache.insert(
            key.clone(),
            MlxNativePrefixSnapshot::new(producer.clone(), tokens.clone(), 64, Some(11)),
        );
        assert!(outcome.stored);
        assert_eq!(outcome.evictions, 0);
        assert!(outcome.retired.is_empty());
        assert!(outcome.evicted.is_empty());
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().logical_bytes, 80);
        assert!(
            cache.get_longest_prefix(&key, &[8; 4]).is_none(),
            "tokens must match exactly"
        );

        let (hit, matched_len) = cache.get_longest_prefix(&key, &tokens).expect("native hit");
        assert_eq!(matched_len, tokens.len());
        let adopted = hit.cache.clone();
        assert!(producer.shares_fa_block_pool_with(&adopted));
        assert_eq!(pool.snapshot().allocated_blocks, 1);
        assert_eq!(pool.snapshot().shared_blocks, 1);

        drop(producer);
        let (_, retired) = cache.take_lru().expect("evict native entry");
        drop(hit);
        drop(retired);
        assert_eq!(pool.snapshot().allocated_blocks, 1);
        drop(adopted);
        assert_eq!(pool.snapshot().allocated_blocks, 0);
    }

    #[test]
    fn native_insert_rejects_empty_tokens() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 4,
            hard_cap: true,
        })
        .expect("pool");
        let producer = native_test_cache(&pool, 1.0);
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 2,
        });

        let outcome = cache.insert(
            native_prefix_key(7),
            MlxNativePrefixSnapshot::new(producer, Vec::new(), 64, None),
        );

        assert!(!outcome.stored);
        assert_eq!(outcome.retired.len(), 1);
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn native_insert_rejects_seq_len_token_count_mismatch() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 4,
            hard_cap: true,
        })
        .expect("pool");
        // Producer holds 4 tokens of KV; claim 8 tokens in the snapshot.
        let producer = native_test_cache(&pool, 1.0);
        assert_eq!(producer.seq_len(), 4);
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 2,
        });

        let outcome = cache.insert(
            native_prefix_key(7),
            MlxNativePrefixSnapshot::new(producer, vec![7; 8], 64, None),
        );

        assert!(!outcome.stored);
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn native_insert_rejects_non_pool_backed_cache() {
        // A contiguous cache without the shared FA pool must never enter
        // the native tier (is_native_fa_shareable() == false).
        let mut plain = MlxKVCache::new_contiguous(1);
        plain.set_seq_len(4);
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 2,
        });

        let outcome = cache.insert(
            native_prefix_key(7),
            MlxNativePrefixSnapshot::new(plain, vec![7; 4], 64, None),
        );

        assert!(!outcome.stored);
        assert_eq!(cache.stats().entries, 0);
    }

    #[test]
    fn native_lookup_rejects_incompatible_key_fields() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 4,
            hard_cap: true,
        })
        .expect("pool");
        let producer = native_test_cache(&pool, 1.0);
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 4,
        });
        let key = native_prefix_key(7);
        let tokens = vec![7; 4];
        assert!(
            cache
                .insert(
                    key.clone(),
                    MlxNativePrefixSnapshot::new(producer, tokens.clone(), 64, None),
                )
                .stored
        );

        // Every identity field must participate in compatibility: a
        // mismatch on any one of them must exclude the entry from the
        // longest-prefix scan.
        let mut wrong_model = key.clone();
        wrong_model.model_id = "other-model".into();
        assert!(cache.get_longest_prefix(&wrong_model, &tokens).is_none());

        let mut wrong_route = key.clone();
        wrong_route.route_policy = "other-route".into();
        assert!(cache.get_longest_prefix(&wrong_route, &tokens).is_none());

        let mut wrong_layout = key.clone();
        wrong_layout.layer_layout = "layers=3;other".into();
        assert!(cache.get_longest_prefix(&wrong_layout, &tokens).is_none());

        let mut wrong_block_size = key.clone();
        wrong_block_size.block_size_tokens = 8;
        assert!(
            cache
                .get_longest_prefix(&wrong_block_size, &tokens)
                .is_none()
        );

        let mut wrong_media = key.clone();
        wrong_media.media_key = "different-media-geometry".into();
        assert!(cache.get_longest_prefix(&wrong_media, &tokens).is_none());

        // Sanity: the unmodified key still hits.
        assert!(cache.get_longest_prefix(&key, &tokens).is_some());
    }

    #[test]
    fn disk_admission_reason_route_keys_match_labels() {
        for reason in crate::disk_prefix_cache::DiskAdmissionReason::ALL {
            let slot = (reason.code() - 1) as usize;
            let key = DISK_ADMISSION_REASON_ROUTE_KEYS[slot];
            assert!(
                key.ends_with(reason.label()),
                "route key {key} must end with label {}",
                reason.label()
            );
        }
    }

    #[test]
    fn native_prefix_larger_entry_clones_and_trims_without_consuming_source() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 8,
            hard_cap: true,
        })
        .expect("pool");
        let mut producer = MlxKVCache::new_with_shared_fa_block_pool(1, pool.clone());
        let values = (0..16).map(|value| value as f32).collect::<Vec<_>>();
        let array = MlxArray::from_raw_data(
            values.as_ptr().cast(),
            std::mem::size_of_val(values.as_slice()),
            &[1, 1, 8, 2],
            mlx_sys::MlxDtype::Float32,
        );
        let _ = producer.append(0, array.clone(), array);
        producer.advance(8);

        let stored_tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
        let mut stored_key = native_prefix_key(1);
        stored_key.token_count = 8;
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 4096,
            max_entries: 2,
        });
        let outcome = cache.insert(
            stored_key,
            MlxNativePrefixSnapshot::new(producer.clone(), stored_tokens, 128, Some(99)),
        );
        assert!(outcome.stored);

        let requested_tokens = [1, 2, 3, 4, 42, 43];
        let mut requested_key = native_prefix_key(2);
        requested_key.token_count = requested_tokens.len() as u32;
        let (snapshot, matched_len) = cache
            .get_longest_prefix(&requested_key, &requested_tokens)
            .expect("four-token aligned prefix");
        assert_eq!(matched_len, 4);
        let mut adopted = snapshot.cache.clone();
        assert!(adopted.trim_to(matched_len));
        assert_eq!(adopted.seq_len(), 4);
        assert_eq!(snapshot.cache.seq_len(), 8, "cache entry remains reusable");
        assert_eq!(cache.stats().entries, 1, "lookup is non-consuming");

        drop(outcome.retired);
        drop(adopted);
        drop(snapshot);
        drop(producer);
        let (_, retired) = cache.take_lru().expect("retire source");
        drop(retired);
        assert_eq!(pool.snapshot().allocated_blocks, 0);
    }

    #[test]
    fn native_prefix_lru_releases_unreferenced_blocks_after_unlock() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 4,
            hard_cap: true,
        })
        .expect("pool");
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 1,
        });

        let first = native_test_cache(&pool, 1.0);
        let first_outcome = cache.insert(
            native_prefix_key(1),
            MlxNativePrefixSnapshot::new(first, vec![1; 4], 64, None),
        );
        drop(first_outcome.retired);
        assert_eq!(pool.snapshot().allocated_blocks, 1);

        let second = native_test_cache(&pool, 2.0);
        let second_outcome = cache.insert(
            native_prefix_key(2),
            MlxNativePrefixSnapshot::new(second, vec![2; 4], 64, None),
        );
        assert!(second_outcome.stored);
        assert_eq!(second_outcome.evictions, 1);
        assert!(second_outcome.retired.is_empty());
        assert_eq!(second_outcome.evicted.len(), 1);
        // The evicted Arc still pins the first physical block until the caller
        // has released its native-cache mutex and drops it.
        assert_eq!(pool.snapshot().allocated_blocks, 2);
        drop(second_outcome.evicted);
        assert_eq!(pool.snapshot().allocated_blocks, 1);

        let (_, retired) = cache.take_lru().expect("second entry");
        drop(retired);
        assert_eq!(pool.snapshot().allocated_blocks, 0);
    }

    #[test]
    fn native_prefix_byte_budget_refuses_oversized_entry() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 1,
            hard_cap: true,
        })
        .expect("pool");
        let producer = native_test_cache(&pool, 1.0);
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            // Snapshot charge is 64 payload + 16 token bytes = 80 > budget.
            max_bytes: 79,
            max_entries: 2,
        });
        let outcome = cache.insert(
            native_prefix_key(3),
            MlxNativePrefixSnapshot::new(producer, vec![3; 4], 64, None),
        );
        assert!(!outcome.stored);
        assert_eq!(outcome.evictions, 0);
        assert_eq!(outcome.retired.len(), 1);
        assert!(outcome.evicted.is_empty());
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().logical_bytes, 0);
        assert_eq!(pool.snapshot().allocated_blocks, 1);
        drop(outcome.retired);
        drop(outcome.evicted);
        assert_eq!(pool.snapshot().allocated_blocks, 0);
    }

    #[test]
    fn rejects_oversized_charges_payload_plus_token_bytes() {
        // Budget 79: payload 64 + 4 tokens (16 bytes) = 80 > 79. The pre-check
        // must use the same full charge `insert` uses, or a snapshot `insert`
        // refuses slips past `rejects_oversized` and the blocked counter is
        // undercounted.
        let cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 79,
            max_entries: 2,
        });
        assert!(cache.rejects_oversized(64, 4));
        // Three tokens charge 64 + 12 = 76 <= 79, so it is not oversized.
        assert!(!cache.rejects_oversized(64, 3));
    }

    #[test]
    fn native_prefix_oversized_insert_leaves_healthy_entries_untouched() {
        let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks: 2,
            hard_cap: true,
        })
        .expect("pool");
        let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
            max_bytes: 1024,
            max_entries: 4,
        });
        // Healthy entry fits comfortably.
        let healthy = native_test_cache(&pool, 1.0);
        let healthy_key = native_prefix_key(1);
        let ok = cache.insert(
            healthy_key.clone(),
            MlxNativePrefixSnapshot::new(healthy, vec![1; 4], 64, None),
        );
        assert!(ok.stored);
        assert_eq!(ok.evictions, 0);
        assert_eq!(cache.stats().entries, 1);
        let healthy_bytes = cache.stats().logical_bytes;
        assert!(healthy_bytes > 0);
        // Oversized entry: its logical_bytes alone exceed the byte budget, so
        // it must be refused up front without disturbing the healthy entry.
        let oversized = native_test_cache(&pool, 2.0);
        let outcome = cache.insert(
            native_prefix_key(2),
            MlxNativePrefixSnapshot::new(oversized, vec![2; 4], 4096, None),
        );
        assert!(!outcome.stored);
        assert_eq!(outcome.evictions, 0);
        assert!(outcome.evicted.is_empty());
        assert_eq!(outcome.retired.len(), 1);
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().logical_bytes, healthy_bytes);
        assert!(cache.contains_exact_tokens(&healthy_key, &[1; 4]));
        drop(outcome.retired);
        drop(outcome.evicted);
    }

    #[test]
    fn disk_writer_persists_queued_stores_before_shutdown() {
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "ax-engine-disk-writer-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let disk =
            Arc::new(crate::disk_prefix_cache::DiskPrefixCache::open(&dir).expect("open disk"));
        let key_bytes = crate::disk_prefix_cache::canonical_key_bytes(
            &crate::disk_prefix_cache::DiskPrefixKeyFields {
                model_id: "writer-model",
                artifact_fingerprint_sha256: "f".repeat(64).as_str(),
                route_policy: "writer-policy",
                layer_layout: "writer-layout",
                kv_payload_version: 3,
                block_size_tokens: 16,
                kv_quantization: "",
                kv_dtype: "",
                execution_signature: "",
                token_count: 4,
                tokens: &[5, 6, 7, 8],
            },
        );
        let payload: Arc<[u8]> = b"writer-payload".to_vec().into();

        let writer = DiskPrefixCacheWriter::spawn(Arc::clone(&disk)).expect("spawn writer");
        assert!(writer.enqueue(DiskPrefixWriteJob {
            key_bytes: key_bytes.clone(),
            payload: Arc::clone(&payload),
            prefill_output_token: Some(321),
            producer_cold_prefill_us: 1234,
            producer_serialize_us: 56,
        }));
        // Drop joins the worker after it drains the queue, so the entry
        // must be durable and readable afterwards.
        drop(writer);

        let entry = disk
            .get(&key_bytes)
            .expect("get")
            .expect("queued store must be durable after writer shutdown");
        assert_eq!(entry.payload, payload.as_ref());
        assert_eq!(entry.prefill_output_token, Some(321));
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn writer_calibration_seeds_cost_model_for_adaptive_admission() {
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "ax-engine-calib-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let disk =
            Arc::new(crate::disk_prefix_cache::DiskPrefixCache::open(&dir).expect("open disk"));
        let writer = DiskPrefixCacheWriter::spawn(Arc::clone(&disk)).expect("spawn writer");

        // Calibration runs before the worker serves jobs; poll briefly.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let snapshot = loop {
            if let Some(snapshot) = writer.cost_model().snapshot() {
                break snapshot;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "calibration must seed the cost model"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        };
        assert!(snapshot.write_bytes_per_us > 0.0);
        assert!(snapshot.restore_bytes_per_us > 0.0);

        // The seeded model unlocks adaptive admission (no NoCostModel).
        let (reason, _) =
            disk.policy()
                .evaluate_admission(4096, 1024, Some(60_000_000), Some(snapshot));
        assert!(
            matches!(
                reason,
                crate::disk_prefix_cache::DiskAdmissionReason::AdmittedPositiveValue
                    | crate::disk_prefix_cache::DiskAdmissionReason::PredictedNoSavings
            ),
            "cost model present -> value decision, got {reason:?}"
        );

        // EWMA updates move the estimate without panicking.
        writer.cost_model().record_write(1024 * 1024, 1000);
        writer.cost_model().record_restore(1024 * 1024, 500);
        assert!(writer.cost_model().snapshot().is_some());

        drop(writer);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn record_write_seeds_empty_cost_model() {
        let model = DiskCostModel::new();
        assert!(model.snapshot().is_none());
        model.record_write(1000, 100); // 10 B/us
        let snapshot = model.snapshot().expect("first write must seed the model");
        assert!(snapshot.write_bytes_per_us > 0.0);
        assert!(snapshot.restore_bytes_per_us > 0.0);
    }

    #[test]
    fn calibration_probe_filenames_are_unique_per_writer() {
        let a = next_calibration_probe_filename();
        let b = next_calibration_probe_filename();
        assert_ne!(a, b, "concurrent writers must not share a probe path");
        assert!(a.starts_with(".calib.tmp."));
        assert!(b.starts_with(".calib.tmp."));
    }

    /// Qwen3.8 27B: 16 full-attention layers (4 KV heads x 256) and 48
    /// gated-delta layers (48 value heads x 128 x 128 f32 state, conv dim
    /// 10240 x 3 tail rows in bf16).
    fn qwen38_27b_shape() -> PrefixSnapshotShape {
        let recurrent = 48u64 * 128 * 128 * 4;
        let conv = 3u64 * 10240 * 2;
        PrefixSnapshotShape {
            kv_layers: 16,
            kv_heads: 4,
            head_dim: 256,
            kv_elem_bytes: 2,
            linear_state_bytes: 48 * (recurrent + conv),
        }
    }

    #[test]
    fn snapshot_shape_matches_the_27b_hybrid_layout() {
        let shape = qwen38_27b_shape();
        // 64 KiB of K+V per token and ~146.8 MiB of fixed recurrent state.
        assert_eq!(shape.snapshot_bytes(1) - shape.snapshot_bytes(0), 64 * 1024);
        assert_eq!(shape.snapshot_bytes(0), 153_944_064);
        // A 6k-token snapshot already exceeds the flat 512 MiB default.
        assert!(shape.snapshot_bytes(6144) > DEFAULT_PREFIX_CACHE_MAX_BYTES);
    }

    #[test]
    fn model_aware_capacity_admits_long_hybrid_prompts() {
        let shape = qwen38_27b_shape();
        let gib = 1024u64 * 1024 * 1024;
        // 64 GB Mac mini: six 8k snapshots (~3.9 GiB) fit under the 8 GiB cap.
        let mini = MlxPrefixCachePolicy::model_aware_max_bytes(shape, Some(64 * gib));
        assert_eq!(mini, shape.snapshot_bytes(8192) * 6);
        assert!(mini > shape.snapshot_bytes(16_384));
        // 16 GB machines cap at one eighth of memory.
        let small = MlxPrefixCachePolicy::model_aware_max_bytes(shape, Some(16 * gib));
        assert_eq!(small, 2 * gib);
        // Unknown memory keeps the flat default.
        assert_eq!(
            MlxPrefixCachePolicy::model_aware_max_bytes(shape, None),
            DEFAULT_PREFIX_CACHE_MAX_BYTES
        );
    }

    #[test]
    fn context_aware_capacity_holds_two_snapshots_of_the_serving_context() {
        let shape = qwen38_27b_shape();
        let gib = 1024u64 * 1024 * 1024;
        let two = |tokens: u64| shape.snapshot_bytes(tokens) * 2;
        // A 16k pool changes nothing: six 8k snapshots already exceed two 16k ones.
        assert_eq!(
            MlxPrefixCachePolicy::model_aware_max_bytes_for_context(shape, Some(128 * gib), 16_384),
            shape.snapshot_bytes(8192) * 6
        );
        // The 2026-10-31 probe pool (`--total-blocks 4096`, 65,536 tokens):
        // two full-context snapshots, ~8.3 GiB, under the 16 GiB M5 Max cap.
        let m5 =
            MlxPrefixCachePolicy::model_aware_max_bytes_for_context(shape, Some(128 * gib), 65_536);
        assert_eq!(m5, two(65_536));
        assert!(m5 > 8 * gib && m5 < 9 * gib);
        // The 64 GB Mac mini stops at its one-eighth ceiling.
        assert_eq!(
            MlxPrefixCachePolicy::model_aware_max_bytes_for_context(shape, Some(64 * gib), 65_536),
            8 * gib
        );
        // Unknown memory keeps the flat default.
        assert_eq!(
            MlxPrefixCachePolicy::model_aware_max_bytes_for_context(shape, None, 65_536),
            DEFAULT_PREFIX_CACHE_MAX_BYTES
        );
        // The refresh replaces only the constructor's own value, never an
        // explicit or already-changed capacity.
        let constructed = MlxPrefixCachePolicy::model_aware_max_bytes(shape, Some(128 * gib));
        let policy = MlxPrefixCachePolicy {
            max_bytes: constructed,
            max_entries: DEFAULT_PREFIX_CACHE_MAX_ENTRIES,
        };
        assert_eq!(
            policy
                .with_context_aware_default_unless(
                    shape,
                    Some(128 * gib),
                    65_536,
                    constructed,
                    false
                )
                .max_bytes,
            m5
        );
        assert_eq!(
            policy
                .with_context_aware_default_unless(
                    shape,
                    Some(128 * gib),
                    65_536,
                    constructed,
                    true
                )
                .max_bytes,
            constructed
        );
        let changed = MlxPrefixCachePolicy {
            max_bytes: constructed + 1,
            ..policy
        };
        assert_eq!(
            changed
                .with_context_aware_default_unless(
                    shape,
                    Some(128 * gib),
                    65_536,
                    constructed,
                    false
                )
                .max_bytes,
            constructed + 1
        );
    }

    #[test]
    fn model_aware_capacity_never_drops_below_the_flat_default() {
        let tiny = PrefixSnapshotShape {
            kv_layers: 2,
            kv_heads: 2,
            head_dim: 64,
            kv_elem_bytes: 2,
            linear_state_bytes: 0,
        };
        assert_eq!(
            MlxPrefixCachePolicy::model_aware_max_bytes(tiny, Some(64 * 1024 * 1024 * 1024)),
            DEFAULT_PREFIX_CACHE_MAX_BYTES
        );
    }

    #[test]
    fn explicit_capacity_is_never_overridden() {
        let shape = qwen38_27b_shape();
        let memory = Some(64u64 * 1024 * 1024 * 1024);
        let default_policy = MlxPrefixCachePolicy::default();
        let resized = default_policy.with_model_aware_default_unless(shape, memory, false);
        assert!(resized.max_bytes > DEFAULT_PREFIX_CACHE_MAX_BYTES);
        assert_eq!(resized.max_entries, default_policy.max_entries);
        // Operator set the env var: untouched, even to the default value.
        let explicit = default_policy.with_model_aware_default_unless(shape, memory, true);
        assert_eq!(explicit.max_bytes, DEFAULT_PREFIX_CACHE_MAX_BYTES);
        // A caller-supplied non-default policy is untouched, including disabled.
        for max_bytes in [0, 123_456_789] {
            let custom = MlxPrefixCachePolicy {
                max_bytes,
                max_entries: 8,
            };
            assert_eq!(
                custom.with_model_aware_default_unless(shape, memory, false),
                custom
            );
        }
    }
}
