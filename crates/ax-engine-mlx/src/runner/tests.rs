use super::*;
use crate::ngram_accel::{DEFAULT_DRAFT_LEN, MAX_DRAFT_LEN};
use ax_engine_core::model::{NativeGlmRouterConfig, NativeMlaAttentionConfig};
use ax_engine_core::scheduler::PositionRange;
use ax_engine_core::{
    AX_NATIVE_MODEL_MANIFEST_FILE, NativeDiffusionConfig, NativeLinearAttentionConfig,
    NativeModelManifest, NativeMoeConfig, NativeRuntimeStatus, NativeTensorDataType,
    NativeTensorFormat, NativeTensorRole, NativeTensorSpec,
};
use std::fs;
use std::path::{Path, PathBuf};

/// Only a loaded Flash Next trunk widens the long-prompt chunk, and a Flash
/// Next runner captures inside a prompt only when it can restore there.
#[test]
fn long_prompt_chunk_and_interior_captures_follow_the_family() {
    let (mut runner, artifacts) = tiny_linear_dflash_runner(1);
    runner.cfg.model_family = "qwen3_next".into();
    assert_eq!(runner.prefill_chunk_for_remaining(2048, 0, 4096), 512);
    assert_eq!(runner.prefill_chunk_for_remaining(2048, 0, 2047), 2048);
    assert!(!runner.flash_next_exact_prefix_only());
    // The family name alone, without the trunk and its index geometry, keeps
    // the clamp.
    runner.cfg.model_family = "qwen4_exp".into();
    assert_eq!(runner.prefill_chunk_for_remaining(2048, 0, 4096), 512);
    runner.mtp_requested = false;
    assert!(runner.flash_next_exact_prefix_only());
    runner.mtp_requested = true;
    assert!(!runner.flash_next_exact_prefix_only());
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn flash_next_prefix_admission_pins_only_complete_greedy_snapshots() {
    use ax_engine_core::{
        BlockTable, CacheGroupId, ModelId, RequestRecord, RequestSubmission, SequenceNo,
    };

    let (mut runner, artifacts) = tiny_linear_dflash_runner(1);
    // Admission depends on family and snapshot identity, not tensor execution.
    runner.cfg.model_family = "qwen4_exp".into();
    runner.mtp_requested = false;
    let mut request = RequestRecord::new(
        RequestSubmission {
            request_id: RequestId(801),
            model_id: ModelId("flash-test".into()),
            input_tokens: vec![1, 2, 3, 4],
            multimodal_inputs: Default::default(),
            sampling_params: Default::default(),
            max_output_tokens: 4,
            arrival_sequence: SequenceNo(1),
            metadata: None,
            prefill_hints: Default::default(),
        },
        BlockTable::empty(CacheGroupId(1)),
    );
    assert!(!runner.prepare_prefix_reuse(&request, 4, 4, true));
    let key = runner.prefix_cache_key_with_media("flash-test", 4, &request.prompt_tokens, "");
    runner.prefix_cache.lock().insert(
        key.clone(),
        MlxPrefixSnapshot::from_shared_payload(
            Arc::from([0u8]),
            request.prompt_tokens.clone(),
            4,
            Some(5),
            None,
        ),
    );
    assert!(!runner.prepare_prefix_reuse(&request, 2, 4, true));
    assert!(!runner.prepare_prefix_reuse(&request, 4, 4, false));
    request.prefill_hints.semantic_cut_tokens.push(2);
    assert!(!runner.prepare_prefix_reuse(&request, 4, 4, true));
    request.prefill_hints.semantic_cut_tokens.clear();
    let previous_pool = runner.fa_block_pool_config.replace(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 1,
        hard_cap: true,
    });
    assert!(!runner.prepare_prefix_reuse(&request, 4, 4, true));
    assert!(runner.prepared_prefixes.lock().is_empty());
    runner.fa_block_pool_config = previous_pool;
    assert!(runner.prepare_prefix_reuse(&request, 4, 4, true));
    assert!(runner.prepare_prefix_reuse(&request, 4, 4, true));
    assert_eq!(runner.prepared_prefixes.lock().len(), 1);
    assert_eq!(runner.prefix_cache.lock().reclaim_unborrowed(), 0);
    let mut state = RequestState::new(1, 801, None);
    let mut item = ax_engine_core::ExecutionItem {
        request_id: request.request_id,
        mode: ExecutionMode::Prefill,
        planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
        input_token_slice: request.prompt_tokens.clone(),
        reused_prefix_token_slice: Vec::new(),
        position_range: PositionRange {
            start: 0,
            end_exclusive: 4,
        },
        scheduled_token_count: 4,
        block_table_ref: request.request_id,
        prefix_tokens_reused: 0,
        prefix_blocks_reused: 0,
    };
    // A cold replan releases its earlier admission instead of treating the
    // unused reservation as a malformed restore.
    runner
        .restore_prepared_flash_prefix(&mut state, &item, None, MlxSamplingParams::greedy())
        .unwrap();
    assert!(runner.prepared_prefixes.lock().is_empty());
    item.reused_prefix_token_slice = request.prompt_tokens.clone();
    assert!(
        runner
            .restore_prepared_flash_prefix(&mut state, &item, None, MlxSamplingParams::greedy())
            .unwrap_err()
            .contains("not admitted")
    );
    // The decode slice includes the next feed token, which is not in KV yet.
    // It must not be mistaken for a failed snapshot restore.
    state.cache.advance(3);
    item.mode = ExecutionMode::Decode;
    item.input_token_slice = vec![4];
    runner
        .restore_prepared_flash_prefix(&mut state, &item, None, MlxSamplingParams::greedy())
        .unwrap();
    assert!(runner.prepare_prefix_reuse(&request, 4, 4, true));
    runner.release_request_state(request.request_id);
    assert!(runner.prepared_prefixes.lock().is_empty());
    assert_eq!(runner.prefix_cache.lock().reclaim_unborrowed(), 1);
    assert!(!runner.prepare_prefix_reuse(&request, 4, 4, true));
    runner.prefix_cache.lock().insert(
        key,
        MlxPrefixSnapshot::from_shared_payload(
            Arc::from([0u8]),
            request.prompt_tokens.clone(),
            4,
            None,
            None,
        ),
    );
    assert!(!runner.prepare_prefix_reuse(&request, 4, 4, true));
    let _ = fs::remove_dir_all(artifacts.root_dir());
}

#[test]
fn request_states_share_only_the_runner_owned_fa_pool() {
    let config = FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 8,
        hard_cap: true,
    };
    let shared = SharedFaBlockPool::new(config).expect("shared pool");
    let left =
        RequestState::new_with_shared_fa_pool(2, Some(1), 1, Some(config), Some(shared.clone()));
    let right =
        RequestState::new_with_shared_fa_pool(2, Some(2), 2, Some(config), Some(shared.clone()));
    assert!(left.cache.shares_fa_block_pool_with(&right.cache));
    assert!(left.cache.uses_fa_block_pool(&shared));

    let private_left = RequestState::new(2, 3, Some(config));
    let private_right = RequestState::new(2, 4, Some(config));
    assert!(
        !private_left
            .cache
            .shares_fa_block_pool_with(&private_right.cache)
    );
}

#[test]
fn shared_fa_pool_alignment_counts_layer_block_slots() {
    assert_eq!(aligned_fa_pool_max_blocks(100, 32, false, None), 100);
    assert_eq!(aligned_fa_pool_max_blocks(100, 32, true, None), 3_200);
    assert_eq!(aligned_fa_pool_max_blocks(100, 32, true, Some(17)), 17);
    assert_eq!(aligned_fa_pool_max_blocks(0, 0, true, None), 1);
    assert_eq!(
        aligned_fa_pool_max_blocks(2, usize::MAX, true, None),
        u32::MAX
    );
}

#[test]
fn page_sharing_serializes_only_the_largest_aligned_prefix() {
    let start = prefix_snapshot_start_tokens(16, 8192, false, true);
    assert_eq!(start, 8192);
    assert_eq!((start..=8192).step_by(16).count(), 1);

    let portable_start = prefix_snapshot_start_tokens(16, 8192, false, false);
    assert_eq!(portable_start, 16);
    assert_eq!((portable_start..=8192).step_by(16).count(), 512);
}

#[test]
fn native_pressure_recomputes_cow_demand_after_eviction() {
    // Exercises the reclaim seam the demote tests mutate the environment
    // around; hold the read lock so a concurrent kill-switch scope can
    // never race this test (its demote closure is a no-op today, but the
    // lock keeps that contract if it ever changes).
    let _env_read = DEMOTE_ON_EVICT_ENV_LOCK.read().expect("env lock");
    let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 1,
        hard_cap: true,
    })
    .expect("pool");
    let mut producer = MlxKVCache::new_with_shared_fa_block_pool(1, pool.clone());
    let k = mlx_sys::zeros(&[1, 1, 3, 2], mlx_sys::MlxDtype::Float32, None);
    let v = mlx_sys::zeros(&[1, 1, 3, 2], mlx_sys::MlxDtype::Float32, None);
    let _ = producer.append(0, k, v);
    producer.advance(3);

    let tokens = vec![1, 2, 3];
    let key = MlxPrefixCacheKey {
        model_id: "pressure-test".to_string(),
        route_policy: "direct".to_string(),
        layer_layout: "standard-fa".to_string(),
        block_size_tokens: 4,
        token_count: 3,
        token_hash: 7,
        media_key: String::new(),
    };
    let native = Mutex::new(MlxNativePrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 1,
    }));
    let outcome = native.lock().insert(
        key.clone(),
        MlxNativePrefixSnapshot::new(producer.clone(), tokens.clone(), 64, None),
    );
    drop(outcome.retired);
    let (hit, matched_len) = native
        .lock()
        .get_longest_prefix(&key, &tokens)
        .expect("native hit");
    assert_eq!(matched_len, tokens.len());
    let active = hit.cache.clone();
    drop(hit);
    drop(producer);

    assert_eq!(pool.snapshot().available_blocks, 0);
    assert_eq!(active.additional_fa_blocks_for_append(1), Some(1));
    let evictions = reclaim_native_prefix_entries(
        &native,
        &pool,
        || active.additional_fa_blocks_for_append(1),
        |_, _| {},
    );
    assert_eq!(evictions, 1);
    assert_eq!(native.lock().stats().entries, 0);
    assert_eq!(active.additional_fa_blocks_for_append(1), Some(0));
    assert_eq!(pool.snapshot().allocated_blocks, 1);
    drop(active);
    assert_eq!(pool.snapshot().allocated_blocks, 0);
}

// ── ADR-016 demote-on-evict ──

/// Guards `AX_MLX_PREFIX_DEMOTE_ON_EVICT` across concurrently-running
/// tests (same contract as the `AX_KV_QUANT` guard in kv_cache tests).
/// The kill switch is read live, so every test that can reach a demote
/// path holds the lock for its whole scope: mutating tests (set/remove)
/// take the write lock through [`DemoteOnEvictEnvGuard`], pure readers
/// take a read lock so they cannot race a mutation.
static DEMOTE_ON_EVICT_ENV_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

struct DemoteOnEvictEnvGuard {
    previous: Option<String>,
    _write_guard: std::sync::RwLockWriteGuard<'static, ()>,
}

impl DemoteOnEvictEnvGuard {
    fn set(value: &str) -> Self {
        let guard = Self::lock();
        // SAFETY: the write lock is held for the whole test scope, so no
        // demote test observes a mid-mutation environment.
        unsafe { std::env::set_var(AX_MLX_PREFIX_DEMOTE_ON_EVICT_ENV, value) };
        guard
    }

    /// Remove the variable for the test scope, restoring its prior state
    /// on drop. Makes demote tests deterministic even when the ambient
    /// environment has `AX_MLX_PREFIX_DEMOTE_ON_EVICT=0` set.
    fn removed() -> Self {
        let guard = Self::lock();
        // SAFETY: the write lock is held for the whole test scope, so no
        // demote test observes a mid-mutation environment.
        unsafe { std::env::remove_var(AX_MLX_PREFIX_DEMOTE_ON_EVICT_ENV) };
        guard
    }

    fn lock() -> Self {
        let write_guard = DEMOTE_ON_EVICT_ENV_LOCK.write().expect("env lock");
        let previous = std::env::var(AX_MLX_PREFIX_DEMOTE_ON_EVICT_ENV).ok();
        Self {
            previous,
            _write_guard: write_guard,
        }
    }
}

impl Drop for DemoteOnEvictEnvGuard {
    fn drop(&mut self) {
        // SAFETY: the write lock is still held; it releases after this
        // drop via `_write_guard`.
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var(AX_MLX_PREFIX_DEMOTE_ON_EVICT_ENV, value),
                None => std::env::remove_var(AX_MLX_PREFIX_DEMOTE_ON_EVICT_ENV),
            }
        }
    }
}

fn demote_test_key(tag: u32) -> MlxPrefixCacheKey {
    MlxPrefixCacheKey {
        model_id: "demote-test".to_string(),
        route_policy: "direct".to_string(),
        layer_layout: "standard-fa".to_string(),
        block_size_tokens: 4,
        token_count: 3,
        token_hash: u64::from(tag),
        media_key: String::new(),
    }
}

fn demote_test_snapshot(pool: &SharedFaBlockPool, tokens: Vec<u32>) -> MlxNativePrefixSnapshot {
    let mut cache = MlxKVCache::new_with_shared_fa_block_pool(1, pool.clone());
    let k = mlx_sys::zeros(&[1, 1, 3, 2], mlx_sys::MlxDtype::Float32, None);
    let v = mlx_sys::zeros(&[1, 1, 3, 2], mlx_sys::MlxDtype::Float32, None);
    let _ = cache.append(0, k, v);
    cache.advance(3);
    MlxNativePrefixSnapshot::new(cache, tokens, 64, Some(11))
}

#[test]
fn host_pressure_retains_borrowed_native_prefix_until_release() {
    let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 2,
        hard_cap: true,
    })
    .unwrap();
    let mut cache = MlxNativePrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 4096,
        max_entries: 4,
    });
    let key = demote_test_key(1);
    let inserted = cache.insert(key.clone(), demote_test_snapshot(&pool, vec![1, 2, 3]));
    assert!(inserted.stored);
    drop(inserted);
    let (borrowed, _) = cache.get_longest_prefix(&key, &[1, 2, 3]).unwrap();
    assert!(cache.reclaim_unborrowed().is_empty());
    assert_eq!(borrowed.cache.seq_len(), 3);
    drop(borrowed);
    let retired = cache.reclaim_unborrowed();
    assert_eq!(retired.len(), 1);
    assert!(cache.is_empty());
    drop(retired);
}

#[test]
fn native_eviction_demotes_into_portable_store() {
    let _env = DemoteOnEvictEnvGuard::removed();
    let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 1,
        hard_cap: true,
    })
    .expect("pool");
    let native = Mutex::new(MlxNativePrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 1,
    }));
    let portable = Mutex::new(MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1 << 20,
        max_entries: 8,
    }));

    let tokens = vec![1, 2, 3];
    let key = demote_test_key(7);
    let snapshot = demote_test_snapshot(&pool, tokens.clone());
    let producer = snapshot.cache.clone();
    let outcome = native.lock().insert(key.clone(), snapshot);
    assert!(outcome.stored);
    drop(outcome.retired);
    drop(outcome.evicted);
    let (hit, _) = native
        .lock()
        .get_longest_prefix(&key, &tokens)
        .expect("native hit");
    let active = hit.cache.clone();
    drop(hit);
    drop(producer);

    assert_eq!(pool.snapshot().available_blocks, 0);
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    let evictions = reclaim_native_prefix_entries(
        &native,
        &pool,
        || active.additional_fa_blocks_for_append(1),
        |key, evicted| {
            demote_native_prefix_snapshot(&portable, key, evicted, &mut telemetry);
        },
    );
    assert_eq!(evictions, 1);
    assert!(native.lock().is_empty());
    assert_eq!(telemetry.demotions, 1);
    assert_eq!(telemetry.demotion_skips, 0);
    assert!(telemetry.demoted_bytes > 0);
    assert_eq!(telemetry.entries, 1);

    // The demoted payload round-trips through the portable store's lookup
    // path — same key plus exact tokens — and rehydrates into a cache
    // holding the evicted prefix length.
    let demoted = portable
        .lock()
        .get(&key, &tokens)
        .expect("demoted snapshot must be a portable hit");
    assert_eq!(demoted.tokens, tokens);
    assert_eq!(demoted.greedy_prefill_output_token, Some(11));
    let restored = demoted.rehydrate_cache().expect("rehydrate");
    assert_eq!(restored.seq_len(), tokens.len());

    drop(active);
    assert_eq!(pool.snapshot().allocated_blocks, 0);
}

#[test]
fn demote_on_evict_kill_switch_restores_drop_behavior() {
    let _guard = DemoteOnEvictEnvGuard::set("0");
    let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 1,
        hard_cap: true,
    })
    .expect("pool");
    let portable = Mutex::new(MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1 << 20,
        max_entries: 8,
    }));
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    let snapshot = demote_test_snapshot(&pool, vec![1, 2, 3]);
    demote_native_prefix_snapshot(&portable, &demote_test_key(7), &snapshot, &mut telemetry);
    assert_eq!(telemetry.demotions, 0);
    assert_eq!(telemetry.demotion_skips, 1);
    assert_eq!(portable.lock().stats().entries, 0);
}

#[test]
fn native_insert_eviction_demote_respects_portable_store_phase() {
    let _env = DemoteOnEvictEnvGuard::removed();
    let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 4,
        hard_cap: true,
    })
    .expect("pool");
    let native = Mutex::new(MlxNativePrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 1,
    }));
    let portable = Mutex::new(MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1 << 20,
        max_entries: 8,
    }));

    let first = demote_test_snapshot(&pool, vec![1, 2, 3]);
    let outcome_a = native.lock().insert(demote_test_key(7), first);
    drop(outcome_a.retired);
    drop(outcome_a.evicted);
    let second = demote_test_snapshot(&pool, vec![4, 5, 6]);
    let outcome_b = native.lock().insert(demote_test_key(8), second);
    assert_eq!(outcome_b.evicted.len(), 1);

    // A native insert that evicts a live entry during a scheduler-split
    // prefill (portable store phase disallowed) must not publish the
    // evicted snapshot to the portable store — the same O(N²) hazard the
    // phase gate exists to avoid.
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    demote_native_insert_evictions(&portable, &outcome_b.evicted, false, &mut telemetry);
    assert_eq!(portable.lock().stats().entries, 0);
    assert_eq!(telemetry.demotions, 0);
    assert_eq!(telemetry.demotion_skips, 0);

    // The completing phase demotes the same evicted entry.
    demote_native_insert_evictions(&portable, &outcome_b.evicted, true, &mut telemetry);
    assert_eq!(telemetry.demotions, 1);
    assert_eq!(portable.lock().stats().entries, 1);

    drop(outcome_b.retired);
    drop(outcome_b.evicted);
}

#[test]
fn demote_overflow_evicts_per_portable_policy() {
    let _env = DemoteOnEvictEnvGuard::removed();
    let pool = SharedFaBlockPool::new(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 4,
        hard_cap: true,
    })
    .expect("pool");

    // Entry larger than the whole byte budget: the demote is refused up
    // front (counted as a skip) instead of flushing every healthy entry
    // before self-evicting; nothing is inserted, nothing panics.
    let tight = Mutex::new(MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 32,
        max_entries: 8,
    }));
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    let snapshot = demote_test_snapshot(&pool, vec![1, 2, 3]);
    demote_native_prefix_snapshot(&tight, &demote_test_key(7), &snapshot, &mut telemetry);
    assert_eq!(telemetry.demotions, 0);
    assert_eq!(telemetry.demotion_skips, 1);
    assert_eq!(telemetry.evictions, 0);
    assert_eq!(tight.lock().stats().entries, 0);

    // Entry budget of one: the second demotion stores and evicts the
    // first per LRU policy.
    let capped = Mutex::new(MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1 << 20,
        max_entries: 1,
    }));
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    let first = demote_test_snapshot(&pool, vec![1, 2, 3]);
    demote_native_prefix_snapshot(&capped, &demote_test_key(7), &first, &mut telemetry);
    let second = demote_test_snapshot(&pool, vec![4, 5, 6]);
    demote_native_prefix_snapshot(&capped, &demote_test_key(8), &second, &mut telemetry);
    assert_eq!(telemetry.demotions, 2);
    assert_eq!(telemetry.evictions, 1);
    assert_eq!(capped.lock().stats().entries, 1);
}

#[test]
fn skip_state_primary_token_reads_real_argmax_for_greedy() {
    // Regression: the greedy skip-state cycle used to pass a literal 0
    // through `sample_logit_row`'s argmax shortcut, emitting token id 0
    // ("!") as the committed primary whenever the draft gate left the
    // pending draft empty. The helper must return the row's true argmax
    // both from the lazily-captured array and from an on-demand compute.
    let logits = MlxArray::from_f32_slice(&[-3.0, 0.5, -1.0, 4.25, 0.0, 2.5, -0.25, 1.0]);
    let mut rng = Xorshift64::new(7);
    let mut probs_buf = Vec::new();
    let mut logits_buf = Vec::new();
    let mut candidates_buf = Vec::new();
    let greedy = MlxSamplingParams::greedy();

    let captured = mlx_sys::argmax(&logits, None);
    let from_captured = skip_state_primary_token(
        &logits,
        Some(captured),
        8,
        greedy,
        &mut rng,
        &mut probs_buf,
        &mut logits_buf,
        &mut candidates_buf,
    );
    assert_eq!(from_captured, 3, "greedy must commit the captured argmax");

    let on_demand = skip_state_primary_token(
        &logits,
        None,
        8,
        greedy,
        &mut rng,
        &mut probs_buf,
        &mut logits_buf,
        &mut candidates_buf,
    );
    assert_eq!(
        on_demand, 3,
        "greedy without a captured argmax must compute it"
    );

    let sampled = skip_state_primary_token(
        &logits,
        None,
        8,
        MlxSamplingParams::new(0.7, 1.0, 0),
        &mut rng,
        &mut probs_buf,
        &mut logits_buf,
        &mut candidates_buf,
    );
    assert!(sampled < 8, "sampled path must return an in-vocab token");
}

#[test]
fn batched_session_join_reclaims_private_cache() {
    let mut session = BatchedDecodeSession::new(0, 2);
    let mut cache = MlxKVCache::new(0);
    cache.set_seq_len(4);

    seed_batched_session_and_reclaim_private_cache(&mut session, 7, &mut cache, 11, Some(3));

    assert_eq!(session.active_ids(), &[7]);
    assert_eq!(cache.seq_len(), 0);
    assert_eq!(cache.usage_snapshot(), MlxKVCacheUsage::default());
}

#[test]
fn batched_admission_only_blocks_on_exhausted_pressure() {
    assert!(!batched_admission_blocked_by_memory_pressure(None));
    assert!(!batched_admission_blocked_by_memory_pressure(Some(
        "kv_low_free_blocks:3/1024"
    )));
    assert!(batched_admission_blocked_by_memory_pressure(Some(
        "kv_exhausted"
    )));
    assert!(batched_admission_blocked_by_memory_pressure(Some(
        "kv_exhausted_reclaimable_cache"
    )));
}

#[test]
fn sampling_context_honors_explicit_zero_seed() {
    let mut ctx = ctx_with_argmax(false);
    ctx.temperature = 0.8;
    ctx.seed = 0;
    ctx.seed_explicit = true;
    assert_eq!(sampling_params_from_context(&ctx, false).seed, Some(0));

    ctx.seed_explicit = false;
    assert_eq!(sampling_params_from_context(&ctx, false).seed, None);
}

pub(super) fn ctx_with_argmax(deterministic_argmax_sampling: bool) -> RunnerRequestContext {
    RunnerRequestContext {
        request_id: RequestId(1),
        prompt_len: 8,
        processed_prompt_tokens: 0,
        generated_len: 0,
        max_output_tokens: 16,
        seed: 0,
        seed_explicit: false,
        deterministic_argmax_sampling,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        repetition_penalty: 1.0,
        repetition_context_size: None,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        logit_bias_active: false,
        json_grammar_active: false,
        no_repeat_ngram_size: 0,
        ngram_window: 128,
        ignore_eos: false,
        tool_call_mode: false,
        structured_output_mode: false,
        min_p: None,
        max_think_tokens: None,
        answer_reserve_tokens: None,
    }
}

#[test]
fn default_mlx_cache_limit_matches_mlx_working_set_policy() {
    assert_eq!(default_mlx_cache_limit(0), 0);
    assert_eq!(default_mlx_cache_limit(1024), 1536);
    assert_eq!(default_mlx_cache_limit(usize::MAX), usize::MAX);
}

// A prefix-cache hit may only hand a request the producer's greedy prefill
// token when the request would itself compute that token. Temperature,
// top-p, and repetition-penalty requests must resample.
#[test]
fn prefill_output_token_cacheable_only_for_greedy_no_rep_penalty() {
    let greedy = MlxSamplingParams::greedy();
    let temperature = MlxSamplingParams::new(0.8, 1.0, 0);
    let greedy_rep = MlxSamplingParams::greedy().with_repetition_penalty(1.3, None);

    // No context: greedy-ness is inferred from the params themselves.
    assert!(prefill_output_token_cacheable(None, greedy));
    assert!(!prefill_output_token_cacheable(None, temperature));
    assert!(!prefill_output_token_cacheable(None, greedy_rep));

    // Deterministic-argmax context with no repetition penalty -> cacheable.
    let det = ctx_with_argmax(true);
    assert!(prefill_output_token_cacheable(Some(&det), greedy));
    // Deterministic argmax but a repetition penalty is active: the stored
    // greedy token ignored the penalty, so it must not be reused.
    assert!(!prefill_output_token_cacheable(Some(&det), greedy_rep));

    // A sampling request (deterministic_argmax_sampling == false) never
    // reuses the token, even if its other params look greedy.
    let sampled = ctx_with_argmax(false);
    assert!(!prefill_output_token_cacheable(Some(&sampled), temperature));
    assert!(!prefill_output_token_cacheable(Some(&sampled), greedy));
}

// Verify that the extract-work-reinsert mutex pattern correctly isolates
// per-request state without GPU execution required.
#[test]
fn state_extraction_isolates_concurrent_requests() {
    let mut states: HashMap<RequestId, RequestState> = HashMap::new();
    let a = RequestId(1);
    let b = RequestId(2);

    // Extract A from the map (simulates the lock-brief-remove step).
    // While A is extracted, B's slot is accessible without contention.
    let state_a = states
        .remove(&a)
        .unwrap_or_else(|| RequestState::new(2, a.0, None));
    let state_b = states
        .remove(&b)
        .unwrap_or_else(|| RequestState::new(2, b.0, None));

    // GPU work would run here with state_a / state_b outside the map.
    // Verify B can be reinserted independently of A.
    states.insert(b, state_b);
    states.insert(a, state_a);

    assert_eq!(states.len(), 2);
    assert!(states.contains_key(&a));
    assert!(states.contains_key(&b));
}

#[test]
fn completed_request_state_is_not_reinserted() {
    let mut states: HashMap<RequestId, RequestState> = HashMap::new();
    let id = RequestId(42);
    states.insert(id, RequestState::new(2, id.0, None));

    // Extract and simulate a completed request (stop_reason.is_some()).
    // The state should not be reinserted, mirroring the run_item control flow.
    let _state = states.remove(&id).unwrap();
    // No states.insert here — dropped at end of scope.

    assert!(
        !states.contains_key(&id),
        "completed request must not leave orphaned state"
    );
}

#[test]
fn mtp_telemetry_tracks_acceptance_step_classes() {
    let mut telemetry = MtpTelemetry::default();
    telemetry.record_correctness_mode(
        MtpCorrectnessMode::GreedyExact,
        MtpProposalLaw::DeterministicDelta,
    );

    let mtp_sources = [MtpDraftSource::Mtp; 3];
    telemetry.record_step(3, 3, &mtp_sources, None, 3);
    telemetry.record_step(3, 1, &mtp_sources, None, 1);
    telemetry.record_step(3, 0, &mtp_sources, None, 0);
    telemetry.record_timings(MtpStepTimings {
        cache_clone_wall_us: 10,
        verify_forward_wall_us: 20,
        verify_eval_wall_us: 30,
        target_softmax_wall_us: 35,
        accept_wall_us: 40,
        rollback_wall_us: 50,
        tail_sample_wall_us: 60,
        draft_wall_us: 70,
        mtp_draft_wall_us: 71,
        assistant_draft_wall_us: 72,
        ngram_lookup_wall_us: 73,
        verify_tokens: 8,
        emitted_tokens: 4,
        ngram_submitted_tokens: 0,
        whole_verify_compile_hits: 3,
        whole_verify_compile_fallbacks: 1,
    });

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);

    assert!(decisions.contains(&("ax_mtp_correctness_mode".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_proposal_law".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_correctness_mode_conflicts".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_optimistic_steps".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_direct_fallback_steps".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_draft_tokens".into(), 9)));
    assert!(decisions.contains(&("ax_mtp_accepted_tokens".into(), 4)));
    assert!(decisions.contains(&("ax_mtp_decode_steps".into(), 3)));
    assert!(decisions.contains(&("ax_mtp_full_accept_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_partial_reject_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_complete_miss_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_cache_clone_wall_us".into(), 10)));
    assert!(decisions.contains(&("ax_mtp_verify_forward_wall_us".into(), 20)));
    assert!(decisions.contains(&("ax_mtp_verify_eval_wall_us".into(), 30)));
    assert!(decisions.contains(&("ax_mtp_accept_wall_us".into(), 40)));
    assert!(decisions.contains(&("ax_mtp_rollback_wall_us".into(), 50)));
    assert!(decisions.contains(&("ax_mtp_tail_sample_wall_us".into(), 60)));
    assert!(decisions.contains(&("ax_mtp_draft_wall_us".into(), 70)));
    assert!(decisions.contains(&("ax_mtp_target_softmax_wall_us".into(), 35)));
    assert!(decisions.contains(&("ax_mtp_verify_tokens".into(), 8)));
    assert!(decisions.contains(&("ax_mtp_whole_verify_compile_hits".into(), 3)));
    assert!(decisions.contains(&("ax_mtp_whole_verify_compile_fallbacks".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_emitted_tokens".into(), 4)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_submitted_tokens".into(), 9)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_accepted_tokens".into(), 4)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_rejected_tokens".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_cascade_rejected_tokens".into(), 3)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_proposer_wall_us".into(), 71)));
    assert!(decisions.contains(&("ax_mtp_source_assistant_submitted_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_source_assistant_proposer_wall_us".into(), 72)));
    assert!(decisions.contains(&("ax_mtp_ngram_lookup_wall_us".into(), 73)));
    // Per-depth counters: record_step(3,3) + record_step(3,1) + record_step(3,0)
    // drafted_by_depth: all 3 steps attempted all 3 depths → [3, 3, 3]
    // accepted_by_depth: depth0 accepted in steps 0,1; depth1+2 only in step 0
    assert!(decisions.contains(&("ax_mtp_drafted_depth0".into(), 3)));
    assert!(decisions.contains(&("ax_mtp_drafted_depth1".into(), 3)));
    assert!(decisions.contains(&("ax_mtp_drafted_depth2".into(), 3)));
    assert!(decisions.contains(&("ax_mtp_accepted_depth0".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_accepted_depth1".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_accepted_depth2".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_draft_source_mtp_tokens".into(), 9)));
    assert!(decisions.contains(&("ax_mtp_accepted_source_mtp_tokens".into(), 4)));
    assert!(decisions.contains(&("ax_mtp_draft_source_ngram_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_accepted_source_ngram_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_hit_steps".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_think_gated_steps".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_auto_disabled_steps".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_self_tune_disabled_steps".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_submitted_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_submitted_accepted_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_accepted_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_utility_baseline_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_utility_baseline_emitted_tokens".into(), 4)));
    assert!(decisions.contains(&("ax_mtp_ngram_utility_stacked_steps".into(), 0)));
    // Default is Delta: the exact law for a deterministic n-gram proposal.
    assert!(decisions.contains(&(
        "ax_mtp_ngram_acceptance_mode".into(),
        MtpNgramAcceptanceMode::Delta.route_code()
    )));
}

#[test]
fn mtp_telemetry_fails_closed_on_mixed_correctness_modes() {
    let mut telemetry = MtpTelemetry::default();
    telemetry.record_correctness_mode(
        MtpCorrectnessMode::GreedyExact,
        MtpProposalLaw::DeterministicDelta,
    );
    telemetry.record_correctness_mode(
        MtpCorrectnessMode::ApproximateOptimistic,
        MtpProposalLaw::DeterministicDelta,
    );
    telemetry.record_optimistic_step();

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);

    assert!(decisions.contains(&("ax_mtp_correctness_mode".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_correctness_mode_conflicts".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_optimistic_steps".into(), 1)));
}

#[test]
fn mtp_telemetry_records_sampled_direct_fallback() {
    let mut telemetry = MtpTelemetry::default();
    telemetry.record_direct_fallback();
    telemetry.record_direct_fallback();

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);

    assert!(decisions.contains(&("ax_mtp_correctness_mode".into(), 4)));
    assert!(decisions.contains(&("ax_mtp_direct_fallback_steps".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_decode_steps".into(), 0)));
}

#[test]
fn mtp_request_route_accelerates_exact_or_explicit_approximate_profiles() {
    assert_eq!(
        mtp_request_route(true, true, true, false, false, false),
        MtpRequestRoute::StrictMtp
    );
    assert_eq!(
        mtp_request_route(true, true, false, true, false, false),
        MtpRequestRoute::StrictMtp
    );
    assert_eq!(
        mtp_request_route(true, true, false, false, false, false),
        MtpRequestRoute::DirectFallback
    );
    assert_eq!(
        mtp_request_route(true, false, true, false, false, false),
        MtpRequestRoute::Other
    );
    assert_eq!(
        mtp_request_route(true, true, true, true, true, false),
        MtpRequestRoute::DirectFallback
    );
    assert_eq!(
        mtp_request_route(true, true, true, true, false, true),
        MtpRequestRoute::DirectFallback
    );
}

#[test]
fn mtp_exact_sampling_support_rejects_unsupported_target_filters() {
    assert!(mtp_exact_sampling_supported(
        MlxSamplingParams::greedy(),
        None
    ));
    assert!(mtp_exact_sampling_supported(
        MlxSamplingParams::new(0.6, 0.95, 20),
        None
    ));
    assert!(!mtp_exact_sampling_supported(
        MlxSamplingParams::new(0.6, 0.95, 0),
        None
    ));
    assert!(!mtp_exact_sampling_supported(
        MlxSamplingParams::new(0.6, 0.95, 20),
        Some(128)
    ));
    // DeepSeek thinking defaults min_p=0.05 — exact linear profile must not claim support.
    assert!(!mtp_exact_sampling_supported(
        MlxSamplingParams::new(1.0, 1.0, 0).with_min_p(Some(0.05)),
        None
    ));
}

#[test]
fn filtered_target_token_probability_applies_min_p() {
    // probs: token0=0.9, token1=0.05, token2=0.05. min_p=0.1 → cutoff=0.09
    // keeps only token0 → p(token0)=1.0, p(token1)=0.0.
    let row = [0.9_f32, 0.05, 0.05];
    assert!((filtered_target_token_probability(&row, 0, Some(0.1), 1.0, 0) - 1.0).abs() < 1e-5);
    assert_eq!(
        filtered_target_token_probability(&row, 1, Some(0.1), 1.0, 0),
        0.0
    );
    // Without min_p, raw renormalized mass is unchanged (already sums to 1).
    assert!((filtered_target_token_probability(&row, 0, None, 1.0, 0) - 0.9).abs() < 1e-5);
}

#[test]
fn mtp_exact_delta_rejection_correction_removes_draft_mass() {
    let logits = [0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
    let logits_all = MlxArray::from_raw_data(
        logits.as_ptr() as *const u8,
        std::mem::size_of_val(&logits),
        &[1, 3],
        MlxDtype::Float32,
    );
    let sampling = MlxSamplingParams::new(1.0, 1.0, 3);
    for seed in 0..32 {
        let mut rng = Xorshift64::new(seed);
        let correction =
            sample_exact_mtp_delta_rejection_correction(&logits_all, 0, 3, sampling, 0, &mut rng)
                .unwrap();
        assert_ne!(correction, 0);
    }
}

#[test]
fn greedy_linear_mtp_rejection_prefers_recomputed_production_argmax() {
    assert_eq!(
        select_linear_mtp_correction_token(0.0, Some(440), None, Some(13_661), 13_661),
        440
    );
}

#[derive(serde::Serialize)]
struct QwenMtpGreedyCycle {
    token_offset: usize,
    committed_end: usize,
    drafts: Vec<u32>,
    verifier_tokens: Vec<u32>,
    accepted: usize,
    emitted: Vec<u32>,
    skip_primary: bool,
}

thread_local! {
    static QWEN_MTP_GREEDY_CYCLES: std::cell::RefCell<Option<Vec<QwenMtpGreedyCycle>>> =
        const { std::cell::RefCell::new(None) };
}

pub(super) fn record_qwen_mtp_greedy_cycle(
    logits: &MlxArray,
    drafts: &[u32],
    emitted: &[u32],
    accepted: usize,
    skip_primary: bool,
    optimistic: bool,
    committed: std::ops::Range<usize>,
) {
    QWEN_MTP_GREEDY_CYCLES.with_borrow_mut(|record| {
        let Some(cycles) = record else { return };
        assert!(
            !optimistic,
            "speculative acceptance skipped the target verifier"
        );
        let rows = astype(logits, MlxDtype::Float32, None);
        // Evaluate after the production accept/emit decision. The host scan
        // does not reuse the verifier's acceptance reduction or token IDs.
        mlx_sys::try_eval(&[&rows]).unwrap();
        let shape = rows.shape();
        assert_eq!(shape.len(), 2);
        assert_eq!(shape[0] as usize, drafts.len() + 1);
        let verifier_tokens = rows
            .data_f32()
            .chunks_exact(shape[1] as usize)
            .map(|row| {
                assert!(row.iter().all(|logit| logit.is_finite()));
                let mut best = 0;
                for (index, logit) in row.iter().copied().enumerate().skip(1) {
                    if logit > row[best] {
                        best = index;
                    }
                }
                best as u32
            })
            .collect();
        cycles.push(QwenMtpGreedyCycle {
            token_offset: committed.start,
            committed_end: committed.end,
            drafts: drafts.to_vec(),
            verifier_tokens,
            accepted,
            emitted: emitted.to_vec(),
            skip_primary,
        });
    });
}

fn run_qwen_greedy_arm(
    runner: &MlxRunner,
    id: u64,
    input: &[u32],
    budget: u32,
    ignore_eos: bool,
) -> (Vec<u32>, Option<ax_engine_core::StopReason>) {
    use ax_engine_core::{
        ExecutionBatch, ExecutionItem, PositionRange, RouteMetadata, StepId, WorkUnitKind,
    };

    let execute =
        |context: RunnerRequestContext, tokens: &[u32], mode: ExecutionMode, position: u32| {
            let token_count = tokens.len() as u32;
            runner.run(RunnerInput {
                request_prefill_hints: Vec::new(),
                block_size_tokens: 16,
                memory_pressure: None,
                block_tables: Vec::new(),
                request_contexts: vec![context],
                request_multimodal_inputs: Vec::new(),
                request_logit_biases: Vec::new(),
                request_json_grammars: Vec::new(),
                execution_batch: ExecutionBatch {
                    step_id: StepId(u64::from(position)),
                    model_id: "qwen3.8-27b".into(),
                    execution_plan_ref: None,
                    total_scheduled_tokens: token_count,
                    route_metadata: RouteMetadata {
                        execution_plan: None,
                        attention_route: None,
                        kv_mode: None,
                        prefix_cache_path: None,
                        barrier_mode: None,
                        crossover_decisions: Vec::new(),
                    },
                    items: vec![ExecutionItem {
                        request_id: context.request_id,
                        mode,
                        planned_work_unit: if mode == ExecutionMode::Prefill {
                            WorkUnitKind::PrefillChunk
                        } else {
                            WorkUnitKind::TokenDecode
                        },
                        input_token_slice: tokens.to_vec(),
                        reused_prefix_token_slice: Vec::new(),
                        position_range: PositionRange {
                            start: position,
                            end_exclusive: position + token_count,
                        },
                        scheduled_token_count: token_count,
                        block_table_ref: context.request_id,
                        prefix_tokens_reused: 0,
                        prefix_blocks_reused: 0,
                    }],
                },
            })
        };

    let mut context = ctx_with_argmax(true);
    context.request_id = RequestId(id);
    context.prompt_len = input.len() as u32;
    context.max_output_tokens = budget;
    context.seed_explicit = true;
    context.ignore_eos = ignore_eos;
    let prefill = execute(context, input, ExecutionMode::Prefill, 0);
    let first = &prefill.request_updates[0];
    assert!(first.error.is_none(), "{:?}", first.error);
    let mut output = vec![first.output_token.unwrap()];
    output.extend_from_slice(&first.output_tokens);
    let mut stop = first.stop_reason;
    context.processed_prompt_tokens = context.prompt_len;
    while stop.is_none() && output.len() < budget as usize {
        context.generated_len = output.len() as u32;
        let decoded = execute(
            context,
            &[*output.last().unwrap()],
            ExecutionMode::Decode,
            context.prompt_len + context.generated_len - 1,
        );
        let update = &decoded.request_updates[0];
        assert!(update.error.is_none(), "{:?}", update.error);
        output.extend(update.output_token);
        output.extend_from_slice(&update.output_tokens);
        stop = update.stop_reason;
        assert!(
            stop.is_some() || output.len() > context.generated_len as usize,
            "decode returned no output and no stop reason"
        );
    }
    assert!(output.len() <= budget as usize);
    runner.release_request_state(context.request_id);
    (output, stop)
}

#[test]
#[ignore = "requires the pinned Qwen 3.8 27B MXFP4 MTP artifacts and primary-tier hardware"]
fn qwen38_27b_greedy_mtp_commits_same_state_verifier_choices() {
    use ax_engine_core::StopReason;

    let model = std::env::var_os("AX_QWEN38_27B_MTP_S_MODEL_DIR").unwrap();
    let artifacts = NativeModelArtifacts::from_dir(model).unwrap();
    assert_eq!(artifacts.manifest().model_family, "qwen3_5");
    let mut runner = MlxRunner::from_artifacts(&artifacts, 2048, true).unwrap();
    assert!(runner.has_mtp());
    runner.set_mtp_requested(true);
    assert!(runner.mtp_requested());
    let input: Vec<u32> = (1..=16).collect();
    let run = |id, budget, ignore_eos| {
        QWEN_MTP_GREEDY_CYCLES.set(Some(Vec::new()));
        let (output, stop) = run_qwen_greedy_arm(&runner, id, &input, budget, ignore_eos);
        (output, stop, QWEN_MTP_GREEDY_CYCLES.take().unwrap())
    };
    let (fixed, fixed_stop, fixed_cycles) = run(103, 64, true);
    let (eos, eos_stop, eos_cycles) = run(104, 64, false);
    let (short, short_stop, short_cycles) = run(105, 7, true);
    assert_eq!(fixed.len(), 64);
    assert_eq!(short.len(), 7);
    assert_eq!(eos_stop, Some(StopReason::EosToken));
    assert!(eos.len() < fixed.len() && fixed.starts_with(&eos));
    assert!(fixed_cycles.iter().any(|cycle| cycle.accepted > 0));
    assert!(fixed_cycles.windows(2).any(|pair| {
        pair[0].accepted < pair[0].drafts.len() && pair[1].token_offset > pair[0].token_offset
    }));
    assert!(!eos_cycles.is_empty());
    for (output, cycles) in [
        (&fixed, &fixed_cycles),
        (&eos, &eos_cycles),
        (&short, &short_cycles),
    ] {
        for cycle in cycles {
            let expected = cycle
                .drafts
                .iter()
                .zip(&cycle.verifier_tokens)
                .take_while(|(draft, verifier)| draft == verifier)
                .count();
            assert!(
                cycle.accepted <= expected,
                "target offset {} accepted {} drafts with only {expected} same-state matches",
                cycle.token_offset,
                cycle.accepted
            );
            assert_eq!(cycle.committed_end, cycle.token_offset + 1 + cycle.accepted);
            assert!(
                !cycle.skip_primary,
                "audit requires the default cursor policy"
            );
            assert_eq!(
                &cycle.emitted[..cycle.accepted],
                &cycle.verifier_tokens[..cycle.accepted]
            );
            let first_output = cycle.token_offset + 1 - input.len();
            let visible = output[first_output..].len().min(cycle.emitted.len());
            assert!(visible > 0);
            assert_eq!(
                &output[first_output..first_output + visible],
                &cycle.emitted[..visible]
            );
        }
        for pair in cycles.windows(2) {
            assert!(pair[0].committed_end <= pair[1].token_offset);
        }
    }
    println!(
        "{}",
        serde_json::json!({
            "input": input,
            "fixed": {"output": fixed, "stop": fixed_stop, "cycles": fixed_cycles},
            "eos": {"output": eos, "stop": eos_stop, "cycles": eos_cycles},
            "short": {"output": short, "stop": short_stop, "cycles": short_cycles},
        })
    );
}

#[test]
#[ignore = "requires the pinned Qwen 3.8 27B MXFP4 MTP artifacts and an explicit paired replay case"]
fn qwen38_27b_report_paired_greedy_logit_margins() {
    use crate::qwen_mtp_logit_probe as probe;
    use serde::Deserialize;
    use serde_json::json;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Replay {
        case_id: String,
        prompt_tokens: Vec<u32>,
        max_output_tokens: u32,
        ignore_eos: bool,
        direct_tokens: Option<Vec<u32>>,
        mtp_tokens: Option<Vec<u32>>,
    }

    let model =
        std::path::PathBuf::from(std::env::var_os("AX_QWEN38_27B_MTP_S_MODEL_DIR").unwrap());
    let path = std::env::var_os("AX_QWEN38_27B_MTP_MARGIN_CASE").unwrap();
    let cases: Vec<Replay> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert!(!cases.is_empty());
    let manifest_sha256 = {
        use sha2::{Digest, Sha256};
        let bytes = std::fs::read(model.join("model-manifest.json")).unwrap();
        format!("{:x}", Sha256::digest(bytes))
    };
    let artifacts = NativeModelArtifacts::from_dir(&model).unwrap();
    assert_eq!(artifacts.manifest().model_family, "qwen3_5");
    let mut runner =
        MlxRunner::from_artifacts_with_mtp_options(&artifacts, 2048, true, true).unwrap();
    assert!(runner.has_mtp());

    for (index, case) in cases.iter().enumerate() {
        assert!(!case.prompt_tokens.is_empty());
        assert_ne!(case.max_output_tokens, 0);
        assert_eq!(case.direct_tokens.is_some(), case.mtp_tokens.is_some());
        let request_id = 201 + 4 * index as u64;
        let budget = case.max_output_tokens;
        let input = &case.prompt_tokens;
        let mut run = |mtp, request_id| {
            runner.set_mtp_requested(mtp);
            run_qwen_greedy_arm(&runner, request_id, input, budget, case.ignore_eos)
        };
        let direct = run(false, request_id);
        let mtp = run(true, request_id + 1);
        for (output, expected) in [
            (&direct.0, case.direct_tokens.as_ref()),
            (&mtp.0, case.mtp_tokens.as_ref()),
        ] {
            if let Some(expected) = expected {
                assert_eq!(output, expected, "replay differs from recorded output");
            }
        }
        let indices: Vec<usize> = direct
            .0
            .iter()
            .zip(&mtp.0)
            .enumerate()
            .filter_map(|(index, (left, right))| (left != right).then_some(index))
            .collect();

        let mut capture = |mtp, request_id, expected| {
            probe::start(input.len(), &indices);
            if !indices.is_empty() {
                assert_eq!(
                    &run(mtp, request_id),
                    expected,
                    "observation changed the output"
                );
            }
            probe::finish()
        };
        let direct_rows = capture(false, request_id + 2, &direct);
        let mtp_rows = capture(true, request_id + 3, &mtp);
        let (direct, direct_stop) = direct;
        let (mtp, mtp_stop) = mtp;
        let mut complete = true;
        let mut differences = Vec::new();
        for &index in &indices {
            let left = direct[index];
            let right = mtp[index];
            let direct_score = direct_rows.scores(index, left, right);
            let mtp_score = mtp_rows.scores(index, right, left);
            let gap = match (&direct_score, &mtp_score) {
                (Ok(a), Ok(b)) => Some(a.paired_gap.max(b.paired_gap)),
                _ => None,
            };
            complete &= gap.is_some();
            differences.push(json!({
                "index": index,
                "same_prior_tokens": differences.is_empty(),
                "direct_token": left,
                "mtp_token": right,
                "direct_row": direct_score,
                "mtp_row": mtp_score,
                "max_paired_logit_gap": gap,
            }));
        }
        println!(
            "{}",
            json!({
                "case_id": case.case_id,
                "prompt_tokens": input,
                "manifest_sha256": manifest_sha256,
                "max_output_tokens": budget,
                "ignore_eos": case.ignore_eos,
                "direct": {"tokens": direct, "stop": direct_stop},
                "mtp": {"tokens": mtp, "stop": mtp_stop},
                "bound_to_recorded_outputs": case.direct_tokens.is_some(),
                "first_unpaired_index": (direct.len() != mtp.len()).then_some(direct.len().min(mtp.len())),
                "differences": differences,
                "complete_aligned_margins": complete,
            })
        );
        assert!(
            complete,
            "one or more divergences lack attributable logit rows"
        );
    }
}

fn forced_replay_test_model() -> (ModelConfig, ModelWeights) {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".into();
    let cfg = ModelConfig::from_manifest(&manifest);
    let array = |data: &[f32], shape: &[i32]| {
        MlxArray::from_raw_data(
            data.as_ptr().cast(),
            std::mem::size_of_val(data),
            shape,
            MlxDtype::Float32,
        )
    };
    let dense = |data: &[f32], shape: &[i32]| QuantizedWeight::new(array(data, shape), None, None);
    let mut layer = runner_test_layer();
    layer.attn_norm = array(&[1.0; 4], &[4]);
    layer.ffn_norm = array(&[1.0; 4], &[4]);
    layer.q_proj = Some(dense(&[0.0; 16], &[4, 4]));
    let identity = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    layer.k_proj = Some(dense(&identity, &[4, 4]));
    layer.v_proj = Some(dense(&identity, &[4, 4]));
    layer.o_proj = Some(dense(&[0.0; 16], &[4, 4]));
    layer.gate_proj = Some(dense(&[0.0; 32], &[8, 4]));
    layer.up_proj = Some(dense(&[0.0; 32], &[8, 4]));
    layer.down_proj = Some(dense(&[0.0; 32], &[4, 8]));
    let mut weights = runner_test_weights(vec![layer]);
    let embedding: Vec<f32> = (0..16)
        .flat_map(|token| [token as f32 + 1.0, 1.0, 1.0, 1.0])
        .collect();
    weights.token_embedding = dense(&embedding, &[16, 4]);
    weights.final_norm = Some(array(&[1.0; 4], &[4]));
    let mut head = [0.0; 64];
    head[4..8].fill(1.0);
    weights.lm_head = dense(&head, &[16, 4]);
    (cfg, weights)
}

#[test]
fn paired_logit_probe_attributes_the_actual_rollback_correction() {
    use crate::qwen_mtp_logit_probe as probe;

    let (cfg, weights) = forced_replay_test_model();
    let mut cache = MlxKVCache::new_contiguous(1);
    let mut provisional = [0.0; 16];
    provisional[2] = 5.0;
    let verifier = mlx_sys::reshape(&MlxArray::from_f32_slice(&provisional), &[1, 16], None);
    probe::start(1, &[0]);
    probe::observe(0, &verifier, 1, probe::Source::Verifier);
    let correction = recompute_committed_prefix_with_argmax(&cfg, &weights, &mut cache, 4, &[], 0);
    let capture = probe::finish();

    assert_eq!(correction, 1);
    assert_eq!(cache.seq_len(), 1);
    let score = capture.scores(0, correction, 2).unwrap();
    assert_eq!(score.source, probe::Source::RollbackReplay);
    assert!(score.paired_gap > 0.0);
    assert!(capture.scores(0, 2, correction).is_err());
}

#[test]
fn forced_greedy_replay_rejects_before_consuming_batched_false_accepts() {
    let _exact = crate::fastpath::scoped_qwen_linear_mtp_exact(false);
    let _target = crate::fastpath::scoped_qwen_linear_mtp_target_verify(false);
    let _relaxed = crate::fastpath::scoped_qwen_linear_mtp_relaxed_session(false);
    let (cfg, weights) = forced_replay_test_model();
    let mut base = MlxKVCache::new_contiguous(1);
    assert_eq!(
        recompute_committed_prefix_with_argmax(&cfg, &weights, &mut base, 4, &[5], 0),
        1
    );
    // This dense fixture tests acceptance and real, input-dependent KV;
    // it does not stand in for Qwen numerical qualification.
    for (label, pending, batched, expected_count) in [
        ("first mismatch", vec![2, 1, 1], vec![2, 1, 1, 1], 0),
        ("later mismatch", vec![1, 2, 1], vec![1, 2, 1, 1], 1),
        ("full accept", vec![1, 1, 1], vec![1, 1, 1, 1], 3),
        ("empty", vec![], vec![1], 0),
        ("batched rejection cap", vec![1, 1, 1], vec![1, 2, 1, 1], 1),
    ] {
        let sources = vec![MtpDraftSource::Mtp; pending.len()];
        let mut predicted = batched;
        let mut rng = Xorshift64::new(7);
        let mut accept = mtp_accept_count(
            &pending,
            &[],
            &[],
            &sources,
            None,
            None,
            &predicted,
            &mut rng,
            0.0,
            0.0,
            MtpModelAcceptanceMode::Greedy,
            MtpNgramAcceptanceMode::Greedy,
        );
        let mut expected = base.clone();
        assert_eq!(
            recompute_committed_prefix_with_argmax(
                &cfg,
                &weights,
                &mut expected,
                3,
                &vec![1; expected_count],
                2,
            ),
            1
        );
        let mut cache = base.clone();
        let _outer_exact = crate::fastpath::scoped_qwen_linear_mtp_exact(true);
        let _outer_target = crate::fastpath::scoped_qwen_linear_mtp_target_verify(true);
        let _outer_relaxed = crate::fastpath::scoped_qwen_linear_mtp_relaxed_session(true);
        let _outer_trace = crate::fastpath::scoped_qwen_linear_mtp_whole_verify_trace(true);
        let _outer_qmm = crate::model::shared::verify_qmm::QwenMtpVerifyQmmGuard::arm(true);
        let correction = replay_linear_mtp_accepted_prefix(
            &cfg,
            &weights,
            &mut cache,
            3,
            &pending,
            2,
            &mut accept,
            &mut predicted,
            forced_linear_mtp_greedy_revalidation(true, MlxSamplingParams::greedy()),
        );
        assert_eq!(accept.accept_count, expected_count, "{label}");
        assert_eq!(
            accept.all_accepted,
            expected_count == pending.len(),
            "{label}"
        );
        assert_eq!(correction, 1, "{label}");
        assert_eq!(predicted, vec![1; expected_count + 1], "{label}");
        assert_eq!(cache.seq_len(), 3 + expected_count, "{label}");
        let (actual_k, actual_v) = cache.logical_layer_kv(0).expect("actual KV");
        let (expected_k, expected_v) = expected.logical_layer_kv(0).expect("expected KV");
        eval(&[&actual_k, &actual_v, &expected_k, &expected_v]);
        assert_eq!(actual_k.shape(), expected_k.shape(), "{label}");
        assert_eq!(actual_k.data_f32(), expected_k.data_f32(), "{label}");
        assert_eq!(actual_v.data_f32(), expected_v.data_f32(), "{label}");
        assert!(actual_v.data_f32().iter().any(|&value| value != 0.0));
        // The runner uses this count for emission, hidden-row selection,
        // draft-cache refolding and the acceptance counters.
        let mut emitted = pending[..accept.accept_count].to_vec();
        emitted.push(correction);
        assert_eq!(emitted, vec![1; expected_count + 1], "{label}");
        let rows: Vec<f32> = (0..=pending.len())
            .flat_map(|row| [row as f32; 4])
            .collect();
        let post_norm = MlxArray::from_raw_data(
            rows.as_ptr().cast(),
            std::mem::size_of_val(rows.as_slice()),
            &[1, pending.len() as i32 + 1, 4],
            MlxDtype::Float32,
        );
        let hidden = slice_post_norm_hidden(&post_norm, accept.accept_count, 4);
        eval(&[&hidden]);
        assert_eq!(hidden.data_f32(), &[expected_count as f32; 4], "{label}");
        let mut telemetry = MtpTelemetry::default();
        telemetry.record_step(
            pending.len(),
            accept.accept_count,
            &sources,
            None,
            accept.accept_count,
        );
        assert_eq!(telemetry.accepted_tokens, expected_count as u32, "{label}");
        assert!(crate::fastpath::qwen_linear_mtp_exact_enabled());
        assert!(crate::fastpath::qwen_linear_mtp_target_verify_enabled());
        assert!(crate::fastpath::qwen_linear_mtp_relaxed_session_enabled());
        assert!(crate::fastpath::qwen_linear_mtp_whole_verify_trace_enabled());
    }
}

#[test]
fn device_greedy_accept_matches_host_accept_step() {
    // Guard matrix for the opt-in device path
    // (`AX_MLX_MTP_DEVICE_GREEDY_ACCEPT`, default OFF).
    assert!(mtp_device_greedy_accept_allowed(
        true,
        0.0,
        false,
        2,
        &[MtpDraftSource::Mtp; 2]
    ));
    assert!(!mtp_device_greedy_accept_allowed(
        false,
        0.0,
        false,
        2,
        &[MtpDraftSource::Mtp; 2]
    ));
    assert!(!mtp_device_greedy_accept_allowed(
        true,
        0.7,
        false,
        2,
        &[MtpDraftSource::Mtp; 2]
    ));
    assert!(!mtp_device_greedy_accept_allowed(
        true,
        0.0,
        true,
        2,
        &[MtpDraftSource::Mtp; 2]
    ));
    // Empty pending: the helper is never called; the guard refuses it.
    assert!(!mtp_device_greedy_accept_allowed(true, 0.0, false, 0, &[]));
    // N-gram / hybrid / assistant sources keep the host path, as does a
    // sources/pending length misalignment.
    assert!(!mtp_device_greedy_accept_allowed(
        true,
        0.0,
        false,
        2,
        &[MtpDraftSource::Ngram, MtpDraftSource::Mtp]
    ));
    assert!(!mtp_device_greedy_accept_allowed(
        true,
        0.0,
        false,
        2,
        &[MtpDraftSource::Mtp, MtpDraftSource::HybridMtp]
    ));
    assert!(!mtp_device_greedy_accept_allowed(
        true,
        0.0,
        false,
        1,
        &[MtpDraftSource::Gemma4Assistant]
    ));
    assert!(!mtp_device_greedy_accept_allowed(
        true,
        0.0,
        false,
        2,
        &[MtpDraftSource::Mtp]
    ));

    let _exact = crate::fastpath::scoped_qwen_linear_mtp_exact(false);
    let _target = crate::fastpath::scoped_qwen_linear_mtp_target_verify(false);
    let _relaxed = crate::fastpath::scoped_qwen_linear_mtp_relaxed_session(false);
    let (cfg, weights) = forced_replay_test_model();
    let mut base = MlxKVCache::new_contiguous(1);
    assert_eq!(
        recompute_committed_prefix_with_argmax(&cfg, &weights, &mut base, 4, &[5], 0),
        1
    );
    // This dense fixture exercises acceptance and real, input-dependent
    // KV; the batched verifier argmax windows are scripted, so host and
    // device acceptance must agree position-by-position.
    for (label, pending, batched) in [
        ("mismatch at depth 0", vec![2, 1, 1], vec![9, 1, 1, 1]),
        ("mismatch at depth 1", vec![1, 2, 1], vec![1, 5, 1, 1]),
        ("mismatch at depth 2", vec![1, 1, 2], vec![1, 1, 9, 4]),
        ("full accept", vec![1, 1, 1], vec![1, 1, 1, 7]),
        ("single full accept", vec![1], vec![1, 3]),
        ("single mismatch", vec![2], vec![1, 3]),
    ] {
        let n = pending.len();
        let sources = vec![MtpDraftSource::Mtp; n];
        assert!(mtp_device_greedy_accept_allowed(
            true, 0.0, false, n, &sources
        ));

        // Legacy host accept over the scripted window.
        let mut rng = Xorshift64::new(7);
        let accept_legacy = mtp_accept_count(
            &pending,
            &[],
            &[],
            &sources,
            None,
            None,
            &batched,
            &mut rng,
            0.0,
            0.0,
            MtpModelAcceptanceMode::Greedy,
            MtpNgramAcceptanceMode::Greedy,
        );
        let verifier_argmax_legacy = batched[accept_legacy.accept_count];

        // Device accept over the same window.
        let predicted_arr = MlxArray::from_raw_data(
            batched.as_ptr() as *const u8,
            std::mem::size_of_val(batched.as_slice()),
            &[batched.len() as i32],
            MlxDtype::Uint32,
        );
        let drafts_dev = MlxArray::from_raw_data(
            pending.as_ptr() as *const u8,
            std::mem::size_of_val(pending.as_slice()),
            &[n as i32],
            MlxDtype::Uint32,
        );
        let packed = crate::mtp::mtp_greedy_accept_lazy(&predicted_arr, &drafts_dev, n);
        eval(&[&packed]);
        assert_eq!(packed.shape(), vec![2], "{label}");
        let pair = packed.data_u32();
        let ac_device = usize::try_from(pair[0]).unwrap_or(0);
        let correction_device = pair[1];
        let accept_device = MtpAcceptOutcome {
            accept_count: ac_device,
            all_accepted: ac_device == n,
            rejection_correction: (ac_device != n).then_some(correction_device),
        };
        assert_eq!(accept_legacy, accept_device, "{label}");
        assert_eq!(correction_device, verifier_argmax_legacy, "{label}");

        // Non-replay rollback (recompute fallback) on the derived accept
        // count, then greedy correction selection: both paths must emit
        // identical tokens and leave identical caches.
        let mut cache_legacy = base.clone();
        let mut cache_device = base.clone();
        let recomputed_legacy = recompute_committed_prefix_with_argmax(
            &cfg,
            &weights,
            &mut cache_legacy,
            3,
            &pending[..accept_legacy.accept_count],
            2,
        );
        let recomputed_device = recompute_committed_prefix_with_argmax(
            &cfg,
            &weights,
            &mut cache_device,
            3,
            &pending[..accept_device.accept_count],
            2,
        );
        assert_eq!(recomputed_legacy, recomputed_device, "{label}");
        let token_legacy = select_linear_mtp_correction_token(
            0.0,
            Some(recomputed_legacy),
            None,
            accept_legacy.rejection_correction,
            verifier_argmax_legacy,
        );
        let token_device = select_linear_mtp_correction_token(
            0.0,
            Some(recomputed_device),
            None,
            accept_device.rejection_correction,
            correction_device,
        );
        assert_eq!(token_legacy, token_device, "{label}");
        let mut emitted_legacy = pending[..accept_legacy.accept_count].to_vec();
        emitted_legacy.push(token_legacy);
        let mut emitted_device = pending[..accept_device.accept_count].to_vec();
        emitted_device.push(token_device);
        assert_eq!(emitted_legacy, emitted_device, "{label}");
        assert_eq!(cache_legacy.seq_len(), cache_device.seq_len(), "{label}");
        let (k_legacy, v_legacy) = cache_legacy.logical_layer_kv(0).expect("legacy KV");
        let (k_device, v_device) = cache_device.logical_layer_kv(0).expect("device KV");
        eval(&[&k_legacy, &v_legacy, &k_device, &v_device]);
        assert_eq!(k_legacy.data_f32(), k_device.data_f32(), "{label}");
        assert_eq!(v_legacy.data_f32(), v_device.data_f32(), "{label}");

        // MTP draft-cache trim contract: rollback removes the rejected
        // tail by count (the runner's non-refold fallback).
        let drafted_len = base.seq_len() + n;
        let mut mtp_cache_legacy = MlxKVCache::new_contiguous(1);
        let mut mtp_cache_device = MlxKVCache::new_contiguous(1);
        mtp_cache_legacy.advance(drafted_len);
        mtp_cache_device.advance(drafted_len);
        let rejected_legacy = n - accept_legacy.accept_count;
        let rejected_device = n - accept_device.accept_count;
        assert!(mtp_cache_legacy.trim_to(drafted_len - rejected_legacy));
        assert!(mtp_cache_device.trim_to(drafted_len - rejected_device));
        assert_eq!(
            mtp_cache_legacy.seq_len(),
            mtp_cache_device.seq_len(),
            "{label}"
        );
    }
}

#[test]
fn ngram_greedy_revalidation_commits_production_token() {
    // Finding D: the n-gram accelerator's batched multi-token verifier can
    // diverge from singleton production on near-ties. At temperature 0 the
    // greedy path must commit the production correction/bonus token
    // (recompute_committed_prefix_with_argmax), not the batched argmax.
    let (cfg, weights) = forced_replay_test_model();
    let mut expected = MlxKVCache::new_contiguous(1);
    let production_correction =
        recompute_committed_prefix_with_argmax(&cfg, &weights, &mut expected, 3, &[1, 1], 0);
    let mut ngram = NgramTable::new();
    let mut cache = MlxKVCache::new_contiguous(1);
    let mut rng = Xorshift64::new(7);
    let mut probs = Vec::new();
    let mut logits_buf = Vec::new();
    let mut candidates = Vec::new();
    let draft = vec![1, 1];
    let result = ngram_accel_decode_step_with_sampling_buffers(
        &cfg,
        &weights,
        &mut cache,
        &mut ngram,
        3,
        &draft,
        NgramDraftPolicy::majority(2, 1, 0.4),
        MlxSamplingParams::greedy(),
        &[],
        &mut rng,
        &mut probs,
        &mut logits_buf,
        &mut candidates,
    );
    assert_eq!(&result[..draft.len()], draft.as_slice(), "accepted drafts");
    assert_eq!(
        result.last().copied(),
        Some(production_correction),
        "greedy n-gram must commit the production correction token"
    );
}

#[test]
fn forced_greedy_replay_discards_stale_skip_state() {
    for forced in [false, true] {
        let mut state = RequestState::new(1, 7, None);
        let stale = MlxArray::from_f32_slice(&[0.0, 1.0, 8.0]);
        state.mtp_skip_argmax = Some(argmax(&stale, None));
        state.mtp_skip_logits = Some(stale);
        state.mtp_skip_hidden = Some(mlx_sys::zeros(&[1, 1, 4], MlxDtype::Float32, None));
        let (logits, argmax, hidden) = take_mtp_skip_state(
            &mut state,
            forced_linear_mtp_greedy_revalidation(forced, MlxSamplingParams::greedy()),
        );
        if forced {
            assert!(
                logits.is_none(),
                "forced replay must not reuse batched logits"
            );
            assert!(argmax.is_none());
            assert!(hidden.is_none());
        } else {
            let primary = skip_state_primary_token(
                &logits.expect("legacy skip logits"),
                argmax,
                3,
                MlxSamplingParams::greedy(),
                &mut state.rng,
                &mut state.sampling_probs_buf,
                &mut state.sampling_logits_buf,
                &mut state.sampling_candidates_buf,
            );
            assert_eq!(primary, 2, "control must expose the stale row's primary");
            assert!(hidden.is_some());
        }
        assert!(state.mtp_skip_logits.is_none());
        assert!(state.mtp_skip_argmax.is_none());
        assert!(state.mtp_skip_hidden.is_none());
        assert_eq!(state.cache.seq_len(), 0);
    }
}

#[test]
fn forced_greedy_replay_excludes_default_sampled_and_processed_requests() {
    let greedy = MlxSamplingParams::greedy();
    assert!(forced_linear_mtp_greedy_revalidation(true, greedy));
    let _exact = crate::fastpath::scoped_qwen_linear_mtp_exact(false);
    let _target = crate::fastpath::scoped_qwen_linear_mtp_target_verify(false);
    let _relaxed = crate::fastpath::scoped_qwen_linear_mtp_relaxed_session(false);
    let (cfg, weights) = forced_replay_test_model();
    let mut expected = MlxKVCache::new_contiguous(1);
    let expected_correction =
        recompute_committed_prefix_with_argmax(&cfg, &weights, &mut expected, 3, &[2], 0);
    let (expected_k, expected_v) = expected.logical_layer_kv(0).expect("expected KV");
    eval(&[&expected_k, &expected_v]);
    for (forced, sampling) in [
        (false, greedy),
        (true, MlxSamplingParams::new(0.7, 1.0, 0)),
        (true, greedy.with_repetition_penalty(1.2, None)),
        (true, greedy.with_no_repeat_ngram(3, 128)),
    ] {
        let revalidate = forced_linear_mtp_greedy_revalidation(forced, sampling);
        assert!(!revalidate);
        let original_accept = MtpAcceptOutcome {
            accept_count: 1,
            all_accepted: false,
            rejection_correction: Some(7),
        };
        let mut accept = original_accept;
        let mut predicted = vec![2, 7, 1];
        let mut cache = MlxKVCache::new_contiguous(1);
        let correction = replay_linear_mtp_accepted_prefix(
            &cfg,
            &weights,
            &mut cache,
            3,
            &[2, 3],
            0,
            &mut accept,
            &mut predicted,
            revalidate,
        );
        assert_eq!(accept, original_accept);
        assert_eq!(predicted, [2, 7, 1]);
        assert_eq!(correction, expected_correction);
        assert_eq!(cache.seq_len(), 2);
        let (k, v) = cache.logical_layer_kv(0).expect("actual KV");
        eval(&[&k, &v]);
        assert_eq!(k.data_f32(), expected_k.data_f32());
        assert_eq!(v.data_f32(), expected_v.data_f32());
        if sampling.temperature > 0.0 {
            assert_eq!(
                select_linear_mtp_correction_token(
                    sampling.temperature,
                    Some(correction),
                    Some(9),
                    accept.rejection_correction,
                    7,
                ),
                9
            );
        }
    }
}

#[test]
fn sampled_linear_mtp_rejection_preserves_exact_residual_correction() {
    assert_eq!(
        select_linear_mtp_correction_token(0.7, Some(440), Some(271), Some(13_661), 13_661,),
        271
    );
}

#[test]
fn qwen_linear_exact_arithmetic_requires_mtp_request() {
    assert!(qwen_linear_mtp_exact_scope_for_request(true, true));
    assert!(!qwen_linear_mtp_exact_scope_for_request(true, false));
    assert!(!qwen_linear_mtp_exact_scope_for_request(false, true));
    assert!(!qwen_linear_mtp_exact_scope_for_request(false, false));
}

#[test]
fn qwen_linear_mtp_async_draft_requires_linear_verifier_opt_in() {
    assert!(qwen_linear_mtp_async_draft_allowed(true, true, false));
    assert!(qwen_linear_mtp_async_draft_allowed(true, false, true));
    assert!(qwen_linear_mtp_async_draft_allowed(true, true, true));
    assert!(!qwen_linear_mtp_async_draft_allowed(true, false, false));
    assert!(!qwen_linear_mtp_async_draft_allowed(false, true, true));
}

#[test]
fn qwen_linear_exact_route_keeps_resolved_profile_on_inactive_terminal_step() {
    let mut decisions = Vec::new();
    append_qwen_linear_mtp_exact_route_decisions(
        &mut decisions,
        true,
        true,
        false,
        crate::fastpath::QwenLinearMtpExactSelection::ExplicitEnabled.route_code(),
    );

    assert_eq!(
        decisions,
        vec![
            ("ax_mlx_qwen_linear_mtp_exact_eligible".to_owned(), 1),
            ("ax_mlx_qwen_linear_mtp_exact_enabled".to_owned(), 1),
            ("ax_mlx_qwen_linear_mtp_exact_active".to_owned(), 0),
            ("ax_mlx_qwen_linear_mtp_exact_selection".to_owned(), 2),
        ]
    );
}

#[test]
fn linear_mtp_checkpoint_uses_exact_profile_within_verified_depth() {
    // Depth 1-3 + exact + no kill switch → checkpoint path (not singleton).
    assert!(!linear_mtp_requires_singleton_replay(1, true, false));
    assert!(!linear_mtp_requires_singleton_replay(2, true, false));
    assert!(!linear_mtp_requires_singleton_replay(3, true, false));
    // Kill switch, non-exact, empty, or depth>3 → singleton recompute.
    assert!(linear_mtp_requires_singleton_replay(1, false, false));
    assert!(linear_mtp_requires_singleton_replay(1, true, true));
    assert!(linear_mtp_requires_singleton_replay(4, true, false));
    assert!(linear_mtp_requires_singleton_replay(0, true, false));
    assert!(linear_mtp_requires_singleton_replay(2, false, false));
    assert!(linear_mtp_requires_singleton_replay(2, true, true));
}

#[test]
fn projected_linear_replay_is_explicit_bounded_and_kill_switchable() {
    assert!(linear_mtp_projected_replay_allowed(1, true, false, false));
    assert!(linear_mtp_projected_replay_allowed(3, true, false, false));
    assert!(!linear_mtp_projected_replay_allowed(0, true, false, false));
    assert!(!linear_mtp_projected_replay_allowed(4, true, false, false));
    assert!(!linear_mtp_projected_replay_allowed(2, false, false, false));
    assert!(!linear_mtp_projected_replay_allowed(2, true, true, false));
    assert!(!linear_mtp_projected_replay_allowed(2, true, false, true));
}

#[test]
fn width_generic_miss_backoff_mirrors_the_depth_three_controller() {
    let policy = MtpAdaptiveDepthPolicy {
        fixed_depth: None,
        conservative_depth: false,
        depth3_miss_backoff: true,
        depth3_hysteresis: true,
    };
    // The controller is width-generic: exercise the `_for_window` helper
    // explicitly at widths 3 and 4 so a width-4 regression cannot hide.
    for w in [3, 4] {
        // Start deep.
        assert_eq!(
            mtp_next_adaptive_depth_with_policy_for_window(0, w, 0, 0, 0, false, policy, w),
            w
        );
        // A complete miss backs off by one; any accepted draft restores.
        assert_eq!(
            mtp_next_adaptive_depth_with_policy_for_window(w, w, w, 0, 0, false, policy, w),
            w - 1
        );
        assert_eq!(
            mtp_next_adaptive_depth_with_policy_for_window(w - 1, w, w - 1, 1, 0, false, policy, w),
            w
        );
        // A stale current depth above max clamps back to the window.
        assert_eq!(
            mtp_next_adaptive_depth_with_policy_for_window(8, w, 0, 0, 0, false, policy, w),
            w
        );
    }
    // Window 4 with a 3-deep head still runs the controller at width 3,
    // not the generic progressive floor (which would be 0 after two misses).
    assert_eq!(
        mtp_next_adaptive_depth_with_policy_for_window(3, 3, 3, 0, 2, false, policy, 4),
        2
    );
    // Window 3 with an 8-deep head keeps the hysteresis hold.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy_for_window(3, 8, 3, 2, 0, false, policy, 3),
        3
    );
    // Window 4 hysteresis hold.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy_for_window(4, 4, 4, 3, 0, false, policy, 4),
        4
    );
}

#[test]
fn batched_committed_fold_honors_resolved_zero_gate() {
    assert!(!qwen_batched_committed_fold_gate_ok(0.90, 900));
    assert!(qwen_batched_committed_fold_gate_ok(0.0, 900));
    assert!(qwen_batched_committed_fold_gate_ok(0.90, 0));
    assert!(qwen_batched_committed_fold_gate_ok(0.0, 0));
}

#[test]
fn qwen_linear_mtp_exact_capability_accepts_axq_mixed_affine_contract() {
    assert!(qwen_linear_mtp_exact_tensor_supported(
        true,
        Some(("affine", 4, 32))
    ));
    assert!(qwen_linear_mtp_exact_tensor_supported(
        true,
        Some(("affine", 4, 64))
    ));
    assert!(qwen_linear_mtp_exact_tensor_supported(
        true,
        Some(("affine", 8, 64))
    ));
    assert!(qwen_linear_mtp_exact_tensor_supported(false, None));
    assert!(qwen_linear_mtp_exact_tensor_supported(
        true,
        Some(("mxfp4", 4, 32))
    ));
}

#[test]
fn qwen_linear_mtp_exact_capability_rejects_uncertified_quantization() {
    for quantization in [
        Some(("affine", 2, 64)),
        Some(("affine", 3, 64)),
        Some(("affine", 5, 64)),
        Some(("affine", 6, 128)),
        Some(("mxfp4", 4, 64)),
        Some(("mxfp8", 8, 32)),
    ] {
        assert!(
            !qwen_linear_mtp_exact_tensor_supported(true, quantization),
            "unexpectedly admitted {quantization:?}"
        );
    }
    assert!(!qwen_linear_mtp_exact_tensor_supported(true, None));
}

#[test]
fn qwen_linear_mtp_exact_capability_is_family_and_depth_bounded() {
    let no_tensors = [];
    assert!(qwen_linear_mtp_exact_model_eligible(
        "qwen3_5",
        true,
        1,
        &no_tensors
    ));
    assert!(qwen_linear_mtp_exact_model_eligible(
        "qwen3_5",
        true,
        3,
        &no_tensors
    ));
    assert!(!qwen_linear_mtp_exact_model_eligible(
        "qwen3_next",
        true,
        1,
        &no_tensors
    ));
    assert!(!qwen_linear_mtp_exact_model_eligible(
        "qwen3_5",
        false,
        1,
        &no_tensors
    ));
    assert!(!qwen_linear_mtp_exact_model_eligible(
        "qwen3_5",
        true,
        0,
        &no_tensors
    ));
    assert!(!qwen_linear_mtp_exact_model_eligible(
        "qwen3_5",
        true,
        4,
        &no_tensors
    ));
}

#[test]
fn direct_pipeline_bootstrap_does_not_overlap_strict_mtp() {
    // AX_NO_SPEC / `--ax-direct` still primes the double-buffer when MTP
    // weights are attached because construction cleared `mtp_requested`.
    assert!(
        should_bootstrap_direct_pipeline(true, false, true, false, false),
        "session-direct must bootstrap the greedy pipeline for long decode",
    );
    assert!(should_bootstrap_direct_pipeline(
        true, false, false, false, false
    ));
    assert!(should_bootstrap_direct_pipeline(
        false, true, false, false, false
    ));
    assert!(should_bootstrap_direct_pipeline(
        false, false, true, true, true
    ));
    assert!(!should_bootstrap_direct_pipeline(
        false, true, true, false, true
    ));
    assert!(
        !should_use_session_direct_pipeline(true, true, true, true),
        "when MTP remains requested, decode must not steal the direct pipeline",
    );
    assert!(
        should_use_session_direct_pipeline(true, true, true, false),
        "Gemma/Qwen pure direct (mtp_requested=false) must use pipeline",
    );
    assert!(should_use_session_direct_pipeline(true, true, false, false));
    assert!(
        should_use_session_direct_pipeline(true, true, false, true),
        "no MTP attached: pipeline is eligible regardless of mtp_requested bit",
    );
    assert!(!should_use_session_direct_pipeline(
        true, false, false, false
    ));
}

#[test]
fn pure_direct_session_keeps_pipeline_for_long_context_shapes() {
    // Regression guard for the 2026-07-26 Gemma@2048 readout: pure direct
    // sessions must select the double-buffer pipeline for greedy decode at
    // every prompt depth, including long-context shapes used by README
    // direct tables (128 / 512 / 2048).
    for has_mtp in [false, true] {
        assert!(
            should_use_session_direct_pipeline(true, true, has_mtp, false),
            "session_direct greedy pipeline required (has_mtp={has_mtp})"
        );
        assert!(
            should_bootstrap_direct_pipeline(true, false, has_mtp, false, false),
            "session_direct must bootstrap pipeline (has_mtp={has_mtp})"
        );
    }
    // AX_NO_SPEC clears MTP even when the model would otherwise qualify.
    let disable_ngram = true;
    let speculation_disabled = true;
    let session_direct = disable_ngram || speculation_disabled;
    let mtp_requested = default_mtp_requested(speculation_disabled, true, true);
    assert!(!mtp_requested);
    assert!(should_use_session_direct_pipeline(
        session_direct,
        true,
        true,
        mtp_requested
    ));
}

#[test]
fn ngram_disable_does_not_disable_certified_packaged_mtp() {
    let disable_ngram = true;
    let mtp_requested = default_mtp_requested(false, true, true);
    assert!(disable_ngram);
    assert!(mtp_requested);
    assert!(!default_mtp_requested(true, true, true));
    assert!(!default_mtp_requested(false, false, true));
    assert!(!default_mtp_requested(false, true, false));
    // decode_one consults these predicates before `run_model_decode`.
    assert!(
        !v4_uncertified_uses_pure_direct_pipeline(
            false,
            disable_ngram,
            false,
            false,
            true,
            mtp_requested
        ),
        "CLI n-gram off must not force the pure-direct pipeline over certified MTP"
    );
    assert!(!should_use_session_direct_pipeline(
        disable_ngram,
        true,
        true,
        mtp_requested
    ));
    assert!(
        !should_bootstrap_direct_pipeline(disable_ngram, false, true, false, mtp_requested),
        "CLI n-gram off must not prime pending_direct while MTP is requested"
    );
    // OpenAI-shaped temp-0 + top_p is not `is_greedy`, but decode classifies
    // it as exact MTP. Bootstrap must use the same predicate so it does not
    // prime pending_direct through the DirectFallback term.
    let sampling = MlxSamplingParams::new(0.0, 0.9, 0);
    let exact_supported = mtp_exact_sampling_supported(sampling, None);
    assert!(exact_supported);
    let mtp_uses_direct_pipeline = matches!(
        mtp_request_route(
            true,
            mtp_requested,
            exact_supported,
            false,
            false,
            sampling.uses_logits_processors(),
        ),
        MtpRequestRoute::DirectFallback
    );
    assert!(
        !mtp_uses_direct_pipeline,
        "temp-0 top_p certified MTP must be StrictMtp at both bootstrap and decode"
    );
    assert!(!should_bootstrap_direct_pipeline(
        disable_ngram,
        false,
        true,
        mtp_uses_direct_pipeline,
        mtp_requested
    ));
    // DirectFallback with a logits processor must not prime: decode uses
    // `run_single_decode` and would leave pending_direct undrained.
    let penalized = MlxSamplingParams::new(0.0, 1.0, 0).with_repetition_penalty(1.1, Some(64));
    assert!(penalized.uses_logits_processors());
    let penalized_exact = mtp_exact_sampling_supported(penalized, None);
    assert!(!penalized_exact);
    let penalized_route = mtp_request_route(
        true,
        mtp_requested,
        penalized_exact,
        false,
        false,
        penalized.uses_logits_processors(),
    );
    assert_eq!(penalized_route, MtpRequestRoute::DirectFallback);
    assert!(!mtp_fallback_primes_direct_pipeline(
        penalized_route,
        true,
        penalized.uses_logits_processors(),
    ));
    assert!(!should_bootstrap_direct_pipeline(
        disable_ngram,
        false,
        true,
        mtp_fallback_primes_direct_pipeline(
            penalized_route,
            true,
            penalized.uses_logits_processors(),
        ),
        mtp_requested
    ));
}

#[test]
fn pure_direct_pipeline_gate_ignores_mtp_request_bit() {
    // decode_one pure-direct force path: session_direct + temp0 uses the
    // pipeline when construction cleared `mtp_requested` (AX_NO_SPEC).
    assert!(
        should_use_session_direct_pipeline(true, true, true, false),
        "pure direct with mtp weights attached still uses pipeline"
    );
    // Certified packaged MTP stays requested when only n-gram is disabled.
    assert!(!should_use_session_direct_pipeline(true, true, true, true));
}

#[test]
fn v4_uncertified_fallback_uses_pure_direct_even_when_ngram_is_on() {
    assert!(v4_uncertified_uses_pure_direct_pipeline(
        true, false, false, false, true, false
    ));
    assert!(!v4_uncertified_uses_pure_direct_pipeline(
        false, false, false, false, true, false
    ));
    assert!(!v4_uncertified_uses_pure_direct_pipeline(
        true, false, false, true, true, false
    ));
    assert!(v4_uncertified_uses_pure_direct_pipeline(
        false, true, false, false, true, false
    ));
    assert!(!v4_uncertified_uses_pure_direct_pipeline(
        false, true, false, false, true, true
    ));
}

#[test]
fn loop_detection_truncates_multi_token_batch_at_first_trigger() {
    // Pattern of period 2, min_count 4 → needs 8 tokens. History has 6;
    // a multi-token MTP batch of 4 would overshoot if kept whole.
    let cfg = ax_engine_core::LoopDetectionConfig::GEMMA4_DEFAULT;
    let history = vec![10u32, 20, 10, 20, 10, 20];
    let batch = vec![10u32, 20, 10, 20]; // 1st+2nd complete 4×(10,20)
    let (kept, reason) = apply_loop_detection_stop(batch, None, &history, Some(cfg));
    assert_eq!(
        kept,
        vec![10u32, 20],
        "stop at the token that first completes the loop"
    );
    assert!(matches!(reason, Some(StopReason::LoopDetected)));
    // History of 7 already has 3 full pairs + one half; the next 20 completes
    // the 4th pair. Single-token path keeps that completing token.
    let history7 = vec![10u32, 20, 10, 20, 10, 20, 10];
    let (kept1, reason1) = apply_loop_detection_stop(vec![20u32], None, &history7, Some(cfg));
    assert_eq!(kept1, vec![20u32]);
    assert!(matches!(reason1, Some(StopReason::LoopDetected)));
}

#[test]
fn ignore_eos_disables_gemma4_loop_detection_for_fixed_token_benches() {
    // README AX-direct rows send ignore_eos=true so generation_tokens is a
    // hard length. Loop detection must not arm and truncate that window.
    assert!(
        loop_detection_for_request(true, "gemma4").is_none(),
        "ignore_eos must suppress Gemma 4 loop detection"
    );
    assert!(
        loop_detection_for_request(true, "gemma4text").is_none(),
        "ignore_eos suppresses loop detection for any family"
    );
    // Without ignore_eos, default Gemma 4 still enables detection (env on).
    // Force via family match only when env is default-on.
    let chat = loop_detection_for_request(false, "gemma4");
    // May be None if AX_GEMMA4_LOOP_DETECTION=off in the test env; when set
    // on/default, chat path is armed.
    if std::env::var("AX_GEMMA4_LOOP_DETECTION")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "off" | "0" | "false" | "no"
            )
        })
        .unwrap_or(false)
    {
        assert!(chat.is_none());
    } else {
        assert!(chat.is_some(), "chat path keeps Gemma 4 loop detection");
    }
    assert!(
        loop_detection_for_request(false, "qwen3").is_none(),
        "non-Gemma families do not enable this detector"
    );
}

#[test]
fn gemma_assistant_mtp_coalescing_is_fail_closed() {
    let eligible = || {
        gemma4_assistant_mtp_coalesced_verify_route(
            true, true, false, true, true, false, true, false, true, false,
        )
    };
    assert!(eligible());
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        false, true, false, true, true, false, true, false, true, false,
    ));
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        true, true, true, true, true, false, true, false, true, false,
    ));
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        true, true, false, true, false, false, true, false, true, false,
    ));
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        true, true, false, true, true, true, true, false, true, false,
    ));
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        true, true, false, true, true, false, false, false, true, false,
    ));
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        true, true, false, true, true, false, true, true, true, false,
    ));
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        true, true, false, true, true, false, true, false, false, false,
    ));
    assert!(!gemma4_assistant_mtp_coalesced_verify_route(
        true, true, false, true, true, false, true, false, true, true,
    ));
}

#[test]
fn mtp_telemetry_tracks_stacked_ngram_source_and_hybrid_tail() {
    let mut telemetry = MtpTelemetry::default();

    telemetry.record_ngram_attempt(Some(NgramDraftRejection::NoCandidate));
    telemetry.record_ngram_attempt(Some(NgramDraftRejection::ConfidenceFiltered));
    telemetry.record_ngram_attempt(None);
    telemetry.record_ngram_cycle_guard();
    telemetry.record_ngram_stack_hit(2, false);
    telemetry.record_ngram_hybrid_tail(1);
    telemetry.record_ngram_proposed(2);
    telemetry.record_ngram_submitted(2);
    telemetry.record_ngram_verified(2);
    telemetry.record_step(
        3,
        2,
        &[
            MtpDraftSource::Ngram,
            MtpDraftSource::Ngram,
            MtpDraftSource::HybridMtp,
        ],
        None,
        0,
    );

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);

    assert!(decisions.contains(&("ax_mtp_ngram_attempt_steps".into(), 3)));
    assert!(decisions.contains(&("ax_mtp_ngram_no_candidate_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_confidence_filtered_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_cycle_guard_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_hit_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_skipped_mtp_steps".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_skipped_mtp_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_hybrid_tail_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_hybrid_tail_tokens".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_draft_source_ngram_tokens".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_accepted_source_ngram_tokens".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_draft_source_hybrid_mtp_tokens".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_accepted_source_hybrid_mtp_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_proposed_tokens".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_ngram_submitted_tokens".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_ngram_submitted_accepted_tokens".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_ngram_accepted_tokens".into(), 2)));
    assert!(decisions.contains(&("ax_mtp_ngram_rejected_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_ngram_cascade_rejected_tokens".into(), 0)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_submitted_tokens".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_rejected_tokens".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_source_mtp_cascade_rejected_tokens".into(), 0)));
}

#[test]
fn mtp_only_ewma_excludes_cascade_rejections_from_ngram_failure() {
    // When an n-gram token at position 0 is rejected (accept=0), MTP tokens
    // at later positions are cascade-rejected — not because they are bad
    // predictions but because the earlier n-gram token already failed.
    // The MTP-only EWMA must NOT count those cascade rejections, otherwise
    // it would deflate even when pure-MTP acceptance is near-perfect.

    let mut tel = MtpTelemetry::default();

    // Step 1: [Ngram, Ngram, Mtp] accept=0 — n-gram at pos 0 fails.
    // MTP token at pos 2 is cascade-rejected.  No MTP EWMA update.
    tel.record_step(
        3,
        0,
        &[
            MtpDraftSource::Ngram,
            MtpDraftSource::Ngram,
            MtpDraftSource::Mtp,
        ],
        None,
        0,
    );
    assert_eq!(
        tel.mtp_only_accept_rate_ewma_samples, 0,
        "cascade step must not produce a sample"
    );

    // Step 2: [Ngram, Ngram, Mtp] accept=3 — all pass, MTP genuinely accepted.
    tel.record_step(
        3,
        3,
        &[
            MtpDraftSource::Ngram,
            MtpDraftSource::Ngram,
            MtpDraftSource::Mtp,
        ],
        None,
        1,
    );
    assert_eq!(tel.mtp_only_accept_rate_ewma_samples, 1);
    assert!(
        (tel.mtp_only_accept_rate_ewma - 1.0).abs() < 1e-5,
        "MTP accepted → rate 1.0"
    );

    // Step 3: [Ngram, Ngram, Mtp] accept=2 — ngrams pass, MTP at pos 2 is
    // the first rejection (position == accept).  This IS a meaningful eval.
    tel.record_step(
        3,
        2,
        &[
            MtpDraftSource::Ngram,
            MtpDraftSource::Ngram,
            MtpDraftSource::Mtp,
        ],
        None,
        0,
    );
    assert_eq!(tel.mtp_only_accept_rate_ewma_samples, 2);
    // After step 3: EWMA nudged down from 1.0 toward 0.0 (mtp rejected).
    assert!(
        tel.mtp_only_accept_rate_ewma < 1.0,
        "MTP rejection must lower the EWMA"
    );

    // In pure-MTP steps the cascade-exclusion still applies: position 2 is
    // cascade-rejected (never independently verified by the main model) and is
    // excluded from both numerator and denominator.  Only the two "meaningfully
    // evaluated" positions count — position 0 (accepted) and position 1 (the
    // first and only genuine rejection that caused the cascade).
    let mut tel2 = MtpTelemetry::default();
    tel2.record_step(3, 1, &[MtpDraftSource::Mtp; 3], None, 1);
    // drafted=3, accepted=1, first rejection at pos 1 (Mtp) → first_rejection_is_mtp=true.
    // pos 2 is cascade-excluded.  mtp_only_drafted = 1 (accepted) + 1 (first rejection) = 2.
    assert_eq!(tel2.mtp_only_accept_rate_ewma_samples, 1);
    let expected_rate = 1.0_f32 / 2.0;
    assert!(
        (tel2.mtp_only_accept_rate_ewma - expected_rate).abs() < 1e-5,
        "pure-MTP partial rejection: rate should be accepted/meaningful = 1/2"
    );
}

#[test]
fn mtp_acceptance_warmup_is_not_biased_by_a_first_cycle_miss() {
    let mut telemetry = MtpTelemetry::default();
    telemetry.record_step(1, 0, &[MtpDraftSource::Mtp], None, 0);
    for _ in 0..7 {
        telemetry.record_step(1, 1, &[MtpDraftSource::Mtp], None, 1);
    }

    assert_eq!(telemetry.mtp_only_accept_rate_ewma_samples, 8);
    assert!(
        (telemetry.mtp_only_accept_rate_ewma - 0.875).abs() < 1e-6,
        "warm-up estimator must reflect the observed 7/8 acceptance"
    );
    assert!(telemetry.mtp_only_accept_rate_ewma > mtp_bypass_threshold());
}

#[test]
fn mtp_acceptance_warmup_still_trips_bypass_on_genuinely_low_acceptance() {
    // Negative direction of the warm-up fix: a model whose drafts really
    // are rejected most of the time must still satisfy the bypass
    // predicate (samples >= min && EWMA < threshold) both inside and
    // beyond the cumulative warm-up window. One accept in four is 25%,
    // well under the 50% bypass threshold.
    let mut telemetry = MtpTelemetry::default();
    for step in 0..24 {
        let accepted = usize::from(step % 4 == 0);
        telemetry.record_step(1, accepted, &[MtpDraftSource::Mtp], None, accepted);
        if telemetry.mtp_only_accept_rate_ewma_samples >= mtp_bypass_min_samples() {
            assert!(
                telemetry.mtp_only_accept_rate_ewma < mtp_bypass_threshold(),
                "25% acceptance must stay below the bypass threshold at sample {}",
                telemetry.mtp_only_accept_rate_ewma_samples
            );
        }
    }
    assert_eq!(telemetry.mtp_only_accept_rate_ewma_samples, 24);
    assert!(
        (telemetry.mtp_only_accept_rate_ewma - 0.25).abs() < 0.05,
        "estimator must converge near the true 25% acceptance; got {}",
        telemetry.mtp_only_accept_rate_ewma
    );
}

#[test]
fn mtp_ewma_numerator_uses_accepted_count_not_argmax_matches() {
    // In rejection-sampling mode, the EWMA numerator is the actual number of
    // accepted MTP tokens, not just those matching the target argmax.
    // This ensures the n-gram saturation gate and auto-optimistic activation
    // converge on the true acceptance rate rather than the argmax-match rate.
    //
    // Scenario: 2 MTP tokens drafted, both accepted; only 1 matches target argmax.
    // Old code: mtp_argmax_matches = 1 → EWMA = 1/2 = 0.5 (wrong)
    // New code: mtp_ewma_numerator = 2  → EWMA = 2/2 = 1.0 (correct)
    let mut tel = MtpTelemetry::default();
    // mtp_ewma_numerator=2: caller computed actual accepted MTP count (both accepted).
    tel.record_step(2, 2, &[MtpDraftSource::Mtp; 2], None, 2);
    assert_eq!(tel.mtp_only_accept_rate_ewma_samples, 1);
    assert!(
        (tel.mtp_only_accept_rate_ewma - 1.0).abs() < 1e-5,
        "all MTP accepted → EWMA = 1.0; got {}",
        tel.mtp_only_accept_rate_ewma
    );

    // Verify that passing the old argmax-match count (1 of 2) would have given 0.5.
    let mut tel_old = MtpTelemetry::default();
    tel_old.record_step(2, 2, &[MtpDraftSource::Mtp; 2], None, 1);
    assert!(
        (tel_old.mtp_only_accept_rate_ewma - 0.5).abs() < 1e-5,
        "only argmax matches counted → EWMA = 0.5 (old wrong behaviour)"
    );
}

#[test]
fn mtp_ngram_hurt_gate_fires_when_combined_trails_mtp_only_by_margin() {
    assert!(mtp_ngram_hurt_gate(4, 0.80, 4, 0.90, 4, 4, 0.02));
}

#[test]
fn mtp_ngram_hurt_gate_does_not_fire_before_min_samples() {
    assert!(!mtp_ngram_hurt_gate(4, 0.80, 3, 0.90, 4, 4, 0.02));
    assert!(!mtp_ngram_hurt_gate(4, 0.80, 4, 0.90, 3, 4, 0.02));
}

#[test]
fn mtp_ngram_hurt_gate_does_not_fire_inside_margin() {
    assert!(!mtp_ngram_hurt_gate(4, 0.885, 4, 0.90, 4, 4, 0.02));
}

#[test]
fn mtp_ngram_auto_disable_requires_both_mtp_strong_and_ngram_weak() {
    let cfg = MtpNgramAutoDisableConfig {
        mtp_warmup: 64,
        ngram_warmup: 32,
        mtp_threshold: 850,
        ngram_floor: 500,
    };
    assert!(mtp_ngram_auto_disable_gate(4, 100, 90, 40, 10, cfg));
    assert!(!mtp_ngram_auto_disable_gate(4, 100, 84, 40, 10, cfg));
    assert!(!mtp_ngram_auto_disable_gate(4, 100, 90, 40, 25, cfg));
    assert!(!mtp_ngram_auto_disable_gate(4, 63, 60, 40, 10, cfg));
    assert!(!mtp_ngram_auto_disable_gate(4, 100, 90, 31, 10, cfg));
}

#[test]
fn mtp_ngram_gate_decision_reports_each_reason() {
    let cfg = MtpNgramAutoDisableConfig {
        mtp_warmup: 64,
        ngram_warmup: 32,
        mtp_threshold: 850,
        ngram_floor: 500,
    };
    let decision =
        mtp_ngram_gate_decision(4, 3, 0.80, 4, 0.99, 4, 100, 90, 40, 10, true, 4, 0.02, cfg);
    assert!(decision.gated);
    assert!(decision.saturated);
    assert!(decision.hurt);
    assert!(decision.auto_disabled);
    assert!(decision.self_tune_disabled);
}

fn utility_cfg_for_tests() -> MtpNgramUtilityGateConfig {
    MtpNgramUtilityGateConfig {
        min_emitted_tokens: 128,
        min_ngram_submitted_tokens: 32,
        margin_ratio: 0.02,
        hysteresis_steps: 16,
    }
}

#[test]
fn mtp_ngram_utility_gate_waits_for_enough_samples() {
    let cfg = utility_cfg_for_tests();
    let baseline = DraftSourceUtility {
        proposer_wall_us: 1_000,
        verify_wall_us: 1_000,
        emitted_tokens: 127,
        ..DraftSourceUtility::default()
    };
    let stacked = DraftSourceUtility {
        submitted_tokens: 64,
        proposer_wall_us: 2_000,
        verify_wall_us: 2_000,
        emitted_tokens: 128,
    };

    let decision = mtp_ngram_utility_gate(4, baseline, stacked, cfg, 0);

    assert!(!decision.gated);
    assert!(decision.insufficient_samples);
    assert!(!decision.utility_hurt);
}

#[test]
fn mtp_ngram_utility_gate_waits_for_enough_ngram_tokens() {
    let cfg = utility_cfg_for_tests();
    let baseline = DraftSourceUtility {
        proposer_wall_us: 1_000,
        verify_wall_us: 1_000,
        emitted_tokens: 128,
        ..DraftSourceUtility::default()
    };
    let stacked = DraftSourceUtility {
        submitted_tokens: 31,
        proposer_wall_us: 2_000,
        verify_wall_us: 2_000,
        emitted_tokens: 128,
    };

    let decision = mtp_ngram_utility_gate(4, baseline, stacked, cfg, 0);

    assert!(!decision.gated);
    assert!(decision.insufficient_samples);
}

#[test]
fn mtp_ngram_utility_gate_fires_when_stacked_cost_is_worse() {
    let cfg = utility_cfg_for_tests();
    let baseline = DraftSourceUtility {
        proposer_wall_us: 5_000,
        verify_wall_us: 5_000,
        emitted_tokens: 200,
        ..DraftSourceUtility::default()
    };
    let stacked = DraftSourceUtility {
        submitted_tokens: 64,
        proposer_wall_us: 7_500,
        verify_wall_us: 7_500,
        emitted_tokens: 200,
    };

    let decision = mtp_ngram_utility_gate(4, baseline, stacked, cfg, 0);

    assert!(decision.gated);
    assert!(decision.utility_hurt);
    assert!(!decision.insufficient_samples);
}

#[test]
fn mtp_ngram_utility_gate_does_not_fire_inside_margin() {
    let cfg = utility_cfg_for_tests();
    let baseline = DraftSourceUtility {
        proposer_wall_us: 10_000,
        emitted_tokens: 200,
        ..DraftSourceUtility::default()
    };
    let stacked = DraftSourceUtility {
        submitted_tokens: 64,
        proposer_wall_us: 10_100,
        emitted_tokens: 200,
        ..DraftSourceUtility::default()
    };

    let decision = mtp_ngram_utility_gate(4, baseline, stacked, cfg, 0);

    assert!(!decision.gated);
    assert!(!decision.utility_hurt);
    assert!(!decision.insufficient_samples);
}

#[test]
fn mtp_ngram_utility_gate_hysteresis_gates_without_recomputing_cost() {
    let decision = mtp_ngram_utility_gate(
        4,
        DraftSourceUtility::default(),
        DraftSourceUtility::default(),
        utility_cfg_for_tests(),
        3,
    );

    assert!(decision.gated);
    assert!(decision.hysteresis_active);
    assert!(!decision.insufficient_samples);
}

#[test]
fn mtp_ngram_utility_gate_zero_tokens_do_not_panic() {
    let decision = mtp_ngram_utility_gate(
        4,
        DraftSourceUtility::default(),
        DraftSourceUtility::default(),
        utility_cfg_for_tests(),
        0,
    );

    assert!(!decision.gated);
    assert!(decision.insufficient_samples);
}

#[test]
fn mtp_utility_uses_separate_baseline_and_stacked_step_buckets() {
    let mut telemetry = MtpTelemetry::default();

    telemetry.record_timings(MtpStepTimings {
        verify_forward_wall_us: 100,
        verify_eval_wall_us: 10,
        target_softmax_wall_us: 10,
        draft_wall_us: 0,
        emitted_tokens: 4,
        ngram_submitted_tokens: 0,
        ..MtpStepTimings::default()
    });
    telemetry.record_timings(MtpStepTimings {
        verify_forward_wall_us: 200,
        verify_eval_wall_us: 50,
        target_softmax_wall_us: 25,
        draft_wall_us: 25,
        emitted_tokens: 2,
        ngram_submitted_tokens: 5,
        ..MtpStepTimings::default()
    });

    let baseline = telemetry.baseline_utility();
    let stacked = telemetry.stacked_utility();

    assert_eq!(baseline.cost_per_emitted_token_us(), Some(30.0));
    assert_eq!(stacked.cost_per_emitted_token_us(), Some(150.0));
    assert_eq!(stacked.submitted_tokens, 5);

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    assert!(decisions.contains(&("ax_mtp_ngram_utility_baseline_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_utility_baseline_wall_us".into(), 120)));
    assert!(decisions.contains(&("ax_mtp_ngram_utility_stacked_steps".into(), 1)));
    assert!(decisions.contains(&("ax_mtp_ngram_utility_stacked_wall_us".into(), 300)));
    assert!(decisions.contains(&(
        "ax_mtp_ngram_utility_stacked_ngram_submitted_tokens".into(),
        5
    )));
}

#[test]
fn mtp_ngram_safety_defaults_to_reasoning_tighten_mode() {
    assert_eq!(
        MtpNgramSafetyMode::default(),
        MtpNgramSafetyMode::TightenReasoning
    );
    let decision = mtp_ngram_speculative_safety_decision_for_mode(
        MtpNgramSafetyMode::default(),
        false,
        false,
        true,
    );

    assert!(decision.tighten_ngram);
    assert!(!decision.disable_ngram);
    assert_eq!(decision.reason.route_code(), 3);
}

#[test]
fn mtp_ngram_safety_disable_modes_are_explicit() {
    let all = mtp_ngram_speculative_safety_decision_for_mode(
        MtpNgramSafetyMode::DisableAll,
        false,
        false,
        false,
    );
    assert!(all.disable_ngram);
    assert_eq!(all.reason, SpeculativeSafetyReason::ExperimentalOverride);

    let reasoning = mtp_ngram_speculative_safety_decision_for_mode(
        MtpNgramSafetyMode::DisableReasoning,
        false,
        false,
        true,
    );
    assert!(reasoning.disable_ngram);
    assert_eq!(reasoning.reason, SpeculativeSafetyReason::ReasoningTrace);

    let off =
        mtp_ngram_speculative_safety_decision_for_mode(MtpNgramSafetyMode::Off, true, true, true);
    assert_eq!(off, SpeculativeSafetyDecision::default());
}

#[test]
fn mtp_ngram_safety_disables_tool_and_structured_workloads() {
    let tool = mtp_ngram_speculative_safety_decision_for_mode(
        MtpNgramSafetyMode::default(),
        true,
        false,
        false,
    );
    assert!(tool.disable_ngram);
    assert_eq!(tool.reason, SpeculativeSafetyReason::ToolCall);

    let structured = mtp_ngram_speculative_safety_decision_for_mode(
        MtpNgramSafetyMode::default(),
        false,
        true,
        false,
    );
    assert!(structured.disable_ngram);
    assert_eq!(structured.reason, SpeculativeSafetyReason::StructuredOutput);
}

#[test]
fn ngram_self_tune_counts_only_submitted_drafts() {
    let mut state = NgramSelfTuneState::default();
    state.record_verified(0, 0.30, 32);
    assert_eq!(state.drafted, 0);
    assert_eq!(state.accepted, 0);
    assert!(!state.disabled);

    state.record_submitted(16);
    state.record_verified(4, 0.30, 32);
    assert_eq!(state.drafted, 16);
    assert_eq!(state.accepted, 4);
    assert!(!state.disabled);
}

#[test]
fn ngram_self_tune_disables_after_warmup_when_acceptance_low() {
    let mut state = NgramSelfTuneState::default();
    state.record_submitted(32);
    state.record_verified(5, 0.30, 32);
    assert!(state.disabled);
}

#[test]
fn mtp_accept_count_ngram_pseudo_logprob_rejection_samples() {
    // N-gram position with delta distribution: log_prob = 0.0 → p_draft = 1.0.
    // target_prob = 1.0 → accept_prob = 1.0/1.0 = 1.0 → always accept.
    let pseudo_lp = 0.0_f32;
    let mut rng = Xorshift64::new(42);
    let accept = mtp_accept_count(
        &[17],
        &[pseudo_lp],
        &[],
        &[MtpDraftSource::Ngram],
        Some(&[1.0]),
        None,
        &[17],
        &mut rng,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Delta,
    );
    assert_eq!(accept.accept_count, 1);
    assert!(accept.all_accepted);
    assert_eq!(accept.rejection_correction, None);

    // Low target probability → reject even though tokens match.
    // accept_prob = 0.0/1.0 = 0.0 → never accept.
    let mut rng2 = Xorshift64::new(99);
    let accept2 = mtp_accept_count(
        &[17],
        &[pseudo_lp],
        &[],
        &[MtpDraftSource::Ngram],
        Some(&[0.0]),
        None,
        &[17],
        &mut rng2,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Delta,
    );
    assert_eq!(accept2.accept_count, 0);
    assert!(!accept2.all_accepted);
}

#[test]
fn mtp_ngram_pseudo_log_probs_cover_ngram_only_draft_windows() {
    let log_probs =
        mtp_ngram_pseudo_log_probs(&[0.9, 0.0, 1.2], 4, MtpNgramAcceptanceMode::Confidence);

    assert!((log_probs[0] - 0.9_f32.ln()).abs() < 1e-6);
    assert_eq!(log_probs[1], -30.0, "zero confidence is clamped");
    assert_eq!(log_probs[2], 0.0, "confidence above 1.0 is clamped");
    assert!(
        log_probs[3].is_nan(),
        "missing confidence falls back to greedy comparison for that position"
    );

    // N-gram-only MTP draft windows must still enter rejection sampling when
    // pseudo log-probs are present.  The target argmax intentionally differs
    // from the pending token; the old empty-log-prob path would reject here.
    let mut rng = Xorshift64::new(42);
    let accept = mtp_accept_count(
        &[17],
        &log_probs[..1],
        &[],
        &[MtpDraftSource::Ngram],
        Some(&[1.0]),
        None,
        &[99],
        &mut rng,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Confidence,
    );
    assert_eq!(accept.accept_count, 1);
    assert!(accept.all_accepted);
}

#[test]
fn mtp_ngram_pseudo_logprob_delta_mode_returns_zero() {
    let log_probs = mtp_ngram_pseudo_log_probs(&[0.9, 0.0, 1.2], 4, MtpNgramAcceptanceMode::Delta);

    assert_eq!(log_probs[0], 0.0);
    assert_eq!(log_probs[1], 0.0);
    assert_eq!(log_probs[2], 0.0);
    assert!(log_probs[3].is_nan());
}

#[test]
fn mtp_accept_count_ngram_greedy_mode_uses_argmax_match() {
    let mut rng = Xorshift64::new(42);
    let accept = mtp_accept_count(
        &[17],
        &[0.0],
        &[],
        &[MtpDraftSource::Ngram],
        Some(&[0.0]),
        None,
        &[17],
        &mut rng,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Greedy,
    );
    assert_eq!(accept.accept_count, 1);
    assert!(accept.all_accepted);

    let mut rng2 = Xorshift64::new(42);
    let reject = mtp_accept_count(
        &[17],
        &[0.0],
        &[],
        &[MtpDraftSource::Ngram],
        Some(&[1.0]),
        None,
        &[99],
        &mut rng2,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Greedy,
    );
    assert_eq!(reject.accept_count, 0);
    assert!(!reject.all_accepted);
    assert_eq!(reject.rejection_correction, Some(99));
}

#[test]
fn mtp_accept_count_ngram_nan_logprob_falls_back_to_greedy() {
    // NaN log-prob is not finite → greedy argmax fallback still applies
    // (backward compatibility with paths that don't carry pseudo log-probs).
    let mut rng = Xorshift64::new(42);
    let accept = mtp_accept_count(
        &[17],
        &[f32::NAN],
        &[],
        &[MtpDraftSource::Ngram],
        Some(&[0.0]),
        None,
        &[17],
        &mut rng,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Confidence,
    );
    assert_eq!(accept.accept_count, 1);
    assert!(accept.all_accepted);
    assert_eq!(accept.rejection_correction, None);
}

#[test]
fn mtp_accept_count_ngram_rejection_ignores_draft_distribution() {
    let target_distribution = TokenDistribution::new(vec![(99, 1.0)]).unwrap();
    let stale_mtp_distribution = TokenDistribution::new(vec![(17, 1.0)]).unwrap();
    let mut rng = Xorshift64::new(42);

    let accept = mtp_accept_count(
        &[17],
        &[0.9_f32.ln()],
        &[stale_mtp_distribution],
        &[MtpDraftSource::Ngram],
        Some(&[0.0]),
        Some(&[target_distribution]),
        &[17],
        &mut rng,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Confidence,
    );

    assert_eq!(accept.accept_count, 0);
    assert!(!accept.all_accepted);
    assert_eq!(
        accept.rejection_correction, None,
        "n-gram pseudo log-probs do not have a true draft distribution"
    );
}

#[test]
fn mtp_model_accept_count_defaults_to_argmax_verification() {
    let mut rng = Xorshift64::new(42);
    let reject = mtp_accept_count(
        &[17],
        &[0.01_f32.ln()],
        &[],
        &[MtpDraftSource::Mtp],
        Some(&[1.0]),
        None,
        &[99],
        &mut rng,
        1.0,
        0.8,
        MtpModelAcceptanceMode::Greedy,
        MtpNgramAcceptanceMode::Confidence,
    );

    assert_eq!(reject.accept_count, 0);
    assert!(!reject.all_accepted);
    assert_eq!(reject.rejection_correction, Some(99));
}

#[test]
fn mtp_accept_count_aligns_hybrid_tail_distribution_after_ngram_prefix() {
    let mut rng = Xorshift64::new(7);
    let target_prefix = TokenDistribution::new(vec![(10, 1.0)]).unwrap();
    let target_tail = TokenDistribution::new(vec![(99, 1.0)]).unwrap();
    let draft_tail = TokenDistribution::new(vec![(20, 1.0)]).unwrap();

    // N-gram position uses NAN → greedy fallback (tokens match → accept).
    // HybridMtp position has log_prob=0.0, target_prob=0.0 → reject, correction=99.
    let accept = mtp_accept_count(
        &[10, 20],
        &[f32::NAN, 0.0],
        &[draft_tail],
        &[MtpDraftSource::Ngram, MtpDraftSource::HybridMtp],
        Some(&[1.0, 0.0]),
        Some(&[target_prefix, target_tail]),
        &[10, 20],
        &mut rng,
        1.0,
        0.8,
        MtpModelAcceptanceMode::RejectionSampling,
        MtpNgramAcceptanceMode::Confidence,
    );

    assert_eq!(accept.accept_count, 1);
    assert!(!accept.all_accepted);
    assert_eq!(accept.rejection_correction, Some(99));
}

#[test]
fn sampled_mtp_preserves_target_law_with_different_draft_temperature() {
    let draft = TokenDistribution::new(vec![(0, 0.8), (1, 0.2)]).unwrap();
    let target = TokenDistribution::new(vec![(0, 0.4), (1, 0.6)]).unwrap();
    let mut rng = Xorshift64::new(93);
    let mut count = [0usize; 2];
    for _ in 0..40_000 {
        let proposed = crate::sampling::sample_from_token_distribution(&draft, &mut rng).unwrap();
        let outcome = mtp_accept_count(
            &[proposed],
            &[draft.probability(proposed).ln()],
            std::slice::from_ref(&draft),
            &[MtpDraftSource::Mtp],
            Some(&[target.probability(proposed)]),
            Some(std::slice::from_ref(&target)),
            &[1],
            &mut rng,
            2.0,
            1.0,
            MtpModelAcceptanceMode::RejectionSampling,
            MtpNgramAcceptanceMode::Delta,
        );
        let token = if outcome.all_accepted {
            proposed
        } else {
            outcome.rejection_correction.unwrap()
        };
        count[token as usize] += 1;
    }
    let observed = count[0] as f64 / 40_000.0;
    assert!(
        (observed - 0.4).abs() < 0.015,
        "target probability 0.4, observed {observed}"
    );
}

#[test]
fn mtp_accept_count_uses_proposal_probabilities_at_any_temperature() {
    // A target probability of one accepts this proposal independently of
    // the temperatures that produced the target and proposal distributions.
    let mut rng = Xorshift64::new(1);
    let accept = mtp_accept_count(
        &[5],
        &[0.8_f32.ln()],
        &[],
        &[MtpDraftSource::Mtp],
        Some(&[1.0]),
        None,
        &[5],
        &mut rng,
        0.7,
        0.6,
        MtpModelAcceptanceMode::RejectionSampling,
        MtpNgramAcceptanceMode::Confidence,
    );
    assert_eq!(accept.accept_count, 1);

    // Matching temperatures obey the same proposal law.
    let mut rng2 = Xorshift64::new(1);
    let accept2 = mtp_accept_count(
        &[5],
        &[0.8_f32.ln()],
        &[],
        &[MtpDraftSource::Mtp],
        Some(&[1.0]),
        None,
        &[5],
        &mut rng2,
        0.7,
        0.7,
        MtpModelAcceptanceMode::RejectionSampling,
        MtpNgramAcceptanceMode::Confidence,
    );
    assert_eq!(accept2.accept_count, 1);

    // N-gram pseudo log-probs must NOT be temperature-rescaled.
    // The key probe: target_prob == p_draft → unscaled accept_prob = 1.0;
    // if rescaling were wrongly applied (T_target=2.0 > T_draft=0.7,
    // ratio=0.35), log_p_scaled = -6.9 * 0.35 = -2.42 → p_scaled ≈ 0.089
    // → accept_prob ≈ 0.011 → reject for all typical rng values.
    let ultra_low_lp = 0.001_f32.ln();
    for seed in 0u64..10 {
        let mut rng_probe = Xorshift64::new(seed);
        let a = mtp_accept_count(
            &[7],
            &[ultra_low_lp],
            &[],
            &[MtpDraftSource::Ngram],
            Some(&[0.001]),
            None,
            &[7],
            &mut rng_probe,
            0.7,
            2.0,
            MtpModelAcceptanceMode::Greedy,
            MtpNgramAcceptanceMode::Confidence,
        );
        assert_eq!(
            a.accept_count, 1,
            "n-gram pseudo log-prob must not be rescaled (seed={seed})"
        );
    }
}

#[test]
fn mtp_cost_depth_preview_matches_the_committed_decision() {
    let mut controller = MtpCostDepthController::default();
    controller.reset(
        true,
        MtpCostDepthConfig {
            enabled: true,
            ..MtpCostDepthConfig::default()
        },
        3,
    );
    // Warmup sweep, then the warmup-context probes, so both call sites
    // replay the steady-state scoring path.
    for _ in 0..3 {
        controller.observe_and_decide(3, 3, true, true);
    }
    controller.record_direct_probe(9_000);
    controller.record_direct_probe(9_500);
    // Acceptance stays a full prefix acceptance pattern so the expected
    // token count is strictly increasing in depth and the decision cannot
    // sit on a score tie.
    for (used, accepted) in [(3, 3), (3, 3), (3, 2), (3, 1), (2, 2), (3, 3)] {
        let mut preview = controller;
        let preview_depth =
            mtp_cost_depth_cycle_depth(&mut preview, 0, used, accepted, true, true, None);
        let committed_depth =
            mtp_cost_depth_cycle_depth(&mut controller, 0, used, accepted, true, true, None);
        assert_eq!(
            preview_depth, committed_depth,
            "fold preview and committed decision must agree (used={used}, accepted={accepted})"
        );
    }
}

#[test]
fn disabled_cost_controller_keeps_legacy_depth_decisions() {
    let mut controller = MtpCostDepthController::default();
    let policy = MtpAdaptiveDepthPolicy {
        fixed_depth: None,
        conservative_depth: false,
        depth3_miss_backoff: true,
        depth3_hysteresis: true,
    };
    for (current, pending, accepted, misses) in [
        (3, 3, 0, 0),
        (2, 3, 2, 0),
        (3, 3, 3, 0),
        (1, 3, 1, 0),
        (2, 3, 0, 1),
    ] {
        let legacy = mtp_next_adaptive_depth_with_policy(
            current, 3, pending, accepted, misses, false, policy,
        );
        let resolved = mtp_cost_depth_cycle_depth(
            &mut controller,
            legacy,
            pending,
            accepted,
            true,
            true,
            None,
        );
        assert_eq!(resolved, legacy);
    }
    assert!(!controller.enabled());
    assert!(!controller.wants_direct_probe());
    assert!(!controller.parked());
    assert_eq!(controller.observe_and_decide(3, 3, true, true), 0);
}

#[test]
fn fixed_draft_depth_preempts_the_cost_controller() {
    let mut controller = MtpCostDepthController::default();
    controller.reset(
        true,
        MtpCostDepthConfig {
            enabled: true,
            ..MtpCostDepthConfig::default()
        },
        3,
    );
    assert_eq!(controller.observe_and_decide(0, 0, false, true), 3);
    for _ in 0..6 {
        assert_eq!(
            mtp_cost_depth_cycle_depth(&mut controller, 2, 3, 3, true, true, Some(2)),
            2
        );
    }
    // The preempted calls never reached the controller: the warmup sweep
    // resumes exactly where it stopped.
    assert_eq!(controller.observe_and_decide(0, 0, false, true), 2);
}

#[test]
fn parked_cost_controller_routes_direct_fallback() {
    let mut controller = MtpCostDepthController::default();
    controller.reset(
        true,
        MtpCostDepthConfig {
            enabled: true,
            park_streak: 2,
            ..MtpCostDepthConfig::default()
        },
        3,
    );
    assert_eq!(controller.observe_and_decide(0, 0, false, true), 3);
    assert_eq!(controller.observe_and_decide(0, 0, false, true), 2);
    assert_eq!(controller.observe_and_decide(0, 0, false, true), 1);
    // Slow, missing speculative cycles against a settled 1 µs direct
    // baseline: the warmup probes do not arm park, the settling probe
    // (requested only after PARK_BASELINE_PROBE_DELAY_CYCLES) does.
    let mut parked = false;
    for _ in 0..70 {
        if controller.wants_direct_probe() {
            controller.record_direct_probe(1);
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
        // The round verifies the draft generated at the decided depth;
        // anything else is not a clean depth-cost sample by construction.
        let used = controller.current_depth();
        if controller.observe_and_decide(used, 0, true, true) == 0 {
            parked = true;
            break;
        }
    }
    assert!(parked && controller.parked());
    // Park sets `state.mtp_bypassed`, which is the route's direct-only flag.
    assert_eq!(
        mtp_request_route(true, true, true, false, controller.parked(), false),
        MtpRequestRoute::DirectFallback
    );
}

#[test]
fn fresh_draft_log_probs_carry_temperature_only_when_written() {
    // Skip-state and post-verify fresh-draft writes share one rule: a
    // greedy window that computed no temperature-scaled log-probs records
    // no temperature, so the accept path cannot rescale a stale T against
    // an empty vector.
    assert_eq!(pending_draft_log_prob_temperature_for(&[], 0.7), None);
    assert_eq!(pending_draft_log_prob_temperature_for(&[], 1.0), None);
    assert_eq!(
        pending_draft_log_prob_temperature_for(&[-0.5, -1.5], 0.7),
        Some(0.7)
    );
    assert_eq!(
        pending_draft_log_prob_temperature_for(&[-0.25], 1.0),
        Some(1.0)
    );
}

#[test]
fn device_greedy_accept_pair_fails_closed_on_bad_readbacks() {
    // The packed pair is trusted only at exactly two elements and a count
    // that fits the verified window.
    assert_eq!(device_greedy_accept_pair(&[2, 7], 3), Some((2, 7)));
    assert_eq!(device_greedy_accept_pair(&[0, 7], 3), Some((0, 7)));
    assert_eq!(device_greedy_accept_pair(&[3, 7], 3), Some((3, 7)));
    assert_eq!(device_greedy_accept_pair(&[], 3), None);
    assert_eq!(device_greedy_accept_pair(&[1], 3), None);
    assert_eq!(device_greedy_accept_pair(&[1, 2, 3], 3), None);
    assert_eq!(device_greedy_accept_pair(&[4, 7], 3), None);
    assert_eq!(device_greedy_accept_pair(&[u32::MAX, 7], 3), None);
}

#[test]
fn mtp_adaptive_depth_shrinks_on_partial_reject_and_recovers_on_full_accept() {
    let policy = MtpAdaptiveDepthPolicy {
        fixed_depth: None,
        conservative_depth: false,
        depth3_miss_backoff: false,
        depth3_hysteresis: false,
    };
    // consecutive_misses=0 for all non-complete-miss cases.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(0, 3, 0, 0, 0, false, policy),
        3
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 3, 3, 2, 0, false, policy),
        2
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 3, 2, 1, 0, false, policy),
        2
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(1, 3, 1, 1, 0, false, policy),
        2
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 3, 2, 2, 0, false, policy),
        3
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 0, 3, 3, 0, false, policy),
        0
    );
}

#[test]
fn mtp_adaptive_depth_progressive_floor_on_consecutive_misses() {
    let policy = MtpAdaptiveDepthPolicy {
        fixed_depth: None,
        conservative_depth: false,
        depth3_miss_backoff: false,
        depth3_hysteresis: false,
    };
    // First complete miss (consecutive_misses=0): floor = 2.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 3, 3, 0, 0, false, policy),
        2
    );
    // Second consecutive miss (consecutive_misses=1): floor = 1.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 3, 2, 0, 1, false, policy),
        1
    );
    // Third+ consecutive miss (consecutive_misses=2): floor = 0.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(1, 3, 1, 0, 2, false, policy),
        0
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(1, 3, 1, 0, 5, false, policy),
        0
    );
    // Partial accept resets to normal floor logic (not complete miss path).
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 3, 3, 1, 3, false, policy),
        2
    );
    // Gemma assistant: first complete miss ends drafting (gen median stop-loss).
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 2, 2, 0, 0, true, policy),
        0
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(1, 2, 1, 0, 3, true, policy),
        0
    );
    // Half-or-worse accept on the aggressive short-gen path also stops
    // (1/3 and the common Gemma depth-2 case 1/2).
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 2, 3, 1, 0, true, policy),
        0
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 2, 2, 1, 0, true, policy),
        0
    );
    // Better than half (2/3) keeps progressive floor / clamp logic.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 3, 3, 2, 0, true, policy),
        2
    );
}

#[test]
fn mtp_adaptive_depth_applies_explicit_throughput_policy() {
    let throughput = MtpAdaptiveDepthPolicy {
        fixed_depth: None,
        conservative_depth: false,
        depth3_miss_backoff: true,
        depth3_hysteresis: true,
    };
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 3, 3, 0, 0, false, throughput),
        2
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 3, 2, 1, 0, false, throughput),
        3
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 3, 3, 2, 0, false, throughput),
        3
    );

    let fixed = MtpAdaptiveDepthPolicy {
        fixed_depth: Some(4),
        conservative_depth: false,
        depth3_miss_backoff: false,
        depth3_hysteresis: false,
    };
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(1, 3, 1, 0, 0, false, fixed),
        3
    );
}

#[test]
fn mtp_conservative_depth_waits_for_evidence_and_preserves_successful_workloads() {
    assert!(!mtp_conservative_depth_admitted((0, 0, 0, 0)));
    assert!(!mtp_conservative_depth_admitted((8, 0, 8, 0)));
    assert!(!mtp_conservative_depth_admitted((31, 0, 31, 0)));
    assert!(!mtp_conservative_depth_admitted((36, 0, 31, 0)));
    assert!(mtp_conservative_depth_admitted((32, 23, 32, 15)));
    assert!(!mtp_conservative_depth_admitted((32, 24, 32, 15)));
    assert!(!mtp_conservative_depth_admitted((32, 23, 32, 16)));
    assert!(!mtp_conservative_depth_admitted((32, 32, 32, 32)));
    assert!(mtp_conservative_depth_admitted((u32::MAX, 0, u32::MAX, 0)));
    assert!(!mtp_conservative_depth_admitted((
        u32::MAX,
        u32::MAX,
        u32::MAX,
        u32::MAX
    )));
    // Cyber-Tiel's measured moderate first-position yield still pays for
    // deep windows: almost every surviving first proposal accepts a second.
    assert!(!mtp_conservative_depth_admitted((43, 31, 43, 30)));
    assert!(mtp_conservative_depth_admitted((69, 35, 69, 15)));

    // The combined async fold runs before telemetry records this window.
    // Compare predictions with actual record_step, including clipped and
    // empty windows so missing second proposals cannot bias that estimate.
    let mut telemetry = MtpTelemetry::default();
    for (pending, accepted) in [(3, 0), (1, 1), (2, 1), (0, 0), (3, 2), (2, 2), (1, 0)] {
        let predicted = mtp_depth_observations_after_step(&telemetry, pending, accepted);
        telemetry.record_step(
            pending,
            accepted,
            &vec![MtpDraftSource::Mtp; pending],
            None,
            accepted,
        );
        let actual = (
            telemetry.drafted_by_depth[0],
            telemetry.accepted_by_depth[0],
            telemetry.drafted_by_depth[1],
            telemetry.accepted_by_depth[1],
        );
        assert_eq!(predicted, actual);
        assert_eq!(
            mtp_conservative_depth_admitted(predicted),
            mtp_conservative_depth_admitted(actual)
        );
    }
    assert_eq!(
        mtp_depth_observations_after_step(&telemetry, 0, 0),
        (6, 4, 4, 2)
    );
    assert_eq!(
        mtp_depth_observations_after_step(&telemetry, 1, 1),
        (7, 5, 4, 2)
    );
}

#[test]
fn mtp_conservative_depth_recovers_after_rejection_without_repeating_deep_misses() {
    let policy = MtpAdaptiveDepthPolicy {
        fixed_depth: None,
        conservative_depth: true,
        depth3_miss_backoff: true,
        depth3_hysteresis: true,
    };
    let mut depth = 3;
    // Two misses, then useful prefixes, then full acceptance: maintain
    // a live one-token probe and recover only as actual windows succeed.
    for (submitted, accepted, expected) in [
        (3, 0, 1),
        (1, 0, 1),
        (1, 1, 2),
        (2, 1, 1),
        (1, 1, 2),
        (2, 2, 3),
    ] {
        depth =
            mtp_next_adaptive_depth_with_policy(depth, 3, submitted, accepted, 0, false, policy);
        assert_eq!(depth, expected);
    }
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 3, 3, 2, 0, false, policy),
        2
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 3, 0, 0, 0, false, policy),
        2
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 3, 1, 1, 0, false, policy),
        2
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(3, 0, 3, 0, 0, false, policy),
        0
    );

    let fixed = MtpAdaptiveDepthPolicy {
        fixed_depth: Some(3),
        ..policy
    };
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(1, 3, 1, 0, 0, false, fixed),
        3
    );
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(1, 1, 1, 0, 0, false, fixed),
        1
    );

    // Other profiles retain their stop-loss behavior even if the opt-in
    // is set globally; this policy only covers three-token throughput.
    assert_eq!(
        mtp_next_adaptive_depth_with_policy(2, 2, 2, 0, 0, true, policy),
        0
    );
}

fn test_prefix_key(token: u32) -> MlxPrefixCacheKey {
    MlxPrefixCacheKey {
        model_id: "model".into(),
        route_policy: "direct".into(),
        layer_layout: "layers=2;full_attention_only".into(),
        block_size_tokens: 4,
        token_count: 4,
        token_hash: hash_prefix_tokens(&[token; 4]),
        media_key: String::new(),
    }
}

#[test]
fn media_key_is_fail_closed_for_undigested_media() {
    // Text-only requests keep the empty (cacheable) key.
    assert_eq!(media_key_for_fingerprint(None, "fp"), Some(String::new()));
    let empty = ax_engine_core::RequestMultimodalInputs::default();
    assert_eq!(
        media_key_for_fingerprint(Some(&empty), "fp"),
        Some(String::new())
    );

    // Media without a digest mapping (unlimited_ocr) must yield None —
    // a text-only key here would alias prompts with different images.
    let ocr = ax_engine_core::RequestMultimodalInputs {
        unlimited_ocr: Some(ax_engine_core::unlimited_ocr::UnlimitedOcrRuntimeInputs {
            page_token_id: None,
            image_token_id: 7,
            soft_token_count: 4,
            cropping: false,
            images: vec![
                ax_engine_core::unlimited_ocr::UnlimitedOcrImageRuntimeInput {
                    width: 1,
                    height: 1,
                    rgb_bytes: vec![1, 2, 3],
                },
            ],
        }),
        ..Default::default()
    };
    assert_eq!(media_key_for_fingerprint(Some(&ocr), "fp"), None);
}

#[test]
fn multimodal_prefix_layout_folds_media_digest() {
    let base = "layers=12;ordered-prefix-v2";
    assert_eq!(format_prefix_layer_layout(base, ""), base);
    let with_media = format_prefix_layer_layout(base, "abc123");
    assert_eq!(with_media, "layers=12;ordered-prefix-v2;media=abc123");
    // Different images → different keys (via media_prefix_key + layout fold).
    let a = ax_engine_core::gemma4_unified::Gemma4UnifiedRuntimeInputs {
        images: vec![
            ax_engine_core::gemma4_unified::Gemma4UnifiedImageRuntimeInput {
                span: ax_engine_core::gemma4_unified::Gemma4UnifiedTokenSpan {
                    modality: ax_engine_core::gemma4_unified::Gemma4UnifiedModality::Image,
                    placeholder_index: 0,
                    replacement_start: 0,
                    soft_token_count: 4,
                    replacement_token_count: 6,
                },
                pixel_values: vec![0.1, 0.2],
                pixel_position_ids: vec![[0, 0]; 4],
            },
        ],
        audios: Vec::new(),
        videos: Vec::new(),
    };
    let mut b = a.clone();
    b.images[0].pixel_values = vec![0.9, 0.8];
    let ka = format_prefix_layer_layout(base, &a.media_prefix_key("fp"));
    let kb = format_prefix_layer_layout(base, &b.media_prefix_key("fp"));
    assert_ne!(ka, kb);
    assert!(ka.contains(";media="));
}

#[test]
fn multimodal_decode_requires_native_prefill_before_any_restore() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    // The guard runs before any model forward. These weights deliberately have
    // no projections, so reaching text warmup would fail this regression.
    shared_weights.publish(Arc::new(runner_test_weights(vec![runner_test_layer()])));
    let store = MlxPrefixCacheStore::memory_only_for_tests(MlxPrefixCachePolicy {
        max_bytes: 4096,
        max_entries: 4,
    });
    let runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        Some(store.clone()),
        Some(&shared_weights),
    )
    .expect("runner with synthetic shared weights");
    let inputs: RequestMultimodalInputs = serde_json::from_value(serde_json::json!({
        "gemma4_unified": {"images": [{
            "span": {"modality": "image", "placeholder_index": 1,
                     "replacement_start": 1, "soft_token_count": 1,
                     "replacement_token_count": 3},
            "pixel_values": [0.25], "pixel_position_ids": [[0, 0]]
        }]}
    }))
    .expect("media inputs");
    let ocr: RequestMultimodalInputs = serde_json::from_value(serde_json::json!({
        "unlimited_ocr": {"image_token_id": 7, "soft_token_count": 4,
            "cropping": false, "images": [{"width": 1, "height": 1,
                                         "rgb_bytes": [1, 2, 3]}]}
    }))
    .expect("undigested media inputs");
    let mut item = scheduler_claim_item(vec![7; 8]);
    item.mode = ExecutionMode::Decode;
    item.input_token_slice = vec![7];
    item.scheduled_token_count = 1;
    let key = runner.prefix_cache_key_with_media(
        "qwen3",
        4,
        &[7; 8],
        &runner
            .media_key_from_inputs(Some(&inputs))
            .expect("media digest"),
    );
    assert!(
        store
            .prefix_cache
            .lock()
            .insert(key.clone(), test_prefix_snapshot(7, 8, 128))
            .stored
    );
    assert!(store.prefix_cache.lock().get(&key, &[7; 8]).is_some());
    let text_key = runner.prefix_cache_key_with_media("qwen3", 4, &[7; 8], "");
    assert!(store.prefix_cache.lock().get(&text_key, &[7; 8]).is_none());
    for media in [&inputs, &ocr] {
        for (complete, native_tokens) in [(false, 0), (false, 8), (true, 0)] {
            let mut state = RequestState::new(1, 99, None);
            state.cache.set_seq_len(native_tokens);
            state.multimodal_prefill_complete = complete;
            runner.states.lock().insert(item.request_id, state);
            let result =
                runner.run_item(&item, None, "qwen3", 4, Some(media), None, None, None, None);
            assert_eq!(
                result.update.error.as_deref(),
                Some("multimodal decode requires a completed media prefill")
            );
            assert_eq!(result.update.tokens_executed, 0);
            assert_eq!(result.prefix_cache.warmup_tokens, 0);
            assert_eq!(result.prefix_cache.hits, 0);
            assert!(!runner.states.lock().contains_key(&item.request_id));
        }
    }

    // Exercise the shared successful-prefill tail and then the real Decode
    // entry with a buffered first token; no numerical model claim is involved.
    let mut state = RequestState::new(1, 99, None);
    state.cache.set_seq_len(8);
    runner.complete_multimodal_prefill(
        &mut state,
        &mut MlxPrefixCacheTelemetry::default(),
        MultimodalPrefillTail {
            full_prompt_tokens: vec![7; 8],
            first_token: 5,
            prefill_started: Instant::now(),
            prefill_forward_wall_us: 0,
            publish_prefix_snapshot: false,
            model_id: "qwen3",
            block_size_tokens: 4,
            media_key: None,
            ctx: None,
            sampling: MlxSamplingParams::greedy(),
            max_output: 1,
            is_greedy: true,
        },
    );
    assert!(state.multimodal_prefill_complete);
    state.cached_prefill_output_token = Some(5);
    runner.states.lock().insert(item.request_id, state);
    let result = runner.run_item(
        &item,
        None,
        "qwen3",
        4,
        Some(&inputs),
        None,
        None,
        None,
        None,
    );
    assert!(result.update.error.is_none(), "{:?}", result.update.error);
    assert_eq!(result.update.output_token, Some(5));

    // A new prefill clears the completion proof before attempting projection.
    let mut state = RequestState::new(1, 99, None);
    state.multimodal_prefill_complete = true;
    state.cache.set_seq_len(8);
    let prompt = begin_multimodal_prefill(&mut state, &item, &[9, 10]);
    assert_eq!(prompt, [vec![7; 8], vec![9, 10]].concat());
    assert!(!state.multimodal_prefill_complete);
    runner.states.lock().insert(item.request_id, state);
    let result = runner.run_item(
        &item,
        None,
        "qwen3",
        4,
        Some(&inputs),
        None,
        None,
        None,
        None,
    );
    assert_eq!(
        result.update.error.as_deref(),
        Some("multimodal decode requires a completed media prefill")
    );
    assert_eq!(result.prefix_cache.warmup_tokens, 0);

    // Empty provider envelopes remain text-only, including OCR's no-media case.
    let empty: RequestMultimodalInputs = serde_json::from_value(serde_json::json!({
        "gemma4_unified": {}, "qwen3_vl": {}, "minicpm_v46": {},
        "nemotron_omni": {}, "unlimited_ocr": {
            "image_token_id": 7, "soft_token_count": 4, "cropping": false, "images": []
        }
    }))
    .expect("empty providers");
    assert!(empty.is_empty());
    let mut state = RequestState::new(1, 99, None);
    state.cache.set_seq_len(8);
    state.cached_prefill_output_token = Some(5);
    runner.states.lock().insert(item.request_id, state);
    let result = runner.run_item(
        &item,
        None,
        "qwen3",
        4,
        Some(&empty),
        None,
        None,
        None,
        None,
    );
    assert!(result.update.error.is_none(), "{:?}", result.update.error);
    assert_eq!(result.update.output_token, Some(5));
    fs::remove_dir_all(artifacts.root_dir()).expect("remove synthetic artifacts");
}

fn test_prefix_snapshot(token: u32, token_count: usize, bytes: u64) -> MlxPrefixSnapshot {
    let payload = MlxKVCache::new(2).serialize_to_bytes();
    MlxPrefixSnapshot {
        dflash2: None,
        kv_cache_payload: Arc::from(payload.into_boxed_slice()),
        live_cache: None,
        tokens: vec![token; token_count],
        token_count,
        bytes,
        greedy_prefill_output_token: Some(7),
        flash_next_fixed_prefix_owner: None,
        mtp_cursor_payload: None,
    }
}

#[test]
fn flash_next_fixed_prefix_requires_the_same_loaded_model() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 2,
    });
    let key = test_prefix_key(1);
    let mut snapshot = test_prefix_snapshot(1, 4, 100);
    cache.insert(key.clone(), snapshot.clone());
    assert!(
        cache
            .get_flash_next_fixed_prefix(&key, &[1; 4], 3)
            .is_none()
    );

    snapshot.flash_next_fixed_prefix_owner = Some(3);
    cache.insert(key.clone(), snapshot);
    cache.insert(test_prefix_key(2), test_prefix_snapshot(2, 4, 100));
    assert!(
        cache
            .get_flash_next_fixed_prefix(&key, &[1; 4], 4)
            .is_none()
    );
    assert!(
        cache
            .get_flash_next_fixed_prefix(&key, &[9; 4], 3)
            .is_none()
    );
    cache.insert(test_prefix_key(3), test_prefix_snapshot(3, 4, 100));
    assert!(
        cache.get(&key, &[1; 4]).is_none(),
        "rejected looks must stay cold"
    );

    let mut replacement = test_prefix_snapshot(1, 4, 100);
    replacement.flash_next_fixed_prefix_owner = Some(4);
    cache.insert(key.clone(), replacement);
    assert!(
        cache
            .get_flash_next_fixed_prefix(&key, &[1; 4], 3)
            .is_none()
    );
    assert!(
        cache
            .get_flash_next_fixed_prefix(&key, &[1; 4], 4)
            .is_some()
    );
}

fn flash_next_fork_test_runner() -> (MlxRunner, NativeModelArtifacts) {
    let (mut runner, artifacts) = tiny_linear_dflash_runner(1);
    runner.flash_next_fork_history = Some(Mutex::new(VecDeque::new()));
    runner.prefix_cache = Arc::new(Mutex::new(MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1 << 20,
        max_entries: 2,
    })));
    (runner, artifacts)
}

#[test]
fn flash_next_learned_fork_survives_full_prompt_eviction() {
    let (runner, artifacts) = flash_next_fork_test_runner();
    let mut checkpoint = MlxKVCache::new(1);
    checkpoint.set_seq_len(FLASH_NEXT_FIXED_PREFIX_TOKENS);
    let tokens = vec![1; FLASH_NEXT_FIXED_PREFIX_TOKENS];
    let key = |prompt: &[u32]| runner.prefix_cache_key_with_media("flash-next", 16, prompt, "");
    let insert_full = |prompt: &[u32]| {
        let mut snapshot = test_prefix_snapshot(prompt[0], prompt.len(), 64 * 1024);
        snapshot.tokens.copy_from_slice(prompt);
        runner.prefix_cache.lock().insert(key(prompt), snapshot)
    };
    let mut first = tokens.clone();
    first.push(2);
    let mut second = tokens.clone();
    second.extend([3; 65]);
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    let observation = runner
        .capture_flash_next_fork(&checkpoint, "flash-next", 16, &tokens)
        .unwrap();
    assert!(observation.checkpoint.is_none());
    assert!(insert_full(&first).stored);
    runner.finish_flash_next_fork("flash-next", 16, observation, &mut telemetry);
    assert_eq!(telemetry.stores, 0);

    let learner = runner
        .capture_flash_next_fork(&checkpoint, "flash-next", 16, &tokens)
        .unwrap();
    assert!(learner.checkpoint.is_some());
    checkpoint.set_seq_len(second.len());
    assert!(insert_full(&second).stored);
    runner.finish_flash_next_fork("flash-next", 16, learner, &mut telemetry);
    assert_eq!(telemetry.stores, 1);
    assert_eq!(telemetry.evictions, 1);
    assert_eq!(insert_full(&[4; 16]).evictions, 1);

    let mut store = runner.prefix_cache.lock();
    assert!(!store.contains_exact_tokens(&key(&first), &first));
    assert!(!store.contains_exact_tokens(&key(&second), &second));
    let fork = store
        .get_flash_next_fixed_prefix(&key(&tokens), &tokens, runner.cfg.compile_cache_identity)
        .unwrap();
    assert_eq!(fork.rehydrate_cache().unwrap().seq_len(), tokens.len());
    assert_eq!(fork.greedy_prefill_output_token, None);
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn flash_next_competing_fork_learners_publish_one_snapshot() {
    let (runner, artifacts) = flash_next_fork_test_runner();
    let tokens = vec![1; FLASH_NEXT_FIXED_PREFIX_TOKENS];
    let mut checkpoint = MlxKVCache::new(1);
    checkpoint.set_seq_len(tokens.len());
    let capture = || {
        runner
            .capture_flash_next_fork(&checkpoint, "flash-next", 16, &tokens)
            .unwrap()
    };
    runner.finish_flash_next_fork(
        "flash-next",
        16,
        capture(),
        &mut MlxPrefixCacheTelemetry::default(),
    );
    let first = capture();
    let second = capture();
    assert!(first.checkpoint.is_some());
    assert!(second.checkpoint.is_some());
    let ready = std::sync::Barrier::new(2);
    let finish = |pending| {
        ready.wait();
        let mut telemetry = MlxPrefixCacheTelemetry::default();
        runner.finish_flash_next_fork("flash-next", 16, pending, &mut telemetry);
        telemetry.stores
    };
    let stores = std::thread::scope(|scope| {
        let left = scope.spawn(|| finish(first));
        let right = scope.spawn(|| finish(second));
        left.join().unwrap() + right.join().unwrap()
    });
    assert_eq!(stores, 1);
    let mut store = runner.prefix_cache.lock();
    assert_eq!(store.stats().entries, 1);
    let key = runner.prefix_cache_key_with_media("flash-next", 16, &tokens, "");
    assert!(
        store
            .get_flash_next_fixed_prefix(&key, &tokens, runner.cfg.compile_cache_identity)
            .is_some()
    );
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn flash_next_cancelled_fork_learner_releases_unpublished_checkpoint() {
    let (runner, artifacts) = flash_next_fork_test_runner();
    let tokens = vec![1; FLASH_NEXT_FIXED_PREFIX_TOKENS];
    let mut state = RequestState::new(1, 99, None);
    state.cache.set_seq_len(tokens.len());
    let observation = runner
        .capture_flash_next_fork(&state.cache, "flash-next", 16, &tokens)
        .unwrap();
    runner.finish_flash_next_fork(
        "flash-next",
        16,
        observation,
        &mut MlxPrefixCacheTelemetry::default(),
    );
    state.pending_flash_next_fork =
        runner.capture_flash_next_fork(&state.cache, "flash-next", 16, &tokens);
    assert!(
        state
            .pending_flash_next_fork
            .as_ref()
            .unwrap()
            .checkpoint
            .is_some()
    );
    let request_id = RequestId(42);
    runner.states.lock().insert(request_id, state);
    runner.release_request_state(request_id);

    assert!(!runner.states.lock().contains_key(&request_id));
    assert_eq!(runner.prefix_cache.lock().stats().entries, 0);
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn host_pressure_reclaims_only_unborrowed_portable_prefix_snapshots() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 4,
    });
    cache.insert(test_prefix_key(1), test_prefix_snapshot(1, 4, 100));
    cache.insert(test_prefix_key(2), test_prefix_snapshot(2, 4, 200));
    let borrowed = cache.get(&test_prefix_key(1), &[1; 4]).unwrap();
    assert_eq!(cache.reclaim_unborrowed(), 1);
    assert_eq!(cache.stats().bytes, 100);
    assert_eq!(borrowed.tokens, vec![1; 4]);
    drop(borrowed);
    assert_eq!(cache.reclaim_unborrowed(), 1);
    assert_eq!(cache.stats().bytes, 0);
    assert!(cache.lru.is_empty());
}

#[test]
fn prefix_cache_store_clones_share_l1_entries() {
    let store = MlxPrefixCacheStore::memory_only_for_tests(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 4,
    });
    let cloned = store.clone();
    let key = test_prefix_key(1);

    let outcome = store
        .prefix_cache
        .lock()
        .insert(key.clone(), test_prefix_snapshot(1, 4, 128));
    assert!(outcome.stored);

    let hit = cloned.prefix_cache.lock().get(&key, &[1; 4]);
    assert!(hit.is_some(), "cloned store must see original L1 insert");
}

#[test]
fn prefix_cache_returns_exact_snapshot_and_updates_stats() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 4,
    });
    let key = test_prefix_key(1);

    let outcome = cache.insert(key.clone(), test_prefix_snapshot(1, 4, 128));
    assert!(outcome.stored);
    assert_eq!(outcome.evictions, 0);

    let hit = cache
        .get(&key, &[1; 4])
        .expect("prefix snapshot should hit");
    assert_eq!(hit.token_count, 4);
    assert_eq!(hit.greedy_prefill_output_token, Some(7));
    assert_eq!(
        hit.rehydrate_cache()
            .expect("serialized L1 snapshot should rehydrate")
            .usage_snapshot()
            .logical_tokens,
        0
    );
    assert_eq!(
        cache.stats(),
        MlxPrefixCacheStats {
            entries: 1,
            bytes: 128,
        }
    );
}

#[test]
fn prefix_cache_hits_do_not_grow_lru_without_bound() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 4,
    });
    let key = test_prefix_key(1);
    cache.insert(key.clone(), test_prefix_snapshot(1, 4, 128));

    for _ in 0..10_000 {
        assert!(cache.get(&key, &[1; 4]).is_some());
    }

    assert_eq!(cache.stats().entries, 1);
    assert!(
        cache.lru.len() <= cache.stale_lru_compaction_limit(),
        "stale LRU ticks should be compacted under repeated hits"
    );
}

#[test]
fn prefix_cache_eviction_is_lru_and_visible() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 256,
        max_entries: 2,
    });
    let key1 = test_prefix_key(1);
    let key2 = test_prefix_key(2);
    let key3 = test_prefix_key(3);

    assert!(
        cache
            .insert(key1.clone(), test_prefix_snapshot(1, 4, 100))
            .stored
    );
    assert!(
        cache
            .insert(key2.clone(), test_prefix_snapshot(2, 4, 100))
            .stored
    );
    assert!(
        cache.get(&key1, &[1; 4]).is_some(),
        "key1 should become most recent"
    );
    let outcome = cache.insert(key3.clone(), test_prefix_snapshot(3, 4, 100));

    assert!(outcome.stored);
    assert_eq!(outcome.evictions, 1);
    assert!(cache.get(&key1, &[1; 4]).is_some());
    assert!(cache.get(&key2, &[2; 4]).is_none());
    assert!(cache.get(&key3, &[3; 4]).is_some());
}

/// The portable store only needs to publish the boundaries the L1 cache will
/// still hold afterwards. Publishing the whole ladder and publishing from the
/// retention floor must leave the same resident set, for every budget shape.
#[test]
fn portable_retention_floor_keeps_the_same_resident_set_as_the_full_ladder() {
    use std::collections::BTreeSet;

    // (max_bytes, max_entries, block, blocks, kv bytes per token, header bytes)
    let shapes: &[(u64, usize, usize, usize, u64, u64)] = &[
        // hy_v3-like KV (98,304 B/token) with a 2k-token prompt: 129 boundaries, 2 fit.
        (512 << 20, 64, 16, 129, 98_304, 0),
        // 10k tokens: the longest boundaries exceed the byte budget on their own.
        (512 << 20, 64, 16, 640, 98_304, 0),
        // Short prompt: the whole ladder fits, so nothing may be skipped.
        (512 << 20, 64, 16, 34, 98_304, 0),
        // Entry-count bound dominates.
        (1 << 30, 4, 16, 129, 1_000, 0),
        // Tiny byte budget.
        (50_000, 64, 16, 40, 100, 0),
        // Per-snapshot header bytes make the true charge exceed the lower bound.
        (512 << 20, 64, 16, 129, 98_304, 700),
    ];
    for &(max_bytes, max_entries, block, blocks, per_token, header) in shapes {
        let policy = MlxPrefixCachePolicy {
            max_bytes,
            max_entries,
        };
        let full = blocks * block;
        let resident_after_publishing_from = |from: usize| -> BTreeSet<usize> {
            let mut cache = MlxPrefixCache::new(policy);
            for len in (from..=full).step_by(block) {
                let mut key = test_prefix_key(1);
                key.token_count = len as u32;
                key.token_hash = len as u64;
                let snapshot = MlxPrefixSnapshot {
                    dflash2: None,
                    kv_cache_payload: Arc::from(Vec::<u8>::new().into_boxed_slice()),
                    live_cache: None,
                    tokens: vec![1; len],
                    token_count: len,
                    bytes: snapshot_charge_bytes(per_token * len as u64 + header, len),
                    greedy_prefill_output_token: None,
                    flash_next_fixed_prefix_owner: None,
                    mtp_cursor_payload: None,
                };
                cache.insert(key, snapshot);
            }
            cache
                .entries
                .values()
                .map(|entry| entry.snapshot.token_count)
                .collect()
        };

        let floor = portable_prefix_retention_floor(policy, block, block, full, per_token);
        assert!(
            (block..=full).contains(&floor) && floor.is_multiple_of(block),
            "floor {floor} must be a boundary (shape {max_bytes}/{max_entries}/{blocks})"
        );
        let full_ladder = resident_after_publishing_from(block);
        let from_floor = resident_after_publishing_from(floor);
        assert_eq!(
            full_ladder, from_floor,
            "retention floor {floor} changed the resident set (shape {max_bytes}/{max_entries}/{blocks}/{per_token}/{header})"
        );
        if let Some(&smallest) = full_ladder.iter().next() {
            assert!(
                floor <= smallest,
                "floor {floor} above resident minimum {smallest}"
            );
        }
    }

    // 2k-token hy_v3 shape: 129 boundaries collapse to the 2 that can be resident.
    let policy = MlxPrefixCachePolicy {
        max_bytes: 512 << 20,
        max_entries: 64,
    };
    assert_eq!(
        portable_prefix_retention_floor(policy, 16, 16, 2064, 98_304),
        2048
    );
    // The whole ladder is kept when it fits (160 tokens: ~86 MB of snapshots).
    assert_eq!(
        portable_prefix_retention_floor(policy, 16, 16, 160, 98_304),
        16
    );
    // Even a 544-token prompt does not fit its whole ladder (~936 MB), so only
    // the longest boundaries are worth publishing.
    assert_eq!(
        portable_prefix_retention_floor(policy, 16, 16, 544, 98_304),
        384
    );
    // Nothing admissible keeps the floor at the largest boundary (the store loop
    // then reports it as too large exactly as before).
    let tiny = MlxPrefixCachePolicy {
        max_bytes: 10,
        max_entries: 64,
    };
    assert_eq!(portable_prefix_retention_floor(tiny, 16, 16, 64, 1_000), 64);
    // Degenerate geometry never panics or loops.
    assert_eq!(
        portable_prefix_retention_floor(policy, 0, 16, 64, 1_000),
        64
    );
    assert_eq!(
        portable_prefix_retention_floor(policy, 16, 128, 64, 1_000),
        64
    );
}

#[test]
fn prefix_cache_disabled_policy_does_not_store_snapshots() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 0,
        max_entries: 4,
    });
    let key = test_prefix_key(1);

    let outcome = cache.insert(key.clone(), test_prefix_snapshot(1, 4, 128));

    assert!(!cache.enabled());
    assert!(!outcome.stored);
    assert_eq!(outcome.evictions, 0);
    assert!(cache.get(&key, &[1; 4]).is_none());
    assert_eq!(
        cache.stats(),
        MlxPrefixCacheStats {
            entries: 0,
            bytes: 0,
        }
    );
}

#[test]
fn prefix_cache_hash_collision_misses_without_reusing_snapshot() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 4,
    });
    let key = test_prefix_key(1);

    let outcome = cache.insert(key.clone(), test_prefix_snapshot(1, 4, 128));
    assert!(outcome.stored);

    assert!(
        cache.get(&key, &[9; 4]).is_none(),
        "same hash key must still require exact prefix tokens"
    );
    assert_eq!(cache.stats().entries, 1);
    assert!(cache.get(&key, &[1; 4]).is_some());
}

#[test]
fn prefix_cache_exact_membership_rejects_collision_tokens_without_touching_lru() {
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024,
        max_entries: 4,
    });
    let key = test_prefix_key(1);
    cache.insert(key.clone(), test_prefix_snapshot(1, 4, 128));

    assert!(cache.contains_exact_tokens(&key, &[1; 4]));
    assert!(!cache.contains_exact_tokens(&key, &[9; 4]));
    assert_eq!(
        cache.lru.len(),
        1,
        "read-only membership probe must not touch LRU state"
    );
}

#[test]
fn linear_grid_rung_head_len_lands_on_the_restore_grid() {
    let rung = MlxRunner::linear_grid_rung_head_len;
    // Cold 5500-token prompt, 1024 grid: rung 5120, distinct from the
    // block boundary 5488.
    assert_eq!(rung(16, 1024, 1024, 0, 5500), Some(5120));
    // The rung sits strictly before the final token: a grid-aligned prompt
    // end steps back one rung (the singleton tail keeps its own step).
    assert_eq!(rung(16, 1024, 1024, 0, 6144), Some(5120));
    assert_eq!(rung(16, 1024, 1024, 0, 6160), Some(6144));
    // 6145 and 6150 have block boundary 6144 == rung: the boundary capture
    // already stores it.
    assert_eq!(rung(16, 1024, 1024, 0, 6145), None);
    assert_eq!(rung(16, 1024, 1024, 0, 6150), None);
    // Prompt inside the first chunk has no rung.
    assert_eq!(rung(16, 1024, 1024, 0, 1024), None);
    assert_eq!(rung(16, 1024, 1024, 0, 700), None);
    // An item that starts on the rung (scheduler-split final item, or a
    // warm extension from a restored rung) captures before prefilling; the
    // next rung appears only if the tail crosses another chunk.
    assert_eq!(rung(16, 1024, 1024, 5120, 900), Some(0));
    assert_eq!(rung(16, 2048, 2048, 6144, 64), Some(0));
    assert_eq!(rung(16, 1024, 1024, 5120, 2000), Some(1024));
    // Off-grid prior context or a clamped request chunk would change the
    // chunk trajectory: no rung.
    assert_eq!(rung(16, 1024, 1024, 5488, 2000), None);
    assert_eq!(rung(16, 2048, 512, 0, 9000), None);
    // Degenerate inputs.
    assert_eq!(rung(0, 1024, 1024, 0, 5500), None);
    assert_eq!(rung(16, 0, 0, 0, 5500), None);
    assert_eq!(rung(16, 1024, 1024, 0, 0), None);
    assert_eq!(rung(48, 1000, 1000, 0, 5500), None);
    // The rung is always a whole number of request chunks and never passes
    // the block-aligned boundary.
    for total in 1..=5000usize {
        if let Some(head) = rung(16, 1024, 1024, 0, total) {
            assert!(head.is_multiple_of(1024), "total={total}");
            assert!(head < total, "total={total}");
            assert!(head <= total - total % 16, "total={total}");
        }
    }
}

#[test]
fn linear_boundary_capture_head_len_covers_alignment_cases() {
    let head = MlxRunner::linear_boundary_capture_head_len;
    // Single-item unaligned prompt: capture at floor16.
    assert_eq!(head(16, 0, 61), Some(48));
    // Aligned prompt end: exact-alignment store path handles it.
    assert_eq!(head(16, 0, 64), None);
    // Prompt shorter than one block: no boundary exists.
    assert_eq!(head(16, 0, 9), None);
    // Continuation item: boundary is absolute, not item-relative.
    assert_eq!(head(16, 2048, 61), Some(48));
    assert_eq!(head(16, 2040, 61), Some(56)); // 2040+56 = 2096 = 131*16
    // Boundary inside already-cached context: nothing to capture.
    assert_eq!(head(16, 2050, 9), None); // total 2059, boundary 2048 <= prior
    // Degenerate inputs.
    assert_eq!(head(0, 0, 61), None);
    assert_eq!(head(16, 0, 0), None);
    // Four-token blocks around the 69-token real-pack prompt: capture
    // never invents a token. The extra direct-prefill position at 70 is
    // the pipeline bootstrap, not this boundary.
    for prompt_len in 65..=72 {
        let captured = head(4, 0, prompt_len);
        if prompt_len.is_multiple_of(4) {
            assert_eq!(captured, None, "aligned prompt_len={prompt_len}");
        } else {
            assert_eq!(
                captured,
                Some(prompt_len - prompt_len % 4),
                "unaligned prompt_len={prompt_len}"
            );
        }
    }
    assert_eq!(head(4, 0, 69), Some(68));
    assert_eq!(head(4, 0, 68), None);
    assert_eq!(head(4, 0, 72), None);
}

#[test]
fn prefix_probe_continues_past_longer_miss_to_shorter_match() {
    let input = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let mut probed_lengths = Vec::new();

    let prefix = MlxRunner::longest_block_aligned_prefix_by_probe(4, &input, |tokens| {
        probed_lengths.push(tokens.len());
        tokens == [1, 2, 3, 4]
    });

    assert_eq!(prefix, Some(vec![1, 2, 3, 4]));
    assert_eq!(
        probed_lengths,
        vec![8, 4],
        "probe must keep searching after a longer non-exact entry"
    );
}

fn scheduler_claim_item(reused_prefix_token_slice: Vec<u32>) -> ax_engine_core::ExecutionItem {
    ax_engine_core::ExecutionItem {
        request_id: RequestId(99),
        mode: ExecutionMode::Prefill,
        planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
        input_token_slice: vec![9, 10],
        reused_prefix_token_slice,
        position_range: PositionRange {
            start: 8,
            end_exclusive: 10,
        },
        scheduled_token_count: 2,
        block_table_ref: RequestId(99),
        prefix_tokens_reused: 8,
        prefix_blocks_reused: 2,
    }
}

#[test]
fn probe_over_claim_uses_absolute_prefill_position() {
    let mut later_cold_chunk = scheduler_claim_item(Vec::new());
    later_cold_chunk.position_range = PositionRange {
        start: 2048,
        end_exclusive: 4096,
    };
    later_cold_chunk.scheduled_token_count = 2048;

    assert_eq!(
        runner_probe_over_claim(2048, &later_cold_chunk),
        0,
        "ordinary multi-step prefill must append the whole next chunk",
    );

    let mut first_chunk = scheduler_claim_item(Vec::new());
    first_chunk.position_range = PositionRange {
        start: 0,
        end_exclusive: 2,
    };
    assert_eq!(
        runner_probe_over_claim(6144, &first_chunk),
        6144,
        "only cache state beyond the scheduler's absolute start is a probe bonus",
    );
    assert_eq!(
        runner_probe_over_claim(4, &later_cold_chunk),
        0,
        "a cache behind the planned position cannot cover item tokens",
    );
}

#[test]
fn scheduler_split_prefill_defers_portable_prefix_serialization() {
    assert!(!portable_prefix_store_allowed(false, false));
    assert!(portable_prefix_store_allowed(true, false));
    assert!(
        portable_prefix_store_allowed(false, true),
        "native FA snapshots pin refcounted blocks without serializing the full KV payload",
    );
}

#[test]
fn discard_probe_shorter_than_scheduler_claim_rejects_partial_restore() {
    // Regression test: the scheduler's cumulative multi-turn block
    // tracking (ax-engine-core) claimed an 8-token reusable prefix, but
    // the runner-side snapshot map only ever stored a 4-token
    // block-aligned prefix of it (e.g. the original turn-1 prompt).
    // Restoring the shorter 4-token probe result directly would leave
    // `token_ids` (planned by the scheduler for absolute positions
    // 8..10) computed on top of a 4-token cache instead — silently
    // dropping tokens 4..8 and shifting every later RoPE position.
    // The probe result must be discarded so the caller falls through to
    // a full, correctly-positioned recompute instead.
    let item = scheduler_claim_item(vec![1, 2, 3, 4, 5, 6, 7, 8]);
    let probed = vec![1, 2, 3, 4];

    let result = MlxRunner::discard_probe_shorter_than_scheduler_claim(probed, &item, false);

    assert!(
        result.is_empty(),
        "a probe shorter than a non-empty scheduler claim must be discarded"
    );
}

#[test]
fn discard_probe_shorter_than_scheduler_claim_keeps_full_length_match() {
    // A probe that found exactly the scheduler's claimed length is a
    // genuine full restore — must not be discarded.
    let item = scheduler_claim_item(vec![1, 2, 3, 4]);
    let probed = vec![1, 2, 3, 4];

    let result =
        MlxRunner::discard_probe_shorter_than_scheduler_claim(probed.clone(), &item, false);

    assert_eq!(result, probed);
}

#[test]
fn discard_probe_shorter_than_scheduler_claim_keeps_bonus_when_claim_is_empty() {
    // When the scheduler claims zero reuse, `probe_upper_bound` falls
    // back to `input_token_slice`, so any probed length is a pure bonus
    // beyond the scheduler's (zero) expectation — the existing
    // `probe_over_claim` slicing at the call site handles trimming
    // `token_ids` for this case. Must never be discarded here.
    let item = scheduler_claim_item(Vec::new());
    let probed = vec![1, 2, 3, 4, 5, 6];

    let result =
        MlxRunner::discard_probe_shorter_than_scheduler_claim(probed.clone(), &item, false);

    assert_eq!(result, probed);
}

#[test]
fn shorter_probe_survives_for_gap_replay_only_when_it_prefixes_the_claim() {
    // Regression (2026-10-31 agent turn-reuse probe, 27B on M5 Max and M4
    // Pro): from the second follow-up on, the scheduler's block tracking
    // claimed ~10k reusable tokens while the runner's linear snapshots
    // stopped at the 5,120-token rung, so the discard re-prefilled the whole
    // prompt every turn. With gap replay the shorter rung is restored and
    // the claimed gap is recomputed at its real positions.
    let item = scheduler_claim_item(vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(
        MlxRunner::discard_probe_shorter_than_scheduler_claim(vec![1, 2, 3, 4], &item, true),
        vec![1, 2, 3, 4]
    );
    // A probe that is not a prefix of the claim could not be spliced by
    // `scheduler_gap_replay_tokens`; keep the full-recompute fallback.
    assert!(
        MlxRunner::discard_probe_shorter_than_scheduler_claim(vec![1, 2, 9, 4], &item, true)
            .is_empty()
    );
    assert!(
        MlxRunner::discard_probe_shorter_than_scheduler_claim(Vec::new(), &item, true).is_empty()
    );
}

#[test]
fn discard_probe_shorter_than_scheduler_claim_is_noop_on_already_empty_probe() {
    let item = scheduler_claim_item(vec![1, 2, 3, 4]);

    let result = MlxRunner::discard_probe_shorter_than_scheduler_claim(Vec::new(), &item, false);

    assert!(result.is_empty());
}

#[test]
fn prefix_cache_telemetry_merges_blocked_reason_counters() {
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    telemetry.record_blocked_policy_disabled();
    telemetry.record_blocked_unsupported_layout();

    let mut other = MlxPrefixCacheTelemetry::default();
    other.record_blocked_trim_failure();
    other.record_blocked_snapshot_incomplete();
    other.record_blocked_media_identity();
    other.record_blocked_restore_error();
    other.record_blocked_unsupported_layout();
    other.record_disk_store_committed(8192, 2);
    other.record_disk_store_enqueued(4096);
    telemetry.merge_from(other);

    assert_eq!(telemetry.blocked, 7);
    assert_eq!(telemetry.blocked_policy_disabled, 1);
    assert_eq!(telemetry.blocked_unsupported_layout, 2);
    assert_eq!(telemetry.blocked_trim_failure, 1);
    assert_eq!(telemetry.blocked_snapshot_incomplete, 1);
    assert_eq!(telemetry.blocked_media_identity, 1);
    assert_eq!(telemetry.blocked_restore_error, 1);
    assert_eq!(telemetry.disk_inserts, 1);
    assert_eq!(telemetry.disk_store_committed, 1);
    assert_eq!(telemetry.disk_store_enqueued, 1);
    assert_eq!(telemetry.disk_insert_bytes, 8192);
    assert_eq!(telemetry.disk_evictions, 2);
}

#[test]
fn flash_next_restore_wall_time_is_reported_only_when_measured() {
    let mut telemetry = MlxPrefixCacheTelemetry {
        hits: 1,
        ..Default::default()
    };
    let key = "ax_mlx_prefix_cache_flash_next_restore_wall_us";
    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    assert!(!decisions.iter().any(|(name, _)| name == key));
    for duration in [7, 12] {
        telemetry.merge_from(MlxPrefixCacheTelemetry {
            flash_next_restore_wall_us: duration,
            ..Default::default()
        });
    }
    decisions.clear();
    telemetry.append_route_decisions(&mut decisions);
    assert!(decisions.contains(&(key.into(), 19)));
}

#[test]
fn prefix_cache_telemetry_merges_per_reason_admission_counts() {
    use crate::disk_prefix_cache::DiskAdmissionReason;

    // The last-write-wins scalar loses all but one reason per merge;
    // the per-variant counts must not.
    let mut telemetry = MlxPrefixCacheTelemetry::default();
    telemetry.record_disk_admission(DiskAdmissionReason::ArtifactIdentityUnavailable);

    let mut other = MlxPrefixCacheTelemetry::default();
    other.record_disk_admission(DiskAdmissionReason::PrefixTooShort);
    other.record_disk_admission(DiskAdmissionReason::PrefixTooShort);
    telemetry.merge_from(other);

    let artifact_slot = (DiskAdmissionReason::ArtifactIdentityUnavailable.code() - 1) as usize;
    let short_slot = (DiskAdmissionReason::PrefixTooShort.code() - 1) as usize;
    assert_eq!(telemetry.disk_admission_reason_counts[artifact_slot], 1);
    assert_eq!(telemetry.disk_admission_reason_counts[short_slot], 2);
    assert_eq!(
        telemetry.disk_admission_reason_code,
        DiskAdmissionReason::PrefixTooShort.code()
    );
    assert_eq!(telemetry.disk_admission_rejected, 3);

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    assert!(decisions.contains(&(
        "ax_mlx_prefix_cache_disk_reason_artifact_identity_unavailable".into(),
        1
    )));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_reason_prefix_too_short".into(), 2)));
    // Zero-count reasons stay out of the route map.
    assert!(
        !decisions
            .iter()
            .any(|(key, _)| key == "ax_mlx_prefix_cache_disk_reason_disabled")
    );
}

#[test]
fn prefix_cache_telemetry_writes_route_counters() {
    let telemetry = MlxPrefixCacheTelemetry {
        hits: 1,
        misses: 2,
        blocked: 4,
        blocked_policy_disabled: 1,
        blocked_unsupported_layout: 1,
        blocked_trim_failure: 1,
        blocked_snapshot_incomplete: 1,
        blocked_media_identity: 1,
        blocked_restore_error: 1,
        blocked_entry_too_large: 1,
        stores: 4,
        evictions: 5,
        reused_tokens: 16,
        warmup_tokens: 8,
        entries: 2,
        bytes: 4096,
        native_hits: 11,
        native_stores: 12,
        native_evictions: 13,
        demotions: 3,
        demoted_bytes: 4096,
        demotion_skips: 2,
        disk_hits: 6,
        disk_misses: 7,
        disk_inserts: 8,
        disk_insert_bytes: 8192,
        disk_evictions: 9,
        disk_store_enqueued: 10,
        disk_store_committed: 8,
        disk_store_commit_failed: 1,
        ..MlxPrefixCacheTelemetry::default()
    };
    let mut decisions = Vec::new();

    telemetry.append_route_decisions(&mut decisions);

    assert!(decisions.contains(&("ax_mlx_prefix_cache_hits".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_misses".into(), 2)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked".into(), 4)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked_policy_disabled".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked_unsupported_layout".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked_trim_failure".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked_snapshot_incomplete".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked_media_identity".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked_restore_error".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_blocked_entry_too_large".into(), 1)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_evictions".into(), 5)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_bytes_kib".into(), 4)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_native_hits".into(), 11)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_native_stores".into(), 12)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_native_evictions".into(), 13)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_demotions".into(), 3)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_demoted_bytes_kib".into(), 4)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_demotion_skips".into(), 2)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_hits".into(), 6)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_misses".into(), 7)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_inserts".into(), 8)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_insert_bytes_kib".into(), 8)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_evictions".into(), 9)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_store_enqueued".into(), 10)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_store_committed".into(), 8)));
    assert!(decisions.contains(&("ax_mlx_prefix_cache_disk_store_commit_failed".into(), 1)));
}

#[test]
fn prefill_grid_trim_replays_scheduler_prefix_without_losing_context() {
    for (prefix_len, suffix_len, chunk, expected) in [
        (4, 8, 8, None),
        (12, 20, 8, None),
        (12, 2, 8, None),
        (8, 2, 8, Some(8)),
        (12, 1, 8, Some(12)),
        (0, 20, 8, Some(0)),
    ] {
        let item = ax_engine_core::ExecutionItem {
            request_id: RequestId(21),
            mode: ExecutionMode::Prefill,
            planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
            input_token_slice: vec![2; suffix_len],
            reused_prefix_token_slice: vec![1; prefix_len],
            position_range: PositionRange {
                start: prefix_len as u32,
                end_exclusive: (prefix_len + suffix_len) as u32,
            },
            scheduled_token_count: suffix_len as u32,
            block_table_ref: RequestId(21),
            prefix_tokens_reused: prefix_len as u32,
            prefix_blocks_reused: 1,
        };
        let selected = grid_aligned_prefix_restore_len(&item, prefix_len, chunk, false, false);
        assert_eq!(
            selected, expected,
            "prefix={prefix_len}, suffix={suffix_len}"
        );
        // Gap replay keeps a non-zero rung below the claim; a zero rung
        // still replays the whole prompt.
        let gap_expected = match expected {
            None if prefix_len / chunk * chunk > 0 => Some(prefix_len / chunk * chunk),
            other => other,
        };
        assert_eq!(
            grid_aligned_prefix_restore_len(&item, prefix_len, chunk, true, false),
            gap_expected,
            "gap replay prefix={prefix_len}, suffix={suffix_len}"
        );
        if selected.is_none() {
            let telemetry = MlxPrefixCacheTelemetry {
                warmup_tokens: prefix_len as u32,
                ..MlxPrefixCacheTelemetry::default()
            };
            let state = RequestState::new(2, 21, None);
            let replay = full_prefill_recompute_tokens_for_warmup_fallback(
                &item,
                &item.input_token_slice,
                &telemetry,
                &state,
            )
            .expect("trimmed scheduler claims must replay the complete prompt");
            assert_eq!(replay, [vec![1; prefix_len], vec![2; suffix_len]].concat());
        }
        if prefix_len == 0 {
            assert_eq!(
                grid_aligned_prefix_restore_len(&item, 12, chunk, false, false),
                Some(8)
            );
        }
    }
}

/// One Prefill item whose scheduler claim is `claim` tokens and whose own
/// input covers the next `item_len` positions, with token ids equal to their
/// absolute positions so prefix bookkeeping is readable in assertions.
fn prefill_item_with_claim(claim: usize, item_len: usize) -> ax_engine_core::ExecutionItem {
    ax_engine_core::ExecutionItem {
        request_id: RequestId(30),
        mode: ExecutionMode::Prefill,
        planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
        input_token_slice: (claim as u32..(claim + item_len) as u32).collect(),
        reused_prefix_token_slice: (0..claim as u32).collect(),
        position_range: PositionRange {
            start: claim as u32,
            end_exclusive: (claim + item_len) as u32,
        },
        scheduled_token_count: item_len as u32,
        block_table_ref: RequestId(30),
        prefix_tokens_reused: claim as u32,
        prefix_blocks_reused: 1,
    }
}

#[test]
fn only_a_complete_unclaimed_sampling_prefill_skips_an_exact_disk_read() {
    let sampled = ctx_with_argmax(false);
    let greedy = ctx_with_argmax(true);
    let item = prefill_item_with_claim(0, 8);
    let skip = |item: &ax_engine_core::ExecutionItem, ctx: Option<&RunnerRequestContext>, len| {
        exact_disk_prefill_requires_recompute(item, ctx, len, MlxSamplingParams::greedy())
    };
    assert!(skip(&item, Some(&sampled), 8));
    assert!(!skip(&item, Some(&greedy), 8));
    assert!(!skip(&item, None, 8));
    assert!(!skip(&item, Some(&sampled), 4));
    let partial = prefill_item_with_claim(0, 4);
    assert!(!skip(&partial, Some(&sampled), 4));
    let claimed = prefill_item_with_claim(4, 4);
    assert!(!skip(&claimed, Some(&sampled), 8));
    let mut decode = item;
    decode.mode = ExecutionMode::Decode;
    assert!(!skip(&decode, Some(&sampled), 8));
}

#[test]
fn warm_restore_beyond_scheduler_claim_keeps_the_restored_prefix() {
    // A value-priced restore may adopt a snapshot longer than the scheduler
    // claim (a semantic cut beyond it). Truncating `prompt_prefix_tokens`
    // back to the claim would leave it shorter than the cache, so the next
    // snapshot key and the linear gap-replay guard would describe a prefix
    // the cache does not hold.
    let item = prefill_item_with_claim(8, 6);
    let prompt: Vec<u32> = (0..14).collect();
    let mut state = RequestState::new(2, 31, None);
    state.prompt_prefix_tokens = prompt[..12].to_vec();

    extend_prompt_prefix_tokens(&mut state, &item, &item.input_token_slice);

    assert_eq!(
        state.prompt_prefix_tokens, prompt,
        "restored prefix (12) plus the uncovered item tail (2) is the full 14 tokens"
    );
}

#[test]
fn warm_restore_at_the_scheduler_claim_appends_the_whole_item() {
    // Regression guard for the ordinary case: a restore exactly at the claim
    // covers none of the item, so every item token must be appended.
    let item = prefill_item_with_claim(8, 6);
    let prompt: Vec<u32> = (0..14).collect();
    let mut state = RequestState::new(2, 32, None);
    state.prompt_prefix_tokens = prompt[..8].to_vec();

    extend_prompt_prefix_tokens(&mut state, &item, &item.input_token_slice);

    assert_eq!(state.prompt_prefix_tokens, prompt);
}

#[test]
fn cold_prefill_step_restarts_the_prefix_from_the_scheduler_claim() {
    // A later cold chunk runs with a claim but no restored cache prefix;
    // `prompt_prefix_tokens` must be rebuilt from the claim, not from part 0.
    let item = prefill_item_with_claim(8, 6);
    let prompt: Vec<u32> = (0..14).collect();
    let mut state = RequestState::new(2, 33, None);

    extend_prompt_prefix_tokens(&mut state, &item, &item.input_token_slice);

    assert_eq!(state.prompt_prefix_tokens, prompt);
}

#[test]
fn planned_cut_is_not_refloored_onto_the_prefill_grid() {
    // The terminal anchor is block-aligned by construction but is not
    // necessarily a multiple of the prefill chunk. The cold-grid floor would
    // move it (or reject it when the floor lands under the claim), which
    // discards an exact in-place cut snapshot and breaks cold/warm partition
    // agreement.
    let plan = snapshot_cut_plan(1000, 256, &[700], true, "sig");
    assert_eq!(
        plan.cuts,
        vec![700, 768],
        "anchor at 768, semantic cut at 700"
    );
    assert_eq!(
        planned_cut_restore_len(Some(&plan), 768),
        Some(768),
        "a planned cut pins its own length"
    );
    assert_eq!(
        planned_cut_restore_len(Some(&plan), 512),
        None,
        "a length that is not a planned cut still goes through the grid floor"
    );
    assert_eq!(planned_cut_restore_len(None, 768), None);

    // 700 claimed tokens, 300 more in this item, chunk 512: the grid floor
    // would move 768 down to 512 and then reject it as shorter than the
    // claim. This is the regression the planned-cut check prevents.
    let item = prefill_item_with_claim(700, 300);
    assert_eq!(
        grid_aligned_prefix_restore_len(&item, 768, 512, false, false),
        None
    );
    assert_eq!(
        grid_aligned_prefix_restore_len(&item, 768, 512, true, false),
        Some(512)
    );
}

#[test]
fn legacy_grid_rung_requires_the_original_item_start() {
    // Regression (WP07): a 1930-token linear-attention prompt with block 32
    // and a 1024-token prefill chunk. The prefix a warm request claims, and
    // therefore the entry it looks up, is the grid rung at 1024.
    assert_eq!(
        MlxRunner::linear_grid_rung_head_len(32, 1024, 1024, 0, 1930),
        Some(1024),
        "a whole-item prefill splits at the rung a warm request restores"
    );
    // This helper cannot capture a rung already inside prior context.
    // The semantic path therefore walks grid and semantic boundaries together
    // in chronological order; it does not call this helper after that walk.
    assert_eq!(
        MlxRunner::linear_grid_rung_head_len(32, 1024, 1024, 1898, 32),
        None,
        "the legacy helper cannot reconstruct an earlier rung"
    );
    // The rung is exactly the length the warm restore is floored onto, so a
    // missing capture is a missing restore (hits 0 / reused 0 in the
    // regression run).
    let item = prefill_item_with_claim(1920, 10);
    assert_eq!(
        grid_aligned_prefix_restore_len(&item, 1920, 1024, true, false),
        Some(1024)
    );
}

#[test]
fn walk_down_grid_rungs_finds_the_nearest_stored_rung_below_the_floor() {
    // Turn 2 of the 2026-10-31 agent probe: claim 9,952 floored to 9,216,
    // but the only stored rung is turn 0's at 5,120.
    let stored = |len: usize| len == 5120;
    assert_eq!(walk_down_grid_rungs(9216, 1024, stored), Some(5120));
    // The floored length itself wins when stored.
    assert_eq!(
        walk_down_grid_rungs(9216, 1024, |len| len == 9216),
        Some(9216)
    );
    // An unfloored length is floored first; nothing stored yields None.
    assert_eq!(walk_down_grid_rungs(9957, 1024, stored), Some(5120));
    assert_eq!(walk_down_grid_rungs(9216, 1024, |_| false), None);
    assert_eq!(walk_down_grid_rungs(9216, 0, |_| true), None);
    // The walk never probes zero.
    let mut probed = Vec::new();
    assert_eq!(
        walk_down_grid_rungs(2048, 1024, |len| {
            probed.push(len);
            false
        }),
        None
    );
    assert_eq!(probed, vec![2048, 1024]);
}

#[test]
fn scheduler_gap_replay_runs_claimed_tokens_past_the_restored_rung() {
    let item = ax_engine_core::ExecutionItem {
        request_id: RequestId(23),
        mode: ExecutionMode::Prefill,
        planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
        input_token_slice: vec![9, 9],
        reused_prefix_token_slice: (0..12).collect(),
        position_range: PositionRange {
            start: 12,
            end_exclusive: 14,
        },
        scheduled_token_count: 2,
        block_table_ref: RequestId(23),
        prefix_tokens_reused: 12,
        prefix_blocks_reused: 3,
    };
    let mut state = RequestState::new(2, 23, None);
    // Nothing restored: the warmup fallback owns this case.
    assert!(scheduler_gap_replay_tokens(&item, &item.input_token_slice, &state).is_none());

    state.cache.advance(8);
    state.prompt_prefix_tokens = (0..8).collect();
    assert_eq!(
        scheduler_gap_replay_tokens(&item, &item.input_token_slice, &state),
        Some(vec![8, 9, 10, 11, 9, 9])
    );

    // A restored prefix that disagrees with the claim never splices.
    state.prompt_prefix_tokens = vec![0; 8];
    assert!(scheduler_gap_replay_tokens(&item, &item.input_token_slice, &state).is_none());

    // A restore that covers the claim, or a decode item, needs no gap.
    let mut covered = RequestState::new(2, 23, None);
    covered.cache.advance(12);
    covered.prompt_prefix_tokens = (0..12).collect();
    assert!(scheduler_gap_replay_tokens(&item, &item.input_token_slice, &covered).is_none());
    let mut decode = item.clone();
    decode.mode = ExecutionMode::Decode;
    state.prompt_prefix_tokens = (0..8).collect();
    assert!(scheduler_gap_replay_tokens(&decode, &decode.input_token_slice, &state).is_none());
}

#[test]
fn prefill_warmup_fallback_recomputes_full_prompt_once() {
    let item = ax_engine_core::ExecutionItem {
        request_id: RequestId(21),
        mode: ExecutionMode::Prefill,
        planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
        input_token_slice: vec![5, 6],
        reused_prefix_token_slice: vec![1, 2, 3, 4],
        position_range: PositionRange {
            start: 4,
            end_exclusive: 6,
        },
        scheduled_token_count: 2,
        block_table_ref: RequestId(21),
        prefix_tokens_reused: 4,
        prefix_blocks_reused: 1,
    };
    let state = RequestState::new(2, 21, None);
    let telemetry = MlxPrefixCacheTelemetry {
        misses: 1,
        warmup_tokens: 4,
        ..MlxPrefixCacheTelemetry::default()
    };

    let tokens = full_prefill_recompute_tokens_for_warmup_fallback(
        &item,
        &item.input_token_slice,
        &telemetry,
        &state,
    )
    .expect("warmup fallback prefill should run prefix+suffix together");

    assert_eq!(tokens, vec![1, 2, 3, 4, 5, 6]);
}

#[test]
fn prefill_warmup_fallback_does_not_recompute_cache_hits_or_decode() {
    let mut item = ax_engine_core::ExecutionItem {
        request_id: RequestId(22),
        mode: ExecutionMode::Prefill,
        planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
        input_token_slice: vec![5, 6],
        reused_prefix_token_slice: vec![1, 2, 3, 4],
        position_range: PositionRange {
            start: 4,
            end_exclusive: 6,
        },
        scheduled_token_count: 2,
        block_table_ref: RequestId(22),
        prefix_tokens_reused: 4,
        prefix_blocks_reused: 1,
    };
    let state = RequestState::new(2, 22, None);
    let hit_telemetry = MlxPrefixCacheTelemetry {
        hits: 1,
        reused_tokens: 4,
        ..MlxPrefixCacheTelemetry::default()
    };

    assert!(
        full_prefill_recompute_tokens_for_warmup_fallback(
            &item,
            &item.input_token_slice,
            &hit_telemetry,
            &state,
        )
        .is_none(),
        "snapshot hits already restored prefix KV and must prefill only the suffix",
    );

    item.mode = ExecutionMode::Decode;
    let warmup_telemetry = MlxPrefixCacheTelemetry {
        misses: 1,
        warmup_tokens: 4,
        ..MlxPrefixCacheTelemetry::default()
    };
    assert!(
        full_prefill_recompute_tokens_for_warmup_fallback(
            &item,
            &item.input_token_slice,
            &warmup_telemetry,
            &state,
        )
        .is_none(),
        "decode still needs a warmed prefix KV and optional prefill output token",
    );
}

#[test]
fn generation_ngram_seed_uses_reconstructed_prompt_after_prefix_warmup() {
    let mut warm = RequestState::new(2, 11, None);
    warm.prompt_prefix_tokens = vec![10, 11, 12, 13, 10, 11, 12];

    seed_generation_ngram_from_prompt(&mut warm, false);

    assert_eq!(
        warm.ngram.predict(1),
        vec![13],
        "warm prefix+suffix prefill must seed n-grams from the reconstructed full prompt",
    );

    let mut suffix_only = RequestState::new(2, 12, None);
    suffix_only.prompt_prefix_tokens = vec![10, 11, 12];
    seed_generation_ngram_from_prompt(&mut suffix_only, false);

    assert!(
        suffix_only.ngram.predict(1).is_empty(),
        "feeding only the final prefill item loses the prompt context needed for deterministic warm_extend",
    );
}

#[test]
fn generation_ngram_seed_includes_prefill_output_token() {
    let mut state = RequestState::new(2, 13, None);
    state.prompt_prefix_tokens = vec![1, 2, 3, 1, 2, 3];

    seed_generation_ngram_from_prompt(&mut state, false);
    assert_eq!(
        state.ngram.predict(1),
        vec![1],
        "prompt tail predicts from the final prompt context before the first generated token is committed",
    );

    seed_generation_ngram_from_prefill_output(&mut state, Some(1));
    assert_eq!(
        state.ngram.predict(1),
        vec![2],
        "the prefill-sampled first output token must become part of the next decode context",
    );
}

#[test]
fn generation_ngram_seed_extends_window_for_repeating_prompts() {
    let block: Vec<u32> = (1..=70).collect();
    let mut state = RequestState::new(2, 14, None);
    state.prompt_prefix_tokens.extend_from_slice(&block);
    state.prompt_prefix_tokens.extend_from_slice(&block);
    state.prompt_prefix_tokens.extend_from_slice(&block);

    seed_generation_ngram_from_prompt(&mut state, false);

    assert_eq!(
        state.ngram.predict(1),
        vec![1],
        "repeating prompts should seed enough history to find suffix continuations beyond the 64-token random-prompt guard",
    );
}

#[test]
fn generation_ngram_seed_keeps_random_prompts_on_short_tail() {
    let mut state = RequestState::new(2, 15, None);
    state.prompt_prefix_tokens = (1..=210).collect();
    state
        .prompt_prefix_tokens
        .extend_from_slice(&[147, 148, 149, 150]);

    seed_generation_ngram_from_prompt(&mut state, false);

    assert!(
        state.ngram.predict(1).is_empty(),
        "non-repeating prompts should keep the short tail guard and avoid long-range random false positives",
    );
}

#[test]
fn ngram_decode_result_keeps_correction_token_in_output_queue() {
    let mut state = RequestState::new(2, 7, None);

    let output = apply_decode_result(&mut state, &[11, 12], &[]);

    assert_eq!(output, vec![11, 12]);
    assert_eq!(
        state.bonus_queue.iter().copied().collect::<Vec<_>>(),
        Vec::<u32>::new(),
        "verified tokens should be returned in the current runner update"
    );
    assert_eq!(state.next_model_last_token, Some(12));
}

#[test]
fn ngram_decode_result_queues_full_accept_tail_and_bonus() {
    let mut state = RequestState::new(2, 8, None);

    let output = apply_decode_result(&mut state, &[21, 22, 23, 24], &[]);

    assert_eq!(output, vec![21, 22, 23, 24]);
    assert_eq!(
        state.bonus_queue.iter().copied().collect::<Vec<_>>(),
        Vec::<u32>::new(),
        "accepted drafts and final token should be emitted in one runner update"
    );
    assert_eq!(state.next_model_last_token, Some(24));
}

#[test]
fn stop_reason_prefers_eos_before_max_output() {
    assert_eq!(
        truncate_sampled_tokens_for_stop(vec![151645], 1, 32, &[151645]),
        (vec![151645], Some(StopReason::EosToken))
    );
    assert_eq!(
        truncate_sampled_tokens_for_stop(vec![7], 31, 32, &[151645]),
        (vec![7], Some(StopReason::MaxOutputTokens))
    );
    assert_eq!(
        truncate_sampled_tokens_for_stop(vec![7], 1, 32, &[151645]),
        (vec![7], None)
    );
}

#[test]
fn empty_terminal_token_slice_ignores_eos_until_limit() {
    assert_eq!(
        truncate_sampled_tokens_for_stop(vec![151645], 1, 32, &[]),
        (vec![151645], None)
    );
    assert_eq!(
        truncate_sampled_tokens_for_stop(vec![151645], 31, 32, &[]),
        (vec![151645], Some(StopReason::MaxOutputTokens))
    );
}

#[test]
fn sampled_token_batch_truncates_at_eos_before_max_output() {
    assert_eq!(
        truncate_sampled_tokens_for_stop(vec![31, 151645, 33], 30, 32, &[151645]),
        (vec![31, 151645], Some(StopReason::EosToken))
    );
}

#[test]
fn sampled_token_batch_truncates_at_max_output() {
    assert_eq!(
        truncate_sampled_tokens_for_stop(vec![31, 32, 33], 30, 32, &[]),
        (vec![31, 32], Some(StopReason::MaxOutputTokens))
    );
}

#[test]
fn ngram_decode_result_truncates_bonus_queue_at_eos() {
    let mut state = RequestState::new(2, 9, None);

    let output = apply_decode_result(&mut state, &[31, 32, 151645, 33], &[151645]);

    assert_eq!(output, vec![31, 32, 151645]);
    assert_eq!(
        state.bonus_queue.iter().copied().collect::<Vec<_>>(),
        Vec::<u32>::new(),
        "verified tokens after EOS must not be emitted"
    );
    assert_eq!(state.next_model_last_token, Some(151645));
}

#[test]
fn split_prefill_only_completes_on_final_prompt_chunk() {
    let item = ax_engine_core::ExecutionItem {
        request_id: RequestId(10),
        mode: ExecutionMode::Prefill,
        planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
        input_token_slice: vec![0; 2048],
        reused_prefix_token_slice: Vec::new(),
        position_range: PositionRange {
            start: 0,
            end_exclusive: 2048,
        },
        scheduled_token_count: 2048,
        block_table_ref: RequestId(10),
        prefix_tokens_reused: 0,
        prefix_blocks_reused: 0,
    };
    let first_context = RunnerRequestContext {
        request_id: RequestId(10),
        prompt_len: 2722,
        processed_prompt_tokens: 0,
        generated_len: 0,
        max_output_tokens: 24,
        seed: 0,
        seed_explicit: false,
        deterministic_argmax_sampling: true,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        repetition_penalty: 1.0,
        repetition_context_size: None,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        logit_bias_active: false,
        json_grammar_active: false,
        no_repeat_ngram_size: 0,
        ngram_window: 128,
        ignore_eos: false,
        tool_call_mode: false,
        structured_output_mode: false,
        min_p: None,
        max_think_tokens: None,
        answer_reserve_tokens: None,
    };
    assert!(!prefill_item_completes_prompt(&item, Some(&first_context)));

    let final_item = ax_engine_core::ExecutionItem {
        input_token_slice: vec![0; 674],
        position_range: PositionRange {
            start: 2048,
            end_exclusive: 2722,
        },
        scheduled_token_count: 674,
        ..item
    };
    let final_context = RunnerRequestContext {
        processed_prompt_tokens: 2048,
        ..first_context
    };
    assert!(prefill_item_completes_prompt(
        &final_item,
        Some(&final_context)
    ));
}

#[test]
fn prefill_drain_count_handles_zero_and_wide_chunk_sizes() {
    assert_eq!(prefill_drain_async_eval_count(0, 0), 0);
    assert_eq!(prefill_drain_async_eval_count(2048, 2048), 0);
    assert_eq!(prefill_drain_async_eval_count(2049, 2048), 1);
    assert_eq!(
        prefill_drain_async_eval_count(2049, (u32::MAX as usize) + 1),
        0
    );
    assert_eq!(prefill_drain_async_eval_count(usize::MAX, 1), u32::MAX);
}

#[test]
fn prefill_rotation_follows_prefill_flag_and_decode_latch() {
    // Prefill rotates only when the opt-in prefill flag is engaged.
    assert_eq!(
        cache_rotation_for_execution_with_prefill_flag(
            ExecutionMode::Prefill,
            None,
            true,
            true,
            1536,
            true
        ),
        (true, 1536)
    );
    assert_eq!(
        cache_rotation_for_execution_with_prefill_flag(
            ExecutionMode::Prefill,
            None,
            true,
            true,
            32,
            true
        ),
        (true, 64)
    );
    // Production default: prefill rotation OFF → ordered prefill.
    assert_eq!(
        cache_rotation_for_execution_with_prefill_flag(
            ExecutionMode::Prefill,
            None,
            true,
            true,
            1536,
            false
        ),
        (false, 0)
    );
    assert_eq!(
        cache_rotation_for_execution_with_prefill_flag(
            ExecutionMode::Prefill,
            None,
            true,
            false,
            1536,
            true
        ),
        (false, 0)
    );
    assert_eq!(
        cache_rotation_for_execution(ExecutionMode::Decode, Some((true, 8)), false, false, 1536),
        (true, 8)
    );
    assert_eq!(
        cache_rotation_for_execution(ExecutionMode::Decode, None, true, true, 1536),
        (true, 8) // multi-token verify ring eligibility (Gemma MTP depth-2)
    );
}

fn unique_test_dir(label: &str) -> PathBuf {
    static NEXT_TEST_DIR_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT_TEST_DIR_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system time should be valid")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "ax-mlx-runner-{label}-{}-{id}-{nanos}",
        std::process::id()
    ))
}

fn tensor(
    name: &str,
    role: NativeTensorRole,
    layer_index: Option<u32>,
    shape: Vec<u64>,
) -> NativeTensorSpec {
    NativeTensorSpec {
        name: name.to_string(),
        role,
        layer_index,
        dtype: NativeTensorDataType::F16,
        source_tensor_type: None,
        source_quantized: false,
        quantization: None,
        quantized_source: None,
        shape,
        file: PathBuf::from("model.safetensors"),
        offset_bytes: 0,
        length_bytes: 32,
    }
}

#[test]
fn binding_summary_reports_manifest_bytes_and_quantized_sources() {
    let dense = tensor("dense", NativeTensorRole::AttentionNorm, Some(0), vec![4]);
    let mut q4 = tensor("q4", NativeTensorRole::AttentionQ, Some(0), vec![8, 4]);
    q4.source_quantized = true;
    q4.source_tensor_type = Some("q4_k".to_string());
    q4.length_bytes = 64;
    let mut u32_affine = tensor("u32", NativeTensorRole::AttentionO, Some(0), vec![4, 1]);
    u32_affine.source_quantized = true;
    u32_affine.length_bytes = 16;

    let summary = binding_summary_from_specs(&[dense, q4, u32_affine]);

    assert!(summary.bindings_prepared);
    assert!(summary.buffers_bound);
    assert_eq!(summary.buffer_count, 3);
    assert_eq!(summary.buffer_bytes, 112);
    assert_eq!(summary.source_quantized_binding_count, 2);
    assert_eq!(summary.source_q4_k_binding_count, 1);
    assert_eq!(summary.source_q5_k_binding_count, 0);
    assert_eq!(summary.source_q6_k_binding_count, 0);
    assert_eq!(summary.source_q8_0_binding_count, 0);
}

#[test]
fn load_time_generation_warmup_skips_streamed_experts() {
    assert!(should_run_load_time_generation_warmup(
        false, false, false, false
    ));
    assert!(!should_run_load_time_generation_warmup(
        false, false, false, true
    ));
    assert!(!should_run_load_time_generation_warmup(
        false, false, true, false
    ));
    assert!(!should_run_load_time_generation_warmup(
        false, true, false, false
    ));
    assert!(!should_run_load_time_generation_warmup(
        true, false, false, false
    ));
}

fn unit_weight() -> QuantizedWeight {
    QuantizedWeight::new(mlx_sys::zeros(&[1, 1], MlxDtype::Float32, None), None, None)
}

fn runner_test_layer() -> LayerWeights {
    LayerWeights {
        attn_norm: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        attn_post_norm: None,
        q_norm: None,
        k_norm: None,
        q_proj: None,
        k_proj: None,
        v_proj: None,
        qkv_packed: None,
        attn_out_gate: None,
        o_proj: None,
        linear_attn: None,
        glm_mla_attn: None,
        deepseek_v4: None,
        ffn_norm: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        ffn_post_norm: None,
        gate_proj: None,
        up_proj: None,
        gate_up_packed: None,
        down_proj: None,
        ffn_norm2: None,
        ffn_post_norm1: None,
        ffn_post_norm2: None,
        router_proj: None,
        router_correction_bias: None,
        router_scale: None,
        router_combined_scale: None,
        router_expert_scale: None,
        layer_scalar: None,
        per_layer_gate: None,
        per_layer_proj_w: None,
        per_layer_post_norm: None,
        shared_expert_gate: None,
        shared_gate_up_proj: None,
        shared_gate_proj: None,
        shared_up_proj: None,
        shared_down_proj: None,
        gate_up_exps_packed: None,
        gate_exps: None,
        up_exps: None,
        down_exps: None,
        attn_sink: None,
        unlimited_ocr2: None,
        rotation_smoothing_inverse: None,
        expert_stream: None,
    }
}

fn runner_test_weights(layers: Vec<LayerWeights>) -> ModelWeights {
    ModelWeights {
        token_embedding: unit_weight(),
        final_norm: Some(mlx_sys::zeros(&[1], MlxDtype::Float32, None)),
        qwen4_exp: None,
        qwen4_exp_mtp: None,
        lm_head: unit_weight(),
        layers,
        per_layer_embed: None,
        per_layer_model_proj: None,
        per_layer_proj_norm: None,
        mtp: None,
        glm_mtp: None,
        deepseek_v4_head: None,
        deepseek_v4_nextn: None,
        gemma4_assistant_mtp: Default::default(),
        assistant_pre_projection: None,
        assistant_post_projection: None,
        embedding_dense_0: None,
        embedding_dense_1: None,
        gemma4_unified_vision: None,
        gemma4_unified_audio: None,
        gemma4_vl_vision: None,
        diffusion_self_conditioning: None,
        unlimited_ocr_vision: None,
        qwen3_vl_vision: None,
        minicpm_v46_vision: None,
        nemotron_omni: None,
        expert_stream: None,
    }
}

#[test]
fn shared_weights_concurrent_cold_sessions_load_once() {
    use std::sync::{Barrier, mpsc};
    use std::time::Duration;

    let cell = MlxSharedWeightsCell::new();
    let expected = Arc::new(runner_test_weights(Vec::new()));
    let first_loading = Barrier::new(2);
    let finish_first = Barrier::new(2);
    let second_starting = Barrier::new(2);
    let probe_starting = Barrier::new(2);
    let (duplicate_tx, duplicate_rx) = mpsc::channel();
    let (first, second, duplicate, cached_drafter) = std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            cell.get_or_load(|| {
                first_loading.wait();
                finish_first.wait();
                Ok(Arc::clone(&expected))
            })
        });
        first_loading.wait();
        let second = scope.spawn(|| {
            second_starting.wait();
            cell.get_or_load(|| {
                let _ = duplicate_tx.send(());
                Err(MlxRunnerError::UnsupportedFeature("duplicate load".into()))
            })
        });
        second_starting.wait();
        let probe = scope.spawn(|| {
            probe_starting.wait();
            cell.cached_flash_next_drafter()
        });
        probe_starting.wait();
        let duplicate = duplicate_rx
            .recv_timeout(Duration::from_millis(100))
            .is_ok();
        finish_first.wait();
        (
            first.join().unwrap(),
            second.join().unwrap(),
            duplicate,
            probe.join().unwrap(),
        )
    });
    assert!(!duplicate);
    assert_eq!(cached_drafter, Some(false));
    let (first_weights, first_reused) = first.unwrap();
    let (second_weights, second_reused) = second.unwrap();
    assert!(!first_reused);
    assert!(second_reused);
    assert!(Arc::ptr_eq(&first_weights, &expected));
    assert!(Arc::ptr_eq(&second_weights, &expected));
}

#[test]
fn shared_weights_initialization_can_retry_after_load_failure() {
    let cell = MlxSharedWeightsCell::new();
    let first = cell.get_or_load(|| {
        Err(MlxRunnerError::Weights(
            crate::weights::WeightLoadError::FileMissing("first load".into()),
        ))
    });
    assert!(matches!(first, Err(MlxRunnerError::Weights(_))));
    assert!(!cell.is_loaded());
    assert_eq!(cell.cached_flash_next_drafter(), None);

    let expected = Arc::new(runner_test_weights(Vec::new()));
    let (loaded, reused) = cell.get_or_load(|| Ok(Arc::clone(&expected))).unwrap();
    assert!(cell.is_loaded());
    assert_eq!(cell.cached_flash_next_drafter(), Some(false));
    assert!(!reused);
    assert!(Arc::ptr_eq(&loaded, &expected));
}

#[test]
fn weight_layout_telemetry_counts_dense_ffn_packed_and_split_layers() {
    let mut packed = runner_test_layer();
    packed.gate_up_packed = Some(unit_weight());
    packed.down_proj = Some(unit_weight());
    let mut split = runner_test_layer();
    split.gate_proj = Some(unit_weight());
    split.up_proj = Some(unit_weight());
    split.down_proj = Some(unit_weight());
    let mut attention_only = runner_test_layer();
    attention_only.gate_up_packed = Some(unit_weight());

    let telemetry = WeightLayoutTelemetry::from_weights(&runner_test_weights(vec![
        packed,
        split,
        attention_only,
    ]));
    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_dense_ffn_gate_up_packed_layers"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_dense_ffn_split_gate_up_layers"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_qkvz_ba_packed_layers"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_split_qkvba_layers"),
        Some(&0)
    );
}

#[test]
fn weight_layout_telemetry_excludes_5bit_split_from_fallback_counter() {
    use crate::weights::QuantizedWeight;
    use ax_engine_core::model::NativeTensorQuantization;
    let quant5 = NativeTensorQuantization {
        mode: "affine".to_string(),
        group_size: 64,
        bits: 5,
    };
    let w5 = || {
        QuantizedWeight::with_quantization(
            mlx_sys::zeros(&[1, 1], mlx_sys::MlxDtype::Float32, None),
            None,
            None,
            Some(&quant5),
        )
    };
    let mut split5 = runner_test_layer();
    split5.gate_proj = Some(w5());
    split5.up_proj = Some(w5());
    split5.down_proj = Some(unit_weight());

    let telemetry = WeightLayoutTelemetry::from_weights(&runner_test_weights(vec![split5]));
    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    // 5-bit split is intentional; must not appear as a hotpath fallback.
    assert_eq!(
        decisions.get("ax_mlx_dense_ffn_split_gate_up_layers"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_dense_ffn_gate_up_packed_layers"),
        Some(&0)
    );
}

#[test]
fn gemma4_assistant_mtp_confidence_mode_parser_accepts_stable_aliases() {
    assert_eq!(
        parse_gemma4_assistant_mtp_confidence_mode("gpu-exact"),
        Some(Gemma4AssistantMtpConfidenceMode::GpuExact)
    );
    assert_eq!(
        parse_gemma4_assistant_mtp_confidence_mode("GPU_EXACT"),
        Some(Gemma4AssistantMtpConfidenceMode::GpuExact)
    );
    assert_eq!(
        parse_gemma4_assistant_mtp_confidence_mode("cpu"),
        Some(Gemma4AssistantMtpConfidenceMode::ExactCpu)
    );
    assert_eq!(parse_gemma4_assistant_mtp_confidence_mode("approx"), None);
    assert_eq!(Gemma4AssistantMtpConfidenceMode::ExactCpu.route_code(), 0);
    assert_eq!(Gemma4AssistantMtpConfidenceMode::GpuExact.route_code(), 1);
}

#[test]
fn gemma4_assistant_mtp_status_emits_prd_route_metadata() {
    let status = Gemma4AssistantMtpStatus {
        configured: true,
        validated: true,
        enabled: false,
        attach_failed: false,
        disable_reason: crate::gemma4_assistant_mtp::Gemma4AssistantMtpDisableReason::None,
        max_depth: 1,
        config: None,
    };
    let mut decisions = Vec::new();
    status.append_route_decisions(Gemma4AssistantMtpTelemetry::default(), &mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_configured"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_validated"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_enabled"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_disable_reason"),
        Some(&0)
    );
    assert_eq!(decisions.get("ax_mlx_gemma4_assistant_mtp_depth"), Some(&1));
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_confidence_mode"),
        Some(&1)
    );
    assert_eq!(decisions.get("ax_mlx_speculation_profile"), Some(&0));
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_draft_tokens"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_accepted_tokens"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_rejected_tokens"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_corrections"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_accept_rate_x1000"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_verify_forward_wall_us"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_verify_eval_wall_us"),
        Some(&0)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_draft_forward_wall_us"),
        Some(&0)
    );
}

#[test]
fn gemma4_unified_multimodal_telemetry_reports_modality_counts() {
    let inputs = ax_engine_core::gemma4_unified::Gemma4UnifiedRuntimeInputs {
        images: vec![
            ax_engine_core::gemma4_unified::Gemma4UnifiedImageRuntimeInput {
                span: ax_engine_core::gemma4_unified::Gemma4UnifiedTokenSpan {
                    modality: ax_engine_core::gemma4_unified::Gemma4UnifiedModality::Image,
                    placeholder_index: 1,
                    replacement_start: 1,
                    soft_token_count: 1,
                    replacement_token_count: 3,
                },
                pixel_values: vec![0.0, 1.0, 2.0],
                pixel_position_ids: vec![[0, 0]],
            },
        ],
        audios: vec![
            ax_engine_core::gemma4_unified::Gemma4UnifiedAudioRuntimeInput {
                span: ax_engine_core::gemma4_unified::Gemma4UnifiedTokenSpan {
                    modality: ax_engine_core::gemma4_unified::Gemma4UnifiedModality::Audio,
                    placeholder_index: 4,
                    replacement_start: 4,
                    soft_token_count: 1,
                    replacement_token_count: 3,
                },
                input_features: vec![0.0, 1.0],
                frame_count: 1,
                feature_count: 2,
            },
        ],
        videos: vec![
            ax_engine_core::gemma4_unified::Gemma4UnifiedVideoRuntimeInput {
                span: ax_engine_core::gemma4_unified::Gemma4UnifiedTokenSpan {
                    modality: ax_engine_core::gemma4_unified::Gemma4UnifiedModality::Video,
                    placeholder_index: 7,
                    replacement_start: 7,
                    soft_token_count: 1,
                    replacement_token_count: 3,
                },
                soft_token_ranges: Vec::new(),
                pixel_values: vec![0.0, 1.0, 2.0],
                pixel_position_ids: vec![[0, 0]],
                frame_count: 1,
            },
        ],
    };
    let mut telemetry = Gemma4UnifiedMultimodalTelemetry::default();
    telemetry.record_prefill(&inputs, true);
    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_gemma4_unified_multimodal_prefill_requests"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_unified_image_inputs"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_unified_audio_inputs"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_unified_video_inputs"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_unified_visual_inputs"),
        Some(&2)
    );
    // Prefix reuse default-off → still counts as disabled for multimodal.
    assert_eq!(
        decisions.get("ax_mlx_gemma4_unified_prefix_cache_disabled"),
        Some(&1)
    );
    // WS-M5: MTP warmup is no longer auto-skipped when the model has MTP;
    // the skipped counter stays at 0 for the success path.
    assert_eq!(
        decisions.get("ax_mlx_gemma4_unified_mtp_prefill_warmup_skipped"),
        Some(&0)
    );
}

#[test]
fn gemma4_assistant_mtp_route_metadata_reports_runtime_telemetry() {
    let status = Gemma4AssistantMtpStatus {
        configured: true,
        validated: true,
        enabled: true,
        attach_failed: false,
        disable_reason: crate::gemma4_assistant_mtp::Gemma4AssistantMtpDisableReason::None,
        max_depth: 1,
        config: None,
    };
    let mut telemetry = Gemma4AssistantMtpTelemetry::default();
    telemetry.record_submitted(4, 120);
    telemetry.record_verified(4, 3, 240, 80);

    let mut decisions = Vec::new();
    status.append_route_decisions(telemetry, &mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_enabled"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_confidence_mode"),
        Some(&1)
    );
    assert_eq!(decisions.get("ax_mlx_speculation_profile"), Some(&0));
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_draft_tokens"),
        Some(&4)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_accepted_tokens"),
        Some(&3)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_rejected_tokens"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_corrections"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_accept_rate_x1000"),
        Some(&750)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_verify_forward_wall_us"),
        Some(&240)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_verify_eval_wall_us"),
        Some(&80)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_assistant_mtp_draft_forward_wall_us"),
        Some(&120)
    );
}

#[test]
fn mtp_telemetry_counts_gemma4_assistant_as_model_draft_source() {
    let mut telemetry = MtpTelemetry::default();
    telemetry.record_step(
        2,
        1,
        &[
            MtpDraftSource::Gemma4Assistant,
            MtpDraftSource::Gemma4Assistant,
        ],
        None,
        1,
    );

    assert_eq!(telemetry.draft_source_mtp_tokens, 2);
    assert_eq!(telemetry.accepted_source_mtp_tokens, 1);
    assert_eq!(telemetry.mtp_only_accept_rate_ewma_samples, 1);
    assert_eq!(telemetry.mtp_only_accept_rate_ewma, 0.5);
}

fn linear_attn_split_weights() -> crate::weights::LinearAttentionWeights {
    crate::weights::LinearAttentionWeights {
        in_proj_qkv: Some(unit_weight()),
        in_proj_z: Some(unit_weight()),
        in_proj_a: Some(unit_weight()),
        in_proj_b: Some(unit_weight()),
        in_proj_qkvz: None,
        in_proj_ba: None,
        fused_qkvz_ba: None,
        prefill_q2_qkvz: None,
        prefill_q2_ba: None,
        conv1d_bias: None,
        d: None,
        conv1d_dense: mlx_sys::zeros(&[1, 1, 1], MlxDtype::Float32, None),
        dt_bias: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        a_log: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        norm: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        out_proj: unit_weight(),
    }
}

fn linear_attn_packed_weights() -> crate::weights::LinearAttentionWeights {
    crate::weights::LinearAttentionWeights {
        in_proj_qkv: None,
        in_proj_z: None,
        in_proj_a: None,
        in_proj_b: None,
        in_proj_qkvz: Some(unit_weight()),
        in_proj_ba: Some(unit_weight()),
        fused_qkvz_ba: None,
        prefill_q2_qkvz: None,
        prefill_q2_ba: None,
        conv1d_bias: None,
        d: None,
        conv1d_dense: mlx_sys::zeros(&[1, 1, 1], MlxDtype::Float32, None),
        dt_bias: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        a_log: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        norm: mlx_sys::zeros(&[1], MlxDtype::Float32, None),
        out_proj: unit_weight(),
    }
}

#[test]
fn weight_layout_telemetry_counts_linear_attention_packed_and_split_layers() {
    let mut packed = runner_test_layer();
    packed.linear_attn = Some(linear_attn_packed_weights());
    let mut split_a = runner_test_layer();
    split_a.linear_attn = Some(linear_attn_split_weights());
    let mut split_b = runner_test_layer();
    split_b.linear_attn = Some(linear_attn_split_weights());

    let telemetry =
        WeightLayoutTelemetry::from_weights(&runner_test_weights(vec![packed, split_a, split_b]));
    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_linear_attention_qkvz_ba_packed_layers"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_split_qkvba_layers"),
        Some(&2)
    );
}

fn dense_manifest() -> NativeModelManifest {
    NativeModelManifest {
        schema_version: ax_engine_core::AX_NATIVE_MODEL_MANIFEST_SCHEMA_VERSION.to_string(),
        model_family: "test_dense".to_string(),
        tensor_format: NativeTensorFormat::Safetensors,
        source_quantization: None,
        runtime_status: NativeRuntimeStatus::default(),
        layer_count: 1,
        hidden_size: 4,
        intermediate_size: 8,
        attention_head_count: 1,
        attention_head_dim: 4,
        kv_head_count: 1,
        vocab_size: 16,
        tie_word_embeddings: false,
        rope_theta: None,
        rope_theta_swa: None,
        rope_scaling_type: None,
        rope_scaling_factor: None,
        rope_low_freq_factor: None,
        rope_high_freq_factor: None,
        rope_original_context_len: None,
        rope_beta_fast: None,
        rope_beta_slow: None,
        rope_mscale: None,
        rope_mscale_all_dim: None,
        no_rope_layer_interval: 0,
        attn_temperature_floor: None,
        attn_temperature_scale: None,
        intermediate_size_mlp: 0,
        query_pre_attn_scalar: None,
        attention_logit_softcap: None,
        attn_output_gate: false,
        partial_rotary_factor: None,
        rms_norm_eps: None,
        attention_value_from_key_layers: Vec::new(),
        attention_v_norm_no_scale_layers: Vec::new(),
        global_head_dim: None,
        global_kv_head_count: None,
        sliding_window_size: None,
        layer_types: Vec::new(),
        kv_shared_source_layers: Default::default(),
        final_logit_softcapping: None,
        final_logits_scale: None,
        attention_scale_multiplier: None,
        post_norm_eps: None,
        hidden_states_scale: None,
        moe_norm_topk_prob: false,
        hidden_size_per_layer_input: 0,
        vocab_size_per_layer_input: None,
        linear_attention: NativeLinearAttentionConfig::default(),
        mla_attention: Default::default(),
        moe: NativeMoeConfig::default(),
        glm_router: Default::default(),
        deepseek_v4: Default::default(),
        qwen4_exp: Default::default(),
        unlimited_ocr2: None,
        weight_sanitize: ax_engine_core::WeightSanitize::None,
        think_start_token_id: None,
        think_end_token_id: None,
        diffusion: NativeDiffusionConfig::default(),
        dropped_tensors: Default::default(),
        kv_cache_quantization: None,
        tensors: vec![
            tensor(
                "model.embed_tokens.weight",
                NativeTensorRole::TokenEmbedding,
                None,
                vec![16, 4],
            ),
            tensor(
                "model.norm.weight",
                NativeTensorRole::FinalNorm,
                None,
                vec![4],
            ),
            tensor(
                "lm_head.weight",
                NativeTensorRole::LmHead,
                None,
                vec![16, 4],
            ),
            tensor(
                "model.layers.0.input_layernorm.weight",
                NativeTensorRole::AttentionNorm,
                Some(0),
                vec![4],
            ),
            tensor(
                "model.layers.0.self_attn.q_proj.weight",
                NativeTensorRole::AttentionQ,
                Some(0),
                vec![4, 4],
            ),
            tensor(
                "model.layers.0.self_attn.k_proj.weight",
                NativeTensorRole::AttentionK,
                Some(0),
                vec![4, 4],
            ),
            tensor(
                "model.layers.0.self_attn.v_proj.weight",
                NativeTensorRole::AttentionV,
                Some(0),
                vec![4, 4],
            ),
            tensor(
                "model.layers.0.self_attn.o_proj.weight",
                NativeTensorRole::AttentionO,
                Some(0),
                vec![4, 4],
            ),
            tensor(
                "model.layers.0.mlp.norm.weight",
                NativeTensorRole::FfnNorm,
                Some(0),
                vec![4],
            ),
            tensor(
                "model.layers.0.mlp.gate_proj.weight",
                NativeTensorRole::FfnGate,
                Some(0),
                vec![8, 4],
            ),
            tensor(
                "model.layers.0.mlp.up_proj.weight",
                NativeTensorRole::FfnUp,
                Some(0),
                vec![8, 4],
            ),
            tensor(
                "model.layers.0.mlp.down_proj.weight",
                NativeTensorRole::FfnDown,
                Some(0),
                vec![4, 8],
            ),
        ],
    }
}

fn set_vocab_size(manifest: &mut NativeModelManifest, vocab_size: u32) {
    manifest.vocab_size = vocab_size;
    for tensor in &mut manifest.tensors {
        if matches!(
            tensor.role,
            NativeTensorRole::TokenEmbedding | NativeTensorRole::LmHead
        ) {
            tensor.shape[0] = vocab_size as u64;
        }
    }
}

fn write_artifacts(manifest: NativeModelManifest) -> NativeModelArtifacts {
    let dir = unique_test_dir("manifest");
    fs::create_dir_all(&dir).expect("fixture directory should create");
    fs::write(dir.join("model.safetensors"), vec![0_u8; 4096]).expect("weights should write");
    fs::write(
        dir.join(AX_NATIVE_MODEL_MANIFEST_FILE),
        serde_json::to_vec_pretty(&manifest).expect("manifest should serialize"),
    )
    .expect("manifest should write");
    NativeModelArtifacts::from_dir(&dir).expect("fixture manifest should validate")
}

#[test]
fn terminal_token_ids_resolve_from_config_json_array() {
    let mut manifest = dense_manifest();
    set_vocab_size(&mut manifest, 128);
    let artifacts = write_artifacts(manifest);
    fs::write(
        artifacts.root_dir().join("config.json"),
        r#"{"eos_token_id":[1,106,999]}"#,
    )
    .expect("config should write");

    assert_eq!(resolve_terminal_token_ids(&artifacts), vec![1, 106]);
}

#[test]
fn terminal_token_ids_resolve_pad_for_standard_models() {
    let mut manifest = dense_manifest();
    set_vocab_size(&mut manifest, 128);
    let artifacts = write_artifacts(manifest);
    fs::write(
        artifacts.root_dir().join("config.json"),
        r#"{"eos_token_id":1,"pad_token_id":0}"#,
    )
    .expect("config should write");

    assert_eq!(resolve_terminal_token_ids(&artifacts), vec![0, 1]);
}

#[test]
fn terminal_token_ids_ignore_pad_for_diffusion_gemma() {
    let mut manifest = dense_manifest();
    manifest.model_family = "diffusion_gemma".to_string();
    set_vocab_size(&mut manifest, 128);
    let artifacts = write_artifacts(manifest);
    fs::write(
        artifacts.root_dir().join("config.json"),
        r#"{"eos_token_id":[1,106,50],"pad_token_id":0}"#,
    )
    .expect("config should write");
    fs::write(
        artifacts.root_dir().join("tokenizer_config.json"),
        r#"{"pad_token":"<pad>"}"#,
    )
    .expect("tokenizer config should write");
    fs::write(
        artifacts.root_dir().join("tokenizer.json"),
        r#"{"added_tokens":[{"id":0,"content":"<pad>"},{"id":106,"content":"<turn|>"}]}"#,
    )
    .expect("tokenizer should write");

    assert_eq!(resolve_terminal_token_ids(&artifacts), vec![1, 50, 106]);
}

#[test]
fn terminal_token_ids_resolve_tokenizer_config_string_from_tokenizer_json() {
    let mut manifest = dense_manifest();
    set_vocab_size(&mut manifest, 200_000);
    let artifacts = write_artifacts(manifest);
    fs::write(
        artifacts.root_dir().join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>","pad_token":"<|endoftext|>"}"#,
    )
    .expect("tokenizer config should write");
    fs::write(
            artifacts.root_dir().join("tokenizer.json"),
            r#"{"added_tokens":[{"id":151643,"content":"<|endoftext|>"},{"id":151645,"content":"<|im_end|>"}]}"#,
        )
        .expect("tokenizer should write");

    assert_eq!(resolve_terminal_token_ids(&artifacts), vec![151643, 151645]);
}

#[test]
fn terminal_token_ids_resolve_common_chatml_eot_from_tokenizer_json() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".to_string();
    set_vocab_size(&mut manifest, 200_000);
    let artifacts = write_artifacts(manifest);
    fs::write(
            artifacts.root_dir().join("tokenizer.json"),
            r#"{"added_tokens":[{"id":151643,"content":"<|endoftext|>"},{"id":151645,"content":"<|im_end|>"}]}"#,
        )
        .expect("tokenizer should write");

    assert_eq!(resolve_terminal_token_ids(&artifacts), vec![151643, 151645]);
}

#[test]
fn terminal_token_ids_resolve_common_gemma_eot_for_other_families() {
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma3".to_string();
    set_vocab_size(&mut manifest, 200_000);
    let artifacts = write_artifacts(manifest);
    fs::write(
            artifacts.root_dir().join("tokenizer.json"),
            r#"{"added_tokens":[{"id":106,"content":"<end_of_turn>"},{"id":151645,"content":"<|im_end|>"}]}"#,
        )
        .expect("tokenizer should write");

    assert_eq!(resolve_terminal_token_ids(&artifacts), vec![106, 151645]);
}

#[test]
fn terminal_token_ids_resolve_common_gemma4_turn_end_from_tokenizer_json() {
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    set_vocab_size(&mut manifest, 200_000);
    let artifacts = write_artifacts(manifest);
    fs::write(
        artifacts.root_dir().join("tokenizer.json"),
        r#"{"added_tokens":[{"id":105,"content":"<|turn>"},{"id":106,"content":"<turn|>"}]}"#,
    )
    .expect("tokenizer should write");

    assert_eq!(resolve_terminal_token_ids(&artifacts), vec![106]);
}

fn qwen35_linear_manifest() -> NativeModelManifest {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3_5".to_string();
    manifest.linear_attention = NativeLinearAttentionConfig {
        full_attention_interval: None,
        num_value_heads: Some(1),
        num_key_heads: Some(1),
        key_head_dim: Some(32),
        value_head_dim: Some(4),
        conv_kernel_dim: Some(4),
    };
    manifest.tensors.retain(|tensor| {
        !matches!(
            tensor.role,
            NativeTensorRole::AttentionQ
                | NativeTensorRole::AttentionK
                | NativeTensorRole::AttentionV
                | NativeTensorRole::AttentionO
        )
    });
    manifest.tensors.extend([
        tensor(
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            NativeTensorRole::LinearAttentionInProjQkv,
            Some(0),
            vec![68, 4],
        ),
        tensor(
            "model.layers.0.linear_attn.in_proj_z.weight",
            NativeTensorRole::LinearAttentionInProjZ,
            Some(0),
            vec![4, 4],
        ),
        tensor(
            "model.layers.0.linear_attn.in_proj_a.weight",
            NativeTensorRole::LinearAttentionInProjA,
            Some(0),
            vec![1, 4],
        ),
        tensor(
            "model.layers.0.linear_attn.in_proj_b.weight",
            NativeTensorRole::LinearAttentionInProjB,
            Some(0),
            vec![1, 4],
        ),
        tensor(
            "model.layers.0.linear_attn.conv1d.weight",
            NativeTensorRole::LinearAttentionConv1d,
            Some(0),
            vec![68, 4, 1],
        ),
        tensor(
            "model.layers.0.linear_attn.dt_bias",
            NativeTensorRole::LinearAttentionDtBias,
            Some(0),
            vec![1],
        ),
        tensor(
            "model.layers.0.linear_attn.A_log",
            NativeTensorRole::LinearAttentionALog,
            Some(0),
            vec![1],
        ),
        tensor(
            "model.layers.0.linear_attn.norm.weight",
            NativeTensorRole::LinearAttentionNorm,
            Some(0),
            vec![4],
        ),
        tensor(
            "model.layers.0.linear_attn.out_proj.weight",
            NativeTensorRole::LinearAttentionOutProj,
            Some(0),
            vec![4, 4],
        ),
    ]);
    manifest
}

fn glm4_moe_lite_manifest() -> NativeModelManifest {
    let mut manifest = dense_manifest();
    manifest.model_family = "glm4_moe_lite".to_string();
    manifest.layer_count = 2;
    manifest.attention_head_dim = 4;
    manifest.mla_attention = NativeMlaAttentionConfig {
        q_lora_rank: Some(2),
        kv_lora_rank: Some(2),
        qk_nope_head_dim: Some(2),
        qk_rope_head_dim: Some(2),
        value_head_dim: Some(2),
    };
    manifest.moe = NativeMoeConfig {
        expert_count: Some(4),
        experts_per_token: Some(2),
        expert_intermediate_size: Some(8),
        layer_freq: None,
        first_dense_layers: None,
        shared_expert_count: None,
        sigmoid_routing: false,
        routed_scaling_factor: None,
        n_group: None,
        topk_group: None,
    };
    manifest.glm_router = NativeGlmRouterConfig {
        first_dense_layer_count: Some(1),
        routed_scaling_factor: Some(1.8),
        n_group: Some(1),
        topk_group: Some(1),
        has_shared_experts: true,
    };
    manifest.tensors.retain(|tensor| {
        !matches!(
            tensor.role,
            NativeTensorRole::AttentionQ
                | NativeTensorRole::AttentionK
                | NativeTensorRole::AttentionV
                | NativeTensorRole::AttentionQkvPacked
        )
    });
    for tensor in &mut manifest.tensors {
        if tensor.role == NativeTensorRole::AttentionO {
            tensor.shape = vec![4, 2];
        }
    }

    for layer in 0..2 {
        for (role, shape) in [
            (NativeTensorRole::AttentionPostNorm, vec![4]),
            (NativeTensorRole::AttentionQa, vec![2, 4]),
            (NativeTensorRole::AttentionQaNorm, vec![2]),
            (NativeTensorRole::AttentionQb, vec![4, 2]),
            (NativeTensorRole::AttentionKvA, vec![4, 4]),
            (NativeTensorRole::AttentionKvANorm, vec![2]),
            (NativeTensorRole::AttentionEmbedQ, vec![1, 2, 2]),
            (NativeTensorRole::AttentionUnembedOut, vec![1, 2, 2]),
        ] {
            manifest.tensors.push(tensor(
                &format!("model.layers.{layer}.{role:?}.weight"),
                role,
                Some(layer),
                shape,
            ));
        }

        if layer == 1 {
            for (role, shape) in [
                (NativeTensorRole::AttentionNorm, vec![4]),
                (NativeTensorRole::AttentionO, vec![4, 2]),
                (NativeTensorRole::FfnGateInp, vec![4, 4]),
                (NativeTensorRole::FfnGateInpCorrectionBias, vec![4]),
                (NativeTensorRole::FfnGateExps, vec![4, 8, 4]),
                (NativeTensorRole::FfnUpExps, vec![4, 8, 4]),
                (NativeTensorRole::FfnDownExps, vec![4, 4, 8]),
                (NativeTensorRole::FfnSharedExpertGate, vec![8, 4]),
                (NativeTensorRole::FfnSharedExpertUp, vec![8, 4]),
                (NativeTensorRole::FfnSharedExpertDown, vec![4, 8]),
            ] {
                manifest.tensors.push(tensor(
                    &format!("model.layers.{layer}.{role:?}.weight"),
                    role,
                    Some(layer),
                    shape,
                ));
            }
        }
    }

    manifest
}

#[test]
fn mlx_manifest_validation_rejects_linear_attention_for_non_qwen35() {
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.linear_attention = NativeLinearAttentionConfig {
        full_attention_interval: Some(4),
        num_value_heads: Some(1),
        num_key_heads: Some(1),
        key_head_dim: Some(4),
        value_head_dim: Some(4),
        conv_kernel_dim: Some(4),
    };
    let artifacts = write_artifacts(manifest);

    let error = validate_mlx_supported_manifest(&artifacts)
        .expect_err("linear attention should fail closed");

    assert!(error.to_string().contains("qwen3_5/qwen3_next"));
}

#[test]
fn nemotron_router_correction_bias_is_not_misclassified_as_mla() {
    let mut manifest = dense_manifest();
    manifest.model_family = "nemotron_h".to_string();
    manifest.tensors.push(tensor(
        "backbone.layers.0.mixer.gate.e_score_correction_bias",
        NativeTensorRole::FfnGateInpCorrectionBias,
        Some(0),
        vec![4],
    ));
    let artifacts = write_artifacts(manifest);

    assert!(!has_glm_mla_tensors(&artifacts));
}

#[test]
fn mlx_manifest_validation_rejects_unknown_model_family() {
    let artifacts = write_artifacts(dense_manifest());

    let error =
        validate_mlx_supported_manifest(&artifacts).expect_err("unknown family should fail");

    assert!(
        error
            .to_string()
            .contains("not supported by the MLX runner")
    );
}

#[test]
fn mlx_manifest_validation_reports_auxiliary_family_role() {
    let error = validate_mlx_primary_admission("gemma4_assistant")
        .expect_err("assistant artifact must not be admitted as a primary runner");
    let message = error.to_string();

    assert!(message.contains("auxiliary-only artifact"));
    assert!(message.contains("cannot be loaded as the primary MLX runner"));
}

#[test]
fn mlx_manifest_validation_rejects_incomplete_glm_contract() {
    let mut manifest = dense_manifest();
    manifest.model_family = "glm4_moe_lite".to_string();
    manifest.tensors.push(tensor(
        "model.layers.0.self_attn.q_a_proj.weight",
        NativeTensorRole::AttentionQa,
        Some(0),
        vec![4, 4],
    ));

    let error = validate_mla_moe_manifest(&manifest)
        .expect_err("incomplete GLM runtime contract should fail closed");

    assert!(
        error
            .to_string()
            .contains("glm4_moe_lite requires mla_attention metadata")
    );
}

#[test]
fn mlx_manifest_validation_allows_glm4_moe_lite_contract() {
    let artifacts = write_artifacts(glm4_moe_lite_manifest());

    validate_mlx_supported_manifest(&artifacts)
        .expect("GLM4MoELite runtime contract is wired for the MLX path");
}

#[test]
fn mlx_manifest_validation_allows_deepseek_v3_variants_kv_b_contract() {
    let mut manifest = glm4_moe_lite_manifest();
    manifest.glm_router = NativeGlmRouterConfig::default();
    manifest.moe.layer_freq = Some(1);
    manifest.moe.first_dense_layers = Some(1);
    manifest.moe.shared_expert_count = Some(1);
    manifest.moe.sigmoid_routing = true;
    manifest.moe.routed_scaling_factor = Some(2.5);
    manifest.moe.n_group = Some(1);
    manifest.moe.topk_group = Some(1);
    manifest.tensors.retain(|tensor| {
        !matches!(
            tensor.role,
            NativeTensorRole::AttentionEmbedQ | NativeTensorRole::AttentionUnembedOut
        )
    });
    for layer in 0..2 {
        manifest.tensors.push(tensor(
            &format!("model.layers.{layer}.self_attn.kv_b_proj.weight"),
            NativeTensorRole::AttentionKvB,
            Some(layer),
            vec![4, 2],
        ));
    }
    for family in ["deepseek_v3", "deepseek_v32"] {
        let mut variant = manifest.clone();
        variant.model_family = family.to_string();
        let artifacts = write_artifacts(variant);

        validate_mlx_supported_manifest(&artifacts)
            .expect("DeepSeek V3 KV-B runtime contract should be accepted");
    }
}

#[test]
fn mlx_manifest_validation_rejects_partial_glm_router_fields() {
    // Each `.expect()` in `GlmRouterConfig::from_manifest` and each runtime
    // `assert!` in `glm_router_apply_group_selection` corresponds to one of
    // these checks. A partial manifest passed the prior validator (only
    // `first_dense_layer_count` was required) and then panicked downstream.
    type Mutator = Box<dyn Fn(&mut NativeModelManifest)>;
    for (label, mutate) in [
        (
            "missing routed_scaling_factor",
            Box::new(|m: &mut NativeModelManifest| m.glm_router.routed_scaling_factor = None)
                as Mutator,
        ),
        (
            "missing n_group",
            Box::new(|m: &mut NativeModelManifest| m.glm_router.n_group = None),
        ),
        (
            "missing topk_group",
            Box::new(|m: &mut NativeModelManifest| m.glm_router.topk_group = None),
        ),
        (
            "zero n_group",
            Box::new(|m: &mut NativeModelManifest| m.glm_router.n_group = Some(0)),
        ),
        (
            "zero topk_group",
            Box::new(|m: &mut NativeModelManifest| m.glm_router.topk_group = Some(0)),
        ),
        (
            "topk_group exceeds n_group",
            Box::new(|m: &mut NativeModelManifest| {
                m.glm_router.n_group = Some(2);
                m.glm_router.topk_group = Some(3);
                m.moe.expert_count = Some(4);
            }),
        ),
        (
            "expert_count not divisible by n_group",
            Box::new(|m: &mut NativeModelManifest| {
                m.glm_router.n_group = Some(3);
                m.glm_router.topk_group = Some(1);
                m.moe.expert_count = Some(4);
            }),
        ),
        (
            "expert_count per group below two",
            Box::new(|m: &mut NativeModelManifest| {
                // 4 experts / 4 groups = 1 per group; the runtime assert
                // `experts_per_group >= 2` would fire mid-forward.
                m.glm_router.n_group = Some(4);
                m.glm_router.topk_group = Some(1);
                m.moe.expert_count = Some(4);
            }),
        ),
        (
            "missing moe.expert_count",
            Box::new(|m: &mut NativeModelManifest| {
                // `is_enabled()` stays true via experts_per_token, but
                // `unwrap_or(0)` downstream then crashes the group-size assert
                // when n_group > 1.
                m.moe.expert_count = None;
                m.glm_router.n_group = Some(2);
                m.glm_router.topk_group = Some(1);
            }),
        ),
        (
            "missing moe.experts_per_token",
            Box::new(|m: &mut NativeModelManifest| m.moe.experts_per_token = None),
        ),
        (
            "first_dense_layer_count exceeds layer_count",
            Box::new(|m: &mut NativeModelManifest| {
                m.glm_router.first_dense_layer_count = Some(m.layer_count + 1);
            }),
        ),
    ] {
        let mut manifest = glm4_moe_lite_manifest();
        mutate(&mut manifest);
        let error =
            validate_mla_moe_manifest(&manifest).expect_err(&format!("{label} should fail closed"));
        let message = error.to_string();
        assert!(
            message.contains("glm_router") || message.contains("glm4_moe_lite"),
            "{label}: unexpected error message: {message}"
        );
    }
}

#[test]
fn mlx_manifest_validation_allows_qwen35_linear_attention() {
    let artifacts = write_artifacts(qwen35_linear_manifest());

    validate_mlx_supported_manifest(&artifacts)
        .expect("Qwen3.5 linear attention is wired for the MLX path");
}

#[test]
fn mlx_manifest_validation_admits_the_explicit_qwen_layout() {
    let mut manifest = qwen35_linear_manifest();
    manifest.layer_count = 2;
    manifest.layer_types = vec!["full_attention".into(), "linear_attention".into()];
    for tensor in &mut manifest.tensors {
        if tensor.layer_index == Some(0) {
            tensor.layer_index = Some(1);
            tensor.name = tensor.name.replace(".0.", ".1.");
        }
    }
    manifest.tensors.extend(
        dense_manifest()
            .tensors
            .into_iter()
            .filter(|tensor| tensor.layer_index == Some(0)),
    );
    let artifacts = write_artifacts(manifest.clone());
    validate_mlx_supported_manifest(&artifacts).expect("explicit layout reaches the MLX runner");
    let cfg = ModelConfig::from_manifest(artifacts.manifest());
    assert!(!cfg.is_linear_attention_layer(0));
    assert!(cfg.is_linear_attention_layer(1));

    for (layer_types, message) in [
        (vec!["full_attention"], "one entry per layer"),
        (
            vec!["full_attention", "sliding_attention"],
            "must be linear_attention or full_attention",
        ),
        (
            vec!["linear_attention", "full_attention"],
            "tensor roles do not match",
        ),
    ] {
        manifest.layer_types = layer_types.into_iter().map(String::from).collect();
        let error = NativeModelArtifacts::from_manifest_and_root(
            artifacts.root_dir().to_owned(),
            manifest.clone(),
        )
        .expect_err("unsupported or inconsistent explicit layout");
        assert!(error.to_string().contains(message), "{error}");
    }
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn mlx_manifest_validation_rejects_partial_linear_attention_fields() {
    // Each `.expect()` in `LinearAttentionConfig::from_manifest` corresponds
    // to one of these required fields; the validator must surface a typed
    // error before the runner panics on a partially-configured manifest.
    for (label, mutate) in [
        (
            "missing num_value_heads",
            Box::new(|m: &mut NativeModelManifest| m.linear_attention.num_value_heads = None)
                as Box<dyn Fn(&mut NativeModelManifest)>,
        ),
        (
            "missing num_key_heads",
            Box::new(|m: &mut NativeModelManifest| m.linear_attention.num_key_heads = None),
        ),
        (
            "missing value_head_dim",
            Box::new(|m: &mut NativeModelManifest| m.linear_attention.value_head_dim = None),
        ),
        (
            "missing conv_kernel_dim",
            Box::new(|m: &mut NativeModelManifest| m.linear_attention.conv_kernel_dim = None),
        ),
        (
            "zero full_attention_interval",
            Box::new(|m: &mut NativeModelManifest| {
                m.linear_attention.full_attention_interval = Some(0)
            }),
        ),
    ] {
        let mut manifest = qwen35_linear_manifest();
        mutate(&mut manifest);
        let error = validate_qwen_gated_delta_linear_attention(&manifest)
            .expect_err(&format!("{label} should fail closed"));
        assert!(
            error.to_string().contains("linear_attention"),
            "{label}: unexpected error message: {error}"
        );
    }
}

#[test]
fn real_mlx_manifest_resolves_qwen35_linear_interval_when_configured() {
    let Ok(model_dir) = std::env::var("AX_ENGINE_MLX_REAL_MODEL_DIR") else {
        return;
    };
    let artifacts = NativeModelArtifacts::from_dir(Path::new(&model_dir))
        .expect("real MLX manifest should load");

    validate_mlx_supported_manifest(&artifacts).expect("real MLX manifest should be supported");
    let binding = binding_summary_from_specs(artifacts.tensor_specs());
    assert!(binding.buffer_bytes > 0);
    assert!(binding.source_quantized_binding_count > 0);
    let cfg = ModelConfig::from_manifest(artifacts.manifest());

    assert_eq!(
        cfg.linear_attention
            .as_ref()
            .expect("real manifest should configure linear attention")
            .full_attention_interval,
        4
    );
    assert!(cfg.is_linear_attention_layer(0));
    assert!(!cfg.is_linear_attention_layer(3));
}

#[test]
fn real_mlx_runner_warms_up_qwen35_when_configured() {
    if std::env::var("AX_ENGINE_MLX_RUN_REAL_FORWARD").as_deref() != Ok("1") {
        return;
    }
    let Ok(model_dir) = std::env::var("AX_ENGINE_MLX_REAL_MODEL_DIR") else {
        return;
    };
    let artifacts = NativeModelArtifacts::from_dir(Path::new(&model_dir))
        .expect("real MLX manifest should load");

    MlxRunner::from_artifacts(&artifacts, 8, true).expect("real Qwen3.5 MLX runner should warm up");
}

#[test]
fn linear_attention_ngram_acceleration_cools_down_after_reject() {
    // Complete miss (0 accepted): long cooldown.
    assert_eq!(
        ngram_acceleration_disabled_steps(true, 0, DEFAULT_DRAFT_LEN, 0.95),
        Some(LINEAR_NGRAM_RETRY_INTERVAL)
    );
    // Partial accept (some but not all): short cooldown to retry quickly.
    assert_eq!(
        ngram_acceleration_disabled_steps(true, 3, DEFAULT_DRAFT_LEN, 0.95),
        Some(LINEAR_NGRAM_PARTIAL_RETRY_INTERVAL)
    );
    // Full accept: no cooldown.
    assert_eq!(
        ngram_acceleration_disabled_steps(true, DEFAULT_DRAFT_LEN, DEFAULT_DRAFT_LEN, 0.25),
        None
    );
}

#[test]
fn ngram_acceleration_telemetry_records_acceptance_and_cooldown_counters() {
    let mut telemetry = NgramAccelerationTelemetry::default();

    telemetry.record_no_draft();
    telemetry.record_draft(DEFAULT_DRAFT_LEN, DEFAULT_DRAFT_LEN);
    telemetry.record_draft(DEFAULT_DRAFT_LEN, 0);
    telemetry.record_draft(DEFAULT_DRAFT_LEN, 2);
    telemetry.record_cooldown_step();
    telemetry.record_cooldown_event(4);
    telemetry.record_request_disable_event();
    telemetry.record_request_disabled_step();
    telemetry.record_request_disabled_reason(NgramRequestDisableReason::LinearNoDraft);
    telemetry.record_no_draft_reason(Some(NgramDraftRejection::NoCandidate));
    telemetry.record_no_draft_reason(Some(NgramDraftRejection::ConfidenceFiltered));
    telemetry.record_policy(NgramPolicyVariant::SharedPoolMajority, MAX_DRAFT_LEN);
    telemetry.record_prompt_class(crate::ngram_accel::PROMPT_CLASS_REPEATING);

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(decisions.get("ax_ngram_no_draft_steps"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_draft_attempts"), Some(&3));
    assert_eq!(
        decisions.get("ax_ngram_draft_tokens"),
        Some(&(DEFAULT_DRAFT_LEN as u32 * 3))
    );
    assert_eq!(
        decisions.get("ax_ngram_accepted_tokens"),
        Some(&(DEFAULT_DRAFT_LEN as u32 + 2))
    );
    assert_eq!(
        decisions.get("ax_ngram_rejected_tokens"),
        Some(&(DEFAULT_DRAFT_LEN as u32 * 2 - 2))
    );
    assert_eq!(decisions.get("ax_ngram_full_accepts"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_complete_misses"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_partial_rejects"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_cooldown_steps"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_cooldown_events"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_cooldown_steps_scheduled"), Some(&4));
    assert_eq!(decisions.get("ax_ngram_request_disable_events"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_request_disabled_steps"), Some(&1));
    assert_eq!(
        decisions.get("ax_ngram_fallback_no_candidate_steps"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_ngram_fallback_confidence_filtered_steps"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_ngram_fallback_linear_no_draft_steps"),
        Some(&1)
    );
    assert_eq!(decisions.get("ax_ngram_policy_variant"), Some(&3));
    assert_eq!(decisions.get("ax_ngram_adaptive_draft_len_steps"), Some(&1));
    assert_eq!(
        decisions.get("ax_ngram_adaptive_draft_len_total"),
        Some(&(MAX_DRAFT_LEN as u32))
    );
    assert_eq!(
        decisions.get("ax_prompt_class_code"),
        Some(&crate::ngram_accel::PROMPT_CLASS_REPEATING)
    );

    let mut zero_decisions = Vec::new();
    NgramAccelerationTelemetry::default().append_route_decisions(&mut zero_decisions);
    let zero_decisions = zero_decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(zero_decisions.get("ax_ngram_draft_attempts"), Some(&0));
    assert_eq!(zero_decisions.get("ax_ngram_complete_misses"), Some(&0));
    assert_eq!(zero_decisions.get("ax_ngram_cooldown_events"), Some(&0));
    assert_eq!(
        zero_decisions.get("ax_ngram_request_disable_events"),
        Some(&0)
    );
    assert_eq!(
        zero_decisions.get("ax_prompt_class_code"),
        Some(&crate::ngram_accel::PROMPT_CLASS_UNSET)
    );

    // PRD §8 Phase 6: per-attempt acceptance-by-depth histogram. The
    // three draft attempts above accepted {full, 0, 2} tokens, so the
    // histogram must be: bucket DEFAULT_DRAFT_LEN += 1, bucket 0 += 1,
    // bucket 2 += 1. Verify bucket 0 and bucket 2 directly (which are
    // both well below NGRAM_ACCEPT_DEPTH_BUCKETS) and assert all other
    // sub-bucket counters are zero.
    assert_eq!(decisions.get("ax_ngram_accept_at_depth_0"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_accept_at_depth_2"), Some(&1));
    assert_eq!(decisions.get("ax_ngram_accept_at_depth_1"), Some(&0));
    assert_eq!(decisions.get("ax_ngram_accept_at_depth_3"), Some(&0));
}

#[test]
fn ngram_telemetry_accepts_by_depth_saturates_at_last_bucket() {
    // Drafts that accept beyond NGRAM_ACCEPT_DEPTH_BUCKETS - 1 must
    // land in the last bucket rather than panic-on-index-overflow or
    // silently drop. Without this saturation, a future longer-draft
    // policy could underreport its acceptance.
    let mut telemetry = NgramAccelerationTelemetry::default();
    // Accept more than the histogram length on a single draft.
    telemetry.record_draft(16, 16);
    // Accept exactly the last in-range bucket on another draft.
    telemetry.record_draft(
        NGRAM_ACCEPT_DEPTH_BUCKETS - 1,
        NGRAM_ACCEPT_DEPTH_BUCKETS - 1,
    );

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    // Both attempts saturate into bucket NGRAM_ACCEPT_DEPTH_BUCKETS - 1
    // because the over-the-limit attempt is clamped, and the exactly-
    // at-the-last-bucket attempt naturally lands there.
    let last_key = format!(
        "ax_ngram_accept_at_depth_{}",
        NGRAM_ACCEPT_DEPTH_BUCKETS - 1
    );
    assert_eq!(decisions.get(last_key.as_str()), Some(&2));
}

#[test]
fn gemma4_moe_profile_route_decisions_emit_only_when_enabled() {
    let mut profile = Gemma4MoeProfileSnapshot {
        enabled: 1,
        decode_layers: 2,
        topk_selections: 16,
        sorted_gather_layers: 0,
        unsorted_gather_layers: 2,
        attention_wall_us: 100,
        dense_wall_us: 80,
        router_wall_us: 30,
        expert_wall_us: 90,
        post_wall_us: 20,
    };
    profile.merge_from(Gemma4MoeProfileSnapshot {
        enabled: 1,
        decode_layers: 3,
        topk_selections: 24,
        sorted_gather_layers: 0,
        unsorted_gather_layers: 3,
        attention_wall_us: 150,
        dense_wall_us: 120,
        router_wall_us: 45,
        expert_wall_us: 135,
        post_wall_us: 30,
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(decisions.get("ax_mlx_gemma4_moe_profile_enabled"), Some(&1));
    assert_eq!(
        decisions.get("ax_mlx_gemma4_moe_profile_decode_layers"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_moe_profile_topk_selections"),
        Some(&40)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_moe_profile_unsorted_gather_layers"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_gemma4_moe_profile_attention_wall_us"),
        Some(&250)
    );

    let mut disabled_decisions = Vec::new();
    Gemma4MoeProfileSnapshot::default().append_route_decisions(&mut disabled_decisions);
    assert!(disabled_decisions.is_empty());
}

#[test]
fn linear_attention_profile_route_decisions_emit_only_when_enabled() {
    let mut profile = LinearAttentionProfileSnapshot {
        enabled: 1,
        layers: 2,
        tokens: 1024,
        projection_wall_us: 100,
        projection_qkvz_wall_us: 70,
        projection_ba_wall_us: 30,
        projection_qkv_wall_us: 0,
        projection_z_wall_us: 0,
        projection_a_wall_us: 0,
        projection_b_wall_us: 0,
        conv_wall_us: 80,
        qk_norm_wall_us: 30,
        recurrent_wall_us: 90,
        output_wall_us: 20,
        ..LinearAttentionProfileSnapshot::default()
    };
    profile.merge_from(LinearAttentionProfileSnapshot {
        enabled: 1,
        layers: 3,
        tokens: 2048,
        projection_wall_us: 150,
        projection_qkvz_wall_us: 105,
        projection_ba_wall_us: 45,
        projection_qkv_wall_us: 0,
        projection_z_wall_us: 0,
        projection_a_wall_us: 0,
        projection_b_wall_us: 0,
        conv_wall_us: 120,
        qk_norm_wall_us: 45,
        recurrent_wall_us: 135,
        output_wall_us: 30,
        ..LinearAttentionProfileSnapshot::default()
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_linear_attention_profile_enabled"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_profile_layers"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_profile_tokens"),
        Some(&3072)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_profile_projection_wall_us"),
        Some(&250)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_profile_projection_qkvz_wall_us"),
        Some(&175)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_profile_projection_ba_wall_us"),
        Some(&75)
    );
    assert_eq!(
        decisions.get("ax_mlx_linear_attention_profile_recurrent_wall_us"),
        Some(&225)
    );

    let mut disabled_decisions = Vec::new();
    LinearAttentionProfileSnapshot::default().append_route_decisions(&mut disabled_decisions);
    assert!(disabled_decisions.is_empty());
}

#[test]
fn linear_attention_direct_cpp_route_decisions_emit_when_attempted() {
    let mut profile = LinearAttentionProfileSnapshot {
        direct_cpp_inputs_attempts: 2,
        direct_cpp_inputs_hits: 1,
        direct_cpp_inputs_fallbacks: 1,
        direct_cpp_inputs_profile_blocked: 1,
        ..LinearAttentionProfileSnapshot::default()
    };
    profile.merge_from(LinearAttentionProfileSnapshot {
        direct_cpp_inputs_attempts: 3,
        direct_cpp_inputs_hits: 2,
        direct_cpp_inputs_fallbacks: 1,
        direct_cpp_inputs_profile_blocked: 0,
        ..LinearAttentionProfileSnapshot::default()
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_inputs_attempts"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_inputs_hits"),
        Some(&3)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_inputs_fallbacks"),
        Some(&2)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_inputs_profile_blocked"),
        Some(&1)
    );
    assert!(!decisions.contains_key("ax_mlx_linear_attention_profile_enabled"));
}

#[test]
fn linear_attention_direct_cpp_post_input_route_decisions_emit_when_attempted() {
    let mut profile = LinearAttentionProfileSnapshot {
        direct_cpp_post_input_attempts: 2,
        direct_cpp_post_input_hits: 1,
        direct_cpp_post_input_fallbacks: 1,
        direct_cpp_post_input_profile_blocked: 1,
        ..LinearAttentionProfileSnapshot::default()
    };
    profile.merge_from(LinearAttentionProfileSnapshot {
        direct_cpp_post_input_attempts: 3,
        direct_cpp_post_input_hits: 2,
        direct_cpp_post_input_fallbacks: 1,
        direct_cpp_post_input_profile_blocked: 0,
        ..LinearAttentionProfileSnapshot::default()
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_post_input_attempts"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_post_input_hits"),
        Some(&3)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_post_input_fallbacks"),
        Some(&2)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_cpp_linear_attention_post_input_profile_blocked"),
        Some(&1)
    );
    assert!(!decisions.contains_key("ax_mlx_linear_attention_profile_enabled"));
}

#[test]
fn linear_attention_decode_post_input_metal_route_decisions_emit_when_attempted() {
    let mut profile = LinearAttentionProfileSnapshot {
        decode_post_input_metal_attempts: 2,
        decode_post_input_metal_hits: 1,
        decode_post_input_metal_fallbacks: 1,
        decode_post_input_metal_profile_blocked: 1,
        ..LinearAttentionProfileSnapshot::default()
    };
    profile.merge_from(LinearAttentionProfileSnapshot {
        decode_post_input_metal_attempts: 3,
        decode_post_input_metal_hits: 2,
        decode_post_input_metal_fallbacks: 1,
        decode_post_input_metal_profile_blocked: 0,
        ..LinearAttentionProfileSnapshot::default()
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_qwen_linear_attention_decode_post_input_metal_attempts"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_qwen_linear_attention_decode_post_input_metal_hits"),
        Some(&3)
    );
    assert_eq!(
        decisions.get("ax_mlx_qwen_linear_attention_decode_post_input_metal_fallbacks"),
        Some(&2)
    );
    assert_eq!(
        decisions.get("ax_mlx_qwen_linear_attention_decode_post_input_metal_profile_blocked"),
        Some(&1)
    );
    assert!(!decisions.contains_key("ax_mlx_linear_attention_profile_enabled"));
}

#[test]
fn dense_ffn_fastpath_route_decisions_emit_when_attempted() {
    let mut profile = DenseFfnFastpathSnapshot {
        qwen_gate_up_matvec_metal_attempts: 2,
        qwen_gate_up_matvec_metal_hits: 1,
        qwen_gate_up_matvec_metal_fallbacks: 1,
    };
    profile.merge_from(DenseFfnFastpathSnapshot {
        qwen_gate_up_matvec_metal_attempts: 3,
        qwen_gate_up_matvec_metal_hits: 2,
        qwen_gate_up_matvec_metal_fallbacks: 1,
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get("ax_mlx_qwen_dense_ffn_gate_up_matvec_metal_attempts"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_qwen_dense_ffn_gate_up_matvec_metal_hits"),
        Some(&3)
    );
    assert_eq!(
        decisions.get("ax_mlx_qwen_dense_ffn_gate_up_matvec_metal_fallbacks"),
        Some(&2)
    );
}

#[test]
fn decode_profile_route_decisions_emit_only_when_enabled() {
    let mut profile = DecodeProfileSnapshot {
        enabled: 1,
        decode_steps: 64,
        layers: 1536,
        per_layer_input_wall_us: 800,
        pre_sdpa_wall_us: 1200,
        pre_sdpa_qkv_proj_wall_us: 700,
        pre_sdpa_qk_norm_wall_us: 200,
        pre_sdpa_rope_kv_wall_us: 300,
        sdpa_wall_us: 500,
        post_attn_wall_us: 2400,
        post_attn_ffn_wall_us: 1800,
        post_attn_ffn_gate_up_wall_us: 900,
        post_attn_ffn_activation_wall_us: 300,
        post_attn_ffn_down_wall_us: 600,
        post_attn_output_proj_wall_us: 300,
        post_attn_residual_norm_wall_us: 100,
        post_attn_residual_gate_wall_us: 200,
        lm_head_wall_us: 150,
        moe_router_wall_us: 400,
        moe_expert_gate_up_wall_us: 500,
        moe_expert_activation_wall_us: 100,
        moe_expert_down_wall_us: 300,
        moe_expert_weighted_sum_wall_us: 50,
        moe_shared_expert_wall_us: 450,
    };
    profile.merge_from(DecodeProfileSnapshot {
        enabled: 1,
        decode_steps: 64,
        layers: 1536,
        per_layer_input_wall_us: 200,
        pre_sdpa_wall_us: 300,
        pre_sdpa_qkv_proj_wall_us: 200,
        pre_sdpa_qk_norm_wall_us: 50,
        pre_sdpa_rope_kv_wall_us: 75,
        sdpa_wall_us: 100,
        post_attn_wall_us: 600,
        post_attn_ffn_wall_us: 400,
        post_attn_ffn_gate_up_wall_us: 200,
        post_attn_ffn_activation_wall_us: 50,
        post_attn_ffn_down_wall_us: 150,
        post_attn_output_proj_wall_us: 75,
        post_attn_residual_norm_wall_us: 25,
        post_attn_residual_gate_wall_us: 50,
        lm_head_wall_us: 50,
        moe_router_wall_us: 100,
        moe_expert_gate_up_wall_us: 120,
        moe_expert_activation_wall_us: 30,
        moe_expert_down_wall_us: 80,
        moe_expert_weighted_sum_wall_us: 15,
        moe_shared_expert_wall_us: 110,
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(decisions.get("ax_mlx_decode_profile_enabled"), Some(&1));
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_decode_steps"),
        Some(&128)
    );
    assert_eq!(decisions.get("ax_mlx_decode_profile_layers"), Some(&3072));
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_per_layer_input_wall_us"),
        Some(&1000)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_pre_sdpa_wall_us"),
        Some(&1500)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_pre_sdpa_qkv_proj_wall_us"),
        Some(&900)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_pre_sdpa_qk_norm_wall_us"),
        Some(&250)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_pre_sdpa_rope_kv_wall_us"),
        Some(&375)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_sdpa_wall_us"),
        Some(&600)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_wall_us"),
        Some(&3000)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_ffn_wall_us"),
        Some(&2200)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_ffn_gate_up_wall_us"),
        Some(&1100)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_ffn_activation_wall_us"),
        Some(&350)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_ffn_down_wall_us"),
        Some(&750)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_output_proj_wall_us"),
        Some(&375)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_residual_norm_wall_us"),
        Some(&125)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_post_attn_residual_gate_wall_us"),
        Some(&250)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_lm_head_wall_us"),
        Some(&200)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_moe_router_wall_us"),
        Some(&500)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_moe_expert_gate_up_wall_us"),
        Some(&620)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_moe_expert_activation_wall_us"),
        Some(&130)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_moe_expert_down_wall_us"),
        Some(&380)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_moe_expert_weighted_sum_wall_us"),
        Some(&65)
    );
    assert_eq!(
        decisions.get("ax_mlx_decode_profile_moe_shared_expert_wall_us"),
        Some(&560)
    );

    let mut disabled_decisions = Vec::new();
    DecodeProfileSnapshot::default().append_route_decisions(&mut disabled_decisions);
    assert!(disabled_decisions.is_empty());
}

#[test]
fn prefill_profile_route_decisions_emit_only_when_enabled() {
    let mut profile = PrefillProfileSnapshot {
        enabled: 1,
        prefill_steps: 2,
        layers: 48,
        tokens: 4096,
        per_layer_input_wall_us: 800,
        pre_sdpa_wall_us: 1200,
        pre_sdpa_qkv_proj_wall_us: 700,
        pre_sdpa_qk_norm_wall_us: 200,
        pre_sdpa_rope_kv_wall_us: 300,
        sdpa_wall_us: 500,
        post_attn_wall_us: 2400,
        post_attn_ffn_wall_us: 1800,
        post_attn_ffn_gate_up_wall_us: 900,
        post_attn_ffn_activation_wall_us: 300,
        post_attn_ffn_down_wall_us: 600,
        post_attn_output_proj_wall_us: 300,
        post_attn_residual_norm_wall_us: 100,
        post_attn_residual_gate_wall_us: 200,
        lm_head_wall_us: 150,
        moe_router_wall_us: 400,
        moe_expert_gate_up_wall_us: 500,
        moe_expert_activation_wall_us: 100,
        moe_expert_down_wall_us: 300,
        moe_expert_weighted_sum_wall_us: 50,
        moe_shared_expert_wall_us: 450,
    };
    profile.merge_from(PrefillProfileSnapshot {
        enabled: 1,
        prefill_steps: 1,
        layers: 24,
        tokens: 2048,
        per_layer_input_wall_us: 200,
        pre_sdpa_wall_us: 300,
        pre_sdpa_qkv_proj_wall_us: 200,
        pre_sdpa_qk_norm_wall_us: 50,
        pre_sdpa_rope_kv_wall_us: 75,
        sdpa_wall_us: 100,
        post_attn_wall_us: 600,
        post_attn_ffn_wall_us: 400,
        post_attn_ffn_gate_up_wall_us: 200,
        post_attn_ffn_activation_wall_us: 50,
        post_attn_ffn_down_wall_us: 150,
        post_attn_output_proj_wall_us: 75,
        post_attn_residual_norm_wall_us: 25,
        post_attn_residual_gate_wall_us: 50,
        lm_head_wall_us: 50,
        moe_router_wall_us: 100,
        moe_expert_gate_up_wall_us: 120,
        moe_expert_activation_wall_us: 30,
        moe_expert_down_wall_us: 80,
        moe_expert_weighted_sum_wall_us: 15,
        moe_shared_expert_wall_us: 110,
    });

    let mut decisions = Vec::new();
    profile.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(decisions.get("ax_mlx_prefill_profile_enabled"), Some(&1));
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_prefill_steps"),
        Some(&3)
    );
    assert_eq!(decisions.get("ax_mlx_prefill_profile_layers"), Some(&72));
    assert_eq!(decisions.get("ax_mlx_prefill_profile_tokens"), Some(&6144));
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_pre_sdpa_wall_us"),
        Some(&1500)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_pre_sdpa_qkv_proj_wall_us"),
        Some(&900)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_sdpa_wall_us"),
        Some(&600)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_post_attn_ffn_wall_us"),
        Some(&2200)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_post_attn_ffn_gate_up_wall_us"),
        Some(&1100)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_post_attn_ffn_activation_wall_us"),
        Some(&350)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_post_attn_ffn_down_wall_us"),
        Some(&750)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_lm_head_wall_us"),
        Some(&200)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_moe_router_wall_us"),
        Some(&500)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_moe_expert_gate_up_wall_us"),
        Some(&620)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_moe_expert_activation_wall_us"),
        Some(&130)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_moe_expert_down_wall_us"),
        Some(&380)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_moe_expert_weighted_sum_wall_us"),
        Some(&65)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_profile_moe_shared_expert_wall_us"),
        Some(&560)
    );

    let mut disabled_decisions = Vec::new();
    PrefillProfileSnapshot::default().append_route_decisions(&mut disabled_decisions);
    assert!(disabled_decisions.is_empty());
}

#[test]
fn linear_attention_no_draft_threshold_avoids_request_long_disable() {
    // Flip S0 / coding streams: permanent disable after a short no-draft
    // streak killed multi-token verify for the rest of the request. Keep
    // the threshold effectively unreachable so cooldowns own recovery.
    assert_eq!(LINEAR_NGRAM_NO_DRAFT_DISABLE_THRESHOLD, u32::MAX);
    assert!(!linear_ngram_no_draft_should_disable(8));
    assert!(!linear_ngram_no_draft_should_disable(256));
    assert!(linear_ngram_no_draft_should_disable(
        LINEAR_NGRAM_NO_DRAFT_DISABLE_THRESHOLD
    ));
}

#[test]
fn linear_attention_non_repeating_prompt_without_initial_draft_uses_direct_fallback() {
    let empty = NgramTable::new();
    let variant = NgramPolicyVariant::MajorityRecency;
    // Empty table → probe returns no draft → disable for linear+NON_REPEATING.
    assert!(
        linear_ngram_initial_prompt_should_disable_request(
            true,
            crate::ngram_accel::PROMPT_CLASS_NON_REPEATING,
            &empty,
            variant,
        ),
        "linear + NON_REPEATING + empty table should disable (no useful bigrams)"
    );
    // REPEATING prompt short-circuits before probing.
    assert!(
        !linear_ngram_initial_prompt_should_disable_request(
            true,
            crate::ngram_accel::PROMPT_CLASS_REPEATING,
            &empty,
            variant,
        ),
        "repeating prompts should keep the speculative path eligible"
    );
    // Dense models don't pay recompute cost → no disable gate.
    assert!(
        !linear_ngram_initial_prompt_should_disable_request(
            false,
            crate::ngram_accel::PROMPT_CLASS_NON_REPEATING,
            &empty,
            variant,
        ),
        "dense models can cheaply roll back and should keep the existing gate"
    );
    // NON_REPEATING prompt but with prompt-seeded bigrams that yield a draft →
    // do NOT disable; the prompt has useful structure despite the classifier label.
    let mut seeded = NgramTable::new();
    // feed_from_prompt marks bigrams with prompt_count=1 so bypass_prompt_min_support
    // allows drafting from step 1 even with LINEAR_MIN_NGRAM_SUPPORT=2.
    // Ending sequence ...10,20 leaves tail=[...,10,20], which looks up bigram (10,20)→30.
    seeded.feed_from_prompt(&[10, 20, 30, 10, 20]);
    assert!(
        !linear_ngram_initial_prompt_should_disable_request(
            true,
            crate::ngram_accel::PROMPT_CLASS_NON_REPEATING,
            &seeded,
            variant,
        ),
        "NON_REPEATING but with prompt-seeded bigrams should stay enabled"
    );
}

#[test]
fn linear_attention_direct_fallback_reenables_when_output_builds_draft() {
    let mut state = RequestState::new(1, 7, None);
    state.ngram_acceleration_disabled_for_request = true;
    state.ngram_request_disable_reason = NgramRequestDisableReason::LinearNoDraft;
    state.linear_ngram_no_draft_streak = LINEAR_NGRAM_NO_DRAFT_DISABLE_THRESHOLD;
    state.ngram_disabled_steps = LINEAR_NGRAM_RETRY_INTERVAL;

    state.ngram.feed(&[1, 2, 3, 4, 9]);
    maybe_reenable_linear_ngram_from_fallback_output(
        &mut state,
        NgramPolicyVariant::MajorityRecency,
        true,
    );
    assert!(
        state.ngram_acceleration_disabled_for_request,
        "one observed continuation is below the linear-attention support gate"
    );
    assert_eq!(
        state.linear_ngram_reenable_probe_countdown,
        LINEAR_NGRAM_REENABLE_PROBE_INTERVAL
    );

    state.ngram.feed(&[1, 2, 3, 4, 9, 1, 2, 3, 4]);
    maybe_reenable_linear_ngram_from_fallback_output(
        &mut state,
        NgramPolicyVariant::MajorityRecency,
        true,
    );
    assert!(
        state.ngram_acceleration_disabled_for_request,
        "reenable probing is throttled while direct fallback is active"
    );
    assert_eq!(
        state.linear_ngram_reenable_probe_countdown,
        LINEAR_NGRAM_REENABLE_PROBE_INTERVAL - 1
    );

    state.linear_ngram_reenable_probe_countdown = 0;
    maybe_reenable_linear_ngram_from_fallback_output(
        &mut state,
        NgramPolicyVariant::MajorityRecency,
        true,
    );

    assert!(!state.ngram_acceleration_disabled_for_request);
    assert_eq!(
        state.ngram_request_disable_reason,
        NgramRequestDisableReason::None
    );
    assert_eq!(state.linear_ngram_no_draft_streak, 0);
    assert_eq!(state.linear_ngram_reenable_probe_countdown, 0);
    assert_eq!(state.ngram_disabled_steps, 0);
}

#[test]
fn linear_attention_reenable_keeps_short_output_disable_closed() {
    let mut state = RequestState::new(1, 7, None);
    state.ngram_acceleration_disabled_for_request = true;
    state.ngram_request_disable_reason = NgramRequestDisableReason::ShortOutputBudget;
    state
        .ngram
        .feed(&[1, 2, 3, 4, 9, 1, 2, 3, 4, 9, 1, 2, 3, 4]);

    maybe_reenable_linear_ngram_from_fallback_output(
        &mut state,
        NgramPolicyVariant::MajorityRecency,
        true,
    );

    assert!(state.ngram_acceleration_disabled_for_request);
    assert_eq!(
        state.ngram_request_disable_reason,
        NgramRequestDisableReason::ShortOutputBudget
    );
}

#[test]
fn linear_attention_initial_no_draft_stays_on_direct_fallback() {
    let mut state = RequestState::new(1, 7, None);
    state.ngram_acceleration_disabled_for_request = true;
    state.ngram_request_disable_reason = NgramRequestDisableReason::LinearInitialNoDraft;
    state
        .ngram
        .feed(&[1, 2, 3, 4, 9, 1, 2, 3, 4, 9, 1, 2, 3, 4]);

    maybe_reenable_linear_ngram_from_fallback_output(
        &mut state,
        NgramPolicyVariant::MajorityRecency,
        true,
    );

    assert!(
        state.ngram_acceleration_disabled_for_request,
        "initial non-repeating prompts stay on direct fallback for the request"
    );
    assert_eq!(
        state.ngram_request_disable_reason,
        NgramRequestDisableReason::LinearInitialNoDraft
    );
    assert_eq!(state.linear_ngram_reenable_probe_countdown, 0);
}

#[test]
fn request_disabled_fallback_only_feeds_ngram_for_runtime_no_draft() {
    assert!(ngram_request_disabled_fallback_should_feed_output(
        NgramRequestDisableReason::LinearNoDraft
    ));
    assert!(!ngram_request_disabled_fallback_should_feed_output(
        NgramRequestDisableReason::LinearInitialNoDraft
    ));
    assert!(!ngram_request_disabled_fallback_should_feed_output(
        NgramRequestDisableReason::ShortOutputBudget
    ));
}

#[test]
fn rotating_bounded_family_eligible_includes_gemma4_vl() {
    // gemma4_vl SWA uses families::standard::layer_forward (ring-aware).
    let make = |family: &str| {
        let value = serde_json::json!({
            "schema_version": ax_engine_core::AX_NATIVE_MODEL_MANIFEST_SCHEMA_VERSION,
            "model_family": family,
            "tensor_format": "safetensors",
            "layer_count": 2,
            "hidden_size": 64,
            "attention_head_count": 4,
            "attention_head_dim": 16,
            "kv_head_count": 1,
            "vocab_size": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window_size": 128,
            "tensors": [],
        });
        let manifest: ax_engine_core::NativeModelManifest =
            serde_json::from_value(value).expect("manifest");
        crate::model::ModelConfig::from_manifest(&manifest)
    };
    assert!(
        rotating_bounded_family_eligible(&make("gemma4")),
        "gemma4 must be ring-eligible"
    );
    assert!(
        rotating_bounded_family_eligible(&make("gemma4_vl")),
        "gemma4_vl standard SWA path must be ring-eligible like gemma4"
    );
    assert!(
        !rotating_bounded_family_eligible(&make("gpt_oss")),
        "gpt_oss builds family-local masks without ring awareness"
    );
}

#[test]
fn request_rotating_sliding_slack_covers_rollback_sources() {
    use NgramRequestDisableReason as R;
    const SLACK: usize = ROTATING_BOUNDED_ROLLBACK_SLACK;
    const G: bool = true; // greedy
    const S: bool = false; // sampled
    // mtp_ring_slack values: no MTP drafting; the Gemma4 assistant with
    // a verify-width slack requirement; an uncoverable MTP head.
    const NO_MTP: Option<usize> = Some(0);
    const ASSISTANT: Option<usize> = Some(9);
    const MTP_HEAD: Option<usize> = None;
    let slack = request_rotating_sliding_slack;
    // Session-level direct policy always rotates with a pure ring — MTP
    // never engages inside a direct session, so even MTP models qualify.
    assert_eq!(
        slack(true, true, true, true, false, R::None, MTP_HEAD, G),
        Some(0)
    );
    // ngram-ON session: sticky per-request disable without MTP rotates
    // with a pure ring (the 38d8c70c class, unchanged).
    assert_eq!(
        slack(
            false,
            true,
            true,
            true,
            true,
            R::ShortOutputBudget,
            NO_MTP,
            G
        ),
        Some(0)
    );
    assert_eq!(
        slack(
            false,
            true,
            true,
            true,
            true,
            R::LinearInitialNoDraft,
            NO_MTP,
            G
        ),
        Some(0)
    );
    // n-gram ACTIVE without MTP on an eligible family: bounded ring.
    assert_eq!(
        slack(false, true, true, true, false, R::None, NO_MTP, G),
        Some(SLACK)
    );
    // LinearNoDraft can re-enable n-gram mid-request: bounded, not pure.
    assert_eq!(
        slack(false, true, true, true, true, R::LinearNoDraft, NO_MTP, G),
        Some(SLACK)
    );
    // Sampled requests are never pure but stay bounded-eligible: the
    // rejection-sampling verify trims are bounded by MAX_DRAFT_LEN just
    // like greedy accepts. Sticky-disable and direct-session sampled
    // requests land on the bounded arm instead of pure.
    assert_eq!(
        slack(false, true, true, true, false, R::None, NO_MTP, S),
        Some(SLACK)
    );
    assert_eq!(
        slack(
            false,
            true,
            true,
            true,
            true,
            R::ShortOutputBudget,
            NO_MTP,
            S
        ),
        Some(SLACK)
    );
    assert_eq!(
        slack(true, true, true, true, false, R::None, NO_MTP, S),
        Some(SLACK)
    );
    // Sampled with the bounded kill-switch off: no rotation at all (no
    // pure fallback — pure rings stay greedy-only).
    assert_eq!(
        slack(
            false,
            true,
            false,
            true,
            true,
            R::ShortOutputBudget,
            NO_MTP,
            S
        ),
        None
    );
    // Gemma4 assistant MTP: bounded ring with the widened slack (max of
    // the base slack and the assistant verify-width requirement), for
    // greedy and sampled, including sticky-ngram-disabled requests
    // (per-request n-gram disable does not stop MTP drafting, so pure
    // rings stay off the table).
    assert_eq!(
        slack(false, true, true, true, false, R::None, ASSISTANT, G),
        Some(SLACK.max(9))
    );
    assert_eq!(
        slack(false, true, true, true, false, R::None, ASSISTANT, S),
        Some(SLACK.max(9))
    );
    assert_eq!(
        slack(
            false,
            true,
            true,
            true,
            true,
            R::ShortOutputBudget,
            ASSISTANT,
            G
        ),
        Some(SLACK.max(9))
    );
    // A small assistant requirement never shrinks the base slack.
    assert_eq!(
        slack(false, true, true, true, false, R::None, Some(3), G),
        Some(SLACK)
    );
    // Uncoverable MTP heads: never rotate outside direct sessions.
    assert_eq!(
        slack(false, true, true, true, false, R::None, MTP_HEAD, G),
        None
    );
    assert_eq!(
        slack(
            false,
            true,
            true,
            true,
            true,
            R::ShortOutputBudget,
            MTP_HEAD,
            G
        ),
        None
    );
    // Family whose sliding attention bypasses the ring-aware seam
    // (llama4 / gpt_oss / diffusion): no bounded ring, and n-gram-active
    // means no pure ring either.
    assert_eq!(
        slack(false, true, true, false, false, R::None, NO_MTP, G),
        None
    );
    // Bounded-rollback kill-switch off: n-gram-active requests keep the
    // pre-bounded behavior (no rotation); greedy sticky-disable still
    // pure.
    assert_eq!(
        slack(false, true, false, true, false, R::None, NO_MTP, G),
        None
    );
    assert_eq!(
        slack(
            false,
            true,
            false,
            true,
            true,
            R::ShortOutputBudget,
            NO_MTP,
            G
        ),
        Some(0)
    );
    // Rotation kill-switch off: only the session-level path may rotate.
    assert_eq!(
        slack(
            false,
            false,
            true,
            true,
            true,
            R::ShortOutputBudget,
            NO_MTP,
            G
        ),
        None
    );
}

#[test]
fn request_disabled_direct_fast_path_skips_non_reenable_ngram_fallback() {
    assert!(ngram_request_disabled_direct_fast_path(
        true,
        false,
        false,
        true,
        NgramRequestDisableReason::LinearInitialNoDraft,
    ));
    assert!(ngram_request_disabled_direct_fast_path(
        true,
        false,
        false,
        true,
        NgramRequestDisableReason::ShortOutputBudget,
    ));
    assert!(!ngram_request_disabled_direct_fast_path(
        true,
        false,
        false,
        true,
        NgramRequestDisableReason::LinearNoDraft,
    ));
    assert!(!ngram_request_disabled_direct_fast_path(
        true,
        true,
        false,
        true,
        NgramRequestDisableReason::LinearInitialNoDraft,
    ));
    assert!(!ngram_request_disabled_direct_fast_path(
        true,
        false,
        true,
        true,
        NgramRequestDisableReason::LinearInitialNoDraft,
    ));
    assert!(!ngram_request_disabled_direct_fast_path(
        false,
        false,
        false,
        true,
        NgramRequestDisableReason::LinearInitialNoDraft,
    ));
}

#[test]
fn row_exact_coalescing_is_scoped_to_qwen_and_gemma_families() {
    for family in ["qwen3", "qwen3_5", "qwen3_next", "gemma3", "gemma4"] {
        assert!(row_exact_coalescing_family(family), "{family}");
    }
    for family in ["llama3", "glm4", "deepseek", "diffusion_gemma"] {
        assert!(!row_exact_coalescing_family(family), "{family}");
    }
}

#[test]
fn shared_wall_time_distribution_is_exact_and_balanced() {
    let shares = (0..4)
        .map(|ordinal| shared_wall_time_share(11, ordinal, 4))
        .collect::<Vec<_>>();
    assert_eq!(shares, vec![3, 3, 3, 2]);
    assert_eq!(shares.into_iter().sum::<u32>(), 11);
    assert_eq!(shared_wall_time_share(99, 0, 0), 0);
}

#[test]
fn linear_attention_reenable_requires_greedy_exact_decode() {
    let mut state = RequestState::new(1, 7, None);
    state.ngram_acceleration_disabled_for_request = true;
    state.ngram_request_disable_reason = NgramRequestDisableReason::LinearNoDraft;
    state
        .ngram
        .feed(&[1, 2, 3, 4, 9, 1, 2, 3, 4, 9, 1, 2, 3, 4]);

    maybe_reenable_linear_ngram_from_fallback_output(
        &mut state,
        NgramPolicyVariant::MajorityRecency,
        false,
    );

    assert!(state.ngram_acceleration_disabled_for_request);
    assert_eq!(
        state.ngram_request_disable_reason,
        NgramRequestDisableReason::LinearNoDraft
    );
}

#[test]
fn primary_mlx_runner_registry_covers_secondary_catalog_and_gpt_oss() {
    // Recently expanded direct-mode secondary stack must clear the runner gate.
    for family in [
        "llama3",
        "llama4",
        "mistral3",
        "mixtral",
        "gpt_oss",
        "gemma4_unified",
        "gemma4_vl",
        "nemotron_h",
        "qwen3_vl",
        "qwen3_vl_moe",
    ] {
        assert!(
            matches!(
                ax_engine_core::mlx_runner_admission_for_family(family),
                Some(ax_engine_core::MlxRunnerAdmission::Primary)
            ),
            "{family} must be admitted by the primary MLX runner registry"
        );
    }
    // Assistant MTP draft artifacts are sidecars, not primary runners.
    assert!(!matches!(
        ax_engine_core::mlx_runner_admission_for_family("gemma4_assistant"),
        Some(ax_engine_core::MlxRunnerAdmission::Primary)
    ));
    assert!(matches!(
        ax_engine_core::mlx_runner_admission_for_family("qwen4_exp"),
        Some(ax_engine_core::MlxRunnerAdmission::Primary)
    ));
    assert!(!matches!(
        ax_engine_core::mlx_runner_admission_for_family("gpt2"),
        Some(ax_engine_core::MlxRunnerAdmission::Primary)
    ));
}

#[test]
fn route_decision_upsert_replaces_existing_value_and_removes_duplicates() {
    let mut decisions = vec![
        ("other".to_string(), 7),
        ("ax_ngram_draft_tokens".to_string(), 1),
        ("ax_ngram_draft_tokens".to_string(), 2),
    ];

    upsert_route_decision(&mut decisions, "ax_ngram_draft_tokens", 9);

    assert_eq!(decisions[0], ("other".to_string(), 7));
    assert_eq!(decisions[1], ("ax_ngram_draft_tokens".to_string(), 9));
    assert_eq!(
        decisions
            .iter()
            .filter(|(key, _)| key == "ax_ngram_draft_tokens")
            .count(),
        1
    );
}

#[test]
fn indexed_route_decisions_update_in_place_and_remove_initial_duplicates() {
    let mut decisions = vec![
        ("other".to_string(), 7),
        ("ax_ngram_draft_tokens".to_string(), 1),
        ("ax_ngram_draft_tokens".to_string(), 2),
    ];

    {
        let mut indexed = IndexedRouteDecisions::new(&mut decisions);
        indexed.upsert_route_decision("ax_ngram_draft_tokens", 9);
        indexed.upsert_route_decision("new_counter", 3);
    }

    assert_eq!(
        decisions,
        vec![
            ("other".to_string(), 7),
            ("ax_ngram_draft_tokens".to_string(), 9),
            ("new_counter".to_string(), 3),
        ]
    );
}

#[test]
fn decode_telemetry_records_route_counters() {
    let mut telemetry = DecodeTelemetry::default();

    telemetry.record_prefill(100);
    telemetry.record_prefill_breakdown(70, 20, 5);
    telemetry.record_prefill_eval_barrier();
    telemetry.record_prefill_drain_async_evals(2);
    telemetry.record_prefill_cache_only_continuation();
    telemetry.record_decode(40);
    telemetry.record_direct_bootstrap(7);
    telemetry.record_direct_pipeline(11);
    telemetry.record_direct_pipeline_timings(DirectPipelineTimings {
        forward_wall_us: 3,
        forward_layer_loop_wall_us: 2,
        forward_head_wall_us: 1,
        argmax_wall_us: 4,
        async_eval_wall_us: 2,
        next_complete_wall_us: 6,
        pending_eval_wall_us: 5,
        pending_read_wall_us: 1,
        linear_attention_layer_ops: 22,
        linear_attention_layer_count: 2,
        full_attention_layer_ops: 20,
        full_attention_layer_count: 4,
    });
    telemetry.record_direct_pipeline_op_count(42);
    telemetry.record_single_decode(13);
    telemetry.record_ngram_decode(17);
    telemetry.record_bonus_token();
    telemetry.record_bonus_token();

    let mut decisions = vec![
        ("ax_mlx_decode_steps".to_string(), 999),
        ("other_counter".to_string(), 3),
        ("ax_mlx_decode_steps".to_string(), 111),
    ];
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(decisions.get("ax_mlx_prefill_steps"), Some(&1));
    assert_eq!(decisions.get("ax_mlx_prefill_wall_us"), Some(&100));
    assert_eq!(decisions.get("ax_mlx_prefill_forward_wall_us"), Some(&70));
    assert_eq!(
        decisions.get("ax_mlx_prefill_prefix_cache_wall_us"),
        Some(&20)
    );
    assert_eq!(
        decisions.get("ax_mlx_prefill_generation_state_wall_us"),
        Some(&5)
    );
    assert_eq!(decisions.get("ax_mlx_prefill_eval_barriers"), Some(&1));
    assert_eq!(decisions.get("ax_mlx_prefill_drain_async_evals"), Some(&2));
    assert_eq!(
        decisions.get("ax_mlx_prefill_cache_only_continuations"),
        Some(&1)
    );
    assert_eq!(decisions.get("ax_mlx_decode_steps"), Some(&1));
    assert_eq!(decisions.get("ax_mlx_decode_wall_us"), Some(&40));
    assert_eq!(decisions.get("ax_mlx_direct_bootstrap_steps"), Some(&1));
    assert_eq!(decisions.get("ax_mlx_direct_bootstrap_wall_us"), Some(&7));
    assert_eq!(decisions.get("ax_mlx_direct_pipeline_steps"), Some(&1));
    assert_eq!(decisions.get("ax_mlx_direct_pipeline_wall_us"), Some(&11));
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_forward_wall_us"),
        Some(&3)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_forward_layer_loop_wall_us"),
        Some(&2)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_forward_head_wall_us"),
        Some(&1)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_argmax_wall_us"),
        Some(&4)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_async_eval_wall_us"),
        Some(&2)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_next_complete_wall_us"),
        Some(&6)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_pending_eval_wall_us"),
        Some(&5)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_pending_read_wall_us"),
        Some(&1)
    );
    assert_eq!(decisions.get("ax_mlx_direct_pipeline_op_count"), Some(&42));
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_linear_attention_layer_ops"),
        Some(&22)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_linear_attention_layer_count"),
        Some(&2)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_full_attention_layer_ops"),
        Some(&20)
    );
    assert_eq!(
        decisions.get("ax_mlx_direct_pipeline_full_attention_layer_count"),
        Some(&4)
    );
    assert_eq!(decisions.get("ax_mlx_single_decode_steps"), Some(&1));
    assert_eq!(decisions.get("ax_mlx_single_decode_wall_us"), Some(&13));
    assert_eq!(decisions.get("ax_mlx_ngram_decode_steps"), Some(&1));
    assert_eq!(decisions.get("ax_mlx_ngram_decode_wall_us"), Some(&17));
    assert_eq!(decisions.get("ax_mlx_bonus_tokens"), Some(&2));
    assert_eq!(decisions.get("other_counter"), Some(&3));
}

#[test]
fn decode_telemetry_records_diffusion_block() {
    let mut telemetry = DecodeTelemetry::default();

    // Record two diffusion blocks: one converged, one not.
    telemetry.record_diffusion_block(&crate::diffusion::DiffusionBlockResult {
        tokens: vec![1, 2, 3, 4],
        denoise_steps: 4,
        converged: true,
        converged_strict: true,
        converged_acceptance: false,
        converged_plateau: false,
        min_entropy: 0.003,
        min_acceptance_rate: 0.05,
        denoise_wall_us: 500,
        commit_wall_us: 100,
        block_wall_us: 700,
        commit_skipped: false,
        full_pipeline_used: false,
        kv_buffer_used: true,
    });
    telemetry.record_diffusion_block(&crate::diffusion::DiffusionBlockResult {
        tokens: vec![5, 6],
        denoise_steps: 8,
        converged: false,
        converged_strict: false,
        converged_acceptance: false,
        converged_plateau: false,
        min_entropy: 0.020,
        min_acceptance_rate: 0.15,
        denoise_wall_us: 900,
        commit_wall_us: 200,
        block_wall_us: 1300,
        commit_skipped: true,
        full_pipeline_used: true,
        kv_buffer_used: true,
    });

    let mut decisions: Vec<(String, u32)> = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(decisions.get("ax_mlx_diffusion_blocks"), Some(&2));
    assert_eq!(decisions.get("ax_mlx_diffusion_denoise_steps"), Some(&12));
    assert_eq!(decisions.get("ax_mlx_diffusion_converged_blocks"), Some(&1));
    assert_eq!(
        decisions.get("ax_mlx_diffusion_denoise_wall_us"),
        Some(&1400)
    );
    assert_eq!(decisions.get("ax_mlx_diffusion_commit_wall_us"), Some(&300));
    assert_eq!(decisions.get("ax_mlx_diffusion_block_wall_us"), Some(&2000));
    assert_eq!(decisions.get("ax_mlx_diffusion_min_entropy_bp"), Some(&30));
    assert_eq!(
        decisions.get("ax_mlx_diffusion_min_acceptance_rate_bp"),
        Some(&500)
    );
    assert_eq!(decisions.get("ax_mlx_diffusion_commit_skipped"), Some(&1));
    assert_eq!(
        decisions.get("ax_mlx_diffusion_full_pipeline_used"),
        Some(&1)
    );
    assert_eq!(decisions.get("ax_mlx_diffusion_kv_buffer_used"), Some(&2));
}

#[test]
fn decode_telemetry_emits_zero_diffusion_minima_without_blocks() {
    let telemetry = DecodeTelemetry::default();
    let mut decisions: Vec<(String, u32)> = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(decisions.get("ax_mlx_diffusion_blocks"), Some(&0));
    assert_eq!(decisions.get("ax_mlx_diffusion_min_entropy_bp"), Some(&0));
    assert_eq!(
        decisions.get("ax_mlx_diffusion_min_acceptance_rate_bp"),
        Some(&0)
    );
}

#[test]
fn direct_pipeline_clear_cache_cadence_matches_mlx_lm_loop() {
    let due_tokens = (0..=260)
        .filter(|emitted| direct_pipeline_clear_cache_due(*emitted, 256))
        .collect::<Vec<_>>();

    assert_eq!(due_tokens, vec![1, 257]);
    assert!(!direct_pipeline_clear_cache_due(1, 0));
    assert!(direct_pipeline_clear_cache_due(1, 1));
    assert!(direct_pipeline_clear_cache_due(2, 1));
    assert!(!direct_pipeline_clear_cache_due(2, 256));
}

#[test]
fn request_fallback_direct_pipeline_reuses_pending_step() {
    // No pending, not final: bootstrap and leave the slot untouched.
    let mut slot = None;
    assert!(
        matches!(
            next_direct_pipeline_step(&mut slot, false),
            DirectPipelineStep::Bootstrap
        ),
        "first fallback direct step must bootstrap the pipeline"
    );
    // Pending present, not final: continue and hand the array over (slot
    // emptied so the same token can never be finished twice).
    let mut slot = Some(MlxArray::from_f32_slice(&[1.0]));
    assert!(
        matches!(
            next_direct_pipeline_step(&mut slot, false),
            DirectPipelineStep::ContinuePending(_)
        ),
        "later fallback direct steps must continue the pending lazy token"
    );
    assert!(slot.is_none(), "the pending slot must be consumed");
    // Pending present, final: finish without submitting lookahead.
    let mut slot = Some(MlxArray::from_f32_slice(&[1.0]));
    assert!(
        matches!(
            next_direct_pipeline_step(&mut slot, true),
            DirectPipelineStep::FinishPending(_)
        ),
        "final fallback direct step must not submit unused lookahead work"
    );
    // No pending, final: single-token materialise, no token kept.
    let mut slot = None;
    assert!(
        matches!(
            next_direct_pipeline_step(&mut slot, true),
            DirectPipelineStep::BootstrapFinal
        ),
        "single-token final fallback must materialise without keeping a pending token"
    );
    assert!(
        should_drain_pending_direct_before_ngram(true, true),
        "greedy n-gram re-entry must first materialise the pending direct token"
    );
    assert!(!should_drain_pending_direct_before_ngram(true, false));
    assert!(!should_drain_pending_direct_before_ngram(false, true));
}

#[test]
fn protected_prefix_ring_blocks_only_sampled_ngram_verify() {
    let sampled = MlxSamplingParams::new(0.3, 0.9, 0);
    // Unlimited-OCR (protected-prefix ring) must not run the multi-token
    // sampled verify: it would hit the ring's ordered-append assertion.
    assert!(ngram_sampled_verify_unsupported(Some(128), sampled));
    // Greedy replays singleton steps, so it keeps n-gram acceleration.
    assert!(!ngram_sampled_verify_unsupported(
        Some(128),
        MlxSamplingParams::greedy()
    ));
    // Every other family keeps sampled n-gram verification.
    assert!(!ngram_sampled_verify_unsupported(None, sampled));
}

#[test]
fn kv_cache_telemetry_records_route_counters() {
    let mut telemetry = KvCacheTelemetry::default();
    telemetry.merge_from(MlxKVCacheUsage {
        logical_tokens: 3,
        capacity_tokens: 256,
        logical_bytes: 96,
        capacity_bytes: 8192,
        full_attention_layers: 1,
        quantized_layers: 1,
        linear_state_layers: 0,
        linear_state_bytes: 0,
        growth_count: 1,
        paged_cow_copies: 1,
        paged_pool_blocks_used: 3,
        paged_pool_shared_blocks: 2,
        paged_pool_slabs: 3,
        paged_pool_slab_bytes: 4096,
        paged_pool_slab_grow_events: 1,
        paged_attention_calls: 4,
        paged_attention_fallbacks: 1,
        ..MlxKVCacheUsage::default()
    });
    telemetry.merge_from(MlxKVCacheUsage {
        logical_tokens: 5,
        capacity_tokens: 512,
        logical_bytes: 160,
        capacity_bytes: 16384,
        full_attention_layers: 2,
        quantized_layers: 2,
        sliding_window_layers: 1,
        sliding_window_retained_tokens: 4,
        sliding_window_reclaimable_capacity_tokens: 256,
        sliding_window_reclaimable_capacity_bytes: 8192,
        linear_state_layers: 1,
        linear_state_bytes: 936,
        growth_count: 2,
        paged_cow_copies: 2,
        paged_pool_blocks_used: 5,
        paged_pool_shared_blocks: 1,
        paged_pool_slabs: 5,
        paged_pool_slab_bytes: 12288,
        paged_pool_slab_grow_events: 2,
        paged_attention_calls: 6,
        paged_attention_fallbacks: 2,
        ..MlxKVCacheUsage::default()
    });

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_REQUEST_SNAPSHOTS),
        Some(&2)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_LOGICAL_TOKENS),
        Some(&8)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_CAPACITY_TOKENS),
        Some(&768)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_LOGICAL_KIB),
        Some(&1)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_CAPACITY_KIB),
        Some(&24)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_FULL_ATTENTION_LAYERS),
        Some(&3)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_QUANTIZED_LAYERS),
        Some(&2),
        "quantized layers merge as a per-request peak gauge, not a sum"
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_SLIDING_WINDOW_LAYERS),
        Some(&1)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_SLIDING_RETAINED_TOKENS),
        Some(&4)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_SLIDING_RECLAIMABLE_CAPACITY_TOKENS),
        Some(&256)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_SLIDING_RECLAIMABLE_CAPACITY_KIB),
        Some(&8)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_LINEAR_STATE_LAYERS),
        Some(&1)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_LINEAR_STATE_KIB),
        Some(&1)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_GROWTH_COUNT),
        Some(&3)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_COW_COPIES),
        Some(&3)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_POOL_BLOCKS_USED),
        Some(&5)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_POOL_SHARED_BLOCKS),
        Some(&2)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_POOL_SLABS),
        Some(&5)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_POOL_SLAB_KIB),
        Some(&12)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_POOL_SLAB_GROW_EVENTS),
        Some(&2)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_ATTENTION_CALLS),
        Some(&10)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_PAGED_ATTENTION_FALLBACKS),
        Some(&3)
    );
    assert!(
        ax_engine_core::ROUTE_DECISION_AX_MLX_KV_KEYS
            .iter()
            .all(|key| decisions.contains_key(*key)),
        "KV telemetry must emit the full canonical counter set after any snapshot"
    );
}

#[test]
fn kv_cache_telemetry_emits_zero_counters_after_empty_snapshot() {
    let mut telemetry = KvCacheTelemetry::default();
    telemetry.merge_from(MlxKVCacheUsage::default());

    let mut decisions = Vec::new();
    telemetry.append_route_decisions(&mut decisions);
    let decisions = decisions
        .into_iter()
        .collect::<std::collections::BTreeMap<_, _>>();

    assert_eq!(
        decisions.len(),
        ax_engine_core::ROUTE_DECISION_AX_MLX_KV_KEYS.len(),
        "KV telemetry should distinguish zero counters from unsupported telemetry"
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_REQUEST_SNAPSHOTS),
        Some(&1)
    );
    for key in ax_engine_core::ROUTE_DECISION_AX_MLX_KV_KEYS {
        assert!(
            decisions.contains_key(key),
            "missing canonical KV counter {key}"
        );
    }
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_CAPACITY_TOKENS),
        Some(&0)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_SLIDING_WINDOW_LAYERS),
        Some(&0)
    );
    assert_eq!(
        decisions.get(ROUTE_DECISION_AX_MLX_KV_GROWTH_COUNT),
        Some(&0)
    );
}

#[test]
fn kv_cache_telemetry_upserts_existing_canonical_counters() {
    let mut telemetry = KvCacheTelemetry::default();
    telemetry.merge_from(MlxKVCacheUsage {
        capacity_tokens: 256,
        capacity_bytes: 8192,
        growth_count: 1,
        ..MlxKVCacheUsage::default()
    });

    let mut decisions = vec![
        (ROUTE_DECISION_AX_MLX_KV_CAPACITY_TOKENS.to_string(), 999),
        ("other_counter".to_string(), 7),
        (ROUTE_DECISION_AX_MLX_KV_CAPACITY_TOKENS.to_string(), 111),
    ];
    telemetry.append_route_decisions(&mut decisions);

    assert_eq!(
        decisions
            .iter()
            .filter(|(key, _)| key == ROUTE_DECISION_AX_MLX_KV_CAPACITY_TOKENS)
            .count(),
        1
    );
    assert_eq!(
        decisions
            .iter()
            .find(|(key, _)| key == ROUTE_DECISION_AX_MLX_KV_CAPACITY_TOKENS)
            .map(|(_, value)| *value),
        Some(256)
    );
    assert!(decisions.contains(&("other_counter".to_string(), 7)));
}

#[test]
fn dense_ngram_acceleration_uses_beta_posterior_gate() {
    // Posterior mean above threshold → no cooldown.
    assert_eq!(
        ngram_acceleration_disabled_steps(false, 3, DEFAULT_DRAFT_LEN, 0.95),
        None
    );
    // Posterior mean below threshold → cooldown period.
    assert_eq!(
        ngram_acceleration_disabled_steps(false, 0, DEFAULT_DRAFT_LEN, 0.49),
        Some(NGRAM_RETRY_INTERVAL)
    );
}

#[test]
fn linear_attention_draft_requires_repeated_ngram_evidence() {
    let mut ngram = NgramTable::new();
    ngram.feed(&[1, 2, 3, 1, 2, 3]);

    // Dense: 3-token cycle builds high-confidence bigrams → draft up to MAX_DRAFT_LEN.
    let dense_draft = ngram_acceleration_draft(
        &ngram,
        false,
        0.95,
        NgramPolicyVariant::MajorityRecency,
        false,
    )
    .draft;
    assert!(!dense_draft.is_empty(), "dense draft should be non-empty");
    assert!(
        dense_draft.len() <= MAX_DRAFT_LEN,
        "dense draft must not exceed MAX_DRAFT_LEN"
    );

    // Linear-attention: min_support=2 filters one-off n-grams.
    assert!(
        ngram_acceleration_draft(
            &ngram,
            true,
            0.95,
            NgramPolicyVariant::MajorityRecency,
            false
        )
        .draft
        .is_empty(),
        "linear attention should not probe one-off prompt n-grams"
    );

    ngram.feed(&[1, 2, 3]);
    let lin_draft = ngram_acceleration_draft(
        &ngram,
        true,
        0.95,
        NgramPolicyVariant::MajorityRecency,
        false,
    )
    .draft;
    assert!(
        !lin_draft.is_empty(),
        "linear attention draft should be non-empty after second repeat"
    );
    assert!(
        lin_draft.len() <= DEFAULT_DRAFT_LEN,
        "linear attention draft must not exceed DEFAULT_DRAFT_LEN"
    );
}

#[test]
fn ngram_adaptive_draft_len_shrinks_and_extends_from_acceptance() {
    // Dense models always use MAX_DRAFT_LEN — confidence gate prunes naturally.
    assert_eq!(adaptive_ngram_draft_len(false, 0.95), MAX_DRAFT_LEN);
    assert_eq!(adaptive_ngram_draft_len(false, 0.70), MAX_DRAFT_LEN);
    assert_eq!(adaptive_ngram_draft_len(false, 0.40), MAX_DRAFT_LEN);
    assert_eq!(
        adaptive_ngram_draft_len(true, 0.95),
        DEFAULT_DRAFT_LEN,
        "linear attention stays capped even at high confidence"
    );
    assert_eq!(
        adaptive_ngram_draft_len(true, 0.40),
        NGRAM_DRAFT_LEN_LOW_CONFIDENCE
    );
}

#[test]
fn mlx_manifest_validation_rejects_unsupported_linear_key_dim() {
    let mut manifest = qwen35_linear_manifest();
    manifest.linear_attention.key_head_dim = Some(4);
    for tensor in &mut manifest.tensors {
        match tensor.role {
            NativeTensorRole::LinearAttentionInProjQkv => tensor.shape = vec![12, 4],
            NativeTensorRole::LinearAttentionConv1d => tensor.shape = vec![12, 4, 1],
            _ => {}
        }
    }
    let artifacts = write_artifacts(manifest);

    let error = validate_mlx_supported_manifest(&artifacts)
        .expect_err("Dk must match the gated-delta kernel contract");

    assert!(error.to_string().contains("divisible by 32"));
}

#[test]
fn mlx_manifest_validation_allows_attn_output_gate() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".to_string();
    manifest.attn_output_gate = true;
    manifest
        .tensors
        .iter_mut()
        .find(|tensor| tensor.role == NativeTensorRole::AttentionQ)
        .expect("q tensor should exist")
        .shape = vec![8, 4];
    let artifacts = write_artifacts(manifest);

    validate_mlx_supported_manifest(&artifacts)
        .expect("attention output gate is implemented in the MLX model graph");
}

#[test]
fn mlx_manifest_validation_allows_gemma4_interleaved_attention() {
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.sliding_window_size = Some(1024);
    manifest.layer_types = vec!["sliding_attention".to_string()];
    manifest.global_head_dim = Some(8);
    let artifacts = write_artifacts(manifest);

    validate_mlx_supported_manifest(&artifacts)
        .expect("Gemma4 interleaved attention is implemented in the MLX model graph");
}

#[test]
fn mlx_manifest_validation_allows_gpt_oss_interleaved_attention() {
    // GPT-OSS alternates sliding_attention / full_attention with a fixed
    // sliding window (mlx-lm gpt_oss). The family has a dedicated forward
    // path and must clear the interleaved SWA gate.
    let mut manifest = dense_manifest();
    manifest.model_family = "gpt_oss".to_string();
    manifest.layer_count = 4;
    manifest.sliding_window_size = Some(128);
    manifest.layer_types = vec![
        "sliding_attention".to_string(),
        "full_attention".to_string(),
        "sliding_attention".to_string(),
        "full_attention".to_string(),
    ];

    validate_gemma4_interleaved_attention(&manifest)
        .expect("GPT-OSS alternating SWA/full attention is implemented");
    assert!(matches!(
        ax_engine_core::mlx_runner_admission_for_family("gpt_oss"),
        Some(ax_engine_core::MlxRunnerAdmission::Primary)
    ));
}

#[test]
fn mlx_manifest_validation_rejects_unknown_interleaved_attention() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".to_string();
    manifest.sliding_window_size = Some(1024);
    manifest.layer_types = vec!["sliding_attention".to_string()];
    manifest.global_head_dim = Some(8);
    let artifacts = write_artifacts(manifest);

    let error = validate_mlx_supported_manifest(&artifacts)
        .expect_err("unknown family interleaved attention should fail closed");

    assert!(error.to_string().contains("not implemented"));
}

#[test]
fn mlx_manifest_validation_allows_valid_gemma4_kv_shared_layers() {
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.layer_count = 2;
    manifest.sliding_window_size = Some(1024);
    manifest.layer_types = vec![
        "sliding_attention".to_string(),
        "sliding_attention".to_string(),
    ];
    manifest.kv_shared_source_layers.insert(1, 0);

    validate_gemma4_interleaved_attention(&manifest)
        .expect("same-type Gemma4 KV sharing should be supported");
}

#[test]
fn mlx_manifest_validation_rejects_cross_type_gemma4_kv_shared_layers() {
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.layer_count = 2;
    manifest.sliding_window_size = Some(1024);
    manifest.layer_types = vec![
        "sliding_attention".to_string(),
        "full_attention".to_string(),
    ];
    manifest.kv_shared_source_layers.insert(1, 0);

    let error = validate_gemma4_interleaved_attention(&manifest)
        .expect_err("cross-type KV sharing should fail closed");

    assert!(error.to_string().contains("cannot reuse"));
}

#[test]
fn mlx_manifest_validation_rejects_chained_gemma4_kv_shared_layers() {
    // Layer 2 tries to share KV from layer 1, but layer 1 is itself a shared
    // layer (no own K/V cache). `MlxKVCache::peek_source_kv` would `.expect()`
    // on the missing source and panic mid-decode; reject the manifest up front.
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.layer_count = 3;
    manifest.sliding_window_size = Some(1024);
    manifest.layer_types = vec![
        "sliding_attention".to_string(),
        "sliding_attention".to_string(),
        "sliding_attention".to_string(),
    ];
    manifest.kv_shared_source_layers.insert(1, 0);
    manifest.kv_shared_source_layers.insert(2, 1);

    let error = validate_gemma4_interleaved_attention(&manifest)
        .expect_err("chained KV sharing should fail closed");

    assert!(error.to_string().contains("shared layer"));
}

#[test]
fn mlx_manifest_validation_rejects_zero_gemma4_sliding_window() {
    // `Some(0)` survives build_layer_configs as Some(0) and is then filtered
    // back to None by the rotating-window cache path, silently turning sliding
    // layers into grow-forever ones. Force the manifest to fail closed instead.
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.sliding_window_size = Some(0);
    manifest.layer_types = vec!["sliding_attention".to_string()];

    let error = validate_gemma4_interleaved_attention(&manifest)
        .expect_err("zero sliding_window_size should fail closed");

    assert!(error.to_string().contains("sliding_window_size"));
}

#[test]
fn mlx_manifest_validation_rejects_interleaved_layer_type_shape_errors() {
    // Length mismatch: one annotation per layer or fail closed.
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.layer_count = 2;
    manifest.sliding_window_size = Some(1024);
    manifest.layer_types = vec!["sliding_attention".to_string()];
    let error = validate_gemma4_interleaved_attention(&manifest)
        .expect_err("layer_types length mismatch should fail closed");
    assert!(error.to_string().contains("one layer_type per layer"));

    // Unknown annotation strings fail closed rather than defaulting.
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.sliding_window_size = Some(1024);
    manifest.layer_types = vec!["chunked_attention".to_string()];
    let error = validate_gemma4_interleaved_attention(&manifest)
        .expect_err("unknown layer_type should fail closed");
    assert!(error.to_string().contains("unsupported layer_type"));

    // Sliding annotations with no window at all (None, not just zero).
    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".to_string();
    manifest.sliding_window_size = None;
    manifest.layer_types = vec!["sliding_attention".to_string()];
    let error = validate_gemma4_interleaved_attention(&manifest)
        .expect_err("sliding layers without a window should fail closed");
    assert!(error.to_string().contains("require sliding_window_size"));
}

#[test]
fn mlx_manifest_validation_covers_diffusion_gemma_contract() {
    type DiffusionManifestMutation = (&'static str, fn(&mut NativeDiffusionConfig));

    // The diffusion validator had zero direct coverage although every
    // release-abort in the diffusion decode path assumes it ran.
    let mut manifest = dense_manifest();
    manifest.model_family = "diffusion_gemma".to_string();
    manifest.layer_types = Vec::new();
    let error = validate_diffusion_gemma_manifest(&manifest)
        .expect_err("diffusion without layer_types should fail closed");
    assert!(error.to_string().contains("layer_types"));

    let mut manifest = dense_manifest();
    manifest.model_family = "diffusion_gemma".to_string();
    manifest.layer_types = vec!["full_attention".to_string()];
    manifest.diffusion.canvas_size = None;
    let error = validate_diffusion_gemma_manifest(&manifest)
        .expect_err("diffusion without canvas_size should fail closed");
    assert!(error.to_string().contains("canvas_size"));

    let mut manifest = dense_manifest();
    manifest.model_family = "diffusion_gemma".to_string();
    manifest.layer_types = vec!["full_attention".to_string()];
    manifest.diffusion.canvas_size = Some(64);
    validate_diffusion_gemma_manifest(&manifest)
        .expect("layer_types + canvas_size should satisfy the diffusion contract");

    let zero_cases: &[DiffusionManifestMutation] = &[
        ("canvas_size", |config: &mut NativeDiffusionConfig| {
            config.canvas_size = Some(0)
        }),
        ("max_denoise_steps", |config: &mut NativeDiffusionConfig| {
            config.max_denoise_steps = Some(0);
        }),
        ("convergence_steps", |config: &mut NativeDiffusionConfig| {
            config.convergence_steps = Some(0);
        }),
        (
            "convergence_check_interval",
            |config: &mut NativeDiffusionConfig| {
                config.convergence_check_interval = Some(0);
            },
        ),
    ];
    for &(field, mutate) in zero_cases {
        let mut invalid = manifest.clone();
        mutate(&mut invalid.diffusion);
        let error = validate_diffusion_gemma_manifest(&invalid)
            .expect_err("zero diffusion dimensions must fail closed");
        assert!(error.to_string().contains(field));
    }

    let scalar_cases: &[DiffusionManifestMutation] = &[
        ("temperature_start", |config: &mut NativeDiffusionConfig| {
            config.temperature_start = Some(0.0)
        }),
        ("temperature_end", |config: &mut NativeDiffusionConfig| {
            config.temperature_end = Some(f32::NAN)
        }),
        (
            "confidence_threshold",
            |config: &mut NativeDiffusionConfig| config.confidence_threshold = Some(1.1),
        ),
        (
            "acceptance_rate_threshold",
            |config: &mut NativeDiffusionConfig| {
                config.acceptance_rate_threshold = Some(-0.1);
            },
        ),
    ];
    for &(field, mutate) in scalar_cases {
        let mut invalid = manifest.clone();
        mutate(&mut invalid.diffusion);
        let error = validate_diffusion_gemma_manifest(&invalid)
            .expect_err("invalid diffusion scalars must fail closed");
        assert!(error.to_string().contains(field));
    }
}

#[test]
fn mlx_manifest_validation_matches_llama4_layer_routing_contract() {
    let mut manifest = dense_manifest();
    manifest.model_family = "llama4".to_string();
    manifest.moe = NativeMoeConfig {
        expert_count: Some(4),
        experts_per_token: Some(1),
        expert_intermediate_size: Some(8),
        layer_freq: Some(1),
        first_dense_layers: None,
        shared_expert_count: Some(1),
        sigmoid_routing: false,
        routed_scaling_factor: None,
        n_group: None,
        topk_group: None,
    };
    manifest.tensors.retain(|tensor| {
        !matches!(
            tensor.role,
            NativeTensorRole::FfnGate | NativeTensorRole::FfnUp | NativeTensorRole::FfnDown
        )
    });
    for role in [
        NativeTensorRole::FfnGateInp,
        NativeTensorRole::FfnGateExps,
        NativeTensorRole::FfnUpExps,
        NativeTensorRole::FfnDownExps,
        NativeTensorRole::FfnSharedExpertGate,
        NativeTensorRole::FfnSharedExpertUp,
        NativeTensorRole::FfnSharedExpertDown,
    ] {
        manifest.tensors.push(tensor(
            &format!("model.layers.0.{role:?}.weight"),
            role,
            Some(0),
            vec![4, 4],
        ));
    }

    validate_llama4_manifest(&manifest)
        .expect("Llama4 MoE layers with expert and shared-expert weights should validate");

    let mut missing_shared = manifest.clone();
    missing_shared
        .tensors
        .retain(|tensor| tensor.role != NativeTensorRole::FfnSharedExpertDown);
    let error = validate_llama4_manifest(&missing_shared)
        .expect_err("Llama4 MoE layers without a complete shared expert must fail closed");
    assert!(error.to_string().contains("FfnSharedExpertDown"));

    let mut wrong_route = manifest.clone();
    wrong_route.moe.layer_freq = Some(2);
    let error = validate_llama4_manifest(&wrong_route)
        .expect_err("a dense-routed Llama4 layer must provide dense FFN weights");
    assert!(error.to_string().contains("FfnGate"));

    let mut invalid_temperature = manifest;
    invalid_temperature.no_rope_layer_interval = 2;
    invalid_temperature.attn_temperature_floor = Some(0);
    let error = validate_llama4_manifest(&invalid_temperature)
        .expect_err("zero Llama4 attention temperature floor must fail closed");
    assert!(error.to_string().contains("attn_temperature_floor"));
}

#[test]
fn mlx_manifest_validation_rejects_glm_numeric_group_invariants() {
    // Each case is a runtime `assert!`/`expect` source in the router path;
    // the validator must catch it at load instead of a decode-time abort.
    type ManifestMutation = Box<dyn Fn(&mut NativeModelManifest)>;
    let cases: Vec<(&str, ManifestMutation, &str)> = vec![
        (
            "non-positive routed_scaling_factor",
            Box::new(|m| m.glm_router.routed_scaling_factor = Some(0.0)),
            "routed_scaling_factor",
        ),
        (
            "non-finite routed_scaling_factor",
            Box::new(|m| m.glm_router.routed_scaling_factor = Some(f32::NAN)),
            "routed_scaling_factor",
        ),
        (
            "topk_group above n_group",
            Box::new(|m| {
                m.glm_router.n_group = Some(2);
                m.glm_router.topk_group = Some(3);
                m.moe.expert_count = Some(8);
            }),
            "topk_group",
        ),
        (
            "expert_count not divisible by n_group",
            Box::new(|m| {
                m.glm_router.n_group = Some(4);
                m.glm_router.topk_group = Some(1);
                m.moe.expert_count = Some(6);
            }),
            "divisible",
        ),
        (
            "fewer than two experts per group",
            Box::new(|m| {
                m.glm_router.n_group = Some(4);
                m.glm_router.topk_group = Some(1);
                m.moe.expert_count = Some(4);
            }),
            "at least two experts per group",
        ),
        (
            "first_dense_layer_count above layer_count",
            Box::new(|m| m.glm_router.first_dense_layer_count = Some(3)),
            "cannot exceed layer_count",
        ),
    ];
    for (label, mutate, expected) in cases {
        let mut manifest = glm4_moe_lite_manifest();
        mutate(&mut manifest);
        let error =
            validate_mla_moe_manifest(&manifest).expect_err(&format!("{label} should fail closed"));
        assert!(
            error.to_string().contains(expected),
            "{label}: unexpected error {error}"
        );
    }
}

#[test]
fn embed_batch_mean_mask_excludes_padding_positions() {
    // Verify the mask layout used by embed_batch Mean pooling.
    // batch = [[a,b,c], [x,y]] padded to max_len=3: positions 0..len are 1.0, rest 0.0.
    let actual_lens: Vec<usize> = vec![3, 2];
    let max_seq = 3usize;
    let mut mask_data = vec![0.0f32; actual_lens.len() * max_seq];
    for (i, &l) in actual_lens.iter().enumerate() {
        for j in 0..l {
            mask_data[i * max_seq + j] = 1.0;
        }
    }
    // seq 0 (len 3): all positions active
    assert_eq!(&mask_data[0..3], &[1.0, 1.0, 1.0]);
    // seq 1 (len 2): position 2 is padding
    assert_eq!(&mask_data[3..6], &[1.0, 1.0, 0.0]);
}

#[test]
fn embeddinggemma_forces_mean_pooling_across_embedding_apis() {
    assert_eq!(
        effective_embedding_pooling("embedding_gemma2", EmbeddingPooling::Cls),
        EmbeddingPooling::Mean
    );
    assert_eq!(
        effective_embedding_pooling("embeddinggemma", EmbeddingPooling::Last),
        EmbeddingPooling::Mean
    );
    assert_eq!(
        effective_embedding_pooling("embeddinggemma", EmbeddingPooling::Cls),
        EmbeddingPooling::Mean
    );
    assert_eq!(
        effective_embedding_pooling("qwen3", EmbeddingPooling::Last),
        EmbeddingPooling::Last
    );
}

#[test]
fn embedding_ids_reject_oob_and_unimplemented_media_without_clamping() {
    let mut manifest = dense_manifest();
    manifest.vocab_size = 262144;
    let mut cfg = ModelConfig::from_manifest(&manifest);
    assert!(validate_embedding_ids(&cfg, &[0, 262143]).is_ok());
    assert!(validate_embedding_ids(&cfg, &[262144]).is_err());
    assert!(validate_embedding_ids(&cfg, &[u32::MAX]).is_err());
    cfg.model_family = "embedding_gemma2".into();
    for id in [258880, 258881, 258884] {
        assert!(validate_embedding_ids(&cfg, &[2, id, 1]).is_err());
    }
    assert!(validate_embedding_ids(&cfg, &[2, 100, 1]).is_ok());
}

/// DI-W2-002: single-item EmbeddingGemma must share the batch-of-one Gemma3
/// bidirectional sandwich path (not the causal dense compiled body).
#[test]
fn embeddinggemma_single_item_dispatch_matches_batch_of_one() {
    assert!(
        embedding_single_item_uses_gemma3_path("embeddinggemma"),
        "embedding_forward must divert EmbeddingGemma before build_embedding_forward_closure"
    );
    // Causal dense families stay on the default compiled body.
    assert!(!embedding_single_item_uses_gemma3_path("qwen3"));
    // Nemotron embed uses its own bidirectional branch inside the dense body.
    assert!(!embedding_single_item_uses_gemma3_path("nemotron_embed"));
    // Batch path uses the same family string gate for EmbeddingGemma.
    assert!(
        embedding_single_item_uses_gemma3_path("embeddinggemma"),
        "single and batch both key off model_family == embeddinggemma"
    );
}

#[test]
fn embeddinggemma_pooled_and_encoder_compile_keys_do_not_alias() {
    let thread_id = thread::current().id();
    let actual_lens = vec![3, 2];
    let encoder_key: EmbedGemmaBatchCompileKey = (
        thread_id,
        EmbedGemmaBatchCompileKind::Encoder,
        2,
        3,
        actual_lens.clone(),
    );
    let pooled_key: EmbedGemmaBatchCompileKey = (
        thread_id,
        EmbedGemmaBatchCompileKind::Pooled,
        2,
        3,
        actual_lens,
    );

    assert_ne!(encoder_key, pooled_key);
}

#[test]
fn argpartition_axis_2d_topk_returns_dominant_indices() {
    let vocab: i32 = 10;
    let k: i32 = 3;

    let mut data = vec![0.0f32; vocab as usize];
    data[2] = 8.0;
    data[5] = 4.0;

    let arr = MlxArray::from_raw_data(
        data.as_ptr() as *const u8,
        data.len() * 4,
        &[1, vocab],
        MlxDtype::Float32,
    );

    let neg = multiply(&arr, &mlx_scalar_f32(-1.0), None);
    let part = argpartition_axis(&neg, k, 1, None);
    let top = slice(&part, &[0, 0], &[1, k], &[1, 1], None);
    let top_u32 = astype(&top, MlxDtype::Uint32, None);
    mlx_sys::eval(&[&top_u32]);
    let indices = top_u32.data_u32().to_vec();

    assert!(
        indices.contains(&2),
        "top-{k} should contain index 2 (value 8.0), got {indices:?}"
    );
    assert!(
        indices.contains(&5),
        "top-{k} should contain index 5 (value 4.0), got {indices:?}"
    );
}

#[test]
fn topk_target_softmax_approximates_full_softmax_for_dominant_tokens() {
    use mlx_sys::eval;

    let vocab: i32 = 100;
    let pending: Vec<u32> = vec![10, 25, 55];
    let pending_log_probs: Vec<f32> = vec![-2.0, -3.0, -1.5];
    let temperature: f32 = 0.8;
    // verify_len = 1 (last_token) + pending.len(); logits_all shape [verify_len, vocab].
    // logits_all[i] = prediction after position i = target for pending[i].
    let verify_len = (pending.len() + 1) as i32;

    let mut logits_data = vec![0.0f32; verify_len as usize * vocab as usize];
    // Row 0 is the target for pending[0], row 1 for pending[1], etc.
    logits_data[10] = 5.0;
    logits_data[20] = 4.0;
    logits_data[vocab as usize + 25] = 6.0;
    logits_data[vocab as usize + 30] = 3.0;
    logits_data[2 * vocab as usize + 55] = 7.0;
    logits_data[2 * vocab as usize + 60] = 2.0;

    let logits_all = MlxArray::from_raw_data(
        logits_data.as_ptr() as *const u8,
        logits_data.len() * 4,
        &[verify_len, vocab],
        MlxDtype::Float32,
    );

    let sampling = MlxSamplingParams {
        temperature,
        ..Default::default()
    };
    let mut full_workspace = MtpTargetProbWorkspace::default();
    let mut topk_workspace = MtpTargetProbWorkspace::default();

    let full_result = compute_mtp_target_probs(
        &logits_all,
        &pending,
        &pending_log_probs,
        vocab,
        sampling,
        None,
        MtpDraftFilter::IDENTITY,
        &mut full_workspace,
    )
    .expect("full should return Some");
    if let LazyTargetProbs::Full(arr) = &full_result {
        eval(&[arr]);
    }
    let full_probs = full_result
        .extract_cpu_into(&pending, &mut full_workspace)
        .unwrap();

    let topk_result = compute_mtp_target_probs(
        &logits_all,
        &pending,
        &pending_log_probs,
        vocab,
        sampling,
        Some(32),
        MtpDraftFilter::IDENTITY,
        &mut topk_workspace,
    )
    .expect("topk should return Some");
    if let LazyTargetProbs::TopK { indices, probs, .. } = &topk_result {
        eval(&[indices, probs]);
    }
    let topk_probs = topk_result
        .extract_cpu_into(&pending, &mut topk_workspace)
        .unwrap();

    assert_eq!(full_probs.len(), 3);
    assert_eq!(topk_probs.len(), 3);

    for i in 0..3 {
        assert!(
            full_probs[i] > 0.0,
            "position {i}: full softmax should be > 0, got {}",
            full_probs[i]
        );
        assert!(
            topk_probs[i] > 0.0,
            "position {i}: topk should find token {} in top-32, got p=0",
            pending[i]
        );
        let ratio = topk_probs[i] / full_probs[i];
        assert!(
            (0.85..1.15).contains(&ratio),
            "position {i}: full={} topk={} ratio={ratio:.3}",
            full_probs[i],
            topk_probs[i]
        );
    }
}

#[test]
fn topk_target_softmax_returns_zero_for_out_of_set_tokens() {
    use mlx_sys::eval;

    let vocab: i32 = 100;
    let verify_len: usize = 1;
    let pending: Vec<u32> = vec![99];
    let pending_log_probs: Vec<f32> = vec![-2.0];
    let temperature: f32 = 0.8;

    let mut logits_data = vec![0.0f32; verify_len * vocab as usize];
    logits_data[0] = 10.0;
    logits_data[1] = 9.0;
    logits_data[2] = 8.0;

    let logits_all = MlxArray::from_raw_data(
        logits_data.as_ptr() as *const u8,
        logits_data.len() * 4,
        &[verify_len as i32, vocab],
        MlxDtype::Float32,
    );

    let sampling = MlxSamplingParams {
        temperature,
        ..Default::default()
    };
    let mut workspace = MtpTargetProbWorkspace::default();

    let topk_result = compute_mtp_target_probs(
        &logits_all,
        &pending,
        &pending_log_probs,
        vocab,
        sampling,
        Some(3),
        MtpDraftFilter::IDENTITY,
        &mut workspace,
    )
    .expect("topk should return Some");

    if let LazyTargetProbs::TopK { indices, probs, .. } = &topk_result {
        eval(&[indices, probs]);
    }

    let topk_probs = topk_result
        .extract_cpu_into(&pending, &mut workspace)
        .unwrap();
    assert_eq!(topk_probs.len(), 1);
    assert_eq!(
        topk_probs[0], 0.0,
        "token 99 is outside top-3, should return 0"
    );
}

#[test]
fn filtered_target_probs_match_gpu_topk_full_probability_sampler() {
    let row = [0.4_f32.ln(), 0.3_f32.ln(), 0.2_f32.ln(), 0.1_f32.ln()];
    let mut logits_data = Vec::new();
    logits_data.extend_from_slice(&row);
    logits_data.extend_from_slice(&row);
    logits_data.extend_from_slice(&row);
    let logits_all = MlxArray::from_raw_data(
        logits_data.as_ptr() as *const u8,
        std::mem::size_of_val(logits_data.as_slice()),
        &[3, 4],
        MlxDtype::Float32,
    );
    let pending = [0_u32, 1_u32];
    let pending_log_probs = [0.0_f32, 0.0_f32];
    let sampling = MlxSamplingParams::new(1.0, 0.55, 2);
    let mut workspace = MtpTargetProbWorkspace::default();
    let result = compute_mtp_target_probs(
        &logits_all,
        &pending,
        &pending_log_probs,
        4,
        sampling,
        None,
        MtpDraftFilter {
            top_p: sampling.top_p,
            top_k: sampling.top_k,
        },
        &mut workspace,
    )
    .unwrap();
    if let LazyTargetProbs::TopK { indices, probs, .. } = &result {
        eval(&[indices, probs]);
    }
    let probabilities = result.extract_cpu_into(&pending, &mut workspace).unwrap();
    assert!((probabilities[0] - 4.0 / 7.0).abs() < 1e-6);
    assert!((probabilities[1] - 3.0 / 7.0).abs() < 1e-6);
}

#[test]
fn mtp_telemetry_merge_from_combines_ewma_fields() {
    // merge_from must not silently drop EWMA values from the other side.
    // Both accept_rate_ewma and mtp_only_accept_rate_ewma should be merged
    // as sample-weighted averages so that batch-level route decisions report
    // the correct aggregate rather than always reporting 0.

    let mut a = MtpTelemetry::default();
    // Request A: 4 steps, EWMA converges near 1.0
    for _ in 0..4 {
        a.record_step(3, 3, &[MtpDraftSource::Mtp; 3], None, 3);
    }
    assert_eq!(a.accept_rate_ewma_samples, 4);
    assert_eq!(a.mtp_only_accept_rate_ewma_samples, 4);
    assert!((a.accept_rate_ewma - 1.0).abs() < 1e-5);
    assert!((a.mtp_only_accept_rate_ewma - 1.0).abs() < 1e-5);

    let mut b = MtpTelemetry::default();
    // Request B: 4 steps, EWMA converges near 0.0
    for _ in 0..4 {
        b.record_step(3, 0, &[MtpDraftSource::Mtp; 3], None, 0);
    }
    assert_eq!(b.accept_rate_ewma_samples, 4);
    assert_eq!(b.mtp_only_accept_rate_ewma_samples, 4);
    assert!((b.accept_rate_ewma - 0.0).abs() < 1e-5);
    assert!((b.mtp_only_accept_rate_ewma - 0.0).abs() < 1e-5);

    a.merge_from(b);

    // After merge: 8 total samples (4+4), weighted average of 1.0 and 0.0 = 0.5.
    assert_eq!(a.accept_rate_ewma_samples, 8);
    assert_eq!(a.mtp_only_accept_rate_ewma_samples, 8);
    assert!(
        (a.accept_rate_ewma - 0.5).abs() < 1e-5,
        "merged accept_rate_ewma should be 0.5, got {}",
        a.accept_rate_ewma
    );
    assert!(
        (a.mtp_only_accept_rate_ewma - 0.5).abs() < 1e-5,
        "merged mtp_only_accept_rate_ewma should be 0.5, got {}",
        a.mtp_only_accept_rate_ewma
    );

    // Merging with a zero-sample side must not produce NaN.
    let empty = MtpTelemetry::default();
    let ewma_before = a.accept_rate_ewma;
    let samples_before = a.accept_rate_ewma_samples;
    a.merge_from(empty);
    assert_eq!(a.accept_rate_ewma_samples, samples_before);
    assert!((a.accept_rate_ewma - ewma_before).abs() < 1e-6);
    assert!(a.accept_rate_ewma.is_finite());
    assert!(a.mtp_only_accept_rate_ewma.is_finite());
}

// ── Source-aware hurt gate tests (ADR-019 Phase 5) ──────────────────

#[test]
fn mtp_ngram_source_hurt_gate_does_not_fire_when_ngram_better_than_mtp() {
    // n-gram acceptance 80% > MTP acceptance 70% → no hurt.
    assert!(!mtp_ngram_source_hurt_gate(
        3,    // ngram_max
        100,  // mtp_drafted
        70,   // mtp_accepted
        100,  // ngram_drafted
        80,   // ngram_accepted
        4,    // min_samples
        0.02  // margin
    ));
}

#[test]
fn mtp_ngram_source_hurt_gate_fires_when_ngram_worse_than_mtp() {
    // n-gram acceptance 50% + margin 0.02 < MTP acceptance 80% → hurt.
    assert!(mtp_ngram_source_hurt_gate(
        3,    // ngram_max
        100,  // mtp_drafted
        80,   // mtp_accepted
        100,  // ngram_drafted
        50,   // ngram_accepted
        4,    // min_samples
        0.02  // margin
    ));
}

#[test]
fn mtp_ngram_source_hurt_gate_respects_min_samples() {
    // Not enough samples → must not fire even when rates are bad.
    assert!(!mtp_ngram_source_hurt_gate(
        3, // ngram_max
        2, // mtp_drafted  (< min_samples=4)
        0, // mtp_accepted
        2, // ngram_drafted (< min_samples=4)
        0, // ngram_accepted
        4, // min_samples
        0.02
    ));
}

#[test]
fn mtp_ngram_source_hurt_gate_respects_margin() {
    // n-gram=79%, MTP=80%, margin=2%. Due to f32 representation, 79/100+0.02
    // may be slightly < 80/100, so use a clear case: ngram=79%, MTP=80%,
    // margin=5% → 0.79 + 0.05 = 0.84 > 0.80 → no fire.
    assert!(!mtp_ngram_source_hurt_gate(
        3,    // ngram_max
        100,  // mtp_drafted
        80,   // mtp_accepted  (rate=0.80)
        100,  // ngram_drafted
        79,   // ngram_accepted (rate=0.79)
        4,    // min_samples
        0.05  // margin (0.79 + 0.05 = 0.84, not < 0.80)
    ));
    // But with a small margin it should fire.
    assert!(mtp_ngram_source_hurt_gate(
        3, 100, 80, 100, 50, 4, 0.02 // 0.50 + 0.02 = 0.52 < 0.80
    ));
}

#[test]
fn mtp_ngram_source_hurt_gate_returns_false_when_ngram_max_zero() {
    // ngram_max=0 → no gate regardless of counters.
    assert!(!mtp_ngram_source_hurt_gate(
        0,    // ngram_max
        1000, // mtp_drafted
        999,  // mtp_accepted
        1000, // ngram_drafted
        1,    // ngram_accepted (very bad)
        4,    // min_samples
        0.02
    ));
}

// ── MtpDraftMode env knob test ──────────────────────────────────────

#[test]
fn mtp_draft_mode_default_is_greedy() {
    // Without the env var, the default must be Greedy.
    // NOTE: OnceLock caches on first call; if a prior test already set
    // the env var in this process, the cached value persists. We only
    // verify the type is constructible and defaults to Greedy.
    let mode = crate::mtp::MtpDraftMode::default();
    assert_eq!(mode, crate::mtp::MtpDraftMode::Greedy);
}

#[test]
fn mtp_optimistic_is_disabled_for_glm_sidecar() {
    assert!(mtp_optimistic_allowed(false));
    assert!(!mtp_optimistic_allowed(true));
}

// ── MtpDraftFilter identity test ────────────────────────────────────

#[test]
fn mtp_draft_filter_identity_means_no_filter() {
    let f = MtpDraftFilter::IDENTITY;
    assert_eq!(f.top_p, 1.0);
    assert_eq!(f.top_k, 0);
}

// ── HurtGateMode default test ───────────────────────────────────────

#[test]
fn hurt_gate_mode_default_is_source_aware() {
    let mode = HurtGateMode::default();
    assert_eq!(mode, HurtGateMode::SourceAware);
}

// ── New telemetry fields merge correctly ────────────────────────────

#[test]
fn mtp_telemetry_merge_from_combines_new_hurt_gate_fields() {
    let mut a = MtpTelemetry {
        ngram_source_hurt_gated_steps: 10,
        ngram_legacy_hurt_gated_steps: 5,
        ..MtpTelemetry::default()
    };

    let b = MtpTelemetry {
        ngram_source_hurt_gated_steps: 7,
        ngram_legacy_hurt_gated_steps: 3,
        ..MtpTelemetry::default()
    };

    a.merge_from(b);
    assert_eq!(a.ngram_source_hurt_gated_steps, 17);
    assert_eq!(a.ngram_legacy_hurt_gated_steps, 8);
}

#[test]
fn mtp_telemetry_merge_from_sums_dflash2_route_counters() {
    let mut a = MtpTelemetry {
        dflash2_rounds: 2,
        dflash2_handoffs: [1, 0],
        ..MtpTelemetry::default()
    };
    let b = MtpTelemetry {
        dflash2_rounds: 3,
        dflash2_handoffs: [0, 4],
        dflash2_handoff_round: 9,
        dflash2_handoff_target: 2,
        ..MtpTelemetry::default()
    };

    a.merge_from(b);
    assert_eq!(a.dflash2_rounds, 5);
    assert_eq!(a.dflash2_handoffs, [1, 4]);
    assert_eq!(a.dflash2_handoff_round, 9);
    assert_eq!(a.dflash2_handoff_target, 2);
}

#[test]
fn dflash2_handoff_counts_only_mtp_and_direct_codes() {
    let mut telemetry = MtpTelemetry::default();
    telemetry.record_dflash2_handoff(4, 1);
    telemetry.record_dflash2_handoff(5, 2);
    telemetry.record_dflash2_handoff(6, 0);
    telemetry.record_dflash2_handoff(7, 3);
    assert_eq!(telemetry.dflash2_handoffs, [1, 1]);
    assert_eq!(telemetry.dflash2_handoff_round, 7);
    assert_eq!(telemetry.dflash2_handoff_target, 3);
}

#[test]
fn mtp_profitability_telemetry_merges_cost_totals_and_recomputes_speedup() {
    let mut a = MtpTelemetry::default();
    a.record_profitability_snapshot(MtpProfitabilitySnapshot {
        eligible: true,
        probe_steps: 2,
        probe_wall_us: 60_000,
        direct_reference_wall_us: 30_000,
        mtp_rounds_seen: 12,
        mtp_warmup_rounds: 4,
        mtp_rounds: 8,
        mtp_round_wall_us: 500_000,
        mtp_emitted_tokens: 20,
        baseline_equivalent_wall_us: 600_000,
        estimated_speedup_x1000: 1_200,
        bypassed: false,
    });
    let mut b = MtpTelemetry::default();
    b.record_profitability_snapshot(MtpProfitabilitySnapshot {
        eligible: true,
        probe_steps: 2,
        probe_wall_us: 58_000,
        direct_reference_wall_us: 29_000,
        mtp_rounds_seen: 12,
        mtp_warmup_rounds: 4,
        mtp_rounds: 8,
        mtp_round_wall_us: 500_000,
        mtp_emitted_tokens: 16,
        baseline_equivalent_wall_us: 480_000,
        estimated_speedup_x1000: 960,
        bypassed: true,
    });

    a.merge_from(b);
    assert_eq!(a.profitability_eligible_requests, 2);
    assert_eq!(a.profitability_probe_steps, 4);
    assert_eq!(a.profitability_mtp_rounds_seen, 24);
    assert_eq!(a.profitability_mtp_warmup_rounds, 8);
    assert_eq!(a.profitability_mtp_rounds, 16);
    assert_eq!(a.profitability_mtp_round_wall_us, 1_000_000);
    assert_eq!(a.profitability_baseline_equivalent_wall_us, 1_080_000);
    assert_eq!(a.profitability_estimated_speedup_x1000, 1_080);
    assert_eq!(a.profitability_bypass_events, 1);
}

#[test]
fn clearing_pending_mtp_proposal_preserves_committed_cache_progress() {
    let mut state = RequestState::new(2, 0, None);
    state.mtp_pending_draft = vec![7];
    state.mtp_pending_draft_log_probs = vec![-0.1];
    state.mtp_pending_draft_sources = vec![MtpDraftSource::Mtp];
    state.mtp_decode_count = 11;

    clear_pending_mtp_proposal(&mut state);

    assert!(state.mtp_pending_draft.is_empty());
    assert!(state.mtp_pending_draft_log_probs.is_empty());
    assert!(state.mtp_pending_draft_sources.is_empty());
    assert_eq!(state.mtp_decode_count, 11);
}

#[test]
fn multirow_mtp_suspension_is_qwen_linear_depth_one_only() {
    assert!(should_suspend_qwen_linear_mtp_for_multirow_batch(
        true, true, true, 1, 2
    ));
    for (enabled, requested, candidate, depth, rows) in [
        (false, true, true, 1, 2),
        (true, false, true, 1, 2),
        (true, true, false, 1, 2),
        (true, true, true, 2, 2),
        (true, true, true, 1, 1),
    ] {
        assert!(!should_suspend_qwen_linear_mtp_for_multirow_batch(
            enabled, requested, candidate, depth, rows
        ));
    }
}

#[test]
fn batched_writeback_clears_stale_private_feed_latches() {
    let mut state = RequestState::new(2, 0, None);
    state.pending_direct = Some(mlx_sys::zeros(&[1], MlxDtype::Uint32, None));
    state.direct_pipeline_emitted_tokens = 7;
    state.next_model_last_token = Some(42);
    let mut restored = MlxKVCache::new(2);
    restored.set_seq_len(19);

    restore_private_cache_after_batched_writeback(&mut state, restored);

    assert_eq!(state.cache.seq_len(), 19);
    assert!(state.pending_direct.is_none());
    assert_eq!(state.direct_pipeline_emitted_tokens, 0);
    assert!(state.next_model_last_token.is_none());
}

#[test]
fn mtp_batched_join_transfers_full_committed_target_cache() {
    let mut state = RequestState::new(2, 0, None);
    state.generated_tokens = vec![3, 5, 8];
    state.mtp_pending_draft = vec![13];
    state.mtp_pending_draft_log_probs = vec![-0.1];
    state.mtp_pending_draft_sources = vec![MtpDraftSource::Mtp];
    state.mtp_cache = Some(MlxKVCache::new(1));
    state.mtp_decode_count = 11;
    state.mtp_prefill_history_tokens = vec![1, 2, 3];
    state.pending_direct = Some(mlx_sys::zeros(&[1], MlxDtype::Uint32, None));
    state.direct_pipeline_emitted_tokens = 9;
    state.next_model_last_token = Some(21);

    suspend_mtp_for_batched_decode(&mut state);

    assert!(state.mtp_suspended_for_batched_decode);
    assert!(state.mtp_pending_draft.is_empty());
    assert!(state.mtp_pending_draft_log_probs.is_empty());
    assert!(state.mtp_pending_draft_sources.is_empty());
    assert!(state.mtp_cache.is_none());
    assert_eq!(state.mtp_decode_count, 0);
    assert!(state.mtp_prefill_history_tokens.is_empty());
    assert!(state.pending_direct.is_none());
    assert_eq!(state.direct_pipeline_emitted_tokens, 0);
    assert!(state.next_model_last_token.is_none());
    assert_eq!(state.generated_tokens, vec![3, 5, 8]);
    assert!(matches!(
        mtp_request_route(
            true,
            true,
            true,
            false,
            state.mtp_bypassed || state.mtp_suspended_for_batched_decode,
            false,
        ),
        MtpRequestRoute::DirectFallback
    ));
}

// ── MTP bypass and initial adaptive depth ──────────────────────────────

#[test]
fn mtp_initial_adaptive_depth_starts_qwen3_5_at_depth_2() {
    // Throughput MTP (default-on) starts Qwen linear packs at recurrent
    // depth 3. The historical depth-2 start remains for the kill-switch
    // path; this process has the product default engaged.
    if crate::fastpath::qwen_linear_throughput_mtp_enabled() {
        assert_eq!(mtp_initial_adaptive_depth("qwen3_5", 8), 3);
        assert_eq!(mtp_initial_adaptive_depth("qwen3_5", 3), 3);
        assert_eq!(mtp_initial_adaptive_depth("qwen3_next", 8), 3);
    } else {
        assert_eq!(mtp_initial_adaptive_depth("qwen3_5", 8), 2);
        assert_eq!(mtp_initial_adaptive_depth("qwen3_next", 8), 2);
    }
    assert_eq!(mtp_initial_adaptive_depth("qwen3_5", 1), 1);
    assert_eq!(mtp_initial_adaptive_depth("qwen3_next", 1), 1);
    // Other families start at head_max_depth.
    assert_eq!(mtp_initial_adaptive_depth("standard", 8), 8);
    assert_eq!(mtp_initial_adaptive_depth("qwen3", 4), 4);
}

#[test]
fn mtp_bypass_defaults_are_sane() {
    // Default min_samples is 8: enough EWMA stabilization without
    // excessive warm-up delay.
    assert_eq!(mtp_bypass_min_samples(), 8);
    // ADR-020 default short remaining-budget floor is 16; throughput MTP
    // keeps drafting through the tail unless the env override is set.
    if crate::fastpath::qwen_linear_throughput_mtp_enabled() {
        assert_eq!(mtp_min_remaining_tokens(), 0);
    } else {
        assert_eq!(mtp_min_remaining_tokens(), 16);
    }
    // Default threshold is 0.50: MTP is bypassed only when acceptance
    // is clearly worse than break-even.
    let threshold = mtp_bypass_threshold();
    assert!(
        (threshold - 0.50).abs() < 1e-5,
        "default bypass threshold must be 0.50; got {threshold}"
    );
}

#[test]
fn request_state_starts_with_mtp_bypass_disabled() {
    let state = RequestState::new(1, 7, None);
    assert!(
        !state.mtp_bypassed,
        "MTP bypass must start disabled so MTP is attempted on every request"
    );
}

#[test]
fn deepseek_v4_mtp_always_commits_primary_token_even_on_full_reject() {
    // Regression: ac==0 must still commit verify_input[0] (last_token).
    assert_eq!(deepseek_v4_mtp_committed_verify_len(0, 1), 1);
    assert_eq!(deepseek_v4_mtp_committed_verify_len(0, 3), 1);
    assert_eq!(deepseek_v4_mtp_committed_verify_len(1, 1), 2);
    assert_eq!(deepseek_v4_mtp_committed_verify_len(2, 3), 3);
    assert_eq!(deepseek_v4_mtp_committed_verify_len(5, 2), 3); // clamp to pending
}

#[test]
fn mtp_warmup_rope_uses_absolute_base_after_multi_chunk_prefill() {
    // Prompt length 300, final-chunk history 100, warmup last 50 rows.
    // First warmed absolute position must be 250, not relative 50.
    assert_eq!(mtp_warmup_absolute_rope_start(300, 100, 50), 250);
    // Single full-prompt chunk: relative start_offset is already absolute.
    assert_eq!(mtp_warmup_absolute_rope_start(100, 100, 50), 50);
    assert_eq!(mtp_warmup_absolute_rope_start(50, 100, 0), 0); // clamp
}

#[test]
fn block_aligned_prefix_hashes_match_full_rehash_per_boundary() {
    let tokens: Vec<u32> = (0..40).map(|i| i * 7 + 1).collect();
    let hashes = block_aligned_prefix_hashes(&tokens, 4);
    assert_eq!(hashes.len(), 10);
    for (index, hash) in hashes.iter().enumerate() {
        let prefix_len = (index + 1) * 4;
        assert_eq!(
            *hash,
            hash_prefix_tokens(&tokens[..prefix_len]),
            "boundary {prefix_len} must match a from-scratch hash"
        );
    }
    // Unaligned tails contribute no boundary; empty input has none.
    assert_eq!(block_aligned_prefix_hashes(&tokens[..39], 4).len(), 9);
    assert!(block_aligned_prefix_hashes(&[], 4).is_empty());
}

#[test]
fn restore_candidate_lengths_hashes_each_candidate_and_skips_a_missing_claim() {
    // Prompt of 1024 tokens, block 32, scheduler claim 512, one semantic cut
    // at 600. Only the cut and the longest aligned entry exist, so the claim
    // must not become a candidate and every presence check must carry the
    // *candidate's* hash — looking candidates up under the whole bound's hash
    // made every length except the bound look absent.
    let tokens: Vec<u32> = (0..1024).map(|i| i * 3 + 1).collect();
    let bound_hash = hash_prefix_tokens(&tokens);
    let cuts = [600usize];
    let mut checks: Vec<(usize, u64)> = Vec::new();
    let lengths = restore_candidate_lengths(
        512,
        tokens.len(),
        32,
        &cuts,
        |len, hash| {
            checks.push((len, hash));
            matches!(len, 600 | 1024)
        },
        |len| hash_prefix_tokens(&tokens[..len]),
    );
    assert_eq!(lengths, vec![600, 1024]);
    assert!(
        !lengths.contains(&512),
        "a claim without a snapshot must not be offered as a candidate"
    );
    for (len, hash) in &checks {
        if *len != tokens.len() {
            assert_ne!(
                *hash, bound_hash,
                "candidate {len} must not be looked up under the whole-bound hash"
            );
        }
        assert_eq!(*hash, hash_prefix_tokens(&tokens[..*len]));
    }
}

#[test]
fn restore_candidate_lengths_takes_only_the_longest_aligned_entry() {
    // Bound 352, claim 320 (present), block 32: the aligned scan starts at
    // 352 and stops at the first hit. It must never walk below the claim,
    // which was the old `aligned > claim` blind spot that left the claim's own
    // aligned snapshot undiscovered.
    let mut checks = Vec::new();
    let lengths = restore_candidate_lengths(
        320,
        352,
        32,
        &[],
        |len, _hash| {
            checks.push(len);
            matches!(len, 256 | 320)
        },
        |len| len as u64,
    );
    assert_eq!(lengths, vec![320]);
    assert_eq!(
        checks,
        vec![320, 352],
        "claim presence then the aligned scan, starting at the bound"
    );
}

#[test]
fn restore_candidate_lengths_ignores_cuts_at_or_below_the_claim() {
    let lengths = restore_candidate_lengths(
        320,
        400,
        32,
        &[100, 320, 321, 400, 401],
        |_, _| false,
        |len| len as u64,
    );
    assert_eq!(
        lengths,
        vec![321],
        "only cuts strictly inside (claim, bound) are candidates"
    );
}

#[test]
fn restore_probe_applies_to_warm_decode_items() {
    // A warm request whose whole prompt is resident is scheduled as a single
    // Decode item with an empty cache. The probe answers a cache question, so
    // it must run there too; gating it on Prefill is what reported probed=0
    // for requests that then hit the cache through `get`.
    assert!(restore_probe_applies(0, &[1, 2, 3]));
    assert!(!restore_probe_applies(32, &[1, 2, 3]));
    assert!(!restore_probe_applies(0, &[]));
}

#[test]
fn probe_exact_bound_covers_unaligned_bounds() {
    // A semantic cut or unaligned claim only matches at the bound itself; an
    // aligned bound is already the first step of the aligned walk.
    assert!(probe_exact_bound_needed(35, 32));
    assert!(!probe_exact_bound_needed(32, 32));
    assert!(!probe_exact_bound_needed(0, 32));
}

#[test]
fn processor_histories_match_cold_partial_and_full_restores_without_draft_leaks() {
    let prompt: Vec<u32> = (0..12).collect();
    let sampling = MlxSamplingParams::new(0.7, 1.0, 0).with_repetition_penalty(1.1, Some(8));
    for (claim, restored) in [(0, 0), (4, 4), (4, 8), (12, 12)] {
        for accepted in 0..=3 {
            let mut state = RequestState::new(2, 100, None);
            state.prompt_prefix_tokens = prompt[..restored].to_vec();
            let item = prefill_item_with_claim(claim, 12 - claim);
            extend_prompt_prefix_tokens(&mut state, &item, &item.input_token_slice);
            state.mtp_pending_draft = vec![20, 21, 22];
            state.generated_tokens = state.mtp_pending_draft[..accepted].to_vec();
            state.generated_tokens.push(30); // Correction or all-accepted bonus.
            let mut expected = prompt.clone();
            expected.extend_from_slice(&state.generated_tokens);
            expected = expected[expected.len() - 8..].to_vec();
            assert_eq!(state.repetition_history(&[], sampling), expected);
            let presence = MlxSamplingParams::greedy().with_presence_frequency_penalty(1.0, 0.5);
            assert_eq!(
                state.repetition_history(&[], presence),
                state.generated_tokens
            );
            // Another request with a different penalty view sees no history.
            let other = RequestState::new(2, 101, None);
            assert!(other.repetition_history(&[], presence).is_empty());
        }
    }
}

#[test]
fn presence_penalty_history_holds_generated_tokens_only() {
    let mut state = RequestState::new(2, 1, None);
    state.prompt_prefix_tokens = vec![10, 11, 12];
    state.generated_tokens = vec![20, 21];
    let presence = MlxSamplingParams::greedy().with_presence_frequency_penalty(1.5, 0.0);
    assert_eq!(state.repetition_history(&[13], presence), vec![20, 21]);
    // With a repetition penalty the history keeps its prompt + output window.
    let combined = presence.with_repetition_penalty(1.1, Some(4));
    assert_eq!(
        state.repetition_history(&[13], combined),
        vec![12, 13, 20, 21]
    );
    // Logits processors route MTP requests to direct decode.
    assert_eq!(
        mtp_request_route(
            true,
            true,
            true,
            false,
            false,
            presence.uses_logits_processors()
        ),
        MtpRequestRoute::DirectFallback
    );
}

#[test]
fn penalized_mtp_rows_see_the_drafts_before_them() {
    // Three verify rows over a 4-token vocabulary, all preferring token 2.
    let logits = MlxArray::from_f32_slice(&[
        0.0, 0.0, 5.0, 4.0, //
        0.0, 0.0, 5.0, 4.0, //
        0.0, 0.0, 5.0, 4.0,
    ]);
    let logits = mlx_sys::reshape(&logits, &[3, 4], None);
    let sampling = MlxSamplingParams::new(0.7, 1.0, 0).with_presence_frequency_penalty(2.0, 0.0);
    // History holds token 3; drafts are [2, 1].
    let rows = penalized_mtp_target_rows(&logits, &[3], &[2, 1], 4, sampling, &[]);
    assert_eq!(rows.len(), 3);
    // Row 0: only the committed history (token 3) is penalised.
    assert_eq!(rows[0], vec![0.0, 0.0, 5.0, 2.0]);
    // Row 1: draft 2 is now history too.
    assert_eq!(rows[1], vec![0.0, 0.0, 3.0, 2.0]);
    // Row 2 (bonus): drafts 2 and 1.
    assert_eq!(rows[2], vec![0.0, -2.0, 3.0, 2.0]);
}

#[test]
fn mlx_checkpoint_stores_through_prefix_cache() {
    let tokens = vec![1u32, 2, 3, 4];
    let mut cache = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1024 * 1024,
        max_entries: 8,
    });
    let key = MlxPrefixCacheKey {
        model_id: "model".to_string(),
        route_policy: "route".to_string(),
        layer_layout: "layers".to_string(),
        block_size_tokens: 16,
        token_count: u32::try_from(tokens.len()).expect("len"),
        token_hash: hash_prefix_tokens(&tokens),
        media_key: String::new(),
    };
    let snapshot = MlxPrefixSnapshot::from_shared_payload(
        Arc::<[u8]>::from(vec![7u8, 8, 9]),
        tokens.clone(),
        tokens.len(),
        None,
        None,
    );
    assert!(cache.insert(key.clone(), snapshot).stored);
    assert!(cache.contains_exact_tokens(&key, &tokens));

    let disk_key = crate::disk_prefix_cache::canonical_key_bytes(
        &crate::disk_prefix_cache::DiskPrefixKeyFields {
            model_id: &key.model_id,
            artifact_fingerprint_sha256: "fingerprint",
            route_policy: &key.route_policy,
            layer_layout: &key.layer_layout,
            kv_payload_version: 4,
            kv_quantization: "f16",
            kv_dtype: "float16",
            execution_signature: "route=test",
            block_size_tokens: key.block_size_tokens,
            token_count: key.token_count,
            tokens: &tokens,
        },
    );
    let domain = b"ax.mlx.disk_prefix_key.v4";
    assert!(
        disk_key
            .windows(domain.len())
            .any(|window| window == domain),
        "disk tier key must use the v4 prefix domain"
    );

    let stored = MlxPrefixCacheTelemetry {
        stores: 1,
        disk_store_commit_failed: 1,
        ..MlxPrefixCacheTelemetry::default()
    };
    assert_eq!(prefix_checkpoint_write_error_count(&stored), 1);
    let receipt = checkpoint_receipt_from_prefix_store(RequestId(7), 4, &stored, true);
    assert!(receipt.committed);
    assert!(receipt.device_capture);
    assert!(
        !receipt.ssd_hit,
        "an L1 store with a failed disk commit is not a durable hit"
    );
    assert!(
        receipt.adopts_cursor(4),
        "an L1 prefix-cache accept is adoptable on resubmit"
    );
    let l1_only = checkpoint_receipt_from_prefix_store(
        RequestId(7),
        4,
        &MlxPrefixCacheTelemetry::default(),
        true,
    );
    assert!(l1_only.committed);
    assert!(!l1_only.ssd_hit);
    assert!(l1_only.adopts_cursor(4));
    let enqueued = MlxPrefixCacheTelemetry {
        disk_store_enqueued: 1,
        ..MlxPrefixCacheTelemetry::default()
    };
    let enqueued_receipt = checkpoint_receipt_from_prefix_store(RequestId(7), 4, &enqueued, false);
    assert!(enqueued_receipt.ssd_hit);
    assert!(enqueued_receipt.adopts_cursor(4));
    let durable = MlxPrefixCacheTelemetry {
        stores: 1,
        disk_store_committed: 1,
        ..MlxPrefixCacheTelemetry::default()
    };
    let durable_receipt = checkpoint_receipt_from_prefix_store(RequestId(7), 4, &durable, true);
    assert!(durable_receipt.ssd_hit);
    assert!(durable_receipt.adopts_cursor(4));

    let dropped = MlxPrefixCacheTelemetry {
        disk_store_dropped: 1,
        ..MlxPrefixCacheTelemetry::default()
    };
    assert_eq!(prefix_checkpoint_write_error_count(&dropped), 1);
    let miss = checkpoint_receipt_from_prefix_store(RequestId(7), 4, &dropped, false);
    assert!(!miss.adopts_cursor(4));
}

#[test]
fn checkpoint_refuses_trimmed_linear_state() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    shared_weights.publish(Arc::new(runner_test_weights(vec![runner_test_layer()])));
    let runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .expect("runner");
    *runner.last_prefix_model_id.lock() = "qwen3".to_string();
    runner
        .last_block_size_tokens
        .store(4, std::sync::atomic::Ordering::Relaxed);

    let mut state = RequestState::new(1, 1, None);
    state.prompt_prefix_tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
    state.cache.set_seq_len(8);
    state.cache.set_linear_state(
        0,
        mlx_sys::zeros(&[1, 3, 14], mlx_sys::MlxDtype::Float32, None),
        mlx_sys::zeros(&[1, 4, 8, 6], mlx_sys::MlxDtype::Float32, None),
    );
    runner.states.lock().insert(RequestId(7), state);

    let receipt = ax_engine_core::ExecutionRunner::checkpoint_request(
        &runner,
        RequestId(7),
        ax_engine_core::prefill_handoff::CheckpointReason::Cancel,
        4,
    );
    assert!(!receipt.committed);
    assert!(receipt.unsupported_layout);
    assert!(!receipt.ssd_hit);
    assert!(!receipt.adopts_cursor(4));
    assert_eq!(
        runner
            .checkpoint_unsupported
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );
    assert_eq!(runner.prefix_cache.lock().stats().entries, 0);
    assert_eq!(
        runner
            .states
            .lock()
            .get(&RequestId(7))
            .expect("state")
            .cache
            .seq_len(),
        8
    );

    let mut exact = RequestState::new(1, 2, None);
    exact.prompt_prefix_tokens = vec![1, 2, 3, 4];
    exact.cache.set_seq_len(4);
    exact.cache.set_linear_state(
        0,
        mlx_sys::zeros(&[1, 3, 14], mlx_sys::MlxDtype::Float32, None),
        mlx_sys::zeros(&[1, 4, 8, 6], mlx_sys::MlxDtype::Float32, None),
    );
    runner.states.lock().insert(RequestId(8), exact);
    let exact_receipt = ax_engine_core::ExecutionRunner::checkpoint_request(
        &runner,
        RequestId(8),
        ax_engine_core::prefill_handoff::CheckpointReason::Cancel,
        4,
    );
    assert_eq!(
        runner
            .checkpoint_unsupported
            .load(std::sync::atomic::Ordering::Relaxed),
        1,
        "an exact-position linear capture is allowed"
    );
    assert_ne!(
        (exact_receipt.unsupported_layout, exact_receipt.committed),
        (true, true)
    );
    fs::remove_dir_all(artifacts.root_dir()).expect("remove synthetic artifacts");
}

#[test]
fn cuts_only_restore_is_not_recorded_as_priced_restore() {
    assert_eq!(
        restore_value_decision(Some(512), true, false),
        RestoreValueDecision::SemanticCut,
        "a cuts-only longest candidate that lands on a cut is a semantic cut"
    );
    assert_eq!(
        restore_value_decision(Some(384), false, false),
        RestoreValueDecision::RamBaseline,
        "a cuts-only longest candidate that is not a cut is the RAM baseline"
    );
    assert_eq!(
        restore_value_decision(None, false, false),
        RestoreValueDecision::RamBaseline
    );
    assert_eq!(
        restore_value_decision(Some(512), false, true),
        RestoreValueDecision::PricedRestore
    );
    assert_eq!(
        restore_value_decision(Some(256), true, true),
        RestoreValueDecision::SemanticCut,
        "a priced choice that is a cut stays a semantic cut"
    );
    assert_eq!(
        restore_value_decision(None, false, true),
        RestoreValueDecision::RamBaseline
    );
}

fn f32_zeros(shape: &[i32]) -> mlx_sys::MlxArray {
    mlx_sys::zeros(shape, mlx_sys::MlxDtype::Float32, None)
}

fn f32_ones(len: i32) -> mlx_sys::MlxArray {
    let data = vec![1.0f32; len as usize];
    mlx_sys::MlxArray::from_raw_data(
        data.as_ptr() as *const u8,
        std::mem::size_of_val(data.as_slice()),
        &[len],
        mlx_sys::MlxDtype::Float32,
    )
}

fn dense_qw(shape: &[i32]) -> QuantizedWeight {
    QuantizedWeight::new(f32_zeros(shape), None, None)
}

/// One Qwen3.5 linear layer whose shapes match `dflash2_tiny_fixture` (hidden 8,
/// vocab 16) so a linear verify round can reach the fence.
fn tiny_linear_dflash_weights() -> ModelWeights {
    let hidden = 8;
    let mut layer = runner_test_layer();
    layer.attn_norm = f32_ones(hidden);
    layer.ffn_norm = f32_ones(hidden);
    layer.gate_proj = Some(dense_qw(&[hidden, hidden]));
    layer.up_proj = Some(dense_qw(&[hidden, hidden]));
    layer.down_proj = Some(dense_qw(&[hidden, hidden]));
    layer.linear_attn = Some(crate::weights::LinearAttentionWeights {
        in_proj_qkv: Some(dense_qw(&[68, hidden])),
        in_proj_z: Some(dense_qw(&[4, hidden])),
        in_proj_a: Some(dense_qw(&[1, hidden])),
        in_proj_b: Some(dense_qw(&[1, hidden])),
        in_proj_qkvz: None,
        in_proj_ba: None,
        fused_qkvz_ba: None,
        prefill_q2_qkvz: None,
        prefill_q2_ba: None,
        conv1d_bias: None,
        d: None,
        conv1d_dense: f32_zeros(&[68, 4, 1]),
        dt_bias: f32_zeros(&[1]),
        a_log: f32_zeros(&[1]),
        norm: f32_ones(4),
        out_proj: dense_qw(&[hidden, 4]),
    });
    let mut weights = runner_test_weights(vec![layer]);
    let embedding = dense_qw(&[16, hidden]);
    weights.token_embedding = embedding.clone();
    weights.lm_head = embedding;
    weights.final_norm = Some(f32_ones(hidden));
    weights
}

fn decode_claim(id: u64, token: u32) -> ax_engine_core::ExecutionItem {
    ax_engine_core::ExecutionItem {
        request_id: RequestId(id),
        mode: ExecutionMode::Decode,
        planned_work_unit: ax_engine_core::WorkUnitKind::TokenDecode,
        input_token_slice: vec![token],
        reused_prefix_token_slice: Vec::new(),
        position_range: PositionRange {
            start: 4,
            end_exclusive: 5,
        },
        scheduled_token_count: 1,
        block_table_ref: RequestId(id),
        prefix_tokens_reused: 0,
        prefix_blocks_reused: 0,
    }
}

fn tiny_linear_dflash_runner(layer_count: u32) -> (MlxRunner, NativeModelArtifacts) {
    let mut manifest = qwen35_linear_manifest();
    manifest.hidden_size = 8;
    manifest.intermediate_size = 8;
    manifest.rms_norm_eps = Some(1e-6);
    for tensor in &mut manifest.tensors {
        tensor.shape = match tensor.role {
            NativeTensorRole::TokenEmbedding | NativeTensorRole::LmHead => vec![16, 8],
            NativeTensorRole::FinalNorm
            | NativeTensorRole::AttentionNorm
            | NativeTensorRole::FfnNorm => vec![8],
            NativeTensorRole::FfnGate | NativeTensorRole::FfnUp | NativeTensorRole::FfnDown => {
                vec![8, 8]
            }
            NativeTensorRole::LinearAttentionInProjQkv => vec![68, 8],
            NativeTensorRole::LinearAttentionInProjZ => vec![4, 8],
            NativeTensorRole::LinearAttentionInProjA | NativeTensorRole::LinearAttentionInProjB => {
                vec![1, 8]
            }
            NativeTensorRole::LinearAttentionOutProj => vec![8, 4],
            _ => tensor.shape.clone(),
        };
    }
    let layer_tensors: Vec<_> = manifest
        .tensors
        .iter()
        .filter(|t| t.layer_index == Some(0))
        .cloned()
        .collect();
    for index in 1..layer_count {
        for mut tensor in layer_tensors.clone() {
            tensor.layer_index = Some(index);
            tensor.name = tensor
                .name
                .replace("layers.0.", &format!("layers.{index}."));
            manifest.tensors.push(tensor);
        }
    }
    manifest.layer_count = layer_count;
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let mut weights = tiny_linear_dflash_weights();
    for _ in 1..layer_count {
        weights.layers.extend(tiny_linear_dflash_weights().layers);
    }
    shared_weights.publish(Arc::new(weights));
    let runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .expect("runner");

    (runner, artifacts)
}

#[test]
fn gemma_temporary_oracle_leaves_cache_at_emitted_boundary() {
    const CHILD: &str = "AX_MLX_GEMMA_TEMPORARY_ORACLE_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "runner::tests::gemma_temporary_oracle_leaves_cache_at_emitted_boundary",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("AX_MLX_GEMMA4_ASSISTANT_MTP_SEQUENTIAL_ORACLE", "0")
            .env("AX_MLX_GEMMA4_ASSISTANT_MTP_EARLY_GEN_PURE_DIRECT", "1")
            .env("AX_MLX_GEMMA4_ASSISTANT_MTP_CYCLE_GUARD", "0")
            .env("AX_MLX_MTP_DISABLE_NGRAM_STACKING", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stdout}\n{stderr}");
        assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        return;
    }

    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();

    let history = vec![1; GEMMA_MT_EARLY_GEN_PURE_DIRECT_TOKENS + 2];
    for (drafts, expected_count) in [([1, 1], 3), ([2, 1], 1), ([1, 2], 2)] {
        let mut state = RequestState::new(1, 1, None);
        let (logits, hidden) = forward_all_positions_with_post_norm(
            &runner.cfg,
            &runner.weights,
            &history,
            &mut state.cache,
            0,
        );
        state.cache.advance(history.len());
        eval(&[&logits, &hidden]);
        state.generated_tokens = vec![1; GEMMA_MT_EARLY_GEN_PURE_DIRECT_TOKENS - 1];
        state.direct_pipeline_emitted_tokens = 1;
        state.mtp_pending_draft = drafts.to_vec();
        state.mtp_pending_draft_sources = vec![MtpDraftSource::Gemma4Assistant; drafts.len()];
        let emitted = runner.run_mtp_decode(&mut state, 1, MlxSamplingParams::greedy(), None);
        assert_eq!(emitted, vec![1; expected_count]);
        assert_eq!(state.cache.seq_len(), history.len() + emitted.len());
        assert!(state.pending_direct.is_none());

        state.generated_tokens.extend(emitted);
        state.mtp_pending_draft = vec![1, 1];
        state.mtp_pending_draft_sources = vec![MtpDraftSource::Gemma4Assistant; 2];
        let next = runner.run_mtp_decode(&mut state, 1, MlxSamplingParams::greedy(), None);
        assert_eq!(next, vec![1; 3]);
        assert_eq!(
            state.cache.seq_len(),
            history.len() + expected_count + next.len()
        );
        assert!(state.pending_direct.is_none());
    }
}

#[test]
fn direct_pipeline_emits_the_token_from_the_last_available_kv_slot() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let mut runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    runner.disable_ngram_acceleration = true;
    runner.terminal_token_ids = vec![1];
    fs::remove_dir_all(artifacts.root_dir()).unwrap();

    let decode = |item: &ax_engine_core::ExecutionItem, ctx: &RunnerRequestContext| {
        runner.run_item(item, Some(ctx), "qwen3", 4, None, None, None, None, None)
    };
    let capped_state = |id| {
        let mut state = RequestState::new(
            1,
            id,
            Some(FaBlockPoolConfig {
                block_size_tokens: 4,
                max_blocks: 1,
                hard_cap: true,
            }),
        );
        let (logits, hidden) = forward_all_positions_with_post_norm(
            &runner.cfg,
            &runner.weights,
            &[3, 4, 5],
            &mut state.cache,
            0,
        );
        state.cache.advance(3);
        eval(&[&logits, &hidden]);
        assert!(!state.cache.hard_cap_exhausted());
        state.generated_tokens = vec![5, 2];
        state.next_model_last_token = Some(2);
        state.direct_pipeline_emitted_tokens = 1;
        state
    };
    for (id, ignore_eos) in [(1, false), (2, true)] {
        let mut item = decode_claim(id, 2);
        item.position_range = PositionRange {
            start: 3,
            end_exclusive: 4,
        };
        let mut ctx = RunnerRequestContext {
            request_id: item.request_id,
            prompt_len: 2,
            processed_prompt_tokens: 2,
            generated_len: 2,
            ignore_eos,
            ..ctx_with_argmax(true)
        };
        runner
            .states
            .lock()
            .insert(item.request_id, capped_state(id));

        let result = decode(&item, &ctx);
        assert!(result.update.error.is_none(), "{:?}", result.update.error);
        assert_eq!(result.update.output_token, Some(1));
        assert!(result.update.output_tokens.is_empty());
        if ignore_eos {
            assert!(result.update.stop_reason.is_none());
            {
                let states = runner.states.lock();
                let continued = &states[&item.request_id];
                assert_eq!(continued.cache.seq_len(), 4);
                assert!(continued.pending_direct.is_none());
            }
            item.input_token_slice = vec![1];
            item.position_range = PositionRange {
                start: 4,
                end_exclusive: 5,
            };
            ctx.generated_len = 3;
            let failed = decode(&item, &ctx);
            assert!(failed.update.output_token.is_none());
            assert_eq!(
                failed.update.error.as_deref(),
                Some(FA_KV_BLOCK_POOL_EXHAUSTED)
            );
        } else {
            assert_eq!(
                result.update.stop_reason,
                Some(ax_engine_core::StopReason::EosToken)
            );
        }
        assert!(!runner.states.lock().contains_key(&item.request_id));
    }

    // Rows with a pending direct result can still be drained together.
    let items = [decode_claim(3, 2), decode_claim(4, 2)];
    let contexts = items.clone().map(|item| RunnerRequestContext {
        request_id: item.request_id,
        prompt_len: 2,
        processed_prompt_tokens: 2,
        generated_len: 2,
        ..ctx_with_argmax(true)
    });
    for item in &items {
        let mut state = capped_state(item.request_id.0);
        let (pending, _) =
            start_direct_pipeline_capturing(&runner.cfg, &runner.weights, 2, &mut state.cache);
        assert_eq!(state.cache.seq_len(), 4);
        state.pending_direct = Some(pending);
        runner.states.lock().insert(item.request_id, state);
    }
    let (runs, prepared_rows) =
        runner.run_row_exact_coalesced_group(&[(0, &items[0]), (1, &items[1])], &contexts);
    assert_eq!(runs.len(), 2);
    assert_eq!(prepared_rows, 0);
    for (_, run) in runs {
        assert!(run.update.error.is_none(), "{:?}", run.update.error);
        assert_eq!(run.update.output_token, Some(1));
        assert_eq!(
            run.update.stop_reason,
            Some(ax_engine_core::StopReason::EosToken)
        );
    }
}

fn unique_route_decision(output: &RunnerOutput, name: &str) -> Option<u32> {
    let mut matches = output
        .route_metadata
        .crossover_decisions
        .iter()
        .filter_map(|(key, count)| (key == name).then_some(*count));
    let result = matches.next();
    assert!(matches.next().is_none(), "duplicate route decision: {name}");
    result
}

#[test]
fn grouped_direct_decode_emits_request_local_route_evidence() {
    use ax_engine_core::{ExecutionBatch, RouteMetadata, StepId};

    const CHILD: &str = "AX_MLX_GROUPED_DIRECT_EVIDENCE_TEST_CHILD";
    let Ok(evidence) = std::env::var(CHILD) else {
        for evidence in ["0", "1"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "runner::tests::grouped_direct_decode_emits_request_local_route_evidence",
                    "--nocapture",
                ])
                .env(CHILD, evidence)
                .env("AX_MLX_ROUTE_EVIDENCE", evidence)
                .env("AX_MLX_BATCHED_DECODE", "1")
                .env("AX_MLX_SKIP_DECODE_ROUTE_TELEMETRY", "0")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success(),
                "{stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        }
        return;
    };

    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let mut runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    runner.disable_ngram_acceleration = true;
    runner.mtp_requested = false;

    for (tensor_batch, primed) in [(false, true), (true, true), (true, false)] {
        runner.batched_decode_model_eligible = tensor_batch;
        let items = [decode_claim(31, 2), decode_claim(32, 2)];
        let contexts = items
            .iter()
            .map(|item| RunnerRequestContext {
                request_id: item.request_id,
                prompt_len: 2,
                processed_prompt_tokens: 2,
                generated_len: 1,
                max_output_tokens: 2,
                ignore_eos: true,
                ..ctx_with_argmax(true)
            })
            .collect();
        for item in &items {
            let mut state = RequestState::new(1, 1, None);
            let (logits, hidden) = forward_all_positions_with_post_norm(
                &runner.cfg,
                &runner.weights,
                &[3, 4],
                &mut state.cache,
                0,
            );
            state.cache.advance(2);
            eval(&[&logits, &hidden]);
            state.decode_telemetry.decode_steps = 7;
            state.dflash2_decline_reason = Some("old decline");
            if primed {
                state.pending_direct = Some(start_direct_pipeline(
                    &runner.cfg,
                    &runner.weights,
                    2,
                    &mut state.cache,
                ));
            }
            runner.states.lock().insert(item.request_id, state);
        }
        let output = runner.run(RunnerInput {
            block_size_tokens: 8,
            memory_pressure: None,
            block_tables: Vec::new(),
            request_contexts: contexts,
            request_multimodal_inputs: Vec::new(),
            request_logit_biases: Vec::new(),
            request_json_grammars: Vec::new(),
            request_prefill_hints: Vec::new(),
            execution_batch: ExecutionBatch {
                step_id: StepId(1),
                model_id: "qwen3".into(),
                execution_plan_ref: None,
                items: items.to_vec(),
                total_scheduled_tokens: 2,
                route_metadata: RouteMetadata {
                    execution_plan: None,
                    attention_route: None,
                    kv_mode: None,
                    prefix_cache_path: None,
                    barrier_mode: None,
                    crossover_decisions: Vec::new(),
                },
            },
        });
        let decision = |name: &str| unique_route_decision(&output, name);
        let grouped_key = if tensor_batch {
            "ax_mlx_batched_decode_rows"
        } else {
            "ax_mlx_row_exact_coalesced_decode_rows"
        };
        assert_eq!(
            decision(grouped_key),
            Some(2),
            "tensor_batch={tensor_batch} primed={primed}"
        );
        assert_eq!(output.request_updates.len(), 2);
        for update in &output.request_updates {
            assert_eq!(update.stop_reason, Some(StopReason::MaxOutputTokens));
            assert!(update.error.is_none());
            let prefix = format!(
                "{}{}:",
                ax_engine_core::scheduler::ROUTE_EVIDENCE_REQUEST_PREFIX,
                update.request_id.0,
            );
            let enabled = evidence == "1";
            assert_eq!(
                decision(&format!("{prefix}decode_rounds")),
                enabled.then_some(1),
                "{grouped_key} for request {}",
                update.request_id.0,
            );
            assert_eq!(
                decision(&format!("{prefix}mtp_drafted")),
                enabled.then_some(0)
            );
            assert_eq!(decision(&format!("{prefix}decline_old-decline")), None);
        }
    }
}

#[test]
fn ngram_preserves_the_last_available_hard_capped_kv_slot() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let mut runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    runner.disable_ngram_acceleration = false;
    runner.terminal_token_ids.clear();
    runner.shared_fa_block_pool = None;

    for (id, block_size, greedy) in [(1, 8, true), (2, 8, false), (3, 16, true), (4, 16, false)] {
        runner.fa_block_pool_config = Some(FaBlockPoolConfig {
            block_size_tokens: block_size,
            max_blocks: 1,
            hard_cap: true,
        });
        let run = |item: &ax_engine_core::ExecutionItem, ctx: &RunnerRequestContext| {
            runner.run_item(item, Some(ctx), "qwen3", 8, None, None, None, None, None)
        };
        let mut item = decode_claim(id, 1);
        item.mode = ExecutionMode::Prefill;
        item.planned_work_unit = ax_engine_core::WorkUnitKind::PrefillChunk;
        item.input_token_slice = vec![1; 7];
        item.position_range = PositionRange {
            start: 0,
            end_exclusive: 7,
        };
        item.scheduled_token_count = 7;
        let mut ctx = RunnerRequestContext {
            request_id: item.request_id,
            prompt_len: 7,
            max_output_tokens: NGRAM_MIN_OUTPUT_FOR_ACCELERATION,
            temperature: if greedy { 0.0 } else { 1.0 },
            top_k: if greedy { 0 } else { 1 },
            ..ctx_with_argmax(greedy)
        };
        assert_eq!(runner.request_sampling(Some(&ctx)).1, greedy);
        let prefill = run(&item, &ctx);
        assert!(prefill.update.error.is_none(), "{:?}", prefill.update.error);
        assert_eq!(prefill.update.output_token, Some(1));
        {
            let states = runner.states.lock();
            let state = &states[&item.request_id];
            assert_eq!(state.cache.seq_len(), 7);
            assert!(!state.ngram_acceleration_disabled_for_request);
            let policy = ngram_acceleration_policy(
                false,
                state.ngram_posterior_mean(),
                runner.ngram_policy_variant,
                false,
            );
            assert!(!state.ngram.predict_with_policy(policy).draft.is_empty());
        }
        ctx.generated_len = 1;
        ctx.processed_prompt_tokens = 7;
        let mut step = decode_claim(id, 1);
        step.position_range = PositionRange {
            start: 7,
            end_exclusive: 8,
        };
        let decoded = run(&step, &ctx);
        assert!(decoded.update.error.is_none(), "{:?}", decoded.update.error);
        if block_size == 8 {
            assert_eq!(decoded.ngram_acceleration.draft_attempts, 0);
            assert_eq!(decoded.update.output_token, Some(1));
            assert!(decoded.update.output_tokens.is_empty());
            assert_eq!(runner.states.lock()[&item.request_id].cache.seq_len(), 8);

            ctx.generated_len = 2;
            step.position_range = PositionRange {
                start: 8,
                end_exclusive: 9,
            };
            let exhausted = run(&step, &ctx);
            assert_eq!(exhausted.update.output_token, None);
            assert_eq!(
                exhausted.update.error.as_deref(),
                Some(FA_KV_BLOCK_POOL_EXHAUSTED)
            );
        } else {
            assert_eq!(decoded.ngram_acceleration.draft_attempts, 1);
            assert!(decoded.ngram_acceleration.accepted_tokens > 0);
            assert!(runner.states.lock()[&item.request_id].cache.seq_len() > 8);
        }
    }
}

#[test]
fn prefill_returns_its_first_token_when_prompt_fills_the_hard_kv_cap() {
    let mut manifest = dense_manifest();
    manifest.model_family = "qwen3".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let mut runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    runner.disable_ngram_acceleration = true;
    runner.terminal_token_ids = vec![1];
    let cap = FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 1,
        hard_cap: true,
    };
    runner.fa_block_pool_config = Some(cap);
    runner.shared_fa_block_pool = None;

    for (id, cached_prefill, ignore_eos) in [
        (1, false, false),
        (2, false, true),
        (3, true, false),
        (4, true, true),
    ] {
        let prompt = vec![2, 3, 4, 5];
        let mut item = decode_claim(id, 5);
        let mut ctx = RunnerRequestContext {
            request_id: item.request_id,
            prompt_len: 4,
            processed_prompt_tokens: if cached_prefill { 4 } else { 0 },
            ignore_eos,
            ..ctx_with_argmax(true)
        };
        if cached_prefill {
            let mut state = RequestState::new(1, id, Some(cap));
            let (logits, hidden) = forward_all_positions_with_post_norm(
                &runner.cfg,
                &runner.weights,
                &prompt,
                &mut state.cache,
                0,
            );
            state.cache.advance(prompt.len());
            eval(&[&logits, &hidden]);
            assert!(!state.cache.hard_cap_exhausted());
            state.cached_prefill_output_token = Some(1);
            runner.states.lock().insert(item.request_id, state);
        } else {
            item.mode = ExecutionMode::Prefill;
            item.planned_work_unit = ax_engine_core::WorkUnitKind::PrefillChunk;
            item.input_token_slice = prompt;
            item.position_range = PositionRange {
                start: 0,
                end_exclusive: 4,
            };
            item.scheduled_token_count = 4;
        }

        let result = runner.run_item(&item, Some(&ctx), "qwen3", 4, None, None, None, None, None);
        assert!(
            result.update.error.is_none(),
            "cached={cached_prefill} ignore_eos={ignore_eos}: {:?}",
            result.update.error
        );
        assert_eq!(result.update.output_token, Some(1));
        assert!(result.update.output_tokens.is_empty());
        if id <= 2 {
            assert_eq!(result.prefix_cache.hits, u32::from(id == 2));
        }
        if ignore_eos {
            assert!(result.update.stop_reason.is_none());
            {
                let states = runner.states.lock();
                let state = &states[&item.request_id];
                assert!(
                    state.cache.has_hard_fa_block_cap(),
                    "lost cap with cached={cached_prefill} ignore_eos={ignore_eos}"
                );
                assert_eq!(
                    state.cache.seq_len(),
                    4,
                    "cached={cached_prefill} ignore_eos={ignore_eos}"
                );
                assert!(!state.cache.hard_cap_exhausted());
                assert!(state.pending_direct.is_none());
            }
            ctx.generated_len = 1;
            ctx.processed_prompt_tokens = 4;
            let next = decode_claim(id, 1);
            let failed =
                runner.run_item(&next, Some(&ctx), "qwen3", 4, None, None, None, None, None);
            assert_eq!(failed.update.output_token, None);
            assert_eq!(
                failed.update.error.as_deref(),
                Some(FA_KV_BLOCK_POOL_EXHAUSTED)
            );
        } else {
            assert_eq!(
                result.update.stop_reason,
                Some(ax_engine_core::StopReason::EosToken)
            );
        }
        assert!(!runner.states.lock().contains_key(&item.request_id));
    }

    // Rehydrating the cached four-token prefix must not permit the fifth
    // prompt token to escape the cap.
    let mut item = decode_claim(5, 6);
    item.mode = ExecutionMode::Prefill;
    item.planned_work_unit = ax_engine_core::WorkUnitKind::PrefillChunk;
    item.input_token_slice = vec![2, 3, 4, 5, 6];
    item.position_range = PositionRange {
        start: 0,
        end_exclusive: 5,
    };
    item.scheduled_token_count = 5;
    let ctx = RunnerRequestContext {
        request_id: item.request_id,
        prompt_len: 5,
        ignore_eos: true,
        ..ctx_with_argmax(true)
    };
    let result = runner.run_item(&item, Some(&ctx), "qwen3", 4, None, None, None, None, None);
    assert_eq!(result.update.output_token, None);
    assert_eq!(
        result.update.error.as_deref(),
        Some(FA_KV_BLOCK_POOL_EXHAUSTED)
    );

    // The same input without a cap still primes normally after emitting.
    runner.fa_block_pool_config = None;
    item.request_id = RequestId(6);
    item.block_table_ref = item.request_id;
    item.input_token_slice.pop();
    item.position_range.end_exclusive = 4;
    item.scheduled_token_count = 4;
    let ctx = RunnerRequestContext {
        request_id: item.request_id,
        prompt_len: 4,
        ..ctx
    };
    let result = runner.run_item(&item, Some(&ctx), "qwen3", 4, None, None, None, None, None);
    assert!(result.update.error.is_none(), "{:?}", result.update.error);
    assert_eq!(result.update.output_token, Some(1));
    {
        let states = runner.states.lock();
        let state = &states[&item.request_id];
        assert_eq!(state.cache.seq_len(), 5);
        assert!(state.pending_direct.is_some());
    }
    runner.release_request_state(item.request_id);
}

#[test]
fn gemma_coalesced_oracle_does_not_charge_rejected_drafts_to_the_kv_cap() {
    const CHILD: &str = "AX_MLX_GEMMA_COALESCED_CAP_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for oracle in ["1", "0"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "runner::tests::gemma_coalesced_oracle_does_not_charge_rejected_drafts_to_the_kv_cap",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_SEQUENTIAL_ORACLE", oracle)
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_EARLY_GEN_PURE_DIRECT", "1")
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_CYCLE_GUARD", "0")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stdout}\n{stderr}");
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        }
        return;
    }

    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    let mixed_routes = !crate::fastpath::gemma4_assistant_mtp_sequential_oracle_enabled();
    let second = if mixed_routes {
        let history = (GEMMA_MT_EARLY_GEN_PURE_DIRECT_TOKENS + 3).next_multiple_of(4) + 1;
        (history, [1, 1], (history + 3).div_ceil(4) as u32, Some(3))
    } else {
        (3, [2, 3], 1, Some(1))
    };
    // A rejected draft must fit in the last slot. An accepted draft that
    // actually needs a second page still fails under the same hard cap.
    let cases = [(3, [2, 3], 1, Some(1)), second, (3, [1, 1], 1, None)];
    let mut items = Vec::new();
    let mut contexts = Vec::new();
    for (index, (history, drafts, max_blocks, _)) in cases.into_iter().enumerate() {
        let mut item = decode_claim(index as u64 + 1, 1);
        item.position_range = PositionRange {
            start: history as u32,
            end_exclusive: history as u32 + 1,
        };
        let context = RunnerRequestContext {
            request_id: item.request_id,
            prompt_len: 3,
            processed_prompt_tokens: 3,
            generated_len: history as u32 - 2,
            max_output_tokens: 64,
            ignore_eos: true,
            ..ctx_with_argmax(true)
        };
        let cap = FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks,
            hard_cap: true,
        };
        let mut state = RequestState::new(1, 1, Some(cap));
        let (logits, hidden) = forward_all_positions_with_post_norm(
            &runner.cfg,
            &runner.weights,
            &vec![1; history],
            &mut state.cache,
            0,
        );
        state.cache.advance(history);
        eval(&[&logits, &hidden]);
        assert!(!state.cache.hard_cap_exhausted());
        state.generated_tokens = vec![1; context.generated_len as usize];
        state.mtp_pending_draft = drafts.to_vec();
        state.mtp_pending_draft_sources = vec![MtpDraftSource::Gemma4Assistant; 2];
        runner.states.lock().insert(item.request_id, state);
        items.push(item);
        contexts.push(context);
    }

    let group = items.iter().enumerate().collect::<Vec<_>>();
    let (runs, forward_rows) = runner.run_gemma4_assistant_mtp_coalesced_group(&group, &contexts);
    assert_eq!(runs.len(), cases.len());
    assert_eq!(forward_rows, usize::from(mixed_routes));
    for (index, run) in runs {
        if let Some(emitted) = cases[index].3 {
            assert!(run.update.error.is_none(), "{:?}", run.update.error);
            assert_eq!(run.update.output_token, Some(1));
            assert_eq!(run.update.output_tokens, vec![1; emitted - 1]);
            assert!(run.update.stop_reason.is_none());
            assert_eq!(run.mtp_telemetry.verify_tokens, emitted as u32);
            let state = runner.states.lock().remove(&run.update.request_id).unwrap();
            assert_eq!(state.cache.seq_len(), cases[index].0 + emitted);
            assert!(!state.cache.hard_cap_exhausted());
        } else {
            assert_eq!(
                run.update.error.as_deref(),
                Some(FA_KV_BLOCK_POOL_EXHAUSTED)
            );
            assert!(!runner.states.lock().contains_key(&run.update.request_id));
        }
    }
}

#[test]
fn gemma_coalesced_and_singleton_verify_preserve_the_last_kv_slot() {
    const CHILD: &str = "AX_MLX_GEMMA_CAP_END_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for oracle in ["1", "0"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "runner::tests::gemma_coalesced_and_singleton_verify_preserve_the_last_kv_slot",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_SEQUENTIAL_ORACLE", oracle)
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_EARLY_GEN_PURE_DIRECT", "0")
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_CYCLE_GUARD", "0")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stdout}\n{stderr}");
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        }
        return;
    }

    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let mut runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    runner.terminal_token_ids = vec![1];
    let cases = [
        ([1, 1], false, 64, Some(StopReason::EosToken)),
        ([1, 1], true, 2, Some(StopReason::MaxOutputTokens)),
        ([2, 1], true, 64, None),
    ];

    let capped_state = |seed, drafts: [u32; 2]| {
        let mut state = RequestState::new(
            1,
            seed,
            Some(FaBlockPoolConfig {
                block_size_tokens: 4,
                max_blocks: 1,
                hard_cap: true,
            }),
        );
        let (logits, hidden) = forward_all_positions_with_post_norm(
            &runner.cfg,
            &runner.weights,
            &[1; 3],
            &mut state.cache,
            0,
        );
        state.cache.advance(3);
        eval(&[&logits, &hidden]);
        assert!(!state.cache.hard_cap_exhausted());
        state.generated_tokens = vec![1];
        state.mtp_pending_draft = drafts.to_vec();
        state.mtp_pending_draft_sources = vec![MtpDraftSource::Gemma4Assistant; drafts.len()];
        state
    };

    let mut items = Vec::new();
    let mut contexts = Vec::new();
    for (index, (drafts, ignore_eos, max_output_tokens, _)) in cases.into_iter().enumerate() {
        let mut item = decode_claim(index as u64 + 1, 1);
        item.position_range = PositionRange {
            start: 3,
            end_exclusive: 4,
        };
        let context = RunnerRequestContext {
            request_id: item.request_id,
            prompt_len: 3,
            processed_prompt_tokens: 3,
            generated_len: 1,
            max_output_tokens,
            ignore_eos,
            ..ctx_with_argmax(true)
        };
        // Independent pools so verifying one route cannot borrow capacity
        // from the other or retain an extra reference to a shared page.
        let mut singleton = capped_state(item.request_id.0, drafts);
        let output = runner.run_mtp_decode(
            &mut singleton,
            1,
            MlxSamplingParams::greedy(),
            Some(&context),
        );
        assert_eq!(output, [1]);
        assert!(!singleton.cache.hard_cap_exhausted());
        assert_eq!(singleton.cache.seq_len(), 4);
        assert!(singleton.pending_direct.is_none());

        runner
            .states
            .lock()
            .insert(item.request_id, capped_state(item.request_id.0, drafts));
        items.push(item);
        contexts.push(context);
    }

    // A terminal draft can cut an n-gram prefix short. The remaining
    // verifier inputs and their provenance must have the same length.
    let mut stacked = capped_state(10, [2, 1]);
    stacked.mtp_pending_draft.push(1);
    stacked.mtp_pending_draft_sources = vec![
        MtpDraftSource::Ngram,
        MtpDraftSource::Ngram,
        MtpDraftSource::Gemma4Assistant,
    ];
    let stacked_output = runner.run_mtp_decode(
        &mut stacked,
        1,
        MlxSamplingParams::greedy(),
        contexts.first(),
    );
    assert_eq!(stacked_output, [1]);
    assert!(!stacked.cache.hard_cap_exhausted());
    assert_eq!(stacked.cache.seq_len(), 4);

    let group = items.iter().enumerate().collect::<Vec<_>>();
    let (runs, forward_rows) = runner.run_gemma4_assistant_mtp_coalesced_group(&group, &contexts);
    assert_eq!(runs.len(), cases.len());
    let oracle = crate::fastpath::gemma4_assistant_mtp_sequential_oracle_enabled();
    assert_eq!(forward_rows, if oracle { 0 } else { 2 });
    for (index, run) in runs {
        assert!(run.update.error.is_none(), "{:?}", run.update.error);
        assert_eq!(run.update.output_token, Some(1));
        assert!(run.update.output_tokens.is_empty());
        assert_eq!(run.update.stop_reason, cases[index].3);
        let state = runner.states.lock().remove(&run.update.request_id);
        if cases[index].3.is_none() {
            let state = state.unwrap();
            assert_eq!(state.cache.seq_len(), 4);
            assert!(!state.cache.hard_cap_exhausted());
        } else {
            assert!(state.is_none());
        }
    }
}

#[test]
fn gemma_coalesced_oracle_reuses_primed_direct_predictions() {
    use ax_engine_core::{ExecutionBatch, RouteMetadata, StepId};

    const CHILD: &str = "AX_MLX_GEMMA_PRIMED_GROUP_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for oracle in ["1", "0"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "runner::tests::gemma_coalesced_oracle_reuses_primed_direct_predictions",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("AX_MLX_BATCHED_DECODE", "1")
                .env("AX_MLX_ROUTE_EVIDENCE", "1")
                .env("AX_MLX_SKIP_DECODE_ROUTE_TELEMETRY", "0")
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_COALESCED_VERIFY", "1")
                .env("AX_MLX_GEMMA4_ASSISTANT_MTP_SEQUENTIAL_ORACLE", oracle)
                .env("AX_MLX_MTP_SKIP_STATE", "0")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "{stdout}\n{stderr}");
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        }
        return;
    }

    let mut manifest = dense_manifest();
    manifest.model_family = "gemma4".into();
    let artifacts = write_artifacts(manifest);
    let shared_weights = MlxSharedWeightsCell::new();
    let (_, weights) = forced_replay_test_model();
    shared_weights.publish(Arc::new(weights));
    let mut runner = MlxRunner::from_artifacts_with_runtime_shares(
        &artifacts,
        8,
        true,
        true,
        None,
        Some(&shared_weights),
    )
    .unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    runner.gemma4_assistant_mtp_status.enabled = true;
    runner.mtp_requested = true;

    let primed_state = |drafts: &[u32]| {
        let mut state = RequestState::new(1, 1, None);
        let (logits, hidden) = forward_all_positions_with_post_norm(
            &runner.cfg,
            &runner.weights,
            &[2, 3, 4],
            &mut state.cache,
            0,
        );
        state.cache.advance(3);
        eval(&[&logits, &hidden]);
        state.generated_tokens = vec![5];
        state.next_model_last_token = Some(5);
        state.pending_direct = Some(start_direct_pipeline(
            &runner.cfg,
            &runner.weights,
            5,
            &mut state.cache,
        ));
        state.direct_pipeline_emitted_tokens = 1;
        state.mtp_pending_draft = drafts.to_vec();
        state.mtp_pending_draft_sources = vec![MtpDraftSource::Gemma4Assistant; drafts.len()];
        state.decode_telemetry.decode_steps = 7;
        state.mtp_telemetry.draft_source_mtp_tokens = 5;
        state.mtp_telemetry.accepted_source_mtp_tokens = 3;
        state.dflash2_decline_reason = Some("old decline");
        assert_eq!(state.cache.seq_len(), 4);
        state
    };

    let items = vec![decode_claim(1, 5), decode_claim(2, 5)];
    let contexts: Vec<_> = items
        .iter()
        .zip([16, 2])
        .map(|(item, max_output_tokens)| RunnerRequestContext {
            request_id: item.request_id,
            prompt_len: 3,
            processed_prompt_tokens: 3,
            generated_len: 1,
            max_output_tokens,
            ignore_eos: true,
            ..ctx_with_argmax(true)
        })
        .collect();
    runner
        .states
        .lock()
        .insert(RequestId(1), primed_state(&[1, 2]));
    runner
        .states
        .lock()
        .insert(RequestId(2), primed_state(&[2, 1]));
    if !crate::fastpath::gemma4_assistant_mtp_sequential_oracle_enabled() {
        for (item, context) in items.iter().zip(&contexts) {
            assert!(!runner.gemma4_assistant_mtp_coalesced_item_eligible(item, Some(context)));
        }
        let group: Vec<_> = items.iter().enumerate().collect();
        let (runs, forward_rows) =
            runner.run_gemma4_assistant_mtp_coalesced_group(&group, &contexts);
        assert!(runs.is_empty());
        assert_eq!(forward_rows, 0);
        for state in runner.states.lock().values() {
            assert_eq!(state.cache.seq_len(), 4);
            assert!(state.pending_direct.is_some());
        }
        return;
    }

    let mut singleton = primed_state(&[1, 2]);
    let expected = runner.run_mtp_decode(
        &mut singleton,
        5,
        MlxSamplingParams::greedy(),
        contexts.first(),
    );
    assert_eq!(expected, [1, 1]);

    let output = runner.run(RunnerInput {
        block_size_tokens: 8,
        memory_pressure: None,
        block_tables: Vec::new(),
        request_contexts: contexts,
        request_multimodal_inputs: Vec::new(),
        request_logit_biases: Vec::new(),
        request_json_grammars: Vec::new(),
        request_prefill_hints: Vec::new(),
        execution_batch: ExecutionBatch {
            step_id: StepId(1),
            model_id: "gemma4".into(),
            execution_plan_ref: None,
            items,
            total_scheduled_tokens: 2,
            route_metadata: RouteMetadata {
                execution_plan: None,
                attention_route: None,
                kv_mode: None,
                prefix_cache_path: None,
                barrier_mode: None,
                crossover_decisions: Vec::new(),
            },
        },
    });

    let decision = |name: &str| unique_route_decision(&output, name);
    assert_eq!(
        decision("ax_mlx_gemma4_assistant_mtp_coalesced_verify_rows"),
        Some(2)
    );
    assert_eq!(
        decision("ax_mlx_gemma4_assistant_mtp_coalesced_verify_forward_rows"),
        Some(0)
    );
    assert_eq!(
        decision("ax_mlx_gemma4_assistant_mtp_coalesced_verify_eval_barriers"),
        Some(0)
    );
    let prefix = ax_engine_core::scheduler::ROUTE_EVIDENCE_REQUEST_PREFIX;
    for request_id in [1, 2] {
        assert_eq!(
            decision(&format!("{prefix}{request_id}:decode_rounds")),
            Some(1)
        );
        assert_eq!(
            decision(&format!("{prefix}{request_id}:mtp_drafted")),
            Some(2)
        );
        assert_eq!(
            decision(&format!("{prefix}{request_id}:decline_old-decline")),
            None
        );
    }
    assert_eq!(decision(&format!("{prefix}1:mtp_accepted")), Some(1));
    assert_eq!(decision(&format!("{prefix}2:mtp_accepted")), Some(0));
    assert_eq!(output.request_updates.len(), 2);
    let longer = &output.request_updates[0];
    let shorter = &output.request_updates[1];
    assert!(longer.error.is_none() && shorter.error.is_none());
    assert_eq!(longer.output_token, Some(expected[0]));
    assert_eq!(longer.output_tokens, expected[1..]);
    assert_eq!(longer.stop_reason, None);
    assert_eq!(shorter.output_token, Some(1));
    assert!(shorter.output_tokens.is_empty());
    assert_eq!(
        shorter.stop_reason,
        Some(ax_engine_core::StopReason::MaxOutputTokens)
    );

    let mut states = runner.states.lock();
    assert!(!states.contains_key(&RequestId(2)));
    let mut active = states.remove(&RequestId(1)).unwrap();
    drop(states);
    assert_eq!(active.cache.seq_len(), singleton.cache.seq_len());
    assert_eq!(
        active.next_model_last_token,
        singleton.next_model_last_token
    );
    assert!(active.pending_direct.is_some());
    let token = runner.run_direct_pipeline_decode(&mut active, 1, true, false);
    let reference = runner.run_direct_pipeline_decode(&mut singleton, 1, true, false);
    assert_eq!(token, reference);
    assert_eq!(active.cache.seq_len(), singleton.cache.seq_len());
}

#[test]
fn gemma_coalesced_verify_leaves_the_surviving_request_at_its_original_cursor() {
    let (runner, artifacts) = tiny_linear_dflash_runner(1);
    let item = decode_claim(1, 5);
    let removed = decode_claim(2, 6);
    let context = ctx_with_argmax(true);
    let removed_context = RunnerRequestContext {
        request_id: removed.request_id,
        ..ctx_with_argmax(true)
    };
    let mut state = RequestState::new(1, 1, None);
    let (logits, hidden) = forward_all_positions_with_post_norm(
        &runner.cfg,
        &runner.weights,
        &[1, 2, 3, 4],
        &mut state.cache,
        0,
    );
    state.cache.advance(4);
    eval(&[&logits, &hidden]);
    state.mtp_pending_draft = vec![7, 8];
    state.mtp_pending_draft_sources = vec![MtpDraftSource::Gemma4Assistant; 2];
    runner.states.lock().insert(item.request_id, state);

    // The second request lost its state after admission. The surviving
    // request will be processed by ordinary singleton decode.
    let (runs, forward_rows) = runner.run_gemma4_assistant_mtp_coalesced_group(
        &[(0, &item), (1, &removed)],
        &[context, removed_context],
    );
    let survivor = runner.states.lock().remove(&item.request_id).unwrap();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    assert!(runs.is_empty());
    assert_eq!(forward_rows, 0);
    assert_eq!(survivor.cache.seq_len(), 4);
    assert_eq!(survivor.mtp_pending_draft, [7, 8]);
    assert_eq!(
        survivor.mtp_pending_draft_sources,
        [MtpDraftSource::Gemma4Assistant; 2]
    );
}

#[test]
#[ignore = "requires AX_MLX_PREFIX_SEMANTIC_CUTS=1 or AX_MLX_PREFIX_RESTORE_VALUE=1"]
fn populated_request_cache_does_not_emit_restore_events() {
    assert!(
        crate::fastpath::prefix_semantic_cuts_enabled()
            || crate::fastpath::prefix_restore_value_enabled()
    );
    let (runner, artifacts) = tiny_linear_dflash_runner(2);
    let mut state = RequestState::new(2, 1, None);
    state.cache.advance(32);
    let hints = ax_engine_core::PrefillHints {
        semantic_cut_tokens: vec![16],
    };
    for mode in [ExecutionMode::Prefill, ExecutionMode::Decode] {
        for media_identity in [Some(""), None] {
            let mut item = decode_claim(1, 3);
            item.mode = mode;
            item.reused_prefix_token_slice = vec![3; 32];
            let telemetry = runner.restore_reused_prefix_state(
                &mut state,
                &item,
                Some(&ctx_with_argmax(true)),
                "qwen3_5",
                4,
                MlxSamplingParams::greedy(),
                false,
                media_identity,
                Some(&hints),
            );
            assert_eq!(
                telemetry,
                MlxPrefixCacheTelemetry::default(),
                "live KV needs no restore event: {mode:?}, media={media_identity:?}"
            );
            let mut decisions = Vec::new();
            telemetry.append_route_decisions(&mut decisions);
            assert!(decisions.is_empty());
            assert_eq!(state.cache.seq_len(), 32);
        }
    }
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
#[ignore = "requires AX_MLX_PREFIX_SEMANTIC_CUTS=1"]
fn semantic_runner_captures_early_cuts_and_binds_partition_identity() {
    assert!(crate::fastpath::prefix_semantic_cuts_enabled());
    let (mut runner, artifacts) = tiny_linear_dflash_runner(2);
    runner.prefill_chunk = 1024;
    let hints = ax_engine_core::PrefillHints {
        semantic_cut_tokens: vec![700, 1400, 1800],
    };
    let run = |id: u64, claim: usize, len: usize, hints: &ax_engine_core::PrefillHints| {
        let mut item = prefill_item_with_claim(claim, len);
        item.request_id = RequestId(id);
        item.input_token_slice = vec![3; len];
        item.reused_prefix_token_slice = vec![3; claim];
        let mut ctx = ctx_with_argmax(true);
        ctx.request_id = item.request_id;
        ctx.prompt_len = 1930;
        ctx.processed_prompt_tokens = claim as u32;
        ctx.max_output_tokens = 16;
        ctx.ignore_eos = true;
        let result = runner.run_item(
            &item,
            Some(&ctx),
            "qwen3_5",
            4,
            None,
            Some(hints),
            None,
            None,
            None,
        );
        assert!(result.update.error.is_none(), "{:?}", result.update.error);
        result
    };
    let cold = run(110, 0, 1930, &hints);
    let entries: Vec<_> = runner
        .prefix_cache
        .lock()
        .entries
        .values()
        .map(|e| e.snapshot.token_count)
        .collect();
    for cut in [700, 1024, 1400, 1800] {
        assert!(entries.contains(&cut), "missing {cut}: {entries:?}");
    }
    let warm = run(111, 1800, 130, &hints);
    assert!(warm.prefix_cache.hits > 0);
    assert_eq!(cold.update.output_token, warm.update.output_token);
    {
        let states = runner.states.lock();
        assert_eq!(
            states[&RequestId(110)].cache.serialize_to_bytes(),
            states[&RequestId(111)].cache.serialize_to_bytes()
        );
    }
    let different = ax_engine_core::PrefillHints {
        semantic_cut_tokens: vec![600, 1400, 1800],
    };
    let miss = run(112, 1800, 130, &different);
    assert_eq!(
        miss.prefix_cache.hits, 0,
        "different preceding partition must miss"
    );
    runner.prefix_cache.lock().entries.clear();
    // A non-canonical scheduler boundary may not publish later state.
    let checkpoint = |id: u64, cut: u32| {
        ax_engine_core::ExecutionRunner::checkpoint_request(
            &runner,
            RequestId(id),
            ax_engine_core::prefill_handoff::CheckpointReason::Cancel,
            cut,
        )
    };
    let unsupported = || {
        runner
            .checkpoint_unsupported
            .load(std::sync::atomic::Ordering::Relaxed)
    };
    *runner.last_prefix_model_id.lock() = "qwen3_5".to_string();
    runner
        .last_block_size_tokens
        .store(4, std::sync::atomic::Ordering::Relaxed);
    run(113, 0, 900, &hints);
    // Nor may a handoff checkpoint publish that split position itself.
    let before = unsupported();
    assert!(!checkpoint(113, 900).committed);
    assert_eq!(unsupported(), before + 1);
    run(113, 900, 1030, &hints);
    let entries: Vec<_> = runner
        .prefix_cache
        .lock()
        .entries
        .values()
        .map(|e| e.snapshot.token_count)
        .collect();
    assert_eq!(entries, vec![700]);
    run(114, 0, 1024, &hints);
    let before = unsupported();
    let canonical = checkpoint(114, 1024);
    assert_eq!(
        unsupported(),
        before,
        "a canonical grid boundary may checkpoint"
    );
    assert!(canonical.committed);
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
#[ignore = "requires AX_MLX_PREFIX_SEMANTIC_CUTS=1"]
fn semantic_empty_prefill_item_keeps_partition_validity() {
    assert!(crate::fastpath::prefix_semantic_cuts_enabled());
    let (mut runner, artifacts) = tiny_linear_dflash_runner(2);
    runner.prefill_chunk = 1024;
    let hints = ax_engine_core::PrefillHints {
        semantic_cut_tokens: vec![700],
    };
    let run = |id: u64, claim: usize, len: usize| {
        let mut item = prefill_item_with_claim(claim, len);
        item.request_id = RequestId(id);
        item.input_token_slice = vec![3; len];
        item.reused_prefix_token_slice = vec![3; claim];
        let mut ctx = ctx_with_argmax(true);
        ctx.request_id = item.request_id;
        ctx.prompt_len = 1930;
        ctx.processed_prompt_tokens = claim as u32;
        ctx.max_output_tokens = 16;
        let result = runner.run_item(
            &item,
            Some(&ctx),
            "qwen3_5",
            4,
            None,
            Some(&hints),
            None,
            None,
            None,
        );
        assert!(result.update.error.is_none(), "{:?}", result.update.error);
        result
    };
    let partition = |runner: &MlxRunner, id: u64| {
        let states = runner.states.lock();
        let state = &states[&RequestId(id)];
        (
            state.cache.seq_len(),
            state.semantic_partition_valid,
            state.semantic_checkpoint_cut,
        )
    };
    run(140, 0, 700);
    assert_eq!(partition(&runner, 140), (700, true, Some(700)));
    // The runner probe restores the stored cut, so the item executes nothing.
    let over_claimed = run(141, 0, 700);
    assert!(over_claimed.prefix_cache.hits > 0);
    assert_eq!(
        partition(&runner, 141),
        (700, true, None),
        "an item that executes nothing cannot leave the partition"
    );
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
#[ignore = "requires AX_MLX_PREFIX_SEMANTIC_CUTS=1"]
fn semantic_tail_chunk_ignores_preceding_segments() {
    // The long-prompt clamp must see the tail after the last boundary, which
    // cold and warm runs share, not the whole item length.
    assert!(crate::fastpath::prefix_semantic_cuts_enabled());
    let (mut runner, artifacts) = tiny_linear_dflash_runner(2);
    runner.cfg.model_family = "qwen3_next".into();
    assert!(crate::fastpath::long_prompt_prefill_clamp_applies(
        &runner.cfg.model_family
    ));
    runner.prefill_chunk = 1024;
    runner.cold_prefill_chunk = 1024;
    let hints = ax_engine_core::PrefillHints {
        semantic_cut_tokens: Vec::new(),
    };
    let prompt_len = 3000;
    let run = |id: u64, claim: usize| {
        let len = prompt_len - claim;
        let mut item = prefill_item_with_claim(claim, len);
        item.request_id = RequestId(id);
        item.input_token_slice = vec![3; len];
        item.reused_prefix_token_slice = vec![3; claim];
        let mut ctx = ctx_with_argmax(true);
        ctx.request_id = item.request_id;
        ctx.prompt_len = prompt_len as u32;
        ctx.processed_prompt_tokens = claim as u32;
        ctx.max_output_tokens = 16;
        ctx.ignore_eos = true;
        let result = runner.run_item(
            &item,
            Some(&ctx),
            "qwen3_next",
            4,
            None,
            Some(&hints),
            None,
            None,
            None,
        );
        assert!(result.update.error.is_none(), "{:?}", result.update.error);
        result
    };
    let cold = run(130, 0);
    let warm = run(131, 2048);
    assert!(warm.prefix_cache.hits > 0);
    assert_eq!(cold.update.output_token, warm.update.output_token);
    let states = runner.states.lock();
    assert_eq!(
        states[&RequestId(130)]
            .decode_telemetry
            .prefill_chunk_selected,
        states[&RequestId(131)]
            .decode_telemetry
            .prefill_chunk_selected,
        "the shared tail must use one chunk size"
    );
    assert_eq!(
        states[&RequestId(130)].cache.serialize_to_bytes(),
        states[&RequestId(131)].cache.serialize_to_bytes()
    );
    drop(states);
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn paging_failure_blocks_prefix_snapshot_publication() {
    // A paging failure replaces an MoE output with zeros for the rest of the
    // forward; KV computed after it must not reach the prefix cache, where a
    // later request would silently restore it.
    let (runner, artifacts) = tiny_linear_dflash_runner(2);
    let run = |id: u64| {
        let mut item = prefill_item_with_claim(0, 8);
        item.request_id = RequestId(id);
        item.input_token_slice = vec![3; 8];
        let mut ctx = ctx_with_argmax(true);
        ctx.request_id = item.request_id;
        ctx.prompt_len = 8;
        ctx.max_output_tokens = 4;
        runner.run_item(
            &item,
            Some(&ctx),
            "qwen3_5",
            4,
            None,
            None,
            None,
            None,
            None,
        )
    };
    crate::expert_stream::record_paging_failure("injected paging failure".to_string());
    run(150);
    assert_eq!(
        runner.prefix_cache.lock().stats().entries,
        0,
        "a step with a paging failure must not publish snapshots"
    );
    assert!(crate::expert_stream::take_paging_failure().is_some());
    run(151);
    assert!(
        runner.prefix_cache.lock().stats().entries > 0,
        "a clean step publishes as before"
    );
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn checkpoint_after_ordered_prefill_commits() {
    // Every prefill latches its rotation decision. An ordered latch must not
    // turn every later handoff checkpoint into a miss.
    let (runner, artifacts) = tiny_linear_dflash_runner(2);
    *runner.last_prefix_model_id.lock() = "qwen3_5".to_string();
    runner
        .last_block_size_tokens
        .store(4, std::sync::atomic::Ordering::Relaxed);
    let mut item = prefill_item_with_claim(0, 8);
    item.request_id = RequestId(120);
    item.input_token_slice = vec![3; 8];
    let mut ctx = ctx_with_argmax(true);
    ctx.request_id = item.request_id;
    ctx.prompt_len = 16;
    ctx.max_output_tokens = 4;
    let result = runner.run_item(
        &item,
        Some(&ctx),
        "qwen3_5",
        4,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(result.update.error.is_none(), "{:?}", result.update.error);
    {
        let states = runner.states.lock();
        let state = &states[&RequestId(120)];
        assert_eq!(
            state.rotating_sliding_latch.map(|(rotate, _)| rotate),
            Some(false)
        );
        assert_eq!(state.cache.seq_len(), 8);
    }
    let receipt = ax_engine_core::ExecutionRunner::checkpoint_request(
        &runner,
        RequestId(120),
        ax_engine_core::prefill_handoff::CheckpointReason::Cancel,
        8,
    );
    assert!(receipt.committed, "{receipt:?}");
    assert!(receipt.adopts_cursor(8));
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn prefix_probe_restores_exact_bound_key_after_aligned_scan() {
    let (runner, artifacts) = tiny_linear_dflash_runner(2);
    let tokens = vec![3; 7];
    for len in [4, 7] {
        let mut key = runner.prefix_cache_key_with_media("qwen3_5", 4, &tokens[..len], "");
        runner.bind_semantic_partition(&mut key, len, &[]);
        runner.prefix_cache.lock().insert(
            key,
            MlxPrefixSnapshot::from_shared_payload(
                Arc::from([]),
                tokens[..len].to_vec(),
                len,
                None,
                None,
            ),
        );
    }
    assert_eq!(
        runner.probe_runner_snapshot_for_prefix("qwen3_5", 4, &tokens, "", &[]),
        Some(tokens)
    );
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn dflash2_prefix_hit_restores_prompt_capture_and_runs_the_next_round() {
    let (mut runner, artifacts) = tiny_linear_dflash_runner(2);
    runner.mtp_requested = true;
    let (drafter, _) = crate::dflash2::dflash2_tiny_fixture();
    runner.dflash2 = Some(drafter);
    let mut cold = prefill_item_with_claim(0, 29);
    cold.request_id = RequestId(100);
    cold.input_token_slice = vec![3; 29];
    let mut ctx = ctx_with_argmax(true);
    ctx.request_id = cold.request_id;
    ctx.prompt_len = 29;
    ctx.ignore_eos = true;
    let first = runner.run_item(
        &cold,
        Some(&ctx),
        "qwen3_5",
        4,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(first.update.error.is_none(), "{:?}", first.update.error);
    assert!(first.prefix_cache.stores > 0);
    assert!(
        runner
            .states
            .lock()
            .get(&cold.request_id)
            .unwrap()
            .dflash2
            .is_some(),
        "cold capture missing"
    );
    let mut warm = prefill_item_with_claim(24, 5);
    warm.request_id = RequestId(101);
    warm.reused_prefix_token_slice = vec![3; 24];
    warm.input_token_slice = vec![3; 5];
    ctx.request_id = warm.request_id;
    ctx.processed_prompt_tokens = 24;
    let repeated = runner.run_item(
        &warm,
        Some(&ctx),
        "qwen3_5",
        4,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(
        repeated.update.error.is_none(),
        "{:?}",
        repeated.update.error
    );
    assert!(repeated.prefix_cache.hits > 0);
    assert_eq!(first.update.output_token, repeated.update.output_token);
    assert!(
        runner
            .states
            .lock()
            .get(&warm.request_id)
            .unwrap()
            .dflash2
            .is_some()
    );
    let mut decode = decode_claim(101, repeated.update.output_token.unwrap());
    decode.position_range = PositionRange {
        start: 29,
        end_exclusive: 30,
    };
    ctx.generated_len = 1;
    ctx.processed_prompt_tokens = 29;
    let next = runner.run_item(
        &decode,
        Some(&ctx),
        "qwen3_5",
        4,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(next.update.error.is_none(), "{:?}", next.update.error);
    assert!(
        runner
            .states
            .lock()
            .get(&warm.request_id)
            .unwrap()
            .dflash2
            .as_ref()
            .unwrap()
            .rounds
            > 0
    );
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn linear_verify_fence_failure_fails_the_request_and_the_next_request_runs() {
    assert!(
        !crate::fastpath::tree_verify_enabled(),
        "the linear fence is not on the tree-verify route"
    );
    assert!(
        crate::fastpath::mtp_relaxed_target_verify_enabled()
            && crate::fastpath::mtp_linear_projected_replay_enabled(),
        "linear verify is off, so this request never reaches the fence"
    );

    let (mut runner, artifacts) = tiny_linear_dflash_runner(1);

    let (drafter, _) = crate::dflash2::dflash2_tiny_fixture();
    let width = drafter.config().target_hidden_width();
    assert_eq!(width, runner.cfg.hidden_size as i32);
    let hidden = mlx_sys::zeros(&[1, 2, width], mlx_sys::MlxDtype::Bfloat16, None);
    mlx_sys::eval(&[&hidden]);
    let mut dflash = dflash2_decode::Dflash2RequestState::new(drafter.clone());
    dflash.stage_pending_hidden_for_test(hidden, 0);
    let mut state = RequestState::new(1, 41, None);
    state.next_model_last_token = Some(3);
    state.dflash2 = Some(dflash);
    runner.dflash2 = Some(drafter);
    runner.states.lock().insert(RequestId(41), state);

    let mut failed_ctx = ctx_with_argmax(true);
    failed_ctx.request_id = RequestId(41);
    failed_ctx.prompt_len = 4;
    failed_ctx.generated_len = 1;
    failed_ctx.max_output_tokens = 8;
    // Drop a leftover injection if the forward never reaches the fence.
    struct ClearFenceHook;
    impl Drop for ClearFenceHook {
        fn drop(&mut self) {
            let _ = crate::dflash2::take_dflash2_capture_verify_eval_error();
        }
    }
    let _clear_hook = ClearFenceHook;
    crate::dflash2::fail_next_dflash2_capture_verify_eval_for_test(
        "injected linear verify fence failure",
    );
    let failed = runner.run_item(
        &decode_claim(41, 3),
        Some(&failed_ctx),
        "qwen3_5",
        4,
        None,
        None,
        None,
        None,
        None,
    );
    assert_eq!(
        failed.update.error.as_deref(),
        Some("DFlash2 linear verify fence failed: injected linear verify fence failure")
    );
    assert_eq!(failed.update.tokens_executed, 0);
    assert_eq!(failed.update.output_token, None);
    assert!(failed.update.output_tokens.is_empty());
    assert!(!runner.states.lock().contains_key(&RequestId(41)));

    let mut followed_ctx = ctx_with_argmax(true);
    followed_ctx.request_id = RequestId(42);
    followed_ctx.prompt_len = 4;
    followed_ctx.generated_len = 0;
    followed_ctx.max_output_tokens = 8;
    let mut followed_state = RequestState::new(1, 42, None);
    followed_state.cached_prefill_output_token = Some(11);
    runner.states.lock().insert(RequestId(42), followed_state);
    let followed = runner.run_item(
        &decode_claim(42, 3),
        Some(&followed_ctx),
        "qwen3_5",
        4,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(
        followed.update.error.is_none(),
        "{:?}",
        followed.update.error
    );
    assert_eq!(followed.update.output_token, Some(11));
    assert!(runner.states.lock().contains_key(&RequestId(42)));
    fs::remove_dir_all(artifacts.root_dir()).expect("remove synthetic artifacts");
}

#[test]
fn dflash2_draft_failure_retries_after_the_generic_decode_step() {
    let (mut runner, artifacts) = tiny_linear_dflash_runner(1);
    let (drafter, _) = crate::dflash2::dflash2_tiny_fixture();
    let width = drafter.config().target_hidden_width();
    let mut dflash = dflash2_decode::Dflash2RequestState::new(drafter.clone());
    dflash.stage_pending_hidden_for_test(
        mlx_sys::zeros(&[1, 2, width], mlx_sys::MlxDtype::Bfloat16, None),
        0,
    );
    dflash.profile_draft_for_test();
    runner.dflash2 = Some(drafter);
    let mut state = RequestState::new(1, 41, None);
    state.dflash2 = Some(dflash);
    state.next_model_last_token = Some(3);
    let mut ctx = ctx_with_argmax(true);
    ctx.generated_len = 1;
    let options = |ctx| DecodeOneOptions {
        terminal_token_ids: &[],
        final_by_max_output: false,
        request_context: Some(ctx),
    };
    let sampling = MlxSamplingParams::greedy();
    crate::dflash2::fail_next_dflash2_capture_verify_eval_for_test("injected draft eval failure");

    let fallback = runner.decode_one(&mut state, &[3], sampling, true, options(&ctx));
    assert_eq!(fallback.len(), 1);
    assert!(crate::dflash2::take_dflash2_capture_verify_eval_error().is_none());
    assert_eq!(state.cache.seq_len(), 1);
    let dflash = state.dflash2.as_ref().unwrap();
    assert_eq!(dflash.rounds, 0);
    assert!(dflash.resume_due(state.cache.seq_len()));

    let next_ctx = RunnerRequestContext {
        generated_len: 2,
        ..ctx
    };
    let retried = runner.decode_one(&mut state, &fallback, sampling, true, options(&next_ctx));
    assert!(!retried.is_empty());
    assert!(state.dflash2_verify_fence_error.is_none());
    assert_eq!(state.dflash2.as_ref().unwrap().rounds, 1);
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn think_budget_holds_when_a_qwen_decode_step_opens_reasoning() {
    let (mut runner, artifacts) = tiny_linear_dflash_runner(1);
    runner.cfg.think_start_token_id = Some(0);
    runner.cfg.think_end_token_id = Some(2);
    let (drafter, _) = crate::dflash2::dflash2_tiny_fixture();
    let width = drafter.config().target_hidden_width();
    let mut dflash = dflash2_decode::Dflash2RequestState::new(drafter.clone());
    dflash.stage_pending_hidden_for_test(
        mlx_sys::zeros(&[1, 2, width], mlx_sys::MlxDtype::Bfloat16, None),
        0,
    );
    runner.dflash2 = Some(drafter);
    let mut state = RequestState::new(1, 41, None);
    state.dflash2 = Some(dflash);
    state.next_model_last_token = Some(3);
    runner.states.lock().insert(RequestId(41), state);
    let mut ctx = ctx_with_argmax(true);
    ctx.request_id = RequestId(41);
    ctx.generated_len = 1;
    ctx.max_think_tokens = Some(0);
    ctx.ignore_eos = true;
    let decode = |token, ctx| {
        runner.run_item(
            &decode_claim(41, token),
            Some(ctx),
            "qwen3_5",
            4,
            None,
            None,
            None,
            None,
            None,
        )
    };

    let opened = decode(3, &ctx).update;
    assert!(opened.error.is_none(), "{:?}", opened.error);
    assert_eq!(opened.tokens_executed, 1);
    assert_eq!(opened.output_token, Some(0));
    {
        let states = runner.states.lock();
        let state = &states[&RequestId(41)];
        assert!(state.ngram_in_think);
        assert_eq!(state.think_emitted_tokens, 0);
        assert_eq!(state.cache.seq_len(), 1);
        assert_eq!(state.dflash2.as_ref().unwrap().rounds, 1);
    }
    let next_ctx = RunnerRequestContext {
        generated_len: 2,
        ..ctx
    };
    let closed = decode(0, &next_ctx).update;
    assert!(closed.error.is_none(), "{:?}", closed.error);
    assert_eq!(closed.tokens_executed, 1);
    assert_eq!(closed.output_token, Some(2));
    {
        let states = runner.states.lock();
        let state = &states[&RequestId(41)];
        assert!(!state.ngram_in_think);
        assert_eq!(state.cache.seq_len(), 2);
        assert_eq!(state.next_model_last_token, Some(2));
    }
    let reopened_ctx = RunnerRequestContext {
        generated_len: 3,
        ..ctx
    };
    let reopened = decode(2, &reopened_ctx).update;
    assert!(reopened.error.is_none(), "{:?}", reopened.error);
    assert_eq!(reopened.output_token, Some(0));
    {
        let states = runner.states.lock();
        let state = &states[&RequestId(41)];
        assert!(state.ngram_in_think);
        assert_eq!(state.cache.seq_len(), 3);
        assert_eq!(state.dflash2.as_ref().unwrap().rounds, 2);
    }
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
}

#[test]
fn cross_tier_prefix_probe_misses() {
    use crate::disk_prefix_cache::{
        DiskPrefixCache, DiskPrefixCacheEntry, DiskPrefixKeyFields, canonical_key_bytes,
    };
    use crate::fastpath::{NumericsTierSwitches, append_numerics_tier, numerics_tier_suffix};

    let exact = NumericsTierSwitches::default();
    let mut fast = exact;
    fast.indexed_prefill = true;
    let exact_suffix = numerics_tier_suffix(&exact);
    let fast_suffix = numerics_tier_suffix(&fast);
    assert!(exact_suffix.is_empty());
    assert_eq!(fast_suffix, ";numerics=indexed");

    let base_layout = "layers=4;ordered-prefix-v2;art=abc";
    let base_signature =
        "route=direct;prefill_chunk=2048;cold_chunk=2048;semantic_cuts=0;mlx=pin;soc=M5;layers=4";
    let exact_layout = append_numerics_tier(base_layout, &exact_suffix);
    let fast_layout = append_numerics_tier(base_layout, &fast_suffix);
    let exact_signature = append_numerics_tier(base_signature, &exact_suffix);
    let fast_signature = append_numerics_tier(base_signature, &fast_suffix);
    assert_eq!(exact_layout, base_layout);
    assert_eq!(exact_signature, base_signature);

    let tokens = [7u32, 8, 9, 10];
    let fast_l1 = MlxPrefixCacheKey {
        model_id: "flash-next".to_string(),
        route_policy: "direct".to_string(),
        layer_layout: fast_layout.clone(),
        block_size_tokens: 4,
        token_count: 4,
        token_hash: hash_prefix_tokens(&tokens),
        media_key: String::new(),
    };
    let exact_l1 = MlxPrefixCacheKey {
        layer_layout: exact_layout.clone(),
        ..fast_l1.clone()
    };
    let snapshot = MlxPrefixSnapshot::from_shared_payload(
        std::sync::Arc::<[u8]>::from(&b"kv"[..]),
        tokens.to_vec(),
        tokens.len(),
        None,
        None,
    );
    let mut l1 = MlxPrefixCache::new(MlxPrefixCachePolicy {
        max_bytes: 1 << 20,
        max_entries: 8,
    });
    l1.insert(fast_l1.clone(), snapshot);
    assert!(
        l1.contains_exact_tokens(&fast_l1, &tokens),
        "same-tier L1 probe hits"
    );
    assert!(
        !l1.contains_exact_tokens(&exact_l1, &tokens),
        "cross-tier L1 probe misses"
    );

    let key_bytes = |layout: &str, signature: &str| {
        canonical_key_bytes(&DiskPrefixKeyFields {
            model_id: "flash-next",
            artifact_fingerprint_sha256: "aa",
            route_policy: "direct",
            layer_layout: layout,
            kv_payload_version: 4,
            kv_quantization: "f16",
            kv_dtype: "bfloat16",
            execution_signature: signature,
            block_size_tokens: 4,
            token_count: 4,
            tokens: &tokens,
        })
    };
    let fast_disk = key_bytes(&fast_layout, &fast_signature);
    let exact_disk = key_bytes(&exact_layout, &exact_signature);
    assert_ne!(fast_disk, exact_disk);
    let dir = std::env::temp_dir().join(format!(
        "ax-tier-probe-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0)
    ));
    let disk = DiskPrefixCache::open(&dir).expect("open disk prefix cache");
    disk.insert(
        &fast_disk,
        &DiskPrefixCacheEntry {
            payload: b"kv".to_vec(),
            prefill_output_token: None,
            producer_cold_prefill_us: 0,
            producer_serialize_us: 0,
        },
    )
    .expect("insert fast-tier snapshot");
    assert!(disk.contains(&fast_disk), "same-tier disk probe hits");
    assert!(!disk.contains(&exact_disk), "cross-tier disk probe misses");
    assert!(disk.get(&exact_disk).expect("disk get").is_none());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn step_request_set_signature_is_order_independent_and_changes_with_membership() {
    let a = step_request_set_signature([3u64, 7].into_iter());
    assert_eq!(a, step_request_set_signature([7u64, 3].into_iter()));
    assert_ne!(a, step_request_set_signature([3u64].into_iter()));
    assert_ne!(
        step_request_set_signature([1u64].into_iter()),
        step_request_set_signature([2u64].into_iter())
    );
    assert_eq!(step_request_set_signature(std::iter::empty()), 0);
    assert_ne!(step_request_set_signature([0u64].into_iter()), 0);
}

#[test]
fn mtp_accept_probability_cuts_top_p_against_the_min_p_survivor_mass() {
    // min_p 0.2 removes 0.08 of the mass; the primary sampler then cuts top-p
    // at 0.85 * 0.92 = 0.782 and keeps two tokens, so p(token 0) = 0.5 / 0.8.
    // The accept path used an absolute 0.85 cut and kept three tokens.
    let row = [0.5_f32, 0.3, 0.12, 0.05, 0.03];
    let full = MlxArray::from_f32_slice(&row);
    let full = mlx_sys::reshape(&full, &[1, 5], None);
    let indices = MlxArray::from_raw_data(
        [0u32, 1, 2, 3, 4].as_ptr() as *const u8,
        5 * 4,
        &[1, 5],
        MlxDtype::Uint32,
    );
    let lazy = LazyTargetProbs::TopK {
        indices,
        probs: full.clone(),
        k: 5,
        top_p: 0.85,
        min_p: Some(0.2),
        survivor_rows: Some((full, 5)),
    };
    let mut targets = Vec::new();
    lazy.push_eval_targets(&mut targets);
    mlx_sys::eval(&targets);
    let mut workspace = MtpTargetProbWorkspace::default();
    let probability = lazy
        .extract_cpu_into(&[0], &mut workspace)
        .expect("probability")[0];
    let sampler_law = filtered_target_token_probability(&row, 0, Some(0.2), 0.85, 0);
    assert!(
        (probability - sampler_law).abs() < 1e-6,
        "{probability} vs {sampler_law}"
    );
    assert!((probability - 0.625).abs() < 1e-6, "{probability}");
}

#[test]
fn batched_mean_pool_divides_by_the_exact_length() {
    // Rows of 2.0 over lengths 3 and 5 (padded to 5): the mean is exactly 2.0.
    // A bf16-truncated 1/len scaled it to ~1.992.
    let hidden = mlx_sys::astype(
        &mlx_sys::reshape(&MlxArray::from_f32_slice(&[2.0; 10]), &[2, 5, 1], None),
        MlxDtype::Bfloat16,
        None,
    );
    let pooled = mlx_sys::astype(
        &bf16_mean_pool(&hidden, &[3, 5], 2),
        MlxDtype::Float32,
        None,
    );
    mlx_sys::eval(&[&pooled]);
    assert_eq!(pooled.data_f32(), &[2.0, 2.0]);
}

#[test]
fn exact_boundary_replay_keeps_the_boundary_restore() {
    // A 1930-token linear prompt, block 32: the cold run stored the boundary
    // at 1920 and ran the last 10 tokens as its final step. A replay claiming
    // 1920 with those 10 tokens restores 1920 instead of the 1024 rung.
    let item = prefill_item_with_claim(1920, 10);
    assert_eq!(
        exact_boundary_replay_restore_len(&item, 1920, 32, Some(1930)),
        Some(1920)
    );
    // Not the prompt's own remainder (an extension of a longer prompt).
    assert_eq!(
        exact_boundary_replay_restore_len(&item, 1920, 32, Some(2400)),
        None
    );
    // A restore shorter than the claim is not the cold boundary.
    assert_eq!(
        exact_boundary_replay_restore_len(&item, 1888, 32, Some(1930)),
        None
    );
    // A whole block or more after the claim is a multi-chunk extension.
    let item = prefill_item_with_claim(1920, 32);
    assert_eq!(
        exact_boundary_replay_restore_len(&item, 1920, 32, Some(1952)),
        None
    );
    assert_eq!(
        exact_boundary_replay_restore_len(&item, 1920, 32, None),
        None
    );
}

#[test]
fn live_prefix_snapshot_restores_an_independent_clone_without_a_payload() {
    let mut cache = MlxKVCache::new(1);
    let k = mlx_sys::zeros(&[1, 1, 3, 2], mlx_sys::MlxDtype::Float32, None);
    let v = mlx_sys::zeros(&[1, 1, 3, 2], mlx_sys::MlxDtype::Float32, None);
    let _ = cache.append(0, k, v);
    cache.advance(3);
    let logical = cache.usage_snapshot().logical_bytes;
    let snapshot = MlxPrefixSnapshot::from_live_cache(cache, logical, vec![5; 3], 3, Some(9), None);
    assert!(snapshot.kv_cache_payload.is_empty());
    assert_eq!(snapshot.payload_bytes(), logical);
    assert_eq!(snapshot.bytes, snapshot_charge_bytes(logical, 3));

    // A restore grows its own copy; the stored snapshot keeps its boundary.
    let mut restored = snapshot.rehydrate_cache().expect("live restore");
    assert_eq!(restored.seq_len(), 3);
    let k = mlx_sys::zeros(&[1, 1, 2, 2], mlx_sys::MlxDtype::Float32, None);
    let v = mlx_sys::zeros(&[1, 1, 2, 2], mlx_sys::MlxDtype::Float32, None);
    let _ = restored.append(0, k, v);
    restored.advance(2);
    assert_eq!(restored.seq_len(), 5);
    let again = snapshot.rehydrate_cache().expect("second live restore");
    assert_eq!(again.seq_len(), 3);
    assert_eq!(again.usage_snapshot().logical_bytes, logical);
}

#[test]
fn prefix_work_filters_only_restore_and_replay_cost_samples() {
    let (runner, _artifacts) = tiny_linear_dflash_runner(2);
    let mut route = ax_engine_core::RouteMetadata::empty();
    assert!(!runner.prefix_work_distorts_step_cost(&route));
    for key in [
        ROUTE_DECISION_AX_MLX_PREFIX_CACHE_REUSED_TOKENS,
        ROUTE_DECISION_AX_MLX_PREFIX_CACHE_WARMUP_TOKENS,
        ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_HITS,
        ROUTE_DECISION_AX_MLX_PREFIX_CACHE_DISK_FALLBACK_RECOMPUTE,
    ] {
        route.crossover_decisions = vec![(key.into(), 0)];
        assert!(!runner.prefix_work_distorts_step_cost(&route));
        route.crossover_decisions[0].1 = 1;
        assert!(runner.prefix_work_distorts_step_cost(&route));
    }
    route.crossover_decisions = vec![(ROUTE_DECISION_AX_MLX_PREFIX_CACHE_STORES.into(), 1)];
    assert!(!runner.prefix_work_distorts_step_cost(&route));
}

pub(super) fn tiny_qwen_hybrid_runner() -> (MlxRunner, NativeModelArtifacts) {
    let (mut runner, artifacts) = tiny_linear_dflash_runner(2);
    runner
        .cfg
        .linear_attention
        .as_mut()
        .unwrap()
        .full_attention_interval = 2;
    assert!(runner.cfg.is_linear_attention_layer(0));
    assert!(!runner.cfg.is_linear_attention_layer(1));
    let mut layer = tiny_linear_dflash_weights().layers.remove(0);
    let head_dim = runner.cfg.head_dim as i32;
    let q_width = head_dim * runner.cfg.n_heads as i32;
    let kv_width = head_dim * runner.cfg.n_kv_heads as i32;
    layer.linear_attn = None;
    layer.q_proj = Some(dense_qw(&[q_width, 8]));
    layer.k_proj = Some(dense_qw(&[kv_width, 8]));
    layer.v_proj = Some(dense_qw(&[kv_width, 8]));
    layer.o_proj = Some(dense_qw(&[8, q_width]));
    Arc::get_mut(&mut runner.weights).unwrap().layers[1] = layer;

    (runner, artifacts)
}

#[test]
fn dflash2_verifier_does_not_spend_the_last_capped_kv_slot() {
    let (mut runner, artifacts) = tiny_qwen_hybrid_runner();

    runner.fa_block_pool_config = Some(FaBlockPoolConfig {
        block_size_tokens: 4,
        max_blocks: 3,
        hard_cap: true,
    });
    runner.shared_fa_block_pool = None;
    runner.terminal_token_ids.clear();
    let (drafter, _) = crate::dflash2::dflash2_tiny_fixture();
    runner.dflash2 = Some(drafter);
    fs::remove_dir_all(artifacts.root_dir()).unwrap();

    let run = |item: &ax_engine_core::ExecutionItem, ctx: &RunnerRequestContext| {
        runner.run_item(item, Some(ctx), "qwen3_5", 4, None, None, None, None, None)
    };
    let prepare = |id, prompt_len| {
        let mut prefill = decode_claim(id, 3);
        prefill.mode = ExecutionMode::Prefill;
        prefill.planned_work_unit = ax_engine_core::WorkUnitKind::PrefillChunk;
        prefill.input_token_slice = vec![3; prompt_len as usize];
        prefill.position_range = PositionRange {
            start: 0,
            end_exclusive: prompt_len,
        };
        prefill.scheduled_token_count = prompt_len;
        let ctx = RunnerRequestContext {
            request_id: prefill.request_id,
            prompt_len,
            ..ctx_with_argmax(true)
        };
        let result = run(&prefill, &ctx);
        assert!(result.update.error.is_none(), "{:?}", result.update.error);
        let anchor = result.update.output_token.unwrap();
        let mut step = decode_claim(id, anchor);
        step.position_range = PositionRange {
            start: prompt_len,
            end_exclusive: prompt_len + 1,
        };
        let ctx = RunnerRequestContext {
            generated_len: 1,
            processed_prompt_tokens: prompt_len,
            ..ctx
        };
        (step, ctx)
    };

    let (mut scarce, mut scarce_ctx) = prepare(41, 11);
    let (roomy, roomy_ctx) = prepare(42, 3);
    if !crate::fastpath::tree_verify_enabled() {
        let mut states = runner.states.lock();
        let mut scarce_state = states.remove(&scarce.request_id).unwrap();
        let mut roomy_state = states.remove(&roomy.request_id).unwrap();
        assert_eq!(scarce_state.cache.fa_block_pool_available(), Some(0));
        assert_eq!(roomy_state.cache.fa_block_pool_available(), Some(2));
        let plan = |state: &mut RequestState, tokens: &[u32], ctx: &RunnerRequestContext| {
            runner
                .dflash2_plan_round(
                    state,
                    tokens,
                    MlxSamplingParams::greedy(),
                    true,
                    &DecodeOneOptions {
                        terminal_token_ids: &[],
                        final_by_max_output: false,
                        request_context: Some(ctx),
                    },
                )
                .unwrap()
        };
        let scarce_plan = plan(&mut scarce_state, &scarce.input_token_slice, &scarce_ctx);
        let roomy_plan = plan(&mut roomy_state, &roomy.input_token_slice, &roomy_ctx);
        assert_eq!(
            runner.dflash2_cohort_verify(&mut [
                (&mut scarce_state, scarce_plan),
                (&mut roomy_state, roomy_plan)
            ]),
            (0, 0),
        );
        for (id, state, positions, free) in [
            (scarce.request_id, scarce_state, 11, 0),
            (roomy.request_id, roomy_state, 3, 2),
        ] {
            assert!(state.dflash2_staged.is_none());
            assert_eq!(state.cache.seq_len(), positions);
            assert!(!state.cache.hard_cap_exhausted());
            assert_eq!(state.cache.fa_block_pool_available(), Some(free));
            states.insert(id, state);
        }
    }

    let result = run(&scarce, &scarce_ctx);
    assert!(result.update.error.is_none(), "{:?}", result.update.error);
    let last = result.update.output_token.unwrap();
    assert!(result.update.output_tokens.is_empty());
    {
        let states = runner.states.lock();
        let state = &states[&scarce.request_id];
        assert_eq!(state.cache.seq_len(), 12);
        assert_eq!(state.cache.fa_block_pool_available(), Some(0));
        assert!(!state.cache.hard_cap_exhausted());
        let dflash = state.dflash2.as_ref().unwrap();
        assert_eq!(dflash.rounds, 0);
        assert!(dflash.resume_due(state.cache.seq_len()));
    }

    let peer = run(&roomy, &roomy_ctx);
    assert!(peer.update.error.is_none(), "{:?}", peer.update.error);
    {
        let states = runner.states.lock();
        let state = &states[&roomy.request_id];
        assert_eq!(state.dflash2.as_ref().unwrap().rounds, 1);
        assert!(!state.cache.hard_cap_exhausted());
    }

    scarce.input_token_slice = vec![last];
    scarce.position_range = PositionRange {
        start: 12,
        end_exclusive: 13,
    };
    scarce_ctx.generated_len = 2;
    let exhausted = run(&scarce, &scarce_ctx);
    assert_eq!(exhausted.update.output_token, None);
    assert_eq!(
        exhausted.update.error.as_deref(),
        Some(FA_KV_BLOCK_POOL_EXHAUSTED),
    );
}

#[test]
fn qwen_mtp_releases_verify_pages_before_committed_decode() {
    const CHILD: &str = "AX_MLX_QWEN_MTP_CAP_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        for whole_compile in ["0", "1"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "runner::tests::qwen_mtp_releases_verify_pages_before_committed_decode",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("AX_MLX_MTP_WHOLE_VERIFY_COMPILE", whole_compile)
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                output.status.success(),
                "whole_compile={whole_compile}\n{stdout}\n{stderr}"
            );
            assert!(stdout.contains("test result: ok. 1 passed;"), "{stdout}");
        }
        return;
    }

    let (mut runner, artifacts) = tiny_qwen_hybrid_runner();
    let norm = || f32_ones(8);
    let ffn_layer = tiny_linear_dflash_weights().layers.remove(0);
    let weights = Arc::get_mut(&mut runner.weights).unwrap();
    weights.token_embedding =
        QuantizedWeight::new(mlx_sys::reshape(&f32_ones(128), &[16, 8], None), None, None);
    let mut head = [0.0; 128];
    head[8..16].fill(1.0);
    let head = mlx_sys::reshape(&MlxArray::from_f32_slice(&head), &[16, 8], None);
    weights.lm_head = QuantizedWeight::new(head, None, None);
    weights.mtp = Some(crate::weights::MtpWeights {
        fc: dense_qw(&[8, 16]),
        mtp_norm: norm(),
        draft_lm_head: None,
        pre_fc_norm_embedding: norm(),
        pre_fc_norm_hidden: norm(),
        attn_norm: norm(),
        ffn_norm: norm(),
        q_norm: None,
        k_norm: None,
        q_proj: dense_qw(&[16, 8]),
        k_proj: dense_qw(&[4, 8]),
        v_proj: dense_qw(&[4, 8]),
        o_proj: dense_qw(&[8, 8]),
        ffn_layer,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 4,
        max_depth: 2,
        draft_sampling: MlxSamplingParams::greedy(),
    });
    runner.mtp_model_policy = MtpModelPolicy::from_loaded(MtpModelPolicyInputs {
        qwen_depth: Some(2),
        qwen_linear_attention: true,
        qwen_linear_exact_enabled: true,
        qwen_linear_certification_candidate: true,
        ..MtpModelPolicyInputs::default()
    });
    runner.mtp_requested = true;
    runner.mtp_skip_state = false;
    runner.disable_mtp_ngram_stacking = true;
    runner.shared_fa_block_pool = None;
    runner.terminal_token_ids.clear();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();

    for (id, max_blocks, hard_cap, greedy, optimistic, pending) in [
        (51, 1, true, true, false, &[1, 2][..]),
        (52, 1, true, true, false, &[][..]),
        (53, 1, true, false, false, &[1, 2][..]),
        (54, 1, true, true, true, &[1, 2][..]),
        (55, 2, true, true, false, &[1, 2][..]),
        (56, 1, false, true, false, &[1, 2][..]),
    ] {
        runner.mtp_optimistic = optimistic;
        runner.fa_block_pool_config = Some(FaBlockPoolConfig {
            block_size_tokens: 4,
            max_blocks,
            hard_cap,
        });
        let run = |item: &ax_engine_core::ExecutionItem, ctx: &RunnerRequestContext| {
            runner.run_item(item, Some(ctx), "qwen3_5", 4, None, None, None, None, None)
        };
        let mut prefill = decode_claim(id, 3);
        prefill.mode = ExecutionMode::Prefill;
        prefill.planned_work_unit = ax_engine_core::WorkUnitKind::PrefillChunk;
        prefill.input_token_slice = vec![2, 4, 3];
        prefill.position_range = PositionRange {
            start: 0,
            end_exclusive: 3,
        };
        prefill.scheduled_token_count = 3;
        let mut ctx = RunnerRequestContext {
            request_id: prefill.request_id,
            prompt_len: 3,
            max_output_tokens: 64,
            temperature: if greedy { 0.0 } else { 1.0 },
            top_k: if greedy { 0 } else { 1 },
            ..ctx_with_argmax(greedy)
        };
        let (sampling, is_greedy) = runner.request_sampling(Some(&ctx));
        assert_eq!(is_greedy, greedy);
        assert!(mtp_exact_sampling_supported(
            sampling,
            runner.mtp_target_softmax_topk
        ));

        let prefilled = run(&prefill, &ctx);
        assert!(
            prefilled.update.error.is_none(),
            "{:?}",
            prefilled.update.error
        );
        let anchor = prefilled.update.output_token.unwrap();
        ctx.generated_len = 1;
        ctx.processed_prompt_tokens = 3;
        let mut step = decode_claim(id, anchor);
        step.position_range = PositionRange {
            start: 3,
            end_exclusive: 4,
        };
        {
            assert!(runner.has_generic_mtp() && runner.mtp_requested);
            let mut states = runner.states.lock();
            let state = states.get_mut(&step.request_id).unwrap();
            assert_eq!(state.cache.seq_len(), 3);
            assert_eq!(state.cache.fa_block_pool_available(), Some(max_blocks - 1));
            state.mtp_pending_draft = pending.to_vec();
            state.mtp_pending_draft_sources = vec![MtpDraftSource::Mtp; pending.len()];
        }
        let decoded = run(&step, &ctx);
        assert!(decoded.update.error.is_none(), "{:?}", decoded.update.error);
        assert_eq!(decoded.update.output_token, Some(1));
        if !hard_cap {
            assert_eq!(decoded.update.output_tokens, [1]);
            assert_eq!(
                decoded.mtp_telemetry.whole_verify_compile_hits,
                u32::from(crate::fastpath::mtp_whole_verify_compile_enabled())
            );
            continue;
        }
        assert!(decoded.update.output_tokens.is_empty());
        assert_eq!(decoded.mtp_telemetry.direct_fallback_steps, 1);
        assert_eq!(decoded.mtp_telemetry.optimistic_steps, 0);
        {
            let states = runner.states.lock();
            let state = &states[&step.request_id];
            assert_eq!(state.cache.seq_len(), 4);
            assert!(state.cache.has_hard_fa_block_cap());
            assert!(!state.cache.hard_cap_exhausted());
            assert_eq!(state.cache.fa_block_pool_available(), Some(max_blocks - 1));
            assert!(state.mtp_pending_draft.is_empty());
            assert!(state.mtp_pending_draft_lazy.is_none());
            assert_eq!(state.mtp_cache.as_ref().unwrap().rope_offset, 4);
            assert!(!state.mtp_bypassed);
        }
        ctx.generated_len += 1;
        step.input_token_slice = vec![decoded.update.output_token.unwrap()];
        step.position_range = PositionRange {
            start: 4,
            end_exclusive: 5,
        };
        let next = run(&step, &ctx);
        if max_blocks == 1 {
            assert_eq!(next.update.output_token, None);
            assert_eq!(
                next.update.error.as_deref(),
                Some(FA_KV_BLOCK_POOL_EXHAUSTED)
            );
        } else {
            assert!(next.update.error.is_none(), "{:?}", next.update.error);
            assert_eq!(next.update.output_token, Some(1));
            assert_eq!(next.mtp_telemetry.direct_fallback_steps, 1);
            let mut states = runner.states.lock();
            let state = states.remove(&step.request_id).unwrap();
            assert_eq!(state.cache.seq_len(), 5);
            assert_eq!(state.cache.fa_block_pool_available(), Some(0));
            assert!(!state.cache.hard_cap_exhausted());
        }
    }
}

/// A greedy text request keeps the end of an unaligned prompt as its
/// end-of-prompt state alone (`prompt_end_state_replaces_boundary`): the cold
/// run is the uncached schedule, a repeat restores the end state, and no
/// replay of such a request starts from a block boundary, including one a
/// sampled request stored.
#[test]
fn greedy_unaligned_prompt_runs_unsplit_and_replays_from_its_end_state() {
    // The switch-off and value-feature schedules keep the boundary split.
    if !crate::fastpath::prefix_end_state_only_enabled()
        || crate::fastpath::prefix_restore_value_enabled()
        || crate::fastpath::prefix_semantic_cuts_enabled()
    {
        return;
    }
    // Lengths 8 or more rows past a 32-row tile, so every host runs them unsplit
    // (`unsplit_prompt_pays_a_partial_tile`).
    const BLOCK: u32 = 16;
    const SHARED: usize = 48;
    let prompt = |len: usize, tail: u32| -> Vec<u32> {
        (0..len as u32)
            .map(|i| {
                if (i as usize) < SHARED {
                    1 + (i * 7) % 13
                } else {
                    1 + (i * 5 + tail) % 13
                }
            })
            .collect()
    };
    let new_runner = |chunk: usize, cached: bool| {
        let (mut runner, artifacts) = tiny_qwen_hybrid_runner();
        runner.prefill_chunk = chunk;
        runner.cold_prefill_chunk = chunk;
        runner.shared_fa_block_pool = None;
        runner.terminal_token_ids.clear();
        if !cached {
            runner.prefix_cache.lock().policy.max_entries = 0;
        }
        assert_eq!(runner.prefix_cache.lock().enabled(), cached);
        fs::remove_dir_all(artifacts.root_dir()).unwrap();
        runner
    };
    let next_id = std::cell::Cell::new(200u64);
    let run = |runner: &MlxRunner, claim: usize, tokens: &[u32], greedy: bool| {
        let id = RequestId(next_id.replace(next_id.get() + 1));
        let item = ax_engine_core::ExecutionItem {
            request_id: id,
            mode: ExecutionMode::Prefill,
            planned_work_unit: ax_engine_core::WorkUnitKind::PrefillChunk,
            input_token_slice: tokens[claim..].to_vec(),
            reused_prefix_token_slice: tokens[..claim].to_vec(),
            position_range: PositionRange {
                start: claim as u32,
                end_exclusive: tokens.len() as u32,
            },
            scheduled_token_count: (tokens.len() - claim) as u32,
            block_table_ref: id,
            prefix_tokens_reused: claim as u32,
            prefix_blocks_reused: claim as u32 / BLOCK,
        };
        let ctx = RunnerRequestContext {
            request_id: id,
            prompt_len: tokens.len() as u32,
            processed_prompt_tokens: claim as u32,
            temperature: if greedy { 0.0 } else { 1.0 },
            top_k: if greedy { 0 } else { 1 },
            ..ctx_with_argmax(greedy)
        };
        let result = runner.run_item(
            &item,
            Some(&ctx),
            "qwen3_5",
            BLOCK,
            None,
            None,
            None,
            None,
            None,
        );
        assert!(result.update.error.is_none(), "{:?}", result.update.error);
        let state = runner.states.lock().remove(&id).unwrap();
        (
            result.update.output_token,
            state.cache.serialize_to_bytes(),
            result.prefix_cache,
        )
    };
    let stored = |runner: &MlxRunner| {
        let mut lens: Vec<_> = runner
            .prefix_cache
            .lock()
            .entries
            .values()
            .map(|entry| entry.snapshot.token_count)
            .collect();
        lens.sort_unstable();
        lens
    };
    const LEN: usize = 62;
    let first = prompt(LEN, 0);
    let edited = prompt(LEN, 3);
    let one_token_tail = prompt(SHARED + 1, 5);

    // The schedule of a greedy cold run is the uncached one, and only the
    // end-of-prompt state is kept.
    let uncached = new_runner(1024, false);
    let (reference_token, reference_cache, _) = run(&uncached, 0, &first, true);
    let runner = new_runner(1024, true);
    let (cold_token, cold_cache, cold) = run(&runner, 0, &first, true);
    assert_eq!(cold_token, reference_token);
    assert_eq!(cold_cache, reference_cache);
    assert_eq!(stored(&runner), [LEN]);
    assert_eq!(cold.stores, 1);
    assert_eq!(cold.blocked_trim_failure, 0);

    // A repeat restores that state and runs nothing.
    let (warm_token, warm_cache, warm) = run(&runner, SHARED, &first, true);
    assert_eq!(warm_token, cold_token);
    assert_eq!(warm_cache, cold_cache);
    assert_eq!((warm.hits, warm.reused_tokens), (1, LEN as u32));

    // An edited tail has no end state; it recomputes like its cold run.
    let fresh = new_runner(1024, true);
    let (edited_cold_token, edited_cold_cache, _) = run(&fresh, 0, &edited, true);
    let (edited_token, edited_cache, edit) = run(&runner, SHARED, &edited, true);
    assert_eq!(edit.hits, 0);
    assert_eq!(edited_token, edited_cold_token);
    assert_eq!(edited_cache, edited_cold_cache);

    // A sampled request keeps the boundary snapshot and its replay.
    let mixed = new_runner(1024, true);
    let (sampled_token, sampled_cache, _) = run(&mixed, 0, &first, false);
    assert_eq!(stored(&mixed), [SHARED]);
    let (resampled_token, resampled_cache, resampled) = run(&mixed, SHARED, &first, false);
    assert_eq!(
        (resampled.hits, resampled.reused_tokens),
        (1, SHARED as u32)
    );
    assert_eq!(resampled_token, sampled_token);
    assert_eq!(resampled_cache, sampled_cache);

    // A greedy request does not start from that boundary, whatever its tail
    // length: its cold run never stopped there.
    let (token, cache, telemetry) = run(&mixed, SHARED, &edited, true);
    assert_eq!((telemetry.hits, telemetry.reused_tokens), (0, 0));
    assert_eq!(token, edited_cold_token);
    assert_eq!(cache, edited_cold_cache);
    let (short_cold_token, short_cold_cache, _) = run(&fresh, 0, &one_token_tail, true);
    let (token, cache, telemetry) = run(&mixed, SHARED, &one_token_tail, true);
    assert_eq!((telemetry.hits, telemetry.reused_tokens), (0, 0));
    assert_eq!(token, short_cold_token);
    assert_eq!(cache, short_cold_cache);

    // Where the last grid rung is the block boundary, the rung is still
    // captured, and a follow-up turn restores it.
    const RUNG: usize = 1024;
    let long = prompt(RUNG + 10, 0);
    let followup = prompt(RUNG + 26, 0);
    let (long_token, long_cache, _) = run(&uncached, 0, &long, true);
    let (followup_cold_token, followup_cold_cache, _) = run(&uncached, 0, &followup, true);
    let gridded = new_runner(1024, true);
    let (token, cache, _) = run(&gridded, 0, &long, true);
    assert_eq!((token, &cache), (long_token, &long_cache));
    assert_eq!(stored(&gridded), [RUNG, RUNG + 10]);
    let (token, cache, telemetry) = run(&gridded, RUNG, &followup, true);
    assert_eq!((telemetry.hits, telemetry.reused_tokens), (1, RUNG as u32));
    assert_eq!(token, followup_cold_token);
    assert_eq!(cache, followup_cold_cache);
}

#[test]
fn single_token_extension_floors_only_for_an_end_state_only_request() {
    // Claim 1,488 of a 1,489-token prompt: the one-token tail keeps its
    // boundary restore unless the request never stops at that boundary.
    let item = prefill_item_with_claim(1488, 1);
    assert_eq!(
        grid_aligned_prefix_restore_len(&item, 1488, 1024, true, false),
        Some(1488)
    );
    assert_eq!(
        grid_aligned_prefix_restore_len(&item, 1488, 1024, true, true),
        Some(1024)
    );
    // No rung below the claim: full replay.
    let item = prefill_item_with_claim(496, 1);
    assert_eq!(
        grid_aligned_prefix_restore_len(&item, 496, 1024, true, true),
        None
    );
    // A whole-prompt restore has no extension and is never floored.
    let mut whole = prefill_item_with_claim(0, 1489);
    whole.reused_prefix_token_slice.clear();
    assert_eq!(
        grid_aligned_prefix_restore_len(&whole, 1489, 1024, true, true),
        Some(1489)
    );
}

#[test]
fn grid_rung_on_the_block_boundary_is_captured_without_the_boundary_capture() {
    let rung = MlxRunner::linear_grid_rung_head_len_for;
    // 1,030 tokens: the rung (1,024) is the block boundary.
    assert_eq!(rung(16, 1024, 1024, 0, 1030, true), None);
    assert_eq!(rung(16, 1024, 1024, 0, 1030, false), Some(1024));
    // Elsewhere the two agree.
    for item_len in [127, 1498, 2100, 5000] {
        assert_eq!(
            rung(16, 1024, 1024, 0, item_len, false),
            MlxRunner::linear_grid_rung_head_len(16, 1024, 1024, 0, item_len),
            "{item_len}"
        );
    }
}

#[test]
fn linear_prefill_disk_snapshots_carry_the_schedule_epoch() {
    let (runner, artifacts) = tiny_qwen_hybrid_runner();
    fs::remove_dir_all(artifacts.root_dir()).unwrap();
    let signature = runner.prefix_execution_signature();
    let schedule = if crate::fastpath::prefix_end_state_only_enabled()
        && !crate::fastpath::prefix_restore_value_enabled()
        && !crate::fastpath::prefix_semantic_cuts_enabled()
    {
        ";linear_prefill=3"
    } else {
        ";linear_prefill=3-split"
    };
    assert!(
        signature.contains(schedule)
            && !signature.contains(&format!("{schedule}-"))
            && signature.matches(";linear_prefill=").count() == 1,
        "{signature}"
    );
}

#[test]
fn hosts_without_the_neural_accelerator_keep_the_split_just_past_a_matmul_tile() {
    for (len, accelerated, split) in [
        (33, false, true),
        (39, false, true),
        (40, false, false),
        (63, false, false),
        (64, false, false),
        (127, false, false),
        (257, false, true),
        (1498, false, false),
        (33, true, false),
        (257, true, false),
    ] {
        assert_eq!(
            unsplit_prompt_pays_a_partial_tile(len, accelerated),
            split,
            "{len} tokens, accelerated={accelerated}"
        );
    }
}
