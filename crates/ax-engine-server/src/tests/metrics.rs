use std::collections::BTreeMap;

use ax_engine_sdk::{Dflash2TokenDelta, EngineStepReport, GenerateRouteReport};
use axum::body::Body;
use axum::http::{Request, StatusCode};

use super::fixtures::{llama_cpp_state, text_response};
use crate::generation::service::TerminalRequestStats;
use crate::routes::build_router;

/// `/metrics` must stay a passive read: engine-step gauges only reflect
/// reports recorded by the generation worker, and scraping
/// before any step keeps them hidden entirely.
#[tokio::test]
async fn metrics_step_gauges_appear_only_after_recorded_steps() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        !body.contains("ax_engine_step_scheduled_requests"),
        "engine-step gauges must stay hidden until a step is observed"
    );
    assert!(body.contains("ax_engine_jobs_in_flight 0\n"));
    assert!(body.contains("ax_engine_model_jobs_in_flight{model=\"qwen3\"} 0\n"));
    assert!(body.contains("ax_engine_generation_jobs_pending 0\n"));
    assert!(body.contains("ax_engine_generation_commands_queued 0\n"));
    assert!(body.contains("ax_engine_generation_command_queue_capacity 256\n"));
    assert!(body.contains("ax_engine_generation_active_streams 0\n"));
    assert!(body.contains("ax_engine_generation_buffered_stream_events 0\n"));
    assert!(body.contains("ax_engine_generation_saturated_commands_total 0\n"));
    assert!(body.contains("ax_engine_generation_stream_backlog_overflows_total 0\n"));
    assert!(body.contains("ax_engine_generation_worker_ready 1\n"));
    assert!(body.contains("ax_engine_model_memory_weight_artifact_available{model=\"qwen3\"} 0\n"));
    assert!(body.contains("ax_engine_model_memory_kv_report_available{model=\"qwen3\"} 0\n"));

    metrics.record_step_report(
        "qwen3",
        &EngineStepReport {
            scheduled_requests: 3,
            scheduled_tokens: 17,
            kv_usage_blocks: 9,
            prefix_hits: 2,
            ..Default::default()
        },
    );
    metrics.record_step_report(
        "qwen3",
        &EngineStepReport {
            scheduled_requests: 1,
            scheduled_tokens: 5,
            kv_usage_blocks: 4,
            prefix_hits: 1,
            kv_allocated_blocks_total: 23,
            kv_released_blocks_total: 19,
            kv_cache_evictions_total: 7,
            kv_free_blocks: 1000,
            kv_block_tables: 1,
            kv_prompt_entries: 1,
            kv_block_ref_entries: 24,
            kv_live_prefix_index_keys: 1,
            kv_live_prefix_request_refs: 1,
            kv_cached_blocks: 23,
            kv_cached_child_index_keys: 4,
            kv_cached_child_edges: 5,
            request_active_records: 1,
            request_terminal_snapshots: 12,
            request_terminal_snapshot_order: 12,
            request_terminal_snapshot_bytes: 4096,
            route: Some(GenerateRouteReport {
                crossover_decisions: BTreeMap::from([
                    ("ax_mlx_kv_request_snapshots".to_string(), 1),
                    ("ax_mlx_kv_logical_kib".to_string(), 64),
                    ("ax_mlx_kv_capacity_kib".to_string(), 96),
                    ("ax_mlx_kv_linear_state_kib".to_string(), 4),
                    ("ax_mlx_kv_full_attention_layers".to_string(), 8),
                    ("ax_mlx_kv_linear_state_layers".to_string(), 2),
                    ("ax_mtp_draft_tokens".to_string(), 7),
                    ("ax_mtp_accepted_tokens".to_string(), 5),
                    ("ax_mtp_direct_fallback_steps".to_string(), 1),
                    ("ax_mlx_flash_next_mtp_attach_failed".to_string(), 4),
                    ("ax_mlx_flash_next_mtp_cursor_initialized".to_string(), 2),
                    ("ax_mlx_flash_next_mtp_cursor_restored".to_string(), 5),
                    (
                        "ax_mlx_flash_next_mtp_resumed_without_cursor".to_string(),
                        1,
                    ),
                    (
                        "ax_mlx_flash_next_mtp_prefill_absorb_failures".to_string(),
                        3,
                    ),
                    ("ax_mlx_flash_next_mtp_cursor_dropped".to_string(), 1),
                    ("ax_mlx_flash_next_mtp_verified_steps".to_string(), 9),
                    ("ax_mlx_flash_next_mtp_accepted_steps".to_string(), 6),
                    ("ax_mlx_flash_next_mtp_step_errors".to_string(), 2),
                    (
                        "ax_mlx_flash_next_mtp_direct_fallback_not_strict_greedy".to_string(),
                        4,
                    ),
                    (
                        "ax_mlx_flash_next_mtp_direct_fallback_think_control".to_string(),
                        0,
                    ),
                    (
                        "ax_mlx_flash_next_mtp_direct_fallback_pending_direct".to_string(),
                        0,
                    ),
                    (
                        "ax_mlx_flash_next_mtp_direct_fallback_no_budget".to_string(),
                        2,
                    ),
                    (
                        "ax_mlx_flash_next_mtp_direct_fallback_cursor_unavailable".to_string(),
                        3,
                    ),
                    (
                        "ax_mlx_flash_next_mtp_direct_fallback_components_unavailable".to_string(),
                        0,
                    ),
                    (
                        "ax_mlx_flash_next_mtp_direct_fallback_step_error".to_string(),
                        1,
                    ),
                    ("ax_mtp_mtp_only_accept_rate_ewma_x1000".to_string(), 714),
                    ("ax_mlx_prefix_cache_hits".to_string(), 1),
                    ("ax_mlx_prefix_cache_misses".to_string(), 2),
                    ("ax_mlx_prefix_cache_reused_tokens".to_string(), 128),
                    ("ax_mlx_prefix_cache_warmup_tokens".to_string(), 64),
                    ("ax_mlx_prefix_cache_blocked_entry_too_large".to_string(), 1),
                    ("ax_mlx_prefill_wall_us".to_string(), 1000),
                    ("ax_mlx_prefill_forward_wall_us".to_string(), 700),
                    ("ax_mlx_prefill_prefix_cache_wall_us".to_string(), 200),
                    ("ax_mlx_prefill_generation_state_wall_us".to_string(), 100),
                    ("ax_mlx_mtp_model_policy_active".to_string(), 0),
                    ("ax_mlx_mtp_model_policy_route_safe".to_string(), 1),
                    ("ax_mlx_mtp_certified_default_on".to_string(), 0),
                    ("ax_mlx_mtp_runtime_enabled_by_default".to_string(), 0),
                ]),
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    // Gauges hold the latest step; prefix hits accumulate across steps.
    assert!(body.contains("ax_engine_steps_total 2\n"));
    assert!(body.contains("ax_engine_scheduled_requests_total 4\n"));
    assert!(body.contains("ax_engine_scheduled_tokens_total 22\n"));
    assert!(body.contains("ax_engine_step_scheduled_requests 1\n"));
    assert!(body.contains("ax_engine_step_scheduled_tokens 5\n"));
    assert!(body.contains("ax_engine_step_kv_usage_blocks 4\n"));
    assert!(body.contains("ax_engine_step_prefix_hits_total 3\n"));
    // MTP/speculation series: counters accumulate, the EWMA gauge holds the
    // latest reported value and is not zeroed by steps without MTP telemetry.
    assert!(body.contains("ax_engine_mtp_draft_tokens_total 7\n"));
    assert!(body.contains("ax_engine_mtp_accepted_tokens_total 5\n"));
    assert!(body.contains("ax_engine_mtp_direct_fallback_steps_total 1\n"));
    // Flash-Next-specific MTP route counters accumulate the same way.
    assert!(body.contains("ax_engine_flash_next_mtp_attach_failed_total 4\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_cursor_initialized_total 2\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_cursor_restored_total 5\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_resumed_without_cursor_total 1\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_prefill_absorb_failures_total 3\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_cursor_dropped_total 1\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_verified_steps_total 9\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_accepted_steps_total 6\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_step_errors_total 2\n"));
    // The direct-fallback total is attributed by block/error reason, one
    // series per reason in `FLASH_NEXT_MTP_FALLBACK_ROUTE_KEYS` order.
    assert!(body.contains("ax_engine_flash_next_mtp_direct_fallback_not_strict_greedy_total 4\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_direct_fallback_think_control_total 0\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_direct_fallback_pending_direct_total 0\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_direct_fallback_no_budget_total 2\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_direct_fallback_cursor_unavailable_total 3\n"));
    assert!(
        body.contains("ax_engine_flash_next_mtp_direct_fallback_components_unavailable_total 0\n")
    );
    assert!(body.contains("ax_engine_flash_next_mtp_direct_fallback_step_error_total 1\n"));
    // A rate has no meaningful cross-model sum: only the labeled series exists.
    assert!(body.contains("ax_engine_mtp_accept_rate_ewma_x1000{model=\"qwen3\"} 714\n"));
    assert!(!body.contains("ax_engine_mtp_accept_rate_ewma_x1000 714\n"));
    assert!(body.contains("ax_engine_mtp_accepted_tokens_total{model=\"qwen3\"} 5\n"));
    assert!(body.contains("ax_engine_mlx_prefix_cache_hits_total 1\n"));
    assert!(body.contains("ax_engine_mlx_prefix_cache_misses_total 2\n"));
    assert!(body.contains("ax_engine_mlx_prefix_cache_reused_tokens_total 128\n"));
    assert!(body.contains("ax_engine_mlx_prefix_cache_warmup_tokens_total 64\n"));
    assert!(body.contains("ax_engine_mlx_prefix_cache_blocked_entry_too_large_total 1\n"));
    assert!(body.contains("ax_engine_mlx_prefill_wall_us_total 1000\n"));
    assert!(body.contains("ax_engine_mlx_prefill_forward_wall_us_total 700\n"));
    assert!(body.contains("ax_engine_mlx_prefill_prefix_cache_wall_us_total 200\n"));
    assert!(body.contains("ax_engine_mlx_prefill_generation_state_wall_us_total 100\n"));
    // WP07 semantic cuts and value-priced restores are observable so an
    // operator can tell "the switch is on but nothing fired" from "the switch
    // is off". This step carries no such route decision: both series stay at
    // zero (the non-zero path is covered by
    // `metrics_record_semantic_cut_and_restore_value_route_decisions`).
    assert!(body.contains("ax_engine_mlx_semantic_cut_snapshots_total 0\n"));
    assert!(body.contains("ax_engine_mlx_checkpoint_unsupported_total 0\n"));
    assert!(body.contains("ax_engine_mlx_checkpoint_write_errors_total 0\n"));
    assert!(body.contains(
        "ax_engine_mlx_prefix_restore_value_decisions_total{decision=\"semantic_cut\"} 0\n"
    ));
    assert!(body.contains(
        "ax_engine_mlx_prefix_restore_value_decisions_total{decision=\"priced_restore\"} 0\n"
    ));
    assert!(body.contains(
        "ax_engine_mlx_prefix_restore_value_decisions_total{decision=\"ram_baseline\"} 0\n"
    ));
    // 0/1 policy flags are exported per model only; a cross-model sum would
    // read as a model count rather than a flag.
    assert!(body.contains("ax_engine_mlx_mtp_model_policy_active{model=\"qwen3\"} 0\n"));
    assert!(body.contains("ax_engine_mlx_mtp_model_policy_route_safe{model=\"qwen3\"} 1\n"));
    assert!(body.contains("ax_engine_mlx_mtp_certified_default_on{model=\"qwen3\"} 0\n"));
    assert!(body.contains("ax_engine_mlx_mtp_runtime_enabled_by_default{model=\"qwen3\"} 0\n"));
    assert!(!body.contains("ax_engine_mlx_mtp_model_policy_route_safe 1\n"));
    assert!(body.contains("ax_engine_kv_allocated_blocks_total 23\n"));
    assert!(body.contains("ax_engine_kv_released_blocks_total 19\n"));
    assert!(body.contains("ax_engine_kv_cache_evictions_total 7\n"));
    assert!(body.contains("ax_engine_kv_cached_child_edges 5\n"));
    assert!(body.contains("ax_engine_request_terminal_snapshots 12\n"));
    assert!(body.contains("ax_engine_request_terminal_snapshot_bytes 4096\n"));
    // Per-model labeled series accompany the unlabeled aggregates.
    assert!(body.contains("ax_engine_steps_total{model=\"qwen3\"} 2\n"));
    assert!(body.contains("ax_engine_step_prefix_hits_total{model=\"qwen3\"} 3\n"));
    assert!(body.contains("ax_engine_model_memory_kv_report_available{model=\"qwen3\"} 1\n"));
    assert!(body.contains("ax_engine_model_memory_kv_capacity_bytes{model=\"qwen3\"} 98304\n"));
    assert!(body.contains("ax_engine_model_memory_kv_physical_bytes{model=\"qwen3\"} 102400\n"));
    assert!(body.contains(
        "ax_engine_model_kv_topology_info{model=\"qwen3\",attention_storage=\"contiguous\",sliding_storage=\"none\",recurrent_state=\"present\",rollback_strategy=\"restore_replay\"} 1\n"
    ));
}

/// The WP07 semantic-cut and value-priced-restore route decisions must reach
/// `/metrics` as counters. A step report that carries them is the only source
/// for these series, so a key that is dropped between the runner's route map
/// and the per-step accumulation reads as "the switch is on but nothing
/// fired" — indistinguishable from a real cold run.
#[tokio::test]
async fn metrics_record_semantic_cut_and_restore_value_route_decisions() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    let report = |snapshots: u32, semantic_cut: u32, priced: u32, baseline: u32| EngineStepReport {
        route: Some(GenerateRouteReport {
            crossover_decisions: BTreeMap::from([
                (
                    "ax_mlx_prefix_cache_semantic_cut_snapshots".to_string(),
                    snapshots,
                ),
                (
                    "ax_mlx_prefix_cache_restore_value_semantic_cut".to_string(),
                    semantic_cut,
                ),
                (
                    "ax_mlx_prefix_cache_restore_value_priced_restore".to_string(),
                    priced,
                ),
                (
                    "ax_mlx_prefix_cache_restore_value_ram_baseline".to_string(),
                    baseline,
                ),
            ]),
            ..Default::default()
        }),
        ..Default::default()
    };

    // Cold step: two cuts captured, the warm restore priced against a RAM
    // baseline. Warm step: one more cut, one semantic-cut restore.
    metrics.record_step_report("qwen3", &report(2, 0, 0, 1));
    metrics.record_step_report("qwen3", &report(1, 1, 0, 0));

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains("ax_engine_mlx_semantic_cut_snapshots_total 3\n"),
        "per-step cut counters accumulate (2 + 1): {body}"
    );
    assert!(
        body.contains(
            "ax_engine_mlx_prefix_restore_value_decisions_total{decision=\"semantic_cut\"} 1\n"
        ),
        "the warm request's semantic-cut restore must be visible: {body}"
    );
    assert!(body.contains(
        "ax_engine_mlx_prefix_restore_value_decisions_total{decision=\"priced_restore\"} 0\n"
    ));
    assert!(body.contains(
        "ax_engine_mlx_prefix_restore_value_decisions_total{decision=\"ram_baseline\"} 1\n"
    ));
    assert!(!body.contains("ax_engine_mlx_semantic_cut_snapshots_total 0\n"));
}

/// `checkpoint_unsupported` is a runner counter. `/metrics` must publish the
/// per-step deltas the runner emits, including a step that reports zero.
#[tokio::test]
async fn metrics_record_checkpoint_unsupported_route_decisions() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    let report = |unsupported: u32| EngineStepReport {
        route: Some(GenerateRouteReport {
            crossover_decisions: BTreeMap::from([(
                "ax_mlx_checkpoint_unsupported".to_string(),
                unsupported,
            )]),
            ..Default::default()
        }),
        ..Default::default()
    };

    metrics.record_step_report("qwen3", &report(2));
    metrics.record_step_report("qwen3", &report(1));
    metrics.record_step_report("qwen3", &report(0));

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains("ax_engine_mlx_checkpoint_unsupported_total 3\n"),
        "per-step refusal deltas accumulate (2 + 1 + 0): {body}"
    );
    assert!(body.contains("ax_engine_mlx_checkpoint_unsupported_total{model=\"qwen3\"} 3\n"));
}

/// `checkpoint_write_errors` is a runner counter. `/metrics` must publish the
/// per-step deltas the runner emits, including a step that reports zero.
#[tokio::test]
async fn metrics_record_checkpoint_write_error_route_decisions() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    let report = |errors: u32| EngineStepReport {
        route: Some(GenerateRouteReport {
            crossover_decisions: BTreeMap::from([(
                "ax_mlx_checkpoint_write_errors".to_string(),
                errors,
            )]),
            ..Default::default()
        }),
        ..Default::default()
    };

    metrics.record_step_report("qwen3", &report(2));
    metrics.record_step_report("qwen3", &report(1));
    metrics.record_step_report("qwen3", &report(0));

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains("ax_engine_mlx_checkpoint_write_errors_total 3\n"),
        "per-step write-error deltas accumulate (2 + 1 + 0): {body}"
    );
    assert!(body.contains("ax_engine_mlx_checkpoint_write_errors_total{model=\"qwen3\"} 3\n"));
}

/// DecodeTelemetry re-emits the request's running prefill wall times on each
/// chunk. Adding those snapshots as per-step deltas would report 100+200=300
/// for a two-chunk prefill whose true wall time is 200.
#[tokio::test]
async fn metrics_mlx_prefill_wall_us_does_not_sum_cumulative_snapshots() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    let report = |wall_us: u32, hits: u32| EngineStepReport {
        route: Some(GenerateRouteReport {
            crossover_decisions: BTreeMap::from([
                ("ax_mlx_prefill_wall_us".to_string(), wall_us),
                ("ax_mlx_prefill_forward_wall_us".to_string(), wall_us),
                ("ax_mlx_prefill_prefix_cache_wall_us".to_string(), wall_us),
                (
                    "ax_mlx_prefill_generation_state_wall_us".to_string(),
                    wall_us,
                ),
                ("ax_mlx_prefix_cache_hits".to_string(), hits),
            ]),
            ..Default::default()
        }),
        ..Default::default()
    };

    metrics.record_step_report("qwen3", &report(100, 1));
    metrics.record_step_report("qwen3", &report(200, 1));

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains("ax_engine_mlx_prefill_wall_us_total 200\n"),
        "cumulative snapshots 100 then 200 are one 200µs prefill, not 300: {body}"
    );
    assert!(
        !body.contains("ax_engine_mlx_prefill_wall_us_total 300\n"),
        "saturating_add of running totals over-counts split prefills"
    );
    assert!(body.contains("ax_engine_mlx_prefill_forward_wall_us_total 200\n"));
    assert!(body.contains("ax_engine_mlx_prefill_prefix_cache_wall_us_total 200\n"));
    assert!(body.contains("ax_engine_mlx_prefill_generation_state_wall_us_total 200\n"));
    assert!(
        body.contains("ax_engine_mlx_prefix_cache_hits_total 2\n"),
        "prefix-cache hits remain per-step deltas"
    );

    metrics.record_step_report("qwen3", &report(200, 0));
    let (_, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert!(
        body.contains("ax_engine_mlx_prefill_wall_us_total 200\n"),
        "a later step that re-emits the same running total must not grow the counter: {body}"
    );
}

/// MtpTelemetry re-emits the request's running draft/accept totals on each
/// decode step. Adding those snapshots as per-step deltas would report
/// 100+200=300 for a request whose true drafted count is 200.
#[tokio::test]
async fn metrics_mtp_counters_do_not_sum_cumulative_snapshots() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    let report = |drafted: u32, accepted: u32, fallback: u32| EngineStepReport {
        route: Some(GenerateRouteReport {
            crossover_decisions: BTreeMap::from([
                ("ax_mtp_draft_tokens".to_string(), drafted),
                ("ax_mtp_accepted_tokens".to_string(), accepted),
                ("ax_mtp_direct_fallback_steps".to_string(), fallback),
                ("ax_mlx_flash_next_mtp_verified_steps".to_string(), 12),
                ("ax_mlx_flash_next_mtp_accepted_steps".to_string(), 8),
                ("ax_mlx_flash_next_mtp_cursor_dropped".to_string(), 2),
            ]),
            ..Default::default()
        }),
        ..Default::default()
    };

    metrics.record_step_report("qwen3", &report(100, 80, 1));
    metrics.record_step_report("qwen3", &report(200, 150, 1));

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains("ax_engine_mtp_draft_tokens_total 200\n"),
        "cumulative snapshots 100 then 200 are 200 drafted tokens, not 300: {body}"
    );
    assert!(
        !body.contains("ax_engine_mtp_draft_tokens_total 300\n"),
        "saturating_add of running MTP totals over-counts a multi-step request"
    );
    assert!(body.contains("ax_engine_mtp_accepted_tokens_total 150\n"));
    assert!(
        !body.contains("ax_engine_mtp_accepted_tokens_total 230\n"),
        "accepted tokens must not sum 80+150"
    );
    assert!(
        body.contains("ax_engine_mtp_direct_fallback_steps_total 1\n"),
        "a re-emitted fallback snapshot of 1 must not grow the counter: {body}"
    );
    // Flash-Next MTP counters are cumulative per-request snapshots too: the
    // same running values re-emitted on every step must not be re-summed.
    assert!(body.contains("ax_engine_flash_next_mtp_verified_steps_total 12\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_accepted_steps_total 8\n"));
    assert!(
        body.contains("ax_engine_flash_next_mtp_cursor_dropped_total 2\n"),
        "a re-emitted flash-next cursor-drop snapshot must not grow the counter: {body}"
    );

    metrics.record_step_report("qwen3", &report(200, 150, 1));
    let (_, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert!(
        body.contains("ax_engine_mtp_draft_tokens_total 200\n"),
        "a later step that re-emits the same running total must not grow the counter: {body}"
    );
    assert!(body.contains("ax_engine_mtp_accepted_tokens_total 150\n"));
    assert!(body.contains("ax_engine_mtp_direct_fallback_steps_total 1\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_verified_steps_total 12\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_accepted_steps_total 8\n"));
    assert!(body.contains("ax_engine_flash_next_mtp_cursor_dropped_total 2\n"));
}

#[tokio::test]
async fn metrics_split_speculative_tokens_by_draft_source() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    // DFlash2 drafts are counted as MTP source tokens in the runner; the
    // dflash2 pair splits that share back out.
    let report =
        |mtp: u32, mtp_ok: u32, dflash2: u32, dflash2_ok: u32, ngram: u32| EngineStepReport {
            route: Some(GenerateRouteReport {
                crossover_decisions: BTreeMap::from([
                    ("ax_mtp_draft_source_mtp_tokens".to_string(), mtp),
                    ("ax_mtp_accepted_source_mtp_tokens".to_string(), mtp_ok),
                    ("ax_mtp_draft_source_dflash2_tokens".to_string(), dflash2),
                    (
                        "ax_mtp_accepted_source_dflash2_tokens".to_string(),
                        dflash2_ok,
                    ),
                    ("ax_mtp_draft_source_ngram_tokens".to_string(), ngram),
                    ("ax_mtp_accepted_source_ngram_tokens".to_string(), ngram / 2),
                ]),
                ..Default::default()
            }),
            ..Default::default()
        };

    // One request: DFlash2 rounds, then a hand-off to MTP (running totals).
    metrics.record_step_report("qwen3", &report(56, 30, 56, 30, 0));
    metrics.record_step_report("qwen3", &report(65, 36, 56, 30, 4));

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    for line in [
        "ax_engine_speculative_draft_tokens_total{draft_source=\"dflash2\"} 56\n",
        "ax_engine_speculative_draft_tokens_total{draft_source=\"mtp\"} 9\n",
        "ax_engine_speculative_draft_tokens_total{draft_source=\"ngram\"} 4\n",
        "ax_engine_speculative_draft_tokens_total{draft_source=\"hybrid_mtp\"} 0\n",
        "ax_engine_speculative_accepted_tokens_total{draft_source=\"dflash2\"} 30\n",
        "ax_engine_speculative_accepted_tokens_total{draft_source=\"mtp\"} 6\n",
        "ax_engine_speculative_accepted_tokens_total{draft_source=\"ngram\"} 2\n",
        "ax_engine_speculative_draft_tokens_total{model=\"qwen3\",draft_source=\"dflash2\"} 56\n",
    ] {
        assert!(body.contains(line), "missing {line:?}: {body}");
    }
    assert_eq!(
        body.matches("# TYPE ax_engine_speculative_draft_tokens_total counter")
            .count(),
        1
    );
}

#[tokio::test]
async fn metrics_count_dflash2_step_deltas_once_despite_cohort_changes() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);
    let report = |step_id, request_set, drafted, accepted| EngineStepReport {
        step_id: Some(step_id),
        dflash2_token_delta: Some(Dflash2TokenDelta { drafted, accepted }),
        route: Some(GenerateRouteReport {
            crossover_decisions: BTreeMap::from([
                ("ax_mlx_step_request_set".into(), request_set),
                ("ax_mtp_draft_source_mtp_tokens".into(), 99),
                ("ax_mtp_accepted_source_mtp_tokens".into(), 80),
                ("ax_mtp_draft_source_dflash2_tokens".into(), 99),
                ("ax_mtp_accepted_source_dflash2_tokens".into(), 80),
            ]),
            ..Default::default()
        }),
        ..Default::default()
    };
    for step in [
        report(1, 10, 12, 8),
        report(2, 20, 3, 1),
        report(2, 20, 3, 1),
        report(1, 10, 12, 8),
        report(3, 20, 0, 0),
    ] {
        metrics.record_step_report("qwen3", &step);
    }
    // A delta without a step id has nothing to deduplicate against and must
    // still count: the route fallback skips every step that carries a delta.
    metrics.record_step_report(
        "qwen3",
        &EngineStepReport {
            step_id: None,
            ..report(0, 20, 2, 1)
        },
    );

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains("ax_engine_speculative_draft_tokens_total{draft_source=\"dflash2\"} 17\n")
    );
    assert!(
        body.contains("ax_engine_speculative_accepted_tokens_total{draft_source=\"dflash2\"} 10\n")
    );
}

/// Node-saturation series follow the AX Serving fleet-dispatch contract:
/// config-derived series are always present once a model is loaded, while
/// measurement-derived series stay hidden until real traffic produces them.
#[tokio::test]
async fn metrics_saturation_series_feed_fleet_dispatch_contract() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let kv_blocks_total = u64::from(state.snapshot().session_config.kv_config.total_blocks);
    let app = build_router(state);

    let scrape = |app: &axum::Router| {
        let app = app.clone();
        async move {
            let (status, _, body) = text_response(
                &app,
                Request::builder()
                    .method("GET")
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            body
        }
    };

    let body = scrape(&app).await;
    assert!(body.contains(&format!("ax_runtime_kv_pages_total {kv_blocks_total}\n")));
    assert!(body.contains("ax_runtime_queue_depth 0\n"));
    // The batched-decode cohort cap governs only native MLX models; a
    // delegated-only (llama.cpp) node must not advertise batch headroom.
    assert!(!body.contains("ax_runtime_max_batch_size"));
    // Measurement-derived series stay hidden before any step or request.
    assert!(!body.contains("ax_runtime_kv_utilization"));
    assert!(!body.contains("ax_engine_step_waiting_requests"));
    assert!(!body.contains("ax_runtime_ttft_p95_ms"));
    assert!(!body.contains("ax_runtime_decode_tok_per_sec"));
    // The scrape itself is a counted HTTP request, so the error ratio is
    // already exported — at exactly 0 while nothing has failed.
    assert!(body.contains("ax_runtime_error_rate 0\n"));

    metrics.record_step_report(
        "qwen3",
        &EngineStepReport {
            kv_usage_blocks: 4,
            waiting_requests: 2,
            ..Default::default()
        },
    );
    for ttft_us in [100_000, 200_000, 300_000] {
        metrics.record_terminal_request(TerminalRequestStats {
            ttft_us: Some(ttft_us),
            decode_tok_per_sec: None,
        });
    }
    metrics.record_terminal_request(TerminalRequestStats {
        ttft_us: Some(400_000),
        decode_tok_per_sec: Some(84.0),
    });
    metrics.begin_http_request();
    metrics.record_http_status(StatusCode::INTERNAL_SERVER_ERROR);
    metrics.finish_http_request_body();

    let body = scrape(&app).await;
    assert!(body.contains("ax_engine_step_waiting_requests 2\n"));
    assert!(body.contains("ax_engine_step_waiting_requests{model=\"qwen3\"} 2\n"));
    // Queue depth combines worker command queue (0) and scheduler waiting (2).
    assert!(body.contains("ax_runtime_queue_depth 2\n"));
    #[allow(clippy::cast_precision_loss)]
    let expected_kv_utilization = 4.0_f64 / kv_blocks_total as f64;
    assert!(
        body.contains(&format!(
            "ax_runtime_kv_utilization {expected_kv_utilization}\n"
        )),
        "body must contain kv utilization {expected_kv_utilization}"
    );
    // Nearest-rank p95 over [100, 200, 300, 400] ms is 400.
    assert!(body.contains("ax_runtime_ttft_p95_ms 400\n"));
    // A single decode sample seeds the EWMA directly.
    assert!(body.contains("ax_runtime_decode_tok_per_sec 84\n"));
    assert!(body.contains("ax_engine_generation_completed_requests_total 4\n"));
    // One failed request out of all counted requests (including the scrapes
    // themselves): strictly positive ratio below 1.
    assert!(body.contains("ax_runtime_error_rate 0."));
}

/// The counter-type step series are process-scoped: unloading a model must not
/// reset the unlabeled aggregate to zero on the next scrape.
#[tokio::test]
async fn metrics_step_counters_survive_model_unload() {
    let state = llama_cpp_state();
    let metrics = state.metrics.clone();
    let app = build_router(state);

    metrics.record_step_report(
        "qwen3",
        &EngineStepReport {
            scheduled_requests: 2,
            scheduled_tokens: 4,
            ..Default::default()
        },
    );
    metrics.record_step_report(
        "qwen3",
        &EngineStepReport {
            scheduled_requests: 1,
            scheduled_tokens: 2,
            ..Default::default()
        },
    );

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("ax_engine_steps_total 2\n"), "{body}");

    // The /v1/model/unload path prunes the retired generation's step stats via
    // `remove_model_step_stats`, which folds the counts into the process scope.
    metrics.remove_model_step_stats("qwen3");

    let (status, _, body) = text_response(
        &app,
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        body.contains("ax_engine_steps_total 2\n"),
        "the unlabeled steps counter must survive an unload, not reset to 0: {body}"
    );
    // The retired generation's per-model labeled series is gone.
    assert!(!body.contains("ax_engine_steps_total{model=\"qwen3\"}"));
    // With no live model holding a cached step, the gauge series must be
    // skipped entirely: a `kv_free_blocks 0` line would read as an exhausted
    // cache rather than an absent model.
    assert!(
        !body.contains("ax_engine_kv_free_blocks"),
        "gauge series must not be emitted when no live model has a cached step: {body}"
    );
    assert!(
        !body.contains("ax_engine_step_scheduled_requests"),
        "step gauges must not be emitted when no live model has a cached step: {body}"
    );
}
