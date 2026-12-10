use std::collections::BTreeMap;

use ax_engine_core::RequestId;
use ax_engine_core::scheduler::{
    DFLASH2_ACCEPTED_REQUEST_PREFIX, DFLASH2_DRAFTED_REQUEST_PREFIX, ExecutionMode,
    PREFILL_SPLIT_END_ROUTE_PREFIX, ROUTE_EVIDENCE_REQUEST_PREFIX, prefill_split_end_route_key,
};

use crate::generate::GenerateRouteReport;
use crate::request::{Dflash2TokenDelta, EngineStepReport, SessionRequestReport};

use super::LLAMA_CPP_STREAM_EXECUTION_PLAN;

const DFLASH2_DRAFTED: &str = "ax_mtp_draft_source_dflash2_tokens";
const DFLASH2_ACCEPTED: &str = "ax_mtp_accepted_source_dflash2_tokens";

pub(super) fn strip_batch_dflash2_counters(route: &mut GenerateRouteReport) {
    for key in [DFLASH2_DRAFTED, DFLASH2_ACCEPTED] {
        if let Some(count) = route.crossover_decisions.get_mut(key) {
            *count = 0;
        }
    }
}

pub(super) fn apply_dflash2_step(
    decisions: &[(String, u32)],
    routes: &mut BTreeMap<u64, GenerateRouteReport>,
) -> Dflash2TokenDelta {
    let mut delta = Dflash2TokenDelta::default();
    for (key, count) in decisions {
        if let Some(scoped) = key.strip_prefix(ROUTE_EVIDENCE_REQUEST_PREFIX) {
            if let Some((id, label)) = scoped.split_once(':')
                && let Ok(request_id) = id.parse::<u64>()
                && let Some(route) = routes.get_mut(&request_id)
            {
                let value = route
                    .crossover_decisions
                    .entry(format!("axq_route_{label}"))
                    .or_default();
                *value = value.saturating_add(*count);
            }
            continue;
        }
        let (request, route_key, total) =
            if let Some(id) = key.strip_prefix(DFLASH2_DRAFTED_REQUEST_PREFIX) {
                (id, DFLASH2_DRAFTED, &mut delta.drafted)
            } else if let Some(id) = key.strip_prefix(DFLASH2_ACCEPTED_REQUEST_PREFIX) {
                (id, DFLASH2_ACCEPTED, &mut delta.accepted)
            } else {
                continue;
            };
        let Ok(request_id) = request.parse::<u64>() else {
            continue;
        };
        *total = total.saturating_add(*count);
        // The full-route branch creates the record before the first decode.
        // A compact step still has that live record, including on cancellation.
        if let Some(route) = routes.get_mut(&request_id) {
            let value = route
                .crossover_decisions
                .entry(route_key.into())
                .or_default();
            *value = value.saturating_add(*count);
        }
    }
    delta
}

// Crossover-decision keys that monotonically grow within a single Session.generate()
// call and would be silently zeroed by a plain last-step-wins merge. Prefix-reuse
// counters land on the prefill step only; without max-merge they are overwritten by
// the subsequent decode steps, which is the bug the W1 evidence report identified.
//
// Decode-path identity counters (pipeline / single / ngram / decode steps) are
// cumulative on the MLX request state: prefill snapshots carry bootstrap only,
// and later decode snapshots must max-merge into the stored route so terminal
// SSE telemetry is not frozen at the prefill-only map (2026-07-26 Gemma@2048).
const MONOTONIC_CROSSOVER_DECISION_KEYS: &[&str] = &[
    "prefix_reused_requests",
    "live_share_hits",
    "retained_cache_hits",
    "prefix_reused_blocks",
    "prefix_reused_tokens",
    // Physical MLX restore is per-step delta telemetry. A later store-only
    // prefill chunk emits the key at 0; last-wins would drop cached_tokens.
    "ax_mlx_prefix_cache_reused_tokens",
    // Restore hits must survive later store-only steps. Keep the observed
    // high-water value, not a sum: route snapshots can be merged repeatedly.
    "ax_mlx_prefix_cache_hits",
    "ax_mlx_prefix_cache_native_hits",
    "ax_mlx_prefix_cache_disk_hits",
    "blocked_prefix_reuse_requests",
    "blocked_prefix_reuse_blocks",
    "blocked_prefix_reuse_tokens",
    "max_prefix_blocks_reused_per_request",
    "branch_prefill_requests",
    "branch_decode_requests",
    "branch_prefill_tail_tokens",
    "branch_decode_tokens",
    "ax_mlx_decode_steps",
    "ax_mlx_decode_wall_us",
    "ax_mlx_direct_bootstrap_steps",
    "ax_mlx_direct_bootstrap_wall_us",
    "ax_mlx_direct_pipeline_steps",
    "ax_mlx_direct_pipeline_wall_us",
    "ax_mlx_direct_pipeline_forward_wall_us",
    "ax_mlx_direct_pipeline_async_eval_wall_us",
    "ax_mlx_direct_pipeline_pending_eval_wall_us",
    "ax_mlx_single_decode_steps",
    "ax_mlx_single_decode_wall_us",
    "ax_mlx_ngram_decode_steps",
    "ax_mlx_ngram_decode_wall_us",
    "ax_mlx_production_decode_evals",
    DFLASH2_DRAFTED,
    DFLASH2_ACCEPTED,
];

/// True when the stored route already observed real decode work (pipeline /
/// single / ngram / outer decode counters). Prefill-only snapshots that only
/// carry bootstrap must keep refreshing until decode counters appear.
pub(super) fn route_has_decode_path_work(route: &GenerateRouteReport) -> bool {
    const KEYS: &[&str] = &[
        "ax_mlx_direct_pipeline_steps",
        "ax_mlx_single_decode_steps",
        "ax_mlx_ngram_decode_steps",
        "ax_mlx_decode_steps",
    ];
    KEYS.iter().any(|key| route.decision(key).unwrap_or(0) > 0)
}

/// Decide whether this native step must materialise full route metadata.
///
/// Multi-token, initial and terminal updates capture the full route.
/// A single-token step can skip it once the stored route has decode counters.
/// Its step-local diagnostics remain available through `native_step_local_route`.
pub(super) fn native_step_needs_route_capture(
    batch_tokens: u32,
    ttft_events: u32,
    has_terminal_update: bool,
    any_request_missing_route: bool,
    any_stored_route_lacks_decode_work: bool,
) -> bool {
    batch_tokens > 1
        || ttft_events > 0
        || has_terminal_update
        || any_request_missing_route
        || any_stored_route_lacks_decode_work
}

fn flash_next_mtp_counter(key: &str) -> bool {
    matches!(
        key,
        "ax_mlx_flash_next_mtp_cursor_initialized"
            | "ax_mlx_flash_next_mtp_cursor_restored"
            | "ax_mlx_flash_next_mtp_resumed_without_cursor"
            | "ax_mlx_flash_next_mtp_prefill_absorb_failures"
            | "ax_mlx_flash_next_mtp_cursor_dropped"
            | "ax_mlx_flash_next_mtp_cursor_paused_steps"
            | "ax_mlx_flash_next_mtp_cursor_resumed"
            | "ax_mlx_flash_next_mtp_cursor_pause_overflows"
            | "ax_mlx_flash_next_mtp_verified_steps"
            | "ax_mlx_flash_next_mtp_accepted_steps"
            | "ax_mlx_flash_next_mtp_step_errors"
    ) || key.starts_with("ax_mlx_flash_next_mtp_direct_fallback_")
}

/// Preserve step-local diagnostics when full route conversion is skipped.
pub(super) fn native_step_local_route(
    outcome: &ax_engine_core::EngineStepOutcome,
) -> Option<GenerateRouteReport> {
    let batch = outcome.schedule_plan.execution_batch.as_ref()?;
    let has_prefill = batch
        .items
        .iter()
        .any(|item| item.mode == ExecutionMode::Prefill);
    let mut route = GenerateRouteReport::default();
    let mut request_set = None;
    let mut has_flash_next_mtp = false;
    for (key, value) in &batch.route_metadata.crossover_decisions {
        let key_text = key.as_str();
        if key_text == "ax_mlx_step_request_set" {
            request_set = Some((key, *value));
        }
        let mtp = *value != 0 && flash_next_mtp_counter(key_text);
        has_flash_next_mtp |= mtp;
        if *value != 0
            && ((has_prefill && key.starts_with(PREFILL_SPLIT_END_ROUTE_PREFIX))
                || mtp
                || matches!(
                    key_text,
                    "ax_mlx_flash_next_selected_expert_gathers"
                        | "ax_mlx_flash_next_selected_expert_payload_kib"
                        | "ax_mlx_flash_next_qsa_paired_gather_tiles"
                ))
        {
            route.crossover_decisions.insert(key.clone(), *value);
        }
    }
    // The server differences cumulative counters by request set. Cancellation
    // can end the request without another full route report.
    if has_flash_next_mtp && let Some((key, value)) = request_set {
        route.crossover_decisions.insert(key.clone(), value);
    }
    (!route.crossover_decisions.is_empty()).then_some(route)
}

pub(super) fn update_flash_next_mtp_counters(
    stored: &mut GenerateRouteReport,
    step: &GenerateRouteReport,
) {
    for (key, value) in &step.crossover_decisions {
        if flash_next_mtp_counter(key) {
            if let Some(observed) = stored.crossover_decisions.get_mut(key) {
                *observed = *value;
            } else {
                stored.crossover_decisions.insert(key.clone(), *value);
            }
        }
    }
}

pub(super) fn stream_prefill_split_route(
    step: &EngineStepReport,
    request_id: u64,
) -> Option<GenerateRouteReport> {
    let route = step.route.as_ref()?;
    let key = prefill_split_end_route_key(RequestId(request_id));
    let end = route.decision(&key).filter(|end| *end > 0)?;
    Some(GenerateRouteReport {
        crossover_decisions: [(key, end)].into(),
        ..GenerateRouteReport::default()
    })
}

pub(super) fn restrict_prefill_split_telemetry(
    route: &mut GenerateRouteReport,
    request_id: Option<u64>,
) {
    let mut allowed_key = None;
    route.crossover_decisions.retain(|key, value| {
        !key.starts_with(PREFILL_SPLIT_END_ROUTE_PREFIX)
            || (*value > 0
                && request_id.is_some_and(|id| {
                    key.as_str()
                        == allowed_key
                            .get_or_insert_with(|| prefill_split_end_route_key(RequestId(id)))
                            .as_str()
                }))
    });
}

// Apply per-step route metadata onto the route accumulated so far for the same
// request. String fields are last-wins, except `prefix_cache_path` keeps a more
// informative stored value rather than being clobbered by the decode-step default
// of "metadata_lookup". Crossover decisions keyed by `MONOTONIC_CROSSOVER_DECISION_KEYS`
// are merged via max(); all others fall back to last-wins to preserve current
// behaviour for non-prefix-reuse telemetry. Restore source retains the latest
// nonzero observation; zero means that this step did not restore anything.
/// Drop the prefix-cache reuse telemetry from a per-request copy of a batch
/// route (see the decode-item handling in `step_report_with_request_ids`).
pub(super) fn strip_prefix_reuse_telemetry(route: &mut GenerateRouteReport) {
    route.prefix_cache_path = None;
    route.crossover_decisions.retain(|key, _| {
        !(key.starts_with("ax_mlx_prefix_cache_")
            || matches!(
                key.as_str(),
                "prefix_reused_requests"
                    | "live_share_hits"
                    | "retained_cache_hits"
                    | "prefix_reused_blocks"
                    | "prefix_reused_tokens"
            ))
    });
}

pub(super) fn merge_native_route_into(stored: &mut GenerateRouteReport, new: GenerateRouteReport) {
    if new.execution_plan.is_some() {
        stored.execution_plan = new.execution_plan;
    }
    if new.attention_route.is_some() {
        stored.attention_route = new.attention_route;
    }
    if new.kv_mode.is_some() {
        stored.kv_mode = new.kv_mode;
    }
    if new.barrier_mode.is_some() {
        stored.barrier_mode = new.barrier_mode;
    }
    match (
        stored.prefix_cache_path.as_deref(),
        new.prefix_cache_path.as_deref(),
    ) {
        (Some(existing), Some("metadata_lookup")) if existing != "metadata_lookup" => {
            // Keep the more informative stored value.
        }
        (_, Some(_)) => stored.prefix_cache_path = new.prefix_cache_path,
        _ => {}
    }
    for (key, new_val) in new.crossover_decisions {
        if key == "ax_mlx_prefix_cache_restore_source" && new_val == 0 {
            stored.crossover_decisions.entry(key).or_insert(0);
            continue;
        }
        if MONOTONIC_CROSSOVER_DECISION_KEYS.contains(&key.as_str()) {
            let slot = stored.crossover_decisions.entry(key).or_insert(0);
            *slot = (*slot).max(new_val);
        } else {
            stored.crossover_decisions.insert(key, new_val);
        }
    }
}

pub(super) fn llama_cpp_stream_route() -> GenerateRouteReport {
    GenerateRouteReport::with_execution_plan(LLAMA_CPP_STREAM_EXECUTION_PLAN)
}

pub(super) fn apply_native_step_route_to_report(
    report: &mut SessionRequestReport,
    step: &EngineStepReport,
) {
    if let Some(route) = step.route.as_ref() {
        // The step route carries batch-level DFlash2 sums. A per-request
        // report keeps only what apply_dflash2_step recorded for this
        // request; max-merging the batch sum would pin a sibling's tokens
        // on this request's terminal report.
        let mut route = route.clone();
        strip_batch_dflash2_counters(&mut route);
        merge_native_route_into(&mut report.route, route);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_tokens_stay_with_their_request_across_cohort_changes() {
        let mut routes = BTreeMap::from([
            (11, GenerateRouteReport::default()),
            (22, GenerateRouteReport::default()),
        ]);
        let step = [
            (format!("{DFLASH2_DRAFTED_REQUEST_PREFIX}11"), 8),
            (format!("{DFLASH2_ACCEPTED_REQUEST_PREFIX}11"), 6),
            (format!("{DFLASH2_DRAFTED_REQUEST_PREFIX}22"), 4),
            (format!("{DFLASH2_ACCEPTED_REQUEST_PREFIX}22"), 2),
        ];
        assert_eq!(
            apply_dflash2_step(&step, &mut routes),
            Dflash2TokenDelta {
                drafted: 12,
                accepted: 8
            }
        );

        let mut batch_route = GenerateRouteReport::default();
        batch_route
            .crossover_decisions
            .insert(DFLASH2_DRAFTED.into(), 12);
        batch_route
            .crossover_decisions
            .insert(DFLASH2_ACCEPTED.into(), 8);
        strip_batch_dflash2_counters(&mut batch_route);
        merge_native_route_into(routes.get_mut(&11).unwrap(), batch_route);

        // Request 22 leaves the cohort. A compact step updates only request 11.
        let next = [
            (format!("{DFLASH2_DRAFTED_REQUEST_PREFIX}11"), 3),
            (format!("{DFLASH2_ACCEPTED_REQUEST_PREFIX}11"), 1),
        ];
        assert_eq!(
            apply_dflash2_step(&next, &mut routes),
            Dflash2TokenDelta {
                drafted: 3,
                accepted: 1
            }
        );
        assert_eq!(routes[&11].decision(DFLASH2_ACCEPTED), Some(7));
        assert_eq!(routes[&22].decision(DFLASH2_ACCEPTED), Some(2));
        assert_eq!(routes[&11].decision(DFLASH2_DRAFTED), Some(11));
        assert_eq!(routes[&22].decision(DFLASH2_DRAFTED), Some(4));
        assert_eq!(
            apply_dflash2_step(&[], &mut routes),
            Dflash2TokenDelta::default()
        );
    }

    #[test]
    fn terminal_report_merge_drops_batch_dflash2_sums() {
        use crate::request::SessionRequestState;

        let mut report = SessionRequestReport {
            request_id: 11,
            model_id: "qwen3".into(),
            state: SessionRequestState::Finished,
            prompt_tokens: Vec::new(),
            processed_prompt_tokens: 0,
            output_tokens: Vec::new(),
            output_token_logprobs: Vec::new(),
            prompt_len: 0,
            output_len: 0,
            max_output_tokens: 0,
            cancel_requested: false,
            execution_plan_ref: None,
            route: GenerateRouteReport::default(),
            finish_reason: None,
            terminal_stop_reason: None,
            last_error: None,
        };
        // The stored per-request route holds this request's own counters.
        report
            .route
            .crossover_decisions
            .insert(DFLASH2_DRAFTED.into(), 8);
        report
            .route
            .crossover_decisions
            .insert(DFLASH2_ACCEPTED.into(), 6);
        // The terminal step's batch route carries the cohort sum (8 + 4).
        let step = EngineStepReport {
            route: Some(GenerateRouteReport {
                crossover_decisions: BTreeMap::from([
                    (DFLASH2_DRAFTED.into(), 12),
                    (DFLASH2_ACCEPTED.into(), 8),
                    ("ax_mlx_step_request_set".into(), 7),
                ]),
                ..Default::default()
            }),
            ..Default::default()
        };
        apply_native_step_route_to_report(&mut report, &step);
        assert_eq!(report.route.decision(DFLASH2_DRAFTED), Some(8));
        assert_eq!(report.route.decision(DFLASH2_ACCEPTED), Some(6));
        // Other batch telemetry still merges into the terminal report.
        assert_eq!(report.route.decision("ax_mlx_step_request_set"), Some(7));
    }

    #[test]
    fn route_evidence_is_request_owned_and_kept_across_steps() {
        let mut routes = BTreeMap::from([
            (17, GenerateRouteReport::default()),
            (21, GenerateRouteReport::default()),
        ]);
        let first = [
            (
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}17:decode_rounds"),
                1,
            ),
            (
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}21:decode_rounds"),
                1,
            ),
            (
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}17:decline_output-budget-exhausted"),
                1,
            ),
            (
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}21:dflash2_rounds"),
                1,
            ),
        ];
        assert_eq!(
            apply_dflash2_step(&first, &mut routes),
            Dflash2TokenDelta::default()
        );
        let next = [
            (
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}21:decode_rounds"),
                1,
            ),
            (
                format!("{ROUTE_EVIDENCE_REQUEST_PREFIX}21:handoff_direct"),
                1,
            ),
        ];
        apply_dflash2_step(&next, &mut routes);
        assert_eq!(routes[&17].decision("axq_route_decode_rounds"), Some(1));
        assert_eq!(routes[&21].decision("axq_route_decode_rounds"), Some(2));
        assert_eq!(
            routes[&17].decision("axq_route_decline_output-budget-exhausted"),
            Some(1)
        );
        assert_eq!(
            routes[&21].decision("axq_route_decline_output-budget-exhausted"),
            None
        );
        assert_eq!(routes[&21].decision("axq_route_dflash2_rounds"), Some(1));
        assert_eq!(routes[&21].decision("axq_route_handoff_direct"), Some(1));
    }

    #[test]
    fn merge_native_route_preserves_prefix_reuse_counters_across_steps() {
        // Simulate a Session.generate() call: prefill step writes prefix-reuse
        // telemetry; subsequent decode steps land with zero prefix-reuse values
        // and a default "metadata_lookup" prefix_cache_path. Without the merge
        // fix, the prefill values are silently overwritten.
        let mut stored = GenerateRouteReport {
            execution_plan: Some("native.mlx.qwen3".to_string()),
            attention_route: Some("mlx_native".to_string()),
            kv_mode: Some("paged".to_string()),
            prefix_cache_path: Some("retained_prompt_prefix_cache".to_string()),
            barrier_mode: Some("eager".to_string()),
            crossover_decisions: [
                ("retained_cache_hits".to_string(), 1u32),
                ("prefix_reused_blocks".to_string(), 32),
                ("prefix_reused_tokens".to_string(), 512),
                ("ax_mlx_kv_logical_tokens".to_string(), 519),
            ]
            .into_iter()
            .collect(),
        };
        let decode_step = GenerateRouteReport {
            execution_plan: Some("native.mlx.qwen3".to_string()),
            attention_route: Some("mlx_native".to_string()),
            kv_mode: Some("paged".to_string()),
            prefix_cache_path: Some("metadata_lookup".to_string()),
            barrier_mode: Some("eager".to_string()),
            crossover_decisions: [
                ("retained_cache_hits".to_string(), 0u32),
                ("prefix_reused_blocks".to_string(), 0),
                ("prefix_reused_tokens".to_string(), 0),
                ("ax_mlx_kv_logical_tokens".to_string(), 520),
            ]
            .into_iter()
            .collect(),
        };

        merge_native_route_into(&mut stored, decode_step);

        assert_eq!(
            stored.prefix_cache_path.as_deref(),
            Some("retained_prompt_prefix_cache"),
            "decode-step default should not clobber a real prefix_cache_path"
        );
        assert_eq!(
            stored.crossover_decisions.get("retained_cache_hits"),
            Some(&1)
        );
        assert_eq!(
            stored.crossover_decisions.get("prefix_reused_blocks"),
            Some(&32)
        );
        assert_eq!(
            stored.crossover_decisions.get("prefix_reused_tokens"),
            Some(&512)
        );
        assert_eq!(
            stored.crossover_decisions.get("ax_mlx_kv_logical_tokens"),
            Some(&520),
            "non-monotonic counters take the latest value"
        );
    }

    #[test]
    fn merge_native_route_preserves_physical_mlx_prefix_reuse_across_store_only_steps() {
        let mut stored = GenerateRouteReport {
            crossover_decisions: [
                ("prefix_reused_tokens".to_string(), 512u32),
                ("ax_mlx_prefix_cache_reused_tokens".to_string(), 128),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let store_only = GenerateRouteReport {
            crossover_decisions: [
                ("ax_mlx_prefix_cache_reused_tokens".to_string(), 0u32),
                ("ax_mlx_prefix_cache_stores".to_string(), 1),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        merge_native_route_into(&mut stored, store_only);
        assert_eq!(
            stored
                .crossover_decisions
                .get("ax_mlx_prefix_cache_reused_tokens"),
            Some(&128),
            "physical MLX restore must survive a later store-only step"
        );
        assert_eq!(
            stored.crossover_decisions.get("ax_mlx_prefix_cache_stores"),
            Some(&1)
        );
    }

    #[test]
    fn merge_native_route_retains_restore_hits_and_source_across_store_steps() {
        for (source, tier_key) in [
            (2, "ax_mlx_prefix_cache_native_hits"),
            (2, "ax_mlx_prefix_cache_hits"),
            (3, "ax_mlx_prefix_cache_disk_hits"),
        ] {
            let mut stored = GenerateRouteReport {
                crossover_decisions: [
                    (tier_key.to_string(), 1),
                    ("ax_mlx_prefix_cache_restore_source".to_string(), source),
                    ("ax_mlx_prefix_cache_entries".to_string(), 4),
                    ("ax_mlx_prefix_cache_bytes_kib".to_string(), 100),
                ]
                .into_iter()
                .collect(),
                ..Default::default()
            };
            let store_only = GenerateRouteReport {
                crossover_decisions: [
                    (tier_key.to_string(), 0),
                    ("ax_mlx_prefix_cache_restore_source".to_string(), 0),
                    ("ax_mlx_prefix_cache_stores".to_string(), 1),
                    ("ax_mlx_prefix_cache_entries".to_string(), 2),
                    ("ax_mlx_prefix_cache_bytes_kib".to_string(), 60),
                ]
                .into_iter()
                .collect(),
                ..Default::default()
            };
            merge_native_route_into(&mut stored, store_only.clone());
            merge_native_route_into(&mut stored, store_only);
            assert_eq!(stored.decision(tier_key), Some(1));
            assert_eq!(
                stored.decision("ax_mlx_prefix_cache_restore_source"),
                Some(source)
            );
            assert_eq!(stored.decision("ax_mlx_prefix_cache_entries"), Some(2));
            assert_eq!(stored.decision("ax_mlx_prefix_cache_bytes_kib"), Some(60));
            assert_eq!(stored.decision("ax_mlx_prefix_cache_stores"), Some(1));
            let replayed = stored.clone();
            merge_native_route_into(&mut stored, replayed);
            assert_eq!(
                stored.decision(tier_key),
                Some(1),
                "replay must not double count"
            );
            merge_native_route_into(
                &mut stored,
                GenerateRouteReport {
                    crossover_decisions: [("ax_mlx_prefix_cache_restore_source".to_string(), 2)]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                },
            );
            assert_eq!(
                stored.decision("ax_mlx_prefix_cache_restore_source"),
                Some(2),
                "source is the latest observed nonzero tier, not the largest tier code"
            );
        }
    }

    #[test]
    fn merge_native_route_takes_max_for_monotonic_counters() {
        let mut stored = GenerateRouteReport {
            crossover_decisions: [("prefix_reused_blocks".to_string(), 4u32)]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let new = GenerateRouteReport {
            crossover_decisions: [("prefix_reused_blocks".to_string(), 32u32)]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        merge_native_route_into(&mut stored, new);
        assert_eq!(
            stored.crossover_decisions.get("prefix_reused_blocks"),
            Some(&32)
        );

        let smaller = GenerateRouteReport {
            crossover_decisions: [("prefix_reused_blocks".to_string(), 1u32)]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        merge_native_route_into(&mut stored, smaller);
        assert_eq!(
            stored.crossover_decisions.get("prefix_reused_blocks"),
            Some(&32),
            "smaller monotonic value must not overwrite the max"
        );
    }

    #[test]
    fn merge_native_route_upgrades_metadata_lookup_to_real_path() {
        let mut stored = GenerateRouteReport {
            prefix_cache_path: Some("metadata_lookup".to_string()),
            ..Default::default()
        };
        let new = GenerateRouteReport {
            prefix_cache_path: Some("retained_prompt_prefix_cache".to_string()),
            ..Default::default()
        };
        merge_native_route_into(&mut stored, new);
        assert_eq!(
            stored.prefix_cache_path.as_deref(),
            Some("retained_prompt_prefix_cache")
        );
    }

    #[test]
    fn merge_native_route_maxes_pipeline_decode_counters() {
        // Prefill stores bootstrap only; terminal decode must raise pipeline
        // steps rather than last-wins zeroing or freezing the prefill map.
        let mut stored = GenerateRouteReport {
            crossover_decisions: [
                ("ax_mlx_direct_bootstrap_steps".to_string(), 1u32),
                ("ax_mlx_direct_pipeline_steps".to_string(), 0u32),
                ("ax_mlx_decode_steps".to_string(), 0u32),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let terminal = GenerateRouteReport {
            crossover_decisions: [
                ("ax_mlx_direct_bootstrap_steps".to_string(), 1u32),
                ("ax_mlx_direct_pipeline_steps".to_string(), 127u32),
                ("ax_mlx_decode_steps".to_string(), 127u32),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        merge_native_route_into(&mut stored, terminal);
        assert_eq!(
            stored
                .crossover_decisions
                .get("ax_mlx_direct_pipeline_steps"),
            Some(&127)
        );
        assert_eq!(
            stored.crossover_decisions.get("ax_mlx_decode_steps"),
            Some(&127)
        );
        assert_eq!(
            stored
                .crossover_decisions
                .get("ax_mlx_direct_bootstrap_steps"),
            Some(&1)
        );
    }

    #[test]
    fn route_has_decode_path_work_ignores_bootstrap_only() {
        let bootstrap_only = GenerateRouteReport {
            crossover_decisions: [("ax_mlx_direct_bootstrap_steps".to_string(), 1u32)]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        assert!(
            !route_has_decode_path_work(&bootstrap_only),
            "bootstrap-only prefill snapshot is not decode work"
        );
        let pipeline = GenerateRouteReport {
            crossover_decisions: [("ax_mlx_direct_pipeline_steps".to_string(), 3u32)]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        assert!(route_has_decode_path_work(&pipeline));
    }

    #[test]
    fn native_step_needs_route_capture_refreshes_until_decode_and_terminal() {
        // Intermediate pure single-token decode after counters exist can skip.
        assert!(!native_step_needs_route_capture(1, 0, false, false, false));
        // Prefill / multi-token / terminal / missing / bootstrap-only must capture.
        assert!(native_step_needs_route_capture(2, 0, false, false, false));
        assert!(native_step_needs_route_capture(1, 1, false, false, false));
        assert!(native_step_needs_route_capture(1, 0, true, false, false));
        assert!(native_step_needs_route_capture(1, 0, false, true, false));
        assert!(native_step_needs_route_capture(1, 0, false, false, true));
    }

    #[test]
    fn native_step_local_route_retains_split_end_on_single_token_step() {
        use ax_engine_core::scheduler::{
            ExecutionBatch, ExecutionItem, PositionRange, RouteMetadata, SchedulePlan,
        };
        use ax_engine_core::{EngineStepOutcome, StepId, StepMetrics, WorkUnitKind};

        let key = prefill_split_end_route_key(RequestId(7));
        let mut route_metadata = RouteMetadata::empty();
        route_metadata.crossover_decisions = vec![
            (key.clone(), 2048),
            (prefill_split_end_route_key(RequestId(8)), 0),
            ("ax_mlx_flash_next_selected_expert_gathers".into(), 4),
            ("ax_mlx_flash_next_qsa_paired_gather_tiles".into(), 2),
            ("unrelated_counter".into(), 3),
        ];
        let step_id = StepId(13);
        let outcome = EngineStepOutcome {
            admitted_requests: Vec::new(),
            cleanup_results: Vec::new(),
            metrics: StepMetrics {
                scheduled_tokens: 1,
                ..StepMetrics::default()
            },
            schedule_plan: SchedulePlan {
                step_id,
                selected_requests: vec![RequestId(7)],
                deferred_requests: Vec::new(),
                memory_blocked_requests: Vec::new(),
                route_deferred_requests: Vec::new(),
                execution_batch: Some(ExecutionBatch {
                    step_id,
                    model_id: "flash-next".into(),
                    execution_plan_ref: None,
                    items: vec![ExecutionItem {
                        request_id: RequestId(7),
                        mode: ExecutionMode::Prefill,
                        planned_work_unit: WorkUnitKind::PrefillChunk,
                        input_token_slice: vec![9],
                        reused_prefix_token_slice: Vec::new(),
                        position_range: PositionRange {
                            start: 2047,
                            end_exclusive: 2048,
                        },
                        scheduled_token_count: 1,
                        block_table_ref: RequestId(7),
                        prefix_tokens_reused: 0,
                        prefix_blocks_reused: 0,
                    }],
                    total_scheduled_tokens: 1,
                    route_metadata,
                }),
            },
            runner_output: None,
            sampled_tokens: Vec::new(),
        };
        assert_eq!(
            native_step_local_route(&outcome).map(|route| route.crossover_decisions),
            Some(
                [
                    (key, 2048),
                    ("ax_mlx_flash_next_selected_expert_gathers".into(), 4),
                    ("ax_mlx_flash_next_qsa_paired_gather_tiles".into(), 2),
                ]
                .into()
            ),
        );
    }
}
