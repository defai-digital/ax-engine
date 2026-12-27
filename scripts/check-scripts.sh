#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

ROOT_DIR="$AX_REPO_ROOT"
PYTHON_BIN="$AX_PYTHON_BIN"

cleanup() {
    ax_rm_rf "$ROOT_DIR/scripts/__pycache__"
}

trap 'ax_run_cleanup "$?" cleanup' EXIT

cd "$ROOT_DIR"

"$AX_PYTHON_BIN" -m py_compile scripts/validate_unlimited_ocr2.py
"$AX_PYTHON_BIN" -m unittest scripts/test_validate_unlimited_ocr2.py
"$AX_PYTHON_BIN" scripts/validate_unlimited_ocr2.py --help >/dev/null

assert_exit_status() {
    local expected="$1"
    local status
    shift

    set +e
    "$@"
    status=$?
    set -e

    if [[ "$status" != "$expected" ]]; then
        echo "expected exit $expected, got $status: $*" >&2
        return 1
    fi
}

assert_exit_status 1 bash -c 'set -euo pipefail; source scripts/lib/common.sh; cleanup(){ :; }; trap '\''ax_run_cleanup "$?" cleanup'\'' EXIT; false'
assert_exit_status 7 bash -c 'set -euo pipefail; source scripts/lib/common.sh; cleanup(){ return 7; }; trap '\''ax_run_cleanup "$?" cleanup'\'' EXIT; true'
assert_exit_status 1 bash -c 'set -euo pipefail; source scripts/lib/common.sh; cleanup(){ return 7; }; trap '\''ax_run_cleanup "$?" cleanup'\'' EXIT; false'

bash -n scripts/*.sh scripts/lib/*.sh scripts/check-qa.sh

# Documented direct-execution entry points keep an executable mode bit.
for entry_point in \
    scripts/qualify_qwen38_27b.py \
    scripts/qualify_qwen38_flash_next.py \
    scripts/check_qwen38_primary_claims.py \
    scripts/bench_mlx_inference_stack.py \
    scripts/bench_mtp_prefill_ttft_report.py \
    scripts/probe_mlx_model_support.py \
    scripts/qa_gemma4_multimodal.py \
    scripts/render_mlx_prefill_breakdown_report.py \
    scripts/run_flash_next_generate_matrix.py \
    scripts/verify_embedding_models.py; do
    if [[ ! -x "$entry_point" ]]; then
        echo "documented entry point is not executable: $entry_point" >&2
        exit 1
    fi
done

# Dedicated offline QA harness gate (bank + unit tests + py_compile).
bash scripts/check-qa.sh
"$PYTHON_BIN" -m py_compile \
  scripts/download_model.py \
  scripts/test_download_model.py \
  scripts/check_tendem_parity.py \
  scripts/simulate_dflash2_tree.py \
  scripts/test_check_tendem_parity.py \
  scripts/test_simulate_dflash2_tree.py \
  scripts/simulate_mtp_verify_prefix.py \
  scripts/test_simulate_mtp_verify_prefix.py \
  scripts/probe_hybrid_prefix_reuse.py \
  scripts/test_probe_hybrid_prefix_reuse.py \
  scripts/check_first_text_by_length.py \
  scripts/test_check_first_text_by_length.py \
  scripts/probe_agent_turn_reuse.py \
  scripts/test_probe_agent_turn_reuse.py \
  scripts/bench_ax_serving.py \
  scripts/test_bench_ax_serving.py \
  scripts/observe_serving_cpu.py \
  scripts/test_observe_serving_cpu.py \
  scripts/audit_flash_next_mixed_serving.py \
  scripts/test_audit_flash_next_mixed_serving.py \
  scripts/tune_flash_next_serving.py \
  scripts/test_tune_flash_next_serving.py \
  scripts/compare_ax_serving_runs.py \
  scripts/test_compare_ax_serving_runs.py \
  scripts/bench_single_client_mlx_serving.py \
  scripts/test_bench_single_client_mlx_serving.py \
  scripts/bench_ax_multimodel_serving.py \
  scripts/test_bench_ax_multimodel_serving.py \
  scripts/bench_qwen_gemma_flip_target.py \
  scripts/test_bench_qwen_gemma_flip_target.py \
  scripts/run_qwen_gemma_flip_campaign.py \
  scripts/test_run_qwen_gemma_flip_campaign.py \
  scripts/summarize_qwen_gemma_flip_campaign.py \
  scripts/test_summarize_qwen_gemma_flip_campaign.py \
  scripts/bench_embedding_models.py \
  scripts/bench_embedding_fair.py \
  scripts/bench_embedding_ingest_scale.py \
  scripts/verify_embedding_models.py \
  scripts/test_bench_embedding_fair.py \
  scripts/test_bench_embedding_ingest_scale.py \
  scripts/test_embedding_server_ports.py \
  scripts/check_ax_serving_benchmark_artifact.py \
  scripts/test_ax_serving_benchmark_artifact.py \
  scripts/openwebui_e2e.py \
  scripts/test_openwebui_e2e.py \
  scripts/test_qa_checkers.py \
  scripts/test_qa_sampling.py \
  scripts/test_run_qa_matrix.py \
  scripts/test_qa_surface_probes.py \
  scripts/test_qa_embedding_probes.py \
  scripts/test_qa_client_templates.py \
  scripts/run_qa_matrix.py \
  qa/run_qa.py \
  qa/surface_probes.py \
  qa/embedding_probes.py \
  qa/embedding_bank.py \
  qa/checkers.py \
  qa/prompts.py \
  qa/prompt_def.py \
  qa/question_bank.py \
  qa/reporter.py \
  qa/client.py \
  qa/run_ds4_qa.py \
  qa/ds4_questions.py \
  scripts/test_ds4_qa_grader.py \
  scripts/render_ax_serving_benchmark_report.py \
  scripts/test_render_ax_serving_benchmark_report.py \
  scripts/bench_mlx_inference_stack.py \
  scripts/test_bench_mlx_inference_stack.py \
  scripts/check_muse_glimmer_parity.py \
  scripts/test_check_muse_glimmer_parity.py \
  scripts/certify_batched_decode.py \
  scripts/test_certify_batched_decode.py \
  scripts/certify_row_exact_coalesced_decode.py \
  scripts/test_certify_row_exact_coalesced_decode.py \
  scripts/bench_mtp_differential.py \
  scripts/check_mtp_sidecar_provenance.py \
  scripts/prepare_qwen36_mtp_sidecar.py \
  scripts/test_prepare_qwen36_mtp_sidecar.py \
  scripts/prepare_mtp_sidecar.py \
  scripts/test_prepare_mtp_sidecar.py \
  scripts/prepare_gemma4_assistant_mtp.py \
  scripts/test_prepare_gemma4_assistant_mtp.py \
  scripts/bench_gemma4_assistant_mtp.py \
  scripts/test_bench_gemma4_assistant_mtp.py \
  scripts/bench_gemma4_multimodal.py \
  scripts/check_gemma4_multimodal_benchmark_artifact.py \
  scripts/render_gemma4_multimodal_charts.py \
  scripts/test_gemma4_multimodal_benchmark.py \
  scripts/bench_lightning_mlx_raw.py \
  scripts/bench_qwen36_mtp_fair.py \
  scripts/bench_rapid_mlx_prompt_suites.py \
  scripts/test_bench_lightning_mlx_raw.py \
  scripts/test_bench_mtp_differential.py \
  scripts/test_check_mtp_sidecar_provenance.py \
  scripts/test_bench_qwen36_mtp_fair.py \
  scripts/test_bench_rapid_mlx_prompt_suites.py \
  scripts/bench_qwen36_mtp_matrix.py \
  scripts/test_bench_qwen36_mtp_matrix.py \
  scripts/bench_ax_only_sweep.py \
  scripts/test_bench_ax_only_sweep.py \
  scripts/bench_llama_cpp_metal_sweep.py \
  scripts/test_bench_llama_cpp_metal_sweep.py \
  scripts/bench_batched_decode_ceiling.py \
  scripts/test_bench_batched_decode_ceiling.py \
  scripts/build_mlx_prefill_scaling_artifact.py \
  scripts/test_build_mlx_prefill_scaling_artifact.py \
  scripts/check_mlx_prefill_scaling_artifact.py \
  scripts/test_mlx_prefill_scaling_artifact.py \
  scripts/render_mlx_prefill_scaling_report.py \
  scripts/test_render_mlx_prefill_scaling_report.py \
  scripts/build_long_context_comparison_artifact.py \
  scripts/check_long_context_comparison_artifact.py \
  scripts/render_long_context_comparison_report.py \
  scripts/test_long_context_comparison_artifact.py \
  scripts/build_long_context_decode_at_depth_artifact.py \
  scripts/check_long_context_decode_at_depth_artifact.py \
  scripts/render_long_context_decode_at_depth_report.py \
  scripts/test_long_context_decode_at_depth_artifact.py \
  scripts/check_mlx_prefill_scaling_campaign.py \
  scripts/test_mlx_prefill_scaling_campaign.py \
  scripts/check_mlx_startup_latency_artifact.py \
  scripts/test_mlx_startup_latency_artifact.py \
  scripts/check_mlx_concurrent_prefill_artifact.py \
  scripts/test_mlx_concurrent_prefill_artifact.py \
  scripts/render_mlx_p2_latency_report.py \
  scripts/test_render_mlx_p2_latency_report.py \
  scripts/run_mlx_p2_latency_artifacts.py \
  scripts/test_run_mlx_p2_latency_artifacts.py \
  scripts/run_native_generation_fault_soak.py \
  scripts/test_run_native_generation_fault_soak.py \
  scripts/run_axq_endurance.py \
  scripts/test_run_axq_endurance.py \
  scripts/smoke_compatible_models.py \
  scripts/test_smoke_compatible_models.py \
  scripts/test_run_mlx_artifact_wrappers.py \
  scripts/check_gateddelta_prefill_profile_artifact.py \
  scripts/test_gateddelta_prefill_profile_artifact.py \
  scripts/render_gateddelta_prefill_profile_report.py \
  scripts/test_render_gateddelta_prefill_profile_report.py \
  scripts/render_mlx_decode_profile_report.py \
  scripts/test_render_mlx_decode_profile_report.py \
  scripts/render_mlx_forward_profile_report.py \
  scripts/test_render_mlx_forward_profile_report.py \
  scripts/check_mlx_forward_profile_artifact.py \
  scripts/test_mlx_forward_profile_artifact.py \
  scripts/check_linear_attention_pack_promotion.py \
  scripts/test_check_linear_attention_pack_promotion.py \
  scripts/check_qwen_post_input_route_promotion.py \
  scripts/test_check_qwen_post_input_route_promotion.py \
  scripts/check_mlx_prefill_claim_cycle.py \
  scripts/test_mlx_prefill_claim_cycle.py \
  scripts/update_readme_from_bench.py \
  scripts/test_update_readme_from_bench.py \
  scripts/update_readme_from_results.py \
  scripts/test_update_readme_from_results.py \
  scripts/update_readme_inject_llama_cpp.py \
  scripts/test_update_readme_inject_llama_cpp.py \
  scripts/check_gateddelta_prefill_model.py \
  scripts/test_gateddelta_prefill_model.py \
  scripts/test_run_gateddelta_prefill_profile.py \
  scripts/check_readme_performance_artifacts.py \
  scripts/test_readme_performance_artifacts.py \
  scripts/render_readme_performance_charts.py \
  scripts/test_render_readme_performance_charts.py \
  scripts/render_tiel_peer_chart.py \
  scripts/test_render_tiel_peer_chart.py \
  scripts/render_mtp_peer_decode_chart.py \
  scripts/test_render_mtp_peer_decode_chart.py \
  scripts/render_qwen36_mtp_bandwidth_diagnostic.py \
  scripts/test_render_qwen36_mtp_bandwidth_diagnostic.py \
  scripts/check_decode_hot_path_kernel_admission.py \
  scripts/check_direct_mlx_hotpath_probe_artifact.py \
  scripts/check_direct_mlx_no_production_route.py \
  scripts/check_mlx_fastpath_env_controls.py \
  scripts/check_mla_prefix_restore_evidence.py \
  scripts/check_mla_prefix_restore_retirement.py \
  scripts/test_check_decode_hot_path_kernel_admission.py \
  scripts/test_check_direct_mlx_hotpath_probe_artifact.py \
  scripts/test_check_direct_mlx_no_production_route.py \
  scripts/test_check_mlx_fastpath_env_controls.py \
  scripts/check_mlx_eval_sites.py \
  scripts/test_check_mlx_eval_sites.py \
  scripts/test_check_mlx_version.py \
  scripts/probe_mlx_runtime_upgrade.py \
  scripts/test_probe_mlx_runtime_upgrade.py \
  scripts/repair_mlx_metallib_wheel.py \
  scripts/test_repair_mlx_metallib_wheel.py \
  scripts/test_build_pypi_wheel_minos.py \
  scripts/test_check_qwen_post_input_route_promotion.py \
  scripts/test_check_linear_attention_pack_promotion.py \
  scripts/test_check_mla_prefix_restore_evidence.py \
  scripts/test_check_mla_prefix_restore_retirement.py \
  scripts/check_offline_policy_search_artifact.py \
  scripts/build_offline_policy_search_artifact.py \
  scripts/test_offline_policy_search_artifact.py \
  scripts/test_build_offline_policy_search_artifact.py \
  scripts/check_no_mlxcel_public_docs.py \
  scripts/test_check_no_mlxcel_public_docs.py \
  scripts/check_qwen38_primary_claims.py \
  scripts/test_check_qwen38_primary_claims.py \
  scripts/qualify_qwen38_27b.py \
  scripts/qwen38_live_gate.py \
  scripts/test_qualify_qwen38_27b.py \
  scripts/qualify_qwen38_flash_next.py \
  scripts/check_flash_next_native_support.py \
  scripts/test_check_flash_next_native_support.py \
  scripts/run_flash_next_qa_cohort.py \
  scripts/test_run_flash_next_qa_cohort.py \
  scripts/run_flash_next_lifecycle.py \
  scripts/test_run_flash_next_lifecycle.py \
  scripts/run_flash_next_generate_matrix.py \
  scripts/test_run_flash_next_generate_matrix.py \
  scripts/run_flash_next_reference.py \
  scripts/test_run_flash_next_reference.py \
  scripts/probe_flash_next_affine8_ple.py \
  scripts/run_flash_next_affine8_reference.py \
  scripts/test_run_flash_next_affine8_reference.py \
  scripts/run_flash_next_delivery.py \
  scripts/test_run_flash_next_delivery.py \
  scripts/check_flash_next_release_gates.py \
  scripts/test_check_flash_next_release_gates.py \
  scripts/test_curate_flash_next_evidence.py \
  scripts/test_qualify_qwen38_flash_next.py \
  scripts/verify_flash_next_runner_states.py \
  scripts/test_verify_flash_next_runner_states.py \
  scripts/verify_flash_next_mtp_transactions.py \
  scripts/test_verify_flash_next_mtp_transactions.py \
  scripts/verify_qwen38_27b_mtp_margin_replay.py \
  scripts/test_verify_qwen38_27b_mtp_margin_replay.py \
  scripts/test_qwen38_primary_alias.py \
  scripts/check_no_turboquant_references.py \
  scripts/test_check_no_turboquant_references.py \
  scripts/check_disk_prefix_cache_promotion.py \
  scripts/test_check_disk_prefix_cache_promotion.py \
  scripts/run_disk_prefix_cache_promotion.py \
  scripts/probe_mlx_model_support.py \
  scripts/test_probe_mlx_model_support.py \
  scripts/diagnose_server_rss.py \
  scripts/probe_disk_prefix_overlap.py \
  scripts/verify_prefix_reuse_equivalence.py \
  scripts/test_probe_disk_prefix_overlap.py \
  scripts/test_verify_prefix_reuse_equivalence.py \
  scripts/profile_kv_long_context_evidence.py \
  scripts/profile_kv_multiturn_chat_evidence.py \
  scripts/test_profile_kv_multiturn_chat_evidence.py \
  scripts/report_direct_model_weight_bytes.py \
  scripts/test_report_direct_model_weight_bytes.py \
  scripts/test_check_direct_model_compat_smoke.py \
  scripts/test_check_direct_model_io.py \
  scripts/report_quantization_recipe_inventory.py \
  scripts/test_report_quantization_recipe_inventory.py \
  scripts/generate_candidate_quantization_manifests.py \
  scripts/test_generate_candidate_quantization_manifests.py \
  scripts/check_quantization_quality_gate.py \
  scripts/test_check_quantization_quality_gate.py \
  scripts/bench_direct_telemetry_pass.py \
  scripts/test_bench_direct_telemetry_pass.py \
  scripts/bench_diffusion_gemma_direct.py \
  scripts/check_version_sync.py \
  scripts/test_check_version_sync.py \
  scripts/check_github_release_parity.py \
  scripts/test_check_github_release_parity.py \
  scripts/test_ci_workflow_policy.py \
  scripts/release_candidate.py \
  scripts/test_release_candidate.py \
  scripts/test_release_signing.py \
  scripts/test_standalone_release.py \
  scripts/test_minisign_artifact.py \
  scripts/test_cargo_pinned.py \
  scripts/test_source_distribution.py
"$PYTHON_BIN" -m unittest \
  scripts/test_download_model.py \
  scripts/test_bench_omlx_prompt_suites.py \
  scripts/test_check_tendem_parity.py \
  scripts/test_simulate_dflash2_tree.py \
  scripts/test_simulate_mtp_verify_prefix.py \
  scripts/test_probe_hybrid_prefix_reuse.py \
  scripts/test_check_first_text_by_length.py \
  scripts/test_probe_agent_turn_reuse.py \
  scripts/test_bench_ax_serving.py \
  scripts/test_observe_serving_cpu.py \
  scripts/test_audit_flash_next_mixed_serving.py \
  scripts/test_tune_flash_next_serving.py \
  scripts/test_compare_ax_serving_runs.py \
  scripts/test_bench_single_client_mlx_serving.py \
  scripts/test_bench_ax_multimodel_serving.py \
  scripts/test_bench_qwen_gemma_flip_target.py \
  scripts/test_run_qwen_gemma_flip_campaign.py \
  scripts/test_summarize_qwen_gemma_flip_campaign.py \
  scripts/test_embedding_server_ports.py \
  scripts/test_bench_embedding_ingest_scale.py \
  scripts/test_ax_serving_benchmark_artifact.py \
  scripts/test_openwebui_e2e.py \
  scripts/test_qa_checkers.py \
  scripts/test_qa_sampling.py \
  scripts/test_run_qa_matrix.py \
  scripts/test_qa_surface_probes.py \
  scripts/test_qa_embedding_probes.py \
  scripts/test_qa_client_templates.py \
  scripts/test_render_ax_serving_benchmark_report.py \
  scripts/test_update_readme_from_bench.py \
  scripts/test_update_readme_from_results.py \
  scripts/test_update_readme_inject_llama_cpp.py \
  scripts/test_bench_ax_only_sweep.py \
  scripts/test_bench_llama_cpp_metal_sweep.py \
  scripts/test_bench_mtp_differential.py \
  scripts/test_certify_batched_decode.py \
  scripts/test_certify_row_exact_coalesced_decode.py \
  scripts/test_check_mtp_sidecar_provenance.py \
  scripts/test_prepare_qwen36_mtp_sidecar.py \
  scripts/test_prepare_mtp_sidecar.py \
  scripts/test_prepare_gemma4_assistant_mtp.py \
  scripts/test_bench_gemma4_assistant_mtp.py \
  scripts/test_gemma4_multimodal_benchmark.py \
  scripts/test_bench_lightning_mlx_raw.py \
  scripts/test_bench_qwen36_mtp_fair.py \
  scripts/test_bench_rapid_mlx_prompt_suites.py \
  scripts/test_bench_qwen36_mtp_matrix.py \
  scripts/test_bench_batched_decode_ceiling.py \
  scripts/test_check_muse_glimmer_parity.py \
  scripts/test_offline_policy_search_artifact.py \
  scripts/test_build_offline_policy_search_artifact.py \
  scripts/test_check_no_mlxcel_public_docs.py \
  scripts/test_check_qwen38_primary_claims.py \
  scripts/test_qualify_qwen38_27b.py \
  scripts/test_curate_flash_next_evidence.py \
  scripts/test_qualify_qwen38_flash_next.py \
  scripts/test_check_flash_next_native_support.py \
  scripts/test_run_flash_next_qa_cohort.py \
  scripts/test_run_flash_next_lifecycle.py \
  scripts/test_run_flash_next_generate_matrix.py \
  scripts/test_run_flash_next_reference.py \
  scripts/test_run_flash_next_affine8_reference.py \
  scripts/test_run_flash_next_delivery.py \
  scripts/test_check_flash_next_release_gates.py \
  scripts/test_verify_flash_next_runner_states.py \
  scripts/test_verify_flash_next_mtp_transactions.py \
  scripts/test_verify_qwen38_27b_mtp_margin_replay.py \
  scripts/test_qwen38_primary_alias.py \
  scripts/test_check_no_turboquant_references.py \
  scripts/test_check_disk_prefix_cache_promotion.py \
  scripts/test_check_direct_mlx_hotpath_probe_artifact.py \
  scripts/test_check_direct_mlx_no_production_route.py \
  scripts/test_check_mlx_fastpath_env_controls.py \
  scripts/test_check_mlx_eval_sites.py \
  scripts/test_check_mlx_version.py \
  scripts/test_repair_mlx_metallib_wheel.py \
  scripts/test_probe_mlx_runtime_upgrade.py \
  scripts/test_build_pypi_wheel_minos.py \
  scripts/test_check_mla_prefix_restore_evidence.py \
  scripts/test_long_context_comparison_artifact.py \
  scripts/test_long_context_decode_at_depth_artifact.py \
  scripts/test_run_native_generation_fault_soak.py \
  scripts/test_run_axq_endurance.py \
  scripts/test_run_mlx_artifact_wrappers.py \
  scripts/test_probe_disk_prefix_overlap.py \
  scripts/test_verify_prefix_reuse_equivalence.py \
  scripts/test_profile_kv_multiturn_chat_evidence.py \
  scripts/test_report_direct_model_weight_bytes.py \
  scripts/test_check_direct_model_compat_smoke.py \
  scripts/test_check_direct_model_io.py \
  scripts/test_report_quantization_recipe_inventory.py \
  scripts/test_generate_candidate_quantization_manifests.py \
  scripts/test_check_quantization_quality_gate.py \
  scripts/test_bench_direct_telemetry_pass.py \
  scripts/test_render_readme_performance_charts.py \
  scripts/test_render_tiel_peer_chart.py \
  scripts/test_render_mtp_peer_decode_chart.py \
  scripts/test_render_qwen36_mtp_bandwidth_diagnostic.py \
  scripts/test_check_version_sync.py \
  scripts/test_check_github_release_parity.py \
  scripts/test_ci_workflow_policy.py \
  scripts/test_release_candidate.py \
  scripts/test_release_signing.py \
  scripts/test_standalone_release.py \
  scripts/test_minisign_artifact.py \
  scripts/test_cargo_pinned.py \
  scripts/test_source_distribution.py
bash scripts/check-bench-inference-stack.sh
bash scripts/check-offline-policy-search-artifacts.sh
"$PYTHON_BIN" scripts/check_decode_hot_path_kernel_admission.py
"$PYTHON_BIN" scripts/check_direct_mlx_no_production_route.py
"$PYTHON_BIN" scripts/check_mlx_fastpath_env_controls.py
"$PYTHON_BIN" scripts/check_mlx_eval_sites.py
"$PYTHON_BIN" scripts/check_linear_attention_pack_promotion.py
"$PYTHON_BIN" scripts/check_qwen_post_input_route_promotion.py
"$PYTHON_BIN" scripts/check_mla_prefix_restore_evidence.py
"$PYTHON_BIN" scripts/check_mla_prefix_restore_retirement.py
"$PYTHON_BIN" scripts/render_readme_performance_charts.py --check
"$PYTHON_BIN" scripts/render_tiel_peer_chart.py --check
"$PYTHON_BIN" scripts/render_mtp_peer_decode_chart.py --check
"$PYTHON_BIN" scripts/check_no_mlxcel_public_docs.py
"$PYTHON_BIN" scripts/check_qwen38_primary_claims.py
"$PYTHON_BIN" scripts/qualify_qwen38_27b.py --dry-run
"$PYTHON_BIN" scripts/qualify_qwen38_flash_next.py --dry-run
"$PYTHON_BIN" scripts/check_flash_next_native_support.py --dry-run
"$PYTHON_BIN" scripts/check_no_turboquant_references.py
"$PYTHON_BIN" scripts/test_check_disk_prefix_cache_promotion.py
"$PYTHON_BIN" scripts/check_disk_prefix_cache_promotion.py --help >/dev/null
"$PYTHON_BIN" scripts/run_disk_prefix_cache_promotion.py --help >/dev/null
"$PYTHON_BIN" scripts/test_smoke_compatible_models.py
"$PYTHON_BIN" scripts/smoke_compatible_models.py --dry-run >/dev/null

"$PYTHON_BIN" scripts/check_first_text_by_length.py --help >/dev/null
"$PYTHON_BIN" -m unittest scripts/test_check_flash_next_peer_bench_plan.py
"$PYTHON_BIN" scripts/check_flash_next_peer_bench_plan.py --dry-run

# GUI release tooling is operator-only; the shipped bootstrap has no Python dependency.
"$PYTHON_BIN" -m py_compile scripts/release-macos-app.py
"$PYTHON_BIN" -m unittest scripts/test_release_macos_app.py scripts/test_macos_gui_install.py
bash -n packaging/macos/distribution/install
