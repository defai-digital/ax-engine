use ax_engine_core::{
    MetalBuildDoctorReport, MetalBuildHostReport, MetalBuildToolStatus, MetalBuildToolchainReport,
    MetalKernelAssets, sha256_hex,
};
use ax_engine_sdk::{HostReport, MetalToolchainReport, ToolStatusReport};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::cli::usage;
use crate::doctor_workflow::{DoctorWorkflowReport, command_text, workflow_mode_label};
use crate::error::CliError;
use crate::json_io::load_json_value;
use crate::path_utils::path_string;

const BUNDLED_MLX_RUNTIME_FILES: &[&str] = &["libmlx.dylib", "libjaccl.dylib", "mlx.metallib"];

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DoctorArgs {
    pub(crate) json: bool,
    pub(crate) mlx_model_artifacts_dir: Option<PathBuf>,
}

pub(crate) fn parse_doctor_args(args: &[String]) -> Result<DoctorArgs, CliError> {
    let mut doctor_args = DoctorArgs::default();
    let mut iter = args.iter();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--json" => doctor_args.json = true,
            "--mlx-model-artifacts-dir" => {
                let Some(value) = iter.next() else {
                    return Err(CliError::Usage(
                        "missing value for flag --mlx-model-artifacts-dir".to_string(),
                    ));
                };
                doctor_args.mlx_model_artifacts_dir = Some(PathBuf::from(value));
            }
            other => {
                return Err(CliError::Usage(format!(
                    "unknown flag for doctor: {other}\n\n{}",
                    usage()
                )));
            }
        }
    }

    Ok(doctor_args)
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DoctorStatus {
    Ready,
    BringupOnly,
    NotReady,
}

impl DoctorStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::BringupOnly => "bringup_only",
            Self::NotReady => "not_ready",
        }
    }

    fn human_label(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::BringupOnly => "bring-up only",
            Self::NotReady => "not ready",
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct DoctorInstallReport {
    /// Workspace package version (`CARGO_PKG_VERSION`) of this binary.
    pub(crate) version: String,
    /// How the binary was resolved for workflow purposes (e.g. installed_tools).
    pub(crate) mode: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct DoctorReport {
    pub(crate) schema_version: String,
    pub(crate) mlx_target: String,
    pub(crate) status: DoctorStatus,
    pub(crate) mlx_runtime_ready: bool,
    pub(crate) bringup_allowed: bool,
    /// Install provenance used by AXQuant A/B release binding.
    pub(crate) install: DoctorInstallReport,
    pub(crate) workflow: DoctorWorkflowReport,
    pub(crate) runtime_assets: DoctorRuntimeAssetsReport,
    pub(crate) model_artifacts: DoctorModelArtifactsReport,
    pub(crate) host: HostReport,
    pub(crate) metal_toolchain: MetalToolchainReport,
    pub(crate) issues: Vec<String>,
    pub(crate) notes: Vec<String>,
    pub(crate) performance_advice: Vec<DoctorAdvice>,
    /// M5+ verify hand-off to stock MLX NAX kernels; absent off NAX hosts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) nax_verify_kernels: Option<ax_engine_mlx::NaxVerifyKernelStatus>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DoctorRuntimeAssetsStatus {
    NotFound,
    Ready,
    NotReady,
}

impl DoctorRuntimeAssetsStatus {
    fn human_label(self) -> &'static str {
        match self {
            Self::NotFound => "not found",
            Self::Ready => "ready",
            Self::NotReady => "not ready",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct DoctorRuntimeAssetsReport {
    pub(crate) status: DoctorRuntimeAssetsStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) issue: Option<String>,
}

impl DoctorRuntimeAssetsReport {
    fn not_found() -> Self {
        Self {
            status: DoctorRuntimeAssetsStatus::NotFound,
            path: None,
            source: None,
            issue: None,
        }
    }

    fn is_ready(&self) -> bool {
        self.status == DoctorRuntimeAssetsStatus::Ready
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DoctorModelArtifactsStatus {
    NotSelected,
    Ready,
    NotReady,
}

impl DoctorModelArtifactsStatus {
    fn human_label(self) -> &'static str {
        match self {
            Self::NotSelected => "not selected",
            Self::Ready => "ready",
            Self::NotReady => "not ready",
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct DoctorModelArtifactsReport {
    pub(crate) selected: bool,
    pub(crate) status: DoctorModelArtifactsStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) path: Option<String>,
    pub(crate) exists: bool,
    pub(crate) is_dir: bool,
    pub(crate) config_present: bool,
    pub(crate) manifest_present: bool,
    pub(crate) safetensors_present: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) model_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) quantization: Option<DoctorQuantizationHint>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) axquant: Option<DoctorAxquantReport>,
    /// Local discovery only. Hash and shape validation run when the engine attaches it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) drafter_candidate: Option<ax_engine_mlx::DrafterPreview>,
    /// Load-time expert paging decision from the pack manifest or native roles.
    /// Doctor reads metadata only; it does not load weights or measure residency.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) expert_stream: Option<DoctorExpertStreamReport>,
    pub(crate) issues: Vec<String>,
}

/// Contract fields for `ax_expert_stream.json` surfaced in doctor JSON.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct DoctorExpertStreamReport {
    /// Whether the loader would select expert paging under the current mode.
    pub(crate) enabled: bool,
    /// Manifest `required`: loading without admission is a hard error.
    pub(crate) required: bool,
    /// Estimated resident bytes with streaming active.
    pub(crate) resident_bytes: u64,
    /// Estimated max bytes for one layer's expert stack (paging working set).
    pub(crate) max_layer_bytes: u64,
    /// Layer stacks resident at report time (doctor loads no weights: 0).
    pub(crate) cached_layers: usize,
    #[serde(default)]
    pub(crate) mode: String,
    #[serde(default)]
    pub(crate) source: String,
    #[serde(default)]
    pub(crate) decision_reason: String,
    #[serde(default)]
    pub(crate) full_resident_bytes: u64,
    /// Physical capacity, not currently available memory.
    #[serde(default)]
    pub(crate) unified_memory_bytes: Option<u64>,
    #[serde(default)]
    pub(crate) auto_headroom_bytes: u64,
    /// Baseline only: excludes other models and transient host pressure.
    #[serde(default)]
    pub(crate) resident_estimate: Option<DoctorResidentEstimate>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct DoctorResidentEstimate {
    /// Default session KV pool; not an inspected running server's config.
    pub(crate) assumed_kv_pool_tokens: u64,
    #[serde(default)]
    pub(crate) assumed_prefill_chunk: usize,
    /// None means unknown geometry, not zero KV use.
    pub(crate) kv_pool_bytes: Option<u64>,
    /// Shared server formula applied to the stream manifest's full weight estimate.
    pub(crate) full_resident_footprint_bytes: u64,
}

impl DoctorModelArtifactsReport {
    fn not_selected() -> Self {
        Self {
            selected: false,
            status: DoctorModelArtifactsStatus::NotSelected,
            path: None,
            exists: false,
            is_dir: false,
            config_present: false,
            manifest_present: false,
            safetensors_present: false,
            model_type: None,
            quantization: None,
            axquant: None,
            drafter_candidate: None,
            expert_stream: None,
            issues: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub(crate) struct DoctorAxquantReport {
    pub(crate) metadata_valid: bool,
    pub(crate) lineage_valid: bool,
    pub(crate) release_quality_evidence: bool,
    pub(crate) provenance_complete: bool,
    pub(crate) manifest_schema_version: Option<String>,
    pub(crate) evidence_kind: Option<String>,
    pub(crate) source_model_id: Option<String>,
    pub(crate) source_revision: Option<String>,
    pub(crate) plan_sha256: Option<String>,
    pub(crate) plan_present: bool,
    pub(crate) quantizer_execution_present: bool,
    pub(crate) runtime_metadata_present: bool,
    pub(crate) target_bpw: Option<f64>,
    pub(crate) effective_bpw: Option<f64>,
    pub(crate) measured_total_bpw: Option<f64>,
    pub(crate) measured_main_bpw: Option<f64>,
    pub(crate) precision_bits: Vec<u32>,
    pub(crate) mixed_precision: bool,
    pub(crate) quantized_module_count: usize,
    pub(crate) failed_module_count: usize,
    pub(crate) fallback_module_count: usize,
    pub(crate) issues: Vec<String>,
    /// Non-fatal concerns (e.g. bit widths the runtime cannot load
    /// unconditionally). Warnings never affect `metadata_valid`.
    pub(crate) warnings: Vec<String>,
}

impl DoctorAxquantReport {
    fn empty() -> Self {
        Self {
            metadata_valid: false,
            lineage_valid: false,
            release_quality_evidence: false,
            provenance_complete: false,
            manifest_schema_version: None,
            evidence_kind: None,
            source_model_id: None,
            source_revision: None,
            plan_sha256: None,
            plan_present: false,
            quantizer_execution_present: false,
            runtime_metadata_present: false,
            target_bpw: None,
            effective_bpw: None,
            measured_total_bpw: None,
            measured_main_bpw: None,
            precision_bits: Vec::new(),
            mixed_precision: false,
            quantized_module_count: 0,
            failed_module_count: 0,
            fallback_module_count: 0,
            issues: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

/// Plan / quantizer-execution schema versions the doctor can read. Packs from
/// AXQuant 1.8.x carry `v1`, packs from AXQuant 2.1.0 carry `v2`; the fields
/// the doctor validates have the same shape in both.
const AXQUANT_PLAN_SCHEMAS: [&str; 2] = ["axquant.plan.v1", "axquant.plan.v2"];
const AXQUANT_EXECUTION_SCHEMAS: [&str; 2] = [
    "axquant.quantizer-execution.v1",
    "axquant.quantizer-execution.v2",
];

/// Quantization methods AXQuant records per module. `mxfp4` / `mxfp8` are the
/// MLX microscaling modes that AXQuant 2.1.0 MXFP4 packs record.
fn is_axquant_method(method: &str) -> bool {
    matches!(
        method,
        "affine" | "awq" | "dwq" | "gptq" | "mxfp4" | "mxfp8" | "bf16"
    )
}

/// `bf16` and the microscaling modes fix the bit width; the remaining
/// methods quantize below 16 bits.
fn axquant_method_bits_consistent(method: &str, bits: u32) -> bool {
    match method {
        "bf16" => bits == 16,
        "mxfp4" => bits == 4,
        "mxfp8" => bits == 8,
        _ => bits < 16,
    }
}

/// The runtime fails closed on microscaling formats unless the group size is
/// exactly 32 (`mxfp4`/`mxfp8` in `model.rs`), so a plan or execution record
/// with any other group size describes a pack that cannot load.
fn axquant_method_group_size_consistent(method: &str, group_size: Option<u64>) -> bool {
    match method {
        "mxfp4" | "mxfp8" => group_size == Some(32),
        _ => true,
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct AxquantModuleSpec {
    bits: u32,
    method: String,
    group_size: Option<u64>,
}

/// Map an AXQuant assignment bit width to a runtime-support warning when the
/// runtime cannot load it unconditionally. BF16 (16-bit) tensors and the
/// supported affine set load without any gate, so they produce no warning.
fn axquant_bits_runtime_support_warning(context: &str, bits: u32) -> Option<String> {
    if ax_engine_core::SUPPORTED_MLX_AFFINE_QUANTIZATION_BITS.contains(&bits) || bits == 16 {
        return None;
    }
    let detail = if ax_engine_core::EXPERIMENTAL_MLX_AFFINE_QUANTIZATION_BITS.contains(&bits) {
        format!(
            "the runtime requires {}=1 to load it",
            ax_engine_core::AX_ENGINE_3BIT_EXPERIMENTAL_ENV
        )
    } else if ax_engine_core::EXPERIMENTAL_2BIT_MLX_AFFINE_QUANTIZATION_BITS.contains(&bits) {
        format!(
            "the runtime requires {}=1 to load it",
            ax_engine_core::AX_ENGINE_2BIT_EXPERIMENTAL_ENV
        )
    } else {
        format!(
            "the runtime cannot load it (supported affine bits: {:?})",
            ax_engine_core::SUPPORTED_MLX_AFFINE_QUANTIZATION_BITS
        )
    };
    Some(format!(
        "{context} uses {bits}-bit affine quantization; {detail}"
    ))
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DoctorAdviceSeverity {
    Info,
    Warning,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct DoctorAdvice {
    pub(crate) id: String,
    pub(crate) severity: DoctorAdviceSeverity,
    pub(crate) summary: String,
    pub(crate) detail: String,
}

impl DoctorAdvice {
    fn info(id: &str, summary: &str, detail: &str) -> Self {
        Self::new(id, DoctorAdviceSeverity::Info, summary, detail)
    }

    fn warning(id: &str, summary: &str, detail: &str) -> Self {
        Self::new(id, DoctorAdviceSeverity::Warning, summary, detail)
    }

    fn new(id: &str, severity: DoctorAdviceSeverity, summary: &str, detail: &str) -> Self {
        Self {
            id: id.to_string(),
            severity,
            summary: summary.to_string(),
            detail: detail.to_string(),
        }
    }
}

pub(crate) fn metal_build_doctor_report(report: &DoctorReport) -> MetalBuildDoctorReport {
    MetalBuildDoctorReport {
        status: report.status.as_str().to_string(),
        bringup_allowed: report.bringup_allowed,
        mlx_runtime_ready: report.mlx_runtime_ready,
        metal_toolchain_fully_available: report.metal_toolchain.fully_available,
        host: MetalBuildHostReport {
            os: report.host.os.clone(),
            arch: report.host.arch.clone(),
            detected_soc: report.host.detected_soc.clone(),
            supported_mlx_runtime: report.host.supported_mlx_runtime,
            unsupported_host_override_active: report.host.unsupported_host_override_active,
        },
        metal_toolchain: MetalBuildToolchainReport {
            fully_available: report.metal_toolchain.fully_available,
            metal: metal_build_tool_status(&report.metal_toolchain.metal),
            metallib: metal_build_tool_status(&report.metal_toolchain.metallib),
            metal_ar: metal_build_tool_status(&report.metal_toolchain.metal_ar),
        },
    }
}

fn metal_build_tool_status(tool: &ToolStatusReport) -> MetalBuildToolStatus {
    MetalBuildToolStatus {
        available: tool.available,
        version: tool.version.clone(),
    }
}

pub(crate) fn build_doctor_report(
    host: HostReport,
    metal_toolchain: MetalToolchainReport,
) -> DoctorReport {
    build_doctor_report_with_runtime_assets(
        host,
        metal_toolchain,
        DoctorRuntimeAssetsReport::not_found(),
        None,
    )
}

#[cfg(test)]
pub(crate) fn build_doctor_report_for_model(
    host: HostReport,
    metal_toolchain: MetalToolchainReport,
    mlx_model_artifacts_dir: Option<&Path>,
) -> DoctorReport {
    build_doctor_report_with_runtime_assets(
        host,
        metal_toolchain,
        DoctorRuntimeAssetsReport::not_found(),
        mlx_model_artifacts_dir,
    )
}

pub(crate) fn build_doctor_report_for_model_and_runtime(
    host: HostReport,
    metal_toolchain: MetalToolchainReport,
    runtime_assets: DoctorRuntimeAssetsReport,
    mlx_model_artifacts_dir: Option<&Path>,
) -> DoctorReport {
    build_doctor_report_with_runtime_assets(
        host,
        metal_toolchain,
        runtime_assets,
        mlx_model_artifacts_dir,
    )
}

fn build_doctor_report_with_runtime_assets(
    host: HostReport,
    metal_toolchain: MetalToolchainReport,
    runtime_assets: DoctorRuntimeAssetsReport,
    mlx_model_artifacts_dir: Option<&Path>,
) -> DoctorReport {
    let runtime_available = runtime_assets.is_ready() || metal_toolchain.fully_available;
    let mlx_runtime_ready = host.supported_mlx_runtime && runtime_available;
    let bringup_allowed =
        runtime_available && (host.supported_mlx_runtime || host.unsupported_host_override_active);
    let status = if mlx_runtime_ready {
        DoctorStatus::Ready
    } else if bringup_allowed {
        DoctorStatus::BringupOnly
    } else {
        DoctorStatus::NotReady
    };
    let model_artifacts = doctor_model_artifacts_report(mlx_model_artifacts_dir);
    let performance_advice = doctor_performance_advice(&host, &model_artifacts);

    DoctorReport {
        schema_version: "ax.engine_bench.doctor.v1".to_string(),
        mlx_target: "apple_m2_or_newer_macos_aarch64".to_string(),
        status,
        mlx_runtime_ready,
        bringup_allowed,
        install: DoctorInstallReport {
            version: env!("CARGO_PKG_VERSION").to_string(),
            mode: "ax-engine-bench".to_string(),
        },
        workflow: DoctorWorkflowReport::unknown(),
        runtime_assets: runtime_assets.clone(),
        model_artifacts,
        host: host.clone(),
        metal_toolchain: metal_toolchain.clone(),
        issues: doctor_issues(&host, &metal_toolchain, &runtime_assets),
        notes: doctor_notes(&host, &metal_toolchain, &runtime_assets),
        performance_advice,
        nax_verify_kernels: None,
    }
}

/// Records whether the M5+ verify hand-off to stock MLX NAX kernels is live
/// and, when it is not, which of its three conditions is missing.
pub(crate) fn apply_nax_verify_kernel_status(
    report: &mut DoctorReport,
    status: ax_engine_mlx::NaxVerifyKernelStatus,
) {
    if !status.neural_accelerator {
        return;
    }
    let version = status.mlx_version.as_deref().unwrap_or("unknown");
    let advice = if status.active || status.native_sdpa_active {
        let handoffs = match (status.active, status.native_sdpa_active) {
            (true, true) => "the skinny-row NAX QMM and sdpa_split kernels",
            (true, false) => {
                "the skinny-row NAX QMM kernels (no sdpa_split, so verify attention keeps AX's path)"
            }
            _ => "the sdpa_split kernels (no NAX qmv, so verify projections keep AX's kernels)",
        };
        DoctorAdvice::info(
            "nax_verify_kernels_active",
            "M5+ speculative verify uses MLX NAX kernels.",
            &format!(
                "MLX {version} carries {handoffs}; DFlash2 and relaxed MTP verify windows hand off to them (AX_MLX_MTP_VERIFY_QMM_NAX_STOCK_MIN_ROWS=0 and AX_MLX_NAX_VERIFY_NATIVE_SDPA=0 turn them off)."
            ),
        )
    } else if status.ax_port_active {
        DoctorAdvice::info(
            "nax_verify_kernels_ax_port",
            "M5+ speculative verify uses AX's port of MLX's NAX qmv kernel.",
            &format!(
                "MLX {version} has no qmv_nax, so MXFP4/MXFP8 verify windows use AX's port of it (ADR-053); affine projections and verify attention keep AX's path until the runtime moves to 0.32.5+ (AX_MLX_MTP_VERIFY_QMM_NAX_PORT=0 turns the port off)."
            ),
        )
    } else if !status.version_ok {
        DoctorAdvice::info(
            "nax_verify_kernels_need_newer_mlx",
            "M5+ verify NAX kernels need MLX 0.32.5 or newer.",
            &format!(
                "The linked MLX reports {version}; speculative verify keeps AX's own kernels until the runtime moves to 0.32.5+."
            ),
        )
    } else if status.metallib_has_qmv_nax.is_none() {
        DoctorAdvice::warning(
            "nax_verify_kernels_metallib_not_found",
            "The linked mlx.metallib could not be located or read.",
            &format!(
                "MLX {version} should carry the NAX verify kernels, but no readable mlx.metallib sits next to the loaded libmlx.dylib, so speculative verify keeps AX's own kernels. Install the published wheel or set MLX_LIB_DIR to a complete MLX build."
            ),
        )
    } else {
        DoctorAdvice::warning(
            "nax_verify_kernels_compiled_out",
            "The linked mlx.metallib has no NAX qmv kernels.",
            &format!(
                "MLX {version} was built without the NAX kernels (for example a deployment target below macOS 26.2); rebuild with MACOSX_DEPLOYMENT_TARGET=26.2 or install the published wheel."
            ),
        )
    };
    report.performance_advice.push(advice);
    report.nax_verify_kernels = Some(status);
}

pub(crate) fn detect_runtime_assets_report(
    current_dir: Option<&Path>,
) -> DoctorRuntimeAssetsReport {
    let current_executable = env::current_exe().ok();
    detect_runtime_assets_report_with_executable(current_dir, current_executable.as_deref())
}

pub(crate) fn detect_runtime_assets_report_with_executable(
    current_dir: Option<&Path>,
    current_executable: Option<&Path>,
) -> DoctorRuntimeAssetsReport {
    if let Some(path) = env::var_os("AX_ENGINE_METAL_BUILD_DIR").map(PathBuf::from) {
        return runtime_assets_report_for_dir(&path, "explicit_env");
    }

    let bundled_runtime = current_executable.and_then(detect_bundled_mlx_runtime_from_executable);
    let repo_runtime = current_dir.and_then(detect_repo_runtime_assets_from);
    // Cargo embeds an absolute LC_RPATH to the MLX wheel lib directory.
    let rpath_runtime = current_executable.and_then(detect_rpath_mlx_runtime);
    select_runtime_assets(bundled_runtime, repo_runtime, rpath_runtime)
}

pub(crate) fn select_runtime_assets(
    bundled: Option<DoctorRuntimeAssetsReport>,
    repo: Option<DoctorRuntimeAssetsReport>,
    rpath: Option<DoctorRuntimeAssetsReport>,
) -> DoctorRuntimeAssetsReport {
    for candidate in [&bundled, &repo, &rpath] {
        if let Some(report) = candidate
            && report.is_ready()
        {
            return report.clone();
        }
    }
    bundled
        .or(repo)
        .or(rpath)
        .unwrap_or_else(DoctorRuntimeAssetsReport::not_found)
}

pub(crate) fn detect_bundled_mlx_runtime_from_executable(
    executable: &Path,
) -> Option<DoctorRuntimeAssetsReport> {
    let resolved_executable =
        fs::canonicalize(executable).unwrap_or_else(|_| executable.to_path_buf());
    let executable_dir = resolved_executable.parent()?;
    let mut candidates = vec![executable_dir.to_path_buf()];
    if let Some(install_prefix) = executable_dir.parent() {
        // Homebrew installs binaries under bin/ and the private MLX runtime
        // under libexec/. Delocated PyPI wheels use _bin/ and .dylibs/.
        candidates.push(install_prefix.join("libexec"));
        candidates.push(install_prefix.join(".dylibs"));
    }
    candidates.dedup();

    let mut first_diagnostic = None;
    for candidate in candidates {
        let Some(report) = mlx_runtime_files_report_for_dir(&candidate, "bundled_mlx_runtime")
        else {
            continue;
        };
        if report.is_ready() {
            return Some(report);
        }
        first_diagnostic.get_or_insert(report);
    }
    first_diagnostic
}

fn mlx_runtime_files_report_for_dir(
    path: &Path,
    source: &str,
) -> Option<DoctorRuntimeAssetsReport> {
    let mut observed_runtime_file = false;
    let mut problems = Vec::new();

    for name in BUNDLED_MLX_RUNTIME_FILES {
        let file = path.join(name);
        match fs::metadata(&file) {
            Ok(metadata) => {
                observed_runtime_file = true;
                if !metadata.is_file() {
                    problems.push(format!("{name} is not a regular file"));
                } else if metadata.len() == 0 {
                    problems.push(format!("{name} is empty"));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                problems.push(format!("{name} is missing"));
            }
            Err(error) => {
                observed_runtime_file = true;
                problems.push(format!("failed to inspect {name}: {error}"));
            }
        }
    }

    if !observed_runtime_file {
        return None;
    }

    if problems.is_empty() {
        Some(DoctorRuntimeAssetsReport {
            status: DoctorRuntimeAssetsStatus::Ready,
            path: Some(path_string(path)),
            source: Some(source.to_string()),
            issue: None,
        })
    } else {
        Some(DoctorRuntimeAssetsReport {
            status: DoctorRuntimeAssetsStatus::NotReady,
            path: Some(path_string(path)),
            source: Some(source.to_string()),
            issue: Some(format!(
                "{} MLX runtime is incomplete: {}",
                if source == "rpath" {
                    "rpath"
                } else {
                    "bundled"
                },
                problems.join(", ")
            )),
        })
    }
}

/// MLX linked from an `LC_RPATH` on `executable`. Ready only when the three
/// runtime files are present and `mlx/version.h` matches `mlx.version`.
pub(crate) fn detect_rpath_mlx_runtime(executable: &Path) -> Option<DoctorRuntimeAssetsReport> {
    let bytes = fs::read(executable).ok()?;
    let rpaths = parse_macho_rpaths(&bytes);
    if rpaths.is_empty() {
        return None;
    }
    let mut first_diagnostic = None;
    for raw in rpaths {
        let Some(dir) = expand_load_rpath(&raw, executable) else {
            continue;
        };
        let Some(mut report) = mlx_runtime_files_report_for_dir(&dir, "rpath") else {
            continue;
        };
        if report.is_ready() {
            match mlx_version_beside_lib(&dir) {
                Some(found) if found == pinned_mlx_version() => return Some(report),
                Some(found) => {
                    report.status = DoctorRuntimeAssetsStatus::NotReady;
                    report.issue = Some(format!(
                        "rpath MLX {found} does not match pinned mlx.version {}",
                        pinned_mlx_version()
                    ));
                }
                None => {
                    report.status = DoctorRuntimeAssetsStatus::NotReady;
                    report.issue = Some(
                        "rpath MLX runtime is missing mlx/version.h; refusing an unidentified runtime"
                            .to_string(),
                    );
                }
            }
        }
        first_diagnostic.get_or_insert(report);
    }
    first_diagnostic
}

fn pinned_mlx_version() -> &'static str {
    mlx_pin_header_version(include_str!("../../../mlx.version"))
}

/// Header version a `mlx.version` pin resolves to: `MAJOR.MINOR.PATCH` as
/// written, or the version after `@` for an admitted `git:<sha>@<version>`
/// source build (the same shape `mlx-sys/build_pin.rs` accepts).
pub(crate) fn mlx_pin_header_version(raw: &str) -> &str {
    let raw = raw.trim();
    raw.strip_prefix("git:")
        .and_then(|rest| rest.split_once('@'))
        .map_or(raw, |(_, version)| version.trim())
}

fn mlx_version_beside_lib(lib_dir: &Path) -> Option<String> {
    for relative in ["../include/mlx/version.h", "include/mlx/version.h"] {
        if let Some(version) = read_mlx_version_header(&lib_dir.join(relative)) {
            return Some(version);
        }
    }
    None
}

fn read_mlx_version_header(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    Some(format!(
        "{}.{}.{}",
        mlx_version_define(&text, "MLX_VERSION_MAJOR")?,
        mlx_version_define(&text, "MLX_VERSION_MINOR")?,
        mlx_version_define(&text, "MLX_VERSION_PATCH")?
    ))
}

/// Value of `#define <name> <integer>` in `text`. Matches the macro name as
/// a whole token so a comment or a `MLX_VERSION_NUMERIC` expression that
/// mentions the name cannot shadow the define, and reads the token after the
/// name so a trailing comment does not become the value.
fn mlx_version_define(text: &str, name: &str) -> Option<u32> {
    text.lines().find_map(|line| {
        let mut tokens = line.split_whitespace();
        if tokens.next()? != "#define" || tokens.next()? != name {
            return None;
        }
        tokens.next()?.parse().ok()
    })
}

/// `@executable_path` and `@loader_path` are relative to the binary.
/// Absolute rpaths are used as written. Other tokens are skipped.
fn expand_load_rpath(raw: &str, executable: &Path) -> Option<PathBuf> {
    let exe_dir = executable.parent()?;
    if let Some(rest) = raw.strip_prefix("@executable_path") {
        return Some(exe_dir.join(rest.trim_start_matches('/')));
    }
    if let Some(rest) = raw.strip_prefix("@loader_path") {
        return Some(exe_dir.join(rest.trim_start_matches('/')));
    }
    if raw.starts_with('/') {
        return Some(PathBuf::from(raw));
    }
    None
}

/// `LC_RPATH` paths from a thin little-endian Mach-O 64 binary.
/// Non-Mach-O bytes (including test fixtures that are not binaries) yield
/// an empty list.
fn parse_macho_rpaths(bytes: &[u8]) -> Vec<String> {
    const MH_MAGIC_64: u32 = 0xfeed_facf;
    const LC_RPATH: u32 = 0x8000_001c;
    const HEADER_SIZE: usize = 32;
    if bytes.len() < HEADER_SIZE || read_u32(bytes, 0) != Some(MH_MAGIC_64) {
        return Vec::new();
    }
    let Some(ncmds) = read_u32(bytes, 16) else {
        return Vec::new();
    };
    let Some(sizeofcmds) = read_u32(bytes, 20) else {
        return Vec::new();
    };
    let Some(end) = HEADER_SIZE.checked_add(sizeofcmds as usize) else {
        return Vec::new();
    };
    if end > bytes.len() {
        return Vec::new();
    }
    let mut offset = HEADER_SIZE;
    let mut paths = Vec::new();
    for _ in 0..ncmds {
        let Some(next_header) = offset.checked_add(8) else {
            break;
        };
        if next_header > end {
            break;
        }
        let Some(cmd) = read_u32(bytes, offset) else {
            break;
        };
        let Some(cmdsize) = read_u32(bytes, offset + 4) else {
            break;
        };
        let cmdsize = cmdsize as usize;
        let Some(next) = offset.checked_add(cmdsize) else {
            break;
        };
        if cmdsize < 8 || next > end {
            break;
        }
        if cmd == LC_RPATH && cmdsize >= 12 {
            if let Some(path_off) = read_u32(bytes, offset + 8) {
                let path_off = path_off as usize;
                if path_off < cmdsize {
                    let start = offset + path_off;
                    if let Some(relative_end) =
                        bytes[start..next].iter().position(|byte| *byte == 0)
                    {
                        if let Ok(text) = std::str::from_utf8(&bytes[start..start + relative_end])
                            && !text.is_empty()
                        {
                            paths.push(text.to_string());
                        }
                    }
                }
            }
        }
        offset = next;
    }
    paths
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let bytes = bytes.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn detect_repo_runtime_assets_from(start_dir: &Path) -> Option<DoctorRuntimeAssetsReport> {
    // Mirror ax-engine-sdk's `detect_repo_owned_mlx_runtime_artifacts_dir_from`:
    // keep walking ancestors past a candidate that doesn't fully validate,
    // since a nested checkout (e.g. a bundled wheel's asset dir) can have a
    // partial match (manifest without a build report) below the real repo
    // root that does validate. Only stop early on a `Ready` match; otherwise
    // remember the first diagnostic to report if nothing up the chain works.
    let mut first_diagnostic: Option<DoctorRuntimeAssetsReport> = None;
    for candidate_root in start_dir.ancestors().take(20) {
        let manifest_path = candidate_root.join("metal/phase1-kernels.json");
        let build_dir = candidate_root.join("build/metal");
        let build_report_path = build_dir.join("build_report.json");

        if !manifest_path.is_file() && !build_report_path.is_file() {
            continue;
        }

        if !build_report_path.is_file() {
            first_diagnostic.get_or_insert(DoctorRuntimeAssetsReport {
                status: DoctorRuntimeAssetsStatus::NotFound,
                path: Some(path_string(&build_dir)),
                source: Some("repo_auto_detect".to_string()),
                issue: Some("build/metal/build_report.json is missing".to_string()),
            });
            continue;
        }

        let report = runtime_assets_report_for_dir(&build_dir, "repo_auto_detect");
        if report.status == DoctorRuntimeAssetsStatus::Ready {
            return Some(report);
        }
        first_diagnostic.get_or_insert(report);
    }

    first_diagnostic
}

fn runtime_assets_report_for_dir(path: &Path, source: &str) -> DoctorRuntimeAssetsReport {
    match MetalKernelAssets::from_build_dir(path) {
        Ok(_) => DoctorRuntimeAssetsReport {
            status: DoctorRuntimeAssetsStatus::Ready,
            path: Some(path_string(path)),
            source: Some(source.to_string()),
            issue: None,
        },
        Err(error) => DoctorRuntimeAssetsReport {
            status: DoctorRuntimeAssetsStatus::NotReady,
            path: Some(path_string(path)),
            source: Some(source.to_string()),
            issue: Some(error.to_string()),
        },
    }
}

fn doctor_issues(
    host: &HostReport,
    metal_toolchain: &MetalToolchainReport,
    runtime_assets: &DoctorRuntimeAssetsReport,
) -> Vec<String> {
    let mut issues = Vec::new();

    if !host.supported_mlx_runtime {
        let detected_host = if host.os != "macos" || host.arch != "aarch64" {
            format!("{}/{}", host.os, host.arch)
        } else {
            host.detected_soc
                .clone()
                .unwrap_or_else(|| "unknown Apple Silicon".to_string())
        };
        issues.push(format!(
            "AX Engine MLX Metal runtime requires Apple Silicon and macOS 26 or later; detected {detected_host}"
        ));
    }

    if host.unsupported_host_override_active {
        issues.push(
            "AX_ALLOW_UNSUPPORTED_HOST is active; this machine is bring-up only and not a supported MLX runtime host"
                .to_string(),
        );
    }

    let missing_tools = missing_metal_tools(metal_toolchain);
    if !runtime_assets.is_ready() && !missing_tools.is_empty() {
        issues.push(format!(
            "Runtime assets are not ready and Metal toolchain is incomplete; missing {}",
            missing_tools.join(", ")
        ));
    }
    if runtime_assets.status == DoctorRuntimeAssetsStatus::NotReady
        && !metal_toolchain.fully_available
    {
        let path = runtime_assets.path.as_deref().unwrap_or("unknown");
        let issue = runtime_assets.issue.as_deref().unwrap_or("unknown error");
        issues.push(format!("Runtime assets are not ready at {path}: {issue}"));
    }

    issues
}

fn doctor_notes(
    host: &HostReport,
    metal_toolchain: &MetalToolchainReport,
    runtime_assets: &DoctorRuntimeAssetsReport,
) -> Vec<String> {
    let mut notes = vec!["llama.cpp backends do not widen supported host scope".to_string()];
    if host.is_compatibility_gpu() {
        notes.push("AX Engine is optimized for M5 or later. Earlier Apple GPUs run on a best-effort basis.".to_string());
    }
    if host.unsupported_host_override_active {
        notes.push(
            "AX_ALLOW_UNSUPPORTED_HOST only unlocks development or CI bring-up and does not make benchmark or runtime results supported"
                .to_string(),
        );
    }
    let missing_tools = missing_metal_tools(metal_toolchain);
    if runtime_assets.is_ready() && !missing_tools.is_empty() {
        notes.push(format!(
            "Developer Metal toolchain is incomplete; missing {}. Bundled runtime assets are ready, so this only blocks rebuilding Metal kernels.",
            missing_tools.join(", ")
        ));
    }
    if runtime_assets.status == DoctorRuntimeAssetsStatus::NotReady
        && metal_toolchain.fully_available
    {
        let path = runtime_assets.path.as_deref().unwrap_or("unknown");
        notes.push(format!(
            "Runtime assets at {path} are stale or invalid, but the Metal toolchain is available; run ax-engine-bench metal-build before relying on repo-owned compiled kernel assets."
        ));
    }
    notes
}

fn doctor_model_artifacts_report(
    mlx_model_artifacts_dir: Option<&Path>,
) -> DoctorModelArtifactsReport {
    let Some(path) = mlx_model_artifacts_dir else {
        return DoctorModelArtifactsReport::not_selected();
    };

    let exists = path.exists();
    let is_dir = path.is_dir();
    let config_path = path.join("config.json");
    let manifest_path = path.join("model-manifest.json");
    let config_present = config_path.is_file();
    let manifest_present = manifest_path.is_file();
    let mut issues = Vec::new();
    let mut model_type = None;
    let mut quantization = None;
    let mut axquant = None;
    let mut expert_stream = None;
    let mut safetensors_present = false;

    if !exists {
        issues.push(format!(
            "model artifacts path does not exist: {}",
            path.display()
        ));
    } else if !is_dir {
        issues.push(format!(
            "model artifacts path is not a directory: {}",
            path.display()
        ));
    } else {
        if !config_present {
            issues.push("missing config.json".to_string());
        }
        if !manifest_present {
            issues.push("missing model-manifest.json".to_string());
        } else if let Err(error) = ax_engine_core::NativeModelArtifacts::from_dir(path) {
            issues.push(format!("native model artifacts are invalid: {error}"));
        }

        match dir_contains_safetensors(path) {
            Ok(present) => {
                safetensors_present = present;
                if !present {
                    issues.push("missing safetensors file".to_string());
                }
            }
            Err(message) => issues.push(message),
        }

        if config_present {
            match load_json_value(&config_path) {
                Ok(config) => {
                    model_type = doctor_config_string(&config, "model_type").map(str::to_string);
                    quantization = doctor_config_quantization(&config);
                    if model_type.is_none() {
                        issues.push("missing model_type in config.json".to_string());
                    }
                }
                Err(error) => issues.push(format!("config.json is not readable JSON: {error}")),
            }
        }

        axquant = doctor_axquant_report(path);
        if let Some(report) = &axquant {
            issues.extend(
                report
                    .issues
                    .iter()
                    .map(|issue| format!("AXQuant metadata: {issue}")),
            );
        }

        expert_stream = doctor_expert_stream_report(path, &mut issues);
    }

    let status = if issues.is_empty() {
        DoctorModelArtifactsStatus::Ready
    } else {
        DoctorModelArtifactsStatus::NotReady
    };

    DoctorModelArtifactsReport {
        selected: true,
        status,
        path: Some(path_string(path)),
        exists,
        is_dir,
        config_present,
        manifest_present,
        safetensors_present,
        model_type,
        quantization,
        axquant,
        drafter_candidate: ax_engine_mlx::drafter_preview(path),
        expert_stream,
        issues,
    }
}

fn doctor_expert_stream_report(
    path: &Path,
    issues: &mut Vec<String>,
) -> Option<DoctorExpertStreamReport> {
    use ax_engine_mlx::expert_stream::{self, ExpertStreamError, StreamExpertsMode};
    // Doctor still renders a report when the environment is misconfigured, but
    // it must say so: load admission fails closed on the same value, so a
    // silently substituted Auto here would disagree with the loader.
    let mode = match expert_stream::stream_experts_mode_checked() {
        Ok(mode) => mode,
        Err(error) => {
            issues.push(format!(
                "{error}; model loading fails closed on this value (this report assumes auto)"
            ));
            StreamExpertsMode::Auto
        }
    };
    let (manifest, source) = match expert_stream::ExpertStreamManifest::read_from_dir(path) {
        Ok(Some(manifest)) => (manifest, "ax_expert_stream.json"),
        Ok(None) => {
            // Match the loader's metadata-only inference for optional MoE packs.
            // Off does not need inference to load, but doctor may describe the
            // potential plan without activating it or reading tensor payloads.
            let artifacts = ax_engine_core::NativeModelArtifacts::from_dir(path).ok()?;
            match expert_stream::infer_layer_stack_manifest(
                artifacts.tensor_specs(),
                artifacts
                    .manifest()
                    .moe
                    .experts_per_token
                    .unwrap_or(1)
                    .max(1),
            ) {
                Ok(manifest) => (manifest, "native_tensor_roles"),
                Err(ExpertStreamError::ManifestMissing) => return None,
                Err(error) => {
                    if mode != StreamExpertsMode::Off {
                        issues.push(format!("expert streaming inference failed: {error}"));
                    }
                    return None;
                }
            }
        }
        Err(error) => {
            issues.push(format!("ax_expert_stream.json is invalid: {error}"));
            return None;
        }
    };
    let mut report = doctor_expert_stream_decision(
        manifest.clone(),
        source,
        mode,
        expert_stream::unified_memory_bytes(),
        issues,
    );
    let pool = ax_engine_sdk::EngineSessionConfig::default().kv_config;
    let pool_tokens = u64::from(pool.total_blocks) * u64::from(pool.block_size_tokens);
    let kv_bytes = fs::read(path.join("model-manifest.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .and_then(|geometry| {
            ax_engine_core::memory_budget::estimated_kv_pool_bytes(&geometry, pool_tokens)
        });
    // Report the default SDK/server session, not the raw load_weights entry
    // point, which has no admitted KV pool. No tensor payloads are loaded.
    let prefill_chunk = ax_engine_mlx::generate::DEFAULT_PREFILL_CHUNK;
    if report.enabled
        && mode == StreamExpertsMode::Auto
        && !manifest.required
        && let Ok(artifacts) = ax_engine_core::NativeModelArtifacts::from_dir(path)
        && expert_stream::session_auto_resident_fits(
            &artifacts,
            expert_stream::SessionResidencyBudget {
                kv_pool_tokens: pool_tokens,
                prefill_chunk,
                // Doctor models a single-stream session, so per-request state
                // is priced for one live sequence.
                max_live_sequences: Some(1),
            },
            &manifest,
        )
    {
        report.enabled = false;
        report.decision_reason = "audited_tiel_default_session_fits_budget".to_string();
    }
    report.resident_estimate = Some(DoctorResidentEstimate {
        assumed_kv_pool_tokens: pool_tokens,
        assumed_prefill_chunk: prefill_chunk,
        kv_pool_bytes: kv_bytes,
        full_resident_footprint_bytes: ax_engine_core::memory_budget::estimated_footprint_bytes(
            report.full_resident_bytes,
            kv_bytes,
        ),
    });
    Some(report)
}

fn doctor_expert_stream_decision(
    manifest: ax_engine_mlx::expert_stream::ExpertStreamManifest,
    source: &str,
    mode: ax_engine_mlx::expert_stream::StreamExpertsMode,
    unified_memory_bytes: Option<u64>,
    issues: &mut Vec<String>,
) -> DoctorExpertStreamReport {
    use ax_engine_mlx::expert_stream::{self, StreamExpertsMode};
    let decision = expert_stream::resolve_expert_stream(
        mode,
        Some(manifest.clone()),
        || Err(expert_stream::ExpertStreamError::ManifestMissing),
        unified_memory_bytes,
    );
    let enabled = matches!(&decision, Ok(Some(_)));
    let reason = match &decision {
        Err(error) => {
            issues.push(format!("expert streaming admission failed: {error}"));
            "required_pack_rejects_off"
        }
        _ if mode == StreamExpertsMode::Off => "forced_resident",
        _ if mode == StreamExpertsMode::On => "forced_paging",
        _ if manifest.required => "required_pack",
        // Unknown capacity pages (it cannot prove the pack fits); name that
        // reason rather than a capacity comparison that never happened.
        _ if unified_memory_bytes.is_none() => "unknown_host_capacity",
        _ if enabled => "full_weights_plus_headroom_exceeds_capacity",
        _ => "full_weights_plus_headroom_fits_capacity",
    };
    DoctorExpertStreamReport {
        enabled,
        required: manifest.required,
        resident_bytes: manifest.estimated_resident_bytes,
        max_layer_bytes: manifest.estimated_max_layer_expert_bytes,
        cached_layers: 0,
        mode: mode.as_str().to_string(),
        source: source.to_string(),
        decision_reason: reason.to_string(),
        full_resident_bytes: manifest.estimated_full_resident_bytes,
        unified_memory_bytes,
        auto_headroom_bytes: expert_stream::AUTO_RESIDENT_HEADROOM_BYTES,
        resident_estimate: None,
    }
}

/// AXQuant artifact envelopes the doctor reads, each with the one runtime
/// schema it carries. `axquant.artifact.v3` / `axquant.runtime.v2` add the
/// AX Engine weight-layout declaration (v2 / v1 are frozen by AXQ-042).
fn axquant_runtime_schema_for(artifact_schema: Option<&str>) -> Option<&'static str> {
    match artifact_schema? {
        "axquant.artifact.v2" => Some("axquant.runtime.v1"),
        "axquant.artifact.v3" => Some("axquant.runtime.v2"),
        _ => None,
    }
}

fn doctor_axquant_report(path: &Path) -> Option<DoctorAxquantReport> {
    let manifest_path = path.join("axquant_manifest.json");
    if !manifest_path.is_file() {
        return None;
    }

    let mut report = DoctorAxquantReport::empty();
    let manifest = match load_json_value(&manifest_path) {
        Ok(value) => value,
        Err(error) => {
            report.issues.push(format!(
                "axquant_manifest.json is not readable JSON: {error}"
            ));
            return Some(report);
        }
    };

    report.manifest_schema_version = json_string(&manifest, "schema_version");
    let expected_runtime_schema =
        axquant_runtime_schema_for(report.manifest_schema_version.as_deref());
    if expected_runtime_schema.is_none() {
        report.issues.push(format!(
            "unsupported artifact schema {}",
            report
                .manifest_schema_version
                .as_deref()
                .unwrap_or("missing")
        ));
    }
    if json_string(&manifest, "format").as_deref() != Some("mlx") {
        report
            .issues
            .push("AXQuant artifact format must be mlx".to_string());
    }
    if json_string(&manifest, "quantizer").as_deref() != Some("axquant") {
        report
            .issues
            .push("AXQuant artifact quantizer must be axquant".to_string());
    }

    report.measured_total_bpw = json_positive_f64(&manifest, "measured_total_bpw");
    report.measured_main_bpw = json_positive_f64(&manifest, "measured_main_bpw");
    if report.measured_total_bpw.is_none() {
        report
            .issues
            .push("manifest is missing a positive measured_total_bpw".to_string());
    }
    if report.measured_main_bpw.is_none() {
        report
            .issues
            .push("manifest is missing a positive measured_main_bpw".to_string());
    }
    let manifest_effective_bpw = json_positive_f64(&manifest, "effective_bpw");
    if manifest_effective_bpw.is_none() {
        report
            .issues
            .push("manifest is missing a positive effective_bpw".to_string());
    }

    report.source_model_id = manifest
        .get("source_model")
        .and_then(|value| json_string(value, "model_id"));
    report.source_revision = manifest
        .get("source_model")
        .and_then(|value| json_string(value, "revision"));
    report.provenance_complete = report
        .source_model_id
        .as_deref()
        .is_some_and(|value| !value.is_empty())
        && report
            .source_revision
            .as_deref()
            .is_some_and(|value| !value.is_empty());

    report.plan_sha256 = json_string(&manifest, "plan_sha256");
    if !report.plan_sha256.as_deref().is_some_and(is_sha256_hex) {
        report
            .issues
            .push("manifest plan_sha256 is missing or invalid".to_string());
    }

    let plan_path = path.join("axquant_plan.json");
    report.plan_present = plan_path.is_file();
    let plan = if report.plan_present {
        validate_axquant_metadata_file(path, "axquant_plan.json", &manifest, &mut report.issues);
        match load_json_value(&plan_path) {
            Ok(value) => Some(value),
            Err(error) => {
                report
                    .issues
                    .push(format!("axquant_plan.json is not readable JSON: {error}"));
                None
            }
        }
    } else {
        report.issues.push("missing axquant_plan.json".to_string());
        None
    };

    let mut plan_digest_valid = false;
    let mut planned_quantized_modules = BTreeMap::new();
    if let Some(plan) = &plan {
        if !json_string(plan, "schema_version")
            .as_deref()
            .is_some_and(|schema| AXQUANT_PLAN_SCHEMAS.contains(&schema))
        {
            report
                .issues
                .push("unsupported or missing AXQuant plan schema".to_string());
        }
        if json_string(plan, "quantizer").as_deref() != Some("axquant") {
            report
                .issues
                .push("AXQuant plan quantizer must be axquant".to_string());
        }
        report.evidence_kind = json_string(plan, "evidence_kind");
        match report.evidence_kind.as_deref() {
            Some("measured" | "imported") => report.release_quality_evidence = true,
            Some("measured_development" | "architecture_prior") => {}
            Some(value) => report
                .issues
                .push(format!("unsupported AXQuant evidence_kind {value}")),
            None => report
                .issues
                .push("AXQuant plan is missing evidence_kind".to_string()),
        }
        report.target_bpw = json_positive_f64(plan, "target_bpw");
        report.effective_bpw = json_positive_f64(plan, "effective_bpw");
        if report.target_bpw.is_none() || report.effective_bpw.is_none() {
            report
                .issues
                .push("AXQuant plan is missing positive BPW values".to_string());
        }
        if let (Some(manifest_bpw), Some(plan_bpw)) = (manifest_effective_bpw, report.effective_bpw)
            && manifest_bpw != plan_bpw
        {
            report
                .issues
                .push("artifact and plan effective_bpw values differ".to_string());
        }

        match axquant_stable_sha256(plan) {
            Some(actual_sha256) => {
                plan_digest_valid = report.plan_sha256.as_deref() == Some(&actual_sha256);
                if !plan_digest_valid {
                    report.issues.push(format!(
                        "AXQuant plan content digest {actual_sha256} does not match manifest plan_sha256 {}",
                        report.plan_sha256.as_deref().unwrap_or("missing")
                    ));
                }
            }
            None => report
                .issues
                .push("AXQuant plan cannot be canonicalized for lineage validation".to_string()),
        }

        let mut precision_bits = BTreeSet::new();
        let mut unsupported_plan_bits = BTreeSet::new();
        if let Some(assignments) = plan.get("assignments").and_then(Value::as_array) {
            let mut invalid_assignments = 0_usize;
            let mut duplicate_modules = 0_usize;
            let mut seen_modules = BTreeSet::new();
            for assignment in assignments {
                let Some(bits) = assignment
                    .get("bits")
                    .and_then(Value::as_u64)
                    .and_then(|bits| u32::try_from(bits).ok())
                    .filter(|bits| (2..=16).contains(bits))
                else {
                    invalid_assignments += 1;
                    continue;
                };

                let module_path = assignment
                    .get("module_path")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty());
                let method = assignment
                    .get("method")
                    .and_then(Value::as_str)
                    .filter(|value| is_axquant_method(value));
                let group_size = json_optional_positive_u64(assignment, "group_size");
                let (Some(module_path), Some(method), Some(group_size)) =
                    (module_path, method, group_size)
                else {
                    invalid_assignments += 1;
                    continue;
                };
                if (bits < 16 && group_size.is_none())
                    || (bits == 16 && group_size.is_some())
                    || !axquant_method_bits_consistent(method, bits)
                    || !axquant_method_group_size_consistent(method, group_size)
                {
                    invalid_assignments += 1;
                    continue;
                }
                // Record bit widths only for assignments that survived every
                // validity gate. Inserting earlier let a rejected assignment
                // (for example 3-bit paired with a `bf16` method) contribute to
                // `precision_bits`, which could report a single-precision plan
                // as mixed and emit an experimental-bits warning for a record
                // already counted invalid.
                precision_bits.insert(bits);
                unsupported_plan_bits.insert(bits);
                if !seen_modules.insert(module_path) {
                    duplicate_modules += 1;
                }

                if bits < 16 {
                    planned_quantized_modules.insert(
                        module_path.to_string(),
                        AxquantModuleSpec {
                            bits,
                            method: method.to_string(),
                            group_size,
                        },
                    );
                }
            }
            if invalid_assignments > 0 {
                report.issues.push(format!(
                    "AXQuant plan has {invalid_assignments} assignments with invalid module, method, group-size, or bit metadata"
                ));
            }
            if duplicate_modules > 0 {
                report.issues.push(format!(
                    "AXQuant plan has {duplicate_modules} duplicate module assignments"
                ));
            }
        } else {
            report
                .issues
                .push("AXQuant plan is missing assignments".to_string());
        }
        report.precision_bits = precision_bits.into_iter().collect();
        report.mixed_precision = report.precision_bits.len() > 1;
        report.warnings.extend(
            unsupported_plan_bits
                .into_iter()
                .filter_map(|bits| axquant_bits_runtime_support_warning("AXQuant plan", bits)),
        );
        if report.precision_bits.is_empty() {
            report
                .issues
                .push("AXQuant plan has no precision assignments".to_string());
        }
        if planned_quantized_modules.is_empty() {
            report
                .issues
                .push("AXQuant plan has no quantized module assignments".to_string());
        }

        let plan_source = plan.get("source_model");
        let plan_model_id = plan_source.and_then(|value| json_string(value, "model_id"));
        let plan_revision = plan_source.and_then(|value| json_string(value, "revision"));
        if plan_model_id != report.source_model_id || plan_revision != report.source_revision {
            report
                .issues
                .push("artifact and plan source-model provenance differ".to_string());
        }
    }

    let execution_path = path.join("axquant_quantizer_execution.json");
    report.quantizer_execution_present = execution_path.is_file();
    if report.quantizer_execution_present {
        validate_axquant_metadata_file(
            path,
            "axquant_quantizer_execution.json",
            &manifest,
            &mut report.issues,
        );
        match load_json_value(&execution_path) {
            Ok(execution) => {
                if !json_string(&execution, "schema_version")
                    .as_deref()
                    .is_some_and(|schema| AXQUANT_EXECUTION_SCHEMAS.contains(&schema))
                {
                    report
                        .issues
                        .push("unsupported or missing quantizer-execution schema".to_string());
                }
                let execution_plan_sha256 = json_string(&execution, "plan_sha256");
                let execution_digest_matches =
                    execution_plan_sha256.is_some() && execution_plan_sha256 == report.plan_sha256;
                report.lineage_valid = plan_digest_valid && execution_digest_matches;
                if !execution_digest_matches {
                    report.issues.push(
                        "artifact and quantizer execution bind different plan digests".to_string(),
                    );
                }
                if let Some(records) = execution.get("records").and_then(Value::as_array) {
                    report.quantized_module_count = records.len();
                    report.failed_module_count = records
                        .iter()
                        .filter(|record| {
                            record.get("success").and_then(Value::as_bool) != Some(true)
                        })
                        .count();
                    report.fallback_module_count = records
                        .iter()
                        .filter(|record| {
                            record.get("fallback").and_then(Value::as_bool) == Some(true)
                        })
                        .count();
                    if records.is_empty() {
                        report
                            .issues
                            .push("quantizer execution contains no module records".to_string());
                    }
                    if report.failed_module_count > 0 {
                        report.issues.push(format!(
                            "quantizer execution has {} failed module records",
                            report.failed_module_count
                        ));
                    }
                    if report.fallback_module_count > 0 {
                        report.issues.push(format!(
                            "quantizer execution has {} fallback module records",
                            report.fallback_module_count
                        ));
                    }
                    validate_axquant_execution_coverage(
                        records,
                        &planned_quantized_modules,
                        &mut report.issues,
                        &mut report.warnings,
                    );
                } else {
                    report
                        .issues
                        .push("quantizer execution is missing records".to_string());
                }
            }
            Err(error) => report.issues.push(format!(
                "axquant_quantizer_execution.json is not readable JSON: {error}"
            )),
        }
    } else {
        report
            .issues
            .push("missing axquant_quantizer_execution.json".to_string());
    }

    let runtime_path = path.join("axquant_runtime.json");
    report.runtime_metadata_present = runtime_path.is_file();
    if report.runtime_metadata_present {
        validate_axquant_metadata_file(path, "axquant_runtime.json", &manifest, &mut report.issues);
        match load_json_value(&runtime_path) {
            Ok(runtime) => {
                let runtime_schema = json_string(&runtime, "schema_version");
                if expected_runtime_schema.is_some()
                    && runtime_schema.as_deref() != expected_runtime_schema
                {
                    report
                        .issues
                        .push("unsupported or missing AXQuant runtime schema".to_string());
                }
                if manifest.get("runtime") != Some(&runtime) {
                    report
                        .issues
                        .push("artifact and axquant_runtime.json metadata differ".to_string());
                }
            }
            Err(error) => report.issues.push(format!(
                "axquant_runtime.json is not readable JSON: {error}"
            )),
        }
    } else {
        report
            .issues
            .push("missing axquant_runtime.json".to_string());
    }

    report.metadata_valid = report.issues.is_empty();
    Some(report)
}

fn validate_axquant_metadata_file(
    root: &Path,
    file_name: &str,
    manifest: &Value,
    issues: &mut Vec<String>,
) {
    let Some(files) = manifest.get("files").and_then(Value::as_array) else {
        issues.push("manifest is missing file bindings".to_string());
        return;
    };
    let mut matching_entries = files
        .iter()
        .filter(|entry| entry.get("path").and_then(Value::as_str) == Some(file_name));
    let entry = matching_entries.next();
    if matching_entries.next().is_some() {
        issues.push(format!("manifest binds {file_name} more than once"));
        return;
    }
    let recorded_sha256 = entry
        .and_then(|entry| entry.get("sha256"))
        .and_then(Value::as_str);
    let Some(recorded_sha256) = recorded_sha256 else {
        issues.push(format!("manifest does not bind {file_name}"));
        return;
    };
    if !is_sha256_hex(recorded_sha256) {
        issues.push(format!("manifest has an invalid SHA-256 for {file_name}"));
        return;
    }

    let recorded_size = entry
        .and_then(|entry| entry.get("size_bytes"))
        .and_then(Value::as_u64);
    if recorded_size.is_none() {
        issues.push(format!("manifest has no valid size for {file_name}"));
    }

    match fs::read(root.join(file_name)) {
        Ok(bytes) => {
            // A missing size is already its own issue; do not also report a
            // spurious mismatch against it.
            if let Some(recorded_size) = recorded_size
                && u64::try_from(bytes.len()).ok() != Some(recorded_size)
            {
                issues.push(format!("{file_name} size differs from the manifest"));
            }
            if sha256_hex(&bytes) != recorded_sha256 {
                issues.push(format!("{file_name} SHA-256 differs from the manifest"));
            }
        }
        Err(error) => issues.push(format!("failed to read {file_name}: {error}")),
    }
}

fn validate_axquant_execution_coverage(
    records: &[Value],
    planned: &BTreeMap<String, AxquantModuleSpec>,
    issues: &mut Vec<String>,
    warnings: &mut Vec<String>,
) {
    let mut seen = BTreeSet::new();
    let mut unsupported_bits = BTreeSet::new();
    let mut malformed = 0_usize;
    let mut duplicates = 0_usize;
    let mut unexpected = 0_usize;
    let mut mismatched = 0_usize;

    for record in records {
        let module_path = record
            .get("module_path")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty());
        let bits = record
            .get("bits")
            .and_then(Value::as_u64)
            .and_then(|bits| u32::try_from(bits).ok())
            .filter(|bits| (2..=16).contains(bits));
        let method = record
            .get("method")
            .and_then(Value::as_str)
            .filter(|value| is_axquant_method(value));
        let group_size = json_optional_positive_u64(record, "group_size");
        let success = record.get("success").and_then(Value::as_bool);
        let fallback = record.get("fallback").and_then(Value::as_bool);
        let (Some(module_path), Some(bits), Some(method), Some(group_size)) =
            (module_path, bits, method, group_size)
        else {
            malformed += 1;
            continue;
        };
        if success.is_none()
            || fallback.is_none()
            || (bits < 16 && group_size.is_none())
            || (bits == 16 && group_size.is_some())
            || !axquant_method_bits_consistent(method, bits)
            || !axquant_method_group_size_consistent(method, group_size)
        {
            malformed += 1;
            continue;
        }
        // A plan-approved 16-bit (bf16) module is not a quantized module and
        // is deliberately absent from the planned map; there is no spec to
        // cross-check, so it must not count as unexpected.
        if bits == 16 {
            continue;
        }
        // Only a well-formed execution record describes bits the runtime really
        // used, so the runtime-support warning must not fire for a record that
        // was already rejected as malformed.
        unsupported_bits.insert(bits);

        if !seen.insert(module_path.to_string()) {
            duplicates += 1;
            continue;
        }
        let Some(expected) = planned.get(module_path) else {
            unexpected += 1;
            continue;
        };
        if expected.bits != bits || expected.method != method || expected.group_size != group_size {
            mismatched += 1;
        }
    }

    let missing = planned
        .keys()
        .filter(|module| !seen.contains(*module))
        .count();
    if malformed > 0 {
        issues.push(format!(
            "quantizer execution has {malformed} malformed module records"
        ));
    }
    if duplicates > 0 {
        issues.push(format!(
            "quantizer execution has {duplicates} duplicate module records"
        ));
    }
    if unexpected > 0 {
        issues.push(format!(
            "quantizer execution has {unexpected} modules absent from the quantization plan"
        ));
    }
    if mismatched > 0 {
        issues.push(format!(
            "quantizer execution has {mismatched} modules whose method, bits, or group size differ from the plan"
        ));
    }
    if missing > 0 {
        issues.push(format!(
            "quantizer execution is missing {missing} planned quantized modules"
        ));
    }
    warnings.extend(
        unsupported_bits
            .into_iter()
            .filter_map(|bits| axquant_bits_runtime_support_warning("quantizer execution", bits)),
    );
}

fn json_optional_positive_u64(value: &Value, field: &str) -> Option<Option<u64>> {
    match value.get(field) {
        None | Some(Value::Null) => Some(None),
        Some(value) => value.as_u64().filter(|number| *number > 0).map(Some),
    }
}

pub(crate) fn axquant_stable_sha256(value: &Value) -> Option<String> {
    let mut canonical = String::new();
    write_axquant_canonical_json(value, &mut canonical)?;
    Some(sha256_hex(canonical.as_bytes()))
}

fn write_axquant_canonical_json(value: &Value, output: &mut String) -> Option<()> {
    match value {
        Value::Null => output.push_str("null"),
        Value::Bool(value) => output.push_str(if *value { "true" } else { "false" }),
        Value::Number(value) => output.push_str(&python_json_number(value)?),
        Value::String(value) => output.push_str(&serde_json::to_string(value).ok()?),
        Value::Array(values) => {
            output.push('[');
            for (index, value) in values.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                write_axquant_canonical_json(value, output)?;
            }
            output.push(']');
        }
        Value::Object(values) => {
            output.push('{');
            // AXQuant's stable_sha256 deliberately excludes creation timestamps at
            // every nesting depth. Match that semantic digest exactly so persisted
            // plans remain verifiable after their nondeterministic timestamps change.
            let mut entries = values
                .iter()
                .filter(|(key, _)| key.as_str() != "created_at")
                .collect::<Vec<_>>();
            entries.sort_unstable_by_key(|(key, _)| *key);
            for (index, (key, value)) in entries.into_iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                output.push_str(&serde_json::to_string(key).ok()?);
                output.push(':');
                write_axquant_canonical_json(value, output)?;
            }
            output.push('}');
        }
    }
    Some(())
}

fn python_json_number(number: &serde_json::Number) -> Option<String> {
    let source = number.to_string();
    if !source.contains(['.', 'e', 'E']) {
        return Some(if source == "-0" {
            "0".to_string()
        } else {
            source
        });
    }
    if let Some(value) = number.as_i64() {
        return Some(value.to_string());
    }
    if let Some(value) = number.as_u64() {
        return Some(value.to_string());
    }

    let value = number.as_f64()?;
    if !value.is_finite() {
        return None;
    }
    let magnitude = value.abs();
    let rendered = if value != 0.0 && !(0.0001..1.0e16).contains(&magnitude) {
        format!("{value:e}")
    } else {
        serde_json::Number::from_f64(value)?.to_string()
    };
    let Some((mantissa, exponent)) = rendered.split_once('e') else {
        return Some(rendered);
    };
    let exponent = exponent.parse::<i32>().ok()?;
    Some(format!("{mantissa}e{exponent:+03}"))
}

fn json_string(value: &Value, field: &str) -> Option<String> {
    value.get(field).and_then(Value::as_str).map(str::to_string)
}

fn json_positive_f64(value: &Value, field: &str) -> Option<f64> {
    value
        .get(field)
        .and_then(Value::as_f64)
        .filter(|number| number.is_finite() && *number > 0.0)
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

#[derive(Clone, Debug, PartialEq)]
struct DoctorModelArtifactsHint {
    model_type: Option<String>,
    quantization: Option<DoctorQuantizationHint>,
    axquant: Option<DoctorAxquantReport>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct DoctorQuantizationHint {
    pub(crate) mode: String,
    pub(crate) group_size: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) bits: Option<u32>,
}

fn doctor_performance_advice(
    host: &HostReport,
    model_artifacts: &DoctorModelArtifactsReport,
) -> Vec<DoctorAdvice> {
    let mut advice = vec![
        DoctorAdvice::info(
            "ngram_acceleration_default_on",
            "N-gram acceleration is enabled by default for the repo-owned MLX runtime.",
            "Use --disable-ngram-acceleration only for direct A/B comparison rows; do not add a separate --ngram-accel enable flag.",
        ),
        DoctorAdvice::info(
            "mlx_throughput_harness",
            "Use the MLX inference-stack harness for throughput claims.",
            "Run scripts/bench_mlx_inference_stack.py with --ax-compare-policies so AX rows are paired with matching mlx_lm baseline rows.",
        ),
        DoctorAdvice::info(
            "single_request_benchmark_shape",
            "Treat batch=1 as the supported MLX performance shape today.",
            "The repo-owned MLX runner is optimized for single-request execution; multi-item batching remains a separate scheduler/runtime milestone.",
        ),
        DoctorAdvice::warning(
            "swiftlm_is_baseline_only",
            "Do not treat mlx-swift-lm as an AX prefill/decode hybrid path.",
            "mlx-swift-lm is admitted as a named benchmark baseline adapter, not as a supported runtime path that can prefill before AX decode.",
        ),
    ];

    if !host.supported_mlx_runtime {
        advice.push(DoctorAdvice::warning(
            "unsupported_host_benchmark_scope",
            "Do not publish MLX throughput claims from an unsupported host.",
            "Unsupported-host runs are useful for bring-up only; use a supported Apple Silicon host before comparing N-gram or quantization policy.",
        ));
    }

    if !model_artifacts.selected {
        advice.push(DoctorAdvice::info(
            "model_artifacts_not_selected",
            "Pass --mlx-model-artifacts-dir for model-specific quantization advice.",
            "Without model artifacts doctor can only report runtime-level guidance, not whether this checkpoint should be compared against another quantization.",
        ));
        return advice;
    }

    match inspect_doctor_model_artifacts(model_artifacts) {
        Ok(model_hint) => advice.extend(doctor_model_performance_advice(&model_hint)),
        Err(message) => advice.push(DoctorAdvice::warning(
            "model_artifacts_unreadable",
            "Model-specific performance advice is unavailable.",
            &message,
        )),
    }

    advice
}

fn inspect_doctor_model_artifacts(
    report: &DoctorModelArtifactsReport,
) -> Result<DoctorModelArtifactsHint, String> {
    let path = report.path.as_deref().unwrap_or("unknown");
    if !report.exists {
        return Err(format!("model artifacts path does not exist: {path}"));
    }
    if !report.is_dir {
        return Err(format!("model artifacts path is not a directory: {path}"));
    }

    if !report.config_present {
        return Err(format!(
            "model artifacts path is missing config.json: {path}"
        ));
    }

    if !report.manifest_present {
        return Err(format!(
            "model artifacts path is missing model-manifest.json: {path}; run `cargo run -p ax-engine-core --bin generate-manifest -- {path}` before using this snapshot as AX MLX artifacts"
        ));
    }

    Ok(DoctorModelArtifactsHint {
        model_type: report.model_type.clone(),
        quantization: report.quantization.clone(),
        axquant: report.axquant.clone(),
    })
}

fn dir_contains_safetensors(path: &Path) -> Result<bool, String> {
    let entries = fs::read_dir(path).map_err(|error| {
        format!(
            "failed to read model artifacts directory {}: {error}",
            path.display()
        )
    })?;
    Ok(entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file()
            && path.extension().and_then(|extension| extension.to_str()) == Some("safetensors")
    }))
}

fn doctor_model_performance_advice(hint: &DoctorModelArtifactsHint) -> Vec<DoctorAdvice> {
    let mut advice = Vec::new();
    let model_type = hint.model_type.as_deref().unwrap_or("unknown");
    let quantization = hint.quantization.as_ref();

    match model_type {
        "gemma4" => {
            if quantization.and_then(|q| q.bits) == Some(4) {
                advice.push(DoctorAdvice::info(
                    "gemma4_4bit_first",
                    "Gemma 4 4-bit is the first throughput candidate.",
                    "Current Gemma 4 decode rows show 4-bit as the fastest direct and N-gram policy for the checked-in E2B comparison; verify quality before moving up in bits.",
                ));
            } else {
                advice.push(DoctorAdvice::info(
                    "gemma4_quantization_compare",
                    "Benchmark this Gemma 4 quantization against 4-bit before calling it faster.",
                    "Higher-bit Gemma 4 checkpoints can improve quality, but current decode rows do not support a blanket speed claim over 4-bit.",
                ));
            }
        }
        "qwen3_next" | "qwen3_6" | "qwen3.6" => {
            if quantization.and_then(|q| q.bits) == Some(4) {
                advice.push(DoctorAdvice::warning(
                    "qwen36_quantization_compare",
                    "Do not assume Qwen 3.6 4-bit is the fastest checkpoint.",
                    "Current Qwen 3.6 comparison coverage keeps 35B A3B to 4-bit and sweeps 27B at 4/5/6/8-bit; compare the target checkpoint on the target prompt mix.",
                ));
            } else if quantization.and_then(|q| q.bits) == Some(5) {
                advice.push(DoctorAdvice::info(
                    "qwen36_5bit_throughput_candidate",
                    "Qwen 3.6 5-bit is a strong throughput candidate.",
                    "Current Qwen 3.6 27B sweep coverage includes 5-bit, but memory pressure and quality targets still need workload-specific validation.",
                ));
            }
            advice.push(DoctorAdvice::info(
                "qwen_gated_delta_prefill_scope",
                "Keep Qwen 3.6 prefill/decode comparisons inside the MLX inference-stack harness.",
                "Qwen gated-delta prefill remains a known architecture-sensitive path; do not substitute a SwiftLM prefill plus AX decode claim without a new runtime contract.",
            ));
        }
        "qwen3_5" | "qwen3_5_moe" | "qwen3_5_text" | "qwen3_5_moe_text" => {
            advice.push(DoctorAdvice::info(
                "qwen_gated_delta_prefill_scope",
                "Keep Qwen gated-delta prefill/decode comparisons inside the MLX inference-stack harness.",
                "Qwen gated-delta prefill remains architecture-sensitive; use paired baseline rows before changing runtime policy.",
            ))
        }
        _ => advice.push(DoctorAdvice::info(
            "model_specific_policy_unknown",
            "No model-family-specific performance policy is available.",
            "Use the MLX inference-stack harness to establish direct and N-gram rows before making quantization or acceleration recommendations.",
        )),
    }

    if quantization.is_none() {
        advice.push(DoctorAdvice::info(
            "quantization_metadata_missing",
            "Quantization metadata was not found in config.json.",
            "Doctor cannot rank quantization choices without a quantization or quantization_config block.",
        ));
    } else if quantization.and_then(|q| q.bits).is_none() {
        advice.push(DoctorAdvice::info(
            "quantization_bits_missing",
            "Quantization metadata did not include a bits field.",
            "Doctor will not infer 4-bit or 5-bit policy advice without explicit quantization bits.",
        ));
    }

    if let Some(axquant) = &hint.axquant {
        if axquant.metadata_valid {
            let precisions = axquant
                .precision_bits
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join("/");
            let measured_bpw = axquant
                .measured_total_bpw
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "unknown".to_string());
            advice.push(DoctorAdvice::info(
                "axquant_artifact_detected",
                "AXQuant metadata and quantizer lineage are valid.",
                &format!(
                    "This is an AXQuant {}precision artifact at measured {measured_bpw} BPW with {precisions}-bit assignments and {} successful quantized modules; use these values instead of the config's global storage default.",
                    if axquant.mixed_precision { "mixed-" } else { "single-" },
                    axquant.quantized_module_count,
                ),
            ));
        } else {
            advice.push(DoctorAdvice::warning(
                "axquant_metadata_invalid",
                "AXQuant metadata is incomplete or inconsistent.",
                "Resolve the model-artifact issues before treating this checkpoint as an AXQuant artifact or collecting benchmark evidence.",
            ));
        }
        if !axquant.release_quality_evidence {
            advice.push(DoctorAdvice::warning(
                "axquant_development_evidence",
                "This AXQuant plan is not release-quality measured evidence.",
                "The runtime may execute the artifact, but certification and publication require an evidence_kind of measured plus the bound complete-candidate validation chain.",
            ));
        }
        if !axquant.provenance_complete {
            advice.push(DoctorAdvice::warning(
                "axquant_provenance_incomplete",
                "AXQuant source-model provenance is incomplete.",
                "Record both the source model ID and pinned revision before using this artifact in reproducible benchmark or release evidence.",
            ));
        }
        for warning in &axquant.warnings {
            advice.push(DoctorAdvice::warning(
                "axquant_bits_runtime_support",
                "AXQuant assignments use bit widths the runtime cannot load unconditionally.",
                warning,
            ));
        }
    }

    advice
}

fn doctor_config_string<'a>(config: &'a Value, field: &str) -> Option<&'a str> {
    config
        .get(field)
        .and_then(Value::as_str)
        .or_else(|| config.get("text_config")?.get(field)?.as_str())
}

fn doctor_config_quantization(config: &Value) -> Option<DoctorQuantizationHint> {
    let obj = config
        .get("quantization")
        .or_else(|| config.get("quantization_config"))
        .or_else(|| config.get("text_config")?.get("quantization"))
        .or_else(|| config.get("text_config")?.get("quantization_config"))?;
    Some(DoctorQuantizationHint {
        mode: obj
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("affine")
            .to_string(),
        group_size: obj.get("group_size").and_then(Value::as_u64).unwrap_or(64) as u32,
        bits: obj
            .get("bits")
            .and_then(Value::as_u64)
            .map(|bits| bits.min(u64::from(u32::MAX)) as u32),
    })
}

fn missing_metal_tools(metal_toolchain: &MetalToolchainReport) -> Vec<&'static str> {
    let mut missing = Vec::new();

    if !metal_toolchain.metal.available {
        missing.push("xcrun metal");
    }
    if !metal_toolchain.metallib.available {
        missing.push("xcrun metallib");
    }
    missing
}

fn tool_version_summary(tool: &ToolStatusReport) -> &str {
    tool.version
        .as_deref()
        .and_then(|version| version.lines().next())
        .unwrap_or("unknown")
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

fn ready_not_ready(value: bool) -> &'static str {
    if value { "ready" } else { "not ready" }
}

fn available_missing(value: bool) -> &'static str {
    if value { "available" } else { "missing" }
}

fn render_bullets(lines: &mut Vec<String>, items: &[String]) {
    if items.is_empty() {
        lines.push("  - none".to_string());
    } else {
        lines.extend(items.iter().map(|item| format!("  - {item}")));
    }
}

fn render_advice_group(
    lines: &mut Vec<String>,
    title: &str,
    advice: &[DoctorAdvice],
    severity: DoctorAdviceSeverity,
) {
    let matching: Vec<&DoctorAdvice> = advice
        .iter()
        .filter(|item| item.severity == severity)
        .collect();
    if matching.is_empty() {
        return;
    }

    lines.push(format!("{title}:"));
    for item in matching {
        lines.push(format!("  - {}: {}", item.id, item.summary));
        lines.push(format!("    {}", item.detail));
    }
}

pub(crate) fn render_doctor_report(report: &DoctorReport) -> String {
    let mut lines = vec![
        format!("AX Engine v{} doctor", env!("CARGO_PKG_VERSION")),
        format!("Status: {}", report.status.human_label()),
        format!("Schema: {}", report.schema_version),
        String::new(),
        "Summary:".to_string(),
        format!(
            "  - MLX runtime: {}",
            ready_not_ready(report.mlx_runtime_ready)
        ),
        format!(
            "  - Runtime assets: {}",
            report.runtime_assets.status.human_label()
        ),
        format!("  - Bring-up allowed: {}", yes_no(report.bringup_allowed)),
        format!("  - Target: {}", report.mlx_target),
        format!(
            "  - Host: {} ({}/{})",
            report.host.detected_soc.as_deref().unwrap_or("unknown"),
            report.host.os,
            report.host.arch
        ),
        format!(
            "  - Metal toolchain: {}",
            ready_not_ready(report.metal_toolchain.fully_available)
        ),
        String::new(),
        "Workflow:".to_string(),
        format!(
            "  - Mode: {}",
            workflow_mode_label(report.workflow.mode).replace('_', " ")
        ),
        format!("  - Current directory: {}", report.workflow.cwd),
        format!(
            "  - Source checkout: {}",
            report.workflow.source_root.as_deref().unwrap_or("none")
        ),
        format!(
            "  - Machine-readable doctor: {}",
            command_text(&report.workflow.doctor)
        ),
        format!("  - Server: {}", command_text(&report.workflow.server)),
        format!(
            "  - Generate manifest: {}",
            command_text(&report.workflow.generate_manifest)
        ),
        format!(
            "  - Benchmark: {}",
            command_text(&report.workflow.benchmark)
        ),
        format!(
            "  - Download model: {}",
            report
                .workflow
                .download_model
                .as_ref()
                .map(command_text)
                .unwrap_or_else(|| "none".to_string())
        ),
        String::new(),
        "Model artifacts:".to_string(),
        format!(
            "  - Status: {}",
            report.model_artifacts.status.human_label()
        ),
        format!(
            "  - Path: {}",
            report.model_artifacts.path.as_deref().unwrap_or("none")
        ),
        format!(
            "  - config.json: {}",
            yes_no(report.model_artifacts.config_present)
        ),
        format!(
            "  - model-manifest.json: {}",
            yes_no(report.model_artifacts.manifest_present)
        ),
        format!(
            "  - safetensors: {}",
            yes_no(report.model_artifacts.safetensors_present)
        ),
        format!(
            "  - Model type: {}",
            report
                .model_artifacts
                .model_type
                .as_deref()
                .unwrap_or("unknown")
        ),
    ];

    if let Some(draft) = &report.model_artifacts.drafter_candidate {
        lines.push(format!(
            "  - Draft candidate: {} ({}, {}, pending validation)",
            draft
                .expected_snapshot
                .as_deref()
                .unwrap_or("local override"),
            draft.source,
            draft.precision,
        ));
    }
    if let Some(stream) = &report.model_artifacts.expert_stream {
        lines.push(format!(
            "  - Expert paging: {} (mode={}, reason={}, source={})",
            if stream.enabled {
                "selected"
            } else {
                "not selected"
            },
            stream.mode,
            stream.decision_reason,
            stream.source,
        ));
        lines.push(format!(
            "  - Full weights: {} bytes; Auto headroom: {} bytes; physical RAM: {}",
            stream.full_resident_bytes,
            stream.auto_headroom_bytes,
            stream
                .unified_memory_bytes
                .map_or_else(|| "unknown".to_string(), |v| format!("{v} bytes")),
        ));
        if let Some(estimate) = &stream.resident_estimate {
            lines.push(format!(
                "  - Resident baseline estimate: {} bytes with assumed default KV pool {} tokens (KV: {}); not a whole-system fit guarantee",
                estimate.full_resident_footprint_bytes,
                estimate.assumed_kv_pool_tokens,
                estimate.kv_pool_bytes.map_or_else(|| "unknown; fallback floor".to_string(), |v| format!("{v} bytes")),
            ));
        }
        if stream.enabled {
            lines.push("  - Paging trades latency for capacity. This is separate from wired memory; doctor loads no weights.".to_string());
        }
    }
    lines.push(format!(
        "  - AXQuant metadata: {}",
        yes_no(report.model_artifacts.axquant.is_some())
    ));
    if let Some(axquant) = &report.model_artifacts.axquant {
        lines.extend([
            format!(
                "  - AXQuant metadata valid: {}",
                yes_no(axquant.metadata_valid)
            ),
            format!(
                "  - AXQuant lineage valid: {}",
                yes_no(axquant.lineage_valid)
            ),
            format!(
                "  - AXQuant evidence: {}",
                axquant.evidence_kind.as_deref().unwrap_or("unknown")
            ),
            format!(
                "  - AXQuant source: {}@{}",
                axquant.source_model_id.as_deref().unwrap_or("unknown"),
                axquant.source_revision.as_deref().unwrap_or("unknown")
            ),
            format!(
                "  - AXQuant measured BPW: {}",
                axquant
                    .measured_total_bpw
                    .map(|value| format!("{value:.4}"))
                    .unwrap_or_else(|| "unknown".to_string())
            ),
            format!(
                "  - AXQuant precision bits: {}",
                if axquant.precision_bits.is_empty() {
                    "unknown".to_string()
                } else {
                    axquant
                        .precision_bits
                        .iter()
                        .map(u32::to_string)
                        .collect::<Vec<_>>()
                        .join("/")
                }
            ),
            format!(
                "  - AXQuant quantized modules: {} (failed {}, fallback {})",
                axquant.quantized_module_count,
                axquant.failed_module_count,
                axquant.fallback_module_count
            ),
        ]);
    }

    if !report.model_artifacts.selected {
        lines.push(
            "  - Next: pass --mlx-model-artifacts-dir <model-dir> for model-specific checks"
                .to_string(),
        );
    }

    lines.extend([
        String::new(),
        "Host:".to_string(),
        format!(
            "  - Supported MLX runtime host: {}",
            yes_no(report.host.supported_mlx_runtime)
        ),
        format!(
            "  - Unsupported-host override active: {}",
            yes_no(report.host.unsupported_host_override_active)
        ),
        String::new(),
        "Runtime assets:".to_string(),
        format!("  - Status: {}", report.runtime_assets.status.human_label()),
        format!(
            "  - Source: {}",
            report.runtime_assets.source.as_deref().unwrap_or("none")
        ),
        format!(
            "  - Path: {}",
            report.runtime_assets.path.as_deref().unwrap_or("none")
        ),
        format!(
            "  - Issue: {}",
            report.runtime_assets.issue.as_deref().unwrap_or("none")
        ),
        String::new(),
        "Metal toolchain:".to_string(),
        format!(
            "  - metal: {} - {}",
            available_missing(report.metal_toolchain.metal.available),
            tool_version_summary(&report.metal_toolchain.metal)
        ),
        format!(
            "  - metallib: {} - {}",
            available_missing(report.metal_toolchain.metallib.available),
            tool_version_summary(&report.metal_toolchain.metallib)
        ),
        format!(
            "  - metal-ar: {} - {}",
            available_missing(report.metal_toolchain.metal_ar.available),
            tool_version_summary(&report.metal_toolchain.metal_ar)
        ),
        String::new(),
        "Issues:".to_string(),
    ]);

    render_bullets(&mut lines, &report.issues);

    lines.push(String::new());
    lines.push("Model artifact issues:".to_string());
    render_bullets(&mut lines, &report.model_artifacts.issues);

    lines.push(String::new());
    lines.push("Notes:".to_string());
    render_bullets(&mut lines, &report.notes);

    lines.push(String::new());
    lines.push("Performance advice:".to_string());
    render_advice_group(
        &mut lines,
        "Warnings",
        &report.performance_advice,
        DoctorAdviceSeverity::Warning,
    );
    render_advice_group(
        &mut lines,
        "Info",
        &report.performance_advice,
        DoctorAdviceSeverity::Info,
    );

    lines.join("\n")
}

#[cfg(test)]
mod mlx_version_header_tests {
    use super::mlx_version_define;

    #[test]
    fn defines_are_matched_as_whole_tokens_with_the_value_after_the_name() {
        let header = "\
// Version macros; MLX_VERSION_MAJOR etc. are defined below.
#define MLX_VERSION_NUMERIC \\
  (100000 * MLX_VERSION_MAJOR + 1000 * MLX_VERSION_MINOR + MLX_VERSION_PATCH)
#define MLX_VERSION_MAJOR 0 // major
#define MLX_VERSION_MINOR 32
#define MLX_VERSION_PATCH 2
#define MLX_VERSION \"0.32.2\"
";
        assert_eq!(mlx_version_define(header, "MLX_VERSION_MAJOR"), Some(0));
        assert_eq!(mlx_version_define(header, "MLX_VERSION_MINOR"), Some(32));
        assert_eq!(mlx_version_define(header, "MLX_VERSION_PATCH"), Some(2));
        assert_eq!(mlx_version_define(header, "MLX_VERSION_BUILD"), None);
        assert_eq!(
            mlx_version_define("#define MLX_VERSION_MAJOR", "MLX_VERSION_MAJOR"),
            None
        );
    }

    #[test]
    fn pin_header_version_accepts_plain_and_git_pins() {
        assert_eq!(super::mlx_pin_header_version("0.32.2\n"), "0.32.2");
        assert_eq!(
            super::mlx_pin_header_version("git:1a2b3c4d5e6f@0.32.2\n"),
            "0.32.2"
        );
    }
}

#[cfg(test)]
mod expert_stream_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system time should be after epoch")
            .as_nanos();
        std::env::temp_dir().join(format!(
            "ax-engine-doctor-{label}-{}-{nanos}",
            std::process::id()
        ))
    }

    fn stream_manifest(
        required: bool,
        full_gib: u64,
    ) -> ax_engine_mlx::expert_stream::ExpertStreamManifest {
        serde_json::from_value(serde_json::json!({
            "schema_version": "axquant.expert-stream.v1",
            "generated_by": "test", "required": required, "mode": "layer-stack",
            "num_experts": 8, "experts_per_tok": 2,
            "estimated_resident_bytes": 1024,
            "estimated_full_resident_bytes": full_gib * 1024 * 1024 * 1024,
            "estimated_max_layer_expert_bytes": 1024,
            "resident_roles": ["embedding"], "streamed_roles": ["expert"],
            "tensors": []
        }))
        .unwrap()
    }

    #[test]
    fn doctor_auto_reports_the_actual_capacity_decision() {
        use ax_engine_mlx::expert_stream::StreamExpertsMode;
        // Exact boundary is resident. Tiel-sized optional packs page on 64
        // GiB under the current 48 GiB rule; Flash Next stays paged at 128.
        for (full_gib, ram_gib, required, enabled, reason) in [
            (
                16,
                64,
                false,
                false,
                "full_weights_plus_headroom_fits_capacity",
            ),
            (
                22,
                64,
                false,
                true,
                "full_weights_plus_headroom_exceeds_capacity",
            ),
            (
                22,
                128,
                false,
                false,
                "full_weights_plus_headroom_fits_capacity",
            ),
            (
                124,
                128,
                false,
                true,
                "full_weights_plus_headroom_exceeds_capacity",
            ),
            (
                115,
                192,
                false,
                false,
                "full_weights_plus_headroom_fits_capacity",
            ),
            (1, 512, true, true, "required_pack"),
        ] {
            let mut issues = Vec::new();
            let report = doctor_expert_stream_decision(
                stream_manifest(required, full_gib),
                "native_tensor_roles",
                StreamExpertsMode::Auto,
                Some(ram_gib * 1024 * 1024 * 1024),
                &mut issues,
            );
            assert_eq!(report.enabled, enabled, "full={full_gib}, RAM={ram_gib}");
            assert_eq!(report.decision_reason, reason);
            assert_eq!(report.source, "native_tensor_roles");
            assert_eq!(report.cached_layers, 0);
            assert!(issues.is_empty());
        }
    }

    #[test]
    fn doctor_pages_when_host_capacity_is_unknown() {
        use ax_engine_mlx::expert_stream::StreamExpertsMode;
        let mut issues = Vec::new();
        let report = doctor_expert_stream_decision(
            stream_manifest(false, 22),
            "ax_expert_stream.json",
            StreamExpertsMode::Auto,
            None,
            &mut issues,
        );
        // Unknown capacity cannot prove the pack fits, so Auto pages.
        assert!(report.enabled);
        assert_eq!(report.decision_reason, "unknown_host_capacity");
        assert_eq!(report.unified_memory_bytes, None);
        assert!(issues.is_empty());
    }

    #[test]
    fn doctor_preserves_forced_modes_and_required_off_rejection() {
        use ax_engine_mlx::expert_stream::StreamExpertsMode;
        for (mode, required, enabled, reason, rejected) in [
            (
                StreamExpertsMode::Off,
                false,
                false,
                "forced_resident",
                false,
            ),
            (StreamExpertsMode::On, false, true, "forced_paging", false),
            (
                StreamExpertsMode::Off,
                true,
                false,
                "required_pack_rejects_off",
                true,
            ),
        ] {
            let mut issues = Vec::new();
            let report = doctor_expert_stream_decision(
                stream_manifest(required, 22),
                "ax_expert_stream.json",
                mode,
                Some(128 * 1024 * 1024 * 1024),
                &mut issues,
            );
            assert_eq!(report.enabled, enabled);
            assert_eq!(report.decision_reason, reason);
            assert_eq!(!issues.is_empty(), rejected);
        }
    }

    #[test]
    fn doctor_surfaces_expert_stream_contract_fields() {
        let dir = unique_dir("expert-stream");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"qwen3_5_moe_text"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join(ax_engine_mlx::expert_stream::EXPERT_STREAM_MANIFEST_FILE),
            serde_json::json!({
                "schema_version": "axquant.expert-stream.v1",
                "generated_by": "axquant",
                "required": true,
                "mode": "layer-stack",
                "num_experts": 256,
                "experts_per_tok": 8,
                "estimated_resident_bytes": 40_000_000_000_u64,
                "estimated_full_resident_bytes": 800_000_000_000_u64,
                "estimated_max_layer_expert_bytes": 10_000_000_000_u64,
                "resident_roles": ["embedding"],
                "streamed_roles": ["expert"],
                "tensors": [{
                    "name": "model.layers.0.mlp.switch_mlp.gate_proj.weight",
                    "file": "model-00001-of-00080.safetensors",
                    "layer": 0,
                    "proj": "gate_up",
                    "expert_axis": 0,
                    "num_experts": 256,
                    "bits": 2,
                    "group_size": 64
                }]
            })
            .to_string(),
        )
        .unwrap();

        let report = doctor_model_artifacts_report(Some(&dir));
        let stream = report
            .expert_stream
            .expect("expert_stream report must be present");
        assert!(stream.required);
        assert_eq!(stream.resident_bytes, 40_000_000_000);
        assert_eq!(stream.max_layer_bytes, 10_000_000_000);
        assert_eq!(stream.cached_layers, 0);
        let estimate = stream
            .resident_estimate
            .as_ref()
            .expect("baseline estimate");
        assert_eq!(estimate.kv_pool_bytes, None);
        assert_eq!(estimate.assumed_kv_pool_tokens, 16384);
        assert_eq!(
            estimate.full_resident_footprint_bytes,
            stream.full_resident_bytes + stream.full_resident_bytes / 8 + 768 * 1024 * 1024
        );
        // Doctor defaults to Auto, which will stream a required pack. Only
        // `--stream-experts off` is an admission problem.
        assert!(
            report
                .issues
                .iter()
                .all(|issue| !issue.contains("requires SSD expert streaming")),
            "issues: {:?}",
            report.issues
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn doctor_without_manifest_reports_no_expert_stream() {
        let dir = unique_dir("no-expert-stream");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), r#"{"model_type":"qwen3"}"#).unwrap();
        let report = doctor_model_artifacts_report(Some(&dir));
        assert!(report.expert_stream.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
