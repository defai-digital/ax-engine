//! Legacy AXQuant 1.9.0 / MLX-VLM Qwen 3.8 Flash Next weight-layout interpretation.
//!
//! The audited legacy exporter stores raw norm deltas with MLX conv1d axes.
//! Its identity tuple selects `HfNormOnly`; unknown exports remain blocked.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::model::{
    NativeModelManifest, NativeTensorDataType, NativeTensorRole, NativeTensorSpec, WeightSanitize,
};

use super::{ConvertError, SafetensorEntry};

const AXQUANT_MANIFEST_FILE: &str = "axquant_manifest.json";

const EXPECTED_SCHEMA_VERSION: &str = "axquant.artifact.v2";
/// AXQuant envelope that adds `runtime.ax_engine.weight_layout`. AXQuant froze
/// `axquant.artifact.v2` / `axquant.runtime.v1` (AXQ-042), so the declared
/// layout ships under this new pair; both strings are required together.
const DECLARED_LAYOUT_SCHEMA_VERSION: &str = "axquant.artifact.v3";
const DECLARED_LAYOUT_RUNTIME_SCHEMA_VERSION: &str = "axquant.runtime.v2";
/// Runtime schema that pairs with `axquant.artifact.v2`.
const LEGACY_RUNTIME_SCHEMA_VERSION: &str = "axquant.runtime.v1";
const EXPECTED_AXQUANT_VERSION: &str = "1.9.0";
const EXPECTED_QUANTIZER: &str = "axquant";
const EXPECTED_FORMAT: &str = "mlx";
const EXPECTED_ARCHITECTURE: &str = "Qwen4ExpForConditionalGeneration";
const EXPECTED_MODEL_ID: &str = "Qwen/Qwen3.8-Flash-Next";
const EXPECTED_REVISION: &str = "de4b8e4d43b917e7706784d8bb445c9af86a3540";
const EXPECTED_RUNTIME_NAME: &str = "mlx-vlm";
const EXPECTED_MLX_VLM_COMMIT: &str = "6102cb4ad1a5b3cc38d8dc7e6cbe2aca395596cb";
const HF_NORM_ONLY: &str = "hf_norm_only";
/// Declared-layout contract values (`runtime.ax_engine.weight_layout`).
const DECLARED_NORM_WEIGHTS_RAW_DELTA: &str = "raw_delta";
const DECLARED_CONV1D_AXES_MLX: &str = "mlx";

/// Runtime blocker recorded when the on-disk weight layout could not be
/// interpreted from `axquant_manifest.json` (missing file or unrecognized
/// exporter tuple).
pub(crate) const QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER: &str = "qwen4_exp_weight_layout_unknown";

pub(super) fn read_source_weight_map(model_dir: &Path) -> Option<BTreeMap<String, PathBuf>> {
    #[derive(serde::Deserialize)]
    struct Index {
        weight_map: BTreeMap<String, PathBuf>,
    }
    let data = std::fs::read(model_dir.join("model.safetensors.index.json")).ok()?;
    serde_json::from_slice::<Index>(&data)
        .ok()
        .map(|index| index.weight_map)
}

/// The Flash Next loader resolves these sidecars by name from the source files.
/// They stay out of the role manifest. Unknown entries still count as dropped.
pub(super) fn is_implicit_quantization_sidecar(
    entry: &SafetensorEntry,
    weights: &BTreeMap<&str, &NativeTensorSpec>,
    index: Option<&BTreeMap<String, PathBuf>>,
) -> bool {
    let Some((base, field @ ("scales" | "biases"))) = entry.name.rsplit_once('.') else {
        return false;
    };
    let Some(weight) = weights
        .get(base)
        .filter(|weight| weight.source_quantized && weight.dtype == NativeTensorDataType::U32)
    else {
        return false;
    };
    let Some(quant) = &weight.quantization else {
        return false;
    };
    let indexed_file = |name: &str| index.and_then(|map| map.get(name)).unwrap_or(&weight.file);
    if indexed_file(&weight.name) != &weight.file || indexed_file(&entry.name) != &entry.file {
        return false;
    }
    let valid_layout = match (quant.mode.as_str(), quant.bits, quant.group_size) {
        ("mxfp4", 4, 32) | ("mxfp8", 8, 32) => field == "scales" && entry.dtype == "U8",
        ("affine", 2 | 4 | 6 | 8, 32 | 64) => {
            matches!(entry.dtype.as_str(), "F16" | "BF16" | "F32")
        }
        _ => false,
    };
    let (Some((&packed_columns, weight_rows)), Some((&groups, sidecar_rows))) =
        (weight.shape.split_last(), entry.shape.split_last())
    else {
        return false;
    };
    let Some(packed_bits) = packed_columns.checked_mul(32) else {
        return false;
    };
    let bits_per_group = u64::from(quant.bits) * u64::from(quant.group_size);
    valid_layout
        && packed_bits > 0
        && !weight_rows.is_empty()
        && !weight_rows.contains(&0)
        && weight_rows == sidecar_rows
        && groups.checked_mul(bits_per_group) == Some(packed_bits)
}

fn has_unknown_layout_blocker(manifest: &NativeModelManifest) -> bool {
    manifest
        .runtime_status
        .blockers
        .iter()
        .any(|blocker| blocker == QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ExpertLayout {
    Affine(u32, u32),
    Mxfp4,
    Mxfp8,
}

fn protected_projections_match(
    manifest: &NativeModelManifest,
    expert_layout: ExpertLayout,
    allow_qwen4_bf16_floors: bool,
) -> bool {
    manifest.tensors.iter().all(|tensor| {
        let Some(quant) = &tensor.quantization else {
            return expert_layout != ExpertLayout::Mxfp8
                || (allow_qwen4_bf16_floors
                    && !tensor.source_quantized
                    && tensor.dtype == NativeTensorDataType::Bf16)
                || !matches!(
                    tensor.role,
                    NativeTensorRole::LmHead
                        | NativeTensorRole::TokenEmbedding
                        | NativeTensorRole::NgramEmbedding
                        | NativeTensorRole::FfnGateInp
                        | NativeTensorRole::FfnSharedExpertGateInp
                );
        };
        match expert_layout {
            ExpertLayout::Affine(bits, group) => {
                quant.mode == "affine"
                    && match (bits, group) {
                        (2, 32) => matches!((quant.bits, quant.group_size), (2 | 4 | 8, 32)),
                        (4, 64) => matches!((quant.bits, quant.group_size), (4 | 8, 32 | 64)),
                        (6, 64) => matches!((quant.bits, quant.group_size), (6, 64) | (8, 32 | 64)),
                        _ => false,
                    }
            }
            ExpertLayout::Mxfp4 => {
                // AXQuant 3.x (AXQ-070) stores 8-bit protection floors as
                // MXFP8/group32 instead of affine 8-bit; both are admitted.
                let mxfp8 = quant.mode == "mxfp8"
                    && (quant.bits, quant.group_size) == (8, 32)
                    && tensor.dtype == NativeTensorDataType::U32;
                let protected8 =
                    mxfp8 || quant.mode == "affine" && (quant.bits, quant.group_size) == (8, 32);
                if tensor.role == NativeTensorRole::LmHead {
                    // The pinned MXFP4 export protects its output head at 8/64.
                    mxfp8
                        || quant.mode == "affine"
                            && quant.bits == 8
                            && matches!(quant.group_size, 32 | 64)
                } else if matches!(
                    tensor.role,
                    NativeTensorRole::TokenEmbedding
                        | NativeTensorRole::NgramEmbedding
                        | NativeTensorRole::FfnGateInp
                        | NativeTensorRole::FfnSharedExpertGateInp
                ) {
                    protected8
                } else {
                    protected8
                        || (quant.mode == "mxfp4" && (quant.bits, quant.group_size) == (4, 32))
                }
            }
            ExpertLayout::Mxfp8 => {
                quant.mode == "mxfp8"
                    && (quant.bits, quant.group_size) == (8, 32)
                    && tensor.dtype == NativeTensorDataType::U32
            }
        }
    })
}

/// Inspect uniform expert layouts while preserving mode in the identity.
/// Protected non-expert tensors are checked against that complete layout.
fn inspect_expert_layout(manifest: &NativeModelManifest) -> Result<Option<ExpertLayout>, String> {
    let mut expert_layout = None;
    for tensor in &manifest.tensors {
        if let Some(quantization) = &tensor.quantization {
            if !matches!(quantization.mode.as_str(), "affine" | "mxfp4" | "mxfp8") {
                return Err(format!(
                    "qwen4_exp rejects quantization mode {} on tensor {}",
                    quantization.mode, tensor.name
                ));
            }
            if tensor.role.is_routed_expert_projection() {
                let layout = match (
                    quantization.mode.as_str(),
                    quantization.bits,
                    quantization.group_size,
                ) {
                    ("affine", bits, group) if matches!((bits, group), (2, 32) | (4 | 6, 64)) => {
                        ExpertLayout::Affine(bits, group)
                    }
                    ("mxfp4", 4, 32) => ExpertLayout::Mxfp4,
                    ("mxfp8", 8, 32) => ExpertLayout::Mxfp8,
                    _ => {
                        return Err(format!(
                            "qwen4_exp expert tensor {} has unsupported quantization layout {:?}",
                            tensor.name, quantization
                        ));
                    }
                };
                if expert_layout.is_some_and(|expected| expected != layout) {
                    return Err(format!(
                        "qwen4_exp mixed expert layouts are rejected (saw {expert_layout:?} and {layout:?})"
                    ));
                }
                expert_layout = Some(layout);
            }
        } else if tensor.role.is_routed_expert_projection() {
            return Err(format!(
                "qwen4_exp expert tensor {} must be quantized",
                tensor.name
            ));
        }
    }
    Ok(expert_layout)
}

/// Reuse the expert/protected-projection format checks without granting
/// Flash Next product admission or selecting its MTP verifier.
pub(super) fn validate_qwen4_moe_projections(manifest: &NativeModelManifest) -> Result<(), String> {
    let layout = inspect_expert_layout(manifest)?;
    if !matches!(
        layout,
        Some(ExpertLayout::Mxfp4 | ExpertLayout::Mxfp8 | ExpertLayout::Affine(6, 64))
    ) || !layout.is_some_and(|layout| protected_projections_match(manifest, layout, true))
    {
        return Err("Qwen4 requires uniform AXQ MXFP4, MXFP8 or affine6/group64 experts and matching protection floors".into());
    }
    validate_conv_tensors(manifest).map_err(|e| e.to_string())
}

fn layout_apply_matches(model_dir: &Path, manifest: &NativeModelManifest) -> bool {
    let mut checked = manifest.clone();
    apply(model_dir, &mut checked).is_ok()
        && checked.runtime_status.blockers == manifest.runtime_status.blockers
        && checked.weight_sanitize == manifest.weight_sanitize
}

/// Legacy layout classification helper; the native manifest validator first
/// enforces the current MX-only product policy. MXFP4 experimental status is
/// tracked by the certification record (Candidate, gates open), not by a load
/// gate. Historical affine classification is not current product admission;
/// unknown exporters stay rejected.
pub(crate) fn experimental_runtime_admission(
    model_dir: &Path,
    manifest: &NativeModelManifest,
    enabled: bool,
) -> bool {
    if manifest.model_family != "qwen4_exp"
        || has_unknown_layout_blocker(manifest)
        || manifest
            .runtime_status
            .blockers
            .iter()
            .any(|blocker| blocker != "qwen4_exp_native_trunk_not_implemented")
        || manifest.weight_sanitize != WeightSanitize::HfNormOnly
    {
        return false;
    }
    let Ok(Some(expert_layout)) = inspect_expert_layout(manifest) else {
        return false;
    };
    if !protected_projections_match(manifest, expert_layout, false) {
        return false;
    }
    if !layout_apply_matches(model_dir, manifest) {
        return false;
    }
    match expert_layout {
        ExpertLayout::Affine(4 | 6, 64) | ExpertLayout::Mxfp4 => true,
        ExpertLayout::Mxfp8 => enabled && model_dir.join("mtp.safetensors").is_file(),
        ExpertLayout::Affine(2, 32) => enabled,
        _ => false,
    }
}

/// Classify the existing audited MXFP4 envelope without admitting a new format.
/// The caller owns complete native-manifest validation and runtime opt-in.
pub(crate) fn audited_mxfp4_runtime_format(
    model_dir: &Path,
    manifest: &NativeModelManifest,
) -> bool {
    manifest.tensor_format == crate::model::NativeTensorFormat::Safetensors
        && matches!(
            inspect_expert_layout(manifest),
            Ok(Some(ExpertLayout::Mxfp4))
        )
        && experimental_runtime_admission(model_dir, manifest, true)
}

pub(crate) fn audited_mxfp8_runtime_format(
    model_dir: &Path,
    manifest: &NativeModelManifest,
) -> bool {
    manifest.tensor_format == crate::model::NativeTensorFormat::Safetensors
        && matches!(
            inspect_expert_layout(manifest),
            Ok(Some(ExpertLayout::Mxfp8))
        )
        && experimental_runtime_admission(model_dir, manifest, true)
}

/// Layout integrity checks for Flash Next. The native validator separately
/// enforces the format scope (MXFP4 MTP and affine 6-bit/group64 MTP,
/// ADR-050); affine classification here cannot widen it. MXFP4 remains
/// Candidate. Mixed layouts and
/// protected-projection mismatches are errors, not silent admission failures.
pub(crate) fn validate_qwen4_exp_runtime_formats(
    model_dir: &Path,
    manifest: &NativeModelManifest,
    experimental: bool,
) -> Result<(), String> {
    if manifest.model_family != "qwen4_exp" || has_unknown_layout_blocker(manifest) {
        return Ok(());
    }
    if manifest.weight_sanitize != WeightSanitize::HfNormOnly {
        return Ok(());
    }
    let expert_layout = inspect_expert_layout(manifest)?;
    let Some(expert_layout) = expert_layout else {
        return Ok(());
    };
    if !protected_projections_match(manifest, expert_layout, false) {
        return Err(format!(
            "qwen4_exp protected-projection layout does not match expert format {expert_layout:?}"
        ));
    }
    if expert_layout == ExpertLayout::Affine(2, 32) && !experimental {
        return Err(
            "qwen4_exp 2-bit/group32 is not a product format (set AX_ENGINE_FLASH_NEXT_EXPERIMENTAL=1; \
AX_ENGINE_2BIT_EXPERIMENTAL=1 is also required)"
                .to_string(),
        );
    }
    if expert_layout == ExpertLayout::Mxfp8 {
        if !experimental {
            return Err(
                "Flash Next MXFP8 functional preview requires AX_ENGINE_FLASH_NEXT_EXPERIMENTAL=1"
                    .into(),
            );
        }
        if !model_dir.join("mtp.safetensors").is_file() {
            return Err("Flash Next MXFP8 requires the published MTP sidecar".into());
        }
    }
    if !layout_apply_matches(model_dir, manifest) {
        return Err(
            "qwen4_exp audited exporter identity or convolution layout check failed".to_string(),
        );
    }
    Ok(())
}

/// Interpret a freshly-converted `qwen4_exp` manifest's weight layout from
/// `axquant_manifest.json` in `model_dir`, when present.
///
/// The audited legacy tuple sets `weight_sanitize=hf_norm_only` and leaves
/// `ready=true`. Unrecognized or missing exporters append
/// `qwen4_exp_weight_layout_unknown` and clear readiness.
pub(super) fn apply(
    model_dir: &Path,
    manifest: &mut NativeModelManifest,
) -> Result<(), ConvertError> {
    if manifest.model_family != "qwen4_exp" {
        return Ok(());
    }
    let manifest_path = model_dir.join(AXQUANT_MANIFEST_FILE);
    let bytes = match std::fs::read(&manifest_path) {
        Ok(bytes) => bytes,
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
            push_layout_unknown(manifest);
            return Ok(());
        }
        Err(source) => {
            return Err(ConvertError::ReadFile {
                path: manifest_path,
                source,
            });
        }
    };

    let value: serde_json::Value =
        serde_json::from_slice(&bytes).map_err(|source| ConvertError::ParseJson {
            path: manifest_path.clone(),
            source,
        })?;

    if !matches_audited_legacy_tuple(&value) {
        if matches_declared_layout(&value) {
            validate_optional_sanitize_field(value.get("weight_sanitize"), "weight_sanitize")?;
            validate_conv_tensors(manifest)?;
            manifest.weight_sanitize = WeightSanitize::HfNormOnly;
            let source = format!(
                "{}@{}",
                json_str(&value, &["source_model", "model_id"]).unwrap_or("unknown"),
                json_str(&value, &["source_model", "revision"]).unwrap_or("unknown")
            );
            manifest.runtime_status.notes.push(format!(
                "AX interpreted axquant_manifest.json through its declared weight layout \
(runtime.ax_engine.weight_layout: norm_weights={DECLARED_NORM_WEIGHTS_RAW_DELTA}, \
conv1d_axes={DECLARED_CONV1D_AXES_MLX}; weight_sanitize=hf_norm_only) for source {source}. The \
declaration is the exporter's claim; numerical parity is a separate qualification."
            ));
            return Ok(());
        }
        push_layout_unknown(manifest);
        return Ok(());
    }

    validate_optional_mlx_vlm_commit(&value)?;
    validate_optional_sanitize_field(value.get("weight_sanitize"), "weight_sanitize")?;
    validate_optional_sanitize_field(
        value
            .get("runtime")
            .and_then(|runtime| runtime.get("ax_engine"))
            .and_then(|ax_engine| ax_engine.get("weight_sanitize")),
        "runtime.ax_engine.weight_sanitize",
    )?;

    validate_conv_tensors(manifest)?;

    manifest.weight_sanitize = WeightSanitize::HfNormOnly;
    manifest.runtime_status.notes.push(format!(
        "AX interpreted axquant_manifest.json as the audited AXQuant {EXPECTED_AXQUANT_VERSION} \
legacy export from {EXPECTED_RUNTIME_NAME} (source {EXPECTED_MODEL_ID}@{EXPECTED_REVISION}): \
weights are raw norm deltas (weight_sanitize=hf_norm_only) with conv1d already in MLX axis \
order. This is a legacy interpretation exception for one audited exporter, not proof the \
layout is correct."
    ));

    Ok(())
}

fn push_layout_unknown(manifest: &mut NativeModelManifest) {
    manifest.runtime_status.ready = false;
    manifest
        .runtime_status
        .blockers
        .push(QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER.to_string());
    manifest.runtime_status.notes.push(format!(
        "qwen4_exp weight layout could not be determined from {AXQUANT_MANIFEST_FILE} (missing, \
or an unrecognized exporter without a {DECLARED_LAYOUT_SCHEMA_VERSION} \
runtime.ax_engine.weight_layout declaration); set an explicit weight_sanitize in the native model manifest \
(e.g. hf_norm_only or hf_to_mlx) before this checkpoint can load."
    ));
}

fn contract_error(message: String) -> ConvertError {
    ConvertError::InvalidModelContract {
        model_type: "qwen4_exp".to_string(),
        message,
    }
}

fn json_str<'a>(value: &'a serde_json::Value, path: &[&str]) -> Option<&'a str> {
    let mut current = value;
    for key in path {
        current = current.get(key)?;
    }
    current.as_str()
}

fn json_bool(value: &serde_json::Value, path: &[&str]) -> Option<bool> {
    let mut current = value;
    for key in path {
        current = current.get(key)?;
    }
    current.as_bool()
}

/// Matches the audited legacy `mlx-vlm` AXQuant export tuple exactly. All
/// listed fields are required; a missing or differing field means this is
/// not the audited exporter, not an error.
fn matches_audited_legacy_tuple(value: &serde_json::Value) -> bool {
    json_str(value, &["schema_version"]) == Some(EXPECTED_SCHEMA_VERSION)
        && json_str(value, &["axquant_version"]) == Some(EXPECTED_AXQUANT_VERSION)
        && json_str(value, &["quantizer"]) == Some(EXPECTED_QUANTIZER)
        && json_str(value, &["format"]) == Some(EXPECTED_FORMAT)
        && json_str(value, &["source_model", "architecture"]) == Some(EXPECTED_ARCHITECTURE)
        && json_str(value, &["source_model", "model_id"]) == Some(EXPECTED_MODEL_ID)
        && json_str(value, &["source_model", "revision"]) == Some(EXPECTED_REVISION)
        && json_str(value, &["runtime", "primary_runtime", "name"]) == Some(EXPECTED_RUNTIME_NAME)
        && json_bool(
            value,
            &["runtime", "primary_runtime", "standard_mlx_weights"],
        ) == Some(true)
}

/// Exporter-declared layout contract, independent of the source checkpoint.
///
/// The audited legacy tuple pins one checkpoint (model id and revision), so a
/// new checkpoint of the same `qwen4_exp` architecture (for example a Qwen 4
/// release) could never load. An exporter may instead declare the layout the
/// legacy tuple implies: raw norm deltas, conv1d in MLX axis order, and
/// `weight_sanitize=hf_norm_only`. Everything in the declaration is required;
/// the conv-axis shape checks and the dedicated `qwen4_exp` validator still run.
///
/// Accepted envelopes: `axquant.artifact.v3` with `runtime.schema_version`
/// `axquant.runtime.v2` (what AXQuant writes), and the earlier
/// `axquant.artifact.v2` form with `axquant.runtime.v1` that some local packs
/// carry. Each artifact version pairs with exactly one runtime version, the
/// same pairs `ax-engine-bench doctor` accepts.
fn matches_declared_layout(value: &serde_json::Value) -> bool {
    declared_layout_envelope(value)
        && json_str(value, &["quantizer"]) == Some(EXPECTED_QUANTIZER)
        && json_str(value, &["format"]) == Some(EXPECTED_FORMAT)
        && json_str(value, &["runtime", "ax_engine", "weight_sanitize"]) == Some(HF_NORM_ONLY)
        && json_str(
            value,
            &["runtime", "ax_engine", "weight_layout", "norm_weights"],
        ) == Some(DECLARED_NORM_WEIGHTS_RAW_DELTA)
        && json_str(
            value,
            &["runtime", "ax_engine", "weight_layout", "conv1d_axes"],
        ) == Some(DECLARED_CONV1D_AXES_MLX)
}

fn declared_layout_envelope(value: &serde_json::Value) -> bool {
    let runtime = json_str(value, &["runtime", "schema_version"]);
    match json_str(value, &["schema_version"]) {
        Some(EXPECTED_SCHEMA_VERSION) => runtime == Some(LEGACY_RUNTIME_SCHEMA_VERSION),
        Some(DECLARED_LAYOUT_SCHEMA_VERSION) => {
            runtime == Some(DECLARED_LAYOUT_RUNTIME_SCHEMA_VERSION)
        }
        _ => false,
    }
}

/// How a Flash Next norm gain is stored on disk.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen4ExpNormGainForm {
    /// Stored weight is `effective gain - 1`. The loader adds 1 once, in fp32.
    Delta,
    /// Stored weight is already the effective gain.
    Folded,
}

/// Norm contract parsed from pack metadata. Convolution is optional:
/// `Some(true)` swaps HF conv1d axes to MLX, `Some(false)` means the axes
/// are already MLX, and `None` does not speak about convolution.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen4ExpNormClaim {
    pub gains: Qwen4ExpNormGainForm,
    pub swap_conv: Option<bool>,
}

/// Identity match from `axquant_manifest.json`, with the label used when
/// that claim contradicts another field.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Qwen4ExpAxquantNormClaim {
    pub claim: Qwen4ExpNormClaim,
    pub source: &'static str,
}

/// Parsed norm claim for the audited AXQuant 1.9.0 exporter, or for the
/// declared raw-delta MLX layout when the checkpoint tuple does not match.
///
/// `None` means this document is not one of those identities. Partial
/// explicit fields stay with the loader. This is the only copy of the
/// exporter tuple and its JSON readers.
pub fn qwen4_exp_axquant_norm_claim(value: &serde_json::Value) -> Option<Qwen4ExpAxquantNormClaim> {
    let source = if matches_audited_legacy_tuple(value) {
        "the audited AXQuant exporter identity"
    } else if matches_declared_layout(value) {
        "the declared AXQuant weight layout"
    } else {
        return None;
    };
    Some(Qwen4ExpAxquantNormClaim {
        claim: Qwen4ExpNormClaim {
            gains: Qwen4ExpNormGainForm::Delta,
            swap_conv: Some(false),
        },
        source,
    })
}

fn validate_optional_mlx_vlm_commit(value: &serde_json::Value) -> Result<(), ConvertError> {
    let Some(commit) = value
        .get("software_versions")
        .and_then(|v| v.get("mlx_vlm_commit"))
    else {
        return Ok(());
    };
    match commit.as_str() {
        Some(EXPECTED_MLX_VLM_COMMIT) => Ok(()),
        _ => Err(contract_error(format!(
            "axquant_manifest.json software_versions.mlx_vlm_commit must be \
\"{EXPECTED_MLX_VLM_COMMIT}\" when present, got {commit}"
        ))),
    }
}

fn validate_optional_sanitize_field(
    value: Option<&serde_json::Value>,
    field_label: &str,
) -> Result<(), ConvertError> {
    let Some(value) = value else {
        return Ok(());
    };
    match value.as_str() {
        Some(HF_NORM_ONLY) => Ok(()),
        _ => Err(contract_error(format!(
            "axquant_manifest.json {field_label} must be the string \"{HF_NORM_ONLY}\" when \
present, got {value}"
        ))),
    }
}

/// Prevent the exporter/manifest admitting contradictory conv1d axes: every
/// mapped GDN / PLE conv1d tensor must be an unquantized, dense floating
/// rank-3 tensor shaped `[channels, kernel, 1]` (MLX axis order), and a conv
/// tensor must be present whenever the manifest's own config says the
/// feature is enabled. Full per-layer shape/count checks remain the job of
/// the dedicated `qwen4_exp` model validator; this only rejects manifests
/// that are already self-contradictory before that validator ever runs.
fn validate_conv_tensors(manifest: &NativeModelManifest) -> Result<(), ConvertError> {
    let mut found_gdn_conv = false;
    let mut found_ple_conv = false;

    for tensor in &manifest.tensors {
        match tensor.role {
            NativeTensorRole::LinearAttentionConv1d => {
                found_gdn_conv = true;
                let kernel = manifest.linear_attention.conv_kernel_dim.ok_or_else(|| {
                    contract_error(format!(
                        "tensor {} has role linear_attention_conv1d but \
linear_attention.conv_kernel_dim is not configured",
                        tensor.name
                    ))
                })?;
                validate_mlx_conv_tensor(tensor, u64::from(kernel), "linear_attention_conv1d")?;
            }
            NativeTensorRole::Qwen4ExpPleConv1d => {
                found_ple_conv = true;
                let kernel = manifest.qwen4_exp.ple_conv_kernel_size.ok_or_else(|| {
                    contract_error(format!(
                        "tensor {} has role qwen4_exp_ple_conv1d but \
qwen4_exp.ple_conv_kernel_size is not configured",
                        tensor.name
                    ))
                })?;
                validate_mlx_conv_tensor(tensor, u64::from(kernel), "qwen4_exp_ple_conv1d")?;
            }
            _ => {}
        }
    }

    if manifest
        .layer_types
        .iter()
        .any(|kind| kind == "linear_attention")
        && !found_gdn_conv
    {
        return Err(contract_error(
            "layer_types includes linear_attention but no linear_attention_conv1d tensor is \
mapped"
                .to_string(),
        ));
    }
    if !manifest.qwen4_exp.ple_layer_ids.is_empty() && !found_ple_conv {
        return Err(contract_error(
            "qwen4_exp.ple_layer_ids is nonempty but no qwen4_exp_ple_conv1d tensor is mapped"
                .to_string(),
        ));
    }

    Ok(())
}

fn validate_mlx_conv_tensor(
    tensor: &NativeTensorSpec,
    kernel: u64,
    label: &str,
) -> Result<(), ConvertError> {
    let is_quantized = tensor.source_quantized
        || tensor.quantization.is_some()
        || tensor.quantized_source.is_some();
    if is_quantized {
        return Err(contract_error(format!(
            "{label} tensor {} must be unquantized, but the manifest marks it quantized",
            tensor.name
        )));
    }
    if !matches!(
        tensor.dtype,
        NativeTensorDataType::F16 | NativeTensorDataType::Bf16 | NativeTensorDataType::F32
    ) {
        return Err(contract_error(format!(
            "{label} tensor {} must be a dense floating tensor, got dtype {:?}",
            tensor.name, tensor.dtype
        )));
    }
    if tensor.shape.len() != 3 {
        return Err(contract_error(format!(
            "{label} tensor {} must be rank 3, got shape {:?}",
            tensor.name, tensor.shape
        )));
    }
    let channels = tensor.shape[0];
    if channels == 0 {
        return Err(contract_error(format!(
            "{label} tensor {} must have a positive channel count, got shape {:?}",
            tensor.name, tensor.shape
        )));
    }
    let expected = [channels, kernel, 1];
    if tensor.shape != expected {
        return Err(contract_error(format!(
            "{label} tensor {} must have MLX conv1d axes [channels, kernel, 1] = {:?}, got {:?}",
            tensor.name, expected, tensor.shape
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use std::path::PathBuf;

    use crate::model::{
        NativeLinearAttentionConfig, NativeQwen4ExpConfig, NativeRuntimeStatus, NativeTensorFormat,
        NativeTensorQuantization,
    };

    use super::*;

    fn conv_tensor(
        name: &str,
        role: NativeTensorRole,
        shape: Vec<u64>,
        dtype: NativeTensorDataType,
        quantized: bool,
    ) -> NativeTensorSpec {
        NativeTensorSpec {
            name: name.to_string(),
            role,
            layer_index: Some(0),
            dtype,
            source_tensor_type: None,
            source_quantized: false,
            quantization: quantized.then(NativeTensorQuantization::default),
            quantized_source: None,
            shape,
            file: PathBuf::from("model.safetensors"),
            offset_bytes: 0,
            length_bytes: 64,
        }
    }

    fn gdn_conv() -> NativeTensorSpec {
        conv_tensor(
            "layers.0.linear_attn.conv1d.weight",
            NativeTensorRole::LinearAttentionConv1d,
            vec![8, 4, 1],
            NativeTensorDataType::Bf16,
            false,
        )
    }

    fn ple_conv() -> NativeTensorSpec {
        conv_tensor(
            "layers.0.ple.conv1d.weight",
            NativeTensorRole::Qwen4ExpPleConv1d,
            vec![8, 3, 1],
            NativeTensorDataType::Bf16,
            false,
        )
    }

    /// One canonical `qwen4_exp` manifest matching the audited legacy tuple's
    /// GDN + PLE conv contract; tests clone and mutate from here rather than
    /// repeating the full initializer.
    fn base_manifest() -> NativeModelManifest {
        NativeModelManifest {
            schema_version: "ax.native_model.v1".to_string(),
            model_family: "qwen4_exp".to_string(),
            tensor_format: NativeTensorFormat::Safetensors,
            source_quantization: None,
            runtime_status: NativeRuntimeStatus {
                ready: true,
                blockers: Vec::new(),
                notes: Vec::new(),
            },
            layer_count: 1,
            hidden_size: 8,
            intermediate_size: 0,
            attention_head_count: 2,
            attention_head_dim: 4,
            kv_head_count: 1,
            vocab_size: 32,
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
            attn_output_gate: true,
            partial_rotary_factor: None,
            rms_norm_eps: None,
            attention_value_from_key_layers: Vec::new(),
            attention_v_norm_no_scale_layers: Vec::new(),
            global_head_dim: None,
            global_kv_head_count: None,
            sliding_window_size: None,
            layer_types: vec!["linear_attention".to_string()],
            kv_shared_source_layers: Default::default(),
            final_logit_softcapping: None,
            final_logits_scale: None,
            attention_scale_multiplier: None,
            post_norm_eps: None,
            hidden_states_scale: None,
            moe_norm_topk_prob: false,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: None,
            linear_attention: NativeLinearAttentionConfig {
                conv_kernel_dim: Some(4),
                ..Default::default()
            },
            mla_attention: Default::default(),
            moe: Default::default(),
            glm_router: Default::default(),
            deepseek_v4: Default::default(),
            qwen4_exp: NativeQwen4ExpConfig {
                ple_layer_ids: vec![0],
                ple_conv_kernel_size: Some(3),
                ..Default::default()
            },
            unlimited_ocr2: None,
            weight_sanitize: WeightSanitize::None,
            think_start_token_id: None,
            think_end_token_id: None,
            diffusion: Default::default(),
            dropped_tensors: Default::default(),
            kv_cache_quantization: None,
            tensors: vec![gdn_conv(), ple_conv()],
        }
    }

    fn audited_legacy_json() -> serde_json::Value {
        serde_json::json!({
            "schema_version": EXPECTED_SCHEMA_VERSION,
            "axquant_version": EXPECTED_AXQUANT_VERSION,
            "quantizer": EXPECTED_QUANTIZER,
            "format": EXPECTED_FORMAT,
            "source_model": {
                "architecture": EXPECTED_ARCHITECTURE,
                "model_id": EXPECTED_MODEL_ID,
                "revision": EXPECTED_REVISION,
            },
            "runtime": {
                "primary_runtime": {
                    "name": EXPECTED_RUNTIME_NAME,
                    "standard_mlx_weights": true,
                },
            },
        })
    }

    fn declared_layout_json(model_id: &str) -> serde_json::Value {
        serde_json::json!({
            "schema_version": EXPECTED_SCHEMA_VERSION,
            "axquant_version": "2.0.0",
            "quantizer": EXPECTED_QUANTIZER,
            "format": EXPECTED_FORMAT,
            "source_model": {
                "architecture": EXPECTED_ARCHITECTURE,
                "model_id": model_id,
                "revision": "0000000000000000000000000000000000000000",
            },
            "runtime": {
                "schema_version": LEGACY_RUNTIME_SCHEMA_VERSION,
                "ax_engine": {
                    "weight_sanitize": HF_NORM_ONLY,
                    "weight_layout": {
                        "norm_weights": DECLARED_NORM_WEIGHTS_RAW_DELTA,
                        "conv1d_axes": DECLARED_CONV1D_AXES_MLX,
                    },
                },
            },
        })
    }

    #[test]
    fn axquant_norm_claim_reads_the_audited_tuple_once() {
        let audited = qwen4_exp_axquant_norm_claim(&audited_legacy_json()).expect("audited tuple");
        assert_eq!(audited.claim.gains, Qwen4ExpNormGainForm::Delta);
        assert_eq!(audited.claim.swap_conv, Some(false));
        assert_eq!(audited.source, "the audited AXQuant exporter identity");
        let declared =
            qwen4_exp_axquant_norm_claim(&declared_layout_json("Qwen/Qwen4-Next-Preview"))
                .expect("declared layout");
        assert_eq!(declared.claim, audited.claim);
        assert_eq!(declared.source, "the declared AXQuant weight layout");
        assert!(qwen4_exp_axquant_norm_claim(&serde_json::json!({})).is_none());
    }

    #[test]
    fn declared_layout_admits_a_new_checkpoint_of_the_same_architecture() {
        let dir = temp_model_dir("declared-layout");
        write_axquant_manifest(&dir, &declared_layout_json("Qwen/Qwen4-Next-Preview"));
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        assert_eq!(manifest.weight_sanitize, WeightSanitize::HfNormOnly);
        assert!(!has_unknown_layout_blocker(&manifest));
        assert!(
            manifest
                .runtime_status
                .notes
                .iter()
                .any(|note| note.contains("Qwen/Qwen4-Next-Preview"))
        );
        // Re-running the interpretation is stable, so runtime admission agrees.
        assert!(layout_apply_matches(&dir, &manifest));
        manifest.tensors.push(conv_tensor(
            "expert",
            NativeTensorRole::FfnGateExps,
            vec![4, 8, 1],
            NativeTensorDataType::U32,
            true,
        ));
        assert!(experimental_runtime_admission(&dir, &manifest, false));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Readiness fixture on the real pinned Flash Next exporter manifest, when
    /// `AX_ENGINE_FLASH_NEXT_PACK_DIR` points at the pack (skipped otherwise).
    /// The pin matches the audited tuple; a renamed checkpoint of the same
    /// architecture fails closed until its exporter declares the layout, and
    /// loads once it does.
    #[test]
    fn pinned_flash_next_manifest_readiness_under_a_new_checkpoint_id() {
        let Some(pack) = std::env::var_os("AX_ENGINE_FLASH_NEXT_PACK_DIR") else {
            return;
        };
        let path = std::path::Path::new(&pack).join("axquant_manifest.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let pinned: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(matches_audited_legacy_tuple(&pinned));

        let mut renamed = pinned.clone();
        renamed["source_model"]["model_id"] = serde_json::json!("Qwen/Qwen4-Preview");
        renamed["source_model"]["revision"] = serde_json::json!("0000000000000000");
        assert!(!matches_audited_legacy_tuple(&renamed));
        assert!(
            !matches_declared_layout(&renamed),
            "no declaration: fail closed"
        );

        renamed["runtime"]["ax_engine"]["weight_sanitize"] = serde_json::json!(HF_NORM_ONLY);
        renamed["runtime"]["ax_engine"]["weight_layout"] = serde_json::json!({
            "norm_weights": DECLARED_NORM_WEIGHTS_RAW_DELTA,
            "conv1d_axes": DECLARED_CONV1D_AXES_MLX,
        });
        assert!(matches_declared_layout(&renamed));
    }

    #[test]
    fn declared_layout_requires_every_declared_field() {
        for path in [
            vec!["runtime", "ax_engine", "weight_sanitize"],
            vec!["runtime", "ax_engine", "weight_layout", "norm_weights"],
            vec!["runtime", "ax_engine", "weight_layout", "conv1d_axes"],
            vec!["schema_version"],
            vec!["quantizer"],
            vec!["format"],
        ] {
            let dir = temp_model_dir("declared-layout-missing");
            let mut value = declared_layout_json("Qwen/Qwen4-Next-Preview");
            let mut cursor = &mut value;
            for key in &path[..path.len() - 1] {
                cursor = cursor.get_mut(*key).unwrap();
            }
            cursor[path[path.len() - 1]] = "something-else".into();
            write_axquant_manifest(&dir, &value);
            let mut manifest = base_manifest();
            apply(&dir, &mut manifest).unwrap();
            assert!(has_unknown_layout_blocker(&manifest), "{path:?}");
            assert_eq!(manifest.weight_sanitize, WeightSanitize::None, "{path:?}");
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    fn declared_layout_v3_json(model_id: &str) -> serde_json::Value {
        let mut value = declared_layout_json(model_id);
        value["schema_version"] = DECLARED_LAYOUT_SCHEMA_VERSION.into();
        value["axquant_version"] = "2.4.0".into();
        value["runtime"]["schema_version"] = DECLARED_LAYOUT_RUNTIME_SCHEMA_VERSION.into();
        value
    }

    #[test]
    fn declared_layout_admits_the_axquant_artifact_v3_envelope() {
        let dir = temp_model_dir("declared-layout-v3");
        write_axquant_manifest(&dir, &declared_layout_v3_json("Qwen/Qwen3.8-Flash-Next"));
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        assert_eq!(manifest.weight_sanitize, WeightSanitize::HfNormOnly);
        assert!(!has_unknown_layout_blocker(&manifest));
        assert!(layout_apply_matches(&dir, &manifest));
        let claim = qwen4_exp_axquant_norm_claim(&declared_layout_v3_json("Qwen/Qwen4"))
            .expect("v3 declared layout");
        assert_eq!(claim.source, "the declared AXQuant weight layout");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn declared_layout_v3_requires_the_matching_runtime_schema() {
        for runtime_schema in [None, Some("axquant.runtime.v1"), Some("axquant.runtime.v3")] {
            let mut value = declared_layout_v3_json("Qwen/Qwen3.8-Flash-Next");
            match runtime_schema {
                Some(version) => value["runtime"]["schema_version"] = version.into(),
                None => {
                    value["runtime"]
                        .as_object_mut()
                        .expect("runtime object")
                        .remove("schema_version");
                }
            }
            assert!(!matches_declared_layout(&value), "{runtime_schema:?}");
            let dir = temp_model_dir("declared-layout-v3-runtime");
            write_axquant_manifest(&dir, &value);
            let mut manifest = base_manifest();
            apply(&dir, &mut manifest).unwrap();
            assert!(has_unknown_layout_blocker(&manifest), "{runtime_schema:?}");
            std::fs::remove_dir_all(dir).unwrap();
        }
        // The v2 form pairs only with runtime.v1, matching doctor.
        let mut v2_with_v2_runtime = declared_layout_json("Qwen/Qwen3.8-Flash-Next");
        v2_with_v2_runtime["runtime"]["schema_version"] =
            DECLARED_LAYOUT_RUNTIME_SCHEMA_VERSION.into();
        assert!(!matches_declared_layout(&v2_with_v2_runtime));
        // Unknown artifact versions stay closed even with a full declaration.
        let mut future = declared_layout_v3_json("Qwen/Qwen3.8-Flash-Next");
        future["schema_version"] = "axquant.artifact.v4".into();
        assert!(!matches_declared_layout(&future));
    }

    #[test]
    fn declared_layout_v3_requires_every_declared_field() {
        for path in [
            vec!["runtime", "ax_engine", "weight_sanitize"],
            vec!["runtime", "ax_engine", "weight_layout", "norm_weights"],
            vec!["runtime", "ax_engine", "weight_layout", "conv1d_axes"],
            vec!["quantizer"],
            vec!["format"],
        ] {
            let mut value = declared_layout_v3_json("Qwen/Qwen3.8-Flash-Next");
            let mut cursor = &mut value;
            for key in &path[..path.len() - 1] {
                cursor = cursor.get_mut(*key).unwrap();
            }
            cursor[path[path.len() - 1]] = "something-else".into();
            assert!(!matches_declared_layout(&value), "{path:?}");
        }
    }

    #[test]
    fn declared_layout_still_rejects_wrong_conv_axes() {
        let dir = temp_model_dir("declared-layout-conv");
        write_axquant_manifest(&dir, &declared_layout_json("Qwen/Qwen4-Next-Preview"));
        let mut manifest = base_manifest();
        manifest.tensors[0].shape = vec![4, 1, 8];
        assert!(apply(&dir, &mut manifest).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn write_axquant_manifest(model_dir: &std::path::Path, value: &serde_json::Value) {
        std::fs::write(
            model_dir.join(AXQUANT_MANIFEST_FILE),
            serde_json::to_vec_pretty(value).expect("fixture should serialize"),
        )
        .expect("fixture should write");
    }

    fn temp_model_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ax-qwen4-exp-layout-test-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("system time should be after epoch")
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("temp model dir should create");
        dir
    }

    #[test]
    fn experimental_admission_is_narrow_and_preserves_readiness() {
        let dir = temp_model_dir("experimental");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        manifest.tensors.push(conv_tensor(
            "expert",
            NativeTensorRole::FfnGateExps,
            vec![4, 8, 1],
            NativeTensorDataType::U32,
            true,
        ));
        let before = serde_json::to_vec(&manifest).unwrap();
        assert!(
            experimental_runtime_admission(&dir, &manifest, false),
            "product 4-bit/group64 must admit without env"
        );
        assert!(experimental_runtime_admission(&dir, &manifest, true));
        assert_eq!(serde_json::to_vec(&manifest).unwrap(), before);
        validate_qwen4_exp_runtime_formats(&dir, &manifest, false).unwrap();
        for bits in [2, 3, 5, 8] {
            let mut changed = manifest.clone();
            changed
                .tensors
                .last_mut()
                .unwrap()
                .quantization
                .as_mut()
                .unwrap()
                .bits = bits;
            assert!(!experimental_runtime_admission(&dir, &changed, true));
        }
        for (mode, group) in [("mxfp4", 64), ("affine", 128)] {
            let mut changed = manifest.clone();
            let quant = changed
                .tensors
                .last_mut()
                .unwrap()
                .quantization
                .as_mut()
                .unwrap();
            quant.mode = mode.into();
            quant.group_size = group;
            assert!(!experimental_runtime_admission(&dir, &changed, true));
            assert!(validate_qwen4_exp_runtime_formats(&dir, &changed, true).is_err());
        }
        let mut missing = manifest.clone();
        missing.tensors.pop();
        assert!(!experimental_runtime_admission(&dir, &missing, true));
        let mut changed = manifest.clone();
        changed
            .runtime_status
            .blockers
            .push("unresolved_contract".into());
        assert!(!experimental_runtime_admission(&dir, &changed, true));
        changed = manifest.clone();
        changed.runtime_status.ready = false;
        changed
            .runtime_status
            .blockers
            .push("qwen4_exp_native_trunk_not_implemented".into());
        assert!(
            experimental_runtime_admission(&dir, &changed, false),
            "legacy not-ready 4-bit manifests still admit without env"
        );
        changed = manifest.clone();
        changed.model_family = "qwen3_5".into();
        assert!(!experimental_runtime_admission(&dir, &changed, true));
        changed = manifest.clone();
        changed.weight_sanitize = WeightSanitize::None;
        assert!(!experimental_runtime_admission(&dir, &changed, true));
        let mut metadata = audited_legacy_json();
        metadata["source_model"]["revision"] = "unknown".into();
        write_axquant_manifest(&dir, &metadata);
        assert!(!experimental_runtime_admission(&dir, &manifest, true));
        std::fs::remove_file(dir.join(AXQUANT_MANIFEST_FILE)).unwrap();
        assert!(!experimental_runtime_admission(&dir, &manifest, true));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn experimental_affine_formats_require_observed_and_uniform_expert_layouts() {
        let dir = temp_model_dir("experimental-affine-formats");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        let mut expert = conv_tensor(
            "expert",
            NativeTensorRole::FfnGateExps,
            vec![4, 8, 1],
            NativeTensorDataType::U32,
            true,
        );
        for (bits, group_size) in [(2, 32), (4, 64), (6, 64)] {
            let quant = expert.quantization.as_mut().unwrap();
            quant.bits = bits;
            quant.group_size = group_size;
            let mut candidate = manifest.clone();
            candidate.tensors.push(expert.clone());
            let before = serde_json::to_vec(&candidate).unwrap();
            if bits == 2 {
                assert!(!experimental_runtime_admission(&dir, &candidate, false));
                assert!(experimental_runtime_admission(&dir, &candidate, true));
                assert!(validate_qwen4_exp_runtime_formats(&dir, &candidate, false).is_err());
                validate_qwen4_exp_runtime_formats(&dir, &candidate, true).unwrap();
            } else {
                assert!(experimental_runtime_admission(&dir, &candidate, false));
                assert!(experimental_runtime_admission(&dir, &candidate, true));
                validate_qwen4_exp_runtime_formats(&dir, &candidate, false).unwrap();
            }
            assert_eq!(serde_json::to_vec(&candidate).unwrap(), before);

            let mut mixed = expert.clone();
            mixed.name = "other_expert".into();
            let other = mixed.quantization.as_mut().unwrap();
            (other.bits, other.group_size) = if bits == 2 { (4, 64) } else { (2, 32) };
            candidate.tensors.push(mixed);
            assert!(!experimental_runtime_admission(&dir, &candidate, true));
            assert!(
                validate_qwen4_exp_runtime_formats(&dir, &candidate, true)
                    .unwrap_err()
                    .contains("mixed expert layouts")
            );
            candidate.tensors.pop();

            let mut projection = expert.clone();
            projection.name = "projection".into();
            projection.role = NativeTensorRole::AttentionQ;
            for (bad_bits, bad_group) in [(2, 64), (6, 32), (3, 32), (8, 128)] {
                let quant = projection.quantization.as_mut().unwrap();
                quant.bits = bad_bits;
                quant.group_size = bad_group;
                candidate.tensors.push(projection.clone());
                assert!(!experimental_runtime_admission(&dir, &candidate, true));
                assert!(
                    validate_qwen4_exp_runtime_formats(&dir, &candidate, true)
                        .unwrap_err()
                        .contains("protected-projection")
                );
                candidate.tensors.pop();
            }
            let outside_pack = projection.quantization.as_mut().unwrap();
            (outside_pack.bits, outside_pack.group_size) = match bits {
                2 => (8, 64),
                4 => (6, 64),
                _ => (4, 64),
            };
            candidate.tensors.push(projection);
            assert!(!experimental_runtime_admission(&dir, &candidate, true));
            candidate.tensors.pop();
            candidate.tensors.last_mut().unwrap().quantization = None;
            assert!(!experimental_runtime_admission(&dir, &candidate, true));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn audited_mxfp4_classification_reuses_layout_and_protected_formats() {
        let dir = temp_model_dir("mxfp4-classification");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        let mut expert = conv_tensor(
            "expert",
            NativeTensorRole::FfnGateExps,
            vec![4, 64, 8],
            NativeTensorDataType::U32,
            true,
        );
        expert.quantization = Some(NativeTensorQuantization {
            mode: "mxfp4".into(),
            bits: 4,
            group_size: 32,
        });
        manifest.tensors.push(expert);
        assert!(audited_mxfp4_runtime_format(&dir, &manifest));
        for violation in [
            "affine",
            "missing_exporter",
            "sanitize",
            "protected",
            "unknown",
        ] {
            let mut changed = manifest.clone();
            match violation {
                "affine" => {
                    let quant = changed
                        .tensors
                        .last_mut()
                        .unwrap()
                        .quantization
                        .as_mut()
                        .unwrap();
                    quant.mode = "affine".into();
                    quant.group_size = 64;
                    assert!(experimental_runtime_admission(&dir, &changed, false));
                }
                "missing_exporter" => {
                    std::fs::remove_file(dir.join(AXQUANT_MANIFEST_FILE)).unwrap();
                }
                "sanitize" => changed.weight_sanitize = WeightSanitize::HfToMlx,
                "protected" => {
                    changed.tensors.last_mut().unwrap().role = NativeTensorRole::TokenEmbedding;
                }
                "unknown" => {
                    changed
                        .tensors
                        .last_mut()
                        .unwrap()
                        .quantization
                        .as_mut()
                        .unwrap()
                        .mode = "mxfp8".into();
                }
                _ => unreachable!(),
            }
            assert!(
                !audited_mxfp4_runtime_format(&dir, &changed),
                "accepted {violation}"
            );
            write_axquant_manifest(&dir, &audited_legacy_json());
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn qwen4_moe_mxfp8_preserves_bf16_head_embedding_and_router_floors() {
        for role in [
            NativeTensorRole::LmHead,
            NativeTensorRole::TokenEmbedding,
            NativeTensorRole::NgramEmbedding,
            NativeTensorRole::FfnGateInp,
            NativeTensorRole::FfnSharedExpertGateInp,
        ] {
            let mut manifest = base_manifest();
            manifest.tensors = vec![conv_tensor(
                "floor",
                role,
                vec![16, 32],
                NativeTensorDataType::Bf16,
                false,
            )];
            assert!(protected_projections_match(
                &manifest,
                ExpertLayout::Mxfp8,
                true
            ));
            assert!(!protected_projections_match(
                &manifest,
                ExpertLayout::Mxfp8,
                false
            ));
            manifest.tensors[0].dtype = NativeTensorDataType::U32;
            assert!(!protected_projections_match(
                &manifest,
                ExpertLayout::Mxfp8,
                true
            ));
        }
    }

    #[test]
    fn mxfp4_experts_admit_mxfp8_protection_floors() {
        let dir = temp_model_dir("mxfp4-mxfp8-floors");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        let mx = |mode: &str, bits: u32| {
            Some(NativeTensorQuantization {
                mode: mode.into(),
                bits,
                group_size: 32,
            })
        };
        let mut expert = conv_tensor(
            "expert",
            NativeTensorRole::FfnGateExps,
            vec![4, 64, 8],
            NativeTensorDataType::U32,
            true,
        );
        expert.quantization = mx("mxfp4", 4);
        manifest.tensors.push(expert);
        for (name, role) in [
            ("embed", NativeTensorRole::TokenEmbedding),
            ("ngram", NativeTensorRole::NgramEmbedding),
            ("router", NativeTensorRole::FfnGateInp),
            ("shared_router", NativeTensorRole::FfnSharedExpertGateInp),
            ("head", NativeTensorRole::LmHead),
            ("ple_key", NativeTensorRole::Qwen4ExpPleKeyProj),
        ] {
            let mut floor = conv_tensor(name, role, vec![64, 16], NativeTensorDataType::U32, true);
            floor.quantization = mx("mxfp8", 8);
            manifest.tensors.push(floor);
        }
        assert!(audited_mxfp4_runtime_format(&dir, &manifest));
        validate_qwen4_exp_runtime_formats(&dir, &manifest, false).unwrap();
        // The Qwen 3.8 product policy admits MXFP8 floors only inside this
        // audited MXFP4 envelope; the same manifest without the audit fails.
        crate::qwen38_quantization::validate(&dir, &manifest).unwrap();
        let unaudited = temp_model_dir("mxfp4-mxfp8-floors-unaudited");
        assert!(!audited_mxfp4_runtime_format(&unaudited, &manifest));
        let error = crate::qwen38_quantization::validate(&unaudited, &manifest).unwrap_err();
        assert!(error.contains("audited AXQ MTP pack"), "{error}");
        std::fs::remove_dir_all(unaudited).unwrap();

        // Unpacked storage, another width, and MXFP8 experts stay rejected.
        let mut changed = manifest.clone();
        changed.tensors.last_mut().unwrap().dtype = NativeTensorDataType::Bf16;
        assert!(validate_qwen4_exp_runtime_formats(&dir, &changed, false).is_err());
        let mut changed = manifest.clone();
        changed
            .tensors
            .last_mut()
            .unwrap()
            .quantization
            .as_mut()
            .unwrap()
            .group_size = 64;
        assert!(validate_qwen4_exp_runtime_formats(&dir, &changed, false).is_err());
        let mut changed = manifest.clone();
        let mut second = changed.tensors[changed.tensors.len() - 7].clone();
        second.name = "expert_mxfp8".into();
        second.quantization = mx("mxfp8", 8);
        changed.tensors.push(second);
        assert!(validate_qwen4_exp_runtime_formats(&dir, &changed, true).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mxfp8_preview_requires_opt_in_audited_layout_and_sidecar() {
        let dir = temp_model_dir("mxfp8-preview");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        for (name, role, shape) in [
            ("expert", NativeTensorRole::FfnGateExps, vec![4, 64, 16]),
            ("head", NativeTensorRole::LmHead, vec![64, 16]),
        ] {
            let mut tensor = conv_tensor(name, role, shape, NativeTensorDataType::U32, true);
            tensor.quantization = Some(NativeTensorQuantization {
                mode: "mxfp8".into(),
                bits: 8,
                group_size: 32,
            });
            manifest.tensors.push(tensor);
        }
        assert!(!audited_mxfp8_runtime_format(&dir, &manifest));
        assert!(
            validate_qwen4_exp_runtime_formats(&dir, &manifest, true)
                .unwrap_err()
                .contains("requires the published MTP sidecar")
        );
        std::fs::write(dir.join("mtp.safetensors"), b"fixture").unwrap();
        assert!(audited_mxfp8_runtime_format(&dir, &manifest));
        assert!(!experimental_runtime_admission(&dir, &manifest, false));
        assert!(
            validate_qwen4_exp_runtime_formats(&dir, &manifest, false)
                .unwrap_err()
                .contains("AX_ENGINE_FLASH_NEXT_EXPERIMENTAL=1")
        );
        validate_qwen4_exp_runtime_formats(&dir, &manifest, true).unwrap();
        manifest.tensors.last_mut().unwrap().quantization = None;
        assert!(!audited_mxfp8_runtime_format(&dir, &manifest));
        assert!(
            validate_qwen4_exp_runtime_formats(&dir, &manifest, true)
                .unwrap_err()
                .contains("protected-projection")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mxfp4_admission_preserves_mode_overrides_without_opt_in() {
        let dir = temp_model_dir("mxfp4-formats");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        apply(&dir, &mut manifest).unwrap();
        let mut expert = conv_tensor(
            "expert",
            NativeTensorRole::FfnGateExps,
            vec![4, 64, 8],
            NativeTensorDataType::U32,
            true,
        );
        let quant = expert.quantization.as_mut().unwrap();
        quant.mode = "mxfp4".into();
        quant.bits = 4;
        quant.group_size = 32;
        manifest.tensors.push(expert.clone());
        for role in [
            NativeTensorRole::TokenEmbedding,
            NativeTensorRole::NgramEmbedding,
            NativeTensorRole::FfnGateInp,
            NativeTensorRole::FfnSharedExpertGateInp,
        ] {
            let mut protected = expert.clone();
            protected.role = role;
            protected.name = format!("protected-{role:?}");
            let quant = protected.quantization.as_mut().unwrap();
            quant.mode = "affine".into();
            quant.bits = 8;
            manifest.tensors.push(protected);
        }
        // MXFP4/group32 admits without the experimental env var: its
        // experimental status is tracked by the certification record (gates
        // open), not by a load-time opt-in.
        assert!(experimental_runtime_admission(&dir, &manifest, false));
        validate_qwen4_exp_runtime_formats(&dir, &manifest, false).unwrap();
        assert!(experimental_runtime_admission(&dir, &manifest, true));
        validate_qwen4_exp_runtime_formats(&dir, &manifest, true).unwrap();
        for index in manifest.tensors.len() - 4..manifest.tensors.len() {
            let mut bad = manifest.clone();
            let quant = bad.tensors[index].quantization.as_mut().unwrap();
            quant.mode = "mxfp4".into();
            quant.bits = 4;
            assert!(!experimental_runtime_admission(&dir, &bad, true));
            assert!(validate_qwen4_exp_runtime_formats(&dir, &bad, true).is_err());
        }
        let mut head = expert.clone();
        head.name = "language_model.lm_head.weight".into();
        head.role = NativeTensorRole::LmHead;
        head.layer_index = None;
        let quant = head.quantization.as_mut().unwrap();
        quant.mode = "affine".into();
        quant.bits = 8;
        quant.group_size = 64;
        manifest.tensors.push(head);
        assert!(experimental_runtime_admission(&dir, &manifest, true));
        validate_qwen4_exp_runtime_formats(&dir, &manifest, true).unwrap();
        assert!(
            experimental_runtime_admission(&dir, &manifest, false),
            "the valid MXFP4 pack admits without the env var as well"
        );
        for role in [NativeTensorRole::AttentionQ, NativeTensorRole::FfnGateInp] {
            let mut bad = manifest.clone();
            bad.tensors.last_mut().unwrap().role = role;
            assert!(validate_qwen4_exp_runtime_formats(&dir, &bad, true).is_err());
        }
        let mut bad_head = manifest.clone();
        bad_head
            .tensors
            .last_mut()
            .unwrap()
            .quantization
            .as_mut()
            .unwrap()
            .bits = 4;
        assert!(validate_qwen4_exp_runtime_formats(&dir, &bad_head, true).is_err());
        let mut mixed = expert;
        mixed.name = "affine-expert".into();
        let quant = mixed.quantization.as_mut().unwrap();
        quant.mode = "affine".into();
        quant.group_size = 64;
        manifest.tensors.push(mixed);
        assert!(
            validate_qwen4_exp_runtime_formats(&dir, &manifest, true)
                .unwrap_err()
                .contains("mixed expert layouts")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn other_family_ignores_even_malformed_exporter_metadata() {
        let dir = temp_model_dir("unrelated-family");
        std::fs::write(dir.join(AXQUANT_MANIFEST_FILE), b"{invalid").unwrap();
        let mut manifest = base_manifest();
        manifest.model_family = "qwen3_5".into();
        let before = serde_json::to_vec(&manifest).unwrap();
        apply(&dir, &mut manifest).unwrap();
        assert_eq!(serde_json::to_vec(&manifest).unwrap(), before);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn missing_manifest_blocks_layout_and_leaves_sanitize_unchanged() {
        let dir = temp_model_dir("missing");
        let mut manifest = base_manifest();

        apply(&dir, &mut manifest).expect("missing axquant manifest is not an error");

        assert_eq!(manifest.weight_sanitize, WeightSanitize::None);
        assert!(
            manifest
                .runtime_status
                .blockers
                .contains(&QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER.to_string())
        );
        assert!(
            !manifest.runtime_status.ready,
            "unknown layout must clear readiness"
        );
        assert!(
            manifest
                .runtime_status
                .notes
                .iter()
                .any(|note| note.contains("weight_sanitize")),
            "note must actionably point at an explicit weight_sanitize"
        );
    }

    #[test]
    fn malformed_json_returns_parse_error() {
        let dir = temp_model_dir("malformed");
        std::fs::write(dir.join(AXQUANT_MANIFEST_FILE), b"{not json")
            .expect("fixture should write");
        let mut manifest = base_manifest();

        let error = apply(&dir, &mut manifest).expect_err("malformed JSON must error");
        assert!(matches!(error, ConvertError::ParseJson { .. }));
    }

    #[test]
    fn unknown_tuple_blocks_layout_like_missing_file() {
        for mutation in ["schema_version", "axquant_version", "quantizer", "format"] {
            let dir = temp_model_dir(&format!("unknown-{mutation}"));
            let mut value = audited_legacy_json();
            value[mutation] = serde_json::json!("something-else");
            write_axquant_manifest(&dir, &value);
            let mut manifest = base_manifest();

            apply(&dir, &mut manifest).expect("unrecognized tuple is not an error");

            assert_eq!(manifest.weight_sanitize, WeightSanitize::None);
            assert!(
                manifest
                    .runtime_status
                    .blockers
                    .contains(&QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER.to_string()),
                "mutating {mutation} must fall back to the layout-unknown blocker"
            );
        }
    }

    #[test]
    fn missing_required_field_is_unknown_tuple_not_error() {
        let dir = temp_model_dir("missing-field");
        let mut value = audited_legacy_json();
        value
            .as_object_mut()
            .expect("fixture root is an object")
            .remove("axquant_version");
        write_axquant_manifest(&dir, &value);
        let mut manifest = base_manifest();

        apply(&dir, &mut manifest).expect("missing required field is not an error");

        assert_eq!(manifest.weight_sanitize, WeightSanitize::None);
        assert!(
            manifest
                .runtime_status
                .blockers
                .contains(&QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER.to_string())
        );
    }

    #[test]
    fn other_axquant_version_is_unknown_tuple() {
        let dir = temp_model_dir("other-version");
        let mut value = audited_legacy_json();
        value["axquant_version"] = serde_json::json!("2.0.0");
        write_axquant_manifest(&dir, &value);
        let mut manifest = base_manifest();

        apply(&dir, &mut manifest).expect("other version is not an error");

        assert_eq!(manifest.weight_sanitize, WeightSanitize::None);
        assert!(
            manifest
                .runtime_status
                .blockers
                .contains(&QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER.to_string())
        );
    }

    #[test]
    fn matching_tuple_with_valid_convs_sets_hf_norm_only_and_stays_ready() {
        let dir = temp_model_dir("matching");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();

        apply(&dir, &mut manifest).expect("audited tuple with valid convs should apply");

        assert_eq!(manifest.weight_sanitize, WeightSanitize::HfNormOnly);
        assert!(manifest.runtime_status.ready);
        assert!(manifest.runtime_status.blockers.is_empty());
        assert!(
            !manifest
                .runtime_status
                .blockers
                .contains(&QWEN4_EXP_WEIGHT_LAYOUT_UNKNOWN_BLOCKER.to_string()),
            "recognized tuple must not also carry the unknown-layout blocker"
        );
        assert!(
            manifest
                .runtime_status
                .notes
                .iter()
                .any(|note| note.contains("legacy interpretation exception")),
        );
    }

    #[test]
    fn matching_tuple_with_matching_optional_commit_and_sanitize_hints_applies() {
        let dir = temp_model_dir("matching-optional");
        let mut value = audited_legacy_json();
        value["software_versions"] =
            serde_json::json!({ "mlx_vlm_commit": EXPECTED_MLX_VLM_COMMIT });
        value["weight_sanitize"] = serde_json::json!(HF_NORM_ONLY);
        value["runtime"]["ax_engine"] = serde_json::json!({ "weight_sanitize": HF_NORM_ONLY });
        write_axquant_manifest(&dir, &value);
        let mut manifest = base_manifest();

        apply(&dir, &mut manifest).expect("matching optional hints should apply");

        assert_eq!(manifest.weight_sanitize, WeightSanitize::HfNormOnly);
    }

    #[test]
    fn wrong_optional_commit_rejects() {
        let dir = temp_model_dir("wrong-commit");
        let mut value = audited_legacy_json();
        value["software_versions"] = serde_json::json!({ "mlx_vlm_commit": "deadbeef" });
        write_axquant_manifest(&dir, &value);
        let mut manifest = base_manifest();

        let error = apply(&dir, &mut manifest).expect_err("wrong commit must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
        assert_eq!(manifest.weight_sanitize, WeightSanitize::None);
    }

    #[test]
    fn conflicting_root_sanitize_field_rejects() {
        let dir = temp_model_dir("conflicting-sanitize");
        let mut value = audited_legacy_json();
        value["weight_sanitize"] = serde_json::json!("hf_to_mlx");
        write_axquant_manifest(&dir, &value);
        let mut manifest = base_manifest();

        let error = apply(&dir, &mut manifest).expect_err("conflicting sanitize must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn ill_typed_nested_sanitize_field_rejects() {
        let dir = temp_model_dir("ill-typed-sanitize");
        let mut value = audited_legacy_json();
        value["runtime"]["ax_engine"] = serde_json::json!({ "weight_sanitize": 1 });
        write_axquant_manifest(&dir, &value);
        let mut manifest = base_manifest();

        let error = apply(&dir, &mut manifest).expect_err("ill-typed sanitize must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn raw_hf_conv_axes_reject() {
        let dir = temp_model_dir("raw-axes");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        // HF axis order is (channels, 1, kernel), not MLX's (channels, kernel, 1).
        manifest.tensors = vec![
            conv_tensor(
                "layers.0.linear_attn.conv1d.weight",
                NativeTensorRole::LinearAttentionConv1d,
                vec![8, 1, 4],
                NativeTensorDataType::Bf16,
                false,
            ),
            ple_conv(),
        ];

        let error = apply(&dir, &mut manifest).expect_err("raw HF axes must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
        assert_eq!(manifest.weight_sanitize, WeightSanitize::None);
    }

    #[test]
    fn mixed_valid_gdn_invalid_ple_axes_rejects() {
        let dir = temp_model_dir("mixed-axes");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        manifest.tensors = vec![
            gdn_conv(),
            conv_tensor(
                "layers.0.ple.conv1d.weight",
                NativeTensorRole::Qwen4ExpPleConv1d,
                vec![8, 1, 3],
                NativeTensorDataType::Bf16,
                false,
            ),
        ];

        let error = apply(&dir, &mut manifest).expect_err("mixed axes must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn quantized_conv_tensor_rejects() {
        let dir = temp_model_dir("quantized-conv");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        manifest.tensors = vec![
            conv_tensor(
                "layers.0.linear_attn.conv1d.weight",
                NativeTensorRole::LinearAttentionConv1d,
                vec![8, 4, 1],
                NativeTensorDataType::Bf16,
                true,
            ),
            ple_conv(),
        ];

        let error = apply(&dir, &mut manifest).expect_err("quantized conv must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn nonfloating_conv_tensor_rejects() {
        let dir = temp_model_dir("nonfloating-conv");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        manifest.tensors = vec![
            conv_tensor(
                "layers.0.linear_attn.conv1d.weight",
                NativeTensorRole::LinearAttentionConv1d,
                vec![8, 4, 1],
                NativeTensorDataType::U32,
                false,
            ),
            ple_conv(),
        ];

        let error = apply(&dir, &mut manifest).expect_err("non-floating conv must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn zero_channel_conv_tensor_rejects() {
        let dir = temp_model_dir("zero-channel");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        manifest.tensors = vec![
            conv_tensor(
                "layers.0.linear_attn.conv1d.weight",
                NativeTensorRole::LinearAttentionConv1d,
                vec![0, 4, 1],
                NativeTensorDataType::Bf16,
                false,
            ),
            ple_conv(),
        ];

        let error = apply(&dir, &mut manifest).expect_err("zero channels must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn missing_gdn_conv_when_linear_attention_layer_type_present_rejects() {
        let dir = temp_model_dir("missing-gdn");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        manifest.tensors = vec![ple_conv()];

        let error = apply(&dir, &mut manifest).expect_err("missing GDN conv must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn missing_ple_conv_when_ple_layer_ids_present_rejects() {
        let dir = temp_model_dir("missing-ple");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        manifest.tensors = vec![gdn_conv()];

        let error = apply(&dir, &mut manifest).expect_err("missing PLE conv must reject");
        assert!(matches!(error, ConvertError::InvalidModelContract { .. }));
    }

    #[test]
    fn conv_features_disabled_do_not_require_conv_tensors() {
        let dir = temp_model_dir("other-family");
        write_axquant_manifest(&dir, &audited_legacy_json());
        let mut manifest = base_manifest();
        manifest.layer_types = vec!["full_attention".to_string()];
        manifest.linear_attention = Default::default();
        manifest.qwen4_exp.ple_layer_ids = Vec::new();
        manifest.qwen4_exp.ple_conv_kernel_size = None;
        manifest.tensors = vec![NativeTensorSpec {
            name: "layers.0.self_attn.q_proj.weight".to_string(),
            role: NativeTensorRole::AttentionQ,
            layer_index: Some(0),
            dtype: NativeTensorDataType::Bf16,
            source_tensor_type: None,
            source_quantized: false,
            quantization: None,
            quantized_source: None,
            shape: vec![8, 8],
            file: PathBuf::from("model.safetensors"),
            offset_bytes: 0,
            length_bytes: 128,
        }];

        apply(&dir, &mut manifest)
            .expect("families without GDN/PLE conv features must not require them");

        assert_eq!(manifest.weight_sanitize, WeightSanitize::HfNormOnly);
    }
}
