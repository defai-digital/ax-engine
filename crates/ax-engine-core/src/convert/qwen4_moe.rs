//! Pinned Qwen4-35B-A3B contract. Only the standalone greedy session consumes it.
use super::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Seek, SeekFrom};

const MODEL: &str = "Qwen/Qwen4-35B-A3B";
const REVISION: &str = "849378c8db0d4537b7c6731738147378729d8920";
const CONFIG: &str = include_str!("qwen4_35b_config.json");

fn invalid(message: impl Into<String>) -> ConvertError {
    ConvertError::InvalidModelContract {
        model_type: "qwen4_moe".into(),
        message: message.into(),
    }
}

pub(crate) fn validate_config(config: &Value) -> Result<(), ConvertError> {
    let pinned: Value = serde_json::from_str(CONFIG).map_err(|e| invalid(e.to_string()))?;
    for key in [
        "architectures",
        "model_type",
        "text_config",
        "vision_config",
        "tie_word_embeddings",
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "language_model_only",
    ] {
        if config[key] != pinned[key] {
            return Err(invalid(format!("{key} differs from {MODEL}@{REVISION}")));
        }
    }
    // The general converter gives flattened fields priority. Never allow an
    // exporter to shadow the pinned decoder geometry or its implicit defaults.
    let root = config
        .as_object()
        .ok_or_else(|| invalid("expected object"))?;
    let generation = serde_json::json!({
        "bos_token_id": 248044, "do_sample": true, "eos_token_id": [248046, 248044],
        "pad_token_id": 248044, "temperature": 1.0, "top_k": 20, "top_p": 0.95
    });
    for key in root.keys() {
        let expected = match key.as_str() {
            "generation_config" => Some(generation.clone()),
            "mlx_lm_extra_tensors" => Some(serde_json::json!({"mtp_file": "mtp.safetensors"})),
            _ => generation.get(key).cloned(),
        };
        if let Some(value) = expected {
            if config[key] != value {
                return Err(invalid(format!("invalid exported config value for {key}")));
            }
            continue;
        }
        if pinned.get(key).is_none()
            && !matches!(
                key.as_str(),
                "quantization" | "quantization_config" | "_name_or_path" | "torch_dtype" | "dtype"
            )
        {
            return Err(invalid(format!(
                "unrecognized top-level config field {key}"
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_index(
    root: &Path,
    index: Option<&BTreeMap<String, PathBuf>>,
    entries: &[SafetensorEntry],
) -> Result<(), ConvertError> {
    let index =
        index.ok_or_else(|| invalid("a complete model.safetensors.index.json is required"))?;
    let headers: BTreeMap<_, _> = entries
        .iter()
        .map(|entry| (&entry.name, &entry.file))
        .collect();
    if index.len() != headers.len()
        || entries.len() != headers.len()
        || index
            .iter()
            .any(|(name, file)| headers.get(name) != Some(&file))
    {
        return Err(invalid(
            "target index and safetensors headers disagree (missing, duplicate or misplaced tensor)",
        ));
    }
    let mut files: BTreeMap<&Path, Vec<&SafetensorEntry>> = BTreeMap::new();
    for entry in entries {
        let width = match entry.dtype.as_str() {
            "F16" | "BF16" => 2,
            "F32" | "U32" => 4,
            "I64" => 8,
            "U8" => 1,
            _ => {
                return Err(invalid(format!(
                    "unexpected dtype {} on {}",
                    entry.dtype, entry.name
                )));
            }
        };
        if entry
            .shape
            .iter()
            .try_fold(width, |size: u64, dim| size.checked_mul(*dim))
            != Some(entry.length_bytes)
            || entry.length_bytes == 0
        {
            return Err(invalid(format!("invalid tensor length for {}", entry.name)));
        }
        files.entry(&entry.file).or_default().push(entry);
    }
    for (file, mut tensors) in files {
        let path = root.join(file);
        let length = fs::metadata(&path)
            .map_err(|source| ConvertError::ReadFile { path, source })?
            .len();
        tensors.sort_unstable_by_key(|tensor| tensor.offset_bytes);
        let mut end = tensors[0].offset_bytes;
        for tensor in tensors {
            if tensor.offset_bytes != end {
                return Err(invalid(format!(
                    "noncontiguous tensor data at {}",
                    tensor.name
                )));
            }
            end = end
                .checked_add(tensor.length_bytes)
                .ok_or_else(|| invalid("tensor range overflow"))?;
        }
        if end != length {
            return Err(invalid(format!(
                "target shard length disagrees with its header: {}",
                file.display()
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_sidecars(
    specs: &[NativeTensorSpec],
    index: &BTreeMap<String, PathBuf>,
) -> Result<(), ConvertError> {
    for spec in specs
        .iter()
        .filter(|s| s.source_quantized && s.role != NativeTensorRole::Other)
    {
        let quant = spec
            .quantization
            .as_ref()
            .ok_or_else(|| invalid(format!("missing quantization for {}", spec.name)))?;
        let base = spec.name.strip_suffix(".weight").ok_or_else(|| {
            invalid(format!(
                "packed projection {} requires a .weight suffix",
                spec.name
            ))
        })?;
        if !index.contains_key(&format!("{base}.scales"))
            || (quant.mode == "affine") != index.contains_key(&format!("{base}.biases"))
        {
            return Err(invalid(format!(
                "quantization sidecars disagree with {} for {}",
                quant.mode, spec.name
            )));
        }
    }
    Ok(())
}

pub(crate) fn pack_layout(
    root: &Path,
    manifest: &NativeModelManifest,
) -> Result<WeightSanitize, ConvertError> {
    let path = root.join("axquant_manifest.json");
    let bytes = fs::read(&path).map_err(|source| ConvertError::ReadFile {
        path: path.clone(),
        source,
    })?;
    let meta: Value = serde_json::from_slice(&bytes)
        .map_err(|source| ConvertError::ParseJson { path, source })?;
    let sanitize = declared_layout(&meta)?;
    validate_target_weights(root, manifest)?;
    Ok(sanitize)
}

fn declared_layout(meta: &Value) -> Result<WeightSanitize, ConvertError> {
    for (field, expected) in [
        ("/source_model/model_id", MODEL),
        ("/source_model/revision", REVISION),
        ("/quantizer", "axquant"),
        ("/format", "mlx"),
        ("/schema_version", "axquant.artifact.v3"),
        ("/runtime/schema_version", "axquant.runtime.v2"),
        ("/runtime/ax_engine/weight_layout/conv1d_axes", "mlx"),
    ] {
        if meta.pointer(field).and_then(Value::as_str) != Some(expected) {
            return Err(invalid(format!(
                "axquant_manifest.json {field} must be {expected}"
            )));
        }
    }
    let ax = &meta["runtime"]["ax_engine"];
    let sanitize = match (
        ax["weight_layout"]["norm_weights"].as_str(),
        ax["weight_sanitize"].as_str(),
    ) {
        (Some("folded"), Some("folded")) => WeightSanitize::Folded,
        (Some("raw_delta"), Some("hf_norm_only")) => WeightSanitize::HfNormOnly,
        _ => {
            return Err(invalid(
                "require folded/folded or raw_delta/hf_norm_only norm declaration",
            ));
        }
    };
    if let Some(other) = meta.get("weight_sanitize")
        && other != &ax["weight_sanitize"]
    {
        return Err(invalid("contradictory weight_sanitize declarations"));
    }
    Ok(sanitize)
}

fn validate_target_weights(
    root: &Path,
    manifest: &NativeModelManifest,
) -> Result<(), ConvertError> {
    qwen4_exp_layout::validate_qwen4_moe_projections(manifest).map_err(invalid)?;
    let mut roles = std::collections::HashSet::new();
    let mut shards = 0;
    for tensor in &manifest.tensors {
        // These 280 bytes determine the lexical rows for every prompt. Bind the
        // integer payloads to the target without touching the embedding table.
        let hash_buffer = match tensor.role {
            NativeTensorRole::Qwen4ExpPleMultipliers => Some((
                24,
                "37349930c3c77bf4927b2afb6b50f30c404f42f00f5790bda96e7d9589c26477",
            )),
            NativeTensorRole::Qwen4ExpPleHeadOffsets => Some((
                128,
                "087bca59211bf15b41f5d865fa5abd10745e06943c250eaa6758ec860514cff0",
            )),
            NativeTensorRole::Qwen4ExpPleHeadVocabSizes => Some((
                128,
                "491adc84e55953eca90b778d21ddab93178f75089f8584dbee91fb23b459d239",
            )),
            _ => None,
        };
        if let Some((len, digest)) = hash_buffer {
            if tensor.length_bytes != len as u64 || tensor.dtype != NativeTensorDataType::I64 {
                return Err(invalid(format!("invalid PLE hash buffer {}", tensor.name)));
            }
            let path = root.join(&tensor.file);
            let mut bytes = [0u8; 128];
            fs::File::open(&path)
                .and_then(|mut file| {
                    file.seek(SeekFrom::Start(tensor.offset_bytes))?;
                    file.read_exact(&mut bytes[..len])
                })
                .map_err(|source| ConvertError::ReadFile { path, source })?;
            if format!("{:x}", Sha256::digest(&bytes[..len])) != digest {
                return Err(invalid(format!(
                    "PLE hash buffer {} differs from pinned source",
                    tensor.name
                )));
            }
        } else if tensor.role != NativeTensorRole::Other
            && !(matches!(
                tensor.dtype,
                NativeTensorDataType::F16 | NativeTensorDataType::Bf16 | NativeTensorDataType::F32
            ) || (tensor.source_quantized
                && tensor.shape.len() >= 2
                && tensor.quantization.is_some()))
        {
            return Err(invalid(format!(
                "unsupported target dtype for {}",
                tensor.name
            )));
        }
        if tensor.role == NativeTensorRole::NgramEmbedding {
            shards += 1;
            if tensor.layer_index != Some(1) || tensor.shape.first() != Some(&1_250_028) {
                return Err(invalid("expected layer 1 PLE shards of 1,250,028 rows"));
            }
        } else if tensor.role != NativeTensorRole::Other
            && !roles.insert((tensor.layer_index, tensor.role))
        {
            return Err(invalid(format!(
                "duplicate target role for {}",
                tensor.name
            )));
        }
    }
    if shards != 128 {
        return Err(invalid(format!(
            "expected 128 n-gram shards, found {shards}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn qwen4_moe_pins_heads_ple_vision_and_family() {
        let config: Value = serde_json::from_str(CONFIG).unwrap();
        validate_config(&config).unwrap();
        let family = model_family_for_type(&resolve_model_type(&config).unwrap(), &config).unwrap();
        assert_eq!(family.family_name, "qwen4_moe");
        let arch = resolve_architecture(&config, family.family_name).unwrap();
        assert_eq!(
            (
                arch.layer_count,
                arch.attention_head_count,
                arch.kv_head_count
            ),
            (40, 16, 2)
        );
        for (pointer, value) in [
            ("/text_config/num_attention_heads", json!(24)),
            ("/text_config/indexer_n_heads", json!(8)),
            ("/text_config/ple_layer_ids", json!([1])),
            ("/text_config/split_ngram_parts", json!(64)),
            ("/vision_config/deepstack_visual_indexes", json!([8])),
        ] {
            let mut other = config.clone();
            *other.pointer_mut(pointer).unwrap() = value;
            assert!(validate_config(&other).is_err(), "{pointer}");
        }
        let mut shadow = config;
        shadow["num_attention_heads"] = json!(24);
        assert!(validate_config(&shadow).is_err());
    }

    #[test]
    fn qwen4_moe_requires_explicit_consistent_norms_and_source() {
        let mut meta = json!({"quantizer":"axquant","format":"mlx","source_model":{"model_id":MODEL,"revision":REVISION},
            "schema_version":"axquant.artifact.v3","runtime":{"schema_version":"axquant.runtime.v2","ax_engine":{
                "weight_layout":{"conv1d_axes":"mlx","norm_weights":"raw_delta"},"weight_sanitize":"hf_norm_only"}}});
        assert_eq!(declared_layout(&meta).unwrap(), WeightSanitize::HfNormOnly);
        meta["runtime"]["ax_engine"]["weight_layout"]["norm_weights"] = json!("folded");
        assert!(declared_layout(&meta).is_err());
        meta["runtime"]["ax_engine"]["weight_sanitize"] = json!("folded");
        assert_eq!(declared_layout(&meta).unwrap(), WeightSanitize::Folded);
        meta["weight_sanitize"] = json!("hf_norm_only");
        assert!(declared_layout(&meta).is_err());
        meta.as_object_mut().unwrap().remove("weight_sanitize");
        meta["source_model"]["revision"] = json!("main");
        assert!(declared_layout(&meta).is_err());
    }

    #[test]
    #[ignore = "requires AX_QWEN4_35B_SOURCE pointing to the pinned local snapshot"]
    fn qwen4_moe_pinned_source_index_covers_every_tensor() {
        let root = PathBuf::from(std::env::var_os("AX_QWEN4_35B_SOURCE").unwrap());
        let config = load_hf_config(&root).unwrap();
        validate_config(&config).unwrap();
        let family = model_family_for_type("qwen4_moe", &config).unwrap();
        let index = qwen4_exp_layout::read_source_weight_map(&root).unwrap();
        assert_eq!(index.len(), 1466);
        let mut counts = [0; 4];
        for name in index.keys() {
            let mapped = match_tensor(name, &family);
            assert!(mapped.is_some(), "unmapped {name}");
            let (role, layer) = mapped.unwrap();
            match role {
                NativeTensorRole::NgramEmbedding => {
                    assert_eq!(layer, Some(1));
                    counts[0] += 1;
                }
                NativeTensorRole::Qwen4ExpIndexerQkProj => {
                    assert_eq!(layer.unwrap() % 4, 3);
                    counts[1] += 1;
                }
                NativeTensorRole::Other if name.starts_with("model.visual.") => counts[2] += 1,
                NativeTensorRole::Other => {
                    assert!(name.starts_with("mtp."), "{name}");
                    counts[3] += 1;
                }
                _ => {}
            }
        }
        assert_eq!(counts, [128, 10, 333, 31]);
        assert_eq!(
            match_tensor("lm_head.weight", &family),
            Some((NativeTensorRole::LmHead, None))
        );
    }
}
