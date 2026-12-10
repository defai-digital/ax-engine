//! Local, single-request Qwen4-35B greedy inference using caller-supplied Qwen4 token IDs.
use std::{collections::BTreeMap, path::Path, sync::Arc};

use ax_engine_core::{
    NativeModelArtifacts, NativeTensorDataType, NativeTensorSpec, qwen3_vl::Qwen3VlRuntimeInputs,
};
use mlx_sys::{MlxDtype, astype, try_eval};
use serde::Deserialize;

use crate::{
    model::{
        qwen4_exp::{self, LogitRows, Qwen4ExpState},
        shared::ProjectionBatchPolicy,
    },
    qwen3_vl::{Qwen3VlVisionWeights, qwen4_exp_visual_embeddings},
    qwen4_exp_qsa::Qwen4ExpMediaPositions,
    weights::qwen4_exp::{Qwen4ExpWeights, load_artifacts, load_indexed_vision_tower},
};

const MAX_CONTEXT: usize = 512;
const IMAGE: u32 = 248056;
const VISION_START: u32 = 248053;
const VISION_END: u32 = 248054;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Qwen4MoeRequest {
    pub token_ids: Vec<u32>,
    pub max_new_tokens: usize,
    #[serde(default)]
    pub media: Qwen3VlRuntimeInputs,
}

impl Qwen4MoeRequest {
    pub fn validate(&self) -> Result<(), String> {
        let tokens = &self.token_ids;
        if tokens.is_empty()
            || !(1..=128).contains(&self.max_new_tokens)
            || tokens.len() > MAX_CONTEXT - self.max_new_tokens
        {
            return Err(
                "require a nonempty prompt, 1..128 new tokens and at most 512 total tokens".into(),
            );
        }
        // IDs above the tokenizer's last special token are padding in the LM head.
        if tokens.iter().any(|&id| id > 248076 || id == 248057) {
            return Err("prompt contains a video or out-of-tokenizer ID".into());
        }
        self.media
            .validate_for_prompt_len(tokens.len())
            .map_err(|e| e.to_string())?;
        let media_ids = tokens
            .iter()
            .filter(|&&id| matches!(id, IMAGE | VISION_START | VISION_END))
            .count();
        match self.media.images.as_slice() {
            [] if media_ids == 0 => Ok(()),
            [img] if !img.is_video && img.grid_t == 1 && img.patch_size == 16
                && img.spatial_merge_size == 2 && img.temporal_patch_size == 2
                && img.patch_dim == 1536 && img.num_patches <= 1024
                && img.patches.iter().all(|p| p.is_finite()) => {
                let start = img.placeholder_index;
                let end = start + img.soft_token_count as usize;
                if start > 0 && tokens[start - 1] == VISION_START
                    && tokens.get(end) == Some(&VISION_END)
                    && tokens[start..end].iter().all(|&id| id == IMAGE)
                    && media_ids == end - start + 2 {
                    return Ok(());
                }
                Err("image patches must cover exactly the delimited image token span".into())
            }
            _ => Err("expected text or one still image with Qwen4 patch geometry and matching placeholders".into()),
        }
    }
}

fn validate_vision_tensors(specs: &[NativeTensorSpec]) -> Result<(), String> {
    let mut shapes = BTreeMap::new();
    for spec in specs {
        let Some(suffix) = ["model.visual.", "visual.", "vision_tower."]
            .iter()
            .find_map(|prefix| spec.name.strip_prefix(prefix))
        else {
            continue;
        };
        if spec.source_quantized
            || !matches!(
                spec.dtype,
                NativeTensorDataType::F16 | NativeTensorDataType::Bf16 | NativeTensorDataType::F32
            )
            || shapes.insert(suffix, spec.shape.as_slice()).is_some()
        {
            return Err(format!(
                "expected a unique dense vision tensor for {suffix}"
            ));
        }
    }
    if !matches!(
        shapes.remove("patch_embed.proj.weight"),
        Some([1152, 1536] | [1152, 3, 2, 16, 16] | [1152, 2, 16, 16, 3])
    ) {
        return Err("missing or invalid Qwen4 patch projection".into());
    }
    let mut require = |name: &str, shape: &[u64]| {
        if shapes.remove(name) == Some(shape) {
            Ok(())
        } else {
            Err(format!(
                "expected vision tensor {name} with shape {shape:?}"
            ))
        }
    };
    require("pos_embed.weight", &[2304, 1152])?;
    require("patch_embed.proj.bias", &[1152])?;
    for (prefix, rows, cols) in [
        ("merger.linear_fc1", 4608, 4608),
        ("merger.linear_fc2", 2048, 4608),
    ] {
        require(&format!("{prefix}.weight"), &[rows, cols])?;
        require(&format!("{prefix}.bias"), &[rows])?;
    }
    require("merger.norm.weight", &[1152])?;
    require("merger.norm.bias", &[1152])?;
    for layer in 0..27 {
        for (prefix, rows, cols) in [
            ("attn.qkv", 3456, 1152),
            ("attn.proj", 1152, 1152),
            ("mlp.linear_fc1", 4304, 1152),
            ("mlp.linear_fc2", 1152, 4304),
        ] {
            require(&format!("blocks.{layer}.{prefix}.weight"), &[rows, cols])?;
            require(&format!("blocks.{layer}.{prefix}.bias"), &[rows])?;
        }
        for suffix in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
            require(&format!("blocks.{layer}.{suffix}"), &[1152])?;
        }
    }
    if let Some(name) = shapes.keys().next() {
        return Err(format!("unexpected Qwen4 vision tensor {name}"));
    }
    Ok(())
}

pub(crate) fn greedy_id(logits: &[f32]) -> Result<u32, String> {
    if logits.len() != 248320 || !logits.iter().all(|v| v.is_finite()) {
        return Err("expected one finite Qwen4 vocabulary row".into());
    }
    let mut best = 0;
    for (index, &value) in logits.iter().enumerate().skip(1) {
        if value > logits[best] {
            best = index;
        }
    }
    if best > 248076 {
        return Err(format!("target selected an undefined tokenizer ID {best}"));
    }
    Ok(best as u32)
}

/// Counts from a completed bounded causal decoding request.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Dflash2Stats {
    pub rounds: usize,
    pub compared: usize,
    pub accepted: usize,
}

/// Each call starts with a fresh recurrent cache and n-gram history.
pub struct Qwen4MoeSession {
    trunk: Qwen4ExpWeights,
    vision: Option<Qwen3VlVisionWeights>,
    drafter: Option<crate::dflash2::causal_qwen4::CausalDrafter>,
    draft_stats: Option<Dflash2Stats>,
}

impl Qwen4MoeSession {
    /// Inspect the indexed pack and optional vision tower without opening a Metal device.
    pub fn check_pack(root: &Path, with_image: bool) -> Result<(), String> {
        Self::artifacts(root, with_image).map(|_| ())
    }

    fn artifacts(root: &Path, with_image: bool) -> Result<NativeModelArtifacts, String> {
        let artifacts = NativeModelArtifacts::open_qwen4_35b(root).map_err(|e| e.to_string())?;
        if with_image {
            validate_vision_tensors(&artifacts.manifest().tensors)?;
        }
        Ok(artifacts)
    }

    pub fn open(root: &Path, with_image: bool) -> Result<Self, String> {
        let artifacts = Self::artifacts(root, with_image)?;
        let vision = if with_image {
            Some(
                load_indexed_vision_tower(root)
                    .map_err(|e| e.to_string())?
                    .ok_or("no indexed Qwen4 vision tower in the target pack")?,
            )
        } else {
            None
        };
        let trunk = load_artifacts(&artifacts, None).map_err(|e| e.to_string())?;
        Ok(Self {
            trunk,
            vision,
            drafter: None,
            draft_stats: None,
        })
    }

    /// Opt in to the pinned local BF16 causal drafter for this text session.
    pub fn open_with_dflash2(root: &Path, draft: &Path) -> Result<Self, String> {
        let drafter = crate::dflash2::causal_qwen4::CausalDrafter::open(draft)?;
        let mut session = Self::open(root, false)?;
        session.drafter = Some(drafter);
        Ok(session)
    }

    pub fn last_dflash2_stats(&self) -> Option<Dflash2Stats> {
        self.draft_stats
    }

    pub fn generate(&mut self, request: &Qwen4MoeRequest) -> Result<Vec<u32>, String> {
        self.draft_stats = None;
        request.validate()?;
        if let Some(drafter) = &self.drafter {
            if !request.media.is_empty() {
                return Err("Qwen4 DFlash2 requires a text-only request".into());
            }
            let (ids, stats) =
                drafter.generate(&self.trunk, &request.token_ids, request.max_new_tokens)?;
            self.draft_stats = Some(stats);
            return Ok(ids);
        }
        // State stays local to this invocation and can never be restored into a different session.
        let mut state = Qwen4ExpState::new(&self.trunk, 0);
        let forward = |tokens: &[u32], state: &Qwen4ExpState| {
            qwen4_exp::forward_with_rows(
                &self.trunk,
                tokens,
                state,
                0,
                ProjectionBatchPolicy::Shared,
                LogitRows::Last,
            )
        };
        let mut output = if request.media.is_empty() {
            forward(&request.token_ids, &state)?
        } else {
            let vision = self
                .vision
                .as_ref()
                .ok_or("session was opened without vision weights")?;
            let (embedded, axes, delta) = qwen4_exp_visual_embeddings(
                vision,
                &self.trunk.token_embedding,
                self.trunk.layout.hidden_size(),
                &request.token_ids,
                &request.media,
            )
            .map_err(|e| e.to_string())?;
            state = state.with_media(Arc::new(
                Qwen4ExpMediaPositions::new(axes, delta, &vision.mrope_section)
                    .map_err(|e| e.to_string())?,
            ));
            qwen4_exp::forward_embedded_rows(
                &self.trunk,
                &request.token_ids,
                &embedded,
                &state,
                0,
                LogitRows::Last,
            )?
        };
        let mut generated = Vec::with_capacity(request.max_new_tokens);
        for step in 0..request.max_new_tokens {
            let row = astype(&output.logits, MlxDtype::Float32, None);
            try_eval(&[&row]).map_err(|e| e.to_string())?;
            let next = greedy_id(row.data_f32())?;
            if matches!(next, 248044 | 248046) {
                break;
            }
            generated.push(next);
            if step + 1 < request.max_new_tokens {
                output = forward(&[next], &output.state)?;
            }
        }
        Ok(generated)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn qwen4_moe_text_bounds_and_exact_request_schema() {
        let mut request = Qwen4MoeRequest {
            token_ids: vec![1; 384],
            max_new_tokens: 128,
            media: Default::default(),
        };
        assert!(request.validate().is_ok());
        request.token_ids.push(2);
        assert!(request.validate().is_err());
        for id in [IMAGE, VISION_START, VISION_END, 248057, 248077] {
            request.token_ids = vec![id];
            assert!(request.validate().is_err(), "{id}");
        }
        request.token_ids = vec![1];
        request.max_new_tokens = usize::MAX;
        assert!(request.validate().is_err());
        assert!(
            serde_json::from_value::<Qwen4MoeRequest>(
                json!({"token_ids":[1],"max_new_tokens":1,"drafter":"v1"})
            )
            .is_err()
        );
    }

    #[test]
    fn qwen4_moe_image_requires_exact_geometry_and_delimiters() {
        let mut request: Qwen4MoeRequest = serde_json::from_value(json!({
            "token_ids":[VISION_START, IMAGE, VISION_END], "max_new_tokens":1,
            "media":{"images":[{"placeholder_index":1,"soft_token_count":1,"patches":vec![0f32; 6144],
                "num_patches":4,"patch_dim":1536,"width":32,"height":32,"patch_size":16,"spatial_merge_size":2}]}
        })).unwrap();
        assert!(request.validate().is_ok());
        request.token_ids.push(IMAGE);
        assert!(request.validate().is_err());
        request.token_ids.pop();
        request.media.images[0].patches[0] = f32::NAN;
        assert!(request.validate().is_err());
        request.media.images[0].patches[0] = 0.;
        request.media.images[0].is_video = true;
        assert!(request.validate().is_err());
    }

    #[test]
    fn qwen4_moe_greedy_rejects_padding_and_nonfinite_rows() {
        let mut logits = vec![0.; 248320];
        logits[3] = 2.;
        logits[4] = 2.;
        assert_eq!(greedy_id(&logits).unwrap(), 3);
        logits[248077] = 3.;
        assert!(greedy_id(&logits).is_err());
        logits[248077] = f32::NAN;
        assert!(greedy_id(&logits).is_err());
        assert!(greedy_id(&logits[..248076]).is_err());
    }
}
