//! Target-conditioned residual before the resident drafter's quantized readout.

use mlx_sys::{
    MlxArray, MlxDtype, add, astype, load_safetensors, matmul, multiply, reshape, rms_norm, take,
    try_eval,
};
use std::path::Path;

use super::ids;

pub(super) struct ResidentAdapter {
    hidden: MlxArray,
    target: MlxArray,
    project: MlxArray,
    depth: MlxArray,
}

impl ResidentAdapter {
    pub(super) fn load(
        path: &Path,
        hidden_size: usize,
        target_size: usize,
    ) -> Result<Self, String> {
        let mut weights = load_safetensors(path, None)?;
        let mut remove = |name: &str| {
            weights
                .remove(name)
                .ok_or_else(|| format!("resident adapter lacks {name}"))
        };
        let model = Self {
            hidden: remove("hidden")?,
            target: remove("target")?,
            project: remove("project")?,
            depth: remove("depth")?,
        };
        let rank = model.hidden.shape().get(1).copied().unwrap_or_default();
        let expected = [
            (&model.hidden, [hidden_size as i32, rank]),
            (&model.target, [target_size as i32, rank]),
            (&model.project, [rank, hidden_size as i32]),
            (&model.depth, [3, rank]),
        ];
        if !(1..=64).contains(&rank)
            || !weights.is_empty()
            || expected
                .iter()
                .any(|(x, shape)| x.shape() != *shape || x.dtype() != MlxDtype::Float32)
        {
            return Err("invalid resident adapter tensor layout".into());
        }
        for (x, _) in expected {
            try_eval(&[x])?;
            if x.data_f32().iter().any(|v| !v.is_finite()) {
                return Err("non-finite resident adapter weight".into());
            }
        }
        Ok(model)
    }

    pub(super) fn context(&self, history: &MlxArray) -> MlxArray {
        let history = reshape(history, &[1, self.target.shape()[0]], None);
        let latent = matmul(&normalized(&history), &self.target, None);
        multiply(&latent, &self.depth, None)
    }

    pub(super) fn adjust(&self, hidden: &MlxArray, context: &MlxArray, step: usize) -> MlxArray {
        let local = matmul(&normalized(hidden), &self.hidden, None);
        let history = take(context, &ids(&[step as u32]), 0, None);
        let delta = matmul(&add(&local, &history, None), &self.project, None);
        let adjusted = add(&astype(hidden, MlxDtype::Float32, None), &delta, None);
        astype(&adjusted, hidden.dtype(), None)
    }
}

fn normalized(x: &MlxArray) -> MlxArray {
    rms_norm(&astype(x, MlxDtype::Float32, None), None, 1e-5, None)
}
