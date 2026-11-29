//! Score a prompt for resident draft admission using token counts or its final resident hidden row.

use mlx_sys::{MlxDtype, load_safetensors, try_eval};
use std::path::Path;

const BINS: usize = 4096;

pub(crate) struct ResidentGate {
    weight: Vec<f32>,
    offset: f32,
}

impl ResidentGate {
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let mut tensors = load_safetensors(path, None)?;
        let weight = tensors
            .remove("weight")
            .ok_or("resident gate lacks weight")?;
        let offset = tensors
            .remove("offset")
            .ok_or("resident gate lacks offset")?;
        if !tensors.is_empty()
            || weight.shape() != [(2 * BINS) as i32]
            || offset.shape() != [1]
            || weight.dtype() != MlxDtype::Float32
            || offset.dtype() != MlxDtype::Float32
        {
            return Err("invalid resident gate layout".into());
        }
        try_eval(&[&weight, &offset])?;
        let gate = Self {
            weight: weight.data_f32().to_vec(),
            offset: offset.data_f32()[0],
        };
        if !gate.offset.is_finite() || gate.weight.iter().any(|x| !x.is_finite()) {
            return Err("non-finite resident gate weight".into());
        }
        Ok(gate)
    }

    fn contribution(tokens: &[u32], weights: &[f32]) -> f64 {
        if tokens.is_empty() {
            return 0.0;
        }
        let mut counts = [0usize; BINS];
        for &token in tokens {
            counts[token as usize % BINS] += 1;
        }
        let dot: f64 = counts
            .iter()
            .zip(weights)
            .filter(|(n, _)| **n > 0)
            .map(|(&n, &w)| (n as f64).sqrt() * f64::from(w))
            .sum();
        dot / (tokens.len() as f64).sqrt()
    }

    pub(crate) fn score(&self, prompt: &[u32]) -> f64 {
        let suffix = &prompt[prompt.len().saturating_sub(32)..];
        let (global, recent) = self.weight.split_at(BINS);
        Self::contribution(prompt, global)
            + Self::contribution(suffix, recent)
            + f64::from(self.offset)
    }

    pub(crate) fn use_resident(&self, prompt: &[u32]) -> bool {
        let score = self.score(prompt);
        let resident = !prompt.is_empty() && score >= 0.0;
        tracing::info!(target: "ax_engine_mlx::runner", resident, score, "AX Draft prefill route");
        resident
    }
}

pub(super) struct ContextGate {
    weight: Vec<f32>,
    offset: f32,
}

impl ContextGate {
    pub(super) fn load(path: &Path, width: usize) -> Result<Self, String> {
        let mut tensors = load_safetensors(path, None)?;
        let weight = tensors
            .remove("weight")
            .ok_or("resident context gate lacks weight")?;
        let offset = tensors
            .remove("offset")
            .ok_or("resident context gate lacks offset")?;
        if !tensors.is_empty()
            || weight.shape() != [width as i32]
            || offset.shape() != [1]
            || weight.dtype() != MlxDtype::Float32
            || offset.dtype() != MlxDtype::Float32
        {
            return Err("invalid resident context gate layout".into());
        }
        try_eval(&[&weight, &offset])?;
        let gate = Self {
            weight: weight.data_f32().to_vec(),
            offset: offset.data_f32()[0],
        };
        if !gate.offset.is_finite() || gate.weight.iter().any(|x| !x.is_finite()) {
            return Err("non-finite resident context gate weight".into());
        }
        Ok(gate)
    }

    pub(super) fn score(&self, hidden: &mlx_sys::MlxArray) -> Result<f64, String> {
        let row = mlx_sys::contiguous(&mlx_sys::astype(hidden, MlxDtype::Float32, None), None);
        try_eval(&[&row])?;
        self.score_row(row.data_f32())
    }

    fn score_row(&self, row: &[f32]) -> Result<f64, String> {
        if row.len() != self.weight.len() {
            return Err("unexpected resident context gate feature width".into());
        }
        let mut dot = 0.0;
        let mut norm_squared = 0.0;
        for (&x, &weight) in row.iter().zip(&self.weight) {
            let x = f64::from(x);
            dot += x * f64::from(weight);
            norm_squared += x * x;
        }
        let score = dot / norm_squared.sqrt().max(1e-8) + f64::from(self.offset);
        if !score.is_finite() {
            return Err("non-finite resident context gate score".into());
        }
        Ok(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_score_uses_the_normalized_final_row() {
        let gate = ContextGate {
            weight: vec![1.0, -2.0],
            offset: 0.25,
        };
        assert_eq!(gate.score_row(&[3.0, 4.0]).unwrap(), -0.75);
        assert_eq!(gate.score_row(&[6.0, 8.0]).unwrap(), -0.75);
        assert_eq!(gate.score_row(&[0.0, 0.0]).unwrap(), 0.25);
        assert!(gate.score_row(&[1.0]).is_err());
        assert!(gate.score_row(&[f32::NAN, 1.0]).is_err());
    }

    #[test]
    fn routing_uses_colliding_counts_and_only_the_last_32_for_the_suffix() {
        let mut weight = vec![0.0; BINS * 2];
        weight[5] = 1.0;
        weight[BINS + 5] = 2.0;
        let mut gate = ResidentGate {
            weight,
            offset: -2.99,
        };
        assert!(gate.use_resident(&[5, BINS as u32 + 5]));
        assert!(!gate.use_resident(&[]));
        let mut prompt = vec![5];
        prompt.extend([6; 32]);
        let expected = 1.0 / 33.0_f32.sqrt();
        gate.offset = -expected + 0.0001;
        assert!(gate.use_resident(&prompt));
        gate.offset = -expected - 0.0001;
        assert!(!gate.use_resident(&prompt));
    }
}
