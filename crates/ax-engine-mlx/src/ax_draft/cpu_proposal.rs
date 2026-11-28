//! Accelerate-backed single-position scorer for the opt-in AX Draft route.

use mlx_sys::{MlxArray, MlxDtype, astype, contiguous, transpose, try_eval};

use super::AxDraft;

// Float32 matvec reductions on Metal and Accelerate can round differently.
// Route ambiguous margins (including tied winners) through the Metal scorer.
const MARGIN_GUARD: f32 = 0.001;

struct Matrix {
    values: Vec<f32>,
    rows: usize,
    columns: usize,
}

impl Matrix {
    fn new(stored_transposed: &MlxArray) -> Result<Self, String> {
        let matrix = transpose(stored_transposed, &[1, 0], None);
        let shape = matrix.shape();
        let [rows, columns] = shape.as_slice() else {
            return Err("expected a two-dimensional AX Draft matrix".into());
        };
        let (rows, columns) = (*rows as usize, *columns as usize);
        let values = copy_f32(&matrix)?;
        if rows == 0 || columns == 0 || rows.checked_mul(columns) != Some(values.len()) {
            return Err("invalid AX Draft matrix size".into());
        }
        Ok(Self {
            values,
            rows,
            columns,
        })
    }

    fn apply(&self, input: &[f32]) -> Vec<f32> {
        debug_assert_eq!(input.len(), self.columns);
        let mut output = vec![0.0; self.rows];
        mlx_sys::accelerate::matvec(&self.values, input, &mut output);
        output
    }
}

fn copy_f32(input: &MlxArray) -> Result<Vec<f32>, String> {
    let output = contiguous(&astype(input, MlxDtype::Float32, None), None);
    try_eval(&[&output])?;
    Ok(output.data_f32().to_vec())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(super) struct CpuProposal {
    context: Matrix,
    mix: Matrix,
    output: Matrix,
    depth_down: Matrix,
    depth_up: Matrix,
    anchor: Vec<f32>,
    depth: Vec<f32>,
    gate: Vec<f32>,
    mix_bias: Vec<f32>,
    output_bias: Vec<f32>,
}

impl CpuProposal {
    pub(super) fn new(draft: &AxDraft) -> Result<Self, String> {
        let adapter = draft
            .depth_adapter
            .as_ref()
            .ok_or("CPU proposal requires a v3 draft")?;
        Ok(Self {
            context: Matrix::new(&draft.context)?,
            mix: Matrix::new(&draft.mix)?,
            output: Matrix::new(&draft.output)?,
            depth_down: Matrix::new(&adapter.down)?,
            depth_up: Matrix::new(&adapter.up)?,
            anchor: copy_f32(&draft.anchor)?,
            depth: copy_f32(&draft.depth)?,
            gate: copy_f32(&adapter.gate)?,
            mix_bias: copy_f32(&draft.mix_bias)?,
            output_bias: copy_f32(&draft.output_bias)?,
        })
    }

    /// `None` uses the reference scorer, and `Some(None)` abstains.
    pub(super) fn decide(
        &self,
        hidden: &MlxArray,
        anchor: usize,
        feature_blocks: usize,
        minimum: f32,
    ) -> Result<Option<Option<usize>>, String> {
        let mut normalized = copy_f32(hidden)?;
        let block_width = normalized.len() / feature_blocks;
        for block in normalized.chunks_exact_mut(block_width) {
            let mean = block.iter().map(|x| x * x).sum::<f32>() / block_width as f32;
            let scale = (mean + 1e-5).sqrt().recip();
            for x in block {
                *x *= scale;
            }
        }
        let mut context = self.context.apply(&normalized);
        let width = context.len();
        for (x, bias) in context
            .iter_mut()
            .zip(&self.anchor[anchor * width..][..width])
        {
            *x += bias;
        }
        let mix = self.mix.apply(&context);
        for ((x, value), bias) in context.iter_mut().zip(mix).zip(&self.mix_bias) {
            *x += silu(value + bias);
        }

        let mut down = self.depth_down.apply(&context);
        for (x, gate) in down.iter_mut().zip(&self.gate) {
            *x = silu(*x) * gate;
        }
        let up = self.depth_up.apply(&down);
        for ((x, value), depth) in context.iter_mut().zip(up).zip(&self.depth) {
            *x = silu((*x + depth) + value);
        }

        let logits = self.output.apply(&context);
        let (mut best, mut high, mut second) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for (index, (value, bias)) in logits.into_iter().zip(&self.output_bias).enumerate() {
            let score = value + bias;
            if !score.is_finite() {
                return Ok(None);
            }
            if score > high {
                second = high;
                high = score;
                best = index;
            } else if score > second {
                second = score;
            }
        }
        let margin = high - second;
        if !margin.is_finite() || margin <= MARGIN_GUARD || (margin - minimum).abs() <= MARGIN_GUARD
        {
            return Ok(None);
        }
        Ok(Some((margin >= minimum).then_some(best)))
    }
}
