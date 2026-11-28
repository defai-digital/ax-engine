use serde::Deserialize;
use std::{fs::File, io::BufReader, path::Path};

#[derive(Deserialize)]
pub(super) struct WidthModel {
    center: [f64; 3],
    scale: [f64; 3],
    coefficients: [[f64; 4]; 4],
    cost_ms: [[f64; 5]; 5],
    token_value_ms: f64,
}

impl WidthModel {
    pub(super) fn load(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let model: Self = serde_json::from_reader(BufReader::new(File::open(path)?))?;
        if model.scale.iter().any(|&n| n <= 0.0)
            || model.cost_ms.iter().flatten().any(|&n| n <= 0.0)
            || model.token_value_ms <= 0.0
        {
            return Err("invalid resident width model".into());
        }
        Ok(model)
    }

    pub(super) fn width(
        &self,
        margin: f32,
        probability: f32,
        position: usize,
        cap: usize,
    ) -> usize {
        if cap <= 1 || !margin.is_finite() || !probability.is_finite() || probability <= 0.0 {
            return cap.min(1);
        }
        let raw = [
            f64::from(margin).ln_1p(),
            f64::from(probability).ln().max(-12.0),
            position.min(64) as f64 / 64.0,
        ];
        let features = [
            1.0,
            (raw[0] - self.center[0]) / self.scale[0],
            (raw[1] - self.center[1]) / self.scale[1],
            (raw[2] - self.center[2]) / self.scale[2],
        ];
        let mut survival = 1.0;
        let mut outcomes = [0.0; 5];
        for (depth, probability) in outcomes[..4].iter_mut().enumerate() {
            let score: f64 = features
                .iter()
                .zip(self.coefficients.iter())
                .map(|(a, b)| a * b[depth])
                .sum();
            let next = survival / (1.0 + (-score.clamp(-25.0, 25.0)).exp());
            *probability = survival - next;
            survival = next;
        }
        outcomes[4] = survival;
        let utility = |width: usize| -> f64 {
            outcomes
                .iter()
                .enumerate()
                .map(|(hit, p)| {
                    let accepted = hit.min(width);
                    p * (self.cost_ms[width][accepted]
                        - self.token_value_ms * (accepted + 1) as f64)
                })
                .sum()
        };
        (1..=cap.min(4))
            .min_by(|&a, &b| utility(a).total_cmp(&utility(b)))
            .unwrap_or(1)
    }
}
