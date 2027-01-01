//! all-MiniLM-L6-v2: a small BERT that turns text into a vector.

use std::f32::consts::FRAC_1_SQRT_2;

/// Length of the vectors the model makes.
pub const DIM: usize = 384;
/// The most word pieces the model can read.
pub const MAX_TOKENS: usize = 512;
const VOCAB: usize = 30_522;
const LAYERS: usize = 6;
const HEADS: usize = 12;
const HEAD_DIM: usize = DIM / HEADS;
const INNER_DIM: usize = 4 * DIM;

/// Where [`Model::load`] gets its weights. Every matrix is stored by row.
pub trait Weights {
    fn vector(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String>;
    fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix, String>;
}

/// A matrix with 8 bits per value and one scale per row.
pub struct Matrix {
    pub cols: usize,
    pub scales: Vec<f32>,
    pub values: Vec<i8>,
}

impl Matrix {
    fn row(&self, row: usize) -> impl Iterator<Item = f32> {
        let scale = self.scales[row];
        let values = &self.values[row * self.cols..][..self.cols];
        values.iter().map(move |&value| f32::from(value) * scale)
    }
}

pub struct Model {
    words: Matrix,
    positions: Matrix,
    /// Marks a token as part of the first text. The demo never has a second.
    segment: Vec<f32>,
    norm: Norm,
    layers: Vec<Layer>,
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attention_out: Linear,
    attention_norm: Norm,
    widen: Linear,
    narrow: Linear,
    norm: Norm,
}

impl Model {
    pub fn load(weights: &mut impl Weights) -> Result<Self, String> {
        let words = weights.matrix("embeddings.word_embeddings.weight", VOCAB, DIM)?;
        let name = "embeddings.position_embeddings.weight";
        let positions = weights.matrix(name, MAX_TOKENS, DIM)?;
        let mut segment = weights.vector("embeddings.token_type_embeddings.weight", 2 * DIM)?;
        segment.truncate(DIM);
        let norm = Norm::load(weights, "embeddings.LayerNorm")?;
        let layers = (0..LAYERS).map(|i| Layer::load(weights, &format!("encoder.layer.{i}")));
        Ok(Model {
            words,
            positions,
            segment,
            norm,
            layers: layers.collect::<Result<_, _>>()?,
        })
    }

    /// Returns a vector of length 1 for a text's tokens.
    pub fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        // One row of DIM values per token.
        let mut hidden = Vec::with_capacity(tokens.len() * DIM);
        for (position, &token) in tokens.iter().enumerate() {
            let word = self.words.row(token as usize);
            let sums = word.zip(self.positions.row(position)).zip(&self.segment);
            hidden.extend(sums.map(|((word, position), segment)| word + position + segment));
        }
        self.norm.apply(&mut hidden);
        for layer in &self.layers {
            layer.apply(&mut hidden);
        }

        let mut mean = vec![0.0; DIM];
        for row in hidden.chunks(DIM) {
            add(&mut mean, row);
        }
        let length = dot(&mean, &mean).sqrt();
        mean.iter_mut().for_each(|x| *x /= length);
        mean
    }
}

impl Layer {
    fn load(weights: &mut impl Weights, name: &str) -> Result<Self, String> {
        let mut linear = |part: &str, from, to| {
            let name = format!("{name}.{part}");
            Linear::load(weights, &name, from, to)
        };
        Ok(Layer {
            query: linear("attention.self.query", DIM, DIM)?,
            key: linear("attention.self.key", DIM, DIM)?,
            value: linear("attention.self.value", DIM, DIM)?,
            attention_out: linear("attention.output.dense", DIM, DIM)?,
            widen: linear("intermediate.dense", DIM, INNER_DIM)?,
            narrow: linear("output.dense", INNER_DIM, DIM)?,
            attention_norm: Norm::load(weights, &format!("{name}.attention.output.LayerNorm"))?,
            norm: Norm::load(weights, &format!("{name}.output.LayerNorm"))?,
        })
    }

    fn apply(&self, hidden: &mut [f32]) {
        let attended = self.attention_out.apply(&self.attend(hidden));
        add(hidden, &attended);
        self.attention_norm.apply(hidden);

        let mut wide = self.widen.apply(hidden);
        wide.iter_mut().for_each(|x| *x = gelu(*x));
        add(hidden, &self.narrow.apply(&wide));
        self.norm.apply(hidden);
    }

    /// Replaces each token's row with a mix of all rows. Each head mixes its
    /// own slice of the values, by how well the tokens' queries and keys match.
    fn attend(&self, hidden: &[f32]) -> Vec<f32> {
        let queries = self.query.apply(hidden);
        let keys = self.key.apply(hidden);
        let values = self.value.apply(hidden);
        let mut mixed = vec![0.0; hidden.len()];
        for (query, mixed) in queries.chunks(DIM).zip(mixed.chunks_mut(DIM)) {
            for head in 0..HEADS {
                let slice = head * HEAD_DIM..(head + 1) * HEAD_DIM;
                let scores = keys.chunks(DIM).map(|key| {
                    dot(&query[slice.clone()], &key[slice.clone()]) / (HEAD_DIM as f32).sqrt()
                });
                let shares = softmax(scores.collect());
                for (share, value) in shares.iter().zip(values.chunks(DIM)) {
                    let parts = mixed[slice.clone()].iter_mut().zip(&value[slice.clone()]);
                    parts.for_each(|(mixed, value)| *mixed += share * value);
                }
            }
        }
        mixed
    }
}

struct Linear {
    weights: Vec<f32>, // one row per output
    bias: Vec<f32>,
    inputs: usize,
}

impl Linear {
    fn load(
        weights: &mut impl Weights,
        name: &str,
        from: usize,
        to: usize,
    ) -> Result<Self, String> {
        let matrix = weights.matrix(&format!("{name}.weight"), to, from)?;
        Ok(Linear {
            weights: (0..to).flat_map(|row| matrix.row(row)).collect(),
            bias: weights.vector(&format!("{name}.bias"), to)?,
            inputs: from,
        })
    }

    fn apply(&self, rows: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(rows.len() / self.inputs * self.bias.len());
        for row in rows.chunks_exact(self.inputs) {
            let weights = self.weights.chunks_exact(self.inputs);
            out.extend(weights.zip(&self.bias).map(|(w, bias)| dot(w, row) + bias));
        }
        out
    }
}

struct Norm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

impl Norm {
    fn load(weights: &mut impl Weights, name: &str) -> Result<Self, String> {
        Ok(Norm {
            scale: weights.vector(&format!("{name}.weight"), DIM)?,
            shift: weights.vector(&format!("{name}.bias"), DIM)?,
        })
    }

    /// Gives each row a mean of 0 and a variance of 1, then scales and shifts it.
    fn apply(&self, rows: &mut [f32]) {
        let len = self.scale.len();
        for row in rows.chunks_exact_mut(len) {
            let mean = row.iter().sum::<f32>() / len as f32;
            let variance = row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / len as f32;
            let deviation = (variance + 1e-12).sqrt();
            for ((x, scale), shift) in row.iter_mut().zip(&self.scale).zip(&self.shift) {
                *x = (*x - mean) / deviation * scale + shift;
            }
        }
    }
}

fn add(to: &mut [f32], from: &[f32]) {
    to.iter_mut().zip(from).for_each(|(a, b)| *a += b);
}

/// Sixteen separate sums, so that the compiler can vectorize it.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert!(a.len() == b.len() && a.len().is_multiple_of(16));
    let mut lanes = [0.0; 16];
    let (a, b) = (a.as_chunks::<16>().0, b.as_chunks::<16>().0);
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            lanes[i] += a[i] * b[i];
        }
    }
    lanes.iter().sum()
}

fn softmax(mut scores: Vec<f32>) -> Vec<f32> {
    // Subtracting the largest score keeps the exponentials from overflowing.
    let largest = scores.iter().copied().fold(f32::MIN, f32::max);
    scores.iter_mut().for_each(|x| *x = (*x - largest).exp());
    let sum: f32 = scores.iter().sum();
    scores.iter_mut().for_each(|x| *x /= sum);
    scores
}

/// `x` times the chance that a standard normal value is below `x`.
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))
}

/// The error function, by formula 7.1.26 of Abramowitz and Stegun. It is off by
/// 1.5e-7 at most.
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let sum =
        0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4)));
    (1.0 - t * sum * (-x * x).exp()).copysign(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{actual:?} is not {expected:?}");
        }
    }

    #[test]
    fn gelu_matches_known_values() {
        let actual = [-1.0, 0.0, 0.5, 2.0].map(gelu);
        assert_close(&actual, &[-0.158_655_25, 0.0, 0.345_731_23, 1.954_499_7]);
    }

    #[test]
    fn softmax_survives_large_scores() {
        assert_close(&softmax(vec![1000.0, 1000.0]), &[0.5, 0.5]);
        let third = 3f32.ln();
        assert_close(&softmax(vec![0.0, third]), &[0.25, 0.75]);
    }

    #[test]
    fn norm_works_on_each_row() {
        let norm = Norm {
            scale: vec![1.0, 2.0],
            shift: vec![0.0, 0.5],
        };
        let mut rows = [1.0, 3.0, 10.0, 0.0];
        norm.apply(&mut rows);
        assert_close(&rows, &[-1.0, 2.5, 1.0, -1.5]);
    }

    #[test]
    fn linear_multiplies_each_row() {
        let mut weights = vec![0.0; 32];
        weights[0] = 2.0; // output 0 is twice input 0
        weights[31] = 1.0; // output 1 is input 15
        let linear = Linear {
            weights,
            bias: vec![1.0, 0.0],
            inputs: 16,
        };
        let row: Vec<f32> = (1..=16).map(|x| x as f32).collect();
        assert_eq!(linear.apply(&row), [3.0, 16.0]);
    }
}
