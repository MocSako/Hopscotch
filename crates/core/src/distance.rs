use std::borrow::Cow;

use crate::Error;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Squared Euclidean distance. Skipping the square root keeps the order.
    L2 = 0,
    /// 1 minus the cosine similarity.
    Cosine = 1,
}

impl Metric {
    /// The distance between two vectors, as a search would report it.
    pub fn distance(self, a: &[f32], b: &[f32]) -> Result<f32, Error> {
        let a = self.prepare(a, a.len())?;
        let b = self.prepare(b, a.len())?;
        Ok(self.rescale(l2_squared(&a, &b)))
    }

    /// Checks a vector and puts it in the form the index stores and compares.
    ///
    /// Cosine vectors are scaled to unit length. Squared L2 between unit
    /// vectors orders them by cosine similarity, so [`l2_squared`] serves both
    /// metrics.
    pub(crate) fn prepare(self, vector: &[f32], dim: usize) -> Result<Cow<'_, [f32]>, Error> {
        if vector.len() != dim {
            return Err(Error::Dimension {
                expected: dim,
                actual: vector.len(),
            });
        }
        if !vector.iter().all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }
        match self {
            Metric::L2 => Ok(Cow::Borrowed(vector)),
            Metric::Cosine => {
                // The square of a large or tiny f32 only fits in an f64.
                let norm = vector
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum::<f64>()
                    .sqrt();
                if norm == 0.0 {
                    return Err(Error::ZeroVector);
                }
                let unit = vector.iter().map(|&x| (f64::from(x) / norm) as f32);
                Ok(Cow::Owned(unit.collect()))
            }
        }
    }

    /// Converts squared L2 between prepared vectors to this metric's distance.
    pub(crate) fn rescale(self, distance: f32) -> f32 {
        match self {
            Metric::L2 => distance,
            // |a - b|^2 = 2 - 2 cos(a, b) when a and b have unit length.
            Metric::Cosine => distance / 2.0,
        }
    }
}

/// Squared Euclidean distance between two vectors of the same length.
///
/// Rust never reorders float additions, so one running sum cannot be
/// vectorized. Sixteen separate sums can.
pub fn l2_squared(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut lanes = [0.0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| (x - y) * (x - y))
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..16 {
            let d = x[i] - y[i];
            lanes[i] += d * d;
        }
    }
    lanes.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        Metric::Cosine.distance(a, b).unwrap()
    }

    #[test]
    fn l2_matches_a_hand_computed_value() {
        // 3^2 + 4^2 + 0^2
        assert_eq!(l2_squared(&[1.0, 2.0, 3.0], &[4.0, 6.0, 3.0]), 25.0);
    }

    #[test]
    fn l2_counts_every_element_at_any_dimension() {
        // Lengths on both sides of one and two 16-element chunks.
        for dim in [1, 15, 16, 17, 31, 32, 33, 128] {
            let a: Vec<f32> = (0..dim).map(|i| i as f32).collect();
            let b = vec![0.0; dim];
            let expected: usize = (0..dim).map(|i| i * i).sum();
            assert_eq!(l2_squared(&a, &b), expected as f32, "dim {dim}");
        }
    }

    #[test]
    fn l2_of_a_vector_with_itself_is_zero() {
        let v: Vec<f32> = (0..20).map(|i| i as f32 * 0.1).collect();
        assert_eq!(l2_squared(&v, &v), 0.0);
    }

    #[test]
    fn cosine_matches_hand_computed_values() {
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(close(cosine(&[1.0, 0.0], &[5.0, 0.0]), 0.0));
        assert!(close(cosine(&[1.0, 0.0], &[0.0, 2.0]), 1.0));
        assert!(close(cosine(&[1.0, 0.0], &[-3.0, 0.0]), 2.0));
        // cos = (3*4 + 4*3) / (5*5) = 0.96
        assert!(close(cosine(&[3.0, 4.0], &[4.0, 3.0]), 0.04));
    }

    #[test]
    fn cosine_handles_values_whose_squares_overflow_or_vanish() {
        assert!(cosine(&[f32::MAX, 0.0], &[1.0, 0.0]).abs() < 1e-6);
        assert!(cosine(&[1e-30, 0.0], &[1.0, 0.0]).abs() < 1e-6);
    }

    #[test]
    fn distance_rejects_vectors_of_different_lengths() {
        let result = Metric::L2.distance(&[1.0, 2.0], &[1.0]);
        assert!(matches!(result, Err(Error::Dimension { .. })));
    }

    #[test]
    fn prepare_rejects_the_wrong_dimension() {
        let result = Metric::L2.prepare(&[1.0, 2.0], 3);
        assert!(matches!(
            result,
            Err(Error::Dimension {
                expected: 3,
                actual: 2
            })
        ));
    }

    #[test]
    fn prepare_rejects_nan_and_infinity() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for metric in [Metric::L2, Metric::Cosine] {
                assert!(matches!(
                    metric.prepare(&[1.0, bad], 2),
                    Err(Error::NonFinite)
                ));
            }
        }
    }

    #[test]
    fn only_cosine_rejects_the_zero_vector() {
        assert!(Metric::L2.prepare(&[0.0, 0.0], 2).is_ok());
        assert!(matches!(
            Metric::Cosine.prepare(&[0.0, 0.0], 2),
            Err(Error::ZeroVector)
        ));
    }
}
