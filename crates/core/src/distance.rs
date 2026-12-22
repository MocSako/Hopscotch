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
}
