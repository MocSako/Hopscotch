use rand_chacha::ChaCha12Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

/// Picks the top layer of a node: `floor(-ln(u) / ln(m))` for `u` in (0, 1].
///
/// Each layer then holds about `1 / m` of the nodes of the layer below. The
/// level depends only on the seed and the id, so there is no generator state to
/// save with the index, and inserting after a load continues the same graph.
pub(super) fn level_for(seed: u64, id: u32, m: usize) -> usize {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    rng.set_stream(u64::from(id));
    // The top 53 bits fill an f64 exactly. Adding 1 rules out ln(0).
    let u = ((rng.next_u64() >> 11) + 1) as f64 / (1u64 << 53) as f64;
    (-u.ln() / (m as f64).ln()) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_level(m: usize) -> f64 {
        let n = 100_000;
        let total: usize = (0..n).map(|id| level_for(42, id, m)).sum();
        total as f64 / f64::from(n)
    }

    #[test]
    fn mean_level_is_near_one_over_m_minus_one() {
        for m in [2, 16, 127] {
            let expected = 1.0 / (m as f64 - 1.0);
            let mean = mean_level(m);
            // Over 4 standard errors at each of these values of m.
            assert!(
                (mean - expected).abs() < 0.02 * expected.sqrt(),
                "m {m}: mean {mean}, expected {expected}"
            );
        }
    }

    #[test]
    fn depends_only_on_the_seed_and_id() {
        let levels = |seed| -> Vec<usize> { (0..1000).map(|id| level_for(seed, id, 4)).collect() };
        assert_eq!(levels(1), levels(1));
        assert_ne!(levels(1), levels(2));
    }

    #[test]
    fn levels_never_change_between_releases() {
        // Saved indexes rely on this when vectors are added after a load.
        let levels: Vec<usize> = (0..16).map(|id| level_for(42, id, 2)).collect();
        assert_eq!(levels, [0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1]);
    }
}
