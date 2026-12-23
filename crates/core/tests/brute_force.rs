use proptest::prelude::*;
use vectorforge::{BruteForce, Index, Metric};

/// Up to 60 vectors and one query, all with the same dimension.
///
/// Small whole numbers make equal distances common and keep every sum exact.
fn vectors_and_query() -> impl Strategy<Value = (Vec<Vec<f32>>, Vec<f32>)> {
    (1usize..40).prop_flat_map(|dim| {
        let vector = prop::collection::vec((-3i8..=3).prop_map(f32::from), dim);
        (prop::collection::vec(vector.clone(), 0..60), vector)
    })
}

fn build(metric: Metric, dim: usize, vectors: &[Vec<f32>]) -> BruteForce {
    let mut index = BruteForce::new(dim, metric).unwrap();
    for vector in vectors {
        index.insert(vector).unwrap();
    }
    index
}

fn is_zero(vector: &[f32]) -> bool {
    vector.iter().all(|&x| x == 0.0)
}

proptest! {
    #[test]
    fn l2_equals_a_full_sort((vectors, query) in vectors_and_query(), k in 0usize..70) {
        let mut expected: Vec<(u32, f32)> = (0..)
            .zip(&vectors)
            .map(|(id, v)| (id, v.iter().zip(&query).map(|(x, y)| (x - y) * (x - y)).sum()))
            .collect();
        expected.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        expected.truncate(k);

        let index = build(Metric::L2, query.len(), &vectors);
        prop_assert_eq!(index.search(&query, k, 0).unwrap(), expected);
    }

    #[test]
    fn cosine_distances_equal_a_full_sort((mut vectors, query) in vectors_and_query(), k in 0usize..70) {
        prop_assume!(!is_zero(&query));
        vectors.retain(|v| !is_zero(v));

        let dot = |a: &[f32], b: &[f32]| -> f64 {
            a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
        };
        let mut expected: Vec<f64> = vectors
            .iter()
            .map(|v| 1.0 - dot(v, &query) / (dot(v, v) * dot(&query, &query)).sqrt())
            .collect();
        expected.sort_by(f64::total_cmp);
        expected.truncate(k);

        let hits = build(Metric::Cosine, query.len(), &vectors).search(&query, k, 0).unwrap();
        prop_assert_eq!(hits.len(), expected.len());
        for ((_, distance), expected) in hits.into_iter().zip(expected) {
            prop_assert!((f64::from(distance) - expected).abs() < 1e-5);
        }
    }
}
