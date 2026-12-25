mod common;

use std::thread;

use common::{build, recall};
use proptest::prelude::*;
use rand_chacha::ChaCha12Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use vectorforge::{Hnsw, Index, Metric, Params};

/// `n` vectors with every value uniform in [0, 1).
fn uniform_vectors(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut value = || (rng.next_u32() >> 8) as f32 / (1 << 24) as f32;
    (0..n)
        .map(|_| (0..dim).map(|_| value()).collect())
        .collect()
}

#[test]
fn graph_stays_valid_and_connected_after_every_insert() {
    let vectors = uniform_vectors(1_000, 16, 1);
    let mut index = Hnsw::new(16, Params::default()).unwrap();
    for (n, vector) in vectors.iter().enumerate() {
        index.insert(vector).unwrap();
        assert_eq!(index.check_invariants(), Ok(()), "after insert {n}");
        assert_eq!(index.unreachable_count(), 0, "after insert {n}");
    }
}

#[test]
fn repeated_vectors_stay_reachable() {
    let mut index = Hnsw::new(16, Params::default()).unwrap();
    for vector in uniform_vectors(1_000, 16, 5) {
        for _ in 0..3 {
            index.insert(&vector).unwrap();
        }
    }
    assert_eq!(index.check_invariants(), Ok(()));
    assert_eq!(index.unreachable_count(), 0);
}

#[test]
fn every_vector_finds_itself() {
    let vectors = uniform_vectors(1_000, 16, 2);
    let (index, _) = build(&vectors, Params::default());
    for (id, vector) in (0..).zip(&vectors) {
        assert_eq!(index.search(vector, 1, 50).unwrap(), [(id, 0.0)]);
    }
}

#[test]
fn recall_at_10_on_10k_uniform_vectors_is_at_least_95_percent_at_ef_320() {
    let vectors = uniform_vectors(10_000, 128, 3);
    let queries = uniform_vectors(200, 128, 4);
    let (index, exact) = build(&vectors, Params::default());
    let recall = recall(&index, &exact, &queries, 10, 320);
    assert!(recall >= 0.95, "recall {recall}");
}

#[test]
fn threads_sharing_an_index_get_the_same_answers() {
    let vectors = uniform_vectors(2_000, 16, 6);
    let queries = uniform_vectors(200, 16, 7);
    let (index, _) = build(&vectors, Params::default());
    let search_all = || -> Vec<_> {
        let hits = queries.iter().map(|q| index.search(q, 10, 50).unwrap());
        hits.collect()
    };
    let expected = search_all();
    thread::scope(|scope| {
        let threads: Vec<_> = (0..8).map(|_| scope.spawn(search_all)).collect();
        for thread in threads {
            assert_eq!(thread.join().unwrap(), expected);
        }
    });
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn recall_is_perfect_when_ef_covers_every_vector(
        n in 1usize..=500,
        dim in 2usize..40,
        seed: u64,
        cosine: bool,
    ) {
        let metric = if cosine { Metric::Cosine } else { Metric::L2 };
        let vectors = uniform_vectors(n, dim, seed);
        let queries = uniform_vectors(10, dim, seed ^ 1);
        let (index, exact) = build(&vectors, Params { metric, ..Params::default() });
        for query in &queries {
            prop_assert_eq!(index.search(query, 10, n).unwrap(), exact.search(query, 10, 0).unwrap());
        }
    }
}
