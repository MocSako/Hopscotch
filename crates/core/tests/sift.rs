//! Checks against SIFT1M, which is too large for git.
//!
//! Download it from <http://corpus-texmex.irisa.fr>, put `sift_base.fvecs`,
//! `sift_query.fvecs` and `sift_groundtruth.ivecs` in `data/sift`, then run
//! `cargo test --release --test sift -- --ignored --nocapture`.

mod common;

use std::path::PathBuf;
use std::thread;

use common::{build, recall};
use vectorforge::vecs::{open_fvecs, open_ivecs};
use vectorforge::{BruteForce, Index, Metric, Params, l2_squared};

fn path(file: &str) -> PathBuf {
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/sift");
    PathBuf::from(data).join(file)
}

fn read_fvecs(file: &str, n: usize) -> Vec<Vec<f32>> {
    let vectors = open_fvecs(path(file)).unwrap().take(n);
    vectors.collect::<Result<_, _>>().unwrap()
}

#[test]
#[ignore = "needs SIFT1M in data/sift"]
fn brute_force_distances_match_the_ground_truth() {
    let base = read_fvecs("sift_base.fvecs", usize::MAX);
    let queries = read_fvecs("sift_query.fvecs", 1_000);
    let truth: Vec<Vec<u32>> = open_ivecs(path("sift_groundtruth.ivecs"))
        .unwrap()
        .take(queries.len())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(base.len(), 1_000_000);

    let mut index = BruteForce::new(128, Metric::L2).unwrap();
    for vector in &base {
        index.insert(vector).unwrap();
    }

    let check = &|query: &[f32], truth: &[u32]| {
        // Compare distances, not ids, because ties can come in either order.
        let expected: Vec<f32> = truth
            .iter()
            .map(|&id| l2_squared(query, &base[id as usize]))
            .collect();
        let hits = index.search(query, truth.len(), 0).unwrap();
        let distances: Vec<f32> = hits.iter().map(|hit| hit.1).collect();
        assert_eq!(distances, expected);
    };
    let threads = thread::available_parallelism().unwrap().get();
    let chunk = queries.len().div_ceil(threads);
    thread::scope(|scope| {
        for (queries, truth) in queries.chunks(chunk).zip(truth.chunks(chunk)) {
            scope.spawn(move || {
                for (query, truth) in queries.iter().zip(truth) {
                    check(query, truth);
                }
            });
        }
    });
}

#[test]
#[ignore = "needs SIFT1M in data/sift"]
fn recall_at_10_on_the_10k_subset_is_at_least_90_percent_at_ef_20() {
    let base = read_fvecs("sift_base.fvecs", 10_000);
    let queries = read_fvecs("sift_query.fvecs", 1_000);
    let (index, exact) = build(&base, Params::default());
    println!("unreachable: {}", index.unreachable_count());

    let recall_at = |ef| recall(&index, &exact, &queries, 10, ef);
    for ef in [10, 20, 40, 80, 160, 320, 640] {
        println!("ef {ef}: recall@10 {:.4}", recall_at(ef));
    }
    assert!(recall_at(20) >= 0.90);
}
