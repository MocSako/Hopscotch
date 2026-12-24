use vectorforge::{BruteForce, Hnsw, Index, Params};

pub fn build(vectors: &[Vec<f32>], params: Params) -> (Hnsw, BruteForce) {
    let dim = vectors[0].len();
    let mut hnsw = Hnsw::new(dim, params).unwrap();
    let mut exact = BruteForce::new(dim, params.metric).unwrap();
    for vector in vectors {
        hnsw.insert(vector).unwrap();
        exact.insert(vector).unwrap();
    }
    (hnsw, exact)
}

/// The mean share of the true `k` nearest that `index` returns.
///
/// Hits are matched by distance, not by id, because a different vector at the
/// same distance is just as correct.
pub fn recall(index: &Hnsw, exact: &BruteForce, queries: &[Vec<f32>], k: usize, ef: usize) -> f64 {
    let mut found = 0;
    let mut wanted = 0;
    for query in queries {
        let truth = exact.search(query, k, 0).unwrap();
        let farthest = truth.last().unwrap().1;
        let hits = index.search(query, k, ef).unwrap();
        found += hits.iter().filter(|hit| hit.1 <= farthest).count();
        wanted += truth.len();
    }
    found as f64 / wanted as f64
}
