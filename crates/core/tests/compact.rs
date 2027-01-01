mod common;

use common::{build, uniform_vectors};
use hopscotch::{Compact, Error, Hnsw, Index, Metric, Params};

/// Vectors around zero, so that their directions differ.
fn vectors(n: usize, dim: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut vectors = uniform_vectors(n, dim, seed);
    vectors.iter_mut().flatten().for_each(|x| *x -= 0.5);
    vectors
}

fn cosine(m: usize) -> Params {
    Params {
        m,
        metric: Metric::Cosine,
        ..Params::default()
    }
}

/// Forty vectors of dimension 3 with few links, so there are upper layers and
/// each vector ends with half a byte.
fn small_index() -> Vec<u8> {
    let (index, _) = build(&vectors(40, 3, 1), cosine(2));
    index.to_compact().unwrap()
}

#[test]
fn finds_most_of_what_the_full_index_finds() {
    let (index, _) = build(&vectors(5_000, 64, 2), cosine(16));
    let bytes = index.to_compact().unwrap();
    // 160 KB of vectors instead of 1,280 KB, and under 2 bytes per link.
    assert!(bytes.len() < 160_000 + 330_000, "{} bytes", bytes.len());
    let compact = Compact::from_bytes(&bytes).unwrap();
    assert_eq!((compact.len(), compact.dim()), (5_000, 64));

    let mut shared = 0;
    for query in vectors(100, 64, 3) {
        let expected = index.search(&query, 10, 200).unwrap();
        let hits = compact.search(&query, 10, 200).unwrap();
        assert!(hits.is_sorted_by(|a, b| a.1 <= b.1));
        for (id, distance) in hits {
            if let Some(hit) = expected.iter().find(|hit| hit.0 == id) {
                assert!((distance - hit.1).abs() < 0.05);
                shared += 1;
            }
        }
    }
    assert!(shared >= 850, "{shared} of 1,000");
}

#[test]
fn returns_every_vector_when_k_exceeds_the_count() {
    let compact = Compact::from_bytes(&small_index()).unwrap();
    assert_eq!(compact.search(&[1.0, 0.0, 0.0], 50, 0).unwrap().len(), 40);
    assert_eq!(compact.search(&[1.0, 0.0, 0.0], 0, 10).unwrap(), []);
}

#[test]
fn search_checks_the_query() {
    let compact = Compact::from_bytes(&small_index()).unwrap();
    assert!(matches!(
        compact.search(&[1.0], 1, 10),
        Err(Error::Dimension { .. })
    ));
    assert!(matches!(
        compact.search(&[0.0; 3], 1, 10),
        Err(Error::ZeroVector)
    ));
}

#[test]
fn only_a_cosine_index_with_vectors_can_be_compacted() {
    let (l2, _) = build(&vectors(10, 3, 1), Params::default());
    let empty = Hnsw::new(3, cosine(16)).unwrap();
    for index in [l2, empty] {
        assert!(matches!(index.to_compact(), Err(Error::InvalidParams(_))));
    }
}

#[test]
fn rejects_bytes_cut_off_anywhere_and_extra_ones() {
    let mut bytes = small_index();
    for len in 0..bytes.len() {
        let result = Compact::from_bytes(&bytes[..len]);
        assert!(matches!(result, Err(Error::Format(_))), "{len} bytes");
    }
    bytes.push(0);
    assert!(Compact::from_bytes(&bytes).is_err());
}

#[test]
fn a_damaged_byte_never_causes_a_panic() {
    let bytes = small_index();
    for at in 0..bytes.len() {
        for flip in [0x01, 0x80, 0xff] {
            let mut bytes = bytes.clone();
            bytes[at] ^= flip;
            if let Ok(compact) = Compact::from_bytes(&bytes) {
                let query = vec![0.5; compact.dim()];
                compact.search(&query, 5, 10).unwrap();
            }
        }
    }
}
