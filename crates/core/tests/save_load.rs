mod common;

use std::path::PathBuf;
use std::{fs, process};

use common::{build, recall, uniform_vectors};
use vectorforge::{Error, Hnsw, Index, Metric, Params};

/// A file in the system's temporary directory, removed when dropped.
struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        let name = format!("vectorforge-{}-{name}.vfx", process::id());
        TempFile(std::env::temp_dir().join(name))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn saved_bytes(index: &Hnsw, name: &str) -> Vec<u8> {
    let file = TempFile::new(name);
    index.save(&file.0).unwrap();
    fs::read(&file.0).unwrap()
}

fn load_bytes(bytes: &[u8], name: &str) -> Result<Hnsw, Error> {
    let file = TempFile::new(name);
    fs::write(&file.0, bytes).unwrap();
    Hnsw::load(&file.0)
}

/// Forty vectors of dimension 3 with few links, so there are upper layers.
fn small_index() -> Hnsw {
    let params = Params {
        m: 2,
        ..Params::default()
    };
    build(&uniform_vectors(40, 3, 1), params).0
}

fn error_after(name: &str, change: impl FnOnce(&mut Vec<u8>)) -> String {
    let mut bytes = saved_bytes(&small_index(), name);
    change(&mut bytes);
    match load_bytes(&bytes, name) {
        Ok(_) => panic!("loaded a damaged file"),
        Err(error) => error.to_string(),
    }
}

#[test]
fn a_loaded_index_gives_identical_results() {
    let (index, _) = build(&uniform_vectors(5_000, 32, 2), Params::default());
    let loaded = load_bytes(&saved_bytes(&index, "same"), "same").unwrap();
    assert_eq!(loaded.len(), 5_000);
    assert_eq!(loaded.dim(), 32);
    for query in uniform_vectors(100, 32, 3) {
        let hits = index.search(&query, 10, 50).unwrap();
        assert_eq!(loaded.search(&query, 10, 50).unwrap(), hits);
    }
}

#[test]
fn inserting_after_a_load_continues_the_same_graph() {
    let vectors = uniform_vectors(10_000, 16, 4);
    let (whole, _) = build(&vectors, Params::default());
    let (half, _) = build(&vectors[..5_000], Params::default());
    let mut resumed = load_bytes(&saved_bytes(&half, "resume"), "resume").unwrap();
    for vector in &vectors[5_000..] {
        resumed.insert(vector).unwrap();
    }
    // The file holds the whole graph, so equal files mean equal graphs.
    assert!(saved_bytes(&resumed, "resumed") == saved_bytes(&whole, "whole"));
}

#[test]
fn a_cosine_index_keeps_its_metric() {
    let params = Params {
        metric: Metric::Cosine,
        ..Params::default()
    };
    let (index, exact) = build(&uniform_vectors(2_000, 16, 5), params);
    let loaded = load_bytes(&saved_bytes(&index, "cosine"), "cosine").unwrap();
    assert_eq!(loaded.metric(), Metric::Cosine);
    let queries = uniform_vectors(100, 16, 6);
    assert_eq!(recall(&loaded, &exact, &queries, 10, 2_000), 1.0);
}

#[test]
fn an_empty_index_can_be_saved() {
    let index = Hnsw::new(3, Params::default()).unwrap();
    let mut loaded = load_bytes(&saved_bytes(&index, "empty"), "empty").unwrap();
    assert!(loaded.is_empty());
    assert_eq!(loaded.insert(&[1.0, 2.0, 3.0]).unwrap(), 0);
}

#[test]
fn a_missing_file_is_an_io_error() {
    let result = Hnsw::load(&TempFile::new("missing").0);
    assert!(matches!(result, Err(Error::Io(_))));
}

#[test]
fn rejects_a_file_cut_off_anywhere() {
    let bytes = saved_bytes(&small_index(), "cut");
    for len in 0..bytes.len() {
        let result = load_bytes(&bytes[..len], "cut");
        assert!(matches!(result, Err(Error::Format(_))), "{len} bytes");
    }
}

#[test]
fn rejects_unknown_headers() {
    let put = |at: usize, value: u32| {
        move |bytes: &mut Vec<u8>| bytes[at..at + 4].copy_from_slice(&value.to_le_bytes())
    };
    let magic = error_after("magic", |bytes| bytes[0] = b'X');
    assert_eq!(magic, "malformed file: index is not a VectorForge index");
    let version = error_after("version", put(4, 2));
    assert_eq!(version, "malformed file: version 2 is not supported");
    let metric = error_after("metric", put(8, 7));
    assert_eq!(metric, "malformed file: metric 7 is not known");
    let m = error_after("m", put(24, 1));
    assert_eq!(m, "invalid parameters: m must be from 2 to 127");
}

#[test]
fn a_corrupt_node_count_fails_without_a_huge_allocation() {
    let error = error_after("count", |bytes| bytes[16..24].fill(0xff));
    assert_eq!(
        error,
        "malformed file: index is too short for its node count"
    );
}

#[test]
fn rejects_links_to_missing_nodes() {
    // The file ends with a link of the last node.
    let error = error_after("link", |bytes| {
        let at = bytes.len() - 4;
        bytes[at..].copy_from_slice(&40u32.to_le_bytes());
    });
    assert!(
        error.ends_with("links to 40, which does not exist"),
        "{error}"
    );
}

#[test]
fn rejects_extra_bytes() {
    let error = error_after("extra", |bytes| bytes.push(0));
    assert_eq!(error, "malformed file: index has extra bytes at the end");
}

#[test]
fn a_damaged_byte_never_causes_a_panic() {
    let bytes = saved_bytes(&small_index(), "flip");
    for at in 0..bytes.len() {
        for flip in [0x01, 0x80, 0xff] {
            let mut bytes = bytes.clone();
            bytes[at] ^= flip;
            // Some damage, such as a changed seed or vector, cannot be seen.
            if let Ok(mut index) = load_bytes(&bytes, "flip") {
                let query = vec![0.5; index.dim()];
                index.search(&query, 5, 10).unwrap();
                index.insert(&query).unwrap();
            }
        }
    }
}
