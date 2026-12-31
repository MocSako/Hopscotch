use std::path::{Path, PathBuf};
use std::process::{self, Command, Output};
use std::{env, fs};

/// A new directory under the system's temporary one, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = env::temp_dir().join(format!("hopscotch-{}-{name}", process::id()));
        fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn write_fvecs(&self, name: &str, vectors: &[Vec<f32>]) {
        let bytes = vectors.iter().flat_map(|vector| {
            let dim = (vector.len() as u32).to_le_bytes();
            let values = vector.iter().flat_map(|x| x.to_le_bytes());
            dim.into_iter().chain(values).collect::<Vec<u8>>()
        });
        fs::write(self.0.join(name), bytes.collect::<Vec<u8>>()).unwrap();
    }

    fn write_ivecs(&self, name: &str, lists: &[Vec<u32>]) {
        let bytes = lists.iter().flat_map(|list| {
            let values = [list.len() as u32].into_iter().chain(list.iter().copied());
            values.flat_map(u32::to_le_bytes).collect::<Vec<u8>>()
        });
        fs::write(self.0.join(name), bytes.collect::<Vec<u8>>()).unwrap();
    }

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join(name)).unwrap()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn hopscotch(dir: &Path, args: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_hopscotch"))
        .current_dir(dir)
        .args(args.split_whitespace())
        .output()
        .unwrap()
}

fn stdout(output: Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    String::from_utf8(output.stdout).unwrap()
}

/// Points (0, 0), (1, 0), (2, 0) and so on.
fn line(n: usize) -> Vec<Vec<f32>> {
    (0..n).map(|i| vec![i as f32, 0.0]).collect()
}

#[test]
fn builds_an_index_and_searches_it() {
    let dir = TempDir::new("search");
    dir.write_fvecs("base.fvecs", &line(50));
    dir.write_fvecs("query.fvecs", &[vec![7.0, 0.0], vec![30.0, 1.0]]);
    let args = "build --data base.fvecs --out line.vfx --report build.json";
    let output = stdout(hopscotch(&dir.0, args));
    assert!(output.starts_with("Indexed 50 vectors in "), "{output}");

    let report: serde_json::Value = serde_json::from_str(&dir.read("build.json")).unwrap();
    assert_eq!(report["vectors"], 50);
    assert_eq!(report["metric"], "l2");
    assert_eq!(report["m"], 16);
    assert_eq!(report["vector_bytes"], 50 * 2 * 4);
    assert_eq!(report["unreachable"], 0);

    let hits = stdout(hopscotch(
        &dir.0,
        "search --index line.vfx --query query.fvecs --k 1",
    ));
    assert_eq!(hits, "query\trank\tid\tdistance\n0\t1\t7\t0\n1\t1\t30\t1\n");
}

#[test]
fn builds_from_the_first_vectors_only() {
    let dir = TempDir::new("limit");
    dir.write_fvecs("base.fvecs", &line(50));
    let args = "build --data base.fvecs --out line.vfx --limit 20 --metric l2";
    let output = stdout(hopscotch(&dir.0, args));
    assert!(output.starts_with("Indexed 20 vectors in "), "{output}");
}

#[test]
fn bench_writes_a_row_for_each_ef() {
    let dir = TempDir::new("bench");
    dir.write_fvecs("base.fvecs", &line(50));
    dir.write_fvecs("query.fvecs", &[vec![0.0, 0.0], vec![49.0, 0.0]]);
    // The second list is wrong on purpose: its farthest neighbor is node 49
    // itself, so only one of the two hits is close enough.
    dir.write_ivecs("truth.ivecs", &[vec![0, 1], vec![48, 49]]);
    stdout(hopscotch(&dir.0, "build --data base.fvecs --out line.vfx"));
    let args = "bench --index line.vfx --data base.fvecs --queries query.fvecs \
                --truth truth.ivecs --k 2 --sweep 10,20 --out results";
    stdout(hopscotch(&dir.0, args));

    let csv = dir.read("results/sweep.csv");
    let rows: Vec<Vec<&str>> = csv.lines().map(|row| row.split(',').collect()).collect();
    assert_eq!(
        rows[0],
        ["ef", "recall", "p50_us", "p99_us", "mean_us", "qps"]
    );
    assert_eq!(rows[1][..2], ["10", "0.75000"]);
    assert_eq!(rows[2][..2], ["20", "0.75000"]);
    assert_eq!(rows.len(), 3);
    let json: serde_json::Value =
        serde_json::from_str(&dir.read("results/brute_force.json")).unwrap();
    assert_eq!(json["queries"], 2);
}

#[test]
fn bench_rejects_data_the_index_was_not_built_from() {
    let dir = TempDir::new("mismatch");
    dir.write_fvecs("base.fvecs", &line(50));
    dir.write_fvecs("other.fvecs", &line(40));
    dir.write_ivecs("truth.ivecs", &[vec![0]]);
    dir.write_fvecs("query.fvecs", &[vec![0.0, 0.0]]);
    stdout(hopscotch(&dir.0, "build --data base.fvecs --out line.vfx"));
    let args =
        "bench --index line.vfx --data other.fvecs --queries query.fvecs --truth truth.ivecs --k 1";
    let output = hopscotch(&dir.0, args);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("was not built from other.fvecs"),
        "{stderr}"
    );
}

#[test]
fn errors_name_the_file() {
    let dir = TempDir::new("errors");
    fs::write(dir.0.join("empty.fvecs"), []).unwrap();
    fs::write(dir.0.join("bad.vfx"), "not an index").unwrap();
    for (args, expected) in [
        ("build --data none.fvecs --out x.vfx", "reading none.fvecs"),
        (
            "build --data empty.fvecs --out x.vfx",
            "empty.fvecs has no vectors",
        ),
        (
            "search --index bad.vfx --query empty.fvecs",
            "loading bad.vfx",
        ),
    ] {
        let output = hopscotch(&dir.0, args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(stderr.contains(expected), "{stderr}");
    }
}
