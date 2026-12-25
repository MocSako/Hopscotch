use std::path::{Path, PathBuf};
use std::process::{self, Command, Output};
use std::{env, fs};

/// A new directory under the system's temporary one, removed when dropped.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = env::temp_dir().join(format!("vf-{}-{name}", process::id()));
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

    fn read(&self, name: &str) -> String {
        fs::read_to_string(self.0.join(name)).unwrap()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn vf(dir: &Path, args: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vf"))
        .current_dir(dir)
        .args(args.split(' '))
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
    let output = stdout(vf(&dir.0, args));
    assert!(output.starts_with("Indexed 50 vectors in "), "{output}");

    let report: serde_json::Value = serde_json::from_str(&dir.read("build.json")).unwrap();
    assert_eq!(report["vectors"], 50);
    assert_eq!(report["metric"], "l2");
    assert_eq!(report["m"], 16);
    assert_eq!(report["vector_bytes"], 50 * 2 * 4);
    assert_eq!(report["unreachable"], 0);

    let hits = stdout(vf(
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
    let output = stdout(vf(&dir.0, args));
    assert!(output.starts_with("Indexed 20 vectors in "), "{output}");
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
        let output = vf(&dir.0, args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success());
        assert!(stderr.contains(expected), "{stderr}");
    }
}
