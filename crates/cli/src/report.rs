use std::fs::{self, File};
use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::chart::{self, Series};

/// Combine the benchmark results into `summary.json` and draw the chart.
#[derive(clap::Args)]
pub struct Args {
    /// Directory that holds the results.
    #[arg(long, default_value = "results")]
    results: PathBuf,
    /// The recall that sets the operating point.
    #[arg(long, default_value_t = 0.95)]
    target_recall: f64,
}

#[derive(Clone, Deserialize, Serialize)]
struct Row {
    ef: usize,
    recall: f64,
    p50_us: f64,
    p99_us: f64,
    mean_us: f64,
    qps: f64,
}

#[derive(Deserialize)]
struct HnswlibRow {
    ef: usize,
    recall: f64,
    qps: f64,
}

#[derive(Deserialize)]
struct BruteForce {
    mean_ms: f64,
}

#[derive(Serialize)]
struct Summary {
    build: Value,
    brute_force: Value,
    /// The smallest ef that reaches the target recall.
    operating_point: OperatingPoint,
    sweep: Vec<Row>,
    hnswlib_build: Value,
    hnswlib: Vec<Comparison>,
}

#[derive(Serialize)]
struct OperatingPoint {
    target_recall: f64,
    #[serde(flatten)]
    row: Row,
    /// Mean time of exact search over the mean time of this row.
    speedup: f64,
}

#[derive(Debug, PartialEq, Serialize)]
struct Comparison {
    ef: usize,
    recall: f64,
    qps: f64,
    /// VectorForge's recall minus hnswlib's.
    recall_gap: f64,
    /// VectorForge's queries per second over hnswlib's.
    qps_ratio: f64,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let dir = &args.results;
    let sweep: Vec<Row> = read_csv(&dir.join("sweep.csv"))?;
    let hnswlib: Vec<HnswlibRow> = read_csv(&dir.join("hnswlib.csv"))?;
    let brute_force: Value = read_json(&dir.join("brute_force.json"))?;
    let BruteForce { mean_ms } = BruteForce::deserialize(&brute_force)?;

    let row = operating_point(&sweep, args.target_recall)
        .with_context(|| format!("no ef reaches recall {}", args.target_recall))?;
    let speedup = mean_ms * 1e3 / row.mean_us;
    println!(
        "ef {}: recall {:.4}, p50 {:.0} us, p99 {:.0} us, {:.0} QPS, {speedup:.0}x faster than exact search",
        row.ef, row.recall, row.p50_us, row.p99_us, row.qps
    );

    let points = |rows: &mut dyn Iterator<Item = (f64, f64)>| rows.collect::<Vec<_>>();
    let svg = chart::draw(&[
        Series {
            name: "VectorForge",
            points: points(&mut sweep.iter().map(|row| (row.recall, row.qps))),
        },
        Series {
            name: "hnswlib",
            points: points(&mut hnswlib.iter().map(|row| (row.recall, row.qps))),
        },
    ]);
    write(&dir.join("recall_qps.svg"), &svg)?;

    let summary = Summary {
        build: read_json(&dir.join("build.json"))?,
        brute_force,
        operating_point: OperatingPoint {
            target_recall: args.target_recall,
            row: row.clone(),
            speedup,
        },
        hnswlib_build: read_json(&dir.join("hnswlib_build.json"))?,
        hnswlib: compare(&sweep, &hnswlib),
        sweep,
    };
    let json = serde_json::to_string_pretty(&summary)? + "\n";
    write(&dir.join("summary.json"), &json)
}

fn operating_point(sweep: &[Row], target_recall: f64) -> Option<&Row> {
    let good_enough = sweep.iter().filter(|row| row.recall >= target_recall);
    good_enough.min_by_key(|row| row.ef)
}

/// Pairs up the rows that both libraries ran.
fn compare(sweep: &[Row], hnswlib: &[HnswlibRow]) -> Vec<Comparison> {
    let pairs = hnswlib
        .iter()
        .filter_map(|theirs| Some((sweep.iter().find(|ours| ours.ef == theirs.ef)?, theirs)));
    pairs
        .map(|(ours, theirs)| Comparison {
            ef: theirs.ef,
            recall: theirs.recall,
            qps: theirs.qps,
            recall_gap: ours.recall - theirs.recall,
            qps_ratio: ours.qps / theirs.qps,
        })
        .collect()
}

fn read_csv<T: DeserializeOwned>(path: &Path) -> anyhow::Result<Vec<T>> {
    let reading = || format!("reading {}", path.display());
    let mut reader = csv::Reader::from_path(path).with_context(reading)?;
    let rows = reader.deserialize().collect::<Result<_, _>>();
    rows.with_context(reading)
}

fn read_json(path: &Path) -> anyhow::Result<Value> {
    let reading = || format!("reading {}", path.display());
    let file = File::open(path).with_context(reading)?;
    serde_json::from_reader(file).with_context(reading)
}

fn write(path: &Path, text: &str) -> anyhow::Result<()> {
    fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(ef: usize, recall: f64, qps: f64) -> Row {
        Row {
            ef,
            recall,
            p50_us: 0.0,
            p99_us: 0.0,
            mean_us: 0.0,
            qps,
        }
    }

    #[test]
    fn the_operating_point_is_the_smallest_ef_that_is_good_enough() {
        let sweep = [row(40, 0.97, 1.0), row(10, 0.8, 4.0), row(20, 0.95, 2.0)];
        assert_eq!(operating_point(&sweep, 0.95).unwrap().ef, 20);
        assert!(operating_point(&sweep, 0.99).is_none());
    }

    #[test]
    fn compares_rows_with_the_same_ef() {
        let sweep = [row(10, 0.75, 100.0), row(20, 1.0, 50.0)];
        let hnswlib = [
            HnswlibRow {
                ef: 10,
                recall: 0.5,
                qps: 200.0,
            },
            HnswlibRow {
                ef: 99,
                recall: 1.0,
                qps: 1.0,
            },
        ];
        let expected = Comparison {
            ef: 10,
            recall: 0.5,
            qps: 200.0,
            recall_gap: 0.25,
            qps_ratio: 0.5,
        };
        assert_eq!(compare(&sweep, &hnswlib), [expected]);
    }
}
