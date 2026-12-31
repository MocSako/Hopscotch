use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, ensure};
use hopscotch::vecs::{open_fvecs, open_ivecs};
use hopscotch::{BruteForce, Error, Hnsw, Index};
use serde::Serialize;

/// Measure recall and speed at several values of ef, on one thread.
///
/// Writes `sweep.csv`, and the time of exact search to `brute_force.json`.
#[derive(clap::Args)]
pub struct Args {
    /// Index saved by `hopscotch build`.
    #[arg(long)]
    index: PathBuf,
    /// The vectors the index was built from.
    #[arg(long)]
    data: PathBuf,
    /// Queries, in an .fvecs file.
    #[arg(long)]
    queries: PathBuf,
    /// True nearest neighbors of each query, in an .ivecs file.
    #[arg(long)]
    truth: PathBuf,
    /// Directory for the results.
    #[arg(long, default_value = "results")]
    out: PathBuf,
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u64).range(1..))]
    k: u64,
    #[arg(long, value_delimiter = ',', default_value = "10,20,40,80,160,320,640")]
    sweep: Vec<usize>,
    /// Queries to time exact search on, because it is slow.
    #[arg(long, default_value_t = 1_000)]
    brute_force_queries: usize,
}

#[derive(Serialize)]
struct BruteForceReport {
    queries: usize,
    mean_ms: f64,
}

/// The results for one value of ef.
struct Row {
    recall: f64,
    p50_us: f64,
    p99_us: f64,
    mean_us: f64,
    qps: f64,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let k = args.k as usize;
    let index =
        Hnsw::load(&args.index).with_context(|| format!("loading {}", args.index.display()))?;
    let data = read_all(&args.data, open_fvecs)?;
    let queries = read_all(&args.queries, open_fvecs)?;
    let truth = read_all(&args.truth, open_ivecs)?;
    ensure!(
        data.len() == index.len() && data.iter().all(|v| v.len() == index.dim()),
        "the index was not built from {}",
        args.data.display()
    );
    ensure!(!queries.is_empty(), "there are no queries");
    ensure!(
        queries.len() == truth.len(),
        "{} queries, but true neighbors for {}",
        queries.len(),
        truth.len()
    );
    ensure!(
        truth.iter().all(|ids| ids.len() >= k),
        "the truth file has fewer than {k} neighbors per query"
    );
    fs::create_dir_all(&args.out)?;

    let metric = index.metric();
    let mut limits = Vec::with_capacity(queries.len());
    for (query, ids) in queries.iter().zip(&truth) {
        // The farthest true neighbor sets how close a hit has to be.
        let id = ids[k - 1];
        let neighbor = data
            .get(id as usize)
            .with_context(|| format!("true neighbor {id} is not in the data"))?;
        limits.push(metric.distance(query, neighbor)?);
    }
    let mut exact = BruteForce::new(index.dim(), metric)?;
    for vector in &data {
        exact.insert(vector)?;
    }

    let sample = &queries[..queries.len().min(args.brute_force_queries.max(1))];
    let (times, _) = time_pass(&exact, sample, k, 0)?;
    let brute_force = BruteForceReport {
        queries: sample.len(),
        mean_ms: mean(&times).as_secs_f64() * 1e3,
    };
    println!("Exact search: {:.3} ms per query", brute_force.mean_ms);
    let json = serde_json::to_string_pretty(&brute_force)? + "\n";
    fs::write(args.out.join("brute_force.json"), json)?;
    // Free both copies of the vectors before timing the index.
    drop((data, exact));

    let mut csv = BufWriter::new(File::create(args.out.join("sweep.csv"))?);
    writeln!(csv, "ef,recall,p50_us,p99_us,mean_us,qps")?;
    println!("    ef  recall@{k:<3}  p50 us   p99 us      QPS");
    for &ef in &args.sweep {
        let row = measure(&index, &queries, &limits, k, ef)?;
        println!(
            "{ef:>6}  {:<10.4} {:>7.1}  {:>7.1}  {:>7.0}",
            row.recall, row.p50_us, row.p99_us, row.qps
        );
        writeln!(
            csv,
            "{ef},{:.5},{:.2},{:.2},{:.2},{:.1}",
            row.recall, row.p50_us, row.p99_us, row.mean_us, row.qps
        )?;
    }
    csv.flush()?;
    Ok(())
}

/// Reads every vector of a file.
fn read_all<T, I>(path: &Path, open: fn(PathBuf) -> Result<I, Error>) -> anyhow::Result<Vec<T>>
where
    I: Iterator<Item = Result<T, Error>>,
{
    open(path.into())
        .and_then(|vectors| vectors.collect())
        .with_context(|| format!("reading {}", path.display()))
}

type Hits = Vec<(u32, f32)>;

/// Runs every query once, timing each.
fn time_pass(
    index: &impl Index,
    queries: &[Vec<f32>],
    k: usize,
    ef: usize,
) -> anyhow::Result<(Vec<Duration>, Vec<Hits>)> {
    let mut times = Vec::with_capacity(queries.len());
    let mut all_hits = Vec::with_capacity(queries.len());
    for query in queries {
        let start = Instant::now();
        let hits = index.search(query, k, ef)?;
        times.push(start.elapsed());
        all_hits.push(hits);
    }
    Ok((times, all_hits))
}

/// Runs one warmup pass and three timed ones, and reports the median pass.
fn measure(
    index: &Hnsw,
    queries: &[Vec<f32>],
    limits: &[f32],
    k: usize,
    ef: usize,
) -> anyhow::Result<Row> {
    let (_, hits) = time_pass(index, queries, k, ef)?;
    let mut passes = Vec::new();
    for _ in 0..3 {
        passes.push(time_pass(index, queries, k, ef)?.0);
    }
    passes.sort_by_key(|times| times.iter().sum::<Duration>());
    let mut times = passes.swap_remove(1);
    times.sort_unstable();
    let mean = mean(&times);
    Ok(Row {
        recall: recall(&hits, limits, k),
        p50_us: micros(percentile(&times, 50)),
        p99_us: micros(percentile(&times, 99)),
        mean_us: micros(mean),
        qps: 1.0 / mean.as_secs_f64(),
    })
}

/// The mean share of the true `k` nearest neighbors that were found.
///
/// `limits` holds the distance of each query's `k`-th true neighbor. Hits are
/// matched by distance, not by id, because a different vector at the same
/// distance is just as correct.
fn recall(hits: &[Hits], limits: &[f32], k: usize) -> f64 {
    let found: usize = hits
        .iter()
        .zip(limits)
        .map(|(hits, &limit)| hits.iter().filter(|hit| hit.1 <= limit).count())
        .sum();
    found as f64 / (hits.len() * k) as f64
}

/// The smallest time that at least `percent` percent of the times are within.
fn percentile(sorted: &[Duration], percent: usize) -> Duration {
    sorted[(sorted.len() * percent).div_ceil(100) - 1]
}

fn mean(times: &[Duration]) -> Duration {
    times.iter().sum::<Duration>() / times.len() as u32
}

fn micros(time: Duration) -> f64 {
    time.as_secs_f64() * 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_matches_a_hand_checked_case() {
        // k = 2. The first query finds both, the second only one of the two.
        let hits = [vec![(4, 1.0), (7, 2.0)], vec![(1, 0.5), (3, 9.0)]];
        assert_eq!(recall(&hits, &[2.0, 3.0], 2), 0.75);
    }

    #[test]
    fn recall_counts_missing_hits_against_the_index() {
        assert_eq!(recall(&[vec![(4, 1.0)]], &[2.0], 2), 0.5);
        assert_eq!(recall(&[vec![]], &[2.0], 2), 0.0);
    }

    #[test]
    fn percentiles_use_the_nearest_rank() {
        let times: Vec<Duration> = (1..=200).map(Duration::from_micros).collect();
        assert_eq!(percentile(&times, 50), Duration::from_micros(100));
        assert_eq!(percentile(&times, 99), Duration::from_micros(198));
        assert_eq!(percentile(&times[..1], 50), Duration::from_micros(1));
        assert_eq!(percentile(&times[..1], 99), Duration::from_micros(1));
    }
}
