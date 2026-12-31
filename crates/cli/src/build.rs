use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, bail};
use clap::ValueEnum;
use serde::Serialize;
use vectorforge::vecs::open_fvecs;
use vectorforge::{Hnsw, Index, Metric, Params};

use crate::machine::{Machine, resident_bytes};

/// Build an index from an .fvecs file and save it.
#[derive(clap::Args)]
pub struct Args {
    /// Vectors to index.
    #[arg(long)]
    data: PathBuf,
    /// Where to save the index.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, value_enum, default_value = "l2")]
    metric: MetricArg,
    /// Links a new node makes per layer.
    #[arg(long, default_value_t = Params::default().m)]
    m: usize,
    /// Candidates considered when linking a new node.
    #[arg(long, default_value_t = Params::default().ef_construction)]
    ef_construction: usize,
    #[arg(long, default_value_t = Params::default().seed)]
    seed: u64,
    /// Index only the first vectors of the file.
    #[arg(long)]
    limit: Option<usize>,
    /// Also write build time and memory use to this JSON file.
    #[arg(long)]
    report: Option<PathBuf>,
}

#[derive(Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
enum MetricArg {
    L2,
    Cosine,
}

#[derive(Serialize)]
struct Report {
    vectors: usize,
    dim: usize,
    metric: MetricArg,
    m: usize,
    ef_construction: usize,
    seed: u64,
    build_seconds: f64,
    resident_bytes: Option<u64>,
    vector_bytes: usize,
    link_bytes: usize,
    unreachable: usize,
    machine: Machine,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let params = Params {
        m: args.m,
        ef_construction: args.ef_construction,
        seed: args.seed,
        metric: match args.metric {
            MetricArg::L2 => Metric::L2,
            MetricArg::Cosine => Metric::Cosine,
        },
    };
    let data = || format!("reading {}", args.data.display());

    // The file is streamed, so memory use is the index alone.
    let vectors = open_fvecs(&args.data).with_context(data)?;
    let mut index: Option<Hnsw> = None;
    let start = Instant::now();
    for vector in vectors.take(args.limit.unwrap_or(usize::MAX)) {
        let vector = vector.with_context(data)?;
        let index = match &mut index {
            Some(index) => index,
            None => index.insert(Hnsw::new(vector.len(), params)?),
        };
        let id = index.insert(&vector)?;
        if (id + 1) % 100_000 == 0 {
            eprintln!("{} vectors, {:.0?}", id + 1, start.elapsed());
        }
    }
    let build_seconds = start.elapsed().as_secs_f64();
    let resident_bytes = resident_bytes();
    let Some(index) = index else {
        bail!("{} has no vectors", args.data.display());
    };

    index
        .save(&args.out)
        .with_context(|| format!("writing {}", args.out.display()))?;
    println!(
        "Indexed {} vectors in {build_seconds:.1} s, saved to {}",
        index.len(),
        args.out.display()
    );

    if let Some(path) = &args.report {
        let report = Report {
            vectors: index.len(),
            dim: index.dim(),
            metric: args.metric,
            m: params.m,
            ef_construction: params.ef_construction,
            seed: params.seed,
            build_seconds,
            resident_bytes,
            vector_bytes: index.vector_bytes(),
            link_bytes: index.link_bytes(),
            unreachable: index.unreachable_count(),
            machine: Machine::detect(),
        };
        fs::write(path, serde_json::to_string_pretty(&report)? + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}
