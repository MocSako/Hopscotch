use std::io::{self, BufWriter, Write};
use std::path::PathBuf;

use anyhow::Context;
use hopscotch::vecs::open_fvecs;
use hopscotch::{Hnsw, Index};

/// Print the nearest neighbors of each query as tab-separated lines.
#[derive(clap::Args)]
pub struct Args {
    /// Index saved by `hopscotch build`.
    #[arg(long)]
    index: PathBuf,
    /// Queries, in an .fvecs file.
    #[arg(long)]
    query: PathBuf,
    /// Neighbors to print per query.
    #[arg(long, default_value_t = 10)]
    k: usize,
    /// Candidates kept while searching. Higher is slower and more accurate.
    #[arg(long, default_value_t = 100)]
    ef: usize,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    match print_hits(args) {
        // The reader has seen enough, as in `hopscotch search ... | head`.
        Err(error) if is_broken_pipe(&error) => Ok(()),
        result => result,
    }
}

fn is_broken_pipe(error: &anyhow::Error) -> bool {
    let error = error.downcast_ref::<io::Error>();
    error.is_some_and(|error| error.kind() == io::ErrorKind::BrokenPipe)
}

fn print_hits(args: &Args) -> anyhow::Result<()> {
    let index =
        Hnsw::load(&args.index).with_context(|| format!("loading {}", args.index.display()))?;
    let reading = || format!("reading {}", args.query.display());
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(out, "query\trank\tid\tdistance")?;
    for (query, vector) in open_fvecs(&args.query).with_context(reading)?.enumerate() {
        let hits = index.search(&vector.with_context(reading)?, args.k, args.ef)?;
        for (rank, (id, distance)) in (1..).zip(hits) {
            writeln!(out, "{query}\t{rank}\t{id}\t{distance}")?;
        }
    }
    out.flush()?;
    Ok(())
}
