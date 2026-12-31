mod bench;
mod build;
mod chart;
mod machine;
mod report;
mod search;

use clap::{Parser, Subcommand};

/// Builds, searches and benchmarks nearest neighbor indexes.
#[derive(Parser)]
#[command(name = "hopscotch", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Build(build::Args),
    Search(search::Args),
    Bench(bench::Args),
    Report(report::Args),
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Build(args) => build::run(&args),
        Command::Search(args) => search::run(&args),
        Command::Bench(args) => bench::run(&args),
        Command::Report(args) => report::run(&args),
    }
}
