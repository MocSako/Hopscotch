mod build;
mod embed;
mod sentences;

use clap::{Parser, Subcommand};

/// Searches sentences by meaning.
#[derive(Parser)]
#[command(name = "vf-demo", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Pick(sentences::Args),
    Build(build::Args),
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Pick(args) => sentences::run(&args),
        Command::Build(args) => build::run(&args),
    }
}
