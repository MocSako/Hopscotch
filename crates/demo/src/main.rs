mod build;
mod embed;
mod sentences;
mod serve;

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
    Serve(serve::Args),
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Pick(args) => sentences::run(&args),
        Command::Build(args) => build::run(&args),
        Command::Serve(args) => serve::run(args),
    }
}
