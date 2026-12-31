mod build;
mod embed;
mod eval;
mod pack;
mod sentences;
mod serve;

use clap::{Parser, Subcommand};

/// Searches sentences by meaning.
#[derive(Parser)]
#[command(name = "hopscotch-demo", version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Pick(sentences::Args),
    Build(build::Args),
    Pack(pack::Args),
    Serve(serve::Args),
    Eval(eval::Args),
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Pick(args) => sentences::run(&args),
        Command::Build(args) => build::run(&args),
        Command::Pack(args) => pack::run(&args),
        Command::Serve(args) => serve::run(args),
        Command::Eval(args) => eval::run(args),
    }
}
