use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::Context;
use vectorforge::{Hnsw, Index, Metric, Params};

use crate::embed::{DIM, Embed, MiniLm};
use crate::sentences::{self, Sentence};

/// Sentences embedded between two progress messages.
const CHUNK: usize = 10_000;

/// Embed the sentences and save an index of them.
#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = "demo/sentences.tsv")]
    sentences: PathBuf,
    /// Where to save the index.
    #[arg(long, default_value = "data/demo.vfx")]
    out: PathBuf,
    /// Where the embedding model is kept.
    #[arg(long, default_value = "data/model")]
    model: PathBuf,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let sentences = sentences::load(&args.sentences)?;
    for path in [args.out.parent(), Some(args.model.as_path())] {
        let path = path.unwrap_or(Path::new("."));
        std::fs::create_dir_all(path).with_context(|| format!("creating {}", path.display()))?;
    }
    let mut model = MiniLm::load(args.model.clone()).context("loading the embedding model")?;
    let index = build(&sentences, &mut model)?;
    index
        .save(&args.out)
        .with_context(|| format!("writing {}", args.out.display()))?;
    println!(
        "Indexed {} sentences, {} unreachable, saved to {}",
        index.len(),
        index.unreachable_count(),
        args.out.display()
    );
    Ok(())
}

/// Indexes the sentences in order, so that a line number is an index id.
pub fn build(sentences: &[Sentence], model: &mut dyn Embed) -> anyhow::Result<Hnsw> {
    let params = Params {
        metric: Metric::Cosine,
        ..Params::default()
    };
    let mut index = Hnsw::new(DIM, params)?;
    let start = Instant::now();
    for chunk in sentences.chunks(CHUNK) {
        let texts: Vec<&str> = chunk.iter().map(|s| s.text.as_str()).collect();
        for vector in model.embed(&texts)? {
            index.insert(&vector)?;
        }
        eprintln!("{} sentences, {:.0?}", index.len(), start.elapsed());
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embed::Letters;

    #[test]
    fn index_ids_are_line_numbers() {
        let texts = ["dormitory", "astronomer", "the eyes"];
        let sentences = texts.map(|text| Sentence {
            tatoeba_id: 7,
            text: text.into(),
        });
        let index = build(&sentences, &mut Letters).unwrap();
        for (id, anagram) in (0..).zip(["dirty room", "moon starer", "they see"]) {
            let query = Letters.embed(&[anagram]).unwrap().remove(0);
            assert_eq!(index.search(&query, 1, 10).unwrap()[0].0, id);
        }
    }
}
