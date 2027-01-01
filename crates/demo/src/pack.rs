//! Makes the browser version of the demo: a folder of files that any web host
//! can serve, with no program behind them.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, anyhow, ensure};
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::{Compression, Crc};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Repo, RepoType};
use hopscotch::{Hnsw, Index};
use hopscotch_browser::{Searcher, weights};
use serde::Serialize;

use crate::sentences::{self, Sentence};
use crate::serve::{Files, Hit, PAGE};

const SEARCH: &str = include_str!("site/browser_search.js");
const WORKER: &str = include_str!("site/worker.js");

const MODEL: &str = "sentence-transformers/all-MiniLM-L6-v2";
const REVISION: &str = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41";

/// The searches offered on the page. Their results are saved, so that they
/// show at once while the rest loads.
const EXAMPLES: [&str; 4] = [
    "music that makes me cry",
    "how to stop worrying about the future",
    "being nervous before a speech",
    "the smell of fresh bread in the morning",
];

/// A file that the browser keeps until its version changes.
#[derive(Serialize)]
struct Download {
    name: &'static str,
    size: usize,
    version: String,
}

/// Make the browser version of the demo.
#[derive(clap::Args)]
pub struct Args {
    /// The compiled `hopscotch-browser` crate.
    #[arg(
        long,
        default_value = "target/wasm32-unknown-unknown/release/hopscotch_browser.wasm"
    )]
    engine: PathBuf,
    /// The folder to write.
    #[arg(long, default_value = "data/site")]
    out: PathBuf,
    #[command(flatten)]
    files: Files,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let read = |path: &Path| fs::read(path).with_context(|| format!("reading {}", path.display()));
    let engine = read(&args.engine)?;
    let sentences = sentences::load(&args.files.sentences)?;
    let index = Hnsw::load(&args.files.index)
        .with_context(|| format!("loading {}", args.files.index.display()))?;
    ensure!(
        index.len() == sentences.len(),
        "the index does not match the sentences, so build it again"
    );
    let original = ApiBuilder::new()
        .with_cache_dir(args.files.model.clone())
        .build()?
        .repo(Repo::with_revision(
            MODEL.into(),
            RepoType::Model,
            REVISION.into(),
        ));
    let model = read(&original.get("model.safetensors")?)?;
    let model = weights::pack(&model).map_err(|error| anyhow!(error))?;

    fs::create_dir_all(&args.out).with_context(|| format!("creating {}", args.out.display()))?;
    let write = |name: &str, bytes: &[u8]| {
        let path = args.out.join(name);
        fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))
    };
    write("index.html", PAGE.as_bytes())?;
    write("search.js", SEARCH.as_bytes())?;
    write("worker.js", WORKER.as_bytes())?;
    // In the order that the worker expects.
    let mut downloads = Vec::new();
    for (name, bytes) in [
        ("engine.wasm.gz", engine),
        ("vocab.txt.gz", read(&original.get("vocab.txt")?)?),
        ("model.bin.gz", model),
        ("index.bin.gz", index.to_compact()?),
        ("sentences.tsv.gz", read(&args.files.sentences)?),
    ] {
        let mut gzip = GzEncoder::new(Vec::new(), Compression::best());
        gzip.write_all(&bytes)?;
        let bytes = gzip.finish()?;
        println!("{name}: {:.1} MB", bytes.len() as f64 / 1e6);
        let mut checksum = Crc::new();
        checksum.update(&bytes);
        write(name, &bytes)?;
        downloads.push(Download {
            name,
            size: bytes.len(),
            version: format!("{:08x}", checksum.sum()),
        });
    }
    write("files.json", &serde_json::to_vec(&downloads)?)?;

    let site = Site::load(&args.out)?;
    let examples = EXAMPLES.map(|query| Ok((query, site.search(query)?)));
    let examples: BTreeMap<_, _> = examples.into_iter().collect::<anyhow::Result<_>>()?;
    write("examples.json", &serde_json::to_vec(&examples)?)?;
    let total: usize = downloads.iter().map(|download| download.size).sum();
    println!(
        "Wrote {} with {:.1} MB to download",
        args.out.display(),
        total as f64 / 1e6
    );
    Ok(())
}

/// The browser version, read back from its folder to run here.
pub struct Site {
    searcher: Searcher,
    pub sentences: Vec<Sentence>,
}

impl Site {
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let read = |name: &str| -> anyhow::Result<Vec<u8>> {
            let path = dir.join(name);
            let reading = || format!("reading {}", path.display());
            let mut bytes = Vec::new();
            GzDecoder::new(File::open(&path).with_context(reading)?)
                .read_to_end(&mut bytes)
                .with_context(reading)?;
            Ok(bytes)
        };
        let vocab = String::from_utf8(read("vocab.txt.gz")?)?;
        let searcher = Searcher::new(&vocab, &read("model.bin.gz")?, &read("index.bin.gz")?);
        Ok(Site {
            searcher: searcher.map_err(|error| anyhow!(error))?,
            sentences: sentences::parse(read("sentences.tsv.gz")?.as_slice())?,
        })
    }

    pub fn search(&self, query: &str) -> anyhow::Result<Vec<Hit>> {
        let found = self.searcher.search(&self.searcher.embed(query))?;
        Ok(Hit::list(&found, &self.sentences))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_offers_every_saved_example() {
        for example in EXAMPLES {
            assert!(PAGE.contains(&format!(">{example}</button>")), "{example}");
        }
        assert_eq!(PAGE.matches("<button type=\"button\">").count(), 4);
    }
}
