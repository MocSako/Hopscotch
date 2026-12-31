//! Picks the demo's sentences from Tatoeba and reads them back.
//!
//! A sentence file has one `id<TAB>text` line per sentence. The id is
//! Tatoeba's, so every sentence can link to its page and its authors. The line
//! number, from 0, is the sentence's id in the index.

use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, bail, ensure};
use rand_chacha::ChaCha12Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

const MIN_WORDS: usize = 5;
const MAX_CHARS: usize = 200;

/// Words that keep a sentence out of a public demo.
const BLOCKED: &str = include_str!("blocked_words.txt");

/// Names that Tatoeba's authors reuse in hundreds of thousands of sentences.
/// A third of the demo would otherwise be about the same ten people.
const STOCK_NAMES: [&str; 10] = [
    "tom", "mary", "sami", "ziri", "yanni", "rima", "layla", "john", "skura", "mennad",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sentence {
    pub tatoeba_id: u32,
    pub text: String,
}

/// Choose the demo's sentences from Tatoeba's English export.
#[derive(clap::Args)]
pub struct Args {
    /// Tatoeba's eng_sentences.tsv: id, language and text on each line.
    #[arg(long)]
    tatoeba: PathBuf,
    /// Where to write the chosen sentences.
    #[arg(long, default_value = "demo/sentences.tsv")]
    out: PathBuf,
    #[arg(long, default_value_t = 100_000)]
    count: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let reading = || format!("reading {}", args.tatoeba.display());
    let input = BufReader::new(File::open(&args.tatoeba).with_context(reading)?);
    let usable = read_usable(input).with_context(reading)?;
    println!("{} sentences are usable", usable.len());
    ensure!(
        usable.len() >= args.count,
        "{} sentences were asked for",
        args.count
    );

    let writing = || format!("writing {}", args.out.display());
    let mut out = BufWriter::new(File::create(&args.out).with_context(writing)?);
    for sentence in sample(usable, args.count, args.seed) {
        writeln!(out, "{}\t{}", sentence.tatoeba_id, sentence.text).with_context(writing)?;
    }
    out.flush().with_context(writing)?;
    println!("Wrote {} to {}", args.count, args.out.display());
    Ok(())
}

/// Reads a sentence file written by [`run`].
pub fn load(path: &Path) -> anyhow::Result<Vec<Sentence>> {
    let reading = || format!("reading {}", path.display());
    parse(BufReader::new(File::open(path).with_context(reading)?)).with_context(reading)
}

pub fn parse(input: impl BufRead) -> anyhow::Result<Vec<Sentence>> {
    let sentences: Vec<Sentence> = input
        .lines()
        .map(|line| {
            let line = line?;
            let (id, text) = line.split_once('\t').context("a line has no tab")?;
            let tatoeba_id = id.parse().with_context(|| format!("bad id {id:?}"))?;
            Ok(Sentence {
                tatoeba_id,
                text: text.into(),
            })
        })
        .collect::<anyhow::Result<_>>()?;
    ensure!(!sentences.is_empty(), "there are no sentences");
    Ok(sentences)
}

/// Keeps the first copy of every sentence that suits the demo.
fn read_usable(input: impl BufRead) -> anyhow::Result<Vec<Sentence>> {
    let skipped: HashSet<&str> = BLOCKED.lines().chain(STOCK_NAMES).collect();
    let is_skipped = |word: &String| {
        let word = word.strip_suffix("'s").unwrap_or(word);
        skipped.contains(word)
    };
    let mut seen = HashSet::new();
    let mut usable = Vec::new();
    for line in input.lines() {
        let line = line?;
        let mut fields = line.splitn(3, '\t');
        let (Some(id), Some(_language), Some(text)) = (fields.next(), fields.next(), fields.next())
        else {
            bail!("expected id, language and text, got {line:?}");
        };
        let text = text.trim();
        let words = words(text);
        if words.len() < MIN_WORDS
            || text.chars().count() > MAX_CHARS
            || words.iter().any(is_skipped)
            // Repeated vectors would crowd out the links that keep the graph
            // connected, and repeated results look broken.
            || !seen.insert(words)
        {
            continue;
        }
        usable.push(Sentence {
            tatoeba_id: id.parse().with_context(|| format!("bad id {id:?}"))?,
            text: text.into(),
        });
    }
    Ok(usable)
}

/// The words of a sentence in lower case, without punctuation. Sentences with
/// the same words count as duplicates.
fn words(text: &str) -> Vec<String> {
    text.replace('’', "'")
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|word| word.trim_matches('\'').to_lowercase())
        .filter(|word| !word.is_empty())
        .collect()
}

/// Picks `count` sentences at random and keeps them in their original order.
fn sample(mut sentences: Vec<Sentence>, count: usize, seed: u64) -> Vec<Sentence> {
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut wanted = count;
    let mut left = sentences.len();
    // Taking each one with probability wanted / left gives every subset of the
    // right size the same chance.
    sentences.retain(|_| {
        let take = rng.next_u64() % (left as u64) < wanted as u64;
        left -= 1;
        wanted -= usize::from(take);
        take
    });
    sentences
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usable(tsv: &str) -> Vec<u32> {
        let sentences = read_usable(tsv.as_bytes()).unwrap();
        sentences.iter().map(|s| s.tatoeba_id).collect()
    }

    #[test]
    fn drops_short_long_and_blocked_sentences() {
        let long = "very ".repeat(50);
        let tsv = format!(
            "1\teng\tToo short to use.\n\
             2\teng\tThis one is just right.\n\
             3\teng\tThis one is {long}long.\n\
             4\teng\tThis sentence is full of shit.\n\
             5\teng\tThe Scunthorpe train leaves at noon.\n"
        );
        assert_eq!(usable(&tsv), [2, 5]);
    }

    #[test]
    fn drops_sentences_about_the_stock_names() {
        let tsv = "1\teng\tTom went to the market.\n\
                   2\teng\tThat was Mary's favorite song.\n\
                   3\teng\tI am allergic to tomatoes.\n";
        assert_eq!(usable(tsv), [3]);
    }

    #[test]
    fn drops_repeats_that_differ_only_in_case_and_punctuation() {
        let tsv = "1\teng\tI don't know what to say.\n\
                   2\teng\tI don’t know what to say!\n\
                   3\teng\tI don't know what to do.\n";
        assert_eq!(usable(tsv), [1, 3]);
    }

    #[test]
    fn a_line_without_three_fields_is_an_error() {
        assert!(read_usable("1\tno language here".as_bytes()).is_err());
    }

    #[test]
    fn samples_the_right_number_in_order_and_repeatably() {
        let all: Vec<Sentence> = (0..1000)
            .map(|i| Sentence {
                tatoeba_id: i,
                text: String::new(),
            })
            .collect();
        let ids = |seed| -> Vec<u32> {
            let picked = sample(all.clone(), 100, seed);
            picked.iter().map(|s| s.tatoeba_id).collect()
        };
        let picked = ids(1);
        assert_eq!(picked.len(), 100);
        assert!(picked.is_sorted());
        assert_eq!(picked, ids(1));
        assert_ne!(picked, ids(2));
        assert_eq!(sample(all.clone(), 1000, 1), all);
    }
}
