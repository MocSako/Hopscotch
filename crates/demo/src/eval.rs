use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, ensure};
use serde::Serialize;

use crate::serve::{Demo, RESULTS};

/// A query is answered if a right sentence is among this many results.
const TOP: usize = 3;

/// Score the demo on queries with known answers.
#[derive(clap::Args)]
pub struct Args {
    /// One `query<TAB>id,id,...` line per query, with the Tatoeba ids of every
    /// sentence that answers it.
    #[arg(long, default_value = "demo/queries.tsv")]
    queries: PathBuf,
    #[arg(long, default_value = "results/demo_eval.json")]
    out: PathBuf,
    #[arg(long, default_value = "demo/sentences.tsv")]
    sentences: PathBuf,
    #[arg(long, default_value = "data/demo.vfx")]
    index: PathBuf,
    #[arg(long, default_value = "data/model")]
    model: PathBuf,
}

struct Question {
    query: String,
    answers: Vec<u32>,
}

#[derive(Serialize)]
struct Report {
    queries: usize,
    answered_in_top_1: usize,
    answered_in_top_3: usize,
    answered_in_top_10: usize,
    share_in_top_3: f64,
    results: Vec<Outcome>,
}

#[derive(Serialize)]
struct Outcome {
    query: String,
    /// Place of the first right sentence, from 1, if the page shows one.
    rank: Option<usize>,
    best_result: String,
}

pub fn run(args: &Args) -> anyhow::Result<()> {
    let questions = load(&args.queries)?;
    let demo = Demo::load(&args.sentences, &args.index, args.model.clone())?;
    let report = score(&demo, questions)?;
    for outcome in &report.results {
        let rank = outcome.rank.map_or("-".into(), |rank| rank.to_string());
        println!("{rank:>2}  {}  =>  {}", outcome.query, outcome.best_result);
    }
    println!(
        "{} of {} answered in the top {TOP}",
        report.answered_in_top_3, report.queries
    );
    fs::write(&args.out, serde_json::to_string_pretty(&report)? + "\n")
        .with_context(|| format!("writing {}", args.out.display()))
}

fn load(path: &Path) -> anyhow::Result<Vec<Question>> {
    let reading = || format!("reading {}", path.display());
    let text = fs::read_to_string(path).with_context(reading)?;
    text.lines()
        .map(|line| {
            let (query, ids) = line.split_once('\t').context("a line has no tab")?;
            let ids = ids.split(',').map(|id| id.parse().context("bad id"));
            Ok(Question {
                query: query.into(),
                answers: ids.collect::<anyhow::Result<_>>()?,
            })
        })
        .collect::<anyhow::Result<_>>()
        .with_context(reading)
}

fn score(demo: &Demo, questions: Vec<Question>) -> anyhow::Result<Report> {
    ensure!(!questions.is_empty(), "there are no queries");
    let mut results = Vec::new();
    for Question { query, answers } in questions {
        // A typo in an id would silently count as a wrong answer.
        for &id in &answers {
            ensure!(demo.contains(id), "{query:?} expects unknown sentence {id}");
        }
        let hits = demo.search(&query, RESULTS)?.hits;
        let first = hits
            .iter()
            .position(|hit| answers.contains(&hit.tatoeba_id));
        results.push(Outcome {
            query,
            rank: first.map(|i| i + 1),
            best_result: hits
                .into_iter()
                .next()
                .map_or(String::new(), |hit| hit.text),
        });
    }
    let within = |top| {
        let answered = results.iter().filter(|r| r.rank.is_some_and(|r| r <= top));
        answered.count()
    };
    Ok(Report {
        queries: results.len(),
        answered_in_top_1: within(1),
        answered_in_top_3: within(TOP),
        answered_in_top_10: within(RESULTS),
        share_in_top_3: within(TOP) as f64 / results.len() as f64,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::tests::demo;

    fn question(query: &str, answers: &[u32]) -> Question {
        Question {
            query: query.into(),
            answers: answers.to_vec(),
        }
    }

    #[test]
    fn counts_the_first_right_answer() {
        // The demo has 100 "dormitory", 101 "astronomer" and 102 "the eyes".
        let report = score(
            &demo(),
            vec![
                question("dirty room", &[100]),
                question("moon starer", &[100, 102]),
            ],
        )
        .unwrap();
        assert_eq!(report.results[0].rank, Some(1));
        assert_eq!(report.results[1].rank, Some(2));
        assert_eq!(report.results[1].best_result, "astronomer");
        assert_eq!(report.answered_in_top_1, 1);
        assert_eq!(report.share_in_top_3, 1.0);
    }

    #[test]
    fn rejects_an_answer_that_is_not_a_demo_sentence() {
        assert!(score(&demo(), vec![question("dirty room", &[999])]).is_err());
    }

    #[test]
    fn the_committed_queries_have_answers_in_the_committed_sentences() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../demo");
        let questions = load(&dir.join("queries.tsv")).unwrap();
        let sentences = crate::sentences::load(&dir.join("sentences.tsv")).unwrap();
        let ids: std::collections::HashSet<u32> = sentences.iter().map(|s| s.tatoeba_id).collect();
        assert_eq!(questions.len(), 50);
        for Question { query, answers } in questions {
            assert!(answers.iter().all(|id| ids.contains(id)), "{query}");
        }
    }
}
