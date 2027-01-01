use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, ensure};
use hopscotch_browser::RESULTS;
use serde::Serialize;

use crate::pack::Site;
use crate::sentences::Sentence;
use crate::serve::{Demo, Files, Hit};

/// Score the demo on queries with known answers.
#[derive(clap::Args)]
pub struct Args {
    /// One `query<TAB>id,id,...` line per query, with the Tatoeba ids of every
    /// sentence that answers it.
    #[arg(long, default_value = "demo/queries.tsv")]
    queries: PathBuf,
    #[arg(long, default_value = "results/demo_eval.json")]
    out: PathBuf,
    /// Score the browser version that `hopscotch-demo pack` put in this folder.
    #[arg(long)]
    site: Option<PathBuf>,
    #[command(flatten)]
    files: Files,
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
    /// How much of the server's top 10 the browser version shows too.
    #[serde(skip_serializing_if = "Option::is_none")]
    shared_with_server: Option<f64>,
    results: Vec<Outcome>,
}

#[derive(Serialize)]
struct Outcome {
    query: String,
    /// Place of the first right sentence, from 1, if the page shows one.
    rank: Option<usize>,
    best_result: String,
}

pub fn run(args: Args) -> anyhow::Result<()> {
    let questions = load(&args.queries)?;
    let demo = Demo::load(args.files)?;
    let search = |query: &str| Ok(demo.search(query)?.hits);
    let report = match args.site {
        None => score(demo.sentences(), &questions, search)?,
        Some(dir) => {
            let site = Site::load(&dir)?;
            let mut report = score(&site.sentences, &questions, |query| site.search(query))?;
            report.shared_with_server =
                Some(shared(&questions, search, |query| site.search(query))?);
            report
        }
    };
    for outcome in &report.results {
        let rank = outcome.rank.map_or("-".into(), |rank| rank.to_string());
        println!("{rank:>2}  {}  =>  {}", outcome.query, outcome.best_result);
    }
    println!(
        "{} of {} answered in the top 3",
        report.answered_in_top_3, report.queries
    );
    if let Some(shared) = report.shared_with_server {
        println!(
            "{:.0}% of the server's results are shown too",
            shared * 100.0
        );
    }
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

/// The mean share of one search's hits that another finds too.
fn shared(
    questions: &[Question],
    search: impl Fn(&str) -> anyhow::Result<Vec<Hit>>,
    other: impl Fn(&str) -> anyhow::Result<Vec<Hit>>,
) -> anyhow::Result<f64> {
    let (mut found, mut wanted) = (0, 0);
    for Question { query, .. } in questions {
        let hits = other(query)?;
        for expected in search(query)? {
            wanted += 1;
            found += usize::from(hits.iter().any(|hit| hit.tatoeba_id == expected.tatoeba_id));
        }
    }
    Ok(found as f64 / wanted as f64)
}

fn score(
    sentences: &[Sentence],
    questions: &[Question],
    search: impl Fn(&str) -> anyhow::Result<Vec<Hit>>,
) -> anyhow::Result<Report> {
    ensure!(!questions.is_empty(), "there are no queries");
    let known: HashSet<u32> = sentences.iter().map(|s| s.tatoeba_id).collect();
    let mut results = Vec::new();
    for Question { query, answers } in questions {
        // A typo in an id would silently count as a wrong answer.
        for id in answers {
            ensure!(
                known.contains(id),
                "{query:?} expects unknown sentence {id}"
            );
        }
        let hits = search(query)?;
        let is_right = |hit: &Hit| answers.contains(&hit.tatoeba_id);
        results.push(Outcome {
            query: query.clone(),
            rank: hits.iter().position(is_right).map(|i| i + 1),
            best_result: hits[0].text.clone(),
        });
    }
    let within = |top| {
        let answered = results.iter().filter(|r| r.rank.is_some_and(|r| r <= top));
        answered.count()
    };
    Ok(Report {
        queries: results.len(),
        answered_in_top_1: within(1),
        answered_in_top_3: within(3),
        answered_in_top_10: within(RESULTS),
        share_in_top_3: within(3) as f64 / results.len() as f64,
        shared_with_server: None,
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

    fn score_demo(questions: &[Question]) -> anyhow::Result<Report> {
        let demo = demo();
        score(demo.sentences(), questions, |query| {
            Ok(demo.search(query)?.hits)
        })
    }

    #[test]
    fn counts_the_first_right_answer() {
        // The demo has 100 "dormitory", 101 "astronomer" and 102 "the eyes".
        let questions = [
            question("dirty room", &[100]),
            question("moon starer", &[100, 102]),
        ];
        let report = score_demo(&questions).unwrap();
        assert_eq!(report.results[0].rank, Some(1));
        assert_eq!(report.results[1].rank, Some(2));
        assert_eq!(report.results[1].best_result, "astronomer");
        assert_eq!(report.answered_in_top_1, 1);
        assert_eq!(report.share_in_top_3, 1.0);
    }

    #[test]
    fn rejects_an_answer_that_is_not_a_demo_sentence() {
        assert!(score_demo(&[question("dirty room", &[999])]).is_err());
    }

    #[test]
    fn counts_the_hits_two_searches_share() {
        let hits = |ids: &'static [u32]| {
            let hit = |&tatoeba_id: &u32| Hit {
                tatoeba_id,
                text: String::new(),
                similarity: 0.0,
            };
            move |_: &str| Ok(ids.iter().map(hit).collect())
        };
        let questions = [question("", &[])];
        let shared = shared(&questions, hits(&[1, 2, 3, 4]), hits(&[4, 5, 1, 6])).unwrap();
        assert_eq!(shared, 0.5);
    }

    #[test]
    fn the_committed_queries_have_answers_in_the_committed_sentences() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../demo");
        let questions = load(&dir.join("queries.tsv")).unwrap();
        let sentences = crate::sentences::load(&dir.join("sentences.tsv")).unwrap();
        let ids: HashSet<u32> = sentences.iter().map(|s| s.tatoeba_id).collect();
        assert_eq!(questions.len(), 50);
        for Question { query, answers } in questions {
            assert!(answers.iter().all(|id| ids.contains(id)), "{query}");
        }
    }
}
