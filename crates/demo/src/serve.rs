use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use anyhow::{Context, ensure};
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use hopscotch::{Hnsw, Index};
use hopscotch_browser::{EF, RESULTS};
use serde::{Deserialize, Serialize};

use crate::embed::{Embed, MiniLm};
use crate::sentences::{self, Sentence};

pub const PAGE: &str = include_str!("site/index.html");
const SCRIPT: &str = include_str!("site/server_search.js");
const MAX_QUERY_CHARS: usize = 200;

/// The files a search needs.
#[derive(clap::Args)]
pub struct Files {
    #[arg(long, default_value = "demo/sentences.tsv")]
    pub sentences: PathBuf,
    /// Index saved by `hopscotch-demo build`.
    #[arg(long, default_value = "data/demo.hop")]
    pub index: PathBuf,
    /// Where the embedding model is kept.
    #[arg(long, default_value = "data/model")]
    pub model: PathBuf,
}

/// Serve the search page.
#[derive(clap::Args)]
pub struct Args {
    #[command(flatten)]
    files: Files,
    /// Cloud Run sets PORT.
    #[arg(long, env = "PORT", default_value_t = 8080)]
    port: u16,
}

/// Everything a search needs. The index is shared by all requests; the model
/// takes one at a time.
pub struct Demo {
    index: Hnsw,
    sentences: Vec<Sentence>,
    model: Mutex<Box<dyn Embed>>,
}

#[derive(Serialize)]
pub struct Results {
    pub hits: Vec<Hit>,
    embed_ms: f64,
    search_ms: f64,
}

#[derive(Serialize)]
pub struct Hit {
    pub tatoeba_id: u32,
    pub text: String,
    /// Cosine similarity: 1 for the same direction, 0 for unrelated.
    pub similarity: f32,
}

impl Hit {
    /// Looks up what a search found, given as `(line number, distance)`.
    pub fn list(found: &[(u32, f32)], sentences: &[Sentence]) -> Vec<Self> {
        let hit = |&(id, distance): &(u32, f32)| {
            let sentence = &sentences[id as usize];
            Hit {
                tatoeba_id: sentence.tatoeba_id,
                text: sentence.text.clone(),
                similarity: 1.0 - distance,
            }
        };
        found.iter().map(hit).collect()
    }
}

impl Demo {
    pub fn new(
        index: Hnsw,
        sentences: Vec<Sentence>,
        model: Box<dyn Embed>,
    ) -> anyhow::Result<Self> {
        ensure!(
            index.len() == sentences.len(),
            "the index has {} vectors for {} sentences, so build it again",
            index.len(),
            sentences.len()
        );
        Ok(Demo {
            index,
            sentences,
            model: Mutex::new(model),
        })
    }

    pub fn load(files: Files) -> anyhow::Result<Self> {
        let sentences = sentences::load(&files.sentences)?;
        let index = Hnsw::load(&files.index)
            .with_context(|| format!("loading {}", files.index.display()))?;
        let model = MiniLm::load(files.model).context("loading the embedding model")?;
        Demo::new(index, sentences, Box::new(model))
    }

    pub fn sentences(&self) -> &[Sentence] {
        &self.sentences
    }

    pub fn search(&self, query: &str) -> anyhow::Result<Results> {
        let start = Instant::now();
        let vector = {
            // A panic in the model leaves nothing half-written that matters.
            let mut model = self.model.lock().unwrap_or_else(PoisonError::into_inner);
            model.embed(&[query])?.pop().context("no embedding")?
        };
        let embedded = Instant::now();
        let hits = self.index.search(&vector, RESULTS, EF)?;
        let searched = Instant::now();
        Ok(Results {
            hits: Hit::list(&hits, &self.sentences),
            embed_ms: (embedded - start).as_secs_f64() * 1e3,
            search_ms: (searched - embedded).as_secs_f64() * 1e3,
        })
    }
}

#[tokio::main]
pub async fn run(args: Args) -> anyhow::Result<()> {
    let demo = Demo::load(args.files)?;
    let address = SocketAddr::from((Ipv4Addr::UNSPECIFIED, args.port));
    let listener = tokio::net::TcpListener::bind(address)
        .await
        .with_context(|| format!("listening on {address}"))?;
    println!("Listening on http://localhost:{}", args.port);
    axum::serve(listener, router(demo)).await?;
    Ok(())
}

fn router(demo: Demo) -> Router {
    Router::new()
        .route("/", get(|| async { Html(PAGE) }))
        .route("/search.js", get(script))
        .route("/api/search", get(search))
        .with_state(Arc::new(demo))
}

#[derive(Deserialize)]
struct SearchParams {
    #[serde(default)]
    q: String,
}

async fn script() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "text/javascript")], SCRIPT)
}

async fn search(
    State(demo): State<Arc<Demo>>,
    Query(params): Query<SearchParams>,
) -> Result<Json<Results>, Failure> {
    let query = params.q.trim().to_owned();
    if query.is_empty() {
        return Err(Failure::BadQuery("Type something to search for.".into()));
    }
    if query.chars().count() > MAX_QUERY_CHARS {
        return Err(Failure::BadQuery(format!(
            "Keep the search under {MAX_QUERY_CHARS} characters."
        )));
    }
    // Embedding is milliseconds of pure CPU work, which would stall the other
    // requests on this thread.
    let results = tokio::task::spawn_blocking(move || demo.search(&query)).await;
    match results {
        Ok(Ok(results)) => Ok(Json(results)),
        Ok(Err(error)) => Err(Failure::Internal(error)),
        Err(error) => Err(Failure::Internal(error.into())),
    }
}

enum Failure {
    BadQuery(String),
    Internal(anyhow::Error),
}

impl IntoResponse for Failure {
    fn into_response(self) -> Response {
        let (status, message) = match self {
            Failure::BadQuery(message) => (StatusCode::BAD_REQUEST, message),
            Failure::Internal(error) => {
                eprintln!("search failed: {error:#}");
                let message = "The search failed. Please try again.".into();
                (StatusCode::INTERNAL_SERVER_ERROR, message)
            }
        };
        (status, Json(serde_json::json!({ "error": message }))).into_response()
    }
}

#[cfg(test)]
pub mod tests {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use serde_json::Value;
    use tower::ServiceExt;

    use super::*;
    use crate::build;
    use crate::embed::Letters;

    /// Three sentences, with ids 100 to 102.
    pub fn demo() -> Demo {
        let sentences: Vec<Sentence> = ["dormitory", "astronomer", "the eyes"]
            .iter()
            .zip(100..)
            .map(|(text, tatoeba_id)| Sentence {
                tatoeba_id,
                text: text.to_string(),
            })
            .collect();
        let index = build::build(&sentences, &mut Letters).unwrap();
        Demo::new(index, sentences, Box::new(Letters)).unwrap()
    }

    async fn get(uri: &str) -> (StatusCode, String) {
        let request = Request::get(uri).body(Body::empty()).unwrap();
        let response = router(demo()).oneshot(request).await.unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8(body.to_vec()).unwrap())
    }

    #[tokio::test]
    async fn finds_the_nearest_sentence_first() {
        let (status, body) = get("/api/search?q=dirty%20room").await;
        assert_eq!(status, StatusCode::OK);
        let body: Value = serde_json::from_str(&body).unwrap();
        let hits = body["hits"].as_array().unwrap();
        assert_eq!(hits.len(), 3);
        assert_eq!(hits[0]["text"], "dormitory");
        assert_eq!(hits[0]["tatoeba_id"], 100);
        assert!(hits[0]["similarity"].as_f64().unwrap() > 0.999);
        assert!(body["search_ms"].is_number());
    }

    #[tokio::test]
    async fn rejects_empty_and_very_long_queries() {
        let long = format!("/api/search?q={}", "a".repeat(MAX_QUERY_CHARS + 1));
        for uri in ["/api/search", "/api/search?q=%20", &long] {
            let (status, body) = get(uri).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{uri}");
            assert!(body.contains("error"));
        }
    }

    #[tokio::test]
    async fn a_failed_search_hides_the_cause() {
        // No lowercase letters, so the test embedding is a zero vector.
        let (status, body) = get("/api/search?q=123").await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!body.contains("zero vector"), "{body}");
    }

    #[tokio::test]
    async fn serves_the_page() {
        let (status, body) = get("/").await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.starts_with("<!doctype html>"));
        let (status, _) = get("/search.js").await;
        assert_eq!(status, StatusCode::OK);
    }

    #[test]
    fn rejects_an_index_of_other_sentences() {
        let Demo {
            index,
            mut sentences,
            ..
        } = demo();
        sentences.pop();
        assert!(Demo::new(index, sentences, Box::new(Letters)).is_err());
    }
}
