//! The demo's search, made to run in a web page.
//!
//! [`Searcher`] holds the tokenizer, the language model and the index. Compiled
//! to WebAssembly, the functions in [`exports`] offer it to JavaScript.

#[cfg(target_family = "wasm")]
mod exports;
pub mod model;
mod tokenizer;
pub mod weights;

use hopscotch::{Compact, Error, Index};

use model::{MAX_TOKENS, Model};
use tokenizer::Tokenizer;
use weights::Packed;

/// Results per search.
pub const RESULTS: usize = 10;
/// Candidates kept per search. The benchmark reaches 98% recall at 80.
pub const EF: usize = 100;

pub struct Searcher {
    tokenizer: Tokenizer,
    model: Model,
    index: Compact,
}

impl Searcher {
    pub fn new(vocab: &str, model: &[u8], index: &[u8]) -> Result<Self, String> {
        let mut weights = Packed(model);
        let searcher = Searcher {
            tokenizer: Tokenizer::new(vocab)?,
            model: Model::load(&mut weights)?,
            index: Compact::from_bytes(index).map_err(|error| error.to_string())?,
        };
        if !weights.0.is_empty() {
            return Err("the model file has extra bytes at the end".into());
        }
        Ok(searcher)
    }

    /// Turns a search into a vector.
    pub fn embed(&self, text: &str) -> Vec<f32> {
        self.model.embed(&self.tokenizer.encode(text, MAX_TOKENS))
    }

    /// The nearest sentences to a vector, as `(id, distance)`.
    pub fn search(&self, vector: &[f32]) -> Result<Vec<(u32, f32)>, Error> {
        self.index.search(vector, RESULTS, EF)
    }
}
