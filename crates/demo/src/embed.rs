//! Turns text into vectors that are close when the meanings are.

use std::path::PathBuf;

use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};

pub const DIM: usize = 384;

/// A trait so that tests can run without downloading the model.
pub trait Embed: Send {
    /// Returns one vector of [`DIM`] values per text.
    fn embed(&mut self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>>;
}

/// all-MiniLM-L6-v2, run in this process with ONNX Runtime.
pub struct MiniLm(TextEmbedding);

impl MiniLm {
    /// Loads the model, downloading it (about 90 MB) if `cache` lacks it.
    pub fn load(cache: PathBuf) -> anyhow::Result<Self> {
        let options = TextInitOptions::new(EmbeddingModel::AllMiniLML6V2).with_cache_dir(cache);
        Ok(MiniLm(TextEmbedding::try_new(options)?))
    }
}

impl Embed for MiniLm {
    fn embed(&mut self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        // Texts in a batch are padded to its longest one, so batches of similar
        // lengths waste less work.
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_by_key(|&i| texts[i].len());
        let sorted: Vec<&str> = order.iter().map(|&i| texts[i]).collect();
        let mut vectors = vec![Vec::new(); texts.len()];
        for (i, vector) in order.into_iter().zip(self.0.embed(sorted, None)?) {
            vectors[i] = vector;
        }
        Ok(vectors)
    }
}

/// Embeds a text as its count of each letter, so anagrams are identical.
#[cfg(test)]
pub struct Letters;

#[cfg(test)]
impl Embed for Letters {
    fn embed(&mut self, texts: &[&str]) -> anyhow::Result<Vec<Vec<f32>>> {
        let embed = |text: &&str| {
            let mut vector = vec![0.0; DIM];
            for byte in text.bytes().filter(u8::is_ascii_lowercase) {
                vector[usize::from(byte - b'a')] += 1.0;
            }
            vector
        };
        Ok(texts.iter().map(embed).collect())
    }
}
