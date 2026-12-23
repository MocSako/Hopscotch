use crate::{Error, Metric};

/// A searchable set of vectors.
///
/// `Send + Sync` lets a server share one index across threads.
pub trait Index: Send + Sync {
    /// Returns up to `k` `(id, distance)` pairs, nearest first, with equal
    /// distances ordered by id.
    ///
    /// `ef` is how many candidates HNSW keeps while searching: higher is
    /// slower and more accurate. Values below `k` are raised to `k`. Brute
    /// force ignores it.
    fn search(&self, query: &[f32], k: usize, ef: usize) -> Result<Vec<(u32, f32)>, Error>;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn dim(&self) -> usize;

    fn metric(&self) -> Metric;
}
