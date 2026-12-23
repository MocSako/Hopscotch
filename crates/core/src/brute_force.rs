use crate::topk::{Neighbor, TopK};
use crate::{Error, Index, Metric, l2_squared};

/// Exact search by comparing the query with every stored vector.
pub struct BruteForce {
    dim: usize,
    metric: Metric,
    vectors: Vec<f32>, // flat, n * dim; unit length for cosine
}

impl BruteForce {
    pub fn new(dim: usize, metric: Metric) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::InvalidParams("dimension must be at least 1"));
        }
        Ok(BruteForce {
            dim,
            metric,
            vectors: Vec::new(),
        })
    }

    /// Adds a vector and returns its id. Ids count up from 0.
    pub fn insert(&mut self, vector: &[f32]) -> Result<u32, Error> {
        let vector = self.metric.prepare(vector, self.dim)?;
        let id = u32::try_from(self.len()).map_err(|_| Error::Full)?;
        self.vectors.extend_from_slice(&vector);
        Ok(id)
    }
}

impl Index for BruteForce {
    fn search(&self, query: &[f32], k: usize, _ef: usize) -> Result<Vec<(u32, f32)>, Error> {
        let query = self.metric.prepare(query, self.dim)?;
        let mut top = TopK::new(k);
        for (id, vector) in (0..).zip(self.vectors.chunks_exact(self.dim)) {
            let distance = l2_squared(&query, vector);
            top.push(Neighbor { distance, id });
        }
        let hits = top.into_sorted_vec().into_iter();
        Ok(hits
            .map(|n| (n.id, self.metric.rescale(n.distance)))
            .collect())
    }

    fn len(&self) -> usize {
        self.vectors.len() / self.dim
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Metric {
        self.metric
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(metric: Metric, vectors: &[[f32; 2]]) -> BruteForce {
        let mut index = BruteForce::new(2, metric).unwrap();
        for vector in vectors {
            index.insert(vector).unwrap();
        }
        index
    }

    #[test]
    fn returns_the_exact_nearest_first() {
        let index = index(Metric::L2, &[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]);
        let hits = index.search(&[0.0, 0.0], 2, 0).unwrap();
        assert_eq!(hits, [(0, 0.0), (2, 1.0)]);
    }

    #[test]
    fn breaks_distance_ties_by_id() {
        let index = index(Metric::L2, &[[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]]);
        let hits = index.search(&[0.0, 0.0], 2, 0).unwrap();
        assert_eq!(hits, [(0, 1.0), (1, 1.0)]);
    }

    #[test]
    fn cosine_ignores_length_and_l2_does_not() {
        let vectors = [[10.0, 1.0], [1.0, 1.0]];
        let query = [1.0, 0.0];
        let cosine = index(Metric::Cosine, &vectors).search(&query, 1, 0);
        let l2 = index(Metric::L2, &vectors).search(&query, 1, 0);
        assert_eq!(cosine.unwrap()[0].0, 0);
        assert_eq!(l2.unwrap()[0].0, 1);
    }

    #[test]
    fn returns_every_vector_when_k_exceeds_the_count() {
        let index = index(Metric::L2, &[[0.0, 0.0], [1.0, 1.0]]);
        assert_eq!(index.search(&[0.0, 0.0], 10, 0).unwrap().len(), 2);
    }

    #[test]
    fn empty_index_returns_an_empty_list() {
        let index = index(Metric::L2, &[]);
        assert!(index.is_empty());
        assert_eq!(index.search(&[0.0, 0.0], 5, 0).unwrap(), []);
    }

    #[test]
    fn a_rejected_vector_does_not_change_the_index() {
        let mut index = index(Metric::Cosine, &[[1.0, 0.0]]);
        assert!(index.insert(&[1.0]).is_err());
        assert!(index.insert(&[f32::NAN, 0.0]).is_err());
        assert!(index.insert(&[0.0, 0.0]).is_err());
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn rejects_dimension_zero() {
        let result = BruteForce::new(0, Metric::L2);
        assert!(matches!(result, Err(Error::InvalidParams(_))));
    }
}
