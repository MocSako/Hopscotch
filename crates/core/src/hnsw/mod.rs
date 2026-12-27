mod file;
mod invariants;
mod level;
mod scratch;

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::topk::{Neighbor, TopK};
use crate::{Error, Index, Metric, l2_squared};
use level::level_for;
use scratch::{Scratch, ScratchPool};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// Links a new node makes per layer, from 2 to 127. Nodes keep up to `m`
    /// links on upper layers and `2 * m` on layer 0.
    pub m: usize,
    /// Candidates considered when linking a new node. Higher builds a better
    /// graph, more slowly. Values below `m` are raised to `m`.
    pub ef_construction: usize,
    /// The same seed and insert order always build the same graph.
    pub seed: u64,
    pub metric: Metric,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            m: 16,
            ef_construction: 200,
            seed: 42,
            metric: Metric::L2,
        }
    }
}

/// Approximate search over a Hierarchical Navigable Small World graph.
///
/// Every node is on layer 0, and each layer above holds a random fraction of
/// the one below. A search starts at the top, where links are long, and moves
/// closer to the query on each layer down.
pub struct Hnsw {
    dim: usize,
    params: Params,
    vectors: Vec<f32>,         // flat, n * dim; unit length for cosine
    links: Vec<Vec<Vec<u32>>>, // links[node][layer] = neighbor ids
    entry: Option<u32>,        // node on the top layer
    max_level: usize,
    scratch: ScratchPool,
}

impl Hnsw {
    pub fn new(dim: usize, params: Params) -> Result<Self, Error> {
        if dim == 0 {
            return Err(Error::InvalidParams("dimension must be at least 1"));
        }
        if !(2..=127).contains(&params.m) {
            return Err(Error::InvalidParams("m must be from 2 to 127"));
        }
        Ok(Hnsw {
            dim,
            params,
            vectors: Vec::new(),
            links: Vec::new(),
            entry: None,
            max_level: 0,
            scratch: ScratchPool::default(),
        })
    }

    /// Adds a vector and returns its id. Ids count up from 0.
    pub fn insert(&mut self, vector: &[f32]) -> Result<u32, Error> {
        let vector = self.params.metric.prepare(vector, self.dim)?;
        // u32::MAX is never an id, so it can mean "no entry point" on disk.
        let id = u32::try_from(self.len())
            .ok()
            .filter(|&id| id != u32::MAX)
            .ok_or(Error::Full)?;
        let level = level_for(self.params.seed, id, self.params.m);

        let neighbors = self.find_neighbors(&vector, level);
        self.vectors.extend_from_slice(&vector);
        self.links.push(vec![Vec::new(); level + 1]);
        for (layer, neighbors) in neighbors.into_iter().enumerate() {
            for &neighbor in &neighbors {
                self.add_link(neighbor, id, layer);
            }
            self.links[id as usize][layer] = neighbors;
        }

        if self.entry.is_none() || level > self.max_level {
            self.entry = Some(id);
            self.max_level = level;
        }
        Ok(id)
    }

    pub fn params(&self) -> Params {
        self.params
    }

    /// Bytes of memory that hold the vectors.
    pub fn vector_bytes(&self) -> usize {
        size_of_val(self.vectors.as_slice())
    }

    /// Bytes of memory that hold the links, with the list headers and any
    /// spare capacity.
    pub fn link_bytes(&self) -> usize {
        let headers = size_of_val(self.links.as_slice());
        let layers = self.links.iter().map(|layers| {
            let ids: usize = layers.iter().map(|links| links.capacity()).sum();
            layers.capacity() * size_of::<Vec<u32>>() + ids * size_of::<u32>()
        });
        headers + layers.sum::<usize>()
    }

    /// Chooses the links of a new node on each layer it shares with the graph,
    /// from layer 0 up.
    fn find_neighbors(&self, vector: &[f32], level: usize) -> Vec<Vec<u32>> {
        let Some(entry) = self.entry else {
            return Vec::new();
        };
        let top = level.min(self.max_level);
        let ef = self.params.ef_construction.max(self.params.m);
        self.scratch.with(|scratch| {
            let mut nearest = self.descend(vector, entry, top, scratch);
            let mut neighbors = vec![Vec::new(); top + 1];
            for layer in (0..=top).rev() {
                nearest = self.search_layer(vector, &nearest, ef, layer, scratch);
                neighbors[layer] = self.select_neighbors(&nearest, self.params.m);
            }
            neighbors
        })
    }

    /// Links `from` to `to`, choosing its links again if `from` is full.
    fn add_link(&mut self, from: u32, to: u32, layer: usize) {
        let max_links = self.max_links(layer);
        let links = &self.links[from as usize][layer];
        if links.len() < max_links {
            self.links[from as usize][layer].push(to);
            return;
        }
        let vector = self.vector(from);
        let mut candidates: Vec<Neighbor> = links
            .iter()
            .chain([&to])
            .map(|&id| Neighbor {
                distance: l2_squared(vector, self.vector(id)),
                id,
            })
            .collect();
        candidates.sort_unstable();
        self.links[from as usize][layer] = self.select_neighbors(&candidates, max_links);
    }

    /// Picks up to `max` links for a node from candidates sorted nearest first.
    ///
    /// A candidate is kept if it is closer to the node than to every candidate
    /// already kept. The skipped ones sit behind a kept link that leads towards
    /// them, so the links spread out in different directions instead of all
    /// pointing into the nearest cluster.
    ///
    /// Slots left over go to the nearest skipped candidates. Without them, a
    /// group of identical vectors keeps one link between them and the rest
    /// become unreachable.
    fn select_neighbors(&self, candidates: &[Neighbor], max: usize) -> Vec<u32> {
        let mut kept: Vec<u32> = Vec::with_capacity(max);
        let mut skipped = Vec::new();
        for candidate in candidates {
            if kept.len() == max {
                break;
            }
            let vector = self.vector(candidate.id);
            let diverse = kept
                .iter()
                .all(|&id| candidate.distance < l2_squared(vector, self.vector(id)));
            if diverse {
                kept.push(candidate.id);
            } else {
                skipped.push(candidate.id);
            }
        }
        let free = max - kept.len();
        kept.extend(skipped.into_iter().take(free));
        kept
    }

    /// Walks greedily from the entry point down to just above `layer`, and
    /// returns where to start on `layer`.
    fn descend(
        &self,
        query: &[f32],
        entry: u32,
        layer: usize,
        scratch: &mut Scratch,
    ) -> Vec<Neighbor> {
        let distance = l2_squared(query, self.vector(entry));
        let mut nearest = vec![Neighbor {
            distance,
            id: entry,
        }];
        for layer in (layer + 1..=self.max_level).rev() {
            nearest = self.search_layer(query, &nearest, 1, layer, scratch);
        }
        nearest
    }

    /// Finds about the `ef` nearest nodes on one layer, nearest first.
    fn search_layer(
        &self,
        query: &[f32],
        starts: &[Neighbor],
        ef: usize,
        layer: usize,
        scratch: &mut Scratch,
    ) -> Vec<Neighbor> {
        scratch.reset(self.len());
        let mut candidates = BinaryHeap::new();
        let mut results = TopK::new(ef);
        for &start in starts {
            scratch.visit(start.id);
            candidates.push(Reverse(start));
            results.push(start);
        }

        while let Some(Reverse(candidate)) = candidates.pop() {
            // Every other candidate is at least this far, so none can help.
            if results.is_full_and_closer_than(candidate.distance) {
                break;
            }
            for &id in &self.links[candidate.id as usize][layer] {
                if !scratch.visit(id) {
                    continue;
                }
                let distance = l2_squared(query, self.vector(id));
                let neighbor = Neighbor { distance, id };
                if results.push(neighbor) {
                    candidates.push(Reverse(neighbor));
                }
            }
        }
        results.into_sorted_vec()
    }

    fn vector(&self, id: u32) -> &[f32] {
        let start = id as usize * self.dim;
        &self.vectors[start..start + self.dim]
    }

    fn max_links(&self, layer: usize) -> usize {
        if layer == 0 {
            2 * self.params.m
        } else {
            self.params.m
        }
    }
}

impl Index for Hnsw {
    fn search(&self, query: &[f32], k: usize, ef: usize) -> Result<Vec<(u32, f32)>, Error> {
        let metric = self.params.metric;
        let query = metric.prepare(query, self.dim)?;
        let Some(entry) = self.entry else {
            return Ok(Vec::new());
        };
        if k == 0 {
            return Ok(Vec::new());
        }
        let nearest = self.scratch.with(|scratch| {
            let starts = self.descend(&query, entry, 0, scratch);
            self.search_layer(&query, &starts, ef.max(k), 0, scratch)
        });
        let hits = nearest.into_iter().take(k);
        Ok(hits.map(|n| (n.id, metric.rescale(n.distance))).collect())
    }

    fn len(&self) -> usize {
        self.links.len()
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Metric {
        self.params.metric
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(metric: Metric, vectors: &[[f32; 2]]) -> Hnsw {
        let params = Params {
            metric,
            ..Params::default()
        };
        let mut index = Hnsw::new(2, params).unwrap();
        for vector in vectors {
            index.insert(vector).unwrap();
        }
        index
    }

    #[test]
    fn finds_a_single_vector_at_distance_zero() {
        let index = index(Metric::L2, &[[3.0, 4.0]]);
        assert_eq!(index.search(&[3.0, 4.0], 1, 10).unwrap(), [(0, 0.0)]);
    }

    #[test]
    fn returns_the_nearest_first() {
        let index = index(Metric::L2, &[[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]]);
        let hits = index.search(&[0.0, 0.0], 2, 10).unwrap();
        assert_eq!(hits, [(0, 0.0), (2, 1.0)]);
    }

    #[test]
    fn cosine_ignores_length() {
        let index = index(Metric::Cosine, &[[1.0, 1.0], [10.0, 1.0], [-1.0, 0.0]]);
        let hits = index.search(&[2.0, 0.0], 3, 10).unwrap();
        let ids: Vec<u32> = hits.iter().map(|hit| hit.0).collect();
        assert_eq!(ids, [1, 0, 2]);
        assert!((hits[2].1 - 2.0).abs() < 1e-6);
    }

    #[test]
    fn ef_below_k_is_raised_to_k() {
        let index = index(Metric::L2, &[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]);
        assert_eq!(index.search(&[0.0, 0.0], 3, 0).unwrap().len(), 3);
    }

    #[test]
    fn returns_every_vector_when_k_exceeds_the_count() {
        let index = index(Metric::L2, &[[0.0, 0.0], [1.0, 0.0]]);
        assert_eq!(index.search(&[0.0, 0.0], 10, 10).unwrap().len(), 2);
    }

    #[test]
    fn k_zero_returns_an_empty_list() {
        let index = index(Metric::L2, &[[0.0, 0.0]]);
        assert_eq!(index.search(&[0.0, 0.0], 0, 10).unwrap(), []);
    }

    #[test]
    fn empty_index_returns_an_empty_list() {
        let index = index(Metric::L2, &[]);
        assert!(index.is_empty());
        assert_eq!(index.search(&[0.0, 0.0], 5, 10).unwrap(), []);
    }

    #[test]
    fn a_rejected_vector_does_not_change_the_index() {
        let mut index = index(Metric::Cosine, &[[1.0, 0.0]]);
        assert!(matches!(index.insert(&[1.0]), Err(Error::Dimension { .. })));
        assert!(matches!(
            index.insert(&[f32::NAN, 0.0]),
            Err(Error::NonFinite)
        ));
        assert!(matches!(index.insert(&[0.0, 0.0]), Err(Error::ZeroVector)));
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn search_checks_the_query_even_when_empty() {
        let index = index(Metric::L2, &[]);
        assert!(matches!(
            index.search(&[1.0], 1, 10),
            Err(Error::Dimension { .. })
        ));
        assert!(matches!(
            index.search(&[f32::INFINITY, 0.0], 1, 10),
            Err(Error::NonFinite)
        ));
    }

    #[test]
    fn reports_the_size_of_vectors_and_links() {
        let mut index = index(Metric::L2, &[[0.0, 0.0], [1.0, 0.0]]);
        assert_eq!(index.vector_bytes(), 2 * 2 * 4);
        index.links = vec![vec![vec![1]], vec![vec![0]]];
        // Two list headers of 24 bytes and one 4-byte id per node.
        assert_eq!(index.link_bytes(), 2 * (24 + 24 + 4));
    }

    #[test]
    fn neighbors_are_picked_in_different_directions() {
        // Seen from the origin, node 1 hides behind node 0 and node 2 does not.
        let index = index(Metric::L2, &[[1.0, 0.0], [1.5, 0.0], [0.0, 2.0]]);
        let candidates = [(1.0, 0), (2.25, 1), (4.0, 2)];
        let candidates = candidates.map(|(distance, id)| Neighbor { distance, id });
        assert_eq!(index.select_neighbors(&candidates, 2), [0, 2]);
        assert_eq!(index.select_neighbors(&candidates, 1), [0]);
    }

    #[test]
    fn free_slots_go_to_skipped_neighbors() {
        let index = index(Metric::L2, &[[1.0, 0.0], [1.5, 0.0], [0.0, 2.0]]);
        let candidates = [(1.0, 0), (2.25, 1), (4.0, 2)];
        let candidates = candidates.map(|(distance, id)| Neighbor { distance, id });
        assert_eq!(index.select_neighbors(&candidates, 3), [0, 2, 1]);
    }

    #[test]
    fn rejects_invalid_params() {
        let new = |dim, m| {
            let params = Params {
                m,
                ..Params::default()
            };
            Hnsw::new(dim, params)
        };
        for (dim, m) in [(0, 16), (2, 0), (2, 1), (2, 128)] {
            assert!(matches!(new(dim, m), Err(Error::InvalidParams(_))));
        }
        assert!(new(2, 2).is_ok());
        assert!(new(2, 127).is_ok());
    }
}
