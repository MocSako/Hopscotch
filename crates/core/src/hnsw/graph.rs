use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::scratch::Scratch;
use crate::topk::{Neighbor, TopK};

/// A layered graph that can be searched, however it stores its vectors.
pub(super) trait Graph {
    /// A query in the form that `distance` compares.
    type Query: ?Sized;

    fn nodes(&self) -> usize;

    fn links(&self, id: u32, layer: usize) -> &[u32];

    fn distance(&self, query: &Self::Query, id: u32) -> f32;

    /// Walks greedily from an entry point on layer `top` down to just above
    /// `layer`, and returns where to start on `layer`.
    fn descend(
        &self,
        query: &Self::Query,
        entry: u32,
        top: usize,
        layer: usize,
        scratch: &mut Scratch,
    ) -> Vec<Neighbor> {
        let mut nearest = vec![Neighbor {
            distance: self.distance(query, entry),
            id: entry,
        }];
        for layer in (layer + 1..=top).rev() {
            nearest = self.search_layer(query, &nearest, 1, layer, scratch);
        }
        nearest
    }

    /// Finds about the `ef` nearest nodes on one layer, nearest first.
    fn search_layer(
        &self,
        query: &Self::Query,
        starts: &[Neighbor],
        ef: usize,
        layer: usize,
        scratch: &mut Scratch,
    ) -> Vec<Neighbor> {
        scratch.reset(self.nodes());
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
            for &id in self.links(candidate.id, layer) {
                if !scratch.visit(id) {
                    continue;
                }
                let distance = self.distance(query, id);
                let neighbor = Neighbor { distance, id };
                if results.push(neighbor) {
                    candidates.push(Reverse(neighbor));
                }
            }
        }
        results.into_sorted_vec()
    }
}
