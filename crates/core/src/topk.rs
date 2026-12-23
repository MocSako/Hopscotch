use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// A stored vector and its distance from the query.
///
/// Ordered by distance, then by id, so that ties always resolve the same way.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Neighbor {
    pub distance: f32,
    pub id: u32,
}

impl Ord for Neighbor {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then(self.id.cmp(&other.id))
    }
}

impl PartialOrd for Neighbor {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Neighbor {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Neighbor {}

/// Keeps the `k` nearest of the neighbors pushed into it.
///
/// The heap holds the farthest kept neighbor on top, so checking a new one
/// against it is O(1) and replacing it is O(log k).
pub(crate) struct TopK {
    k: usize,
    heap: BinaryHeap<Neighbor>,
}

impl TopK {
    pub fn new(k: usize) -> Self {
        TopK {
            k,
            heap: BinaryHeap::new(),
        }
    }

    /// Adds a neighbor if it is among the `k` nearest so far, and says
    /// whether it was added.
    pub fn push(&mut self, neighbor: Neighbor) -> bool {
        if self.heap.len() < self.k {
            self.heap.push(neighbor);
            return true;
        }
        match self.heap.peek_mut() {
            Some(mut farthest) if neighbor < *farthest => {
                *farthest = neighbor;
                true
            }
            _ => false,
        }
    }

    /// Whether `k` neighbors are kept and all are nearer than `distance`.
    pub fn is_full_and_closer_than(&self, distance: f32) -> bool {
        self.heap.len() >= self.k && self.heap.peek().is_some_and(|n| n.distance < distance)
    }

    /// The kept neighbors, nearest first.
    pub fn into_sorted_vec(self) -> Vec<Neighbor> {
        self.heap.into_sorted_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn top(k: usize, items: &[(f32, u32)]) -> Vec<(f32, u32)> {
        let mut top = TopK::new(k);
        for &(distance, id) in items {
            top.push(Neighbor { distance, id });
        }
        let sorted = top.into_sorted_vec();
        sorted.iter().map(|n| (n.distance, n.id)).collect()
    }

    #[test]
    fn keeps_the_k_nearest_in_order() {
        let items = [(5.0, 0), (1.0, 1), (4.0, 2), (2.0, 3), (3.0, 4)];
        assert_eq!(top(3, &items), [(1.0, 1), (2.0, 3), (3.0, 4)]);
    }

    #[test]
    fn keeps_everything_when_there_are_fewer_than_k() {
        assert_eq!(top(10, &[(2.0, 0), (1.0, 1)]), [(1.0, 1), (2.0, 0)]);
    }

    #[test]
    fn breaks_ties_by_id_in_any_push_order() {
        let expected = [(1.0, 2), (1.0, 5)];
        assert_eq!(top(2, &[(1.0, 9), (1.0, 5), (1.0, 2)]), expected);
        assert_eq!(top(2, &[(1.0, 2), (1.0, 5), (1.0, 9)]), expected);
    }

    #[test]
    fn keeps_nothing_when_k_is_zero() {
        assert_eq!(top(0, &[(1.0, 0)]), []);
    }

    #[test]
    fn push_reports_whether_the_neighbor_was_kept() {
        let mut top = TopK::new(1);
        assert!(top.push(Neighbor {
            distance: 2.0,
            id: 0
        }));
        assert!(!top.push(Neighbor {
            distance: 3.0,
            id: 1
        }));
        assert!(top.push(Neighbor {
            distance: 1.0,
            id: 2
        }));
    }

    #[test]
    fn is_full_and_closer_than_needs_k_strictly_nearer_neighbors() {
        let mut top = TopK::new(2);
        top.push(Neighbor {
            distance: 1.0,
            id: 0,
        });
        assert!(!top.is_full_and_closer_than(5.0));
        top.push(Neighbor {
            distance: 2.0,
            id: 1,
        });
        assert!(top.is_full_and_closer_than(5.0));
        assert!(!top.is_full_and_closer_than(2.0));
    }
}
