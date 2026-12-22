use std::sync::{Mutex, PoisonError};

/// Remembers which nodes one search has seen.
///
/// A node is marked when its entry equals the current generation, so starting
/// the next search only bumps a number instead of clearing the whole array.
#[derive(Default)]
pub(super) struct Scratch {
    visited: Vec<u32>,
    generation: u32,
}

impl Scratch {
    /// Forgets every mark and makes room for `n` nodes.
    pub fn reset(&mut self, n: usize) {
        if self.visited.len() < n {
            self.visited.resize(n, 0);
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.visited.fill(0);
            self.generation = 1;
        }
    }

    /// Marks a node, and says whether this is its first visit.
    pub fn visit(&mut self, id: u32) -> bool {
        let seen = &mut self.visited[id as usize];
        let first = *seen != self.generation;
        *seen = self.generation;
        first
    }
}

/// Lets concurrent searches reuse buffers without waiting for each other.
#[derive(Default)]
pub(super) struct ScratchPool(Mutex<Vec<Scratch>>);

impl ScratchPool {
    /// Runs `f` with a pooled buffer. The lock is held only while the buffer is
    /// taken and returned.
    pub fn with<T>(&self, f: impl FnOnce(&mut Scratch) -> T) -> T {
        let taken = self.lock_and(|pool| pool.pop());
        let mut scratch = taken.unwrap_or_default();
        let result = f(&mut scratch);
        self.lock_and(|pool| pool.push(scratch));
        result
    }

    fn lock_and<T>(&self, f: impl FnOnce(&mut Vec<Scratch>) -> T) -> T {
        // A push or pop cannot leave the list half changed, so a poisoned lock
        // is still safe to use.
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visit_reports_only_the_first_visit() {
        let mut scratch = Scratch::default();
        scratch.reset(3);
        assert!(scratch.visit(2));
        assert!(!scratch.visit(2));
        assert!(scratch.visit(0));
    }

    #[test]
    fn reset_forgets_marks_and_grows() {
        let mut scratch = Scratch::default();
        scratch.reset(1);
        scratch.visit(0);
        scratch.reset(2);
        assert!(scratch.visit(0));
        assert!(scratch.visit(1));
    }

    #[test]
    fn old_marks_do_not_return_when_the_generation_wraps() {
        let mut scratch = Scratch::default();
        scratch.reset(2);
        scratch.visit(0); // marked with generation 1
        scratch.generation = u32::MAX;
        scratch.reset(2);
        assert_eq!(scratch.generation, 1);
        assert!(scratch.visit(0));
        assert!(scratch.visit(1));
    }

    #[test]
    fn pool_reuses_returned_buffers_and_adds_one_when_all_are_taken() {
        let pool = ScratchPool::default();
        pool.with(|_| pool.with(|_| ()));
        assert_eq!(pool.lock_and(|p| p.len()), 2);
        pool.with(|_| ());
        assert_eq!(pool.lock_and(|p| p.len()), 2);
    }
}
