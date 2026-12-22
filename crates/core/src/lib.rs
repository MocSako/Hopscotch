//! Nearest neighbor search over `f32` vectors.
//!
//! [`BruteForce`] compares a query with every vector, so it is exact and slow.
//!
//! ```
//! use vectorforge::{BruteForce, Index, Metric};
//!
//! let mut index = BruteForce::new(2, Metric::L2)?;
//! index.insert(&[0.0, 0.0])?;
//! let id = index.insert(&[3.0, 4.0])?;
//!
//! // Distances are squared.
//! let hits = index.search(&[3.0, 2.0], 1, 0)?;
//! assert_eq!(hits, [(id, 4.0)]);
//! # Ok::<(), vectorforge::Error>(())
//! ```

mod brute_force;
mod distance;
mod error;
mod hnsw;
mod index;
mod topk;
pub mod vecs;

pub use brute_force::BruteForce;
pub use distance::{Metric, l2_squared};
pub use error::Error;
pub use index::Index;
