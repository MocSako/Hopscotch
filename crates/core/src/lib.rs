//! Nearest neighbor search over `f32` vectors.
//!
//! [`BruteForce`] compares a query with every vector, so it is exact and slow.
//! [`Hnsw`] walks a layered graph, so it is approximate and fast. Both
//! implement [`Index`], and brute force is the reference that HNSW is tested
//! against. [`Compact`] is a small copy of an HNSW index for downloading.
//!
//! ```
//! use hopscotch::{Hnsw, Index, Params};
//!
//! let mut index = Hnsw::new(2, Params::default())?;
//! index.insert(&[0.0, 0.0])?;
//! let id = index.insert(&[3.0, 4.0])?;
//!
//! let hits = index.search(&[3.0, 3.0], 1, 10)?;
//! assert_eq!(hits, [(id, 1.0)]);
//! # Ok::<(), hopscotch::Error>(())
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
pub use hnsw::{Compact, Hnsw, Params};
pub use index::Index;
