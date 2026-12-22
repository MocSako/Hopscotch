//! Nearest neighbor search over `f32` vectors.

mod distance;
mod error;
mod topk;
pub mod vecs;

pub use distance::{Metric, l2_squared};
pub use error::Error;
