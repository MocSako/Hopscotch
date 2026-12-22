//! Nearest neighbor search over `f32` vectors.

mod distance;
mod error;

pub use distance::l2_squared;
pub use error::Error;
