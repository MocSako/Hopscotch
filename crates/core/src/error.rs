use std::{fmt, io};

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The vector does not have the index's dimension.
    Dimension {
        expected: usize,
        actual: usize,
    },
    /// The vector contains NaN or an infinity.
    NonFinite,
    /// A zero vector has no direction, so it has no cosine distance.
    ZeroVector,
    InvalidParams(&'static str),
    /// Every `u32` id is in use.
    Full,
    /// A data file does not follow its format.
    Format(String),
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Dimension { expected, actual } => {
                write!(f, "expected a vector of dimension {expected}, got {actual}")
            }
            Error::NonFinite => write!(f, "vector contains NaN or an infinity"),
            Error::ZeroVector => write!(f, "zero vector has no cosine distance"),
            Error::InvalidParams(reason) => write!(f, "invalid parameters: {reason}"),
            Error::Full => write!(f, "index is full"),
            Error::Format(reason) => write!(f, "malformed file: {reason}"),
            Error::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Error::Io(error)
    }
}
