//! Readers for the `.fvecs` and `.ivecs` files that SIFT1M ships as.
//!
//! Both formats repeat one record per vector: the dimension as a little-endian
//! `i32`, then that many 4-byte values. `.fvecs` holds `f32` vectors and
//! `.ivecs` holds integer ids, such as ground truth neighbors.

use std::fs::File;
use std::io::{BufReader, Read};
use std::marker::PhantomData;
use std::path::Path;

use crate::Error;

/// A 4-byte value stored in a vector file.
pub trait Element {
    fn from_le_bytes(bytes: [u8; 4]) -> Self;
}

impl Element for f32 {
    fn from_le_bytes(bytes: [u8; 4]) -> Self {
        f32::from_le_bytes(bytes)
    }
}

impl Element for u32 {
    fn from_le_bytes(bytes: [u8; 4]) -> Self {
        u32::from_le_bytes(bytes)
    }
}

/// Opens an `.fvecs` file.
pub fn open_fvecs(path: impl AsRef<Path>) -> Result<VecsReader<BufReader<File>, f32>, Error> {
    Ok(VecsReader::new(BufReader::new(File::open(path)?)))
}

/// Opens an `.ivecs` file.
pub fn open_ivecs(path: impl AsRef<Path>) -> Result<VecsReader<BufReader<File>, u32>, Error> {
    Ok(VecsReader::new(BufReader::new(File::open(path)?)))
}

/// Yields one vector at a time, so a large file never sits in memory whole.
///
/// Every vector must have the first one's dimension. The iterator ends after
/// the first error.
pub struct VecsReader<R, T> {
    input: R,
    dim: Option<usize>,
    failed: bool,
    element: PhantomData<T>,
}

impl<R: Read, T: Element> VecsReader<R, T> {
    pub fn new(input: R) -> Self {
        VecsReader {
            input,
            dim: None,
            failed: false,
            element: PhantomData,
        }
    }

    fn read_vector(&mut self) -> Result<Option<Vec<T>>, Error> {
        let header = self.read_up_to(4)?;
        if header.is_empty() {
            return Ok(None);
        }
        let header: [u8; 4] = header
            .try_into()
            .map_err(|_| Error::Format("file ends inside a dimension".into()))?;
        let dim = i32::from_le_bytes(header);
        if dim <= 0 {
            return Err(Error::Format(format!("dimension {dim} is not positive")));
        }
        let dim = dim as usize;
        let expected = *self.dim.get_or_insert(dim);
        if dim != expected {
            return Err(Error::Format(format!(
                "dimension changes from {expected} to {dim}"
            )));
        }

        let bytes = self.read_up_to(dim as u64 * 4)?;
        if bytes.len() != dim * 4 {
            return Err(Error::Format("file ends inside a vector".into()));
        }
        let values = bytes
            .chunks_exact(4)
            .map(|b| T::from_le_bytes([b[0], b[1], b[2], b[3]]));
        Ok(Some(values.collect()))
    }

    /// Reads `count` bytes, or fewer at the end of the file.
    ///
    /// The buffer grows with what is really there, so a corrupt dimension
    /// cannot trigger a huge allocation.
    fn read_up_to(&mut self, count: u64) -> Result<Vec<u8>, Error> {
        let mut bytes = Vec::new();
        self.input.by_ref().take(count).read_to_end(&mut bytes)?;
        Ok(bytes)
    }
}

impl<R: Read, T: Element> Iterator for VecsReader<R, T> {
    type Item = Result<Vec<T>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let vector = self.read_vector();
        self.failed = vector.is_err();
        vector.transpose()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two vectors of dimension 3: [1, 2, 3] and [-0.5, 0, 0.5].
    const FVECS: &[u8] = &[
        3, 0, 0, 0, 0, 0, 0x80, 0x3f, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, //
        3, 0, 0, 0, 0, 0, 0, 0xbf, 0, 0, 0, 0, 0, 0, 0, 0x3f,
    ];

    fn read<T: Element>(bytes: &[u8]) -> Result<Vec<Vec<T>>, Error> {
        VecsReader::new(bytes).collect()
    }

    fn format_error(bytes: &[u8]) -> String {
        match read::<f32>(bytes) {
            Err(Error::Format(reason)) => reason,
            other => panic!("expected a format error, got {other:?}"),
        }
    }

    #[test]
    fn parses_fvecs() {
        let vectors = read::<f32>(FVECS).unwrap();
        assert_eq!(vectors, [[1.0, 2.0, 3.0], [-0.5, 0.0, 0.5]]);
    }

    #[test]
    fn parses_ivecs() {
        let bytes = [2, 0, 0, 0, 7, 0, 0, 0, 0, 1, 0, 0];
        assert_eq!(read::<u32>(&bytes).unwrap(), [[7, 256]]);
    }

    #[test]
    fn an_empty_file_has_no_vectors() {
        assert!(read::<f32>(&[]).unwrap().is_empty());
    }

    #[test]
    fn opens_files_and_reports_missing_ones() {
        let path = std::env::temp_dir().join(format!("tiny-{}.fvecs", std::process::id()));
        std::fs::write(&path, FVECS).unwrap();
        let vectors: Result<Vec<_>, _> = open_fvecs(&path).unwrap().collect();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(vectors.unwrap().len(), 2);
        assert!(matches!(open_fvecs(&path), Err(Error::Io(_))));
    }

    #[test]
    fn rejects_truncated_files() {
        assert_eq!(format_error(&FVECS[..18]), "file ends inside a dimension");
        assert_eq!(format_error(&FVECS[..30]), "file ends inside a vector");
    }

    #[test]
    fn rejects_dimensions_that_are_not_positive() {
        assert_eq!(format_error(&[0; 4]), "dimension 0 is not positive");
        assert_eq!(format_error(&[0xff; 4]), "dimension -1 is not positive");
    }

    #[test]
    fn rejects_a_dimension_that_changes() {
        let mut bytes = FVECS.to_vec();
        bytes[16] = 2;
        assert_eq!(format_error(&bytes), "dimension changes from 3 to 2");
    }

    #[test]
    fn a_corrupt_dimension_fails_without_a_huge_allocation() {
        let bytes = i32::MAX.to_le_bytes();
        assert_eq!(format_error(&bytes), "file ends inside a vector");
    }

    #[test]
    fn stops_after_an_error() {
        let mut reader = VecsReader::<_, f32>::new(&FVECS[..30]);
        assert!(reader.next().unwrap().is_ok());
        assert!(reader.next().unwrap().is_err());
        assert!(reader.next().is_none());
    }
}
