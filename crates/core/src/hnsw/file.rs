//! The `.hop` index file.
//!
//! Everything is little-endian. A 64-byte header is followed by:
//!
//! 1. the vectors, `n * dim` values of `f32`
//! 2. the top layer of each node, one byte each
//! 3. for each node and each of its layers from 0 up, the number of links as
//!    a `u16`, then that many `u32` ids
//!
//! | Offset | Header field                       | Type |
//! | ------ | ---------------------------------- | ---- |
//! | 0      | `HOP1`                             |      |
//! | 4      | version                            | u32  |
//! | 8      | metric                             | u32  |
//! | 12     | dimension                          | u32  |
//! | 16     | node count                         | u64  |
//! | 24     | `m`                                | u32  |
//! | 28     | `ef_construction`                  | u32  |
//! | 32     | seed                               | u64  |
//! | 40     | top layer                          | u32  |
//! | 44     | entry point, or `u32::MAX` if none | u32  |
//! | 48     | reserved, zero                     |      |

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use super::{Hnsw, Params};
use crate::{Error, Index, Metric};

const MAGIC: [u8; 4] = *b"HOP1";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 64;
const NO_ENTRY: u32 = u32::MAX;

impl Hnsw {
    /// Writes the index to a file, replacing any file already there.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let header = self.header()?;
        let mut out = BufWriter::new(File::create(path)?);
        out.write_all(&header)?;
        for value in &self.vectors {
            out.write_all(&value.to_le_bytes())?;
        }
        for layers in &self.links {
            out.write_all(&[(layers.len() - 1) as u8])?;
        }
        for links in self.links.iter().flatten() {
            out.write_all(&(links.len() as u16).to_le_bytes())?;
            for id in links {
                out.write_all(&id.to_le_bytes())?;
            }
        }
        out.flush()?;
        Ok(())
    }

    /// Reads an index that [`save`](Hnsw::save) wrote.
    ///
    /// The whole graph is checked, so a damaged file gives an error here and
    /// cannot make a later search panic.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, Error> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        read(BufReader::new(file), len).map_err(name_early_end)
    }

    fn header(&self) -> Result<[u8; HEADER_LEN], Error> {
        let dim = u32::try_from(self.dim)
            .map_err(|_| Error::InvalidParams("dimension is too large to save"))?;
        let ef_construction = u32::try_from(self.params.ef_construction)
            .map_err(|_| Error::InvalidParams("ef_construction is too large to save"))?;

        let mut header = [0; HEADER_LEN];
        let mut put = |at: usize, bytes: &[u8]| header[at..at + bytes.len()].copy_from_slice(bytes);
        put(0, &MAGIC);
        put(4, &VERSION.to_le_bytes());
        put(8, &(self.params.metric as u32).to_le_bytes());
        put(12, &dim.to_le_bytes());
        put(16, &(self.len() as u64).to_le_bytes());
        put(24, &(self.params.m as u32).to_le_bytes());
        put(28, &ef_construction.to_le_bytes());
        put(32, &self.params.seed.to_le_bytes());
        put(40, &(self.max_level as u32).to_le_bytes());
        put(44, &self.entry.unwrap_or(NO_ENTRY).to_le_bytes());
        Ok(header)
    }
}

/// Reads an index from a file of `file_len` bytes.
fn read(mut input: impl Read, file_len: u64) -> Result<Hnsw, Error> {
    if read_array(&mut input)? != MAGIC {
        return Err(malformed("is not a Hopscotch index"));
    }
    let version = read_u32(&mut input)?;
    if version != VERSION {
        return Err(Error::Format(format!("version {version} is not supported")));
    }
    let metric = match read_u32(&mut input)? {
        0 => Metric::L2,
        1 => Metric::Cosine,
        other => return Err(Error::Format(format!("metric {other} is not known"))),
    };
    let dim = read_u32(&mut input)? as usize;
    let nodes = u64::from_le_bytes(read_array(&mut input)?);
    let params = Params {
        metric,
        m: read_u32(&mut input)? as usize,
        ef_construction: read_u32(&mut input)? as usize,
        seed: u64::from_le_bytes(read_array(&mut input)?),
    };
    let max_level = read_u32(&mut input)? as usize;
    let entry = read_u32(&mut input)?;
    if read_array(&mut input)? != [0; 16] {
        return Err(malformed("has data in the reserved header bytes"));
    }
    let mut index = Hnsw::new(dim, params)?;

    // Checked before allocating, so that a corrupt count cannot ask for more
    // memory than the file could fill.
    let node_len = dim as u64 * 4 + 1;
    let fits = nodes
        .checked_mul(node_len)
        .is_some_and(|len| len <= file_len.saturating_sub(HEADER_LEN as u64));
    if !fits || nodes > u64::from(u32::MAX) {
        return Err(malformed("is too short for its node count"));
    }
    let nodes = nodes as usize;

    index.vectors.reserve_exact(nodes * dim);
    for _ in 0..nodes * dim {
        let value = f32::from_le_bytes(read_array(&mut input)?);
        index.vectors.push(value);
    }
    if !index.vectors.iter().all(|x| x.is_finite()) {
        return Err(Error::NonFinite);
    }

    let mut levels = vec![0; nodes];
    input.read_exact(&mut levels)?;
    index.links.reserve_exact(nodes);
    for level in levels {
        let layers = (0..=level).map(|_| read_links(&mut input));
        index.links.push(layers.collect::<Result<_, _>>()?);
    }
    if input.read(&mut [0])? != 0 {
        return Err(malformed("has extra bytes at the end"));
    }

    index.entry = (entry != NO_ENTRY).then_some(entry);
    index.max_level = max_level;
    index.check_invariants().map_err(Error::Format)?;
    Ok(index)
}

fn read_links(input: &mut impl Read) -> Result<Vec<u32>, Error> {
    let count = u16::from_le_bytes(read_array(input)?);
    (0..count).map(|_| read_u32(input)).collect()
}

pub(super) fn read_u32(input: &mut impl Read) -> Result<u32, Error> {
    Ok(u32::from_le_bytes(read_array(input)?))
}

pub(super) fn read_array<const N: usize>(input: &mut impl Read) -> Result<[u8; N], Error> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// Reading past the end means that the file is damaged, not that reading failed.
pub(super) fn name_early_end(error: Error) -> Error {
    match error {
        Error::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof => malformed("ends too early"),
        error => error,
    }
}

pub(super) fn malformed(problem: &str) -> Error {
    Error::Format(format!("index {problem}"))
}
