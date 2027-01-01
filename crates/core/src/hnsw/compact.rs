//! A small, read-only copy of a cosine index, meant for downloading.
//!
//! Vectors keep 4 bits per value, and links are stored as gaps between sorted
//! ids. Everything is little-endian. A 20-byte header is followed by:
//!
//! 1. the top layer of each node, one byte each
//! 2. for each node and each of its layers from 0 up, the number of links as
//!    a byte, then the gap before each id as a LEB128 number
//! 3. the vectors, two values per byte with the first in the low half, each
//!    from -7 to 7 with 8 added
//!
//! | Offset | Header field | Type |
//! | ------ | ------------ | ---- |
//! | 0      | `HOPC`       |      |
//! | 4      | version      | u32  |
//! | 8      | dimension    | u32  |
//! | 12     | node count   | u32  |
//! | 16     | entry point  | u32  |

use std::io::Read;

use super::file::{malformed, name_early_end, read_array, read_u32};
use super::graph::Graph;
use super::scratch::ScratchPool;
use super::{Hnsw, Index};
use crate::{Error, Metric};

const MAGIC: [u8; 4] = *b"HOPC";
const VERSION: u32 = 1;
/// The largest stored value.
const MAX: f32 = 7.0;

impl Hnsw {
    /// Writes the index in the form that [`Compact`] reads.
    ///
    /// It must be a cosine index with at least one vector.
    pub fn to_compact(&self) -> Result<Vec<u8>, Error> {
        if self.params.metric != Metric::Cosine {
            return Err(Error::InvalidParams("only a cosine index can be compacted"));
        }
        let Some(entry) = self.entry else {
            return Err(Error::InvalidParams("an empty index cannot be compacted"));
        };
        let dim = u32::try_from(self.dim)
            .map_err(|_| Error::InvalidParams("dimension is too large to save"))?;

        let mut out = MAGIC.to_vec();
        for value in [VERSION, dim, self.len() as u32, entry] {
            out.extend(value.to_le_bytes());
        }
        out.extend(self.links.iter().map(|layers| (layers.len() - 1) as u8));
        for links in self.links.iter().flatten() {
            let mut links = links.clone();
            links.sort_unstable();
            out.push(links.len() as u8);
            let mut previous = 0;
            for id in links {
                write_gap(&mut out, id - previous);
                previous = id;
            }
        }
        for vector in self.vectors.chunks_exact(self.dim) {
            let values: Vec<u8> = quantize(vector).map(|value| (value + 8) as u8).collect();
            out.extend(values.chunks(2).map(|pair| match pair {
                [low, high] => low | high << 4,
                _ => pair[0],
            }));
        }
        Ok(out)
    }
}

/// Rounds a vector to whole numbers from -7 to 7.
///
/// The scale is set by the 99.5th percentile, because a few large values would
/// otherwise leave the rest with only two or three levels.
fn quantize(vector: &[f32]) -> impl Iterator<Item = i8> {
    let mut sizes: Vec<f32> = vector.iter().map(|x| x.abs()).collect();
    sizes.sort_unstable_by(f32::total_cmp);
    let largest = sizes[sizes.len() - 1];
    let typical = sizes[(sizes.len() * 995).div_ceil(1000) - 1];
    let scale = MAX / if typical > 0.0 { typical } else { largest };
    vector
        .iter()
        .map(move |x| (x * scale).round().clamp(-MAX, MAX) as i8)
}

fn write_gap(out: &mut Vec<u8>, mut gap: u32) {
    while gap > 0x7f {
        out.push(gap as u8 | 0x80);
        gap >>= 7;
    }
    out.push(gap as u8);
}

fn read_gap(input: &mut impl Read) -> Result<u32, Error> {
    let mut gap = 0;
    for shift in (0..32).step_by(7) {
        let [byte] = read_array(input)?;
        gap |= u32::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            return Ok(gap);
        }
    }
    Err(malformed("has a gap that is too large"))
}

/// A read-only cosine index that takes a quarter of the memory of [`Hnsw`].
///
/// It walks the same graph, but compares rounded vectors, so results differ a
/// little from the index it was made from.
///
/// ```
/// use hopscotch::{Compact, Hnsw, Index, Metric, Params};
///
/// let params = Params { metric: Metric::Cosine, ..Params::default() };
/// let mut index = Hnsw::new(2, params)?;
/// index.insert(&[1.0, 0.0])?;
/// index.insert(&[0.0, 1.0])?;
///
/// let compact = Compact::from_bytes(&index.to_compact()?)?;
/// assert_eq!(compact.search(&[0.1, 0.9], 1, 10)?[0].0, 1);
/// # Ok::<(), hopscotch::Error>(())
/// ```
pub struct Compact {
    dim: usize,
    vectors: Vec<i8>, // flat, n * dim
    /// 1 / length of each rounded vector.
    scales: Vec<f32>,
    links: Vec<u32>,
    /// Where each node's layer 0 is in `ends`, with one more at the end.
    layers: Vec<u32>,
    /// Where each layer's links end, and so where the next layer's start.
    ends: Vec<u32>,
    entry: u32,
    scratch: ScratchPool,
}

impl Compact {
    /// Reads what [`Hnsw::to_compact`] wrote.
    ///
    /// The whole graph is checked, so damaged bytes give an error here and
    /// cannot make a later search panic.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        read(bytes).map_err(name_early_end)
    }

    fn top_layer(&self, id: u32) -> usize {
        let id = id as usize;
        (self.layers[id + 1] - self.layers[id] - 1) as usize
    }

    fn check_links(&self) -> Result<(), Error> {
        let nodes = self.len() as u32;
        let highest = (0..nodes).map(|id| self.top_layer(id)).max();
        if self.entry >= nodes || Some(self.top_layer(self.entry)) != highest {
            return Err(malformed("has an entry point below the top layer"));
        }
        for id in 0..nodes {
            for layer in 0..=self.top_layer(id) {
                let exists = |&link: &u32| link < nodes && self.top_layer(link) >= layer;
                if !self.links(id, layer).iter().all(exists) {
                    return Err(malformed("links to a node that does not exist"));
                }
            }
        }
        Ok(())
    }
}

fn read(mut input: &[u8]) -> Result<Compact, Error> {
    let input = &mut input;
    if read_array(input)? != MAGIC {
        return Err(malformed("is not a compact Hopscotch index"));
    }
    let version = read_u32(input)?;
    if version != VERSION {
        return Err(Error::Format(format!("version {version} is not supported")));
    }
    let dim = read_u32(input)? as usize;
    let nodes = read_u32(input)? as usize;
    let entry = read_u32(input)?;
    if dim == 0 || nodes == 0 {
        return Err(malformed("is empty"));
    }
    // Checked before allocating, so that a corrupt count cannot ask for more
    // memory than the bytes could fill.
    if (input.len() / nodes) < dim.div_ceil(2) {
        return Err(malformed("is too short for its node count"));
    }

    let mut tops = vec![0; nodes];
    input.read_exact(&mut tops)?;
    let mut layers = vec![0];
    let mut ends = Vec::new();
    let mut links = Vec::new();
    for top in tops {
        for _ in 0..=top {
            let [count] = read_array(input)?;
            let mut id = 0u32;
            for _ in 0..count {
                id = id
                    .checked_add(read_gap(input)?)
                    .ok_or_else(|| malformed("links to a node that does not exist"))?;
                links.push(id);
            }
            ends.push(links.len() as u32);
        }
        layers.push(ends.len() as u32);
    }

    let mut vectors = Vec::with_capacity(nodes * dim);
    let mut scales = Vec::with_capacity(nodes);
    let mut packed = vec![0; dim.div_ceil(2)];
    for _ in 0..nodes {
        input.read_exact(&mut packed)?;
        let values = packed.iter().flat_map(|pair| [pair & 0xf, pair >> 4]);
        vectors.extend(values.take(dim).map(|value| value as i8 - 8));
        scales.push(inverse_length(&vectors[vectors.len() - dim..])?);
    }
    if !input.is_empty() {
        return Err(malformed("has extra bytes at the end"));
    }

    let compact = Compact {
        dim,
        vectors,
        scales,
        links,
        layers,
        ends,
        entry,
        scratch: ScratchPool::default(),
    };
    compact.check_links()?;
    Ok(compact)
}

fn inverse_length(vector: &[i8]) -> Result<f32, Error> {
    match dot(vector, vector) {
        0 => Err(Error::ZeroVector),
        squared => Ok(1.0 / (squared as f32).sqrt()),
    }
}

/// Whole-number sums can be reordered, so the compiler vectorizes this by itself.
fn dot(a: &[i8], b: &[i8]) -> i32 {
    let products = a.iter().zip(b).map(|(&x, &y)| i32::from(x) * i32::from(y));
    products.sum()
}

/// A query rounded to 8 bits. It is only one vector, so it can keep more detail
/// than the stored ones.
pub(super) struct Query {
    values: Vec<i8>,
    scale: f32,
}

impl Graph for Compact {
    type Query = Query;

    fn nodes(&self) -> usize {
        self.scales.len()
    }

    fn links(&self, id: u32, layer: usize) -> &[u32] {
        let at = self.layers[id as usize] as usize + layer;
        let start = if at == 0 { 0 } else { self.ends[at - 1] };
        &self.links[start as usize..self.ends[at] as usize]
    }

    fn distance(&self, query: &Query, id: u32) -> f32 {
        let id = id as usize;
        let vector = &self.vectors[id * self.dim..][..self.dim];
        1.0 - dot(&query.values, vector) as f32 * query.scale * self.scales[id]
    }
}

impl Index for Compact {
    fn search(&self, query: &[f32], k: usize, ef: usize) -> Result<Vec<(u32, f32)>, Error> {
        let query = Metric::Cosine.prepare(query, self.dim)?;
        if k == 0 {
            return Ok(Vec::new());
        }
        let largest = query.iter().fold(0.0f32, |max, x| max.max(x.abs()));
        let values: Vec<i8> = query
            .iter()
            .map(|x| (x / largest * 127.0).round() as i8)
            .collect();
        let query = Query {
            scale: inverse_length(&values)?,
            values,
        };
        let nearest = self.scratch.with(|scratch| {
            let top = self.top_layer(self.entry);
            let starts = self.descend(&query, self.entry, top, 0, scratch);
            self.search_layer(&query, &starts, ef.max(k), 0, scratch)
        });
        Ok(nearest.iter().take(k).map(|n| (n.id, n.distance)).collect())
    }

    fn len(&self) -> usize {
        self.nodes()
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn metric(&self) -> Metric {
        Metric::Cosine
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_uses_the_whole_range() {
        let values: Vec<i8> = quantize(&[0.7, -0.35, 0.0, 0.1]).collect();
        assert_eq!(values, [7, -4, 0, 1]);
    }

    #[test]
    fn quantize_clips_a_rare_large_value() {
        let mut vector = [0.1; 400];
        vector[3] = 5.0;
        let values: Vec<i8> = quantize(&vector).collect();
        assert_eq!(values, [7; 400]);
    }

    #[test]
    fn quantize_keeps_a_vector_that_is_mostly_zero() {
        let mut vector = [0.0; 400];
        vector[3] = -0.2;
        assert_eq!(quantize(&vector).nth(3), Some(-7));
    }

    #[test]
    fn gaps_of_every_size_survive() {
        for gap in [0, 1, 127, 128, 16_383, 16_384, u32::MAX] {
            let mut bytes = Vec::new();
            write_gap(&mut bytes, gap);
            assert_eq!(read_gap(&mut bytes.as_slice()).unwrap(), gap);
        }
    }

    #[test]
    fn rejects_a_gap_that_never_ends() {
        assert!(read_gap(&mut [0xff; 9].as_slice()).is_err());
    }
}
