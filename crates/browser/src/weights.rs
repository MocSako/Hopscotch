//! The model file: every matrix and vector, in the order [`Model::load`] asks
//! for them.
//!
//! A vector is `f32` values. A matrix is one `f32` scale per row, then one byte
//! per value. Everything is little-endian.
//!
//! [`Model::load`]: crate::model::Model::load

use crate::model::{Matrix, Weights};

/// Reads a model file.
pub struct Packed<'a>(pub &'a [u8]);

impl Packed<'_> {
    fn take(&mut self, len: usize) -> Result<&[u8], String> {
        let (taken, rest) = self
            .0
            .split_at_checked(len)
            .ok_or("the model file ends too early")?;
        self.0 = rest;
        Ok(taken)
    }

    fn floats(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let (values, _) = self.take(len * 4)?.as_chunks();
        Ok(values
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect())
    }
}

impl Weights for Packed<'_> {
    fn vector(&mut self, _name: &str, len: usize) -> Result<Vec<f32>, String> {
        self.floats(len)
    }

    fn matrix(&mut self, _name: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
        Ok(Matrix {
            cols,
            scales: self.floats(rows)?,
            values: self.take(rows * cols)?.iter().map(|&x| x as i8).collect(),
        })
    }
}

#[cfg(not(target_family = "wasm"))]
pub use pack::pack;

#[cfg(not(target_family = "wasm"))]
mod pack {
    use safetensors::{Dtype, SafeTensors};

    use crate::model::{Matrix, Model, Weights};

    /// Turns the original `model.safetensors` into a model file, a quarter of
    /// its size.
    pub fn pack(original: &[u8]) -> Result<Vec<u8>, String> {
        let tensors = SafeTensors::deserialize(original).map_err(|error| error.to_string())?;
        let mut packer = Packer {
            tensors,
            out: Vec::new(),
        };
        Model::load(&mut packer)?;
        Ok(packer.out)
    }

    /// Hands out the original weights and writes down what it was asked for.
    struct Packer<'a> {
        tensors: SafeTensors<'a>,
        out: Vec<u8>,
    }

    impl Packer<'_> {
        fn read(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
            let tensor = self.tensors.tensor(name).map_err(|e| e.to_string())?;
            if tensor.dtype() != Dtype::F32 || tensor.data().len() != len * 4 {
                return Err(format!("{name} is not {len} floats"));
            }
            let (values, _) = tensor.data().as_chunks();
            Ok(values
                .iter()
                .map(|&value| f32::from_le_bytes(value))
                .collect())
        }

        fn write(&mut self, values: &[f32]) {
            self.out.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        }
    }

    impl Weights for Packer<'_> {
        fn vector(&mut self, name: &str, len: usize) -> Result<Vec<f32>, String> {
            let values = self.read(name, len)?;
            self.write(&values);
            Ok(values)
        }

        fn matrix(&mut self, name: &str, rows: usize, cols: usize) -> Result<Matrix, String> {
            let matrix = quantize(&self.read(name, rows * cols)?, cols);
            self.write(&matrix.scales);
            self.out.extend(matrix.values.iter().map(|&x| x as u8));
            Ok(matrix)
        }
    }

    /// Rounds each row to whole numbers from -127 to 127 times a scale.
    fn quantize(values: &[f32], cols: usize) -> Matrix {
        let largest = |row: &[f32]| row.iter().fold(0.0f32, |max, x| max.max(x.abs()));
        let rows = values.chunks_exact(cols);
        let scales: Vec<f32> = rows.clone().map(|row| largest(row) / 127.0).collect();
        // A row of zeros has scale 0, and 0 / 0 casts to 0.
        let round = |(row, &scale): (&[f32], &f32)| -> Vec<i8> {
            row.iter().map(|x| (x / scale).round() as i8).collect()
        };
        Matrix {
            cols,
            values: rows.zip(&scales).flat_map(round).collect(),
            scales,
        }
    }

    #[cfg(test)]
    mod tests {
        use safetensors::tensor::{TensorView, serialize};

        use super::super::Packed;
        use super::*;

        #[test]
        fn a_packed_matrix_and_vector_read_back() {
            let floats = |values: &[f32]| -> Vec<u8> {
                values.iter().flat_map(|x| x.to_le_bytes()).collect()
            };
            let matrix = floats(&[1.27, -0.5, 0.0, 0.0]);
            let vector = floats(&[0.1, 0.2]);
            let view = |shape: Vec<usize>, data| TensorView::new(Dtype::F32, shape, data).unwrap();
            let tensors = [
                ("m", view(vec![2, 2], &matrix)),
                ("v", view(vec![2], &vector)),
            ];
            let file = serialize(tensors, None).unwrap();
            let mut packer = Packer {
                tensors: SafeTensors::deserialize(&file).unwrap(),
                out: Vec::new(),
            };
            packer.matrix("m", 2, 2).unwrap();
            packer.vector("v", 2).unwrap();
            assert!(packer.vector("v", 3).is_err());

            let mut packed = Packed(&packer.out);
            let matrix = packed.matrix("m", 2, 2).unwrap();
            assert_eq!(matrix.values, [127, -50, 0, 0]);
            assert!((matrix.scales[0] - 0.01).abs() < 1e-6);
            assert_eq!(packed.vector("v", 2).unwrap(), [0.1, 0.2]);
            assert!(packed.vector("v", 1).is_err());
        }
    }
}
