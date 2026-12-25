//! The CPU backend: the reference for every other one.

use crate::backend::{Backend, CacheShape, Precision};
use crate::error::Result;
use crate::ops::{self, KeysValues};
use crate::tensor::{F16, Matrix};

pub struct Cpu;

pub struct LayerCache {
    shape: CacheShape,
    storage: Storage,
}

enum Storage {
    Half(Values<F16>),
    Full(Values<f32>),
}

/// Laid out as `[kv_head][position][head_dim]`, so that attention reads each
/// head's history from start to end.
struct Values<T> {
    keys: Vec<T>,
    values: Vec<T>,
}

impl Backend for Cpu {
    const BATCH: usize = 128;
    const EXACT: bool = true;

    type Tensor = Vec<f32>;
    type Matrix = Matrix;
    type Vector = Vec<f32>;
    type LayerCache = LayerCache;

    fn matrix(&self, matrix: Matrix) -> Result<Matrix> {
        Ok(matrix)
    }

    fn vector(&self, values: Vec<f32>) -> Result<Vec<f32>> {
        Ok(values)
    }

    /// The allocator returns zeroed pages lazily, so memory is only used as
    /// positions are filled.
    fn layer_cache(&self, shape: CacheShape, precision: Precision) -> Result<LayerCache> {
        let storage = match precision {
            Precision::Half => Storage::Half(Values::new(shape.values())),
            Precision::Full => Storage::Full(Values::new(shape.values())),
        };
        Ok(LayerCache { shape, storage })
    }

    fn tensor(&self, values: Vec<f32>, _cols: usize) -> Result<Vec<f32>> {
        Ok(values)
    }

    fn read(&self, tensor: &Vec<f32>) -> Result<Vec<f32>> {
        Ok(tensor.clone())
    }

    fn last_row(&self, mut tensor: Vec<f32>, cols: usize) -> Vec<f32> {
        tensor.drain(..tensor.len() - cols);
        tensor
    }

    fn linear(&self, weights: &Matrix, x: &Vec<f32>) -> Result<Vec<f32>> {
        let mut out = vec![0.0; x.len() / weights.cols() * weights.rows()];
        ops::linear(weights, x, &mut out);
        Ok(out)
    }

    fn rms_norm(&self, x: &Vec<f32>, weight: &Vec<f32>, eps: f32) -> Result<Vec<f32>> {
        let mut out = x.clone();
        ops::rms_norm(&mut out, weight, eps);
        Ok(out)
    }

    fn prepare_heads(
        &self,
        mut x: Vec<f32>,
        weight: &Vec<f32>,
        eps: f32,
        rotation: &Vec<f32>,
    ) -> Result<Vec<f32>> {
        ops::rms_norm(&mut x, weight, eps);
        ops::rotate(&mut x, rotation, weight.len());
        Ok(x)
    }

    fn attention(
        &self,
        queries: &Vec<f32>,
        keys: &Vec<f32>,
        values: &Vec<f32>,
        cache: &mut LayerCache,
        first_position: usize,
    ) -> Result<Vec<f32>> {
        let shape = cache.shape;
        Ok(match &mut cache.storage {
            Storage::Half(cached) => cached.attend(shape, first_position, queries, keys, values),
            Storage::Full(cached) => cached.attend(shape, first_position, queries, keys, values),
        })
    }

    fn silu_gate(&self, mut gate: Vec<f32>, up: &Vec<f32>) -> Result<Vec<f32>> {
        ops::silu_gate(&mut gate, up);
        Ok(gate)
    }

    fn add(&self, mut x: Vec<f32>, y: &Vec<f32>) -> Result<Vec<f32>> {
        ops::add(&mut x, y);
        Ok(x)
    }
}

impl<T: Clone + Default + From<f32> + ops::Widen + Sync> Values<T> {
    fn new(len: usize) -> Self {
        Values {
            keys: vec![T::default(); len],
            values: vec![T::default(); len],
        }
    }

    fn attend(
        &mut self,
        shape: CacheShape,
        first_position: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
    ) -> Vec<f32> {
        let dim = shape.head_dim;
        for (from, to) in [(keys, &mut self.keys), (values, &mut self.values)] {
            for (i, row) in from.chunks_exact(dim).enumerate() {
                let (token, head) = (i / shape.kv_heads, i % shape.kv_heads);
                let position = first_position + token;
                assert!(position < shape.capacity);
                let start = (head * shape.capacity + position) * dim;
                for (to, value) in to[start..][..dim].iter_mut().zip(row) {
                    *to = T::from(*value);
                }
            }
        }
        let cached = KeysValues {
            keys: &self.keys,
            values: &self.values,
            kv_heads: shape.kv_heads,
            capacity: shape.capacity,
        };
        let heads = shape.kv_heads * queries.len() / keys.len();
        let mut out = vec![0.0; queries.len()];
        ops::attention(queries, &cached, first_position, heads, dim, &mut out);
        out
    }
}
