//! The CPU backend: the reference for every other one.

use crate::backend::{Backend, CacheShape, DeltaShape, DeltaWeights, Precision};
use crate::error::{Error, Result};
use crate::ops::{self, KeysValues, Stored};
use crate::tensor::{F16, Matrix};

pub struct Cpu;

pub struct LayerCache {
    shape: CacheShape,
    storage: Storage,
}

/// What a recurrent layer remembers.
pub struct DeltaState {
    shape: DeltaShape,
    /// `[value_head][key_dim][value_dim]`
    memory: Vec<f32>,
    /// Queries, keys and values of the last tokens, for the convolution.
    history: Vec<f32>,
}

enum Storage {
    Half(Values<F16>),
    Full(Values<f32>),
    Byte(Values<i8>),
}

/// Laid out as `[kv_head][position][row]`, so that attention reads each head's
/// history from start to end.
#[derive(Default)]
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
    type DeltaWeights = DeltaWeights;
    type DeltaState = DeltaState;

    fn matrix(&self, matrix: Matrix) -> Result<Matrix> {
        Ok(matrix)
    }

    fn vector(&self, values: Vec<f32>) -> Result<Vec<f32>> {
        Ok(values)
    }

    fn layer_cache(
        &self,
        shape: CacheShape,
        _limit: usize,
        precision: Precision,
    ) -> Result<LayerCache> {
        let storage = match precision {
            Precision::Half => Storage::Half(Values::default()),
            Precision::Full => Storage::Full(Values::default()),
            Precision::Byte => Storage::Byte(Values::default()),
        };
        let empty = CacheShape {
            capacity: 0,
            ..shape
        };
        let mut cache = LayerCache {
            shape: empty,
            storage,
        };
        self.grow_cache(&mut cache, shape.capacity, 0)?;
        Ok(cache)
    }

    fn grow_cache(&self, cache: &mut LayerCache, capacity: usize, filled: usize) -> Result<()> {
        if capacity <= cache.shape.capacity {
            return Ok(());
        }
        let to = CacheShape {
            capacity,
            ..cache.shape
        };
        match &mut cache.storage {
            Storage::Half(cached) => cached.grow(cache.shape, to, filled)?,
            Storage::Full(cached) => cached.grow(cache.shape, to, filled)?,
            Storage::Byte(cached) => cached.grow(cache.shape, to, filled)?,
        }
        cache.shape = to;
        Ok(())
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
        rotary_dim: usize,
    ) -> Result<Vec<f32>> {
        ops::rms_norm(&mut x, weight, eps);
        ops::rotate(&mut x, rotation, rotary_dim, weight.len());
        Ok(x)
    }

    fn store(
        &self,
        keys: &Vec<f32>,
        values: &Vec<f32>,
        cache: &mut LayerCache,
        first_position: usize,
    ) -> Result<()> {
        let shape = cache.shape;
        match &mut cache.storage {
            Storage::Half(cached) => cached.store(shape, first_position, keys, values),
            Storage::Full(cached) => cached.store(shape, first_position, keys, values),
            Storage::Byte(cached) => cached.store(shape, first_position, keys, values),
        }
        Ok(())
    }

    fn read_cache(&self, cache: &LayerCache, filled: usize) -> Result<[Vec<f32>; 2]> {
        Ok(match &cache.storage {
            Storage::Half(cached) => cached.unpack(cache.shape, filled),
            Storage::Full(cached) => cached.unpack(cache.shape, filled),
            Storage::Byte(cached) => cached.unpack(cache.shape, filled),
        })
    }

    fn attention(
        &self,
        queries: &Vec<f32>,
        heads: usize,
        cache: &LayerCache,
        first_position: usize,
    ) -> Result<Vec<f32>> {
        let shape = cache.shape;
        Ok(match &cache.storage {
            Storage::Half(cached) => cached.attend(shape, first_position, queries, heads),
            Storage::Full(cached) => cached.attend(shape, first_position, queries, heads),
            Storage::Byte(cached) => cached.attend(shape, first_position, queries, heads),
        })
    }

    fn silu_gate(&self, mut gate: Vec<f32>, up: &Vec<f32>) -> Result<Vec<f32>> {
        ops::silu_gate(&mut gate, up);
        Ok(gate)
    }

    fn sigmoid_gate(&self, mut x: Vec<f32>, gate: &Vec<f32>) -> Result<Vec<f32>> {
        ops::sigmoid_gate(&mut x, gate);
        Ok(x)
    }

    fn split(&self, x: &Vec<f32>, dim: usize) -> Result<[Vec<f32>; 2]> {
        let take = |first: usize| {
            let parts = x.chunks_exact(dim).skip(first).step_by(2);
            parts.flatten().copied().collect()
        };
        Ok([take(0), take(1)])
    }

    fn delta_weights(&self, weights: DeltaWeights) -> Result<DeltaWeights> {
        Ok(weights)
    }

    fn delta_state(&self, shape: DeltaShape) -> Result<DeltaState> {
        Ok(DeltaState {
            shape,
            memory: vec![0.0; shape.memory()],
            history: vec![0.0; shape.history()],
        })
    }

    fn new_delta_state(&self, like: &DeltaState) -> Result<DeltaState> {
        self.delta_state(like.shape)
    }

    fn copy_delta_state(&self, from: &DeltaState, to: &mut DeltaState) -> Result<()> {
        to.memory.copy_from_slice(&from.memory);
        to.history.copy_from_slice(&from.history);
        Ok(())
    }

    fn clear_delta_state(&self, state: &mut DeltaState) -> Result<()> {
        state.memory.fill(0.0);
        state.history.fill(0.0);
        Ok(())
    }

    fn delta_rule(
        &self,
        mixed: &Vec<f32>,
        write: &Vec<f32>,
        decay: &Vec<f32>,
        weights: &DeltaWeights,
        state: &mut DeltaState,
    ) -> Result<Vec<f32>> {
        let mixed = ops::convolve(mixed, weights, &mut state.history);
        Ok(ops::delta_rule(
            mixed,
            write,
            decay,
            weights,
            &mut state.memory,
        ))
    }

    fn add(&self, mut x: Vec<f32>, y: &Vec<f32>) -> Result<Vec<f32>> {
        ops::add(&mut x, y);
        Ok(x)
    }
}

impl<T: Stored> Values<T> {
    /// Extends the allocations, then moves each head's history to its new place.
    /// Nothing changes unless there is memory for both.
    fn grow(&mut self, from: CacheShape, to: CacheShape, filled: usize) -> Result<()> {
        let row_len = T::row_len(to.head_dim);
        let len = to.rows() * row_len;
        for stored in [&mut self.keys, &mut self.values] {
            // `reserve` and `resize` alone may take twice what is needed.
            stored
                .try_reserve_exact(len - stored.len())
                .map_err(|e| Error::new(format!("cannot make room in the cache: {e}")))?;
        }
        for stored in [&mut self.keys, &mut self.values] {
            stored.resize(len, T::default());
            // From the last head to the first, so that none lands on one that has
            // yet to move. The first is in place already.
            for head in (1..to.kv_heads).rev() {
                let start = head * from.capacity * row_len;
                let end = start + filled * row_len;
                stored.copy_within(start..end, head * to.capacity * row_len);
            }
        }
        Ok(())
    }

    fn store(&mut self, shape: CacheShape, first_position: usize, keys: &[f32], values: &[f32]) {
        let dim = shape.head_dim;
        let row_len = T::row_len(dim);
        for (from, to) in [(keys, &mut self.keys), (values, &mut self.values)] {
            for (i, row) in from.chunks_exact(dim).enumerate() {
                let (token, head) = (i / shape.kv_heads, i % shape.kv_heads);
                let position = first_position + token;
                assert!(position < shape.capacity);
                let start = (head * shape.capacity + position) * row_len;
                T::write(&mut to[start..][..row_len], row);
            }
        }
    }

    fn unpack(&self, shape: CacheShape, filled: usize) -> [Vec<f32>; 2] {
        [&self.keys, &self.values]
            .map(|rows| ops::unpack(rows, shape.capacity, filled, shape.head_dim))
    }

    fn attend(
        &self,
        shape: CacheShape,
        first_position: usize,
        queries: &[f32],
        heads: usize,
    ) -> Vec<f32> {
        let dim = shape.head_dim;
        let cached = KeysValues {
            keys: &self.keys,
            values: &self.values,
            kv_heads: shape.kv_heads,
            capacity: shape.capacity,
        };
        let mut out = vec![0.0; queries.len()];
        ops::attention(queries, &cached, first_position, heads, dim, &mut out);
        out
    }
}
