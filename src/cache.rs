//! The KV cache: every position's keys and values, for every layer.

use crate::config::Config;
use crate::error::{Result, bail};
use crate::ops::KeysValues;
use crate::tensor::F16;

pub struct KvCache {
    layers: Vec<Layer>,
    shape: Shape,
    len: usize,
}

/// How keys and values are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 16-bit floats, which take half the memory.
    Half,
    /// 32-bit floats, for comparison with a 32-bit reference.
    Full,
}

#[derive(Clone, Copy)]
struct Shape {
    kv_heads: usize,
    head_dim: usize,
    capacity: usize,
}

enum Layer {
    Half(Storage<F16>),
    Full(Storage<f32>),
}

/// Laid out as `[kv_head][position][head_dim]`, so that attention reads each
/// head's history from start to end.
struct Storage<T> {
    keys: Vec<T>,
    values: Vec<T>,
}

/// Everything one layer has stored.
pub enum Cached<'a> {
    Half(KeysValues<'a, F16>),
    Full(KeysValues<'a, f32>),
}

impl KvCache {
    /// Reserves address space for `capacity` positions. The allocator returns
    /// zeroed pages lazily, so memory is only used as positions are filled.
    pub fn new(config: &Config, capacity: usize, precision: Precision) -> Result<Self> {
        if capacity > config.max_positions {
            bail!(
                "a context of {capacity} tokens is longer than the model's limit of {}",
                config.max_positions
            );
        }
        let shape = Shape {
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            capacity,
        };
        let layer = || match precision {
            Precision::Half => Layer::Half(Storage::new(shape)),
            Precision::Full => Layer::Full(Storage::new(shape)),
        };
        Ok(KvCache {
            layers: (0..config.layers).map(|_| layer()).collect(),
            shape,
            len: 0,
        })
    }

    /// Positions filled so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.shape.capacity
    }

    /// Forgets every position from `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Stores new positions for one layer, given `[token][kv_head][head_dim]`,
    /// and returns everything that layer has. The positions only count towards
    /// [`KvCache::len`] after [`KvCache::advance`], once every layer has them.
    pub(crate) fn append(&mut self, layer: usize, keys: &[f32], values: &[f32]) -> Cached<'_> {
        match &mut self.layers[layer] {
            Layer::Half(storage) => {
                Cached::Half(storage.append(self.shape, self.len, keys, values))
            }
            Layer::Full(storage) => {
                Cached::Full(storage.append(self.shape, self.len, keys, values))
            }
        }
    }

    pub(crate) fn advance(&mut self, tokens: usize) {
        self.len += tokens;
        assert!(self.len <= self.shape.capacity);
    }
}

impl<T: Clone + Default + From<f32>> Storage<T> {
    fn new(shape: Shape) -> Self {
        let size = shape.kv_heads * shape.capacity * shape.head_dim;
        Storage {
            keys: vec![T::default(); size],
            values: vec![T::default(); size],
        }
    }

    fn append(
        &mut self,
        shape: Shape,
        first_position: usize,
        keys: &[f32],
        values: &[f32],
    ) -> KeysValues<'_, T> {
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
        KeysValues {
            keys: &self.keys,
            values: &self.values,
            kv_heads: shape.kv_heads,
            capacity: shape.capacity,
        }
    }
}
