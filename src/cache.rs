//! The KV cache: every position's keys and values, for every layer.

use crate::config::Config;
use crate::error::{Result, bail};
use crate::ops::KeysValues;

pub struct KvCache {
    layers: Vec<Layer>,
    kv_heads: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
}

/// Laid out as `[kv_head][position][head_dim]`, so that attention reads each
/// head's history from start to end.
struct Layer {
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl KvCache {
    /// Reserves address space for `capacity` positions. The allocator returns
    /// zeroed pages lazily, so memory is only used as positions are filled.
    pub fn new(config: &Config, capacity: usize) -> Result<Self> {
        if capacity > config.max_positions {
            bail!(
                "a context of {capacity} tokens is longer than the model's limit of {}",
                config.max_positions
            );
        }
        let size = config.kv_heads * capacity * config.head_dim;
        Ok(KvCache {
            layers: (0..config.layers)
                .map(|_| Layer {
                    keys: vec![0.0; size],
                    values: vec![0.0; size],
                })
                .collect(),
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            capacity,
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
        self.capacity
    }

    /// Forgets every position from `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Stores new positions for one layer, given `[token][kv_head][head_dim]`,
    /// and returns everything that layer has. The positions only count towards
    /// [`KvCache::len`] after [`KvCache::advance`], once every layer has them.
    pub(crate) fn append(&mut self, layer: usize, keys: &[f32], values: &[f32]) -> KeysValues<'_> {
        let dim = self.head_dim;
        let layer = &mut self.layers[layer];
        for (from, to) in [(keys, &mut layer.keys), (values, &mut layer.values)] {
            for (i, row) in from.chunks_exact(dim).enumerate() {
                let (token, head) = (i / self.kv_heads, i % self.kv_heads);
                let position = self.len + token;
                assert!(position < self.capacity);
                to[(head * self.capacity + position) * dim..][..dim].copy_from_slice(row);
            }
        }
        KeysValues {
            keys: &layer.keys,
            values: &layer.values,
            kv_heads: self.kv_heads,
            capacity: self.capacity,
        }
    }

    pub(crate) fn advance(&mut self, tokens: usize) {
        self.len += tokens;
        assert!(self.len <= self.capacity);
    }
}
