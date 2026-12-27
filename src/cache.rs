//! The KV cache: every position's keys and values, for every layer.

use crate::backend::Backend;
use crate::error::Result;

/// The cache grows by a multiple of this many positions. A larger step copies
/// less often but leaves more memory unused. docs/decisions.md explains why the
/// step does not grow with the cache.
pub(crate) const GROWTH: usize = 256;

/// Made by [`crate::model::Model::new_cache`]. Takes memory as it fills.
pub struct KvCache<B: Backend> {
    pub(crate) layers: Vec<B::LayerCache>,
    /// Positions that every layer has memory for.
    pub(crate) capacity: usize,
    pub(crate) limit: usize,
    pub(crate) len: usize,
}

impl<B: Backend> KvCache<B> {
    /// Positions filled so far.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most positions it may ever hold.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// Positions it has memory for now.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forgets every position from `len` on. Keeps the memory, because a
    /// conversation that is cut back usually grows again.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }

    /// Makes room for `additional` positions, which must be within the limit.
    ///
    /// If it fails, the cache is still usable at its old capacity.
    pub(crate) fn reserve(&mut self, backend: &B, additional: usize) -> Result<()> {
        let needed = self.len + additional;
        assert!(needed <= self.limit);
        if needed <= self.capacity {
            return Ok(());
        }
        let capacity = capacity_for(needed, self.limit);
        for layer in &mut self.layers {
            backend.grow_cache(layer, capacity, self.len)?;
        }
        self.capacity = capacity;
        Ok(())
    }
}

/// The capacity to use when `needed` positions must fit.
pub(crate) fn capacity_for(needed: usize, limit: usize) -> usize {
    needed.next_multiple_of(GROWTH).min(limit)
}
