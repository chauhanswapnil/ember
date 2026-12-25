//! The KV cache: every position's keys and values, for every layer.

use crate::backend::Backend;

/// Made by [`crate::model::Model::new_cache`].
pub struct KvCache<B: Backend> {
    pub(crate) layers: Vec<B::LayerCache>,
    pub(crate) capacity: usize,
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

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forgets every position from `len` on.
    pub fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
}
