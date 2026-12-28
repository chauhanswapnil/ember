//! What a model remembers of the tokens it has read: keys and values for every
//! position, or in recurrent layers a state of fixed size.

use crate::backend::Backend;
use crate::error::Result;

/// The cache grows by a multiple of this many positions. A larger step copies
/// less often but leaves more memory unused. docs/decisions.md explains why the
/// step does not grow with the cache.
pub(crate) const GROWTH: usize = 256;

/// How many earlier states of the recurrent layers to keep. Each takes 53 MB for
/// Qwen3.5-4B. docs/decisions.md shows what more or fewer would do.
const CHECKPOINTS: usize = 6;

/// Made by [`crate::model::Model::new_cache`]. Takes memory as it fills.
pub struct KvCache<B: Backend> {
    pub(crate) layers: Vec<LayerCache<B>>,
    /// Positions that every layer has memory for.
    pub(crate) capacity: usize,
    pub(crate) limit: usize,
    pub(crate) len: usize,
    /// From the shortest to the longest. Empty without recurrent layers.
    checkpoints: Vec<Checkpoint<B>>,
    /// Whether the recurrent layers are where `len` says. If not, `len` is 0.
    consistent: bool,
}

pub(crate) enum LayerCache<B: Backend> {
    Attention(B::LayerCache),
    Recurrent(B::DeltaState),
}

impl<B: Backend> LayerCache<B> {
    fn recurrent(&mut self) -> Option<&mut B::DeltaState> {
        match self {
            LayerCache::Attention(_) => None,
            LayerCache::Recurrent(state) => Some(state),
        }
    }
}

/// The state of every recurrent layer after `len` tokens. Unlike keys and values,
/// it cannot be cut back to an earlier position.
struct Checkpoint<B: Backend> {
    len: usize,
    states: Vec<B::DeltaState>,
}

impl<B: Backend> KvCache<B> {
    pub(crate) fn new(layers: Vec<LayerCache<B>>, capacity: usize, limit: usize) -> Self {
        KvCache {
            layers,
            capacity,
            limit,
            len: 0,
            checkpoints: Vec::new(),
            consistent: true,
        }
    }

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

    pub(crate) fn has_recurrent_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| matches!(layer, LayerCache::Recurrent(_)))
    }

    /// Forgets every position from `len` on, and returns how many are left. With
    /// recurrent layers that can be fewer than `len`, because they can only return
    /// to a checkpoint or to the start. Keeps the memory, because a conversation
    /// that is cut back usually grows again.
    pub fn truncate(&mut self, backend: &B, len: usize) -> Result<usize> {
        if len >= self.len {
            return Ok(self.len);
        }
        if !self.has_recurrent_layers() {
            self.len = len;
            return Ok(len);
        }
        self.checkpoints.retain(|checkpoint| checkpoint.len <= len);
        self.len = 0;
        self.consistent = false;
        if let Some(checkpoint) = self.checkpoints.last() {
            let states = self.layers.iter_mut().filter_map(LayerCache::recurrent);
            for (state, saved) in states.zip(&checkpoint.states) {
                backend.copy_delta_state(saved, state)?;
            }
            self.len = checkpoint.len;
            self.consistent = true;
        }
        Ok(self.len)
    }

    /// Call before running tokens through the layers, and [`KvCache::finish`] after. If
    /// the recurrent layers are not at `len`, this puts them back to the start.
    pub(crate) fn start(&mut self, backend: &B) -> Result<()> {
        if !self.consistent {
            for state in self.layers.iter_mut().filter_map(LayerCache::recurrent) {
                backend.clear_delta_state(state)?;
            }
        }
        self.consistent = false;
        Ok(())
    }

    /// After a failure some layers may have moved on and others not. Keys and values
    /// past `len` do no harm, but recurrent layers have to start again.
    pub(crate) fn finish(&mut self, succeeded: bool) {
        self.consistent = succeeded || !self.has_recurrent_layers();
        if !self.consistent {
            self.len = 0;
            self.checkpoints.clear();
        }
    }

    /// Makes it possible to return to the current position. Does nothing without
    /// recurrent layers, which can return to any.
    pub(crate) fn save(&mut self, backend: &B) -> Result<()> {
        let saved_already = self.checkpoints.last().is_some_and(|c| c.len == self.len);
        if self.is_empty() || saved_already || !self.has_recurrent_layers() {
            return Ok(());
        }
        let mut lengths: Vec<usize> = self.checkpoints.iter().map(|c| c.len).collect();
        lengths.push(self.len);
        let mut old = match lengths.len() > CHECKPOINTS {
            true => self.checkpoints.remove(least_useful(&lengths)).states,
            false => Vec::new(),
        }
        .into_iter();
        let mut states = Vec::new();
        for state in self.layers.iter_mut().filter_map(LayerCache::recurrent) {
            // Use the memory of the one that was given up again.
            let mut copy = match old.next() {
                Some(state) => state,
                None => backend.new_delta_state(state)?,
            };
            backend.copy_delta_state(state, &mut copy)?;
            states.push(copy);
        }
        let len = self.len;
        self.checkpoints.push(Checkpoint { len, states });
        Ok(())
    }

    /// One layer's keys and values for the first `count` positions as plain numbers, for
    /// looking inside: see [`Backend::read_cache`]. `None` for a recurrent layer, which
    /// has none.
    pub fn read(&self, backend: &B, layer: usize, count: usize) -> Result<Option<[Vec<f32>; 2]>> {
        assert!(count <= self.len);
        match &self.layers[layer] {
            LayerCache::Attention(cache) => backend.read_cache(cache, count).map(Some),
            LayerCache::Recurrent(_) => Ok(None),
        }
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
            if let LayerCache::Attention(layer) = layer {
                backend.grow_cache(layer, capacity, self.len)?;
            }
        }
        self.capacity = capacity;
        Ok(())
    }
}

/// The capacity to use when `needed` positions must fit.
pub(crate) fn capacity_for(needed: usize, limit: usize) -> usize {
    needed.next_multiple_of(GROWTH).min(limit)
}

/// Which checkpoint to give up, but never the last: the one whose loss leaves the
/// smallest gap, so that those that stay are spread over the whole conversation.
fn least_useful(lengths: &[usize]) -> usize {
    let gap = |i: usize| lengths[i + 1] - i.checked_sub(1).map_or(0, |before| lengths[before]);
    (0..lengths.len() - 1)
        .min_by_key(|i| gap(*i))
        .expect("there are at least two checkpoints")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoints_stay_spread_out() {
        assert_eq!(least_useful(&[100, 5000, 5100, 9000]), 2);
        assert_eq!(least_useful(&[4000, 8000, 8100]), 1);
        assert_eq!(least_useful(&[10, 20]), 0);
    }
}
