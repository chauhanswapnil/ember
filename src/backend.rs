//! What a model needs from the hardware it runs on.

use crate::error::Result;
use crate::tensor::Matrix;

/// Runs the operations that models are made of.
///
/// Tensors hold f32 values with one row per token. A backend may queue the work
/// and return before it is done; [`Backend::read`] waits for it.
pub trait Backend {
    /// How many prompt tokens to process at a time.
    const BATCH: usize;

    /// Whether results are the same to the last bit for every batch size.
    const EXACT: bool;

    type Tensor;
    type Matrix;
    type Vector;
    /// Keys and values of one layer.
    type LayerCache;

    fn matrix(&self, matrix: Matrix) -> Result<Self::Matrix>;
    fn vector(&self, values: Vec<f32>) -> Result<Self::Vector>;

    /// `shape.capacity` can grow later, up to `limit` positions.
    fn layer_cache(
        &self,
        shape: CacheShape,
        limit: usize,
        precision: Precision,
    ) -> Result<Self::LayerCache>;

    /// Makes room for `capacity` positions and keeps the first `filled`. Does
    /// nothing if there is room already.
    fn grow_cache(
        &self,
        cache: &mut Self::LayerCache,
        capacity: usize,
        filled: usize,
    ) -> Result<()>;

    fn tensor(&self, values: Vec<f32>, cols: usize) -> Result<Self::Tensor>;
    fn read(&self, tensor: &Self::Tensor) -> Result<Vec<f32>>;
    fn last_row(&self, tensor: Self::Tensor, cols: usize) -> Self::Tensor;

    /// Multiplies each row of `x` by the transpose of `weights`.
    fn linear(&self, weights: &Self::Matrix, x: &Self::Tensor) -> Result<Self::Tensor>;

    /// Scales each row to a root mean square of 1, then by `weight`.
    fn rms_norm(&self, x: &Self::Tensor, weight: &Self::Vector, eps: f32) -> Result<Self::Tensor>;

    /// Normalises every head of `x` as [`Backend::rms_norm`] does, then rotates it
    /// by the angles from [`crate::ops::rotation`], which has a row per token.
    fn prepare_heads(
        &self,
        x: Self::Tensor,
        weight: &Self::Vector,
        eps: f32,
        rotation: &Self::Tensor,
    ) -> Result<Self::Tensor>;

    /// Puts the keys and values in the cache, from `first_position` on.
    fn store(
        &self,
        keys: &Self::Tensor,
        values: &Self::Tensor,
        cache: &mut Self::LayerCache,
        first_position: usize,
    ) -> Result<()>;

    /// Lets each query attend to its own position and all earlier ones, which must
    /// be in the cache. The first row of `queries` is at `first_position`, and a row
    /// holds one or more heads for every key-value head.
    fn attention(
        &self,
        queries: &Self::Tensor,
        heads: usize,
        cache: &Self::LayerCache,
        first_position: usize,
    ) -> Result<Self::Tensor>;

    /// `silu(gate) * up`
    fn silu_gate(&self, gate: Self::Tensor, up: &Self::Tensor) -> Result<Self::Tensor>;

    fn add(&self, x: Self::Tensor, y: &Self::Tensor) -> Result<Self::Tensor>;
}

#[derive(Clone, Copy, Debug)]
pub struct CacheShape {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub capacity: usize,
}

impl CacheShape {
    /// How many rows the keys have, and again the values. A row is what one head
    /// keeps of one position.
    pub fn rows(self) -> usize {
        self.kv_heads * self.capacity
    }
}

/// How keys and values are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// 16-bit floats, which take half the memory.
    Half,
    /// 32-bit floats, for comparison with a 32-bit reference.
    Full,
    /// 8-bit whole numbers and a 32-bit scale for each row.
    Byte,
}
