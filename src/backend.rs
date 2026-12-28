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
    /// Weights of a [`Backend::delta_rule`].
    type DeltaWeights;
    /// What one recurrent layer remembers.
    type DeltaState;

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

    /// Normalises every head of `x` as [`Backend::rms_norm`] does, then rotates its
    /// first `rotary_dim` values by the angles from [`crate::ops::rotation`], which
    /// has a row per token.
    fn prepare_heads(
        &self,
        x: Self::Tensor,
        weight: &Self::Vector,
        eps: f32,
        rotation: &Self::Tensor,
        rotary_dim: usize,
    ) -> Result<Self::Tensor>;

    /// Puts the keys and values in the cache, from `first_position` on.
    fn store(
        &self,
        keys: &Self::Tensor,
        values: &Self::Tensor,
        cache: &mut Self::LayerCache,
        first_position: usize,
    ) -> Result<()>;

    /// The keys and the values of the first `filled` positions, each as
    /// `[kv_head][position][head_dim]`. For looking inside, not for running a model.
    fn read_cache(&self, cache: &Self::LayerCache, filled: usize) -> Result<[Vec<f32>; 2]>;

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

    /// `x * sigmoid(gate)`
    fn sigmoid_gate(&self, x: Self::Tensor, gate: &Self::Tensor) -> Result<Self::Tensor>;

    /// Takes rows that alternate between `dim` values of one tensor and `dim` of
    /// another apart.
    fn split(&self, x: &Self::Tensor, dim: usize) -> Result<[Self::Tensor; 2]>;

    fn delta_weights(&self, weights: DeltaWeights) -> Result<Self::DeltaWeights>;

    /// The state before the first token.
    fn delta_state(&self, shape: DeltaShape) -> Result<Self::DeltaState>;

    /// A state with the same shape as another, to copy it to.
    fn new_delta_state(&self, like: &Self::DeltaState) -> Result<Self::DeltaState>;

    fn copy_delta_state(&self, from: &Self::DeltaState, to: &mut Self::DeltaState) -> Result<()>;

    fn clear_delta_state(&self, state: &mut Self::DeltaState) -> Result<()>;

    /// The recurrence at the heart of a gated DeltaNet (arXiv 2412.06464), which
    /// takes the place of attention. For each token in turn, a value head
    ///
    /// 1. shrinks its matrix `S`, by an amount that `decay` controls,
    /// 2. corrects what `S` holds for the token's key: `S += k * beta * (v - k S)`,
    ///    where `beta` is the sigmoid of `write`,
    /// 3. reads `q S`.
    ///
    /// `mixed` holds each token's queries, keys and values. Before they are used, a
    /// short convolution blends each number with those of the tokens before, and
    /// queries and keys are scaled to a length of 1.
    fn delta_rule(
        &self,
        mixed: &Self::Tensor,
        write: &Self::Tensor,
        decay: &Self::Tensor,
        weights: &Self::DeltaWeights,
        state: &mut Self::DeltaState,
    ) -> Result<Self::Tensor>;

    fn add(&self, x: Self::Tensor, y: &Self::Tensor) -> Result<Self::Tensor>;
}

/// Consecutive value heads share a key head.
#[derive(Clone, Copy, Debug)]
pub struct DeltaShape {
    pub key_heads: usize,
    pub key_dim: usize,
    pub value_heads: usize,
    pub value_dim: usize,
    /// Tokens that the convolution covers.
    pub window: usize,
}

impl DeltaShape {
    /// Numbers in a token's queries, keys and values together.
    pub fn mixed(self) -> usize {
        2 * self.key_heads * self.key_dim + self.values()
    }

    pub fn values(self) -> usize {
        self.value_heads * self.value_dim
    }

    /// Numbers in the matrices of all value heads.
    pub fn memory(self) -> usize {
        self.value_heads * self.key_dim * self.value_dim
    }

    /// Numbers that the convolution needs from earlier tokens.
    pub fn history(self) -> usize {
        (self.window - 1) * self.mixed()
    }
}

/// Weights of [`Backend::delta_rule`] besides those that made its inputs.
pub struct DeltaWeights {
    pub shape: DeltaShape,
    /// For each number of a token's queries, keys and values, a weight for every
    /// token in the window, the current one last.
    pub convolution: Vec<f32>,
    /// For each value head, how fast it forgets, and what is added to `decay`.
    pub decay_rate: Vec<f32>,
    pub decay_bias: Vec<f32>,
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
