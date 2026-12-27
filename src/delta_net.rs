//! The recurrent layers of Qwen3.5, called gated DeltaNet. They stand where other
//! layers have attention, and remember a state of fixed size instead of keys and
//! values for every token.

use crate::backend::{Backend, DeltaShape, DeltaWeights};
use crate::error::{Result, bail};
use crate::model::{Input, Pass};
use crate::safetensors::SafeTensors;

pub(crate) struct DeltaNet<B: Backend> {
    /// Makes queries, keys and values in one go.
    mixed: B::Matrix,
    write: B::Matrix,
    decay: B::Matrix,
    weights: B::DeltaWeights,
    norm: B::Vector,
    gate: B::Matrix,
    output: B::Matrix,
}

/// The matrices by name, with whether they multiply the layer's input.
pub(crate) const MATRICES: [(&str, bool); 5] = [
    ("linear_attn.in_proj_qkv", true),
    ("linear_attn.in_proj_b", true),
    ("linear_attn.in_proj_a", true),
    ("linear_attn.in_proj_z", true),
    ("linear_attn.out_proj", false),
];

/// Every other weight, with its shape in the original checkpoints.
pub(crate) fn others(shape: DeltaShape) -> [(&'static str, Vec<usize>); 4] {
    [
        (
            "linear_attn.conv1d.weight",
            vec![shape.mixed(), 1, shape.window],
        ),
        ("linear_attn.A_log", vec![shape.value_heads]),
        ("linear_attn.dt_bias", vec![shape.value_heads]),
        ("linear_attn.norm.weight", vec![shape.value_dim]),
    ]
}

impl<B: Backend> DeltaNet<B> {
    /// `prefix` is the layer's name, with a dot at its end.
    pub fn load(
        backend: &B,
        weights: &SafeTensors,
        prefix: &str,
        hidden: usize,
        shape: DeltaShape,
        group: Option<usize>,
    ) -> Result<Self> {
        let matrix = |name: &str, rows, cols| {
            let name = format!("{prefix}linear_attn.{name}");
            backend.matrix(weights.matrix(&name, rows, cols, group)?)
        };
        let vector = |name: &str, len| weights.vector(&format!("{prefix}linear_attn.{name}"), len);
        let name = format!("{prefix}linear_attn.conv1d.weight");
        // MLX has the last two dimensions the other way round. One of them is 1, so
        // the numbers are in the same order.
        let convolution = match weights.shape(&name) {
            Some(&[rows, a, b]) if a * b == shape.window && (a == 1 || b == 1) => {
                weights.floats(&name, &[rows, a, b])?
            }
            found => bail!("{name} has the shape {found:?}"),
        };
        if convolution.len() != shape.mixed() * shape.window {
            bail!("{name} has {} numbers", convolution.len());
        }
        let mut decay_rate = vector("A_log", shape.value_heads)?;
        decay_rate.iter_mut().for_each(|a| *a = a.exp());
        Ok(DeltaNet {
            mixed: matrix("in_proj_qkv", shape.mixed(), hidden)?,
            write: matrix("in_proj_b", shape.value_heads, hidden)?,
            decay: matrix("in_proj_a", shape.value_heads, hidden)?,
            weights: backend.delta_weights(DeltaWeights {
                shape,
                convolution,
                decay_rate,
                decay_bias: vector("dt_bias", shape.value_heads)?,
            })?,
            norm: backend.vector(vector("norm.weight", shape.value_dim)?)?,
            gate: matrix("in_proj_z", shape.values(), hidden)?,
            output: matrix("out_proj", hidden, shape.values())?,
        })
    }

    /// In the order of [`MATRICES`].
    pub fn matrices(&self) -> [&B::Matrix; 5] {
        [
            &self.mixed,
            &self.write,
            &self.decay,
            &self.gate,
            &self.output,
        ]
    }

    /// Takes a batch of normalised inputs, moves `state` past it, and returns what to
    /// add to the layer's input.
    pub fn run(
        &self,
        pass: &mut Pass<B>,
        index: usize,
        h: &B::Tensor,
        state: &mut B::DeltaState,
        shape: DeltaShape,
    ) -> Result<B::Tensor> {
        let backend = pass.backend;
        let mixed = backend.linear(&self.mixed, h)?;
        let write = backend.linear(&self.write, h)?;
        let decay = backend.linear(&self.decay, h)?;
        let read = backend.delta_rule(&mixed, &write, &decay, &self.weights, state)?;
        drop((mixed, write, decay));
        // Normalises each head on its own.
        let read = backend.rms_norm(&read, &self.norm, pass.config.norm_eps)?;
        let gated = backend.silu_gate(backend.linear(&self.gate, h)?, &read)?;
        pass.observe(Input::AttentionOutput(index), shape.values(), &gated)?;
        backend.linear(&self.output, &gated)
    }
}
