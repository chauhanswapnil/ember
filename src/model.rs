//! The Qwen3 model: what to compute, in terms of the kernels in [`crate::ops`].

use std::path::Path;

use crate::cache::{Cached, KvCache};
use crate::config::Config;
use crate::error::{Result, bail};
use crate::ops::{self, Rotation};
use crate::safetensors::SafeTensors;
use crate::tensor::Matrix;

/// Long inputs are processed this many tokens at a time, which bounds the size
/// of temporary buffers. It has no effect on the result.
const BATCH: usize = 128;

/// Which positions to return logits for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    Last,
    All,
}

/// Names what a weight matrix is multiplied with. Matrices with the same input
/// share a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    Attention(usize),
    AttentionOutput(usize),
    FeedForward(usize),
    FeedForwardOutput(usize),
    Output,
}

/// Sees every matrix input as `(name, columns, rows of values)`.
type Observer<'a> = dyn FnMut(Input, usize, &[f32]) + 'a;

pub struct Model {
    config: Config,
    embeddings: Matrix,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    /// `None` if the embeddings are also the output matrix.
    output: Option<Matrix>,
}

struct Layer {
    attention_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    attention_output: Matrix,
    mlp_norm: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

impl Model {
    /// Loads `config.json` and `model.safetensors` from a directory.
    pub fn load(directory: &Path) -> Result<Self> {
        let config = Config::load(&directory.join("config.json"))?;
        let weights = SafeTensors::open(&directory.join("model.safetensors"))?;

        let Config {
            vocab_size,
            hidden_size,
            ..
        } = config;
        let matrix = |name| weights.matrix(name, vocab_size, hidden_size, config.quantised_group);
        let layers = (0..config.layers)
            .map(|i| Layer::load(&weights, &config, i))
            .collect::<Result<_>>()?;
        Ok(Model {
            embeddings: matrix("model.embed_tokens")?,
            layers,
            norm: weights.vector("model.norm.weight", hidden_size)?,
            output: match config.tied_embeddings {
                true => None,
                false => Some(matrix("lm_head")?),
            },
            config,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Every weight matrix with its name in the checkpoint and its input.
    pub fn matrices(&self) -> Vec<(String, &Matrix, Input)> {
        let mut all = vec![(
            "model.embed_tokens".to_owned(),
            &self.embeddings,
            Input::Output,
        )];
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, matrix, input) in [
                ("self_attn.q_proj", &layer.query, Input::Attention(i)),
                ("self_attn.k_proj", &layer.key, Input::Attention(i)),
                ("self_attn.v_proj", &layer.value, Input::Attention(i)),
                (
                    "self_attn.o_proj",
                    &layer.attention_output,
                    Input::AttentionOutput(i),
                ),
                ("mlp.gate_proj", &layer.gate, Input::FeedForward(i)),
                ("mlp.up_proj", &layer.up, Input::FeedForward(i)),
                ("mlp.down_proj", &layer.down, Input::FeedForwardOutput(i)),
            ] {
                all.push((format!("model.layers.{i}.{name}"), matrix, input));
            }
        }
        if let Some(output) = &self.output {
            all.push(("lm_head".to_owned(), output, Input::Output));
        }
        all
    }

    /// Every normalisation weight with its full name in the checkpoint.
    pub fn vectors(&self) -> Vec<(String, &[f32])> {
        let mut all = vec![("model.norm.weight".to_owned(), self.norm.as_slice())];
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, vector) in [
                ("input_layernorm", &layer.attention_norm),
                ("self_attn.q_norm", &layer.query_norm),
                ("self_attn.k_norm", &layer.key_norm),
                ("post_attention_layernorm", &layer.mlp_norm),
            ] {
                all.push((format!("model.layers.{i}.{name}.weight"), vector));
            }
        }
        all
    }

    /// Runs `tokens` after whatever is in the cache, adds them to it, and
    /// returns one row of `vocab_size` logits per requested position.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, logits: Logits) -> Result<Vec<f32>> {
        self.forward_in_batches(tokens, BATCH, cache, logits)
    }

    /// [`Model::forward`] with a chosen batch size, to check that the size
    /// makes no difference.
    pub fn forward_in_batches(
        &self,
        tokens: &[u32],
        batch: usize,
        cache: &mut KvCache,
        logits: Logits,
    ) -> Result<Vec<f32>> {
        self.run(tokens, batch, cache, logits, &mut |_, _, _| {})
    }

    /// [`Model::forward`], showing every matrix input to `observer`.
    pub fn forward_observed(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        logits: Logits,
        observer: &mut Observer,
    ) -> Result<Vec<f32>> {
        self.run(tokens, BATCH, cache, logits, observer)
    }

    fn run(
        &self,
        tokens: &[u32],
        batch: usize,
        cache: &mut KvCache,
        logits: Logits,
        observer: &mut Observer,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            bail!("there are no tokens to run");
        }
        if let Some(token) = tokens
            .iter()
            .find(|t| **t as usize >= self.config.vocab_size)
        {
            bail!("token {token} is outside the vocabulary");
        }
        if tokens.len() > cache.capacity() - cache.len() {
            bail!(
                "{} tokens do not fit: {} of {} context positions are in use",
                tokens.len(),
                cache.len(),
                cache.capacity()
            );
        }

        let mut hidden = Vec::new();
        for batch in tokens.chunks(batch) {
            if logits == Logits::Last {
                hidden.clear();
            }
            hidden.extend(self.hidden_states(batch, cache, observer));
        }
        if logits == Logits::Last {
            hidden.drain(..hidden.len() - self.config.hidden_size);
        }
        Ok(self.logits(hidden, observer))
    }

    /// Runs every layer on one batch and advances the cache.
    fn hidden_states(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        observer: &mut Observer,
    ) -> Vec<f32> {
        let config = &self.config;
        let mut x = vec![0.0; tokens.len() * config.hidden_size];
        for (token, x) in tokens.iter().zip(x.chunks_exact_mut(config.hidden_size)) {
            self.embeddings.read_row(*token as usize, x);
        }
        let rotation = Rotation::new(
            config.rope_theta,
            config.head_dim,
            cache.len(),
            tokens.len(),
        );
        for (i, layer) in self.layers.iter().enumerate() {
            layer.attend(config, i, &rotation, cache, &mut x, observer);
            layer.feed_forward(config, i, &mut x, observer);
        }
        cache.advance(tokens.len());
        x
    }

    fn logits(&self, mut x: Vec<f32>, observer: &mut Observer) -> Vec<f32> {
        ops::rms_norm(&mut x, &self.norm, self.config.norm_eps);
        observer(Input::Output, self.config.hidden_size, &x);
        project(self.output.as_ref().unwrap_or(&self.embeddings), &x)
    }
}

impl Layer {
    fn load(weights: &SafeTensors, config: &Config, index: usize) -> Result<Self> {
        let hidden = config.hidden_size;
        let query = config.heads * config.head_dim;
        let key = config.kv_heads * config.head_dim;
        let inner = config.intermediate_size;

        let matrix = |name: &str, rows, cols| {
            let name = format!("model.layers.{index}.{name}");
            weights.matrix(&name, rows, cols, config.quantised_group)
        };
        let vector =
            |name: &str, len| weights.vector(&format!("model.layers.{index}.{name}.weight"), len);
        Ok(Layer {
            attention_norm: vector("input_layernorm", hidden)?,
            query: matrix("self_attn.q_proj", query, hidden)?,
            key: matrix("self_attn.k_proj", key, hidden)?,
            value: matrix("self_attn.v_proj", key, hidden)?,
            query_norm: vector("self_attn.q_norm", config.head_dim)?,
            key_norm: vector("self_attn.k_norm", config.head_dim)?,
            attention_output: matrix("self_attn.o_proj", hidden, query)?,
            mlp_norm: vector("post_attention_layernorm", hidden)?,
            gate: matrix("mlp.gate_proj", inner, hidden)?,
            up: matrix("mlp.up_proj", inner, hidden)?,
            down: matrix("mlp.down_proj", hidden, inner)?,
        })
    }

    fn attend(
        &self,
        config: &Config,
        index: usize,
        rotation: &Rotation,
        cache: &mut KvCache,
        x: &mut [f32],
        observer: &mut Observer,
    ) {
        let eps = config.norm_eps;
        let mut h = x.to_vec();
        ops::rms_norm(&mut h, &self.attention_norm, eps);
        observer(Input::Attention(index), config.hidden_size, &h);

        let mut queries = project(&self.query, &h);
        ops::rms_norm(&mut queries, &self.query_norm, eps);
        rotation.apply(&mut queries, config.heads);
        let mut keys = project(&self.key, &h);
        ops::rms_norm(&mut keys, &self.key_norm, eps);
        rotation.apply(&mut keys, config.kv_heads);
        let values = project(&self.value, &h);

        let first_position = cache.len();
        let (heads, dim) = (config.heads, config.head_dim);
        let mut attended = vec![0.0; queries.len()];
        let out = &mut attended;
        match cache.append(index, &keys, &values) {
            Cached::Half(kv) => ops::attention(&queries, &kv, first_position, heads, dim, out),
            Cached::Full(kv) => ops::attention(&queries, &kv, first_position, heads, dim, out),
        }
        observer(Input::AttentionOutput(index), heads * dim, &attended);
        ops::add(x, &project(&self.attention_output, &attended));
    }

    fn feed_forward(&self, config: &Config, index: usize, x: &mut [f32], observer: &mut Observer) {
        let mut h = x.to_vec();
        ops::rms_norm(&mut h, &self.mlp_norm, config.norm_eps);
        observer(Input::FeedForward(index), config.hidden_size, &h);
        let mut gate = project(&self.gate, &h);
        ops::silu_gate(&mut gate, &project(&self.up, &h));
        observer(
            Input::FeedForwardOutput(index),
            config.intermediate_size,
            &gate,
        );
        ops::add(x, &project(&self.down, &gate));
    }
}

/// [`ops::linear`] into a new buffer.
fn project(weights: &Matrix, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; x.len() / weights.cols() * weights.rows()];
    ops::linear(weights, x, &mut out);
    out
}
