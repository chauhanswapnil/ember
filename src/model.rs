//! The Qwen3 model: what to compute, in terms of the operations of a [`Backend`].

use std::ops::Range;
use std::path::Path;

use crate::backend::{Backend, CacheShape, Precision};
use crate::cache::{KvCache, capacity_for};
use crate::config::Config;
use crate::cpu::Cpu;
use crate::error::{Result, bail};
use crate::ops;
use crate::safetensors::SafeTensors;
use crate::tensor::Matrix;

/// Which positions to return logits for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    Last,
    All,
}

/// Which rows of a batch something is needed for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rows {
    All,
    Last,
    None,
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

pub struct Model<B: Backend = Cpu> {
    backend: B,
    config: Config,
    /// Rows are looked up on the CPU, whatever the backend.
    embeddings: Matrix,
    layers: Vec<Layer<B>>,
    norm: B::Vector,
    /// The embeddings again, if the model ties the two.
    output: B::Matrix,
}

struct Layer<B: Backend> {
    attention_norm: B::Vector,
    query: B::Matrix,
    key: B::Matrix,
    value: B::Matrix,
    query_norm: B::Vector,
    key_norm: B::Vector,
    attention_output: B::Matrix,
    mlp_norm: B::Vector,
    gate: B::Matrix,
    up: B::Matrix,
    down: B::Matrix,
}

impl Model {
    /// Loads a model to run on the CPU.
    pub fn load(directory: &Path) -> Result<Self> {
        Self::load_on(Cpu, directory)
    }

    /// Every weight matrix with its name in the checkpoint and its input.
    pub fn matrices(&self) -> Vec<(String, &Matrix, Input)> {
        let output = match self.config.tied_embeddings {
            true => "model.embed_tokens",
            false => "lm_head",
        };
        let mut all = vec![(output.to_owned(), &self.output, Input::Output)];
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
        if !self.config.tied_embeddings {
            // These multiply nothing. The output's importance is the closest there is.
            let name = "model.embed_tokens".to_owned();
            all.push((name, &self.embeddings, Input::Output));
        }
        all
    }

    /// The full name in the checkpoint and the length of every normalisation
    /// weight. The model's own copies are not all as they are in the checkpoint:
    /// see [`balance`].
    pub fn vectors(&self) -> Vec<(String, usize)> {
        let mut all = vec![("model.norm.weight".to_owned(), self.norm.len())];
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, vector) in [
                ("input_layernorm", &layer.attention_norm),
                ("self_attn.q_norm", &layer.query_norm),
                ("self_attn.k_norm", &layer.key_norm),
                ("post_attention_layernorm", &layer.mlp_norm),
            ] {
                all.push((format!("model.layers.{i}.{name}.weight"), vector.len()));
            }
        }
        all
    }
}

impl<B: Backend> Model<B> {
    /// Loads `config.json` and `model.safetensors` from a directory.
    pub fn load_on(backend: B, directory: &Path) -> Result<Self> {
        let config = Config::load(&directory.join("config.json"))?;
        let weights = SafeTensors::open(&directory.join("model.safetensors"))?;

        let Config {
            vocab_size,
            hidden_size,
            ..
        } = config;
        let matrix = |name| weights.matrix(name, vocab_size, hidden_size, config.quantised_group);
        let embeddings = matrix("model.embed_tokens")?;
        let output = match config.tied_embeddings {
            true => embeddings.clone(),
            false => matrix("lm_head")?,
        };
        let layers = (0..config.layers)
            .map(|i| Layer::load(&backend, &weights, &config, i))
            .collect::<Result<_>>()?;
        Ok(Model {
            embeddings,
            layers,
            norm: backend.vector(weights.vector("model.norm.weight", hidden_size)?)?,
            output: backend.matrix(output)?,
            config,
            backend,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// An empty cache that can grow to `limit` positions.
    pub fn new_cache(&self, limit: usize, precision: Precision) -> Result<KvCache<B>> {
        let config = &self.config;
        if limit > config.max_positions {
            bail!(
                "a context of {limit} tokens is longer than the model's limit of {}",
                config.max_positions
            );
        }
        let capacity = capacity_for(1, limit);
        let shape = CacheShape {
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            capacity,
        };
        let layers = (0..config.layers).map(|_| self.backend.layer_cache(shape, limit, precision));
        Ok(KvCache {
            layers: layers.collect::<Result<_>>()?,
            capacity,
            limit,
            len: 0,
        })
    }

    /// Runs `tokens` after whatever is in the cache, adds them to it, and
    /// returns one row of `vocab_size` logits per requested position.
    pub fn forward(
        &self,
        tokens: &[u32],
        cache: &mut KvCache<B>,
        logits: Logits,
    ) -> Result<Vec<f32>> {
        self.forward_in_batches(tokens, B::BATCH, cache, logits)
    }

    /// [`Model::forward`] with a chosen batch size, to check that the size
    /// makes no difference.
    pub fn forward_in_batches(
        &self,
        tokens: &[u32],
        batch: usize,
        cache: &mut KvCache<B>,
        logits: Logits,
    ) -> Result<Vec<f32>> {
        self.run(tokens, batch, cache, logits, None)
    }

    /// [`Model::forward`], showing every matrix input to `observer`.
    pub fn forward_observed(
        &self,
        tokens: &[u32],
        cache: &mut KvCache<B>,
        logits: Logits,
        observer: &mut Observer,
    ) -> Result<Vec<f32>> {
        self.run(tokens, B::BATCH, cache, logits, Some(observer))
    }

    fn run(
        &self,
        tokens: &[u32],
        batch: usize,
        cache: &mut KvCache<B>,
        logits: Logits,
        observer: Option<&mut Observer>,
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
        if tokens.len() > cache.limit() - cache.len() {
            bail!(
                "{} tokens do not fit: {} of {} context positions are in use",
                tokens.len(),
                cache.len(),
                cache.limit()
            );
        }
        cache.reserve(&self.backend, tokens.len())?;

        let mut pass = Pass {
            backend: &self.backend,
            config: &self.config,
            observer,
        };
        let mut out = Vec::new();
        let batches = tokens.len().div_ceil(batch);
        for (i, tokens) in tokens.chunks(batch).enumerate() {
            let wanted = match logits {
                Logits::All => Rows::All,
                Logits::Last if i + 1 == batches => Rows::Last,
                Logits::Last => Rows::None,
            };
            if let Some(hidden) = self.hidden_states(&mut pass, tokens, cache, wanted)? {
                out.extend(self.logits(&mut pass, &hidden)?);
            }
        }
        Ok(out)
    }

    /// Runs every layer on one batch and advances the cache. Returns the `wanted`
    /// rows of the last layer's output.
    fn hidden_states(
        &self,
        pass: &mut Pass<B>,
        tokens: &[u32],
        cache: &mut KvCache<B>,
        wanted: Rows,
    ) -> Result<Option<B::Tensor>> {
        let config = &self.config;
        let mut x = vec![0.0; tokens.len() * config.hidden_size];
        for (token, x) in tokens.iter().zip(x.chunks_exact_mut(config.hidden_size)) {
            self.embeddings.read_row(*token as usize, x);
        }
        let mut x = self.backend.tensor(x, config.hidden_size)?;
        let rotation = ops::rotation(config.rope_theta, config.head_dim, cache.len, tokens.len());
        let rotation = self.backend.tensor(rotation, config.head_dim)?;
        let positions = cache.len..cache.len + tokens.len();
        let (last, earlier) = self.layers.split_last().expect("a model has layers");
        let (last_cached, earlier_cached) = cache.layers.split_last_mut().expect("as many");
        for (i, (layer, cached)) in earlier.iter().zip(earlier_cached).enumerate() {
            let rows = Rows::All;
            x = layer
                .run(pass, i, x, &rotation, cached, positions.clone(), rows)?
                .expect("all rows were asked for");
        }
        // Nothing reads the rows that are left out here, except an observer.
        let rows = match pass.observer {
            Some(_) => Rows::All,
            None => wanted,
        };
        let x = last.run(
            pass,
            earlier.len(),
            x,
            &rotation,
            last_cached,
            positions.clone(),
            rows,
        )?;
        cache.len = positions.end;
        Ok(match (x, wanted) {
            (Some(x), Rows::Last) => Some(self.backend.last_row(x, config.hidden_size)),
            (_, Rows::None) => None,
            (x, _) => x,
        })
    }

    fn logits(&self, pass: &mut Pass<B>, x: &B::Tensor) -> Result<Vec<f32>> {
        let x = self.backend.rms_norm(x, &self.norm, self.config.norm_eps)?;
        pass.observe(Input::Output, self.config.hidden_size, &x)?;
        self.backend.read(&self.backend.linear(&self.output, &x)?)
    }
}

/// What every layer needs during a forward pass.
struct Pass<'a, 'o, B: Backend> {
    backend: &'a B,
    config: &'a Config,
    observer: Option<&'a mut Observer<'o>>,
}

impl<B: Backend> Pass<'_, '_, B> {
    fn observe(&mut self, input: Input, cols: usize, x: &B::Tensor) -> Result<()> {
        if let Some(observer) = &mut self.observer {
            observer(input, cols, &self.backend.read(x)?);
        }
        Ok(())
    }
}

impl<B: Backend> Layer<B> {
    fn load(backend: &B, weights: &SafeTensors, config: &Config, index: usize) -> Result<Self> {
        let hidden = config.hidden_size;
        let query = config.heads * config.head_dim;
        let key = config.kv_heads * config.head_dim;
        let inner = config.intermediate_size;

        let matrix = |name: &str, rows, cols| {
            let name = format!("model.layers.{index}.{name}");
            backend.matrix(weights.matrix(&name, rows, cols, config.quantised_group)?)
        };
        let values =
            |name: &str, len| weights.vector(&format!("model.layers.{index}.{name}.weight"), len);
        let vector = |name: &str, len| backend.vector(values(name, len)?);
        let mut query_norm = values("self_attn.q_norm", config.head_dim)?;
        let mut key_norm = values("self_attn.k_norm", config.head_dim)?;
        balance(&mut query_norm, &mut key_norm);
        Ok(Layer {
            attention_norm: vector("input_layernorm", hidden)?,
            query: matrix("self_attn.q_proj", query, hidden)?,
            key: matrix("self_attn.k_proj", key, hidden)?,
            value: matrix("self_attn.v_proj", key, hidden)?,
            query_norm: backend.vector(query_norm)?,
            key_norm: backend.vector(key_norm)?,
            attention_output: matrix("self_attn.o_proj", hidden, query)?,
            mlp_norm: vector("post_attention_layernorm", hidden)?,
            gate: matrix("mlp.gate_proj", inner, hidden)?,
            up: matrix("mlp.up_proj", inner, hidden)?,
            down: matrix("mlp.down_proj", hidden, inner)?,
        })
    }

    /// Adds a batch to the cache and returns the layer's output for some of its rows.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        pass: &mut Pass<B>,
        index: usize,
        x: B::Tensor,
        rotation: &B::Tensor,
        cache: &mut B::LayerCache,
        positions: Range<usize>,
        rows: Rows,
    ) -> Result<Option<B::Tensor>> {
        let (backend, config, eps) = (pass.backend, pass.config, pass.config.norm_eps);
        let h = backend.rms_norm(&x, &self.attention_norm, eps)?;
        pass.observe(Input::Attention(index), config.hidden_size, &h)?;

        let keys = backend.linear(&self.key, &h)?;
        let keys = backend.prepare_heads(keys, &self.key_norm, eps, rotation)?;
        let values = backend.linear(&self.value, &h)?;
        backend.store(&keys, &values, cache, positions.start)?;
        drop((keys, values));

        let prepare = |h, rotation| {
            let queries = backend.linear(&self.query, h)?;
            backend.prepare_heads(queries, &self.query_norm, eps, rotation)
        };
        let (x, queries, first_position) = match rows {
            Rows::None => return Ok(None),
            Rows::All => (x, prepare(&h, rotation)?, positions.start),
            Rows::Last => {
                let position = positions.end - 1;
                let angles = ops::rotation(config.rope_theta, config.head_dim, position, 1);
                let angles = backend.tensor(angles, config.head_dim)?;
                let h = backend.last_row(h, config.hidden_size);
                let x = backend.last_row(x, config.hidden_size);
                (x, prepare(&h, &angles)?, position)
            }
        };
        let attended = backend.attention(&queries, config.heads, cache, first_position)?;
        let cols = config.heads * config.head_dim;
        pass.observe(Input::AttentionOutput(index), cols, &attended)?;
        let x = backend.add(x, &backend.linear(&self.attention_output, &attended)?)?;
        self.feed_forward(pass, index, x).map(Some)
    }

    fn feed_forward(&self, pass: &mut Pass<B>, index: usize, x: B::Tensor) -> Result<B::Tensor> {
        let (backend, config) = (pass.backend, pass.config);
        let h = backend.rms_norm(&x, &self.mlp_norm, config.norm_eps)?;
        pass.observe(Input::FeedForward(index), config.hidden_size, &h)?;
        let gate = backend.linear(&self.gate, &h)?;
        let gated = backend.silu_gate(gate, &backend.linear(&self.up, &h)?)?;
        let cols = config.intermediate_size;
        pass.observe(Input::FeedForwardOutput(index), cols, &gated)?;
        backend.add(x, &backend.linear(&self.down, &gated)?)
    }
}

/// Moves the size of each dimension of the keys over to the queries, for a cache
/// that stores a key with one scale.
///
/// Qwen3 gives a few dimensions of its keys up to 40 times the weight of the rest.
/// Those would set the scale, and the others would be left with a handful of steps.
/// Dividing a dimension of the keys and multiplying the same one of the queries by
/// the same number leaves their products as they were. The two dimensions that are
/// rotated together have to share a number, and powers of two make it exact: no
/// result changes unless the cache rounds.
fn balance(query_norm: &mut [f32], key_norm: &mut [f32]) {
    let half = key_norm.len() / 2;
    for i in 0..half {
        let pair = [i, i + half];
        let largest = key_norm[i].abs().max(key_norm[i + half].abs());
        let factor = largest.log2().round().exp2();
        if factor.is_normal() {
            for i in pair {
                key_norm[i] /= factor;
                query_norm[i] *= factor;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balancing_keeps_products_and_evens_out_keys() {
        let queries = [1.5, -0.3, 2.0, 0.7, 1.1, 0.9];
        let keys = [96.5, 0.4, 0.0, -2.3, 0.1, 0.0];
        let (mut q, mut k) = (queries, keys);
        balance(&mut q, &mut k);
        for i in 0..6 {
            assert_eq!(q[i] * k[i], queries[i] * keys[i]);
        }
        for i in 0..3 {
            assert_eq!(q[i] / queries[i], q[i + 3] / queries[i + 3], "pair {i}");
        }
        for i in 0..2 {
            let largest = k[i].abs().max(k[i + 3].abs());
            assert!((0.7..1.42).contains(&largest), "{largest}");
        }
        assert_eq!((q[2], k[2]), (2.0, 0.0), "nothing to even out");
    }
}
