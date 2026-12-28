//! The Qwen3 and Qwen3.5 models: what to compute, in terms of the operations of a
//! [`Backend`].

use std::ops::Range;
use std::path::Path;

use crate::backend::{Backend, CacheShape, Precision};
use crate::cache::{KvCache, LayerCache, capacity_for};
use crate::config::Config;
use crate::cpu::Cpu;
use crate::delta_net::{self, DeltaNet};
use crate::error::{Result, bail};
use crate::ops;
use crate::safetensors::SafeTensors;
use crate::tensor::Matrix;

/// Which positions to return logits for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    None,
    Last,
    All,
}

/// [`Model::read_prompt`] saves the state of recurrent layers this many tokens before
/// the end. A chat template that rewrites the reply also tends to change the last few
/// tokens before it, such as an opening `<think>`.
const PROMPT_END: usize = 8;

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
    names: Names,
    /// Rows are looked up on the CPU, whatever the backend.
    embeddings: Matrix,
    layers: Vec<Layer<B>>,
    norm: B::Vector,
    /// The embeddings again, if the model ties the two.
    output: B::Matrix,
}

/// Where a checkpoint keeps the weights.
struct Names {
    /// What the name of every weight starts with, but not the output matrix's.
    prefix: &'static str,
    output: &'static str,
    /// Whether most normalisation weights are stored as their difference from 1.
    centred_norms: bool,
}

struct Layer<B: Backend> {
    mixer_norm: B::Vector,
    mixer: Mixer<B>,
    mlp_norm: B::Vector,
    gate: B::Matrix,
    up: B::Matrix,
    down: B::Matrix,
}

/// The part of a layer in which tokens see earlier ones.
enum Mixer<B: Backend> {
    Attention(Attention<B>),
    Recurrent(DeltaNet<B>),
}

struct Attention<B: Backend> {
    /// Makes the queries. With a gated output, each head's gate follows its query.
    query: B::Matrix,
    key: B::Matrix,
    value: B::Matrix,
    query_norm: B::Vector,
    key_norm: B::Vector,
    output: B::Matrix,
}

impl Names {
    fn find(config: &Config, weights: &SafeTensors) -> Result<Self> {
        // Qwen3, or the language model of Qwen3.5 on its own; Qwen3.5 as published;
        // and as MLX writes it.
        let layouts = [
            ("model.", "lm_head"),
            ("model.language_model.", "lm_head"),
            ("language_model.model.", "language_model.lm_head"),
        ];
        let found = layouts
            .into_iter()
            .find(|(prefix, _)| weights.contains(&format!("{prefix}norm.weight")));
        let Some((prefix, output)) = found else {
            bail!("the checkpoint has no language model that Ember knows");
        };
        // MLX adds the 1 when it converts a model, and also turns the convolutions.
        let recurrent = (0..config.layers).find(|i| config.is_recurrent(*i));
        let centred_norms = recurrent.is_some_and(|i| {
            let shape = weights.shape(&format!("{prefix}layers.{i}.linear_attn.conv1d.weight"));
            shape.is_some_and(|shape| shape.get(1) == Some(&1))
        });
        Ok(Names {
            prefix,
            output,
            centred_norms,
        })
    }

    /// The weights of a normalisation, ready to multiply with.
    fn norm(&self, weights: &SafeTensors, name: &str, len: usize) -> Result<Vec<f32>> {
        let mut values = weights.vector(&format!("{}{name}.weight", self.prefix), len)?;
        if self.centred_norms {
            values.iter_mut().for_each(|w| *w += 1.0);
        }
        Ok(values)
    }
}

impl Model {
    /// Loads a model to run on the CPU.
    pub fn load(directory: &Path) -> Result<Self> {
        Self::load_on(Cpu, directory)
    }

    /// Every weight matrix with its name in the checkpoint and its input.
    pub fn matrices(&self) -> Vec<(String, &Matrix, Input)> {
        let prefix = self.names.prefix;
        let output = match self.config.tied_embeddings {
            true => format!("{prefix}embed_tokens"),
            false => self.names.output.to_owned(),
        };
        let mut all = vec![(output, &self.output, Input::Output)];
        for (i, layer) in self.layers.iter().enumerate() {
            let mut add = |name, matrix, input| {
                all.push((format!("{prefix}layers.{i}.{name}"), matrix, input));
            };
            match &layer.mixer {
                Mixer::Attention(attention) => {
                    add("self_attn.q_proj", &attention.query, Input::Attention(i));
                    add("self_attn.k_proj", &attention.key, Input::Attention(i));
                    add("self_attn.v_proj", &attention.value, Input::Attention(i));
                    let input = Input::AttentionOutput(i);
                    add("self_attn.o_proj", &attention.output, input);
                }
                Mixer::Recurrent(delta_net) => {
                    let matrices = delta_net.matrices().into_iter();
                    for (matrix, (name, first)) in matrices.zip(delta_net::MATRICES) {
                        let input = match first {
                            true => Input::Attention(i),
                            false => Input::AttentionOutput(i),
                        };
                        add(name, matrix, input);
                    }
                }
            }
            add("mlp.gate_proj", &layer.gate, Input::FeedForward(i));
            add("mlp.up_proj", &layer.up, Input::FeedForward(i));
            add("mlp.down_proj", &layer.down, Input::FeedForwardOutput(i));
        }
        if !self.config.tied_embeddings {
            // These multiply nothing. The output's importance is the closest there is.
            let name = format!("{prefix}embed_tokens");
            all.push((name, &self.embeddings, Input::Output));
        }
        all
    }

    /// The full name in the checkpoint and the shape of every weight that is not in
    /// [`Model::matrices`]. The model's own copies are not all as they are in the
    /// checkpoint: see [`balance`].
    pub fn vectors(&self) -> Vec<(String, Vec<usize>)> {
        let config = &self.config;
        let prefix = self.names.prefix;
        let mut all = vec![(format!("{prefix}norm.weight"), vec![config.hidden_size])];
        for i in 0..config.layers {
            let mut add =
                |name: &str, shape| all.push((format!("{prefix}layers.{i}.{name}"), shape));
            add("input_layernorm.weight", vec![config.hidden_size]);
            add("post_attention_layernorm.weight", vec![config.hidden_size]);
            match &config.hybrid {
                Some(hybrid) if hybrid.recurrent[i] => {
                    for (name, shape) in delta_net::others(hybrid.shape) {
                        add(name, shape);
                    }
                }
                _ => {
                    add("self_attn.q_norm.weight", vec![config.head_dim]);
                    add("self_attn.k_norm.weight", vec![config.head_dim]);
                }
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
        let names = Names::find(&config, &weights)?;
        let matrix =
            |name: &str| weights.matrix(name, vocab_size, hidden_size, config.quantised_group);
        let embeddings = matrix(&format!("{}embed_tokens", names.prefix))?;
        let output = match config.tied_embeddings {
            true => embeddings.clone(),
            false => matrix(names.output)?,
        };
        let layers = (0..config.layers)
            .map(|i| Layer::load(&backend, &weights, &names, &config, i))
            .collect::<Result<_>>()?;
        Ok(Model {
            embeddings,
            layers,
            norm: backend.vector(names.norm(&weights, "norm", hidden_size)?)?,
            output: backend.matrix(output)?,
            config,
            names,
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
        let layers = (0..config.layers).map(|i| {
            Ok(match &config.hybrid {
                Some(hybrid) if hybrid.recurrent[i] => {
                    LayerCache::Recurrent(self.backend.delta_state(hybrid.shape)?)
                }
                _ => LayerCache::Attention(self.backend.layer_cache(shape, limit, precision)?),
            })
        });
        let layers = layers.collect::<Result<_>>()?;
        Ok(KvCache::new(layers, capacity, limit))
    }

    /// Runs a whole prompt and returns the logits of its last token, like
    /// [`Model::forward`]. Also makes sure that the cache can later be cut back to
    /// somewhere close to the end of the prompt.
    pub fn read_prompt(&self, tokens: &[u32], cache: &mut KvCache<B>) -> Result<Vec<f32>> {
        let first = tokens.len().saturating_sub(PROMPT_END);
        if first == 0 || !cache.has_recurrent_layers() {
            return self.forward(tokens, cache, Logits::Last);
        }
        self.forward(&tokens[..first], cache, Logits::None)?;
        cache.save(&self.backend)?;
        self.forward(&tokens[first..], cache, Logits::Last)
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

    /// Runs the token at `position` of the cache once more, showing every matrix input to
    /// `observer`, and returns its logits. Everything after it stays in the cache.
    ///
    /// The token's own keys and values are stored again. They come out the same, except
    /// that a backend that isn't [`Backend::EXACT`] may round them differently if the
    /// token was part of a larger batch before.
    pub fn run_again(
        &self,
        token: u32,
        position: usize,
        cache: &mut KvCache<B>,
        observer: &mut Observer,
    ) -> Result<Vec<f32>> {
        if cache.has_recurrent_layers() {
            bail!("a model with recurrent layers cannot run an earlier token again");
        }
        let len = cache.len;
        if position >= len {
            bail!("position {position} is not in the cache, which holds {len}");
        }
        cache.len = position;
        let result = self.forward_observed(&[token], cache, Logits::Last, observer);
        cache.len = len;
        result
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
        cache.start(&self.backend)?;
        let result = self.run_batches(tokens, batch, cache, logits, observer);
        cache.finish(result.is_ok());
        result
    }

    fn run_batches(
        &self,
        tokens: &[u32],
        batch: usize,
        cache: &mut KvCache<B>,
        logits: Logits,
        observer: Option<&mut Observer>,
    ) -> Result<Vec<f32>> {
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
                Logits::Last | Logits::None => Rows::None,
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
        let rotation = ops::rotation(
            config.rope_theta,
            config.rotary_dim,
            cache.len,
            tokens.len(),
        );
        let rotation = self.backend.tensor(rotation, config.rotary_dim)?;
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
pub(crate) struct Pass<'a, 'o, B: Backend> {
    pub backend: &'a B,
    pub config: &'a Config,
    observer: Option<&'a mut Observer<'o>>,
}

impl<B: Backend> Pass<'_, '_, B> {
    pub fn observe(&mut self, input: Input, cols: usize, x: &B::Tensor) -> Result<()> {
        if let Some(observer) = &mut self.observer {
            observer(input, cols, &self.backend.read(x)?);
        }
        Ok(())
    }
}

impl<B: Backend> Layer<B> {
    fn load(
        backend: &B,
        weights: &SafeTensors,
        names: &Names,
        config: &Config,
        index: usize,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let inner = config.intermediate_size;
        let group = config.quantised_group;
        let prefix = format!("{}layers.{index}.", names.prefix);
        let matrix = |name: &str, rows, cols| {
            backend.matrix(weights.matrix(&format!("{prefix}{name}"), rows, cols, group)?)
        };
        let norm = |name: &str, len| names.norm(weights, &format!("layers.{index}.{name}"), len);

        let mixer = match &config.hybrid {
            Some(hybrid) if hybrid.recurrent[index] => {
                let shape = hybrid.shape;
                Mixer::Recurrent(DeltaNet::load(
                    backend, weights, &prefix, hidden, shape, group,
                )?)
            }
            _ => {
                let query = config.heads * config.head_dim;
                let key = config.kv_heads * config.head_dim;
                // Room for the gate, which only the hybrid models have.
                let query_and_gate = query * if config.hybrid.is_some() { 2 } else { 1 };
                let mut query_norm = norm("self_attn.q_norm", config.head_dim)?;
                let mut key_norm = norm("self_attn.k_norm", config.head_dim)?;
                balance(&mut query_norm, &mut key_norm, config.rotary_dim);
                Mixer::Attention(Attention {
                    query: matrix("self_attn.q_proj", query_and_gate, hidden)?,
                    key: matrix("self_attn.k_proj", key, hidden)?,
                    value: matrix("self_attn.v_proj", key, hidden)?,
                    query_norm: backend.vector(query_norm)?,
                    key_norm: backend.vector(key_norm)?,
                    output: matrix("self_attn.o_proj", hidden, query)?,
                })
            }
        };
        Ok(Layer {
            mixer_norm: backend.vector(norm("input_layernorm", hidden)?)?,
            mixer,
            mlp_norm: backend.vector(norm("post_attention_layernorm", hidden)?)?,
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
        cache: &mut LayerCache<B>,
        positions: Range<usize>,
        rows: Rows,
    ) -> Result<Option<B::Tensor>> {
        let (backend, config) = (pass.backend, pass.config);
        let hidden = config.hidden_size;
        let h = backend.rms_norm(&x, &self.mixer_norm, config.norm_eps)?;
        pass.observe(Input::Attention(index), hidden, &h)?;
        let mixed = match (&self.mixer, cache) {
            (Mixer::Attention(attention), LayerCache::Attention(cache)) => {
                attention.run(pass, index, h, rotation, cache, positions, rows)?
            }
            (Mixer::Recurrent(delta_net), LayerCache::Recurrent(state)) => {
                let shape = config.hybrid.as_ref().expect("it has such a layer").shape;
                let mixed = delta_net.run(pass, index, &h, state, shape)?;
                match rows {
                    Rows::None => None,
                    Rows::Last => Some(backend.last_row(mixed, hidden)),
                    Rows::All => Some(mixed),
                }
            }
            _ => unreachable!("the cache was made for another model"),
        };
        let Some(mixed) = mixed else {
            return Ok(None);
        };
        let x = match rows {
            Rows::Last => backend.last_row(x, hidden),
            _ => x,
        };
        let x = backend.add(x, &mixed)?;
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

impl<B: Backend> Attention<B> {
    /// Takes a batch of normalised inputs, adds it to the cache, and returns what to add
    /// to the layer's input for some of the rows.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        pass: &mut Pass<B>,
        index: usize,
        h: B::Tensor,
        rotation: &B::Tensor,
        cache: &mut B::LayerCache,
        positions: Range<usize>,
        rows: Rows,
    ) -> Result<Option<B::Tensor>> {
        let (backend, config, eps) = (pass.backend, pass.config, pass.config.norm_eps);
        let rotary_dim = config.rotary_dim;
        let keys = backend.linear(&self.key, &h)?;
        let keys = backend.prepare_heads(keys, &self.key_norm, eps, rotation, rotary_dim)?;
        let values = backend.linear(&self.value, &h)?;
        backend.store(&keys, &values, cache, positions.start)?;
        drop((keys, values));

        let last_rotation;
        let (h, rotation, first_position) = match rows {
            Rows::None => return Ok(None),
            Rows::All => (h, rotation, positions.start),
            Rows::Last => {
                let position = positions.end - 1;
                let angles = ops::rotation(config.rope_theta, rotary_dim, position, 1);
                last_rotation = backend.tensor(angles, rotary_dim)?;
                let h = backend.last_row(h, config.hidden_size);
                (h, &last_rotation, position)
            }
        };
        let mut queries = backend.linear(&self.query, &h)?;
        let mut gate = None;
        if config.hybrid.is_some() {
            let [first, second] = backend.split(&queries, config.head_dim)?;
            queries = first;
            gate = Some(second);
        }
        let queries =
            backend.prepare_heads(queries, &self.query_norm, eps, rotation, rotary_dim)?;
        let mut attended = backend.attention(&queries, config.heads, cache, first_position)?;
        if let Some(gate) = gate {
            attended = backend.sigmoid_gate(attended, &gate)?;
        }
        let cols = config.heads * config.head_dim;
        pass.observe(Input::AttentionOutput(index), cols, &attended)?;
        backend.linear(&self.output, &attended).map(Some)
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
fn balance(query_norm: &mut [f32], key_norm: &mut [f32], rotary_dim: usize) {
    let half = rotary_dim / 2;
    let rotated = (0..half).map(|i| vec![i, i + half]);
    let alone = (rotary_dim..key_norm.len()).map(|i| vec![i]);
    for group in rotated.chain(alone) {
        let largest = group
            .iter()
            .fold(0.0, |max: f32, i| max.max(key_norm[*i].abs()));
        let factor = largest.log2().round().exp2();
        if factor.is_normal() {
            for i in group {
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
        balance(&mut q, &mut k, 6);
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

        // Only the first two are rotated, so each of the others has its own factor.
        let (mut q, mut k) = (queries, keys);
        balance(&mut q, &mut k, 2);
        assert_eq!(q[0] / queries[0], q[1] / queries[1]);
        assert_eq!((q[3], k[3]), (queries[3] * 2.0, keys[3] / 2.0));
        assert_eq!((q[4], k[4]), (queries[4] / 8.0, keys[4] * 8.0));
    }
}
