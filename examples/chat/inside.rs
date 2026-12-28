//! Works out how one token of the conversation was chosen, when someone asks.
//!
//! Nothing is kept while the model writes, so that costs nothing. Instead the engine runs
//! the token before it once more, on the keys and values that are still in its cache.

use std::path::Path;

use ember::backend::Backend;
use ember::cache::KvCache;
use ember::config::Config;
use ember::error::{Error, Result};
use ember::model::{Input, Model};
use ember::ops;
use ember::safetensors::SafeTensors;
use ember::tensor::Matrix;
use rayon::prelude::*;

use crate::shared::{balance, softmax};

/// How far attention that is worked out here may be from the engine's own, as a part of
/// its largest value. A GPU rounds differently from the CPU.
const TOLERANCE: f32 = 0.01;

/// Weights that are needed again on the CPU. The matrices are pages of the model file.
pub struct Inside {
    layers: Vec<Layer>,
    output: Matrix,
    last_norm: Vec<f32>,
}

struct Layer {
    query: Matrix,
    query_norm: Vec<f32>,
    /// What this layer scales its input by.
    input_norm: Vec<f32>,
}

/// How a token was chosen.
pub struct Seen {
    pub logits: Vec<f32>,
    /// Probabilities after each layer.
    pub guesses: Vec<Vec<f64>>,
    /// `[layer][head][position]`
    pub looked: Vec<f32>,
}

impl Inside {
    pub fn load(directory: &Path, config: &Config) -> Result<Self> {
        let checkpoint = SafeTensors::open(&directory.join("model.safetensors"))?;
        let hidden = config.hidden_size;
        let matrix =
            |name: &str, rows| checkpoint.matrix(name, rows, hidden, config.quantised_group);
        let layers = (0..config.layers).map(|i| {
            let prefix = format!("model.layers.{i}");
            let norm = |name, len| checkpoint.vector(&format!("{prefix}.{name}.weight"), len);
            let mut query_norm = norm("self_attn.q_norm", config.head_dim)?;
            let mut key_norm = norm("self_attn.k_norm", config.head_dim)?;
            balance(&mut query_norm, &mut key_norm);
            let queries = config.heads * config.head_dim;
            Ok(Layer {
                query: matrix(&format!("{prefix}.self_attn.q_proj"), queries)?,
                query_norm,
                input_norm: norm("input_layernorm", hidden)?,
            })
        });
        let output = match config.tied_embeddings {
            true => "model.embed_tokens",
            false => "lm_head",
        };
        Ok(Inside {
            layers: layers.collect::<Result<_>>()?,
            output: matrix(output, config.vocab_size)?,
            last_norm: checkpoint.vector("model.norm.weight", hidden)?,
        })
    }

    /// Shows how the model chose what follows `token`, which is at `position`.
    pub fn look<B: Backend>(
        &self,
        model: &Model<B>,
        cache: &mut KvCache<B>,
        token: u32,
        position: usize,
    ) -> Result<Seen> {
        let config = model.config();
        let (mut queries, mut attended, mut early) = (Vec::new(), Vec::new(), Vec::new());
        let logits = model.run_again(token, position, cache, &mut |input, _, x| match input {
            Input::Attention(i) => {
                queries.push(self.queries(config, i, x, position));
                if i > 0 {
                    // What the layer before made. Undo this layer's own scaling, then do
                    // as after the last layer.
                    let unscaled = x.iter().zip(&self.layers[i].input_norm).map(|(x, w)| x / w);
                    let mut x: Vec<f32> = unscaled.collect();
                    ops::rms_norm(&mut x, &self.last_norm, config.norm_eps);
                    early.extend(x);
                }
            }
            Input::AttentionOutput(_) => attended.push(x.to_vec()),
            Input::FeedForward(_) | Input::FeedForwardOutput(_) | Input::Output => {}
        })?;

        let mut looked = Vec::new();
        for (i, (queries, attended)) in queries.iter().zip(&attended).enumerate() {
            let [keys, values] = cache
                .read(model.backend(), i, position + 1)?
                .expect("only models without recurrent layers are loaded");
            let (weights, again) = attend(config, queries, &keys, &values);
            let largest = attended.iter().fold(0.0, |max: f32, x| max.max(x.abs()));
            let off = again.iter().zip(attended).map(|(a, b)| (a - b).abs());
            let off = off.fold(0.0, f32::max) / largest;
            // Not a number must fail too.
            if off.is_nan() || off > TOLERANCE {
                return Err(Error::new(format!(
                    "what was worked out for layer {} is {:.1}% off from the engine",
                    i + 1,
                    off * 100.0
                )));
            }
            looked.extend(weights);
        }

        // One multiplication for all layers reads the matrix once.
        let mut all = vec![0.0; (self.layers.len() - 1) * logits.len()];
        ops::linear(&self.output, &early, &mut all);
        all.extend(&logits);
        Ok(Seen {
            guesses: all.par_chunks_exact(logits.len()).map(softmax).collect(),
            logits,
            looked,
        })
    }

    fn queries(&self, config: &Config, layer: usize, x: &[f32], position: usize) -> Vec<f32> {
        let layer = &self.layers[layer];
        let mut out = vec![0.0; layer.query.rows()];
        ops::linear(&layer.query, x, &mut out);
        ops::rms_norm(&mut out, &layer.query_norm, config.norm_eps);
        let rotation = ops::rotation(config.rope_theta, config.rotary_dim, position, 1);
        ops::rotate(&mut out, &rotation, config.rotary_dim, config.head_dim);
        out
    }
}

/// How much each head looks at each position, and what it takes from them.
fn attend(config: &Config, queries: &[f32], keys: &[f32], values: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let dim = config.head_dim;
    let positions = keys.len() / config.kv_heads / dim;
    let mut weights = vec![0.0; config.heads * positions];
    let mut out = vec![0.0; queries.len()];
    weights
        .par_chunks_exact_mut(positions)
        .zip(out.par_chunks_exact_mut(dim))
        .zip(queries.par_chunks_exact(dim))
        .enumerate()
        .for_each(|(head, ((weights, out), query))| {
            let start = head * config.kv_heads / config.heads * positions * dim;
            let keys = &keys[start..][..positions * dim];
            let values = &values[start..][..positions * dim];
            for (weight, key) in weights.iter_mut().zip(keys.chunks_exact(dim)) {
                let product: f32 = query.iter().zip(key).map(|(q, k)| q * k).sum();
                *weight = product / (dim as f32).sqrt();
            }
            let chances = softmax(weights);
            for ((weight, chance), value) in weights
                .iter_mut()
                .zip(chances)
                .zip(values.chunks_exact(dim))
            {
                *weight = chance as f32;
                for (out, value) in out.iter_mut().zip(value) {
                    *out += *weight * value;
                }
            }
        });
    (weights, out)
}
