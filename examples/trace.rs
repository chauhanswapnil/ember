//! Records what happens inside Ember during one reply, for the page in visualiser/.
//!
//! `record` keeps what the model computes: for every new token, how much each
//! attention head looked at each earlier token, what each layer would have said, and
//! the most likely tokens at the end. It runs on the CPU backend, the reference.
//!
//! `time` measures the same reply without recording anything, because recording slows
//! the engine. A second pass, slower again, only splits that time between layers.
//!
//! cargo run --release --example trace -- record MODEL_DIR CACHE_BITS "QUESTION" OUT.js
//! cargo run --release --example trace -- time cpu|metal MODEL_DIR CACHE_BITS OUT.js DEVICE

use std::fs;
use std::path::Path;
use std::time::Instant;

use ember::backend::{Backend, Precision};
use ember::config;
use ember::cpu::Cpu;
use ember::error::{Error, Result};
use ember::model::{Input, Logits, Model};
use ember::ops::{self, KeysValues, Stored, argmax};
use ember::safetensors::SafeTensors;
use ember::tensor::{F16, Matrix};
use ember::tokenizer::Tokenizer;
use serde_json::{Value, json};

const MOST_NEW_TOKENS: usize = 200;
/// How many of the most likely tokens to keep.
const CANDIDATES: usize = 6;
/// Timed passes over the reply, after one that is not counted.
const PASSES: usize = 7;

const USAGE: &str = "usage: trace record MODEL_DIR CACHE_BITS QUESTION OUT.js
       trace time cpu|metal MODEL_DIR CACHE_BITS OUT.js DEVICE";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["record", model, "16", question, out] => {
            record::<F16>(Path::new(model), 16, Precision::Half, question, out)
        }
        ["record", model, "8", question, out] => {
            record::<i8>(Path::new(model), 8, Precision::Byte, question, out)
        }
        ["time", backend, model, bits, out, device] => {
            let precision = match bits {
                "8" => Precision::Byte,
                "16" => Precision::Half,
                _ => return Err(Error::new(USAGE)),
            };
            let recorded = Path::new(out).with_file_name(format!("record-{bits}.js"));
            let measured = match backend {
                "cpu" => time(|| Ok(Cpu), Path::new(model), precision, &recorded)?,
                #[cfg(target_os = "macos")]
                "metal" => time_metal(Path::new(model), precision, &recorded)?,
                _ => return Err(Error::new(USAGE)),
            };
            let mut measured = measured;
            measured["device"] = json!(device);
            measured["backend"] = json!(backend);
            save(out, &format!("time{bits}"), &measured)
        }
        _ => Err(Error::new(USAGE)),
    }
}

/// Writes a script rather than JSON, which a page opened from disk may not read.
fn save(out: &str, name: &str, value: &Value) -> Result<()> {
    let text = format!("(window.ember ??= {{}}).{name} = {value};\n");
    fs::write(out, text).map_err(|e| Error::in_file(Path::new(out), e))
}

/// The keys and values that the engine puts in its cache, made again from the inputs
/// that the engine shows. [`Recorder::look`] proves that they are the same.
struct Shadow<T> {
    keys: Vec<T>,
    values: Vec<T>,
}

/// The weights of one attention layer.
struct Attention<'a> {
    query: &'a Matrix,
    key: &'a Matrix,
    value: &'a Matrix,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    /// What this layer scales its input by.
    input_norm: Vec<f32>,
}

struct Recorder<'a, T> {
    model: &'a Model,
    layers: Vec<Attention<'a>>,
    output: &'a Matrix,
    last_norm: Vec<f32>,
    shadows: Vec<Shadow<T>>,
    capacity: usize,
    /// Position of the first token of the current pass.
    first: usize,
    /// How many tokens it has.
    count: usize,
    /// The last token's queries, from [`Input::Attention`] to [`Input::AttentionOutput`].
    queries: Vec<f32>,
    /// `[layer][head][position]`, for the last token.
    looked: Vec<f32>,
    /// Probabilities after each layer.
    lens: Vec<Vec<f64>>,
}

impl<'a, T: Stored> Recorder<'a, T> {
    fn new(model: &'a Model, directory: &Path, capacity: usize) -> Result<Self> {
        let config = model.config();
        if config.hybrid.is_some() {
            return Err(Error::new("only Qwen3 models can be recorded"));
        }
        let checkpoint = SafeTensors::open(&directory.join("model.safetensors"))?;
        let matrices = model.matrices();
        let output = matrices[0].1;
        let find = |name: String| {
            let found = matrices.iter().find(|(n, _, _)| *n == name);
            found
                .map(|(_, matrix, _)| *matrix)
                .ok_or_else(|| Error::new(format!("there is no {name}")))
        };
        let layers = (0..config.layers).map(|i| {
            let prefix = format!("model.layers.{i}");
            let norm = |name, len| checkpoint.vector(&format!("{prefix}.{name}.weight"), len);
            let mut query_norm = norm("self_attn.q_norm", config.head_dim)?;
            let mut key_norm = norm("self_attn.k_norm", config.head_dim)?;
            balance(&mut query_norm, &mut key_norm);
            Ok(Attention {
                query: find(format!("{prefix}.self_attn.q_proj"))?,
                key: find(format!("{prefix}.self_attn.k_proj"))?,
                value: find(format!("{prefix}.self_attn.v_proj"))?,
                query_norm,
                key_norm,
                input_norm: norm("input_layernorm", config.hidden_size)?,
            })
        });
        let cached = capacity * config.kv_heads * T::row_len(config.head_dim);
        let shadows = (0..config.layers).map(|_| Shadow {
            keys: vec![T::default(); cached],
            values: vec![T::default(); cached],
        });
        Ok(Recorder {
            model,
            layers: layers.collect::<Result<_>>()?,
            output,
            last_norm: checkpoint.vector("model.norm.weight", config.hidden_size)?,
            shadows: shadows.collect(),
            capacity,
            first: 0,
            count: 0,
            queries: Vec::new(),
            looked: Vec::new(),
            lens: Vec::new(),
        })
    }

    fn observe(&mut self, input: Input, cols: usize, x: &[f32]) {
        let last = &x[x.len() - cols..];
        match input {
            Input::Attention(layer) => {
                self.store(layer, x, cols);
                if layer > 0 {
                    // What the layer before made. Undo this layer's own scaling, then do
                    // as after the last layer.
                    let mut x = last.to_vec();
                    for (x, w) in x.iter_mut().zip(&self.layers[layer].input_norm) {
                        *x /= w;
                    }
                    ops::rms_norm(&mut x, &self.last_norm, self.model.config().norm_eps);
                    let mut logits = vec![0.0; self.output.rows()];
                    ops::linear(self.output, &x, &mut logits);
                    self.lens.push(softmax(&logits));
                }
            }
            Input::AttentionOutput(layer) => self.look(layer, last),
            Input::FeedForward(_) | Input::FeedForwardOutput(_) | Input::Output => {}
        }
    }

    fn heads(&self, weights: &Matrix, norm: Option<&[f32]>, x: &[f32], first: usize) -> Vec<f32> {
        let config = self.model.config();
        let tokens = x.len() / config.hidden_size;
        let mut out = vec![0.0; tokens * weights.rows()];
        ops::linear(weights, x, &mut out);
        if let Some(norm) = norm {
            ops::rms_norm(&mut out, norm, config.norm_eps);
            let rotation = ops::rotation(config.rope_theta, config.rotary_dim, first, tokens);
            ops::rotate(&mut out, &rotation, config.rotary_dim, config.head_dim);
        }
        out
    }

    fn store(&mut self, layer: usize, x: &[f32], cols: usize) {
        let config = self.model.config();
        let weights = &self.layers[layer];
        let keys = self.heads(weights.key, Some(&weights.key_norm), x, self.first);
        let values = self.heads(weights.value, None, x, self.first);
        let position = self.position();
        let last = &x[x.len() - cols..];
        let queries = self.heads(weights.query, Some(&weights.query_norm), last, position);

        let (dim, row_len) = (config.head_dim, T::row_len(config.head_dim));
        let shadow = &mut self.shadows[layer];
        for (from, to) in [(keys, &mut shadow.keys), (values, &mut shadow.values)] {
            for (i, row) in from.chunks_exact(dim).enumerate() {
                let position = self.first + i / config.kv_heads;
                let start = (i % config.kv_heads * self.capacity + position) * row_len;
                T::write(&mut to[start..][..row_len], row);
            }
        }
        self.queries = queries;
    }

    /// Runs the engine's own attention again, but with values that make it return its
    /// weights: the value of position `n` is a 1 at place `n`.
    fn look(&mut self, layer: usize, attended: &[f32]) {
        let config = self.model.config();
        let (dim, row_len) = (config.head_dim, T::row_len(config.head_dim));
        let shadow = &self.shadows[layer];
        let position = self.position();
        let attend = |values: &[T]| {
            let cached = KeysValues {
                keys: &shadow.keys,
                values,
                kv_heads: config.kv_heads,
                capacity: self.capacity,
            };
            let mut out = vec![0.0; self.queries.len()];
            ops::attention(
                &self.queries,
                &cached,
                position,
                config.heads,
                dim,
                &mut out,
            );
            out
        };
        assert!(
            attend(&shadow.values) == attended,
            "the recording differs from the engine in layer {layer}"
        );

        let visible = position + 1;
        let mut looked = vec![0.0; config.heads * visible];
        for start in (0..visible).step_by(dim) {
            let count = dim.min(visible - start);
            let mut values = vec![T::default(); shadow.values.len()];
            for head in 0..config.kv_heads {
                for i in 0..count {
                    let mut one = vec![0.0; dim];
                    one[i] = 1.0;
                    let row = (head * self.capacity + start + i) * row_len;
                    T::write(&mut values[row..][..row_len], &one);
                }
            }
            for (head, weights) in attend(&values).chunks_exact(dim).enumerate() {
                looked[head * visible + start..][..count].copy_from_slice(&weights[..count]);
            }
        }
        self.looked.extend(looked);
    }

    /// Of the last token in this pass.
    fn position(&self) -> usize {
        self.first + self.count - 1
    }
}

fn record<T: Stored>(
    directory: &Path,
    bits: usize,
    precision: Precision,
    question: &str,
    out: &str,
) -> Result<()> {
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let stop_tokens = config::stop_tokens(directory, &tokenizer)?;
    let model = Model::load(directory)?;
    let config = model.config();
    let show = |token: u32| {
        let bytes = tokenizer.decode(token).unwrap_or_default();
        String::from_utf8_lossy(bytes).into_owned()
    };

    // Qwen3's chat template with thinking turned off.
    let prompt = tokenizer.encode(&format!(
        "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ));
    let limit = prompt.len() + MOST_NEW_TOKENS;
    let mut recorder = Recorder::<T>::new(&model, directory, limit)?;
    let mut cache = model.new_cache(limit, precision)?;
    let mut plain = model.new_cache(limit, precision)?;
    let mut tokens = prompt.clone();
    let mut steps = Vec::new();
    loop {
        let new = &tokens[cache.len()..];
        (recorder.first, recorder.count) = (cache.len(), new.len());
        recorder.looked.clear();
        recorder.lens.clear();
        let logits =
            model.forward_observed(new, &mut cache, Logits::Last, &mut |input, cols, x| {
                recorder.observe(input, cols, x);
            })?;
        assert!(
            logits == model.forward(new, &mut plain, Logits::Last)?,
            "recording changed the result"
        );
        recorder.lens.push(softmax(&logits));

        let token = argmax(&logits) as u32;
        let last = &recorder.lens[config.layers - 1];
        let layers = recorder.lens.iter().map(|chances| {
            let best = likeliest(chances, 1)[0];
            json!([show(best as u32), chances[best], chances[token as usize]])
        });
        let candidates = likeliest(last, CANDIDATES).into_iter();
        steps.push(json!({
            "read": new.len(),
            "token": token,
            "text": show(token),
            "candidates": candidates.map(|id| json!([show(id as u32), last[id]])).collect::<Value>(),
            "layers": layers.collect::<Value>(),
            // In steps of 1/255, `[layer][head][position]`.
            "looked": base64(recorder.looked.iter().map(|w| (w * 255.0).round() as u8)),
        }));
        if stop_tokens.contains(&token) || steps.len() == MOST_NEW_TOKENS {
            break;
        }
        tokens.push(token);
    }

    let weights = directory.join("model.safetensors");
    let weights = fs::metadata(&weights).map_err(|e| Error::in_file(&weights, e))?;
    let row = T::row_len(config.head_dim) * size_of::<T>();
    let recorded = json!({
        "question": question,
        "cacheBits": bits,
        "layers": config.layers,
        "heads": config.heads,
        "weightBytes": weights.len(),
        "cacheBytesPerToken": 2 * row * config.kv_heads * config.layers,
        "cacheCapacity": cache.capacity(),
        "prompt": prompt.iter().map(|t| json!([t, show(*t)])).collect::<Value>(),
        "steps": steps,
    });
    let reply: String = tokens[prompt.len()..].iter().map(|t| show(*t)).collect();
    println!("{} + {} tokens: {reply}", prompt.len(), steps.len());
    save(out, &format!("record{bits}"), &recorded)
}

/// The recorded prompt, and then the tokens that the model chose.
fn load(recorded: &Path) -> Result<(Vec<u32>, Vec<u32>)> {
    let text = fs::read_to_string(recorded).map_err(|e| Error::in_file(recorded, e))?;
    let bad = || Error::in_file(recorded, "not a recording");
    let json = text.split_once(" = ").ok_or_else(bad)?.1;
    let json: Value = serde_json::from_str(json.trim_end().trim_end_matches(';'))
        .map_err(|e| Error::in_file(recorded, e))?;
    let ids = |list: &Value, key: &dyn Fn(&Value) -> Option<u64>| -> Result<Vec<u32>> {
        let list = list.as_array().ok_or_else(bad)?;
        let ids = list.iter().map(|item| key(item).map(|id| id as u32));
        ids.collect::<Option<_>>().ok_or_else(bad)
    };
    Ok((
        ids(&json["prompt"], &|t| t[0].as_u64())?,
        ids(&json["steps"], &|s| s["token"].as_u64())?,
    ))
}

/// Seconds for each step of the reply, as in normal use.
fn time_steps<B: Backend>(
    model: &Model<B>,
    precision: Precision,
    prompt: &[u32],
    chosen: &[u32],
) -> Result<Vec<f64>> {
    let mut passes = Vec::new();
    for pass in 0..=PASSES {
        let mut cache = model.new_cache(prompt.len() + chosen.len(), precision)?;
        let mut seconds = Vec::new();
        for (i, token) in chosen.iter().enumerate() {
            let start = Instant::now();
            let logits = match i {
                0 => model.forward(prompt, &mut cache, Logits::Last)?,
                _ => model.forward(&chosen[i - 1..i], &mut cache, Logits::Last)?,
            };
            let best = argmax(&logits) as u32;
            seconds.push(start.elapsed().as_secs_f64());
            if best != *token {
                return Err(Error::new(format!("step {i} chose another token")));
            }
        }
        if pass > 0 {
            passes.push(seconds);
        }
    }
    Ok(medians(&passes))
}

/// For each step, the time of `[looking back, thinking]` in every layer and then of
/// `[choosing, everything else]`. `lap` returns the seconds since it was last called.
fn split_steps<B: Backend>(
    model: &Model<B>,
    precision: Precision,
    prompt: &[u32],
    chosen: &[u32],
    lap: &mut dyn FnMut() -> f64,
) -> Result<Vec<Vec<f64>>> {
    let layers = model.config().layers;
    let mut passes: Vec<Vec<Vec<f64>>> = vec![Vec::new(); chosen.len()];
    for pass in 0..=PASSES {
        let mut cache = model.new_cache(prompt.len() + chosen.len(), precision)?;
        for i in 0..chosen.len() {
            let new = match i {
                0 => prompt,
                _ => &chosen[i - 1..i],
            };
            let mut parts = vec![0.0; 2 * layers + 2];
            let mut current = 2 * layers + 1;
            lap();
            model.forward_observed(new, &mut cache, Logits::Last, &mut |input, _, _| {
                parts[current] += lap();
                current = match input {
                    Input::Attention(layer) | Input::AttentionOutput(layer) => 2 * layer,
                    Input::FeedForward(layer) | Input::FeedForwardOutput(layer) => 2 * layer + 1,
                    Input::Output => 2 * layers,
                };
            })?;
            parts[current] += lap();
            if pass > 0 {
                passes[i].push(parts);
            }
        }
    }
    Ok(passes.iter().map(|passes| medians(passes)).collect())
}

fn time<B: Backend>(
    backend: impl Fn() -> Result<B>,
    directory: &Path,
    precision: Precision,
    recorded: &Path,
) -> Result<Value> {
    let (prompt, chosen) = load(recorded)?;
    let model = Model::load_on(backend()?, directory)?;
    let steps = time_steps(&model, precision, &prompt, &chosen)?;
    let mut last = Instant::now();
    let mut lap = || {
        let now = Instant::now();
        let seconds = (now - last).as_secs_f64();
        last = now;
        seconds
    };
    let parts = split_steps(&model, precision, &prompt, &chosen, &mut lap)?;
    Ok(json!({"steps": steps, "parts": parts}))
}

/// The parts are GPU time, measured with one kernel at a time.
#[cfg(target_os = "macos")]
fn time_metal(directory: &Path, precision: Precision, recorded: &Path) -> Result<Value> {
    use ember::metal::Metal;
    let (prompt, chosen) = load(recorded)?;
    let model = Model::load_on(Metal::new()?, directory)?;
    let steps = time_steps(&model, precision, &prompt, &chosen)?;
    drop(model);
    let model = Model::load_on(Metal::profiled()?, directory)?;
    let mut lap = || {
        let profile = model.backend().take_profile();
        profile.values().map(|(_, seconds)| seconds).sum()
    };
    let parts = split_steps(&model, precision, &prompt, &chosen, &mut lap)?;
    Ok(json!({"steps": steps, "parts": parts}))
}

/// The median of each column.
fn medians(rows: &[Vec<f64>]) -> Vec<f64> {
    let column = |i: usize| {
        let mut values: Vec<f64> = rows.iter().map(|row| row[i]).collect();
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    (0..rows[0].len()).map(column).collect()
}

/// As the engine does it to the keys and queries of a model without recurrent layers.
fn balance(query_norm: &mut [f32], key_norm: &mut [f32]) {
    let half = key_norm.len() / 2;
    for i in 0..half {
        let largest = key_norm[i].abs().max(key_norm[i + half].abs());
        let factor = largest.log2().round().exp2();
        if factor.is_normal() {
            for i in [i, i + half] {
                key_norm[i] /= factor;
                query_norm[i] *= factor;
            }
        }
    }
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits.iter().map(|l| f64::from(l - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|w| w / sum).collect()
}

/// The first one if several are equal, as in [`argmax`].
fn likeliest(chances: &[f64], count: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..chances.len()).collect();
    order.sort_by(|a, b| chances[*b].total_cmp(&chances[*a]));
    order.truncate(count);
    order
}

fn base64(bytes: impl Iterator<Item = u8>) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let bytes: Vec<u8> = bytes.collect();
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let mut group = [0; 3];
        group[..chunk.len()].copy_from_slice(chunk);
        let bits = u32::from_be_bytes([0, group[0], group[1], group[2]]);
        for i in 0..4 {
            out.push(match i <= chunk.len() {
                true => DIGITS[(bits >> (18 - 6 * i)) as usize & 63] as char,
                false => '=',
            });
        }
    }
    out
}
