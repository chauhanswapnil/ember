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
use ember::error::{Error, Result};
use ember::model::{Input, Logits, Model};
use ember::ops::{self, KeysValues, Stored, argmax};
use ember::safetensors::SafeTensors;
use ember::tensor::{F16, Matrix};
use ember::tokenizer::Tokenizer;
use rayon::prelude::*;
use serde_json::{Value, json};

mod shared;
use shared::{balance, base64, likeliest, softmax};

const MOST_NEW_TOKENS: usize = 100;
/// Longer questions make a recording that is slow to draw.
const MOST_PROMPT_TOKENS: usize = 250;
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
        ["record", model, bits, question, out] => {
            let subject = Subject::load(Path::new(model))?;
            let bits = Bits::parse(bits)?;
            let prompt = subject.prompt(question)?;
            let mut recorded = subject.describe(bits, question, &prompt);
            let mut steps = Vec::new();
            let chosen = subject.record(bits, &prompt, &mut |step| {
                steps.push(step);
                Ok(())
            })?;
            println!("{} + {} tokens", prompt.len(), chosen.len());
            recorded["steps"] = json!(steps);
            save(out, &format!("record{}", bits as usize), &recorded)
        }
        ["time", backend, model, bits, out, device] => {
            let recorded = Path::new(out).with_file_name(format!("record-{bits}.js"));
            let timer = timer(backend, Path::new(model), device)?;
            let measured = timer(Bits::parse(bits)?, &load(&recorded)?, PASSES)?;
            save(out, &format!("time{bits}"), &measured)
        }
        _ => Err(Error::new(USAGE)),
    }
}

/// How the cache stores a number.
#[derive(Clone, Copy)]
enum Bits {
    Eight = 8,
    Sixteen = 16,
}

impl Bits {
    fn parse(text: &str) -> Result<Self> {
        match text {
            "8" => Ok(Bits::Eight),
            "16" => Ok(Bits::Sixteen),
            _ => Err(Error::new(USAGE)),
        }
    }

    fn precision(self) -> Precision {
        match self {
            Bits::Eight => Precision::Byte,
            Bits::Sixteen => Precision::Half,
        }
    }
}

/// What the model read, and then what it chose.
struct Tokens {
    prompt: Vec<u32>,
    chosen: Vec<u32>,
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
    /// What the output matrix would read after each layer but the last.
    early: Vec<f32>,
}

impl<'a, T: Stored> Recorder<'a, T> {
    fn new(model: &'a Model, checkpoint: &SafeTensors, capacity: usize) -> Result<Self> {
        let config = model.config();
        if config.hybrid.is_some() {
            return Err(Error::new("only Qwen3 models can be recorded"));
        }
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
            early: Vec::new(),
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
                    self.early.extend(x);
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

    /// Probabilities after each layer. `logits` are those after the last.
    fn guesses(&self, logits: &[f32]) -> Vec<Vec<f64>> {
        // One multiplication for all layers reads the matrix once.
        let mut all = vec![0.0; (self.layers.len() - 1) * logits.len()];
        ops::linear(self.output, &self.early, &mut all);
        all.extend(logits);
        all.par_chunks_exact(logits.len()).map(softmax).collect()
    }

    /// Of the last token in this pass.
    fn position(&self) -> usize {
        self.first + self.count - 1
    }
}

/// A model to record, on the CPU backend.
struct Subject {
    model: Model,
    tokenizer: Tokenizer,
    stop_tokens: Vec<u32>,
    checkpoint: SafeTensors,
    weight_bytes: u64,
}

impl Subject {
    fn load(directory: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
        let weights = directory.join("model.safetensors");
        let size = fs::metadata(&weights).map_err(|e| Error::in_file(&weights, e))?;
        Ok(Subject {
            model: Model::load(directory)?,
            stop_tokens: config::stop_tokens(directory, &tokenizer)?,
            tokenizer,
            checkpoint: SafeTensors::open(&weights)?,
            weight_bytes: size.len(),
        })
    }

    fn show(&self, token: u32) -> String {
        let bytes = self.tokenizer.decode(token).unwrap_or_default();
        String::from_utf8_lossy(bytes).into_owned()
    }

    /// The question in Qwen3's chat template, with thinking turned off.
    fn prompt(&self, question: &str) -> Result<Vec<u32>> {
        let prompt = self.tokenizer.encode(&format!(
            "<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ));
        if prompt.len() > MOST_PROMPT_TOKENS {
            return Err(Error::new(format!(
                "That question is {} tokens long, and the most is {MOST_PROMPT_TOKENS}.",
                prompt.len()
            )));
        }
        Ok(prompt)
    }

    /// What all steps of a reply have in common.
    fn describe(&self, bits: Bits, question: &str, prompt: &[u32]) -> Value {
        let config = self.model.config();
        let row = match bits {
            Bits::Eight => i8::row_len(config.head_dim) * size_of::<i8>(),
            Bits::Sixteen => F16::row_len(config.head_dim) * size_of::<F16>(),
        };
        json!({
            "question": question,
            "cacheBits": bits as usize,
            "layers": config.layers,
            "heads": config.heads,
            "weightBytes": self.weight_bytes,
            "cacheBytesPerToken": 2 * row * config.kv_heads * config.layers,
            "prompt": prompt.iter().map(|t| json!([t, self.show(*t)])).collect::<Value>(),
        })
    }

    /// Hands every step of the reply to `emit` as soon as it is there, and returns the
    /// tokens that were chosen.
    fn record(
        &self,
        bits: Bits,
        prompt: &[u32],
        emit: &mut dyn FnMut(Value) -> Result<()>,
    ) -> Result<Vec<u32>> {
        match bits {
            Bits::Eight => self.steps::<i8>(bits, prompt, emit),
            Bits::Sixteen => self.steps::<F16>(bits, prompt, emit),
        }
    }

    fn steps<T: Stored>(
        &self,
        bits: Bits,
        prompt: &[u32],
        emit: &mut dyn FnMut(Value) -> Result<()>,
    ) -> Result<Vec<u32>> {
        let model = &self.model;
        let limit = prompt.len() + MOST_NEW_TOKENS;
        let mut recorder = Recorder::<T>::new(model, &self.checkpoint, limit)?;
        let mut cache = model.new_cache(limit, bits.precision())?;
        let mut plain = model.new_cache(limit, bits.precision())?;
        let mut new = prompt.to_vec();
        let mut chosen = Vec::new();
        loop {
            (recorder.first, recorder.count) = (cache.len(), new.len());
            recorder.looked.clear();
            recorder.early.clear();
            let logits =
                model.forward_observed(&new, &mut cache, Logits::Last, &mut |input, cols, x| {
                    recorder.observe(input, cols, x);
                })?;
            assert!(
                logits == model.forward(&new, &mut plain, Logits::Last)?,
                "recording changed the result"
            );
            let after = recorder.guesses(&logits);

            let token = argmax(&logits) as u32;
            let last = after.last().expect("a model has layers");
            let guesses = after.iter().map(|chances| {
                let best = likeliest(chances, 1)[0];
                json!([self.show(best as u32), chances[best]])
            });
            let candidates = likeliest(last, CANDIDATES).into_iter();
            let candidates = candidates.map(|id| json!([self.show(id as u32), last[id]]));
            chosen.push(token);
            emit(json!({
                "read": new.len(),
                "token": token,
                "text": self.show(token),
                "candidates": candidates.collect::<Value>(),
                "layers": guesses.collect::<Value>(),
                // In steps of 1/255, `[layer][head][position]`.
                "looked": base64(recorder.looked.iter().map(|w| (w * 255.0).round() as u8)),
            }))?;
            if self.stop_tokens.contains(&token) || chosen.len() == MOST_NEW_TOKENS {
                return Ok(chosen);
            }
            new = vec![token];
        }
    }
}

fn load(recorded: &Path) -> Result<Tokens> {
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
    Ok(Tokens {
        prompt: ids(&json["prompt"], &|t| t[0].as_u64())?,
        chosen: ids(&json["steps"], &|s| s["token"].as_u64())?,
    })
}

/// Measures a reply that many times over with one kind of cache.
type Timer = Box<dyn Fn(Bits, &Tokens, usize) -> Result<Value>>;

fn timer(backend: &str, directory: &Path, device: &str) -> Result<Timer> {
    let device = device.to_owned();
    match backend {
        "cpu" => {
            let model = Model::load(directory)?;
            Ok(Box::new(move |bits, tokens, passes| {
                let (steps, other) = time_steps(&model, bits.precision(), tokens, passes)?;
                let mut last = Instant::now();
                let mut lap = || {
                    let now = Instant::now();
                    let seconds = (now - last).as_secs_f64();
                    last = now;
                    seconds
                };
                let parts = split_steps(&model, bits.precision(), tokens, passes, &mut lap)?;
                Ok(json!({"backend": "cpu", "device": device, "passes": passes,
                    "steps": steps, "otherChoices": other, "parts": parts}))
            }))
        }
        #[cfg(target_os = "macos")]
        "metal" => {
            use ember::metal::Metal;
            let model = Model::load_on(Metal::new()?, directory)?;
            // Runs one kernel at a time, which is slower but shows the GPU time of each.
            let profiled = Model::load_on(Metal::profiled()?, directory)?;
            Ok(Box::new(move |bits, tokens, passes| {
                let (steps, other) = time_steps(&model, bits.precision(), tokens, passes)?;
                let mut lap = || {
                    let profile = profiled.backend().take_profile();
                    profile.values().map(|(_, seconds)| seconds).sum()
                };
                let parts = split_steps(&profiled, bits.precision(), tokens, passes, &mut lap)?;
                Ok(
                    json!({"backend": "metal", "device": device, "passes": passes,
                    "steps": steps, "otherChoices": other, "parts": parts}),
                )
            }))
        }
        _ => Err(Error::new(USAGE)),
    }
}

/// Seconds for each step of the reply, as in normal use, and how many steps would have
/// chosen another token than the recorded one. That can happen on another backend when
/// two are nearly tied, and the amount of work stays the same.
fn time_steps<B: Backend>(
    model: &Model<B>,
    precision: Precision,
    Tokens { prompt, chosen }: &Tokens,
    count: usize,
) -> Result<(Vec<f64>, usize)> {
    let mut passes = Vec::new();
    let mut other = 0;
    for pass in 0..=count {
        let mut cache = model.new_cache(prompt.len() + chosen.len(), precision)?;
        let mut seconds = Vec::new();
        other = 0;
        for (i, token) in chosen.iter().enumerate() {
            let start = Instant::now();
            let logits = match i {
                0 => model.forward(prompt, &mut cache, Logits::Last)?,
                _ => model.forward(&chosen[i - 1..i], &mut cache, Logits::Last)?,
            };
            let best = argmax(&logits) as u32;
            seconds.push(start.elapsed().as_secs_f64());
            other += usize::from(best != *token);
        }
        if pass > 0 {
            passes.push(seconds);
        }
    }
    Ok((medians(&passes), other))
}

/// For each step, the time of `[looking back, thinking]` in every layer and then of
/// `[choosing, everything else]`. `lap` returns the seconds since it was last called.
fn split_steps<B: Backend>(
    model: &Model<B>,
    precision: Precision,
    Tokens { prompt, chosen }: &Tokens,
    count: usize,
    lap: &mut dyn FnMut() -> f64,
) -> Result<Vec<Vec<f64>>> {
    let layers = model.config().layers;
    let mut passes: Vec<Vec<Vec<f64>>> = vec![Vec::new(); chosen.len()];
    for pass in 0..=count {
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

/// The median of each column.
fn medians(rows: &[Vec<f64>]) -> Vec<f64> {
    let column = |i: usize| {
        let mut values: Vec<f64> = rows.iter().map(|row| row[i]).collect();
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    (0..rows[0].len()).map(column).collect()
}
