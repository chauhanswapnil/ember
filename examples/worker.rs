//! Runs a model for flight/app.py, which talks to it in lines of JSON.
//!
//! A request is {"messages": [{"role", "content"}], "think": bool, "temperature": T}.
//! The answers are {"text": ...} for each piece of the reply, then {"stats": ...},
//! or {"error": ...}. The first line, {"ready": true}, says that the model is loaded.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use ember::backend::{Backend, Precision};
use ember::cache::KvCache;
use ember::config;
use ember::cpu::Cpu;
use ember::error::{Error, Result};
use ember::model::{Logits, Model};
use ember::tokenizer::Tokenizer;
use serde_json::{Value, json};

mod sampling;
use sampling::Sampler;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [backend, directory, context] = &args[..] else {
        return Err(Error::new("usage: worker cpu|metal MODEL_DIR CONTEXT"));
    };
    let context = context
        .parse()
        .map_err(|_| Error::new("the context is not a number"))?;
    let directory = Path::new(directory);
    match backend.as_str() {
        "cpu" => serve(Cpu, directory, context),
        #[cfg(target_os = "macos")]
        "metal" => serve(ember::metal::Metal::new()?, directory, context),
        other => Err(Error::new(format!("there is no {other} backend here"))),
    }
}

struct Worker<B: Backend> {
    tokenizer: Tokenizer,
    stop_tokens: Vec<u32>,
    model: Model<B>,
    cache: KvCache<B>,
    /// What the cache holds.
    cached: Vec<u32>,
}

fn serve<B: Backend>(backend: B, directory: &Path, context: usize) -> Result<()> {
    let model = Model::load_on(backend, directory)?;
    let mut worker = Worker {
        tokenizer: Tokenizer::load(&directory.join("tokenizer.json"))?,
        stop_tokens: config::stop_tokens(&directory.join("generation_config.json"))?,
        cache: model.new_cache(context, Precision::Half)?,
        model,
        cached: Vec::new(),
    };
    send(&json!({"ready": true}))?;
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| Error::new(format!("cannot read a request: {e}")))?;
        let answer = serde_json::from_str(&line)
            .map_err(|e| Error::new(format!("not a request: {e}")))
            .and_then(|request| worker.reply(&request));
        match answer {
            Ok(stats) => send(&json!({"stats": stats}))?,
            Err(error) => send(&json!({"error": error.to_string()}))?,
        }
    }
    Ok(())
}

impl<B: Backend> Worker<B> {
    fn reply(&mut self, request: &Value) -> Result<Value> {
        let tokens = self.tokenizer.encode(&prompt(request)?);
        if tokens.len() >= self.cache.capacity() {
            return Err(Error::new(format!(
                "this conversation has {} tokens and the context holds {}: start a new chat",
                tokens.len(),
                self.cache.capacity()
            )));
        }
        let same = self.cached.iter().zip(&tokens).take_while(|(a, b)| a == b);
        // The last token always runs, because its logits are needed.
        let reused = same.count().min(tokens.len() - 1);
        self.cache.truncate(reused);
        self.cached.truncate(reused);

        let start = Instant::now();
        let new = &tokens[reused..];
        let mut logits = self.model.forward(new, &mut self.cache, Logits::Last)?;
        self.cached.extend(new);
        let prompt_time = start.elapsed().as_secs_f64();

        let temperature = request["temperature"].as_f64().unwrap_or(0.7) as f32;
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |time| time.as_nanos() as u64);
        let mut sampler = Sampler::new(temperature, seed);

        let start = Instant::now();
        let mut made = 0;
        // Bytes that do not form a whole character yet.
        let mut pending = Vec::new();
        let mut full = true;
        while self.cache.len() < self.cache.capacity() {
            let token = sampler.pick(&logits);
            if self.stop_tokens.contains(&token) {
                full = false;
                break;
            }
            pending.extend(self.tokenizer.decode(token).unwrap_or_default());
            if let Ok(text) = std::str::from_utf8(&pending) {
                send(&json!({"text": text}))?;
                pending.clear();
            }
            logits = self
                .model
                .forward(&[token], &mut self.cache, Logits::Last)?;
            self.cached.push(token);
            made += 1;
        }
        Ok(json!({
            "reused": reused,
            "new": tokens.len() - reused,
            "prompt_speed": (tokens.len() - reused) as f64 / prompt_time,
            "made": made,
            "speed": f64::from(made) / start.elapsed().as_secs_f64(),
            "context": self.cache.len(),
            "capacity": self.cache.capacity(),
            "full": full,
        }))
    }
}

/// The conversation in the format that Qwen3 was trained on.
fn prompt(request: &Value) -> Result<String> {
    let mut text = String::new();
    let messages = request["messages"].as_array();
    for message in messages.ok_or_else(|| Error::new("there are no messages"))? {
        let (Some(role), Some(content)) = (message["role"].as_str(), message["content"].as_str())
        else {
            return Err(Error::new("a message needs a role and content"));
        };
        text += &format!("<|im_start|>{role}\n{content}<|im_end|>\n");
    }
    text += "<|im_start|>assistant\n";
    if request["think"] != true {
        // An empty thought is how Qwen3 is told to answer directly.
        text += "<think>\n\n</think>\n\n";
    }
    Ok(text)
}

fn send(value: &Value) -> Result<()> {
    let mut out = io::stdout().lock();
    writeln!(out, "{value}")
        .and_then(|()| out.flush())
        .map_err(|e| Error::new(format!("cannot write an answer: {e}")))
}
