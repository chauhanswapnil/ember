//! A chat with a Qwen3 model in the terminal, keeping the KV cache between turns.
//!
//! cargo run --release --example chat -- --model models/Qwen3-4B-4bit --backend metal
//!
//! Options: --backend cpu|metal, --think on|off, --temperature T (0 is greedy),
//! --seed N, --context N, --system TEXT. Type /reset to forget everything, and
//! /quit or Ctrl-D to leave.

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use ember::backend::{Backend, Precision};
use ember::config;
use ember::cpu::Cpu;
use ember::error::{Error, Result};
use ember::model::{Logits, Model};
use ember::tokenizer::Tokenizer;

mod sampling;
use sampling::Sampler;

fn main() -> Result<()> {
    let mut options = HashMap::new();
    let mut args = std::env::args().skip(1);
    while let Some(name) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| Error::new(format!("{name} needs a value")))?;
        options.insert(name, value);
    }
    match options.get("--backend").map(String::as_str) {
        None | Some("cpu") => chat(Cpu, &options),
        #[cfg(target_os = "macos")]
        Some("metal") => chat(ember::metal::Metal::new()?, &options),
        Some(other) => Err(Error::new(format!("there is no {other} backend here"))),
    }
}

fn number<T: std::str::FromStr>(
    options: &HashMap<String, String>,
    name: &str,
    default: T,
) -> Result<T> {
    match options.get(name) {
        None => Ok(default),
        Some(text) => text
            .parse()
            .map_err(|_| Error::new(format!("{name} needs a number, not {text:?}"))),
    }
}

fn chat<B: Backend>(backend: B, options: &HashMap<String, String>) -> Result<()> {
    let directory = options
        .get("--model")
        .ok_or_else(|| Error::new("--model is required"))?;
    let directory = Path::new(directory);
    let think = options.get("--think").is_some_and(|v| v == "on");
    let context: usize = number(options, "--context", 4096)?;
    let temperature = number(options, "--temperature", 0.7)?;
    let mut sampler = Sampler::new(temperature, number(options, "--seed", 1)?);

    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let stop_tokens = config::stop_tokens(&directory.join("generation_config.json"))?;
    let model = Model::load_on(backend, directory)?;
    let mut cache = model.new_cache(context, Precision::Half)?;

    let system = options
        .get("--system")
        .map(|text| format!("<|im_start|>system\n{text}<|im_end|>\n"))
        .unwrap_or_default();
    // Text that the model has not seen yet. The system prompt goes in with the
    // first message.
    let mut unseen = system.clone();

    println!("/reset forgets the conversation, /quit leaves.");
    for line in prompt_lines() {
        match line.trim() {
            "" => continue,
            "/quit" => break,
            "/reset" => {
                cache.truncate(0);
                unseen = system.clone();
                println!("(forgotten)");
                continue;
            }
            message => {
                unseen +=
                    &format!("<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n");
            }
        }
        if !think {
            // An empty thought is how Qwen3 is told to answer directly.
            unseen += "<think>\n\n</think>\n\n";
        }
        let new = tokenizer.encode(&unseen);
        if new.len() >= cache.capacity() - cache.len() {
            println!("(the context is full: /reset, or start with a larger --context)");
            unseen.clear();
            continue;
        }

        let reused = cache.len();
        let start = Instant::now();
        let mut logits = model.forward(&new, &mut cache, Logits::Last)?;
        let prompt_time = start.elapsed().as_secs_f64();

        let start = Instant::now();
        let mut made = 0;
        while cache.len() < cache.capacity() {
            let token = sampler.pick(&logits);
            if stop_tokens.contains(&token) {
                break;
            }
            // Bytes and not text, because a token can end inside a character.
            let bytes = tokenizer.decode(token).unwrap_or_default();
            io::stdout()
                .write_all(bytes)
                .and_then(|()| io::stdout().flush())
                .map_err(|e| Error::new(format!("cannot write output: {e}")))?;
            logits = model.forward(&[token], &mut cache, Logits::Last)?;
            made += 1;
        }
        // The stop token never went through the model, so it goes in with the
        // next message.
        unseen = "<|im_end|>\n".to_owned();

        eprintln!(
            "\n\x1b[2m[prompt: {reused} cached + {} new, {:.0} tokens/s | reply: {made}, {:.1} tokens/s | context {} of {}]\x1b[0m",
            new.len(),
            new.len() as f64 / prompt_time,
            made as f64 / start.elapsed().as_secs_f64(),
            cache.len(),
            cache.capacity(),
        );
    }
    Ok(())
}

/// Lines from the terminal, with a prompt before each.
fn prompt_lines() -> impl Iterator<Item = String> {
    let mut lines = io::stdin().lock().lines();
    std::iter::from_fn(move || {
        print!("\n> ");
        io::stdout().flush().ok()?;
        lines.next()?.ok()
    })
}
