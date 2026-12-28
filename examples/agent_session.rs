//! Ember's part of the comparison in scripts/agents: takes the steps that run.py writes,
//! one JSON object per line on standard input, and answers each with one on standard
//! output. The other engines get the same steps over HTTP.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use ember::backend::{Backend, Precision};
use ember::config;
use ember::error::{Error, Result};
use ember::memory::peak_memory;
use ember::model::Model;
use ember::session::Replay;
use ember::tokenizer::Tokenizer;
use serde_json::{Value, json};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, model, backend, bits, context] = &args[..] else {
        return Err(Error::new(
            "usage: agent_session MODEL cpu|metal 8|16 CONTEXT",
        ));
    };
    let precision = match bits.as_str() {
        "8" => Precision::Byte,
        "16" => Precision::Half,
        _ => return Err(Error::new("the cache has 8 or 16 bits")),
    };
    let context = context
        .parse()
        .map_err(|_| Error::new("the context is a number of tokens"))?;
    let model = Path::new(model);
    match backend.as_str() {
        "cpu" => serve(ember::cpu::Cpu, model, precision, context),
        #[cfg(target_os = "macos")]
        "metal" => serve(ember::metal::Metal::new()?, model, precision, context),
        _ => Err(Error::new(format!("there is no {backend} backend here"))),
    }
}

fn serve<B: Backend>(
    backend: B,
    directory: &Path,
    precision: Precision,
    context: usize,
) -> Result<()> {
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let stop = config::stop_tokens(directory, &tokenizer)?;
    let model = Model::load_on(backend, directory)?;
    let mut replay = Replay::new(&model, &tokenizer, context, precision)?;
    let failed = |e: io::Error| Error::new(format!("cannot talk to run.py: {e}"));
    for line in io::stdin().lock().lines() {
        let step: Value = serde_json::from_str(&line.map_err(failed)?)
            .map_err(|e| Error::new(format!("not a step: {e}")))?;
        let start = Instant::now();
        let mut answer = json!({});
        if let Some(text) = step["read"].as_str() {
            let stats = replay.prompt(text)?;
            answer["tokens"] = stats.tokens.into();
            answer["reused"] = stats.reused.into();
            answer["seconds"] = start.elapsed().as_secs_f64().into();
        }
        if let Some(text) = step["append"].as_str() {
            replay.append(text)?;
        }
        if let Some(limit) = step["write"].as_u64() {
            let start = Instant::now();
            let before = replay.context();
            let text = replay.write(limit as usize, &stop)?;
            answer["text"] = String::from_utf8_lossy(&text).into();
            answer["written"] = (replay.context() - before).into();
            answer["write_seconds"] = start.elapsed().as_secs_f64().into();
        }
        let peak = peak_memory();
        answer["peak"] = peak.footprint.unwrap_or(peak.resident).into();
        println!("{answer}");
        io::stdout().flush().map_err(failed)?;
    }
    Ok(())
}
