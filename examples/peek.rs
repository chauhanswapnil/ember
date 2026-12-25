//! Shows how a model reads a prompt: its tokens, and what it expects after each.
//!
//! cargo run --release --example peek -- models/Qwen3-0.6B-4bit "The capital of France is"

use std::path::Path;

use ember::backend::Precision;
use ember::error::{Error, Result};
use ember::model::{Logits, Model};
use ember::tokenizer::Tokenizer;

const GUESSES: usize = 4;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [directory, text] = &args[..] else {
        return Err(Error::new("usage: peek MODEL_DIR TEXT"));
    };
    let directory = Path::new(directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let model = Model::load(directory)?;
    let show = |token: u32| {
        let bytes = tokenizer.decode(token).unwrap_or_default();
        format!("{:?}", String::from_utf8_lossy(bytes))
    };

    let tokens = tokenizer.encode(text);
    let mut cache = model.new_cache(tokens.len().max(1), Precision::Full)?;
    let logits = model.forward(&tokens, &mut cache, Logits::All)?;

    println!(
        "{:>7}  {:<16} {:>8}  what the model expects next",
        "id", "token", "chance"
    );
    let mut chance = None;
    for (i, row) in logits.chunks_exact(model.config().vocab_size).enumerate() {
        let probabilities = softmax(row);
        let mut order: Vec<usize> = (0..row.len()).collect();
        order.select_nth_unstable_by(GUESSES, |a, b| row[*b].total_cmp(&row[*a]));
        order.truncate(GUESSES);
        order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
        let guesses: Vec<String> = order
            .iter()
            .map(|id| format!("{} {:.1}%", show(*id as u32), probabilities[*id] * 100.0))
            .collect();
        // How likely this token was, judging by the ones before it.
        let before = chance.map_or(String::new(), |p: f64| format!("{:.2}%", p * 100.0));
        println!(
            "{:>7}  {:<16} {before:>8}  {}",
            tokens[i],
            show(tokens[i]),
            guesses.join("  ")
        );
        chance = tokens.get(i + 1).map(|next| probabilities[*next as usize]);
    }
    Ok(())
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits.iter().map(|l| f64::from(l - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|w| w / sum).collect()
}
