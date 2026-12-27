//! What `peek` and `lens` show, as JSON for the Inside page of flight/app.py.
//!
//! cargo run --release --example inspect -- models/Qwen3-0.6B-4bit "The capital of France is"

use std::path::Path;
use std::process::ExitCode;

use ember::backend::Precision;
use ember::error::{Error, Result};
use ember::model::{Input, Logits, Model};
use ember::ops::{linear, rms_norm};
use ember::safetensors::SafeTensors;
use ember::tokenizer::Tokenizer;
use serde_json::{Value, json};

const GUESSES: usize = 6;
/// Logits for every position take 600 KB per token.
const MOST_TOKENS: usize = 400;

fn main() -> ExitCode {
    match inspect() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // The page shows this as it is.
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn inspect() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [directory, text] = &args[..] else {
        return Err(Error::new("usage: inspect MODEL_DIR TEXT"));
    };
    let directory = Path::new(directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let tokens = tokenizer.encode(text);
    if tokens.is_empty() || tokens.len() > MOST_TOKENS {
        return Err(Error::new(format!(
            "the text has {} tokens, and this page takes 1 to {MOST_TOKENS}",
            tokens.len()
        )));
    }
    let model = Model::load(directory)?;
    let show = |token: usize| {
        let bytes = tokenizer.decode(token as u32).unwrap_or_default();
        String::from_utf8_lossy(bytes).into_owned()
    };
    let guesses = |probabilities: &[f64]| -> Value {
        let mut order: Vec<usize> = (0..probabilities.len()).collect();
        let likelier = |a: &usize, b: &usize| probabilities[*b].total_cmp(&probabilities[*a]);
        order.select_nth_unstable_by(GUESSES, likelier);
        order.truncate(GUESSES);
        order.sort_by(likelier);
        let pairs = order
            .iter()
            .map(|id| json!([show(*id), probabilities[*id]]));
        pairs.collect()
    };

    // What each feed-forward block reads for the last token: see lens.rs.
    let mut seen: Vec<(Input, Vec<f32>)> = Vec::new();
    let mut cache = model.new_cache(tokens.len(), Precision::Full)?;
    let logits =
        model.forward_observed(&tokens, &mut cache, Logits::All, &mut |input, cols, x| {
            if matches!(input, Input::FeedForward(_)) {
                seen.retain(|(i, _)| *i != input);
                seen.push((input, x[x.len() - cols..].to_vec()));
            }
        })?;

    let mut rows = Vec::new();
    let mut chance = None;
    for (i, row) in logits.chunks_exact(model.config().vocab_size).enumerate() {
        let probabilities = softmax(row);
        rows.push(json!({
            "id": tokens[i],
            "text": show(tokens[i] as usize),
            "chance": chance,
            "next": guesses(&probabilities),
        }));
        chance = tokens.get(i + 1).map(|next| probabilities[*next as usize]);
    }

    // These two kinds of normalisation weights are used as they are in the file.
    let checkpoint = SafeTensors::open(&directory.join("model.safetensors"))?;
    let vector = |name: &str| checkpoint.vector(name, model.config().hidden_size);
    let last_norm = vector("model.norm.weight")?;
    let output = model.matrices()[0].1;
    let mut layers = Vec::new();
    for (input, mut x) in seen {
        let Input::FeedForward(layer) = input else {
            continue;
        };
        let norm = vector(&format!(
            "model.layers.{layer}.post_attention_layernorm.weight"
        ))?;
        for (x, w) in x.iter_mut().zip(norm) {
            *x /= w;
        }
        rms_norm(&mut x, &last_norm, model.config().norm_eps);
        let mut logits = vec![0.0; output.rows()];
        linear(output, &x, &mut logits);
        layers.push(guesses(&softmax(&logits)));
    }
    println!("{}", json!({"tokens": rows, "layers": layers}));
    Ok(())
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f64> = logits.iter().map(|l| f64::from(l - max).exp()).collect();
    let sum: f64 = weights.iter().sum();
    weights.iter().map(|w| w / sum).collect()
}
