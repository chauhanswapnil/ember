//! Shows a prediction taking shape: what the model would say after the last token
//! of a prompt if it stopped at each layer. This is known as the logit lens.
//!
//! cargo run --release --example lens -- models/Qwen3-0.6B-4bit "The capital of France is"

use std::path::Path;

use ember::backend::Precision;
use ember::error::{Error, Result};
use ember::model::{Input, Logits, Model};
use ember::ops::{linear, rms_norm};
use ember::safetensors::SafeTensors;
use ember::tokenizer::Tokenizer;

const GUESSES: usize = 5;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [directory, text] = &args[..] else {
        return Err(Error::new("usage: lens MODEL_DIR TEXT"));
    };
    let directory = Path::new(directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let model = Model::load(directory)?;

    // What each feed-forward block reads for the last token, and at the end what
    // the output matrix reads.
    let mut seen: Vec<(Input, Vec<f32>)> = Vec::new();
    let tokens = tokenizer.encode(text);
    let mut cache = model.new_cache(tokens.len().max(1), Precision::Full)?;
    model.forward_observed(&tokens, &mut cache, Logits::Last, &mut |input, cols, x| {
        if matches!(input, Input::FeedForward(_) | Input::Output) {
            // A long prompt runs in several batches, and the last one counts.
            seen.retain(|(i, _)| *i != input);
            seen.push((input, x[x.len() - cols..].to_vec()));
        }
    })?;

    // These two kinds of normalisation weights are used as they are in the file.
    let checkpoint = SafeTensors::open(&directory.join("model.safetensors"))?;
    let vector = |name: &str| checkpoint.vector(name, model.config().hidden_size);
    let last_norm = vector("model.norm.weight")?;
    let matrices = model.matrices();
    let output = matrices[0].1;

    for (input, mut x) in seen {
        let label = match input {
            Input::FeedForward(layer) => {
                // The block's own normalisation scaled x by these weights. Undo
                // that, then normalise for the output matrix instead.
                let norm = vector(&format!(
                    "model.layers.{layer}.post_attention_layernorm.weight"
                ))?;
                for (x, w) in x.iter_mut().zip(norm) {
                    *x /= w;
                }
                rms_norm(&mut x, &last_norm, model.config().norm_eps);
                format!("layer {layer}")
            }
            _ => "output".to_owned(),
        };
        let mut logits = vec![0.0; output.rows()];
        linear(output, &x, &mut logits);

        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits.iter().map(|l| f64::from(l - max).exp()).sum();
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        let guesses: Vec<String> = order[..GUESSES]
            .iter()
            .map(|id| {
                let bytes = tokenizer.decode(*id as u32).unwrap_or_default();
                let chance = f64::from(logits[*id] - max).exp() / sum * 100.0;
                format!("{:?} {chance:.0}%", String::from_utf8_lossy(bytes))
            })
            .collect();
        println!("{label:<9} {}", guesses.join("  "));
    }
    Ok(())
}
