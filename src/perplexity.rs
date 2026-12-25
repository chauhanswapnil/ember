//! Measures how well a model predicts a text.

use crate::backend::{Backend, Precision};
use crate::error::{Result, bail};
use crate::model::{Logits, Model};

/// The negative log-likelihood, in nats, of each token given the ones before it
/// in its window. Windows do not overlap and each starts from an empty cache, so
/// a window of n tokens gives n - 1 values. A partial window at the end is left
/// out. `progress` is called with the values of each window.
pub fn losses<B: Backend>(
    model: &Model<B>,
    tokens: &[u32],
    window: usize,
    precision: Precision,
    mut progress: impl FnMut(&[f32]),
) -> Result<()> {
    if window < 2 || tokens.len() < window {
        bail!("{} tokens do not fill a window of {window}", tokens.len());
    }
    let vocab_size = model.config().vocab_size;
    let mut cache = model.new_cache(window, precision)?;
    for tokens in tokens.chunks_exact(window) {
        cache.truncate(0);
        let logits = model.forward(&tokens[..window - 1], &mut cache, Logits::All)?;
        let losses: Vec<f32> = logits
            .chunks_exact(vocab_size)
            .zip(&tokens[1..])
            .map(|(logits, next)| loss(logits, *next as usize))
            .collect();
        progress(&losses);
    }
    Ok(())
}

fn loss(logits: &[f32], next: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|l| ((l - max) as f64).exp()).sum();
    (sum.ln() - (logits[next] - max) as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loss_of_a_uniform_guess() {
        assert!((loss(&[5.0; 8], 3) - 8f32.ln()).abs() < 1e-6);
    }
}
