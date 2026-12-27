//! Measures how well a model predicts a text.

use rayon::prelude::*;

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
        cache.truncate(model.backend(), 0)?;
        let mut losses = Vec::with_capacity(window - 1);
        // One batch at a time, because the logits of a long window would take tens
        // of gigabytes.
        for start in (0..window - 1).step_by(B::BATCH) {
            let end = (start + B::BATCH).min(window - 1);
            let logits = model.forward(&tokens[start..end], &mut cache, Logits::All)?;
            let next = &tokens[start + 1..=end];
            let rows = logits.par_chunks_exact(vocab_size).zip(next);
            losses.par_extend(rows.map(|(logits, next)| loss(logits, *next as usize)));
        }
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
