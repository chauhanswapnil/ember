//! Measures speed and peak memory.

use std::fmt;
use std::time::{Duration, Instant};

use crate::backend::{Backend, Precision};
use crate::error::{Result, bail};
use crate::memory::{PeakMemory, peak_memory};
use crate::model::{Logits, Model};
use crate::ops::argmax;

pub struct Options {
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    pub runs: usize,
    pub cache: Precision,
}

pub struct Measurements {
    /// Tokens per second, one entry per run.
    pub prompt: Vec<f64>,
    pub generation: Vec<f64>,
    /// Of the whole process, so run nothing else in it first.
    pub peak: PeakMemory,
}

/// Processes a prompt, then generates after it. The first pass is a warm-up
/// that is not counted, because it also reads the weights from disk.
pub fn run<B: Backend>(model: &Model<B>, options: &Options) -> Result<Measurements> {
    let Options {
        prompt_tokens,
        new_tokens,
        runs,
        cache: precision,
    } = *options;
    if prompt_tokens == 0 || new_tokens == 0 || runs == 0 {
        bail!("prompt tokens, new tokens and runs must all be at least 1");
    }
    let prompt = arbitrary_tokens(prompt_tokens, model.config().vocab_size);
    let mut cache = model.new_cache(prompt_tokens + new_tokens, precision)?;
    let mut prompt_speeds = Vec::new();
    let mut generation_speeds = Vec::new();
    for run in 0..=runs {
        cache.truncate(model.backend(), 0)?;
        let start = Instant::now();
        let mut logits = model.forward(&prompt, &mut cache, Logits::Last)?;
        let prompt_time = start.elapsed();

        let start = Instant::now();
        for _ in 0..new_tokens {
            let token = argmax(&logits) as u32;
            logits = model.forward(&[token], &mut cache, Logits::Last)?;
        }
        let generation_time = start.elapsed();

        if run > 0 {
            prompt_speeds.push(speed(prompt_tokens, prompt_time));
            generation_speeds.push(speed(new_tokens, generation_time));
        }
    }
    Ok(Measurements {
        prompt: prompt_speeds,
        generation: generation_speeds,
        peak: peak_memory(),
    })
}

fn speed(tokens: usize, time: Duration) -> f64 {
    tokens as f64 / time.as_secs_f64()
}

/// The amount of work does not depend on which tokens are used, so a fixed
/// scatter over the vocabulary avoids needing a text.
fn arbitrary_tokens(count: usize, vocab_size: usize) -> Vec<u32> {
    (0..count).map(|i| (i * 7919 % vocab_size) as u32).collect()
}

impl fmt::Display for Measurements {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (what, speeds) in [("prompt", &self.prompt), ("generation", &self.generation)] {
            let mut sorted = speeds.clone();
            sorted.sort_by(f64::total_cmp);
            writeln!(
                f,
                "{what:<16} {:>8.1} tokens/s  (median of {}, range {:.1} to {:.1})",
                sorted[sorted.len() / 2],
                sorted.len(),
                sorted[0],
                sorted[sorted.len() - 1],
            )?;
        }
        write!(
            f,
            "peak resident    {:>8.0} MB",
            self.peak.resident as f64 / 1e6
        )?;
        if let Some(footprint) = self.peak.footprint {
            write!(f, "\npeak footprint   {:>8.0} MB", footprint as f64 / 1e6)?;
        }
        Ok(())
    }
}
