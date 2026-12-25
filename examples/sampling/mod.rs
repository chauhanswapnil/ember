//! Choosing the next token, shared by the examples.

use ember::ops::argmax;

/// Only the most likely tokens can be sampled. Qwen recommends 20.
const TOP_K: usize = 20;

pub struct Sampler {
    /// 0 always takes the most likely token.
    pub temperature: f32,
    random: Random,
}

impl Sampler {
    pub fn new(temperature: f32, seed: u64) -> Self {
        Sampler {
            temperature,
            random: Random(seed),
        }
    }

    /// Picks a token at random, in proportion to its probability among the top ones.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        let best = argmax(logits);
        if self.temperature <= 0.0 {
            return best as u32;
        }
        let mut order: Vec<usize> = (0..logits.len()).collect();
        if order.len() > TOP_K {
            order.select_nth_unstable_by(TOP_K, |a, b| logits[*b].total_cmp(&logits[*a]));
            order.truncate(TOP_K);
        }
        let weights: Vec<f32> = order
            .iter()
            .map(|i| ((logits[*i] - logits[best]) / self.temperature).exp())
            .collect();
        let mut left = self.random.next() * weights.iter().sum::<f32>();
        for (i, weight) in order.iter().zip(&weights) {
            left -= weight;
            if left <= 0.0 {
                return *i as u32;
            }
        }
        best as u32
    }
}

/// SplitMix64, which is enough for sampling.
struct Random(u64);

impl Random {
    /// From 0 up to 1.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}
