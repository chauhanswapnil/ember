//! A solution to the prompt lookup exercise in flight/README.md.
//!
//! cargo run --release --example solution-lookup -- cpu models/Qwen3-0.6B-4bit

use std::path::Path;
use std::time::Instant;

use ember::backend::{Backend, Precision};
use ember::cpu::Cpu;
use ember::error::{Error, Result};
use ember::model::{Logits, Model};
use ember::ops::argmax;
use ember::tokenizer::Tokenizer;

/// How many tokens have to match before we trust what followed them last time.
const MATCH: usize = 3;
/// How many tokens to guess at a time.
const GUESS: usize = 8;
const NEW_TOKENS: usize = 200;

/// The reply repeats most of the prompt, which is where guessing pays off.
const PROMPT: &str = "<|im_start|>user
Rename the variable `counts` to `totals` and print the whole function again:

fn word_counts(text: &str) -> HashMap<&str, usize> {
    let mut counts = HashMap::new();
    for word in text.split_whitespace() {
        let count = counts.entry(word).or_insert(0);
        *count += 1;
    }
    counts
}<|im_end|>
<|im_start|>assistant
<think>

</think>

";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["cpu", directory] => compare(Cpu, Path::new(directory)),
        #[cfg(target_os = "macos")]
        ["metal", directory] => compare(ember::metal::Metal::new()?, Path::new(directory)),
        _ => Err(Error::new("usage: solution-lookup cpu|metal MODEL_DIR")),
    }
}

fn compare<B: Backend>(backend: B, directory: &Path) -> Result<()> {
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let model = Model::load_on(backend, directory)?;
    let prompt = tokenizer.encode(PROMPT);
    // The first run also reads the weights from disk, so it does not count.
    generate(&model, &prompt, 0)?;
    let (plain, plain_passes, plain_time) = generate(&model, &prompt, 0)?;
    let (guessed, passes, time) = generate(&model, &prompt, GUESS)?;

    let text: Vec<u8> = guessed
        .iter()
        .flat_map(|token| tokenizer.decode(*token).unwrap_or_default())
        .copied()
        .collect();
    println!("{}\n", String::from_utf8_lossy(&text));
    println!("one at a time {plain_passes:>4} passes  {plain_time:.2} s");
    println!("with guesses  {passes:>4} passes  {time:.2} s");
    println!("same output   {}", plain == guessed);
    Ok(())
}

/// Greedy generation. Returns the tokens, the forward passes after the prompt and
/// their time in seconds.
fn generate<B: Backend>(
    model: &Model<B>,
    prompt: &[u32],
    guess: usize,
) -> Result<(Vec<u32>, usize, f64)> {
    let vocab_size = model.config().vocab_size;
    let mut cache = model.new_cache(prompt.len() + NEW_TOKENS + guess, Precision::Half)?;
    let logits = model.forward(prompt, &mut cache, Logits::Last)?;
    let mut tokens = prompt.to_vec();
    // Always the last token that we are sure of, and not in the cache yet.
    tokens.push(argmax(&logits) as u32);

    let start = Instant::now();
    let mut passes = 0;
    while tokens.len() < prompt.len() + NEW_TOKENS {
        let certain = tokens.len();
        let mut batch = vec![tokens[certain - 1]];
        batch.extend(lookup(&tokens, guess));
        let logits = model.forward(&batch, &mut cache, Logits::All)?;
        passes += 1;

        for (i, row) in logits.chunks_exact(vocab_size).enumerate() {
            let best = argmax(row) as u32;
            tokens.push(best);
            // Row i + 1 is only valid if the token it was given is this one.
            if batch.get(i + 1) != Some(&best) {
                break;
            }
        }
        // Forget the wrong guesses: everything is cached but the newest token.
        cache.truncate(tokens.len() - 1);
    }
    tokens.truncate(prompt.len() + NEW_TOKENS);
    Ok((
        tokens.split_off(prompt.len()),
        passes,
        start.elapsed().as_secs_f64(),
    ))
}

/// Up to `count` tokens that followed the last place where the newest tokens
/// already occurred.
fn lookup(tokens: &[u32], count: usize) -> &[u32] {
    let Some(newest) = tokens.len().checked_sub(MATCH) else {
        return &[];
    };
    let found = tokens[..tokens.len() - 1]
        .windows(MATCH)
        .rposition(|window| *window == tokens[newest..]);
    match found {
        Some(at) => {
            let from = at + MATCH;
            &tokens[from..(from + count).min(tokens.len())]
        }
        None => &[],
    }
}
