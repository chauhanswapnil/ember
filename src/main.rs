//! The `ember` command-line tool.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

use ember::bench;
use ember::cache::{KvCache, Precision};
use ember::config;
use ember::error::{Error, Result};
use ember::model::{Logits, Model};
use ember::ops::argmax;
use ember::perplexity;
use ember::quantise::quantise;
use ember::tokenizer::Tokenizer;
use ember::verify::Reference;

/// How far a logit of a real model may be from the reference's. How this value
/// was chosen is in `docs/correctness.md`.
const TOLERANCE: f32 = 5e-4;

const USAGE: &str = "\
usage: ember generate   --model DIR --prompt TEXT [--max-tokens N]
       ember quantise   --model DIR --calibration FILE --out DIR
       ember perplexity --model DIR --text FILE [--window N] [--windows N]
                        [--losses FILE]
       ember verify     --model DIR --reference DIR
       ember bench      --model DIR [--prompt-tokens N] [--new-tokens N] [--runs N]

DIR for --model holds a Hugging Face checkpoint: config.json,
model.safetensors, tokenizer.json and generation_config.json.

Every command also takes --threads N. All but quantise take --cache-bits, 16 or
32: the default is 32 for verify and 16 for the rest.";

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    let result = Options::parse(args).and_then(|options| match command.as_str() {
        "generate" => generate(options),
        "quantise" => run_quantise(options),
        "perplexity" => run_perplexity(options),
        "verify" => verify(options),
        "bench" => run_bench(options),
        _ => Err(Error::new(USAGE)),
    });
    match result {
        Ok(code) => code,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// Continues a prompt, always taking the most likely token.
fn generate(mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let prompt = options.required("prompt")?;
    let max_tokens = options.number("max-tokens", 256)?;
    let precision = options.cache_precision(16)?;
    options.finish()?;

    let directory = Path::new(&directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let stop_tokens = config::stop_tokens(&directory.join("generation_config.json"))?;
    let model = Model::load(directory)?;

    let prompt = tokenizer.encode(&prompt);
    let mut cache = KvCache::new(model.config(), prompt.len() + max_tokens, precision)?;
    let mut logits = model.forward(&prompt, &mut cache, Logits::Last)?;
    let mut out = io::stdout().lock();
    for _ in 0..max_tokens {
        let token = argmax(&logits) as u32;
        if stop_tokens.contains(&token) {
            break;
        }
        // The model can predict ids that the tokeniser leaves unused.
        let bytes = tokenizer.decode(token).unwrap_or_default();
        out.write_all(bytes)
            .and_then(|()| out.flush())
            .map_err(|e| Error::new(format!("cannot write output: {e}")))?;
        logits = model.forward(&[token], &mut cache, Logits::Last)?;
    }
    println!();
    Ok(ExitCode::SUCCESS)
}

/// Writes a 4-bit copy of a checkpoint.
fn run_quantise(mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let calibration = options.required("calibration")?;
    let out = options.required("out")?;
    options.finish()?;

    let directory = Path::new(&directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let calibration = tokenizer.encode(&read_text(&calibration)?);
    quantise(directory, Path::new(&out), &calibration)?;
    Ok(ExitCode::SUCCESS)
}

fn run_perplexity(mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let text = options.required("text")?;
    let window = options.number("window", 1024)?;
    let windows = options.number("windows", usize::MAX)?;
    let losses_file = options.optional("losses");
    let precision = options.cache_precision(16)?;
    options.finish()?;

    let directory = Path::new(&directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let model = Model::load(directory)?;
    let mut tokens = tokenizer.encode(&read_text(&text)?);
    tokens.truncate(window.saturating_mul(windows));

    let mut all: Vec<f32> = Vec::new();
    perplexity::losses(&model, &tokens, window, precision, |losses| {
        all.extend(losses);
        let mean = all.iter().map(|l| *l as f64).sum::<f64>() / all.len() as f64;
        println!("{:>7} predictions, perplexity {:.4}", all.len(), mean.exp());
    })?;
    if let Some(file) = losses_file {
        let bytes: Vec<u8> = all.iter().flat_map(|l| l.to_le_bytes()).collect();
        fs::write(&file, bytes).map_err(|e| Error::in_file(Path::new(&file), e))?;
    }
    Ok(ExitCode::SUCCESS)
}

fn read_text(path: &str) -> Result<String> {
    fs::read_to_string(path).map_err(|e| Error::in_file(Path::new(path), e))
}

fn verify(mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let reference = options.required("reference")?;
    let precision = options.cache_precision(32)?;
    options.finish()?;

    let directory = Path::new(&directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let model = Model::load(directory)?;
    let reference = Reference::load(Path::new(&reference))?;

    println!("logit tolerance {TOLERANCE:e}");
    let passed = reference.check(&model, &tokenizer, TOLERANCE, precision, |report| {
        println!("{report}")
    })?;
    println!("{}", if passed { "all passed" } else { "FAILED" });
    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn run_bench(mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let bench_options = bench::Options {
        prompt_tokens: options.number("prompt-tokens", 512)?,
        new_tokens: options.number("new-tokens", 128)?,
        runs: options.number("runs", 5)?,
        cache: options.cache_precision(16)?,
    };
    options.finish()?;

    let model = Model::load(Path::new(&directory))?;
    println!(
        "{} prompt tokens, then {} new tokens, on {} threads",
        bench_options.prompt_tokens,
        bench_options.new_tokens,
        rayon::current_num_threads()
    );
    println!("{}", bench::run(&model, &bench_options)?);
    Ok(ExitCode::SUCCESS)
}

/// Command-line options, all of the form `--name value`.
struct Options(HashMap<String, String>);

impl Options {
    /// Also applies `--threads`, which every command shares.
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut options = HashMap::new();
        while let Some(arg) = args.next() {
            let Some((name, value)) = arg.strip_prefix("--").zip(args.next()) else {
                return Err(Error::new(USAGE));
            };
            options.insert(name.to_owned(), value);
        }
        let mut options = Options(options);
        // Rayon reads 0 as one thread per core.
        let threads = options.number("threads", 0)?;
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .map_err(|e| Error::new(format!("cannot start threads: {e}")))?;
        Ok(options)
    }

    fn optional(&mut self, name: &str) -> Option<String> {
        self.0.remove(name)
    }

    fn cache_precision(&mut self, default: usize) -> Result<Precision> {
        match self.number("cache-bits", default)? {
            16 => Ok(Precision::Half),
            32 => Ok(Precision::Full),
            other => Err(Error::new(format!("--cache-bits is 16 or 32, not {other}"))),
        }
    }

    fn required(&mut self, name: &str) -> Result<String> {
        self.optional(name)
            .ok_or_else(|| Error::new(format!("--{name} is required\n\n{USAGE}")))
    }

    fn number(&mut self, name: &str, default: usize) -> Result<usize> {
        match self.0.remove(name) {
            None => Ok(default),
            Some(value) => value
                .parse()
                .map_err(|_| Error::new(format!("--{name} needs a whole number, not {value:?}"))),
        }
    }

    /// Call once every known option has been taken, to catch misspelt ones.
    fn finish(self) -> Result<()> {
        match self.0.keys().next() {
            None => Ok(()),
            Some(name) => Err(Error::new(format!("unknown option --{name}\n\n{USAGE}"))),
        }
    }
}
