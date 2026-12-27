//! The `ember` command-line tool.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use ember::backend::{Backend, Precision};
use ember::bench;
use ember::config;
use ember::cpu::Cpu;
use ember::error::{Error, Result};
use ember::memory::peak_memory;
use ember::model::{Logits, Model};
use ember::ops::argmax;
use ember::perplexity;
use ember::quantise::quantise;
use ember::session::{self, Replay};
use ember::tokenizer::Tokenizer;
use ember::verify::{Reference, Tolerance};

/// How far logits of a real model may be apart. How these values were chosen is
/// in `docs/correctness.md`.
fn tolerance(exact: bool, precision: Precision) -> Tolerance {
    let (reference, cache, near_tie) = match (exact, precision) {
        (true, _) => (5e-4, 0.0, 5e-4),
        (false, Precision::Full) => (5e-4, 2e-3, 5e-4),
        (false, Precision::Half) => (5e-2, 1e-1, 5e-2),
        (false, Precision::Byte) => (3.6, 3.6, 0.25),
    };
    Tolerance {
        reference,
        cache,
        near_tie,
    }
}

const USAGE: &str = "\
usage: ember generate   --model DIR --prompt TEXT [--max-tokens N]
       ember quantise   --model DIR --calibration FILE --out DIR
       ember perplexity --model DIR --text FILE [--window N] [--windows N]
                        [--losses FILE]
       ember verify     --model DIR --reference DIR | --prompts FILE
       ember bench      --model DIR [--prompt-tokens N] [--new-tokens N] [--runs N]
       ember session    --model DIR --session FILE [--turns N]
       ember profile    --model DIR --session FILE [--turns N]

DIR for --model holds a Hugging Face checkpoint: config.json,
model.safetensors, tokenizer.json and generation_config.json.

verify compares with what scripts/reference.py recorded, or runs the prompts of
a JSON file on the CPU backend and compares with that. session replays a recorded
conversation and measures every turn. profile does the same on Metal, one kernel
at a time, and lists how long each takes.

Every command also takes --threads N. All but quantise take --cache-bits, 8, 16
or 32: the default is 32 for verify and 16 for the rest. All but quantise and
profile take --backend, cpu or metal: the default is cpu.";

/// Calls a function that is generic over the backend with the one asked for.
macro_rules! on_backend {
    ($function:ident, $options:ident) => {
        match $options.optional("backend").as_deref() {
            None | Some("cpu") => $function(Cpu, $options),
            #[cfg(target_os = "macos")]
            Some("metal") => $function(ember::metal::Metal::new()?, $options),
            Some(other) => Err(Error::new(format!("there is no {other} backend here"))),
        }
    };
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    let result = Options::parse(args).and_then(|mut options| match command.as_str() {
        "generate" => on_backend!(generate, options),
        "quantise" => run_quantise(options),
        "perplexity" => on_backend!(run_perplexity, options),
        "verify" => on_backend!(verify, options),
        "bench" => on_backend!(run_bench, options),
        "session" => on_backend!(run_session, options),
        #[cfg(target_os = "macos")]
        "profile" => run_profile(options),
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
fn generate<B: Backend>(backend: B, mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let prompt = options.required("prompt")?;
    let max_tokens = options.number("max-tokens", 256)?;
    let precision = options.cache_precision(16)?;
    options.finish()?;

    let directory = Path::new(&directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let stop_tokens = config::stop_tokens(&directory.join("generation_config.json"))?;
    let model = Model::load_on(backend, directory)?;

    let prompt = tokenizer.encode(&prompt);
    let mut cache = model.new_cache(prompt.len() + max_tokens, precision)?;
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

fn run_perplexity<B: Backend>(backend: B, mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let text = options.required("text")?;
    let window = options.number("window", 1024)?;
    let windows = options.number("windows", usize::MAX)?;
    let losses_file = options.optional("losses");
    let precision = options.cache_precision(16)?;
    options.finish()?;

    let directory = Path::new(&directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let model = Model::load_on(backend, directory)?;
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

fn verify<B: Backend>(backend: B, mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let reference = options.optional("reference");
    let prompts = options.optional("prompts");
    let precision = options.cache_precision(32)?;
    options.finish()?;

    let directory = Path::new(&directory);
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
    let model = Model::load_on(backend, directory)?;
    let reference = match (reference, prompts) {
        (Some(reference), None) => {
            Reference::load(Path::new(&reference), model.config().vocab_size)?
        }
        (None, Some(prompts)) => {
            let text = read_text(&prompts)?;
            let prompts: BTreeMap<String, String> =
                serde_json::from_str(&text).map_err(|e| Error::in_file(Path::new(&prompts), e))?;
            let prompts: Vec<_> = prompts.into_iter().collect();
            let cpu = Model::load(directory)?;
            Reference::record(&cpu, &tokenizer, &prompts, 256, precision)?
        }
        _ => return Err(Error::new("verify needs either --reference or --prompts")),
    };

    let tolerance = tolerance(B::EXACT, precision);
    println!(
        "tolerance {:e}, with the cache on and off {:e}, for near-ties {:e}",
        tolerance.reference, tolerance.cache, tolerance.near_tie
    );
    let passed = reference.check(&model, &tokenizer, tolerance, precision, |report| {
        println!("{report}")
    })?;
    println!("{}", if passed { "all passed" } else { "FAILED" });
    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn run_bench<B: Backend>(backend: B, mut options: Options) -> Result<ExitCode> {
    let directory = options.required("model")?;
    let bench_options = bench::Options {
        prompt_tokens: options.number("prompt-tokens", 512)?,
        new_tokens: options.number("new-tokens", 128)?,
        runs: options.number("runs", 5)?,
        cache: options.cache_precision(16)?,
    };
    options.finish()?;

    let model = Model::load_on(backend, Path::new(&directory))?;
    println!(
        "{} prompt tokens, then {} new tokens, on {} threads",
        bench_options.prompt_tokens,
        bench_options.new_tokens,
        rayon::current_num_threads()
    );
    println!("{}", bench::run(&model, &bench_options)?);
    Ok(ExitCode::SUCCESS)
}

/// Replays a session and lists what each turn cost.
fn run_session<B: Backend>(backend: B, mut options: Options) -> Result<ExitCode> {
    let session = Session::parse(&mut options)?;
    options.finish()?;
    let model = Model::load_on(backend, &session.model)?;
    let mut replay = Replay::new(
        &model,
        &session.tokenizer,
        session.capacity,
        session.precision,
    )?;

    println!(
        "{:>4} {:>7} {:>7} {:>6} {:>6} {:>8} {:>8} {:>6} {:>8} {:>8} {:>8} {:>9}",
        "turn",
        "prompt",
        "reused",
        "share",
        "new",
        "tokenise",
        "process",
        "reply",
        "generate",
        "tokens/s",
        "context",
        "peak MB"
    );
    let mut sum = [0.0; 6];
    for (i, turn) in session.turns.iter().enumerate() {
        let prompt = replay.prompt(&turn.prompt)?;
        let reply = replay.reply(&turn.reply)?;
        let peak = peak_memory();
        println!(
            "{:>4} {:>7} {:>7} {:>5.1}% {:>6} {:>6.0}ms {:>7.2}s {:>6} {:>7.2}s {:>8.1} {:>8} {:>9.0}",
            i + 1,
            prompt.tokens,
            prompt.reused,
            prompt.reused as f64 / prompt.tokens as f64 * 100.0,
            prompt.tokens - prompt.reused,
            prompt.tokenising.as_secs_f64() * 1e3,
            prompt.processing.as_secs_f64(),
            reply.tokens,
            reply.time.as_secs_f64(),
            reply.tokens as f64 / reply.time.as_secs_f64(),
            replay.context(),
            peak.footprint.unwrap_or(peak.resident) as f64 / 1e6,
        );
        for (sum, value) in sum.iter_mut().zip([
            prompt.tokens as f64,
            prompt.reused as f64,
            prompt.tokenising.as_secs_f64(),
            prompt.processing.as_secs_f64(),
            reply.tokens as f64,
            reply.time.as_secs_f64(),
        ]) {
            *sum += value;
        }
    }
    let [prompt, reused, tokenising, processing, reply, generating] = sum;
    println!(
        "\nprompts   {prompt:.0} tokens, {reused:.0} reused ({:.1}%)",
        reused / prompt * 100.0
    );
    println!("tokenise  {tokenising:.2} s");
    println!(
        "process   {processing:.2} s, {:.1} tokens/s",
        (prompt - reused) / processing
    );
    println!(
        "generate  {generating:.2} s, {:.1} tokens/s",
        reply / generating
    );
    let peak = peak_memory();
    println!("resident  {:.0} MB at most", peak.resident as f64 / 1e6);
    if let Some(footprint) = peak.footprint {
        println!("footprint {:.0} MB at most", footprint as f64 / 1e6);
    }
    Ok(ExitCode::SUCCESS)
}

/// What `session` and `profile` need to replay a conversation.
struct Session {
    model: PathBuf,
    tokenizer: Tokenizer,
    turns: Vec<session::Turn>,
    /// Room for the longest turn.
    capacity: usize,
    precision: Precision,
}

impl Session {
    fn parse(options: &mut Options) -> Result<Self> {
        let model = PathBuf::from(options.required("model")?);
        let mut turns = session::load(Path::new(&options.required("session")?))?;
        turns.truncate(options.number("turns", usize::MAX)?);
        let tokenizer = Tokenizer::load(&model.join("tokenizer.json"))?;
        let lengths = turns
            .iter()
            .map(|turn| tokenizer.encode(&turn.prompt).len() + tokenizer.encode(&turn.reply).len());
        Ok(Session {
            capacity: lengths.max().unwrap_or(0),
            precision: options.cache_precision(16)?,
            model,
            tokenizer,
            turns,
        })
    }
}

/// Replays a session and lists the GPU time of each kernel.
#[cfg(target_os = "macos")]
fn run_profile(mut options: Options) -> Result<ExitCode> {
    let session = Session::parse(&mut options)?;
    options.finish()?;
    let model = Model::load_on(ember::metal::Metal::profiled()?, &session.model)?;
    let mut replay = Replay::new(
        &model,
        &session.tokenizer,
        session.capacity,
        session.precision,
    )?;

    let mut prompts = ember::metal::Profile::new();
    let mut replies = ember::metal::Profile::new();
    let collect = |into: &mut ember::metal::Profile| {
        for (kernel, (count, seconds)) in model.backend().take_profile() {
            let entry = into.entry(kernel).or_default();
            entry.0 += count;
            entry.1 += seconds;
        }
    };
    for turn in &session.turns {
        replay.prompt(&turn.prompt)?;
        collect(&mut prompts);
        replay.reply(&turn.reply)?;
        collect(&mut replies);
    }
    for (what, profile) in [("prompts", prompts), ("replies", replies)] {
        let total: f64 = profile.values().map(|(_, seconds)| seconds).sum();
        println!("{what}: {total:.2} s on the GPU");
        for (kernel, (count, seconds)) in profile {
            let share = seconds / total * 100.0;
            println!("  {kernel:<26} {count:>7} times {seconds:>8.3} s {share:>5.1}%");
        }
    }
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
            8 => Ok(Precision::Byte),
            16 => Ok(Precision::Half),
            32 => Ok(Precision::Full),
            other => Err(Error::new(format!(
                "--cache-bits is 8, 16 or 32, not {other}"
            ))),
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
