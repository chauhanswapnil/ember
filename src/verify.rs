//! Compares a model's output with a trusted reference.
//!
//! The reference is either recorded from Hugging Face Transformers, by
//! `scripts/reference.py`, or Ember's own CPU backend. Each case is a prompt with
//! its tokens, the logits at every prompt position, and a greedy continuation.

use std::fmt;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::backend::{Backend, Precision};
use crate::error::{Error, Result, bail};
use crate::model::{Logits, Model};
use crate::ops::argmax;
use crate::safetensors::SafeTensors;
use crate::tokenizer::Tokenizer;

pub struct Reference {
    cases: Vec<Case>,
}

struct Case {
    name: String,
    text: String,
    tokens: Vec<u32>,
    /// One row per prompt token, for every token id that is a multiple of
    /// `logits_every`.
    logits: Vec<f32>,
    logits_every: usize,
    greedy: Vec<Step>,
}

/// One token of the reference's greedy continuation.
struct Step {
    token: u32,
    logit: f32,
    runner_up: u32,
    runner_up_logit: f32,
}

/// The largest differences that count as a match.
#[derive(Clone, Copy)]
pub struct Tolerance {
    /// Between a logit and the reference's.
    pub reference: f32,
    /// Between logits with and without the KV cache.
    pub cache: f32,
    /// Between the reference's top two logits where the greedy output differs.
    pub near_tie: f32,
}

/// What was found for one case. Differences are the largest over all values.
pub struct Report {
    pub name: String,
    pub tolerance: Tolerance,
    pub prompt_tokens: usize,
    pub tokens_match: bool,
    pub prompt_difference: f32,
    pub greedy: Greedy,
    /// Over the reference's two best tokens at each step both sides reached.
    pub greedy_difference: f32,
    /// Between logits with and without the KV cache.
    pub cache_difference: f32,
}

pub enum Greedy {
    Identical {
        tokens: usize,
    },
    /// Ember took the runner-up where the reference's top two logits were
    /// within tolerance. What follows is not comparable.
    NearTie {
        step: usize,
        gap: f32,
    },
    Different {
        step: usize,
        gap: f32,
    },
}

impl Report {
    pub fn passed(&self) -> bool {
        self.tokens_match
            && self.prompt_difference <= self.tolerance.reference
            && self.greedy_difference <= self.tolerance.reference
            && !matches!(self.greedy, Greedy::Different { .. })
            && self.cache_difference <= self.tolerance.cache
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let verdict = if self.passed() { "pass" } else { "FAIL" };
        write!(f, "{verdict}  {:<16}", self.name)?;
        write!(f, " {:>4} prompt tokens", self.prompt_tokens)?;
        if !self.tokens_match {
            write!(f, " DO NOT MATCH")?;
        }
        write!(f, "  logits within {:.1e}", self.prompt_difference)?;
        match self.greedy {
            Greedy::Identical { tokens } => write!(f, "  greedy: {tokens} identical")?,
            Greedy::NearTie { step, gap } => {
                write!(f, "  greedy: near-tie at {step} (gap {gap:.1e})")?
            }
            Greedy::Different { step, gap } => {
                write!(f, "  greedy: DIFFERENT at {step} (gap {gap:.1e})")?
            }
        }
        write!(f, " within {:.1e}", self.greedy_difference)?;
        write!(f, "  cache on/off: ")?;
        match self.cache_difference {
            0.0 => write!(f, "equal"),
            difference => write!(f, "within {difference:.1e}"),
        }
    }
}

impl Reference {
    /// Reads what `scripts/reference.py` recorded.
    pub fn load(directory: &Path, vocab_size: usize) -> Result<Self> {
        let path = directory.join("reference.json");
        let text = fs::read_to_string(&path).map_err(|e| Error::in_file(&path, e))?;
        let mut cases = parse(&text).map_err(|e| Error::in_file(&path, e))?;
        let logits = SafeTensors::open(&directory.join("logits.safetensors"))?;
        for case in &mut cases {
            let cols = vocab_size.div_ceil(case.logits_every);
            let (_, values) = logits.f32_rows(&case.name, cols)?;
            case.logits = values.to_vec();
        }
        Ok(Reference { cases })
    }

    /// Runs `prompts`, given as names and texts, on the CPU. This path has itself
    /// been checked against Transformers.
    pub fn record(
        model: &Model,
        tokenizer: &Tokenizer,
        prompts: &[(String, String)],
        new_tokens: usize,
        precision: Precision,
    ) -> Result<Self> {
        // All of them would take 600 KB per token for a real model.
        const EVERY: usize = 8;
        let vocab_size = model.config().vocab_size;
        let mut cases = Vec::new();
        for (name, text) in prompts {
            let tokens = tokenizer.encode(text);
            let mut cache = model.new_cache(tokens.len() + new_tokens, precision)?;
            let logits = model.forward(&tokens, &mut cache, Logits::All)?;
            let mut last = logits[logits.len() - vocab_size..].to_vec();
            let mut greedy = Vec::new();
            for _ in 0..new_tokens {
                let step = Step::from_logits(&last);
                last = model.forward(&[step.token], &mut cache, Logits::Last)?;
                greedy.push(step);
            }
            cases.push(Case {
                name: name.clone(),
                text: text.clone(),
                tokens,
                logits: every(EVERY, &logits, vocab_size).copied().collect(),
                logits_every: EVERY,
                greedy,
            });
        }
        Ok(Reference { cases })
    }

    /// Checks every case, passing each report on as soon as it is ready.
    /// Returns whether all of them passed.
    pub fn check<B: Backend>(
        &self,
        model: &Model<B>,
        tokenizer: &Tokenizer,
        tolerance: Tolerance,
        precision: Precision,
        mut report: impl FnMut(&Report),
    ) -> Result<bool> {
        let mut passed = !self.cases.is_empty();
        for case in &self.cases {
            let result = self.check_case(case, model, tokenizer, tolerance, precision)?;
            passed &= result.passed();
            report(&result);
        }
        Ok(passed)
    }

    fn check_case<B: Backend>(
        &self,
        case: &Case,
        model: &Model<B>,
        tokenizer: &Tokenizer,
        tolerance: Tolerance,
        precision: Precision,
    ) -> Result<Report> {
        let vocab_size = model.config().vocab_size;
        let prompt = &case.tokens;
        let mut cache = model.new_cache(prompt.len() + case.greedy.len(), precision)?;

        let actual = model.forward(prompt, &mut cache, Logits::All)?;
        let kept = every(case.logits_every, &actual, vocab_size);
        if kept.clone().count() != case.logits.len() {
            bail!(
                "{}: the reference has the wrong number of logits",
                case.name
            );
        }
        let prompt_difference = largest_difference(kept.zip(&case.logits));

        // With the cache on: one new token at a time.
        let mut greedy = Greedy::Identical {
            tokens: case.greedy.len(),
        };
        let mut greedy_difference = 0.0f32;
        let mut sequence = prompt.clone();
        let mut step_logits = vec![actual[actual.len() - vocab_size..].to_vec()];
        for (i, step) in case.greedy.iter().enumerate() {
            let logits = &step_logits[i];
            greedy_difference = greedy_difference.max(largest_difference(
                [step.token, step.runner_up]
                    .iter()
                    .map(|token| &logits[*token as usize])
                    .zip([&step.logit, &step.runner_up_logit]),
            ));
            let token = argmax(logits) as u32;
            if token != step.token {
                let gap = step.logit - step.runner_up_logit;
                greedy = if token == step.runner_up && gap <= tolerance.near_tie {
                    Greedy::NearTie { step: i, gap }
                } else {
                    Greedy::Different { step: i, gap }
                };
                break;
            }
            if i + 1 < case.greedy.len() {
                sequence.push(token);
                step_logits.push(model.forward(&[token], &mut cache, Logits::Last)?);
            }
        }

        // With the cache off: the whole sequence in one pass. No token sees
        // later ones, so this gives the logits for every step at once.
        cache.truncate(model.backend(), 0)?;
        let uncached =
            model.forward_in_batches(&sequence, sequence.len(), &mut cache, Logits::All)?;
        let first_step = (prompt.len() - 1) * vocab_size;
        let cached = step_logits.iter().flatten();
        let cache_difference = largest_difference(uncached[..actual.len()].iter().zip(&actual))
            .max(largest_difference(
                uncached[first_step..].iter().zip(cached),
            ));

        Ok(Report {
            name: case.name.clone(),
            tolerance,
            prompt_tokens: prompt.len(),
            tokens_match: tokenizer.encode(&case.text) == *prompt,
            prompt_difference,
            greedy,
            greedy_difference,
            cache_difference,
        })
    }
}

impl Step {
    fn from_logits(logits: &[f32]) -> Self {
        let token = argmax(logits);
        let others = logits.iter().enumerate().filter(|(i, _)| *i != token);
        let (runner_up, runner_up_logit) = others
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .expect("a vocabulary has more than one token");
        Step {
            token: token as u32,
            logit: logits[token],
            runner_up: runner_up as u32,
            runner_up_logit: *runner_up_logit,
        }
    }
}

/// The logits of every `step`th token id, in each row.
fn every(step: usize, logits: &[f32], vocab_size: usize) -> impl Iterator<Item = &f32> + Clone {
    logits
        .chunks(vocab_size)
        .flat_map(move |row| row.iter().step_by(step))
}

/// NaN counts as an infinite difference, so that it can never pass.
fn largest_difference<'a>(pairs: impl Iterator<Item = (&'a f32, &'a f32)>) -> f32 {
    pairs
        .map(|(a, b)| (a - b).abs())
        .map(|d| if d.is_nan() { f32::INFINITY } else { d })
        .fold(0.0, f32::max)
}

/// The cases, with their logits still to be read.
fn parse(text: &str) -> Result<Vec<Case>> {
    let json: Value =
        serde_json::from_str(text).map_err(|e| Error::new(format!("not valid JSON: {e}")))?;
    let Some(logits_every @ 1..) = json["logits_every"].as_u64() else {
        bail!("logits_every is {}", json["logits_every"]);
    };
    let Some(cases) = json["cases"].as_array() else {
        bail!("cases are missing");
    };
    cases
        .iter()
        .map(|case| {
            parse_case(case, logits_every as usize).ok_or_else(|| Error::new("malformed case"))
        })
        .collect()
}

fn parse_case(case: &Value, logits_every: usize) -> Option<Case> {
    let token = |value: &Value| u32::try_from(value.as_u64()?).ok();
    let logit = |value: &Value| Some(value.as_f64()? as f32);
    Some(Case {
        name: case["name"].as_str()?.to_owned(),
        text: case["text"].as_str()?.to_owned(),
        tokens: case["tokens"]
            .as_array()?
            .iter()
            .map(token)
            .collect::<Option<_>>()?,
        logits: Vec::new(),
        logits_every,
        greedy: case["greedy"]
            .as_array()?
            .iter()
            .map(|step| {
                Some(Step {
                    token: token(&step[0])?,
                    logit: logit(&step[1])?,
                    runner_up: token(&step[2])?,
                    runner_up_logit: logit(&step[3])?,
                })
            })
            .collect::<Option<_>>()?,
    })
}
