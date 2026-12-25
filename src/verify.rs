//! Compares Ember with output recorded from a trusted reference.
//!
//! `scripts/reference.py` records it with Hugging Face Transformers. Each case
//! is a prompt with its tokens, the logits at every prompt position, and a
//! greedy continuation.

use std::fmt;
use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::cache::{KvCache, Precision};
use crate::error::{Error, Result, bail};
use crate::model::{Logits, Model};
use crate::ops::argmax;
use crate::safetensors::SafeTensors;
use crate::tokenizer::Tokenizer;

pub struct Reference {
    cases: Vec<Case>,
    logits: SafeTensors,
    /// Prompt logits were kept for every token id that is a multiple of this.
    logits_every: usize,
}

struct Case {
    name: String,
    text: String,
    tokens: Vec<u32>,
    greedy: Vec<Step>,
}

/// One token of the reference's greedy continuation.
struct Step {
    token: u32,
    logit: f32,
    runner_up: u32,
    runner_up_logit: f32,
}

/// What was found for one case. Differences are the largest over all values.
pub struct Report {
    pub name: String,
    /// Largest difference from the reference that counts as a match.
    pub tolerance: f32,
    pub prompt_tokens: usize,
    pub tokens_match: bool,
    pub prompt_difference: f32,
    pub greedy: Greedy,
    /// Over the reference's two best tokens at each step both sides reached.
    pub greedy_difference: f32,
    /// Whether logits with and without the KV cache are equal bit for bit.
    pub cache_agrees: bool,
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
            && self.prompt_difference <= self.tolerance
            && self.greedy_difference <= self.tolerance
            && !matches!(self.greedy, Greedy::Different { .. })
            && self.cache_agrees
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
        let agrees = if self.cache_agrees {
            "equal"
        } else {
            "DIFFERENT"
        };
        write!(f, "  cache on/off: {agrees}")
    }
}

impl Reference {
    pub fn load(directory: &Path) -> Result<Self> {
        let path = directory.join("reference.json");
        let text = fs::read_to_string(&path).map_err(|e| Error::in_file(&path, e))?;
        let (cases, logits_every) = parse(&text).map_err(|e| Error::in_file(&path, e))?;
        Ok(Reference {
            cases,
            logits_every,
            logits: SafeTensors::open(&directory.join("logits.safetensors"))?,
        })
    }

    /// Checks every case, passing each report on as soon as it is ready.
    /// Returns whether all of them passed.
    pub fn check(
        &self,
        model: &Model,
        tokenizer: &Tokenizer,
        tolerance: f32,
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

    fn check_case(
        &self,
        case: &Case,
        model: &Model,
        tokenizer: &Tokenizer,
        tolerance: f32,
        precision: Precision,
    ) -> Result<Report> {
        let vocab_size = model.config().vocab_size;
        let prompt = &case.tokens;
        let mut cache = KvCache::new(model.config(), prompt.len() + case.greedy.len(), precision)?;

        let (rows, expected) = self
            .logits
            .f32_rows(&case.name, vocab_size.div_ceil(self.logits_every))?;
        if rows != prompt.len() {
            bail!(
                "{}: {rows} rows of logits for {} tokens",
                case.name,
                prompt.len()
            );
        }
        let actual = model.forward(prompt, &mut cache, Logits::All)?;
        let kept = actual
            .chunks(vocab_size)
            .flat_map(|row| row.iter().step_by(self.logits_every));
        let prompt_difference = largest_difference(kept.zip(expected));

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
                greedy = if token == step.runner_up && gap <= tolerance {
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
        cache.truncate(0);
        let uncached =
            model.forward_in_batches(&sequence, sequence.len(), &mut cache, Logits::All)?;
        let first_step = (prompt.len() - 1) * vocab_size;
        let cache_agrees = uncached[..actual.len()] == actual
            && uncached[first_step..].chunks(vocab_size).eq(&step_logits);

        Ok(Report {
            name: case.name.clone(),
            tolerance,
            prompt_tokens: prompt.len(),
            tokens_match: tokenizer.encode(&case.text) == *prompt,
            prompt_difference,
            greedy,
            greedy_difference,
            cache_agrees,
        })
    }
}

/// NaN counts as an infinite difference, so that it can never pass.
fn largest_difference<'a>(pairs: impl Iterator<Item = (&'a f32, &'a f32)>) -> f32 {
    pairs
        .map(|(a, b)| (a - b).abs())
        .map(|d| if d.is_nan() { f32::INFINITY } else { d })
        .fold(0.0, f32::max)
}

/// The cases, and the spacing of the token ids whose logits were kept.
fn parse(text: &str) -> Result<(Vec<Case>, usize)> {
    let json: Value =
        serde_json::from_str(text).map_err(|e| Error::new(format!("not valid JSON: {e}")))?;
    let Some(logits_every @ 1..) = json["logits_every"].as_u64() else {
        bail!("logits_every is {}", json["logits_every"]);
    };
    let Some(cases) = json["cases"].as_array() else {
        bail!("cases are missing");
    };
    let cases = cases
        .iter()
        .map(|case| parse_case(case).ok_or_else(|| Error::new("malformed case")))
        .collect::<Result<_>>()?;
    Ok((cases, logits_every as usize))
}

fn parse_case(case: &Value) -> Option<Case> {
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
