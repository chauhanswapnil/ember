//! Replays a recorded conversation, to measure what each turn costs.
//!
//! The recording holds the assistant's replies too. The model still computes
//! logits for every token of a reply, but the recorded token follows whatever it
//! would have chosen, so every run does the same work.

use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::backend::{Backend, Precision};
use crate::cache::KvCache;
use crate::error::{Error, Result, bail};
use crate::model::{Logits, Model};
use crate::ops::argmax;
use crate::tokenizer::Tokenizer;

/// One request to the model.
pub struct Turn {
    /// The whole conversation so far, as the model reads it.
    pub prompt: String,
    pub reply: String,
}

/// Reads what `scripts/make_session.py` wrote.
pub fn load(path: &Path) -> Result<Vec<Turn>> {
    let text = fs::read_to_string(path).map_err(|e| Error::in_file(path, e))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| Error::in_file(path, e))?;
    parse(&json).ok_or_else(|| Error::in_file(path, "not a recorded session"))
}

/// Each prompt is stored as the number of bytes it shares with the previous
/// prompt and reply, and the text after them.
fn parse(json: &Value) -> Option<Vec<Turn>> {
    let mut turns = Vec::new();
    let mut before = String::new();
    for turn in json["turns"].as_array()? {
        let keep = usize::try_from(turn["keep"].as_u64()?).ok()?;
        let prompt = format!("{}{}", before.get(..keep)?, turn["prompt"].as_str()?);
        let reply = turn["reply"].as_str()?.to_owned();
        before = format!("{prompt}{reply}");
        turns.push(Turn { prompt, reply });
    }
    Some(turns)
}

/// A conversation in progress. The cache holds the tokens of the last prompt and
/// reply, so the next prompt only has to be processed from where it differs.
pub struct Replay<'a, B: Backend> {
    model: &'a Model<B>,
    tokenizer: &'a Tokenizer,
    cache: KvCache<B>,
    /// What the cache holds.
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

pub struct PromptStats {
    pub tokens: usize,
    /// How many of them were in the cache already.
    pub reused: usize,
    pub tokenising: Duration,
    pub processing: Duration,
}

pub struct ReplyStats {
    pub tokens: usize,
    pub time: Duration,
    /// Tokens that the model would have chosen as well.
    pub predicted: usize,
}

impl<'a, B: Backend> Replay<'a, B> {
    pub fn new(
        model: &'a Model<B>,
        tokenizer: &'a Tokenizer,
        capacity: usize,
        precision: Precision,
    ) -> Result<Self> {
        Ok(Replay {
            model,
            tokenizer,
            cache: model.new_cache(capacity, precision)?,
            tokens: Vec::new(),
            logits: Vec::new(),
        })
    }

    pub fn prompt(&mut self, text: &str) -> Result<PromptStats> {
        let start = Instant::now();
        let prompt = self.tokenizer.encode(text);
        let tokenising = start.elapsed();

        let start = Instant::now();
        let same = self.tokens.iter().zip(&prompt).take_while(|(a, b)| a == b);
        // The last token has to run again if all are there: its logits are needed.
        let same = same.count().min(prompt.len().saturating_sub(1));
        // After a failure the cache can hold less than this counts on.
        let reused = self.cache.truncate(self.model.backend(), same)?;
        // If the model fails, the next prompt must not count on what is gone.
        self.tokens.truncate(reused);
        self.logits = self.model.read_prompt(&prompt[reused..], &mut self.cache)?;
        self.tokens = prompt;
        Ok(PromptStats {
            tokens: self.tokens.len(),
            reused,
            tokenising,
            processing: start.elapsed(),
        })
    }

    /// Runs a reply one token at a time, as if the model were writing it.
    pub fn reply(&mut self, text: &str) -> Result<ReplyStats> {
        if self.logits.is_empty() {
            bail!("a reply needs a prompt before it");
        }
        let reply = self.tokenizer.encode(text);
        let start = Instant::now();
        let mut predicted = 0;
        for token in &reply {
            predicted += usize::from(argmax(&self.logits) as u32 == *token);
            self.logits = self
                .model
                .forward(&[*token], &mut self.cache, Logits::Last)?;
            self.tokens.push(*token);
        }
        Ok(ReplyStats {
            tokens: reply.len(),
            time: start.elapsed(),
            predicted,
        })
    }

    /// Adds a recorded reply to the cache in one go. Leaves the cache as [`Replay::reply`]
    /// does, but says nothing about how long writing it takes.
    pub fn append(&mut self, text: &str) -> Result<()> {
        let tokens = self.tokenizer.encode(text);
        self.logits = self.model.forward(&tokens, &mut self.cache, Logits::Last)?;
        self.tokens.extend(tokens);
        Ok(())
    }

    /// Lets the model write after the last prompt, always taking the most likely token,
    /// until one of `stop` or until there are `limit` tokens.
    pub fn write(&mut self, limit: usize, stop: &[u32]) -> Result<Vec<u8>> {
        let mut text = Vec::new();
        for _ in 0..limit {
            let token = argmax(&self.logits) as u32;
            if stop.contains(&token) {
                break;
            }
            text.extend(self.tokenizer.decode(token).unwrap_or_default());
            self.logits = self
                .model
                .forward(&[token], &mut self.cache, Logits::Last)?;
            self.tokens.push(token);
        }
        Ok(text)
    }

    /// What the model predicts next, after the last prompt or reply.
    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Positions of the cache in use.
    pub fn context(&self) -> usize {
        self.cache.len()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn prompts_are_put_back_together() {
        let turns = parse(&json!({"turns": [
            {"keep": 0, "prompt": "één", "reply": "two"},
            {"keep": 6, "prompt": "ree", "reply": "four"},
        ]}))
        .unwrap();
        assert_eq!((&*turns[0].prompt, &*turns[0].reply), ("één", "two"));
        assert_eq!((&*turns[1].prompt, &*turns[1].reply), ("ééntree", "four"));

        let inside_a_letter = json!({"turns": [
            {"keep": 0, "prompt": "é", "reply": ""},
            {"keep": 1, "prompt": "", "reply": ""},
        ]});
        assert!(parse(&inside_a_letter).is_none());
    }
}
