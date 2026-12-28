//! One conversation: its text, its cache, and what each word cost.

use std::path::Path;
use std::time::Instant;

use ember::backend::{Backend, Precision};
use ember::cache::KvCache;
use ember::config;
use ember::error::{Error, Result};
use ember::memory::memory_now;
use ember::model::{Logits, Model};
use ember::ops::argmax;
use ember::tokenizer::Tokenizer;
use serde_json::{Value, json};

use crate::inside::Inside;
use crate::shared::{base64, likeliest};

/// The most tokens in a conversation. The cache of Qwen3-4B then takes 1.2 GB.
const LIMIT: usize = 8192;
/// A question must leave room for at least this many tokens of reply.
const LEAST_REPLY: usize = 64;
/// How many of the most likely tokens to show for a word.
const CANDIDATES: usize = 6;

pub struct Conversation<B: Backend> {
    model: Model<B>,
    tokenizer: Tokenizer,
    stop_tokens: Vec<u32>,
    inside: Inside,
    name: String,
    weight_bytes: u64,
    /// Tells this conversation from earlier ones, which a page may still show.
    number: usize,
    /// All of it, with the markers between messages. It only ever gets longer, so the
    /// cache always holds the start of it.
    tokens: Vec<u32>,
    cache: KvCache<B>,
    /// After the last token in the cache.
    logits: Vec<f32>,
    /// What making those took.
    seconds: f64,
    turns: Vec<Turn>,
}

/// A question and the reply to it.
struct Turn {
    question: String,
    /// Tokens that were new when the reply began.
    read: usize,
    /// Position of the reply's first token.
    start: usize,
    words: Vec<Word>,
    text: String,
    /// The start of a character whose other bytes are in later tokens.
    partial: Vec<u8>,
    ending: Option<Ending>,
}

struct Word {
    /// What the model gave it before the logits became chances.
    logit: f32,
    seconds: f64,
}

#[derive(Clone, Copy)]
enum Ending {
    Finished,
    Stopped,
    Full,
}

impl<B: Backend> Conversation<B> {
    pub fn new(
        model: Model<B>,
        directory: &Path,
        name: &str,
        weight_bytes: u64,
        number: usize,
    ) -> Result<Self> {
        let tokenizer = Tokenizer::load(&directory.join("tokenizer.json"))?;
        Ok(Conversation {
            stop_tokens: config::stop_tokens(directory, &tokenizer)?,
            tokenizer,
            inside: Inside::load(directory, model.config())?,
            name: name.to_owned(),
            weight_bytes,
            number,
            tokens: Vec::new(),
            cache: new_cache(&model)?,
            logits: Vec::new(),
            seconds: 0.0,
            turns: Vec::new(),
            model,
        })
    }

    /// Forgets everything, and gives the memory of the cache back.
    pub fn start_again(&mut self, number: usize) -> Result<()> {
        self.cache = new_cache(&self.model)?;
        self.tokens.clear();
        self.turns.clear();
        self.number = number;
        Ok(())
    }

    /// Takes in a question, ready for [`Conversation::write`].
    ///
    /// This follows Qwen3's chat template with thinking turned off, except that the
    /// empty thinking block stays in front of earlier replies, where the template
    /// removes it. That would change the past: the cache of every earlier reply would
    /// have to be made again, and would not be what those words were chosen from.
    pub fn read(&mut self, question: &str) -> Result<()> {
        let end = self.tokenizer.special_token("<|im_end|>");
        let before = match self.tokens.last() {
            None => "",
            Some(last) if Some(*last) == end => "\n",
            Some(_) => "<|im_end|>\n",
        };
        let new = self.tokenizer.encode(&format!(
            "{before}<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        ));
        let earlier = self.tokens.len();
        if earlier + new.len() + LEAST_REPLY > self.cache.limit() {
            let left = (self.cache.limit() - earlier).saturating_sub(LEAST_REPLY);
            return Err(Error::new(format!(
                "That is {} tokens, and this chat has room for {left} more. Start a new chat, or shorten it.",
                new.len()
            )));
        }
        self.tokens.extend(new);
        let read = self.tokens.len() - self.cache.len();
        if let Err(error) = self.catch_up() {
            // As if it had not been asked.
            self.tokens.truncate(earlier);
            self.cache.truncate(self.model.backend(), earlier)?;
            return Err(error);
        }
        self.turns.push(Turn {
            question: question.to_owned(),
            read,
            start: self.tokens.len(),
            words: Vec::new(),
            text: String::new(),
            partial: Vec::new(),
            ending: None,
        });
        Ok(())
    }

    /// Runs the tokens that are not in the cache yet. The last one runs alone, as it
    /// will when someone looks into the word after it, so that it rounds the same.
    fn catch_up(&mut self) -> Result<()> {
        let start = Instant::now();
        let new = &self.tokens[self.cache.len()..];
        let Some((last, earlier)) = new.split_last() else {
            return Ok(());
        };
        if !earlier.is_empty() {
            self.model.forward(earlier, &mut self.cache, Logits::None)?;
        }
        self.logits = self
            .model
            .forward(&[*last], &mut self.cache, Logits::Last)?;
        self.seconds = start.elapsed().as_secs_f64();
        Ok(())
    }

    /// Adds the most likely token to the reply and returns the text that it completes, or
    /// `None` once the reply is over.
    pub fn write(&mut self) -> Result<Option<String>> {
        if self.turns.last().is_none_or(|turn| turn.ending.is_some()) {
            return Ok(None);
        }
        self.catch_up()?;
        let token = argmax(&self.logits) as u32;
        let turn = self.turns.last_mut().expect("checked above");
        turn.words.push(Word {
            logit: self.logits[token as usize],
            seconds: self.seconds,
        });
        self.tokens.push(token);
        if self.stop_tokens.contains(&token) {
            turn.ending = Some(Ending::Finished);
            return Ok(None);
        }
        turn.partial
            .extend(self.tokenizer.decode(token).unwrap_or_default());
        let text = complete_text(&mut turn.partial);
        turn.text += &text;
        if self.tokens.len() == self.cache.limit() {
            turn.ending = Some(Ending::Full);
        }
        Ok(Some(text))
    }

    /// Ends the reply where it is.
    pub fn stop(&mut self) {
        if let Some(turn) = self.turns.last_mut() {
            turn.ending.get_or_insert(Ending::Stopped);
        }
    }

    /// The last line about a reply.
    pub fn ending(&self) -> Value {
        json!({"ending": self.turns.last().map(ending), "cost": self.cost()})
    }

    /// What the conversation takes now, and how fast the last reply was written.
    pub fn cost(&self) -> Value {
        // The first word took as long as reading the question.
        let written = self.turns.last().and_then(|turn| turn.words.get(1..));
        let written = written.filter(|words| !words.is_empty());
        let speed = written.map(|words| {
            let seconds: f64 = words.iter().map(|word| word.seconds).sum();
            words.len() as f64 / seconds
        });
        json!({
            "tokens": self.tokens.len(),
            "cacheBytes": self.cache.len() * self.cache_bytes_per_token(),
            "memory": memory_now(),
            "speed": speed,
        })
    }

    pub fn state(&self) -> Value {
        let turns = self.turns.iter().map(
            |turn| json!({"question": turn.question, "text": turn.text, "ending": ending(turn)}),
        );
        json!({
            "number": self.number,
            "model": self.name,
            "weightBytes": self.weight_bytes,
            "limit": self.cache.limit(),
            "turns": turns.collect::<Value>(),
            "cost": self.cost(),
        })
    }

    /// Everything about a reply except how its words were chosen, in the form that
    /// examples/trace.rs records.
    pub fn reply(&self, number: usize, reply: usize) -> Result<Value> {
        let turn = self.turn(number, reply)?;
        let config = self.model.config();
        let prompt = self.tokens[..turn.start].iter();
        let steps = turn.words.iter().enumerate().map(|(i, word)| {
            let token = self.tokens[turn.start + i];
            json!({
                "read": if i == 0 { turn.read } else { 1 },
                "token": token,
                "text": self.show(token),
                "seconds": word.seconds,
            })
        });
        Ok(json!({
            "model": self.name,
            "question": turn.question,
            "cacheBits": 16,
            "layers": config.layers,
            "heads": config.heads,
            "words": config.vocab_size,
            "weightBytes": self.weight_bytes,
            "cacheBytesPerToken": self.cache_bytes_per_token(),
            "prompt": prompt.map(|t| json!([t, self.show(*t)])).collect::<Value>(),
            "steps": steps.collect::<Value>(),
        }))
    }

    /// How a word was chosen, again as examples/trace.rs records it.
    pub fn word(&mut self, number: usize, reply: usize, word: usize) -> Result<Value> {
        let turn = self.turn(number, reply)?;
        let Some(Word { logit, .. }) = turn.words.get(word) else {
            return Err(Error::new("That reply has no such word."));
        };
        let (logit, chosen) = (*logit, turn.start + word);
        let (before, token) = (chosen - 1, self.tokens[chosen]);
        let seen = self
            .inside
            .look(&self.model, &mut self.cache, self.tokens[before], before)?;
        if argmax(&seen.logits) as u32 != token || seen.logits[token as usize] != logit {
            return Err(Error::new(
                "Looking at this word again gave another result than the first time.",
            ));
        }
        let last = seen.guesses.last().expect("a model has layers");
        let guesses = seen.guesses.iter().map(|chances| {
            let best = likeliest(chances, 1)[0];
            json!([self.show(best as u32), chances[best]])
        });
        let candidates = likeliest(last, CANDIDATES).into_iter();
        let candidates = candidates.map(|id| json!([self.show(id as u32), last[id]]));
        Ok(json!({
            "candidates": candidates.collect::<Value>(),
            "layers": guesses.collect::<Value>(),
            // In steps of 1/255, `[layer][head][position]`.
            "looked": base64(seen.looked.iter().map(|w| (w * 255.0).round() as u8)),
        }))
    }

    fn turn(&self, number: usize, reply: usize) -> Result<&Turn> {
        let turn = self
            .turns
            .get(reply)
            .filter(|turn| number == self.number && turn.ending.is_some());
        turn.ok_or_else(|| {
            Error::new("This reply is gone, because a new chat was started. Go back to the chat.")
        })
    }

    fn cache_bytes_per_token(&self) -> usize {
        let config = self.model.config();
        // Keys and values, of two bytes each.
        2 * 2 * config.head_dim * config.kv_heads * config.layers
    }

    fn show(&self, token: u32) -> String {
        let bytes = self.tokenizer.decode(token).unwrap_or_default();
        String::from_utf8_lossy(bytes).into_owned()
    }
}

fn new_cache<B: Backend>(model: &Model<B>) -> Result<KvCache<B>> {
    let limit = LIMIT.min(model.config().max_positions);
    model.new_cache(limit, Precision::Half)
}

fn ending(turn: &Turn) -> Option<&'static str> {
    turn.ending.map(|ending| match ending {
        Ending::Finished => "finished",
        Ending::Stopped => "stopped",
        Ending::Full => "full",
    })
}

/// Takes all whole characters from the start of `bytes`, and what can never become one as
/// a replacement character.
fn complete_text(bytes: &mut Vec<u8>) -> String {
    let mut text = String::new();
    let mut unfinished = 0;
    for chunk in bytes.utf8_chunks() {
        text += chunk.valid();
        unfinished = 0;
        if !chunk.invalid().is_empty() {
            unfinished = chunk.invalid().len();
            text.push(char::REPLACEMENT_CHARACTER);
        }
    }
    let tail = bytes.split_off(bytes.len() - unfinished);
    let may_grow = std::str::from_utf8(&tail).is_err_and(|e| e.error_len().is_none());
    bytes.clear();
    if may_grow {
        text.pop();
        *bytes = tail;
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn characters_wait_for_all_their_bytes() {
        let mut bytes = Vec::new();
        let mut texts = Vec::new();
        for part in [
            &b"a\xf0\x9f"[..],
            b"\x91",
            b"\x8db",
            b"\xffc",
            b"\xc3",
            b"d",
        ] {
            bytes.extend(part);
            texts.push(complete_text(&mut bytes));
        }
        assert_eq!(texts, ["a", "", "👍b", "\u{fffd}c", "", "\u{fffd}d"]);
        assert!(bytes.is_empty());
    }
}
