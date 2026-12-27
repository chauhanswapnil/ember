//! The byte-level BPE tokeniser that Qwen models use, read from a Hugging Face
//! `tokenizer.json`.
//!
//! Text goes through four stages: special tokens are cut out, the rest is
//! normalised to NFC, split into word-like pieces, and each piece is merged
//! from single bytes into tokens.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use serde_json::Value;
use unicode_normalization::{UnicodeNormalization, is_nfc};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

use crate::error::{Error, Result, bail};

/// The split patterns that [`piece_len`] implements by hand. A tokeniser with any
/// other pattern is refused.
///
/// Qwen3.5's differs from Qwen3's in that a mark, such as a combining accent or an
/// Indic vowel sign, counts as a letter.
const PATTERN_WITH_MARKS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    /// The bytes of every token, in id order.
    bytes: Vec<u8>,
    /// Where each token starts in `bytes`, plus the end of the last one.
    starts: Vec<u32>,
    byte_tokens: [u32; 256],
    /// `(left, right)` to `(rank, merged)`. Lower ranks merge first.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Tokens matched in the text as written, such as `<|im_start|>`.
    special: Vec<(String, u32)>,
    /// Whether the split pattern is [`PATTERN_WITH_MARKS`].
    marks_are_letters: bool,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).map_err(|e| Error::in_file(path, e))?;
        Self::parse(&text).map_err(|e| Error::in_file(path, e))
    }

    fn parse(text: &str) -> Result<Self> {
        let json: Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("not valid JSON: {e}")))?;
        check_supported(&json)?;

        let model = &json["model"];
        let Some(vocab) = model["vocab"].as_object() else {
            bail!("model.vocab is missing");
        };
        let char_bytes = char_to_byte();
        let mut tokens: HashMap<u32, Vec<u8>> = HashMap::with_capacity(vocab.len());
        let mut ids: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
        for (token, id) in vocab {
            let id = token_id(id)?;
            let bytes = token.chars().map(|c| char_bytes.get(&c).copied());
            let Some(bytes) = bytes.collect() else {
                bail!("token {token:?} is not in the byte-level alphabet");
            };
            if tokens.insert(id, bytes).is_some() {
                bail!("two tokens have id {id}");
            }
            ids.insert(token, id);
        }

        let mut byte_tokens = [0; 256];
        for (c, byte) in &char_bytes {
            let Some(id) = ids.get(c.encode_utf8(&mut [0; 4]) as &str) else {
                bail!("there is no token for byte {byte}");
            };
            byte_tokens[*byte as usize] = *id;
        }

        let mut merges = HashMap::new();
        for (rank, merge) in list(&model["merges"], "model.merges")?.iter().enumerate() {
            // Written as "a b" by older versions of the library, ["a", "b"] by newer.
            let pair = match merge {
                Value::String(pair) => pair.split_once(' '),
                pair => pair[0].as_str().zip(pair[1].as_str()),
            };
            let ids = pair.and_then(|(left, right)| {
                let merged = ids.get(format!("{left}{right}").as_str())?;
                Some(((*ids.get(left)?, *ids.get(right)?), *merged))
            });
            let Some((pair, merged)) = ids else {
                bail!("merge {merge} uses tokens that are not in the vocabulary");
            };
            merges.insert(pair, (rank as u32, merged));
        }

        let mut special = Vec::new();
        for token in list(&json["added_tokens"], "added_tokens")? {
            for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
                if token[flag] != false {
                    bail!("added token {token} sets {flag}, which is not supported");
                }
            }
            let id = token_id(&token["id"])?;
            let content = match token["content"].as_str() {
                Some(content) if !content.is_empty() => content.to_owned(),
                _ => bail!("added token {id} has no content"),
            };
            tokens.insert(id, content.clone().into_bytes());
            special.push((content, id));
        }
        // Where one special token is a prefix of another, the longer one wins.
        special.sort_by_key(|(content, _)| Reverse(content.len()));

        let mut bytes = Vec::new();
        let mut starts = vec![0];
        for id in 0..tokens.len() as u32 {
            let Some(token) = tokens.get(&id) else {
                bail!("token ids are not consecutive: {id} is missing");
            };
            bytes.extend(token);
            starts.push(bytes.len() as u32);
        }
        Ok(Tokenizer {
            bytes,
            starts,
            byte_tokens,
            merges,
            special,
            marks_are_letters: json
                .pointer("/pre_tokenizer/pretokenizers/0/pattern/Regex")
                .is_some_and(|pattern| pattern == PATTERN_WITH_MARKS),
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut start = 0;
        let mut at = 0;
        while at < text.len() {
            let rest = &text.as_bytes()[at..];
            let found = self
                .special
                .iter()
                .find(|(content, _)| rest.starts_with(content.as_bytes()));
            match found {
                Some((content, id)) => {
                    self.encode_plain(&text[start..at], &mut out);
                    out.push(*id);
                    at += content.len();
                    start = at;
                }
                None => at += 1,
            }
        }
        self.encode_plain(&text[start..], &mut out);
        out
    }

    /// The bytes of a token, or `None` if the id is unknown. A token can hold
    /// part of a character, so join tokens before reading them as UTF-8.
    pub fn decode(&self, token: u32) -> Option<&[u8]> {
        let token = token as usize;
        let (start, end) = (self.starts.get(token)?, self.starts.get(token + 1)?);
        Some(&self.bytes[*start as usize..*end as usize])
    }

    /// The id of a special token, such as `<|im_end|>`.
    pub fn special_token(&self, text: &str) -> Option<u32> {
        let found = self.special.iter().find(|(content, _)| content == text);
        found.map(|(_, id)| *id)
    }

    /// Encodes text that has no special tokens in it.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let normalised: String;
        let mut text = text;
        if !is_nfc(text) {
            normalised = text.nfc().collect();
            text = &normalised;
        }
        while !text.is_empty() {
            let (piece, rest) = text.split_at(piece_len(text, self.marks_are_letters));
            self.merge(piece.as_bytes(), out);
            text = rest;
        }
    }

    /// Joins the bytes of a piece into tokens, always taking the pair with the
    /// lowest rank and, among equals, the leftmost.
    fn merge(&self, piece: &[u8], out: &mut Vec<u32>) {
        /// A linked list in a vector: merging extends the left symbol over the
        /// right one, which is then marked as gone.
        struct Symbol {
            token: u32,
            previous: Option<usize>,
            next: Option<usize>,
            gone: bool,
        }

        let mut symbols: Vec<Symbol> = piece
            .iter()
            .enumerate()
            .map(|(i, byte)| Symbol {
                token: self.byte_tokens[*byte as usize],
                previous: i.checked_sub(1),
                next: Some(i + 1).filter(|next| *next < piece.len()),
                gone: false,
            })
            .collect();

        let mut queue = BinaryHeap::new();
        let candidate = |symbols: &[Symbol], left: usize| {
            let right = symbols[left].next?;
            let pair = (symbols[left].token, symbols[right].token);
            let (rank, merged) = *self.merges.get(&pair)?;
            Some(Reverse((rank, left, merged)))
        };
        queue.extend((0..symbols.len()).filter_map(|left| candidate(&symbols, left)));

        while let Some(entry) = queue.pop() {
            let Reverse((_, left, merged)) = entry;
            // Earlier merges may have changed this pair since it was queued.
            if symbols[left].gone || candidate(&symbols, left) != Some(entry) {
                continue;
            }
            let Some(right) = symbols[left].next else {
                continue;
            };
            let next = symbols[right].next;
            symbols[right].gone = true;
            symbols[left].token = merged;
            symbols[left].next = next;
            if let Some(next) = next {
                symbols[next].previous = Some(left);
            }
            queue.extend(candidate(&symbols, left));
            if let Some(previous) = symbols[left].previous {
                queue.extend(candidate(&symbols, previous));
            }
        }
        out.extend(symbols.iter().filter(|s| !s.gone).map(|s| s.token));
    }
}

/// Fails if the file asks for any processing that Ember does not do.
fn check_supported(json: &Value) -> Result<()> {
    let expect = |path: &str, supported: &[Value]| {
        let value = json.pointer(path).unwrap_or(&Value::Null);
        if !supported.contains(value) {
            bail!("{path} is {value}, which is not supported");
        }
        Ok(())
    };
    let none = || [Value::Null, "".into(), false.into()];
    expect("/normalizer/type", &["NFC".into()])?;
    expect("/pre_tokenizer/type", &["Sequence".into()])?;
    expect(
        "/pre_tokenizer/pretokenizers/0/pattern/Regex",
        &[PATTERN.into(), PATTERN_WITH_MARKS.into()],
    )?;
    expect(
        "/pre_tokenizer/pretokenizers/0/behavior",
        &["Isolated".into()],
    )?;
    expect("/pre_tokenizer/pretokenizers/0/invert", &[false.into()])?;
    expect("/pre_tokenizer/pretokenizers/1/type", &["ByteLevel".into()])?;
    expect(
        "/pre_tokenizer/pretokenizers/1/add_prefix_space",
        &[false.into()],
    )?;
    expect("/pre_tokenizer/pretokenizers/1/use_regex", &[false.into()])?;
    expect("/pre_tokenizer/pretokenizers/2", &none())?;
    expect("/model/type", &["BPE".into()])?;
    expect("/model/dropout", &none())?;
    expect("/model/continuing_subword_prefix", &none())?;
    expect("/model/end_of_word_suffix", &none())?;
    expect("/model/byte_fallback", &none())?;
    expect("/model/ignore_merges", &none())
}

fn list<'a>(value: &'a Value, name: &str) -> Result<&'a [Value]> {
    match value.as_array() {
        Some(list) => Ok(list),
        None => bail!("{name} is missing"),
    }
}

fn token_id(value: &Value) -> Result<u32> {
    match value.as_u64().and_then(|id| u32::try_from(id).ok()) {
        Some(id) => Ok(id),
        None => bail!("{value} is not a token id"),
    }
}

/// `tokenizer.json` stores bytes as printable characters: printable Latin-1
/// stands for itself, and the other bytes are numbered from U+0100.
fn char_to_byte() -> HashMap<char, u8> {
    let mut next = 0x100;
    (0..=255u8)
        .map(|byte| match byte {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => (byte as char, byte),
            _ => {
                next += 1;
                (char::from_u32(next - 1).expect("below U+0200"), byte)
            }
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}

fn class(c: char, marks_are_letters: bool) -> Class {
    if c.is_ascii() {
        return match c {
            'a'..='z' | 'A'..='Z' => Class::Letter,
            '0'..='9' => Class::Number,
            _ if c.is_whitespace() => Class::Space,
            _ => Class::Other,
        };
    }
    match c.general_category_group() {
        GeneralCategoryGroup::Letter => Class::Letter,
        GeneralCategoryGroup::Mark if marks_are_letters => Class::Letter,
        GeneralCategoryGroup::Number => Class::Number,
        _ if c.is_whitespace() => Class::Space,
        _ => Class::Other,
    }
}

/// Length of the first match of the split pattern in non-empty text. Every character
/// is matched by some alternative, so pieces cover the whole text.
fn piece_len(text: &str, marks_are_letters: bool) -> usize {
    let class = |c| class(c, marks_are_letters);
    let is_newline = |c: char| c == '\r' || c == '\n';
    // Length of the longest prefix of `text[from..]` whose characters all pass.
    let run = |from: usize, pass: &dyn Fn(char) -> bool| {
        let rest = &text[from..];
        rest.find(|c| !pass(c)).unwrap_or(rest.len())
    };
    let letters = |from| run(from, &|c| class(c) == Class::Letter);
    let others = |from| run(from, &|c| class(c) == Class::Other);

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if let Some(len) = contraction_len(text) {
        return len;
    }

    let mut chars = text.chars();
    let first = chars.next().expect("text is not empty");
    let after_first = first.len_utf8();

    // [^\r\n\p{L}\p{N}]?\p{L}+
    match class(first) {
        Class::Letter => return letters(0),
        // \p{N}
        Class::Number => return after_first,
        Class::Space | Class::Other if !is_newline(first) => {
            let letters = letters(after_first);
            if letters > 0 {
                return after_first + letters;
            }
        }
        _ => {}
    }

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    let start = if first == ' ' { 1 } else { 0 };
    let others = others(start);
    if others > 0 {
        let end = start + others;
        return end + run(end, &is_newline);
    }

    // \s*[\r\n]+
    let spaces = run(0, &|c| class(c) == Class::Space);
    if let Some(newline) = text[..spaces].rfind(is_newline) {
        return newline + 1;
    }

    // \s+(?!\S)|\s+
    let last = text[..spaces].chars().next_back().map_or(0, char::len_utf8);
    if spaces == text.len() || spaces == last {
        spaces
    } else {
        spaces - last
    }
}

fn contraction_len(text: &str) -> Option<usize> {
    let rest = text.strip_prefix('\'')?;
    let mut chars = rest.chars().map(|c| c.to_ascii_lowercase());
    match (chars.next()?, chars.next()) {
        ('s' | 't' | 'm' | 'd', _) => Some(2),
        // The long s also counts as an s when case is ignored.
        ('ſ', _) => Some(1 + 'ſ'.len_utf8()),
        ('r' | 'v', Some('e')) | ('l', Some('l')) => Some(3),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(mut text: &str, marks_are_letters: bool) -> Vec<&str> {
        let mut pieces = Vec::new();
        while !text.is_empty() {
            let (piece, rest) = text.split_at(piece_len(text, marks_are_letters));
            pieces.push(piece);
            text = rest;
        }
        pieces
    }

    #[test]
    fn splits_like_the_pattern() {
        let cases: [(&str, &[&str]); 12] = [
            ("Hello world", &["Hello", " world"]),
            (
                "I'LL don't 'round",
                &["I", "'LL", " don", "'t", " '", "round"],
            ),
            ("x=1234;", &["x", "=", "1", "2", "3", "4", ";"]),
            ("a  b", &["a", " ", " b"]),
            ("a   ", &["a", "   "]),
            ("a \n\n  b", &["a", " \n\n", " ", " b"]),
            ("end.\r\n\r\nNext", &["end", ".\r\n\r\n", "Next"]),
            ("\tif", &["\tif"]),
            ("  1", &[" ", " ", "1"]),
            (" --> x", &[" -->", " x"]),
            ("你好，世界", &["你好", "，世界"]),
            ("\n", &["\n"]),
        ];
        for (text, expected) in cases {
            for marks_are_letters in [false, true] {
                assert_eq!(pieces(text, marks_are_letters), expected, "{text:?}");
            }
        }
    }

    #[test]
    fn marks_split_words_for_qwen3_only() {
        let text = "कि x\u{301}\u{302}y";
        assert_eq!(pieces(text, false), ["क", "ि", " x", "\u{301}\u{302}", "y"]);
        assert_eq!(pieces(text, true), ["कि", " x\u{301}\u{302}y"]);
    }

    #[test]
    fn the_byte_alphabet_covers_every_byte_once() {
        let map = char_to_byte();
        assert_eq!(map.len(), 256);
        assert_eq!(map[&'A'], b'A');
        assert_eq!(map[&'Ġ'], b' ');
        assert_eq!(map[&'Ċ'], b'\n');
    }

    #[test]
    fn refuses_other_kinds_of_tokeniser() {
        let error = Tokenizer::parse(r#"{"normalizer": {"type": "NFKC"}}"#)
            .err()
            .unwrap();
        assert!(error.to_string().contains("/normalizer/type"));
    }
}
