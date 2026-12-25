//! Checks the whole engine on a tiny random model with Qwen3's structure.
//! `scripts/make_fixture.py` made the fixtures with Hugging Face libraries.

use std::fs;
use std::path::PathBuf;

use ember::cache::{KvCache, Precision};
use ember::model::{Logits, Model};
use ember::tokenizer::Tokenizer;
use ember::verify::Reference;

/// About four times the difference that rounding alone makes to Transformers'
/// own output, which `reference.json` records.
const TOLERANCE: f32 = 2e-5;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny")
        .join(name)
}

fn check_against_transformers(directory: PathBuf) {
    let reference = Reference::load(&directory.join("reference")).unwrap();
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json")).unwrap();
    let model = Model::load(&directory).unwrap();
    let report = |report: &_| println!("{report}");
    let passed = reference.check(&model, &tokenizer, TOLERANCE, Precision::Full, report);
    assert!(passed.unwrap());
}

fn model() -> Model {
    Model::load(&fixture("")).unwrap()
}

/// Token ids with no pattern to them. More than one batch long.
fn tokens() -> Vec<u32> {
    (0..150u32).map(|i| i * i * 31 % 420).collect()
}

#[test]
fn output_matches_transformers() {
    check_against_transformers(fixture(""));
}

#[test]
fn four_bit_output_matches_transformers() {
    check_against_transformers(fixture("../tiny-4bit"));
}

#[test]
fn tokeniser_matches_hugging_face() {
    let tokenizer = Tokenizer::load(&fixture("tokenizer.json")).unwrap();
    let text = fs::read_to_string(fixture("encodings.json")).unwrap();
    let encodings: Vec<(String, Vec<u32>)> = serde_json::from_str(&text).unwrap();
    assert!(!encodings.is_empty());
    for (text, expected) in encodings {
        assert_eq!(tokenizer.encode(&text), expected, "{text:?}");
    }
}

#[test]
fn decoding_reverses_encoding() {
    let tokenizer = Tokenizer::load(&fixture("tokenizer.json")).unwrap();
    let text = "<|im_start|>user\n北京 👍🏽 don't\r\n<think>\u{0}";
    let bytes: Vec<u8> = tokenizer
        .encode(text)
        .iter()
        .flat_map(|token| tokenizer.decode(*token).unwrap())
        .copied()
        .collect();
    assert_eq!(bytes, text.as_bytes());
    assert_eq!(tokenizer.decode(u32::MAX), None);
}

/// With the cache off, every step runs the whole sequence from nothing.
#[test]
fn cache_on_and_off_agree_exactly() {
    let tokens = tokens();
    let four_bit = Model::load(&fixture("../tiny-4bit")).unwrap();
    for (model, precision) in [
        (model(), Precision::Full),
        (model(), Precision::Half),
        (four_bit, Precision::Half),
    ] {
        let new_cache = || KvCache::new(model.config(), tokens.len(), precision).unwrap();
        let mut cache = new_cache();
        for len in 1..=tokens.len() {
            let cached = model
                .forward(&tokens[len - 1..len], &mut cache, Logits::Last)
                .unwrap();
            let uncached = model
                .forward_in_batches(&tokens[..len], len, &mut new_cache(), Logits::Last)
                .unwrap();
            assert_eq!(
                cached, uncached,
                "at {len} tokens with a {precision:?} cache"
            );
        }
    }
}

/// The cheaper cache must change logits, but only slightly.
#[test]
fn half_precision_cache_is_close() {
    let (model, tokens) = (model(), tokens());
    let run = |precision| {
        let mut cache = KvCache::new(model.config(), tokens.len(), precision).unwrap();
        model.forward(&tokens, &mut cache, Logits::All).unwrap()
    };
    let (full, half) = (run(Precision::Full), run(Precision::Half));
    let difference = full.iter().zip(&half).map(|(a, b)| (a - b).abs());
    let difference = difference.fold(0.0, f32::max);
    assert!(difference > 0.0 && difference < 0.02, "{difference}");
}

#[test]
fn batch_size_does_not_change_the_result() {
    let (model, tokens) = (model(), tokens());
    let run = |batch| {
        let mut cache = KvCache::new(model.config(), tokens.len(), Precision::Full).unwrap();
        model
            .forward_in_batches(&tokens, batch, &mut cache, Logits::All)
            .unwrap()
    };
    let expected = run(tokens.len());
    for batch in [1, 3, 64, 149] {
        assert_eq!(run(batch), expected, "batches of {batch}");
    }
}

#[test]
fn a_truncated_cache_can_be_continued() {
    let (model, tokens) = (model(), tokens());
    let mut cache = KvCache::new(model.config(), tokens.len(), Precision::Full).unwrap();
    let expected = model.forward(&tokens, &mut cache, Logits::Last).unwrap();

    cache.truncate(40);
    model.forward(&[7; 20], &mut cache, Logits::Last).unwrap();
    cache.truncate(40);
    let actual = model
        .forward(&tokens[40..], &mut cache, Logits::Last)
        .unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn bad_input_is_an_error() {
    let model = model();
    assert!(KvCache::new(model.config(), 1025, Precision::Full).is_err());
    let mut cache = KvCache::new(model.config(), 4, Precision::Full).unwrap();
    for tokens in [&[][..], &[420], &[0; 5]] {
        assert!(model.forward(tokens, &mut cache, Logits::Last).is_err());
        assert!(cache.is_empty());
    }
}
