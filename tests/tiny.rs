//! Checks the whole engine on a tiny random model with Qwen3's structure.
//! `scripts/make_fixture.py` made the fixtures with Hugging Face libraries.

use std::fs;
use std::path::PathBuf;

use ember::backend::Precision;
use ember::model::{Logits, Model};
use ember::session::Replay;
use ember::tokenizer::Tokenizer;
use ember::verify::{Reference, Tolerance};

/// About four times the difference that rounding alone makes to Transformers'
/// own output, which `reference.json` records.
const TOLERANCE: Tolerance = Tolerance {
    reference: 2e-5,
    cache: 0.0,
};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny")
        .join(name)
}

fn check_against_transformers(directory: PathBuf) {
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json")).unwrap();
    let model = Model::load(&directory).unwrap();
    let vocab_size = model.config().vocab_size;
    let reference = Reference::load(&directory.join("reference"), vocab_size).unwrap();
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
        let new_cache = || model.new_cache(tokens.len(), precision).unwrap();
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
        let mut cache = model.new_cache(tokens.len(), precision).unwrap();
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
        let mut cache = model.new_cache(tokens.len(), Precision::Full).unwrap();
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
    let mut cache = model.new_cache(tokens.len(), Precision::Full).unwrap();
    let expected = model.forward(&tokens, &mut cache, Logits::Last).unwrap();

    cache.truncate(40);
    model.forward(&[7; 20], &mut cache, Logits::Last).unwrap();
    cache.truncate(40);
    let actual = model
        .forward(&tokens[40..], &mut cache, Logits::Last)
        .unwrap();
    assert_eq!(actual, expected);
}

/// A prompt that does not fit must not leave the replay thinking that it is cached.
#[test]
fn a_replay_recovers_from_a_failed_prompt() {
    let model = model();
    let tokenizer = Tokenizer::load(&fixture("tokenizer.json")).unwrap();
    let new_replay = || Replay::new(&model, &tokenizer, 40, Precision::Full).unwrap();
    let after = |replay: &mut Replay<_>| {
        let stats = replay.prompt("1 2 3 4 5 6 7").unwrap();
        (stats.reused, replay.context(), replay.logits().to_vec())
    };
    let mut replay = new_replay();
    replay.prompt("1 2 3 4 5 6 7 8 9").unwrap();
    assert!(replay.prompt(&"0".repeat(100)).is_err());
    assert_eq!(after(&mut replay), after(&mut new_replay()));
}

/// Token ids that need the cache to grow several times.
fn long_tokens() -> Vec<u32> {
    (0..700u32).map(|i| i * i * 31 % 420).collect()
}

/// Growing in the middle of a sequence must not move or lose anything. Reserving
/// everything first, as one long call does, is the reference.
#[test]
fn growing_the_cache_does_not_change_the_result() {
    let (model, tokens) = (model(), long_tokens());
    for precision in [Precision::Full, Precision::Half] {
        let mut cache = model.new_cache(tokens.len(), precision).unwrap();
        let expected = model.forward(&tokens, &mut cache, Logits::All).unwrap();
        for step in [1, 100, 256, 300] {
            let mut cache = model.new_cache(1024, precision).unwrap();
            let mut actual = Vec::new();
            for tokens in tokens.chunks(step) {
                actual.extend(model.forward(tokens, &mut cache, Logits::All).unwrap());
            }
            assert!(
                actual == expected,
                "{step} at a time with a {precision:?} cache"
            );
        }
    }
}

#[test]
fn the_cache_only_takes_the_room_it_needs() {
    let model = model();
    let mut cache = model.new_cache(700, Precision::Half).unwrap();
    assert_eq!((cache.limit(), cache.capacity()), (700, 256));
    let mut run = |count: usize, keep: usize| {
        cache.truncate(keep);
        let tokens = vec![7; count];
        model.forward(&tokens, &mut cache, Logits::Last).unwrap();
        (cache.len(), cache.capacity())
    };
    assert_eq!(run(256, 0), (256, 256));
    assert_eq!(run(1, 256), (257, 512));
    assert_eq!(run(200, 10), (210, 512), "it keeps its room when cut back");
    assert_eq!(run(490, 210), (700, 700), "it stops at the limit");
}

#[test]
fn bad_input_is_an_error() {
    let model = model();
    assert!(model.new_cache(1025, Precision::Full).is_err());
    let mut cache = model.new_cache(4, Precision::Full).unwrap();
    for tokens in [&[][..], &[420], &[0; 5]] {
        assert!(model.forward(tokens, &mut cache, Logits::Last).is_err());
        assert!(cache.is_empty());
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use ember::metal::Metal;

    use super::*;

    fn model() -> Model<Metal> {
        Model::load_on(Metal::new().unwrap(), &fixture("../tiny-4bit")).unwrap()
    }

    fn difference(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let differences = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        differences.fold(0.0, |max, d| if d <= max { max } else { d })
    }

    #[test]
    fn output_matches_transformers() {
        let directory = fixture("../tiny-4bit");
        let tokenizer = Tokenizer::load(&directory.join("tokenizer.json")).unwrap();
        let model = model();
        let vocab_size = model.config().vocab_size;
        let reference = Reference::load(&directory.join("reference"), vocab_size).unwrap();
        let tolerance = Tolerance {
            cache: TOLERANCE.reference,
            ..TOLERANCE
        };
        let report = |report: &_| println!("{report}");
        let passed = reference.check(&model, &tokenizer, tolerance, Precision::Full, report);
        assert!(passed.unwrap());
    }

    /// Batches of many sizes, from every kind of starting position.
    #[test]
    fn matches_the_cpu_for_every_batch_size() {
        let (gpu, tokens) = (model(), tokens());
        let cpu = Model::load(&fixture("../tiny-4bit")).unwrap();
        // Rounding to 16 bits turns a tiny difference into a whole step now and then:
        // changing cached values by a millionth moves the CPU's own output by 4e-4.
        for (precision, tolerance) in [
            (Precision::Full, TOLERANCE.reference),
            (Precision::Half, 1e-3),
        ] {
            let mut cache = cpu.new_cache(tokens.len(), precision).unwrap();
            let expected = cpu.forward(&tokens, &mut cache, Logits::All).unwrap();
            for batch in [1, 2, 7, 16, 31, 32, 33, 64, 150] {
                let mut cache = gpu.new_cache(tokens.len(), precision).unwrap();
                let actual = gpu
                    .forward_in_batches(&tokens, batch, &mut cache, Logits::All)
                    .unwrap();
                let difference = difference(&actual, &expected);
                println!("batches of {batch}, {precision:?} cache: {difference:e}");
                assert!(difference <= tolerance, "batches of {batch}");
            }
        }
    }

    /// A cache that grows step by step against one that has its full size at once.
    #[test]
    fn growing_the_cache_does_not_change_the_result() {
        let (model, tokens) = (model(), long_tokens());
        let batch = 100;
        for precision in [Precision::Full, Precision::Half] {
            let mut cache = model.new_cache(tokens.len(), precision).unwrap();
            let expected = model
                .forward_in_batches(&tokens, batch, &mut cache, Logits::All)
                .unwrap();
            let mut cache = model.new_cache(1024, precision).unwrap();
            let mut actual = Vec::new();
            for tokens in tokens.chunks(batch) {
                actual.extend(model.forward(tokens, &mut cache, Logits::All).unwrap());
            }
            assert_eq!(difference(&actual, &expected), 0.0, "{precision:?} cache");
        }
    }

    #[test]
    fn a_truncated_cache_can_be_continued() {
        let (model, tokens) = (model(), tokens());
        let mut cache = model.new_cache(tokens.len(), Precision::Half).unwrap();
        let expected = model.forward(&tokens, &mut cache, Logits::Last).unwrap();
        cache.truncate(40);
        model.forward(&[7; 20], &mut cache, Logits::Last).unwrap();
        cache.truncate(40);
        let actual = model
            .forward(&tokens[40..], &mut cache, Logits::Last)
            .unwrap();
        assert!(difference(&actual, &expected) <= 1e-3);
    }
}
