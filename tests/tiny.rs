//! Checks the whole engine on tiny random models with the structure of Qwen3 and,
//! called hybrid here, of Qwen3.5.
//! `scripts/make_fixture.py` made the fixtures with Hugging Face libraries.

use std::fs;
use std::path::PathBuf;

use ember::backend::Precision;
use ember::model::{Input, Logits, Model};
use ember::session::Replay;
use ember::tokenizer::Tokenizer;
use ember::verify::{Reference, Tolerance};

/// About four times the difference that rounding alone makes to Transformers'
/// own output, which `reference.json` records.
const TOLERANCE: Tolerance = Tolerance {
    reference: 2e-5,
    cache: 0.0,
    near_tie: 2e-5,
};

/// The same for the hybrid models, whose recurrent layers round more.
const HYBRID_TOLERANCE: Tolerance = Tolerance {
    reference: 2e-4,
    cache: 0.0,
    near_tie: 2e-4,
};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/tiny")
        .join(name)
}

fn check_against_transformers(directory: PathBuf, tolerance: Tolerance) {
    let tokenizer = Tokenizer::load(&directory.join("tokenizer.json")).unwrap();
    let model = Model::load(&directory).unwrap();
    let vocab_size = model.config().vocab_size;
    let reference = Reference::load(&directory.join("reference"), vocab_size).unwrap();
    let report = |report: &_| println!("{report}");
    let passed = reference.check(&model, &tokenizer, tolerance, Precision::Full, report);
    assert!(passed.unwrap());
}

fn model() -> Model {
    Model::load(&fixture("")).unwrap()
}

fn hybrid_model() -> Model {
    Model::load(&fixture("../tiny-hybrid")).unwrap()
}

/// Token ids with no pattern to them. More than one batch long.
fn tokens() -> Vec<u32> {
    (0..150u32).map(|i| i * i * 31 % 420).collect()
}

#[test]
fn output_matches_transformers() {
    check_against_transformers(fixture(""), TOLERANCE);
}

#[test]
fn four_bit_output_matches_transformers() {
    check_against_transformers(fixture("../tiny-4bit"), TOLERANCE);
}

#[test]
fn hybrid_output_matches_transformers() {
    check_against_transformers(fixture("../tiny-hybrid"), HYBRID_TOLERANCE);
}

#[test]
fn four_bit_hybrid_output_matches_transformers() {
    check_against_transformers(fixture("../tiny-hybrid-4bit"), HYBRID_TOLERANCE);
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
        (model(), Precision::Byte),
        (hybrid_model(), Precision::Full),
        (hybrid_model(), Precision::Byte),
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

/// The cheaper caches must change logits, but only slightly.
#[test]
fn smaller_caches_are_close() {
    let (model, tokens) = (model(), tokens());
    let run = |precision| {
        let mut cache = model.new_cache(tokens.len(), precision).unwrap();
        model.forward(&tokens, &mut cache, Logits::All).unwrap()
    };
    let full = run(Precision::Full);
    for (precision, limit) in [(Precision::Half, 0.02), (Precision::Byte, 0.2)] {
        let smaller = run(precision);
        let difference = full.iter().zip(&smaller).map(|(a, b)| (a - b).abs());
        let difference = difference.fold(0.0, f32::max);
        println!("{precision:?} cache: {difference}");
        assert!(difference > 0.0 && difference < limit, "{difference}");
    }
}

#[test]
fn batch_size_does_not_change_the_result() {
    let tokens = tokens();
    for model in [model(), hybrid_model()] {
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
}

/// Only the last row is needed then, so the last layer leaves the others out. An
/// observer still sees them all.
#[test]
fn asking_for_the_last_logits_only_does_not_change_them() {
    last_logits_are_the_same(model());
    last_logits_are_the_same(hybrid_model());
}

fn last_logits_are_the_same(model: Model) {
    let tokens = tokens();
    let vocab_size = model.config().vocab_size;
    let new_cache = || model.new_cache(tokens.len(), Precision::Half).unwrap();
    let all = model.forward(&tokens, &mut new_cache(), Logits::All);
    let expected = &all.unwrap()[(tokens.len() - 1) * vocab_size..];
    for batch in [1, 64, 149, 150] {
        let last = model.forward_in_batches(&tokens, batch, &mut new_cache(), Logits::Last);
        assert_eq!(last.unwrap(), expected, "batches of {batch}");
    }

    let final_layer = Input::FeedForward(model.config().layers - 1);
    let mut rows = 0;
    let mut count = |input, cols: usize, values: &[f32]| {
        if input == final_layer {
            rows += values.len() / cols;
        }
    };
    let last = model.forward_observed(&tokens, &mut new_cache(), Logits::Last, &mut count);
    assert_eq!(last.unwrap(), expected);
    assert_eq!(rows, tokens.len());
}

#[test]
fn a_truncated_cache_can_be_continued() {
    let (model, tokens) = (model(), tokens());
    let mut cache = model.new_cache(tokens.len(), Precision::Full).unwrap();
    let expected = model.forward(&tokens, &mut cache, Logits::Last).unwrap();

    assert_eq!(cache.truncate(model.backend(), 40).unwrap(), 40);
    model.forward(&[7; 20], &mut cache, Logits::Last).unwrap();
    assert_eq!(cache.truncate(model.backend(), 40).unwrap(), 40);
    let actual = model
        .forward(&tokens[40..], &mut cache, Logits::Last)
        .unwrap();
    assert_eq!(actual, expected);
}

/// Looking at an earlier token must not disturb the conversation that it is part of.
#[test]
fn an_earlier_token_can_run_again() {
    let (model, tokens) = (model(), tokens());
    for precision in [Precision::Full, Precision::Half, Precision::Byte] {
        let mut cache = model.new_cache(tokens.len(), precision).unwrap();
        let all = model
            .forward(&tokens[..149], &mut cache, Logits::All)
            .unwrap();
        let before = cache.read(model.backend(), 1, 149).unwrap().unwrap();
        for position in [0, 60, 148] {
            let mut inputs = 0;
            let mut count = |_: Input, _: usize, _: &[f32]| inputs += 1;
            let again = model.run_again(tokens[position], position, &mut cache, &mut count);
            let vocab = model.config().vocab_size;
            assert_eq!(again.unwrap(), all[position * vocab..][..vocab]);
            assert_eq!(inputs, 4 * model.config().layers + 1);
            assert_eq!(cache.len(), 149);
        }
        assert!(cache.read(model.backend(), 1, 149).unwrap().unwrap() == before);
        assert!(
            model
                .run_again(0, 149, &mut cache, &mut |_, _, _| {})
                .is_err()
        );

        let last = model.forward(&tokens[149..], &mut cache, Logits::Last);
        let mut whole = model.new_cache(tokens.len(), precision).unwrap();
        let expected = model.forward(&tokens, &mut whole, Logits::Last).unwrap();
        assert_eq!(last.unwrap(), expected);
    }
    let hybrid = hybrid_model();
    let mut cache = hybrid.new_cache(8, Precision::Half).unwrap();
    hybrid.forward(&[1, 2], &mut cache, Logits::Last).unwrap();
    assert!(
        hybrid
            .run_again(2, 1, &mut cache, &mut |_, _, _| {})
            .is_err()
    );
}

/// Recurrent layers cannot forget single tokens, so they go back to where a prompt
/// ended, and the rest has to run again.
#[test]
fn a_hybrid_cache_goes_back_to_a_checkpoint() {
    let (model, tokens) = (hybrid_model(), tokens());
    let new_cache = || model.new_cache(400, Precision::Half).unwrap();
    let expected = model.forward(&tokens, &mut new_cache(), Logits::Last);
    let expected = expected.unwrap();

    let mut cache = new_cache();
    let whole = model.read_prompt(&tokens[..100], &mut cache).unwrap();
    let again = model.forward(&tokens[..100], &mut new_cache(), Logits::Last);
    assert_eq!(whole, again.unwrap());
    model.read_prompt(&[7; 60], &mut cache).unwrap();

    let mut continue_from = |wanted, kept| {
        assert_eq!(cache.truncate(model.backend(), wanted).unwrap(), kept);
        assert_eq!(cache.len(), kept);
        let actual = model.forward(&tokens[kept..], &mut cache, Logits::Last);
        assert_eq!(actual.unwrap(), expected, "cut back to {wanted}");
    };
    continue_from(100, 92);
    continue_from(92, 92);
    continue_from(91, 0);
}

/// More prompts than there are checkpoints. Whichever are kept have to be intact.
#[test]
fn hybrid_checkpoints_survive_many_prompts() {
    let (model, tokens) = (hybrid_model(), long_tokens());
    let mut cache = model.new_cache(1000, Precision::Full).unwrap();
    for tokens in tokens.chunks(35) {
        model.read_prompt(tokens, &mut cache).unwrap();
    }
    let mut kept = Vec::new();
    for wanted in (0..tokens.len() - 10).rev().step_by(50) {
        let len = cache.truncate(model.backend(), wanted).unwrap();
        kept.push(len);
        let next = &tokens[len..len + 10];
        let actual = model.forward(next, &mut cache, Logits::Last).unwrap();
        let mut fresh = model.new_cache(1000, Precision::Full).unwrap();
        let expected = model.forward(&tokens[..len + 10], &mut fresh, Logits::Last);
        assert_eq!(actual, expected.unwrap(), "from {len}");
    }
    kept.dedup();
    println!("went back to {kept:?}");
    assert!(kept.len() > 4 && kept.contains(&0));
}

/// A prompt that does not fit must not leave the replay thinking that it is cached.
#[test]
fn a_replay_recovers_from_a_failed_prompt() {
    replay_recovers(model());
    replay_recovers(hybrid_model());
}

fn replay_recovers(model: Model) {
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
    let tokens = long_tokens();
    for (model, precision) in [
        (model(), Precision::Full),
        (model(), Precision::Half),
        (model(), Precision::Byte),
        (hybrid_model(), Precision::Half),
    ] {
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
        cache.truncate(model.backend(), keep).unwrap();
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
    use ember::backend::{Backend, CacheShape, DeltaShape, DeltaWeights};
    use ember::cpu::Cpu;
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
        // Rounding turns a tiny difference into a whole step now and then: changing
        // cached values by a millionth moves the CPU's own output by 4e-4 with 16 bits
        // and by 1.1e-2 with 8.
        for (precision, tolerance) in [
            (Precision::Full, TOLERANCE.reference),
            (Precision::Half, 1e-3),
            (Precision::Byte, 3e-2),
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

    /// The same queries, keys and values on both backends. In a whole model, a tiny
    /// difference before the 8-bit cache rounds can grow a lot. Here there is none, so
    /// the limit can be tight.
    #[test]
    fn attention_matches_the_cpu() {
        let gpu = Metal::new().unwrap();
        let (heads, limit) = (4, 512);
        for (kv_heads, head_dim) in [
            (1, 64),
            (2, 128),
            (4, 32),
            (2, 40),
            (1, 256),
            (2, 256),
            (4, 256),
            (2, 200),
        ] {
            let shape = CacheShape {
                kv_heads,
                head_dim,
                capacity: 256,
            };
            for precision in [Precision::Full, Precision::Half, Precision::Byte] {
                let mut on_cpu = Cpu.layer_cache(shape, limit, precision).unwrap();
                let mut on_gpu = gpu.layer_cache(shape, limit, precision).unwrap();
                let mut position = 0;
                for tokens in [1, 1, 7, 64, 100, 1, 70] {
                    if position + tokens > 240 {
                        Cpu.grow_cache(&mut on_cpu, limit, position).unwrap();
                        gpu.grow_cache(&mut on_gpu, limit, position).unwrap();
                    }
                    let [q, k, v] =
                        [(heads, 1), (kv_heads, 2), (kv_heads, 3)].map(|(heads, seed)| {
                            let cols = heads * head_dim;
                            (noise(tokens * cols, seed + 10 * position as u64), cols)
                        });
                    Cpu.store(&k.0, &v.0, &mut on_cpu, position).unwrap();
                    let expected = Cpu.attention(&q.0, heads, &on_cpu, position).unwrap();
                    let [q, k, v] = [q, k, v].map(|(x, cols)| gpu.tensor(x, cols).unwrap());
                    gpu.store(&k, &v, &mut on_gpu, position).unwrap();
                    let actual = gpu.attention(&q, heads, &on_gpu, position).unwrap();
                    let difference = difference(&gpu.read(&actual).unwrap(), &expected);
                    println!(
                        "{kv_heads}x{head_dim}, {precision:?}, {tokens} at {position}: {difference:e}"
                    );
                    assert!(difference <= 1e-4);
                    position += tokens;
                }
            }
        }
    }

    /// What a cache holds, and running a token again when it ran alone before.
    #[test]
    fn the_cache_can_be_read_and_a_token_run_again() {
        let (gpu, tokens) = (model(), tokens());
        let cpu = Model::load(&fixture("../tiny-4bit")).unwrap();
        for (precision, tolerance) in [
            (Precision::Full, 1e-4),
            (Precision::Half, 5e-3),
            (Precision::Byte, 5e-2),
        ] {
            let mut on_cpu = cpu.new_cache(300, precision).unwrap();
            let mut on_gpu = gpu.new_cache(300, precision).unwrap();
            cpu.forward(&tokens, &mut on_cpu, Logits::None).unwrap();
            gpu.forward(&tokens, &mut on_gpu, Logits::None).unwrap();
            cpu.forward(&[7], &mut on_cpu, Logits::Last).unwrap();
            let first = gpu.forward(&[7], &mut on_gpu, Logits::Last).unwrap();
            // Past 256 positions, so that the heads have moved.
            gpu.forward(&tokens[..120], &mut on_gpu, Logits::None)
                .unwrap();
            cpu.forward(&tokens[..120], &mut on_cpu, Logits::None)
                .unwrap();
            for layer in 0..cpu.config().layers {
                let expected = on_cpu.read(cpu.backend(), layer, 271).unwrap().unwrap();
                let actual = on_gpu.read(gpu.backend(), layer, 271).unwrap().unwrap();
                for (actual, expected) in actual.iter().zip(&expected) {
                    let difference = difference(actual, expected);
                    println!("layer {layer}, {precision:?}: {difference:e}");
                    assert!(difference <= tolerance);
                }
            }
            let again = gpu.run_again(7, tokens.len(), &mut on_gpu, &mut |_, _, _| {});
            assert_eq!(again.unwrap(), first);
        }
    }

    /// Scores that keep rising by far more than `HEADROOM` in `kernels.metal`, so that
    /// what was summed up has to be scaled down again and again, and that keep falling.
    /// The steps are powers of two, so that the scores themselves are exact: at 160, a
    /// score's own rounding moves a weight by about 0.0001.
    #[test]
    fn attention_copes_with_rising_and_falling_scores() {
        let gpu = Metal::new().unwrap();
        let (heads, tokens, limit) = (4, 100, 512);
        let shape = CacheShape {
            kv_heads: 2,
            head_dim: 64,
            capacity: limit,
        };
        let cols = shape.kv_heads * shape.head_dim;
        for (direction, step) in [(1.0, 0.125), (-1.0, 0.125), (1.0, 0.015625)] {
            for precision in [Precision::Full, Precision::Half, Precision::Byte] {
                let mut on_cpu = Cpu.layer_cache(shape, limit, precision).unwrap();
                let mut on_gpu = gpu.layer_cache(shape, limit, precision).unwrap();
                for first in [0, tokens, 2 * tokens] {
                    // A position's score is 8 * step times its number.
                    let q = vec![direction; tokens * heads * shape.head_dim];
                    let k = (0..tokens * cols).map(|i| (first + i / cols) as f32 * step);
                    let k: Vec<f32> = k.collect();
                    let v = noise(tokens * cols, first as u64);
                    Cpu.store(&k, &v, &mut on_cpu, first).unwrap();
                    let expected = Cpu.attention(&q, heads, &on_cpu, first).unwrap();
                    let q = gpu.tensor(q, heads * shape.head_dim).unwrap();
                    let [k, v] = [k, v].map(|x| gpu.tensor(x, cols).unwrap());
                    gpu.store(&k, &v, &mut on_gpu, first).unwrap();
                    let actual = gpu.attention(&q, heads, &on_gpu, first).unwrap();
                    let difference = difference(&gpu.read(&actual).unwrap(), &expected);
                    println!("{direction} x {step}, {precision:?}, at {first}: {difference:e}");
                    assert!(difference <= 1e-4);
                }
            }
        }
    }

    /// In the sizes of Qwen3.5-0.8B and 4B, and a small one. Batches shorter than the
    /// window of the convolution need tokens from more than one batch before.
    #[test]
    fn the_delta_rule_matches_the_cpu() {
        let gpu = Metal::new().unwrap();
        for (key_heads, key_dim, value_heads, value_dim) in
            [(8, 128, 16, 128), (16, 128, 32, 128), (2, 12, 4, 20)]
        {
            let shape = DeltaShape {
                key_heads,
                key_dim,
                value_heads,
                value_dim,
                window: 4,
            };
            let weights = || DeltaWeights {
                shape,
                convolution: noise(shape.mixed() * shape.window, 1),
                decay_rate: noise(value_heads, 2).iter().map(|x| x.abs()).collect(),
                decay_bias: noise(value_heads, 3),
            };
            let on_cpu = Cpu.delta_weights(weights()).unwrap();
            let on_gpu = gpu.delta_weights(weights()).unwrap();
            let mut cpu_state = Cpu.delta_state(shape).unwrap();
            let mut gpu_state = gpu.delta_state(shape).unwrap();
            for (batch, tokens) in [1, 2, 1, 7, 64, 3, 100, 1].into_iter().enumerate() {
                let input = |cols, seed| noise(tokens * cols, seed + 10 * batch as u64);
                let mixed = input(shape.mixed(), 4);
                let [write, decay] = [5, 6].map(|seed| input(value_heads, seed));
                let expected = Cpu
                    .delta_rule(&mixed, &write, &decay, &on_cpu, &mut cpu_state)
                    .unwrap();
                let mixed = gpu.tensor(mixed, shape.mixed()).unwrap();
                let [write, decay] = [write, decay].map(|x| gpu.tensor(x, value_heads).unwrap());
                let actual = gpu
                    .delta_rule(&mixed, &write, &decay, &on_gpu, &mut gpu_state)
                    .unwrap();
                let difference = difference(&gpu.read(&actual).unwrap(), &expected);
                let largest = expected.iter().fold(0.0f32, |max, x| max.max(x.abs()));
                println!("{value_heads}x{value_dim}, {tokens} tokens: {difference:e} of {largest}");
                assert!(difference <= 1e-5 * largest.max(1.0));
            }
        }
    }

    /// The whole hybrid model, including going back to a checkpoint.
    #[test]
    fn a_hybrid_model_matches_the_cpu() {
        let name = "../tiny-hybrid-4bit";
        let cpu = Model::load(&fixture(name)).unwrap();
        let gpu = Model::load_on(Metal::new().unwrap(), &fixture(name)).unwrap();
        let tokens = tokens();
        let mut cache = cpu.new_cache(tokens.len(), Precision::Full).unwrap();
        let expected = cpu.forward(&tokens, &mut cache, Logits::All).unwrap();
        let vocab_size = cpu.config().vocab_size;
        for batch in [1, 2, 3, 7, 32, 33, 150] {
            let mut cache = gpu.new_cache(tokens.len(), Precision::Full).unwrap();
            let actual = gpu
                .forward_in_batches(&tokens, batch, &mut cache, Logits::All)
                .unwrap();
            let difference = difference(&actual, &expected);
            println!("batches of {batch}: {difference:e}");
            assert!(difference <= HYBRID_TOLERANCE.reference);
        }
        let mut cache = gpu.new_cache(tokens.len(), Precision::Full).unwrap();
        gpu.read_prompt(&tokens[..100], &mut cache).unwrap();
        gpu.forward(&[7; 20], &mut cache, Logits::Last).unwrap();
        let kept = cache.truncate(gpu.backend(), 100).unwrap();
        assert!(kept > 0 && kept < 100);
        let actual = gpu
            .forward(&tokens[kept..], &mut cache, Logits::All)
            .unwrap();
        let difference = difference(&actual, &expected[kept * vocab_size..]);
        println!("from a checkpoint at {kept}: {difference:e}");
        assert!(difference <= HYBRID_TOLERANCE.reference);
    }

    /// Repeatable values from -4 to 4.
    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 40) as f32 / (1u64 << 21) as f32 - 4.0
            })
            .collect()
    }

    /// A cache that grows step by step against one that has its full size at once.
    #[test]
    fn growing_the_cache_does_not_change_the_result() {
        let (model, tokens) = (model(), long_tokens());
        let batch = 100;
        for precision in [Precision::Full, Precision::Half, Precision::Byte] {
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
        assert_eq!(cache.truncate(model.backend(), 40).unwrap(), 40);
        model.forward(&[7; 20], &mut cache, Logits::Last).unwrap();
        assert_eq!(cache.truncate(model.backend(), 40).unwrap(), 40);
        let actual = model
            .forward(&tokens[40..], &mut cache, Logits::Last)
            .unwrap();
        assert!(difference(&actual, &expected) <= 1e-3);
    }
}
