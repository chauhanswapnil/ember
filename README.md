# Ember

Ember is an LLM inference engine for devices with little memory, written from
scratch in Rust. It starts with Apple Silicon, with a memory budget set
by machines with 8 GB.

It is at an early stage. Today it runs Qwen3 and Qwen3.5 models on the CPU and on
[Metal](docs/metal.md), at full precision or with [4-bit
weights](docs/quantisation.md), and [matches Hugging Face
Transformers](docs/correctness.md). [A long agent session](docs/session.md) shows
where time and memory go and what comes next.

## Try it

Needs Rust 1.89 or later and 1.5 GB of disk space for the model.

```sh
git clone https://github.com/chauhanswapnil/ember
cd ember
scripts/download_model.sh
cargo run --release -- generate --model models/Qwen3-0.6B --prompt "The capital of France is"
```

Or with 4-bit weights, which take 384 MB and a few minutes to make:

```sh
cargo run --release -- quantise --model models/Qwen3-0.6B \
    --calibration scripts/calibration.txt --out models/Qwen3-0.6B-4bit
```

Add `--backend metal` to run on the GPU of a Mac.

[Follow one word](visualiser/README.md) shows what happens inside: a page that replays a
reply, or answers your own question, and shows where each word came from and what it cost.

`scripts/baseline.sh` checks the output against the reference and measures speed
and peak memory.

## Layout

| File | Holds |
| --- | --- |
| `src/model.rs`, `src/delta_net.rs` | Qwen3 and Qwen3.5: what to compute; the recurrent layers |
| `src/backend.rs` | what a model needs from the hardware |
| `src/cpu.rs`, `src/ops.rs`, `src/simd.rs` | the CPU backend and its kernels |
| `src/metal.rs`, `src/kernels.metal` | the Metal backend and its kernels |
| `src/cache.rs` | the KV cache |
| `src/safetensors.rs`, `src/tensor.rs`, `src/config.rs` | reading checkpoints |
| `src/tokenizer.rs` | byte-level BPE |
| `src/quantise.rs`, `src/perplexity.rs` | making 4-bit checkpoints; measuring their quality |
| `src/verify.rs`, `src/bench.rs`, `src/session.rs` | comparison with the reference; measurements; replaying a recorded agent session |
| `examples/trace.rs`, `visualiser/` | recording one reply from outside the engine; the page that shows it |

[docs/decisions.md](docs/decisions.md) records the choices that shaped the code.

## Licence

[MIT](LICENSE), except `scripts/calibration.txt` and `scripts/long_prompt.json`. Those
are excerpts of the [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)
training set, which is text by Wikipedia's contributors, under [CC BY-SA
3.0](https://creativecommons.org/licenses/by-sa/3.0/). The recorded replies and reference
outputs come from Qwen3-0.6B and Qwen3.5-0.8B, by the Qwen team under Apache 2.0. The
models themselves are not in this repository.
