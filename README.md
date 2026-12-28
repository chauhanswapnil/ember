# Ember

Ember runs language models on your own computer, and lets you see how they pick every
word. It is an inference engine written from scratch in Rust for devices with little
memory, starting with Apple Silicon.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/word-dark.png">
  <img src="docs/images/word-light.png" alt="The visualiser on the word blue: the earlier words it looked at are shaded red, and a table lists its best guess after each of the 28 layers.">
</picture>

## Follow one word

This is a real reply from Qwen3-0.6B, recorded inside the engine. Pick any word and you can
see which earlier words the model looked at, and how its best guess changed from layer to
layer. Here it only settles on "blue" at layer 26 of 28.

**[Open the page](https://chauhanswapnil.github.io/ember/visualiser/)** and try it in your
browser. If you are new to this, start with the tour. It explains one word in nine short steps.
You can also download this repository and open `visualiser/index.html`, which needs no Rust, no
model and no internet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/tour-dark.png">
  <img src="docs/images/tour-light.png" alt="A step of the tour, explaining attention: one head of layer 7 put 93% of its attention on the word blue in the question.">
</picture>

It also shows what each word costs the machine: the time it took, and how much memory had to
be read for it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cost-dark.png">
  <img src="docs/images/cost-light.png" alt="Three panels for the word blue: its 99.7% chance, the 5.7 ms it took on an Apple M4, and the 379 MB that had to be read.">
</picture>

With the model on your computer too, [the same page answers your own questions](#try-it).

## Try it

You need [Rust](https://www.rust-lang.org/tools/install) 1.89 or later and about 2 GB of
disk space. On a Mac:

```sh
git clone https://github.com/chauhanswapnil/ember
cd ember
scripts/download_model.sh
cargo run --release -- generate --backend metal \
    --model models/Qwen3-0.6B --prompt "The capital of France is"
```

Without `--backend metal` it runs on the CPU, which also works on Linux.

To ask your own questions on the page, make the 4-bit version of the model, which takes a few
minutes, and open http://localhost:8091:

```sh
cargo run --release -- quantise --model models/Qwen3-0.6B \
    --calibration scripts/calibration.txt --out models/Qwen3-0.6B-4bit
cargo run --release --example trace -- serve metal models/Qwen3-0.6B-4bit   # or cpu
```

## How it compares

Ember uses a lot less memory than llama.cpp and MLX in this test, but it is slower than the
fastest of them.

| Qwen3-0.6B in 4 bits, M4 MacBook Pro | Ember | llama.cpp Q4_0 | MLX |
| --- | --- | --- | --- |
| Memory, 3,968-token prompt | **996 MB** | 1,779 MB | 1,962 MB |
| Reading that prompt, tokens/s | 1,859 | 1,913 | **2,282** |
| Writing after it, tokens/s | 95 | 98 | **113** |

[docs/metal.md](docs/metal.md) has the shorter prompt too, and how this was measured.

## Where it stands

Ember is at an early stage. It runs Qwen3 and Qwen3.5 on the CPU and on Metal, at full
precision or with [4-bit weights](docs/quantisation.md), and its output is [checked against
Hugging Face Transformers](docs/correctness.md). [A long agent session](docs/session.md) shows where the
time and memory go, and [docs/decisions.md](docs/decisions.md) records the choices that shaped
the code.

`scripts/baseline.sh` checks the output against the reference and measures speed and peak
memory.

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

## Licence

[MIT](LICENSE), except `scripts/calibration.txt` and `scripts/long_prompt.json`. Those
are excerpts of the [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)
training set, which is text by Wikipedia's contributors, under [CC BY-SA
3.0](https://creativecommons.org/licenses/by-sa/3.0/). The recorded replies and reference
outputs come from Qwen3-0.6B and Qwen3.5-0.8B, by the Qwen team under Apache 2.0. The
models themselves are not in this repository.
