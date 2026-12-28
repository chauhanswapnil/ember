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

With Ember on your own computer, you can [chat with a model](#try-it) and open any of its
replies on the same page.

## Try it

You need [Rust](https://www.rust-lang.org/tools/install) 1.89 or later and about 5 GB of
disk space.

```sh
git clone https://github.com/chauhanswapnil/ember
cd ember
scripts/chat.sh
```

This opens a chat in your browser. The first time, it downloads Qwen3-4B in 4 bits, which
is 2.3 GB. The model runs on your computer, and nothing you type leaves it. The page shows
the speed and the memory as the chat grows, and "See how it answered" under a reply opens
that reply in the visualiser.

To run a smaller model from the terminal, on a Mac:

```sh
scripts/download_model.sh
cargo run --release -- generate --backend metal \
    --model models/Qwen3-0.6B --prompt "The capital of France is"
```

Without `--backend metal` it runs on the CPU, which also works on Linux.

The chat offers every Qwen3 model that is in `models/`. This one is quick but weak to talk to.
To make its 4-bit version, which takes a few minutes:

```sh
cargo run --release -- quantise --model models/Qwen3-0.6B \
    --calibration scripts/calibration.txt --out models/Qwen3-0.6B-4bit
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
| `examples/chat/`, `visualiser/chat.html` | the chat: a small server on your computer, and its page |
| `examples/trace.rs`, `visualiser/index.html` | recording one reply from outside the engine; the page that shows it |

## Licence

[MIT](LICENSE), except `scripts/calibration.txt` and `scripts/long_prompt.json`. Those
are excerpts of the [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)
training set, which is text by Wikipedia's contributors, under [CC BY-SA
3.0](https://creativecommons.org/licenses/by-sa/3.0/). The recorded replies and reference
outputs come from Qwen3-0.6B and Qwen3.5-0.8B, by the Qwen team under Apache 2.0. The
models themselves are not in this repository.
