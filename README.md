# Ember

Ember is an LLM inference engine for devices with little memory, written from
scratch in Rust. It starts with Apple Silicon, and an M1 Mac mini with 8 GB sets
the memory budget.

It is at an early stage. Today it runs Qwen3-0.6B on the CPU at full precision
and [matches Hugging Face Transformers](docs/correctness.md). [The
plan](docs/plan.md) says what comes next.

## Try it

Needs Rust 1.89 or later and 1.5 GB of disk space for the model.

```sh
scripts/download_model.sh
cargo run --release -- generate --model models/Qwen3-0.6B --prompt "The capital of France is"
```

`scripts/baseline.sh` checks the output against the reference and measures speed
and peak memory.

## Layout

| File | Holds |
| --- | --- |
| `src/model.rs` | Qwen3: what to compute |
| `src/ops.rs` | CPU kernels: how to compute it |
| `src/cache.rs` | the KV cache |
| `src/safetensors.rs`, `src/tensor.rs`, `src/config.rs` | reading checkpoints |
| `src/tokenizer.rs` | byte-level BPE |
| `src/verify.rs`, `src/bench.rs` | comparison with the reference; measurements |

[docs/decisions.md](docs/decisions.md) records the choices that shaped the code.
