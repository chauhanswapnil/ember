# Baseline: full precision on the CPU

Recorded before any optimisation, so that later changes have something to be
compared with. Qwen3-0.6B, bf16 weights, 32-bit KV cache, commit `99e0484`.

`scripts/baseline.sh` repeats it. Each speed is the median of 5 runs, after one
that is not counted.

## M4 MacBook Pro, 16 GB

macOS 27.3, rustc 1.95.0, 2026-12-25. On mains power, with a browser open. All 11
prompts pass the [correctness check](correctness.md) on this machine too, with
logits within 0.0001.

| Prompt + new tokens | Threads | Prompt (tokens/s) | Generation (tokens/s) | Peak resident | Peak footprint |
| --- | --- | --- | --- | --- | --- |
| 512 + 128 | 4 | 126 | 47.5 | 1,355 MB | 163 MB |
| 512 + 128 | 10 | 215 | 55.6 | 1,354 MB | 162 MB |
| 3,968 + 128 (one run) | 10 | 122 | 31.4 | 2,149 MB | 959 MB |

Peak resident memory includes the pages of the model file that were read, about
1.2 GB. Peak footprint leaves them out, because the system can drop them. For the
1 GB target we use the larger figure: a model whose weights have to be read from
disk again for every token is not usable.

At a context of 4,096 tokens the 32-bit KV cache alone takes 0.94 GB.

## M1 Mac mini, 8 GB

Not recorded yet.
