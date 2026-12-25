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

### 4-bit weights and 16-bit cache

Commit `dc892f1`, same machine and day, with other apps open. The kernels changed
between the two baselines, so the full-precision figures are repeated here.

| Weights | Prompt + new tokens | Threads | Prompt (tokens/s) | Generation (tokens/s) | Peak resident | Peak footprint |
| --- | --- | --- | --- | --- | --- | --- |
| bf16 | 512 + 128 | 4 | 115 | 43.3 | 1,282 MB | 88 MB |
| bf16 | 512 + 128 | 10 | 215 | 51.5 | 1,283 MB | 88 MB |
| 4-bit | 512 + 128 | 4 | 116 | 24.0 | 462 MB | 87 MB |
| 4-bit | 512 + 128 | 10 | 212 | 32.9 | 465 MB | 90 MB |
| 4-bit | 3,968 + 128 (one run) | 10 | 115 | 22.3 | 862 MB | 487 MB |

At a context of 4,096 tokens the peak is 862 MB, under the 1 GB target.

4-bit generation is slower than full precision. The CPU expands every row to f32
before it multiplies, and for a single token that costs more than reading less
memory saves. The CPU path is the reference for the others, so we have left it.

## M1 Mac mini, 8 GB

Not measured. That machine is in use for other work.
