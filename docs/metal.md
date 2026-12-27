# Metal

Ember's GPU backend produces the same output as the CPU backend, within the limits
in [correctness.md](correctness.md#metal). It is within 25% of the faster of
llama.cpp and MLX in three of four speed measurements. Reading a long prompt is the
one it misses.

## Compared with llama.cpp and MLX

M4 MacBook Pro, 16 GB, macOS 27.3, 2026-12-27, commit `6e96da2`, on mains power with
a load of 1.2 to 1.6. Qwen3-0.6B in 4-bit with a 16-bit cache, llama.cpp b13710, MLX
0.33.0 with mlx-lm 0.32.2. MLX runs Ember's own weights file. `scripts/compare.sh`
repeats it. M1 figures are missing: that machine is in use for other work.

| Tokens/s | Prompt, 512 | Generation after 512 | Prompt, 3,968 | Generation after 3,968 |
| --- | --- | --- | --- | --- |
| Ember | 2,485 | 155 | 1,427 | 94 |
| MLX | 2,932 | 203 | 2,285 | 113 |
| llama.cpp Q4_0 | 3,029 | 169 | 1,913 | 98 |
| llama.cpp Q4_K_M | 2,856 | 164 | 1,854 | 96 |
| Ember against the fastest | 82% | 77% | 62% | 84% |

Each figure is the median of three passes. Within a pass, Ember's are medians of 5 runs
and the others' are means of 5. Passes differed by up to 5%.

| All memory | 512 + 128 | 3,968 + 128 |
| --- | --- | --- |
| Ember | 580 MB | 1,005 MB |
| llama.cpp Q4_0 | 996 MB | 1,780 MB |
| llama.cpp Q4_K_M | 1,010 MB | 1,794 MB |
| MLX | 1,329 MB | 1,961 MB |

At 4,096 tokens Ember is therefore just over [step 2's](plan.md) 1 GB on the GPU. The CPU
backend took 854 MB, [measured on Linux](quantisation.md#memory).

MLX's figure includes freed buffers that it keeps for reuse. Without them its footprint
at 3,968 + 128 is 1,736 MB, still the second highest.

### What "all memory" counts

The peak footprint that macOS reports does not cover the same things for each engine:

| 3,968 + 128 | Footprint | Used only by the GPU | Mapped weights | All memory |
| --- | --- | --- | --- | --- |
| Ember | 632 MB | 0 | 373 MB | 1,005 MB |
| llama.cpp Q4_0 | 1,097 MB | 307 MB | 376 MB | 1,780 MB |
| MLX | 1,962 MB | 0 | 0 | 1,962 MB |

- **Mapped weights.** Ember and llama.cpp map the file, and the footprint leaves mapped
  files out. MLX reads the weights into memory of its own.
- **Memory used only by the GPU.** If a program shares its own memory with the GPU, macOS
  does not count a page until the CPU has used it too. For llama.cpp that hides its
  compute buffer. The resident size and `vmmap` miss it as well.

`scripts/memory_probe.c` asks the kernel which pages are in memory, from inside each
program, and so finds all three. The comparison of 2026-12-25 gave footprints and said to
add the weights. Ember's figure was complete, because its cache came from Metal then.
llama.cpp's was about 0.3 GB too low.

## Where the time goes

GPU time for the first 10 turns of the [agent session](session.md), with prompts of
up to 8,512 tokens, before the last change to `linear_batch`:

| Kernel | Reading prompts | Writing replies |
| --- | --- | --- |
| attention | 68% | 64% |
| matrix multiplication | 30% | 31% |
| everything else | 2% | 5% |

Attention's share grows with the context, because every new token is compared with
every earlier one. That is why the gap is widest on the long prompt.

## What was tried

| Change | Effect | Kept |
| --- | --- | --- |
| Heads that share keys and values read them once (`attend_one`) | generation after 3,968 tokens +21% | yes |
| 28 instead of 16 SIMD-groups for each of those | a further 10% | yes |
| 16 tokens per SIMD-group instead of 8 (`attend_batch`) | long prompt +29% | yes |
| Both matrices copied to threadgroup memory as 8x8 blocks (`linear_batch`) | short prompt +6%, long +3% | yes |
| 32 tokens per SIMD-group in `linear_batch` | about 5 times slower | no |
| Cache loaded straight from device memory in `attend_batch` | attention 1.7 times slower | no |
| Keys, values and queries as 8x8 blocks in `attend_batch` | 5% slower | no |
| Batches of 1,024 or 2,048 tokens | within noise | no |

## Not tried yet

- **Half precision in the products.** MLX and llama.cpp hold both sides of a product
  as 16-bit floats, and Ember holds them as 32-bit. This is the likeliest reason for
  what is left of the gap, but it has not been measured. For keys and values it loses
  nothing, because the cache is 16-bit already. For weights and activations it would
  need a wider tolerance.
- **Fewer matrices in registers in `attend_batch`.** It keeps 32 running sums per
  SIMD-group. In `linear_batch`, too many made it 5 times slower, so splitting
  attention into separate steps for scores and values, as MLX does, may be faster.
- **Working on two heads at once in `attend_batch`**, as `attend_one` does.
