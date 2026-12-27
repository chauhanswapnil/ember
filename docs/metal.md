# Metal

Ember's GPU backend produces the same output as the CPU backend, within the limits
in [correctness.md](correctness.md#metal). It is within 25% of the faster of
llama.cpp and MLX in three of four speed measurements. Reading a long prompt is the
one it misses.

## Compared with llama.cpp and MLX

M4 MacBook Pro, 16 GB, macOS 27.3, 2026-12-25, with other programs open. Qwen3-0.6B
in 4-bit, llama.cpp b13710, MLX 0.33.0 with mlx-lm 0.32.2. MLX runs Ember's own
weights file. `scripts/compare.sh` repeats it. M1 figures are missing: that machine
is in use for other work.

| Tokens/s | Prompt, 512 | Generation after 512 | Prompt, 3,968 | Generation after 3,968 |
| --- | --- | --- | --- | --- |
| Ember | 2,413 | 146 | 1,423 | 94 |
| MLX | 2,935 | 178 | 2,278 | 110 |
| llama.cpp Q4_0 | 2,998 | 159 | 1,909 | 97 |
| llama.cpp Q4_K_M | 2,823 | 141 | 1,836 | 92 |
| Ember against the fastest | 80% | 82% | 62% | 86% |

Ember's figures are medians of 5 runs, the others' are means of 5.

| Peak footprint | 512 + 128 | 3,968 + 128 |
| --- | --- | --- |
| Ember | 208 MB | 633 MB |
| MLX | 1,328 MB | 1,960 MB |
| llama.cpp Q4_0 | 309 MB | 1,097 MB |

The footprint leaves out the pages of a mapped file. Ember and llama.cpp map the
weights, about 0.37 GB, so add that to theirs for a fair comparison. MLX reads them
into memory of its own.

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

## The growing cache is not checked yet

The code that grows the cache on Metal was written without a Mac. It passes the type
checker for macOS and has never run. The kernels did not change. Before relying on it:

1. `cargo test` compares a cache that grows with one that has its full size at once.
2. `scripts/check_metal.sh` repeats the comparison with Transformers.
3. `scripts/sessions.sh` gives the footprint for each turn. It should follow the context
   instead of starting at 4.1 GB, and speeds should stay within noise of
   [session.md](session.md).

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
