# Metal

Ember's GPU backend produces the same output as the CPU backend, within the limits
in [correctness.md](correctness.md#metal). It is within 25% of the faster of
llama.cpp and MLX in all four speed measurements, and takes the least memory.

## Compared with llama.cpp and MLX

M4 MacBook Pro, 16 GB, macOS 27.3, 2026-12-27, commit `3f7eff2`, on mains power with
a load of 1.3 to 2.0. Qwen3-0.6B in 4-bit with a 16-bit cache, llama.cpp b13710, MLX
0.33.0 with mlx-lm 0.32.2. MLX runs Ember's own weights file. `scripts/compare.sh`
repeats it. M1 figures are missing: that machine is in use for other work.

| Tokens/s | Prompt, 512 | Generation after 512 | Prompt, 3,968 | Generation after 3,968 |
| --- | --- | --- | --- | --- |
| Ember | 2,754 | 156 | 1,859 | 95 |
| MLX | 3,027 | 204 | 2,282 | 113 |
| llama.cpp Q4_0 | 3,045 | 169 | 1,913 | 98 |
| llama.cpp Q4_K_M | 2,900 | 165 | 1,855 | 96 |
| Ember against the fastest | 90% | 76% | 81% | 84% |

Each figure is the median of three passes. Within a pass, Ember's are medians of 5 runs
and the others' are means of 5. Ember's long prompt ranged from 1,791 to 1,913 between
passes, for a reason that we don't know, and the others' by at most 1.5%.

| All memory | 512 + 128 | 3,968 + 128 |
| --- | --- | --- |
| Ember | 573 MB | 996 MB |
| llama.cpp Q4_0 | 996 MB | 1,779 MB |
| llama.cpp Q4_K_M | 1,011 MB | 1,794 MB |
| MLX | 1,329 MB | 1,962 MB |

At 4,096 tokens Ember is therefore just inside [step 2's](plan.md) 1 GB on the GPU. The
CPU backend took 854 MB, [measured on Linux](quantisation.md#memory).

MLX's figure includes freed buffers that it keeps for reuse. Without them its footprint
at 3,968 + 128 is 1,736 MB, still the second highest.

### What "all memory" counts

The peak footprint that macOS reports does not cover the same things for each engine.
Measured at `6e96da2`, before the last change to Ember:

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

GPU time for one prompt of 3,968 tokens:

| Kernel | Before (`7e7b493`) | Now (`651d80e`) |
| --- | --- | --- |
| attention | 1,446 ms | 783 ms |
| matrix multiplication | 1,234 ms | 1,204 ms |
| everything else | 96 ms | 93 ms |
| all | 2,777 ms | 2,080 ms |

The GPU never waits for the CPU: the gaps between command buffers add up to less than
2 ms. Attention's share grows with the context, because every new token is compared
with every earlier one.

### Why attention became faster

- **No stack.** The old kernel kept 32 matrices of sums in registers. The new one gives
  each half of a head to its own SIMD-group, as MLX does, and keeps 8. If registers run
  out, the GPU keeps a stack in memory for every thread. Metal has no direct sign of
  that, but the footprint shows it: a version that also held the queries in registers
  took 23 MB more and 23% more time.
- **Keys and values stay 16-bit** until they are multiplied. That loses nothing, because
  the cache holds them that way.
- **Half the softmax.** The two SIMD-groups that share a head each do it for half of the
  tokens.
- **Sums are rarely rescaled.** The running softmax used to scale everything down
  whenever a higher score turned up. Now it waits until a score is 16 higher.
- **The last layer skips what nothing reads.** Only the last token's logits are needed,
  so its other rows stop at the cache. This saves 3%, and llama.cpp and mlx-lm do it too.

## What was tried

| Change | Effect | Kept |
| --- | --- | --- |
| Heads that share keys and values read them once (`attend_one`) | generation after 3,968 tokens +21% | yes |
| 28 instead of 16 SIMD-groups for each of those | a further 10% | yes |
| Both matrices copied to threadgroup memory as 8x8 blocks (`linear_batch`) | short prompt +6%, long +3% | yes |
| Batches of 1,024 or 2,048 tokens | within noise | no |

For `attend_batch`, as its time for 3,968 tokens, each against the version before it:

| Change | Time | Kept |
| --- | --- | --- |
| Each head split between two SIMD-groups, 16-bit keys and values | -21% | yes |
| Head size fixed when the kernel is compiled | -4% | yes |
| Softmax shared by the pair, no array indexed at run time | -7% | yes |
| Queries read from memory instead of held in registers | -19% | yes |
| Barriers between loading matrices and multiplying them | -2% | yes |
| 4 or 16 SIMD-groups instead of 8 | +9%, +20% | no |
| 64 positions at a time instead of 32 | +6% | no |
| Keys transposed as they are copied, as in MLX | +19% | no |
| Cache loaded straight from device memory | +70%, on the old kernel | no |

For `linear_batch`:

| Change | Time | Kept |
| --- | --- | --- |
| Weights as 16-bit floats | +1% | no |
| Weights and activations as 16-bit floats | +0.5% | no |
| 8 SIMD-groups for 64 tokens | +2% | no |
| 64 columns at a time | +13% to +23% | no |
| Scale and bias read once per 64 columns | +6% | no |
| One weight matrix loaded at a time | +1.5% | no |

So half precision was not the reason for the gap, although we had thought so, and the
accuracy limits don't have to change for speed. Leaving out the scale and bias, which
gives wrong results, saved 7.5%. Whatever is gained there is less than that.
