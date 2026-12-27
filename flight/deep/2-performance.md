# The arithmetic of speed

You can predict most of an engine's speed on paper. Doing that before you measure is
the skill that separates tuning from guessing. All figures are for Qwen3-0.6B in 4
bits on this MacBook.

## Two budgets

Every kernel spends two things: **arithmetic** (multiply-adds, counted as two
operations each) and **memory traffic** (bytes read). It takes at least as long as the
slower of the two. This is the *roofline model*:

```
time >= max( operations / peak operations per second,
             bytes / memory bandwidth )
```

The M4's memory delivers up to 120 GB/s. Apple does not publish the GPU's peak
arithmetic; estimates for the 10-core version are around 4 trillion operations per
second in 32-bit floats.

The number that decides which budget runs out is **operations per byte**. With those
two figures the balance is at about 33. Below it, memory is the limit.

## Matrices

A token uses each weight once: one multiply-add, so 2 operations, for 5 bits.

- **Writing**, one token at a time: 2 operations per 0.625 bytes is about 3 operations
  per byte. That is far below 33, so *memory-bound*.
- **Reading a prompt** in batches of 512: the weights are read once for many tokens,
  so there are hundreds of times more operations per byte. *Compute-bound*.

That is why batching prompts helps, why 4-bit weights speed up writing on a GPU, and
why they do little for reading prompts.

## Attention

For one token with `n` earlier ones, each layer and head does `n` dot products of
length 128 and then adds up `n` values of length 128:

```
28 layers x 16 heads x 128 x n x 2 = 114,688 x n multiply-adds
```

The matrices of the layers cost 440 M multiply-adds per token, whatever the context.
They are equal at **n = 3,840**. Beyond that, attention is the larger part of the
work. This is what "attention is quadratic" means in practice: each token's cost grows
with the context, so the sum over a prompt grows with its square.

The cache holds 8 x 128 keys and as many values per layer, in 16 bits: 114,688 bytes,
or 112 KiB, per token. Ember takes that memory in steps of 256 tokens as the cache fills, so
up to 255 places are empty. They cost memory but no bandwidth, since nobody reads them.

## Predict the writing speed

Bytes read per new token: 373 MB of weights plus 0.115 MB for each cached token.

| Context | Bytes per token | Limit at 120 GB/s | Measured | Share of the limit |
| --- | --- | --- | --- | --- |
| 512 | 432 MB | 278 tokens/s | 146 | 53% |
| 3,968 | 828 MB | 145 tokens/s | 94 | 65% |

`docs/metal.md` has the measurements. The share is higher with more context, because
fixed costs (starting kernels, waiting for the GPU, choosing the token on the CPU)
matter less when each token takes longer. MLX reaches 178 at 512, so there is room.

At 34,000 tokens of context the cache alone is 3.9 GB for *every* token written. Now
look at the last row of the first long table in `docs/session.md`: 18 tokens/s, where
the limit is 28. No matrix kernel can fix that. Only a smaller cache, or reading less of it, can.

## Predict the prompt speed

512 tokens at 2,413 per second. The layers take 440 M multiply-adds per token, and
attention over 256 earlier tokens on average adds 29 M:

```
2,413 x 469 M x 2 = 2.3 trillion operations per second
```

That is a bit over half of the estimated peak, which is respectable. MLX gets to about 2.8.

## Amdahl's law

If a kernel takes share `s` of the time and you make it `k` times faster, the whole
gets faster by

```
1 / (1 - s + s / k)
```

Attention took 77% of the GPU time on prompts in the first 12 turns of the recorded
session, with the first Metal version. Twice as fast:
1 / (0.23 + 0.385) = 1.63 times faster overall. Infinitely fast: 4.3 times. For
matrix multiplication, at 21%, even infinitely fast gives only 1.27. That is why the
work went into attention.

## Latency, throughput and what people feel

- **Time to first token** is reading the prompt. It hurts agents, whose prompts are
  long. Reusing the cache is by far the biggest win: 88.6% of prompt tokens in the
  recorded session never had to be read again.
- **Tokens per second** is writing. People read at about 5 to 10 tokens per second.
- **Peak memory** decides whether it runs at all. A machine that starts to swap is
  slower by orders of magnitude, not by percent.

**Try it.** Predict both speeds for Qwen3-4B before you run `bench`. You need its
`config.json`: 36 layers, 8 key-value heads and 128 numbers per head give 144 KiB of
cache per token. Its file size gives the weights. Then measure and explain the gap.
