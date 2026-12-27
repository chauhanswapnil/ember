# Reading the GPU kernels

`src/kernels.metal` is the densest file in Ember. This is a guide to its four hard
kernels. Have it open next to this page.

## How a GPU wants to work

- 32 lanes run the same instruction at once. An `if` that differs between lanes costs
  both branches.
- Reading *device memory* is slow and shared by everyone. *Threadgroup memory* is
  small, at most 32 KB, and fast. *Registers* are the fastest, and there are few.
- Lanes in a SIMD-group can combine values directly with `simd_sum` and `simd_max`.
  SIMD-groups in a threadgroup share through threadgroup memory, with barriers.

So most tricks are of three kinds: read each byte of device memory once, keep every
lane busy, and don't run out of registers.

## `linear_one`: one token times a matrix

Memory-bound, so the aim is to read the weights in the simplest order.

- Each SIMD-group computes **4 outputs** at a time. It needs the same `x` for all
  four, so it reads `x` once.
- Each lane takes 16 consecutive columns, then jumps ahead by 32 x 16.
- `Weights::multiply` never expands the 4-bit codes fully. For one group of weights

```
sum of (code * scale + bias) * x  =  scale * sum(code * x)  +  bias * sum(x)
```

so the scale is applied once per chunk, and `sum(x)` is shared by the four rows.
- `arrange` puts even and odd `x` apart, because the low and high halves of a byte
  hold neighbouring weights. That way the codes need no reordering.
- At the end `simd_sum` adds up the lanes.

## `linear_batch`: many tokens times a matrix

Compute-bound, so the aim is to keep the multipliers busy.

- A threadgroup makes a tile of **64 outputs by 32 tokens**. Four SIMD-groups take a
  quarter each.
- It walks along the columns, 32 at a time. For each step, all 128 threads together
  expand the 4-bit weights and copy `x` into threadgroup memory. Every weight is
  unpacked once and used for 32 tokens.
- The multiplication uses `simdgroup_multiply_accumulate` on 8x8 blocks, which Apple's
  compiler maps to the fastest path in the hardware.
- Blocks are stored one after another, so loading one is a straight read.

Each SIMD-group keeps 8 running sums (2 x 4 blocks). Trying to do more per group was
about 5 times *slower*: the likely reason is that the registers ran out, and
the values then go to memory. The same trouble comes back in `attend_batch` below. More work per pass is only better until it no longer fits.

## `attend_one`: one query against the whole cache

The textbook version takes two passes: compute all scores, softmax them, then add up
the values. With a long cache that means storing all scores and walking twice.

Ember does it in **one pass** with a *running softmax*. Softmax divides by the total
and is safest when the highest score is subtracted first, but the highest is not known
until the end. So keep three things: `highest` so far, `total` weight and `sum` of
weighted values. For each new score:

```
higher  = max(highest, score)
rescale = exp(highest - higher)        1 unless there is a new highest
weight  = exp(score - higher)
total   = total * rescale + weight
sum     = sum   * rescale + weight * value
```

When a higher score turns up, everything so far shrinks to match. At the end the
answer is `sum / total`. Work through it by hand with scores 1, 3, 2 and check that it
equals the plain softmax.

SIMD-groups take turns at positions and combine their three results at the end with
the same rule. In the 0.6B two query heads share each key and value (in the 4B, four), so one threadgroup serves
all of them and reads the cache once. That alone made writing 21% faster after a
4,000-token prompt.

## `attend_batch`: a whole prompt against the cache

This does the same for 32 tokens at a time, as matrix products. Eight SIMD-groups work in
four pairs, and each pair takes 8 tokens. A query, key or value has 128 numbers: one of the
pair takes the first 64, and the other takes the rest.

1. Copy 32 keys to threadgroup memory. All eight SIMD-groups use them.
2. Scores: queries (8 tokens) times keys (32 positions), in 8x8 blocks. Each of the pair
   gets half of every score, because it has half of the numbers.
3. Each adds up the two halves for 4 of the tokens and runs the softmax for those.
   `visible` hides positions in a token's future.
4. Copy 32 values, multiply the weights by them, and add to the sums. Each of the pair
   again does its own 64 numbers.

The running softmax is lazier than the one above. It lets a score rise up to 16 above the
one it measures from (`HEADROOM`) before it scales the sums down. A weight is then at
most e^16, about 9 million, which a float holds easily. Scaling the rows of a block is a product with a
*diagonal* matrix, and now it is rarely needed.

### The hunt for the lost registers

An earlier version gave 16 tokens to each SIMD-group and kept 32 matrices of running sums.
It was much slower than MLX, and our guess was that MLX's 16-bit numbers were the
reason. They were not. The kernel needed more registers than there are, so the GPU kept
the rest in memory: a *stack* for every thread. Splitting each head over a pair leaves 8
sums per SIMD-group, and those fit.

Metal never says that this happens. What gave it away was the program's memory, which rose
by about 20 MB when the kernel first ran. A version that also held the queries in
registers took 23% longer for the same reason, so they are now read when they are needed.

Attention for a 3,968-token prompt went from 1,446 to 783 ms. The larger share is now
`linear_batch`, where six ideas brought nothing: they are in `docs/metal.md`.

## The three kinds of cache

The cache holds 16-bit floats, 32-bit floats or 8-bit codes, and the attention kernels are
written once for all of them. `Floats` and `Bytes` say how a row is stored, and the compiler
makes one version of the kernel for each. A row of `Bytes` ends with its scale. A dot
product with a whole row can then be done on the codes, with one multiplication by the scale at the end.

## How the CPU side drives it

In `src/metal.rs`, `record` puts kernels in a *command buffer*. Nothing runs yet. After
128 kernels, or when somebody calls `read`, the buffer goes to the GPU, and the CPU
goes on recording the next one while the GPU works. Only two
things wait. `read` does, which in a normal step happens once, for the logits. And
`grow_cache` does, about once every 256 tokens, because it moves keys and values that
a running kernel may still be using.

`profile` breaks this on purpose. It waits after each kernel to time it, so its total
is longer than a real run. Use it for shares and not for speed.

**Try it.** Rewrite the CPU's `attention` in `src/ops.rs` with the running softmax. Run
the `tiny` tests. The output is right within a small error, but the check against
Transformers has a tight tolerance: does it still pass? Does cache on/off still agree
exactly, and why?
