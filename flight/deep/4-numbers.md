# Numbers in few bits

## Floating point in one table

A float is a sign, an exponent (how large) and a mantissa (how precise).

| Format | Bits | Exponent | Mantissa | Largest | Precision near 1 |
| --- | --- | --- | --- | --- | --- |
| f32 | 32 | 8 | 23 | 3.4 x 10^38 | 0.0000001 |
| bf16 | 16 | 8 | 7 | 3.4 x 10^38 | 0.008 |
| f16 | 16 | 5 | 10 | 65,504 | 0.001 |

bf16 is the top half of an f32: `Bf16::to_f32` in `src/tensor.rs` is a shift by 16.
It has the range of f32 and little precision, which suits training. f16 is more
precise but overflows easily. Ember keeps weights as they come (bf16), and
the cache in f16, where the values are known to be moderate. The cache can also use 8-bit
whole numbers: see below.

## Why additions go in a fixed order

Floating-point addition is not associative. In f32,
`(100000000 + 1) - 100000000` gives 0 and `(100000000 - 100000000) + 1` gives 1. So a
sum depends on the order, and two correct engines differ slightly.

Ember's CPU code always adds in the same order, however many tokens run together: see
`dot` in `src/ops.rs`. Element `i` goes to lane `i % 16`. The benefit is that "cache on
equals cache off" can be tested with `==`. The price is that some optimisations are
not allowed, since they would reorder a sum. The GPU does reorder, so its tests need
tolerances, and `docs/correctness.md` explains how those were chosen.

## Quantising by hand

Take 4 weights, 2-bit codes (0 to 3), and the simplest rule: cover the whole range.

```
weights   -0.9   0.1   0.3   0.6
bias  = lowest                   = -0.9
scale = (0.6 - -0.9) / 3         =  0.5
codes = round((w - bias) / scale) =  0  2  2  3
back  = code * scale + bias      = -0.9  0.1  0.1  0.6
```

One weight is off by 0.2 and the others are exact. Two improvements, both in `Fit` in
`src/quantise.rs`:

- **Cover less than the full range.** Clipping one outlier gives all the others finer
  steps. `best` tries eight ranges.
- **Refine.** With the codes fixed, the best scale and bias are a linear regression of
  the weights on the codes: `refined`. Then new codes, and again.

## Not every error matters equally

What counts is the error in the *output*, which is the sum of `error * x`. An error on
a weight whose input is usually near zero does no harm. So the calibration text is
run once, the mean square of each input is recorded, and errors are weighted by it.

This mattered more than any other choice. On two windows of WikiText, perplexity went
from 21.82 without it to 19.57 with it, at the same size. Full precision has 18.92.

## The cache in 8 bits, and one loud number

`--cache-bits 8` stores the 128 numbers of a key or value as whole numbers from -127 to
127, and one scale for all: `write` for `i8` in `src/ops.rs`. That is 132 bytes and not 256.

The scale is the largest number divided by 127. So one large number makes the steps
coarse for all the others:

```
row 1     0.9   0.5  -0.7   0.2      scale 0.9 / 127 = 0.007    codes 127  71  -99  28
row 2    40     0.5  -0.7   0.2      scale  40 / 127 = 0.31     codes 127   2   -2   1
```

In row 2 the small numbers come back as 0.63, -0.63 and 0.31. This really happens: in some
layers Qwen3 gives one dimension of its keys 40 times the usual weight.

The way out costs nothing. A score is a sum of `query * key`, so you may divide a dimension
of the keys by 32 and multiply the same one of the queries by 32. The scores stay the same, and
queries are never stored. `balance` in `src/model.rs` does this when the model loads, with powers
of two, because those change only a float's exponent and so lose nothing. In a small test
it cut the damage from the keys from about +4% perplexity to well under 1%.

What is left is 0.1% to 0.7% more perplexity. Going from full precision to 4-bit
weights costs about 6%.

## What perplexity says

For every token of a text, take the probability the model gave to the token that
really came. Perplexity is `exp` of the average of `-ln(probability)`. If the model
always gave 1/20 to the right token, it is 20.

Compare only on the same text, the same windows and the same tokeniser. Our numbers for
2, 8 and 32 windows differ a lot from each other because the *text* differs, and the
ranking is what carries over. A lower perplexity also does not promise better
chats: it is a cheap measure of damage, not of usefulness.

## The families you will read about

| Name | Idea |
| --- | --- |
| Scale and bias per group | Ember, MLX, llama.cpp's Q4_1 |
| Scale only | llama.cpp's Q4_0 |
| K-quants (Q4_K_M) | groups of groups: the scales themselves are quantised, and important layers get more bits |
| GPTQ | passes each weight's rounding error on to later weights. In Ember it did not help |
| AWQ | rescales columns so that important ones round better |
| Codebooks (some 2-bit formats) | codes point into a table of values instead of a straight line |

**Try it.** Write a test in `src/quantise.rs` that quantises 32 numbers of your own
with `Fit::best`, prints codes and errors, and compares equal importance with one weight
counting 100 times.
