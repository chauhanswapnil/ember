# 4-bit weights

`ember quantise` turns a bf16 checkpoint into a 4-bit one. For Qwen3-0.6B the
files shrink from 1.2 GB (without the output matrix, which duplicates the
embeddings) to 384 MB.

## Format

Every matrix is quantised, embeddings included. In each row, every 32 weights
share a scale and a bias in 16-bit floats, and a weight is `code * scale + bias`
for a 4-bit code. That is 5 bits per weight. Normalisation weights stay in 16-bit
floats. The file layout is the one MLX uses, so mlx-lm 0.32.2 loads
Ember's file as it is, and the two engines can be compared on identical weights.

The scale and bias of a group minimise its squared error, with each weight's error
counted in proportion to the mean square of the input that it multiplies. Those
means come from running the model on `scripts/calibration.txt`, about 13,000
tokens from the WikiText-2 training set (Wikipedia text, CC BY-SA). Counting errors
this way mattered more than any other choice.

The engine unpacks each row to f32 and multiplies as before. It does not round
activations to 8 bits as llama.cpp does on the CPU: that would be faster here, but
Metal will not do it, and this path is the reference for Metal.

## Quality

Perplexity, lower is better. Both engines score the same token ids in the same
non-overlapping windows of 1,024 tokens, each from an empty 16-bit cache. The files
have no duplicated output matrix in either engine.

| Model | Size | WikiText-2 test, 32 windows | Source code, 12 windows |
| --- | --- | --- | --- |
| Full precision (llama.cpp) | 1,198 MB | 22.85 | 5.80 |
| **Ember 4-bit** | **384 MB** | **24.13** | **6.13** |
| llama.cpp Q4_0 | 382 MB | 26.15 | |
| llama.cpp Q4_K_S | 383 MB | 25.91 | |
| llama.cpp Q4_K_M | 397 MB | 25.05 | 6.19 |
| llama.cpp Q4_0, calibrated | 382 MB | 24.45 | 6.15 |
| llama.cpp Q4_K_S, calibrated | 383 MB | 23.96 | 6.25 |
| llama.cpp Q4_K_M, calibrated | 397 MB | 23.74 | 6.20 |

"Calibrated" means quantised with an importance matrix from the same calibration
text. Ember beats llama.cpp's standard 4-bit versions on both texts. Against the
calibrated ones the picture is mixed: on WikiText, Q4_K_S at the same size is 0.7%
better and Q4_K_M 1.6% better, by more than the noise, while on code Ember is
ahead of all three. The code result rests on few tokens from two files.

llama.cpp was commit `5090ef2`, on the CPU.

## Correctness

`scripts/dequantise.py` turns the 4-bit file back into 32-bit weights, which
Transformers can run. Against a reference recorded from those, Ember's 4-bit path
passes all 11 prompts of the [correctness check](correctness.md): logits within
0.00015, 256 identical greedy tokens each, and equal output with the cache on and
off. `cargo test` repeats this on a tiny model. The check uses a 32-bit cache, as
the reference does.

## The 8-bit cache

`--cache-bits 8` stores each head's key and value as whole numbers from -127 to 127
with one 32-bit scale: 132 bytes for 128 numbers instead of 256, or 52%.

Perplexity with 4-bit weights, on the M4's GPU, 2026-12-27. The change is paired, token
by token, with its standard error.

| Model | Text | Windows | 16-bit cache | 8-bit cache | Change |
| --- | --- | --- | --- | --- | --- |
| Qwen3-0.6B | WikiText-2 test | 64 of 1,024 | 24.73 | 24.90 | +0.66% ± 0.07 |
| Qwen3-0.6B | WikiText-2 test | 4 of 16,384 | 18.57 | 18.68 | +0.58% ± 0.08 |
| Qwen3-0.6B | agent session | 1 of 34,000 | 4.640 | 4.647 | +0.14% ± 0.11 |
| Qwen3-4B | agent session | 1 of 16,384 | 3.964 | 3.990 | +0.66% ± 0.11 |

The cost shows no clear growth with the length of the context. Going from full precision
to 4-bit weights costs 5.6% on WikiText, about nine times as much.

Nearly all of it comes from the keys. Qwen3 multiplies each dimension of a key by a
learned weight, and in some layers one weight is 40 times the typical one. That
dimension sets the scale and leaves the others with a few steps each. So the model
moves the weights from the keys to the queries when it loads: `balance` in
[model.rs](../src/model.rs). It uses powers of two, so no result changes unless the
cache rounds.

On the CPU, WikiText in windows of 1,024. The first four rows use 4 windows and the
rest use 8, so compare them only roughly:

| 8-bit parts | Scale for every | Balanced | Change |
| --- | --- | --- | --- |
| values | 128 | | +0.02% ± 0.02 |
| keys | 128 | no | +3.9% ± 0.8 |
| keys | 32 | no | +1.5% ± 0.5 |
| both | 32 | yes | +0.66% ± 0.14 |
| both (chosen) | 128 | yes | +0.58% ± 0.15 |
| both, but 10-bit keys | 128 | yes | +0.04% ± 0.04 |

With 10-bit keys the cost would all but vanish, for 58% of the 16-bit cache instead of
52%. They do not fit whole bytes, so they need more complicated kernels.

## What did not help

Measured on 12 windows of WikiText, where full precision scores 23.06:

| Variant | Size | Perplexity |
| --- | --- | --- |
| Chosen: groups of 32, scale and bias, weighted | 372 MB | 24.2 |
| Scale only, groups of 32, weighted | 335 MB | 25.0 |
| 6-bit embeddings, slightly different weighting | 402 MB | 24.2 |
| Passing each column's rounding error on to later columns (GPTQ) | 372 MB | 24.3 |

Quantising the embeddings to 4 bits costs only about 1% of perplexity and saves
200 MB, so they are not a special case.

## Memory

At a context of 4,096 tokens the peak is 854 MB on x86-64 Linux, all of it
counted: 373 MB of weights, 470 MB of 16-bit KV cache and about 10 MB of buffers.

## Repeat it

```sh
target/release/ember quantise --model models/Qwen3-0.6B \
    --calibration scripts/calibration.txt --out models/Qwen3-0.6B-4bit
python scripts/wikitext.py wikitext2-test.txt
target/release/ember perplexity --model models/Qwen3-0.6B-4bit \
    --text wikitext2-test.txt --windows 32
```

For llama.cpp, `scripts/token_ids.py` writes the token ids and
`scripts/llama_losses.cpp` scores them; both files say how to run them.
