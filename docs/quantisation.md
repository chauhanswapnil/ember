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
