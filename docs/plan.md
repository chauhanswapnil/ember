# Plan

The first model is Qwen3-0.6B. Development happens on an M4 MacBook Pro with
16 GB; the low-power target is an M1 Mac mini with 8 GB. The public API is
deliberately not designed yet.

All four steps are done on the M4, apart from everything that asks for the M1: that
machine is in use for other work, so its figures are missing. Results:
[correctness](correctness.md), [baseline](baseline.md),
[quantisation](quantisation.md), [Metal](metal.md) and [the long
session](session.md).

## 1. Correct on the CPU, then a baseline

Load Qwen3-0.6B, tokenise and generate, with a KV cache, checked against Hugging
Face Transformers in 32-bit floats. Done when:

- Token ids match exactly on a fixed set of prompts.
- Logits agree within a tolerance that is written down.
- 256 tokens of greedy output are identical, unless the reference's top two
  logits at the first difference are within that tolerance.
- Output with the cache on and off agrees.
- Prompt speed, generation speed and peak memory are recorded on both Macs with
  one repeatable command.

## 2. Quantise to 4 bits

Keep the full-precision path as our own reference. Quantise the embeddings too,
or show that the target holds without it. Done when:

- Peak memory is under 1 GB with a context of 4,096 tokens.
- Perplexity is no worse than llama.cpp's 4-bit version of the model at a similar
  file size, on the same tokens with the same context windows.

## 3. Metal

A GPU backend behind the same model code. Done when:

- It passes the checks of step 1 against our CPU version, with a tolerance suited
  to GPU precision.
- Prompt speed, generation speed and memory are compared with llama.cpp and MLX
  on the M1. Being within 25% of the faster one is a goal, not a condition. If we
  miss it, we explain where the time goes and move on.

## 4. Profile a long agent session

Replay a recorded session of about 32,000 tokens on the M1, including the
assistant's turns, so that every run is identical. Reuse the cache between turns.
Repeat a shorter session with a larger model, such as Qwen3-4B in 4 bits. Done
when:

- Time and memory are broken down per turn, with how much of each prompt was
  reused.
- We have written down what to optimise next and which part could become a
  library.
