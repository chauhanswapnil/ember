# Why Ember is built this way

The story of the project so far, with what each decision cost and what the
measurements said. `docs/decisions.md` has the short form.

## Correct first, and what "correct" means

The first milestone had no speed goal. Ember had to match Hugging Face Transformers:
token ids exactly, logits within 0.0005, and 256 greedy tokens identical on 11 prompts.

Where does 0.0005 come from? Transformers was run in 32-bit and in 64-bit floats, and
its own results differ by up to 0.00011. A tolerance below that would test
rounding, not correctness. A much larger one would hide bugs. It was fixed at about four times
that *before* Ember was compared, so that it could not be fitted to the result.

**Lesson:** decide what would count as failure before you look.

This pays off later. Every optimisation since could be checked in seconds, so trying
bold rewrites was cheap.

## Weights stay in the file

The model file is *memory-mapped*: the system loads pages when they are touched and can
drop them again when memory is short, since the file still has them. Weights copied to
normal memory would have to be written to swap instead.

On Metal the GPU reads the same pages with no copy. That is why Ember's peak footprint
is 208 MB where MLX has 1,328 MB on the same weights. Add 0.37 GB of mapped weights to
Ember's for a fair comparison. It is still less than half.

The price: files must be aligned, so some need `scripts/align.py` first.

## Backends made of big operations

The `Backend` trait in `src/backend.rs` has no "multiply two tensors". It has whole
steps, such as "attention with this cache". A small set of tiny operations would be
more general, but then nobody could write the one-pass attention, which never stores
its scores. Large operations leave room for a backend to be clever inside.

The price: a new model with a new kind of attention needs a new operation, in every
backend.

## The speed work, including what failed

The first Metal version was correct and slow: 1,060 tokens/s on a 3,968-token prompt,
against 2,435 for the fastest engine measured then. Profiling showed 73 to 77% of GPU time
in attention, so that is where the work went.

| Tried | Result |
| --- | --- |
| Read shared keys and values once for both heads | writing 21% faster at 4,000 tokens |
| More SIMD-groups in one-token attention | a further 10% |
| 16 tokens instead of 8 per SIMD-group in prompt attention | long prompts 29% faster |
| 8x8 blocks laid out in threadgroup memory, matrices | short prompts 6%, long 3% |
| The same for attention | 5% *slower* |
| Read the cache straight from device memory | attention 1.7 times *slower* |
| 32 tokens per SIMD-group in matrices | 5 times *slower* |
| Larger batches | nothing |

About half of the ideas failed, and the failures looked as sensible as the
successes beforehand. The end result is 1,423 tokens/s on the long prompt, 62% of MLX. The other
three measurements are within 25% of the fastest engine.

**Lesson:** change one thing, measure, and keep the table. A failed idea that is written
down saves you from trying it again.

## What the long session taught

A recorded agent session of 32 turns and 34,000 tokens (`docs/session.md`) changed the
priorities:

- **The cache is the memory problem.** It takes 4.1 GB, eleven times the weights.
- **Reuse is everything.** 88.6% of prompt tokens came from the cache.
- **Chat templates can destroy reuse.** Qwen3's template drops old thoughts when the
  user writes again. Everything after the first dropped thought must be read again.
  Four such turns took 43% of all reading time. No kernel work would have shown this.

**Lesson:** benchmarks of 512 tokens say little about real use.

## What comes next

In order: grow the cache as it fills, an 8-bit cache, faster prompt attention, and
reading the shortened conversation while the user is thinking.

**Think about it.** Would you choose the same order? What would you measure to
argue for another? If only one part of Ember became a library for others to use, which
would you pick, and what would its functions be? Write half a page before you read
the last section of `docs/session.md`.
