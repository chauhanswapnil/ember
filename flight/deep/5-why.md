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

On Metal the GPU reads the same pages with no copy. With a 512-token prompt Ember takes
573 MB in all, weights included, where llama.cpp takes 996 MB and MLX 1,329 MB.

The price: files must be aligned, so some need `scripts/align.py` first.

## Backends made of big operations

The `Backend` trait in `src/backend.rs` has no "multiply two tensors". It has whole
steps, such as "attention with this cache". A small set of tiny operations would be
more general, but then nobody could write the one-pass attention, which never stores
its scores. Large operations leave room for a backend to be clever inside.

The price: a new model with a new kind of attention needs a new operation, in every
backend.

## The speed work, including what failed

### First round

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
successes beforehand. This round ended at 1,423 tokens/s on the long prompt, 62% of MLX.

**Lesson:** change one thing, measure, and keep the table. A failed idea that is written
down saves you from trying it again.

### Second round, and a wrong guess

Our notes said that MLX was probably ahead because it multiplies 16-bit numbers where Ember
used 32-bit ones. Tried on the matrices, that made nothing faster. The real cause was that prompt
attention needed more registers than the GPU has, and kept the rest in slow memory. The hunt is
in `flight/deep/3-kernels.md`.

The long prompt now runs at 1,859 tokens/s, 81% of MLX, and all four speed measurements are
within 25% of the fastest engine. Reading the prompts of the long session below takes 37%
less time.

**Lesson:** a likely reason is still a guess until you test it, even in your own notes.

## What the long session taught

A recorded agent session of 32 turns and 34,000 tokens (`docs/session.md`) changed the
priorities:

- **The cache is the memory problem.** At the end it takes 3.9 GB, more than ten times
  the weights. At first Ember took all of it before the first turn.
- **Reuse is everything.** 88.6% of prompt tokens came from the cache.
- **Chat templates can destroy reuse.** Qwen3's template drops old thoughts when the
  user writes again. Everything after the first dropped thought must be read again.
  Four such turns took 42% of all reading time. No kernel work would have shown this.

**Lesson:** benchmarks of 512 tokens say little about real use.

## Growing the cache, and a surprise

So the first change was to take memory as the cache fills, 256 tokens at a time. The
footprint after the first turn fell from 4,130 MB to 309 MB. The output is the
same, and growing takes under 2% of the writing time.

The obvious way is to allocate a larger buffer, copy, and free the old one, one layer at a
time. On paper that needs one spare layer. On the Mac the peak *rose* to 5,719 MB,
because macOS goes on counting memory that the GPU has just used for up to a second
after it is freed. The version that stayed reserves *addresses* for the longest
conversation, which takes no memory, and makes a longer buffer over the same
pages each time. `grow_cache` in `src/metal.rs` does this.

What it does not fix is the end of a long session, which still needs 4.1 GB.

**Lesson:** measure the peak on the real machine. The sum on paper left out the system.

## The meter was wrong too

The first figure we wrote down for that change was 192 MB, not 309. macOS leaves memory
that only the GPU has used out of a program's footprint, and the newest part of the cache was
exactly that. `ember bench` once showed 162 MB where 633 MB was right. Now the CPU
writes to every new page first (`touch` in `src/metal.rs`), so macOS counts it.

llama.cpp has the same blind spot, so comparing footprints was unfair as well.
`scripts/memory_probe.c` asks the system which pages are really in memory, for any engine.

**Lesson:** when a number looks too good, check the instrument.

## The cache in 8 bits

This helps at the end of a session too: the peak fell from 4,140 MB to 2,231 MB. The price
is 0.1% to 0.7% more perplexity and replies that are about 6% slower. We had expected them to
get faster, since there is less to read. So it is an option, `--cache-bits 8`, and
not the default. How it works is in `flight/deep/4-numbers.md`.

## What comes next

Three things on the list from the long session are done: the growing cache, the 8-bit cache
and faster prompt attention. The fourth is open: reading the shortened conversation while the user
is thinking. The next step is larger models, such as Qwen3-4B, within 8 GB.

**Think about it.** Would you choose the same order? What would you measure to
argue for another? If only one part of Ember became a library for others to use, which
would you pick, and what would its functions be? Write half a page before you read
the last section of `docs/session.md`.
