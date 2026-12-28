# Decisions

## Weights stay in the mapped file

The bf16 weights are used in place from the memory-mapped checkpoint and widened
to f32 as they are multiplied, which is exact. Converting them on load would
double their size to 2.4 GB. It would also turn clean pages, which the system can
drop and read again, into pages that have to be swapped.

## Results do not depend on batching or threads

Every sum is accumulated in a fixed order, so the KV cache gives exactly the same
output as no cache, at any batch size and thread count. The cost is that a kernel
cannot reorder additions for speed without changing all paths together.

## A backend is a set of whole operations

`model.rs` says what to compute through the `Backend` trait: multiply by a weight
matrix, normalise, prepare heads, attend, and a few more. Both backends run the
same model code. The operations are this large because Metal needs them to be: a
kernel that normalises and rotates in one go reads the data once, and attention
never has to store its scores. A tensor belongs to its backend, so that a GPU can
queue work and only wait when the logits are read.

Looking up embeddings stays on the CPU. It copies one row per token.

## The Metal kernels are compiled when the program starts

The source is built into the binary, and the system compiles it. Compiling them
ahead of time needs Xcode, while the rest only needs the command-line tools.

Only the kernels that a model and its cache use are prepared. `attend_batch` is prepared
for one head size, which made it 4% faster.

## Metal reads the weights from the mapped file

The GPU gets a buffer over the file's own pages, so the weights are not copied.
Files have to be aligned for this, which ours are. Some that MLX writes are not:
`scripts/align.py` pads their header, once, instead of copying gigabytes of
weights into memory at every start.

## The KV cache is 16-bit, with 8 bits to save memory and 32 for checking

At 4,096 tokens the cache takes 0.47 GB in 16-bit floats and twice that in 32-bit.
The 32-bit one stays because the reference uses 32-bit floats throughout, so
`ember verify` needs it for a tight tolerance.

The 8-bit one roughly halves the memory again, for a [small loss of
quality](quantisation.md#the-8-bit-cache) and slightly slower replies on Metal, so it is
a choice (`--cache-bits 8`) and not the default.

- **One scale for each head's key and value.** A score is then one product of whole rows
  and a multiplication by the scale. Once the keys are balanced, a scale for every 32
  numbers was no better.
- **The scale sits at the end of its row.** Growing or cutting back the cache then works
  as it does for floats, with no second buffer to keep in step.

## The KV cache grows by 256 positions at a time

Reserving a full-length conversation up front took 4.1 GB on the first turn of a long
session. Now a cache starts with room for 256 positions and is extended to the next
multiple of 256 that holds the tokens about to run, up to its limit. A long prompt
therefore grows it once.

- **A fixed step, not a doubling.** Doubling can leave half the memory unused. The
  usual reason for it is that a fixed step copies too often, but writing a token
  already reads the whole cache once. One copy every 256 tokens therefore stays a small
  and roughly constant share of the work at any length. Up to 255 positions go
  unused, which is 29 MB for Qwen3-0.6B.
- **One block of memory per layer, not a chain of blocks.** A chain would never copy,
  but every attention kernel would have to cross from block to block.
- **On the CPU the allocation is extended in place** and each head's history is moved
  within it, so growing needs no second copy of the keys and values.
- **On Metal it grows in place too.** Addresses are reserved up to the cache's limit,
  which takes no memory, and each growth makes a longer buffer over the same pages.
  Copying to new buffers looked simpler, with one layer's cache as the expected extra.
  In a 34,000-token session it took 1.5 GB extra instead: macOS counts memory that
  the GPU has just used for some time after it is freed, up to a second, and nothing
  that we tried made it let go sooner.
- **The CPU writes to every new page first.** Otherwise macOS leaves the pages that only
  the GPU uses out of the footprint. `ember bench` then reported 162 MB instead of
  633 MB. It takes no extra memory, because the GPU brings in the whole buffer anyway,
  and no time that we could measure over a full session.
- **Cutting the cache back keeps its memory.** In an agent session the next prompt
  usually fills it again.

Measured on 4 cores of x86-64 Linux, with Qwen3-0.6B in 4 bits and a 16-bit cache:

| | Before | After |
| --- | --- | --- |
| Peak resident, a short reply with `--max-tokens 32000` | 4,110 MB | 438 MB |
| Peak resident, the same reply with `--max-tokens 256` | 438 MB | 438 MB |

| Growing by 256 positions, all layers | Time |
| --- | --- |
| from 1,024 | 28 ms |
| from 4,096 | 54 ms |
| from 16,384 | 169 ms |
| from 32,768 | 326 ms |

The peak while growing was the size of the new cache, with nothing on top. For the M4,
see [session.md](session.md#the-whole-session-qwen3-06b).

## Recurrent layers keep six earlier states

Three in four layers of Qwen3.5 have a state of fixed size instead of a cache that grows.
It can't be cut back: once a token has been mixed in, nothing takes it out. But an agent's
next prompt often changes the end of the conversation, and without an earlier state to
return to, all of it would have to be read again.

So a copy of the states is kept from 8 tokens before the end of each prompt, because a chat
template may rewrite its last few tokens. Cutting the cache back goes to the latest copy
that still fits. There are at most six. When there is no room, the one goes whose loss
leaves the smallest gap, which keeps them spread over the whole conversation.

Calculated, not measured, for the recorded session of 32 turns, where a cache that can be
cut back anywhere has to read 57,435 tokens:

| Copies | Tokens to read | Memory, Qwen3.5-4B |
| --- | --- | --- |
| 0 | 101,858 | 0 MB |
| 2 | 77,747 | 106 MB |
| 3 | 63,909 | 159 MB |
| 4 | 58,285 | 212 MB |
| **6** | **57,467** | **318 MB** |
| 8 | 57,467 | 424 MB |

Dropping the oldest copy instead would need eight to do as well: with six it reads 86,902.

## One hand-vectorised loop

The multiply loop in `ops.rs` uses the vector types in `simd.rs`. As a plain loop,
its speed changed by up to ten times with the code around it. Everything else is
left to the compiler.

## Dependencies

| Crate | Why not our own |
| --- | --- |
| `rayon` | A correct work-stealing thread pool needs a lot of unsafe code. Replace it if profiling shows that handing out work costs much. |
| `serde_json` | Only for reading model files. |
| `memmap2`, `libc` | Thin wrappers over system calls. |
| `objc2`, `objc2-foundation`, `objc2-metal` | Generated bindings to Apple's interfaces, only on macOS. |
| `block2` | Part of the same bindings, so it was in the build already. It keeps the cache's memory mapped until Metal lets go of it. |
| `unicode-normalization`, `unicode-properties` | Unicode data tables that the tokeniser needs. |

There is no regular-expression engine. The tokeniser's split pattern is
hand-written and refuses to load a tokeniser that uses a different one.

## The chat never changes what was said

Qwen3's chat template with thinking turned off puts an empty thinking block before a reply,
and takes it out again once there is a next question. `examples/chat` leaves it in. The
conversation then only gets longer, which has two advantages: only the new question has to
be read, not the last reply again, and the cache still holds exactly what every earlier word
was chosen from, so any of them can be looked into.

The price is a prompt that differs a little from what the model was trained on. In four
short chats with Qwen3-4B, on the M4, the answers with and without the block were about as
good as each other. That is too few to prove that it makes no difference.

The chat keeps a 16-bit cache and stops at 8,192 tokens. That is 1.2 GB for Qwen3-4B, which
with its weights makes 3.5 GB. It always takes the most likely token, so a reply can be
repeated exactly.
