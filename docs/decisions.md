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

## Metal reads the weights from the mapped file

The GPU gets a buffer over the file's own pages, so the weights are not copied.
Files have to be aligned for this, which ours are. Some that MLX writes are not:
`scripts/align.py` pads their header, once, instead of copying gigabytes of
weights into memory at every start.

## The KV cache is 16-bit, or 32-bit for checking

At 4,096 tokens the cache takes 0.47 GB in 16-bit floats and twice that in 32-bit.
The 32-bit one stays because the reference uses 32-bit floats throughout, so
`ember verify` needs it for a tight tolerance.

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
| `unicode-normalization`, `unicode-properties` | Unicode data tables that the tokeniser needs. |

There is no regular-expression engine. The tokeniser's split pattern is
hand-written and refuses to load a tokeniser that uses a different one.
