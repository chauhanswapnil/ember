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

## No backend interface yet

`model.rs` says what to compute and calls the kernels in `ops.rs`. There is no
trait between them, because with one backend it would be a guess. The Metal step
will show what the interface needs.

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
| `unicode-normalization`, `unicode-properties` | Unicode data tables that the tokeniser needs. |

There is no regular-expression engine. The tokeniser's split pattern is
hand-written and refuses to load a tokeniser that uses a different one.
