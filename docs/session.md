# A long agent session

What a long session costs, and what to work on next. A coding assistant works on
this repository through tools for 32 turns and ends at 34,343 tokens of context.
The conversation is scripted, but what the tools return is real. The model runs
every recorded reply token by token, so each run does the same work.

```sh
python scripts/make_session.py   # only to change the session
scripts/download_4b.sh
scripts/sessions.sh
```

All figures are from the M4 MacBook Pro with 16 GB, on Metal, with 4-bit weights and
a 16-bit cache, on 2026-12-25. M1 figures are missing: that machine is in use for
other work.

## The whole session, Qwen3-0.6B

Recorded with the first Metal version, `dc892f1`. The faster kernels were only run
on the first 12 turns.

| | |
| --- | --- |
| Prompt tokens | 503,489, of which 446,054 (88.6%) were reused from the cache |
| Splitting text into tokens | 0.2 s |
| Reading new prompt tokens | 286 s, 201 tokens/s |
| Writing replies | 202 s, 23.5 tokens/s |
| Peak footprint | 4,207 MB |

| Turn | Prompt | Reused | New | Read | Reply | Write | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 826 | 0.0% | 826 | 0.81 s | 56 | 0.42 s | 134.5 |
| 2 | 990 | 89.1% | 108 | 0.08 s | 50 | 0.38 s | 130.7 |
| 3 | 1,361 | 76.4% | 321 | 0.25 s | 101 | 0.86 s | 117.8 |
| 4 | 4,582 | 31.9% | 3,120 | 3.87 s | 115 | 1.76 s | 65.4 |
| 5 | 6,551 | 71.7% | 1,854 | 3.72 s | 115 | 2.23 s | 51.7 |
| 6 | 6,739 | 98.9% | 73 | 0.27 s | 120 | 2.56 s | 46.9 |
| 7 | 6,942 | 98.8% | 83 | 0.29 s | 105 | 2.16 s | 48.6 |
| 8 | 7,883 | 89.4% | 836 | 2.18 s | 435 | 9.95 s | 43.7 |
| **9** | 8,045 | **10.3%** | 7,219 | 11.82 s | 46 | 1.03 s | 44.5 |
| 10 | 8,512 | 95.1% | 421 | 1.23 s | 138 | 3.25 s | 42.5 |
| 11 | 8,673 | 99.7% | 23 | 0.16 s | 267 | 6.44 s | 41.4 |
| 12 | 8,954 | 99.8% | 14 | 0.16 s | 82 | 2.00 s | 40.9 |
| 13 | 10,484 | 86.2% | 1,448 | 4.65 s | 87 | 2.43 s | 35.9 |
| 14 | 12,492 | 84.6% | 1,921 | 7.14 s | 101 | 3.22 s | 31.4 |
| 15 | 14,193 | 88.7% | 1,600 | 6.76 s | 50 | 1.81 s | 27.7 |
| 16 | 14,832 | 96.0% | 589 | 2.92 s | 269 | 10.15 s | 26.5 |
| **17** | 14,964 | **53.8%** | 6,919 | 25.52 s | 49 | 1.86 s | 26.4 |
| 18 | 16,922 | 88.7% | 1,909 | 9.56 s | 59 | 2.50 s | 23.6 |
| 19 | 18,137 | 93.6% | 1,156 | 6.35 s | 143 | 6.25 s | 22.9 |
| 20 | 18,432 | 99.2% | 152 | 0.86 s | 176 | 7.82 s | 22.5 |
| 21 | 20,165 | 92.3% | 1,557 | 9.44 s | 655 | 31.63 s | 20.7 |
| **22** | 20,588 | **72.7%** | 5,624 | 30.74 s | 44 | 2.16 s | 20.3 |
| 23 | 21,315 | 96.8% | 683 | 4.54 s | 43 | 2.16 s | 19.9 |
| 24 | 22,439 | 95.2% | 1,081 | 7.35 s | 63 | 3.30 s | 19.1 |
| 25 | 24,196 | 93.0% | 1,694 | 12.03 s | 69 | 3.86 s | 17.9 |
| 26 | 26,925 | 90.1% | 2,660 | 20.76 s | 223 | 13.78 s | 16.2 |
| 27 | 27,162 | 99.9% | 14 | 0.43 s | 150 | 9.37 s | 16.0 |
| 28 | 27,326 | 99.9% | 14 | 0.44 s | 81 | 5.08 s | 16.0 |
| 29 | 27,757 | 98.7% | 350 | 2.97 s | 262 | 16.78 s | 15.6 |
| **30** | 27,934 | **73.7%** | 7,346 | 54.25 s | 57 | 3.67 s | 15.5 |
| 31 | 33,293 | 84.1% | 5,302 | 49.05 s | 64 | 4.82 s | 13.3 |
| 32 | 33,875 | 98.5% | 518 | 5.69 s | 468 | 35.85 s | 13.1 |

The footprint is between 4,145 and 4,207 MB on every turn, because the cache was
reserved for the longest turn before the first one started. It now
[grows as it fills](decisions.md#the-kv-cache-grows-by-256-positions-at-a-time), and
this table has not been recorded again since. The mapped weights,
0.37 GB, come on top.

In the four bold turns the user writes again. Qwen3's template then drops the
assistant's earlier thinking from the conversation, so everything after the first
dropped thought has to be read again. Those turns hold 47% of all new prompt tokens
and take 43% of the reading time.

## The first 12 turns, both models, with the final kernels

Commit `e5cada8`. 78.7% of the prompt tokens were reused.

| | Qwen3-0.6B, first version | Qwen3-0.6B, final | Qwen3-4B, first version | Qwen3-4B, final |
| --- | --- | --- | --- | --- |
| Reading prompts | 24.8 s | 17.4 s | 92.5 s | 78.0 s |
| Writing replies | 33.0 s | 23.8 s | 99.7 s | 76.2 s |
| New prompt tokens/s | 556 | 854 | 161 | 191 |
| Reply tokens/s | 49 | 68 | 16.4 | 21.4 |
| Peak footprint | | 1,284 MB | 1,816 MB | 1,806 MB |

GPU time by kernel, first version:

| | 0.6B prompts | 0.6B replies | 4B prompts | 4B replies |
| --- | --- | --- | --- | --- |
| attention | 77% | 73% | 53% | 58% |
| matrix multiplication | 21% | 23% | 46% | 40% |
| everything else | 2% | 4% | 1% | 2% |

## Decision: what to optimise next

Attention over a long history is where the time goes, and the cache is where the
memory goes. In this order:

1. **Grow the cache as it fills.** It takes 4.1 GB on the first turn, when 0.1 GB
   would do. This is the easiest change and alters no results. *Done on the CPU;
   written but [not yet run on Metal](metal.md#the-growing-cache-is-not-checked-yet).*
2. **An 8-bit cache.** Qwen3-4B with this whole session would need 5.1 GB of cache
   next to 2.3 GB of weights, which an 8 GB machine cannot hold. Eight bits with a
   scale per group roughly halves the cache. Writing a reply mostly reads the cache,
   so it should also get faster, but that has to be measured. It must first pass a
   perplexity test at long contexts.
3. **Faster attention for prompts.** This is the one speed that misses the goal
   against MLX. The untried ideas are in [metal.md](metal.md#not-tried-yet), with
   half precision first.
4. **Reread the shortened conversation while the user is thinking.** As soon as a
   reply ends, Ember knows what the next prompt will look like without the thoughts.
   Reading it then does not save work, but it hides up to 54 seconds of waiting, and
   the output stays exact.

Splitting text into tokens takes under 0.1% of the time and needs nothing.

## Decision: what could be a library

**The cache together with attention over it.** It decides both the time and the
memory of a long session, and it does not depend on the model: it is given queries,
keys and values and returns what attention makes of them. Its interface is already
narrow, with four operations: make one, append and attend, cut back to a shared
prefix, and report its size. All the work in the first three points above happens
behind that interface.

It is not separated yet. The storage format is about to change, so the public
interface should wait until the 8-bit cache has shown what it needs.
