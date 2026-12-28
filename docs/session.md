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

All figures are from the M4 MacBook Pro with 16 GB, on Metal, with 4-bit weights and,
unless it says otherwise, a 16-bit cache. No other Apple Silicon has
been measured.

## The whole session, Qwen3-0.6B

Commit `b2a703c`, 2026-12-27, with the cache growing as it fills. The Mac was in use and
on battery, so the times are less certain than the memory.

| | |
| --- | --- |
| Prompt tokens | 503,489, of which 446,054 (88.6%) were reused from the cache |
| Splitting text into tokens | 0.2 s |
| Reading new prompt tokens | 197 s, 292 tokens/s |
| Writing replies | 140 s, 33.8 tokens/s |
| Peak footprint | 4,140 MB |

"Peak" is the highest footprint since the start. The peaks are from commit `f3b6b91`,
which made macOS count the whole cache. Earlier versions of this page gave 192 MB after
turn 1 and 4,126 MB at the end, because the newest part of the cache was missing.

| Turn | Prompt | Reused | New | Read | Reply | Write | Tokens/s | Peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 826 | 0.0% | 826 | 0.42 s | 56 | 0.43 s | 131.1 | 309 MB |
| 2 | 990 | 89.1% | 108 | 0.08 s | 50 | 0.38 s | 130.0 | 342 MB |
| 3 | 1,361 | 76.4% | 321 | 0.22 s | 101 | 0.79 s | 128.6 | 373 MB |
| 4 | 4,582 | 31.9% | 3,120 | 3.05 s | 115 | 1.46 s | 78.7 | 746 MB |
| 5 | 6,551 | 71.7% | 1,854 | 2.67 s | 115 | 1.73 s | 66.3 | 978 MB |
| 6 | 6,739 | 98.9% | 73 | 0.25 s | 120 | 1.83 s | 65.5 | 991 MB |
| 7 | 6,942 | 98.8% | 83 | 0.32 s | 105 | 1.55 s | 67.9 | 1,020 MB |
| 8 | 7,883 | 89.4% | 836 | 1.57 s | 435 | 7.07 s | 61.5 | 1,157 MB |
| **9** | 8,045 | **10.3%** | 7,219 | 8.86 s | 46 | 0.74 s | 62.4 | 1,217 MB |
| 10 | 8,512 | 95.1% | 421 | 0.90 s | 138 | 2.31 s | 59.9 | 1,217 MB |
| 11 | 8,673 | 99.7% | 23 | 0.15 s | 267 | 4.51 s | 59.2 | 1,232 MB |
| 12 | 8,954 | 99.8% | 14 | 0.15 s | 82 | 1.47 s | 55.8 | 1,262 MB |
| 13 | 10,484 | 86.2% | 1,448 | 3.10 s | 87 | 1.76 s | 49.4 | 1,426 MB |
| 14 | 12,492 | 84.6% | 1,921 | 4.90 s | 101 | 2.30 s | 44.0 | 1,661 MB |
| 15 | 14,193 | 88.7% | 1,600 | 4.70 s | 50 | 1.18 s | 42.2 | 1,860 MB |
| 16 | 14,832 | 96.0% | 589 | 2.11 s | 269 | 6.65 s | 40.5 | 1,928 MB |
| **17** | 14,964 | **53.8%** | 6,919 | 17.02 s | 49 | 1.20 s | 40.9 | 1,982 MB |
| 18 | 16,922 | 88.7% | 1,909 | 6.39 s | 59 | 1.57 s | 37.5 | 2,184 MB |
| 19 | 18,137 | 93.6% | 1,156 | 4.60 s | 143 | 4.39 s | 32.5 | 2,310 MB |
| 20 | 18,432 | 99.2% | 152 | 0.68 s | 176 | 5.25 s | 33.5 | 2,352 MB |
| 21 | 20,165 | 92.3% | 1,557 | 6.32 s | 655 | 20.40 s | 32.1 | 2,604 MB |
| **22** | 20,588 | **72.7%** | 5,624 | 20.83 s | 44 | 1.41 s | 31.1 | 2,652 MB |
| 23 | 21,315 | 96.8% | 683 | 3.23 s | 43 | 1.42 s | 30.4 | 2,679 MB |
| 24 | 22,439 | 95.2% | 1,081 | 5.14 s | 63 | 2.15 s | 29.3 | 2,802 MB |
| 25 | 24,196 | 93.0% | 1,694 | 8.55 s | 69 | 2.63 s | 26.2 | 3,013 MB |
| 26 | 26,925 | 90.1% | 2,660 | 14.26 s | 223 | 11.74 s | 19.0 | 3,340 MB |
| 27 | 27,162 | 99.9% | 14 | 0.44 s | 150 | 5.86 s | 25.6 | 3,350 MB |
| 28 | 27,326 | 99.9% | 14 | 0.43 s | 81 | 3.37 s | 24.0 | 3,380 MB |
| 29 | 27,757 | 98.7% | 350 | 2.12 s | 262 | 11.08 s | 23.6 | 3,428 MB |
| **30** | 27,934 | **73.7%** | 7,346 | 35.31 s | 57 | 2.80 s | 20.3 | 3,483 MB |
| 31 | 33,293 | 84.1% | 5,302 | 33.90 s | 64 | 3.33 s | 19.2 | 4,089 MB |
| 32 | 33,875 | 98.5% | 518 | 4.27 s | 468 | 25.42 s | 18.4 | 4,140 MB |

The mapped weights, 0.37 GB, come on top of the footprint.

**Memory.** Before the cache could grow (`1764340`), the footprint was 4,130 MB after the
first turn and 4,195 MB at the end. A version that copied the cache to new memory
to grow it reached 5,719 MB; [decisions.md](decisions.md#the-kv-cache-grows-by-256-positions-at-a-time)
explains why.

**Speed.** Both versions replayed the whole session twice, in turns. Fixed cache: 138.3 and
135.9 s of writing. Growing cache: 140.6 and 135.5 s. The median token took equally
long. Growing during replies cost about 2.5 s in all, under 2%, and one growth
delayed its token by up to 0.35 s. Two of the four runs lost mains power for a few
seconds, so a difference of 1 or 2% beyond that cannot be ruled out.

In the four bold turns the user writes again. Qwen3's template then drops the
assistant's earlier thinking from the conversation, so everything after the first
dropped thought has to be read again. Those turns hold 47% of all new prompt tokens
and take 42% of the reading time.

## The same session with an 8-bit cache

Commit `4b04e24`, 2026-12-27, on mains power with other apps open. Each cache replayed
the whole session twice, in the order 16, 8, 8, 16 bits. The times are means of two. The
peaks are from `f3b6b91`, which counts the whole cache.

| Qwen3-0.6B | 16-bit cache | 8-bit cache | Change |
| --- | --- | --- | --- |
| Peak footprint, after turn 12 | 1,262 MB | 750 MB | -41% |
| Peak footprint, end | 4,140 MB | 2,231 MB | -46% |
| Reading new prompt tokens | 190 s | 194 s | +2% |
| Writing replies | 133 s | 140 s | +6% |

Both 8-bit runs wrote more slowly than both 16-bit runs. The difference in reading is no
larger than that between the two 16-bit runs. `ember bench` with 3,968 + 128 tokens
agrees: 1.6% slower on the prompt and 4.3% on generation. What it costs in quality is in
[quantisation.md](quantisation.md#the-8-bit-cache).

## The whole session, Qwen3-4B

Commit `5b1f68a`, 2026-12-27, with the usual apps open and 2.7 GB of swap in use before
the first run. **It needs the 8-bit cache to stay within 8 GB.**

| Qwen3-4B, 32 turns | 16-bit cache | 8-bit cache |
| --- | --- | --- |
| All memory, `scripts/memory_probe.c` | 7.7 to 8.6 GB | 5.3 GB |
| Peak footprint, end | 5,427 MB | 2,981 and 3,032 MB |
| Mapped weights, on top | 2,263 MB | 2,263 MB |
| Reading, turns 1 to 30 | 340 s | 350 and 342 s |
| Writing, turns 1 to 30 | 279 s | 287 and 284 s |

- **The 16-bit figure is a range** because the probe adds compressed and swapped memory
  to what is resident, and can count a page twice. It found 912 MB outside the footprint
  while swap grew by 911 MB.
- **Times stop at turn 30** because the timed 16-bit run was stopped in turn 31, when it
  had added more than 1 GB of swap. The run with the probe finished. One 8-bit run
  started on mains power and the others were on battery, so a difference of 1 to 3%
  proves nothing.
- **Replies slow down** from 36 tokens/s in turn 1 to 8.5 in turn 32. With 8 bits,
  attention takes 63% of the GPU's time and matrix multiplication 35%.
- **Accuracy.** With 8 bits, perplexity over one window of 34,000 tokens is 3.88. The
  same window with 16 bits ran into the swap limit too, so what 8 bits cost at this length
  is unknown. At 16,384 tokens it is [0.66%](quantisation.md#the-8-bit-cache).

Nothing has been run on a machine with 8 GB.

## The whole session, Qwen3.5-4B

Commit `57e8703`, 2026-12-27, on mains power with the usual apps open. Three in four layers
of this model keep a state of fixed size instead of a cache that grows. It fits with either
cache, and swap did not grow.

```sh
scripts/download_hybrid_4b.sh
target/release/ember session --backend metal --model models/Qwen3.5-4B-4bit \
    --session scripts/session.json
```

| 32 turns | Qwen3.5-4B, 16-bit | Qwen3.5-4B, 8-bit | Qwen3-4B, 8-bit |
| --- | --- | --- | --- |
| All memory, `scripts/memory_probe.c` | 4,979 MB | 4,400 MB | 5,295 MB |
| Footprint in that run | 1,944 MB | 1,366 MB | 3,032 MB |
| Mapped weights | 3,034 MB | 3,034 MB | 2,263 MB |
| Reading new prompt tokens | 248 s | 233 s | 407 and 417 s |
| Writing replies | 276 s | 292 s | 346 and 349 s |
| Reply tokens/s, turn 1 | 34.5 | 34.6 | 35.8 |
| Reply tokens/s, turn 32 | 11.9 | 11.0 | 8.5 |

- **Prompt reuse works as with Qwen3.** In the four turns where the conversation changes
  further back, Ember returned to a [checkpoint](decisions.md#recurrent-layers-keep-six-earlier-states)
  and reused 9.8%, 53.9%, 72.5% and 73.9% of the prompt. With Qwen3-4B, whose cache can be
  cut anywhere, it was 10.3%, 53.8%, 72.7% and 73.7%.
- **8 bits save less here**, 579 MB, because there is less cache to shrink, and replies take
  about 6% longer. What they cost in quality has not been measured for this model.
- **The weights include 667 MB for images**, which Ember doesn't use. A file without them
  should bring the totals to about 4.3 and 3.7 GB.
- **Not quite like for like.** Qwen3.5 splits the same text into about 5% more tokens, and
  the runs of Qwen3-4B were partly on battery.

## The same session with faster prompt attention

Commit `7e7b493` against `3f7eff2`, 2026-12-27, on mains power, with a 16-bit cache. For
the 0.6B model each replayed the whole session twice, in the order before, after, after,
before, and the figures are means of two. The two runs of a version differed by at most
0.3 s in total. The 4B model ran its first 12 turns once each.

| | Before | After | Change |
| --- | --- | --- | --- |
| 0.6B, reading new prompt tokens | 182.8 s | 115.8 s | -37% |
| 0.6B, writing replies | 127.8 s | 127.7 s | none |
| 0.6B, peak footprint | 4,141 MB | 4,145 MB | +4 MB |
| 0.6B, reading turn 31, with 5,302 new tokens | 30.2 s | 19.5 s | -36% |
| 4B, reading new prompt tokens | 69.2 s | 56.4 s | -19% |
| 4B, writing replies | 70.7 s | 70.7 s | none |
| 4B, peak footprint | 1,720 MB | 1,732 MB | +12 MB |

The larger model gains less, because it spends more of its time on matrix
multiplication. We have not looked for the cause of the few extra megabytes; for a single
prompt the footprint fell by 9 MB.

## The first 12 turns, both models, with the final kernels

The first Metal version is `dc892f1` and the final kernels are `e5cada8`, both on
2026-12-25, before the cache could grow. With a growing cache, at
`6e96da2`, the peaks are 1,241 MB and 1,720 MB. 78.7% of the prompt tokens were reused.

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
   would do. This is the easiest change and alters no results. *Done: the first turn
   now takes 0.3 GB.*
2. **An 8-bit cache.** Qwen3-4B with this whole session would need 5.1 GB of cache
   next to 2.3 GB of weights, which an 8 GB machine cannot hold. Eight bits with a
   scale per group roughly halves the cache. Writing a reply mostly reads the cache,
   so it should also get faster, but that has to be measured. It must first pass a
   perplexity test at long contexts. *Done, with `--cache-bits 8`: 46% less memory at
   the end and 0.1% to 0.7% more perplexity. It did not get faster on the GPU: replies
   take about 6% longer.*
3. **Faster attention for prompts.** This is the one speed that misses the goal
   against MLX. *Done: this session's prompts are now read in 37% less time, and long
   prompts run at 81% of MLX's speed instead of 62%. Half precision, our first guess,
   was not the reason: see [metal.md](metal.md#why-attention-became-faster).*
4. **Reread the shortened conversation while the user is thinking.** As soon as a
   reply ends, Ember knows what the next prompt will look like without the thoughts.
   Reading it then does not save work, but it hides up to 35 seconds of waiting, and
   the output stays exact. *Measured on a longer session: it works, but llama.cpp and
   oMLX gain as much from one extra request. See [agents.md](agents.md).*

Splitting text into tokens takes under 0.1% of the time and needs nothing.

## Decision: what could be a library

**The cache together with attention over it.** It decides both the time and the
memory of a long session, and it does not depend on the model: it is given queries,
keys and values and returns what attention makes of them. Its interface is already
narrow, with four operations: make one, append and attend, cut back to a shared
prefix, and report its size. All the work in the first three points above happens
behind that interface.

It is not separated yet. The 8-bit cache fitted behind the same four operations. The
one thing it needs from the model is that no dimension of the keys dwarfs the rest.
