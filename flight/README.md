# Ember on a plane

A path through inference and through this code, for about 16 hours without
internet. Each part has something to read, something to run and something to
change. Parts 1 to 4 build on each other. After those, pick what you like.

Everything runs from the top folder of the repository, on the branch `learning`.

```sh
cd ~/Desktop/personal/ember
git status            # should say: On branch learning
cargo build --release --offline --bins --examples
```

Before you change code, make a branch, so that you can always get back:

```sh
git switch -c try-something
git checkout -- src   # throws away your changes to src/
```

## What you have

The easiest way in is a page in your browser. **Chat** has every model, **Inside** shows
what a model expects at each token and layer, and **Learn**
has this guide with the source code and the papers:

```sh
flight/start.sh       # opens http://127.0.0.1:8090; Ctrl-C stops it
```

It shows the speeds after each reply. Quit it before you measure anything, because
the loaded model takes memory. In the terminal:

| Command | What it does |
| --- | --- |
| `cargo run --release --offline --example chat -- --model models/Qwen3-4B-4bit --backend metal` | chat, with speeds after each reply |
| `cargo run --release --offline --example peek -- models/Qwen3-0.6B-4bit "TEXT"` | the tokens of a text, and what the model expects after each |
| `cargo run --release --offline --example lens -- models/Qwen3-0.6B-4bit "TEXT"` | the model's best guess at every layer |
| `./target/release/ember` | lists the engine's own commands: generate, verify, bench, profile and more |

| Model | Good for |
| --- | --- |
| `models/Qwen3-0.6B` | full precision; the reference |
| `models/Qwen3-0.6B-4bit` | most experiments: small and fast |
| `models/Qwen3-4B-4bit` | conversation: noticeably smarter, and slower |
| `models/Qwen3.5-9B-GGUF` | the best answers. Runs in llama.cpp, from the page, because Ember does not support it. Takes about 7 GB of memory, so close other large programs |

Ask the 9B to explain a concept or a piece of code that you paste in. It is still a
small model and can state wrong things with confidence, so check it against the code.
"Think first" makes it reason before it answers, which is slower and often better.

To read: `docs/` in this repository, papers and Apple's Metal language manual in
`reference/reading/`, and the Rust manual with `rustup doc`.

To save battery, use the 0.6B model and avoid long benchmarks and `verify` when
you have no power socket.

---

## A plan for 16 hours

Take breaks between blocks, and skip what bores you.

| Hours | Do | Read next to it |
| --- | --- | --- |
| 1 to 2 | New to models? The ten lessons from zero, on the Learn page | the Inside page, with your own sentences |
| 3 to 4 | Parts 1 and 2: tokens, attention, and breaking the model | `flight/deep/1-journey.md` |
| 5 | Part 3: the cache | `flight/deep/2-performance.md`, with the sums done by hand |
| 6 to 7 | Part 4: quantisation | `flight/deep/4-numbers.md` |
| 8 to 10 | Part 5: the GPU | `flight/deep/3-kernels.md`, then `src/kernels.metal` itself |
| 11 to 13 | Part 6: build prompt lookup | the first sections of the speculative decoding paper |
| 14 to 16 | Why Ember is what it is, and what you would do next | `flight/deep/5-why.md`, `docs/session.md`, `flight/deep/6-field.md` |

`flight/deep/7-test.md` has 25 questions. Try some of them after each block.

---

## 1. What a language model does

A model is a function: token ids go in, and one score (a *logit*) per vocabulary
entry comes out for each position. Softmax turns the scores into probabilities.
Everything else, such as chat, "thinking" and tool calls, is text fed through that
function again and again.

**Run**

```sh
cargo run --release --offline --example peek -- models/Qwen3-0.6B-4bit "The capital of France is Paris, and the capital of"
```

The **Inside** tab of the page shows the same thing in colour, and part 2's `lens`
below it.

Read a row as "having seen everything up to this token, I expect ...". The
`chance` column is how likely the model thought this token was before it saw it.

**Try**

- A sentence with a surprising word. Watch `chance` drop there and see whether the
  next guesses recover.
- `"1 2 3 4 5 6"`, some Rust, and a sentence in another language you know. How
  are they cut into tokens? Which costs the most tokens per character?
- A fact stated twice in one text. The second time, the chances are much higher:
  the model copies from its context. This matters again in part 6.
- The same text with a trailing space. Why do the guesses get worse?

**Read** `src/tokenizer.rs`, the functions `encode`, `encode_plain` and `merge`.
Then `generate` in `src/main.rs`: a full generation loop in about 15 lines.

**Questions** (answers at the end)

1. Why does `generate` write bytes and not a `String`?
2. The vocabulary is about 151,000 tokens. Why not simply use the 256 bytes?

**Change** `pick` in `examples/sampling/mod.rs` picks from the 20 likeliest tokens. Add
`--top-p P` to the chat: keep only the likeliest tokens that together hold a share P of the
probability. Compare temperature 0, 0.7 and 1.5, with and without it.
Solution: `git apply flight/solutions/top_p.patch`.

---

## 2. Inside the model

**Read** `src/model.rs` from the bottom up: `feed_forward`, `attend`,
`hidden_states`, `run`. These are the whole of Qwen3, in one page of code. For
each token a vector of 1,024 numbers `x` flows through 28 layers, and each layer
does

```
x = x + attention(norm(x))       tokens look at earlier tokens
x = x + feed_forward(norm(x))    each token is processed on its own
```

At the end, `x` is compared with every row of the embedding matrix, and that gives
the logits.

Then read `attention` in `src/ops.rs`. In words: every token makes a *query*, a
*key* and a *value*. A query's dot products with all earlier keys, after softmax,
say how much of each earlier value to add up. Three details to find in the code:

- **Heads.** This happens 16 times in parallel with vectors of 128 numbers. Pairs
  of query heads share keys and values (*grouped-query attention*), so there are
  only 8 key-value heads.
- **Rotation** (*RoPE*). `rotate` turns queries and keys by an angle that depends
  on their position. The dot product then depends on the distance between tokens.
- **Causality.** `visible` stops a token from looking ahead.

**Run**

```sh
cargo run --release --offline --example lens -- models/Qwen3-0.6B-4bit "The capital of France is"
```

`lens` turns the unfinished `x` in each layer into guesses. Early layers guess
common words. " Paris" shows up only in the last few of the 28. Between them, this
model favours "____": it has seen many quizzes with a blank to fill in. Try
sentences where the answer should be easy, and see if it settles earlier.

**Break it.** This is the best way to learn what each part is for. Make one
change, run `peek` with the sentence from part 1 and `ember generate`, on the
CPU, then undo it with `git checkout -- src`. Predict the result first.

| Change | Where |
| --- | --- |
| No positions: comment out the `ops::rotate` line in `prepare_heads` | `src/cpu.rs` |
| Look ahead: `let visible = last_position;` | `attention` in `src/ops.rs` |
| No scaling: `let scale = 1.0;` | `attention` in `src/ops.rs` |

```sh
cargo run --release --offline -- generate --model models/Qwen3-0.6B-4bit --max-tokens 25 --prompt "The capital of France is"
```

What you should see is under "Answers". Then run
`cargo test --release --offline --test tiny` with one of them still in place, to
see how the tests catch it.

---

## 3. The KV cache, and why prompts are fast and replies slow

Keys and values of earlier tokens never change, because no token looks ahead. So
the engine keeps them, and each new token costs one row of work instead of the
whole text again. That is the KV cache. It is also most of the memory that grows.

**Read** `src/cache.rs`, `attend` in `src/cpu.rs`, and "Cache on and off" in
`docs/correctness.md`.

**Work out by hand**, then check with `bench`:

- The cache of Qwen3-0.6B takes 28 layers x 8 heads x 128 numbers x 2 (key and
  value) x 2 bytes = 112 KiB per token. How much at 4,096 tokens? At 32,768?
- Ember takes this memory in steps of 256 tokens, as the cache fills. How much does it
  take for a prompt of 5 tokens? For one of 1,000?
- Generating one token reads every weight once: about 373 MB in 4 bits. Apple
  gives 120 GB/s of memory bandwidth for the M4. What is the most tokens per second
  that could ever come out?

```sh
./target/release/ember bench --backend metal --model models/Qwen3-0.6B-4bit --prompt-tokens 512
./target/release/ember bench --backend metal --model models/Qwen3-0.6B-4bit --prompt-tokens 3968 --runs 2
```

Prompt speed is far higher than generation speed for the same arithmetic per
token. A prompt processes many tokens for each time it reads the weights, so it is
limited by *compute*. Generation reads all the weights for a single token, so it
is limited by *memory bandwidth*. Most of inference engineering follows from this
one fact.

**Change** In `generate` in `src/main.rs`, turn the cache off: keep a `Vec` with
all tokens so far, and in the loop call `cache.truncate(0)` and run all of them.
The text must stay the same. How does the time per token grow? Use the CPU, where
the outputs are equal to the last bit.

**Then change** `GROWTH` in `src/cache.rs`, the size of a step, to 8192. Run the session
below before and after, and compare its `peak MB` column in the first turns and in the last.
One of the `tiny` tests now fails, because it expects steps of 256. What `ember generate` writes
must not change. `docs/decisions.md` says why 256, and why the step does not double each time.

**In chat**, look at the line under each reply. The second message only reads what
is new, and the rest comes from the cache. Agents live or die by this: `ember session` replays a
recorded one.

```sh
./target/release/ember session --backend metal --model models/Qwen3-0.6B-4bit --session scripts/session.json --turns 10
```

---

## 4. Fewer bits

**Read** `docs/quantisation.md`, then `read_row` for `Affine` in `src/tensor.rs`,
then `Fit` in `src/quantise.rs`.

Each group of 32 weights stores a scale, a bias and 32 codes from 0 to 15. The
error this makes is measured as *perplexity*: roughly, among how many equally
likely tokens the model is choosing on average. Lower is better.

```sh
./target/release/ember perplexity --backend metal --model models/Qwen3-0.6B      --text reference/wikitext2-test.txt --windows 8
./target/release/ember perplexity --backend metal --model models/Qwen3-0.6B-4bit --text reference/wikitext2-test.txt --windows 8
```

**Change** the quantiser, make a new model, and measure it the same way:

```sh
cargo run --release --offline -- quantise --model models/Qwen3-0.6B --calibration scripts/calibration.txt --out models/experiment
```

- Bigger groups: `GROUP` = 64 in `src/quantise.rs`. What happens to the file size
  and to the perplexity?
- Forget importance: in `quantise`, replace `importance.of(input)` by
  `&vec![1.0; importance.of(input).len()]`. Now every weight's error counts the
  same.

The output folder must not exist yet, so use a new name for each. Delete them
afterwards: each takes about 370 MB.

**Question 3.** On the CPU, 4-bit generation is *slower* than full precision, though it
reads a third of the memory. Why? (`docs/baseline.md` has the numbers.)

---

## 5. The GPU

**Read** in this order:

1. `src/backend.rs`: the list of operations that a backend must have.
2. `docs/decisions.md`, the parts about Metal.
3. `src/kernels.metal`: `add`, then `rms_norm`, then `linear_one`, then
   `attend_one`. Leave the two `_batch` kernels for last.
4. `src/metal.rs`: `record`, then `linear`, then `attention`.

Words you need: a *thread* is one lane; 32 lanes run in lockstep as a
*SIMD-group*; several SIMD-groups form a *threadgroup*, which shares up to 32 KB of
fast *threadgroup memory*. `simd_sum` adds up a value over the 32 lanes. A
*barrier* makes the threads wait for each other.

**Run**

```sh
./target/release/ember profile --model models/Qwen3-0.6B-4bit --session scripts/session.json --turns 5
```

It lists the GPU time of each kernel, for prompts and for replies. Which kernel
would you speed up first? If that kernel became infinitely fast, how much faster
would the whole thing be? (That limit is *Amdahl's law*.)

**Change** one constant at a time and measure with the two `bench` commands from
part 3. Write down a prediction first.

- `ATTENTION_SIMDGROUPS` in `src/metal.rs`: 8, 16, 32.
- `BATCH_SIMDGROUPS` in the same file: 4, 16. `docs/metal.md` has our results for this one.
- `BATCH` in the Metal `impl Backend`: 64, 128, 1024.
- `KERNELS_PER_COMMAND_BUFFER`: 1, 16, 512.

Kernels are compiled when the program starts, so mistakes in `kernels.metal` show
up as an error when you run it, not when you build. For wrong buffers and sizes,
put `MTL_DEBUG_LAYER=1` before the command.

After any change to a kernel, this must pass. It takes seconds:

```sh
cargo test --release --offline --test tiny
```

---

## 6. Build a real speed-up: prompt lookup

Replies often repeat parts of the prompt: code being edited, names, quotes. So
guess that they will, and check many guesses in one pass, which costs little more
than one token (part 3 says why).

1. Take the last 3 tokens. Find where they last occurred earlier in the text.
2. Take the 8 tokens that followed there as a guess.
3. Run the newest token and the guesses in one `forward` with `Logits::All`.
4. Row `i` says what follows token `i`. Keep guesses for as long as they equal the
   model's own choice, plus the one token after them that the model chose.
5. `cache.truncate` to forget the wrong guesses.

Write it as a new file `examples/lookup.rs`.

**Done when** greedy output on the CPU is identical to plain generation, token for
token, and there are fewer passes. The mistake everyone makes is being off by one
in step 4 or 5, and "identical" catches it.

Solution: `flight/solutions/lookup.rs`, and to run it:

```sh
cargo run --release --offline --example solution-lookup -- cpu   models/Qwen3-0.6B-4bit
cargo run --release --offline --example solution-lookup -- metal models/Qwen3-0.6B-4bit
```

Then experiment: how do 2 or 5 matching tokens do? 4 or 16 guesses? A prompt whose
reply repeats nothing? With a small model making the guesses instead of a lookup,
this is *speculative decoding*.

---

## 7. Open problems

No solutions here. These are real gaps in Ember.

- **Faster 4-bit on the CPU.** For one token, `linear` unpacks each row to f32 and
  then multiplies. Instead, sum `code * x` per group, then apply the scale once,
  and the bias to the sum of `x`: see `multiply` in `kernels.metal` for the same
  idea. Measure with `bench`. Then run the tests: the cache on/off test should now
  fail. Why, and what would you give up to accept that?
- **Compare engines.** MLX runs on Ember's own weights:
  `reference/engines/mlx/bin/python -m mlx_lm.benchmark --model models/Qwen3-0.6B-4bit -p 3968 -g 128`.
  Where is Ember behind, on prompts or on replies? What does `profile` say?
  `docs/metal.md` has our own measurements and `docs/session.md` what we would try next.
- **Your own viewer.** Print which earlier tokens a head attends to. Start from
  `scores` in `attention` in `src/ops.rs`. Some heads look at the previous token,
  some at the first one, and some find earlier copies of the current word.
- **An even smaller cache.** Measure `--cache-bits` 32, 16 and 8 with `perplexity`, and 16 and 8
  with `session`. Eight bits cost a little quality, nearly all of it from the keys. Keys in
  10 bits would avoid that, but they don't fit whole bytes. How would you store them?
  `docs/quantisation.md` has our measurements.

Note down what you find, with the numbers and the commands. It is worth bringing
back.

---

## Answers

**Breaking the model** (Qwen3-0.6B, 4-bit, CPU)

- *No positions:* "the city of the country is the city of the city of the
  country". Words fit their neighbours, but the order of the sentence is gone.
  After " capital of" at the end it expects " France" again.
- *Look ahead:* `peek` looks brilliant: 99% for " of", 94% for " France". Each
  token can see the one it has to predict and copies it. While generating there is
  nothing ahead to see, and it prints only full stops. A test score that is
  suddenly far too good often has this cause.
- *No scaling:* scores are 11 times too large, so softmax puts nearly everything
  on one token. The output is grammatical in places and empty of sense: "a number
  number of a number".

**1.** A token can hold part of a character. Many emoji and rarer scripts take more
than one token, so a single token is not always valid UTF-8.

**2.** Every token costs a full pass through the model, and a cache entry. English
averages about four characters per token, so bytes would need about four times as many passes.

**3.** The CPU expands the 4-bit codes to f32 before it multiplies, and for a single
token that work is not shared with anything. Unpacking then costs more than the
smaller read saves. The GPU does the unpacking across thousands of lanes.

**Part 3, by hand.** 4,096 tokens take 0.47 GB and 32,768 take 3.8 GB. A prompt of 5
tokens gets room for 256, which is 29 MB, and one of 1,000 gets room for 1,024, or 117 MB. 120 GB/s
divided by 0.373 GB is about 320 tokens per second as an upper limit. Reading the cache
lowers it further as the context grows.

**Part 4.** On this MacBook with 8 windows, full precision scores 27.20 and the 4-bit
model 28.38. The two changes, on only 2 windows and the CPU, so for the direction
more than the exact size:

| Model | Size | Perplexity |
| --- | --- | --- |
| Full precision | 1,198 MB | 18.92 |
| 4-bit as it is | 373 MB | 19.57 |
| Groups of 64 | 335 MB | 20.47 |
| Without importance | 373 MB | 21.82 |
