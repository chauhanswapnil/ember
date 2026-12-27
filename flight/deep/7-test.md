# Test yourself

Answer out loud or on paper before you open one. If you can explain the answer to
someone else, you have it. If not, the page to read again is usually clear from the
question.

## Basics

<details>
<summary>

**1.** What does a model return for a prompt of 10 tokens?

</summary>

One row of logits per position, so 10 rows of 151,936 scores for Qwen3. To write the next token only the last row is needed, and `Logits::Last` skips the output matrix for the rest.

</details>

<details>
<summary>

**2.** Why is the reply produced one token at a time?

</summary>

Each token depends on the one before it, which is not known until it has been chosen. Speculative decoding guesses several and checks them together.

</details>

<details>
<summary>

**3.** Where in the model can one token influence another?

</summary>

Only in attention. Normalisation and the feed-forward block treat each token alone.

</details>

<details>
<summary>

**4.** What is `x = x + ...` good for?

</summary>

Each block adds a correction and information can pass by unchanged. It makes deep models trainable, and it is why `lens` can read a guess at every layer.

</details>

<details>
<summary>

**5.** What happens with temperature close to 0? And very high?

</summary>

Close to 0 it becomes greedy. Very high, all allowed tokens become equally likely.

</details>

## Attention and the cache

<details>
<summary>

**6.** Why are keys and values cached but not queries?

</summary>

A query is only used by its own token, in the step in which that token is processed. Keys and values are read by every later token.

</details>

<details>
<summary>

**7.** Could the cache be kept if the model looked ahead?

</summary>

No. An earlier token's keys and values in later layers would then change with each new token.

</details>

<details>
<summary>

**8.** How much 16-bit cache does Qwen3-0.6B need for 10,000 tokens?

</summary>

10,000 x 112 KiB, about 1.15 GB. That is three times its 4-bit weights. With `--cache-bits 8` it is 0.59 GB.

</details>

<details>
<summary>

**9.** Why divide scores by the square root of 128?

</summary>

A dot product of 128 terms has a spread that grows with the square root of 128. Without the division, softmax would pick nearly one token only.

</details>

<details>
<summary>

**10.** What does `cache.truncate(n)` do to the stored numbers?

</summary>

Nothing. It only sets the length, and the memory stays taken. Later tokens overwrite them. That is what makes undoing wrong guesses in part 6 free.

</details>

<details>
<summary>

**11.** Why did four turns of the agent session read thousands of old tokens again?

</summary>

The chat template drops the assistant's earlier thoughts when the user writes. The text then differs from what is cached, and everything after the first difference is unusable, because later keys and values depend on it.

</details>

## Speed

<details>
<summary>

**12.** Would twice as much compute at the same bandwidth help writing or reading?

</summary>

Reading the prompt, which is compute-bound. Writing would hardly change.

</details>

<details>
<summary>

**13.** At what context does attention do as much arithmetic as the layers' matrices, in Qwen3-0.6B?

</summary>

About 3,840 tokens: 440 M divided by 114,688 multiply-adds.

</details>

<details>
<summary>

**14.** Attention takes 60% of the time and becomes 3 times faster. How much faster is the whole?

</summary>

1 / (0.4 + 0.2) = 1.67 times.

</details>

<details>
<summary>

**15.** 4-bit weights make writing faster on the GPU but slower on the CPU. Why?

</summary>

On the GPU, memory is the limit and unpacking is cheap. Ember's CPU code expands each row to f32 first, and for one token that costs more than the smaller read saves.

</details>

<details>
<summary>

**16.** Why does `profile` report more total time than `session` needs?

</summary>

It waits for each kernel before it starts the next, so CPU and GPU no longer overlap, and every wait costs something.

</details>

## Numbers and tests

<details>
<summary>

**17.** Why can cache on and off be compared with `==` on the CPU but not on Metal?

</summary>

CPU kernels add in one fixed order for every batch size. The GPU uses different kernels for one token and for many, which add in different orders.

</details>

<details>
<summary>

**18.** Why must the tolerance be chosen before the comparison?

</summary>

Otherwise it can be stretched until the result passes, and then it proves nothing.

</details>

<details>
<summary>

**19.** What does a near-tie in greedy output mean?

</summary>

The best two logits are closer than the tolerance. Then either choice is acceptable, and the texts may differ afterwards without a bug.

</details>

<details>
<summary>

**20.** Which is better for a value of 100,000: f16 or bf16?

</summary>

bf16. f16 ends at 65,504. For values near 1, f16 is the more precise one.

</details>

<details>
<summary>

**21.** How many bits per weight does Ember's 4-bit format take?

</summary>

Five: 4 for the code, and 32 bits of scale and bias shared by 32 weights.

</details>

## Design

<details>
<summary>

**22.** Why map the file instead of reading it into memory?

</summary>

No copy, a quick start, and the system can drop the pages when memory is short without writing them to swap.

</details>

<details>
<summary>

**23.** Why is `attention` one big operation in `Backend`?

</summary>

So that a backend can do scores, softmax and sums in one pass and never store the scores.

</details>

<details>
<summary>

**24.** When would you add a dependency to Ember?

</summary>

When it clearly earns its place: see the table in `docs/decisions.md`. A thread pool does, because a correct one needs much unsafe code. A regular-expression engine for one fixed pattern does not.

</details>

<details>
<summary>

**25.** You have one day. Which change to Ember would help a user on an 8 GB machine the most?

</summary>

No single right answer. A strong one: run a more useful model, such as Qwen3-4B, through a long session and fix what breaks the budget. By calculation it needs 2.3 GB of weights and, with the 8-bit cache, 2.6 GB of cache. That leaves about 3 GB for the system and everything else. Growing the cache and storing it in 8 bits made this possible at all, and both are done.

</details>
