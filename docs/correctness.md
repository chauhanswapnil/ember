# Correctness

Ember's CPU engine matches Hugging Face Transformers on Qwen3-0.6B. Checked on
2026-12-25 on x86-64 Linux; see [baseline.md](baseline.md) for the Macs.

| Check | Result |
| --- | --- |
| Token ids, 11 prompts | identical |
| Logits at all 481 prompt positions, whole vocabulary | within 0.00012 |
| Greedy output, 256 tokens for each of 11 prompts | identical, no near-ties |
| Reference's top two logits at each greedy step | within 0.00015 |
| KV cache on and off | equal bit for bit |

The reference is Transformers 5.27.1 with PyTorch 2.16.0, in 32-bit floats with
the plain ("eager") attention code. The prompts are in
[scripts/prompts.json](../scripts/prompts.json) and cover prose, code, seven
languages, awkward Unicode and white space, and the chat and tool-call formats.

## Qwen3.5

The second family mixes recurrent layers with attention. On Qwen3.5-0.8B, whose design is
the same as that of the 4B model, the CPU engine passes the same checks with the same
tolerance (2026-12-27, x86-64 Linux):

| Check | Result |
| --- | --- |
| Token ids, 11 prompts | identical |
| Logits at all prompt positions, whole vocabulary | within 0.00025 |
| Greedy output, 256 tokens for each of 11 prompts | identical, no near-ties |
| Reference's top two logits at each greedy step | within 0.00005 |
| KV cache on and off | equal bit for bit |

Transformers' own 32-bit logits are up to 0.00022 away from its 64-bit ones here.

## Tolerance

Two correct 32-bit implementations differ, because they round in a different
order. To see by how much, `scripts/reference.py --rounding` runs Transformers in
64-bit floats as well: its own 32-bit logits are up to 0.00011 away. The
tolerance is about four times that, 0.0005, and was fixed before Ember was
compared. The smallest gap between the top two logits in any of the 2,816 greedy
steps is 0.0033, so no step is close enough to count as a near-tie.

If greedy output does differ, the check passes only if the reference's top two
logits at the first difference are within the tolerance and Ember took the
runner-up.

## Cache on and off

With the cache off, the whole sequence runs in one pass and nothing is reused.
The results are equal rather than just close because Ember's kernels add numbers
up in an order that does not depend on how many tokens run together or on the
number of threads. Keep it that way: it turns "are these close enough?" into a
yes-or-no question.

## Metal

The GPU adds numbers in a different order for one token than for many, and rounds
`exp` differently from the CPU. So it cannot be equal bit for bit, and its checks
have limits of their own:

| Cache | Logits against the reference | Cache on against off |
| --- | --- | --- |
| 32-bit | 0.0005, as for the CPU | 0.002 |
| 16-bit | 0.05 | 0.1 |
| 8-bit | 3.6 | 3.6 |

The first is unchanged. The next three were set after the first run on a GPU
failed the limit of 0.0005, once we knew why:

- **Cache on and off.** This check covers every logit at every generated position,
  and a few positions are far more sensitive than the rest. At one of them,
  Transformers' own output moves by 0.0007 when its cache is switched on. The
  largest difference on Metal was 0.001. The limit is three times what
  Transformers does.
- **16-bit cache.** A tiny difference before rounding can move a cached value to
  the next 16-bit step, which is thousands of times larger. Changing the CPU's
  cached values by a millionth moves its own logits by up to 0.019, and by 0.036
  with the cache on against off. Metal's differences were 0.018 and 0.045. The
  limits are about three times the CPU's figures.

With the 32-bit cache, one check passes with little to spare: the long prompt in 4 bits
differs by up to 0.00049. Nearly all of its large differences are at one position, 347,
which was the worst with the previous attention kernel too (0.00035). Over the 11 short
prompts and 10 other long texts, the root mean square of the differences is 4% to 10%
lower than it was. So the position magnifies rounding, and a harmless change to a kernel
could push this check over its limit.

The limits for 8 bits were set before the first run on a GPU, in the same way. A step
is up to 16 times as large, and changing cached values by a millionth moves the CPU's
own logits by up to 1.2, with the cache on or off. The greedy output then
often takes another turn, always where the top two logits were within 0.083. So a
near-tie is allowed a gap of 0.25 here, a limit added after the first GPU run, in which
the largest gap was 0.12. Metal's logits differed from the CPU's by up to 1.2, or 0.49
with the cache on against off.

Limits that wide catch only gross errors. The 32-bit check shows that the shared kernels
are right. For the cache formats, `cargo test` gives both backends the same queries,
keys and values, so that nothing has been magnified yet: attention agrees within
0.00002 with every format. What 8 bits do to quality is measured with
[perplexity](quantisation.md#the-8-bit-cache).

Qwen3.5-0.8B passes all 11 prompts within the same limits (M4, `57e8703`):

| Cache | Largest difference from Transformers | Limit |
| --- | --- | --- |
| 32-bit | 0.00037 | 0.0005 |
| 16-bit | 0.020 | 0.05 |
| 8-bit | 1.0 | 3.6 |

## Tokeniser

Beyond the prompts, Ember agrees with the `tokenizers` library, using Qwen3's own
vocabulary, on every assigned Unicode character and on 150,000 random mixtures of
scripts, symbols, white space and special tokens. The one known difference is in
where text is split around characters added after Unicode 15.1, which the library
does not know. It changed no token ids in that test.

With Qwen3.5's vocabulary, 38 of 209,878 such texts gave other ids. In 37, a combining
mark that newer versions of Unicode added comes after another mark: Ember puts the two in
the order that Unicode asks for, and the library, whose tables are older, doesn't. The
last has a character that is newer than the library's tables, and is split around it.

## Repeat it

```sh
scripts/download_model.sh
cargo build --release
target/release/ember verify --model models/Qwen3-0.6B --reference tests/fixtures/Qwen3-0.6B
```

For Qwen3.5, use `scripts/download_hybrid.sh`, `models/Qwen3.5-0.8B` and
`tests/fixtures/Qwen3.5-0.8B`.

The committed reference holds every 512th logit, to keep it small. The table above
comes from a full one, which takes about 10 minutes and 300 MB to record:

```sh
pip install -r scripts/requirements.txt
python scripts/reference.py --model models/Qwen3-0.6B --out reference/Qwen3-0.6B --rounding
```

`cargo test` runs the same checks on a tiny random model with Qwen3's structure,
so it needs no download.
