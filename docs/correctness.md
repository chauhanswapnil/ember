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

## Tokeniser

Beyond the prompts, Ember agrees with the `tokenizers` library, using Qwen3's own
vocabulary, on every assigned Unicode character and on 150,000 random mixtures of
scripts, symbols, white space and special tokens. The one known difference is in
where text is split around characters added after Unicode 15.1, which the library
does not know. It changed no token ids in that test.

## Repeat it

```sh
scripts/download_model.sh
cargo build --release
target/release/ember verify --model models/Qwen3-0.6B --reference tests/fixtures/Qwen3-0.6B
```

The committed reference holds every 512th logit, to keep it small. The table above
comes from a full one, which takes about 10 minutes and 300 MB to record:

```sh
pip install -r scripts/requirements.txt
python scripts/reference.py --model models/Qwen3-0.6B --out reference/Qwen3-0.6B --rounding
```

`cargo test` runs the same checks on a tiny random model with Qwen3's structure,
so it needs no download.
