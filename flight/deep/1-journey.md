# One token's journey

This follows the prompt "The capital of France is" through every function that
touches it, with the shapes for Qwen3-0.6B. Keep the source open next to it.

## 1. Text to ids

`Tokenizer::encode` in `src/tokenizer.rs` cuts out special tokens such as
`<|im_start|>`, then `encode_plain` normalises the text and splits it into word-like
pieces with `piece_len`. `merge` turns each piece into tokens: it starts from single
bytes and keeps joining the pair that was learnt earliest in training.

The result is five ids: `785 6722 315 9625 374`. The space belongs to the word after
it, so " capital" is one token and "capital" would be another.

## 2. Ids to vectors

`Model::hidden_states` in `src/model.rs` looks up one row of the embedding matrix per
id. The matrix has 151,936 rows of 1,024 numbers. We now have `x`, **5 x 1024**, one
row per token. This is done on the CPU even with Metal, since it only copies five rows.

`rotation` in `src/ops.rs` prepares a cosine and a sine for each position and each of
64 frequencies: **5 x 128**.

## 3. Attention, in each of 28 layers

The first half of `Layer::run`, line by line:

| Step | Shape after it | Why |
| --- | --- | --- |
| `rms_norm(x)` | 5 x 1024 | keeps numbers in a steady range, so that 28 layers can be stacked |
| `linear(key, h)` | 5 x 1024 | 8 heads of 128: what each token offers to be found by |
| `prepare_heads` on the keys | same | normalises each head, then rotates it by its position |
| `linear(value, h)` | 5 x 1024 | 8 heads of 128: what it hands over when found |
| `store` | | puts keys and values in the cache |
| `linear(query, h)`, then `prepare_heads` | 5 x 2048 | 16 heads of 128: what each token looks for |
| `attention` | 5 x 2048 | scores against the cache, softmax, weighted sum |
| `linear(attention_output)` | 5 x 1024 | mixes what the heads found |
| `add(x, ...)` | 5 x 1024 | adds it to `x` |

For the last token, " is", attention gives five weights per head that add up to 1. A
head that finds " France" important copies much of that token's value into " is".
This is the only place in the model where tokens exchange information.

## 4. Feed-forward, in each of 28 layers

`Layer::feed_forward` works on every token alone:

```
gate = linear(gate, h)          5 x 3072
up   = linear(up, h)            5 x 3072
out  = linear(down, silu(gate) * up)     back to 5 x 1024
```

`gate` decides how much of each of the 3,072 features in `up` gets through. These
three matrices hold 60% of a layer's weights, and much of what a model knows is
thought to sit here. That includes facts such as which city is a capital.

## 5. Vector to scores

Only the last token's scores are needed, so the last layer is special. It stores all five
keys and values, because later tokens will need them. Then `last_row` keeps **1 x 1024**, and
only that row goes on through attention and feed-forward. The work for the other four
would never be read. On a long prompt, skipping it saves 3%.

`Model::logits` normalises
it and multiplies by the output matrix, giving **1 x 151,936** scores. In this model
the output matrix *is* the embedding matrix ("tied" embeddings), so a score says how
much `x` looks like each token's own vector.

`argmax` takes the largest. For this prompt it is " Paris", with a chance of only 12%.

## 6. And again

" Paris" goes in as a batch of one token at position 5. Every "5" above becomes "1",
except inside `attention`, where the query meets six keys, five of them from the
cache. That is the whole difference between reading a prompt and writing a reply.

## Count the weights

| Matrix | Size | Weights |
| --- | --- | --- |
| query | 2048 x 1024 | 2.1 M |
| key, value | 1024 x 1024 each | 2.1 M |
| attention output | 1024 x 2048 | 2.1 M |
| gate, up, down | 3072 x 1024 each | 9.4 M |
| **one layer** | | **15.7 M** |
| 28 layers | | 440.4 M |
| embeddings | 151,936 x 1024 | 155.6 M |
| **whole model** | | **596 M** |

Check it against the file: 596 M weights at 5 bits each is 372.5 MB, and
`ls -l models/Qwen3-0.6B-4bit` shows 372.7 MB. The rest is normalisation weights and
the header.

**Try it.** After each step in the first half of `run`, add a line such as
`eprintln!("queries {}", backend.read(&queries)?.len());`. Run a
five-token prompt on the CPU with `--max-tokens 1`, and check every shape above. In the last layer the queries
have one row and not five. Then
do the weight count for Qwen3-4B from its `config.json`. Its file has groups of 64
weights and not 32, so it takes 4.5 bits per weight. You should get about 4,022 M
weights and 2,263 MB.
