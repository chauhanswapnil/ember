# The wider field

What other engines do that Ember does not, so that you can place what you read. This
page is background knowledge and not measured in this project.

## Three kinds of engine

| | Built for | Main idea |
| --- | --- | --- |
| llama.cpp | any machine, one user | many hand-written backends and its own file format, GGUF |
| MLX | Apple Silicon | a general array library with lazy evaluation; mlx-lm adds the models |
| vLLM, SGLang, TensorRT-LLM | servers, many users | keep large GPUs full with requests from many people |

Ember is closest to the first, with a much smaller scope.

## Serving many people

- **Continuous batching.** Writing is memory-bound, so a second user's token in the same
  pass is nearly free. New requests join the running batch at every step and
  finished ones leave.
- **Paged cache.** The cache is split into blocks, like the memory of an operating
  system, so that no space is reserved for text that never comes. vLLM made this
  known as *PagedAttention*. Ember has the one-user version of this problem. Its cache
  grows as it fills but stays in one piece per layer, so that kernels need not jump from
  block to block.
- **Prefix sharing.** Requests with the same beginning, such as a system prompt, share
  its blocks.
- **Splitting prompt and writing** over different machines, because one needs compute
  and the other bandwidth.

## Making the cache smaller

- **Fewer key-value heads:** multi-query (1) and grouped-query attention (Qwen3: 8 for
  16 query heads). Decided when the model is trained.
- **Latent attention** (DeepSeek): stores a compressed form of keys and values.
- **Fewer bits:** 8 or 4 bits per value. Ember has 8, with `--cache-bits 8`.
- **Sliding windows:** some layers only see the last few thousand tokens.
- **Linear attention and state-space models:** a state of fixed size replaces the
  cache, in some or most layers. Exact recall of old text is what suffers.

## Doing less work per token

- **Speculative decoding.** A cheap guesser proposes several tokens and the large model
  checks them in one pass. The guesser can be a small model, extra heads on the model,
  or a lookup in the text, as in part 6. With greedy decoding the output is the same.
  With sampling, a careful accept-or-reject rule keeps the *distribution* the same:
  that is the core of the speculative decoding paper in your library.
- **Mixture of experts.** The feed-forward block is split into many experts, and each
  token uses a few. It needs the memory of a large model with the bandwidth of a small
  one, which suits machines with much slow memory.

## FlashAttention

The best known trick for attention, first published for training. It never writes the full table of
scores to slow memory, but works in tiles that fit in fast memory. Ember's
`attend_batch` follows the same idea: 32 positions at a time, with a running softmax.

## Choosing the next token

| Method | What it does |
| --- | --- |
| greedy | always the likeliest. Repeatable, and prone to loops |
| temperature | divides scores before softmax. Below 1 is safer, above 1 is wilder |
| top-k | only the k likeliest |
| top-p | the likeliest that together reach a share p |
| min-p | those with at least a share of the best one's probability |
| repetition penalty | lowers the score of tokens already used. Can hurt code |
| constrained decoding | removes tokens that would break a grammar, such as JSON |

## Words you will meet

| Word | Meaning |
| --- | --- |
| prefill, decode | reading the prompt, writing the reply |
| TTFT, ITL | time to first token, time between tokens |
| logits | scores before softmax |
| hidden state, residual stream | the vector `x` that runs through all layers |
| GEMM, GEMV | matrix times matrix, matrix times vector: `linear_batch`, `linear_one` |
| KV, prefix or prompt caching | keeping keys and values for reuse |
| context length | how many tokens the cache has room for |
| perplexity | how surprised a model is by a text |
| LoRA | a small trained change to a model, kept apart from its weights |
| distillation | training a small model on a large one's output |
