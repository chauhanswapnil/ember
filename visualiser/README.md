# Follow one word

A page that replays one real reply from inside Ember. Open `index.html` in a browser; it
needs no server. The tour on it explains one word in nine short steps, for people who are
new to this.

## The chat

`scripts/chat.sh` starts a chat with a model on your computer, in `chat.html`, at
http://localhost:8091. Only this computer can reach it, and what you type stays on it. "See
how it answered" opens a reply in `index.html`.

Nothing is recorded while the model writes, so that a chat runs at full speed. When you get
to a word, `examples/chat/inside.rs` has the engine run the token before it once more, on the
conversation that is still in its cache (`Model::run_again`). So a word near the end of a long
chat doesn't need the chat to be read again. Each word gets checked: the model must choose
it again with the same score, and the attention must give the engine's own output to within
1% in every layer.

The time per word comes from the chat itself. How it splits between layers is only in the
recording below, because measuring that slows the engine.

## The recording

Everything on it was recorded or measured, by `examples/trace.rs`, which listens through
`Model::forward_observed`. That costs nothing when it isn't used.

- `record` runs the CPU backend and keeps the attention of every head, the best guess after
  every layer and the likeliest tokens. The engine does not keep attention weights, so they
  are worked out again with its own `ops::attention`. The recorder stops unless that also
  gives exactly the output that the engine had, and unless the logits equal those of a
  pass that nothing observes.
- `time` measures the same reply with nothing recorded, then again to split the time
  between layers. On Metal the split is GPU time with one kernel at a time.

To make the recording that comes with the page again:

```sh
model=models/Qwen3-0.6B-4bit
question="Tom put the keys in the red box, then moved them to the blue box. Where are the keys now?"
cargo build --release --example trace
for bits in 16 8; do
    target/release/examples/trace record $model $bits "$question" visualiser/record-$bits.js
    target/release/examples/trace time cpu $model $bits visualiser/time-$bits.js "name of the machine"
done
```

Only Qwen3 models can be recorded. Qwen3.5's recurrent layers have no attention to show.
