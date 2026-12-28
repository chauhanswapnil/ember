# Follow one word

A page that replays one real reply from inside Ember. Open `index.html` in a browser; it
needs no server. The tour on it explains one word in nine short steps, for people who are
new to this.

To ask your own question, [download the model and make its 4-bit
version](../README.md#try-it), serve the page from the engine and open http://localhost:8091.
Only this computer can reach it, and nothing leaves it.

```sh
cargo run --release --example trace -- serve metal models/Qwen3-0.6B-4bit   # or cpu
```

Everything on it was recorded or measured. The engine itself is unchanged, so this costs
nothing when it isn't used: `examples/trace.rs` listens through `Model::forward_observed`.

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
