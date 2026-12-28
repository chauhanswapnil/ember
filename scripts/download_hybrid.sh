#!/bin/sh
# Downloads Qwen3.5-0.8B to models/, at a fixed revision with checked contents. It has
# the design of Qwen3.5-4B and is small enough to compare with Transformers.
set -eu
cd "$(dirname "$0")/.."

revision=2fc06364715b967f1860aea9cf38778875588b17
out=models/Qwen3.5-0.8B
from=https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/$revision
mkdir -p "$out"
fetch() { # file there, file here
    # Resumes a partial download, and does nothing to a complete one.
    curl --fail --location --silent --show-error --continue-at - --output "$out/$2" "$from/$1"
}
fetch config.json config.json
fetch tokenizer_config.json tokenizer_config.json
fetch tokenizer.json tokenizer.json
fetch model.safetensors-00001-of-00001.safetensors model.safetensors

cd "$out"
shasum -a 256 -c <<SUMS
04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696  model.safetensors
5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42  tokenizer.json
SUMS
