#!/bin/sh
# Downloads Qwen3-0.6B to models/, at a fixed revision with checked contents.
set -eu
cd "$(dirname "$0")/.."

revision=c1899de289a04d12100db370d81485cdf75e47ca
out=models/Qwen3-0.6B
mkdir -p "$out"
for file in config.json generation_config.json tokenizer_config.json tokenizer.json model.safetensors; do
    # Resumes a partial download, and does nothing to a complete one.
    curl --fail --location --silent --show-error --continue-at - --output "$out/$file" \
        "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/$revision/$file"
done

cd "$out"
shasum -a 256 -c <<SUMS
f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b  model.safetensors
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  tokenizer.json
SUMS
