#!/bin/sh
# Downloads Qwen3.5-4B in 4-bit, as converted by mlx-community, to models/. Takes
# 3 GB, and twice that while it runs. The file also has the part for images, which
# Ember doesn't use.
set -eu
cd "$(dirname "$0")/.."

out=models/Qwen3.5-4B-4bit
from=https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/resolve/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c
[ ! -e "$out/model.safetensors" ] || exit 0

mkdir -p "$out"
fetch() { # file there, file here
    curl --fail --location --silent --show-error --continue-at - --output "$out/$2" "$from/$1"
}
fetch config.json config.json
fetch tokenizer_config.json tokenizer_config.json
fetch tokenizer.json tokenizer.json
fetch model.safetensors download.safetensors

cd "$out"
shasum -a 256 -c <<SUMS
5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db  download.safetensors
87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4  tokenizer.json
SUMS
rm -f aligned.safetensors
python3 ../../scripts/align.py download.safetensors aligned.safetensors
mv aligned.safetensors model.safetensors
rm download.safetensors
