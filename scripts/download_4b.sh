#!/bin/sh
# Downloads Qwen3-4B in 4-bit, as converted by mlx-community, to models/. Takes
# 2.3 GB, and twice that while it runs.
set -eu
cd "$(dirname "$0")/.."

out=models/Qwen3-4B-4bit
weights=https://huggingface.co/mlx-community/Qwen3-4B-4bit/resolve/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25
original=https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c
[ ! -e "$out/model.safetensors" ] || exit 0

mkdir -p "$out"
fetch() { # url, file
    curl --fail --location --silent --show-error --continue-at - --output "$out/$2" "$1"
}
fetch "$weights/config.json" config.json
fetch "$weights/tokenizer_config.json" tokenizer_config.json
fetch "$weights/tokenizer.json" tokenizer.json
fetch "$original/generation_config.json" generation_config.json
fetch "$weights/model.safetensors" download.safetensors

cd "$out"
shasum -a 256 -c <<SUMS
e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d  download.safetensors
aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4  tokenizer.json
SUMS
rm -f aligned.safetensors
python3 ../../scripts/align.py download.safetensors aligned.safetensors
mv aligned.safetensors model.safetensors
rm download.safetensors
