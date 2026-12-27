#!/bin/sh
# Runs step 1's checks on the Metal backend, against Transformers' recorded output
# and against Ember's CPU backend.
set -eu
cd "$(dirname "$0")/.."
cargo build --release --quiet
full=models/Qwen3-0.6B
small=models/Qwen3-0.6B-4bit
hybrid=models/Qwen3.5-0.8B

failed=0
check() {
    echo
    echo "ember verify $*"
    ./target/release/ember verify --backend metal "$@" || failed=1
}
check --model "$full" --reference tests/fixtures/Qwen3-0.6B
check --model "$full" --prompts scripts/long_prompt.json
for bits in 32 16 8; do
    check --model "$small" --prompts scripts/prompts.json --cache-bits $bits
    check --model "$small" --prompts scripts/long_prompt.json --cache-bits $bits
done
for bits in 32 16 8; do
    check --model "$hybrid" --reference tests/fixtures/Qwen3.5-0.8B --cache-bits $bits
done
exit $failed
