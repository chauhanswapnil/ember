#!/bin/sh
# Replays the recorded agent session on Metal: all of it with Qwen3-0.6B, and the
# first 12 turns with Qwen3-4B. Close other programs first. Needs both 4-bit
# models: see docs/quantisation.md and scripts/download_4b.sh.
set -eu
cd "$(dirname "$0")/.."
cargo build --release --quiet
replay() { # command, model, options
    command=$1 model=$2
    shift 2
    echo
    echo "ember $command, $model $*"
    ./target/release/ember "$command" --model "models/$model" --session scripts/session.json "$@"
}
replay session Qwen3-0.6B-4bit --backend metal
replay profile Qwen3-0.6B-4bit
replay session Qwen3-4B-4bit --backend metal --turns 12
replay profile Qwen3-4B-4bit --turns 12
