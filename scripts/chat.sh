#!/bin/sh
# Starts a chat with a model on this computer and opens it in the browser. The first
# time, it downloads Qwen3-4B in 4 bits, which is 2.3 GB, unless models/ has a 4-bit
# Qwen3 model already.
set -eu
cd "$(dirname "$0")/.."

ls models/Qwen3-*4bit/model.safetensors >/dev/null 2>&1 || {
    echo "Downloading Qwen3-4B (2.3 GB). This happens once."
    scripts/download_4b.sh
}
backend=cpu
[ "$(uname)" != Darwin ] || backend=metal
cargo build --release --example chat

if [ "$(uname)" = Darwin ]; then
    # Loading takes a moment, and the page must not open before it is there.
    (
        for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
            sleep 0.5
            if curl --silent --output /dev/null http://localhost:8091/; then
                open http://localhost:8091
                break
            fi
        done
    ) &
fi
exec target/release/examples/chat "$backend" models
