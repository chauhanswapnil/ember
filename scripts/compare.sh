#!/bin/sh
# Compares Ember's Metal backend with llama.cpp and MLX on this Mac: prompt speed,
# generation speed and memory. Close other programs first.
#
# Downloads both engines into reference/engines, about 1.5 GB, and installs
# nothing outside it. Delete that folder to undo it.
#
# Needs models/Qwen3-0.6B-4bit: see docs/quantisation.md.
set -eu
cd "$(dirname "$0")/.."
cargo build --release --quiet
ember=./target/release/ember
model=models/Qwen3-0.6B-4bit
engines=$PWD/reference/engines
llama=$engines/llama-b13710
gguf_url=https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b

# All of uv's files stay in the folder too.
export UV_CACHE_DIR="$engines/uv-cache"
export UV_PYTHON_INSTALL_DIR="$engines/python"
export UV_PYTHON_PREFERENCE=only-managed
export HF_HUB_OFFLINE=1

fetch() { # url, file
    [ -e "$2" ] || { curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }
}

mkdir -p "$engines" "$llama"
if [ -z "$(find "$llama" -name llama-bench)" ]; then
    fetch https://github.com/ggml-org/llama.cpp/releases/download/b13710/llama-b13710-bin-macos-arm64.tar.gz "$engines/llama.tar.gz"
    tar -xzf "$engines/llama.tar.gz" -C "$llama"
fi
llama_bench=$(find "$llama" -name llama-bench | head -1)
fetch "$gguf_url/Qwen3-0.6B-Q4_0.gguf" "$engines/Q4_0.gguf"
fetch "$gguf_url/Qwen3-0.6B-Q4_K_M.gguf" "$engines/Q4_K_M.gguf"
(cd "$engines" && shasum -a 256 -c) <<SUMS
33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb  Q4_0.gguf
ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a  Q4_K_M.gguf
SUMS
if [ ! -x "$engines/mlx/bin/python" ]; then
    fetch https://github.com/astral-sh/uv/releases/download/0.14.0/uv-aarch64-apple-darwin.tar.gz "$engines/uv.tar.gz"
    tar -xzf "$engines/uv.tar.gz" -C "$engines"
    uv=$engines/uv-aarch64-apple-darwin/uv
    "$uv" venv --quiet --python 3.13 "$engines/mlx"
    "$uv" pip install --quiet --python "$engines/mlx/bin/python" mlx==0.33.0 mlx-lm==0.32.2
fi

clang -O2 -dynamiclib scripts/memory_probe.c -o "$engines/probe.dylib"

# Runs a command and prints its peak footprint after its output.
measure() {
    /usr/bin/time -l "$@" 2>"$engines/time.txt" || { cat "$engines/time.txt"; exit 1; }
    awk '/peak memory footprint/ {printf "peak footprint %.0f MB\n", $1/1e6}' "$engines/time.txt"
}

# Runs a command again and prints all the memory it took. The footprint leaves out
# the mapped weights and what only the GPU has used, which differs by engine.
all_memory() {
    rm -f "$engines/probe.txt"
    PROBE_OUT="$engines/probe.txt" DYLD_INSERT_LIBRARIES="$engines/probe.dylib" \
        "$@" >"$engines/probed.txt" 2>&1 || { cat "$engines/probed.txt"; exit 1; }
    cat "$engines/probe.txt"
}

echo "machine   $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) >> 30)) GB, macOS $(sw_vers -productVersion)"
echo "power     $(pmset -g batt | tr '\n\t' '  ')"
echo "load     $(uptime | sed 's/.*load averages*://')"
echo "ember $(git describe --always --dirty), llama.cpp b13710, mlx 0.33.0, mlx-lm 0.32.2"
new=128
for prompt in 512 3968; do
    echo
    echo "=== $prompt prompt tokens, then $new new tokens ==="
    echo
    echo "--- Ember"
    measure "$ember" bench --model "$model" --backend metal --prompt-tokens $prompt --new-tokens $new
    all_memory "$ember" bench --model "$model" --backend metal --prompt-tokens $prompt --new-tokens $new --runs 2
    echo "--- MLX, on Ember's weights"
    measure "$engines/mlx/bin/python" -m mlx_lm.benchmark --model "$model" -p $prompt -g $new
    all_memory "$engines/mlx/bin/python" -m mlx_lm.benchmark --model "$model" -p $prompt -g $new -n 2
    for weights in Q4_0 Q4_K_M; do
        echo "--- llama.cpp $weights"
        # Two tests, because generation has to start after a prompt.
        "$llama_bench" -m "$engines/$weights.gguf" -ngl 99 -fa on -p $prompt -n 0 -o md 2>/dev/null | tail -n +3 | head -1
        measure "$llama_bench" -m "$engines/$weights.gguf" -ngl 99 -fa on -p 0 -n $new -d $prompt -o md | sed -n '3p;$p'
        all_memory "$llama_bench" -m "$engines/$weights.gguf" -ngl 99 -fa on -p 0 -n $new -d $prompt -r 2
    done
done
