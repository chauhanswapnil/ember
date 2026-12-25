#!/bin/sh
# Checks Ember against the recorded reference, then measures speed and peak
# memory. Close other programs first. Needs the model: scripts/download_model.sh
set -eu
cd "$(dirname "$0")/.."
model=models/Qwen3-0.6B

cargo build --release --quiet
echo "commit    $(git describe --always --dirty)"
echo "compiler  $(rustc --version)"
if [ "$(uname)" = Darwin ]; then
    echo "machine   $(sysctl -n machdep.cpu.brand_string), $(($(sysctl -n hw.memsize) >> 30)) GB, macOS $(sw_vers -productVersion)"
    fast_cores=$(sysctl -n hw.perflevel0.physicalcpu)
else
    echo "machine   $(uname -srm)"
    fast_cores=$(nproc)
fi

echo
./target/release/ember verify --model "$model" --reference tests/fixtures/Qwen3-0.6B
# Slower cores can help or hurt, so measure without them and with them.
for threads in "$fast_cores" "$(getconf _NPROCESSORS_ONLN)"; do
    echo
    ./target/release/ember bench --model "$model" --threads "$threads"
done
