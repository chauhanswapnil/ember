#!/bin/sh
# Starts the local chat page and opens it in the browser. Needs no internet.
set -eu
cd "$(dirname "$0")/.."
[ -x target/release/examples/worker ] && [ -x target/release/examples/inspect ] || cargo build --release --offline --bins --examples
python=reference/engines/mlx/bin/python
[ -x "$python" ] || python=python3
if [ "$(uname)" = Darwin ]; then
    (sleep 1 && open http://127.0.0.1:8090) &
fi
exec "$python" flight/app.py
