#!/bin/sh
# Starts the local chat page and opens it in the browser. Needs no internet.
set -eu
cd "$(dirname "$0")/.."
# Quick when nothing has changed.
if ! cargo build --release --offline --bins --examples; then
    [ -x target/release/examples/worker ] && [ -x target/release/examples/inspect ] || exit 1
    echo "The code does not build, so this uses the last build that worked."
fi
python=reference/engines/mlx/bin/python
[ -x "$python" ] || python=python3
if [ "$(uname)" = Darwin ]; then
    (sleep 1 && open http://127.0.0.1:8090) &
fi
exec "$python" flight/app.py
