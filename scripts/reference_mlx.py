"""Records reference output for a 4-bit model with MLX, for `ember verify`.

Transformers cannot run MLX's 4-bit files, and Qwen3-4B with its weights expanded
to 32 bits is too large for a small machine. Needs mlx and mlx-lm. The 4-bit codes
stay as they are and everything else runs in 32-bit floats.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_map
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from safetensors.numpy import save_file

EVERY = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.json"))
    parser.add_argument("--new-tokens", type=int, default=32)
    args = parser.parse_args()

    model, tokenizer = load(args.model)
    widen = lambda x: x.astype(mx.float32) if mx.issubdtype(x.dtype, mx.floating) else x
    model.update(tree_map(widen, model.parameters()))

    cases, logits = [], {}
    for name, text in json.loads(args.prompts.read_text()).items():
        tokens = tokenizer.encode(text, add_special_tokens=False)
        cache = make_prompt_cache(model)
        rows = np.array(model(mx.array([tokens]), cache=cache)[0])
        assert rows.dtype == np.float32
        logits[name] = np.ascontiguousarray(rows[:, ::EVERY])
        last, steps = rows[-1], []
        for _ in range(args.new_tokens):
            second, first = np.argsort(last)[-2:]
            steps.append([int(first), float(last[first]), int(second), float(last[second])])
            last = np.array(model(mx.array([[int(first)]]), cache=cache)[0, -1])
        cases.append({"name": name, "text": text, "tokens": tokens, "greedy": steps})
        print(name, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    save_file(logits, args.out / "logits.safetensors")
    reference = {"source": {"mlx": mx.__version__}, "logits_every": EVERY, "cases": cases}
    (args.out / "reference.json").write_text(json.dumps(reference, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
