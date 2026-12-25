"""Turns a 4-bit checkpoint into a 32-bit one that Transformers can load.

    python scripts/dequantise.py --model models/Qwen3-0.6B-4bit --out models/Qwen3-0.6B-4bit-as-f32

Recording a reference from the result shows whether Ember computes with 4-bit
weights correctly, apart from what quantising does to the model's quality.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def dequantise(tensors, group):
    out = {}
    for name, tensor in tensors.items():
        prefix = name.removesuffix(".weight")
        if f"{prefix}.scales" in tensors:
            shifts = torch.arange(0, 32, 4)
            codes = (tensor.long()[..., None] >> shifts & 15).flatten(1).float()
            scales, biases = (
                tensors[f"{prefix}.{kind}"].float().repeat_interleave(group, dim=1)
                for kind in ("scales", "biases")
            )
            out[name] = codes * scales + biases
        elif not name.endswith((".scales", ".biases")):
            out[name] = tensor.float()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads((args.model / "config.json").read_text())
    group = config.pop("quantization")["group_size"]
    args.out.mkdir(parents=True)
    tensors = dequantise(load_file(args.model / "model.safetensors"), group)
    save_file(tensors, args.out / "model.safetensors", metadata={"format": "pt"})
    (args.out / "config.json").write_text(json.dumps(config))
    for path in args.model.glob("*token*.json"):
        shutil.copy(path, args.out)


if __name__ == "__main__":
    main()
