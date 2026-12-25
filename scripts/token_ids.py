"""Writes a text's token ids as raw 32-bit integers, for `llama_losses`.

    python scripts/token_ids.py --model models/Qwen3-0.6B text.txt ids.u32

These are the ids that Ember uses too, so both engines score the same tokens.
"""

import argparse
from pathlib import Path

import numpy
from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--model", type=Path, required=True)
parser.add_argument("text", type=Path)
parser.add_argument("ids", type=Path)
args = parser.parse_args()

tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
text = args.text.read_bytes().decode("utf-8")
ids = tokenizer.encode(text, add_special_tokens=False).ids
numpy.array(ids, dtype="<u4").tofile(args.ids)
