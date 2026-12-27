"""Pads the header of a safetensors file so that its data is aligned.

Ember reads weights in place, which needs them at a multiple of their size. Files
that MLX writes can start at any address. The tensors are copied unchanged.

Usage: align.py FROM TO
"""

import shutil
import struct
import sys

source, target = sys.argv[1:]
with open(source, "rb") as old, open(target, "xb") as new:
    (length,) = struct.unpack("<Q", old.read(8))
    header = old.read(length)
    header += b" " * (-length % 8)
    new.write(struct.pack("<Q", len(header)))
    new.write(header)
    shutil.copyfileobj(old, new, 1 << 24)
