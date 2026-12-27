"""Writes the WikiText-2 test set as plain text, for `ember perplexity`.

    python scripts/wikitext.py wikitext2-test.txt
"""

import sys
import urllib.request

import pyarrow.parquet

URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/"
    "wikitext-2-raw-v1/test-00000-of-00001.parquet"
)

parquet, _ = urllib.request.urlretrieve(URL)
lines = pyarrow.parquet.read_table(parquet)["text"].to_pylist()
with open(sys.argv[1], "w", encoding="utf-8", newline="") as out:
    out.write("".join(lines))
