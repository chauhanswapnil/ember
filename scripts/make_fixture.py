"""Makes the tiny random models in tests/fixtures/tiny and tiny-4bit.

    cargo build --release && python scripts/make_fixture.py

They have the same structure as Qwen3-0.6B but fit in the repository, so
`cargo test` can compare Ember with Transformers without a download. The sizes
are chosen to catch mix-ups: no two dimensions are equal, and none is a multiple
of the SIMD width. The 4-bit one needs multiples of 32. Ember quantises it, and its
reference comes from Transformers running the same weights in 32-bit floats.
"""

import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers
from tokenizers import pre_tokenizers, trainers
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX

SCRIPTS = Path(__file__).parent
OUT = SCRIPTS.parent / "tests/fixtures/tiny"
OUT_4BIT = SCRIPTS.parent / "tests/fixtures/tiny-4bit"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
# Matched as written like the special tokens, but not hidden from output.
MARKERS = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
VOCAB_SIZE = 420

PROMPTS = {
    "one-token": "a",
    "chat": "<|im_start|>user\nWhy?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "mixed": "Cafe\u0301 don't  cost 12.50€\n\n\tif x:  北京 👍🏽 ",
    # Longer than a batch, so that it is split. Every digit is a token.
    "long": "".join(str(i * i) for i in range(70)),
}


def make_tokenizer(corpus):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE - 20,
        initial_alphabet=sorted(pre_tokenizers.ByteLevel.alphabet()),
        show_progress=False,
    )
    tokenizer.train_from_iterator(corpus, trainer)
    tokenizer.add_tokens(
        [AddedToken(token, special=True, normalized=False) for token in SPECIAL]
        + [AddedToken(token, special=False, normalized=False) for token in MARKERS]
    )
    return tokenizer


def make_model(**sizes):
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB_SIZE,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        **sizes,
        max_position_embeddings=1024,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        tie_word_embeddings=True,
        # Large enough for every part of the model to affect the output.
        initializer_range=0.2,
        eos_token_id=VOCAB_SIZE - 1,
    )
    model = Qwen3ForCausalLM(config)
    for name, parameter in model.named_parameters():
        # Norm weights start at 1, which would hide a missing multiplication.
        if "norm" in name:
            torch.nn.init.uniform_(parameter, 0.5, 1.5)
    return model.to(torch.bfloat16)


def random_texts(count):
    """Strings that mix the kinds of character the split pattern tells apart."""
    rng = random.Random(0)
    parts = (
        "a Z the ing é e\u0301 ß ſ İ 北 京 한 ᄒ\u1161 ก\u0e33 ि क 1 9 ² ½ Ⅷ ٣ . , ! -- _ { }); € 👍 🏽 "
        "\u200d \ufe0f \u0301 ' 's 'S 'ſ 't 'Re 'VE 'm 'lL 'd ''"
    ).split(" ")
    parts += [" ", "  ", "\n", "\r\n", "\r", "\t", "\u00a0", "\u3000", "\u2028", "\x0b", "\x85"]
    parts += [" ", "\n", " "] * 4 + SPECIAL + MARKERS + ["<|im_", "|>"]
    return ["".join(rng.choices(parts, k=rng.randint(1, 14))) for _ in range(count)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((SCRIPTS / "prompts.json").read_text())
    tokenizer = make_tokenizer([*prompts.values(), *PROMPTS.values()])
    tokenizer.save(str(OUT / "tokenizer.json"), pretty=False)
    make_model(hidden_size=44, intermediate_size=106, head_dim=10).save_pretrained(OUT)

    texts = random_texts(600)
    encodings = [[text, tokenizer.encode(text, add_special_tokens=False).ids] for text in texts]
    lines = ",\n".join(json.dumps(encoding, ensure_ascii=False) for encoding in encodings)
    (OUT / "encodings.json").write_text(f"[{lines}]\n")

    with tempfile.TemporaryDirectory() as scratch:
        scratch = Path(scratch)
        (scratch / "prompts.json").write_text(json.dumps(PROMPTS))
        (scratch / "calibration.txt").write_text("\n".join(prompts.values()))
        record_reference(OUT, OUT, scratch)

        full = scratch / "full"
        make_model(hidden_size=64, intermediate_size=160, head_dim=16).save_pretrained(full)
        shutil.copy(OUT / "tokenizer.json", full)
        shutil.rmtree(OUT_4BIT, ignore_errors=True)
        run(SCRIPTS.parent / "target/release/ember", "quantise", "--model", full,
            "--calibration", scratch / "calibration.txt", "--out", OUT_4BIT)
        dequantised = scratch / "dequantised"
        run(sys.executable, SCRIPTS / "dequantise.py", "--model", OUT_4BIT, "--out", dequantised)
        record_reference(dequantised, OUT_4BIT, scratch)


def record_reference(model, out, scratch):
    run(sys.executable, SCRIPTS / "reference.py", "--rounding", "--model", model,
        "--out", out / "reference", "--prompts", scratch / "prompts.json")


def run(*command):
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
