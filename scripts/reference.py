"""Records reference output from Hugging Face Transformers for `ember verify`.

    python scripts/reference.py --model models/Qwen3-0.6B --out reference/Qwen3-0.6B

Runs in 32-bit floats on the CPU with the plain ("eager") attention code. With
--rounding it also runs in 64-bit floats and reports how far the 32-bit logits
are from those, which is the error that rounding alone causes.

--every N keeps the logits of every Nth token only, so that the reference is
small enough to commit.
"""

import argparse
import json
import platform
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3
from transformers.models.qwen3_5 import modeling_qwen3_5


def load(model, dtype):
    return AutoModelForCausalLM.from_pretrained(
        model, dtype=dtype, attn_implementation="eager", local_files_only=True
    ).eval()


def greedy(model, tokens, new_tokens):
    """Greedy continuation as [token, logit, runner-up, its logit] per step.

    Does not stop at end-of-text tokens, so that every case has the same length.
    """
    steps = []
    cache = None
    inputs = torch.tensor([tokens])
    for _ in range(new_tokens):
        output = model(inputs, cache=cache, use_cache=True, logits_to_keep=1)
        cache = output.cache
        values, ids = output.logits[0, -1].topk(2)
        steps.append([ids[0].item(), values[0].item(), ids[1].item(), values[1].item()])
        inputs = ids[:1].unsqueeze(0)
    return steps


def use_double_precision():
    """Removes the casts to 32-bit that the model code makes even in 64-bit mode."""

    def norm(self, x):
        scale = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * (x * scale)

    def rotary(self, x, position_ids):
        # The frequencies stay rounded to 32 bits: they are part of the model.
        angles = position_ids[..., None].double() * self.inv_freq.float().double()
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()

    def attention(module, query, key, value, attention_mask, scaling, **_):
        key = modeling_qwen3.repeat_kv(key, module.num_key_value_groups)
        value = modeling_qwen3.repeat_kv(value, module.num_key_value_groups)
        scores = query @ key.transpose(2, 3) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        weights = scores.softmax(-1)
        return (weights @ value).transpose(1, 2).contiguous(), weights

    modeling_qwen3.Qwen3RMSNorm.forward = norm
    modeling_qwen3.Qwen3RotaryEmbedding.forward = rotary
    modeling_qwen3.eager_attention_forward = attention
    use_double_precision_in_qwen3_5()


def use_double_precision_in_qwen3_5():
    """The same for Qwen3.5, which casts in many more places."""
    to_32_bit = torch.Tensor.float

    class Double:
        """Stands for the torch module, but has no 32-bit type."""

        def __getattr__(self, name):
            return torch.float64 if name in ("float", "float32") else getattr(torch, name)

    def rotary(self, x, position_ids):
        # Text has the same position in all three of the model's dimensions.
        position_ids = position_ids if position_ids.ndim == 2 else position_ids[0]
        rope = self.config.rope_parameters
        dim = int(self.config.head_dim * rope["partial_rotary_factor"])
        steps = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        inv_freq = 1.0 / rope["rope_theta"] ** steps
        angles = position_ids[..., None].double() * inv_freq.double()
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()

    modeling_qwen3_5.Qwen3_5TextRotaryEmbedding.forward = rotary
    modeling_qwen3_5.torch = Double()
    torch.Tensor.float = lambda x: x if x.dtype == torch.float64 else to_32_bit(x)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.json"))
    parser.add_argument("--new-tokens", type=int, default=256)
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--rounding", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = load(args.model, torch.float32)
    cases = []
    logits = {}
    for name, text in json.loads(args.prompts.read_text()).items():
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        logits[name] = model(torch.tensor([tokens])).logits[0].contiguous()
        steps = greedy(model, tokens, args.new_tokens)
        cases.append({"name": name, "text": text, "tokens": tokens, "greedy": steps})
        smallest_gap = min(first - second for _, first, _, second in steps)
        print(f"{name}: {len(tokens)} tokens, smallest gap between top two {smallest_gap:.1e}")

    source = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "machine": platform.machine(),
    }
    if args.rounding:
        del model
        use_double_precision()
        model = load(args.model, torch.float64)
        for case in cases:
            exact = model(torch.tensor([case["tokens"]])).logits[0]
            assert exact.dtype == torch.float64
            error = (logits[case["name"]] - exact).abs().max().item()
            print(f"{case['name']}: 32-bit logits are within {error:.1e} of 64-bit")
            source["rounding"] = max(error, source.get("rounding", 0.0))

    args.out.mkdir(parents=True, exist_ok=True)
    kept = {name: rows[:, :: args.every].contiguous() for name, rows in logits.items()}
    save_file(kept, args.out / "logits.safetensors")
    reference = {"source": source, "logits_every": args.every, "cases": cases}
    text = json.dumps(reference, ensure_ascii=False, separators=(",", ":"))
    (args.out / "reference.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
