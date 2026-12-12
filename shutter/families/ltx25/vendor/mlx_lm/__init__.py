"""Load the LTX-2.5 Gemma-4 text encoder from a local MLX checkpoint.

The LTX-2.5 port vendors mlx-lm's ``gemma4`` / ``gemma4_text`` model modules
(MIT, Copyright © Apple Inc.) so the engine needs no ``mlx-lm`` install. This
module replaces ``mlx_lm.load`` with the same steps for the one checkpoint the
port uses: read ``config.json``, build ``gemma4.Model``, sanitize the weight
names, quantize with the checkpoint's own settings (int8 affine, group 64),
load, and wrap ``tokenizer.json`` in a small tokenizer object.

Only encode-only use (hidden states) is supported; sampling and prompt
enhancement are not part of Shuttrr's LTX path.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from shutter.families.ltx25.vendor.mlx_lm.models.gemma4.config import ModelArgs
from shutter.families.ltx25.vendor.mlx_lm.models.gemma4.model import Model

__all__ = ["Tokenizer", "load", "load_model"]


class Tokenizer:
    """The bits of a Hugging Face tokenizer the Gemma wrapper calls."""

    def __init__(self, directory: Path):
        from tokenizers import Tokenizer as HFTokenizer

        path = Path(directory) / "tokenizer.json"
        self._tok = HFTokenizer.from_file(str(path))
        added = {a["content"]: int(a["id"]) for a in json.loads(path.read_text())["added_tokens"]}
        self.bos_token_id = added.get("<bos>")
        self.pad_token_id = added.get("<pad>")
        self.eos_token_id = added.get("<eos>")
        self.unk_token_id = added.get("<unk>")
        self.padding_side = "left"

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids) -> str:
        return self._tok.decode(list(ids))


def load_model(model_path: str | Path, lazy: bool = True) -> tuple[nn.Module, dict]:
    """Build and load the Gemma-4 checkpoint at ``model_path`` (no tokenizer)."""
    path = Path(model_path)
    config = json.loads((path / "config.json").read_text())
    args = ModelArgs.from_dict(config)
    model = Model(args)

    weights: dict[str, mx.array] = {}
    shards = sorted(path.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no safetensors in {path}")
    for shard in shards:
        weights.update(mx.load(str(shard)))

    if hasattr(model, "sanitize"):
        weights = model.sanitize(weights)

    quant = config.get("quantization") or {}
    if quant:

        def class_predicate(param_name, module):
            if not hasattr(module, "to_quantized"):
                return False
            return f"{param_name}.scales" in weights

        nn.quantize(
            model,
            group_size=int(quant.get("group_size", 64)),
            bits=int(quant.get("bits", 8)),
            mode=quant.get("mode", "affine"),
            class_predicate=class_predicate,
        )

    model.eval()
    model.load_weights(list(weights.items()), strict=True)
    del weights
    if not lazy:
        mx.eval(model.parameters())
    return model, config


def load(model_path: str | Path, lazy: bool = True):
    """``mlx_lm.load`` equivalent for the Gemma-4 encoder: (model, tokenizer)."""
    model, _config = load_model(model_path, lazy=lazy)
    return model, Tokenizer(Path(model_path))
