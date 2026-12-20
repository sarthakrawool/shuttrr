"""Kromoss's text encoder: Qwen3.5-9B (text part only), streamed layer by layer.

The reference encodes each prompt with an unpadded forward of the Qwen3.5 text model and takes the last hidden
state (all 32 decoder layers + the final norm). Layers are bf16 as released (exact); one aligned file per layer
so the encoder streams from SSD and never holds the whole 9B model. The token embedding is read row by row for
the prompt's tokens only.

The prompt goes through the Qwen chat template with thinking enabled:
    apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                        add_generation_prompt=True, enable_thinking=True)
which appends the assistant prefix and ``<think>`` (the reference's exact prompt format).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

MAX_PROMPT_TOKENS = 4096
N_LAYERS = 32


class Tokenizer:
    """The Qwen3.5-9B tokenizer with the reference chat template (transformers AutoTokenizer; no PyTorch tensors)."""

    def __init__(self, folder: Path):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(Path(folder)), local_files_only=True)

    def __call__(self, prompt: str) -> tuple[np.ndarray, bool]:
        formatted = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt or ""}], tokenize=False, add_generation_prompt=True,
            enable_thinking=True)
        ids = self.tok(formatted, add_special_tokens=True, truncation=False, return_tensors=None)["input_ids"]
        truncated = len(ids) > MAX_PROMPT_TOKENS
        ids = ids[:MAX_PROMPT_TOKENS]
        return np.array([ids], dtype=np.int32), truncated


def _use_f32_norms(layer) -> None:
    """HF Qwen3.5 RMSNorm: fp32 math with (1 + w), cast back to the input dtype. Weights are stored as (1 + w) fp32."""
    import mlx.core as mx
    import mlx.nn as nn

    class F32RMSNorm(nn.Module):
        def __init__(self, dims: int, eps: float):
            super().__init__()
            self.weight = mx.ones((dims,), mx.float32)
            self.eps = eps

        def __call__(self, x):
            return mx.fast.rms_norm(x.astype(mx.float32), self.weight, self.eps).astype(x.dtype)

    for parent, name in ((layer, "input_layernorm"), (layer, "post_attention_layernorm")):
        old = getattr(parent, name)
        setattr(parent, name, F32RMSNorm(old.weight.shape[0], old.eps))
    if not layer.is_linear:
        att = layer.self_attn
        for name in ("q_norm", "k_norm"):
            old = getattr(att, name)
            setattr(att, name, F32RMSNorm(old.weight.shape[0], old.eps))


class KromossTextEncoder:
    """Streams the 32 Qwen3.5-9B decoder layers; output [1, S, 4096] bf16 (final norm included)."""

    def __init__(self, model_dir: Path, text_config: dict, window: int = 2):
        import mlx.core as mx

        from shutter.families.drama3.mlx_lm_models.qwen3_5 import DecoderLayer, TextModelArgs

        self.dir = Path(model_dir)
        self.te_dir = self.dir / "text_encoder"
        self.args = TextModelArgs.from_dict(dict(text_config))
        self.n = int(self.args.num_hidden_layers)
        if self.n != N_LAYERS:
            raise ValueError(f"Kromoss text encoder: expected {N_LAYERS} layers, config has {self.n}")
        self.tokenizer = Tokenizer(self.dir / "tokenizer")
        self.files = [self.te_dir / f"layer-{i:02d}.safetensors" for i in range(self.n)]
        self.window = window
        fi = int(self.args.full_attention_interval)
        self.shell_linear = DecoderLayer(self.args, 0)
        self.shell_full = DecoderLayer(self.args, fi - 1)
        for sh in (self.shell_linear, self.shell_full):
            _use_f32_norms(sh)
            sh.eval()
        self._mx = mx

    def _embed(self, ids: List[int]):
        """The prompt's rows of the token embedding, read as page-aligned spans with F_NOCACHE."""
        mx = self._mx
        from shutter.families.magi2.stfile import read_rows_nocache

        raw = read_rows_nocache(str(self.te_dir / "embed.safetensors"), "embed_tokens.weight", ids)
        return mx.array(raw.view(np.uint16)).view(mx.bfloat16)[None]

    def encode(self, prompt: str, check=None):
        """(context [1, S, 4096] bf16, truncated flag) for one prompt."""
        mx = self._mx
        from shutter.families.magi2.weights import StreamedLayers

        ids, truncated = self.tokenizer(prompt)
        h = self._embed(ids[0].tolist())
        mx.eval(h)
        src = StreamedLayers(self.files, window=self.window)
        try:
            for i in range(self.n):
                layer = self.shell_full if (i + 1) % self.args.full_attention_interval == 0 else self.shell_linear
                with src.layer(i) as w:
                    layer.load_weights(list(w.items()), strict=True)
                    mask = None if layer.is_linear else ("causal" if h.shape[1] > 1 else None)
                    h = layer(h, mask=mask, cache=None)
                    mx.eval(h)
                if check:
                    check()
        finally:
            src.close()
        norm_w = mx.load(str(self.te_dir / "norm.safetensors"))["norm.weight"].astype(mx.float32)
        out = mx.fast.rms_norm(h.astype(mx.float32), norm_w, float(self.args.rms_norm_eps)).astype(mx.bfloat16)
        mx.eval(out)
        return out, truncated


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a and a[0] == "encode":
        import mlx.core as mx

        model_dir = Path(a[1])
        meta = json.loads((model_dir / "kromoss.json").read_text())
        enc = KromossTextEncoder(model_dir, meta["config"]["text_config"])
        t = time.time()
        out, truncated = enc.encode(a[2])
        o = np.array(out.astype(mx.float32))
        print({"shape": tuple(o.shape), "truncated": truncated, "seconds": round(time.time() - t, 2),
               "std": float(o.std()), "mean": float(o.mean()),
               "peak_gb": round(mx.get_peak_memory() / 2**30, 2)})
        if len(a) > 3:
            np.save(a[3], o)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
