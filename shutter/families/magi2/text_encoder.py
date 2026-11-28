"""MAGI-2's text encoder: Qwen3.5-27B (text part only), streamed layer by layer.

MAGI-2 uses ``hidden_states[-3]`` of ``Qwen3_5TextModel`` (``skip_layer=2``): the output of decoder
layer 61 of 64, before the final norm. So only embed + layers 0..61 are needed (the vision tower,
the last two layers, the final norm, the MTP head and lm_head are never used).

Weights stay bf16 as released (exact); one aligned file per layer so a 16 GB Mac streams them from
SSD (~0.8 GB each, ~49 GB per prompt). The token embedding (2.5 GB) is read row by row for the
prompt's tokens only.

Conversion: ``python -m shutter.families.magi2.text_encoder convert SRC_TEXT_ENCODER_DIR OUT_DIR``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

N_LAYERS_USED = 62  # hidden_states[-3] of a 64 layer model
CJK_PATTERN = (r"([ᄀ-ᇿ⺀-꓏ꡀ-힯豈-﫿︰-﹏･-ￜ"
               r"\U00020000-\U0002FFFF])")
NORM_KEYS = (".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight")


# ------------------------------------------------------------------------------------------
# conversion
# ------------------------------------------------------------------------------------------


def convert(src: Path, out: Path) -> dict:
    from shutter.core.stream import SafetensorsIndex
    from .stfile import drop_cache, write_aligned

    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src / "config.json").read_text())
    tcfg = cfg["text_config"]
    files = sorted(str(p) for p in src.glob("model*.safetensors*") if not str(p).endswith(".json"))
    idx = SafetensorsIndex(files, nocache=True)
    pre = "model.language_model."
    t0 = time.time()
    # embedding
    e = pre + "embed_tokens.weight"
    path = out / "embed_tokens.safetensors"
    if not path.exists():
        arr = idx.read(e)
        write_aligned(str(path), {"weight": ("BF16", arr.shape, memoryview(arr.reshape(-1).view(np.uint8)))})
        del arr
    for li in range(N_LAYERS_USED):
        path = out / f"layer_{li:02d}.safetensors"
        if path.exists():
            continue
        lp = f"{pre}layers.{li}."
        tensors = {}
        for n in idx.names():
            if not n.startswith(lp):
                continue
            k = n[len(lp):]
            dt = idx.entries[n].dtype
            a = idx.read(n)
            if k.endswith("conv1d.weight") and a.ndim == 3 and a.shape[-1] != 1:
                a = np.ascontiguousarray(np.moveaxis(a, 2, 1))
            if any(("." + k).endswith(s) for s in NORM_KEYS) and a.ndim == 1:
                # stored as w with (1 + w) at run time -> store (1 + w) in fp32 (exact, no bf16 rounding)
                f = (a.astype(np.uint32) << 16).view(np.float32) if dt == "BF16" else a.astype(np.float32)
                a = (f + 1.0).astype(np.float32)
                dt = "F32"
            tensors[k] = (dt, a.shape, memoryview(np.ascontiguousarray(a).reshape(-1).view(np.uint8)))
        write_aligned(str(path), tensors)
        nt = len(tensors)
        del tensors
        drop_cache(files)  # per-tensor reads are unaligned, so they did go through the page cache
        print(f"text layer {li:02d} {nt} tensors {time.time() - t0:.1f}s", flush=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if (src / name).exists():
            shutil.copy2(src / name, out / name)
    meta = {"format": "shuttrr-magi2-text-encoder", "format_version": 1, "source": "sand-ai/MAGI-2-preview text_encoder",
            "layers_used": N_LAYERS_USED, "output": "hidden_states[-3] (layer 61 output, no final norm)",
            "text_config": tcfg}
    (out / "shuttrr.json").write_text(json.dumps(meta, indent=2))
    idx.close()
    return {"seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------------------------------
# run time
# ------------------------------------------------------------------------------------------


class Tokenizer:
    def __init__(self, model_dir: Path):
        from tokenizers import Regex, Tokenizer as HFTok, pre_tokenizers

        self.tok = HFTok.from_file(str(Path(model_dir) / "tokenizer.json"))
        split = pre_tokenizers.Split(pattern=Regex(CJK_PATTERN), behavior="isolated")
        orig = self.tok.pre_tokenizer
        self.tok.pre_tokenizer = pre_tokenizers.Sequence([split, orig]) if orig is not None else split
        self.tok.no_padding()
        self.tok.no_truncation()

    def encode(self, text: str, max_length: int = 7000) -> List[int]:
        ids = self.tok.encode(text, add_special_tokens=True).ids
        return ids[:max_length]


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


class Qwen35Encoder:
    """Streams the 62 used decoder layers; output [L, 5120] bf16."""

    def __init__(self, model_dir: Path, window: int = 2):
        import mlx.core as mx

        from shutter.families.drama3.mlx_lm_models.qwen3_5 import DecoderLayer, TextModelArgs
        from .weights import StreamedLayers

        self.dir = Path(model_dir)
        meta = json.loads((self.dir / "shuttrr.json").read_text())
        tc = dict(meta["text_config"])
        self.args = TextModelArgs.from_dict(tc)
        self.n = meta["layers_used"]
        self.tokenizer = Tokenizer(self.dir)
        self.files = [self.dir / f"layer_{i:02d}.safetensors" for i in range(self.n)]
        self.window = window
        fi = self.args.full_attention_interval
        self.shell_linear = DecoderLayer(self.args, 0)
        self.shell_full = DecoderLayer(self.args, fi - 1)
        for sh in (self.shell_linear, self.shell_full):
            _use_f32_norms(sh)
            sh.eval()
        self._mx = mx

    def _embed(self, ids: List[int]):
        mx = self._mx
        from .stfile import read_header

        path = self.dir / "embed_tokens.safetensors"
        base, h = read_header(str(path))
        info = h["weight"]
        d = info["shape"][1]
        row = d * 2
        out = np.empty((len(ids), d), np.uint16)
        fd = os.open(str(path), os.O_RDONLY)
        try:
            start = base + info["data_offsets"][0]
            for j, t in enumerate(ids):
                out[j] = np.frombuffer(os.pread(fd, row, start + t * row), np.uint16)
        finally:
            os.close(fd)
        return mx.array(out).view(mx.bfloat16)[None]

    def encode(self, text: str, check=None, on_layer=None):
        mx = self._mx
        from .prompt import normalize_prompt
        from .weights import StreamedLayers

        ids = self.tokenizer.encode(normalize_prompt(text))
        if not ids:
            return mx.zeros((0, self.args.hidden_size), mx.bfloat16)
        h = self._embed(ids)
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
                if on_layer:
                    on_layer(i)
        finally:
            src.close()
        return h[0]


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a and a[0] == "convert":
        print(convert(Path(a[1]), Path(a[2])))
        return 0
    if a and a[0] == "encode":
        import mlx.core as mx

        enc = Qwen35Encoder(Path(a[1]))
        t = time.time()
        out = enc.encode(a[2])
        mx.eval(out)
        o = np.array(out.astype(mx.float32))
        print({"tokens": o.shape[0], "seconds": round(time.time() - t, 2), "std": float(o.std()),
               "mean": float(o.mean()), "peak_gb": round(mx.get_peak_memory() / 2**30, 2)})
        if len(a) > 3:
            np.save(a[3], o)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
