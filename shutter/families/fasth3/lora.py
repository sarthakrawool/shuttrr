"""MiniMax H3 LoRAs on FastH3, applied at run time on top of the 8-bit weights (never merged into them).

Each target Linear (or QuantizedLinear) is wrapped so it adds ``scale * (x @ A.T) @ B.T`` (the Wan family's
`LoRALinear`), so one 8-bit build serves any LoRA and streamed blocks keep their stored bytes.

Layouts read (Imagination Studio passes both `path`, the author's file, and `runner_path`, the Mac runner copy):

* runner (`*.mlx.safetensors`): ``blocks.N.attn.qkv_proj.lora_A/B.weight`` with q/k/v rows contiguous
  ``[q_all; k_all; v_all]``, ``mlp.fc1`` as ``[gate; value]``, the PEFT scale already folded into B;
* MiniMax / trainer originals: ``diffusion_model.blocks.N.attn.qkv_proj`` with per-head interleaved q/k/v rows
  (unless the file's metadata says contiguous), ``lora_down`` / ``lora_up`` or ``lora_A`` / ``lora_B``
  (``.default``), optional ``.alpha``;
* diffusers names (``transformer_blocks.N.attn.to_q`` ...), as the checkpoint itself.

Targets: q, k, v, the attention output, both FFN projections, the AdaLN projection. Others are counted as skipped.
"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any, Optional

TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2",
           "adaln_proj.linear")
_SUFFIX = ((".lora_A.default.weight", "A"), (".lora_B.default.weight", "B"), (".lora_A.weight", "A"),
           (".lora_B.weight", "B"), (".lora_down.weight", "A"), (".lora_up.weight", "B"), (".alpha", "alpha"))
_ORIG = {"attn.qkv_proj": "qkv", "attn.out_proj": "attn.to_out.0", "mlp.fc1": "fc1", "mlp.fc2": "ff.net.2",
         "adaln_proj.linear": "adaln_proj.linear", "attn.to_q": "attn.to_q", "attn.to_k": "attn.to_k",
         "attn.to_v": "attn.to_v", "attn.to_out.0": "attn.to_out.0", "ff.net.0.proj": "ff.net.0.proj",
         "ff.net.2": "ff.net.2"}
_BLOCK = re.compile(r"^(?:diffusion_model\.|transformer\.|base_model\.model\.)?(?:blocks|transformer_blocks)\.(\d+)\.(.+)$")
_REFINER = re.compile(r"^(?:diffusion_model\.|transformer\.|base_model\.model\.)?token_refiner\.(?:refiner_)?blocks\.(\d+)\.(.+)$")


def _meta(path: Path) -> dict:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)).get("__metadata__") or {}


def read(path: str, strength: float, heads: int, head_dim: int) -> tuple[dict[tuple[int, str], list], dict]:
    """({(block, module): [(A, B, scale)]}, info)."""
    import mlx.core as mx
    p = Path(path).expanduser()
    meta = _meta(p)
    folded = str(meta.get("peft_scale_folded_into_B", "")) == "1"
    contiguous = "contiguous" in str(meta.get("qkv_layout", "")) or folded
    block_diagonal = "block diagonal" in str(meta.get("qkv_fusion", "")).lower()
    raw = mx.load(str(p))
    mods: dict[tuple[int, str], dict[str, Any]] = {}
    skipped = 0
    for name, arr in raw.items():
        kind = base = None
        for suf, k in _SUFFIX:
            if name.endswith(suf):
                kind, base = k, name[: -len(suf)]
                break
        m = _REFINER.match(base or "")
        if m is not None:
            block, target = -(int(m.group(1)) + 1), m.group(2)
        else:
            m = _BLOCK.match(base or "")
            if m is None:
                block, target = None, None
            else:
                block, target = int(m.group(1)), m.group(2)
        if kind is None or block is None or target not in _ORIG:
            skipped += 1
            continue
        mods.setdefault((block, _ORIG[target]), {})[kind] = arr
    out: dict[tuple[int, str], list] = {}
    ranks = set()
    for (blk, mod), d in mods.items():
        if "A" not in d or "B" not in d:
            skipped += len(d)
            continue
        a, b = d["A"].astype(mx.float32), d["B"].astype(mx.float32)
        factor_rank = int(a.shape[0])
        rank = factor_rank // 3 if mod == "qkv" and block_diagonal and factor_rank % 3 == 0 else factor_rank
        ranks.add(rank)
        # LightX2V PEFT exports put alpha in the safetensors header.
        alpha = d["alpha"].item() if "alpha" in d else meta.get("alpha", factor_rank)
        scale = float(strength) * (1.0 if folded else float(alpha) / factor_rank)
        if mod == "qkv":
            inner = heads * head_dim
            if b.shape[0] != 3 * inner:
                skipped += 2
                continue
            if block_diagonal:
                if factor_rank % 3 or b.shape[1] != factor_rank:
                    skipped += 2
                    continue
                parts = []
                for i in range(3):
                    part_a = a[i * rank:(i + 1) * rank]
                    part_b = b[i * inner:(i + 1) * inner, i * rank:(i + 1) * rank]
                    parts.append((part_a, part_b))
            elif contiguous:
                parts = [b[:inner], b[inner:2 * inner], b[2 * inner:]]
                parts = [(a, part) for part in parts]
            else:
                bh = b.reshape(heads, 3, head_dim, rank)
                parts = [(a, bh[:, i].reshape(inner, rank)) for i in range(3)]
            for proj, (part_a, part_b) in zip(("attn.to_q", "attn.to_k", "attn.to_v"), parts):
                out.setdefault((blk, proj), []).append((part_a.astype(mx.bfloat16),
                                                       part_b.astype(mx.bfloat16), scale))
        elif mod == "fc1":                    # [gate; value] -> the checkpoint's [value; gate]
            half = b.shape[0] // 2
            b = mx.concatenate([b[half:], b[:half]], axis=0)
            out.setdefault((blk, "ff.net.0.proj"), []).append((a.astype(mx.bfloat16), b.astype(mx.bfloat16), scale))
        else:
            out.setdefault((blk, mod), []).append((a.astype(mx.bfloat16), b.astype(mx.bfloat16), scale))
    for v in out.values():
        for a, b, _ in v:
            mx.eval(a, b)
    if not out:
        raise ValueError(f"{p.name} has no LoRA tensors for MiniMax H3 / FastH3")
    return out, {"path": str(p), "strength": strength, "modules": len(out), "skipped_tensors": skipped,
                 "rank": sorted(ranks), "layout": "block-diagonal" if block_diagonal else
                 ("runner" if folded else ("contiguous" if contiguous else "per-head"))}


def _get(mod, path: str):
    for part in path.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def _set(mod, path: str, value) -> None:
    head, _, last = path.rpartition(".")
    parent = _get(mod, head) if head else mod
    if last.isdigit():
        parent[int(last)] = value
    else:
        setattr(parent, last, value)


class Hook:
    """pipeline.lora_hook: (module, block index or -1 (whole model) or None (new streamed shell), local tensors)."""

    def __init__(self, specs: list[tuple[str, float]], cfg):
        self.adapters: dict[tuple[int, str], list] = {}
        self.infos = []
        self.notes: list[str] = []
        for path, strength in specs:
            if not strength:
                continue
            d, info = read(path, strength, cfg.num_attention_heads, cfg.attention_head_dim)
            self.infos.append(info)
            for k, v in d.items():
                self.adapters.setdefault(k, []).extend(v)
            self.notes.append(f"LoRA {Path(path).name} at {strength:g}: {info['modules']} modules ({info['layout']})")
        self.targets = sorted({m for _, m in self.adapters})

    def _wrap(self, block) -> None:
        from shutter.families.wan.loader import _lora_cls
        cls = _lora_cls()
        for t in self.targets:
            try:
                lin = _get(block, t)
            except (AttributeError, IndexError, TypeError):
                continue
            if not isinstance(lin, cls):
                _set(block, t, cls(lin))

    def _point(self, block, i: int) -> None:
        for t in self.targets:
            try:
                _get(block, t).set_adapters(self.adapters.get((i, t), []))
            except (AttributeError, IndexError, TypeError):
                continue

    def __call__(self, module, i: Optional[int], local: Optional[dict] = None):
        if not self.targets:
            return local
        if i is None:                         # a fresh streamed shell
            self._wrap(module)
            return None
        if i == -1:                           # a resident model: every block
            for j, blk in enumerate(getattr(module, "transformer_blocks", [])):
                self._wrap(blk)
                self._point(blk, j)
            refiner = getattr(getattr(module, "token_refiner", None), "refiner_blocks", [])
            for j, blk in enumerate(refiner):
                self._wrap(blk)
                self._point(blk, -(j + 1))
            return None
        self._point(module, i)
        if local is None:
            return None
        renamed = {}
        for k, v in local.items():
            for t in self.targets:
                if k.startswith(t + "."):
                    k = f"{t}.linear.{k[len(t) + 1:]}"
                    break
            renamed[k] = v
        return renamed


def hook(specs, cfg) -> Hook:
    return Hook(specs, cfg)
