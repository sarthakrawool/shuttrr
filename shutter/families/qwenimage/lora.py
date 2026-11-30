"""LoRAs for Qwen-Image(-Edit), applied at run time on the quantized weights (never merged), like Z-Image's.

Each target Linear (or QuantizedLinear) of a block is wrapped to add ``scale * (x @ A.T) @ B.T`` with
scale = strength * alpha / rank, the same arithmetic as diffusers / PEFT. The base weights stay untouched: one 8-bit or
4-bit build serves the Lightning 8-step LoRA, any other LoRA, and full-step runs with none; turning a LoRA off restores
the base output exactly.

Names read (block i):
* diffusers / PEFT / Lightning: ``transformer_blocks.i.attn.to_q.lora_A.weight`` / ``lora_B`` or ``lora_down`` /
  ``lora_up`` + ``.alpha``; prefixes ``transformer.``, ``diffusion_model.``, ``base_model.model.``;
* ComfyUI: ``diffusion_model.transformer_blocks.i....`` (same module names);
* kohya: ``lora_unet_transformer_blocks_i_attn_to_q.lora_down.weight``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

#: the Linear layers of one block a LoRA can target (module paths inside the block)
BLOCK_TARGETS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "attn.add_q_proj", "attn.add_k_proj",
                 "attn.add_v_proj", "attn.to_add_out", "img_mlp.net.0.proj", "img_mlp.net.2", "txt_mlp.net.0.proj",
                 "txt_mlp.net.2", "img_mod.1", "txt_mod.1")
_SUFFIXES = ((".lora_down.weight", "down"), (".lora_up.weight", "up"), (".lora_A.weight", "down"),
             (".lora_B.weight", "up"), (".lora_A.default.weight", "down"), (".lora_B.default.weight", "up"),
             (".alpha", "alpha"))
_BLOCK = re.compile(r"^transformer_blocks\.(\d+)\.(.+)$")
_KOHYA = re.compile(r"^lora_unet_transformer_blocks_(\d+)_(.+)$")
_KOHYA_PARTS = {t.replace(".", "_"): t for t in BLOCK_TARGETS}


def target(name: str) -> Optional[tuple[int, str, str]]:
    """(block, module path inside the block, "down" | "up" | "alpha") for a LoRA tensor name, else None."""
    base = kind = None
    for suf, k in _SUFFIXES:
        if name.endswith(suf):
            base, kind = name[: -len(suf)], k
            break
    if base is None:
        return None
    for p in ("base_model.model.", "diffusion_model.", "transformer.", "model."):
        if base.startswith(p):
            base = base[len(p):]
    m = _BLOCK.match(base)
    if m:
        mod = m.group(2)
        return (int(m.group(1)), mod, kind) if mod in BLOCK_TARGETS else None
    m = _KOHYA.match(base)
    if m and m.group(2) in _KOHYA_PARTS:
        return int(m.group(1)), _KOHYA_PARTS[m.group(2)], kind
    return None


def read_lora(path, strength: float = 1.0) -> tuple[dict[int, dict[str, list]], dict[str, Any]]:
    """({block: {module: [(A, B, scale)]}}, info)."""
    import mlx.core as mx
    p = Path(str(path)).expanduser()
    raw = mx.load(str(p))
    by: dict[tuple[int, str], dict[str, Any]] = {}
    skipped = 0
    for n, a in raw.items():
        t = target(n)
        if t is None:
            skipped += 1
            continue
        by.setdefault((t[0], t[1]), {})[t[2]] = a
    out: dict[int, dict[str, list]] = {}
    ranks = set()
    for (blk, mod), d in by.items():
        if "down" not in d or "up" not in d:
            skipped += len(d)
            continue
        a, b = d["down"].astype(mx.bfloat16), d["up"].astype(mx.bfloat16)
        r = int(a.shape[0])
        ranks.add(r)
        alpha = float(d["alpha"].astype(mx.float32).item()) if "alpha" in d else float(r)
        out.setdefault(blk, {}).setdefault(mod, []).append((a, b, float(strength) * alpha / r))
    if not out:
        raise ValueError(f"{p.name} has no LoRA tensors for Qwen-Image (is it a LoRA for another model?)")
    for mods in out.values():
        for lst in mods.values():
            for a, b, _ in lst:
                mx.eval(a, b)
    return out, {"path": str(p), "strength": float(strength), "blocks": len(out),
                 "modules": sum(len(v) for v in out.values()), "skipped_tensors": skipped, "rank": sorted(ranks),
                 "bytes": p.stat().st_size}


def parse_loras(spec) -> list[tuple[str, float]]:
    if not spec:
        return []
    if isinstance(spec, (str, dict)):
        spec = [spec]
    out = []
    for x in spec:
        if isinstance(x, dict):
            out.append((str(x["path"]), float(x.get("strength", x.get("scale", 1.0)))))
        else:
            out.append((str(x), 1.0))
    return out


def load_loras(spec) -> tuple[dict[int, dict[str, list]], list[dict[str, Any]]]:
    merged: dict[int, dict[str, list]] = {}
    infos = []
    for path, strength in parse_loras(spec):
        if strength == 0:
            continue
        d, info = read_lora(path, strength)
        infos.append(info)
        for blk, mods in d.items():
            for m, v in mods.items():
                merged.setdefault(blk, {}).setdefault(m, []).extend(v)
    return merged, infos


def lora_bytes(spec) -> int:
    return sum(Path(p).expanduser().stat().st_size for p, s in parse_loras(spec) if s and Path(p).expanduser().exists())


def _cls():
    from shutter.families.wan.loader import _lora_cls
    return _lora_cls()


def _get(module, path: str):
    obj = module
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def _set(module, path: str, value) -> None:
    head, _, last = path.rpartition(".")
    parent = _get(module, head) if head else module
    if last.isdigit():
        parent[int(last)] = value
    else:
        setattr(parent, last, value)


def wrap(block) -> None:
    cls = _cls()
    for t in BLOCK_TARGETS:
        lin = _get(block, t)
        if not isinstance(lin, cls):
            _set(block, t, cls(lin))


def set_adapters(block, mods: dict[str, list]) -> None:
    """Point a wrapped block's layers at `mods` (module path -> adapters); missing ones get none (base output)."""
    cls = _cls()
    for t in BLOCK_TARGETS:
        w = _get(block, t)
        if isinstance(w, cls):
            w.set_adapters(mods.get(t, []))


def shell_name(local: str) -> str:
    """Name of a block tensor inside a wrapped shell (the base layer moves to `.linear`)."""
    for t in BLOCK_TARGETS:
        if local.startswith(t + "."):
            return f"{t}.linear.{local[len(t) + 1:]}"
    return local
