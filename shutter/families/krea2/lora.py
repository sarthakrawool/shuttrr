"""LoRAs for Krea 2, applied at run time on top of the 8-bit weights (never merged into them).

Each target Linear (or QuantizedLinear) is wrapped so it adds ``scale * (x @ A.T) @ B.T`` (the Wan family's
`LoRALinear`). The base weights are not touched, so one 8-bit build serves any LoRA, the strength can change per
request and a warm model is reused without a reload. Turning a LoRA off restores the exact base output.

File formats read (the names Krea 2 LoRAs ship with):

* diffusers / PEFT: ``transformer.blocks.0.attn.wq.lora_A.weight`` / ``lora_B`` (also ``.default.weight``,
  ``diffusion_model.`` or no prefix, ``base_model.model.``);
* ComfyUI / original Krea 2 names: ``diffusion_model.blocks.0.attn.wq.lora_down.weight`` / ``lora_up``;
* kohya: ``lora_unet_blocks_0_attn_wq.lora_down.weight`` and ``.alpha`` (also the underscore spellings of the
  global projections: ``lora_unet_first``, ``lora_unet_tmlp_0``, ``lora_unet_last_linear`` ...), plus the text
  fusion blocks ``lora_unet_txtfusion_layerwise_blocks_0_attn_wq`` / ``lora_unet_txtfusion_refiner_blocks_1_mlp_up``.

Not applied (reported in `skipped`): weight-difference tensors for norms (``.diff`` / ``.diff_b``) that some full
fine-tune extracts carry, and tensors for modules this model does not have.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

#: per block, the Linear layers a LoRA can target (module paths inside one block)
BLOCK_TARGETS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate",
                 "mlp.gate", "mlp.up", "mlp.down")
#: outside the blocks: file name -> model path
GLOBAL_NAMES = {"first": "first", "tmlp.0": "tmlp.0", "tmlp.2": "tmlp.2", "tproj.1": "tproj.1",
                "txtmlp.1": "txtmlp.1", "txtmlp.3": "txtmlp.3", "last.linear": "last.linear",
                "txtfusion.projector": "txtfusion.projector"}
_SUFFIXES = ((".lora_down.weight", "down"), (".lora_up.weight", "up"), (".lora_A.weight", "down"),
             (".lora_B.weight", "up"), (".lora_A.default.weight", "down"), (".lora_B.default.weight", "up"),
             (".lora_down.default.weight", "down"), (".lora_up.default.weight", "up"), (".alpha", "alpha"))
_KOHYA_BLOCK = re.compile(r"^blocks_(\d+)_(.+)$")
_KOHYA_TXT_BLOCK = re.compile(r"^(txtfusion_(?:layerwise|refiner)_blocks)_(\d+)_(.+)$")
_TXT_GROUPS = {"txtfusion_layerwise_blocks": "txtfusion.layerwise_blocks",
               "txtfusion_refiner_blocks": "txtfusion.refiner_blocks"}
_KOHYA_PARTS = {"attn_wq": "attn.wq", "attn_wk": "attn.wk", "attn_wv": "attn.wv", "attn_wo": "attn.wo",
                "attn_gate": "attn.gate", "mlp_gate": "mlp.gate", "mlp_up": "mlp.up", "mlp_down": "mlp.down"}


def target(name: str) -> Optional[tuple[str, str]]:
    """(model module path, "down" | "up" | "alpha") for a LoRA tensor name, else None."""
    base = kind = None
    for suf, k in _SUFFIXES:
        if name.endswith(suf):
            base, kind = name[: -len(suf)], k
            break
    if base is None:
        return None
    if base.startswith("lora_unet_"):
        b = base[len("lora_unet_"):]
        m = _KOHYA_BLOCK.match(b)
        if m and m.group(2) in _KOHYA_PARTS:
            return f"blocks.{m.group(1)}.{_KOHYA_PARTS[m.group(2)]}", kind
        m = _KOHYA_TXT_BLOCK.match(b)
        if m and m.group(3) in _KOHYA_PARTS:
            return f"{_TXT_GROUPS[m.group(1)]}.{m.group(2)}.{_KOHYA_PARTS[m.group(3)]}", kind
        for k, v in GLOBAL_NAMES.items():
            if b == k.replace(".", "_"):
                return v, kind
        return None
    for p in ("base_model.model.", "diffusion_model.", "transformer.", "model."):
        if base.startswith(p):
            base = base[len(p):]
    if base in GLOBAL_NAMES:
        return GLOBAL_NAMES[base], kind
    m = re.match(r"^blocks\.(\d+)\.(.+)$", base)
    if not m:
        return None
    if m.group(2) not in BLOCK_TARGETS:
        return None
    return f"blocks.{m.group(1)}.{m.group(2)}", kind


def read_lora(path, strength: float = 1.0) -> tuple[dict[str, list], dict[str, Any]]:
    """({model module path: [(A, B, scale)]}, info) from one LoRA file. info: applied / skipped counts, rank,
    size in bytes."""
    import mlx.core as mx
    p = Path(str(path)).expanduser()
    raw = mx.load(str(p))
    by_mod: dict[str, dict[str, Any]] = {}
    skipped = 0
    for name, arr in raw.items():
        t = target(name)
        if t is None:
            skipped += 1
            continue
        by_mod.setdefault(t[0], {})[t[1]] = arr
    out: dict[str, list] = {}
    ranks = set()
    for mod, d in by_mod.items():
        if "down" not in d or "up" not in d:
            skipped += len(d)
            continue
        a, b = d["down"].astype(mx.bfloat16), d["up"].astype(mx.bfloat16)
        rank = int(a.shape[0])
        ranks.add(rank)
        alpha = float(d["alpha"].item()) if "alpha" in d else float(rank)
        scale = float(strength) * alpha / rank
        out.setdefault(mod, []).append((a, b, scale))
    if not out:
        raise ValueError(f"{p.name} has no LoRA tensors for Krea 2 (is it a LoRA for another model?)")
    for v in out.values():
        for a, b, _ in v:
            mx.eval(a, b)
    info = {"path": str(p), "strength": float(strength), "modules": len(out), "skipped_tensors": skipped,
            "rank": sorted(ranks), "bytes": p.stat().st_size}
    return out, info


def parse_loras(spec) -> list[tuple[str, float]]:
    """Request `params.loras`: a list of paths or {"path", "strength"} (strength default 1.0), or one path."""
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


def load_loras(spec) -> tuple[dict[str, list], list[dict[str, Any]]]:
    merged: dict[str, list] = {}
    infos = []
    for path, strength in parse_loras(spec):
        if strength == 0:
            continue
        d, info = read_lora(path, strength)
        infos.append(info)
        for k, v in d.items():
            merged.setdefault(k, []).extend(v)
    return merged, infos


def lora_bytes(spec) -> int:
    total = 0
    for path, strength in parse_loras(spec):
        p = Path(path).expanduser()
        if strength and p.exists():
            total += p.stat().st_size
    return total


# ---- applying

def _cls():
    from shutter.families.wan.loader import _lora_cls
    return _lora_cls()


def _get(module, path: str):
    obj = module
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else (obj[part] if isinstance(obj, dict) else getattr(obj, part))
    return obj


def _set(module, path: str, value) -> None:
    head, _, last = path.rpartition(".")
    parent = _get(module, head) if head else module
    if last.isdigit():
        parent[int(last)] = value
    elif isinstance(parent, dict):
        parent[last] = value
    else:
        setattr(parent, last, value)


def wrap(module, paths) -> None:
    cls = _cls()
    for t in paths:
        lin = _get(module, t)
        if not isinstance(lin, cls):
            _set(module, t, cls(lin))


def set_adapters(module, paths, loras: dict[str, list], prefix: str = "") -> None:
    """Point the wrapped layers at `paths` to their adapters `loras[prefix + path]` (none: base output)."""
    cls = _cls()
    for t in paths:
        w = _get(module, t)
        if isinstance(w, cls):
            w.set_adapters(loras.get(prefix + t, []))


def global_paths() -> list[str]:
    return sorted(set(GLOBAL_NAMES.values()))


def apply_resident(dit, loras: dict[str, list]) -> None:
    """Wrap (once) and set every target of a loaded DiT. With no LoRA, layers already wrapped get empty adapters."""
    for i, block in enumerate(dit.blocks):
        if loras:
            wrap(block, BLOCK_TARGETS)
        set_adapters(block, BLOCK_TARGETS, loras, f"blocks.{i}.")
    txtfusion = getattr(dit, "txtfusion", None)
    for group in ("layerwise_blocks", "refiner_blocks"):
        for i, block in enumerate(getattr(txtfusion, group, None) or []):
            if loras:
                wrap(block, BLOCK_TARGETS)
            set_adapters(block, BLOCK_TARGETS, loras, f"txtfusion.{group}.{i}.")
    if loras:
        wrap(dit, global_paths())
    set_adapters(dit, global_paths(), loras)
