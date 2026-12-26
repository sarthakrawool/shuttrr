"""LoRAs for Kromoss, applied at run time on top of the 8-bit weights (never merged into them).

Each target Linear (or QuantizedLinear) is wrapped so it adds ``scale * (x @ A.T) @ B.T`` (the Wan family's
`LoRALinear`). The base weights are not touched, so one 8-bit build serves any LoRA, the strength can change per
request and a warm model is reused without a reload. Turning a LoRA off restores the exact base output.

File formats read (the names Kromoss LoRAs ship with):

* ComfyUI / original Kromoss names: ``diffusion_model.layers.0.proj.q.lora_down.weight`` / ``lora_up`` (also
  ``.default.weight``, ``transformer.``, ``model.``, ``base_model.model.`` or no prefix);
* diffusers / PEFT: ``layers.0.proj.q.lora_A.weight`` / ``lora_B``;
* kohya: ``lora_unet_layers_0_proj_q.lora_down.weight`` and ``.alpha``.
* LyCORIS LoKr (as ai-toolkit exports for Moss/Kromoss): ``diffusion_model.layers.0.proj.qkv.lokr_w1`` /
  ``.lokr_w2`` (or ``o``, ``ffn_up_gate``, ``ffn_down``). The delta is ``strength * kron(w1, w2)`` (scale 1.0:
  ai-toolkit writes alpha = lora_dim for direct w1/w2 pairs, and the stored BF16 ``.alpha`` in these exports is a
  placeholder, so ComfyUI also ignores it). The fused ``qkv`` delta is split into q / k / v like the base weights.
  The Kronecker delta is applied factored (two small matmuls per call), never expanded into a dense weight.

Targets per block: the six projections ``proj.q``, ``proj.k``, ``proj.v``, ``proj.o``, ``proj.ffn_up_gate`` and
``proj.ffn_down`` (42 blocks). Tensors for modules this model does not have are reported in `skipped`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

#: per block, the Linear layers a LoRA can target (module paths inside one block)
BLOCK_TARGETS = ("proj.q", "proj.k", "proj.v", "proj.o", "proj.ffn_up_gate", "proj.ffn_down")
_SUFFIXES = ((".lora_down.weight", "down"), (".lora_up.weight", "up"), (".lora_A.weight", "down"),
             (".lora_B.weight", "up"), (".lora_A.default.weight", "down"), (".lora_B.default.weight", "up"),
             (".lora_down.default.weight", "down"), (".lora_up.default.weight", "up"), (".alpha", "alpha"))
_PREFIXES = ("base_model.model.", "diffusion_model.", "transformer.", "model.")
_PREFIX_RE = r"(?:(?:base_model\.model|diffusion_model|transformer|model)\.)?"
_KOHYA_BLOCK = re.compile(r"^layers_(\d+)_(proj_[a-z_]+)$")
_LOKR = re.compile(_PREFIX_RE + r"layers\.(\d+)\.proj\.(qkv|o|ffn_up_gate|ffn_down)\.(lokr_w1|lokr_w2)$")
_LOKR_ALPHA = re.compile(_PREFIX_RE + r"layers\.(\d+)\.proj\.(qkv|o|ffn_up_gate|ffn_down)\.alpha$")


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
        m = _KOHYA_BLOCK.match(base[len("lora_unet_"):])
        if not m:
            return None
        t = "proj." + m.group(2)[len("proj_"):]
        if t not in BLOCK_TARGETS:
            return None
        return f"layers.{m.group(1)}.{t}", kind
    for p in _PREFIXES:
        if base.startswith(p):
            base = base[len(p):]
    m = re.match(r"^layers\.(\d+)\.(.+)$", base)
    if not m:
        return None
    if m.group(2) not in BLOCK_TARGETS:
        return None
    return f"layers.{m.group(1)}.{m.group(2)}", kind


def read_lora(path, strength: float = 1.0) -> tuple[dict[str, list], dict[str, Any]]:
    """({model module path: [adapter]}, info) from one LoRA file. An adapter is ``(A, B, scale)`` for a plain
    LoRA or ``("kron", w1, w2, scale, row_start, row_end, total_rows)`` for a Kronecker (LoKr) slice. info:
    applied / skipped counts, rank, size in bytes."""
    import mlx.core as mx
    p = Path(str(path)).expanduser()
    raw = mx.load(str(p))
    by_mod: dict[str, dict[str, Any]] = {}
    lokr: dict[str, dict[str, Any]] = {}
    skipped = 0
    for name, arr in raw.items():
        m = _LOKR.match(name)
        if m:
            mod = f"layers.{m.group(1)}.proj.{m.group(2)}"
            lokr.setdefault(mod, {})[m.group(3)] = arr
            continue
        if _LOKR_ALPHA.match(name):
            continue        # LoKr scale is 1.0 (ai-toolkit direct w1/w2); stored alpha is a placeholder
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
    for mod, d in lokr.items():
        w1, w2 = d.get("lokr_w1"), d.get("lokr_w2")
        if w1 is None or w2 is None or w1.ndim != 2 or w2.ndim != 2:
            skipped += len(d)
            continue
        w1, w2 = w1.astype(mx.bfloat16), w2.astype(mx.bfloat16)
        ol, im = int(w1.shape[0]), int(w1.shape[1])
        ok, inn = int(w2.shape[0]), int(w2.shape[1])
        out_total, in_total = ol * ok, im * inn
        scale = float(strength)
        base, _, t = mod.rpartition(".")
        if t == "qkv":
            if out_total != 3 * in_total:
                skipped += 2
                continue
            for row, name3 in enumerate(("q", "k", "v")):
                out.setdefault(f"{base}.{name3}", []).append(
                    ("kron", w1, w2, scale, row * in_total, (row + 1) * in_total, out_total))
        else:
            out.setdefault(mod, []).append(("kron", w1, w2, scale, 0, out_total, out_total))
        ranks.add(ol)
    if not out:
        raise ValueError(f"{p.name} has no LoRA tensors for Kromoss (is it a LoRA for another model?)")
    for v in out.values():
        for item in v:
            mx.eval(item[1], item[2])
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

def _kron_delta(x, w1, w2, dtype):
    """x @ kron(w1, w2).T for a Linear (no dense weight): x [..., im*inn] -> [..., ol*ok]."""
    ol, im = int(w1.shape[0]), int(w1.shape[1])
    ok, inn = int(w2.shape[0]), int(w2.shape[1])
    xr = x.astype(w2.dtype).reshape(*x.shape[:-1], im, inn)
    z = xr @ w2.T                               # [..., im, ok]
    z = z.swapaxes(-1, -2) @ w1.T               # [..., ok, ol]
    return z.swapaxes(-1, -2).reshape(*x.shape[:-1], ol * ok).astype(dtype)


def _cls():
    global _LORA_CLS
    try:
        return _LORA_CLS
    except NameError:
        pass
    import mlx.core as mx
    from mlx import nn

    class _LoRALinear(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.linear = linear
            # plain adapters [(A [r, in], B [out, r], scale)] or ("kron", w1, w2, scale, row_start, row_end,
            # total_rows): a plain attribute, so it is not part of the parameter tree
            object.__setattr__(self, "_lora_list", [])

        def __call__(self, x):
            y = self.linear(x)
            for item in object.__getattribute__(self, "_lora_list"):
                if len(item) == 3:
                    a, b, s = item
                    y = y + (s * ((x.astype(a.dtype) @ a.T) @ b.T)).astype(y.dtype)
                else:
                    _, w1, w2, s, lo, hi, total = item
                    d = _kron_delta(x, w1, w2, y.dtype)
                    if lo or hi != total:
                        d = d[..., lo:hi]
                    y = y + (s * d).astype(y.dtype)
            return y

        def set_adapters(self, items):
            object.__setattr__(self, "_lora_list", list(items))

    globals()["_LORA_CLS"] = _LoRALinear
    return _LoRALinear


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


def apply_resident(dit, loras: dict[str, list]) -> None:
    """Wrap (once) and set every target of a loaded DiT. With no LoRA, layers already wrapped get empty adapters."""
    for i, block in enumerate(dit.layers):
        if loras:
            wrap(block, BLOCK_TARGETS)
        set_adapters(block, BLOCK_TARGETS, loras, f"layers.{i}.")
