"""Build Shuttrr's low-memory Qwen-Image-Edit-2511 from an mflux-saved build (e.g. mflux-community
qwen-image-edit-2511-mflux-q6), without going back to the 58 GB official bf16 checkpoint.

    python -m shutter.families.qwenimage.convert SRC OUT                 # transformer as stored (q6: no requantising)
    python -m shutter.families.qwenimage.convert SRC OUT --bits 4        # transformer dequantised + requantised 4-bit
    python -m shutter.families.qwenimage.convert SRC OUT --te q8,q4      # + 8-bit / 4-bit prompt readers next to bf16
    python -m shutter.families.qwenimage.convert SRC OUT --share-te OTHER   # link text_encoder*/vision/vae from OTHER

SRC layout (mflux 0.22+ save_model): transformer/, text_encoder/, vae/ with numbered shards, MLX names, MLX conv layouts,
quantized Linears as (weight, scales, biases). Tokenizer: SRC/tokenizer/tokenizer.json or --tokenizer FILE (the
official processor/tokenizer.json).

Reads one tensor at a time with F_NOCACHE (peak ~ one block), writes:

    OUT/qwenimage.json          build metadata (source, bits per layer group, sha256 of every output file)
    OUT/transformer/            diffusers names (Shuttrr layout); quantized Linears (weight, scales, biases); blocks in
                                order, 10 per shard, so a streamed block is contiguous; renames only, the stored bytes
                                are copied unchanged unless --bits differs from the source's
    OUT/text_encoder/           Qwen2.5-VL language model, bf16 as stored (names without "encoder.")
    OUT/text_encoder_q8|q4/     the same, Linear layers MLX-affine quantized (group 64), embedding + norms bf16
    OUT/vision/                 Qwen2.5-VL vision tower, bf16 (patch embedding in the transformers layout)
    OUT/vae/                    encoder + decoder, bf16, as stored (mflux names; shutter/families/qwenimage/vae.py)
    OUT/tokenizer/tokenizer.json

Requantising (--bits 4 from q6, or TE q8/q4 from bf16) is MLX round-to-nearest affine, deterministic. In 4-bit builds the
adaLN modulation layers (img_mod / txt_mod) and the small embedders / output layers keep the source's bits: modulation
error compounds over the steps (mflux #484).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional

GROUP = 64
SHARD_BLOCKS = 10
KEEP = re.compile(r"(^|\.)(img_mod\.1|txt_mod\.1)$|^(img_in|txt_in|proj_out|norm_out\.linear|"
                  r"time_text_embed\.timestep_embedder\.linear_[12])$")
_BLOCK = re.compile(r"^transformer_blocks\.(\d+)\.")

# ---- names: mflux -> Shuttrr (diffusers / transformers)

_DIT_RENAME = ((".attn.attn_to_out.", ".attn.to_out."), (".img_ff.mlp_in.", ".img_mlp.net.0.proj."),
               (".img_ff.mlp_out.", ".img_mlp.net.2."), (".txt_ff.mlp_in.", ".txt_mlp.net.0.proj."),
               (".txt_ff.mlp_out.", ".txt_mlp.net.2."), (".img_mod_linear.", ".img_mod.1."),
               (".txt_mod_linear.", ".txt_mod.1."))


def dit_name(n: str) -> str:
    """Works on full tensor names and on module paths (no trailing part)."""
    n = "." + n + "."
    for a, b in _DIT_RENAME:
        n = n.replace(a, b)
    return n[1:-1]


def te_name(n: str) -> Optional[tuple[str, str]]:
    """(component, name) for an mflux text_encoder tensor; None for what is recomputed (rotary inv_freq)."""
    if n.endswith("inv_freq"):
        return None
    if n.startswith("encoder.visual."):
        r = n[len("encoder.visual."):]
        r = r.replace("merger.mlp_0.", "merger.mlp.0.").replace("merger.mlp_1.", "merger.mlp.2.")
        return "vision", r
    if n.startswith("encoder."):
        return "text_encoder", n[len("encoder."):]
    return None


# ---- helpers

def _index(folder: Path):
    from shutter.core.stream import SafetensorsIndex
    files = sorted(str(p) for p in folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors in {folder}")
    return SafetensorsIndex(files, nocache=True)


def _arr(ix, name):
    from shutter.core.stream import to_mlx_array
    return to_mlx_array(ix.read(name), ix.entries[name].dtype)


def _save(path: Path, tensors: dict, meta: dict[str, str]) -> None:
    import mlx.core as mx
    path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(path), tensors, metadata=meta)


def _write_index(folder: Path, weight_map: dict[str, str], meta: dict[str, Any]) -> None:
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": meta, "weight_map": weight_map},
                                                                    indent=1, sort_keys=True))


def stored_bits(wq_shape, scales_shape) -> tuple[int, int]:
    """(bits, group) of a quantized Linear from its stored shapes: in = scales_cols * group, bits = 32 * packed / in.
    The group is 64 for every mflux build; checked against the bit width it implies."""
    for g in (64, 32, 128):
        inp = scales_shape[-1] * g
        b = wq_shape[-1] * 32 / inp
        if b in (2, 3, 4, 5, 6, 8):
            return int(b), g
    raise ValueError(f"cannot read quantization from {wq_shape} / {scales_shape}")


def _requant(ix, base: str, bits: int):
    """Dequantise a stored quantized Linear and requantise it at `bits` (group 64)."""
    import mlx.core as mx
    wq, sc, bi = _arr(ix, base + ".weight"), _arr(ix, base + ".scales"), _arr(ix, base + ".biases")
    b, g = stored_bits(wq.shape, sc.shape)
    w = mx.dequantize(wq, sc, bi, group_size=g, bits=b)
    return mx.quantize(w.astype(mx.bfloat16), group_size=GROUP, bits=bits)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


# ---- parts

def convert_transformer(src: Path, out: Path, bits: Optional[int], log=print) -> dict[str, Any]:
    import mlx.core as mx
    ix = _index(src / "transformer")
    names = ix.names()
    quant_bases = {n[: -len(".scales")] for n in names if n.endswith(".scales")}
    src_bits = {stored_bits(ix.entries[b + ".weight"].shape, ix.entries[b + ".scales"].shape)[0] for b in quant_bases}
    blocks: dict[int, list[str]] = {}
    rest: list[str] = []
    for n in names:
        m = _BLOCK.match(n)
        (blocks.setdefault(int(m.group(1)), []) if m else rest).append(n)
    dst = out / "transformer"
    wmap: dict[str, str] = {}
    per_layer: dict[str, int] = {}
    meta = {"format": "mlx", "shuttrr": "qwenimage"}

    def emit(group: list[str]) -> dict:
        t = {}
        done = set()
        for n in sorted(group):
            base = n.rsplit(".", 1)[0]
            if base in quant_bases:
                if base in done:
                    continue
                done.add(base)
                stored = stored_bits(ix.entries[base + ".weight"].shape, ix.entries[base + ".scales"].shape)[0]
                tb = stored if (bits is None or bits == stored or KEEP.search(dit_name(base))) else bits
                db = dit_name(base)
                if tb == stored:
                    for suf in (".weight", ".scales", ".biases"):
                        t[db + suf] = _arr(ix, base + suf)           # the stored bytes, renamed
                else:
                    t[db + ".weight"], t[db + ".scales"], t[db + ".biases"] = _requant(ix, base, tb)
                per_layer[db] = tb
                if (base + ".bias") in ix.entries:
                    t[db + ".bias"] = _arr(ix, base + ".bias")
                    done.add(base)
            elif n.endswith(".bias") and base in quant_bases:
                continue
            else:
                t[dit_name(n)] = _arr(ix, n)
        mx.eval(*t.values())
        return t

    t0 = time.time()
    t = emit(rest)
    _save(dst / "rest.safetensors", t, meta)
    wmap.update({k: "rest.safetensors" for k in t})
    ids = sorted(blocks)
    for s in range(0, len(ids), SHARD_BLOCKS):
        fname = f"blocks-{s:03d}.safetensors"
        t = {}
        for i in ids[s:s + SHARD_BLOCKS]:
            t.update(emit(blocks[i]))
        _save(dst / fname, t, meta)
        wmap.update({k: fname for k in t})
        del t
        mx.clear_cache()
        log(f"  transformer blocks {s}..{min(s + SHARD_BLOCKS, len(ids)) - 1} ({time.time() - t0:.0f} s)")
    hist: dict[int, int] = {}
    for b in per_layer.values():
        hist[b] = hist.get(b, 0) + 1
    _write_index(dst, wmap, {"source_bits": sorted(src_bits), "bits_hist": hist, "group_size": GROUP})
    ix.close()
    return {"blocks": len(ids), "source_bits": sorted(src_bits), "bits": bits or max(src_bits),
            "layers_by_bits": hist, "requantised": bits is not None and bits not in src_bits,
            "bytes": sum(p.stat().st_size for p in dst.glob("*.safetensors"))}


def convert_text_encoder(src: Path, out: Path, te_bits: Iterable[int], log=print) -> dict[str, Any]:
    import mlx.core as mx
    ix = _index(src / "text_encoder")
    lm: dict[Any, list[tuple[str, str]]] = {}
    vis: list[tuple[str, str]] = []
    for n in ix.names():
        c = te_name(n)
        if c is None:
            continue
        comp, name = c
        if comp == "vision":
            vis.append((n, name))
        else:
            m = re.match(r"^layers\.(\d+)\.", name)
            lm.setdefault(int(m.group(1)) if m else "rest", []).append((n, name))
    meta = {"format": "mlx", "shuttrr": "qwenimage"}
    variants = [("text_encoder", None)] + [(f"text_encoder_q{b}", b) for b in te_bits]
    layers = sorted(k for k in lm if k != "rest")
    for folder, b in variants:
        te, wmap = out / folder, {}
        t = {name: _arr(ix, n) for n, name in lm["rest"]}
        _save(te / "rest.safetensors", t, meta)
        wmap.update({k: "rest.safetensors" for k in t})
        for s in range(0, len(layers), 4):
            fname = f"layers-{s:03d}.safetensors"
            t = {}
            for i in layers[s:s + 4]:
                for n, name in sorted(lm[i], key=lambda x: x[1]):
                    a = _arr(ix, n)
                    if b and name.endswith(".weight") and a.ndim == 2 and "norm" not in name:
                        base = name[: -len(".weight")]
                        t[base + ".weight"], t[base + ".scales"], t[base + ".biases"] = mx.quantize(
                            a.astype(mx.bfloat16), group_size=GROUP, bits=b)
                    else:
                        t[name] = a
            mx.eval(*t.values())
            _save(te / fname, t, meta)
            wmap.update({k: fname for k in t})
            del t
            mx.clear_cache()
        _write_index(te, wmap, {"layers": len(layers), "bits": b or 16})
        log(f"  {folder}: {len(layers)} layers ({sum(p.stat().st_size for p in te.glob('*.safetensors')) / 1e9:.1f} GB)")
    t = {}
    for n, name in sorted(vis, key=lambda x: x[1]):
        a = _arr(ix, n)
        if name == "patch_embed.proj.weight" and a.ndim == 5:
            a = mx.transpose(a, (0, 4, 1, 2, 3))         # MLX conv (O, T, H, W, C) -> transformers (O, C, T, H, W)
        t[name] = a
    mx.eval(*t.values())
    _save(out / "vision" / "model.safetensors", t, meta)
    _write_index(out / "vision", {k: "model.safetensors" for k in t}, {})
    ix.close()
    return {"layers": len(layers), "variants": [v for v, _ in variants]}


def convert_vae(src: Path, out: Path, log=print) -> dict[str, Any]:
    """The VAE tensors unchanged (mflux names, MLX layouts, bf16): shutter/families/qwenimage/vae.py is mflux's VAE."""
    from shutter.families.qwenimage.vae import build
    ix = _index(src / "vae")
    t = {n: _arr(ix, n) for n in ix.names()}
    build(t, encoder=True)                   # strict names / shapes check
    _save(out / "vae" / "model.safetensors", t, {"format": "mlx", "shuttrr": "qwenimage"})
    _write_index(out / "vae", {k: "model.safetensors" for k in t}, {})
    ix.close()
    log(f"  vae: {len(t)} tensors")
    return {"tensors": len(t), "dtype": "BF16"}


def convert(src: Path, out: Path, bits: Optional[int] = None, te_bits: Iterable[int] = (),
            tokenizer: Optional[Path] = None, share_te: Optional[Path] = None, log=print) -> dict[str, Any]:
    src, out = Path(src).expanduser(), Path(out).expanduser()
    if bits not in (None, 4, 5, 6, 8):
        raise ValueError("bits must be 4, 5, 6 or 8")
    for sub in ("transformer", "text_encoder", "vae"):
        if not (src / sub).is_dir():
            raise FileNotFoundError(f"{src} has no {sub}/ (expected an mflux-saved Qwen-Image build)")
    tok = Path(tokenizer).expanduser() if tokenizer else src / "tokenizer" / "tokenizer.json"
    if not tok.exists() and not share_te:
        raise FileNotFoundError(f"no tokenizer.json ({tok}); pass --tokenizer")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"Qwen-Image build from {src} -> {out}")
    info: dict[str, Any] = {"format": "shuttrr-qwenimage", "version": 1, "variant": "qwen-image-edit-2511",
                            "zero_cond_t": True, "group_size": GROUP, "source": str(src)}
    man = src / "manifest.json"
    if man.exists():
        info["source_manifest"] = json.loads(man.read_text())
    info["transformer"] = convert_transformer(src, out, bits, log)
    if share_te:
        share = Path(share_te).expanduser()
        for sub in [p.name for p in share.iterdir() if p.is_dir() and (p.name.startswith("text_encoder")
                                                                         or p.name in ("vision", "vae", "tokenizer"))]:
            if not (out / sub).exists():
                os.symlink(share / sub, out / sub)
        info["shared_from"] = str(share)
        info["text_encoder"] = json.loads((share / "qwenimage.json").read_text()).get("text_encoder")
    else:
        info["text_encoder"] = convert_text_encoder(src, out, te_bits, log)
        info["vae"] = convert_vae(src, out, log)
        (out / "tokenizer").mkdir(exist_ok=True)
        shutil.copy(tok, out / "tokenizer" / "tokenizer.json")
    info["files"] = {str(p.relative_to(out)): _sha(p) for p in sorted(out.glob("transformer/*.safetensors"))}
    info["seconds"] = round(time.time() - t0, 1)
    (out / "qwenimage.json").write_text(json.dumps(info, indent=1))
    log(f"done in {info['seconds']:.0f} s")
    return info


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, default=None, help="transformer bits (default: as stored)")
    ap.add_argument("--te", default="", help="extra prompt-reader builds, e.g. q8,q4")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--share-te", default=None)
    a = ap.parse_args(list(argv) if argv is not None else None)
    te_bits = [int(x.strip().lstrip("q")) for x in a.te.split(",") if x.strip()]
    convert(Path(a.src), Path(a.out), a.bits, te_bits, a.tokenizer, a.share_te)
    return 0


if __name__ == "__main__":
    sys.exit(main())
