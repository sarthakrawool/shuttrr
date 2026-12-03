"""Build a Shuttrr FastH3 folder from the released pieces.

    python -m shutter.families.fasth3.convert --fasth3 <FastH3-8-Step-V2> --fl2va <MiniMax-H3/FL2VA> \
        --h3image <a Shuttrr MiniMax-H3-Image build> [--x2 <MiniMax-H3-X2-Detail-v1.safetensors>] --out <folder>

    python -m shutter.families.fasth3.convert omni --src <FastVideo-FastH3-Omni-8-Step-V1> \
        --base <a Shuttrr FastH3 build> --out <folder> [--bits 4|8]          (FastH3 Omni, see build_omni)

What it writes:

    transformer-bf16/  the released bf16 shards, hard-linked: what the SSD streaming steps read (faster per step and
                   the original precision); leave out with --no-bf16
    transformer/   the FastH3 transformer, every large matrix MLX 8-bit (group 64, mx.quantize), one shard per block
                   (`transformer_blocks.N.*`) plus `shell.safetensors` (embedders, token refiner, time MLP, heads).
                   Names stay the checkpoint's diffusers names. ~36 GB (65 GB bf16).
    text_encoder/  MiniMax H3's Qwen3-VL-32B text layers (the 50 H3 reads), hard-linked from the H3-Image build: it
    tokenizer/     is the same encoder (H3-Image ships MiniMax H3's text encoder), so no second copy is kept.
    vision/        the Qwen3-VL vision tower (first / last frame), hard-linked from the H3-Image build when present.
    video_vae/     MiniMax H3's video VAE (decoder for the clip, encoder for first / last frames), hard-linked.
    audio_vae/     MiniMax H3's audio VAE, hard-linked.
    x2/            the optional 2x detail decoder, hard-linked.
    scheduler/, audio_scheduler/, fastvideo_inference.json, LICENSE, NOTICE   from the FastH3 release.
    fasth3.json    what was built, from what.

Conversion reads one block at a time (the source shards are memory-mapped), so it needs a few GB of memory.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

QUANT_BITS, QUANT_GROUP = 8, 64

#: matrices stored 8-bit (suffix of the tensor name, `.weight`)
QUANTIZED = (".attn.to_q.weight", ".attn.to_k.weight", ".attn.to_v.weight", ".attn.to_out.0.weight",
             ".attn.to_gate_compress.weight", ".ff.net.0.proj.weight", ".ff.net.2.weight",
             ".adaln_proj.linear.weight")
QUANTIZED_TOP = ("context_embedder.weight",)
#: kept float32 (the release's mixed precision: these feed every row or every block the same way)
FLOAT32 = ("proj_in.", "audio_proj_in.", "time_embedder.", "proj_out.", "audio_proj_out.")


def _link(src: Path, dst: Path) -> None:
    """Hard-link a file or a folder tree (falls back to a copy across volumes)."""
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for p in src.iterdir():
            _link(p, dst / p.name)
        return
    if dst.exists():
        if dst.stat().st_ino == src.stat().st_ino or dst.stat().st_size == src.stat().st_size:
            return
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


#: in a 4-bit build these stay 8-bit: the modulation (scales every row of a block), the gate of the compressed attention
#: branch and the text embedder are small and sensitive; the big attention / FFN matrices go to 4 bits
KEEP_8BIT_IN_Q4 = (".adaln_proj.linear.weight", ".attn.to_gate_compress.weight", "context_embedder.weight")


def quantize_tensor(name: str, t, bits: int = QUANT_BITS):
    """{name: tensor} as stored in the build. bits 8 / 4: MLX affine (group 64); bits "w8": int8 symmetric per output
    channel (`.weight` int8 + `.w8scale` float32) for the W8A8 tensor-unit path, the modulation stays affine 8-bit."""
    import mlx.core as mx
    if bits == "w8" and name.startswith("transformer_blocks.") and name.endswith(QUANTIZED) \
            and not name.endswith(".adaln_proj.linear.weight"):
        from shutter.families.fasth3 import w8a8
        q, sc = w8a8.quantize_weight(t)
        base = name[: -len(".weight")]
        return {f"{base}.weight": q, f"{base}.w8scale": sc}
    if bits == "w8":
        bits = 8
    if name.endswith(QUANTIZED) or name in QUANTIZED_TOP:
        w = t.astype(mx.bfloat16)
        b_ = 8 if bits == 4 and (name.endswith(KEEP_8BIT_IN_Q4) or name in KEEP_8BIT_IN_Q4) else bits
        q, s, b = mx.quantize(w, group_size=QUANT_GROUP, bits=b_)
        base = name[: -len(".weight")]
        return {f"{base}.weight": q, f"{base}.scales": s, f"{base}.biases": b}
    if name.startswith(FLOAT32):
        return {name: t.astype(mx.float32)}
    return {name: t}


def convert_transformer(src: Path, out: Path, log=print, bits=QUANT_BITS) -> dict:
    import mlx.core as mx
    name = "diffusion_pytorch_model.safetensors.index.json"
    if not (src / name).exists():
        name = "model.safetensors.index.json"          # a build's transformer-bf16/ (hard links to the release)
    idx = json.loads((src / name).read_text())["weight_map"]
    out.mkdir(parents=True, exist_ok=True)
    blocks: dict[int, list[str]] = {}
    shell: list[str] = []
    for n in idx:
        if n.startswith("transformer_blocks."):
            blocks.setdefault(int(n.split(".")[1]), []).append(n)
        else:
            shell.append(n)
    maps: dict[str, mx.array] = {}

    def tensors(names):
        by_file: dict[str, list[str]] = {}
        for n in names:
            by_file.setdefault(idx[n], []).append(n)
        got = {}
        for f, ns in by_file.items():
            if f not in maps:
                maps.clear()               # one source shard mapped at a time
                maps[f] = mx.load(str(src / f))
            arr = maps[f]
            for n in ns:
                got[n] = arr[n]
        return got

    weight_map: dict[str, str] = {}
    total = 0

    def write(names, fname):
        nonlocal total
        stored = {}
        for n, t in tensors(sorted(names)).items():
            stored.update(quantize_tensor(n, t, bits))
        mx.eval(list(stored.values()))
        mx.save_safetensors(str(out / fname), stored, metadata={"format": "mlx"})
        for k in stored:
            weight_map[k] = fname
        total += (out / fname).stat().st_size
        del stored
        mx.clear_cache()

    t0 = time.time()
    write(shell, "shell.safetensors")
    for i in sorted(blocks):
        write(blocks[i], f"block-{i:02d}.safetensors")
        log(f"block {i + 1}/{len(blocks)} ({time.time() - t0:.0f} s)")
    maps.clear()
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total, "quantization": {"bits": bits, "group_size": QUANT_GROUP}},
         "weight_map": weight_map}, indent=1))
    shutil.copy2(src / "config.json", out / "config.json")
    return {"bytes": total, "blocks": len(blocks), "seconds": round(time.time() - t0, 1)}


def build(fasth3: Path, fl2va: Path, h3image: Path, out: Path, x2: Path | None = None, log=print,
          link_bf16: bool = True, q4: bool = False) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    info: dict = {"format": "shuttrr-fasth3-1", "family": "fasth3", "variant": "fasth3-8-step-v2",
                  "sources": {"transformer": "FastVideo/FastVideo-FastH3-8-Step-V2 (bf16) -> MLX 8-bit g64",
                              "text_encoder": f"hard links to {h3image}/text_encoder (MiniMax H3 Qwen3-VL-32B, 50 "
                                              "layers, from leejet's Q4_K_M GGUF)",
                              "video_vae": "MiniMax-H3 FL2VA video_vae", "audio_vae": "MiniMax-H3 FL2VA audio_vae"}}
    tr = out / "transformer"
    if not (tr / "model.safetensors.index.json").exists():
        info["transformer"] = convert_transformer(fasth3 / "transformer", tr, log)
    q4d = out / "transformer-q4"
    if q4 and not (q4d / "model.safetensors.index.json").exists():
        info["transformer_q4"] = convert_transformer(fasth3 / "transformer", q4d, log, bits=4)
    # the original bf16 stack, hard-linked (no extra disk on the same volume): what the streaming steps read
    bf = out / "transformer-bf16"
    if link_bf16 and not (bf / "model.safetensors.index.json").exists():
        bf.mkdir(parents=True, exist_ok=True)
        src = fasth3 / "transformer"
        for f in src.glob("diffusion_pytorch_model*.safetensors"):
            _link(f, bf / f.name)
        shutil.copy2(src / "config.json", bf / "config.json")
        shutil.copy2(src / "diffusion_pytorch_model.safetensors.index.json", bf / "model.safetensors.index.json")
        info["transformer_bf16"] = "hard links to the released bf16 shards (streaming steps)"
    for sub in ("scheduler", "audio_scheduler"):
        if (fasth3 / sub).is_dir():
            _link(fasth3 / sub, out / sub)
    for f in ("fastvideo_inference.json", "LICENSE", "NOTICE", "README.md"):
        if (fasth3 / f).exists():
            _link(fasth3 / f, out / f)
    for sub in ("text_encoder", "tokenizer", "vision"):
        if (h3image / sub).is_dir():
            _link(h3image / sub, out / sub)
    hi = json.loads((h3image / "h3image.json").read_text()) if (h3image / "h3image.json").exists() else {}
    info["text_encoder"] = hi.get("text_encoder")
    for sub in ("video_vae", "audio_vae"):
        _link(fl2va / sub, out / sub)
    if x2 is not None and Path(x2).exists():
        (out / "x2").mkdir(exist_ok=True)
        _link(Path(x2), out / "x2" / Path(x2).name)
        for f in ("LICENSE", "NOTICE"):
            if (Path(x2).parent / f).exists():
                _link(Path(x2).parent / f, out / "x2" / f)
        info["x2"] = Path(x2).name
    old = json.loads((out / "fasth3.json").read_text()) if (out / "fasth3.json").exists() else {}
    info = {**old, **info}
    (out / "fasth3.json").write_text(json.dumps(info, indent=1))
    return info


def build_omni(src: Path, base: Path, out: Path, bits=4, log=print) -> dict:
    """A FastH3 Omni build: the released Ref2VA PDD transformer (`transformer_ref/`, bf16) converted to `transformer/`
    (4-bit by default: attention / FFN 4-bit, modulation, compression gate and text embedder 8-bit; the widened
    output heads stay float32), everything else hard-linked from an existing Shuttrr FastH3 build (`base`): the
    text encoder, tokenizer, vision tower, VAEs and 2x decoder are MiniMax H3's own and shared."""
    out.mkdir(parents=True, exist_ok=True)
    tr = out / "transformer"
    info: dict = {"format": "shuttrr-fasth3-1", "family": "fasth3", "variant": "fasth3-omni-8-step-v1",
                  "task": "ref2va",
                  "sources": {"transformer": f"FastVideo/FastVideo-FastH3-Omni-8-Step-V1 transformer_ref (bf16) -> "
                                             f"MLX {bits}-bit g64",
                              "shared": f"hard links to {base} (text encoder, tokenizer, vision, VAEs, x2)"}}
    if not (tr / "model.safetensors.index.json").exists():
        info["transformer"] = convert_transformer(src / "transformer_ref", tr, log, bits=bits)
    for sub in ("scheduler", "audio_scheduler"):
        if (src / sub).is_dir():
            _link(src / sub, out / sub)
    for f in ("fastvideo_inference.json", "README.md", "checkpoint-identity.json"):
        if (src / f).exists():
            _link(src / f, out / f)
    for f in ("LICENSE", "NOTICE"):
        if (base / f).exists():
            _link(base / f, out / f)
    for sub in ("text_encoder", "tokenizer", "vision", "video_vae", "audio_vae", "x2"):
        if (base / sub).is_dir():
            _link(base / sub, out / sub)
    bi = json.loads((base / "fasth3.json").read_text()) if (base / "fasth3.json").exists() else {}
    info["text_encoder"] = bi.get("text_encoder")
    if bi.get("x2"):
        info["x2"] = bi["x2"]
    old = json.loads((out / "fasth3.json").read_text()) if (out / "fasth3.json").exists() else {}
    info = {**old, **info}
    (out / "fasth3.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    if len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "omni":
        ap = argparse.ArgumentParser(description="FastH3 Omni: convert transformer_ref and link the shared parts")
        ap.add_argument("omni")
        ap.add_argument("--src", required=True, type=Path, help="FastVideo-FastH3-Omni-8-Step-V1 download")
        ap.add_argument("--base", required=True, type=Path, help="an existing Shuttrr FastH3 build (shared parts)")
        ap.add_argument("--out", required=True, type=Path)
        ap.add_argument("--bits", default="4", choices=["4", "8"])
        a = ap.parse_args()
        print(json.dumps(build_omni(a.src.expanduser(), a.base.expanduser(), a.out.expanduser(), int(a.bits)),
                         indent=1), flush=True)
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasth3", required=True, type=Path)
    ap.add_argument("--fl2va", required=True, type=Path)
    ap.add_argument("--h3image", required=True, type=Path)
    ap.add_argument("--x2", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--no-bf16", action="store_true", help="leave out transformer-bf16/ (streaming then reads 8-bit)")
    ap.add_argument("--q4", action="store_true", help="also build transformer-q4/ (4-bit attention + FFN, ~19 GB): "
                    "the low-memory streaming stack for 16-24 GB Macs")
    a = ap.parse_args()
    print(json.dumps(build(a.fasth3.expanduser(), a.fl2va.expanduser(), a.h3image.expanduser(), a.out.expanduser(),
                           a.x2.expanduser() if a.x2 else None, link_bf16=not a.no_bf16, q4=a.q4), indent=1),
          flush=True)


if __name__ == "__main__":
    main()
