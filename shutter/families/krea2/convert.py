"""Convert Krea 2 Turbo source weights to an MLX Shuttrr build.

Sources (ComfyUI / original naming):

    krea2_turbo_int8_convrot.safetensors   the 28-block single-stream DiT, int8 tensorwise ConvRot
    qwen3vl_4b_int8_convrot.safetensors    Qwen3-VL-4B-Instruct language model (36 layers), int8 ConvRot
    qwen_image_vae.safetensors             Qwen-Image VAE (BF16), remapped to the engine's QwenVAE names

The int8 ConvRot weights are dequantized and unrotated, then re-quantized as MLX affine int8 (group 64) with the
same (weight, scales, biases) layout mflux/Shuttrr builds use. Norms and small tensors keep their source dtype
(F32 stays F32, BF16 stays BF16); the VAE is stored F32 (the engine's QwenVAE runs it in float32).

Output layout:

    transformer/  shell.safetensors + block-00..27.safetensors + model.safetensors.index.json
    text_encoder/ embed.safetensors + layer-00..34.safetensors + model.safetensors.index.json
    vae/          vae.safetensors + model.safetensors.index.json
    tokenizer/    tokenizer.json, tokenizer_config.json, generation_config.json, config.json
    krea2.json    manifest (sources, layout, quantization)
    convert_krea2.py  copy of this converter

Each component is built in a temporary folder and renamed into place, so a conversion interrupted half way leaves
no partial component behind. Components can be converted separately (`--only dit|te|vae|all`).

    python -m shutter.families.krea2.convert \\
        --staging ~/models/krea2-turbo-staging \\
        --out ~/.shutter/models/Krea-2-Turbo-8bit \\
        --tokenizer /path/to/qwen3vl-tokenizer-files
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

import numpy as np

DIT_SOURCE = "krea2_turbo_int8_convrot.safetensors"
TE_SOURCE = "qwen3vl_4b_int8_convrot.safetensors"
VAE_SOURCE = "qwen_image_vae.safetensors"
TE_PREFIX = "model.language_model."
TE_SKIP_LAYER = 35
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "config.json")
QUANT_BITS = 8
QUANT_GROUP = 64
_BLOCK = re.compile(r"^blocks\.(\d+)\.")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _source_index(path: Path):
    from shutter.core.stream import SafetensorsIndex
    if not path.exists():
        raise FileNotFoundError(f"source checkpoint not found: {path}")
    return SafetensorsIndex([str(path)], nocache=True)


def _quantize(value):
    """MLX affine int8 group 64: rows of `value` bf16 [out, in] -> (q uint32 [out, in/4], scales, biases bf16)."""
    import mlx.core as mx
    if value.ndim != 2 or value.shape[1] % QUANT_GROUP:
        raise ValueError(f"cannot quantize shape {tuple(value.shape)} at group size {QUANT_GROUP}")
    q, scales, biases = mx.quantize(value.astype(mx.bfloat16), group_size=QUANT_GROUP, bits=QUANT_BITS)
    mx.eval(q, scales, biases)
    return q, scales, biases


def _save_shard(path: Path, tensors: dict) -> int:
    """Evaluate and write one .safetensors shard atomically; returns the number of tensor bytes."""
    import mlx.core as mx
    mx.eval(list(tensors.values()))
    nbytes = int(sum(int(a.nbytes) for a in tensors.values()))
    # mx.save_safetensors appends ".safetensors" to paths that lack it, so the temp name ends in .safetensors
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}.safetensors")
    mx.save_safetensors(str(tmp), tensors, metadata={"format": "mlx"})
    os.replace(tmp, path)
    return nbytes


def _replace_dir(tmp: Path, final: Path) -> None:
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)


def _component_names(index, expected: set[str], q_bases: set[str], source_names: list[str],
                     expected_shapes: dict[str, tuple], log, source_prefix: str = "") -> dict:
    """Convert one group of source tensors to target-name tensors, strictly matching `expected`.

    `expected` holds unquantized module parameter names (a quantized Linear appears as `<base>.weight` in `expected`
    and as `<base>.weight/.scales/.biases` after quantization), `q_bases` the Linear bases stored int8 ConvRot.
    `source_prefix` is prepended to local names when looking them up in the source checkpoint (e.g. the
    `model.language_model.` prefix of the Qwen3-VL text encoder).
    """
    import mlx.core as mx
    from shutter.families.fasth3.convert_singularity import _source_value_from_index
    out: dict = {}
    consumed: set[str] = set()
    src_names = set(index.names())
    for base in sorted(q_bases):
        if base + ".weight" not in expected:
            raise ValueError(f"quantized source weight {base}.weight is not a model parameter")
        src_base = source_prefix + base
        if src_base + ".weight_scale" not in src_names:
            raise ValueError(f"source is missing tensor {src_base}.weight_scale")
        value = _source_value_from_index(src_base + ".weight", index)
        want = expected_shapes[base + ".weight"]
        if tuple(value.shape) != tuple(want):
            raise ValueError(f"{base}.weight: source shape {tuple(value.shape)}, model expects {tuple(want)}")
        q, scales, biases = _quantize(value)
        out[f"{base}.weight"], out[f"{base}.scales"], out[f"{base}.biases"] = q, scales, biases
        consumed.update({f"{src_base}.weight", f"{src_base}.weight_scale", f"{src_base}.comfy_quant"})
        del value
        mx.clear_cache()
    for name in sorted(expected):
        if name in out:
            continue
        src_name = source_prefix + name
        if src_name in src_names:
            arr = index.to_mlx(src_name)
            want = expected_shapes[name]
            if tuple(arr.shape) != tuple(want):
                raise ValueError(f"{name}: source shape {tuple(arr.shape)}, model expects {tuple(want)}")
            out[name] = arr
            consumed.add(src_name)
        elif name + ".scales" in out:
            continue
        else:
            raise ValueError(f"source is missing tensor {src_name}")
    extra = sorted(set(source_names) - consumed)
    if extra:
        raise ValueError(f"unconsumed source tensors: {extra[:5]}{' ...' if len(extra) > 5 else ''}")
    log(f"  {len(out)} tensors ({len(q_bases)} int8 re-quantized)")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# DiT
# ---------------------------------------------------------------------------------------------------------------------

def convert_dit(staging: Path, out_dir: Path, log=print) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from shutter.families.krea2.model import DIT_CONFIG, SingleStreamDiT
    src = staging / DIT_SOURCE
    t0 = time.time()
    index = _source_index(src)
    names = index.names()
    expected_shapes = {n: tuple(v.shape) for n, v in tree_flatten(SingleStreamDiT(**DIT_CONFIG).parameters())}
    expected = set(expected_shapes)
    q_bases = {n[: -len(".weight_scale")] for n in names if n.endswith(".weight_scale")}
    if len(expected) != 878 and DIT_CONFIG["layers"] == 28:
        log(f"warning: MLX model has {len(expected)} parameters (expected 878)")
    block_ids = sorted({int(m.group(1)) for n in expected if (m := _BLOCK.match(n))})
    log(f"transformer: {len(expected)} parameters, {len(q_bases)} int8 linears, blocks {block_ids[0]}..{block_ids[-1]}")

    tmp = out_dir / f".transformer.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    weight_map: dict[str, str] = {}
    total = 0

    def write(filename: str, expected_names: list[str], source_names: list[str]) -> None:
        nonlocal total
        qb = {b for b in q_bases if b + ".weight" in set(expected_names)}
        tensors = _component_names(index, set(expected_names), qb, source_names, expected_shapes, log)
        total += _save_shard(tmp / filename, tensors)
        for n in tensors:
            weight_map[n] = filename
        del tensors
        mx.clear_cache()

    def block_of(n: str):
        m = _BLOCK.match(n)
        return int(m.group(1)) if m else None

    # shell: everything outside blocks.N.
    shell_exp = [n for n in expected if block_of(n) is None]
    shell_src = [n for n in names if block_of(n) is None]
    log(f"transformer/shell.safetensors: {len(shell_exp)} parameters")
    write("shell.safetensors", shell_exp, shell_src)
    for b in block_ids:
        exp = [n for n in expected if block_of(n) == b]
        src_n = [n for n in names if block_of(n) == b]
        log(f"transformer/block-{b:02d}.safetensors")
        write(f"block-{b:02d}.safetensors", exp, src_n)

    # a quantized Linear appears as <base>.weight/.scales/.biases instead of the single <base>.weight
    want: set[str] = set()
    for n in expected:
        if n.endswith(".weight") and n[:-len(".weight")] in q_bases:
            want.update({n, n[:-len(".weight")] + ".scales", n[:-len(".weight")] + ".biases"})
        else:
            want.add(n)
    if set(weight_map) != want:
        raise ValueError("transformer: converted names do not match the model parameters")
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    _replace_dir(tmp, out_dir / "transformer")
    log(f"transformer done: {len(weight_map)} tensors, {total / 1e9:.2f} GB, {time.time() - t0:.1f}s")
    return {"file": src.name, "bytes": src.stat().st_size, "sha256": _sha256(src), "tensors": len(weight_map),
            "quantization": f"int8 tensorwise ConvRot -> dequantized, unrotated, MLX affine int8 group {QUANT_GROUP} "
                            f"({QUANT_BITS} bits)"}


# ---------------------------------------------------------------------------------------------------------------------
# Text encoder (Qwen3-VL-4B language model)
# ---------------------------------------------------------------------------------------------------------------------

def convert_te(staging: Path, out_dir: Path, log=print) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from shutter.families.krea2.model import TE_CONFIG, EncoderLayer, TextEncoder
    from shutter.families.fasth3.convert_singularity import _source_value_from_index
    src = staging / TE_SOURCE
    t0 = time.time()
    index = _source_index(src)
    names = index.names()
    te_names = [n for n in names if n.startswith(TE_PREFIX)]
    visual = [n for n in names if not n.startswith(TE_PREFIX)]
    embed_shapes = {n: tuple(v.shape) for n, v in tree_flatten(TextEncoder(build_layers=False, **TE_CONFIG).parameters())}
    layer_shapes = {n: tuple(v.shape) for n, v in tree_flatten(EncoderLayer(**TE_CONFIG).parameters())}

    tmp = out_dir / f".text_encoder.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    weight_map: dict[str, str] = {}
    total = 0
    consumed: set[str] = set()

    # token embedding (int8 ConvRot)
    log("text_encoder/embed.safetensors")
    emb_src = TE_PREFIX + "embed_tokens"
    value = _source_value_from_index(emb_src + ".weight", index)
    want = embed_shapes["embed_tokens.weight"]
    if tuple(value.shape) != tuple(want):
        raise ValueError(f"embed_tokens.weight: source shape {tuple(value.shape)}, model expects {tuple(want)}")
    q, scales, biases = _quantize(value)
    del value
    embed = {"embed_tokens.weight": q, "embed_tokens.scales": scales, "embed_tokens.biases": biases}
    total += _save_shard(tmp / "embed.safetensors", embed)
    for n in embed:
        weight_map[n] = "embed.safetensors"
    consumed.update({emb_src + ".weight", emb_src + ".weight_scale", emb_src + ".comfy_quant"})
    del embed
    mx.clear_cache()

    layers = sorted({int(m.group(1)) for n in te_names if (m := re.match(r"^layers\.(\d+)\.", n[len(TE_PREFIX):]))})
    log(f"text encoder: {len(layers)} layers in source ({layers[0]}..{layers[-1]}), model uses 0..34")
    for i in range(TE_SKIP_LAYER):
        if i not in layers:
            raise ValueError(f"source has no layer {i}")
        prefix = f"{TE_PREFIX}layers.{i}."
        src_n = [n for n in te_names if n.startswith(prefix)]
        exp = {f"layers.{i}.{k}": v for k, v in layer_shapes.items()}
        q_bases = {k[: -len(".weight")] for k in exp
                   if f"{TE_PREFIX}{k[: -len('.weight')]}.weight_scale" in index.names()}
        log(f"text_encoder/layer-{i:02d}.safetensors")
        tensors = _component_names(index, set(exp), q_bases, src_n, exp, log, source_prefix=TE_PREFIX)
        total += _save_shard(tmp / f"layer-{i:02d}.safetensors", tensors)
        for n in tensors:
            weight_map[n] = f"layer-{i:02d}.safetensors"
        consumed.update(src_n)
        del tensors
        mx.clear_cache()

    leftover = sorted(set(te_names) - consumed)
    allowed = {f"{TE_PREFIX}layers.{TE_SKIP_LAYER}.{k}" for k in
               [n for n in te_names if n.startswith(f"{TE_PREFIX}layers.{TE_SKIP_LAYER}.")]}
    allowed.add(TE_PREFIX + "norm.weight")
    # every tensor of layer 35 and the final norm is intentionally unused
    bad = [n for n in leftover if not (n.startswith(f"{TE_PREFIX}layers.{TE_SKIP_LAYER}.")
                                       or n == TE_PREFIX + "norm.weight")]
    if bad:
        raise ValueError(f"unconsumed text encoder tensors: {bad[:5]}{' ...' if len(bad) > 5 else ''}")
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    _replace_dir(tmp, out_dir / "text_encoder")
    log(f"text encoder done: {len(weight_map)} tensors, {total / 1e9:.2f} GB, {time.time() - t0:.1f}s "
        f"(skipped {len(visual)} vision tensors, layer {TE_SKIP_LAYER} and the final norm)")
    return {"file": src.name, "bytes": src.stat().st_size, "sha256": _sha256(src), "tensors": len(weight_map),
            "quantization": f"int8 tensorwise ConvRot -> dequantized, unrotated, MLX affine int8 group {QUANT_GROUP} "
                            f"({QUANT_BITS} bits); layers 0..34 (layer 35 and final norm dropped); vision tower skipped",
            "skipped": {"visual_tensors": len(visual), "layer_35_tensors": len([n for n in te_names if n.startswith(f"{TE_PREFIX}layers.{TE_SKIP_LAYER}.")]),
                        "final_norm_tensors": len([n for n in te_names if n == TE_PREFIX + "norm.weight"])}}


# ---------------------------------------------------------------------------------------------------------------------
# VAE (Qwen-Image VAE -> engine QwenVAE mflux names)
# ---------------------------------------------------------------------------------------------------------------------

_UPSAMPLE_TARGETS = {}
for _i in range(15):
    if _i <= 2:
        _UPSAMPLE_TARGETS[_i] = f"decoder.up_block0.resnets.{_i}"
    elif _i == 3:
        _UPSAMPLE_TARGETS[_i] = "decoder.up_block0.upsamplers.0"
    elif _i <= 6:
        _UPSAMPLE_TARGETS[_i] = f"decoder.up_block1.resnets.{_i - 4}"
    elif _i == 7:
        _UPSAMPLE_TARGETS[_i] = "decoder.up_block1.upsamplers.0"
    elif _i <= 10:
        _UPSAMPLE_TARGETS[_i] = f"decoder.up_block2.resnets.{_i - 8}"
    elif _i == 11:
        _UPSAMPLE_TARGETS[_i] = "decoder.up_block2.upsamplers.0"
    else:
        _UPSAMPLE_TARGETS[_i] = f"decoder.up_block3.resnets.{_i - 12}"

_RESNET_SUFFIX = {
    "residual.0.gamma": ("norm1.weight", None),
    "residual.2.weight": ("conv1.conv3d.weight", (0, 2, 3, 4, 1)),
    "residual.2.bias": ("conv1.conv3d.bias", None),
    "residual.3.gamma": ("norm2.weight", None),
    "residual.6.weight": ("conv2.conv3d.weight", (0, 2, 3, 4, 1)),
    "residual.6.bias": ("conv2.conv3d.bias", None),
    "shortcut.weight": ("skip_conv.conv3d.weight", (0, 2, 3, 4, 1)),
    "shortcut.bias": ("skip_conv.conv3d.bias", None),
}
_CONV3D_T = (0, 2, 3, 4, 1)
_CONV2D_T = (0, 2, 3, 1)


def vae_target(name: str):
    """(target name, transpose or None) for an engine QwenVAE parameter, or None to skip the source tensor."""
    if name.startswith(("encoder.", "conv1.", "quant_conv.")):
        return None
    if name.startswith("conv2."):                                  # -> post_quant_conv (kernel 1x1)
        suffix = name[len("conv2."):]
        return (f"post_quant_conv.conv3d.{suffix}", _CONV3D_T if suffix == "weight" else None)
    if not name.startswith("decoder."):
        return None
    rest = name[len("decoder."):]
    if rest.startswith("conv1."):
        suffix = rest[len("conv1."):]
        return (f"decoder.conv_in.conv3d.{suffix}", _CONV3D_T if suffix == "weight" else None)
    if rest == "head.0.gamma":
        return ("decoder.norm_out.weight", None)
    if rest.startswith("head.2."):
        suffix = rest[len("head.2."):]
        return (f"decoder.conv_out.conv3d.{suffix}", _CONV3D_T if suffix == "weight" else None)
    m = re.match(r"^middle\.(\d+)\.(.+)$", rest)
    if m:
        idx, sub = int(m.group(1)), m.group(2)
        if idx in (0, 2):
            if sub not in _RESNET_SUFFIX:
                raise ValueError(f"unexpected VAE tensor {name}")
            suffix, tr = _RESNET_SUFFIX[sub]
            return (f"decoder.mid_block.resnets.{idx // 2}.{suffix}", tr)
        # middle.1: attention block
        if sub == "norm.gamma":
            return ("decoder.mid_block.attentions.0.norm.weight", None)
        if sub == "to_qkv.weight":
            return ("decoder.mid_block.attentions.0.to_qkv.weight", _CONV2D_T)
        if sub == "to_qkv.bias":
            return ("decoder.mid_block.attentions.0.to_qkv.bias", None)
        if sub == "proj.weight":
            return ("decoder.mid_block.attentions.0.proj.weight", _CONV2D_T)
        if sub == "proj.bias":
            return ("decoder.mid_block.attentions.0.proj.bias", None)
        raise ValueError(f"unexpected VAE tensor {name}")
    m = re.match(r"^upsamples\.(\d+)\.(.+)$", rest)
    if m:
        idx, sub = int(m.group(1)), m.group(2)
        base = _UPSAMPLE_TARGETS[idx]
        if idx in (3, 7, 11):                                      # upsampler: resample conv (+ unused time_conv)
            if sub.startswith("resample.1."):
                suffix = sub[len("resample.1."):]
                return (f"{base}.resample_conv.{suffix}", _CONV2D_T if suffix == "weight" else None)
            return None                                            # time_conv: only used for multi-frame latents
        if sub not in _RESNET_SUFFIX:
            raise ValueError(f"unexpected VAE tensor {name}")
        suffix, tr = _RESNET_SUFFIX[sub]
        return (f"{base}.{suffix}", tr)
    raise ValueError(f"unexpected VAE tensor {name}")


def convert_vae(staging: Path, out_dir: Path, log=print) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from shutter.families.qwenimage.vae import QwenVAE
    src = staging / VAE_SOURCE
    t0 = time.time()
    index = _source_index(src)
    expected = {n: tuple(v.shape) for n, v in tree_flatten(QwenVAE(encoder=False).parameters())}
    converted: dict = {}
    skipped = []
    for name in index.names():
        t = vae_target(name)
        if t is None:
            skipped.append(name)
            continue
        target, tr = t
        if target in converted:
            raise ValueError(f"VAE: duplicate target {target} (from {name})")
        arr = index.to_mlx(name)
        if tr is not None:
            arr = mx.transpose(arr, tr)
        arr = arr.astype(mx.float32)
        if target not in expected:
            raise ValueError(f"VAE: {name} -> {target} is not an engine QwenVAE parameter")
        if tuple(arr.shape) != expected[target]:
            raise ValueError(f"VAE: {name} -> {target} shape {tuple(arr.shape)}, model expects {expected[target]}")
        converted[target] = arr
    missing = [k for k in expected if k not in converted and ".time_conv." not in k]
    if missing:
        raise ValueError(f"VAE: missing tensors {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    log(f"vae: {len(index.names())} source -> {len(converted)} tensors ({len(skipped)} skipped: encoder / conv1 / "
        f"time_conv), f32")
    tmp = out_dir / f".vae.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    total = _save_shard(tmp / "vae.safetensors", converted)
    weight_map = {n: "vae.safetensors" for n in converted}
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    del converted
    mx.clear_cache()
    _replace_dir(tmp, out_dir / "vae")
    log(f"vae done: {len(weight_map)} tensors, {total / 1e6:.0f} MB, {time.time() - t0:.1f}s")
    return {"file": src.name, "bytes": src.stat().st_size, "sha256": _sha256(src), "tensors": len(weight_map),
            "quantization": "none (BF16 source, stored F32, engine QwenVAE decoder names)",
            "skipped": skipped}


# ---------------------------------------------------------------------------------------------------------------------
# tokenizer, manifest, CLI
# ---------------------------------------------------------------------------------------------------------------------

def copy_tokenizer(tokenizer_dir: Path, out_dir: Path, log=print) -> None:
    src = Path(tokenizer_dir).expanduser()
    missing = [f for f in TOKENIZER_FILES if not (src / f).exists()]
    if missing:
        raise FileNotFoundError(f"tokenizer folder {src} is missing {', '.join(missing)}")
    tmp = out_dir / f".tokenizer.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for f in TOKENIZER_FILES:
        shutil.copy2(src / f, tmp / f)
    _replace_dir(tmp, out_dir / "tokenizer")
    log(f"tokenizer: copied {', '.join(TOKENIZER_FILES)}")


def write_manifest(out_dir: Path, staging: Path, sources: dict) -> None:
    path = out_dir / "krea2.json"
    old = {}
    if path.exists():
        try:
            old = json.loads(path.read_text())
        except Exception:
            old = {}
    merged = dict(old.get("sources") or {})
    merged.update({k: v for k, v in sources.items() if v})
    manifest = {
        "format": 1,
        "family": "krea2",
        "name": "Krea 2 Turbo",
        "variant": "krea-2-turbo-8bit",
        "config": dict(old.get("config") or {}),
        "layout": {
            "transformer": "shell.safetensors + block-00..27.safetensors (blocks.N.* names, MLX module paths)",
            "text_encoder": "embed.safetensors + layer-00..34.safetensors (Qwen3-VL-4B language model)",
            "vae": "vae.safetensors (engine QwenVAE decoder, mflux names, f32)",
            "tokenizer": "Qwen3-VL-4B-Instruct tokenizer files",
        },
        "sources": merged,
        "converter": "shutter/families/krea2/convert.py (copy: convert_krea2.py)",
        "staging": str(staging),
        "created": old.get("created") or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    conv = Path(__file__).resolve()
    dst = out_dir / "convert_krea2.py"
    if conv != dst:
        shutil.copy2(conv, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Convert Krea 2 Turbo sources to an MLX Shuttrr build")
    ap.add_argument("--staging", required=True, type=Path, help="folder with the source .safetensors files")
    ap.add_argument("--out", required=True, type=Path, help="target build folder")
    ap.add_argument("--only", default="all", choices=("all", "dit", "te", "vae"),
                    help="convert one component (vae also copies the tokenizer and writes the manifest)")
    ap.add_argument("--tokenizer", type=Path, default=None,
                    help="folder with the Qwen3-VL tokenizer files (tokenizer.json, ...)")
    ap.add_argument("--no-sha256", action="store_true", help="skip hashing the (large) source files")
    args = ap.parse_args(argv)
    staging = args.staging.expanduser().resolve()
    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(*a, flush=True)
    log(f"staging {staging} -> build {out_dir}")
    sources: dict = {}
    if args.only in ("all", "dit"):
        sources["transformer"] = convert_dit(staging, out_dir, log)
        if args.no_sha256:
            sources["transformer"]["sha256"] = None
    if args.only in ("all", "te"):
        sources["text_encoder"] = convert_te(staging, out_dir, log)
        if args.no_sha256:
            sources["text_encoder"]["sha256"] = None
    if args.only in ("all", "vae"):
        sources["vae"] = convert_vae(staging, out_dir, log)
        if args.no_sha256:
            sources["vae"]["sha256"] = None
    tok = args.tokenizer
    if tok is None:
        for cand in (staging / "qwen3vl", staging / "tokenizer"):
            if (cand / "tokenizer.json").exists():
                tok = cand
                break
    if args.only in ("all", "vae"):
        if tok is None:
            raise SystemExit("no tokenizer folder found: pass --tokenizer DIR with tokenizer.json etc.")
        copy_tokenizer(tok, out_dir, log)
    write_manifest(out_dir, staging, sources)
    log(f"manifest written: {out_dir / 'krea2.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
