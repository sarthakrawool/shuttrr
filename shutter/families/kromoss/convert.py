"""Convert the Kromoss (MOSS-Image) source weights to an MLX Shuttrr build.

Sources (staging folder, as downloaded from huggingface.co/lodestones/Kromoss):

    kromoss_int8_convrot.safetensors     the 42-block MOSSImageTransformer, int8 tensorwise ConvRot
                                         (qkv fused, o, ffn_up_gate, ffn_down per block; `.comfy_quant` metadata)
    text_encoder/model-0000{1..4}-of-00004.safetensors   Qwen3.5-9B text model (+ unused vision tower), BF16
    vae/diffusion_pytorch_model.safetensors              FLUX.2 VAE (AutoencoderKLFlux2), F32
    tokenizer/                                            chat_template.jinja, tokenizer.json, tokenizer_config.json

The DiT's int8 ConvRot weights are dequantized and unrotated, the fused qkv is split into q/k/v, and everything
is re-quantized as MLX affine int8 (group 64) with the same (weight, scales, biases) layout mflux/Shuttrr builds
use. The shell stays bf16 (rope.bands fp32). The text encoder is stored as released (bf16) one aligned file per
layer, with the RMSNorm weights stored as (1 + w) fp32 (the HF Qwen3.5 convention at run time); the vision tower
is skipped. The VAE is stored F32 under its diffusers decoder names; the BatchNorm running mean/var go into a
separate bn.safetensors for the latent shift/scale.

Output layout:

    transformer/  shell.safetensors + block-00..41.safetensors + model.safetensors.index.json
    text_encoder/ embed.safetensors + layer-00..31.safetensors + norm.safetensors
                  + model.safetensors.index.json
    vae/          vae.safetensors + bn.safetensors + model.safetensors.index.json
    tokenizer/    chat_template.jinja, tokenizer.json, tokenizer_config.json
    kromoss.json  manifest (config.text_config, layout, sources, quantization)
    convert_kromoss.py  copy of this converter

Each component is built in a temporary folder and renamed into place, so a conversion interrupted half way leaves
no partial component behind. Components can be converted separately (`--only dit|te|vae|all`).

    python -m shutter.families.kromoss.convert \\
        --staging ~/models/kromoss-staging \\
        --out ~/.shutter/models/Kromoss-8bit \\
        --only all --no-sha256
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

DIT_SOURCE = "kromoss_int8_convrot.safetensors"
TE_DIR = "text_encoder"
TE_FILES = tuple(f"model-0000{i}-of-00004.safetensors" for i in range(1, 5))
TE_LAYERS = 32
VAE_SOURCE = "vae/diffusion_pytorch_model.safetensors"
TOKENIZER_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")
QUANT_BITS = 8
QUANT_GROUP = 64
DIT_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
NORM_KEYS = (".input_layernorm.weight", ".post_attention_layernorm.weight", ".q_norm.weight", ".k_norm.weight")
_BLOCK = re.compile(r"^layers\.(\d+)\.")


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
    """MLX affine int8 group 64: rows of `value` [out, in] -> (q uint32 [out, in/4], scales, biases bf16)."""
    import mlx.core as mx
    if value.ndim != 2 or value.shape[1] % QUANT_GROUP:
        raise ValueError(f"cannot quantize shape {tuple(value.shape)} at group size {QUANT_GROUP}")
    q, scales, biases = mx.quantize(mx.contiguous(value).astype(mx.bfloat16), group_size=QUANT_GROUP, bits=QUANT_BITS)
    mx.eval(q, scales, biases)
    return q, scales, biases


def _save_shard(path: Path, tensors: dict) -> int:
    """Evaluate and write one .safetensors shard atomically; returns the number of tensor bytes."""
    import mlx.core as mx
    mx.eval(list(tensors.values()))
    nbytes = int(sum(int(a.nbytes) for a in tensors.values()))
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}.safetensors")
    mx.save_safetensors(str(tmp), tensors, metadata={"format": "mlx"})
    os.replace(tmp, path)
    return nbytes


def _replace_dir(tmp: Path, final: Path) -> None:
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)


# ---------------------------------------------------------------------------------------------------------------------
# DiT
# ---------------------------------------------------------------------------------------------------------------------

def _dit_expected():
    """Expected (shape, quantized) for every target tensor of the 8-bit DiT built from stored names."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten
    from shutter.families.kromoss.model import DIT_CONFIG, MOSSImageTransformer

    dit = MOSSImageTransformer(**DIT_CONFIG)
    base = dict(tree_flatten(dit.parameters()))
    # same structure the pipeline builds at run time: bf16 compute weights (rope.bands fp32), int8 on proj.*
    cast = {n: (v if n == "rope.bands" else v.astype(mx.bfloat16)) for n, v in base.items()}
    dit.update(tree_unflatten(list(cast.items())), strict=False)
    n_layers = int(DIT_CONFIG["num_layers"])
    qset = {f"layers.{i}.proj.{t}" for i in range(n_layers) for t in DIT_TARGETS}
    nn.quantize(dit, class_predicate=lambda p, m: {"bits": QUANT_BITS, "group_size": QUANT_GROUP} if p in qset else False)
    out = {}
    for n, v in tree_flatten(dit.parameters()):
        out[n] = tuple(v.shape)
    want = set(out)
    return out, qset, want


def convert_dit(staging: Path, out_dir: Path, log=print) -> dict:
    import mlx.core as mx
    from shutter.families.fasth3.convert_singularity import _source_value_from_index
    src = staging / DIT_SOURCE
    t0 = time.time()
    index = _source_index(src)
    names = index.names()
    expected_shapes, qset, want = _dit_expected()
    shell_names = [n for n in names if not n.startswith("layers.")]
    block_ids = sorted({int(m.group(1)) for n in names if (m := _BLOCK.match(n))})
    log(f"transformer: {len(expected_shapes)} model tensors, {len(qset)} int8 linears, blocks "
        f"{block_ids[0]}..{block_ids[-1]}")
    dim, ffn = 3072, 8192

    tmp = out_dir / f".transformer.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    weight_map: dict[str, str] = {}
    total = 0
    consumed: set[str] = set()
    have: set[str] = set()

    # shell: everything outside layers.N.
    shell_exp = {n: s for n, s in expected_shapes.items() if not n.startswith("layers.")}
    tensors = {}
    for n in sorted(shell_exp):
        if n not in names:
            raise ValueError(f"source is missing tensor {n}")
        arr = index.to_mlx(n)
        if tuple(arr.shape) != shell_exp[n]:
            raise ValueError(f"{n}: source shape {tuple(arr.shape)}, model expects {shell_exp[n]}")
        arr = arr.astype(mx.float32) if n == "rope.bands" else arr.astype(mx.bfloat16)
        tensors[n] = arr
        consumed.add(n)
    extra = sorted(set(shell_names) - consumed)
    if extra:
        raise ValueError(f"unconsumed shell tensors: {extra[:5]}{' ...' if len(extra) > 5 else ''}")
    if set(tensors) != set(shell_exp):
        raise ValueError(f"shell: missing model tensors {sorted(set(shell_exp) - set(tensors))[:5]}")
    total += _save_shard(tmp / "shell.safetensors", tensors)
    for n in tensors:
        weight_map[n] = "shell.safetensors"
    have.update(tensors)
    log(f"transformers/shell.safetensors: {len(tensors)} tensors")
    del tensors
    mx.clear_cache()

    for b in block_ids:
        tb = time.time()
        lp = f"layers.{b}."
        src_n = [n for n in names if n.startswith(lp)]
        local = {n[len(lp):]: n for n in src_n}
        exp_src = {"comfy_attention.config", "norm1.weight", "norm2.weight", "q_norm.weight", "k_norm.weight"}
        for t in ("qkv", "o", "ffn_up_gate", "ffn_down"):
            exp_src.update({f"proj.{t}.weight", f"proj.{t}.weight_scale", f"proj.{t}.comfy_quant"})
        if set(local) != exp_src:
            raise ValueError(f"layer {b}: unexpected source tensors "
                             f"extra={sorted(set(local) - exp_src)[:5]} missing={sorted(exp_src - set(local))[:5]}")
        out = {}
        for n in ("norm1.weight", "norm2.weight", "q_norm.weight", "k_norm.weight"):
            arr = index.to_mlx(lp + n).astype(mx.bfloat16)
            if tuple(arr.shape) != expected_shapes[lp + n]:
                raise ValueError(f"{lp}{n}: source shape {tuple(arr.shape)}, model expects {expected_shapes[lp + n]}")
            out[lp + n] = arr

        def quant(parts):
            for target, value in parts:
                base = f"{lp}proj.{target}"
                q, scales, biases = _quantize(value)
                for suffix, arr in (("weight", q), ("scales", scales), ("biases", biases)):
                    n = f"{base}.{suffix}"
                    if n not in want:
                        raise ValueError(f"unexpected model tensor {n}")
                    if tuple(arr.shape) != expected_shapes[n]:
                        raise ValueError(f"{n}: converted shape {tuple(arr.shape)}, model expects "
                                         f"{expected_shapes[n]}")
                    out[n] = arr
                    del arr
                del value

        qkv = _source_value_from_index(lp + "proj.qkv.weight", index)
        if tuple(qkv.shape) != (3 * dim, dim):
            raise ValueError(f"{lp}proj.qkv.weight: source shape {tuple(qkv.shape)}, expected {(3 * dim, dim)}")
        quant([("q", qkv[0:dim]), ("k", qkv[dim:2 * dim]), ("v", qkv[2 * dim:3 * dim])])
        del qkv
        mx.clear_cache()
        for target, shape in (("o", (dim, dim)), ("ffn_up_gate", (2 * ffn, dim)), ("ffn_down", (dim, ffn))):
            value = _source_value_from_index(lp + f"proj.{target}.weight", index)
            if tuple(value.shape) != shape:
                raise ValueError(f"{lp}proj.{target}.weight: source shape {tuple(value.shape)}, expected {shape}")
            quant([(target, value)])
            mx.clear_cache()
        consumed.update(src_n)
        fname = f"block-{b:02d}.safetensors"
        total += _save_shard(tmp / fname, out)
        for n in out:
            weight_map[n] = fname
        have.update(out)
        log(f"transformer/{fname}: {len(out)} tensors ({time.time() - tb:.1f}s)")
        del out
        mx.clear_cache()

    extra = sorted(set(names) - consumed)
    if extra:
        raise ValueError(f"unconsumed source tensors: {extra[:5]}{' ...' if len(extra) > 5 else ''}")
    if have != want:
        raise ValueError(f"transformer: converted names do not match the model parameters "
                         f"(missing {sorted(want - have)[:5]}, extra {sorted(have - want)[:5]})")
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    index.close()
    _replace_dir(tmp, out_dir / "transformer")
    log(f"transformer done: {len(weight_map)} tensors, {total / 1e9:.2f} GB, {time.time() - t0:.1f}s")
    return {"file": src.name, "bytes": src.stat().st_size, "sha256": _sha256(src), "tensors": len(weight_map),
            "quantization": f"int8 tensorwise ConvRot -> dequantized, unrotated, qkv split into q/k/v, MLX affine "
                            f"int8 group {QUANT_GROUP} ({QUANT_BITS} bits) on proj.*; shell bf16, rope.bands f32"}


# ---------------------------------------------------------------------------------------------------------------------
# Text encoder (Qwen3.5-9B text model, BF16 source)
# ---------------------------------------------------------------------------------------------------------------------

def _f32_from_bf16_one_plus(a: np.ndarray, dt: str) -> np.ndarray:
    """Stored bf16 w -> fp32 (1 + w), exact."""
    f = (a.astype(np.uint32) << 16).view(np.float32) if dt == "BF16" else a.astype(np.float32)
    return (f + 1.0).astype(np.float32)


def convert_te(staging: Path, out_dir: Path, log=print) -> dict:
    from mlx.utils import tree_flatten
    from shutter.core.stream import SafetensorsIndex
    from shutter.families.drama3.mlx_lm_models.qwen3_5 import DecoderLayer, TextModelArgs
    from shutter.families.magi2.stfile import drop_cache, write_aligned

    src_dir = staging / TE_DIR
    files = [str(src_dir / f) for f in TE_FILES]
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f"text encoder shards not assembled: {[Path(f).name for f in missing]}")
    t0 = time.time()
    index = SafetensorsIndex(files, nocache=True)
    names = index.names()
    emb_candidates = [n for n in names if n.endswith("embed_tokens.weight")]
    if len(emb_candidates) != 1:
        raise ValueError(f"cannot find the embed_tokens.weight tensor (found {emb_candidates[:3]})")
    emb_name = emb_candidates[0]
    prefix = emb_name[: -len("embed_tokens.weight")]
    prefixed = [n for n in names if n.startswith(prefix)]
    other = [n for n in names if not n.startswith(prefix)]
    bad_other = [n for n in other if not n.startswith("visual.")]
    if bad_other:
        raise ValueError(f"unexpected non-prefix text encoder tensors: {bad_other[:5]}")
    local_names = [n[len(prefix):] for n in prefixed]
    local_set = set(local_names)

    tcfg = json.loads((src_dir / "config.json").read_text())
    text_config = tcfg.get("text_config", tcfg)
    args = TextModelArgs.from_dict(dict(text_config))
    if int(args.num_hidden_layers) != TE_LAYERS:
        raise ValueError(f"text encoder config has {args.num_hidden_layers} layers, expected {TE_LAYERS}")

    expected_layers = {}
    for li in range(TE_LAYERS):
        sh = DecoderLayer(args, li)
        expected_layers[li] = {k: tuple(v.shape) for k, v in tree_flatten(sh.parameters())}
    exp_all = {"embed_tokens.weight", "norm.weight"}
    for li, d in expected_layers.items():
        exp_all.update(f"layers.{li}.{k}" for k in d)
    if local_set != exp_all:
        raise ValueError(f"text encoder tensor names differ from the model: missing "
                         f"{sorted(exp_all - local_set)[:5]}, extra {sorted(local_set - exp_all)[:5]}")

    tmp = out_dir / f".text_encoder.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    weight_map: dict[str, str] = {}
    total = 0

    # embed (BF16 raw rows; read_rows_nocache reads the prompt's rows only)
    log("text_encoder/embed.safetensors")
    if index.entries[emb_name].dtype != "BF16":
        raise ValueError(f"embed_tokens.weight: source dtype {index.entries[emb_name].dtype}, expected BF16")
    arr = index.read(emb_name)          # uint16 bits for BF16
    if tuple(arr.shape) != (int(args.vocab_size), int(args.hidden_size)):
        raise ValueError(f"embed_tokens.weight: source shape {arr.shape}, expected "
                         f"{(int(args.vocab_size), int(args.hidden_size))}")
    raw = np.ascontiguousarray(arr).reshape(-1).view(np.uint8)
    nbytes = write_aligned(str(tmp / "embed.safetensors"),
                           {"embed_tokens.weight": ("BF16", tuple(arr.shape), memoryview(raw))})
    weight_map["embed_tokens.weight"] = "embed.safetensors"
    total += nbytes
    del arr, raw
    log(f"  {nbytes / 1e9:.2f} GB")

    for li in range(TE_LAYERS):
        lp = f"{prefix}layers.{li}."
        exp = expected_layers[li]
        tensors = {}
        for n in prefixed:
            if not n.startswith(lp):
                continue
            k = n[len(lp):]
            if k not in exp:
                raise ValueError(f"unexpected tensor {n} for layer {li}")
            dt = index.entries[n].dtype
            a = index.read(n)
            if k.endswith("conv1d.weight") and a.ndim == 3 and a.shape[-1] != 1:
                a = np.ascontiguousarray(np.moveaxis(a, 2, 1))
            if any(("." + k).endswith(s) for s in NORM_KEYS) and a.ndim == 1:
                a = np.ascontiguousarray(_f32_from_bf16_one_plus(a, dt))
                dt = "F32"
            elif dt != "BF16":
                a = a.astype(np.float32)
                dt = "F32"
            if tuple(a.shape) != exp[k]:
                raise ValueError(f"{n}: converted shape {tuple(a.shape)}, model expects {exp[k]}")
            tensors[k] = (dt, a.shape, memoryview(np.ascontiguousarray(a).reshape(-1).view(np.uint8)))
        if set(tensors) != set(exp):
            raise ValueError(f"layer {li}: missing tensors {sorted(set(exp) - set(tensors))[:5]}")
        nbytes = write_aligned(str(tmp / f"layer-{li:02d}.safetensors"), tensors)
        total += nbytes
        for k in tensors:
            weight_map[f"layers.{li}.{k}"] = f"layer-{li:02d}.safetensors"
        drop_cache(files)
        if li % 4 == 0 or li == TE_LAYERS - 1:
            log(f"text_encoder/layer-{li:02d}.safetensors: {len(tensors)} tensors ({time.time() - t0:.1f}s)")
        del tensors

    norm_name = prefix + "norm.weight"
    a = index.read(norm_name)
    norm_f32 = np.ascontiguousarray(_f32_from_bf16_one_plus(a, index.entries[norm_name].dtype))
    if norm_f32.shape != (int(args.hidden_size),):
        raise ValueError(f"norm.weight: shape {norm_f32.shape}, expected {(int(args.hidden_size),)}")
    nbytes = write_aligned(str(tmp / "norm.safetensors"),
                           {"norm.weight": ("F32", norm_f32.shape, memoryview(norm_f32.reshape(-1).view(np.uint8)))})
    total += nbytes
    weight_map["norm.weight"] = "norm.safetensors"
    log(f"text_encoder/norm.safetensors: (1 + w) f32, {len(norm_f32)} values")

    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    index.close()
    _replace_dir(tmp, out_dir / "text_encoder")
    src_bytes = sum(Path(f).stat().st_size for f in files)
    log(f"text encoder done: {len(weight_map)} tensors, {total / 1e9:.2f} GB, {time.time() - t0:.1f}s "
        f"(skipped {len(other)} vision tensors)")
    shas = {Path(f).name: _sha256(Path(f)) for f in files}
    return {"files": list(TE_FILES), "bytes": src_bytes, "sha256": shas, "tensors": len(weight_map),
            "quantization": "none (BF16 source stored BF16; RMSNorm weights stored as (1 + w) F32)",
            "layers": TE_LAYERS, "skipped": {"visual_tensors": len(other)}}


# ---------------------------------------------------------------------------------------------------------------------
# VAE (FLUX.2 AutoencoderKLFlux2 decoder, F32)
# ---------------------------------------------------------------------------------------------------------------------

def convert_vae(staging: Path, out_dir: Path, log=print) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from shutter.families.ideogram4mlx.vae import VAE, mlx_weight

    src = staging / VAE_SOURCE
    t0 = time.time()
    index = _source_index(src)
    names = index.names()
    sel = {}
    for n in names:
        if n.startswith(("decoder.", "post_quant_conv.")):
            sel[n] = index.to_mlx(n).astype(mx.float32)
    bn = {}
    for n in ("bn.running_mean", "bn.running_var"):
        if n not in names:
            raise ValueError(f"VAE source is missing {n}")
        bn[n] = index.to_mlx(n).astype(mx.float32)
    if tuple(bn["bn.running_mean"].shape) != (128,) or tuple(bn["bn.running_var"].shape) != (128,):
        raise ValueError(f"unexpected BatchNorm stat shapes: {bn['bn.running_mean'].shape}, "
                         f"{bn['bn.running_var'].shape}")
    skipped = [n for n in names if n not in sel and n not in bn]
    vae = VAE(encoder=False, decoder=True, ch=96, ch_mult=(1, 2, 4, 4), num_res_blocks=2, z_channels=32)
    expected = {n: tuple(v.shape) for n, v in tree_flatten(vae.parameters())}
    for n, arr in sel.items():
        w = mlx_weight(n, arr)
        if n not in expected:
            raise ValueError(f"VAE: {n} is not an engine VAE decoder parameter")
        if tuple(w.shape) != expected[n]:
            raise ValueError(f"VAE: {n} shape {tuple(w.shape)}, model expects {expected[n]}")
    missing = sorted(set(expected) - set(sel))
    if missing:
        raise ValueError(f"VAE: missing tensors {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    log(f"vae: {len(names)} source -> {len(sel)} decoder tensors + {len(bn)} bn stats "
        f"({len(skipped)} skipped: encoder / quant_conv / bn counter), f32")
    tmp = out_dir / f".vae.tmp-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    total = _save_shard(tmp / "vae.safetensors", sel)
    total += _save_shard(tmp / "bn.safetensors", bn)
    weight_map = {n: "vae.safetensors" for n in sel}
    (tmp / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    del sel, bn
    mx.clear_cache()
    index.close()
    _replace_dir(tmp, out_dir / "vae")
    log(f"vae done: {len(weight_map)} tensors, {total / 1e6:.0f} MB, {time.time() - t0:.1f}s")
    return {"file": VAE_SOURCE, "bytes": src.stat().st_size, "sha256": _sha256(src), "tensors": len(weight_map),
            "quantization": "none (F32 source stored F32, diffusers AutoencoderKLFlux2 decoder names; "
                            "BatchNorm running mean/var in bn.safetensors)",
            "skipped": {"encoder_tensors": len([n for n in skipped if n.startswith("encoder.")]),
                        "quant_conv_tensors": len([n for n in skipped if n.startswith("quant_conv.")]),
                        "bn_num_batches_tracked": len([n for n in skipped if n.startswith("bn.")])}}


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
    path = out_dir / "kromoss.json"
    old = {}
    if path.exists():
        try:
            old = json.loads(path.read_text())
        except Exception:
            old = {}
    merged = dict(old.get("sources") or {})
    merged.update({k: v for k, v in sources.items() if v})
    config = dict(old.get("config") or {})
    cfg_path = staging / TE_DIR / "config.json"
    if cfg_path.exists():
        tc = json.loads(cfg_path.read_text())
        text_config = tc.get("text_config", tc)
        config["text_config"] = dict(text_config)
    manifest = {
        "format": 1,
        "family": "kromoss",
        "name": "Kromoss",
        "variant": "kromoss-8bit",
        "config": config,
        "layout": {
            "transformer": "shell.safetensors + block-00..41.safetensors (layers.N.* names, MLX module paths; "
                           "proj.{q,k,v,o,ffn_up_gate,ffn_down} MLX affine int8 group 64)",
            "text_encoder": "embed.safetensors + layer-00..31.safetensors + norm.safetensors (Qwen3.5-9B text "
                            "model, bf16; RMSNorm weights stored (1 + w) f32)",
            "vae": "vae.safetensors (FLUX.2 AutoencoderKLFlux2 decoder, diffusers names, f32) + bn.safetensors "
                   "(BatchNorm running mean/var, f32; latent shift/scale)",
            "tokenizer": "Qwen3.5-9B tokenizer files (chat_template.jinja, tokenizer.json, tokenizer_config.json)",
        },
        "sources": merged,
        "converter": "shutter/families/kromoss/convert.py (copy: convert_kromoss.py)",
        "staging": str(staging),
        "created": old.get("created") or time.strftime("%Y-%m-%dT%H:%M:%S"),
        "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    conv = Path(__file__).resolve()
    dst = out_dir / "convert_kromoss.py"
    if conv != dst:
        shutil.copy2(conv, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Convert Kromoss sources to an MLX Shuttrr build")
    ap.add_argument("--staging", required=True, type=Path, help="folder with the source .safetensors files")
    ap.add_argument("--out", required=True, type=Path, help="target build folder")
    ap.add_argument("--only", default="all", choices=("all", "dit", "te", "vae"),
                    help="convert one component (vae also copies the tokenizer and writes the manifest)")
    ap.add_argument("--tokenizer", type=Path, default=None,
                    help="folder with the tokenizer files (chat_template.jinja, tokenizer.json, ...)")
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
        for cand in (staging / "tokenizer", staging / "qwen3_5"):
            if (cand / "tokenizer.json").exists():
                tok = cand
                break
    if args.only in ("all", "vae"):
        if tok is None:
            raise SystemExit("no tokenizer folder found: pass --tokenizer DIR with tokenizer.json etc.")
        copy_tokenizer(tok, out_dir, log)
    write_manifest(out_dir, staging, sources)
    log(f"manifest written: {out_dir / 'kromoss.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
