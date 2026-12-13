"""Convert the WAS MiniMax H3 Singularity V2 pruned ConvRot checkpoint to an MLX FastH3 build.

The source is ComfyUI's native MiniMax H3 state dict in one safetensors file. ConvRot int8
weights are dequantized and unrotated before being repacked as MLX affine int8 (group 64).
This is an offline conversion; it does not edit Shuttrr's config or install/restart the engine.

    python -m shutter.families.fasth3.convert_singularity \
        --src ~/.shutter/models/MiniMax-H3-Singularity-V2-Ref2VA-Convrot-Int8/Minimax-h3_Singularity_ref2va_v2_pruned_int8_convrot_r2.safetensors \
        --base ~/.shutter/models/FastH3-8-Step-V2-MLX-8bit \
        --contract /path/to/singularity-ref2va-contract.json \
        --out ~/.shutter/models/MiniMax-H3-Singularity-V2-Ref2VA-MLX-8bit

The contract is required rather than guessed: the fine-tune's DMD/PDD schedule must match its
actual training metadata. The base build supplies the shared H3 text encoder, VAEs, tokenizer,
vision tower, MiniMax license and notices.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from shutter.families.fasth3.convert import FLOAT32, QUANT_GROUP, QUANTIZED, QUANTIZED_TOP, _link

VARIANT = "singularity-v2-ref2va"
CURVE_ROWS, CURVE_DIM = 1025, 8
_BLOCK = re.compile(r"^transformer_blocks\.(\d+)\.")
_BLOCK_SRC = re.compile(r"^blocks\.(\d+)\.(.*)$")
_REFINER_SRC = re.compile(r"^token_refiner\.blocks\.(\d+)\.(.*)$")


def _hadamard(group_size: int) -> np.ndarray:
    """Comfy-Kitchen's normalized regular Hadamard matrix used by ConvRot."""
    h = np.asarray([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
                   dtype=np.float32)
    if group_size < 4 or int(math.log(group_size, 4)) != math.log(group_size, 4):
        raise ValueError(f"ConvRot group size must be a power of four, got {group_size}")
    while h.shape[0] < group_size:
        h = np.kron(h, np.asarray([[1, 1, 1, -1], [1, 1, -1, 1],
                                   [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=np.float32))
    return h / math.sqrt(group_size)


def _convrot_config(value) -> dict:
    """Decode a ComfyUI `.comfy_quant` uint8 JSON tensor."""
    raw = bytes(int(x) for x in value.tolist())
    return json.loads(raw.decode("utf-8"))


def unrotate_convrot(q, scale, group_size: int):
    """Return original-orientation weights from Comfy's row-scaled ConvRot int8 representation."""
    import mlx.core as mx

    qf = q.astype(mx.float32)
    sc = scale.astype(mx.float32)
    if sc.ndim == 1:
        sc = sc[:, None]
    rotated = qf * sc
    out_features, in_features = rotated.shape
    if in_features % group_size:
        raise ValueError(f"ConvRot K={in_features} is not divisible by group size {group_size}")
    h = mx.array(_hadamard(group_size))
    groups = rotated.reshape(out_features, in_features // group_size, group_size)
    # Source stores W @ H.T; H is orthogonal, so the inverse is W_rot @ H.
    return mx.matmul(groups, h).reshape(out_features, in_features)


def source_key_to_target(key: str) -> list[tuple[str, str]]:
    """Map ComfyUI MiniMax H3 parameter names to Shuttrr FastH3 names.

    The returned pairs are (target key, transform): transform is `qkv-q`, `qkv-k`,
    `qkv-v`, `swiglu-up-gate`, or `identity`.
    """
    for prefix in ("model.diffusion_model.", "diffusion_model."):
        if key.startswith(prefix):
            key = key[len(prefix):]

    if key == "adaln_t_table":
        return [(key, "identity")]
    if key == "rope.inv_freq":
        return [("rope_inv_freq", "identity")]
    if key == "token_refiner.final_norm.weight":
        return [(key, "identity")]
    for source, target in (("video_patch_proj", "proj_in"), ("audio_patch_proj", "audio_proj_in"),
                           ("condition_proj", "context_embedder")):
        if key.startswith(source + ".") and key.rsplit(".", 1)[-1] in ("weight", "bias"):
            return [(key.replace(source, target, 1), "identity")]

    m = _REFINER_SRC.match(key)
    if m:
        key = f"token_refiner.refiner_blocks.{m.group(1)}.{m.group(2)}"
        kind = "refiner"
    else:
        m = _BLOCK_SRC.match(key)
        if m:
            key = f"transformer_blocks.{m.group(1)}.{m.group(2)}"
            kind = "block"
        else:
            kind = ""

    if key.startswith("final_layer."):
        key = key.replace("final_layer.norm.", "norm_out.norm.")
        key = key.replace("final_layer.adaln_proj.linear.", "norm_out.linear.")
        key = key.replace("final_layer.video_out.", "proj_out.")
        key = key.replace("final_layer.audio_out.", "audio_proj_out.")
        if key in ("norm_out.norm.weight", "norm_out.linear.weight", "norm_out.linear.bias",
                   "proj_out.weight", "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias"):
            return [(key, "identity")]
        raise ValueError(f"unsupported final-layer parameter: {key}")

    if key.endswith(".attn.qkv_proj.weight"):
        base = key[:-len("qkv_proj.weight")]
        return [(base + f"to_{name}.weight", f"qkv-{name}") for name in ("q", "k", "v")]
    if key.endswith(".attn.q_norm.weight"):
        return [(key.replace(".attn.q_norm.", ".attn.norm_q."), "identity")]
    if key.endswith(".attn.k_norm.weight"):
        return [(key.replace(".attn.k_norm.", ".attn.norm_k."), "identity")]
    if key.endswith(".attn.out_proj.weight"):
        return [(key.replace(".attn.out_proj.", ".attn.to_out.0."), "identity")]
    if key.endswith(".mlp.fc1.weight"):
        return [(key.replace(".mlp.fc1.", ".ff.net.0.proj."), "swiglu-up-gate")]
    if key.endswith(".mlp.fc2.weight"):
        return [(key.replace(".mlp.fc2.", ".ff.net.2."), "identity")]

    if kind == "refiner":
        allowed = {
            "norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight",
            "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight", "final_norm.weight",
        }
    elif kind == "block":
        allowed = {
            "norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight",
            "attn.out_proj.weight", "attn.to_gate_compress.weight", "mlp.fc1.weight", "mlp.fc2.weight",
            "adaln_proj.linear.weight", "adaln_proj.linear.bias",
        }
    else:
        allowed = set()
    prefix = "token_refiner.refiner_blocks." if kind == "refiner" else "transformer_blocks."
    suffix = key.removeprefix(prefix)
    suffix = suffix.split(".", 1)[1] if "." in suffix else ""
    if suffix in allowed:
        return [(key, "identity")]
    raise ValueError(f"unsupported Singularity source parameter: {key}")


def _apply_transform(value, transform: str):
    import mlx.core as mx

    if transform == "identity":
        return value
    if transform.startswith("qkv-"):
        part = {"q": 0, "k": 1, "v": 2}[transform[-1]]
        if value.shape[0] % 3:
            raise ValueError(f"Fused qkv output width must divide by 3, got {value.shape}")
        return mx.split(value, 3, axis=0)[part]
    if transform == "swiglu-up-gate":
        if value.shape[0] % 2:
            raise ValueError(f"SwiGLU fc1 output width must divide by 2, got {value.shape}")
        gate, up = mx.split(value, 2, axis=0)  # ComfyUI stores [gate; up], FastH3 expects [value; gate].
        return mx.concatenate([up, gate], axis=0)
    raise ValueError(f"unknown source transform {transform}")


def _quantize_target(name: str, value):
    """Emit the same group-64 MLX affine weight triplet as the FastH3 8-bit converter."""
    import mlx.core as mx

    if name.startswith(FLOAT32):
        return {name: value.astype(mx.float32)}
    if not name.endswith(".weight") or value.ndim != 2:
        return {name: value}
    if not (name.endswith(QUANTIZED) or name in QUANTIZED_TOP):
        return {name: value}
    if value.shape[1] < QUANT_GROUP or value.shape[1] % QUANT_GROUP:
        return {name: value}
    q, scales, biases = mx.quantize(value.astype(mx.bfloat16), group_size=QUANT_GROUP, bits=8)
    base = name[:-len(".weight")]
    return {f"{base}.weight": q, f"{base}.scales": scales, f"{base}.biases": biases}


def _source_value_from_index(name: str, index):
    """Read/dequantize one tensor from the source file without mapping the whole 21 GB checkpoint."""
    import mlx.core as mx

    if not name.endswith(".weight"):
        return index.to_mlx(name)
    base = name[:-len(".weight")]
    config_key, scale_key = f"{base}.comfy_quant", f"{base}.weight_scale"
    if config_key not in index or scale_key not in index:
        value = index.to_mlx(name)
        if value.dtype == mx.int8:
            raise ValueError(f"int8 source weight {name} has no ConvRot metadata")
        return value

    conf = _convrot_config(index.read(config_key))
    if conf.get("format") != "int8_tensorwise" or not conf.get("convrot"):
        raise ValueError(f"unsupported quantization metadata for {name}: {conf}")
    return unrotate_convrot(index.to_mlx(name), index.to_mlx(scale_key), int(conf["convrot_groupsize"]))


def _convert_group(index, source_names: list[str]) -> tuple[dict, tuple[float, ...] | None]:
    """Convert one shell or transformer block at a time; return tensors and optional RoPE config."""
    converted: dict = {}
    rope_inv_freq = None
    for source_name in source_names:
        if source_name.endswith((".comfy_quant", ".weight_scale")):
            continue
        mapped = source_key_to_target(source_name)
        if not mapped:
            raise ValueError(f"unmapped source parameter: {source_name}")
        value = _source_value_from_index(source_name, index)
        for target_name, transform in mapped:
            if target_name == "rope_inv_freq":
                if tuple(value.shape) != (16,):
                    raise ValueError(f"rope.inv_freq must have shape (16,), got {tuple(value.shape)}")
                rope_inv_freq = tuple(float(v) for v in value.tolist())
                continue
            if target_name in converted:
                raise ValueError(f"duplicate mapping to {target_name} (source {source_name})")
            converted[target_name] = _apply_transform(value, transform)
    if "adaln_t_table" in converted:
        if tuple(converted["adaln_t_table"].shape) != (CURVE_ROWS, CURVE_DIM):
            raise ValueError(f"expected adaln_t_table shape {(CURVE_ROWS, CURVE_DIM)}, "
                             f"got {tuple(converted['adaln_t_table'].shape)}")
        final_proj = converted.get("norm_out.linear.weight")
        if final_proj is None or final_proj.shape[1] != CURVE_DIM:
            raise ValueError("the final-layer curve projection must consume 8 features")
    return converted, rope_inv_freq


def validate_contract(inference: dict) -> None:
    """Reject contracts that do not match the final dense four-forward Ref2VA contract."""
    expected = {
        "model_type": "ref2va",
        "conditioning": "fixed_ordered_references_target_only_flow",
        "attention_backend": "dense",
        "video_scheduler_shift": 12.0,
        "audio_scheduler_shift": 3.0,
        "grid_max_t": 0.999,
        "dmd_denoising_steps": [1000, 700, 400, 150],
        "num_inference_steps": 4,
        "transformer_forwards": 4,
        "guidance_scale": 1.0,
    }
    for key, value in expected.items():
        if inference.get(key) != value:
            raise ValueError(f"contract {key} must be {value!r}, got {inference.get(key)!r}")
    if inference.get("pdd_step_indices"):
        raise ValueError("the single-head Singularity V2 contract must not declare PDD steps")


def _write_transformer_groups(groups: dict[int | None, list[str]], index, out: Path, log=print) -> tuple[dict, tuple[float, ...]]:
    import mlx.core as mx

    out.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    total = 0
    rope_inv_freq = None

    def write(names: list[str], filename: str):
        nonlocal total
        nonlocal rope_inv_freq
        tensors, rope = _convert_group(index, sorted(names))
        if rope is not None:
            if rope_inv_freq is not None:
                raise ValueError("duplicate rope.inv_freq tensor")
            rope_inv_freq = rope
        stored = {}
        for name, value in tensors.items():
            stored.update(_quantize_target(name, value))
        mx.eval(list(stored.values()))
        path = out / filename
        mx.save_safetensors(str(path), stored, metadata={"format": "mlx"})
        for name in stored:
            if name in weight_map:
                raise ValueError(f"duplicate target tensor {name}")
            weight_map[name] = filename
        total += path.stat().st_size
        del stored
        del tensors
        mx.clear_cache()

    started = time.time()
    write(groups.pop(None), "shell.safetensors")
    block_ids = sorted(groups)
    for position, block_id in enumerate(block_ids, 1):
        write(groups[block_id], f"block-{block_id:02d}.safetensors")
        log(f"block {position}/{len(block_ids)} ({time.time() - started:.0f} s)")
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total, "quantization": {"bits": 8, "group_size": QUANT_GROUP}},
         "weight_map": weight_map}, indent=1))
    if rope_inv_freq is None or len(rope_inv_freq) != 16:
        raise ValueError("source checkpoint is missing or has invalid rope.inv_freq")
    return {"bytes": total, "blocks": len(block_ids), "seconds": round(time.time() - started, 1)}, rope_inv_freq


def convert(src: Path, base: Path, contract: Path, out: Path, log=print) -> dict:
    src, base, contract, out = (Path(p).expanduser() for p in (src, base, contract, out))
    if not src.is_file() or src.suffix != ".safetensors":
        raise FileNotFoundError(f"--src must be the completed source safetensors file: {src}")
    for required in ("text_encoder", "tokenizer", "vision", "video_vae", "audio_vae", "LICENSE"):
        if not (base / required).exists():
            raise FileNotFoundError(f"base build is missing {required}: {base}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite a non-empty output folder: {out}")
    inference = json.loads(contract.read_text())
    validate_contract(inference)

    from shutter.core.stream import SafetensorsIndex
    staging_parent = out.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.convert-", dir=staging_parent))
    try:
        log(f"indexing source safetensors headers: {src}")
        with SafetensorsIndex([str(src)], nocache=True) as index:
            groups: dict[int | None, list[str]] = {}
            for name in index.names():
                if name.endswith((".comfy_quant", ".weight_scale")):
                    continue
                mapped = source_key_to_target(name)
                if not mapped:
                    raise ValueError(f"unmapped source parameter: {name}")
                block_ids = {int(m.group(1)) for target_name, _ in mapped
                             for m in [_BLOCK.match(target_name)] if m}
                if len(block_ids) > 1:
                    raise ValueError(f"one source tensor maps across transformer blocks: {name}")
                group = next(iter(block_ids)) if block_ids else None
                groups.setdefault(group, []).append(name)

            if None not in groups or not groups.get(None):
                raise ValueError("source checkpoint has no shell parameters")
            block_ids = sorted(group for group in groups if group is not None)
            if block_ids != list(range(50)):
                raise ValueError(f"expected transformer blocks 0..49, got {block_ids[:3]}...{block_ids[-3:]}")
            refiner_ids = set()
            for names in groups.values():
                for name in names:
                    bare = name
                    for prefix in ("model.diffusion_model.", "diffusion_model."):
                        if bare.startswith(prefix):
                            bare = bare[len(prefix):]
                    match = _REFINER_SRC.match(bare)
                    if match:
                        refiner_ids.add(int(match.group(1)))
            refiner_ids = sorted(refiner_ids)
            if refiner_ids != [0, 1]:
                raise ValueError(f"expected token refiner blocks 0 and 1, got {refiner_ids}")
            info, rope_inv_freq = _write_transformer_groups(groups, index, staging / "transformer", log)

        # The checkpoint's native output width carries its PDD head count.
        with SafetensorsIndex([str(staging / "transformer" / "shell.safetensors")]) as shell:
            head_names = ("proj_out.weight", "audio_proj_out.weight")
            if not all(name in shell for name in head_names):
                raise ValueError("source checkpoint is missing video/audio output heads")
            # Output heads are float32 and intentionally not MLX-quantized; read just their headers for dimensions.
            video_shape = shell.entries[head_names[0]].shape
            audio_shape = shell.entries[head_names[1]].shape
        patch_width, audio_width, hidden_width = 24 * 1 * 2 * 2, 32, 5376
        if video_shape[0] % patch_width or audio_shape[0] % audio_width \
                or video_shape[1] != hidden_width or audio_shape[1] != hidden_width:
            raise ValueError(f"unexpected final head shapes: video={video_shape}, audio={audio_shape}")
        video_heads = video_shape[0] // patch_width
        audio_heads = audio_shape[0] // audio_width
        if video_heads != audio_heads or video_heads < 1:
            raise ValueError(f"inconsistent output head count: video={video_heads}, audio={audio_heads}")
        has_pdd_contract = bool(inference.get("pdd_step_indices"))
        if (video_heads > 1) != has_pdd_contract:
            raise ValueError(f"checkpoint has {video_heads} output head(s), but contract "
                             f"{'does' if has_pdd_contract else 'does not'} declare PDD steps")
        if has_pdd_contract and video_heads != int(inference["pdd_step_indices"][-1]):
            raise ValueError(f"checkpoint has {video_heads} PDD heads, but contract's fine grid has "
                             f"{inference['pdd_step_indices'][-1]} intervals")

        from shutter.families.fasth3.model import Config
        cfg = Config(time_embed_dim=CURVE_DIM, adaln_curve_grid=CURVE_ROWS, rope_inv_freq=rope_inv_freq,
                     pdd_steps=video_heads if video_heads > 1 else 0)
        (staging / "transformer" / "config.json").write_text(json.dumps(cfg.__dict__, indent=1))
        (staging / "fastvideo_inference.json").write_text(json.dumps(inference, indent=1))
        for part in ("text_encoder", "tokenizer", "vision", "video_vae", "audio_vae", "x2"):
            if (base / part).exists():
                _link(base / part, staging / part)
        shutil.copy2(base / "LICENSE", staging / "LICENSE")
        if (base / "NOTICE").exists():
            shutil.copy2(base / "NOTICE", staging / "NOTICE")
        else:
            (staging / "NOTICE").write_text(
                "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, "
                "Copyright © 2026 MiniMax. All Rights Reserved.\n")
        manifest = {
            "format": "shuttrr-fasth3-1",
            "family": "fasth3",
            "variant": VARIANT,
            "task": "ref2va",
            "sources": {"transformer": "WAS MiniMax H3 Singularity V2 pruned int8 ConvRot r2; "
                                      "unrotated and repacked to MLX affine int8 group 64",
                        "shared": str(base)},
            "transformer": info,
        }
        (staging / "fasth3.json").write_text(json.dumps(manifest, indent=1))
        if out.exists():
            raise FileExistsError(f"refusing to overwrite an existing output folder: {out}")
        os.rename(staging, out)
        return manifest
    except Exception:
        # Keep the staging directory for diagnostics/recovery; never remove user data implicitly.
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True, type=Path, help="completed WAS pruned int8 ConvRot safetensors file")
    parser.add_argument("--base", required=True, type=Path, help="existing Shuttrr FastH3 build for shared components")
    parser.add_argument("--contract", required=True, type=Path, help="verified ref2va inference contract JSON")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.src, args.base, args.contract, args.out), indent=1), flush=True)


if __name__ == "__main__":
    main()
