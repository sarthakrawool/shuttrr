"""diffusers safetensors -> MLX for the Kandinsky 6.0 VSR 2.0 transformer and latent upscaler bank.

Strict: every tensor of the file is either loaded into a parameter or named in an explicit skip list (only the x2
model's never-run x4 backbone, see upscaler.py), and every MLX parameter is filled with a tensor of the right shape.

Name / layout changes (everything else is the diffusers name as is):

* transformer: ``feed_forward.net.0.proj`` -> ``feed_forward.proj_in``, ``feed_forward.net.2`` ->
  ``feed_forward.proj_out``. Float32 islands (time embeddings, pooled_bias, modulation, q/k norms) load as float32,
  the rest in the compute dtype.
* upscaler: ``_models.{i}.`` prefix dropped (i = position of the scale in the sorted scales: 0 = x2, 1 = x4);
  Conv3d weights (O, I, kT, kH, kW) -> (O, kT, kH, kW, I); RMSNorm gamma (C, 1, 1, 1) -> (C,).

Model construction is lazy in MLX (parameters are unevaluated random arrays until used), so shapes are read from a
built model without allocating its weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import numpy as np

import mlx.core as mx

from .transformer import Kandinsky6SRConfig, Kandinsky6SRTransformer3DModel
from .upscaler import Kandinsky6SRLatentUpscalerBank, LatentUpscaler, parse_upscaler_config

TRANSFORMER_FILE = "diffusion_pytorch_model.safetensors"

_TR_RENAMES = ((".feed_forward.net.0.proj.", ".feed_forward.proj_in."),
               (".feed_forward.net.2.", ".feed_forward.proj_out."))

# tensors of the x2 model that exist only because it was built as a full MultiScaleUpsampler (never run); every
# model's `mid_output_head` (a deep-supervision head trained with loss weight 0) never runs either
X2_UNUSED_PREFIXES = ("input_proj.", "pre_blocks.", "upsample_1.", "mid_blocks.", "mid_output_head.",
                      "upsample_2.", "post_blocks.", "output_proj.")


class WeightMismatch(ValueError):
    pass


def to_mx(v: Any, dtype=None) -> mx.array:
    """torch tensor / numpy / mx -> mx.array (bf16 torch tensors go through float32)."""
    if isinstance(v, mx.array):
        a = v
    elif hasattr(v, "detach"):  # torch
        import torch
        t = v.detach().cpu()
        if t.dtype == torch.bfloat16:
            a = mx.array(t.float().numpy()).astype(mx.bfloat16)
        else:
            a = mx.array(t.numpy())
    else:
        a = mx.array(np.asarray(v))
    return a.astype(dtype) if dtype is not None else a


def _flat_shapes(module) -> dict[str, tuple]:
    from mlx.utils import tree_flatten
    return {n: tuple(p.shape) for n, p in tree_flatten(module.parameters())}


def _check(mapped: dict[str, mx.array], module, what: str):
    want = _flat_shapes(module)
    missing = sorted(set(want) - set(mapped))
    extra = sorted(set(mapped) - set(want))
    bad = sorted(n for n in set(want) & set(mapped) if tuple(mapped[n].shape) != want[n])
    if missing or extra or bad:
        msg = [f"{what}: weights do not match the model"]
        if missing:
            msg.append(f"  {len(missing)} parameters not filled, e.g. {missing[:5]}")
        if extra:
            msg.append(f"  {len(extra)} tensors with no parameter, e.g. {extra[:5]}")
        if bad:
            msg.append("  shape mismatches: " + ", ".join(f"{n} {tuple(mapped[n].shape)} vs {want[n]}"
                                                         for n in bad[:5]))
        raise WeightMismatch("\n".join(msg))


# ------------------------------------------------------------------------------------------------ transformer

def transformer_name(diffusers_name: str) -> str:
    n = diffusers_name
    for a, b in _TR_RENAMES:
        n = n.replace(a, b)
    return n


def transformer_diffusers_name(mlx_name: str) -> str:
    n = mlx_name
    for a, b in _TR_RENAMES:
        n = n.replace(b, a)
    return n


def convert_transformer(state: Mapping[str, Any], model: Kandinsky6SRTransformer3DModel) -> list[tuple[str, mx.array]]:
    out: dict[str, mx.array] = {}
    for k, v in state.items():
        n = transformer_name(k)
        dt = mx.float32 if model.is_fp32_param(n) else model.dtype
        out[n] = to_mx(v, dt)
    _check(out, model, "Kandinsky6SR transformer")
    return list(out.items())


def expected_transformer_tensors(config: Kandinsky6SRConfig) -> dict[str, tuple]:
    """diffusers name -> shape, from a lazily built model (no weights allocated)."""
    m = Kandinsky6SRTransformer3DModel(config, dtype=mx.float32)
    return {transformer_diffusers_name(n): s for n, s in _flat_shapes(m).items()}


def load_transformer(folder_or_file, config: Optional[dict] = None, dtype=mx.bfloat16,
                     attention: Optional[str] = None) -> Kandinsky6SRTransformer3DModel:
    p = Path(folder_or_file)
    folder = p if p.is_dir() else p.parent
    f = p / TRANSFORMER_FILE if p.is_dir() else p
    if config is None:
        config = json.loads((folder / "config.json").read_text())
    model = Kandinsky6SRTransformer3DModel(Kandinsky6SRConfig.from_dict(config), dtype=dtype, attention=attention)
    model.load_weights(convert_transformer(mx.load(str(f)), model), strict=True)
    return model


# ------------------------------------------------------------------------------------------------- upscaler

def _upscaler_tensor(name: str, v: mx.array) -> mx.array:
    if v.ndim == 5:          # conv (O, I, kT, kH, kW) -> (O, kT, kH, kW, I)
        return v.transpose(0, 2, 3, 4, 1)
    if name.endswith(".gamma") and v.ndim == 4:
        return v.reshape(v.shape[0])
    return v


def _upscaler_diffusers_shape(name: str, shape: tuple) -> tuple:
    if len(shape) == 5:
        o, kt, kh, kw, i = shape
        return (o, i, kt, kh, kw)
    if name.endswith(".gamma"):
        return (shape[0], 1, 1, 1)
    return shape


def convert_upscaler(state: Mapping[str, Any], model: LatentUpscaler, index: int, dtype=mx.bfloat16,
                     strict_file: bool = True) -> tuple[list[tuple[str, mx.array]], list[str]]:
    """Tensors `_models.{index}.*` of the bank file -> (weights for `model`, skipped diffusers names).

    With `strict_file`, every `_models.{index}.` tensor must be used or be one of the x2 model's unused backbone
    tensors (skipped when the model was built without them)."""
    prefix = f"_models.{index}."
    out: dict[str, mx.array] = {}
    skipped: list[str] = []
    for k, v in state.items():
        if not k.startswith(prefix):
            continue
        n = k[len(prefix):]
        if not model.with_unused and (n.startswith("mid_output_head.") or
                                      (model.scale == 2 and n.startswith(X2_UNUSED_PREFIXES))):
            skipped.append(k)
            continue
        out[n] = _upscaler_tensor(n, to_mx(v, dtype))
    if strict_file and not out:
        raise WeightMismatch(f"no tensors under {prefix!r}")
    _check(out, model, f"latent upscaler x{model.scale} ({prefix})")
    return list(out.items()), skipped


def expected_upscaler_tensors(config: Optional[dict] = None) -> dict[str, tuple]:
    """diffusers name -> shape for the whole bank file (x2 model built with its unused backbone)."""
    bank = Kandinsky6SRLatentUpscalerBank(config, scales=(), with_unused=True)
    out = {}
    for i, s in enumerate(bank.scales_available):
        m = bank.build(s, with_unused=True)
        for n, shp in _flat_shapes(m).items():
            out[f"_models.{i}.{n}"] = _upscaler_diffusers_shape(n, shp)
    return out


def load_upscaler(folder_or_file, scale: int, config: Optional[dict] = None, dtype=mx.bfloat16,
                  with_unused: bool = False) -> LatentUpscaler:
    p = Path(folder_or_file)
    folder = p if p.is_dir() else p.parent
    f = p / TRANSFORMER_FILE if p.is_dir() else p
    if config is None:
        config = json.loads((folder / "config.json").read_text())
    bank = Kandinsky6SRLatentUpscalerBank(config, scales=(), with_unused=with_unused)
    if scale not in bank.scales_available:
        raise ValueError(f"no x{scale} model in the bank (has {bank.scales_available})")
    model = bank.build(scale, with_unused)
    index = bank.scales_available.index(scale)
    state = mx.load(str(f))
    weights, _ = convert_upscaler(state, model, index, dtype)
    del state
    model.load_weights(weights, strict=True)
    return model


# -------------------------------------------------------------------------------------------- header checks

def compare_header(header: Mapping[str, Any], expected: Mapping[str, tuple],
                   skip_prefixes: Iterable[str] = ()) -> dict:
    """Compare a safetensors header (name -> {"shape": …}) with expected diffusers names/shapes."""
    names = {k: tuple(v["shape"]) for k, v in header.items() if k != "__metadata__"}
    missing = sorted(set(expected) - set(names))
    extra = sorted(set(names) - set(expected))
    bad = sorted(k for k in set(names) & set(expected) if names[k] != tuple(expected[k]))
    params = int(sum(int(np.prod(s)) for s in names.values()))
    return {"missing": missing, "extra": extra, "shape_mismatch": bad, "tensors": len(names), "params": params}
