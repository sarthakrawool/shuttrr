"""Diffusers `Kandinsky6SRVAE` safetensors -> MLX `KVAE` (shutter/families/kandinsky_vsr/kvae.py).

Parameter names are identical on both sides (the MLX module tree mirrors diffusers'); only layouts change:
- Conv3d weight (O, I, kT, kH, kW) -> channels-last (O, kT, kH, kW, I), then reshaped to the MLX module's shape,
  which drops singleton kernel dims for the 1x1x1 convs (matmul weight (O, I)) and the (1, 3, 3) convs (conv2d
  weight (O, 3, 3, I));
- RMS norm gamma (C, 1, 1, 1) -> (C,);
- biases unchanged.
Every source tensor must be consumed and every module parameter filled (shapes checked), else `KVAEWeightError`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten


#: cache MLX may keep while weights load (bytes); more is given back after each tensor
CACHE_KEEP = 256 * 1024 * 1024


class KVAEWeightError(ValueError):
    pass


def convert_tensor(name: str, src_shape, target_shape):
    """Return a function array -> array converting one diffusers tensor to the MLX layout (shape-checked)."""
    src_shape, target_shape = tuple(src_shape), tuple(target_shape)
    if len(src_shape) == 5:
        perm = (0, 2, 3, 4, 1)
        moved = tuple(src_shape[i] for i in perm)
        if _squeeze(moved) != _squeeze(target_shape) or _prod(moved) != _prod(target_shape):
            raise KVAEWeightError(f"{name}: source {src_shape} does not fit target {target_shape}")
        return lambda a: a.transpose(perm).reshape(target_shape)
    if name.endswith(".gamma") or len(src_shape) != len(target_shape):
        if _squeeze(src_shape) != _squeeze(target_shape):
            raise KVAEWeightError(f"{name}: source {src_shape} does not fit target {target_shape}")
        return lambda a: a.reshape(target_shape)
    if src_shape != target_shape:
        raise KVAEWeightError(f"{name}: source {src_shape} != target {target_shape}")
    return lambda a: a


def _squeeze(s):
    return tuple(d for d in s if d != 1)


def _prod(s):
    p = 1
    for d in s:
        p *= d
    return p


def plan(model, src_shapes: dict, strict: bool = True, prefixes=None):
    """Match source names/shapes to the model's parameters without touching data.

    src_shapes: {name: shape}. prefixes: only source keys starting with one of these are expected (e.g. when the
    model was built with parts=("decoder",)); default = the top-level parts present on the model.
    Returns {name: converter}. Raises KVAEWeightError listing missing / unexpected / mismatched names.
    """
    target = dict(tree_flatten(model.parameters()))
    if prefixes is None:
        prefixes = tuple(sorted({k.split(".", 1)[0] + "." for k in target}))
    wanted = {k: v for k, v in src_shapes.items() if k.startswith(tuple(prefixes))}
    missing = sorted(set(target) - set(wanted))
    unexpected = sorted(set(wanted) - set(target))
    errors, convs = [], {}
    for k in sorted(set(target) & set(wanted)):
        try:
            convs[k] = convert_tensor(k, wanted[k], target[k].shape)
        except KVAEWeightError as e:
            errors.append(str(e))
    if strict and (missing or unexpected or errors):
        msg = []
        if missing:
            msg.append(f"{len(missing)} model params without source tensor: {missing[:8]}")
        if unexpected:
            msg.append(f"{len(unexpected)} source tensors not used: {unexpected[:8]}")
        if errors:
            msg.append(f"{len(errors)} shape errors: {errors[:4]}")
        raise KVAEWeightError("; ".join(msg))
    return convs


def load_state_dict(model, state: dict, dtype=None, strict: bool = True, eval_each: bool = True,
                    consume: bool = False):
    """Load {name: mx.array} (diffusers layout) into the model, casting to `dtype` (default: model.dtype).
    consume=True empties `state` as it goes, so each source tensor is freed once converted."""
    dtype = dtype or getattr(model, "dtype", mx.float32)
    convs = plan(model, {k: v.shape for k, v in state.items()}, strict=strict)
    out = []
    for k, f in convs.items():
        # pop: once converted, the float32 source tensor must not stay referenced (the decoder's would add 4 GB)
        a = f(state.pop(k) if consume else state[k]).astype(dtype)
        if eval_each:
            mx.eval(a)
            # each tensor is read as float32 and transposed: the freed buffers would pile up in MLX's cache (6 GB
            # for the decoder) and set the decode stage's peak; give them back as we go
            if mx.get_cache_memory() > CACHE_KEEP:
                mx.clear_cache()
        out.append((k, a))
    model.update(tree_unflatten(out))
    return model


def safetensors_header(path) -> dict:
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def load_safetensors(model, path, dtype=None, strict: bool = True, subset: bool = False):
    """Lazy load: mx.load keeps tensors unmaterialised; each one is converted, cast and evaluated in turn, so peak
    extra memory is about one tensor. Only the parts present on the model (encoder/decoder) are read.

    subset=True: the model had some of its modules set to None before loading (a split decode that needs only part
    of the decoder); only the tensors of the modules still present are read, every one of them must be found."""
    path = Path(path)
    header = safetensors_header(path)
    shapes = {k: v["shape"] for k, v in header.items()}
    if subset:
        target = set(dict(tree_flatten(model.parameters())))
        shapes = {k: v for k, v in shapes.items() if k in target}
    plan(model, shapes, strict=strict)  # fail before reading data
    state = mx.load(str(path))
    prefixes = tuple(sorted({k.split(".", 1)[0] + "." for k in dict(tree_flatten(model.parameters()))}))
    state = {k: v for k, v in state.items() if k.startswith(prefixes) and k in shapes}
    return load_state_dict(model, state, dtype=dtype, strict=strict, consume=True)



def torch_state_dict_to_mx(sd) -> dict:
    """Test helper: torch state_dict -> {name: mx.array float32}."""
    import numpy as np

    return {k: mx.array(v.detach().float().cpu().numpy().astype(np.float32)) for k, v in sd.items()}
