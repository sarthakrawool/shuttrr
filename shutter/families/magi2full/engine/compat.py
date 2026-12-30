"""Apple Silicon compatibility shims for upstream MAGI-2 VAE and reference modules.

Provides lightweight drop-in shims when ``flash_attn``, ``einops``, or ``imageio_ffmpeg``
are absent from the Python environment, without modifying the shared MLX virtualenv.
"""

from __future__ import annotations

import re
import shutil
import sys
import types


def _make_flash_attn_shim() -> types.ModuleType:
    import torch
    import torch.nn.functional as F

    mod = types.ModuleType("flash_attn")

    def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, return_attn_probs=False, **kwargs):
        # q, k, v: [B, S, H, D] -> [B, H, S, D]
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        if qt.shape[1] != kt.shape[1]:
            rep = qt.shape[1] // kt.shape[1]
            kt = kt.repeat_interleave(rep, dim=1)
            vt = vt.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(
            qt.float(), kt.float(), vt.float(), scale=softmax_scale, is_causal=causal
        ).to(q.dtype)
        out = out.transpose(1, 2).contiguous()
        if return_attn_probs:
            # Compute exact log-sum-exp for parity tests when needed.
            scale = softmax_scale if softmax_scale is not None else (q.shape[-1] ** -0.5)
            scores = torch.matmul(qt.float(), kt.float().transpose(-2, -1)) * scale
            lse = torch.logsumexp(scores, dim=-1)  # [B, H, S]
            return out, lse, None
        return out

    mod.flash_attn_func = flash_attn_func  # type: ignore[attr-defined]
    return mod


def _make_imageio_ffmpeg_shim() -> types.ModuleType:
    mod = types.ModuleType("imageio_ffmpeg")

    def get_ffmpeg_exe() -> str:
        exe = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        return exe

    mod.get_ffmpeg_exe = get_ffmpeg_exe  # type: ignore[attr-defined]
    return mod


def _make_einops_shim() -> types.ModuleType:
    """Minimal einops.rearrange supporting every pattern used in MAGI-2 VAEs."""
    mod = types.ModuleType("einops")

    def rearrange(tensor, pattern: str, **axes_lengths):
        lhs, rhs = [p.strip() for p in pattern.split("->")]
        # Exact fast paths for every pattern in turbo_vaed.py, vae2_2.py, and ear_vae.py
        if lhs == "b c t h w" and rhs == "(b t) c h w":
            b, c, t, h, w = tensor.shape
            return tensor.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        if lhs == "(b t) c h w" and rhs == "b c t h w":
            bt, c, h, w = tensor.shape
            if "b" in axes_lengths:
                b = axes_lengths["b"]
                t = bt // b
            else:
                t = axes_lengths["t"]
                b = bt // t
            return tensor.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)
        if lhs == "b (n_split c) t h w" and rhs == "b c (t n_split) h w":
            n_split = axes_lengths["n_split"]
            b, nc, t, h, w = tensor.shape
            c = nc // n_split
            return tensor.reshape(b, n_split, c, t, h, w).permute(0, 2, 3, 1, 4, 5).reshape(b, c, t * n_split, h, w)
        if lhs == "b c (h q) (w r)" and rhs == "b (c r q) h w":
            q, r = axes_lengths["q"], axes_lengths["r"]
            b, c, hq, wr = tensor.shape
            h, w = hq // q, wr // r
            return tensor.reshape(b, c, h, q, w, r).permute(0, 1, 5, 3, 2, 4).reshape(b, c * r * q, h, w)
        if lhs == "b (c r q) h w" and rhs == "b c (h q) (w r)":
            q, r = axes_lengths["q"], axes_lengths["r"]
            b, crq, h, w = tensor.shape
            c = crq // (r * q)
            return tensor.reshape(b, c, r, q, h, w).permute(0, 1, 4, 3, 5, 2).reshape(b, c, h * q, w * r)
        if lhs == "b c f (h q) (w r)" and rhs == "b (c r q) f h w":
            q, r = axes_lengths["q"], axes_lengths["r"]
            b, c, f, hq, wr = tensor.shape
            h, w = hq // q, wr // r
            return tensor.reshape(b, c, f, h, q, w, r).permute(0, 1, 6, 4, 2, 3, 5).reshape(b, c * r * q, f, h, w)
        if lhs == "b (c r q) f h w" and rhs == "b c f (h q) (w r)":
            q, r = axes_lengths["q"], axes_lengths["r"]
            b, crq, f, h, w = tensor.shape
            c = crq // (r * q)
            return tensor.reshape(b, c, r, q, f, h, w).permute(0, 1, 4, 5, 3, 6, 2).reshape(b, c, f, h * q, w * r)
        if lhs == "... (j d)" and rhs == "... j d":
            j = axes_lengths["j"]
            return tensor.reshape(*tensor.shape[:-1], j, tensor.shape[-1] // j)
        if lhs == "b n (h d)" and rhs == "b h n d":
            h = axes_lengths["h"]
            b, n, hd = tensor.shape
            return tensor.reshape(b, n, h, hd // h).permute(0, 2, 1, 3)
        if lhs == "b h n d" and rhs == "b n h d":
            return tensor.permute(0, 2, 1, 3)
        if lhs == "b n h d" and rhs == "b n (h d)":
            b, n, h, d = tensor.shape
            return tensor.reshape(b, n, h * d)
        raise NotImplementedError(f"Unsupported einops pattern in shim: {pattern!r} with {axes_lengths}")

    mod.rearrange = rearrange  # type: ignore[attr-defined]
    return mod


def _install_diffusers_shim() -> None:
    import functools
    import inspect
    from types import SimpleNamespace
    import torch.nn as nn

    pkg = types.ModuleType("diffusers")
    cfg_mod = types.ModuleType("diffusers.configuration_utils")
    models_mod = types.ModuleType("diffusers.models")
    mu_mod = types.ModuleType("diffusers.models.modeling_utils")

    def register_to_config(init):
        sig = inspect.signature(init)

        @functools.wraps(init)
        def wrapper(self, *args, **kwargs):
            bound = sig.bind(self, *args, **kwargs)
            bound.apply_defaults()
            cfg = {k: v for k, v in bound.arguments.items() if k != "self"}
            self.config = SimpleNamespace(**cfg)
            return init(self, *args, **kwargs)

        return wrapper

    class ConfigMixin:
        @classmethod
        def from_config(cls, config: dict):
            sig = inspect.signature(cls.__init__)
            valid = {k: v for k, v in config.items() if k in sig.parameters and k != "self"}
            return cls(**valid)

    class ModelMixin(nn.Module):
        pass

    cfg_mod.ConfigMixin = ConfigMixin  # type: ignore[attr-defined]
    cfg_mod.register_to_config = register_to_config  # type: ignore[attr-defined]
    mu_mod.ModelMixin = ModelMixin  # type: ignore[attr-defined]
    pkg.configuration_utils = cfg_mod  # type: ignore[attr-defined]
    pkg.models = models_mod  # type: ignore[attr-defined]
    models_mod.modeling_utils = mu_mod  # type: ignore[attr-defined]

    sys.modules["diffusers"] = pkg
    sys.modules["diffusers.configuration_utils"] = cfg_mod
    sys.modules["diffusers.models"] = models_mod
    sys.modules["diffusers.models.modeling_utils"] = mu_mod


def _attach_spec(mod: types.ModuleType) -> types.ModuleType:
    import importlib.machinery

    mod.__spec__ = importlib.machinery.ModuleSpec(mod.__name__, loader=None)
    return mod


def install_ffmpeg_shim() -> None:
    """Install only the imageio_ffmpeg shim (safe before transformers / mlx_vlm import)."""
    if "imageio_ffmpeg" not in sys.modules:
        try:
            __import__("imageio_ffmpeg")
        except ImportError:
            sys.modules["imageio_ffmpeg"] = _attach_spec(_make_imageio_ffmpeg_shim())


def install_shims(*, include_flash_attn: bool = True) -> None:
    """Register missing optional shims in ``sys.modules`` before importing upstream VAE/PyTorch modules.

    Do not install the ``flash_attn`` shim before ``transformers`` imports, because ``transformers``
    probes ``importlib.util.find_spec("flash_attn")`` during package import.
    """
    install_ffmpeg_shim()

    if include_flash_attn and "flash_attn" not in sys.modules:
        try:
            __import__("flash_attn")
        except ImportError:
            sys.modules["flash_attn"] = _attach_spec(_make_flash_attn_shim())

    if "einops" not in sys.modules:
        try:
            __import__("einops")
        except ImportError:
            sys.modules["einops"] = _attach_spec(_make_einops_shim())

    if "diffusers" not in sys.modules:
        try:
            __import__("diffusers")
        except ImportError:
            _install_diffusers_shim()
            for name in ("diffusers", "diffusers.configuration_utils", "diffusers.models", "diffusers.models.modeling_utils"):
                _attach_spec(sys.modules[name])
