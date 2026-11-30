"""Kandinsky 6.0 VSR 2.0 latent upscaler bank (Kandinsky6SRLatentUpscalerBank) in MLX.

Port of diffusers 0.43 `models/latent_upscaler/latent_upscaler_kandinsky6_sr.py` (Apache-2.0), checked against the
upstream training code (kandinsky-video-sr `MultiScaleUpsampler` / `X2Branch`, MIT): the x2 entry runs
``mid_input_proj -> x2_branch.adapter -> finisher -> x2_branch.mid_blocks -> x2_branch.upsample -> x2_branch.blocks
-> x2_branch.output_proj``; the x2 model's x4 backbone (input_proj, pre_blocks, upsample_1, mid_blocks,
mid_output_head, upsample_2, post_blocks, output_proj) is in the checkpoint but never runs at inference
(`x2_adapter_sources` only names which pre_blocks the adapter was *initialised* from), and neither model ever runs
its `mid_output_head` (deep-supervision head, loss weight 0). By default those unused tensors are not built here
(`with_unused=True` builds them for a strict diffusers-shaped load).

Layout is channels-last ``(B, T, H, W, C)`` (MLX convolutions); conv weights are stored (O, kT, kH, kW, I).
Every 3x3x3 conv replicates the edge frame in time and zero-pads height/width (`temporal_padding: replicate`,
`upsample_padding_mode: zeros` in the released config).
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn

DEFAULT_STAGES = (2048, 1024, 512)
# Run the 3x3x3 convs as per-tap conv2d sums (Conv3d._taps) instead of mx.conv3d: ~5x less working memory.
CONV3D_TAPS = __import__("os").environ.get("KVSR_UPSCALER_CONV3D", "") != "1"


class Conv3d(nn.Module):
    """3D conv, channels-last. `temporal_replicate` pads time with the edge frame (k//2 each side), H/W with zeros."""

    def __init__(self, cin: int, cout: int, kernel, temporal_replicate: bool = False):
        super().__init__()
        k = (kernel,) * 3 if isinstance(kernel, int) else tuple(kernel)
        self.kernel = k
        self.temporal_replicate = temporal_replicate
        scale = 1.0 / math.sqrt(cin * k[0] * k[1] * k[2])
        self.weight = mx.random.uniform(-scale, scale, (cout, k[0], k[1], k[2], cin))
        self.bias = mx.zeros((cout,))

    def __call__(self, x):
        kt, kh, kw = self.kernel
        if kt == kh == kw == 1:
            return x @ self.weight.reshape(self.weight.shape[0], -1).T.astype(x.dtype) + self.bias.astype(x.dtype)
        pt = kt // 2
        if self.temporal_replicate and pt:
            x = mx.concatenate([mx.repeat(x[:, :1], pt, axis=1), x, mx.repeat(x[:, -1:], pt, axis=1)], axis=1)
            pad_t = 0
        else:
            pad_t = pt
        if CONV3D_TAPS and kt > 1:
            return self._taps(x, pad_t)
        y = mx.conv3d(x, self.weight.astype(x.dtype), stride=1, padding=(pad_t, kh // 2, kw // 2))
        return y + self.bias.astype(x.dtype)

    def _taps(self, x, pad_t):
        """Same conv as one conv2d per temporal tap, taps summed in float32 and each evaluated in turn: mx.conv3d
        unfolds its whole input on the GPU (~27x), this holds one tap's output plus a float32 sum (stage peak
        5.0 -> 1.0 GB above the weights for a 15-frame x2 tile on an M5). Float32: identical to mx.conv3d;
        bf16: each tap is rounded once before the sum (a different rounding, not a different result)."""
        kt, kh, kw = self.kernel
        if pad_t:
            z = mx.zeros_like(x[:, :pad_t])
            x = mx.concatenate([z, x, z], axis=1)
        b, t, h, w, c = x.shape
        to = t - kt + 1
        wt = self.weight.astype(x.dtype)
        out = None
        for dt in range(kt):
            y = mx.conv2d(x[:, dt:dt + to].reshape(b * to, h, w, c), wt[:, dt], padding=(kh // 2, kw // 2))
            y = y.reshape(b, to, h, w, -1)
            out = y.astype(mx.float32) if out is None else out + y
            mx.eval(out)
        return (out + self.bias.astype(mx.float32)).astype(x.dtype)


def conv3(cin, cout):
    return Conv3d(cin, cout, 3, temporal_replicate=True)


def conv1(cin, cout):
    return Conv3d(cin, cout, 1)


def nearest_to(x: mx.array, size: tuple[int, int, int]) -> mx.array:
    """torch F.interpolate(mode='nearest') over (T, H, W) of a channels-last tensor: src = floor(dst * in / out)."""
    for axis, out in zip((1, 2, 3), size):
        n = x.shape[axis]
        if n == out:
            continue
        if out % n == 0:
            x = mx.repeat(x, out // n, axis=axis)
        else:
            idx = mx.array([min(int(math.floor(i * (n / out))), n - 1) for i in range(out)])
            x = mx.take(x, idx, axis=axis)
    return x


class RMSNorm(nn.Module):
    """Channel RMS norm: normalize(x, dim=C) in float32, cast back, * sqrt(C) * gamma."""

    def __init__(self, channels: int):
        super().__init__()
        self.scale = channels ** 0.5
        self.gamma = mx.ones((channels,))

    def __call__(self, x):
        xf = x.astype(mx.float32)
        n = mx.sqrt(mx.sum(xf * xf, axis=-1, keepdims=True))
        normalized = (xf / mx.maximum(n, 1e-12)).astype(x.dtype)
        return normalized * self.scale * self.gamma.astype(x.dtype)


class SiLU(nn.Module):
    def __call__(self, x):
        return nn.silu(x)


class ModulatedNorm(nn.Module):
    """RMS norm then FiLM from the input latent zq. The 1x1 convs run on zq at its own grid and are then nearest-
    upsampled to the features' grid: identical to diffusers' (upsample, then 1x1 conv), since a pointwise conv
    commutes with copying pixels."""

    def __init__(self, channels: int, zq_channels: int):
        super().__init__()
        self.norm = RMSNorm(channels)
        self.conv_y = conv1(zq_channels, channels)
        self.conv_b = conv1(zq_channels, channels)

    def __call__(self, x, zq):
        y = nearest_to(self.conv_y(zq), x.shape[1:4])
        b = nearest_to(self.conv_b(zq), x.shape[1:4])
        return self.norm(x) * y + b


class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int, zq_channels: int):
        super().__init__()
        self.norm1 = ModulatedNorm(cin, zq_channels)
        self.conv1 = conv3(cin, cout)
        self.norm2 = ModulatedNorm(cout, zq_channels)
        self.conv2 = conv3(cout, cout)
        self.has_shortcut = cin != cout
        if self.has_shortcut:
            self.shortcut = conv1(cin, cout)

    def __call__(self, x, zq):
        r = self.conv1(nn.silu(self.norm1(x, zq)))
        r = self.conv2(nn.silu(self.norm2(r, zq)))
        return (self.shortcut(x) if self.has_shortcut else x) + r


class Upsample(nn.Module):
    """pxs_v2: nearest 2x in H, W + per-frame (1,3,3) zero-padded residual conv, mixed by a 1x1 conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.spatial_conv = Conv3d(channels, channels, (1, 3, 3))
        self.linear = conv1(channels, channels)

    def __call__(self, x):
        x = mx.repeat(mx.repeat(x, 2, axis=2), 2, axis=3)
        return self.linear(x + self.spatial_conv(x))


class Finisher(nn.Module):
    """x2_finisher 'pxs_residual': the upsample conv pair on the unchanged grid."""

    def __init__(self, channels: int):
        super().__init__()
        self.spatial_conv = Conv3d(channels, channels, (1, 3, 3))
        self.linear = conv1(channels, channels)

    def __call__(self, x):
        return self.linear(x + self.spatial_conv(x))


class OutputHead(nn.Module):
    def __init__(self, cin: int, cout: int, zq_channels: int):
        super().__init__()
        self.norm = ModulatedNorm(cin, zq_channels)
        self.conv = conv3(cin, cout)

    def __call__(self, x, zq):
        return self.conv(nn.silu(self.norm(x, zq)))


def _stack(widths_in: int, width: int, n: int, zq: int):
    ws = [widths_in] + [width] * n
    return [ResidualBlock(ws[i], ws[i + 1], zq) for i in range(n)]


class X2Branch(nn.Module):
    def __init__(self, in_channels, stages, num_adapter, num_mid, num_post):
        super().__init__()
        w1, w2, w3 = stages
        self.adapter = [ResidualBlock(w1, w1, in_channels) for _ in range(num_adapter)]
        self.finisher = Finisher(w1)
        self.mid_blocks = _stack(w1, w2, num_mid, in_channels)
        self.upsample = Upsample(w2)
        self.blocks = _stack(w2, w3, num_post, in_channels)
        self.output_proj = OutputHead(w3, in_channels, in_channels)

    def __call__(self, x, zq, eval_each: bool = False):
        for b in self.adapter:
            x = b(x, zq)
            if eval_each:
                mx.eval(x)
        x = self.finisher(x)
        for b in self.mid_blocks:
            x = b(x, zq)
            if eval_each:
                mx.eval(x)
        x = self.upsample(x)
        for b in self.blocks:
            x = b(x, zq)
            if eval_each:
                mx.eval(x)
        return self.output_proj(x, zq)


class LatentUpscaler(nn.Module):
    """One upscaler of the bank: scale 4 = 2x+2x cascade; scale 2 = the x2 entry. Input/output (B,T,h,w,C), scaled
    K-VAE latents (scaling_factor 0.910344)."""

    def __init__(self, scale: int, in_channels: int = 64, stage_channels=DEFAULT_STAGES, num_pre_blocks: int = 5,
                 num_mid_blocks: int = 3, num_post_blocks: int = 3, num_x2_adapter_blocks: int = 2,
                 with_unused: bool = False):
        super().__init__()
        if scale not in (2, 4):
            raise ValueError(f"scale must be 2 or 4, got {scale}")
        self.scale = scale
        self.with_unused = with_unused
        w1, w2, w3 = stage_channels
        backbone = scale == 4 or with_unused
        self.has_backbone = backbone
        if backbone:
            self.input_proj = [conv3(in_channels, w1)]
            self.pre_blocks = [ResidualBlock(w1, w1, in_channels) for _ in range(num_pre_blocks)]
            self.upsample_1 = Upsample(w1)
            self.mid_blocks = _stack(w1, w2, num_mid_blocks, in_channels)
            if with_unused:
                # deep-supervision head (zero loss weight in training), never used at inference
                self.mid_output_head = [RMSNorm(w2), SiLU(), conv3(w2, in_channels)]
            self.upsample_2 = Upsample(w2)
            self.post_blocks = _stack(w2, w3, num_post_blocks, in_channels)
            self.output_proj = OutputHead(w3, in_channels, in_channels)
        if scale == 2:
            self.mid_input_proj = [conv3(in_channels, w1)]
            self.x2_branch = X2Branch(in_channels, stage_channels, num_x2_adapter_blocks, num_mid_blocks,
                                      num_post_blocks)

    def __call__(self, latents: mx.array, eval_each: bool = False) -> mx.array:
        zq = latents
        if self.scale == 2:
            return self.x2_branch(self.mid_input_proj[0](latents), zq, eval_each)
        x = self.input_proj[0](latents)
        for b in self.pre_blocks:
            x = b(x, zq)
            if eval_each:
                mx.eval(x)
        x = self.upsample_1(x)
        for b in self.mid_blocks:
            x = b(x, zq)
            if eval_each:
                mx.eval(x)
        x = self.upsample_2(x)
        for b in self.post_blocks:
            x = b(x, zq)
            if eval_each:
                mx.eval(x)
        return self.output_proj(x, zq)


class Kandinsky6SRLatentUpscalerBank:
    """The bank: {scale: LatentUpscaler}. Only the scales asked for are built (each loads on its own: the released
    file holds the x2 model as `_models.0` and the x4 model as `_models.1`)."""

    def __init__(self, config: Optional[dict] = None, scales=(2, 4), with_unused: bool = False):
        self.config = parse_upscaler_config(config or {})
        self.scales_available = tuple(self.config["scales"])
        self.models: dict[int, LatentUpscaler] = {}
        for s in scales:
            self.models[s] = self.build(s, with_unused)

    def build(self, scale: int, with_unused: bool = False) -> LatentUpscaler:
        c = self.config
        return LatentUpscaler(scale, c["in_channels"], c["stage_channels"], c["num_pre_blocks"],
                              c["num_mid_blocks"], c["num_post_blocks"], c["num_x2_adapter_blocks"], with_unused)

    @property
    def scaling_factor(self) -> float:
        return self.config["scaling_factor"]

    def __call__(self, latents: mx.array, scale: int) -> mx.array:
        if scale not in self.models:
            raise ValueError(f"no latent upscaler loaded for scale {scale}; loaded: {sorted(self.models)}")
        return self.models[scale](latents)


def parse_upscaler_config(d: dict) -> dict:
    """Diffusers-style bank config or the upstream-style one the released repo ships ({"models": [{"model": …,
    "target_scale": "4x"}, …], "scaling_factor"}). Returns the diffusers fields plus `scales` in checkpoint order."""
    out = {"in_channels": 64, "stage_channels": DEFAULT_STAGES, "num_pre_blocks": 5, "num_mid_blocks": 3,
           "num_post_blocks": 3, "num_x2_adapter_blocks": 2, "scales": (2, 4),
           "scaling_factor": 0.910344004631042}
    if "models" in d:
        ms = d["models"]
        m0 = ms[0]["model"]
        for m in ms:
            mm = m["model"]
            checks = {"architecture": "multi_scale", "upsample_mode": "pxs_v2", "temporal_padding": "replicate",
                      "upsample_padding_mode": "zeros", "modulated_norm": True, "dims": 3, "input_skip": False,
                      "expand_ratio": 1, "temporal_mix": False, "depthwise": False, "grn": False}
            for k, v in checks.items():
                if k in mm and mm[k] != v:
                    raise ValueError(f"unsupported latent upscaler setting {k}={mm[k]!r} (port supports {v!r})")
            if mm.get("enable_x2_entry"):
                for k, v in {"x2_finisher": "pxs_residual", "x2_tail_mode": "private_full"}.items():
                    if mm.get(k, v) != v:
                        raise ValueError(f"unsupported x2 setting {k}={mm[k]!r}")
                out["num_x2_adapter_blocks"] = int(mm.get("x2_adapter_blocks", 2))
        out["in_channels"] = int(m0["in_channels"])
        out["stage_channels"] = tuple(m0.get("stage_channels") or (m0["hidden_channels"],) * 3)
        out["num_pre_blocks"] = int(m0["num_pre_blocks"])
        out["num_mid_blocks"] = int(m0["num_mid_blocks"])
        out["num_post_blocks"] = int(m0["num_post_blocks"])
        # diffusers' converter orders the bank by scale (2, 4): `_models.0` is the x2 model
        out["scales"] = tuple(sorted(int(m["target_scale"].rstrip("x")) for m in ms))
        if "scaling_factor" in d:
            out["scaling_factor"] = float(d["scaling_factor"])
    else:
        for k in out:
            if k in d:
                out[k] = tuple(d[k]) if isinstance(d[k], list) else d[k]
    return out
