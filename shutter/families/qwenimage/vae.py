"""The Qwen-Image VAE for pictures (one frame), vendored from mflux 0.24 `models/qwen/model/qwen_vae/` (MIT, see
NOTICE.md) so builds made from mflux weights decode exactly as mflux does. Names are mflux's (the converter copies the
VAE tensors unchanged). Changes for Shuttrr: one file, `encode` / `decode` take an `evaluate` hook so each block's
output can be evaluated as it goes (same ops, bounded graph), weights load strictly.

Single frames only: the temporal convolutions of the causal 3D VAE (time_conv) are never run for one frame, as in
mflux and in diffusers' first chunk.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

#: "exact": mflux's arithmetic (causal 3D convs over 2 zero frames, full attention): bit-identical to mflux.
#: "lowmem": the same maths for one frame without the zero frames (Conv2d with the kernel's last time slice) and the
#: mid-block attention in query chunks: ~3x less working memory, differs from "exact" at float rounding level.
MODE = "exact"
ATTN_CHUNK = 2048

LATENTS_MEAN = np.array([-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
                         -0.3632, -0.1922, -0.9497, 0.2503, -0.2921], dtype=np.float32)
LATENTS_STD = np.array([2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
                        1.6382, 1.1253, 2.8251, 1.916], dtype=np.float32)


class CausalConv3d(nn.Module):
    def __init__(self, cin, cout, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv3d = nn.Conv3d(cin, cout, kernel_size=kernel_size, stride=stride, padding=0)
        self.padding = padding

    def __call__(self, x):
        p = self.padding
        if isinstance(p, tuple):
            pt, ph, pw = p
        else:
            pt = ph = pw = p
        if MODE == "lowmem" and x.shape[2] == 1 and self.conv3d.weight.shape[1] == 2 * pt + 1:
            # one frame: the zero frames in front only meet the kernel's first time slices
            w = self.conv3d.weight[:, -1]                       # (O, kH, kW, C)
            xi = mx.transpose(x[:, :, 0], (0, 2, 3, 1))
            y = mx.conv2d(xi, w, stride=1, padding=(ph, pw))
            if "bias" in self.conv3d:
                y = y + self.conv3d.bias
            return mx.transpose(y, (0, 3, 1, 2))[:, :, None]
        if pt or ph or pw:
            x = mx.pad(x, [(0, 0), (0, 0), (2 * pt, 0), (ph, ph), (pw, pw)])
        x = mx.transpose(x, (0, 2, 3, 4, 1))
        return mx.transpose(self.conv3d(x), (0, 4, 1, 2, 3))


class RMSNorm(nn.Module):
    def __init__(self, n, eps=1e-12, images=True):
        super().__init__()
        self.eps, self.scale, self.images = eps, float(n) ** 0.5, images
        self.weight = mx.ones((n, 1, 1)) if images else mx.ones((n, 1, 1, 1))

    def __call__(self, x):
        l2 = mx.sqrt(mx.sum(x * x, axis=1, keepdims=True))
        xn = x / mx.maximum(l2, mx.array(self.eps, dtype=l2.dtype))
        w = self.weight.reshape(1, -1, 1, 1, 1) if x.ndim == 5 else self.weight.reshape(1, -1, 1, 1)
        return xn * self.scale * w


class ResBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.norm1 = RMSNorm(cin, images=False)
        self.conv1 = CausalConv3d(cin, cout, 3, 1, 1)
        self.norm2 = RMSNorm(cout, images=False)
        self.conv2 = CausalConv3d(cout, cout, 3, 1, 1)
        self.skip_conv = CausalConv3d(cin, cout, 1, 1, 0) if cin != cout else None

    def __call__(self, x):
        r = x
        x = self.conv2(nn.silu(self.norm2(self.conv1(nn.silu(self.norm1(x))))))
        return x + (self.skip_conv(r) if self.skip_conv is not None else r)


class Resample(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.mode = mode
        if mode == "upsample3d":
            self.time_conv = CausalConv3d(dim, dim * 2, (3, 1, 1), 1, (1, 0, 0))
            self.resample_conv = nn.Conv2d(dim, dim // 2, 3, 1, 1)
        elif mode == "upsample2d":
            self.resample_conv = nn.Conv2d(dim, dim // 2, 3, 1, 1)
        elif mode == "downsample3d":
            self.time_conv = CausalConv3d(dim, dim, (3, 1, 1), (2, 1, 1), (0, 0, 0))
            self.resample_conv = nn.Conv2d(dim, dim, 3, 2, 0)
        elif mode == "downsample2d":
            self.resample_conv = nn.Conv2d(dim, dim, 3, 2, 0)
        else:
            raise ValueError(mode)

    def __call__(self, x):
        b, c, t, h, w = x.shape
        x = mx.transpose(mx.reshape(mx.transpose(x, (0, 2, 1, 3, 4)), (b * t, c, h, w)), (0, 2, 3, 1))
        if self.mode.startswith("up"):
            x = mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)
        else:
            x = mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])
        x = mx.transpose(self.resample_conv(x), (0, 3, 1, 2))
        x = mx.reshape(x, (b, t, x.shape[1], x.shape[2], x.shape[3]))
        return mx.transpose(x, (0, 2, 1, 3, 4))


class AttentionBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = RMSNorm(dim, images=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1, 1, 0)
        self.proj = nn.Conv2d(dim, dim, 1, 1, 0)

    def __call__(self, x):
        idt = x
        b, c, t, h, w = x.shape
        x = mx.reshape(mx.transpose(x, (0, 2, 1, 3, 4)), (b * t, c, h, w))
        x = mx.squeeze(self.norm(mx.expand_dims(x, 2)), 2)
        qkv = mx.transpose(self.to_qkv(mx.transpose(x, (0, 2, 3, 1))), (0, 3, 1, 2))
        qkv = mx.transpose(mx.reshape(qkv, (b * t, 1, c * 3, h * w)), (0, 1, 3, 2))
        q, k, v = mx.split(qkv, 3, axis=-1)
        scale = 1.0 / mx.sqrt(mx.array(float(c)))
        kt = mx.transpose(k, (0, 1, 3, 2))
        if MODE == "lowmem" and q.shape[2] > ATTN_CHUNK:
            parts = []
            for i in range(0, q.shape[2], ATTN_CHUNK):
                part = mx.matmul(mx.softmax(mx.matmul(q[:, :, i:i + ATTN_CHUNK], kt) * scale, axis=-1), v)
                mx.eval(part)
                parts.append(part)
            o = mx.concatenate(parts, axis=2)
        else:
            o = mx.matmul(mx.softmax(mx.matmul(q, kt) * scale, axis=-1), v)
        o = mx.reshape(mx.transpose(mx.squeeze(o, 1), (0, 2, 1)), (b * t, c, h, w))
        o = mx.transpose(self.proj(mx.transpose(o, (0, 2, 3, 1))), (0, 3, 1, 2))
        return mx.transpose(mx.reshape(o, (b, t, c, h, w)), (0, 2, 1, 3, 4)) + idt


class MidBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.resnets = [ResBlock(dim, dim), ResBlock(dim, dim)]
        self.attentions = [AttentionBlock(dim)]

    def __call__(self, x, ev):
        x = ev(self.resnets[0](x))
        x = ev(self.attentions[0](x))
        return ev(self.resnets[1](x))


class UpBlock(nn.Module):
    def __init__(self, cin, cout, mode=None):
        super().__init__()
        self.resnets = [ResBlock(cin if i == 0 else cout, cout) for i in range(3)]
        self.upsamplers = [Resample(cout, mode)] if mode else None

    def __call__(self, x, ev):
        for r in self.resnets:
            x = ev(r(x))
        return ev(self.upsamplers[0](x)) if self.upsamplers else x


class DownBlock(nn.Module):
    def __init__(self, cin, cout, mode=None):
        super().__init__()
        self.resnets = [ResBlock(cin if i == 0 else cout, cout) for i in range(2)]
        self.downsamplers = [Resample(cout, mode)] if mode else None

    def __call__(self, x, ev):
        for r in self.resnets:
            x = ev(r(x))
        return ev(self.downsamplers[0](x)) if self.downsamplers else x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = CausalConv3d(16, 384, 3, 1, 1)
        self.mid_block = MidBlock(384)
        self.up_block0 = UpBlock(384, 384, "upsample3d")
        self.up_block1 = UpBlock(192, 384, "upsample3d")
        self.up_block2 = UpBlock(192, 192, "upsample2d")
        self.up_block3 = UpBlock(96, 96, None)
        self.norm_out = RMSNorm(96, images=False)
        self.conv_out = CausalConv3d(96, 3, 3, 1, 1)

    def __call__(self, x, ev):
        x = self.mid_block(ev(self.conv_in(x)), ev)
        for b in (self.up_block0, self.up_block1, self.up_block2, self.up_block3):
            x = b(x, ev)
        return self.conv_out(nn.silu(self.norm_out(x)))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [96, 96, 192, 384, 384]
        modes = ["downsample2d", "downsample2d", "downsample3d", None]
        self.conv_in = CausalConv3d(3, 96, 3, 1, 1)
        self.down_blocks = [DownBlock(a, b, m) for a, b, m in zip(dims[:-1], dims[1:], modes)]
        self.mid_block = MidBlock(384)
        self.norm_out = RMSNorm(384, images=False)
        self.conv_out = CausalConv3d(384, 32, 3, 1, 1)

    def __call__(self, x, ev):
        x = ev(self.conv_in(x))
        for b in self.down_blocks:
            x = b(x, ev)
        x = self.mid_block(x, ev)
        return self.conv_out(nn.silu(self.norm_out(x)))


class QwenVAE(nn.Module):
    def __init__(self, encoder: bool = True):
        super().__init__()
        self.decoder = Decoder()
        self.post_quant_conv = CausalConv3d(16, 16, 1, 1, 0)
        if encoder:
            self.encoder = Encoder()
            self.quant_conv = CausalConv3d(32, 32, 1, 1, 0)

    def encode(self, x, evaluate: bool = True):
        """[1, 3, 1, H, W] in [-1, 1] -> normalized latents [1, 16, 1, H/8, W/8] (the mean, as diffusers' argmax)."""
        ev = (lambda a: (mx.eval(a), a)[1]) if evaluate else (lambda a: a)
        z = self.quant_conv(self.encoder(x, ev))[:, :16]
        m = mx.array(LATENTS_MEAN).reshape(1, 16, 1, 1, 1)
        s = mx.array(LATENTS_STD).reshape(1, 16, 1, 1, 1)
        return (z - m) / s

    def decode(self, z, evaluate: bool = True):
        """normalized latents [1, 16, 1, h, w] -> picture [1, 3, 1, 8h, 8w] (not clipped)."""
        ev = (lambda a: (mx.eval(a), a)[1]) if evaluate else (lambda a: a)
        m = mx.array(LATENTS_MEAN).reshape(1, 16, 1, 1, 1)
        s = mx.array(LATENTS_STD).reshape(1, 16, 1, 1, 1)
        return self.decoder(self.post_quant_conv(z * s + m), ev)


def build(weights: dict, encoder: bool):
    """A QwenVAE with `weights` (mflux names) set; strict on names and shapes (the decoder only when not `encoder`)."""
    from mlx.utils import tree_flatten, tree_unflatten
    vae = QwenVAE(encoder=encoder)
    params = dict(tree_flatten(vae.parameters()))
    have = {k: v for k, v in weights.items() if k in params}
    missing = sorted(k for k in params if k not in have and ".time_conv." not in k)
    if missing:
        raise ValueError(f"VAE: missing tensors {missing[:4]}")
    for k, v in list(have.items()):
        want = tuple(params[k].shape)
        if tuple(v.shape) != want:
            if k.endswith("norm.weight") or ".norm" in k and v.size == int(np.prod(want)):
                have[k] = v.reshape(want)          # mflux stores the RMS norm gains flat
            else:
                raise ValueError(f"VAE {k}: stored {tuple(v.shape)}, model {want}")
    vae.update(tree_unflatten(list(have.items())), strict=False)
    mx.eval(vae.parameters())
    return vae
