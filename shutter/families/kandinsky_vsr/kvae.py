"""Kandinsky 6.0 causal 3D video VAE ("KVAE-3D-2.0", diffusers `Kandinsky6SRVAE`) in MLX.

Port of diffusers 0.43 `models/autoencoders/autoencoder_kandinsky6_sr.py` (Apache-2.0, The Kandinsky Team and
The HuggingFace Team). Same module tree and parameter names as the diffusers class, so a diffusers state dict maps
1:1 (see kvae_weights.py). Internally channels-last (B, T, H, W, C); the public `encode`/`decode` take and return
channels-first (B, C, T, H, W) like diffusers.

Semantics kept exactly:
- causal convs: H/W zero padded symmetrically, time padded with the first frame repeated (k_t - 1) times on the
  first segment and with frames carried in a cache on later segments (the diffusers cache rules, ported literally,
  including stride-2 offsets);
- RMS norm over channels (F.normalize * sqrt(C) * gamma), computed in float32 (mx.fast.rms_norm, eps chosen so it
  equals normalize's max(||x||, 1e-12));
- decoder spatial norm conditioned on the latent zq (nearest upsample, first frame of the first segment upsampled
  on its own);
- downsample = strided 3x3 conv + pixel-unshuffle pair average, temporal: causal convs k2 (s1, s2) + pair average
  (first frame kept on the first segment); upsample = repeat-interleave in time (first copy dropped on the first
  segment) + causal k3 conv residual, nearest 2x in space + 3x3 conv residual, then a 1x1 conv;
- double_z: `encode` returns the posterior mode = the mean half of the moments (not scaled).

Chunking (`chunk_frames` = latent frames per segment) is exact, not an approximation: every op is either per-frame
or a causal temporal conv whose state is carried in the cache, exactly the way the diffusers class segments its own
16-frame passes. There is no attention and no norm over time anywhere in this VAE, so nothing breaks chunk
equivalence. Requirements: video T = 1 + 4k; segments are 1 + 4c pixel frames (encode) / 1 + c latent frames
(decode) first, then 4c / c. mx.eval runs between segments (and between decoder blocks) so MLX frees temporaries.

Memory tricks that do not change results:
- the spatial norm's 1x1 convs of zq are applied at latent resolution and then broadcast over the (rh, rw)
  nearest-upsample block (a pointwise conv commutes with nearest upsampling), so the upsampled zq and the two
  full-resolution conditioning tensors are never materialised; zq is expanded in time once per level
  (`expand_zq`, diffusers' first-segment rule);
- streaming inside a segment: every decoder op after the last temporal upsample (levels up.1/up.0 at H/2 and H,
  norm_out, conv_out) is per-frame or causal, so `decode(tail_frames=1)` runs that tail one output frame at a
  time; likewise `encode(head_frames=1)` for the encoder head before the first temporal downsample;
- 3D convs run as a sum of per-tap conv2d / matmuls (taps accumulated in float32): mx.conv3d unfolds its input on
  the GPU; big conv2d calls are split into frame groups / row strips with real halo rows (`CONV_BUDGET`), and
  big taps are evaluated one by one (MLX holds a kernel's transient buffers until its command buffer completes);
- causal-conv caches are copied out of their padded input (an MLX slice is a view that would pin the whole input).

Optional, lossy: `decode(..., tile=(th, tw), tile_overlap=o)` decodes overlapping latent tiles in space and blends
them linearly. The decoder's receptive field is wide, so tile seams are not bit-exact; prefer temporal chunking.

Numerics: on the GPU, MLX runs float32 matmuls in TF32 by default (MLX_ENABLE_TF32=1), so a float32 run differs
from torch by ~1e-3 relative; on the CPU stream the port matches diffusers to ~1e-6 (see the tests). The default
compute dtype is bfloat16 (norms in float32).

Memory model, decode of one 512x768 tile (121 frames = 31 latent frames), bf16, tail_frames=1. Measured on an
M5 16 GB with the real channel widths of the levels that dominate (up.1 = 256/512 ch at H/2 incl. its 256 ch
full-res upsample, up.0 = 16 ch at H, up.2 = 512 ch at H/4) at 128x192 and 256x384, extrapolated x3 to 512x768
(per-segment peak above weights; decode time is linear in frames, memory is not):
    decoder weights            2.93 GB bf16 (encoder 0.55 GB; build parts=("decoder",) for the decode stage)
    chunk_frames=1  peak ~3.6 GB activations (~1.2 GB at 256x384)  -> ~7 GB with weights: 16 GB Mac
    chunk_frames=2  peak ~4.2 GB (~1.4 GB at 256x384)              -> ~7.5 GB: 24-32 GB Mac
    chunk_frames=4  peak ~7-9 GB (~2.4 GB at 256x384)              -> ~10-12 GB: 32-64 GB Mac
    (chunk 4 = the same segmentation as diffusers' 16-frame default; most of the rise is the H/2 512-ch output
    of the last temporal upsample, held for all frames of the segment while the tail streams.)
~0.4 GB of that at 256x384 (~1.5 GB at 512x768) is the causal caches carried between segments; they do not
depend on chunk_frames. Encoder at 256x384: 0.6 GB (chunk 1) / 1.1 GB (chunk 4) above its weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn

# Real Kandinsky-6.0-VSR-2.0 vae/config.json (old KVAE keys) -> class arguments.
REAL_CONFIG = {
    "scaling_factor": 0.910344004631042,
    "spatial_factor": 16,
    "temporal_factor": 4,
    "in_channels": 3,
    "out_channels": 3,
    "z_channels": 64,
    "ch": 128,
    "ch_mult": [0.125, 1, 2, 4, 8],
    "decoder_ch": 256,
    "decoder_ch_mult": [0.0625, 1, 2, 4, 8],
    "num_res_blocks": 2,
    "temporal_compress_times": 4,
    "temporal_compress_start_level": 1,
}


@dataclass
class KVAEConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 64
    encoder_block_out_channels: tuple = (16, 128, 256, 512, 1024)
    decoder_block_out_channels: tuple = (16, 256, 512, 1024, 2048)
    layers_per_block: int = 2
    temporal_compression_ratio: int = 4
    temporal_compression_start_level: int = 1
    scaling_factor: float = 0.910344004631042

    @classmethod
    def from_dict(cls, d: dict) -> "KVAEConfig":
        """Accept either the diffusers class arguments or the original KVAE config.json keys."""
        if "encoder_block_out_channels" in d or "latent_channels" in d:
            keys = cls.__dataclass_fields__
            return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in keys})
        ch, dch = d.get("ch", 128), d.get("decoder_ch", 256)
        return cls(
            in_channels=d.get("in_channels", 3),
            out_channels=d.get("out_channels", 3),
            latent_channels=d.get("z_channels", 64),
            encoder_block_out_channels=tuple(int(round(ch * m)) for m in d.get("ch_mult", (0.125, 1, 2, 4, 8))),
            decoder_block_out_channels=tuple(
                int(round(dch * m)) for m in d.get("decoder_ch_mult", (0.0625, 1, 2, 4, 8))
            ),
            layers_per_block=d.get("num_res_blocks", 2),
            temporal_compression_ratio=d.get("temporal_compress_times", 4),
            temporal_compression_start_level=d.get("temporal_compress_start_level", 1),
            scaling_factor=d.get("scaling_factor", 0.910344004631042),
        )


def _silu(x):
    return x * mx.sigmoid(x)


def _w(shape, dtype):
    # Lazy zeros: nothing is allocated until weights are loaded (or the array is evaluated).
    return mx.zeros(shape, dtype=dtype)


# ----------------------------------------------------------------------------------------------- primitive layers


class Pointwise(nn.Module):
    """1x1x1 Conv3d as a matmul. weight (O, I)."""

    def __init__(self, cin, cout, dtype=mx.float32):
        super().__init__()
        self.weight = _w((cout, cin), dtype)
        self.bias = _w((cout,), dtype)

    def __call__(self, x):
        return x @ self.weight.T + self.bias


# Max input elements (frames x rows x W x C_in) per conv2d call. MLX's GPU conv kernels (Winograd / unfolded GEMM)
# allocate transient buffers of several times their input, so big calls are split into frame groups and row strips
# (exact: each strip gets its real neighbour rows as halo, zero padding only at the true image border) and each
# piece is evaluated before the next. None disables splitting.
CONV_BUDGET: int | None = 1 << 25


def conv2d_chunked(x, w, stride=1, pad=0, budget=None):
    """mx.conv2d(x, w, stride, padding=pad) over NHWC x, split to bound transient memory. Same result."""
    budget = CONV_BUDGET if budget is None else budget
    n, h, wd, c = x.shape
    if not budget or n * h * wd * c <= budget:
        return mx.conv2d(x, w, stride=stride, padding=pad)
    k = w.shape[1]
    ho = (h + 2 * pad - k) // stride + 1
    per_frame = h * wd * c
    if per_frame <= budget:
        g = max(1, budget // per_frame)
        outs = []
        for a in range(0, n, g):
            y = mx.conv2d(x[a : a + g], w, stride=stride, padding=pad)
            mx.eval(y)
            outs.append(y)
        return mx.concatenate(outs, axis=0)
    rows = max(1, budget // (wd * c * stride))  # output rows per strip (one frame at a time)
    frames = []
    for f in range(n):
        xf = x[f : f + 1]
        strips = []
        for o0 in range(0, ho, rows):
            o1 = min(ho, o0 + rows)
            i0, i1 = o0 * stride - pad, (o1 - 1) * stride - pad + k
            top, bot = max(0, -i0), max(0, i1 - h)
            xs = xf[:, max(i0, 0) : min(i1, h)]
            if top or bot:
                xs = mx.pad(xs, [(0, 0), (top, bot), (0, 0), (0, 0)])
            y = mx.conv2d(xs, w, stride=stride, padding=(0, pad))
            mx.eval(y)
            strips.append(y)
        frames.append(mx.concatenate(strips, axis=1))
    return mx.concatenate(frames, axis=0)


class SpatialConv(nn.Module):
    """Conv3d with kernel (1, k, k), symmetric spatial padding, optional spatial stride; runs as conv2d over B*T.
    weight (O, k, k, I)."""

    def __init__(self, cin, cout, k=3, stride=1, padding=1, dtype=mx.float32):
        super().__init__()
        self.weight = _w((cout, k, k, cin), dtype)
        self.bias = _w((cout,), dtype)
        self.stride, self.padding = stride, padding

    def __call__(self, x):
        b, t, h, w, c = x.shape
        y = conv2d_chunked(x.reshape(b * t, h, w, c), self.weight, self.stride, self.padding)
        y = y + self.bias
        return y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])


class Conv3d(nn.Module):
    """Plain Conv3d (no padding along time, symmetric zero padding in space). weight (O, kT, kH, kW, I).

    Runs as a sum over the temporal taps of per-frame conv2d / matmul (taps accumulated in float32): mx.conv3d on
    the GPU unfolds its input (C_in x 27 copies), which costs far more memory."""

    def __init__(self, cin, cout, kernel, stride_t=1, dtype=mx.float32):
        super().__init__()
        kt, kh, kw = kernel
        self.weight = _w((cout, kt, kh, kw, cin), dtype)
        self.bias = _w((cout,), dtype)
        self.kt, self.kh, self.kw, self.stride_t = kt, kh, kw, stride_t

    def __call__(self, x):
        b, t, h, w, c = x.shape
        s, kt = self.stride_t, self.kt
        to = (t - kt) // s + 1
        # Evaluate tap by tap on big inputs: MLX keeps a kernel's transient buffers until its command buffer
        # completes, so three lazily queued taps would hold three sets of them at once.
        big = CONV_BUDGET is not None and to * h * w * c > (CONV_BUDGET >> 3)
        out = None
        for dt in range(kt):
            xs = x[:, dt : dt + (to - 1) * s + 1 : s]
            if self.kh == 1 and self.kw == 1:
                y = xs @ self.weight[:, dt, 0, 0].T
            else:
                y = conv2d_chunked(
                    xs.reshape(b * to, h, w, c), self.weight[:, dt], 1, self.kh // 2
                ).reshape(b, to, h, w, -1)
            if kt == 1:
                return y + self.bias
            out = y.astype(mx.float32) if out is None else out + y
            if big:
                mx.eval(out)
        return (out + self.bias).astype(x.dtype)


class CausalConv3d(nn.Module):
    """diffusers Kandinsky6SRCausalConv3d. The cache dict is mutated in place (padding carried across segments)."""

    def __init__(self, cin, cout, kernel, stride_t=1, dtype=mx.float32):
        super().__init__()
        if not isinstance(kernel, tuple):
            kernel = (kernel,) * 3
        self.conv = Conv3d(cin, cout, kernel, stride_t=stride_t, dtype=dtype)
        self.kt, self.stride = kernel[0], stride_t
        self.time_pad = kernel[0] - 1

    @staticmethod
    def make_cache():
        return {"padding": None, "started": False}

    def __call__(self, x, cache):
        t = x.shape[1]
        k, s = self.kt, self.stride
        if not cache["started"]:
            padding = mx.repeat(x[:, :1], self.time_pad, axis=1) if self.time_pad else None
        else:
            padding = cache["padding"]
        p = 0 if padding is None else padding.shape[1]
        xs = x if p == 0 else mx.concatenate([padding, x], axis=1)

        n = (p + t - k) // s + 1 if p + t >= k else 0
        out = self.conv(xs[:, : (n - 1) * s + k]) if n > 0 else None

        # Frames the next segment's first window still needs (diffusers' pad_offset rule, trunc division kept).
        offset_out = -(-p // s)
        offset_in = offset_out * s - p
        pad_offset = offset_in + s * math.trunc((t - offset_in - k) / s) + s
        keep = xs[:, max(p + pad_offset, 0) :]  # = cat(padding[pad_offset:], x) if pad_offset < 0 else x[pad_offset:]
        # copy: an MLX slice is a view that would keep the whole padded input alive until the next segment
        cache["padding"] = mx.contiguous(keep) if keep.shape[1] > 0 else None
        cache["started"] = True
        return out


class RMSNorm(nn.Module):
    """Kandinsky6VAERMSNorm: F.normalize over channels * sqrt(C) * gamma, in float32."""

    def __init__(self, c, dtype=mx.float32):
        super().__init__()
        self.gamma = _w((c,), dtype)
        # normalize(x) * sqrt(C) = x / max(rms(x), 1e-12 / sqrt(C))  ->  rms_norm eps = 1e-24 / C
        self.eps = 1e-24 / c

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.gamma, self.eps)


class SpatialNorm3D(nn.Module):
    """Kandinsky6SRSpatialNorm3D: norm(x) * conv_y(up(zq)) + conv_b(up(zq)), up = nearest.

    `zq` arrives already aligned in time with x (same frame count, or 1 frame = broadcast; see `expand_zq`, which
    applies diffusers' first-segment rule), at latent spatial resolution. The 1x1 convs run at latent resolution
    and are broadcast over each nearest-upsample block: same result, no upsampled tensors."""

    def __init__(self, c, zc, dtype=mx.float32):
        super().__init__()
        self.norm_layer = RMSNorm(c, dtype)
        self.conv_y = Pointwise(zc, c, dtype)
        self.conv_b = Pointwise(zc, c, dtype)

    def __call__(self, x, zq):
        b, th, hh, ww, c = x.shape
        _, tz, hz, wz, _ = zq.shape
        rh, rw = hh // hz, ww // wz
        if (tz != th and tz != 1) or rh * hz != hh or rw * wz != ww:
            raise ValueError(f"zq {zq.shape} not aligned with features {x.shape}")
        n = self.norm_layer(x).reshape(b, th, hz, rh, wz, rw, c)
        zy = self.conv_y(zq).reshape(b, tz, hz, 1, wz, 1, c)
        zb = self.conv_b(zq).reshape(b, tz, hz, 1, wz, 1, c)
        return (n * zy + zb).reshape(b, th, hh, ww, c)


def expand_zq(z, frames, first):
    """Nearest temporal upsample of the latent segment z (B, Tz, h, w, C) to `frames` feature frames, as diffusers'
    F.interpolate does: on the first segment frame 0 maps to latent 0 and the rest to z[1:] by an integer ratio."""
    tz = z.shape[1]
    if frames == tz:
        return z
    if first:
        if tz == 1:
            return z  # broadcast (diffusers: the single latent frame is interpolated to the 1-frame grid)
        r = (frames - 1) // (tz - 1)
        if r * (tz - 1) != frames - 1:
            raise ValueError(f"non-integer temporal ratio {frames} vs {tz}")
        return mx.concatenate([z[:, :1], mx.repeat(z[:, 1:], r, axis=1)], axis=1)
    r = frames // tz
    if r * tz != frames:
        raise ValueError(f"non-integer temporal ratio {frames} vs {tz}")
    return mx.repeat(z, r, axis=1)


class ResnetBlock3D(nn.Module):
    def __init__(self, cin, cout, zc=None, dtype=mx.float32):
        super().__init__()
        self.cin, self.cout, self.cond = cin, cout, zc is not None
        if zc is None:
            self.norm1, self.norm2 = RMSNorm(cin, dtype), RMSNorm(cout, dtype)
        else:
            self.norm1, self.norm2 = SpatialNorm3D(cin, zc, dtype), SpatialNorm3D(cout, zc, dtype)
        self.conv1 = CausalConv3d(cin, cout, 3, dtype=dtype)
        self.conv2 = CausalConv3d(cout, cout, 3, dtype=dtype)
        if cin != cout:
            self.nin_shortcut = Pointwise(cin, cout, dtype)

    def make_cache(self):
        return {"conv1": CausalConv3d.make_cache(), "conv2": CausalConv3d.make_cache()}

    def __call__(self, x, cache, zq=None):
        h = self.norm1(x) if zq is None else self.norm1(x, zq)
        h = self.conv1(_silu(h), cache["conv1"])
        h = self.norm2(h) if zq is None else self.norm2(h, zq)
        h = self.conv2(_silu(h), cache["conv2"])
        if self.cin != self.cout:
            x = self.nin_shortcut(x)
        return x + h


class Downsample(nn.Module):
    def __init__(self, cin, compress_time, dtype=mx.float32):
        super().__init__()
        cout = 2 * cin
        self.compress_time = compress_time
        self.spatial_conv = SpatialConv(cin, cout, 3, stride=2, padding=1, dtype=dtype)
        if compress_time:
            self.temporal_conv = [
                CausalConv3d(cout, cout, (2, 1, 1), stride_t=1, dtype=dtype),
                CausalConv3d(cout, cout, (2, 1, 1), stride_t=2, dtype=dtype),
            ]
        self.linear = Pointwise(cout, cout, dtype)

    def make_cache(self):
        return {"temporal_conv": [CausalConv3d.make_cache(), CausalConv3d.make_cache()]} if self.compress_time else {}

    def __call__(self, x, cache):
        b, t, h, w, c = x.shape
        # pixel-unshuffle(2) then mean over sub-pixel column -> channel index 2*c + row_offset
        f = x.reshape(b, t, h // 2, 2, w // 2, 2, c).mean(axis=5)  # (b,t,h2,i,w2,c)
        f = f.transpose(0, 1, 2, 4, 5, 3).reshape(b, t, h // 2, w // 2, 2 * c)
        x = self.spatial_conv(x) + f
        if not self.compress_time:
            return self.linear(x)

        t = x.shape[1]
        if not cache["temporal_conv"][0]["started"]:
            first, rest = x[:, :1], x[:, 1:]
            m = rest.shape[1] // 2
            if m:
                pooled = rest[:, : 2 * m].reshape(b, m, 2, *rest.shape[2:]).mean(axis=2)
                pooled = mx.concatenate([first, pooled.astype(x.dtype)], axis=1)
            else:
                pooled = first
        else:
            m = t // 2
            pooled = x[:, : 2 * m].reshape(b, m, 2, *x.shape[2:]).mean(axis=2).astype(x.dtype)
        y = self.temporal_conv[0](x, cache["temporal_conv"][0])
        y = self.temporal_conv[1](y, cache["temporal_conv"][1])
        return self.linear(y + pooled)


class Upsample(nn.Module):
    def __init__(self, c, compress_time, dtype=mx.float32):
        super().__init__()
        self.compress_time = compress_time
        self.spatial_conv = SpatialConv(c, c, 3, stride=1, padding=1, dtype=dtype)
        if compress_time:
            self.temporal_conv = CausalConv3d(c, c, (3, 1, 1), dtype=dtype)
        self.linear = Pointwise(c, c, dtype)

    def make_cache(self):
        return {"temporal_conv": CausalConv3d.make_cache()} if self.compress_time else {}

    def __call__(self, x, cache):
        if self.compress_time:
            r = mx.repeat(x, 2, axis=1)
            if not cache["temporal_conv"]["started"]:
                r = r[:, 1:]
            x = self.temporal_conv(r, cache["temporal_conv"]) + r
        b, t, h, w, c = x.shape
        x = mx.broadcast_to(x[:, :, :, None, :, None, :], (b, t, h, 2, w, 2, c)).reshape(b, t, 2 * h, 2 * w, c)
        x = x + self.spatial_conv(x)
        return self.linear(x)


class _Level(nn.Module):
    pass


# ------------------------------------------------------------------------------------------------ encoder/decoder


class Encoder3D(nn.Module):
    def __init__(self, cfg: KVAEConfig, dtype=mx.float32):
        super().__init__()
        boc = cfg.encoder_block_out_channels
        nl = len(boc)
        end = int(math.log2(cfg.temporal_compression_ratio)) + cfg.temporal_compression_start_level
        self.conv_in = CausalConv3d(cfg.in_channels, boc[0], 3, dtype=dtype)
        self.down = []
        for level in range(nl):
            block_in = boc[0] if level == 0 else 2 * boc[level - 1]
            lv = _Level()
            lv.block = []
            for _ in range(cfg.layers_per_block):
                lv.block.append(ResnetBlock3D(block_in, boc[level], dtype=dtype))
                block_in = boc[level]
            if level != nl - 1:
                ct = cfg.temporal_compression_start_level <= level < end
                lv.downsample = Downsample(block_in, ct, dtype=dtype)
            self.down.append(lv)
        self.mid = _Level()
        self.mid.block_1 = ResnetBlock3D(block_in, block_in, dtype=dtype)
        self.mid.block_2 = ResnetBlock3D(block_in, block_in, dtype=dtype)
        self.norm_out = RMSNorm(block_in, dtype)
        self.conv_out = CausalConv3d(block_in, 2 * cfg.latent_channels, 3, dtype=dtype)

    def make_cache(self):
        return {
            "conv_in": CausalConv3d.make_cache(),
            "down": [
                {
                    "block": [b.make_cache() for b in lv.block],
                    "downsample": lv.downsample.make_cache() if "downsample" in lv else {},
                }
                for lv in self.down
            ],
            "mid_1": self.mid.block_1.make_cache(),
            "mid_2": self.mid.block_2.make_cache(),
            "conv_out": CausalConv3d.make_cache(),
        }

    def _ops(self, cache):
        """(name, fn(h) -> h, changes_time) in order; the fns close over this segment's cache."""
        ops = [("conv_in", lambda h: self.conv_in(h, cache["conv_in"]), False)]
        for li, (lv, lc) in enumerate(zip(self.down, cache["down"])):
            for i, blk in enumerate(lv.block):
                ops.append((f"down.{li}.block.{i}", lambda h, b=blk, c=lc["block"][i]: b(h, c), False))
            if "downsample" in lv:
                ds = lv.downsample
                ops.append((f"down.{li}.downsample", lambda h, d=ds, c=lc["downsample"]: d(h, c), ds.compress_time))
        ops.append(("mid.block_1", lambda h: self.mid.block_1(h, cache["mid_1"]), False))
        ops.append(("mid.block_2", lambda h: self.mid.block_2(h, cache["mid_2"]), False))
        ops.append(("out", lambda h: self.conv_out(_silu(self.norm_out(h)), cache["conv_out"]), False))
        return ops

    def __call__(self, x, cache, sync=False, head_frames=None):
        """One causal segment. head_frames: run the full-resolution head (every op before the first temporal
        downsample, all frame-streamable) `head_frames` frames at a time (exact, bounds memory)."""
        ops = self._ops(cache)
        first_t = next((i for i, op in enumerate(ops) if op[2]), len(ops))
        h = x
        if head_frames and x.shape[1] > head_frames:
            outs = []
            for a in range(0, x.shape[1], head_frames):
                g = x[:, a : a + head_frames]
                for _, fn, _ in ops[:first_t]:
                    g = fn(g)
                    if sync:
                        mx.eval(g)
                mx.eval(g, *_cache_arrays(cache))
                outs.append(g)
            h = mx.concatenate(outs, axis=1)
            ops = ops[first_t:]
        for _, fn, _ in ops:
            h = fn(h)
            if sync:
                mx.eval(h)
        return h


class Decoder3D(nn.Module):
    def __init__(self, cfg: KVAEConfig, dtype=mx.float32):
        super().__init__()
        boc = cfg.decoder_block_out_channels
        nl = len(boc)
        zc = cfg.latent_channels
        end = int(math.log2(cfg.temporal_compression_ratio)) + cfg.temporal_compression_start_level
        block_in = boc[-1]
        self.conv_in = CausalConv3d(zc, block_in, 3, dtype=dtype)
        self.mid = _Level()
        self.mid.block_1 = ResnetBlock3D(block_in, block_in, zc, dtype=dtype)
        self.mid.block_2 = ResnetBlock3D(block_in, block_in, zc, dtype=dtype)
        ups = []
        for level in reversed(range(nl)):
            lv = _Level()
            lv.block = []
            for _ in range(cfg.layers_per_block + 1):
                lv.block.append(ResnetBlock3D(block_in, boc[level], zc, dtype=dtype))
                block_in = boc[level]
            if level != 0:
                ct = nl - cfg.temporal_compression_start_level > level >= nl - end
                lv.upsample = Upsample(block_in, ct, dtype=dtype)
            ups.insert(0, lv)
        self.up = ups
        self.norm_out = SpatialNorm3D(block_in, zc, dtype)
        self.conv_out = CausalConv3d(block_in, cfg.out_channels, 3, dtype=dtype)

    def make_cache(self):
        # parts freed after a split decode (set to None) get empty caches
        mid = self.mid if self.mid is not None else None
        return {
            "started": False,
            "conv_in": CausalConv3d.make_cache(),
            "mid_1": mid.block_1.make_cache() if mid is not None else {},
            "mid_2": mid.block_2.make_cache() if mid is not None else {},
            "up": [
                {
                    "block": [b.make_cache() if b is not None else {} for b in lv.block] if lv is not None else [],
                    "upsample": lv.upsample.make_cache() if lv is not None and "upsample" in lv
                    and lv.upsample is not None else {},
                }
                for lv in self.up
            ],
            "conv_out": CausalConv3d.make_cache(),
        }

    def _ops(self, cache):
        """(name, fn(h, zq_t) -> h, changes_time) in order (conv_in takes the latent itself)."""
        ops = [
            ("mid.block_1", lambda h, zt: self.mid.block_1(h, cache["mid_1"], zq=zt), False),
            ("mid.block_2", lambda h, zt: self.mid.block_2(h, cache["mid_2"], zq=zt), False),
        ]
        for level in reversed(range(len(self.up))):
            lv, lc = self.up[level], cache["up"][level]
            if lv is None:  # freed after a split decode: keep the op names, never called
                ops += [(f"up.{level}.block.{i}", None, False) for i in range(3)]
                continue
            for i, blk in enumerate(lv.block):
                ops.append((f"up.{level}.block.{i}", lambda h, zt, b=blk, c=lc["block"][i]: b(h, c, zq=zt), False))
            if "upsample" in lv:
                us = lv.upsample
                ops.append(
                    (f"up.{level}.upsample", lambda h, zt, u=us, c=lc["upsample"]: u(h, c), us.compress_time)
                )
        ops.append(("out", lambda h, zt: self.conv_out(_silu(self.norm_out(h, zt)), cache["conv_out"]), False))
        return ops

    # First op of the "high" part of a split decode: everything before it (conv_in, mid, the lowest level's blocks)
    # runs at latent resolution with the widest channels (~2.3 of the 2.9 GB of weights), everything from it on
    # (that level's spatial upsample and the higher levels) holds the rest. See KVAE.decode_low / decode_high.
    SPLIT_OP = "up.4.upsample"

    def split_index(self, ops):
        """Index of the first op after the lowest level's blocks (= SPLIT_OP, its spatial upsample)."""
        top = len(self.up) - 1
        names = [o[0] for o in ops]
        return max(i for i, nm in enumerate(names) if nm.startswith(f"up.{top}.block.") or nm.startswith("mid.")) + 1

    def __call__(self, z, cache, sync=False, tail_frames=None, part="all", h=None):
        """One causal segment of latents z (B, Tz, h, w, C). tail_frames: run the tail (every op after the last
        temporal upsample: the full- and half-resolution levels, all frame-streamable) `tail_frames` output frames
        at a time (exact, bounds memory).

        part: "all" (the whole decoder), "low" (conv_in up to, not including, SPLIT_OP; returns the latent-resolution
        features) or "high" (from SPLIT_OP on, given those features as `h`; z is still needed for the spatial-norm
        conditioning). low then high on the same segments is the same computation as "all"."""
        first = not cache["started"]
        cache["started"] = True
        ops = self._ops(cache)
        if part != "all":
            k = self.split_index(ops)
            ops = ops[:k] if part == "low" else ops[k:]
        if part in ("all", "low"):
            h = self.conv_in(z, cache["conv_in"])
        last_t = max((i for i, op in enumerate(ops) if op[2]), default=-1)
        zt = z
        if part == "low":
            last_t = len(ops) - 1
        for _, fn, _ in ops[: last_t + 1]:
            if zt.shape[1] != h.shape[1]:
                zt = expand_zq(z, h.shape[1], first)
            h = fn(h, zt)
            if sync:
                mx.eval(h)
        if part == "low":
            return h
        tail = ops[last_t + 1 :]
        if zt.shape[1] != h.shape[1]:
            zt = expand_zq(z, h.shape[1], first)
        if not (tail_frames and h.shape[1] > tail_frames):
            for _, fn, _ in tail:
                h = fn(h, zt)
                if sync:
                    mx.eval(h)
            return h
        mx.eval(h, zt)
        outs = []
        for a in range(0, h.shape[1], tail_frames):
            g, zg = h[:, a : a + tail_frames], zt[:, a : a + tail_frames] if zt.shape[1] > 1 else zt
            for _, fn, _ in tail:
                g = fn(g, zg)
                if sync:
                    mx.eval(g)
            mx.eval(g, *_cache_arrays(cache))
            outs.append(g)
        return mx.concatenate(outs, axis=1)


def _cache_arrays(cache):
    out = []
    if isinstance(cache, dict):
        for v in cache.values():
            out += _cache_arrays(v)
    elif isinstance(cache, list):
        for v in cache:
            out += _cache_arrays(v)
    elif isinstance(cache, mx.array):
        out.append(cache)
    return out


class KVAE(nn.Module):
    """MLX Kandinsky6SRVAE. `encode(video_bcthw) -> mode (unscaled)`, `decode(latent_bcthw) -> video`."""

    def __init__(self, cfg: KVAEConfig | dict | None = None, dtype=mx.bfloat16, parts=("encoder", "decoder")):
        super().__init__()
        cfg = KVAEConfig() if cfg is None else (KVAEConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg)
        if len(cfg.encoder_block_out_channels) != len(cfg.decoder_block_out_channels):
            raise ValueError("encoder/decoder block_out_channels must have the same length")
        self.cfg, self.dtype = cfg, dtype
        if "encoder" in parts:
            self.encoder = Encoder3D(cfg, dtype)
        if "decoder" in parts:
            self.decoder = Decoder3D(cfg, dtype)
        self.spatial_compression_ratio = 2 ** (len(cfg.encoder_block_out_channels) - 1)
        self.temporal_compression_ratio = cfg.temporal_compression_ratio

    # -- segmentation -------------------------------------------------------------------------------------------
    def _encode_segments(self, t, chunk_frames):
        r = self.temporal_compression_ratio
        if chunk_frames is None or chunk_frames <= 0:
            return [t]
        seg = chunk_frames * r
        lens = [min(seg + 1, t)]
        rem = t - lens[0]
        while rem > 0:
            lens.append(min(seg, rem))
            rem -= seg
        return lens

    @staticmethod
    def _decode_segments(n, chunk_frames):
        if chunk_frames is None or chunk_frames <= 0 or n == 1:
            return [n]
        lens = [chunk_frames] * ((n - 1) // chunk_frames)
        if (n - 1) % chunk_frames:
            lens.append((n - 1) % chunk_frames)
        lens[0] += 1
        return lens

    # -- public API (channels-first, like diffusers) ------------------------------------------------------------
    def encode(self, video, chunk_frames: int | None = 4, return_moments=False, head_frames: int | None = 1,
               sync: bool = True):
        """video (B, 3, T, H, W) in [-1, 1], T = 1 + 4k, H, W multiples of 16 -> posterior mode (B, 64, Tl, h, w)."""
        r = self.temporal_compression_ratio
        if (video.shape[2] - 1) % r:
            raise ValueError(f"encode needs T = 1 + {r}k frames, got {video.shape[2]}")
        x = video.transpose(0, 2, 3, 4, 1).astype(self.dtype)
        cache = self.encoder.make_cache()
        outs, start = [], 0
        for n in self._encode_segments(x.shape[1], chunk_frames):
            m = self.encoder(x[:, start : start + n], cache, sync=sync, head_frames=head_frames)
            m = m if return_moments else m[..., : self.cfg.latent_channels]
            mx.eval(m, *_cache_arrays(cache))
            outs.append(m)
            start += n
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        return out.transpose(0, 4, 1, 2, 3)

    def decode(self, z, chunk_frames: int | None = 1, tile=None, tile_overlap: int = 4, sync: bool = True,
               tail_frames: int | None = 1):
        """z (B, 64, Tl, h, w), already divided by scaling_factor -> video (B, 3, 1 + 4(Tl-1), 16h, 16w).

        tile=(th, tw) latent-pixel tile size enables the lossy spatial tiling (linear blend over `tile_overlap`
        latent pixels)."""
        if tile is not None:
            return self._decode_tiled(z, chunk_frames, tile, tile_overlap, sync)
        x = z.transpose(0, 2, 3, 4, 1).astype(self.dtype)
        cache = self.decoder.make_cache()
        outs, start = [], 0
        for n in self._decode_segments(x.shape[1], chunk_frames):
            y = self.decoder(x[:, start : start + n], cache, sync=sync, tail_frames=tail_frames)
            mx.eval(y, *_cache_arrays(cache))
            outs.append(y)
            start += n
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        return out.transpose(0, 4, 1, 2, 3)

    def decode_low(self, z_cl, chunk_frames: int | None = 1, sync: bool = True):
        """Low part of the decoder over latents z_cl (B, Tl, h, w, C) channels-last, already / scaling_factor:
        yields (start latent frame, features (B, n, h, w, C_top)) per causal segment."""
        x = z_cl.astype(self.dtype)
        cache = self.decoder.make_cache()
        start = 0
        for n in self._decode_segments(x.shape[1], chunk_frames):
            y = self.decoder(x[:, start : start + n], cache, sync=sync, part="low")
            mx.eval(y, *_cache_arrays(cache))
            yield start, y
            start += n

    def decode_high(self, z_cl, features, chunk_frames: int | None = 1, sync: bool = True,
                    tail_frames: int | None = 1):
        """High part of the decoder: `features(start, n)` returns the low part's output for latent frames
        [start, start + n) of the same spatial window as z_cl (B, Tl, h, w, C). Yields (start output frame, pixels
        (B, F, 16h, 16w, 3)) per causal segment, channels-last."""
        x = z_cl.astype(self.dtype)
        cache = self.decoder.make_cache()
        start, fstart = 0, 0
        for n in self._decode_segments(x.shape[1], chunk_frames):
            h = features(start, n).astype(self.dtype)
            y = self.decoder(x[:, start : start + n], cache, sync=sync, tail_frames=tail_frames, part="high", h=h)
            mx.eval(y, *_cache_arrays(cache))
            yield fstart, y
            start += n
            fstart += y.shape[1]

    def _decode_tiled(self, z, chunk_frames, tile, overlap, sync):
        b, c, t, h, w = z.shape
        th, tw = tile
        s = self.spatial_compression_ratio
        if th >= h and tw >= w:
            return self.decode(z, chunk_frames, None, sync=sync)

        def starts(size, ts):
            if ts >= size:
                return [0]
            step = max(ts - overlap, 1)
            xs = list(range(0, size - ts, step)) + [size - ts]
            return sorted(set(xs))

        out = None
        weight = None
        for y0 in starts(h, th):
            for x0 in starts(w, tw):
                hh, ww = min(th, h), min(tw, w)
                d = self.decode(z[:, :, :, y0 : y0 + hh, x0 : x0 + ww], chunk_frames, None, sync=sync)
                d = d.astype(mx.float32)
                wy = _ramp(hh * s, overlap * s, y0 > 0, y0 + hh < h)
                wx = _ramp(ww * s, overlap * s, x0 > 0, x0 + ww < w)
                m = wy[:, None] * wx[None, :]
                if out is None:
                    out = mx.zeros((b, d.shape[1], d.shape[2], h * s, w * s), dtype=mx.float32)
                    weight = mx.zeros((h * s, w * s), dtype=mx.float32)
                ys, xs = slice(y0 * s, (y0 + hh) * s), slice(x0 * s, (x0 + ww) * s)
                out[:, :, :, ys, xs] = out[:, :, :, ys, xs] + d * m
                weight[ys, xs] = weight[ys, xs] + m
                mx.eval(out, weight)
        return (out / weight).astype(self.dtype)


def _ramp(n, ov, lo, hi):
    w = mx.ones((n,), dtype=mx.float32)
    if ov <= 0:
        return w
    r = (mx.arange(ov, dtype=mx.float32) + 1) / (ov + 1)
    if lo:
        w[:ov] = r
    if hi:
        w[n - ov :] = r[::-1]
    return w


def preprocess_video(video_bcthw):
    """Pipeline encode_video scaling: (v + 1) * (127.5 / 128) - 1."""
    return (video_bcthw + 1) * (127.5 / 128) - 1


def postprocess_video(decoded_bcthw):
    """Pipeline decode_latents scaling back + clamp."""
    return mx.clip((decoded_bcthw + 1) * (128 / 127.5) - 1, -1, 1)
