"""Kromoss (MOSS-Image) DiT in MLX: the 42-block MOSSImageTransformer.

The DiT follows the reference implementation (``pipeline_moss_image.py``, MOSSImageTransformer) op for op: a
joint image+text token sequence (image tokens first, then text), 3-axis RoPE over 4 coordinates with 16 frequency
bands, per-block shared modulation (6 chunks), RMSNorm with learned weights (eps 1e-6), SDPA attention over 24
heads of head dim 128, and SiTU gated feed-forward.

Weights run in bf16; the linear layers are stored MLX affine int8 group 64 (weight uint32, scales, biases) and
loaded by the pipeline shard by shard.
"""

from __future__ import annotations

import numpy as np
import mlx.core as mx
from mlx import nn

PRECISION = mx.bfloat16

#: model dimensions (reference ``MOSSImageTransformer`` config)
DIT_CONFIG = {
    "dim": 3072,
    "ffn_dim": 8192,
    "num_heads": 24,
    "num_layers": 42,
    "text_dim": 4096,
    "freq_dim": 256,
    "latent_channels": 128,
    "rope_base": 10000.0,
}


class _RMSNorm(nn.Module):
    """MOSS RMSNorm: fp32 math, cast back to the input dtype, then multiply by the (learned) weight."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,), dtype=mx.float32)
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return y.astype(x.dtype) * self.weight.astype(x.dtype)


def _situ(hidden: mx.array, gate: mx.array) -> mx.array:
    return (4.0 * mx.tanh(gate / 4.0) * mx.sigmoid(gate)) * (25.0 * mx.tanh(hidden / 25.0))


def _validate_skip_layers(layers, depth: int, name: str = "skip_layers") -> frozenset:
    layers = () if layers is None else tuple(layers)
    if any(type(index) is not int or not 0 <= index < depth for index in layers):
        raise ValueError(f"{name} must contain integer block indices in [0, {depth}).")
    return frozenset(layers)


def _rotate(x: mx.array, rope: mx.array) -> mx.array:
    sin, cos = mx.split(rope, 2, axis=-1)
    sin = mx.concatenate([sin, sin], axis=-1)[:, :, None, :]
    cos = mx.concatenate([cos, cos], axis=-1)[:, :, None, :]
    a, b = mx.split(x, 2, axis=-1)
    return x * cos + mx.concatenate([-b, a], axis=-1) * sin


def _attention(q: mx.array, k: mx.array, v: mx.array, rope: mx.array, heads: int) -> mx.array:
    b, s = q.shape[0], q.shape[1]
    head_dim = q.shape[-1] // heads
    shape = (b, s, heads, head_dim)
    q = _rotate(q.reshape(shape), rope).transpose(0, 2, 1, 3)
    k = _rotate(k.reshape(shape), rope).transpose(0, 2, 1, 3)
    v = v.reshape(shape).transpose(0, 2, 1, 3)
    out = mx.fast.scaled_dot_product_attention(q.astype(v.dtype), k.astype(v.dtype), v,
                                               scale=head_dim ** -0.5)
    return out.transpose(0, 2, 1, 3).reshape(b, s, -1)


class _TextBlock(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = _RMSNorm(dim)
        self.norm2 = _RMSNorm(dim)
        self.q_norm = _RMSNorm(dim // heads)
        self.k_norm = _RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate = nn.Linear(dim, ffn_dim)
        self.ffn_up = nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def __call__(self, x: mx.array, rope: mx.array) -> mx.array:
        q, k, v = mx.split(self.qkv(self.norm1(x)), 3, axis=-1)
        shape = (*q.shape[:-1], self.heads, -1)
        q = self.q_norm(q.reshape(shape)).reshape(q.shape)
        k = self.k_norm(k.reshape(shape)).reshape(k.shape)
        x = x + self.proj(_attention(q, k, v, rope, self.heads))
        y = self.norm2(x)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _TextProjection(nn.Module):
    def __init__(self, text_dim: int, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = [_TextBlock(dim, ffn_dim, heads) for _ in range(2)]

    def __call__(self, x: mx.array, rope: mx.array) -> mx.array:
        x = self.proj(x.astype(PRECISION))
        for block in self.blocks:
            x = block(x, rope)
        return x


class _BlockProj(nn.Module):
    """The block's projections: q/k/v/o (dim -> dim) and the gated FFN (up_gate dim -> 2*ffn_dim, down ffn_dim ->
    dim), all without bias. Stored quantized (affine int8) in the 8-bit build."""

    def __init__(self, dim: int, ffn_dim: int):
        super().__init__()
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.ffn_up_gate = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.ffn_down = nn.Linear(ffn_dim, dim, bias=False)


class _Block(nn.Module):
    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = _RMSNorm(dim)
        self.norm2 = _RMSNorm(dim)
        self.q_norm = _RMSNorm(dim // heads)
        self.k_norm = _RMSNorm(dim // heads)
        self.proj = _BlockProj(dim, ffn_dim)

    def __call__(self, x: mx.array, rope: mx.array, modulation: mx.array) -> mx.array:
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mx.split(modulation, 6, axis=1)  # [1, 1, D] each
        y = (self.norm1(x) * (1 + scale_a) + shift_a).astype(PRECISION)
        q = self.proj.q(y).reshape(*y.shape[:-1], self.heads, -1)
        q = self.q_norm(q).reshape(y.shape)
        k = self.proj.k(y).reshape(*y.shape[:-1], self.heads, -1)
        k = self.k_norm(k).reshape(y.shape)
        x = x + self.proj.o(_attention(q, k, self.proj.v(y), rope, self.heads)) * gate_a
        y = (self.norm2(x) * (1 + scale_f) + shift_f).astype(PRECISION)
        hidden, gate = mx.split(self.proj.ffn_up_gate(y), 2, axis=-1)
        return x + self.proj.ffn_down(_situ(hidden, gate)) * gate_f


class _RoPE(nn.Module):
    """3-axis (t, h, w) rotary frequencies over 4 coordinates: (0, text_length, row, col) for image tokens
    (row-major), (0, index, 0, 0) for text tokens. fp32; output [1, H*W + text_length, head_dim]."""

    def __init__(self, head_dim: int, base: float):
        super().__init__()
        self.head_dim = head_dim
        self.num_bands = head_dim // 8
        self.base = base
        self.bands = mx.array((1.0 / (np.float32(base) ** (np.arange(self.num_bands, dtype=np.float32)
                                                          / np.float32(self.num_bands)))).astype(np.float32),
                              dtype=mx.float32)

    def __call__(self, height: int, width: int, text_length: int) -> mx.array:
        hh, ww = np.meshgrid(np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32), indexing="ij")
        image = np.stack([np.zeros_like(hh), np.full_like(hh, float(text_length)), hh, ww], axis=-1).reshape(-1, 4)
        image[:, 2] -= (height - 1) / 2.0
        image[:, 3] -= (width - 1) / 2.0
        text = np.zeros((text_length, 4), dtype=np.float32)
        text[:, 1] = np.arange(text_length, dtype=np.float32)
        coords = np.concatenate([image, text], axis=0)
        phase = mx.array(coords)[:, :, None] * self.bands            # [S, 4, 16] fp32
        return mx.concatenate([mx.sin(phase), mx.cos(phase)], axis=-2).reshape(1, coords.shape[0], self.head_dim)


class MOSSImageTransformer(nn.Module):  # noqa: N801 (reference name)
    """The 42-block Kromoss DiT. ``__call__(hidden_states [1,128,H,W] fp32, timestep, encoder_hidden_states
    [1,S,4096] bf16, skip_layers=None)`` -> predicted flow [1,128,H,W] bf16."""

    def __init__(self, dim: int = 3072, ffn_dim: int = 8192, num_heads: int = 24, num_layers: int = 42,
                 text_dim: int = 4096, freq_dim: int = 256, latent_channels: int = 128, rope_base: float = 10000.0):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError("Require dim divisible by heads, head_dim divisible by 8, and even freq_dim.")
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.text_dim = text_dim
        self.freq_dim = freq_dim
        self.latent_channels = latent_channels
        self.rope_base = rope_base
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = _TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = [nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)]
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = [_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)]
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

    def __call__(self, hidden_states: mx.array, timestep, encoder_hidden_states: mx.array,
                 skip_layers=None) -> mx.array:
        skip = _validate_skip_layers(skip_layers, len(self.layers))
        if len(hidden_states.shape) != 4 or hidden_states.shape[1] != self.latent_channels:
            raise ValueError("hidden_states must be [B, latent_channels, H, W].")
        batch, _, height, width = hidden_states.shape
        if len(encoder_hidden_states.shape) != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError("encoder_hidden_states must be [B, S, text_dim].")
        if len(encoder_hidden_states.shape) != 3 or encoder_hidden_states.shape[2] != self.text_dim:
            raise ValueError("encoder_hidden_states must be [B, S, text_dim].")
        if batch != 1:
            raise ValueError("Kromoss runs one sample at a time")
        text_length = int(encoder_hidden_states.shape[1])
        if text_length == 0:
            raise ValueError("Each sample needs at least one valid text token.")
        t = float(np.asarray(timestep, dtype=np.float32).reshape(-1)[0])
        # Training computes the sinusoid in float64 and feeds float32 into its MLP.
        half = self.freq_dim // 2
        freq = 10000.0 ** (-np.arange(half, dtype=np.float64) / half)
        phase = np.float64(np.float32(t)) * freq
        embedding = np.concatenate([np.cos(phase), np.sin(phase)], axis=-1).astype(np.float32)
        te = mx.array(embedding[None]).astype(PRECISION)
        for m in self.time_embedding:
            te = m(te)
        te = te.astype(PRECISION)
        mod = self.shared_block_modulation(te).reshape(1, 6, -1)
        head = self.video_head_modulation(te).reshape(1, 2, -1)
        video = hidden_states.reshape(1, self.latent_channels, height * width).transpose(0, 2, 1)
        video = self.video_embedder(video.astype(PRECISION))
        rope = self.rope(height, width, text_length).astype(video.dtype)
        text = self.text_embedder(encoder_hidden_states.astype(PRECISION), rope[:, height * width:])
        x = mx.concatenate([video, text], axis=1)
        for i, layer in enumerate(self.layers):
            if i not in skip:
                x = layer(x, rope, mod)
        x = self.final_norm_video(x[:, : height * width].astype(PRECISION))
        x = x * (1 + head[:, 1:2, :]) + head[:, 0:1, :]
        x = self.final_linear_video(x)
        return x.transpose(0, 2, 1).reshape(1, self.latent_channels, height, width)
