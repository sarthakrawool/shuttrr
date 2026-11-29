"""Kandinsky ImageSR 2.0 in MLX: the baked Kandinsky 5 DiT and the FLUX VAE (encoder + decoder).

Ported from kandinsky-image-sr (`kandinsky_image_sr/baked_transformer.py`, MIT) and the Kandinsky 5 building blocks of
diffusers (`models/transformers/transformer_kandinsky.py`, Apache-2.0); see NOTICE.md. Parameter names are the
diffusers names, so a converted folder maps one to one.

The released bundle (kandinskylab/Kandinsky-ImageSR-2.0, `baked_visual_modulation: true`) is text free: the text
encoder, the time and pooled-text embedders and every cross-attention are gone, replaced by tables indexed by the
strength (`baked_timesteps`):

    time_embed_table           [n_t, 512]          fp32   (the time embedding at each baked strength)
    blocks.i.visual_modulation_table [n_t, 6*2560] bf16 (shift/scale/gate for self-attention and feed-forward)
    blocks.i.xattn_bias_table  [n_t, 2560]         fp32   (the zero-text cross-attention output, a constant)

Precision follows the reference under bf16 autocast: the residual stream is bf16; LayerNorm, the modulation affine,
the query/key RMSNorm, RoPE and the residual adds run in fp32 and are cast back; the linears and attention run in the
weights' dtype (bf16, or 8-bit quantized weights with bf16 activations).
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
from mlx import nn

PRECISION = mx.bfloat16

#: transformer/config.json of the released bundle
DIT_CONFIG = dict(in_visual_dim=16, out_visual_dim=16, time_dim=512, patch_size=(1, 2, 2), model_dim=2560,
                  ff_dim=10240, num_visual_blocks=50, axes_dims=(32, 48, 48), baked_latent_size=128,
                  n_timesteps=26)

#: torch.nn.RMSNorm(eps=None) on a float32 input uses torch.finfo(float32).eps
RMS_EPS = float(1.1920928955078125e-07)
LN_EPS = 1e-5


def _layer_norm32(x: mx.array) -> mx.array:
    return mx.fast.layer_norm(x.astype(mx.float32), None, None, LN_EPS)


# ---------------------------------------------------------------------------------------------------------------------
# RoPE (Kandinsky5RoPE3D, applied as 2x2 rotations of adjacent pairs)
# ---------------------------------------------------------------------------------------------------------------------

def _freqs(dim: int, max_period: float = 10000.0) -> mx.array:
    return mx.exp(-math.log(max_period) * mx.arange(dim, dtype=mx.float32) / dim)


def rope_tables(t: int, h: int, w: int, axes_dims=(32, 48, 48), scale=(1.0, 1.0, 1.0)) -> tuple[mx.array, mx.array]:
    """(cos, sin), each [t*h*w, head_dim/2] float32, in the token order t, h, w (fractal_flatten without block mask)."""
    parts = []
    for n, ad, sc, shape in ((t, axes_dims[0], scale[0], (t, 1, 1)), (h, axes_dims[1], scale[1], (1, h, 1)),
                             (w, axes_dims[2], scale[2], (1, 1, w))):
        args = mx.arange(n, dtype=mx.float32)[:, None] * _freqs(ad // 2)[None, :] / sc   # [n, ad/2]
        args = mx.broadcast_to(args.reshape(*shape, ad // 2), (t, h, w, ad // 2))
        parts.append(args)
    args = mx.concatenate(parts, axis=-1).reshape(t * h * w, -1)
    return mx.cos(args), mx.sin(args)


@mx.compile
def _modln(x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    return (_layer_norm32(x) * (scale + 1.0) + shift).astype(x.dtype)


@mx.compile
def _gate_add(x: mx.array, gate: mx.array, h: mx.array) -> mx.array:
    return (x.astype(mx.float32) + gate * h.astype(mx.float32)).astype(x.dtype)


@mx.compile
def _bias_add(x: mx.array, bias: mx.array) -> mx.array:
    return (x.astype(mx.float32) + bias).astype(x.dtype)


@mx.compile
def _norm_rope(y: mx.array, w: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """[B, L, H, D] projections -> RMSNorm (fp32) -> heads-first -> RoPE -> bf16, as one fused graph."""
    dt = y.dtype
    y = mx.fast.rms_norm(y.astype(mx.float32), w.astype(mx.float32), RMS_EPS).astype(dt)
    return apply_rope(mx.transpose(y, (0, 2, 1, 3)), cos, sin).astype(dt)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x [B, H, L, D] -> rotated in float32, cast to bf16 (the reference casts the rotated q/k to bfloat16)."""
    B, H, L, D = x.shape
    xf = x.astype(mx.float32).reshape(B, H, L, D // 2, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    out = mx.stack([cos * x0 - sin * x1, sin * x0 + cos * x1], axis=-1).reshape(B, H, L, D)
    return out.astype(mx.bfloat16)


# ---------------------------------------------------------------------------------------------------------------------
# DiT
# ---------------------------------------------------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self, dim: int, head_dim: int):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        self.to_query = nn.Linear(dim, dim, bias=True)
        self.to_key = nn.Linear(dim, dim, bias=True)
        self.to_value = nn.Linear(dim, dim, bias=True)
        self.query_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
        self.key_norm = nn.RMSNorm(head_dim, eps=RMS_EPS)
        self.out_layer = nn.Linear(dim, dim, bias=True)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        B, L, C = x.shape
        H, D = self.num_heads, self.head_dim
        dt = x.dtype

        q = _norm_rope(self.to_query(x).reshape(B, L, H, D), self.query_norm.weight, cos, sin)
        k = _norm_rope(self.to_key(x).reshape(B, L, H, D), self.key_norm.weight, cos, sin)
        v = mx.transpose(self.to_value(x).reshape(B, L, H, D), (0, 2, 1, 3))
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(D))
        return self.out_layer(mx.transpose(o, (0, 2, 1, 3)).reshape(B, L, C))


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(dim, ff_dim, bias=False)
        self.out_layer = nn.Linear(ff_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_layer(nn.gelu(self.in_layer(x)))


class Block(nn.Module):
    """KandinskyImageSRBakedBlock with baked visual modulation: modulation and the cross-attention are tables."""

    def __init__(self, dim: int, ff_dim: int, head_dim: int, n_timesteps: int):
        super().__init__()
        self.visual_modulation_table = mx.zeros((n_timesteps, 6 * dim), dtype=mx.bfloat16)
        self.xattn_bias_table = mx.zeros((n_timesteps, dim), dtype=mx.float32)
        self.self_attention = Attention(dim, head_dim)
        self.feed_forward = FeedForward(dim, ff_dim)

    def __call__(self, x: mx.array, t_index: int, cos: mx.array, sin: mx.array) -> mx.array:
        dt = x.dtype
        mod = self.visual_modulation_table[t_index].astype(mx.float32)        # [6*dim]
        shift, scale, gate, ff_shift, ff_scale, ff_gate = mx.split(mod, 6, axis=-1)
        h = self.self_attention(_modln(x, shift, scale), cos, sin)
        x = _gate_add(x, gate, h)
        x = _bias_add(x, self.xattn_bias_table[t_index])
        h = self.feed_forward(_modln(x, ff_shift, ff_scale))
        return _gate_add(x, ff_gate, h)


class Modulation(nn.Module):
    def __init__(self, time_dim: int, dim: int, n: int):
        super().__init__()
        self.out_layer = nn.Linear(time_dim, n * dim)

    def __call__(self, t: mx.array) -> mx.array:
        return self.out_layer(nn.silu(t))


class OutLayer(nn.Module):
    def __init__(self, dim: int, time_dim: int, visual_dim: int, patch_size):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.modulation = Modulation(time_dim, dim, 2)
        self.out_layer = nn.Linear(dim, math.prod(patch_size) * visual_dim, bias=True)


class VisualEmbeddings(nn.Module):
    def __init__(self, visual_dim: int, dim: int, patch_size):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, dim)


class Transformer(nn.Module):
    """KandinskyImageSRBakedTransformer3DModel (baked_visual_modulation). `blocks` may be left unbuilt
    (build_blocks=False) when the block stack is streamed from the SSD."""

    def __init__(self, in_visual_dim=16, out_visual_dim=16, time_dim=512, patch_size=(1, 2, 2), model_dim=2560,
                 ff_dim=10240, num_visual_blocks=50, axes_dims=(32, 48, 48), baked_latent_size=128, n_timesteps=26,
                 build_blocks: bool = True):
        super().__init__()
        self.cfg = dict(in_visual_dim=in_visual_dim, out_visual_dim=out_visual_dim, time_dim=time_dim,
                        patch_size=tuple(patch_size), model_dim=model_dim, ff_dim=ff_dim,
                        num_visual_blocks=num_visual_blocks, axes_dims=tuple(axes_dims),
                        baked_latent_size=baked_latent_size, n_timesteps=n_timesteps)
        self.time_embed_table = mx.zeros((n_timesteps, time_dim), dtype=mx.float32)
        self.visual_embeddings = VisualEmbeddings(in_visual_dim, model_dim, patch_size)
        head_dim = sum(axes_dims)
        self.visual_transformer_blocks = ([Block(model_dim, ff_dim, head_dim, n_timesteps)
                                           for _ in range(num_visual_blocks)] if build_blocks else [])
        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, patch_size)

    def new_block(self) -> Block:
        c = self.cfg
        return Block(c["model_dim"], c["ff_dim"], sum(c["axes_dims"]), c["n_timesteps"])

    # ---- pieces (the pipeline runs them so the block stack can stream)
    def embed(self, latent: mx.array) -> tuple[mx.array, tuple[int, int, int]]:
        """latent [B, h, w, C] (channels last, one frame) -> tokens [B, L, dim] bf16 and the token grid."""
        pt, ph, pw = self.cfg["patch_size"]
        B, H, W, C = latent.shape
        x = latent.reshape(B, 1, 1, H // ph, ph, W // pw, pw, C)
        x = mx.transpose(x, (0, 1, 3, 5, 2, 4, 6, 7)).reshape(B, (H // ph) * (W // pw), pt * ph * pw * C)
        w = self.visual_embeddings.in_layer
        x = w(x.astype(_param_dtype(w)))
        return x.astype(_act_dtype(w)), (1, H // ph, W // pw)

    def rope(self, grid: tuple[int, int, int]) -> tuple[mx.array, mx.array]:
        return rope_tables(*grid, axes_dims=self.cfg["axes_dims"])

    def head(self, x: mx.array, t_index: int, grid: tuple[int, int, int]) -> mx.array:
        """tokens [B, L, dim] -> velocity [B, h, w, C] float32 (channels last)."""
        pt, ph, pw = self.cfg["patch_size"]
        C = self.cfg["out_visual_dim"]
        t_emb = self.time_embed_table[t_index][None]                     # [1, time_dim] fp32
        mod = self.out_layer.modulation
        m = mod.out_layer(nn.silu(t_emb).astype(_param_dtype(mod.out_layer))).astype(mx.float32)
        shift, scale = mx.split(m, 2, axis=-1)
        h = (_layer_norm32(x) * (scale[:, None] + 1.0) + shift[:, None]).astype(x.dtype)
        o = self.out_layer.out_layer
        y = o(h.astype(_param_dtype(o))).astype(mx.float32)               # [B, L, C*pt*ph*pw]
        B = y.shape[0]
        _, gh, gw = grid
        y = y.reshape(B, gh, gw, C, ph, pw)                               # out order (C, pt, ph, pw); pt == 1
        y = mx.transpose(y, (0, 1, 4, 2, 5, 3)).reshape(B, gh * ph, gw * pw, C)
        return y

    def __call__(self, latent: mx.array, t_index: int) -> mx.array:
        x, grid = self.embed(latent)
        cos, sin = self.rope(grid)
        for blk in self.visual_transformer_blocks:
            x = blk(x, t_index, cos, sin)
        return self.head(x, t_index, grid)


def _act_dtype(linear) -> mx.Dtype:
    """The residual stream's dtype: bf16, or float32 when the model was cast to float32 (parity tests)."""
    d = _param_dtype(linear)
    return mx.float32 if d == mx.float32 else PRECISION


def _param_dtype(linear) -> mx.Dtype:
    """The activation dtype a linear takes: its weight dtype, or bf16 for a quantized linear."""
    if isinstance(linear, nn.QuantizedLinear):
        return linear.scales.dtype
    return linear.weight.dtype


# ---------------------------------------------------------------------------------------------------------------------
# FLUX VAE encoder (diffusers AutoencoderKL, no quant_conv) — NHWC; the decoder is the Z-Image one
# ---------------------------------------------------------------------------------------------------------------------

#: output rows per conv call in the encoder at full resolution: MLX lowers a 3x3 conv to an implicit GEMM whose
#: unfolded input (H x W x 9 x C) is the encoder's largest buffer (2.4 GB for 1024^2 x 128 ch bf16)
CONV_ROWS = 128


#: "conv" = mx.conv2d (default). "taps" = a 3x3 conv as nine matmuls summed in float32. Measured on the M5 Max
#: (1024^2 tile): bf16 encode error vs a float32 CPU encode 0.19 (conv, 0.55 s) vs 0.17 (taps, 1.58 s); float16
#: 0.033 (3.35 s); float32 (TF32 on the GPU) 0.010 (13.9 s). The error is bf16 itself, as in the reference's own
#: bf16 pipeline, not the conv kernel, so the fast kernel stays the default.
CONV_MODE = "conv"


def _conv_taps(xs: mx.array, w: mx.array, b, stride: int) -> mx.array:
    """xs [B, Hin, Win, C] (already padded), w [O, 3, 3, C] -> [B, Ho, Wo, O]: sum of 9 matmuls in float32."""
    B, Hin, Win, C = xs.shape
    Ho, Wo = (Hin - 3) // stride + 1, (Win - 3) // stride + 1
    acc = None
    for i in range(3):
        for j in range(3):
            tap = xs[:, i:i + stride * (Ho - 1) + 1:stride, j:j + stride * (Wo - 1) + 1:stride, :]
            y = mx.matmul(tap.reshape(-1, C), w[:, i, j, :].T).astype(mx.float32)
            acc = y if acc is None else acc + y
    if b is not None:
        acc = acc + b.astype(mx.float32)
    return acc.reshape(B, Ho, Wo, -1).astype(xs.dtype)


def _conv(xs, w, b, stride):
    if CONV_MODE == "taps" and xs.dtype != mx.float32:
        return _conv_taps(xs, w, b, stride)
    y = mx.conv2d(xs, w, stride=stride)
    return y + b if b is not None else y


def conv_rows(conv: nn.Conv2d, x: mx.array, rows: int = CONV_ROWS) -> mx.array:
    """A 3x3 nn.Conv2d (stride 1 pad 1, or stride 2 on an input already padded bottom/right) run over strips of
    output rows with their halo input rows, each strip evaluated before the next; the same per-pixel sums."""
    B, H, W, C = x.shape
    w, b = conv.weight, getattr(conv, "bias", None)
    stride = conv.stride[0] if isinstance(conv.stride, tuple) else conv.stride
    if stride == 1:
        out_h = H
        parts = []
        for r0 in range(0, out_h, rows):
            r1 = min(r0 + rows, out_h)
            a, z = max(r0 - 1, 0), min(r1 + 1, H)
            xs = mx.pad(x[:, a:z], ((0, 0), (1 if r0 == 0 else 0, 1 if r1 == H else 0), (1, 1), (0, 0)))
            y = _conv(xs, w, b, 1)
            mx.eval(y)
            parts.append(y)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    out_h = (H - 3) // 2 + 1
    parts = []
    for o0 in range(0, out_h, rows):
        o1 = min(o0 + rows, out_h)
        y = _conv(x[:, 2 * o0:2 * (o1 - 1) + 3], w, b, 2)
        mx.eval(y)
        parts.append(y)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, dims=c, eps=1e-6, affine=True, pytorch_compatible=True)


class EncResnet(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = _gn(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = _gn(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def __call__(self, x: mx.array) -> mx.array:
        dt = x.dtype
        h = nn.silu(self.norm1(x.astype(mx.float32))).astype(dt)
        mx.eval(h)
        h = conv_rows(self.conv1, h)
        h = nn.silu(self.norm2(h.astype(mx.float32))).astype(dt)
        mx.eval(h)
        h = conv_rows(self.conv2, h)
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class EncDown(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=0)

    def __call__(self, x: mx.array) -> mx.array:
        return conv_rows(self.conv, mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)]))


class EncBlock(nn.Module):
    def __init__(self, cin: int, cout: int, down: bool):
        super().__init__()
        self.resnets = [EncResnet(cin, cout), EncResnet(cout, cout)]
        self.downsamplers = [EncDown(cout)] if down else None


class EncAttention(nn.Module):
    def __init__(self, c: int = 512):
        super().__init__()
        self.group_norm = _gn(c)
        self.to_q = nn.Linear(c, c)
        self.to_k = nn.Linear(c, c)
        self.to_v = nn.Linear(c, c)
        self.to_out = [nn.Linear(c, c)]

    def __call__(self, x: mx.array) -> mx.array:
        B, H, W, C = x.shape
        dt = x.dtype
        h = self.group_norm(x.astype(mx.float32)).astype(dt).reshape(B, 1, H * W, C)
        q, k, v = self.to_q(h), self.to_k(h), self.to_v(h)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(C))
        return x + self.to_out[0](o).reshape(B, H, W, C)


class EncMid(nn.Module):
    def __init__(self, c: int = 512):
        super().__init__()
        self.resnets = [EncResnet(c, c), EncResnet(c, c)]
        self.attentions = [EncAttention(c)]


class Encoder(nn.Module):
    def __init__(self, chans=(128, 256, 512, 512), z: int = 16):
        super().__init__()
        self.conv_in = nn.Conv2d(3, chans[0], 3, padding=1)
        blocks, cin = [], chans[0]
        for i, c in enumerate(chans):
            blocks.append(EncBlock(cin, c, down=i < len(chans) - 1))
            cin = c
        self.down_blocks = blocks
        self.mid_block = EncMid(chans[-1])
        self.conv_norm_out = _gn(chans[-1])
        self.conv_out = nn.Conv2d(chans[-1], 2 * z, 3, padding=1)

    def mean(self, x: mx.array, evaluate: bool = True) -> mx.array:
        """x [B, H, W, 3] in [-1, 1] -> the posterior mean [B, H/8, W/8, 16] (diffusers latent_dist.mode()). With
        `evaluate` each block is evaluated before the next starts, so MLX frees its temporaries."""
        ev = mx.eval if evaluate else (lambda *a: None)
        h = conv_rows(self.conv_in, x)
        ev(h)
        for blk in self.down_blocks:
            for r in blk.resnets:
                h = r(h)
                ev(h)
            for d in blk.downsamplers or []:
                h = d(h)
                ev(h)
        h = self.mid_block.resnets[0](h)
        ev(h)
        h = self.mid_block.attentions[0](h)
        ev(h)
        h = self.mid_block.resnets[1](h)
        ev(h)
        h = nn.silu(self.conv_norm_out(h.astype(mx.float32))).astype(h.dtype)
        h = conv_rows(self.conv_out, h)
        return h[..., : h.shape[-1] // 2]


class VAE(nn.Module):
    """FLUX.1 AutoencoderKL: `encoder` here, `decoder` = shutter.families.zimage.model.Decoder (mflux layout)."""

    scaling_factor: float = 0.3611
    shift_factor: float = 0.1159
    spatial_scale = 8
    latent_channels = 16

    def __init__(self, with_encoder: bool = True, with_decoder: bool = True):
        super().__init__()
        from shutter.families.zimage.model import Decoder
        if with_encoder:
            self.encoder = Encoder()
        if with_decoder:
            self.decoder = Decoder()
