"""Qwen-Image-Edit-2511 in MLX: the MMDiT (60 double-stream blocks), the Qwen2.5-VL-7B prompt / picture reader and the
pieces around them.

Module and parameter names are the official diffusers / transformers names (Shuttrr layout = those names, with 8-bit or
4-bit MLX affine quantization of the transformer's Linear layers stored as (weight, scales, biases)), so a build is the
official checkpoint quantized in place and LoRAs written for diffusers / ComfyUI apply by name. The arithmetic follows
diffusers 0.43 `transformer_qwenimage.py` and transformers 5.x `modeling_qwen2_5_vl.py` (dtypes, casts and the order of
operations); the MLX structure was first written from mflux 0.24's Qwen code (MIT, see NOTICE.md).

Precision: activations in bfloat16 (the released dtype), RoPE and norms' statistics in float32 as upstream does.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DTYPE = mx.bfloat16
#: prompt / picture reader arithmetic: "mflux" (mflux 0.24, the reference for mflux-saved builds: norms times the weight
#: in float32, text RoPE in float32, the patch embedding as a Conv3d) or "hf" (transformers 5.x: cast back before the
#: weight, text RoPE in the activation dtype, patch embedding as one matmul). Differences are at bf16 rounding level per
#: layer; set per process (shutter.families.qwenimage.model.NUMERICS = "hf").
NUMERICS = "mflux"

#: transformer/config.json of Qwen/Qwen-Image-Edit-2511
DIT_CONFIG: dict[str, Any] = {"in_channels": 64, "out_channels": 16, "num_layers": 60, "attention_head_dim": 128,
                              "num_attention_heads": 24, "joint_attention_dim": 3584, "patch_size": 2,
                              "axes_dims_rope": [16, 56, 56], "zero_cond_t": True}
#: text_encoder/config.json (the language model part)
TE_CONFIG: dict[str, Any] = {"vocab_size": 152064, "hidden_size": 3584, "num_hidden_layers": 28,
                             "num_attention_heads": 28, "num_key_value_heads": 4, "intermediate_size": 18944,
                             "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "mrope_section": [16, 24, 24]}
#: text_encoder/config.json vision_config
VISION_CONFIG: dict[str, Any] = {"depth": 32, "hidden_size": 1280, "intermediate_size": 3420, "num_heads": 16,
                                 "out_hidden_size": 3584, "patch_size": 14, "spatial_merge_size": 2,
                                 "temporal_patch_size": 2, "window_size": 112, "fullatt_block_indexes": [7, 15, 23, 31],
                                 "in_channels": 3}
IMAGE_TOKEN_ID = 151655


# ============================================================================ MMDiT


def timestep_proj(t: mx.array, dim: int = 256) -> mx.array:
    """diffusers Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0, scale=1000) in float32."""
    half = dim // 2
    exponent = -math.log(10000) * mx.arange(0, half, dtype=mx.float32) / half
    emb = t.astype(mx.float32)[:, None] * mx.exp(exponent)[None, :]
    emb = 1000.0 * emb
    emb = mx.concatenate([mx.sin(emb), mx.cos(emb)], axis=-1)
    return mx.concatenate([emb[:, half:], emb[:, :half]], axis=-1)


class TimestepEmbedder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(256, dim)
        self.linear_2 = nn.Linear(dim, dim)

    def __call__(self, x):
        return self.linear_2(nn.silu(self.linear_1(x)))


class TimeTextEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.timestep_embedder = TimestepEmbedder(dim)

    def __call__(self, timestep: mx.array, dtype=DTYPE) -> mx.array:
        return self.timestep_embedder(timestep_proj(timestep).astype(dtype))


class _NoParams(nn.Module):
    """A slot with no weights (SiLU in `img_mod.0`, Dropout in `net.1`), so the indices match diffusers'."""

    def __call__(self, x):
        return x


class GELUProj(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out)

    def __call__(self, x):
        return nn.gelu_approx(self.proj(x))


class FeedForward(nn.Module):
    """diffusers FeedForward(dim, dim_out=dim, activation_fn="gelu-approximate"): net.0.proj, net.2."""

    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = [GELUProj(dim, dim * mult), _NoParams(), nn.Linear(dim * mult, dim)]

    def __call__(self, x):
        return self.net[2](self.net[0](x))


def rope_apply(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """diffusers apply_rotary_emb_qwen(use_real=False): x [B, S, H, D] as (real, imag) pairs times cos + i sin
    ([S, D/2], float32), in float32, back to x's dtype."""
    xf = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
    xr, xi = xf[..., 0], xf[..., 1]
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    out = mx.stack([xr * c - xi * s, xr * s + xi * c], axis=-1)
    return out.reshape(x.shape).astype(x.dtype)


class Attention(nn.Module):
    """diffusers Attention + QwenDoubleStreamAttnProcessor2_0: joint text + image attention."""

    def __init__(self, dim: int, heads: int, head_dim: int):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.add_q_proj = nn.Linear(dim, dim)
        self.add_k_proj = nn.Linear(dim, dim)
        self.add_v_proj = nn.Linear(dim, dim)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_added_q = nn.RMSNorm(head_dim, eps=1e-6)
        self.norm_added_k = nn.RMSNorm(head_dim, eps=1e-6)
        self.to_out = [nn.Linear(dim, dim)]
        self.to_add_out = nn.Linear(dim, dim)

    def __call__(self, img, txt, rope, mask=None):
        b, si, _ = img.shape
        st = txt.shape[1]
        h, d = self.heads, self.head_dim
        iq = self.norm_q(self.to_q(img).reshape(b, si, h, d))
        ik = self.norm_k(self.to_k(img).reshape(b, si, h, d))
        iv = self.to_v(img).reshape(b, si, h, d)
        tq = self.norm_added_q(self.add_q_proj(txt).reshape(b, st, h, d))
        tk = self.norm_added_k(self.add_k_proj(txt).reshape(b, st, h, d))
        tv = self.add_v_proj(txt).reshape(b, st, h, d)
        (icos, isin), (tcos, tsin) = rope
        iq, ik = rope_apply(iq, icos, isin), rope_apply(ik, icos, isin)
        tq, tk = rope_apply(tq, tcos, tsin), rope_apply(tk, tcos, tsin)
        q = mx.concatenate([tq, iq], axis=1).transpose(0, 2, 1, 3)
        k = mx.concatenate([tk, ik], axis=1).transpose(0, 2, 1, 3)
        v = mx.concatenate([tv, iv], axis=1).transpose(0, 2, 1, 3)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(d), mask=mask)
        o = o.transpose(0, 2, 1, 3).reshape(b, st + si, h * d).astype(q.dtype)
        return self.to_out[0](o[:, st:]), self.to_add_out(o[:, :st])


def _layer_norm(x):
    return mx.fast.layer_norm(x, None, None, 1e-6)


def _split3(p):
    return mx.split(p, 3, axis=-1)


class TransformerBlock(nn.Module):
    """diffusers QwenImageTransformerBlock (with zero_cond_t: reference-picture tokens take the modulation of
    timestep 0, the noisy picture the current timestep's)."""

    def __init__(self, dim: int, heads: int, head_dim: int):
        super().__init__()
        self.img_mod = [_NoParams(), nn.Linear(dim, 6 * dim)]
        self.attn = Attention(dim, heads, head_dim)
        self.img_mlp = FeedForward(dim)
        self.txt_mod = [_NoParams(), nn.Linear(dim, 6 * dim)]
        self.txt_mlp = FeedForward(dim)

    @staticmethod
    def _mod(x, params, cond_tok=None):
        """x * (1 + scale) + shift, gate. params [n, 3*dim]: n == 2 (zero_cond_t) picks row 1 for cond tokens."""
        shift, scale, gate = (p[:, None, :] for p in _split3(params))
        if cond_tok is not None and params.shape[0] == 2:
            shift = mx.where(cond_tok, shift[1:2], shift[0:1])
            scale = mx.where(cond_tok, scale[1:2], scale[0:1])
            gate = mx.where(cond_tok, gate[1:2], gate[0:1])
        return x * (1 + scale) + shift, gate

    def __call__(self, img, txt, temb, rope, cond_tok=None, mask=None):
        # one row at a time (mflux does; a 2-row quantized matmul takes another kernel and rounds differently)
        img_p = mx.concatenate([self.img_mod[1](nn.silu(temb[i:i + 1])) for i in range(temb.shape[0])])
        txt_p = self.txt_mod[1](nn.silu(temb[:1]))           # zero_cond_t: the text keeps the real timestep
        img_m1, img_m2 = mx.split(img_p, 2, axis=-1)
        txt_m1, txt_m2 = mx.split(txt_p, 2, axis=-1)
        im, ig1 = self._mod(_layer_norm(img), img_m1, cond_tok)
        tm, tg1 = self._mod(_layer_norm(txt), txt_m1)
        ia, ta = self.attn(im, tm, rope, mask)
        img = img + ig1 * ia
        txt = txt + tg1 * ta
        im2, ig2 = self._mod(_layer_norm(img), img_m2, cond_tok)
        img = img + ig2 * self.img_mlp(im2)
        tm2, tg2 = self._mod(_layer_norm(txt), txt_m2)
        txt = txt + tg2 * self.txt_mlp(tm2)
        return img, txt


class RMSNormD(nn.Module):
    """diffusers RMSNorm (= mflux QwenTransformerRMSNorm): float32 variance, the input times rsqrt, cast to the
    weight's dtype when that is half precision, times the weight, back to the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        dt = x.dtype
        var = mx.power(x.astype(mx.float32), 2).mean(axis=-1, keepdims=True)
        h = x * mx.rsqrt(var + self.eps)
        if self.weight.dtype in (mx.bfloat16, mx.float16):
            h = h.astype(self.weight.dtype)
        h = h * self.weight
        return h.astype(dt) if h.dtype != dt else h


class AdaNormOut(nn.Module):
    """diffusers AdaLayerNormContinuous(dim, dim, elementwise_affine=False, eps=1e-6): scale first, then shift."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, 2 * dim)

    def __call__(self, x, temb):
        # diffusers casts to x's dtype; mflux to the model precision (bf16) whatever x is
        emb = self.linear(nn.silu(temb).astype(DTYPE if NUMERICS == "mflux" else x.dtype))
        scale, shift = mx.split(emb, 2, axis=-1)
        return _layer_norm(x) * (1 + scale)[:, None, :] + shift[:, None, :]


class QwenImageTransformer(nn.Module):
    """The MMDiT. `build_blocks=False` builds only the always-loaded part (embedders, norm_out, proj_out) for the
    streamed memory steps: the 60 blocks then come from `blocks=` (a callable running the stack)."""

    def __init__(self, build_blocks: bool = True, **cfg):
        super().__init__()
        c = {**DIT_CONFIG, **cfg}
        self.cfg = c
        dim = c["num_attention_heads"] * c["attention_head_dim"]
        self.dim = dim
        self.img_in = nn.Linear(c["in_channels"], dim)
        self.txt_norm = RMSNormD(c["joint_attention_dim"], eps=1e-6)
        self.txt_in = nn.Linear(c["joint_attention_dim"], dim)
        self.time_text_embed = TimeTextEmbed(dim)
        if build_blocks:
            self.transformer_blocks = [TransformerBlock(dim, c["num_attention_heads"], c["attention_head_dim"])
                                       for _ in range(c["num_layers"])]
        self.norm_out = AdaNormOut(dim)
        self.proj_out = nn.Linear(dim, c["patch_size"] ** 2 * c["out_channels"])

    def prepare(self, hidden, txt, timestep, n_target: int):
        """(img, txt, temb, cond_tok): everything before block 0. timestep: [1] (the sigma, already rounded to bf16 as
        diffusers' pipeline does)."""
        img = self.img_in(hidden)
        txt = self.txt_in(self.txt_norm(txt))
        t = timestep.astype(img.dtype)
        cond_tok = None
        temb = self.time_text_embed(t, img.dtype)
        if self.cfg["zero_cond_t"] and hidden.shape[1] > n_target:
            # the reference pictures' embedding of timestep 0, computed on its own row (a 2-row quantized matmul
            # rounds differently; mflux embeds the two separately)
            temb = mx.concatenate([temb, self.time_text_embed(mx.zeros_like(t), img.dtype)])
            cond_tok = (mx.arange(hidden.shape[1]) >= n_target)[None, :, None]
        return img, txt, temb, cond_tok

    def finish(self, img, temb):
        return self.proj_out(self.norm_out(img, temb[:1]))

    def __call__(self, hidden, txt, timestep, rope, n_target: int, blocks=None, mask=None):
        img, txt, temb, cond_tok = self.prepare(hidden, txt, timestep, n_target)
        if blocks is not None:
            img = blocks(img, txt, temb, rope, cond_tok, mask)
        else:
            for blk in self.transformer_blocks:
                img, txt = blk(img, txt, temb, rope, cond_tok, mask)
        return self.finish(img, temb)


# ---- RoPE for the MMDiT (diffusers QwenEmbedRope, scale_rope=True)


def _inv_freq(dim: int, theta: float = 10000.0) -> np.ndarray:
    return (1.0 / np.power(np.float32(theta), np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))).astype(
        np.float32)


def _angles(pos: np.ndarray, dim: int) -> np.ndarray:
    return pos.astype(np.float32)[:, None] * _inv_freq(dim)[None, :]


def dit_rope(img_shapes: Sequence[tuple[int, int, int]], txt_len: int, axes: Sequence[int] = (16, 56, 56)):
    """((img_cos, img_sin), (txt_cos, txt_sin)), each [S, 64] float32. img_shapes: (frames, h, w) per picture in
    token units, the target first: picture i uses frame index i; height / width positions are centred
    (-(h - h//2) .. h//2 - 1); the text starts after the largest centred extent."""
    parts = []
    max_idx = 0
    for idx, (f, h, w) in enumerate(img_shapes):
        fr = _angles(np.arange(idx, idx + f), axes[0])
        hp = np.concatenate([np.arange(-(h - h // 2), 0), np.arange(0, h // 2)])
        wp = np.concatenate([np.arange(-(w - w // 2), 0), np.arange(0, w // 2)])
        ha, wa = _angles(hp, axes[1]), _angles(wp, axes[2])
        a = np.concatenate([np.broadcast_to(fr[:, None, None, :], (f, h, w, fr.shape[-1])),
                            np.broadcast_to(ha[None, :, None, :], (f, h, w, ha.shape[-1])),
                            np.broadcast_to(wa[None, None, :, :], (f, h, w, wa.shape[-1]))], axis=-1)
        parts.append(a.reshape(f * h * w, -1))
        max_idx = max(max_idx, h // 2, w // 2)
    img = np.concatenate(parts, axis=0)
    tpos = np.arange(max_idx, max_idx + txt_len)
    txt = np.concatenate([_angles(tpos, axes[0]), _angles(tpos, axes[1]), _angles(tpos, axes[2])], axis=-1)
    f = lambda a: (mx.array(np.cos(a)), mx.array(np.sin(a)))
    return f(img), f(txt)


# ============================================================================ Qwen2.5-VL prompt / picture reader


class RMSNormHF(nn.Module):
    """transformers Qwen2RMSNorm: float32 statistics, cast back to the input dtype, then times the weight.
    `fast`: mx.fast.rms_norm in "mflux" numerics (mflux's vision tower uses nn.RMSNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6, fast: bool = False):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps
        self.fast = fast

    def __call__(self, x):
        if self.fast and NUMERICS == "mflux":
            return mx.fast.rms_norm(x, self.weight, self.eps)
        dt = x.dtype
        xf = x.astype(mx.float32)
        xf = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        if NUMERICS == "mflux":
            return (self.weight.astype(mx.float32) * xf).astype(dt)
        return self.weight * xf.astype(dt)


class MLPHF(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=bias)
        self.up_proj = nn.Linear(dim, hidden, bias=bias)
        self.down_proj = nn.Linear(hidden, dim, bias=bias)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class TextAttention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, mrope_section: Sequence[int]):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, dim // heads
        self.mrope_section = list(mrope_section)
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(heads * self.head_dim, dim, bias=False)

    def __call__(self, x, cos, sin, mask):
        b, s, _ = x.shape
        q = self.q_proj(x).reshape(b, s, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        if NUMERICS == "mflux":      # in float32, back to the activation dtype
            dt = q.dtype
            c32, s32 = cos.astype(mx.float32), sin.astype(mx.float32)
            qf, kf = q.astype(mx.float32), k.astype(mx.float32)
            q = (qf * c32 + _rotate_half(qf) * s32).astype(dt)
            k = (kf * c32 + _rotate_half(kf) * s32).astype(dt)
        else:                        # transformers: cos / sin in x's dtype, applied in that dtype
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        if NUMERICS == "mflux" and self.kv_heads != self.heads:      # mflux repeats K/V heads before attention
            n = self.heads // self.kv_heads
            k = mx.broadcast_to(k[:, :, None], (b, self.kv_heads, n, s, self.head_dim)).reshape(
                b, self.heads, s, self.head_dim)
            v = mx.broadcast_to(v[:, :, None], (b, self.kv_heads, n, s, self.head_dim)).reshape(
                b, self.heads, s, self.head_dim)
        if mask is not None:
            mask = mask.astype(q.dtype)
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.head_dim), mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, s, -1))


class TextLayer(nn.Module):
    """transformers Qwen2_5_VLDecoderLayer (names under model.layers.N)."""

    def __init__(self, hidden_size, num_attention_heads, num_key_value_heads, intermediate_size, rms_norm_eps,
                 mrope_section, **_):
        super().__init__()
        self.input_layernorm = RMSNormHF(hidden_size, rms_norm_eps)
        self.self_attn = TextAttention(hidden_size, num_attention_heads, num_key_value_heads, mrope_section)
        self.post_attention_layernorm = RMSNormHF(hidden_size, rms_norm_eps)
        self.mlp = MLPHF(hidden_size, intermediate_size, bias=False)

    def __call__(self, x, cos, sin, mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask)
        return x + self.mlp(self.post_attention_layernorm(x))


def mrope_cos_sin(position_ids: np.ndarray, head_dim: int, theta: float, mrope_section: Sequence[int], dtype=DTYPE):
    """transformers Qwen2_5_VLRotaryEmbedding + the mrope section split: position_ids [3, S] -> cos, sin
    [1, 1, S, head_dim] in `dtype`."""
    inv = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
    p = mx.array(np.ascontiguousarray(position_ids).astype(np.float32))              # [3, S]
    if NUMERICS == "mflux":
        # mflux QwenRotaryEmbedding: a K=1 matmul (the GPU matmul rounds the angles differently from a multiply)
        freqs = mx.transpose(mx.matmul(mx.broadcast_to(inv[None, None, :, None], (3, 1, inv.shape[0], 1)),
                                       p[:, None, None, :]), (0, 1, 3, 2))[:, 0]
    else:
        freqs = p[:, :, None] * inv[None, None, :]
    emb = mx.concatenate([freqs, freqs], axis=-1)                                     # [3, S, D]
    cos, sin = mx.cos(emb).astype(dtype), mx.sin(emb).astype(dtype)
    sec = [s for s in mrope_section] * 2
    cs, ss, start = [], [], 0
    for i, n in enumerate(sec):
        cs.append(cos[i % 3, :, start:start + n])
        ss.append(sin[i % 3, :, start:start + n])
        start += n
    return mx.concatenate(cs, axis=-1)[None, None], mx.concatenate(ss, axis=-1)[None, None]


def causal_mask(s: int, dtype=DTYPE) -> mx.array:
    m = np.triu(np.full((s, s), -np.inf, dtype=np.float32), k=1)
    return mx.array(m).astype(dtype)[None, None]


class VisionAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def __call__(self, x, cos, sin, cu: Sequence[int]):
        s = x.shape[0]
        qkv = self.qkv(x).reshape(s, 3, self.heads, self.head_dim).transpose(1, 0, 2, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]                     # [S, H, D]
        dt = q.dtype
        c, sn = cos[:, None, :], sin[:, None, :]             # float32 [S, 1, D]
        qf, kf = q.astype(mx.float32), k.astype(mx.float32)
        q = (qf * c + _rotate_half(qf) * sn).astype(dt)
        k = (kf * c + _rotate_half(kf) * sn).astype(dt)
        q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))     # [1, H, S, D]
        scale = 1.0 / math.sqrt(self.head_dim)
        outs = []
        for a, b in zip(cu[:-1], cu[1:]):
            if b > a:
                outs.append(mx.fast.scaled_dot_product_attention(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b],
                                                                 scale=scale))
        o = mx.concatenate(outs, axis=2) if len(outs) > 1 else outs[0]
        return self.proj(o[0].transpose(1, 0, 2).reshape(s, -1))


class VisionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, hidden: int):
        super().__init__()
        self.norm1 = RMSNormHF(dim, fast=True)
        self.norm2 = RMSNormHF(dim, fast=True)
        self.attn = VisionAttention(dim, heads)
        self.mlp = MLPHF(dim, hidden, bias=True)

    def __call__(self, x, cos, sin, cu):
        x = x + self.attn(self.norm1(x), cos, sin, cu)
        return x + self.mlp(self.norm2(x))


class PatchMerger(nn.Module):
    def __init__(self, dim: int, out: int, merge: int):
        super().__init__()
        self.hidden = dim * merge * merge
        self.ln_q = RMSNormHF(dim, fast=True)
        self.mlp = [nn.Linear(self.hidden, self.hidden), _NoParams(), nn.Linear(self.hidden, out)]

    def __call__(self, x):
        x = self.ln_q(x).reshape(-1, self.hidden)
        return self.mlp[2](nn.gelu(self.mlp[0](x)))


class PatchEmbed(nn.Module):
    """Conv3d(3, 1280, kernel = stride = (2, 14, 14), no bias) on one patch = a matmul with the flattened kernel."""

    def __init__(self, in_ch: int, t: int, p: int, dim: int):
        super().__init__()
        self.proj = nn.Module()
        self.proj.weight = mx.zeros((dim, in_ch, t, p, p))

    def __call__(self, x):
        w = self.proj.weight                          # (O, C, T, P, P), transformers layout
        if NUMERICS == "mflux":
            o, c, t, p, _ = w.shape
            xi = x.reshape(-1, c, t, p, p).transpose(0, 2, 3, 4, 1)      # mflux: float32 pixels, bf16 kernel
            return mx.conv3d(xi, w.transpose(0, 2, 3, 4, 1), stride=(t, p, p)).reshape(-1, o)
        return x.astype(w.dtype) @ w.reshape(w.shape[0], -1).T


class VisionTower(nn.Module):
    """transformers Qwen2_5_VisionTransformerPretrainedModel (names under visual.)."""

    def __init__(self, **cfg):
        super().__init__()
        c = {**VISION_CONFIG, **cfg}
        self.c = c
        self.patch_embed = PatchEmbed(c["in_channels"], c["temporal_patch_size"], c["patch_size"], c["hidden_size"])
        self.blocks = [VisionBlock(c["hidden_size"], c["num_heads"], c["intermediate_size"]) for _ in range(c["depth"])]
        self.merger = PatchMerger(c["hidden_size"], c["out_hidden_size"], c["spatial_merge_size"])

    # -- index helpers (numpy, as transformers does them on the host)
    def _rot_pos(self, grid) -> mx.array:
        m = self.c["spatial_merge_size"]
        out = []
        for t, h, w in grid:
            hp = np.repeat(np.arange(h)[:, None], w, 1).reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
            wp = np.repeat(np.arange(w)[None, :], h, 0).reshape(h // m, m, w // m, m).transpose(0, 2, 1, 3).reshape(-1)
            out.append(np.tile(np.stack([hp, wp], -1), (t, 1)))
        pos = np.concatenate(out, 0)
        hd = self.c["hidden_size"] // self.c["num_heads"]
        dim = hd // 2
        inv = 1.0 / (10000.0 ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
        full = mx.outer(mx.arange(int(max(max(h, w) for _, h, w in grid)), dtype=mx.float32), inv)
        p = mx.array(pos.astype(np.int32))
        return mx.stack([full[p[:, 0]], full[p[:, 1]]], axis=1).reshape(pos.shape[0], -1)   # [S, hd/2]

    def _window_index(self, grid):
        m = self.c["spatial_merge_size"]
        win = self.c["window_size"] // m // self.c["patch_size"]
        unit = m * m
        index, cu, base = [], [0], 0
        for t, h, w in grid:
            lh, lw = h // m, w // m
            idx = np.arange(t * lh * lw).reshape(t, lh, lw)
            ph, pw = win - lh % win, win - lw % win
            nh, nw = (lh + ph) // win, (lw + pw) // win
            pad = np.pad(idx, ((0, 0), (0, ph), (0, pw)), constant_values=-100)
            pad = pad.reshape(t, nh, win, nw, win).transpose(0, 1, 3, 2, 4).reshape(t, nh * nw, win, win)
            seqlens = (pad != -100).sum(axis=(2, 3)).reshape(-1)
            flat = pad.reshape(-1)
            index.append(flat[flat != -100] + base)
            cu.extend((np.cumsum(seqlens) * unit + cu[-1]).tolist())
            base += t * lh * lw
        cu_u = [cu[0]]
        for v in cu[1:]:
            if v != cu_u[-1]:
                cu_u.append(int(v))
        return np.concatenate(index), cu_u

    def __call__(self, pixel_values: mx.array, grid: Sequence[tuple[int, int, int]], dtype=DTYPE) -> mx.array:
        x = self.patch_embed(pixel_values.astype(dtype))
        rot = self._rot_pos(grid)
        widx, cu_win = self._window_index(grid)
        unit = self.c["spatial_merge_size"] ** 2
        s = x.shape[0]
        wi = mx.array(widx.astype(np.int32))
        x = x.reshape(s // unit, unit, -1)[wi].reshape(s, -1)
        rot = rot.reshape(s // unit, unit, -1)[wi].reshape(s, -1)
        emb = mx.concatenate([rot, rot], -1)
        cos, sin = mx.cos(emb), mx.sin(emb)
        cu_full = [0]
        for t, h, w in grid:
            for _ in range(t):
                cu_full.append(cu_full[-1] + h * w)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, cu_full if i in self.c["fullatt_block_indexes"] else cu_win)
        x = self.merger(x)
        rev = mx.array(np.argsort(widx).astype(np.int32))
        return x[rev]


def rope_index(input_ids: Sequence[int], grids: Sequence[tuple[int, int, int]], merge: int = 2) -> np.ndarray:
    """transformers Qwen2_5_VLModel.get_rope_index for pictures (no video): [3, S] positions. Text tokens count up on
    all three axes; a picture's tokens take (0, row, column) offset by where the text left off."""
    ids = list(input_ids)
    out = []
    st = 0
    start = 0
    gi = 0
    while True:
        try:
            ed = ids.index(IMAGE_TOKEN_ID, st)
        except ValueError:
            break
        t, h, w = grids[gi]
        gi += 1
        lh, lw = h // merge, w // merge
        tl = ed - st
        out.append(np.broadcast_to(np.arange(tl) + start, (3, tl)))
        ti = np.zeros(t * lh * lw, dtype=np.int64)
        hi = np.broadcast_to(np.arange(lh)[None, :, None], (t, lh, lw)).reshape(-1)
        wi = np.broadcast_to(np.arange(lw)[None, None, :], (t, lh, lw)).reshape(-1)
        out.append(np.stack([ti, hi, wi]) + tl + start)
        start = int(out[-1].max()) + 1
        st = ed + t * lh * lw
    if st < len(ids):
        tl = len(ids) - st
        out.append(np.broadcast_to(np.arange(tl) + start, (3, tl)))
    return np.concatenate(out, axis=1).astype(np.int64)


class TextEncoderEmbed(nn.Module):
    """Only model.embed_tokens (the layers run one at a time, the final norm separately)."""

    def __init__(self, vocab_size: int, hidden_size: int, **_):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
