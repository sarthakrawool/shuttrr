"""Krea 2 (Turbo) model code for MLX: the single-stream MMDiT and the Qwen3-VL-4B prompt encoder.

The DiT follows the official reference implementation (krea-2-turbo `mmdit.py`) op for op: a single-stream
transformer with double-shared modulation per block, 3-axis rotary embeddings (32/48/48 on head dim 128, theta 1e3),
a 12-layer text-fusion stack that first mixes the 12 selected prompt-encoder hidden states with two layerwise
attention blocks and a 12 -> 1 projector, then refines the result with two more attention blocks.

The prompt encoder is the text side of Qwen3-VL-4B-Instruct (36 layers, hidden 2560, 32 heads / 8 kv heads, head dim
128, rope theta 5e6, RMSNorm eps 1e-6, no bias): layer i's output is `hidden_states[i + 1]`; Krea 2 selects
hidden_states (2, 5, 8, ..., 35), i.e. the outputs of layers 1, 4, ..., 34 (0-based), so layer 35 and the final norm
are never needed (`ENCODER_LAYERS_USED = 35`). Layers run one at a time in the pipeline, like Z-Image.
"""

from __future__ import annotations

import math
from typing import Optional

import mlx.core as mx
from mlx import nn

from shutter.families.zimage.model import _apply_rotary_pos_emb, te_causal_mask, te_rotary

#: dtype the weights and activations run in
PRECISION = mx.bfloat16

#: SingleStreamDiT (krea-2-turbo `single_mmdit_large_wide`)
DIT_CONFIG = dict(features=6144, tdim=256, txtdim=2560, heads=48, kvheads=12, multiplier=4, layers=28, patch=2,
                  channels=16, bias=False, theta=1e3, txtlayers=12, txtheads=20, txtkvheads=20)

#: Qwen3-VL-4B-Instruct text encoder (Krea 2 uses the language model only)
TE_CONFIG = dict(vocab_size=151936, hidden_size=2560, num_hidden_layers=36, num_attention_heads=32,
                 num_key_value_heads=8, intermediate_size=9728, head_dim=128, rope_theta=5000000.0,
                 rms_norm_eps=1e-6, qk_norm_eps=1e-6)
#: HF hidden_states indices Krea 2 stacks (hidden_states[0] is the embedding output)
SELECT_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
#: 0-based layer indices whose outputs are those hidden states: layer i's output is hidden_states[i + 1]
CAPTURE_AFTER = tuple(i - 1 for i in SELECT_LAYERS)
#: the last 0-based layer index that is run (layer 35 and the final norm are never used)
ENCODER_LAYERS_USED = 35


# ---------------------------------------------------------------------------------------------------------------------
# Prompt encoder (Qwen3-VL-4B language model)
# ---------------------------------------------------------------------------------------------------------------------

class TEAttention(nn.Module):
    def __init__(self, hidden_size: int = 2560, num_attention_heads: int = 32, num_key_value_heads: int = 8,
                 head_dim: int = 128, qk_norm_eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_kv_groups = num_attention_heads // num_key_value_heads
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=qk_norm_eps)

    def __call__(self, hidden_states: mx.array, attention_mask: Optional[mx.array] = None,
                 position_embeddings: Optional[tuple[mx.array, mx.array]] = None) -> mx.array:
        b, n, _ = hidden_states.shape
        q = self.q_proj(hidden_states).reshape(b, n, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).reshape(b, n, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden_states).reshape(b, n, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if position_embeddings is not None:
            q, k = _apply_rotary_pos_emb(q, k, *position_embeddings)
        if self.num_kv_groups > 1:
            k = mx.repeat(k, self.num_kv_groups, axis=2)
            v = mx.repeat(v, self.num_kv_groups, axis=2)
        q = mx.transpose(q, axes=(0, 2, 1, 3))
        k = mx.transpose(k, axes=(0, 2, 1, 3))
        v = mx.transpose(v, axes=(0, 2, 1, 3))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attention_mask)
        out = mx.transpose(out, axes=(0, 2, 1, 3)).reshape(b, n, -1)
        return self.o_proj(out)


class TEMLP(nn.Module):
    def __init__(self, hidden_size: int = 2560, intermediate_size: int = 9728):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class EncoderLayer(nn.Module):
    def __init__(self, hidden_size: int = 2560, num_attention_heads: int = 32, num_key_value_heads: int = 8,
                 intermediate_size: int = 9728, head_dim: int = 128, rms_norm_eps: float = 1e-6,
                 qk_norm_eps: float = 1e-6, **_):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = TEAttention(hidden_size, num_attention_heads, num_key_value_heads, head_dim, qk_norm_eps)
        self.mlp = TEMLP(hidden_size, intermediate_size)

    def __call__(self, hidden_states: mx.array, attention_mask: Optional[mx.array] = None,
                 position_embeddings: Optional[tuple[mx.array, mx.array]] = None) -> mx.array:
        residual = hidden_states
        hidden_states = self.self_attn(self.input_layernorm(hidden_states), attention_mask, position_embeddings)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


class TextEncoder(nn.Module):
    """Token embedding + running the layers (the pipeline runs them one at a time via `embed` and `EncoderLayer`)."""

    def __init__(self, n_layers: int = ENCODER_LAYERS_USED, build_layers: bool = False, **cfg):
        super().__init__()
        c = {**TE_CONFIG, **cfg}
        self.cfg = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = [EncoderLayer(**c) for _ in range(n_layers)] if build_layers else []

    def embed(self, input_ids: mx.array, attention_mask: Optional[mx.array]):
        b, n = input_ids.shape
        h = self.embed_tokens(input_ids).astype(PRECISION)
        pos = te_rotary(self.cfg["head_dim"], self.cfg["rope_theta"], n, PRECISION)
        mask = te_causal_mask(attention_mask, b, n, PRECISION)
        return h, mask, pos

    def __call__(self, input_ids: mx.array, attention_mask: Optional[mx.array] = None) -> mx.array:
        h, mask, pos = self.embed(input_ids, attention_mask)
        for layer in self.layers:
            h = layer(h, attention_mask=mask, position_embeddings=pos)
        return h


# ---------------------------------------------------------------------------------------------------------------------
# DiT
# ---------------------------------------------------------------------------------------------------------------------

class _Gelu(nn.Module):
    """Parameterless placeholder that keeps the checkpoint's index gaps in the tmlp / txtmlp / tproj lists."""

    def __call__(self, x: mx.array) -> mx.array:
        return nn.gelu_approx(x)


class RMSNorm(nn.Module):
    """Reference RMSNorm: a zero-initialised float32 `.scale` (weight = 1 + scale), computed in float32."""

    def __init__(self, features: int, eps: float = 1e-5):
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale = mx.zeros((features,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        w = self.scale.astype(mx.float32) + 1.0
        t = mx.fast.rms_norm(x.astype(mx.float32), w, self.eps)
        return t.astype(x.dtype)


def temb(t: mx.array, dim: int, dtype, period: float = 1e4, tfactor: float = 1e3) -> mx.array:
    """Sinusoidal timestep embedding: [B] -> [B, 1, dim] (cos half, sin half), computed in float32."""
    half = dim // 2
    freqs = mx.exp(-math.log(period) * mx.arange(half, dtype=mx.float32) / half)
    args = (t.astype(mx.float32) * tfactor)[:, None, None] * freqs[None, None, :]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1).astype(dtype)


def rope(pos: mx.array, dim: int, theta: float = 1e4) -> mx.array:
    """2x2 rotary matrices for one position axis: [..., N] -> [..., N, dim/2, 2, 2], float32."""
    scale = mx.arange(0, dim, 2, dtype=mx.float32) / dim
    omega = 1.0 / (theta**scale)
    out = pos.astype(mx.float32)[..., None] * omega
    c, s = mx.cos(out), mx.sin(out)
    mat = mx.stack([mx.stack([c, -s], axis=-1), mx.stack([s, c], axis=-1)], axis=-2)
    return mat.astype(mx.float32)


class PositionalEncoding(nn.Module):
    def __init__(self, axes, theta: float = 1e2):
        super().__init__()
        self.axes = list(axes)
        self.theta = theta

    def __call__(self, pos: mx.array) -> mx.array:
        # pos [B, N, 3] -> [B, N, headdim/2, 2, 2]
        return mx.concatenate([rope(pos[..., i], d, self.theta) for i, d in enumerate(self.axes)], axis=-3)


def ropeapply(xq: mx.array, xk: mx.array, freqs: mx.array) -> tuple[mx.array, mx.array]:
    """Apply the per-axis rotary matrices `freqs` [B, N, D/2, 2, 2] to q and k [B, H, N, D]."""

    def apply(x: mx.array) -> mx.array:
        x_ = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 1, 2)
        f = freqs[:, None, :, :, :, :]
        o = f[..., 0] * x_[..., 0] + f[..., 1] * x_[..., 1]
        return o.reshape(x.shape).astype(x.dtype)

    return apply(xq), apply(xk)


def _mask(m: mx.array) -> mx.array:
    """(B, L) key-padding mask -> (B, 1, L, L) attention mask (True = attend)."""
    return mx.logical_and(m[:, None, None, :], m[:, None, :, None])


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def __call__(self, q: mx.array, k: mx.array, v: mx.array):
        return self.qnorm(q), self.knorm(k), v


class SwiGLU(nn.Module):
    def __init__(self, features: int, multiplier: int, bias: bool = False, multiple: int = 128):
        super().__init__()
        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)
        self.gate = nn.Linear(features, mlpdim, bias=bias)
        self.up = nn.Linear(features, mlpdim, bias=bias)
        self.down = nn.Linear(mlpdim, features, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(nn.silu(self.gate(x)) * self.up(x))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, kvheads: Optional[int] = None, bias: bool = False):
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // heads
        self.wq = nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.gqa = self.heads != self.kvheads
        self.wo = nn.Linear(dim, dim, bias=bias)

    def __call__(self, qkv: mx.array, freqs: Optional[mx.array] = None,
                 mask: Optional[mx.array] = None) -> mx.array:
        b, l, _ = qkv.shape
        q = self.wq(qkv).reshape(b, l, self.heads, self.headdim)
        k = self.wk(qkv).reshape(b, l, self.kvheads, self.headdim)
        v = self.wv(qkv).reshape(b, l, self.kvheads, self.headdim)
        gate = self.gate(qkv)
        q = mx.transpose(q, (0, 2, 1, 3))
        k = mx.transpose(k, (0, 2, 1, 3))
        v = mx.transpose(v, (0, 2, 1, 3))
        q, k, v = self.qknorm(q, k, v)
        if freqs is not None:
            q, k = ropeapply(q, k, freqs)
        if self.gqa:
            k = mx.repeat(k, self.heads // self.kvheads, axis=1)
            v = mx.repeat(v, self.heads // self.kvheads, axis=1)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.headdim**-0.5, mask=mask)
        out = mx.transpose(out, (0, 2, 1, 3)).reshape(b, l, -1)
        return self.wo(out * mx.sigmoid(gate))


class SimpleModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = mx.zeros((2, dim), dtype=PRECISION)

    def __call__(self, vec: mx.array):
        # vec [B, 1, D] + lin [1, 2, D] -> [B, 2, D]
        out = vec + self.lin[None]
        scale, shift = mx.split(out, 2, axis=1)
        return scale, shift


class DoubleSharedModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = mx.zeros((6 * dim,), dtype=PRECISION)

    def __call__(self, vec: mx.array):
        out = vec + self.lin
        return tuple(mx.split(out, 6, axis=-1))


class LastLayer(nn.Module):
    def __init__(self, features: int, patch: int, channels: int):
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def __call__(self, x: mx.array, tvec: mx.array) -> mx.array:
        scale, shift = self.modulation(tvec)
        x = (1 + scale) * self.norm(x) + shift
        return self.linear(x)


class TextFusionBlock(nn.Module):
    def __init__(self, features: int, heads: int, multiplier: int, bias: bool = False,
                 kvheads: Optional[int] = None):
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        x = x + self.attn(self.prenorm(x), mask=mask)
        x = x + self.mlp(self.postnorm(x))
        return x


class TextFusionTransformer(nn.Module):
    def __init__(self, num_txt_layers: int, txt_dim: int, heads: int, multiplier: int, bias: bool = False,
                 kvheads: Optional[int] = None):
        super().__init__()
        self.layerwise_blocks = [TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)]
        self.projector = nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = [TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads) for _ in range(2)]

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        # x [B, L, num_txt_layers, txt_dim]
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x, mask=None)
        x = mx.transpose(x.reshape(b, l, n, d), (0, 1, 3, 2))       # b l d n
        x = self.projector(x)
        x = mx.squeeze(x, axis=-1)                                  # b l d
        for block in self.refiner_blocks:
            x = block(x, mask=mask)
        return x


class SingleStreamBlock(nn.Module):
    def __init__(self, features: int, heads: int, multiplier: int, bias: bool = False,
                 kvheads: Optional[int] = None):
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def __call__(self, x: mx.array, vec: mx.array, freqs: mx.array, mask: Optional[mx.array] = None) -> mx.array:
        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        x = x + pregate * self.attn((1 + prescale) * self.prenorm(x) + preshift, freqs, mask)
        x = x + postgate * self.mlp((1 + postscale) * self.postnorm(x) + postshift)
        return x


class SingleStreamDiT(nn.Module):
    def __init__(self, **over):
        super().__init__()
        config = {**DIT_CONFIG, **over}
        self.config = config
        headdim = config["features"] // config["heads"]
        axes = [headdim - 12 * (headdim // 16), 6 * (headdim // 16), 6 * (headdim // 16)]
        assert sum(axes) == headdim and all(a % 2 == 0 for a in axes), f"axes = {axes}, headdim = {headdim}"
        self.posemb = PositionalEncoding(axes, theta=config["theta"])
        self.first = nn.Linear(config["channels"] * config["patch"] ** 2, config["features"], bias=True)
        self.blocks = [SingleStreamBlock(config["features"], config["heads"], config["multiplier"], config["bias"],
                                         config["kvheads"]) for _ in range(config["layers"])]
        self.tmlp = [nn.Linear(config["tdim"], config["features"]), _Gelu(),
                     nn.Linear(config["features"], config["features"])]
        self.txtfusion = TextFusionTransformer(config["txtlayers"], config["txtdim"], config["txtheads"],
                                               config["multiplier"], config["bias"], config["txtkvheads"])
        self.txtmlp = [RMSNorm(config["txtdim"]), nn.Linear(config["txtdim"], config["features"]), _Gelu(),
                       nn.Linear(config["features"], config["features"])]
        self.last = LastLayer(config["features"], config["patch"], config["channels"])
        self.tproj = [_Gelu(), nn.Linear(config["features"], config["features"] * 6)]

    def __call__(self, img: mx.array, context: mx.array, t: mx.array, pos: mx.array,
                 mask: Optional[mx.array] = None) -> mx.array:
        c = self.config
        img = self.first(img)
        t_ = self.tmlp[2](self.tmlp[1](self.tmlp[0](temb(t, c["tdim"], img.dtype))))
        tvec = self.tproj[1](self.tproj[0](t_))

        txtmask = _mask(mask[:, : context.shape[1]])
        context = self.txtfusion(context, mask=txtmask)
        context = self.txtmlp[3](self.txtmlp[2](self.txtmlp[1](self.txtmlp[0](context))))

        txtlen, imglen = context.shape[1], img.shape[1]
        combined = mx.concatenate([context, img], axis=1)

        # pad the combined sequence to a multiple of 256 (as the reference does)
        fulllen = combined.shape[1]
        padlen = (-fulllen) % 256
        if padlen > 0:
            b = combined.shape[0]
            combined = mx.concatenate([combined, mx.zeros((b, padlen, combined.shape[-1]), dtype=combined.dtype)],
                                      axis=1)
            mask = mx.concatenate([mask, mx.zeros((b, padlen), dtype=mx.bool_)], axis=1)
            pos = mx.concatenate([pos, mx.zeros((b, padlen, pos.shape[-1]), dtype=pos.dtype)], axis=1)

        attmask = _mask(mask)
        freqs = self.posemb(pos)
        for block in self.blocks:
            combined = block(combined, tvec, freqs, attmask)
        final = self.last(combined, t_)
        return final[:, txtlen:txtlen + imglen, :]
