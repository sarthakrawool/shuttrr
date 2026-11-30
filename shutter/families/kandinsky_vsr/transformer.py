"""Kandinsky 6.0 Video Super-Resolution 2.0 denoiser (Kandinsky6SRTransformer3DModel) in MLX.

Port of diffusers 0.43 `models/transformers/transformer_kandinsky6_sr.py` (Apache-2.0, The Kandinsky Team and The
HuggingFace Team). Same maths, same float32 islands:

* timestep embedding, pooled bias and every AdaLN modulation projection run in float32 (diffusers keeps them in
  `_keep_in_fp32_modules`; the released file stores them as F32);
* LayerNorm / RMSNorm, the scale-shift affine, the residual gate and RoPE are computed in float32 and cast back to the
  compute dtype;
* the linears, the feed-forward and the attention itself run in the compute dtype (bfloat16 by default; float32 for
  parity tests).

Attention. The released config (`attention_params["512"]`) asks for NABLA sparse attention: tokens are reordered so
that every 8x8 spatial patch of one latent frame is one 64-token block, and each (batch, head, query block) attends
to the union of (a) the key blocks whose block-averaged softmax mass reaches the top-cdf threshold P=0.8 and (b) a
static sliding-tile window of (wT, wH, wW) = (11, 7, 7) blocks around it. Three ways to run it here, all exact:

* ``"nabla_mask"``  - the block mask expanded to a dense boolean token mask (only for small grids / parity tests);
* ``"nabla_gather"`` - per chunk of query blocks, gather only the selected key/value blocks (padded to the chunk's
  largest count, padding masked out) and run SDPA on them. Same result, memory bounded by the chunk;
* ``"nabla_flash"`` - a block-sparse flash kernel walking each query block's selected key blocks
  (shutter/kernels/nabla_flash.py; NAX loop on M5, steel loop elsewhere): the fast exact path;
* ``"dense"``  - plain full attention, no mask (the upstream "flash" entry; not what the checkpoint was trained with).

Layout everywhere is channels-last ``(B, T, H, W, C)``, like diffusers' transformer input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

import mlx.core as mx
import mlx.nn as nn

# Side of the local token block that NABLA groups into one 64-token attention block.
FRACTAL_BLOCK_SIZE = 8
BLOCK_TOKENS = FRACTAL_BLOCK_SIZE * FRACTAL_BLOCK_SIZE
# torch.nn.RMSNorm(eps=None) on a float32 input uses torch.finfo(float32).eps
F32_EPS = float(np.finfo(np.float32).eps)
ATTENTION_MODES = ("nabla_flash", "nabla_union", "nabla_gather", "nabla_mask", "dense")


# --------------------------------------------------------------------------------------------------------- config

@dataclass
class Kandinsky6SRConfig:
    in_visual_dim: int = 64
    out_visual_dim: int = 640
    time_dim: int = 512
    patch_size: tuple = (1, 1, 1)
    model_dim: int = 1792
    ff_dim: int = 7168
    num_visual_blocks: int = 32
    axes_dims: tuple = (16, 24, 24)
    scale_factor: tuple = (1.0, 2.0, 2.0)
    nabla_threshold: float = 0.8
    nabla_window: tuple = (11, 7, 7)
    tile_sizes: tuple = ((512, 512), (512, 768), (768, 512))
    # "nabla" (released 512 config) or "flash" (dense full attention)
    attention_type: str = "nabla"
    extra: dict = field(default_factory=dict)

    @property
    def head_dim(self) -> int:
        return int(sum(self.axes_dims))

    @property
    def num_heads(self) -> int:
        return self.model_dim // self.head_dim

    @property
    def visual_in_channels(self) -> int:
        # noisy latent | anchor latent | anchor mask
        return 2 * self.in_visual_dim + 1

    @classmethod
    def from_dict(cls, d: dict) -> "Kandinsky6SRConfig":
        """Accepts both a diffusers-style config (the __init__ arguments) and the upstream-style config.json the
        released Diffusers repo actually ships (attention_params / sr_params / visual_size keys).

        Mirrors how the model picks its attention: the entry of `attention_params` keyed by the SR `visual_size`
        (512 for the released checkpoint) decides nabla vs flash, and its P / wT / wH / wW are the NABLA threshold and
        sliding-tile window; `sr_params.scale_factor[visual_size]` is the RoPE scale."""
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kw: dict[str, Any] = {k: d[k] for k in known if k in d}
        extra = {k: v for k, v in d.items() if k not in known}
        if "attention_params" in d:
            sr = d.get("sr_params") or {}
            sizes = sr.get("visual_size") or [512]
            vs = str(sizes[0] if isinstance(sizes, (list, tuple)) else sizes)
            ap = (d["attention_params"] or {}).get(vs) or {}
            kw["attention_type"] = str(ap.get("type", "nabla"))
            if "P" in ap:
                kw["nabla_threshold"] = float(ap["P"])
            if all(k in ap for k in ("wT", "wH", "wW")):
                kw["nabla_window"] = (int(ap["wT"]), int(ap["wH"]), int(ap["wW"]))
            if ap.get("type") == "nabla" and ap.get("method", "topcdf") != "topcdf":
                raise ValueError(f"unsupported NABLA method {ap.get('method')!r} (only topcdf)")
            if ap.get("type") == "nabla" and not ap.get("add_sta", True):
                raise ValueError("NABLA without the sliding-tile prior (add_sta=false) is not supported")
            sf = (sr.get("scale_factor") or {}).get(vs)
            if sf is not None:
                kw["scale_factor"] = tuple(float(x) for x in sf)
            if not d.get("visual_cond", True):
                raise ValueError("visual_cond=false checkpoints are not supported (input must be latent|anchor|mask)")
        for k in ("patch_size", "axes_dims", "scale_factor", "nabla_window"):
            if k in kw:
                kw[k] = tuple(kw[k])
        if "tile_sizes" in kw:
            kw["tile_sizes"] = tuple(tuple(int(v) for v in s) for s in kw["tile_sizes"])
        cfg = cls(**kw)
        cfg.extra = extra
        if cfg.model_dim % cfg.head_dim:
            raise ValueError("model_dim must be divisible by sum(axes_dims)")
        return cfg


# ------------------------------------------------------------------------------------------------------- helpers

def get_freqs(dim: int, max_period: float = 10000.0) -> np.ndarray:
    """float32 inverse frequencies exactly as torch: exp(-log(max_period) * arange(dim) / dim)."""
    a = np.arange(dim, dtype=np.float32)
    return np.exp(np.float32(-math.log(max_period)) * a / np.float32(dim)).astype(np.float32)


def timestep_embedding(t: mx.array, dim: int, max_period: float = 10000.0) -> mx.array:
    """diffusers `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)`: [cos | sin], float32."""
    half = dim // 2
    exponent = np.float32(-math.log(max_period)) * np.arange(half, dtype=np.float32) / np.float32(half)
    freqs = mx.array(np.exp(exponent).astype(np.float32))
    emb = t.astype(mx.float32)[:, None] * freqs[None, :]
    return mx.concatenate([mx.cos(emb), mx.sin(emb)], axis=-1)


def rope_table(axes_dims: Sequence[int], grid: tuple[int, int, int], scale_factor: Sequence[float],
               max_period: float = 10000.0) -> tuple[mx.array, mx.array]:
    """(cos, sin) of shape (T, H, W, sum(axes)//2), float32, in raster order (Kandinsky6SRRoPE3D)."""
    T, H, W = grid
    parts = []
    for size, d, sf, bshape in zip((T, H, W), axes_dims, scale_factor,
                                   ((T, 1, 1), (1, H, 1), (1, 1, W))):
        freq = get_freqs(d // 2, max_period)
        ang = np.outer(np.arange(size, dtype=np.float32), freq).astype(np.float32)
        ang = (ang / np.float32(sf)).astype(np.float32)
        parts.append(np.broadcast_to(ang.reshape(*bshape, -1), (T, H, W, d // 2)))
    angles = mx.array(np.concatenate(parts, axis=-1).astype(np.float32))
    return mx.cos(angles), mx.sin(angles)


def apply_rotary(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Interleaved-pair RoPE in float32, cast back to x.dtype. x: (B, S, heads, D); cos/sin: (S, D//2)."""
    shp = x.shape
    xf = x.astype(mx.float32).reshape(*shp[:-1], -1, 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    out = mx.stack([c * x0 - s * x1, s * x0 + c * x1], axis=-1)
    return out.reshape(shp).astype(x.dtype)


def local_patch(x: mx.array, grid: tuple[int, int, int], dim: int) -> mx.array:
    """(…, T, H, W, …) raster -> (…, T*H/8*W/8, 64, …) fractal block order (diffusers `_local_patch`, group 1x8x8)."""
    T, H, W = grid
    g = FRACTAL_BLOCK_SIZE
    pre, post = x.shape[:dim], x.shape[dim + 3:]
    x = x.reshape(*pre, T, H // g, g, W // g, g, *post)
    d = len(pre)
    perm = list(range(d)) + [d, d + 1, d + 3, d + 2, d + 4] + list(range(d + 5, x.ndim))
    x = x.transpose(perm)
    return x.reshape(*pre, T * (H // g) * (W // g), g * g, *post)


def local_merge(x: mx.array, grid: tuple[int, int, int], dim: int) -> mx.array:
    """Inverse of local_patch: (…, NB, 64, …) -> (…, T, H, W, …)."""
    T, H, W = grid
    g = FRACTAL_BLOCK_SIZE
    pre, post = x.shape[:dim], x.shape[dim + 2:]
    x = x.reshape(*pre, T, H // g, W // g, g, g, *post)
    d = len(pre)
    perm = list(range(d)) + [d, d + 1, d + 3, d + 2, d + 4] + list(range(d + 5, x.ndim))
    x = x.transpose(perm)
    return x.reshape(*pre, T, H, W, *post)


def sliding_tile_mask(num_frames: int, height: int, width: int, window: Sequence[int]) -> np.ndarray:
    """Static STA prior over the (t, h, w) grid of 8x8 blocks, bool (NB, NB), flattened (t, h, w) block order."""
    wt, wh, ww = (int(w) for w in window)
    t = np.arange(num_frames)
    h = np.arange(height)
    w = np.arange(width)
    nt = np.abs(t[:, None] - t[None, :]) <= wt // 2
    nh = np.abs(h[:, None] - h[None, :]) <= wh // 2
    nw = np.abs(w[:, None] - w[None, :]) <= ww // 2
    m = nt[:, None, None, :, None, None] & nh[None, :, None, None, :, None] & nw[None, None, :, None, None, :]
    nb = num_frames * height * width
    return m.reshape(nb, nb)


def nabla_block_mask(q: mx.array, k: mx.array, sta: mx.array, thr: float) -> mx.array:
    """Dynamic NABLA block mask, bool (B, heads, NB, NB). q, k: (B, heads, S, D) in fractal order.

    Same recipe as diffusers' `nabla_block_mask`: block-mean q and k, softmax(qa @ ka^T / sqrt(D)), sort each row
    ascending, keep the blocks whose cumulative mass is >= 1 - thr (i.e. the smallest set holding >= thr of the mass),
    OR the STA prior. Computed in q's dtype, like the reference."""
    B, h, S, D = q.shape
    nb = S // BLOCK_TOKENS
    dt = q.dtype
    f32 = mx.float32
    # each op as torch does it on a bf16 tensor: float32 math, output rounded to the tensor's dtype
    qa = q.astype(f32).reshape(B, h, nb, BLOCK_TOKENS, D).mean(axis=-2).astype(dt)
    ka = k.astype(f32).reshape(B, h, nb, BLOCK_TOKENS, D).mean(axis=-2).astype(dt)
    scores = (qa.astype(f32) @ ka.astype(f32).swapaxes(-1, -2)).astype(dt)
    scores = (scores.astype(f32) / math.sqrt(D)).astype(dt)
    attn = mx.softmax(scores.astype(f32), axis=-1).astype(dt)
    inds = mx.argsort(attn, axis=-1)
    vals = mx.take_along_axis(attn, inds, axis=-1)
    # torch accumulates a bf16 cumsum in float32 and rounds each output; the scalar is compared in q's dtype
    csum = mx.cumsum(vals.astype(mx.float32), axis=-1).astype(q.dtype)
    keep_sorted = csum >= mx.array(1 - thr, dtype=q.dtype)
    inv = mx.argsort(inds, axis=-1)
    keep = mx.take_along_axis(keep_sorted, inv, axis=-1)
    return mx.logical_or(keep, sta)


def _sdpa(q, k, v, scale, mask=None):
    # mx.fast SDPA: (B, heads, L, D)
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


def dense_attention(q, k, v, scale, heads_per_call: int = 1):
    """Full attention, one mx.fast SDPA call per `heads_per_call` heads. Bit-identical to one call over all heads
    (each head is an independent problem for the kernel), but much faster at long sequences: one head's K/V (47616
    tokens x 64 x bf16 = 6 MB each) stays in the GPU caches while every query tile streams it, instead of all heads'
    K/V competing for them (measured 1.7x on an M5 at 47616 tokens; LongCat saw 1.44x on the M5 Max)."""
    h = q.shape[1]
    if not heads_per_call or heads_per_call >= h:
        return _sdpa(q, k, v, scale)
    # materialise the head-major copies once: per-head slices of a lazy transposed view cost ~30 % more (M5)
    q, k, v = mx.contiguous(q), mx.contiguous(k), mx.contiguous(v)
    mx.eval(q, k, v)
    return mx.concatenate([_sdpa(q[:, i:i + heads_per_call], k[:, i:i + heads_per_call], v[:, i:i + heads_per_call],
                                 scale) for i in range(0, h, heads_per_call)], axis=1)


def nabla_attention_masked(q, k, v, block_mask, scale):
    """Exact NABLA as dense SDPA with the block mask expanded to tokens. Memory O(heads * S^2): small grids only."""
    m = mx.repeat(mx.repeat(block_mask, BLOCK_TOKENS, axis=-2), BLOCK_TOKENS, axis=-1)
    return _sdpa(q, k, v, scale, m)


def nabla_attention_gather(q, k, v, block_mask, scale, chunk_blocks: int = 4):
    """Exact NABLA computing only the selected blocks: for each chunk of query blocks, gather the selected key/value
    blocks of every (batch, head, query block), padded to the chunk's largest count with masked-out entries."""
    B, h, S, D = q.shape
    nb = S // BLOCK_TOKENS
    kb = k.reshape(B * h * nb, BLOCK_TOKENS, D)
    vb = v.reshape(B * h * nb, BLOCK_TOKENS, D)
    qb = q.reshape(B, h, nb, BLOCK_TOKENS, D)
    base = (mx.arange(B * h, dtype=mx.int32) * nb).reshape(B, h, 1, 1)
    outs = []
    for i0 in range(0, nb, chunk_blocks):
        i1 = min(nb, i0 + chunk_blocks)
        n = i1 - i0
        m = block_mask[:, :, i0:i1, :]
        # rounded up to a multiple of 16 blocks (padding entries are masked out), so the gathered buffers come in a
        # few sizes MLX's buffer cache can reuse instead of a new size per chunk
        maxc = min(nb, -(-int(m.sum(axis=-1).max().item()) // 16) * 16)
        # selected block indices first (ascending on "not selected"); padding entries are masked out below
        order = mx.argsort(mx.logical_not(m).astype(mx.int32), axis=-1)[..., :maxc].astype(mx.int32)
        valid = mx.take_along_axis(m, order, axis=-1)                      # (B,h,n,maxc)
        flat = (order + base).reshape(-1)                                  # rows of kb / vb
        ks = mx.take(kb, flat, axis=0).reshape(B, h * n, maxc * BLOCK_TOKENS, D)
        vs = mx.take(vb, flat, axis=0).reshape(B, h * n, maxc * BLOCK_TOKENS, D)
        qs = qb[:, :, i0:i1].reshape(B, h * n, BLOCK_TOKENS, D)
        msk = mx.repeat(valid, BLOCK_TOKENS, axis=-1).reshape(B, h * n, 1, maxc * BLOCK_TOKENS)
        o = _sdpa(qs, ks, vs, scale, msk).reshape(B, h, n * BLOCK_TOKENS, D)
        mx.eval(o)
        outs.append(o)
    return mx.concatenate(outs, axis=2)


def nabla_attention_union(q, k, v, block_mask, scale, chunk_blocks: int = 8):
    """Exact NABLA with large attention calls: for each chunk of `chunk_blocks` query blocks, every head attends to
    the union (over the chunk's query blocks, per head) of its selected key blocks, with a token mask that removes the
    pairs a query block did not select. Same keys per query as the reference's block mask, so the same result as
    nabla_mask / nabla_gather; the calls are (chunk_blocks*64) x (union*64) instead of 64 x (count*64)."""
    B, h, S, D = q.shape
    nb = S // BLOCK_TOKENS
    kb = k.reshape(B, h, nb, BLOCK_TOKENS, D)
    vb = v.reshape(B, h, nb, BLOCK_TOKENS, D)
    outs = []
    for i0 in range(0, nb, chunk_blocks):
        i1 = min(nb, i0 + chunk_blocks)
        n = i1 - i0
        m = block_mask[:, :, i0:i1, :]                                    # (B,h,n,nb)
        u = mx.any(m, axis=2)                                              # (B,h,nb) union per head
        cnt = min(nb, -(-int(u.sum(axis=-1).max().item()) // 16) * 16)
        order = mx.argsort(mx.logical_not(u).astype(mx.int32), axis=-1)[..., :cnt].astype(mx.int32)  # (B,h,cnt)
        ks = mx.take_along_axis(kb, order[..., None, None], axis=2).reshape(B, h, cnt * BLOCK_TOKENS, D)
        vs = mx.take_along_axis(vb, order[..., None, None], axis=2).reshape(B, h, cnt * BLOCK_TOKENS, D)
        sel = mx.take_along_axis(m, mx.broadcast_to(order[:, :, None, :], (B, h, n, cnt)), axis=-1)  # (B,h,n,cnt)
        msk = mx.repeat(mx.repeat(sel, BLOCK_TOKENS, axis=-1), BLOCK_TOKENS, axis=-2)               # (B,h,n*64,cnt*64)
        qs = q[:, :, i0 * BLOCK_TOKENS:i1 * BLOCK_TOKENS]
        o = _sdpa(qs, ks, vs, scale, msk)
        mx.eval(o)
        outs.append(o)
    return mx.concatenate(outs, axis=2)


def scale_shift(normed: mx.array, x_dtype, scale: mx.array, shift: mx.array) -> mx.array:
    """apply_scale_shift: float32 affine on a float32-normalized tensor, cast to x's dtype. scale/shift: (B, D)."""
    if normed.ndim > 2 and scale.ndim == 2:
        shp = (scale.shape[0],) + (1,) * (normed.ndim - 2) + (scale.shape[-1],)
        scale, shift = scale.reshape(shp), shift.reshape(shp)
    return (normed * (scale.astype(mx.float32) + 1.0) + shift.astype(mx.float32)).astype(x_dtype)


def gate_sum(x: mx.array, out: mx.array, gate: mx.array) -> mx.array:
    if x.ndim > 2 and gate.ndim == 2:
        gate = gate.reshape((gate.shape[0],) + (1,) * (x.ndim - 2) + (gate.shape[-1],))
    return (x.astype(mx.float32) + gate.astype(mx.float32) * out.astype(mx.float32)).astype(x.dtype)


def layer_norm_f32(x: mx.array, eps: float = 1e-5) -> mx.array:
    return mx.fast.layer_norm(x.astype(mx.float32), None, None, eps)


# mx.compile fuses the float32 elementwise chains (cast, affine, gate, RoPE) into single kernels; same ops in the
# same order, so the results are bit-identical to the eager versions (checked in tests) with less memory traffic.
def _norm_scale_shift(x, scale, shift):
    return scale_shift(layer_norm_f32(x), x.dtype, scale, shift)


def _qk_norm_rope(t, w, cos, sin):
    t = mx.fast.rms_norm(t.astype(mx.float32), w.astype(mx.float32), F32_EPS).astype(t.dtype)
    return apply_rotary(t, cos, sin)


norm_scale_shift = mx.compile(_norm_scale_shift)
qk_norm_rope = mx.compile(_qk_norm_rope)
gate_sum_c = mx.compile(gate_sum)


# ------------------------------------------------------------------------------------------------------- modules

class TimestepEmbedder(nn.Module):
    def __init__(self, in_dim: int, time_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, time_dim)
        self.linear_2 = nn.Linear(time_dim, time_dim)

    def __call__(self, x):
        return self.linear_2(nn.silu(self.linear_1(x)))


class TimeEmbeddings(nn.Module):
    def __init__(self, model_dim: int, time_dim: int):
        super().__init__()
        self.model_dim = model_dim
        self.timestep_embedder = TimestepEmbedder(model_dim, time_dim)

    def __call__(self, t):
        emb = timestep_embedding(t, self.model_dim)
        return self.timestep_embedder(emb.astype(self.timestep_embedder.linear_1.weight.dtype))


class VisualEmbeddings(nn.Module):
    def __init__(self, visual_dim: int, model_dim: int, patch_size):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.in_layer = nn.Linear(int(np.prod(patch_size)) * visual_dim, model_dim)

    def __call__(self, x):
        B, T, H, W, C = x.shape
        pt, ph, pw = self.patch_size
        if (pt, ph, pw) != (1, 1, 1):
            x = x.reshape(B, T // pt, pt, H // ph, ph, W // pw, pw, C).transpose(0, 1, 3, 5, 2, 4, 6, 7)
            x = x.reshape(B, T // pt, H // ph, W // pw, pt * ph * pw * C)
        return self.in_layer(x.astype(self.in_layer.weight.dtype))


class Modulation(nn.Module):
    """AdaLN projection; runs in its weights' dtype (float32 for the released file)."""

    def __init__(self, time_dim: int, model_dim: int, num_params: int):
        super().__init__()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim)

    def __call__(self, x):
        return self.out_layer(nn.silu(x.astype(self.out_layer.weight.dtype)))


class Attention(nn.Module):
    def __init__(self, num_channels: int, head_dim: int):
        super().__init__()
        self.num_heads = num_channels // head_dim
        self.head_dim = head_dim
        self.to_query = nn.Linear(num_channels, num_channels)
        self.to_key = nn.Linear(num_channels, num_channels)
        self.to_value = nn.Linear(num_channels, num_channels)
        self.query_norm = nn.RMSNorm(head_dim, eps=F32_EPS)
        self.key_norm = nn.RMSNorm(head_dim, eps=F32_EPS)
        self.out_layer = nn.Linear(num_channels, num_channels)

    def __call__(self, x, rope, attn_ctx):
        B, S, C = x.shape
        h = self.num_heads
        q = self.to_query(x).reshape(B, S, h, -1)
        k = self.to_key(x).reshape(B, S, h, -1)
        v = self.to_value(x).reshape(B, S, h, -1)
        cos, sin = rope
        q = qk_norm_rope(q, self.query_norm.weight, cos, sin)
        k = qk_norm_rope(k, self.key_norm.weight, cos, sin)
        q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))   # (B, h, S, D)
        scale = 1.0 / math.sqrt(self.head_dim)
        mode = attn_ctx["mode"]
        if mode == "dense":
            o = dense_attention(q, k, v, scale, attn_ctx.get("heads_per_call", 1))
        else:
            bm = nabla_block_mask(q, k, attn_ctx["sta"], attn_ctx["threshold"])
            if attn_ctx.get("record") is not None:
                attn_ctx["record"].append(bm)
            if mode == "nabla_flash":
                from shutter.kernels.nabla_flash import nabla_flash
                o = nabla_flash(q, k, v, bm, scale)
            elif mode == "nabla_mask":
                o = nabla_attention_masked(q, k, v, bm, scale)
            else:
                o = (nabla_attention_union(q, k, v, bm, scale, attn_ctx.get("union_blocks", 8)) if mode == "nabla_union"
                     else nabla_attention_gather(q, k, v, bm, scale, attn_ctx.get("chunk_blocks", 4)))
        o = o.transpose(0, 2, 1, 3).reshape(B, S, C)
        return self.out_layer(o)


class FeedForward(nn.Module):
    """diffusers FeedForward(dim, inner_dim, activation_fn="gelu", bias=False): exact (erf) GELU."""

    def __init__(self, dim: int, inner: int):
        super().__init__()
        self.proj_in = nn.Linear(dim, inner, bias=False)
        self.proj_out = nn.Linear(inner, dim, bias=False)

    def __call__(self, x):
        return self.proj_out(nn.gelu(self.proj_in(x)))


class TransformerBlock(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int):
        super().__init__()
        self.visual_modulation = Modulation(time_dim, model_dim, 6)
        self.self_attention = Attention(model_dim, head_dim)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def __call__(self, x, temb, rope, attn_ctx):
        mod = self.visual_modulation(temb)
        D = x.shape[-1]
        shift, scale, gate = mod[:, 0:D], mod[:, D:2 * D], mod[:, 2 * D:3 * D]
        a = self.self_attention(norm_scale_shift(x, scale, shift), rope, attn_ctx)
        x = gate_sum_c(x, a, gate)
        shift, scale, gate = mod[:, 3 * D:4 * D], mod[:, 4 * D:5 * D], mod[:, 5 * D:6 * D]
        f = self.feed_forward(norm_scale_shift(x, scale, shift))
        return gate_sum_c(x, f, gate)


class OutLayer(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.modulation = Modulation(time_dim, model_dim, 2)
        self.out_layer = nn.Linear(model_dim, int(np.prod(patch_size)) * visual_dim)

    def __call__(self, x, temb):
        mod = self.modulation(temb)
        D = x.shape[-1]
        shift, scale = mod[:, :D], mod[:, D:]
        y = self.out_layer(scale_shift(layer_norm_f32(x), x.dtype, scale, shift))
        B, T, H, W = y.shape[:4]
        pt, ph, pw = self.patch_size
        if (pt, ph, pw) != (1, 1, 1):
            y = y.reshape(B, T, H, W, -1, pt, ph, pw).transpose(0, 1, 5, 2, 6, 3, 7, 4)
            y = y.reshape(B, T * pt, H * ph, W * pw, -1)
        return y


class Kandinsky6SRTransformer3DModel(nn.Module):
    """Text-free SR transformer. __call__(hidden_states (B,T,H,W,2*C+1), timestep (B,)) -> (B,T,H,W,out_visual_dim).

    `dtype` is the compute dtype of the linears/attention (bf16 for real use, float32 for parity); the float32
    islands stay float32 whatever it is. `attention` is one of ATTENTION_MODES or None (= "nabla_gather" when the
    config asks for nabla, "dense" for flash)."""

    def __init__(self, config: Kandinsky6SRConfig, dtype=mx.bfloat16, attention: Optional[str] = None,
                 chunk_blocks: int = 4):
        super().__init__()
        self.config = config
        self.dtype = dtype
        if attention is None:
            attention = "nabla_gather" if config.attention_type == "nabla" else "dense"
        if attention not in ATTENTION_MODES:
            raise ValueError(f"attention must be one of {ATTENTION_MODES}")
        self.attention_mode = attention
        self.chunk_blocks = chunk_blocks
        c = config
        self.time_embeddings = TimeEmbeddings(c.model_dim, c.time_dim)
        self.pooled_bias = mx.zeros((c.time_dim,))
        self.visual_embeddings = VisualEmbeddings(c.visual_in_channels, c.model_dim, c.patch_size)
        self.visual_transformer_blocks = [TransformerBlock(c.model_dim, c.time_dim, c.ff_dim, c.head_dim)
                                          for _ in range(c.num_visual_blocks)]
        self.out_layer = OutLayer(c.model_dim, c.time_dim, c.out_visual_dim, c.patch_size)
        self._record = None  # set to a list to collect the NABLA block masks (tests / sparsity stats)

    # parameters kept float32 regardless of the compute dtype (mirrors _keep_in_fp32_modules + F32 norms)
    @staticmethod
    def is_fp32_param(name: str) -> bool:
        return (name.startswith("time_embeddings.") or name == "pooled_bias" or ".modulation." in name
                or name.startswith("out_layer.modulation.") or "visual_modulation." in name or "_norm." in name)

    def cast_params(self):
        """Cast every parameter to its dtype: float32 islands float32, the rest self.dtype."""
        from mlx.utils import tree_flatten
        new = [(n, p.astype(mx.float32 if self.is_fp32_param(n) else self.dtype))
               for n, p in tree_flatten(self.parameters())]
        self.load_weights(new, strict=True)
        return self

    def __call__(self, hidden_states: mx.array, timestep: mx.array) -> mx.array:
        c = self.config
        temb = self.time_embeddings(timestep).astype(mx.float32) + self.pooled_bias.astype(mx.float32)
        x = self.visual_embeddings(hidden_states.astype(self.dtype))
        grid = tuple(int(s) for s in x.shape[1:4])
        T, H, W = grid
        if H % FRACTAL_BLOCK_SIZE or W % FRACTAL_BLOCK_SIZE:
            raise ValueError(f"NABLA attention needs the token grid {(H, W)} to be divisible by {FRACTAL_BLOCK_SIZE}")
        cos, sin = rope_table(c.axes_dims, grid, c.scale_factor)
        cos = local_patch(cos, grid, 0).reshape(-1, cos.shape[-1])
        sin = local_patch(sin, grid, 0).reshape(-1, sin.shape[-1])
        B = x.shape[0]
        x = local_patch(x, grid, 1).reshape(B, T * H * W, x.shape[-1])
        ctx = {"mode": self.attention_mode, "threshold": float(c.nabla_threshold),
               "chunk_blocks": self.chunk_blocks, "record": self._record}
        if self.attention_mode != "dense":
            ctx["sta"] = mx.array(sliding_tile_mask(T, H // FRACTAL_BLOCK_SIZE, W // FRACTAL_BLOCK_SIZE,
                                                    c.nabla_window))
        for blk in self.visual_transformer_blocks:
            x = blk(x, temb, (cos, sin), ctx)
        x = local_merge(x.reshape(B, -1, BLOCK_TOKENS, x.shape[-1]), grid, 1)
        return self.out_layer(x, temb)


# --------------------------------------------------------------------------------------------- cost estimates

def sta_density(grid_blocks: tuple[int, int, int], window: Sequence[int]) -> float:
    """Fraction of (query block, key block) pairs inside the static sliding-tile window."""
    T, H, W = grid_blocks
    def frac(n, w):
        a = np.arange(n)
        return float((np.abs(a[:, None] - a[None, :]) <= w // 2).mean())
    return frac(T, window[0]) * frac(H, window[1]) * frac(W, window[2])


def tile_cost(config: Kandinsky6SRConfig, grid: tuple[int, int, int], density: float = 1.0) -> dict:
    """FLOPs (multiply-add = 2) of one transformer forward on a (T,H,W) token grid, with attention computed on
    `density` of the S^2 pairs (1.0 = dense)."""
    c = config
    T, H, W = grid
    S = T * H * W
    D, F, L = c.model_dim, c.ff_dim, c.num_visual_blocks
    lin = 2 * S * (4 * D * D + 2 * D * F)                  # q,k,v,o + ff
    attn = 2 * 2 * S * S * D * density                     # QK^T and PV
    emb = 2 * S * (c.visual_in_channels * D + D * c.out_visual_dim)
    return {"tokens": S, "linear_flops": L * lin, "attention_flops": L * attn,
            "total_flops": L * (lin + attn) + emb}
