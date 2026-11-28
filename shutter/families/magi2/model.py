"""MAGI-2 preview transformer in MLX.

A port of Sand AI's ``inference/model/magi2_preview.py`` (Apache-2.0) for one Apple Silicon GPU:

* 40 layers, hidden 3072, 24 heads x 128, full attention over [video | audio | text] tokens with
  one attention sink per head and a scalar sigmoid gate per head;
* manifold hyper-connections (mHC): the residual is 4 streams x 3072 (12288 wide);
* layers 0, 1, 38, 39 are "multi-modal" (separate weights per modality for attention, norms and a
  dense SwiGLU7 MLP); layers 2..37 are multi-head MoE layers: the 3072 vector is split into 12
  heads of 256, each head routes to 6 of its own 256 experts (256 -> 1280 -> 256), plus a shared
  expert and a per-modality shared expert;
* experts are NVFP4 (``mx.gather_qmm(mode="nvfp4")``), everything else bf16 / fp32 as released.

Weights come as one dict per layer (see ``convert.py``), so a layer can be resident or streamed
from SSD: the forward pass only ever touches one layer's dict at a time.

All token-wise work (projections, MoE, mHC mixing) runs in chunks of ``chunk`` tokens, so the
memory that is not weights is a few hundred MB plus the q/k/v of one layer, whatever the clip
length. Attention itself is ``mx.fast.scaled_dot_product_attention`` with ``sinks``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx

F32 = mx.float32
BF16 = mx.bfloat16

VIDEO, AUDIO, TEXT = 0, 1, 2
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0


# --------------------------------------------------------------------------------------------
# small ops
# --------------------------------------------------------------------------------------------


@mx.compile
def _swiglu7(gate: mx.array, up: mx.array) -> mx.array:
    gate = mx.minimum(gate.astype(F32), SWIGLU_LIMIT)
    up = mx.clip(up.astype(F32), -SWIGLU_LIMIT, SWIGLU_LIMIT)
    return (gate * mx.sigmoid(SWIGLU_ALPHA * gate) * (up + 1.0)).astype(BF16)


def swiglu7_interleaved(x: mx.array, out_dtype=BF16) -> mx.array:
    """GPT-OSS style clamped SwiGLU on interleaved [glu, linear] pairs (fp32 math)."""
    x = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return _swiglu7(x[..., 0], x[..., 1])


def swiglu7_split(gate: mx.array, up: mx.array, out_dtype=BF16) -> mx.array:
    return _swiglu7(gate, up)


@mx.compile
def _rms_r(x: mx.array, eps: mx.array) -> mx.array:
    t = x.astype(F32)
    return mx.rsqrt(mx.mean(t * t, axis=-1, keepdims=True) + eps)


@mx.compile
def _rms_apply_f32(x: mx.array, r: mx.array, weight: mx.array) -> mx.array:
    return x.astype(F32) * r * (weight.astype(F32) + 1.0)


@mx.compile
def _rms_apply_bf16(x: mx.array, r: mx.array, weight: mx.array) -> mx.array:
    return (x.astype(F32) * r * (weight.astype(F32) + 1.0)).astype(BF16)


_EPS = {}

# fp32-output RMSNorms through mx.fast.rms_norm: same fp32 math, only the summation order differs
# (~4e-8 rel per norm). Off by default: the exact two-kernel path below is as fast on an M5.
FAST_FP32_NORM = False


def rms_norm(x: mx.array, weight: mx.array, eps: float = 1e-6, out_dtype=None) -> mx.array:
    """MAGI-2 RMSNorm: fp32 math, scale (weight + 1).

    Two compiled kernels (row factor, then scale) instead of one body: a single compiled body
    materialises the fp32 copy of x around the reduction; split, each part fuses. Same ops in the
    same order, bit-identical, 1.4-1.6x faster."""
    od = x.dtype if out_dtype is None else out_dtype
    if od == F32 and FAST_FP32_NORM:
        return mx.fast.rms_norm(x, weight.astype(F32) + 1.0, eps)
    e = _EPS.get(eps)
    if e is None:
        e = _EPS[eps] = mx.array(eps, F32)
    r = _rms_r(x, e)
    if od == F32:
        return _rms_apply_f32(x, r, weight)
    if od == BF16:
        return _rms_apply_bf16(x, r, weight)
    return _rms_apply_f32(x, r, weight).astype(od)


@dataclass
class Segments:
    """Modality segments of one packed sequence: [video | audio | text] (any may be empty)."""

    counts: Tuple[int, int, int]

    @property
    def total(self) -> int:
        return sum(self.counts)

    def bounds(self) -> List[Tuple[int, int, int]]:
        out, a = [], 0
        for m, n in enumerate(self.counts):
            out.append((a, a + n, m))
            a += n
        return out

    def in_chunk(self, start: int, end: int) -> List[Tuple[int, int, int]]:
        """[(local_start, local_end, modality)] pieces of the chunk [start, end)."""
        res = []
        for a, b, m in self.bounds():
            lo, hi = max(a, start), min(b, end)
            if hi > lo:
                res.append((lo - start, hi - start, m))
        return res


def mod_linear(x: mx.array, w: mx.array, pieces, num_mod: int) -> mx.array:
    """Grouped (per-modality) linear without bias. w: [num_mod * out, in]."""
    if num_mod == 1:
        return x @ w.T
    out = w.shape[0] // num_mod
    parts = []
    for a, b, m in pieces:
        parts.append(x[a:b] @ w[m * out:(m + 1) * out].T)
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


def mod_norm(x: mx.array, w: mx.array, pieces, num_mod: int, out_dtype=None, eps: float = 1e-6) -> mx.array:
    """Per-modality RMSNorm on the last axis (token axis 0). w: [num_mod * dim]."""
    if num_mod == 1:
        return rms_norm(x, w, eps, out_dtype)
    dim = w.shape[0] // num_mod
    parts = [rms_norm(x[a:b], w[m * dim:(m + 1) * dim], eps, out_dtype) for a, b, m in pieces]
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


# --------------------------------------------------------------------------------------------
# positions, time
# --------------------------------------------------------------------------------------------


def sinusoidal_embedding_1d(dim: int, position: mx.array) -> mx.array:
    position = position.astype(F32) * 1000.0
    half = dim // 2
    freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=F32) / half)
    args = position[:, None] * freqs[None]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


def _coords(shape, ref, offset=(0, 0, 0)):
    """(t, h, w, T, H, W, refT, refH, refW) for a T x H x W grid, as in ``get_coords``."""
    import numpy as np

    t, h, w = shape
    tt = np.arange(t, dtype=np.float32) + offset[0]
    hh = np.arange(h, dtype=np.float32) + offset[1]
    ww = np.arange(w, dtype=np.float32) + offset[2]
    g = np.stack(np.meshgrid(tt, hh, ww, indexing="ij"), -1).reshape(-1, 3)
    meta = np.broadcast_to(np.array([t, h, w, *ref], np.float32), (g.shape[0], 6))
    return np.concatenate([g, meta], -1)


def build_rope(video_thw: Tuple[int, int, int], audio_len: int, text_len: int, bands) -> Tuple[mx.array, mx.array]:
    """cos, sin [L, 48] for one packed sequence (ElementWiseFourierEmbed)."""
    import numpy as np

    t, h, w = video_thw
    parts = []
    if t * h * w:
        parts.append(_coords((t, h, w), (t, h, w)))
    if audio_len:
        parts.append(_coords((audio_len, 1, 1), ((audio_len - 1) // 8 + 1, 1, 1)))
    if text_len:
        parts.append(_coords((text_len, 1, 1), (1, 1, 1), offset=(-text_len, 0, 0)))
    c = np.concatenate(parts, 0).astype(np.float32)
    xyz, sizes, refs = c[:, :3], c[:, 3:6], c[:, 6:9]
    with np.errstate(divide="ignore", invalid="ignore"):
        scales = (refs - 1) / (sizes - 1)
    scales[(refs == 1) & (sizes == 1)] = 1
    assert np.isfinite(scales).all()
    centers = (sizes - 1) / 2
    centers[:, 0] = 0
    xyz = xyz - centers
    b = np.asarray(bands, np.float32)
    proj = xyz[:, :, None] * scales[:, :, None] * b[None, None, :]  # [L, 3, 16]
    sin = np.sin(proj).reshape(len(c), -1)
    cos = np.cos(proj).reshape(len(c), -1)
    return mx.array(cos), mx.array(sin)


@mx.compile
def _rope(x1, x2, c, s):
    return (x1 * c - x2 * s).astype(BF16), (x2 * c + x1 * s).astype(BF16)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """x: [L, H, D] fp32; cos/sin [L, 48] -> non-interleaved rotary on the first 96 dims, bf16 out."""
    d = cos.shape[-1]
    a, b = _rope(x[..., :d], x[..., d:2 * d], cos[:, None, :], sin[:, None, :])
    return mx.concatenate([a, b, x[..., 2 * d:].astype(BF16)], axis=-1)


# --------------------------------------------------------------------------------------------
# mHC
# --------------------------------------------------------------------------------------------

MHC_N = 4
MHC_SCALE = 1.0 / math.sqrt(MHC_N * 3072.0)


def _sinkhorn(h: mx.array, iters: int = 20, eps: float = 1e-12) -> mx.array:
    m = mx.exp(h - mx.max(h, axis=(-2, -1), keepdims=True))
    for _ in range(iters):
        m = m / (mx.sum(m, axis=-2, keepdims=True) + eps)
        m = m / (mx.sum(m, axis=-1, keepdims=True) + eps)
    return m


@mx.compile
def _mhc_from_h(h, a_pre, b_pre, a_post, b_post, a_res, b_res):
    c = h.shape[0]
    hp, hq, hr = h[:, :MHC_N], h[:, MHC_N:2 * MHC_N], h[:, 2 * MHC_N:]
    h_pre = mx.sigmoid(a_pre * MHC_SCALE * hp + b_pre[None])
    h_post = 2.0 * mx.sigmoid(a_post * MHC_SCALE * hq + b_post[None])
    hres = a_res * MHC_SCALE * hr.reshape(c, MHC_N, MHC_N) + b_res[None]
    h_res = _sinkhorn(hres)
    return h_pre.astype(BF16), h_post.astype(BF16), h_res.astype(BF16)


def mhc_coeffs(w: Dict[str, mx.array], s: mx.array, which: str, pieces, num_mod: int):
    """(h_pre [C,4] bf16, h_post [C,4] bf16, h_res [C,4,4] bf16) for 'attn' or 'mlp'."""
    c = s.shape[0]
    flat = s.reshape(c, -1)
    nrm = mod_norm(flat, w["mhc_norm.weight"], pieces, num_mod, out_dtype=F32)
    h = nrm @ w[f"mhc_phi_fused_{which}"]
    return _mhc_from_h(h, w[f"mhc_alpha_pre_{which}"], w[f"mhc_bias_pre_{which}"], w[f"mhc_alpha_post_{which}"],
                       w[f"mhc_bias_post_{which}"], w[f"mhc_alpha_res_{which}"], w[f"mhc_bias_res_{which}"])


# Inside mx.compile, slicing or reshaping an input stops elementwise fusion (the sliced value is
# materialised first, e.g. a whole fp32 copy of the streams). So the callers below pass views and
# the compiled bodies are pure broadcasting elementwise math: same ops, same rounding, 3-4x faster.


@mx.compile
def _mhc_pre(h0, h1, h2, h3, s0, s1, s2, s3):
    return (h0.astype(F32) * s0.astype(F32) + h1.astype(F32) * s1.astype(F32)
            + h2.astype(F32) * s2.astype(F32) + h3.astype(F32) * s3.astype(F32)).astype(BF16)


def mhc_pre(h_pre: mx.array, s: mx.array) -> mx.array:
    """sum_j h_pre[:, j] * s[:, j] in fp32 -> [C, 3072] bf16."""
    return _mhc_pre(h_pre[:, 0:1], h_pre[:, 1:2], h_pre[:, 2:3], h_pre[:, 3:4], s[:, 0], s[:, 1], s[:, 2], s[:, 3])


@mx.compile
def _mhc_post(s0, s1, s2, s3, out, hp, h0, h1, h2, h3):
    # s_j, out: [C, 1, D]; hp, h_j: [C, 4, 1]
    mixed = (h0.astype(F32) * s0.astype(F32) + h1.astype(F32) * s1.astype(F32)
             + h2.astype(F32) * s2.astype(F32) + h3.astype(F32) * s3.astype(F32))
    return (mixed + hp.astype(F32) * out.astype(F32)).astype(BF16)


def mhc_post(s: mx.array, out: mx.array, h_post: mx.array, h_res: mx.array) -> mx.array:
    """new streams [C, 4, D]: s'_i = sum_j h_res[:, i, j] s_j + h_post[:, i] * out (fp32 math)."""
    return _mhc_post(s[:, 0:1], s[:, 1:2], s[:, 2:3], s[:, 3:4], out[:, None, :], h_post[:, :, None],
                     h_res[:, :, 0:1], h_res[:, :, 1:2], h_res[:, :, 2:3], h_res[:, :, 3:4])


# --------------------------------------------------------------------------------------------
# MoE
# --------------------------------------------------------------------------------------------


@dataclass
class MoEConfig:
    num_heads: int = 12
    num_experts: int = 256
    top_k: int = 6
    d_head: int = 256
    d_expert: int = 1280
    route_scale: float = 4.9


@mx.compile
def _moe_combine6(y0, y1, y2, y3, y4, y5, p0, p1, p2, p3, p4, p5):
    acc = y0.astype(F32) * p0
    for yk, pk in ((y1, p1), (y2, p2), (y3, p3), (y4, p4), (y5, p5)):
        acc = acc + yk.astype(F32) * pk
    return acc.astype(BF16)


def _moe_combine(y, probs):
    """sum_k y[:, k] * probs[:, k] in fp32, left to right (same rounding as ``.sum(axis=1)``)."""
    K = y.shape[1]
    if K == 6:
        return _moe_combine6(*(y[:, k] for k in range(6)), *(probs[:, k:k + 1] for k in range(6)))
    acc = y[:, 0].astype(F32) * probs[:, 0:1]
    for k in range(1, K):
        acc = acc + y[:, k].astype(F32) * probs[:, k:k + 1]
    return acc.astype(BF16)


def moe_route(w: Dict[str, mx.array], xh: mx.array, cfg: MoEConfig):
    """Router: (idx [H, C, K] local expert ids, probs [H, C, K] fp32, already route-scaled)."""
    H, E, K, D = cfg.num_heads, cfg.num_experts, cfg.top_k, cfg.d_head
    gate = w["mlp.moe_mlp.gate"].reshape(H, E, D)  # fp32
    logits = mx.einsum("chd,hed->hce", xh.astype(F32), gate)
    scores = mx.sigmoid(logits)
    biased = scores + w["mlp.moe_mlp.router.expert_bias"].reshape(H, 1, E)
    idx = mx.argpartition(-biased, kth=K - 1, axis=-1)[..., :K]  # [H, C, K]
    probs = mx.take_along_axis(scores, idx, axis=-1)
    probs = probs / mx.maximum(mx.sum(mx.abs(probs), axis=-1, keepdims=True), 1e-12)
    return idx, probs * cfg.route_scale


def moe_head(w: Dict[str, mx.array], xh: mx.array, idx: mx.array, probs: mx.array, h: int,
             cfg: MoEConfig) -> mx.array:
    """Experts of one head. xh [H, C, D] (head-major), idx/probs [C, K] for head h -> [C, D] bf16.

    One head at a time keeps gather_qmm on that head's 256 experts only, which on Apple GPUs is
    ~1.6x faster than one call over all 3072 experts (same kernel, same rows: bit-identical)."""
    c = xh.shape[1]
    E, K, D = cfg.num_experts, cfg.top_k, cfg.d_head
    sl = slice(h * E, (h + 1) * E)
    flat = idx.reshape(-1)
    order = mx.argsort(flat)
    inv = mx.zeros_like(order)
    inv[order] = mx.arange(order.size, dtype=order.dtype)  # inverse permutation (scatter, no 2nd sort)
    xs = xh[h][order // K][:, None, :]  # [(C K), 1, D] sorted by expert
    es = flat[order]

    def gq(a, name):
        return mx.gather_qmm(a, w[f"mlp.moe.{name}.weight"][sl], w[f"mlp.moe.{name}.scales"][sl], rhs_indices=es,
                             transpose=True, mode="nvfp4", global_scale=w[f"mlp.moe.{name}.global_scale"][sl],
                             sorted_indices=True)

    hdn = swiglu7_split(gq(xs, "w_gate"), gq(xs, "w_up"))
    y = gq(hdn, "w_down")  # [(C K), 1, D]
    return _moe_combine(y[inv].reshape(c, K, D), probs)


def moe_forward(w: Dict[str, mx.array], x: mx.array, cfg: MoEConfig) -> mx.array:
    """x: [C, 3072] bf16 (split_linear output) -> [C, 3072] bf16."""
    c = x.shape[0]
    H, D = cfg.num_heads, cfg.d_head
    xh = x.reshape(c, H, D)
    idx, probs = moe_route(w, xh, cfg)
    xt = mx.contiguous(xh.transpose(1, 0, 2))  # [H, C, D]: contiguous rows for the per-head gathers
    outs = [moe_head(w, xt, idx[h], probs[h], h, cfg) for h in range(H)]
    return mx.concatenate(outs, axis=1)


# --------------------------------------------------------------------------------------------
# layer
# --------------------------------------------------------------------------------------------


@dataclass
class LayerSpec:
    index: int
    multimodal: bool
    moe: bool

    @property
    def num_mod(self) -> int:
        return 3 if self.multimodal else 1


def layer_specs(arch: dict) -> List[LayerSpec]:
    mm, moe = set(arch["mm_layers"]), set(arch["moe_layers"])
    return [LayerSpec(i, i in mm, i in moe) for i in range(arch["num_layers"])]


@dataclass
class SeqState:
    """One packed sequence (cond or uncond) flowing through the stack."""

    s: mx.array  # [L, 4, 3072] bf16 residual streams
    seg: Segments
    cos: mx.array
    sin: mx.array


def mlp_forward(w, spec: LayerSpec, x: mx.array, pieces, moe_cfg: MoEConfig) -> mx.array:
    if not spec.moe:
        h = mod_norm(x, w["mlp.pre_norm.weight"], pieces, spec.num_mod)
        h = mod_linear(h, w["mlp.up_gate_proj.weight"], pieces, spec.num_mod)
        h = swiglu7_interleaved(h)
        return mod_linear(h, w["mlp.down_proj.weight"], pieces, spec.num_mod)
    nrm = mod_norm(x, w["mlp.pre_norm.weight"], pieces, 3)
    moe_in = nrm @ w["mlp.split_linear.weight"].T
    moe_out = moe_forward(w, moe_in, moe_cfg)
    moe_out = moe_out @ w["mlp.merge_linear.weight"].T
    x1 = nrm @ w["mlp.shared_expert_fc1.weight"].T
    x2 = mod_linear(nrm, w["mlp.modality_specific_shared_expert_fc1.weight"], pieces, 3)
    # the reference applies SwiGLU7 to concat([x1, x2]); it is elementwise per pair, so per part
    y1 = swiglu7_interleaved(x1) @ w["mlp.shared_expert_fc2.weight"].T
    y2 = mod_linear(swiglu7_interleaved(x2), w["mlp.modality_specific_shared_expert_fc2.weight"], pieces, 3)
    return moe_out + (y1 + y2)


@mx.compile
def _gate_attn(o, g):
    return (o * mx.sigmoid(g)[:, :, None]).astype(BF16)


def layer_forward(
    w: Dict[str, mx.array],
    spec: LayerSpec,
    seq: SeqState,
    moe_cfg: MoEConfig,
    chunk: int = 8192,
    attn_chunk: int = 0,
    check: Optional[Callable[[], None]] = None,
    dbg: Optional[dict] = None,
) -> mx.array:
    """One transformer layer on one sequence; returns the new residual streams."""
    L = seq.s.shape[0]
    nm = spec.num_mod
    nh, hd = 24, 128
    sinks = w["attention.sinks"].reshape(-1)
    # phase A: q, k, v, gate for every token (chunked)
    qs, ks, vs, gs, hps, hrs = [], [], [], [], [], []
    for a in range(0, L, chunk):
        b = min(L, a + chunk)
        pieces = seq.seg.in_chunk(a, b)
        s = seq.s[a:b]
        h_pre, h_post, h_res = mhc_coeffs(w, s, "attn", pieces, nm)
        hps.append(h_post), hrs.append(h_res)  # tiny; reused after attention
        x = mhc_pre(h_pre, s)
        if dbg is not None:
            dbg.setdefault("attn_in", []).append(x)
        x = mod_norm(x, w["attention.pre_norm.weight"], pieces, nm)
        g = mod_linear(x, w["attention.linear_g.weight"], pieces, nm)
        qkv = mod_linear(x, w["attention.linear_qkv.weight"], pieces, nm)
        c = b - a
        q = qkv[:, :3072].reshape(c, nh, hd)
        k = qkv[:, 3072:6144].reshape(c, nh, hd)
        v = qkv[:, 6144:].reshape(c, nh, hd)
        q = mod_norm(q, w["attention.q_norm.weight"], pieces, nm, out_dtype=F32)
        k = mod_norm(k, w["attention.k_norm.weight"], pieces, nm, out_dtype=F32)
        q = apply_rope(q, seq.cos[a:b], seq.sin[a:b])
        k = apply_rope(k, seq.cos[a:b], seq.sin[a:b])
        qs.append(q), ks.append(k), vs.append(v), gs.append(g)
        mx.eval(qs[-1], ks[-1], vs[-1], gs[-1], hps[-1], hrs[-1])
        if check:
            check()
    q = mx.concatenate(qs, 0).transpose(1, 0, 2)[None]
    k = mx.concatenate(ks, 0).transpose(1, 0, 2)[None]
    v = mx.concatenate(vs, 0).transpose(1, 0, 2)[None]
    del qs, ks, vs
    scale = 1.0 / math.sqrt(hd)
    if attn_chunk and attn_chunk < L:
        outs = []
        for a in range(0, L, attn_chunk):
            o = mx.fast.scaled_dot_product_attention(q[:, :, a:a + attn_chunk], k, v, scale=scale,
                                                     sinks=sinks.astype(BF16))
            mx.eval(o)
            outs.append(o)
            if check:
                check()
        attn = mx.concatenate(outs, axis=2)
    else:
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks.astype(BF16))
    attn = attn[0].transpose(1, 0, 2)  # [L, 24, 128]
    mx.eval(attn)
    del q, k, v
    g = mx.concatenate(gs, 0)
    # phase C: rest of the layer (chunked)
    outs = []
    for ci, a in enumerate(range(0, L, chunk)):
        b = min(L, a + chunk)
        pieces = seq.seg.in_chunk(a, b)
        s = seq.s[a:b]
        h_post, h_res = hps[ci], hrs[ci]
        o = _gate_attn(attn[a:b], g[a:b]).reshape(b - a, nh * hd)
        o = mod_linear(o, w["attention.linear_proj.weight"], pieces, nm)
        if dbg is not None:
            dbg.setdefault("attn_out", []).append(o)
        s2 = mhc_post(s, o, h_post, h_res)
        h_pre, h_post, h_res = mhc_coeffs(w, s2, "mlp", pieces, nm)
        x = mhc_pre(h_pre, s2)
        y = mlp_forward(w, spec, x, pieces, moe_cfg)
        if dbg is not None:
            dbg.setdefault("mlp_in", []).append(x)
            dbg.setdefault("mlp_out", []).append(y)
        s3 = mhc_post(s2, y, h_post, h_res)
        mx.eval(s3)
        outs.append(s3)
        if check:
            check()
    if dbg is not None:
        for k in list(dbg):
            if isinstance(dbg[k], list):
                dbg[k] = mx.concatenate(dbg[k], 0)
    return mx.concatenate(outs, 0)


# --------------------------------------------------------------------------------------------
# adapters
# --------------------------------------------------------------------------------------------


def pre_adapter(aw: Dict[str, mx.array], video_tokens: mx.array, audio_tokens: mx.array, text_tokens: mx.array,
                t_video: float, t_audio: float) -> mx.array:
    """Embed the three modalities into the 12288-wide stream input and write the time embedding
    into channels [0, 64). Returns [L, 4, 3072] bf16."""
    parts = []
    if video_tokens.shape[0]:
        parts.append(video_tokens.astype(F32) @ aw["pre_adapter.video_embedder.weight"].T + aw["pre_adapter.video_embedder.bias"])
    if audio_tokens.shape[0]:
        parts.append(audio_tokens.astype(F32) @ aw["pre_adapter.audio_embedder.weight"].T + aw["pre_adapter.audio_embedder.bias"])
    if text_tokens.shape[0]:
        parts.append(text_tokens.astype(F32) @ aw["pre_adapter.text_embedder.weight"].T + aw["pre_adapter.text_embedder.bias"])
    x = mx.concatenate(parts, 0)
    nv, na, nt = video_tokens.shape[0], audio_tokens.shape[0], text_tokens.shape[0]
    tt = mx.concatenate([mx.full((nv,), t_video, F32), mx.full((na,), t_audio, F32), mx.zeros((nt,), F32)])
    temb = sinusoidal_embedding_1d(64, tt)
    x = mx.concatenate([temb, x[:, 64:]], axis=-1)
    return x.astype(BF16).reshape(x.shape[0], MHC_N, -1)


def post_adapter(aw: Dict[str, mx.array], s: mx.array, seg: Segments) -> Tuple[mx.array, mx.array]:
    nv, na, _ = seg.counts
    x = s.reshape(s.shape[0], -1)
    v = rms_norm(x[:nv].astype(F32), aw["post_adapter.final_norm_video.weight"]) @ aw["post_adapter.final_linear_video.weight"].T
    a = rms_norm(x[nv:nv + na].astype(F32), aw["post_adapter.final_norm_audio.weight"]) @ aw["post_adapter.final_linear_audio.weight"].T
    return v, a


# --------------------------------------------------------------------------------------------
# whole model
# --------------------------------------------------------------------------------------------


class LayerSource:
    """Gives the weight dict of layer i. Subclasses: resident (all loaded) or streamed."""

    def layer(self, i: int):  # context manager yielding dict
        raise NotImplementedError

    def close(self):
        pass


class Magi2Preview:
    def __init__(self, arch: dict, adapters: Dict[str, mx.array], layers: LayerSource,
                 chunk: int = 8192, attn_chunk: int = 0):
        self.arch = arch
        self.aw = adapters
        self.layers = layers
        self.specs = layer_specs(arch)
        m = arch["moe"]
        self.moe_cfg = MoEConfig(m["num_heads"], m["num_experts"], m["top_k"], m["d_head"], m["d_expert"],
                                 m["route_scale"])
        self.chunk = chunk
        self.attn_chunk = attn_chunk

    def forward(self, seqs: List[SeqState], check=None, on_layer=None) -> List[mx.array]:
        """Run every layer on every sequence (cond + uncond share each layer's weights)."""
        for spec in self.specs:
            with self.layers.layer(spec.index) as w:
                for sq in seqs:
                    sq.s = layer_forward(w, spec, sq, self.moe_cfg, self.chunk, self.attn_chunk, check)
            if on_layer:
                on_layer(spec.index)
        return [sq.s for sq in seqs]
