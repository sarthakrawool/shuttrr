"""Pure MLX implementation of the MAGI-2 482B Diffusion Transformer with SSD expert streaming.

Matches ``SandAI-org/MAGI-2`` (``inference/model/magi2.py``) tensor-for-tensor while running:
- Native Metal ``mx.fast.scaled_dot_product_attention(..., sinks=...)`` for GQA with attention sinks
- Native Metal ``mx.gather_qmm`` (``mxfp4`` / ``affine`` / ``nvfp4``) for MultiHeadMoE
- Chunked token execution inside MoE and HyperConnection to keep activation memory bounded
- Double-buffered ``F_NOCACHE`` SSD streaming for non-resident MoE layers
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import ModelConfig, MoEConfig, QuantConfig
from .ssd_store import DoubleBufferedExpertStreamer, ExpertBundle, load_safetensors_nocache

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3

# Optional stage profiler (MAGI2FULL_PROFILE=1). Adds synchronization points so the time split
# between attention, routed MoE, shared experts, mHC and SSD acquire/release is measured, not guessed.
_PROFILE = os.environ.get("MAGI2FULL_PROFILE", "") not in ("", "0")
_PROF: Dict[str, float] = {}
_PROF_N: Dict[str, int] = {}


def _prof_add(key: str, dt: float) -> None:
    if _PROFILE:
        _PROF[key] = _PROF.get(key, 0.0) + dt
        _PROF_N[key] = _PROF_N.get(key, 0) + 1


def _prof_since(key: str, t0: float) -> float:
    now = time.perf_counter()
    _prof_add(key, now - t0)
    return now


class ForwardContext:
    """Modality-sorted permutation and slice boundaries for one forward pass."""

    def __init__(self, modality: mx.array, valid: int) -> None:
        mod_np = np.asarray(modality, dtype=np.int64)
        perm_np = np.argsort(mod_np, kind="stable").astype(np.int32)
        inv_perm_np = np.argsort(perm_np).astype(np.int32)
        counts = np.bincount(mod_np, minlength=NUM_MODALITY).tolist()
        self.perm = mx.array(perm_np)
        self.inv_perm = mx.array(inv_perm_np)
        self.sizes: list[int] = [int(c) for c in counts]
        self.valid = int(valid)
        self.identity = bool(np.array_equal(perm_np, np.arange(mod_np.size, dtype=np.int32)))


def _split_by_sizes(x: mx.array, sizes: list[int]) -> list[mx.array]:
    out = []
    start = 0
    for s in sizes:
        end = start + s
        out.append(x[start:end])
        start = end
    return out


@mx.compile
def _rms_norm_f32(x: mx.array, eps: float) -> mx.array:
    t = x.astype(mx.float32)
    return t * mx.rsqrt(mx.mean(t * t, axis=-1, keepdims=True) + eps)


@mx.compile
def _rms_norm_weighted(x: mx.array, w: mx.array, eps: float) -> mx.array:
    t = x.astype(mx.float32)
    t = t * mx.rsqrt(mx.mean(t * t, axis=-1, keepdims=True) + eps)
    return t * w


def rms_norm(
    x: mx.array,
    weight: Optional[mx.array],
    sizes: list[int],
    eps: float,
    out_dtype: mx.Dtype,
) -> mx.array:
    """RMSNorm over last dim with optional per-modality weights on modality-sorted rows."""
    if weight is None:
        return _rms_norm_f32(x, eps).astype(out_dtype)
    w = weight.astype(mx.float32).reshape(-1, x.shape[-1])
    if w.shape[0] == 1:
        return _rms_norm_weighted(x, w, eps).astype(out_dtype)
    t = x.astype(mx.float32)
    t = t * mx.rsqrt(mx.mean(t * t, axis=-1, keepdims=True) + eps)
    chunks = _split_by_sizes(t, sizes)
    scaled = []
    for m, chunk in enumerate(chunks):
        if chunk.shape[0] == 0:
            continue
        wm = w[m].reshape(*([1] * (t.ndim - 1)), x.shape[-1])
        scaled.append(chunk * wm)
    return mx.concatenate(scaled, axis=0).astype(out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[mx.Dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.eps = eps
        self.weight = mx.ones((num_modality * dim,), dtype=mx.float32)

    def __call__(self, x: mx.array, sizes: list[int]) -> mx.array:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """Bias-free linear with one weight matrix per modality over modality-sorted rows.

    Supports optional in-memory 8-bit affine quantization (``quantize_weights``) to halve
    dense weight RAM (~37 GB -> ~19 GB) and accelerate dense projections on Apple Silicon.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: mx.Dtype = mx.bfloat16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = mx.zeros((num_modality * out_features, in_features), dtype=dtype)
        self._q_bits: int = 0
        self._q_group_size: int = 64
        self._q_weights: Optional[list[tuple[mx.array, mx.array, mx.array]]] = None

    def quantize_in_memory(self, bits: int = 8, group_size: int = 64) -> int:
        """Replace BF16 weight with per-modality quantized weights. Returns bytes saved."""
        if bits not in (4, 8) or self.weight.dtype != mx.bfloat16 or (self.in_features % group_size) != 0:
            return 0
        orig_bytes = self.weight.nbytes
        w3 = self.weight.reshape(self.num_modality, self.out_features, self.in_features)
        qlist = []
        new_bytes = 0
        for m in range(self.num_modality):
            wq, sc, bi = mx.quantize(w3[m], group_size=group_size, bits=bits, mode="affine")
            mx.eval(wq, sc, bi)
            qlist.append((wq, sc, bi))
            new_bytes += wq.nbytes + sc.nbytes + bi.nbytes
        self._q_bits = bits
        self._q_group_size = group_size
        self._q_weights = qlist
        # Release the original BF16 tensor
        self.weight = mx.zeros((1,), dtype=mx.bfloat16)
        return max(0, orig_bytes - new_bytes)

    def __call__(self, x: mx.array, sizes: Optional[list[int]] = None) -> mx.array:
        if self._q_weights is not None:
            if self.num_modality == 1:
                wq, sc, bi = self._q_weights[0]
                return mx.quantized_matmul(
                    x, wq, sc, bi, transpose=True, group_size=self._q_group_size, bits=self._q_bits, mode="affine"
                )
            assert sizes is not None
            chunks = _split_by_sizes(x, sizes)
            outs = []
            for i, rows in enumerate(chunks):
                if rows.shape[0] > 0:
                    wq, sc, bi = self._q_weights[i]
                    outs.append(
                        mx.quantized_matmul(
                            rows,
                            wq,
                            sc,
                            bi,
                            transpose=True,
                            group_size=self._q_group_size,
                            bits=self._q_bits,
                            mode="affine",
                        )
                    )
            if not outs:
                return mx.zeros((0, self.out_features), dtype=x.dtype)
            return mx.concatenate(outs, axis=0)

        if self.num_modality == 1:
            return x @ self.weight.T
        assert sizes is not None
        w = self.weight.reshape(self.num_modality, self.out_features, self.in_features)
        chunks = _split_by_sizes(x, sizes)
        outs = []
        for i, rows in enumerate(chunks):
            if rows.shape[0] > 0:
                outs.append(rows @ w[i].T)
        if not outs:
            return mx.zeros((0, self.out_features), dtype=x.dtype)
        return mx.concatenate(outs, axis=0)


@mx.compile
def _attn_gate_apply(out: mx.array, gate: mx.array) -> mx.array:
    return (out.astype(mx.float32) * gate[..., None]).astype(mx.bfloat16)


@mx.compile
def swiglu7_pair(gate: mx.array, linear: mx.array) -> mx.array:
    """Fused clamped SwiGLU in fp32 matching SandAI MAGI-2."""
    gate_f = mx.minimum(gate.astype(mx.float32), 7.0)
    lin_f = mx.clip(linear.astype(mx.float32), -7.0, 7.0)
    return gate_f * mx.sigmoid(1.702 * gate_f) * (lin_f + 1.0)


def swiglu7(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return swiglu7_pair(x[..., :half], x[..., half:])


@mx.compile
def apply_rope(x: mx.array, rope: mx.array) -> mx.array:
    """Rotate the first ``rope.shape[-1]`` channels of ``x`` [S, H, D] by [sin | cos]."""
    half = rope.shape[-1] // 2
    rope_f = rope.astype(mx.float32)[:, None, :]
    sin = rope_f[..., :half]
    cos = rope_f[..., half:]
    xf = x.astype(mx.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half : 2 * half]
    rest = xf[..., 2 * half :]
    rot = mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], axis=-1)
    return rot.astype(mx.bfloat16)


_ATTN_QUERY_CHUNK = int(os.environ.get("MAGI2FULL_ATTN_CHUNK", "8192") or 0)
_ROUTE_TOKEN_CHUNK = int(os.environ.get("MAGI2FULL_ROUTE_CHUNK", "0") or 0)


def attention_with_sinks_qk(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    sinks: mx.array,
) -> mx.array:
    """Query-block attention against the full valid key/value sequence (t2v identity order)."""
    D = q.shape[-1]
    qv = mx.transpose(q, (1, 0, 2))[None, ...]
    kv = mx.transpose(k, (1, 0, 2))[None, ...]
    vv = mx.transpose(v, (1, 0, 2))[None, ...]
    out_v = mx.fast.scaled_dot_product_attention(
        qv, kv, vv, scale=D**-0.5, sinks=sinks.astype(q.dtype)
    )
    return mx.transpose(out_v[0], (1, 0, 2))


def attention_with_sinks(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    sinks: mx.array,
    valid: int,
) -> mx.array:
    """GQA softmax attention with attention sinks using native MLX SDPA."""
    S, H, D = q.shape
    qv = mx.transpose(q[:valid], (1, 0, 2))[None, ...]  # [1, H, valid, D]
    kv = mx.transpose(k[:valid], (1, 0, 2))[None, ...]  # [1, G, valid, D]
    vv = mx.transpose(v[:valid], (1, 0, 2))[None, ...]  # [1, G, valid, D]
    out_v = mx.fast.scaled_dot_product_attention(
        qv,
        kv,
        vv,
        scale=D**-0.5,
        sinks=sinks.astype(q.dtype),
    )
    out_v = mx.transpose(out_v[0], (1, 0, 2))  # [valid, H, D]
    if S > valid:
        pad = mx.zeros((S - valid, H, D), dtype=q.dtype)
        return mx.concatenate([out_v, pad], axis=0)
    return out_v


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.num_modality = num_modality
        self.head_dim = D
        self.q_size = self.num_heads_q * D
        self.kv_size = self.num_heads_kv * D

        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=mx.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality, dtype=mx.bfloat16)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality, dtype=mx.bfloat16)
        self.sinks = mx.zeros((self.num_heads_q,), dtype=mx.float32)
        self.q_norm = RMSNorm(D, num_modality, out_dtype=mx.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=mx.float32)

    def __call__(self, x: mx.array, rope: mx.array, ctx: ForwardContext) -> mx.array:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        t0 = time.perf_counter()
        x = self.pre_norm(x, ctx.sizes)
        g = self.linear_g(x.astype(mx.float32), ctx.sizes)
        qkv = self.linear_qkv(x, ctx.sizes)
        if _PROFILE:
            mx.eval(g, qkv)
        t0 = _prof_since("attn_qkv_proj", t0)
        q = qkv[:, : self.q_size]
        k = qkv[:, self.q_size : self.q_size + self.kv_size]
        v = qkv[:, self.q_size + self.kv_size :]

        if (_ATTN_QUERY_CHUNK and ctx.identity and self.num_modality == 1
                and rows == ctx.valid and rows > _ATTN_QUERY_CHUNK):
            # 720p-long sequences: attend query blocks against the full K/V so the fp32 norm/rope
            # and gate epilogue temporaries stay block-sized instead of [T, H, D] sized.
            k_full = apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes), rope)
            v_full = v.reshape(rows, G, D)
            gate = mx.sigmoid(g).reshape(rows, H)
            outs: list[mx.array] = []
            q_all = q.reshape(rows, H, D)
            for start in range(0, rows, _ATTN_QUERY_CHUNK):
                end = min(rows, start + _ATTN_QUERY_CHUNK)
                qn = apply_rope(self.q_norm(q_all[start:end], ctx.sizes), rope[start:end])
                oc = attention_with_sinks_qk(qn, k_full, v_full, self.sinks)
                if _PROFILE:
                    mx.eval(oc)
                t0 = _prof_since("attn_core", t0)
                op = self.linear_proj(_attn_gate_apply(oc, gate[start:end]).reshape(end - start, H * D),
                                      ctx.sizes)
                mx.eval(op)
                outs.append(op)
                if _PROFILE:
                    t0 = _prof_since("attn_out_proj", t0)
            return mx.concatenate(outs, axis=0)

        q = apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
        k = apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
        v = v.reshape(rows, G, D)[ctx.inv_perm]

        out = attention_with_sinks(q, k, v, self.sinks, ctx.valid)
        if _PROFILE:
            mx.eval(out)
        t0 = _prof_since("attn_core", t0)
        gate = mx.sigmoid(g).reshape(rows, H)
        out = _attn_gate_apply(out[ctx.perm], gate).reshape(rows, H * D)
        out = self.linear_proj(out, ctx.sizes)
        if _PROFILE:
            mx.eval(out)
        _prof_since("attn_out_proj", t0)
        return out


class DenseMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality, dtype=mx.bfloat16)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality, dtype=mx.bfloat16)

    def __call__(self, x: mx.array, ctx: ForwardContext) -> mx.array:
        x = self.pre_norm(x, ctx.sizes)
        return self.down_proj(swiglu7(self.gate_up_proj(x, ctx.sizes)).astype(x.dtype), ctx.sizes)


class Router(nn.Module):
    def __init__(self, total_experts: int, d_head: int) -> None:
        super().__init__()
        self.weight = mx.zeros((total_experts, d_head), dtype=mx.float32)
        self.expert_bias = mx.zeros((total_experts,), dtype=mx.float32)


class MultiHeadMoE(nn.Module):
    """Multi-head routed MoE executing on SSD-streamed or resident quantized expert bundles."""

    def __init__(
        self,
        hidden: int,
        config: MoEConfig,
        quant: QuantConfig,
        token_chunk: int = 16384,
    ) -> None:
        super().__init__()
        if hidden % config.num_heads != 0:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.num_heads = config.num_heads
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.route_scale = config.route_scale
        self.d_head = hidden // config.num_heads
        self.d_expert = config.expert_intermediate_size
        self.quant = quant
        self.token_chunk = token_chunk

        total_e = self.num_heads * self.num_experts
        self.router = Router(total_e, self.d_head)

    def _route_full(self, x: mx.array) -> tuple[mx.array, mx.array]:
        """x [S, H, d] -> (probs [H, S, K], ids [H, S, K])."""
        H, E, d = self.num_heads, self.num_experts, self.d_head
        gate = self.router.weight.reshape(H, E, d).astype(mx.float32)
        # x: [S, H, d] -> transpose to [H, S, d] for batched matmul [H, S, d] @ [H, d, E] -> [H, S, E]
        xh = mx.transpose(x.astype(mx.float32), (1, 0, 2))
        logits = mx.matmul(xh, mx.transpose(gate, (0, 2, 1)))
        scores = mx.sigmoid(logits)
        biased = scores + self.router.expert_bias.reshape(H, 1, E).astype(mx.float32)
        # argpartition is O(E) and exact for top-k weighted sum
        k = self.top_k
        ids = mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k]
        picked = mx.take_along_axis(scores, ids, axis=-1)
        denom = mx.maximum(mx.sum(picked, axis=-1, keepdims=True), 1e-12)
        probs = (picked / denom) * self.route_scale
        return probs, ids.astype(mx.uint32)

    def _route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        # Routing logits/softmax/biases are [H, S, E] fp32 (several hundred MB per slice at
        # 720p), so process tokens in bounded slices; top-k per token is independent of the
        # slice, so routing is exact vs the full-sequence path.
        S = x.shape[0]
        chunk = _ROUTE_TOKEN_CHUNK or getattr(self, "route_chunk", 16384)
        if not chunk or S <= chunk:
            return self._route_full(x)
        probs_parts: list[mx.array] = []
        ids_parts: list[mx.array] = []
        for start in range(0, S, chunk):
            p, i = self._route_full(x[start : min(S, start + chunk)])
            probs_parts.append(p)
            ids_parts.append(i)
        return mx.concatenate(probs_parts, axis=1), mx.concatenate(ids_parts, axis=1)

    def _run_head_chunk(
        self,
        xh: mx.array,
        probs_h: mx.array,
        ids_h: mx.array,
        w_gu: mx.array,
        s_gu: Optional[mx.array],
        b_gu: Optional[mx.array],
        w_dn: mx.array,
        s_dn: Optional[mx.array],
        b_dn: Optional[mx.array],
    ) -> mx.array:
        """Compute one head chunk [S, d] using sorted pre-gather NAX gather_qmm (~6x-17x faster on M5 Max)."""
        S, d = xh.shape
        K = self.top_k
        f = self.d_expert
        if s_gu is not None:
            if S >= 16:
                flat = ids_h.reshape(-1)
                order = mx.argsort(flat)
                # order is a permutation. Invert large batches with one unique write per slot.
                if order.size >= 4600:
                    inv_order = mx.zeros_like(order)
                    inv_order[order] = mx.arange(order.size, dtype=order.dtype)
                else:
                    inv_order = mx.argsort(order)
                rhs = flat[order]
                xs = xh[order // K][:, None, :]
                gu = mx.gather_qmm(
                    xs,
                    w_gu,
                    s_gu,
                    b_gu,
                    rhs_indices=rhs,
                    transpose=True,
                    sorted_indices=True,
                    group_size=self.quant.group_size,
                    bits=self.quant.bits,
                    mode=self.quant.mode,
                )
                hid = swiglu7_pair(gu[..., :f], gu[..., f:]).astype(xh.dtype)
                y = mx.gather_qmm(
                    hid,
                    w_dn,
                    s_dn,
                    b_dn,
                    rhs_indices=rhs,
                    transpose=True,
                    sorted_indices=True,
                    group_size=self.quant.group_size,
                    bits=self.quant.bits,
                    mode=self.quant.mode,
                ).squeeze(1)
                y = y[inv_order].reshape(S, K, d)
            else:
                gu = mx.gather_qmm(
                    xh[:, None, None, :],
                    w_gu,
                    s_gu,
                    b_gu,
                    rhs_indices=ids_h,
                    transpose=True,
                    group_size=self.quant.group_size,
                    bits=self.quant.bits,
                    mode=self.quant.mode,
                ).squeeze(-2)
                hid = swiglu7_pair(gu[..., :f], gu[..., f:]).astype(xh.dtype)
                y = mx.gather_qmm(
                    hid[:, :, None, :],
                    w_dn,
                    s_dn,
                    b_dn,
                    rhs_indices=ids_h,
                    transpose=True,
                    group_size=self.quant.group_size,
                    bits=self.quant.bits,
                    mode=self.quant.mode,
                ).squeeze(-2)
        else:
            # Unquantized BF16 reference path (used for exact parity testing)
            gu = mx.gather_mm(
                xh[:, None, None, :],
                mx.swapaxes(w_gu, -1, -2),
                rhs_indices=ids_h,
            ).squeeze(-2)
            hid = swiglu7_pair(gu[..., :f], gu[..., f:]).astype(xh.dtype)
            y = mx.gather_mm(
                hid[:, :, None, :],
                mx.swapaxes(w_dn, -1, -2),
                rhs_indices=ids_h,
            ).squeeze(-2)
        return mx.sum(y.astype(mx.float32) * probs_h[..., None], axis=1).astype(xh.dtype)

    def __call__(self, x: mx.array, bundle: ExpertBundle) -> mx.array:
        S = x.shape[0]
        H, E, d = self.num_heads, self.num_experts, self.d_head
        t0 = time.perf_counter()
        heads = x.reshape(S, H, d)
        probs, ids = self._route(heads)
        if _PROFILE:
            mx.eval(probs, ids)
        t0 = _prof_since("moe_route", t0)
        _prof_add("moe_head_calls", 0.0)
        _PROF_N["moe_head_calls"] = _PROF_N.get("moe_head_calls", 0) + H

        head_outs = []
        chunk = self.token_chunk
        for h in range(H):
            lo, hi = h * E, (h + 1) * E
            w_gu = bundle.w_gate_up[lo:hi]
            s_gu = None if bundle.w_gate_up_scales is None else bundle.w_gate_up_scales[lo:hi]
            b_gu = None if bundle.w_gate_up_biases is None else bundle.w_gate_up_biases[lo:hi]
            w_dn = bundle.w_down[lo:hi]
            s_dn = None if bundle.w_down_scales is None else bundle.w_down_scales[lo:hi]
            b_dn = None if bundle.w_down_biases is None else bundle.w_down_biases[lo:hi]

            if S <= chunk:
                out_h = self._run_head_chunk(heads[:, h, :], probs[h], ids[h], w_gu, s_gu, b_gu, w_dn, s_dn, b_dn)
            else:
                parts = []
                for start in range(0, S, chunk):
                    end = min(S, start + chunk)
                    p = self._run_head_chunk(
                        heads[start:end, h, :],
                        probs[h, start:end],
                        ids[h, start:end],
                        w_gu,
                        s_gu,
                        b_gu,
                        w_dn,
                        s_dn,
                        b_dn,
                    )
                    parts.append(p)
                out_h = mx.concatenate(parts, axis=0)
            head_outs.append(out_h)
            # Evaluate every 4 heads to cap intermediate Metal memory on long sequences.
            if (h + 1) % 4 == 0:
                mx.eval(*head_outs[-4:])
                t0 = _prof_since("moe_experts_compute", t0)
        out = mx.concatenate(head_outs, axis=-1)
        if _PROFILE:
            mx.eval(out)
            _prof_since("moe_experts_compute", t0)
            _PROF_N["moe_token_chunk_calls"] = _PROF_N.get("moe_token_chunk_calls", 0) + ((S + chunk - 1) // chunk)
        return out


class MoELayer(nn.Module):
    def __init__(self, config: ModelConfig, quant: QuantConfig, token_chunk: int = 16384) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid, dtype=mx.bfloat16)
        self.merge_linear = GroupedLinear(mid, hidden, dtype=mx.bfloat16)
        self.moe_mlp = MultiHeadMoE(mid, moe, quant=quant, token_chunk=token_chunk)
        shared = moe.shared_expert_intermediate_size
        specific = moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared, dtype=mx.bfloat16)
        self.shared_down_proj = GroupedLinear(shared, hidden, dtype=mx.bfloat16)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY, dtype=mx.bfloat16)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY, dtype=mx.bfloat16)

    def __call__(self, x: mx.array, ctx: ForwardContext, bundle: ExpertBundle) -> mx.array:
        t0 = time.perf_counter()
        x = self.pre_norm(x, ctx.sizes)
        x_in = self.split_linear(x)
        if _PROFILE:
            mx.eval(x_in)
        t0 = _prof_since("moe_split_linear", t0)
        routed = self.moe_mlp(x_in, bundle)
        if _PROFILE:
            mx.eval(routed)
        t0 = _prof_since("moe_routed_total", t0)
        routed = self.merge_linear(routed)
        if _PROFILE:
            mx.eval(routed)
        t0 = _prof_since("moe_merge_linear", t0)
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x)).astype(x.dtype))
        if _PROFILE:
            mx.eval(shared)
        t0 = _prof_since("moe_shared", t0)
        specific = swiglu7(self.modality_gate_up_proj(x, ctx.sizes)).astype(x.dtype)
        specific = self.modality_down_proj(specific, ctx.sizes)
        if _PROFILE:
            mx.eval(specific)
        t0 = _prof_since("moe_modality", t0)
        out = routed + (shared + specific)
        if _PROFILE:
            mx.eval(out)
            _prof_since("moe_add", t0)
        return out


@mx.compile
def _hc_pre_chunk(s: mx.array, w: mx.array, bias: mx.array, norm_eps: float, sink_eps: float):
    T, n, c = s.shape
    flat = s.reshape(T, n * c).astype(mx.float32)
    x = flat * mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + norm_eps)
    h = x @ w.T + bias
    w_pre = mx.sigmoid(h[:, :n]).astype(s.dtype).astype(mx.float32)
    mixed = mx.sum(w_pre[..., None] * s.astype(mx.float32), axis=1)
    h_post = (2.0 * mx.sigmoid(h[:, n : 2 * n])).astype(s.dtype)
    res_3d = h[:, 2 * n :].reshape(T, n, n)
    m = mx.softmax(res_3d, axis=-1) + sink_eps
    for _ in range(20):
        m = m / (mx.sum(m, axis=-2, keepdims=True) + sink_eps)
        m = m / (mx.sum(m, axis=-1, keepdims=True) + sink_eps)
    return h_post, m.astype(s.dtype), mixed.astype(s.dtype)


@mx.compile
def _mhc_pre_mix(s: mx.array, w_pre: mx.array, h_post: mx.array, m: mx.array):
    w = w_pre.astype(mx.float32)
    mixed = mx.sum(w[..., None] * s.astype(mx.float32), axis=1)
    return h_post.astype(s.dtype), m.astype(s.dtype), mixed.astype(s.dtype)


@mx.compile
def _mhc_post_chunk(s: mx.array, out: mx.array, h_post: mx.array, h_res: mx.array) -> mx.array:
    spread = h_post.astype(mx.float32)[..., None] * out.astype(mx.float32)[:, None, :]
    mixed = mx.matmul(h_res.astype(mx.float32), s.astype(mx.float32))
    return (mixed + spread).astype(s.dtype)


@mx.compile
def _sinkhorn_20(res_3d: mx.array) -> mx.array:
    eps = 1e-12
    m = mx.softmax(res_3d, axis=-1) + eps
    for _ in range(20):
        m = m / (mx.sum(m, axis=-2, keepdims=True) + eps)
        m = m / (mx.sum(m, axis=-1, keepdims=True) + eps)
    return m


class HyperConnection(nn.Module):
    """Manifold-constrained hyper-connection with compiled 20-step Sinkhorn mixing."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=mx.float32)
        self.bias = mx.zeros((2 * n + n * n,), dtype=mx.float32)

    def pre(self, s: mx.array, ctx: ForwardContext, chunk: int = 0) -> tuple[mx.array, mx.array, mx.array]:
        T, n = s.shape[0], self.n
        if chunk and T > chunk and self.proj._q_weights is None:
            # Chunk the pre-mix so the full fp32 [T, n*c] copy (GBs at 720p) never exists; compile
            # one chunk (norm + projection + sinkhorn + mix) to keep the small per-chunk ops fused.
            w3 = self.proj.weight.reshape(self.proj.num_modality, self.proj.out_features, self.proj.in_features)
            if self.proj.num_modality > 1:
                s_blocks = _split_by_sizes(s, ctx.sizes)
                w_blocks = [w3[m] for m in range(self.proj.num_modality)]
            else:
                s_blocks = [s]
                w_blocks = [w3[0]]
            hp_parts: list[mx.array] = []
            m_parts: list[mx.array] = []
            mix_parts: list[mx.array] = []
            for sb, wb in zip(s_blocks, w_blocks):
                for start in range(0, sb.shape[0], chunk):
                    hp, mm, mix = _hc_pre_chunk(sb[start : start + chunk], wb, self.bias, 1e-6, 1e-12)
                    hp_parts.append(hp)
                    m_parts.append(mm)
                    mix_parts.append(mix)
            return (mx.concatenate(hp_parts, axis=0), mx.concatenate(m_parts, axis=0),
                    mx.concatenate(mix_parts, axis=0))
        flat = s.reshape(T, -1)
        x = rms_norm(flat, None, [], 1e-6, mx.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        pre = h[:, :n]
        post = h[:, n : 2 * n]
        res = h[:, 2 * n :]

        m = _sinkhorn_20(res.reshape(T, n, n))

        w_pre = mx.sigmoid(pre).astype(s.dtype)
        h_post = (2.0 * mx.sigmoid(post)).astype(s.dtype)
        h_post, m, mixed = _mhc_pre_mix(s, w_pre, h_post, m.astype(s.dtype))
        return h_post, m, mixed

    @staticmethod
    def post(s: mx.array, out: mx.array, h_post: mx.array, h_res: mx.array, chunk: int = 8192) -> mx.array:
        T = s.shape[0]
        if T <= chunk:
            return _mhc_post_chunk(s, out, h_post, h_res)
        parts = []
        for start in range(0, T, chunk):
            end = min(T, start + chunk)
            parts.append(_mhc_post_chunk(s[start:end], out[start:end], h_post[start:end], h_res[start:end]))
        return mx.concatenate(parts, axis=0)


class TransformerLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        quant: QuantConfig,
        moe_token_chunk: int = 16384,
        mhc_token_chunk: int = 8192,
    ) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.layer_idx = layer_idx
        self.n = n
        self.is_moe = layer_idx in config.moe_config.moe_layers
        self.mhc_token_chunk = mhc_token_chunk

        self.attention = Attention(config, num_modality)
        if self.is_moe:
            self.mlp: nn.Module = MoELayer(config, quant=quant, token_chunk=moe_token_chunk)
        else:
            self.mlp = DenseMLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def __call__(
        self,
        x: mx.array,
        rope: mx.array,
        ctx: ForwardContext,
        bundle: Optional[ExpertBundle] = None,
    ) -> mx.array:
        t0 = time.perf_counter()
        s = x.reshape(x.shape[0], self.n, -1)
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx, chunk=self.mhc_token_chunk)
        if _PROFILE:
            mx.eval(h_post, h_res, inp)
        t0 = _prof_since("mhc_pre", t0)
        attn = self.attention(inp, rope, ctx)
        if _PROFILE:
            mx.eval(attn)
            t0 = _prof_since("attention_total", t0)
        s = HyperConnection.post(s, attn, h_post, h_res, chunk=self.mhc_token_chunk)
        if _PROFILE:
            mx.eval(s)
        t0 = _prof_since("mhc_post", t0)
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx, chunk=self.mhc_token_chunk)
        if _PROFILE:
            mx.eval(h_post, h_res, inp)
        t0 = _prof_since("mhc_pre", t0)
        if self.is_moe:
            assert bundle is not None, f"MoE layer {self.layer_idx} requires an ExpertBundle"
            mlp_out = self.mlp(inp, ctx, bundle)
        else:
            mlp_out = self.mlp(inp, ctx)
        if _PROFILE:
            mx.eval(mlp_out)
        t0 = _prof_since("moe_mlp_total" if self.is_moe else "dense_mlp_total", t0)
        s = HyperConnection.post(s, mlp_out, h_post, h_res, chunk=self.mhc_token_chunk)
        if _PROFILE:
            mx.eval(s)
        s = s.reshape(x.shape[0], -1)
        if _PROFILE:
            mx.eval(s)
            _prof_since("mhc_post", t0)
        return s


def _freq_bands(num_bands: int) -> mx.array:
    exponent = mx.arange(0, num_bands, dtype=mx.float32) / float(num_bands)
    return 1.0 / (10000.0**exponent)


class FourierRope:
    """[sin | cos] RoPE features for 3-axis or 4-axis multimodal coordinates."""

    def __init__(self, head_dim: int, multimodal: bool) -> None:
        self.head_dim = head_dim
        self.multimodal = multimodal
        self.bands = _freq_bands(head_dim // 8)

    def __call__(self, coords: mx.array) -> mx.array:
        coords_f = coords.astype(mx.float32)
        first = 1 if self.multimodal else 0
        thw = coords_f[:, first : first + 3]
        sizes = coords_f[:, first + 3 : first + 6]
        refs = coords_f[:, first + 6 : first + 9]
        unit_mask = (refs == 1.0) & (sizes == 1.0)
        safe_denom = mx.where(unit_mask, 1.0, sizes - 1.0)
        scales = mx.where(unit_mask, 1.0, (refs - 1.0) / safe_denom)
        centers = (sizes - 1.0) / 2.0
        centers = mx.concatenate([mx.zeros((coords_f.shape[0], 1), dtype=mx.float32), centers[:, 1:]], axis=-1)
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = mx.concatenate([coords_f[:, :1], pos], axis=-1)
        proj = pos[..., None] * self.bands
        return mx.concatenate([mx.sin(proj), mx.cos(proj)], axis=1).reshape(coords_f.shape[0], -1)


class LinearFP32(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = mx.zeros((out_features, in_features), dtype=mx.float32)
        if bias:
            self.bias = mx.zeros((out_features,), dtype=mx.float32)
        else:
            self.bias = None

    def __call__(self, x: mx.array) -> mx.array:
        y = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        if self.bias is not None:
            y = y + self.bias.astype(mx.float32)
        return y


class PreAdapter(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = LinearFP32(config.video_in_channels, self.width, bias=True)
        self.text_embedder = LinearFP32(config.text_in_channels, self.width, bias=True)
        self.audio_embedder = LinearFP32(config.audio_in_channels, self.width, bias=True)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def __call__(self, x: mx.array, text: mx.array, modality: mx.array) -> mx.array:
        L = x.shape[0]
        mod_np = np.asarray(modality, dtype=np.int64)
        out = mx.zeros((L, self.width), dtype=mx.bfloat16)

        txt_idx = np.nonzero(mod_np == TEXT)[0].astype(np.int32)
        if txt_idx.size > 0:
            t_emb = self.text_embedder(text.astype(mx.float32)).astype(mx.bfloat16)
            out[mx.array(txt_idx)] = t_emb

        for m, lin in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            idx = np.nonzero(mod_np == m)[0].astype(np.int32)
            if idx.size > 0:
                idx_mx = mx.array(idx)
                emb = lin(x[idx_mx, : lin.in_features].astype(mx.float32)).astype(mx.bfloat16)
                out[idx_mx] = emb
        return out


class PostAdapter(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = LinearFP32(width, config.video_in_channels, bias=False)
        self.final_linear_audio = LinearFP32(width, config.audio_in_channels, bias=False)

    def __call__(self, x: mx.array, modality: mx.array) -> mx.array:
        L = x.shape[0]
        mod_np = np.asarray(modality, dtype=np.int64)
        out = mx.zeros((L, self.out_dim), dtype=mx.float32)
        for m, lin in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            idx = np.nonzero(mod_np == m)[0].astype(np.int32)
            if idx.size > 0:
                idx_mx = mx.array(idx)
                y = lin(rms_norm(x[idx_mx], None, [], 1e-6, mx.float32))
                if lin.out_features < self.out_dim:
                    pad = mx.zeros((idx.size, self.out_dim - lin.out_features), dtype=mx.float32)
                    y = mx.concatenate([y, pad], axis=-1)
                out[idx_mx] = y
        return out


class _Block(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        quant: QuantConfig,
        moe_token_chunk: int = 16384,
        mhc_token_chunk: int = 8192,
    ) -> None:
        super().__init__()
        self.layers = [
            TransformerLayer(config, i, quant=quant, moe_token_chunk=moe_token_chunk, mhc_token_chunk=mhc_token_chunk)
            for i in range(config.num_layers)
        ]


class Magi2TransformerMLX(nn.Module):
    """MAGI-2 Diffusion Transformer in MLX with double-buffered SSD expert streaming."""

    def __init__(
        self,
        config: ModelConfig,
        quant: QuantConfig,
        streamer: Optional[DoubleBufferedExpertStreamer] = None,
        moe_token_chunk: int = 16384,
        mhc_token_chunk: int = 8192,
    ) -> None:
        super().__init__()
        self.config = config
        self.quant = quant
        self.streamer = streamer
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config, quant=quant, moe_token_chunk=moe_token_chunk, mhc_token_chunk=mhc_token_chunk)
        self._moe_set = set(config.moe_config.moe_layers)

    def _next_moe_layer(self, layer_idx: int) -> Optional[int]:
        for nxt in range(layer_idx + 1, self.config.num_layers):
            if nxt in self._moe_set:
                return nxt
        return None

    def __call__(
        self,
        x: mx.array,
        text: mx.array,
        coords: mx.array,
        modality: mx.array,
        time_features: mx.array,
        valid: int,
        in_memory_bundles: Optional[Dict[int, ExpertBundle]] = None,
    ) -> mx.array:
        if _PROFILE:
            _PROF.clear()
            _PROF_N.clear()
            _prof_t0 = time.perf_counter()
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality)
        t_dim = time_features.shape[-1]
        hidden = mx.concatenate([time_features.astype(hidden.dtype), hidden[:, t_dim:]], axis=-1)

        ctx = ForwardContext(modality, valid)
        hidden = hidden[ctx.perm]
        if _PROFILE:
            mx.eval(hidden)
            _prof_t0 = _prof_since("pre_adapter", _prof_t0)

        # Kick off prefetch of the first streamed MoE layer before dense layers 0 and 1 run!
        if self.streamer is not None and self.streamer.streamed_layer_indices:
            self.streamer.prefetch(self.streamer.streamed_layer_indices[0])

        for layer in self.block.layers:
            if layer.is_moe:
                if in_memory_bundles is not None:
                    bundle = in_memory_bundles[layer.layer_idx]
                    hidden = layer(hidden, rope, ctx, bundle)
                else:
                    assert self.streamer is not None, "No ExpertStreamer attached for MoE execution"
                    nxt = self._next_moe_layer(layer.layer_idx)
                    ta = time.perf_counter()
                    bundle = self.streamer.acquire(layer.layer_idx, next_layer_idx=nxt)
                    _prof_since("moe_acquire_wait", ta)
                    tl = time.perf_counter()
                    try:
                        hidden = layer(hidden, rope, ctx, bundle)
                        # Force Metal evaluation before releasing the streamed layer's weights!
                        mx.eval(hidden)
                    finally:
                        tr = time.perf_counter()
                        self.streamer.release(bundle)
                        _prof_since("moe_release", tr)
                    _prof_since("layer_compute", tl)
                    _PROF_N["moe_layers"] = _PROF_N.get("moe_layers", 0) + 1
            else:
                tl = time.perf_counter()
                hidden = layer(hidden, rope, ctx)
                mx.eval(hidden)
                _prof_since("layer_compute", tl)
                _PROF_N["dense_layers"] = _PROF_N.get("dense_layers", 0) + 1

        tp = time.perf_counter()
        hidden = hidden[ctx.inv_perm]
        out = self.post_adapter(hidden, modality)
        mx.eval(out)
        if _PROFILE:
            _prof_since("post_adapter", tp)
            _PROF["forward_total"] = time.perf_counter() - _prof_t0 + _PROF.get("pre_adapter", 0.0)
            parts = ", ".join(f"{k}={v:.1f}s" + (f"[{int(_PROF_N[k])}]" if _PROF_N.get(k) else "")
                              for k, v in sorted(_PROF.items(), key=lambda kv: -kv[1]) if v >= 0.05)
            counts = ", ".join(f"{k}={int(v)}" for k, v in sorted(_PROF_N.items()) if k in ("moe_layers", "dense_layers", "moe_head_calls", "moe_token_chunk_calls"))
            print(f"[magi2-mlx] profile step: {parts} | counts: {counts}", flush=True)
        return out

    def quantize_dense_in_memory(self, bits: int = 8, group_size: int = 64) -> int:
        """Quantize all BF16 GroupedLinear dense projections in memory (keeps norms, routers, mHC, adapters FP32)."""
        if bits not in (4, 8):
            return 0
        saved = 0
        for layer in self.block.layers:
            for mod in (layer.attention.linear_qkv, layer.attention.linear_proj):
                saved += mod.quantize_in_memory(bits=bits, group_size=group_size)
            if layer.is_moe:
                for mod in (
                    layer.mlp.split_linear,
                    layer.mlp.merge_linear,
                    layer.mlp.shared_gate_up_proj,
                    layer.mlp.shared_down_proj,
                    layer.mlp.modality_gate_up_proj,
                    layer.mlp.modality_down_proj,
                ):
                    saved += mod.quantize_in_memory(bits=bits, group_size=group_size)
            else:
                for mod in (layer.mlp.gate_up_proj, layer.mlp.down_proj):
                    saved += mod.quantize_in_memory(bits=bits, group_size=group_size)
        mx.clear_cache()
        return saved

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        resident_moe_layers: int = 8,
        use_nocache_io: bool = True,
        moe_token_chunk: int = 16384,
        mhc_token_chunk: int = 8192,
        lora_path: Optional[str | Path] = None,
        lora_strength: float = 1.0,
        dense_bits: int = 16,
    ) -> "Magi2TransformerMLX":
        """Load dense weights into RAM, optionally merge a LoRA and quantize dense linears, and attach SSD streamer."""
        ckpt = Path(ckpt_dir)
        manifest_path = ckpt / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in {ckpt}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        model_cfg = ModelConfig.from_dict(manifest["model_config"])
        quant_cfg = QuantConfig.from_dict(manifest["quant_config"])

        expert_paths = {int(k): ckpt / v for k, v in manifest["expert_shards"].items()}
        streamer = DoubleBufferedExpertStreamer(
            expert_paths=expert_paths,
            resident_layers=resident_moe_layers,
            use_nocache=use_nocache_io,
        )
        model = cls(
            config=model_cfg,
            quant=quant_cfg,
            streamer=streamer,
            moe_token_chunk=moe_token_chunk,
            mhc_token_chunk=mhc_token_chunk,
        )

        # Load adapters + dense layers + MoE dense subweights
        dense_weights: list[tuple[str, mx.array]] = []
        for rel in manifest["dense_shards"]:
            shard_path = ckpt / rel
            tensors, _, _ = load_safetensors_nocache(shard_path, use_nocache=False)
            for k, v in tensors.items():
                dense_weights.append((k, v))

        if lora_path is not None:
            from .lora import merge_lora_into_dense_weights

            dense_weights, _ = merge_lora_into_dense_weights(dense_weights, lora_path, strength=lora_strength)

        model.load_weights(dense_weights, strict=True)
        mx.eval(model.parameters())
        del dense_weights

        saved_msg = ""
        if dense_bits in (4, 8):
            saved = model.quantize_dense_in_memory(bits=dense_bits, group_size=64)
            saved_msg = f"; quantized dense linears to {dense_bits}-bit (saved {saved / 1e9:.2f} GB)"

        resident_bytes = streamer.preload_resident()
        print(
            f"[magi2-mlx] loaded dense weights{saved_msg}; "
            f"pinned {len(streamer.resident_layer_indices)}/{len(expert_paths)} MoE layers "
            f"({resident_bytes / 1e9:.2f} GB); streaming {len(streamer.streamed_layer_indices)} layers from SSD",
            flush=True,
        )
        return model
