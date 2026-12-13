"""FastH3 (FastVideo's 8-step distilled MiniMax H3) transformer for MLX, under the checkpoint's own diffusers names.

Adapted from TensorFold 0.6.5 (Apache-2.0) `tensorfold/families/h3/dit.py` and `fasth3.py`, themselves adapted from
minimax-h3-mlx (mrbizarro, Apache-2.0, revision 7919020); see NOTICE.md. Differences from those:

* parameter names are the released diffusers names (`transformer_blocks.N.attn.to_q`, `ff.net.0.proj`, ...), so a
  Shuttrr build is the checkpoint with its big matrices quantized, and LoRAs in the diffusers / ComfyUI layouts map
  straight onto modules without a q/k/v re-interleave;
* q, k and v are three projections (the checkpoint's own), `ff.net.0.proj` keeps its stored [value; gate] order;
* every block computes its own AdaLN rows each forward from the streamed `adaln_proj` (a few timesteps x 2688 inputs),
  so the 50-block stack can be read from the SSD as it runs;
* per-row modulation is applied run by run (`Segments`), not through an (S, 6, hidden) table;
* the routed (sparse) attention of the checkpoint (FastVideo VSA-H3, 80 % sparsity, 64-row tiles) is FastVideo's own
  MLX code, vendored in `vendor/`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import mlx.core as mx
from mlx import nn

MODALITIES = 3  # AdaLN rows per timestep: 0 video, 1 text, 2 audio


@dataclass(frozen=True)
class Config:
    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    #: Optional frequencies stored by a pruned ComfyUI H3 checkpoint; otherwise derived from rope_theta.
    rope_inv_freq: tuple[float, ...] = ()
    #: pruned H3 checkpoints store the timestep embedding curve directly (1025 x 8) and use
    #: 8-wide AdaLN projections without the timestep MLP or the usual SiLU.
    adaln_curve_grid: int = 0
    #: a PDD student (FastH3 Omni) widens both output projections to this many heads, one per interval of a fixed fine
    #: time grid; a sampling step fuses one block of them (pdd.fuse_heads). 0 = an ordinary single-head model.
    pdd_steps: int = 0
    #: Sparse FastVideo attention uses a learned gate-compression projection; dense contracts omit it.
    attention_backend: str = "VIDEO_SPARSE_ATTN_H3"

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @classmethod
    def from_dict(cls, raw: dict, *, attention_backend: Optional[str] = None) -> "Config":
        known = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        if attention_backend is not None:
            known["attention_backend"] = attention_backend
        if "patch_size" in known:
            known["patch_size"] = tuple(known["patch_size"])
        if "rope_inv_freq" in known:
            known["rope_inv_freq"] = tuple(known["rope_inv_freq"])
        return cls(**known)


def compute_dtype(layer) -> mx.Dtype:
    if hasattr(layer, "w8scale"):                  # W8A8 layer: takes bf16, quantizes rows itself
        return mx.bfloat16
    scales = getattr(layer, "scales", None)
    if scales is not None:
        return scales.dtype
    base = getattr(layer, "linear", None)          # a LoRA wrapper
    if base is not None and not hasattr(layer, "weight"):
        return compute_dtype(base)
    return layer.weight.dtype


class W8Linear(nn.Module):
    """int8 weight (per output channel scale `w8scale`) x int8 rows on the tensor units (w8a8.linear)."""

    def __init__(self, i: int, o: int):
        super().__init__()
        self.weight = mx.zeros((o, i), dtype=mx.int8)
        self.w8scale = mx.zeros((o,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        from shutter.families.fasth3 import w8a8
        return w8a8.linear(x, self.weight, self.w8scale)


def use_w8(module: nn.Module, tensors: dict) -> None:
    """Swap every nn.Linear whose `<path>.w8scale` is in `tensors` for a W8Linear of the same shape."""
    from mlx.utils import tree_unflatten
    swaps = []
    for name, m in module.named_modules():
        if type(m) is nn.Linear and f"{name}.w8scale" in tensors:
            o, i = m.weight.shape
            swaps.append((name, W8Linear(i, o)))
    if swaps:
        module.update_modules(tree_unflatten(swaps))


def lin(layer, x: mx.array) -> mx.array:
    return layer(x.astype(compute_dtype(layer)))


def timestep_embedding(t: mx.array, dim: int, max_period: float = 10000.0) -> mx.array:
    half = dim // 2
    freqs = mx.exp(-math.log(max_period) * mx.arange(half, dtype=mx.float32) / half)
    a = t.astype(mx.float32)[:, None] * freqs[None, :]
    return mx.concatenate([mx.cos(a), mx.sin(a)], axis=-1)


def rotary_tables(cfg: Config, positions: mx.array) -> tuple[mx.array, mx.array]:
    """cos, sin (rows, 2 * 3 * rope_freq_dim) from (rows, 3) positions over (t, h, w)."""
    n = cfg.rope_freq_dim
    inv = mx.array(cfg.rope_inv_freq, dtype=mx.float32) if cfg.rope_inv_freq else \
        1.0 / (cfg.rope_theta ** (mx.arange(0, 2 * n, 2, dtype=mx.float32) / (2 * n)))
    f = positions.astype(mx.float32)[..., None] * inv.reshape(1, 1, -1)
    f = mx.concatenate([f[:, 0], f[:, 1], f[:, 2]], axis=-1)
    f = mx.concatenate([f, f], axis=-1)
    return mx.cos(f), mx.sin(f)


def apply_rotary(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate-half on the leading channels of every head. x (B, heads, rows, dim)."""
    w = cos.shape[-1]
    t, kept = x[..., :w], x[..., w:]
    c = cos.astype(x.dtype)[None, None]
    s = sin.astype(x.dtype)[None, None]
    h = w // 2
    out = t * c + mx.concatenate([-t[..., h:], t[..., :h]], axis=-1) * s
    return out if kept.shape[-1] == 0 else mx.concatenate([out, kept], axis=-1)


class Segments(tuple):
    """((start, end, AdaLN row), ...) covering a packed sequence in order."""

    @classmethod
    def of(cls, rows) -> "Segments":
        rows = [int(r) for r in rows]
        out, a = [], 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or rows[i] != rows[a]:
                out.append((a, i, rows[a]))
                a = i
        return cls(out)


class _Empty(nn.Module):
    """`ff.net.1` (the activation) holds nothing."""


class _Proj(nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.proj = nn.Linear(i, o, bias=False)


class FeedForward(nn.Module):
    """SwiGLU; `net.0.proj` stores [value; gate] (diffusers), `net.2` the down projection."""

    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.width = ffn
        self.net = [_Proj(hidden, 2 * ffn), _Empty(), nn.Linear(ffn, hidden, bias=False)]

    def __call__(self, x: mx.array) -> mx.array:
        h = lin(self.net[0].proj, x).astype(x.dtype)
        value, gate = h[..., : self.width], h[..., self.width:]
        return lin(self.net[2], (nn.silu(gate) * value).astype(x.dtype)).astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg: Config, gate: bool):
        super().__init__()
        self.heads, self.head_dim = cfg.num_attention_heads, cfg.attention_head_dim
        inner = cfg.inner_dim
        self.to_q = nn.Linear(cfg.hidden_size, inner, bias=False)
        self.to_k = nn.Linear(cfg.hidden_size, inner, bias=False)
        self.to_v = nn.Linear(cfg.hidden_size, inner, bias=False)
        self.norm_q = nn.RMSNorm(cfg.attention_head_dim, eps=cfg.qk_norm_eps)
        self.norm_k = nn.RMSNorm(cfg.attention_head_dim, eps=cfg.qk_norm_eps)
        self.to_out = [nn.Linear(inner, cfg.hidden_size, bias=False)]
        if gate:
            self.to_gate_compress = nn.Linear(cfg.hidden_size, inner, bias=False)

    def qkv(self, x: mx.array, rope=None):
        b, s, _ = x.shape
        q = lin(self.to_q, x).astype(x.dtype).reshape(b, s, self.heads, self.head_dim)
        k = lin(self.to_k, x).astype(x.dtype).reshape(b, s, self.heads, self.head_dim)
        v = lin(self.to_v, x).astype(x.dtype).reshape(b, s, self.heads, self.head_dim)
        q = self.norm_q(q).transpose(0, 2, 1, 3)
        k = self.norm_k(k).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        if rope is not None:
            q, k = apply_rotary(q, *rope), apply_rotary(k, *rope)
        return q, k, v

    def dense(self, q, k, v) -> mx.array:
        o = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        b, _, s, _ = o.shape
        return o.transpose(0, 2, 1, 3).reshape(b, s, self.heads * self.head_dim)

    def __call__(self, x: mx.array, rope=None, route=None) -> mx.array:
        q, k, v = self.qkv(x, rope)
        if route is not None and getattr(self, "to_gate_compress", None) is not None:
            mixed = route(self, x, q, k, v)
        else:
            mixed = self.dense(q, k, v)
        return lin(self.to_out[0], mixed.astype(x.dtype)).astype(x.dtype)


class RefinerBlock(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.attn = Attention(cfg, gate=False)
        self.norm2 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ff = FeedForward(cfg.hidden_size, cfg.ffn_dim)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x)).astype(x.dtype)
        return x + self.ff(self.norm2(x)).astype(x.dtype)


class TokenRefiner(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.refiner_blocks = [RefinerBlock(cfg) for _ in range(cfg.num_refiner_layers)]
        self.final_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.final_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        for b in self.refiner_blocks:
            x = b(x)
        return self.final_norm(x)


class AdaLN(nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.linear = nn.Linear(i, o, bias=True)


#: sequences above this run the FFN in token chunks (rows are independent)
MLP_CHUNK_ABOVE, MLP_CHUNK = 16384, 8192


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.hidden = cfg.hidden_size
        self.curve_adaln = bool(cfg.adaln_curve_grid)
        self.norm1 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.attn = Attention(cfg, gate=cfg.attention_backend == "VIDEO_SPARSE_ATTN_H3")
        self.norm2 = nn.RMSNorm(cfg.hidden_size, eps=cfg.norm_eps)
        self.ff = FeedForward(cfg.hidden_size, cfg.ffn_dim)
        self.adaln_proj = AdaLN(cfg.time_embed_dim, 6 * MODALITIES * cfg.hidden_size)

    def modulation(self, temb: mx.array) -> mx.array:
        """(T, time_embed_dim) -> (T * 3, 6, hidden) bfloat16: row t * 3 + modality."""
        m = lin(self.adaln_proj.linear, temb if self.curve_adaln else nn.silu(temb))
        return m.reshape(-1, 6, self.hidden).astype(mx.bfloat16)

    def __call__(self, x: mx.array, temb: mx.array, segs: Segments, rope, route=None) -> mx.array:
        m = self.modulation(temb)

        def mod(y, ishift, iscale):
            return mx.concatenate([y[:, a:b] * (1.0 + m[r, iscale]) + m[r, ishift] for a, b, r in segs], axis=1)

        def gate(base, o, ig):
            return mx.concatenate([base[:, a:b] + (m[r, ig] * o[:, a:b]).astype(base.dtype) for a, b, r in segs],
                                  axis=1)

        x = gate(x, self.attn(mod(self.norm1(x), 0, 1), rope, route), 2)
        h = mod(self.norm2(x), 3, 4)
        n = h.shape[1]
        if n > MLP_CHUNK_ABOVE:
            parts = []
            for a in range(0, n, MLP_CHUNK):
                parts.append(self.ff(h[:, a:a + MLP_CHUNK]))
                mx.eval(parts[-1])
            out = mx.concatenate(parts, axis=1)
        else:
            out = self.ff(h)
        return gate(x, out, 5)


class TimeEmbedder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.linear_1 = nn.Linear(cfg.freq_dim, cfg.time_embed_hidden_dim, bias=True)
        self.linear_2 = nn.Linear(cfg.time_embed_hidden_dim, cfg.time_embed_dim, bias=True)

    def __call__(self, t: mx.array, freq_dim: int) -> mx.array:
        s = timestep_embedding(t, freq_dim)
        return lin(self.linear_2, nn.silu(lin(self.linear_1, s)).astype(mx.float32)).astype(mx.float32)


class NormOut(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.final_norm_eps)
        self.linear = nn.Linear(cfg.time_embed_dim, 2 * cfg.hidden_size, bias=True)


class FastH3DiT(nn.Module):
    """The transformer. `build_blocks=False` builds everything but `transformer_blocks` (the part kept in memory
    while the stack streams from the SSD)."""

    def __init__(self, cfg: Config, build_blocks: bool = True):
        super().__init__()
        self.cfg = cfg
        patch = cfg.in_channels * cfg.patch_size[0] * cfg.patch_size[1] * cfg.patch_size[2]
        self.proj_in = nn.Linear(patch, cfg.hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(cfg.audio_in_channels, cfg.hidden_size, bias=True)
        self.context_embedder = nn.Linear(cfg.text_dim, cfg.hidden_size, bias=True)
        if cfg.adaln_curve_grid:
            self.adaln_t_table = mx.zeros((cfg.adaln_curve_grid, cfg.time_embed_dim), dtype=mx.float32)
        else:
            self.time_embedder = TimeEmbedder(cfg)
        self.token_refiner = TokenRefiner(cfg)
        if build_blocks:
            self.transformer_blocks = [Block(cfg) for _ in range(cfg.num_layers)]
        self.norm_out = NormOut(cfg)
        heads = max(1, int(cfg.pdd_steps or 0))
        self.proj_out = nn.Linear(cfg.hidden_size, patch * heads, bias=True)
        self.audio_proj_out = nn.Linear(cfg.hidden_size, cfg.audio_in_channels * heads, bias=True)

    def refine_text(self, text: mx.array) -> mx.array:
        """(1, L, 5120) encoder states -> (1, L, hidden) bfloat16 refined rows (step independent)."""
        t = lin(self.context_embedder, text).astype(mx.bfloat16)
        return self.token_refiner(t).astype(mx.bfloat16)

    def temb(self, table: mx.array) -> mx.array:
        if not self.cfg.adaln_curve_grid:
            return self.time_embedder(table, self.cfg.freq_dim)
        # ComfyUI's curve checkpoint convention: clamped t in [0, 1], then linear
        # interpolation between adjacent rows of the shared 1025 x 8 table.
        t = table.astype(mx.float32)
        pos = mx.clip(t, 0.0, 1.0) * (self.cfg.adaln_curve_grid - 1)
        lo = mx.floor(pos).astype(mx.int32)
        lo = mx.minimum(lo, self.cfg.adaln_curve_grid - 2)
        frac = (pos - lo.astype(mx.float32))[:, None]
        return self.adaln_t_table[lo] + frac * (self.adaln_t_table[lo + 1] - self.adaln_t_table[lo])

    def forward(self, video: mx.array, audio: mx.array, text_rows: mx.array, temb: mx.array, plan_rows,
                packed, rope, route=None, blocks=None, heads=None) -> tuple[mx.array, mx.array]:
        """Video and audio velocity. `video` (n_video, 96) rows (conditioning first), `audio` (n_audio, 32);
        `text_rows` the refined text (1, L, hidden); `plan_rows` (numpy) each row's index into the timestep table;
        `packed` the packing.Layout. `blocks` runs the stack: None = own blocks, else callable(x, temb, segs, rope,
        route) -> x (the SSD streamed stack). `heads`: a PDD student's fused output projections for this step,
        ((video weight, bias), (audio weight, bias)) float32 (pdd.fuse_heads); None = the stored projections."""
        import numpy as np
        rows = packed.rows
        x = mx.zeros((1, rows, self.cfg.hidden_size), dtype=mx.bfloat16)
        x[:, packed.text_rows] = text_rows
        x[:, packed.video_rows] = lin(self.proj_in, video.astype(mx.float32)).astype(mx.bfloat16)[None]
        x[:, packed.audio_rows] = lin(self.audio_proj_in, audio.astype(mx.float32)).astype(mx.bfloat16)[None]
        tags = np.maximum(np.asarray(packed.tags.tolist()), 0)
        segs = Segments.of(np.asarray(plan_rows) * MODALITIES + tags)
        if blocks is None:
            for b in self.transformer_blocks:
                x = b(x, temb, segs, rope, route)
                mx.eval(x)
        else:
            x = blocks(x, temb, segs, rope, route)
        final_input = temb if self.cfg.adaln_curve_grid else nn.silu(temb)
        fm = lin(self.norm_out.linear, final_input).astype(mx.bfloat16)            # (T, 2 * hidden)
        hs = self.cfg.hidden_size
        fsegs = Segments.of(np.asarray(plan_rows))
        h = self.norm_out.norm(x)
        h = mx.concatenate([h[:, a:b] * (1.0 + fm[r, hs:]) + fm[r, :hs] for a, b, r in fsegs], axis=1)
        h = h.astype(mx.float32)[0]
        if heads is not None:
            (wv, bv), (wa, ba) = heads
            return h[packed.video_rows] @ wv.T + bv, h[packed.audio_rows] @ wa.T + ba
        return lin(self.proj_out, h[packed.video_rows]), lin(self.audio_proj_out, h[packed.audio_rows])


    def forward_target(self, video: mx.array, audio: mx.array, temb: mx.array, plan_rows, packed, rope, kv,
                       blocks=None, heads=None) -> tuple[mx.array, mx.array]:
        """One step on the target rows only (refkv.RefKV holds the K/V of the text and reference rows). `video`,
        `audio`: the noisy target rows without the reference rows; returns the velocity of those rows."""
        import numpy as np
        f, na = kv.frozen, kv.audio
        x = mx.concatenate([lin(self.audio_proj_in, audio.astype(mx.float32)).astype(mx.bfloat16),
                            lin(self.proj_in, video.astype(mx.float32)).astype(mx.bfloat16)])[None]
        tags = np.maximum(np.asarray(packed.tags.tolist()), 0)[f:]
        rows = np.asarray(plan_rows)[f:]
        segs = Segments.of(rows * MODALITIES + tags)
        rope = tuple(r[f:] for r in rope)
        if blocks is None:
            for b in self.transformer_blocks:
                x = b(x, temb, segs, rope, kv)
                mx.eval(x)
        else:
            x = blocks(x, temb, segs, rope, kv)
        final_input = temb if self.cfg.adaln_curve_grid else nn.silu(temb)
        fm = lin(self.norm_out.linear, final_input).astype(mx.bfloat16)
        hs = self.cfg.hidden_size
        h = self.norm_out.norm(x)
        h = mx.concatenate([h[:, a:b] * (1.0 + fm[r, hs:]) + fm[r, :hs] for a, b, r in Segments.of(rows)], axis=1)
        h = h.astype(mx.float32)[0]
        if heads is not None:
            (wv, bv), (wa, ba) = heads
            return h[na:] @ wv.T + bv, h[:na] @ wa.T + ba
        return lin(self.proj_out, h[na:]), lin(self.audio_proj_out, h[:na])


_VSA_BEST: dict = {}


def _best_vsa_impl() -> str:
    """Routed-attention kernel for this GPU (measured per block at 864x480x124): base M5 (10 GPU cores) ours 0.67 s vs
    TensorFold's 1.25 s; M5 Max (40 cores) TensorFold's 0.14 s vs ours 0.22 s. Env SHUTTER_VSA_IMPL overrides."""
    if "v" not in _VSA_BEST:
        import os
        v = os.environ.get("SHUTTER_VSA_IMPL", "")
        if not v:
            try:
                from shutter.core.chip import chip_info
                c = chip_info()
                v = "tf" if (c.get("gpu_cores") or 0) >= 24 or c.get("tier") in ("max", "ultra") else "flash"
            except Exception:
                v = "flash"
        _VSA_BEST["v"] = v
    return _VSA_BEST["v"]


class Router:
    """FastVideo's routed attention, wired for one layout. `prepare(...)` builds the tile geometry once per request;
    calling the router with (attention, x, q, k, v) returns the mixed rows (1, rows, inner)."""

    def __init__(self, sparsity: float, tile: int = 64, impl: str = "simd"):
        self.sparsity, self.tile, self.impl = float(sparsity), int(tile), impl
        self.geometry = None

    def prepare(self, packed, latent_frames: int, latent_h: int, latent_w: int, patch=(1, 2, 2)) -> None:
        from shutter.families.fasth3.vendor import fastvideo_vsa as vsa
        pt, ph, pw = patch
        text = int(packed.text_rows.shape[0])
        audio = int(packed.audio_rows.shape[0])
        segments = tuple(n for n in (text, int(packed.condition_video_rows), audio) if n > 0)
        shape = (latent_frames // pt, latent_h // ph, latent_w // pw)
        self.geometry = vsa.build_h3_tile_geometry(segments, shape, self.tile)
        mx.eval(self.geometry.tile_gather_index, self.geometry.untile_index)

    def __call__(self, attn: Attention, x, q, k, v) -> mx.array:
        from shutter.families.fasth3.vendor import fastvideo_vsa as vsa
        g = self.geometry
        rows = q.shape[2]
        if g is None or g.total_seq_length != rows or self.sparsity <= 0:
            return attn.dense(q, k, v)
        heads, dim = attn.heads, attn.head_dim
        compress = lin(attn.to_gate_compress, x[0]).astype(x.dtype).reshape(rows, heads, dim)
        impl = self.impl
        if impl in ("flash", "auto"):
            impl = _best_vsa_impl()
        if impl == "tf" and dim == 128 and self.tile == 64:
            from shutter.families.fasth3.vsa_fast import h3_vsa_attention_tf
            return h3_vsa_attention_tf(q, k, v, compress, g, sparsity=self.sparsity)
        if impl in ("flash", "auto") and dim == 128 and self.tile == 64:
            from shutter.families.fasth3.vsa_fast import h3_vsa_attention_hmajor
            return h3_vsa_attention_hmajor(q, k, v, compress, g, sparsity=self.sparsity)
        if self.impl in ("flash_rowmajor", "nax", "classic") and dim == 128 and self.tile == 64:
            from shutter.families.fasth3.vsa_fast import h3_vsa_attention_flash
            out = h3_vsa_attention_flash(q[0].transpose(1, 0, 2), k[0].transpose(1, 0, 2), v[0].transpose(1, 0, 2), g,
                                         sparsity=self.sparsity, gate_compress=compress,
                                         impl="auto" if self.impl == "flash_rowmajor" else self.impl)
            return out.reshape(1, rows, heads * dim)
        out = vsa.h3_vsa_attention(q[0].transpose(1, 0, 2), k[0].transpose(1, 0, 2), v[0].transpose(1, 0, 2), g,
                                   sparsity=self.sparsity, exempt=True, gate_compress=compress, impl=self.impl)
        return out.reshape(1, rows, heads * dim)
