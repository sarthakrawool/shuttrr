"""Ideogram 4.6 transformer blocks in MLX.

A literal port of the vendor torch code (``ideogram4/modeling_ideogram4_6.py``): the same
RMSNorm/RoPE/attention/modulation order, the same bf16 activations, and the checkpoint's
own tensor names so a shard can be loaded or streamed without a rename table beyond the
diffusers ``to_out.0`` spelling.

Numerics, measured against torch 2.15 on the same M5 (``tests/ideogram4mlx``):

* an *unbiased* Linear is one bf16 matmul.  MLX's Metal GEMM accumulates in float32 and
  rounds once, which is bit-identical to torch MPS ``F.linear`` for the token counts a
  diffusion forward has (probed at M=7000 and 8192; only M<=2 takes a different kernel and
  may differ by one ulp).
* a *biased* Linear adds the bias in float32 before the single bf16 rounding; that is
  bit-identical to torch's ``addmm`` at M=8192 and lands within one ulp at M=1.
* RMSNorm and LayerNorm are evaluated in float32 (matching ``F.rms_norm`` /
  ``F.layer_norm``) and rounded once: 3.5e-6 of values differ from torch by one ulp.
* SiLU, tanh, sigmoid and the bf16 elementwise ops match torch bit for bit (2M-value
  probes); sin/cos differ at the float32 ulp before the bf16 cast.
* SDPA with the segment mask matches torch to within 5e-4 on 47 of 4.7M elements.

The time embedding and the LLM projection also live here because they are pure functions of
the checkpoint's top-level tensors; ``model.py`` assembles them.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from mlx import nn

#: dtype the weights and activations run in (the checkpoint is bf16)
PRECISION = mx.bfloat16

ATTN_NORM_EPS = 1e-5
BLOCK_NORM_EPS = 1e-5
FINAL_NORM_EPS = 1e-6
LLM_NORM_EPS = 1e-6

#: ``LLM_TOKEN_INDICATOR`` in the reference constants
LLM_TOKENS = 3
#: ``OUTPUT_IMAGE_INDICATOR``
IMAGE_TOKENS = 2
#: ``INPUT_IMAGE_LATENT_INDICATOR``
REFERENCE_TOKENS = 5
#: ``SEQUENCE_PADDING_INDICATOR``
PADDING = -1


def f32(x: mx.array) -> mx.array:
  return x.astype(mx.float32)


def linear(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> mx.array:
  """``torch.nn.Linear`` in bf16 with torch MPS's rounding (see module docstring)."""
  if bias is None:
    return x @ weight.T
  y = f32(x) @ f32(weight).T + f32(bias)
  return y.astype(PRECISION)


def linear_layer(x: mx.array, layer) -> mx.array:
  """Apply an ``nn.Linear``, quantized or not.

  An 8-bit build replaces the module with MLX's ``QuantizedLinear``, whose ``__call__``
  runs ``mx.quantized_matmul``; the bf16 path stays the hand-written :func:`linear` so
  the released tensors keep the torch-identical rounding.  The two paths are selected by
  the stored layout, never by a global switch.
  """
  if getattr(layer, "scales", None) is not None:
    return layer(x)
  return linear(x, layer.weight, getattr(layer, "bias", None))


def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
  """``F.rms_norm``: float32 mean square and weight, one bf16 rounding."""
  xf = f32(x)
  var = mx.mean(xf * xf, axis=-1, keepdims=True)
  return (xf * mx.rsqrt(var + eps) * f32(weight)).astype(PRECISION)


def layer_norm(x: mx.array, eps: float) -> mx.array:
  """Affine-free ``F.layer_norm`` in float32, one bf16 rounding (the final layer's norm)."""
  xf = f32(x)
  mean = mx.mean(xf, axis=-1, keepdims=True)
  centered = xf - mean
  var = mx.mean(centered * centered, axis=-1, keepdims=True)
  return (centered * mx.rsqrt(var + eps)).astype(PRECISION)


def silu(x: mx.array) -> mx.array:
  """``F.silu`` (torch evaluates bf16 SiLU in float32 and rounds once)."""
  xf = f32(x)
  return (xf * mx.sigmoid(xf)).astype(PRECISION)


def tanh(x: mx.array) -> mx.array:
  """``torch.tanh`` on bf16: float32 evaluation, one bf16 rounding."""
  return mx.tanh(f32(x)).astype(PRECISION)


def rotate_half(x: mx.array) -> mx.array:
  half = x.shape[-1] // 2
  return mx.concatenate((-x[..., half:], x[..., :half]), axis=-1)


def inv_freq(head_dim: int, base: int) -> np.ndarray:
  """``1 / (base ** (arange(0, head_dim, 2, f32) / head_dim))`` computed like torch's CPU op."""
  arange = np.arange(0, head_dim, 2, dtype=np.float32)
  return (np.float32(1.0) / np.power(np.float32(base), arange / np.float32(head_dim))).astype(np.float32)


def mrope_selector(head_dim: int, mrope_section: tuple[int, ...]) -> np.ndarray:
  """Axis (0=t, 1=h, 2=w) each interleaved RoPE frequency is taken from.

  The reference starts from the t-axis frequencies and copies the h-axis into indices
  ``1 mod 3`` (up to ``mrope_section[1] * 3``) and the w-axis into ``2 mod 3`` (up to
  ``mrope_section[2] * 3``); everything else keeps the t-axis value.
  """
  half = head_dim // 2
  sel = np.zeros((half,), dtype=np.int32)
  for axis, offset in ((1, 1), (2, 2)):
    length = min(mrope_section[axis] * 3, half)
    sel[offset:length:3] = axis
  return sel


class MRoPE(nn.Module):
  """Interleaved multi-axis rotary embedding, matching ``Ideogram4_6MRoPE``.

  The reference evaluates the cosine and sine on the compute device in float32 and then
  casts to bf16 in the transformer; the model does the same with the returned tables.
  """

  def __init__(self, head_dim: int, base: int, mrope_section: tuple[int, ...]) -> None:
    super().__init__()
    self.inv_freq = mx.array(inv_freq(head_dim, base))
    self.head_dim = head_dim
    self.mrope_section = tuple(mrope_section)
    self._selector = mx.array(mrope_selector(head_dim, self.mrope_section))

  def __call__(self, position_ids: mx.array) -> tuple[mx.array, mx.array]:
    # position_ids: (B, L, 3) integer (t, h, w).
    pos = position_ids.astype(mx.float32)               # (B, L, 3)
    freqs = pos[..., None] * self.inv_freq              # (B, L, 3, head_dim/2)
    half = self.head_dim // 2
    idx = mx.broadcast_to(self._selector.reshape(1, 1, 1, half),
                          (pos.shape[0], pos.shape[1], 1, half))
    freqs_t = mx.take_along_axis(freqs, idx, axis=2).squeeze(2)   # (B, L, head_dim/2)
    emb = mx.concatenate((freqs_t, freqs_t), axis=-1)
    return mx.cos(emb), mx.sin(emb)


class RMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.weight = mx.zeros((dim,), dtype=PRECISION)
    self.eps = eps

  def __call__(self, x: mx.array) -> mx.array:
    return rms_norm(x, self.weight, self.eps)


class Attention(nn.Module):
  """QKV attention with per-head q/k RMSNorm, mRoPE and a segment mask.

  The checkpoint stores q, k and v as three Linears (the vendor code fuses them on load);
  three unbiased GEMMs are bit-identical to one fused GEMM because each output row is the
  same dot product either way.
  """

  def __init__(self, hidden_size: int, num_heads: int) -> None:
    super().__init__()
    assert hidden_size % num_heads == 0
    self.hidden_size = hidden_size
    self.num_heads = num_heads
    self.head_dim = hidden_size // num_heads
    self.scale = self.head_dim**-0.5
    self.to_q = nn.Linear(hidden_size, hidden_size, bias=False)
    self.to_k = nn.Linear(hidden_size, hidden_size, bias=False)
    self.to_v = nn.Linear(hidden_size, hidden_size, bias=False)
    self.to_out = nn.Linear(hidden_size, hidden_size, bias=False)
    self.norm_q = RMSNorm(self.head_dim, eps=ATTN_NORM_EPS)
    self.norm_k = RMSNorm(self.head_dim, eps=ATTN_NORM_EPS)

  def __call__(self, x: mx.array, mask: mx.array | None, cos: mx.array, sin: mx.array) -> mx.array:
    b, n, _ = x.shape
    h, d = self.num_heads, self.head_dim
    q = linear_layer(x, self.to_q).reshape(b, n, h, d)
    k = linear_layer(x, self.to_k).reshape(b, n, h, d)
    v = linear_layer(x, self.to_v).reshape(b, n, h, d)
    q = self.norm_q(q).transpose(0, 2, 1, 3)
    k = self.norm_k(k).transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    # cos/sin: (B, L, head_dim) -> broadcast over heads, as _apply_rotary_pos_emb.
    cos = cos[:, None, :, :]
    sin = sin[:, None, :, :]
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(b, n, self.hidden_size)
    return linear_layer(out, self.to_out)


class MLP(nn.Module):
  """SwiGLU feed-forward: ``w2(silu(w1(x)) * w3(x))``."""

  def __init__(self, dim: int, hidden_dim: int) -> None:
    super().__init__()
    self.w1 = nn.Linear(dim, hidden_dim, bias=False)
    self.w2 = nn.Linear(hidden_dim, dim, bias=False)
    self.w3 = nn.Linear(dim, hidden_dim, bias=False)

  def __call__(self, x: mx.array) -> mx.array:
    return linear_layer(silu(linear_layer(x, self.w1)) * linear_layer(x, self.w3), self.w2)


class Block(nn.Module):
  """One Ideogram 4.6 DiT block: AdaLN-modulated attention then SwiGLU."""

  def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, adaln_dim: int) -> None:
    super().__init__()
    self.attention = Attention(hidden_size, num_heads)
    self.feed_forward = MLP(hidden_size, intermediate_size)
    self.attention_norm1 = RMSNorm(hidden_size, eps=BLOCK_NORM_EPS)
    self.attention_norm2 = RMSNorm(hidden_size, eps=BLOCK_NORM_EPS)
    self.ffn_norm1 = RMSNorm(hidden_size, eps=BLOCK_NORM_EPS)
    self.ffn_norm2 = RMSNorm(hidden_size, eps=BLOCK_NORM_EPS)
    self.adaln_modulation = nn.Linear(adaln_dim, 4 * hidden_size, bias=True)

  def __call__(self, x: mx.array, mask: mx.array | None, cos: mx.array, sin: mx.array,
               adaln_input: mx.array) -> mx.array:
    mod = linear_layer(adaln_input, self.adaln_modulation)
    dim = 4 * self.attention.hidden_size
    d = dim // 4
    scale_msa = 1.0 + mod[..., :d]
    gate_msa = tanh(mod[..., d:2 * d])
    scale_mlp = 1.0 + mod[..., 2 * d:3 * d]
    gate_mlp = tanh(mod[..., 3 * d:])
    attn_out = self.attention(self.attention_norm1(x) * scale_msa, mask, cos, sin)
    x = x + gate_msa * self.attention_norm2(attn_out)
    x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
    return x


class FinalLayer(nn.Module):
  """Affine-free LayerNorm, AdaLN scale, then the velocity projection."""

  def __init__(self, hidden_size: int, out_channels: int, adaln_dim: int) -> None:
    super().__init__()
    self.linear = nn.Linear(hidden_size, out_channels, bias=True)
    self.adaln_modulation = nn.Linear(adaln_dim, hidden_size, bias=True)

  def __call__(self, x: mx.array, c: mx.array) -> mx.array:
    scale = 1.0 + linear_layer(silu(c), self.adaln_modulation)
    return linear_layer(layer_norm(x, FINAL_NORM_EPS) * scale, self.linear)


class EmbedScalar(nn.Module):
  """``Ideogram4_6EmbedScalar``: scaled sinusoidal embedding + two-layer MLP."""

  def __init__(self, dim: int, range_min: float = 0.0, range_max: float = 1.0) -> None:
    super().__init__()
    self.dim = dim
    self.range_min = range_min
    self.range_max = range_max
    self.mlp_in = nn.Linear(dim, dim, bias=True)
    self.mlp_out = nn.Linear(dim, dim, bias=True)

  def __call__(self, x: mx.array) -> mx.array:
    xf = f32(x)
    scaled = 1e4 * (xf - self.range_min) / (self.range_max - self.range_min)
    emb = sinusoidal(scaled, self.dim).astype(PRECISION)
    return linear_layer(silu(linear_layer(emb, self.mlp_in)), self.mlp_out)


def sinusoidal(t: mx.array, dim: int, scale: float = 1e4) -> mx.array:
  """``_sinusoidal_embedding`` in float32: ``cat(sin(t*freq), cos(t*freq))``."""
  half = dim // 2
  freq = math.log(scale) / (half - 1)
  freq = mx.exp(mx.arange(half, dtype=mx.float32) * -freq)
  emb = t[..., None] * freq
  emb = mx.concatenate((mx.sin(emb), mx.cos(emb)), axis=-1)
  if dim % 2 == 1:
    emb = mx.pad(emb, ((0, 0), (0, 1)))
  return emb


def segment_mask(segment_ids: mx.array) -> mx.array:
  """Block-diagonal attention mask ``(B, 1, L, L)``, True = attend.

  ``segment_ids`` is ``1`` for real tokens and ``-1`` for padding, so padding never
  attends to anything.  The reference materialises this for every block; it depends only
  on the packed inputs, so the caller builds it once per still.
  """
  return (segment_ids[:, :, None] == segment_ids[:, None, :])[:, None, :, :]


# --------------------------------------------------------------------------------------
# checkpoint names
# --------------------------------------------------------------------------------------

#: diffusers stores the attention output projection as an index into ``nn.Sequential``;
#: the reference drops the wrapper and so do we.  Every other tensor keeps its name.
#: The quantized build stores the same wrapper for ``.scales`` / ``.biases``.
BLOCK_RENAMES = {"attention.to_out.0.weight": "attention.to_out.weight"}
_TO_OUT = "attention.to_out.0."


def block_local_name(name: str) -> str:
  """``layers.17.attention.to_out.0.weight`` -> ``attention.to_out.weight``."""
  parts = name.split(".")
  if len(parts) > 2 and parts[0] == "layers" and parts[1].isdigit():
    name = ".".join(parts[2:])
  if name.startswith(_TO_OUT):
    name = "attention.to_out." + name[len(_TO_OUT):]
  return BLOCK_RENAMES.get(name, name)


def normalize_transformer_name(name: str) -> str:
  """Map a stored checkpoint tensor name onto this module's parameter name."""
  if name.startswith("layers."):
    parts = name.split(".")
    return "layers." + parts[1] + "." + block_local_name(name)
  return name
