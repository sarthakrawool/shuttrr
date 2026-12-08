"""Packing text, reference pictures and the output grid into the DiT's one sequence.

The reference (``pipeline_ideogram4_6.py``) builds a single sequence of length
``cond_len + grid_h*grid_w``: ``[text tokens][reference latent tokens][output image
tokens]``.  Three embeddings are summed per token (LLM, reference latent, indicator) and
only the last block of the sequence is ever read out.  The layout is a function of the
prompt and the picture sizes, so this module computes it once per still.

The reference left-pads a batch to a common length.  Shuttrr generates one prompt at a
time (``count`` reuses one prompt), so there is no padding: ``cond_len = T + R``.  A
padding row would only add masked tokens, and the sampler never reads them.

Tensor width and dtype conventions live in :mod:`model`; this module only scatters rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

import mlx.core as mx

from .blocks import (
  IMAGE_TOKENS,
  LLM_NORM_EPS,
  LLM_TOKENS,
  PADDING,
  PRECISION,
  REFERENCE_TOKENS,
  linear_layer,
  rms_norm,
)

#: output image tokens are placed far past text and reference positions
IMAGE_POSITION_OFFSET = 65536
#: ``patch_size * ae_scale_factor`` for the output image
PIXELS_PER_OUTPUT_TOKEN = 16
#: ``ae_scale_factor * reference_patch_size`` for reference pictures
PIXELS_PER_REFERENCE_TOKEN = 32
#: one reference token is a 4x4 patch of 32-channel latents
REFERENCE_PATCH = 4
REFERENCE_CHANNELS = 32
REFERENCE_TOKEN_CHANNELS = REFERENCE_PATCH * REFERENCE_PATCH * REFERENCE_CHANNELS

MIN_IMAGE_SIDE = 256
MAX_IMAGE_SIDE = 8192
MAX_IMAGE_PIXELS = 4096 * 4096
MAX_ASPECT = 6.0
MAX_REFERENCE_TOKENS = 20_480
MAX_REFERENCE_PIXELS = 4096 * 4096


# --------------------------------------------------------------------------------------
# text projection
# --------------------------------------------------------------------------------------


def project_llm(features: mx.array, transformer) -> mx.array:
  """``llm_cond_proj(llm_cond_norm(features))`` -> ``(T, 4608)`` bf16.

  The reference applies these two ops inside every forward call; they are per token and
  only touch the (bf16) text rows, so projecting once per prompt is exact.  The zero rows
  of the packed sequence normalise to zero and project to zero.
  """
  x = features.astype(PRECISION)
  x = rms_norm(x, transformer.llm_cond_norm.weight, LLM_NORM_EPS)
  out = linear_layer(x, transformer.llm_cond_proj)
  mx.eval(out)
  return out


# --------------------------------------------------------------------------------------
# reference pictures
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReferenceConditioning:
  """Packed reference tokens and their positions, in caller order."""

  tokens: mx.array                    # (R, 512) float32, all pictures concatenated
  grids: Tuple[Tuple[int, int], ...]  # per picture (grid_h, grid_w)
  position_ids: np.ndarray            # (R, 3) int32, anchored on the text run
  snapped_sizes: Tuple[Tuple[int, int], ...]  # per picture (width, height)
  num_tokens: int


def snap_reference_size(width: int, height: int) -> Tuple[int, int]:
  """Reference size snapped to a multiple of 32 px, scaled under 4096**2 pixels."""
  if width <= 0 or height <= 0:
    raise ValueError(f"invalid reference size {width}x{height}")
  scale = min(1.0, (MAX_REFERENCE_PIXELS / float(width * height)) ** 0.5)
  new_width = max(PIXELS_PER_REFERENCE_TOKEN, int(width * scale) // PIXELS_PER_REFERENCE_TOKEN
                  * PIXELS_PER_REFERENCE_TOKEN)
  new_height = max(PIXELS_PER_REFERENCE_TOKEN, int(height * scale) // PIXELS_PER_REFERENCE_TOKEN
                   * PIXELS_PER_REFERENCE_TOKEN)
  return new_width, new_height


def check_reference_sizes(sizes: Sequence[Tuple[int, int]]) -> None:
  """Raise for a snapped size the model does not support; return the token count."""
  for i, (width, height) in enumerate(sizes):
    if (min(width, height) < MIN_IMAGE_SIDE or max(width, height) > MAX_IMAGE_SIDE
        or width * height > MAX_IMAGE_PIXELS
        or max(width, height) > MAX_ASPECT * min(width, height)):
      raise ValueError(
        f"reference image {i} snaps to {width}x{height}, outside the sizes the model "
        f"supports: each side {MIN_IMAGE_SIDE}..{MAX_IMAGE_SIDE} px, at most "
        f"{MAX_IMAGE_PIXELS} pixels and an aspect ratio of at most {MAX_ASPECT:g}:1")
  tokens = sum((w // PIXELS_PER_REFERENCE_TOKEN) * (h // PIXELS_PER_REFERENCE_TOKEN)
               for w, h in sizes)
  if tokens > MAX_REFERENCE_TOKENS:
    raise ValueError(
      f"reference images need {tokens} tokens at sizes {list(sizes)}, exceeding "
      f"max_reference_tokens={MAX_REFERENCE_TOKENS}")
  return tokens


def reference_position_ids(grids: Sequence[Tuple[int, int]], start_position: int) -> np.ndarray:
  """``_reference_position_ids``: Qwen-VL mRoPE over ``[vision_start, image] * N``.

  Each picture's grid starts one slot past the previous block (the vision-start token),
  and the run is translated so its first row sits at ``start_position``.
  """
  blocks = []
  next_start = 0
  for grid_h, grid_w in grids:
    offset = next_start + 1
    h_idx = np.repeat(np.arange(grid_h, dtype=np.int64), grid_w)
    w_idx = np.tile(np.arange(grid_w, dtype=np.int64), grid_h)
    t_idx = np.zeros_like(h_idx)
    blocks.append(np.stack([t_idx, h_idx, w_idx], axis=1) + offset)
    next_start = offset + max(grid_h, grid_w)
  if not blocks:
    return np.zeros((0, 3), dtype=np.int32)
  positions = np.concatenate(blocks, axis=0)
  return (positions - int(positions.min()) + int(start_position)).astype(np.int32)


def preprocess_references(
  images: Sequence[np.ndarray],
  *,
  start_position: int,
  vae_encode: Optional[Callable[[mx.array], mx.array]] = None,
) -> Optional[ReferenceConditioning]:
  """Snap, encode, patchify and position-reference the caller's pictures.

  ``images`` are HxWx3 uint8 RGB arrays.  ``vae_encode`` takes ``(1,3,H,W)`` float32
  pixels in ``[-1, 1]`` and returns ``(1,32,h,w)`` normalised latents (shift/scale
  applied); by default it is :func:`vae.vae_encode`.  Returns ``None`` when there are no
  pictures.
  """
  if not images:
    return None
  if vae_encode is None:
    from .vae import vae_encode  # worker D; imported lazily so the DiT tests need no VAE

  snapped = []
  prepared = []
  for i, image in enumerate(images):
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3:
      raise ValueError(f"reference image {i} is not HxWx3 RGB (shape {array.shape})")
    if array.dtype != np.uint8:
      array = np.clip(array, 0, 255).astype(np.uint8) if array.dtype.kind in "iu" else (
        np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint8))
    picture = Image.fromarray(array).convert("RGB")
    target = snap_reference_size(*picture.size)
    if target != picture.size:
      picture = picture.resize(target, Image.Resampling.BICUBIC)
    snapped.append(target)
    pixels = np.asarray(picture, dtype=np.uint8)
    x = mx.array(pixels).transpose(2, 0, 1)[None].astype(mx.float32)
    x = x / 127.5 - 1.0
    prepared.append(x)
  check_reference_sizes(snapped)

  tokens = []
  grids = []
  for x in prepared:
    z = vae_encode(x)
    if z.ndim == 3:
      z = z[None]
    _, channels, latent_h, latent_w = z.shape
    if channels != REFERENCE_CHANNELS:
      raise ValueError(f"vae_encode returned {channels} channels, expected {REFERENCE_CHANNELS}")
    if latent_h % REFERENCE_PATCH or latent_w % REFERENCE_PATCH:
      raise ValueError(f"latent grid {latent_h}x{latent_w} is not a multiple of {REFERENCE_PATCH}")
    grid_h = latent_h // REFERENCE_PATCH
    grid_w = latent_w // REFERENCE_PATCH
    z = z.reshape(1, channels, grid_h, REFERENCE_PATCH, grid_w, REFERENCE_PATCH)
    z = z.transpose(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, REFERENCE_TOKEN_CHANNELS)
    tokens.append(z.astype(mx.float32))
    grids.append((grid_h, grid_w))
  out_tokens = mx.concatenate(tokens, axis=0)
  mx.eval(out_tokens)
  positions = reference_position_ids(grids, int(start_position))
  return ReferenceConditioning(
    tokens=out_tokens,
    grids=tuple(grids),
    position_ids=positions,
    snapped_sizes=tuple(snapped),
    num_tokens=int(out_tokens.shape[0]),
  )


# --------------------------------------------------------------------------------------
# packing
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedConditioning:
  llm_features: mx.array   # (1, L, 4608) bf16, non-zero at text slots
  ref_latents: mx.array    # (1, L, 512) bf16, non-zero at reference slots
  position_ids: mx.array   # (1, L, 3) int32
  segment_ids: mx.array    # (1, L) int32
  indicator: mx.array      # (1, L) int32
  cond_len: int
  grid_h: int
  grid_w: int

  @property
  def num_image_tokens(self) -> int:
    return self.grid_h * self.grid_w


def check_output_size(width: int, height: int) -> None:
  if width % PIXELS_PER_OUTPUT_TOKEN or height % PIXELS_PER_OUTPUT_TOKEN:
    raise ValueError(
      f"width and height must be multiples of {PIXELS_PER_OUTPUT_TOKEN}; got {width}x{height}")
  if (min(width, height) < MIN_IMAGE_SIDE or max(width, height) > MAX_IMAGE_SIDE
      or width * height > MAX_IMAGE_PIXELS
      or max(width, height) > MAX_ASPECT * min(width, height)):
    raise ValueError(
      f"output image is {width}x{height}, outside the sizes the model supports: each side "
      f"{MIN_IMAGE_SIDE}..{MAX_IMAGE_SIDE} px, at most {MAX_IMAGE_PIXELS} pixels and an "
      f"aspect ratio of at most {MAX_ASPECT:g}:1")


def pack_conditioning(
  llm_features: mx.array,
  refs: Optional[ReferenceConditioning],
  height: int,
  width: int,
) -> PackedConditioning:
  """Scatter the conditioning rows into ``[text][references][image]``."""
  check_output_size(width, height)
  grid_h = height // PIXELS_PER_OUTPUT_TOKEN
  grid_w = width // PIXELS_PER_OUTPUT_TOKEN
  num_text = int(llm_features.shape[0])
  num_ref = 0 if refs is None else int(refs.num_tokens)
  cond_len = num_text + num_ref
  num_image = grid_h * grid_w
  length = cond_len + num_image

  llm = mx.zeros((1, length, int(llm_features.shape[1])), dtype=PRECISION)
  llm[:, :num_text] = llm_features[None].astype(PRECISION)
  if num_ref:
    ref_latents = mx.zeros((1, length, int(refs.tokens.shape[1])), dtype=PRECISION)
    ref_latents[:, num_text:cond_len] = refs.tokens[None].astype(PRECISION)
  else:
    ref_latents = mx.zeros((1, length, REFERENCE_TOKEN_CHANNELS), dtype=PRECISION)

  positions = np.zeros((length, 3), dtype=np.int32)
  text = np.arange(num_text, dtype=np.int32)
  positions[:num_text] = np.stack([text, text, text], axis=1)
  if num_ref:
    positions[num_text:cond_len] = refs.position_ids
  h_idx = np.repeat(np.arange(grid_h, dtype=np.int64), grid_w)
  w_idx = np.tile(np.arange(grid_w, dtype=np.int64), grid_h)
  image = np.stack([np.zeros_like(h_idx), h_idx, w_idx], axis=1) + IMAGE_POSITION_OFFSET
  positions[cond_len:] = image

  indicator = np.empty((length,), dtype=np.int32)
  indicator[:num_text] = LLM_TOKENS
  indicator[num_text:cond_len] = REFERENCE_TOKENS if num_ref else PADDING
  indicator[cond_len:] = IMAGE_TOKENS
  segment_ids = np.ones((length,), dtype=np.int32)

  packed = PackedConditioning(
    llm_features=llm,
    ref_latents=ref_latents,
    position_ids=mx.array(positions[None]),
    segment_ids=mx.array(segment_ids[None]),
    indicator=mx.array(indicator[None]),
    cond_len=cond_len,
    grid_h=grid_h,
    grid_w=grid_w,
  )
  mx.eval(packed.llm_features, packed.ref_latents, packed.position_ids,
          packed.segment_ids, packed.indicator)
  return packed
