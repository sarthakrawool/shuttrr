"""Kandinsky 6.0 VSR 2.0 tiling + denoise loop in MLX (Kandinsky6SRPipeline.__call__ of diffusers 0.43, Apache-2.0).

The VAE is not imported here: the pipeline takes two callables so it does not depend on the K-VAE port.

* ``vae_encode(pixels) -> latents``: pixels (B, F, H, W, 3) already in the K-VAE's own convention (the pipeline
  applies diffusers' ``(x + 1) * 127.5/128 - 1`` first), returns the *unscaled* posterior mode (B, T, H/16, W/16, C).
* ``vae_decode(latents) -> pixels``: unscaled latents (B, T, h, w, C) -> pixels (B, F, 16h, 16w, 3) in the K-VAE's
  convention (the pipeline maps them back with ``(x + 1) * 128/127.5 - 1`` and clamps).

Everything is channels-last. Video in and out: (B, F, H, W, 3) float in [-1, 1], F = 1 + 4k.

Flow (same as diffusers): optional 1.125x bilinear pre-upscale (resolution_scale 2.25) -> tile grid at the input
resolution (`tile_positions`, snap 16, min_overlap 0.2), tile size = trained size closest in aspect / tiling_scale
-> the whole clip encoded once -> each tile's latents cut and passed through the latent upscaler (or, without one,
the pixel tile bilinearly resized and encoded) -> per tile: noise mix sqrt(1 - s^2) * lq + s * noise, the scheduler
steps on [latents | zero anchor | zero mask] -> decode -> 2D Hann-window blend -> divide by the summed window.

Noise comes from `mx.random` with a seed (torch's generator cannot be reproduced); `noise_fn(shape, sample, start)`
replaces it (parity tests feed the same noise to both sides).
"""

from __future__ import annotations

import math
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

import mlx.core as mx

DEFAULT_TILE_SIZES = ((512, 512), (512, 768), (768, 512))
RESOLUTION_SCALES = (2, 2.25, 4)


def tile_positions(length: int, tile: int, min_overlap: float, snap: int) -> list[int]:
    """Evenly spread, `snap`-aligned starts covering [0, length - tile] with >= min_overlap shared (diffusers)."""
    if tile >= length:
        return [0]
    span = (length - tile) // snap
    max_stride = max(1, math.floor(tile * (1.0 - min_overlap) / snap))
    count = math.ceil(span / max_stride) + 1
    return [round(index * span / (count - 1)) * snap for index in range(count)]


def hann_window_2d(height: int, width: int) -> np.ndarray:
    """torch.hann_window(n + 2)[1:-1] (periodic) outer product, float32: borders stay > 0."""
    def w(n):
        N = n + 2
        k = np.arange(N, dtype=np.float32)
        full = (np.float32(0.5) - np.float32(0.5) * np.cos(np.float32(2 * math.pi) * k / np.float32(N)))
        return full.astype(np.float32)[1:-1]
    return (w(height)[:, None] * w(width)[None, :]).astype(np.float32)


def bilinear_resize(x: mx.array, size: tuple[int, int]) -> mx.array:
    """torch F.interpolate(mode='bilinear', align_corners=False, antialias=False) over H, W of (N, H, W, C)."""
    def axis_weights(n_in, n_out):
        scale = np.float32(np.float32(n_in) / np.float32(n_out))
        dst = np.arange(n_out, dtype=np.float32)
        src = np.maximum(scale * (dst + np.float32(0.5)) - np.float32(0.5), np.float32(0)).astype(np.float32)
        i0 = np.minimum(np.floor(src).astype(np.int64), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        l1 = (src - i0).astype(np.float32)
        return mx.array(i0), mx.array(i1), mx.array(np.float32(1) - l1), mx.array(l1)

    N, H, W, C = x.shape
    oh, ow = size
    dt = x.dtype
    x = x.astype(mx.float32)
    if (H, W) == (oh, ow):
        return x.astype(dt)
    # torch order: width blend inside, height blend outside
    j0, j1, b0, b1 = axis_weights(W, ow)
    x = mx.take(x, j0, axis=2) * b0[None, None, :, None] + mx.take(x, j1, axis=2) * b1[None, None, :, None]
    i0, i1, a0, a1 = axis_weights(H, oh)
    x = mx.take(x, i0, axis=1) * a0[None, :, None, None] + mx.take(x, i1, axis=1) * a1[None, :, None, None]
    return x.astype(dt)


def plan_tiles(height: int, width: int, resolution_scale: float, tile_sizes=DEFAULT_TILE_SIZES, snap: int = 16,
               min_overlap: float = 0.2) -> dict:
    """The tile grid for an input (after any pre-upscale) of height x width pixels."""
    tiling_scale = 2 if resolution_scale == 2.25 else int(resolution_scale)
    bh, bw = min(tile_sizes, key=lambda hw: abs(hw[1] / hw[0] - width / height))
    if bh % (snap * tiling_scale) or bw % (snap * tiling_scale):
        raise ValueError(f"tile size {(bh, bw)} must be divisible by {snap * tiling_scale}")
    th, tw = bh // tiling_scale, bw // tiling_scale
    if height < th or width < tw:
        raise ValueError(f"video must be at least {th}x{tw} pixels for resolution_scale={resolution_scale}, "
                         f"got {height}x{width}")
    tops = tile_positions(height, th, min_overlap, snap)
    lefts = tile_positions(width, tw, min_overlap, snap)
    return {"tiling_scale": tiling_scale, "base": (bh, bw), "tile": (th, tw),
            "grid": [(t, l) for t in tops for l in lefts]}


def pre_upscale_size(height: int, width: int, snap: int = 16, factor: float = 1.125) -> tuple[int, int]:
    return round(height * factor / snap) * snap, round(width * factor / snap) * snap


class Kandinsky6SRVideoPipeline:
    def __init__(self, transformer: Callable, scheduler, vae_encode: Callable, vae_decode: Callable,
                 upscalers: Optional[Mapping[int, Callable]] = None, scaling_factor: float = 0.910344004631042,
                 tile_sizes: Sequence = DEFAULT_TILE_SIZES, vae_spatial: int = 16, vae_temporal: int = 4,
                 dtype=None):
        self.transformer = transformer
        self.scheduler = scheduler
        self.vae_encode = vae_encode
        self.vae_decode = vae_decode
        self.upscalers = dict(upscalers or {})
        self.scaling_factor = float(scaling_factor)
        self.tile_sizes = tuple(tuple(s) for s in tile_sizes)
        self.vae_spatial = vae_spatial
        self.vae_temporal = vae_temporal
        self.dtype = dtype if dtype is not None else getattr(transformer, "dtype", mx.float32)

    # --------------------------------------------------------------------------------------- vae conventions
    def encode_video(self, video: mx.array) -> mx.array:
        v = (video.astype(mx.float32) + 1) * (127.5 / 128) - 1
        return self.vae_encode(v) * self.scaling_factor

    def decode_latents(self, latents: mx.array) -> mx.array:
        v = self.vae_decode(latents / self.scaling_factor)
        return mx.clip((v.astype(mx.float32) + 1) * (128 / 127.5) - 1, -1, 1)

    def check_inputs(self, video_shape, resolution_scale, num_inference_steps, lq_noise_scale, min_overlap,
                     tiles_batch_size):
        if resolution_scale not in RESOLUTION_SCALES:
            raise ValueError(f"resolution_scale must be 2, 2.25 or 4 but is {resolution_scale}")
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps has to be positive")
        if not 0.0 < lq_noise_scale <= 1.0:
            raise ValueError("lq_noise_scale has to be in (0, 1]")
        if not 0.0 <= min_overlap < 1.0:
            raise ValueError("min_overlap has to be in [0, 1)")
        if tiles_batch_size < 1:
            raise ValueError("tiles_batch_size has to be positive")
        B, F, H, W, C = video_shape
        if (F - 1) % self.vae_temporal:
            raise ValueError(f"video must have 1 + k * {self.vae_temporal} frames but has {F}")
        if H % self.vae_spatial or W % self.vae_spatial:
            raise ValueError(f"video size {H}x{W} must be a multiple of {self.vae_spatial}")

    # ------------------------------------------------------------------------------------------------- call
    def __call__(self, video, resolution_scale: float = 2.25, num_inference_steps: int = 2,
                 lq_noise_scale: float = 0.7, min_overlap: float = 0.2, tiles_batch_size: int = 1,
                 seed: int = 0, noise_fn: Optional[Callable] = None, progress: Optional[Callable] = None,
                 after_upscale: Optional[Callable] = None) -> np.ndarray:
        video = mx.array(video) if not isinstance(video, mx.array) else video
        video = video.astype(mx.float32)
        self.check_inputs(video.shape, resolution_scale, num_inference_steps, lq_noise_scale, min_overlap,
                          tiles_batch_size)
        snap = self.vae_spatial
        if resolution_scale == 2.25:
            B, F, H, W, C = video.shape
            target = pre_upscale_size(H, W, snap)
            video = bilinear_resize(video.reshape(B * F, H, W, C), target).reshape(B, F, *target, C)
        B, F, H, W, _ = video.shape
        plan = plan_tiles(H, W, resolution_scale, self.tile_sizes, snap, min_overlap)
        s = plan["tiling_scale"]
        bh, bw = plan["base"]
        th, tw = plan["tile"]
        grid = plan["grid"]

        # low-resolution latent tiles at the trained tile resolution
        lq_tiles: list[list[mx.array]] = []
        if s in self.upscalers:
            up = self.upscalers[s]
            for b in range(B):
                lat = self.encode_video(video[b:b + 1])
                row = []
                for top, left in grid:
                    t = lat[:, :, top // snap:(top + th) // snap, left // snap:(left + tw) // snap, :]
                    t = up(t)
                    mx.eval(t)
                    row.append(t[0])
                lq_tiles.append(row)
        else:
            for b in range(B):
                row = []
                for top, left in grid:
                    pt = video[b:b + 1, :, top:top + th, left:left + tw, :]
                    pt = bilinear_resize(pt.reshape(F, th, tw, 3), (bh, bw)).reshape(1, F, bh, bw, 3)
                    t = self.encode_video(pt)
                    mx.eval(t)
                    row.append(t[0])
                lq_tiles.append(row)
        if after_upscale is not None:
            after_upscale()

        OH, OW = H * s, W * s
        acc = np.zeros((B, F, OH, OW, 3), dtype=np.float32)
        wacc = np.zeros((OH, OW), dtype=np.float32)
        window = hann_window_2d(bh, bw)
        for top, left in grid:
            wacc[top * s:top * s + bh, left * s:left * s + bw] += window
        chunks = math.ceil(len(grid) / tiles_batch_size)
        total = B * chunks * num_inference_steps
        done = 0
        key = mx.random.key(seed)
        dtype = self.dtype
        a = math.sqrt(1 - lq_noise_scale ** 2)
        for b in range(B):
            for start in range(0, len(grid), tiles_batch_size):
                idx = list(range(start, min(start + tiles_batch_size, len(grid))))
                lq = mx.stack([lq_tiles[b][i] for i in idx]).astype(dtype)
                if noise_fn is not None:
                    noise = mx.array(noise_fn(lq.shape, b, start)).astype(dtype)
                else:
                    key, sub = mx.random.split(key)
                    noise = mx.random.normal(lq.shape, key=sub).astype(dtype)
                latents = a * lq + lq_noise_scale * noise
                timesteps = self.scheduler.set_timesteps(num_inference_steps)
                for i, t in enumerate(timesteps):
                    anchor = mx.zeros_like(latents)
                    mask = mx.zeros((*latents.shape[:-1], 1), dtype=latents.dtype)
                    inp = mx.concatenate([latents, anchor, mask], axis=-1)
                    pred = self.transformer(inp, mx.full((latents.shape[0],), float(t), dtype=mx.float32))
                    latents = self.scheduler.step(pred, i, latents)
                    mx.eval(latents)
                    done += 1
                    if progress is not None:
                        progress(done, total)
                decoded = np.array(self.decode_latents(latents).astype(mx.float32))
                for tile, ti in zip(decoded, idx):
                    top, left = grid[ti]
                    acc[b, :, top * s:top * s + bh, left * s:left * s + bw, :] += tile * window[None, :, :, None]
        acc /= wacc[None, None, :, :, None]
        np.clip(acc, -1, 1, out=acc)
        return acc
