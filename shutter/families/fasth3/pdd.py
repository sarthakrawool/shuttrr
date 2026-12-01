"""Parallel Decoding Distillation (PDD) sampling for FastH3 Omni.

Adapted from FastVideo (Apache-2.0, https://github.com/hao-ai-lab/FastVideo, revision cbe3358),
`fastvideo/mlx_runtime/minimax_h3_pdd.py` and the PDD branch of `minimax_h3.resolve_h3_denoise_schedule`.

A PDD student widens the transformer's two output projections so one forward emits `pdd_steps` head predictions, one
per interval of a fixed fine time grid on the base clock [0, 0.999]. A sampling step covers one block [start, end) of
that grid (the checkpoint's `pdd_step_indices`): it fuses the block's heads into their integration-weighted mean inside
the projection, and the ordinary Euler step between the block's two node sigmas supplies the block's total weight.
Each modality reaches its own noise level through the rational shift f_s(u) = s u M / (u (s - 1) + M), M = 0.999.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRID_MAX_T = 0.999


def shifted(base: np.ndarray, shift: float, max_t: float = GRID_MAX_T) -> np.ndarray:
    """f_s(u) on [0, M]: M is a fixed point of every shift, so the first node has the same noise in every modality."""
    base = np.asarray(base, dtype=np.float64)
    if shift == 1.0:
        return base
    return shift * base * max_t / (base * (shift - 1.0) + max_t)


def shifted_delta(a: np.ndarray, b: np.ndarray, shift: float, max_t: float = GRID_MAX_T) -> np.ndarray:
    """f_s(b) - f_s(a) without subtractive cancellation: s M^2 (b - a) / (D(a) D(b)), D(u) = M + (s - 1) u."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if shift == 1.0:
        return b - a
    return shift * max_t ** 2 * (b - a) / ((max_t + (shift - 1.0) * a) * (max_t + (shift - 1.0) * b))


def fine_grid(steps: int, max_t: float = GRID_MAX_T) -> np.ndarray:
    """The descending base-clock grid u_0 = M > ... > u_N = 0 (float64)."""
    return np.minimum(np.linspace(max_t, 0.0, int(steps) + 1, dtype=np.float64), max_t)


@dataclass(frozen=True)
class Plan:
    """One partition of the fine grid: per modality the node sigmas (the Euler ladder) and the integration weights of
    every fine interval (the head mixing weights)."""

    grid: np.ndarray
    indices: np.ndarray
    sigmas: dict
    weights: dict

    @property
    def steps(self) -> int:
        return int(self.indices.size) - 1

    def block(self, k: int) -> tuple[int, int]:
        return int(self.indices[k]), int(self.indices[k + 1])

    def timesteps(self, modality: str) -> np.ndarray:
        """The model timestep of every step (1 - sigma, float32), as the reference casts it."""
        s = self.sigmas[modality].astype(np.float32)
        return (np.float32(1.0) - s[:-1]).astype(np.float32)


def plan(step_indices, video_shift: float, audio_shift: float, max_t: float = GRID_MAX_T) -> Plan:
    idx = np.asarray(list(step_indices), dtype=np.int64)
    if idx.size < 2 or idx[0] != 0 or np.any(np.diff(idx) <= 0):
        raise ValueError(f"pdd_step_indices must rise strictly from 0, got {list(step_indices)}")
    grid = fine_grid(int(idx[-1]), max_t)
    sig, wts = {}, {}
    for name, shift in (("video", float(video_shift)), ("audio", float(audio_shift))):
        w = shifted_delta(grid[:-1], grid[1:], shift, max_t)
        if not np.all(np.isfinite(w) & (w != 0)):
            raise ValueError(f"PDD {name} integration weights must be finite and non-zero")
        wts[name] = w
        s = shifted(grid[idx], shift, max_t).astype(np.float32)
        if s[-1] != 0.0 or np.any(np.diff(s) >= 0):
            raise ValueError("PDD node sigmas must fall strictly to 0")
        sig[name] = s
    return Plan(grid, idx, sig, wts)


def plan_from_contract(contract: dict) -> Plan | None:
    """The fused-block plan a FastH3 PDD contract (fastvideo_inference.json) trained, or None for a DMD one."""
    if "pdd_step_indices" not in contract:
        return None
    return plan(contract["pdd_step_indices"], contract.get("video_scheduler_shift", 12.0),
                contract.get("audio_scheduler_shift", 3.0), float(contract.get("grid_max_t", GRID_MAX_T)))


def fuse_heads(weight, bias, grid: int, start: int, end: int, weights: np.ndarray):
    """The fused (weight, bias) of head block [start, end) of a widened projection (heads laid out head-major,
    (grid, out) rows): the block's weights normalized in float64, heads and weights accumulated in float32. The layer
    then emits the weighted mean; the Euler step over the block's node sigmas supplies the block total."""
    import mlx.core as mx
    block = np.asarray(weights, dtype=np.float64)[start:end]
    if block.size == 0:
        raise ValueError(f"PDD head block [{start}, {end}) is empty")
    norm = mx.array((block / block.sum()).astype(np.float32))

    def one(p):
        heads = p.reshape(grid, -1)[start:end].astype(mx.float32)
        fused = (norm[:, None] * heads).sum(axis=0)
        return fused.reshape(-1, p.shape[1]) if p.ndim == 2 else fused

    return one(weight), (None if bias is None else one(bias))
