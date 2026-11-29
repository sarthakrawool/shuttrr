"""PiFlow scheduler (distilled Kandinsky 6 checkpoints) in MLX/numpy.

Port of diffusers 0.43 `schedulers/scheduling_piflow.py` (Apache-2.0; after the pi-Flow reference implementation,
https://github.com/Lakonik/LakonLab), restricted to what the distilled VSR checkpoint uses: the "grid" DX policy and
a timestep shared by every sample of the batch (the SR pipeline always calls the transformer on tiles at one
timestep).

The model output holds `n_grid` x0-style predictions per channel (640 = 10 x 64). One `step` integrates the
network-free policy over its segment with up to `num_policy_substeps` Euler substeps per raw-time unit (85 + 43
substeps for the 2-step schedule). All scalar time bookkeeping is replayed in numpy float32 with the same operation
order as torch, so the tensors only see float32 elementwise ops on (B, T, H, W, C) arrays.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

import mlx.core as mx

f32 = np.float32


def shift_timesteps(t, shift: float):
    t = f32(t)
    return f32(f32(f32(shift) * t) / f32(f32(1.0) + f32(f32(shift - 1.0) * t)))


class PiflowScheduler:
    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, n_grid: int = 10, eps: float = 1e-6,
                 final_step_size_scale: float = 0.5, num_policy_substeps: int = 128, **_ignored):
        if n_grid < 2:
            raise ValueError("PiflowScheduler requires n_grid >= 2")
        if eps <= 0 or not 0 < final_step_size_scale <= 1 or num_policy_substeps < 1:
            raise ValueError("bad PiflowScheduler settings")
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.n_grid = int(n_grid)
        self.eps = float(eps)
        self.final_step_size_scale = float(final_step_size_scale)
        self.num_policy_substeps = int(num_policy_substeps)
        self.raw_timesteps = np.zeros(0, f32)
        self.segments: list[float] = []
        self.sigmas = np.zeros(0, f32)
        self.timesteps = np.zeros(0, f32)
        self.num_inference_steps = 0

    @classmethod
    def from_config(cls, d: dict) -> "PiflowScheduler":
        return cls(**{k: v for k, v in d.items() if not k.startswith("_")})

    def set_timesteps(self, num_inference_steps: int):
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive")
        one_minus_final = 1.0 - self.final_step_size_scale
        segment = 1.0 / (num_inference_steps - one_minus_final)
        segments = [segment] * (num_inference_steps - 1) + [segment * self.final_step_size_scale]
        raw_t = f32(1.0)
        raws = []
        for seg in segments:
            raws.append(raw_t)
            raw_t = max(f32(raw_t - f32(seg)), f32(self.eps))
        raw = np.array(raws, dtype=f32)
        sig = np.array([shift_timesteps(r, self.shift) for r in raw], dtype=f32)
        self.num_inference_steps = int(num_inference_steps)
        self.raw_timesteps = raw
        self.segments = segments
        self.timesteps = (sig * f32(self.num_train_timesteps)).astype(f32)
        self.sigmas = np.concatenate([sig, np.zeros(1, f32)])
        return self.timesteps

    # ------------------------------------------------------------------ policy
    def _unwarp(self, sigma):
        s = f32(sigma)
        return f32(s / f32(f32(self.shift) + f32(f32(1.0 - self.shift) * s)))

    def _substep_plan(self, step_index: int):
        """Scalar replay of policy_rollout_fm: list of (t0, w0, w1, sigma, sigma_minus) per substep."""
        eps = f32(self.eps)
        raw_src = f32(self.raw_timesteps[step_index])
        segment = self.segments[step_index]
        raw_dst_roll = max(f32(raw_src - f32(segment)), eps)
        sigma_src = f32(self.sigmas[step_index])
        # DXPolicy(sigma_src, segment)
        p_raw_src = self._unwarp(sigma_src)
        p_raw_dst = max(f32(p_raw_src - f32(segment)), f32(0.0))
        p_seg = max(f32(p_raw_src - p_raw_dst), eps)
        # rollout
        delta = f32(raw_src - raw_dst_roll)
        n_sub = max(int(np.round(f32(delta * f32(self.num_policy_substeps)))), 1)
        sub = f32(delta / f32(n_sub))
        n = self.n_grid
        raw_t, sigma = raw_src, sigma_src
        plan = []
        for _ in range(n_sub):
            rt = self._unwarp(sigma)
            t = f32((rt - p_raw_dst) / p_seg)
            t = f32(min(max(t, f32(0.0)), f32(1.0)) * f32(n - 1))
            t0 = int(min(max(math.floor(t), 0), n - 2))
            w0 = f32(f32(t0 + 1) - t)
            w1 = f32(t - f32(t0))
            raw_minus = max(f32(raw_t - sub), f32(0.0))
            sigma_minus = shift_timesteps(raw_minus, self.shift)
            plan.append((t0, w0, w1, sigma, sigma_minus))
            raw_t, sigma = raw_minus, sigma_minus
        return plan

    def step(self, model_output: mx.array, step_index: int, sample: mx.array) -> mx.array:
        """model_output (…, n_grid*C) for sample (…, C) at self.timesteps[step_index]; returns the next sample
        (sample's dtype; the update itself runs in float32 like the reference)."""
        if step_index >= self.num_inference_steps:
            raise RuntimeError("PiflowScheduler.step called after the schedule was exhausted")
        C = sample.shape[-1]
        if model_output.shape[:-1] != sample.shape[:-1] or model_output.shape[-1] != C * self.n_grid:
            raise ValueError(f"Piflow model output {model_output.shape} does not match sample {sample.shape}")
        x = sample.astype(mx.float32)
        mo = model_output.astype(mx.float32).reshape(*model_output.shape[:-1], self.n_grid, C)
        sigma_src = float(self.sigmas[step_index])
        # x0 grid: x_src - sigma_src * output   (grid axis at -2)
        x0 = x[..., None, :] - mx.array(f32(sigma_src)) * mo
        grids = [x0[..., g, :] for g in range(self.n_grid)]
        eps = f32(self.eps)
        for i, (t0, w0, w1, sigma, sigma_minus) in enumerate(self._substep_plan(step_index)):
            if i and i % 16 == 0:
                mx.eval(x)
            x0t = mx.array(w0) * grids[t0] + mx.array(w1) * grids[t0 + 1]
            vel = (x - x0t) / mx.array(max(f32(sigma), eps))
            x = x + vel * mx.array(f32(sigma_minus - sigma))
        return x.astype(sample.dtype)
