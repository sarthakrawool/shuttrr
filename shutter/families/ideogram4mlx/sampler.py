"""The Ideogram 4.6 logit-normal schedule and the guidance-free Euler step.

The reference (``scheduler.py``) builds ``num_steps + 1`` intervals with
``torch.linspace(0, 1, num_steps + 1, dtype=float32)``, widens them to float64, pushes them
through the standard-normal quantile and the logit-normal CDF, clamps, and rounds to
float32.  MLX has no float64, so the schedule stays on the CPU in numpy, exactly as the
reference's own MPS path does.

Two details are load-bearing for bit-exactness:

* ``torch.linspace`` is not ``start + step*i``: for the upper half it computes
  ``1 - step*(n-1-i)``, and the two halves round differently.  The probe is bit-identical
  for every count 2..257.
* ``torch.special.ndtri`` is the Cephes rational approximation.  ``statistics.NormalDist``
  uses a continued fraction with a different last bit for some inputs, but after
  ``expit`` and the float32 rounding the schedule values agree bit for bit (checked for
  steps 1..50 and the golden resolutions); this module uses ``NormalDist`` for clarity.

The step itself is the reference's Euler update in float32: one transformer pass per step
over ``[conditioning zeros][latents]``, ``z += v * (s - t)``.  There is no CFG, no step
cache and no reuse of the conditioning prefix between steps.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

import mlx.core as mx

_NDTRI = NormalDist().inv_cdf

#: ``1 / (1 + exp(9))`` -- the reference's t at logsnr +18
T_MIN = 1.0 / (1.0 + math.exp(9.0))
#: ``1 / (1 + exp(-7.5))`` -- t at logsnr -15
T_MAX = 1.0 / (1.0 + math.exp(-7.5))

#: the V4_6_TURBO_12 preset (the only released sampler for dev)
DEFAULT_STEPS = 12
DEFAULT_MU = 1.25
DEFAULT_STD = 2.25
DEFAULT_ALPHA = 0.25
KNOWN_RESOLUTION = (512, 512)


def step_intervals(steps: int) -> np.ndarray:
  """``torch.linspace(0, 1, steps + 1, dtype=float32)`` bit for bit.

  Torch's CPU kernel evaluates the lower half as ``step * i`` in float32 and the upper
  half as ``1 - step * (n - 1 - i)`` in the widened type, then rounds.  The asymmetry is
  why ``np.linspace`` is not a drop-in.
  """
  if steps < 1:
    raise ValueError(f"steps must be at least 1, got {steps}")
  n = steps + 1
  step = np.float32(1.0) / np.float32(steps)
  x = np.empty((n,), dtype=np.float32)
  half = n // 2
  for i in range(n):
    if i < half:
      x[i] = step * np.float32(i)
    else:
      x[i] = np.float32(1.0 - np.float64(step) * np.float64(n - 1 - i))
  return x


def timesteps(
  height: int,
  width: int,
  steps: int = DEFAULT_STEPS,
  mu: float = DEFAULT_MU,
  std: float = DEFAULT_STD,
  alpha: float = DEFAULT_ALPHA,
) -> np.ndarray:
  """The sampling schedule ``(steps + 1,)`` float32, noise (index 0) to clean.

  ``mean = mu + alpha * log(height*width / 512**2)`` shifts the logit-normal peak with the
  token count, exactly like ``get_schedule_for_resolution``.
  """
  if height <= 0 or width <= 0:
    raise ValueError(f"invalid resolution {width}x{height}")
  x = step_intervals(steps).astype(np.float64)
  pixels = float(height) * float(width)
  mean = float(mu) + float(alpha) * math.log(pixels / (KNOWN_RESOLUTION[0] * KNOWN_RESOLUTION[1]))

  out = np.empty((steps + 1,), dtype=np.float32)
  for i in range(steps + 1):
    p = float(x[i])
    if p <= 0.0:
      z = -math.inf
    elif p >= 1.0:
      z = math.inf
    else:
      z = float(_NDTRI(p))
    y = mean + float(std) * z
    # torch.special.expit, evaluated so the two branches round like its float64 kernel
    if y >= 0:
      e = 1.0 / (1.0 + math.exp(-y))
    else:
      q = math.exp(y)
      e = q / (1.0 + q)
    t = 1.0 - e
    out[i] = min(max(t, T_MIN), T_MAX)
  return out


def denoise_step(
  model,
  z: mx.array,
  t: float,
  s: float,
  cond,
  *,
  cos: mx.array | None = None,
  sin: mx.array | None = None,
  mask: mx.array | None = None,
  blocks=None,
) -> mx.array:
  """One Euler step: ``z + (s - t) * model([zeros][z])[:, cond_len:]``.

  ``cond`` is a :class:`conditioning.PackedConditioning`.  ``cos``/``sin``/``mask`` are the
  per-still tables from :meth:`Transformer.prepare`; ``blocks`` is the streaming block
  runner.  The result is float32 and evaluated before returning, so the lazy graph never
  spans two steps.
  """
  cond_len = cond.cond_len
  batch = z.shape[0]
  prefix = mx.zeros((batch, cond_len, z.shape[-1]), dtype=mx.float32)
  x = mx.concatenate([prefix, z], axis=1)
  out = model(
    llm_features=cond.llm_features,
    x=x,
    ref_latents=cond.ref_latents,
    t=t,
    position_ids=cond.position_ids,
    segment_ids=cond.segment_ids,
    indicator=cond.indicator,
    cos=cos,
    sin=sin,
    mask=mask,
    blocks=blocks,
  )
  v = out[:, cond_len:]
  z_new = z + v * mx.array(float(s) - float(t), dtype=mx.float32)
  mx.eval(z_new)
  return z_new
