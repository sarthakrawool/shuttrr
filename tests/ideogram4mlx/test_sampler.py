"""The Ideogram 4.6 schedule and Euler step.

Schedule values are compared as float32 bit patterns against torch, not with
``pytest.approx``: the reference's ``torch.linspace`` asymmetry and the Cephes ``ndtri``
only behave like this to the last bit, and a one-ulp schedule change moves every latent.
The golden step tests need the captured goldens under
``tests/ideogram4mlx/goldens/ref2_704x1280_seed1234`` (or ``IDEOGRAM4MLX_GOLDENS``); without
them only the closed-form checks run.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from shutter.families.ideogram4mlx.sampler import (  # noqa: E402
  DEFAULT_STEPS,
  T_MAX,
  T_MIN,
  denoise_step,
  step_intervals,
  timesteps,
)

# Reference outputs from torch 2.x on CPU:
#   x = torch.linspace(0, 1, steps + 1, dtype=torch.float32).double()
#   t = 1 - torch.special.expit(mean + std * torch.special.ndtri(x))
#   t = torch.clamp(t, 1/(1+exp(9)), 1/(1+exp(-7.5))).float()
# stored as int32 bit patterns.
SCHEDULE_BITS = {
  (1, 256, 256): (
    0x3F7FDBC6, 0x3901637B),
  (4, 1024, 1024): (
    0x3F7FDBC6, 0x3EF5E59A, 0x3E2C810E, 0x3D2E300F, 0x3901637B),
  (12, 704, 1280): (
    0x3F7FDBC6, 0x3F534A65, 0x3F265717, 0x3EFABDF1, 0x3EB6A663, 0x3E814A2C,
    0x3E3201DF, 0x3DED4C77, 0x3D9768EE, 0x3D349E06, 0x3CBEEFF4, 0x3C1810D1,
    0x3901637B),
  (12, 1536, 2048): (
    0x3F7FDBC6, 0x3F46912E, 0x3F13664B, 0x3ED333B0, 0x3E93C626, 0x3E4AED6E,
    0x3E0899F8, 0x3DB32D4B, 0x3D62061F, 0x3D05B843, 0x3C8C9104, 0x3BDF0DCF,
    0x3901637B),
  (50, 512, 512): (
    0x3F7FDBC6, 0x3F777F23, 0x3F6FB668, 0x3F678D39, 0x3F5F057F, 0x3F562E85,
    0x3F4D1A7E, 0x3F43DC16, 0x3F3A8585, 0x3F31281B, 0x3F27D3EF, 0x3F1E97AE,
    0x3F158078, 0x3F0C99CE, 0x3F03ED8E, 0x3EF707F2, 0x3EE6C782, 0x3ED72447,
    0x3EC82603, 0x3EB9D201, 0x3EAC2B5A, 0x3E9F3336, 0x3E92E915, 0x3E874B08,
    0x3E78ABE4, 0x3E640B81, 0x3E50AB3E, 0x3E3E8038, 0x3E2D7EC0, 0x3E1D9A7F,
    0x3E0EC6C6, 0x3E00F6C0, 0x3DE83B1D, 0x3DD05CE9, 0x3DBA39EE, 0x3DA5B9D1,
    0x3D92C4FB, 0x3D8144C2, 0x3D6246C8, 0x3D449840, 0x3D29568B, 0x3D105C51,
    0x3CF30CA5, 0x3CC966E1, 0x3CA38904, 0x3C813889, 0x3C447C12, 0x3C0CC764,
    0x3BB5BEA2, 0x3B384E96, 0x3901637B),
}

# torch.linspace(0, 1, n, dtype=torch.float32), int32 bits.
LINSPACE_BITS = {
  2: (0x0, 0x3F800000),
  3: (0x0, 0x3F000000, 0x3F800000),
  4: (0x0, 0x3EAAAAAB, 0x3F2AAAAA, 0x3F800000),
  13: (0x0, 0x3DAAAAAB, 0x3E2AAAAB, 0x3E800000, 0x3EAAAAAB, 0x3ED55556,
       0x3F000000, 0x3F155555, 0x3F2AAAAA, 0x3F400000, 0x3F555555, 0x3F6AAAAB,
       0x3F800000),
  50: (0x0, 0x3CA72F05, 0x3D272F05, 0x3D7AC688, 0x3DA72F05, 0x3DD0FAC6,
       0x3DFAC688, 0x3E124924, 0x3E272F05, 0x3E3C14E6, 0x3E50FAC6, 0x3E65E0A7,
       0x3E7AC688, 0x3E87D634, 0x3E924924, 0x3E9CBC15, 0x3EA72F05, 0x3EB1A1F5,
       0x3EBC14E6, 0x3EC687D6, 0x3ED0FAC6, 0x3EDB6DB7, 0x3EE5E0A7, 0x3EF05397,
       0x3EFAC688, 0x3F029CBC, 0x3F07D634, 0x3F0D0FAD, 0x3F124925, 0x3F17829D,
       0x3F1CBC15, 0x3F21F58D, 0x3F272F05, 0x3F2C687E, 0x3F31A1F6, 0x3F36DB6E,
       0x3F3C14E6, 0x3F414E5E, 0x3F4687D6, 0x3F4BC14E, 0x3F50FAC7, 0x3F56343F,
       0x3F5B6DB7, 0x3F60A72F, 0x3F65E0A7, 0x3F6B1A1F, 0x3F705398, 0x3F758D10,
       0x3F7AC688, 0x3F800000),
}

REPO = Path(__file__).resolve().parents[2]
GOLDENS = Path(os.environ.get(
  "IDEOGRAM4MLX_GOLDENS",
  REPO / "tests/ideogram4mlx/goldens/ref2_704x1280_seed1234",
))


def bits(values: np.ndarray) -> tuple[int, ...]:
  flat = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32).ravel()
  return tuple(int(v) for v in flat)


def test_step_intervals_matches_torch_linspace_bits():
  for count, expected in LINSPACE_BITS.items():
    assert bits(step_intervals(count - 1)) == expected


def test_timesteps_matches_torch_bits():
  for (steps, height, width), expected in SCHEDULE_BITS.items():
    assert bits(timesteps(height, width, steps)) == expected


def test_schedule_shape_and_direction():
  ts = timesteps(704, 1280, DEFAULT_STEPS)
  assert ts.shape == (DEFAULT_STEPS + 1,)
  assert ts.dtype == np.float32
  assert np.all(np.diff(ts) < 0.0)      # noise first, clean last
  assert ts[0] == pytest.approx(1.0, abs=1e-3)
  assert ts[-1] == np.float32(T_MIN)
  assert np.all(ts >= T_MIN) and np.all(ts <= T_MAX)


def test_schedule_moves_with_resolution():
  small = timesteps(256, 256, 12)
  large = timesteps(2048, 2048, 12)
  # Interior steps shrink with area; both endpoints clamp to the same values.
  assert np.all(large[1:-1] < small[1:-1])
  assert large[0] == small[0] and large[-1] == small[-1]


@pytest.mark.parametrize("steps", [0, -1])
def test_step_intervals_rejects_empty(steps):
  with pytest.raises(ValueError):
    step_intervals(steps)


@pytest.mark.parametrize("size", [(0, 512), (512, 0), (-16, 512)])
def test_timesteps_rejects_bad_resolution(size):
  with pytest.raises(ValueError):
    timesteps(size[0], size[1], 12)


class _VelocityModel:
  """Returns the recorded golden velocity after an arbitrary conditioning prefix."""

  def __init__(self, velocity: np.ndarray):
    self.velocity = mx.array(velocity, dtype=mx.float32)
    self.shapes: list[tuple[int, ...]] = []

  def __call__(self, **kwargs):
    x = kwargs["x"]
    self.shapes.append(tuple(int(v) for v in x.shape))
    n = self.velocity.shape[1]
    prefix = mx.zeros((x.shape[0], x.shape[1] - n, x.shape[2]), dtype=mx.float32)
    return mx.concatenate([prefix, self.velocity], axis=1)


def _fake_cond(cond_len: int = 7) -> SimpleNamespace:
  return SimpleNamespace(
    cond_len=cond_len,
    llm_features=mx.zeros((1, cond_len, 8), dtype=mx.bfloat16),
    ref_latents=mx.zeros((1, cond_len, 16), dtype=mx.bfloat16),
    position_ids=mx.zeros((1, cond_len, 3), dtype=mx.int32),
    segment_ids=mx.ones((1, cond_len), dtype=mx.int32),
    indicator=mx.zeros((1, cond_len), dtype=mx.int32),
  )


def test_denoise_step_appends_zeros_and_updates_in_float32():
  z = mx.array(np.full((1, 4, 8), 0.25, dtype=np.float32))
  v = np.full((1, 4, 8), 1.5, dtype=np.float32)
  model = _VelocityModel(v)
  out = denoise_step(model, z, 0.1, 0.3, _fake_cond(3))
  assert model.shapes == [(1, 7, 8)]
  assert out.dtype == mx.float32
  np.testing.assert_array_equal(
    np.asarray(out),
    np.asarray(z) + np.float32(0.3 - 0.1) * v)


def test_denoise_step_rejects_bad_cond_len():
  # The prefix must equal the packed conditioning length; a negative one cannot concatenate.
  model = _VelocityModel(np.zeros((1, 4, 8), dtype=np.float32))
  with pytest.raises(Exception):
    denoise_step(model, mx.zeros((1, 4, 8)), 0.1, 0.3, _fake_cond(-1))


@pytest.mark.skipif(not (GOLDENS / "arrays/step_00_v.npy").is_file(),
                    reason="golden capture is not installed; see docs/IDEOGRAM4MLX.md §9.1 "
                           "(or set IDEOGRAM4MLX_GOLDENS)")
def test_denoise_step_matches_golden_bit_for_bit():
  arrays = GOLDENS / "arrays"
  meta = json.loads((arrays / "step_meta.json").read_text())
  for step in meta:
    index = int(step["index"])
    z_in = np.load(arrays / f"step_{index:02d}_z_in.npy")[None]
    v = np.load(arrays / f"step_{index:02d}_v.npy")[None]
    z_out = np.load(arrays / f"step_{index:02d}_z_out.npy")[None]
    cond = _fake_cond(5)
    got = denoise_step(_VelocityModel(v), mx.array(z_in), step["t"], step["s"], cond)
    assert bits(np.asarray(got)) == bits(z_out), f"step {index}"


@pytest.mark.skipif(not (GOLDENS / "arrays/schedule.npy").is_file(),
                    reason="golden capture is not installed; see docs/IDEOGRAM4MLX.md §9.1 "
                           "(or set IDEOGRAM4MLX_GOLDENS)")
def test_schedule_matches_golden_bits():
  expected = np.load(GOLDENS / "arrays/schedule.npy")
  assert bits(timesteps(1280, 704, len(expected) - 1)) == bits(expected)


@pytest.mark.skipif(not (GOLDENS / "arrays/step_meta.json").is_file(),
                    reason="golden capture is not installed; see docs/IDEOGRAM4MLX.md §9.1 "
                           "(or set IDEOGRAM4MLX_GOLDENS)")
def test_reverse_sampler_order_matches_golden_step_meta():
  arrays = GOLDENS / "arrays"
  schedule = np.load(arrays / "schedule.npy")
  meta = json.loads((arrays / "step_meta.json").read_text())
  assert len(meta) == len(schedule) - 1

  # Capture indices count sampling progress (noise -> clean), while schedule indices
  # count noise -> clean values; the loop traverses those schedule intervals backwards.
  for capture_index, step in enumerate(meta):
    interval = len(schedule) - 2 - capture_index
    assert step["t"] == float(schedule[interval + 1])
    assert step["s"] == float(schedule[interval])

  z0 = np.load(arrays / "z0.npy")
  np.testing.assert_array_equal(np.load(arrays / "step_00_z_in.npy"), z0)
  for index in range(len(meta) - 1):
    np.testing.assert_array_equal(
      np.load(arrays / f"step_{index:02d}_z_out.npy"),
      np.load(arrays / f"step_{index + 1:02d}_z_in.npy"))
  np.testing.assert_array_equal(
    np.load(arrays / f"step_{len(meta) - 1:02d}_z_out.npy"),
    np.load(arrays / "z_final.npy"))


def test_known_schedule_endpoints():
  # 704x1280 is the capture resolution; both endpoints are resolution-independent.
  ts = timesteps(704, 1280, 12)
  assert ts[0] == np.float32(1.0 / (1.0 + math.exp(-7.5))).item()
  assert ts[-1] == np.float32(T_MIN).item()
