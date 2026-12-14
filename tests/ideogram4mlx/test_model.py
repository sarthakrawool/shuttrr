"""The Ideogram 4.6 transformer: wiring, packing, and a real block-0 check.

The small tests build a toy-width transformer, so they run without weights.  The last
test loads the released block 0 (about 1.1 GB) and compares it with the torch capture;
it is skipped when either the capture or the checkpoint is not on this machine.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten  # noqa: E402

from shutter.families.ideogram4mlx.blocks import (  # noqa: E402
  IMAGE_TOKENS,
  LLM_TOKENS,
  PRECISION,
  REFERENCE_TOKENS,
  normalize_transformer_name,
)
from shutter.families.ideogram4mlx.model import (  # noqa: E402
  DEFAULT_CONFIG,
  Transformer,
  config_from_json,
  parameter_names,
)

REPO = Path(__file__).resolve().parents[2]
GOLDENS = Path(os.environ.get(
  "IDEOGRAM4MLX_GOLDENS",
  REPO / "tests/ideogram4mlx/goldens/ref2_704x1280_seed1234",
))
WEIGHTS = Path(os.environ.get("IDEOGRAM4MLX_WEIGHTS", "/Users/sarthakrawool/Models/ideogram-4.6-dev"))

TINY = dict(
  emb_dim=64,
  num_layers=2,
  num_heads=4,
  intermediate_size=128,
  adaln_dim=32,
  in_channels=8,
  ref_in_channels=16,
  llm_features_dim=32,
  rope_theta=500_000,
  mrope_section=(3, 3, 2),
  norm_eps=1e-5,
)


def tiny_model(**overrides) -> Transformer:
  return Transformer(**{**TINY, **overrides})


def make_inputs(model: Transformer, *, length: int = 6, cond_len: int = 2, seed: int = 0):
  rng = np.random.default_rng(seed)
  indicator = np.array([LLM_TOKENS] * cond_len + [IMAGE_TOKENS] * (length - cond_len),
                       dtype=np.int32)[None]
  positions = np.zeros((1, length, 3), dtype=np.int32)
  for axis in range(3):
    positions[0, :, axis] = np.arange(length, dtype=np.int32)
  positions[0, cond_len:, 0] = 65536
  segment = np.ones((1, length), dtype=np.int32)
  llm = np.zeros((1, length, model.emb_dim), dtype=np.float32)
  llm[:, :cond_len] = rng.standard_normal((1, cond_len, model.emb_dim))
  refs = np.zeros((1, length, TINY["ref_in_channels"]), dtype=np.float32)
  refs[:, :cond_len] = rng.standard_normal((1, cond_len, TINY["ref_in_channels"]))
  x = np.zeros((1, length, TINY["in_channels"]), dtype=np.float32)
  x[:, cond_len:] = rng.standard_normal((1, length - cond_len, TINY["in_channels"]))
  return dict(
    llm_features=mx.array(llm, dtype=PRECISION),
    x=mx.array(x, dtype=PRECISION),
    ref_latents=mx.array(refs, dtype=PRECISION),
    position_ids=mx.array(positions),
    segment_ids=mx.array(segment),
    indicator=mx.array(indicator),
  )


class _Component:
  """The two methods ``Transformer.from_component`` needs."""

  def __init__(self, tensors: dict[str, mx.array]):
    self.tensors = tensors

  def names(self):
    return list(self.tensors)

  def load(self, names, nocache: bool = True):
    return {name: self.tensors[name] for name in names}


def test_config_from_json_maps_diffusers_keys():
  cfg = config_from_json({
    "num_attention_heads": 18,
    "attention_head_dim": 256,
    "num_layers": 34,
    "intermediate_size": 12288,
    "in_channels": 128,
    "ref_in_channels": 512,
    "llm_features_dim": 53248,
    "rope_theta": 5_000_000,
    "mrope_section": [24, 20, 20],
    "norm_eps": 1e-5,
  })
  assert cfg["emb_dim"] == 4608
  assert cfg["num_heads"] == 18
  assert cfg["mrope_section"] == (24, 20, 20)
  assert cfg["num_layers"] == 34
  assert cfg == DEFAULT_CONFIG


def test_forward_shape_and_dtype():
  model = tiny_model()
  inputs = make_inputs(model)
  out = model(**inputs, t=0.5)
  assert out.shape == (1, 6, TINY["in_channels"])
  assert out.dtype == mx.float32
  assert np.isfinite(np.asarray(out)).all()


def test_forward_is_deterministic_and_indicator_gates_modalities():
  model = tiny_model()
  inputs = make_inputs(model)
  first = np.asarray(model(**inputs, t=0.25))
  second = np.asarray(model(**inputs, t=0.25))
  np.testing.assert_array_equal(first, second)

  # Changing a text row changes the image-token velocity through attention.
  changed = dict(inputs)
  llm = np.asarray(inputs["llm_features"].astype(mx.float32)).copy()
  llm[:, 0] += 1.0
  changed["llm_features"] = mx.array(llm, dtype=PRECISION)
  other = np.asarray(model(**changed, t=0.25))
  assert not np.array_equal(first, other)


def test_prepare_returns_tables_in_block_dtypes():
  model = tiny_model()
  inputs = make_inputs(model)
  cos, sin, mask = model.prepare(inputs["position_ids"], inputs["segment_ids"])
  assert cos.shape == sin.shape == (1, 6, model.head_dim)
  assert cos.dtype == PRECISION and sin.dtype == PRECISION
  assert mask.shape == (1, 1, 6, 6)
  assert np.asarray(mask).all()


def test_mask_hides_other_segments_and_padding():
  model = tiny_model()
  inputs = make_inputs(model)
  segment = np.ones((1, 6), dtype=np.int32)
  segment[0, 3:] = -1
  _, _, mask = model.prepare(inputs["position_ids"], mx.array(segment))
  m = np.asarray(mask)
  assert m[0, 0, 0, 1] and not m[0, 0, 0, 3]
  assert not m[0, 0, 3, 0]


def test_adaln_input_shapes_and_cast():
  model = tiny_model()
  one = model.adaln_input(0.5)
  batch = model.adaln_input(mx.array([0.1, 0.9], dtype=mx.float32))
  assert one.shape == (1, 1, TINY["adaln_dim"])
  assert batch.shape == (2, 1, TINY["adaln_dim"])
  assert one.dtype == PRECISION


def test_forward_without_layers_requires_a_runner():
  model = tiny_model(build_layers=False)
  inputs = make_inputs(model)
  with pytest.raises(ValueError, match="block runner"):
    model(**inputs, t=0.5)


def test_forward_resident_matches_block_runner():
  model = tiny_model()
  inputs = make_inputs(model)
  resident = np.asarray(model(**inputs, t=0.4))

  def runner(h, cos, sin, mask, adaln):
    for layer in model.layers:
      h = layer(h, mask, cos, sin, adaln)
      mx.eval(h)
    return h

  streamed = np.asarray(model(**inputs, t=0.4, blocks=runner))
  np.testing.assert_array_equal(resident, streamed)


def test_from_component_round_trip_and_rename():
  model = tiny_model()
  tensors = {name: value for name, value in tree_flatten(model.parameters())}
  stored = {}
  for name, value in tensors.items():
    # The checkpoint stores the output projection inside nn.Sequential.
    stored[name.replace("attention.to_out.weight", "attention.to_out.0.weight")] = value
  loaded = Transformer.from_component(_Component(stored), config=TINY)
  inputs = make_inputs(model)
  np.testing.assert_array_equal(
    np.asarray(model(**inputs, t=0.3)),
    np.asarray(loaded(**inputs, t=0.3)))


def test_parameter_names_and_normalisation():
  model = tiny_model()
  names = parameter_names(model)
  assert "layers.0.attention.to_q.weight" in names
  assert "layers.1.feed_forward.w3.weight" in names
  assert "llm_cond_proj.weight" in names
  assert normalize_transformer_name("layers.7.attention.to_out.0.weight") == \
    "layers.7.attention.to_out.weight"
  assert normalize_transformer_name("input_proj.weight") == "input_proj.weight"


@pytest.fixture
def _gpu():
  """Other test modules leave MLX on the CPU (mx.set_default_device(mx.cpu)); the 8-bit block parity
  golden was captured on Metal, where the quantised matmul error stays inside the test's bounds."""
  prev = mx.default_device()
  mx.set_default_device(mx.gpu)
  yield
  mx.set_default_device(prev)


class _RawShards:
  """A header-only view of the released transformer shards (one tensor at a time)."""

  def __init__(self, folder: Path):
    from shutter.core.stream import SafetensorsIndex

    paths = sorted(str(p) for p in folder.glob("*.safetensors"))
    if not paths:
      raise FileNotFoundError(f"no safetensors in {folder}")
    self.index = SafetensorsIndex(paths)

  def names(self):
    return self.index.names()

  def load(self, names, nocache: bool = True):
    self.index.set_nocache(nocache)
    return {name: self.index.to_mlx(name) for name in names}


@pytest.mark.skipif(not (GOLDENS / "arrays/block_00_out.npy").is_file(),
                    reason="removed block golden is not installed; restore per "
                           "tests/ideogram4mlx/REMOVED_GOLDENS.md (or set IDEOGRAM4MLX_GOLDENS)")
@pytest.mark.skipif(not (WEIGHTS / "transformer").is_dir(),
                    reason="released Ideogram 4.6 checkpoint is not on this machine")
def test_block_zero_matches_torch_golden(_gpu):
  arrays = GOLDENS / "arrays"
  meta = json.loads((arrays / "step_meta.json").read_text())
  component = _RawShards(WEIGHTS / "transformer")
  model = Transformer.from_component(component, config={**DEFAULT_CONFIG, "num_layers": 1})

  positions = mx.array(np.load(arrays / "packed_position_ids.npy"))[None]
  segments = mx.array(np.load(arrays / "packed_segment_ids.npy"))[None]
  cos, sin, mask = model.prepare(positions, segments)

  golden_adaln = np.load(arrays / "adaln_input.npy")
  adaln = np.asarray(model.adaln_input(meta[0]["t"]).astype(mx.float32))
  np.testing.assert_allclose(adaln.reshape(-1), golden_adaln.reshape(-1),
                             rtol=0, atol=1e-30)

  block_in = np.load(arrays / "block_00_in.npy")
  block_out = np.load(arrays / "block_00_out.npy")
  out = np.asarray(model.layers[0](
    mx.array(block_in).astype(PRECISION), mask, cos, sin,
    mx.array(adaln).astype(PRECISION)).astype(mx.float32))
  delta = np.abs(out.astype(np.float32) - block_out)
  assert delta.max() <= 0.07, f"max |delta| {delta.max():.4g}"
  assert delta.mean() <= 1e-4, f"mean |delta| {delta.mean():.4g}"
