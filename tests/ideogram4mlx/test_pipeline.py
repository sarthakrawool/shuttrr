"""The Ideogram 4.6 pipeline: size rules, latent order, and rung-for-rung identity.

The rung test builds a toy-width transformer into a real (tiny) safetensors build and runs
the same one-step sample through resident, staged, stream_wide, stream_tight and adaptive.
Every rung must produce the same latent bits and the same uint8 pixels; that is the port's
hard identity requirement.  The real 8-bit build is measured separately by the slow script.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from mlx.utils import tree_flatten  # noqa: E402

from shutter.core.parts import PartSize, stage_peaks  # noqa: E402
from shutter.core.stream import SafetensorsIndex  # noqa: E402
from shutter.families.ideogram4mlx.model import Transformer  # noqa: E402
from shutter.families.ideogram4mlx.pipeline import (  # noqa: E402
  RUNGS,
  Pipeline,
  part_sizes,
  resolve_size,
  stage_needs,
  unpack_latents,
)

TINY = dict(
  emb_dim=32,
  num_layers=4,
  num_heads=2,
  intermediate_size=64,
  adaln_dim=16,
  in_channels=8,
  ref_in_channels=512,
  llm_features_dim=24,
  rope_theta=500_000,
  mrope_section=(4, 2, 2),
  norm_eps=1e-5,
)


def stored_name(local: str) -> str:
  """Module parameter name -> the released checkpoint's name (``to_out`` gains its ``.0``)."""
  parts = local.split(".")
  if parts[0] == "layers":
    rest = ".".join(parts[2:])
    if rest.startswith("attention.to_out."):
      rest = "attention.to_out.0." + rest[len("attention.to_out."):]
    return f"layers.{parts[1]}.{rest}"
  return local


def save_tiny_build(folder: Path, model: Transformer) -> None:
  """Write ``shell.safetensors`` + one file per block in the released name layout."""
  folder.mkdir(parents=True, exist_ok=True)
  params = dict(tree_flatten(model.parameters()))
  shell = {stored_name(n): a for n, a in params.items()
           if not n.startswith("layers.") and n != "rotary_emb.inv_freq"}
  mx.save_safetensors(str(folder / "shell.safetensors"), shell)
  for i, layer in enumerate(model.layers):
    block = {stored_name(f"layers.{i}.{n}"): a
             for n, a in tree_flatten(layer.parameters())}
    mx.save_safetensors(str(folder / f"block-{i:03d}.safetensors"), block)


class TinyComponent:
  """The duck-typed slice of worker B's Component the pipeline uses."""

  def __init__(self, folder: Path):
    self.folder = Path(folder)
    self.paths = sorted(self.folder.glob("*.safetensors"))
    with SafetensorsIndex([str(p) for p in self.paths]) as ix:
      self._names = list(ix.names())
      self._bytes = int(ix.nbytes())
      pattern = r"^(?:layers)\.(\d+)\."
      import re

      rx = re.compile(pattern)
      self.block_names: list[list[str]] = []
      rest = []
      by_block: dict[int, list[str]] = {}
      for n in self._names:
        m = rx.search(n)
        if m is None:
          rest.append(n)
        else:
          by_block.setdefault(int(m.group(1)), []).append(n)
      self.block_names = [by_block[i] for i in sorted(by_block)]
      self.shell_names = rest

  def names(self, prefix: str = "") -> list[str]:
    return [n for n in self._names if n.startswith(prefix)]

  def load(self, names=None, nocache: bool = False) -> dict:
    wanted = set(self._names if names is None else names)
    out = {}
    for path in self.paths:
      arrays = mx.load(str(path))
      for name, array in arrays.items():
        if name in wanted:
          out[name] = array
      del arrays
    missing = wanted - set(out)
    if missing:
      raise KeyError(f"missing tensors {sorted(missing)[:5]}")
    return out

  def tensor_index(self):
    return SafetensorsIndex([str(p) for p in self.paths], nocache=True)

  def total_bytes(self) -> int:
    return self._bytes

  def block_groups(self):
    return self.block_names, self.shell_names


class TinyBuild:
  def __init__(self, component: TinyComponent):
    self.transformer = component
    self.n_blocks = len(component.block_names)
    self.block_pattern = r"^(?:layers)\.(\d+)\."
    self.bits = None
    self.group_size = None

  def parts(self) -> dict:
    blocks = self.component_blocks()
    total = self.transformer.total_bytes()
    block = max((sum(len(n) for n in g) for g in blocks), default=0)
    return {
      "transformer": {"role": "denoiser", "total": total, "n_blocks": len(blocks),
                      "block": block, "embed": total - block * len(blocks), "dtype": "f32"},
      "vae": {"role": "decoder", "total": 1000, "n_blocks": 0, "block": 0, "embed": 0},
    }

  def component_blocks(self):
    return self.transformer.block_names

  def block_groups(self):
    return self.transformer.block_groups()

  def block_bytes(self):
    return [1] * len(self.transformer.block_names)


def tiny_build(tmp_path: Path) -> tuple[TinyComponent, TinyBuild]:
  mx.random.seed(7)
  model = Transformer(**TINY)
  save_tiny_build(tmp_path / "transformer", model)
  component = TinyComponent(tmp_path / "transformer")
  return component, TinyBuild(component)


def decode_stub(captured: list[np.ndarray]):
  """A fake VAE decoder: a deterministic 256x256 image that depends on every latent value."""
  def decode(z, grid_h: int, grid_w: int):
    array = np.array(z.astype(mx.float32))
    captured.append(array)
    flat = array.reshape(-1)
    header = np.zeros(256, dtype=np.float32)
    header[: min(256, flat.size)] = flat[:256]
    picture = np.tile(((header * 37.0).astype(np.uint8).reshape(16, 16))[:, :, None],
                      (16, 16, 3))
    return picture

  return decode


def text_stub(features: np.ndarray):
  def encode(prompt: str, has_references: bool = False):
    return mx.array(features)

  return encode


def make_pipeline(component: TinyComponent, decode, *, rung: str) -> Pipeline:
  mx.random.seed(3)
  features = (np.arange(3 * TINY["llm_features_dim"], dtype=np.float32)
              .reshape(3, TINY["llm_features_dim"]) / 97.0 - 0.2)
  return Pipeline(
    component=component,
    config=TINY,
    rung=rung,
    text_encode=text_stub(features),
    vae_decode=decode,
  )


def test_resolve_size_rules(tmp_path):
  width, height, resize = resolve_size(None, None, [])
  assert (width, height) == (1536, 2048) and resize is None

  reference = np.zeros((512, 640, 3), dtype=np.uint8)
  with pytest.raises(ValueError):
    # a reference that snaps below the model's 256 px floor is rejected
    resolve_size(None, None, [np.zeros((100, 150, 3), dtype=np.uint8)])
  width, height, resize = resolve_size(None, None, [reference])
  assert (width, height) == (640, 512)
  assert resize == (640, 512)

  assert resolve_size(768, 512, []) == (512, 768, None)
  with pytest.raises(ValueError):
    resolve_size(512, None, [])
  with pytest.raises(ValueError):
    resolve_size(100, 100, [])
  with pytest.raises(ValueError):
    resolve_size(300, 512, [])   # height is not a multiple of 16


def test_unpack_latents_matches_the_reference_patch_order():
  grid_h, grid_w, channels = 2, 3, 128
  values = np.arange(grid_h * grid_w * channels, dtype=np.float32).reshape(
    1, grid_h * grid_w, channels)
  out = unpack_latents(mx.array(values), grid_h, grid_w)
  assert out.shape == (1, 32, grid_h * 2, grid_w * 2)

  # reference: view(B, gh, gw, 2, 2, 32) -> permute(0,5,1,3,2,4) -> (B,32,gh*2,gw*2)
  ref = values.reshape(1, grid_h, grid_w, 2, 2, 32)
  ref = ref.transpose(0, 5, 1, 3, 2, 4)
  ref = ref.reshape(1, 32, grid_h * 2, grid_w * 2)
  np.testing.assert_array_equal(np.array(out), ref)

  with pytest.raises(ValueError):
    unpack_latents(mx.zeros((1, 5, 128)), 2, 3)


def test_part_sizes_and_stage_needs(tmp_path):
  component, build = tiny_build(tmp_path)
  parts = part_sizes(build)
  by_name = {p.name: p for p in parts}
  assert by_name["dit"].role == "denoiser"
  assert by_name["dit"].total == component.total_bytes()
  assert by_name["dit"].n_blocks == TINY["num_layers"]
  assert by_name["vae"].role == "decoder"

  needs = stage_needs(704, 1280)
  assert needs.denoise > 0 and needs.decode > 0 and needs.encode > 0
  resident = stage_peaks(parts, needs, "resident")
  tight = stage_peaks(parts, needs, "stream_tight")
  assert tight["denoise"] < resident["denoise"]
  assert tight["decode"] < resident["decode"]


def test_pipeline_rungs_are_bit_identical(tmp_path):
  component, _build = tiny_build(tmp_path)
  height = width = 256
  num_image = (height // 16) * (width // 16)
  rng = np.random.default_rng(0)
  z0 = mx.array(rng.standard_normal((1, num_image, TINY["in_channels"])).astype(np.float32))

  latents = {}
  images = {}
  streamed = ("staged", "stream_wide", "stream_tight", "adaptive")
  for rung in ("resident", "split", *streamed):
    captured: list[np.ndarray] = []
    pipe = make_pipeline(component, decode_stub(captured), rung=rung)
    out = pipe.run("a lighthouse on a cliff", height=height, width=width, seed=0,
                   steps=1, latents0=z0)
    assert len(out) == 1 and out[0].dtype == np.uint8
    assert out[0].shape == (height, width, 3)
    latents[rung] = captured[-1]
    images[rung] = out[0]
    if rung in streamed:
      assert pipe._resident is None
    else:
      assert pipe._resident is not None
    pipe.close()

  reference = latents["resident"]
  for rung in streamed:
    np.testing.assert_array_equal(latents[rung], reference)
    np.testing.assert_array_equal(images[rung], images["resident"])


def test_pipeline_reference_path_and_count(tmp_path):
  component, _build = tiny_build(tmp_path)
  captured: list[np.ndarray] = []
  pipe = make_pipeline(component, decode_stub(captured), rung="stream_tight")
  reference = np.zeros((256, 256, 3), dtype=np.uint8)
  reference[64:192, 64:192] = 255

  def encode(pixels: mx.array):
    # (1,3,32,32) -> normalised (1,32,32,32), then pipeline transposes back to NCHW
    nhwc = mx.zeros((1, 32, 32, 32), dtype=mx.float32)
    return nhwc

  pipe._vae_encode = encode
  out = pipe.run("repaint the square", height=256, width=256, references=[reference],
                 seed=1, steps=1, count=2)
  assert len(out) == 2
  assert out[0].shape == (256, 256, 3)
  assert not np.array_equal(out[0], out[1])
  pipe.close()

  # auto-size uses the first reference's original size and resizes back to it
  captured.clear()
  pipe = make_pipeline(component, decode_stub(captured), rung="resident")
  pipe._vae_encode = encode
  out = pipe.run("repaint the square", references=[np.zeros((300, 640, 3), dtype=np.uint8)],
                 seed=2, steps=1)
  assert out[0].shape == (300, 640, 3)
  pipe.close()


def test_pipeline_rejects_bad_requests(tmp_path):
  component, _build = tiny_build(tmp_path)
  captured: list[np.ndarray] = []
  pipe = make_pipeline(component, decode_stub(captured), rung="resident")
  with pytest.raises(ValueError):
    pipe.run("x", height=256, width=256, seed=0, steps=1, latents0=mx.zeros((1, 4, 8)))
  with pytest.raises(ValueError):
    pipe.run("x", height=256, width=256, seed=0, steps=1, count=9)
  with pytest.raises(NotImplementedError):
    pipe.run("x", height=256, width=256, seed=0, steps=1, snapback=True)
  pipe.close()
