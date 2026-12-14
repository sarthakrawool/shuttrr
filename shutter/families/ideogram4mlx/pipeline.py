"""Ideogram 4.6 dev on MLX: one prompt from text to uint8 pixels.

The reference (``pipeline_ideogram4_6.py``) runs three towers in a fixed order:

    text encoder -> VAE encoder (references only) -> DiT sampler -> VAE decoder

and the memory step only changes *how* the DiT is held: the whole 34-block stack resident,
loaded for the request and dropped before decode, or read from the SSD a slot at a time.
Every rung runs the same ops on the same bytes, so the decoded picture is identical; the
tests compare resident against the streaming runner bit for bit.

This module owns the orchestration, not the towers: text features, reference pixels and
latents arrive through the worker C/D contracts (``text_encoder.encode``,
``vae_encode``/``vae_decode``) and a ``weights.Build``/``weights.Component`` supplies the
checkpoint.  Imports of those modules are lazy so the DiT tests run without them.
"""

from __future__ import annotations

import gc
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

import mlx.core as mx

from shutter.core.parts import PartSize, StageNeeds

from .blocks import Block, block_local_name
from .conditioning import (
  PackedConditioning,
  ReferenceConditioning,
  check_output_size,
  pack_conditioning,
  preprocess_references,
  project_llm,
  snap_reference_size,
)
from .model import DEFAULT_CONFIG, Transformer
from .sampler import (
  DEFAULT_ALPHA,
  DEFAULT_MU,
  DEFAULT_STEPS,
  DEFAULT_STD,
  denoise_step,
  timesteps,
)

GB = 1024**3
MB = 1024**2

#: the 3:4 poster size this port was asked for (width, height)
DEFAULT_SIZE = (1536, 2048)
#: the build the adapter installs; ``SHUTTER_IDEOGRAM4MLX_BUILD`` overrides it
DEFAULT_BUILD = Path("~/.shutter/models/Ideogram-4.6-MLX-8bit")
BUILD_ENV = "SHUTTER_IDEOGRAM4MLX_BUILD"

#: the torch adapter's request limits
MAX_REFERENCES = 8
MAX_COUNT = 8

#: what each memory step keeps.  ``resident`` / ``split`` leave the DiT loaded between
#: requests; ``staged`` loads it for the request and frees it before decode; the streamed
#: rungs keep only the embedders and read 8 / 2 block slots; ``adaptive`` starts at 2 and
#: pins blocks while the Mac has headroom.
RUNGS: dict[str, dict[str, Any]] = {
  "resident": {"window": 0, "keep": True},
  "split": {"window": 0, "keep": True},
  "staged": {"window": 0, "keep": False},
  "stream_wide": {"window": 8, "keep": False},
  "stream_tight": {"window": 2, "keep": False},
  "adaptive": {"window": 2, "keep": False, "adaptive": True},
}
#: the fast render default: the streamed rungs are far too slow to be a render default
DEFAULT_RUNG = "resident"


# --------------------------------------------------------------------------------------
# sizes and small helpers
# --------------------------------------------------------------------------------------


def resolve_size(
  height: Optional[int],
  width: Optional[int],
  references: Sequence[Any] = (),
) -> tuple[int, int, Optional[tuple[int, int]]]:
  """``(width, height, resize_to)`` for one request, following the reference.

  With references and neither side given, generate at the first reference's size snapped to
  the 32 px reference grid and resize the result back to that reference's original size.
  Text-to-image defaults to :data:`DEFAULT_SIZE`.  ``resize_to`` is ``(width, height)``.
  """
  if (height is None) != (width is None):
    raise ValueError("pass both height and width, or neither")
  resize_to: Optional[tuple[int, int]] = None
  if height is None or width is None:
    if references:
      first = references[0]
      original_w, original_h = _image_size(first)
      width, height = snap_reference_size(original_w, original_h)
      resize_to = (original_w, original_h)
    else:
      width, height = DEFAULT_SIZE
  width, height = int(width), int(height)
  check_output_size(width, height)
  return width, height, resize_to


def _image_size(image: Any) -> tuple[int, int]:
  """``(width, height)`` of an HxWx3 array or a PIL image, without copying pixels."""
  if hasattr(image, "size") and not isinstance(image, np.ndarray):
    return int(image.size[0]), int(image.size[1])
  array = np.asarray(image)
  if array.ndim != 3 or array.shape[2] != 3:
    raise ValueError(f"reference image is not HxWx3 RGB (shape {array.shape})")
  return int(array.shape[1]), int(array.shape[0])


def _build_path(build: Any = None) -> Any:
  """Normalise the build argument: a folder becomes a ``weights.Build``, an object stays."""
  if build is None:
    build = os.environ.get(BUILD_ENV) or DEFAULT_BUILD
  if isinstance(build, (str, os.PathLike)):
    from .weights import open_build  # worker B; lazily imported so tests need no loader

    return open_build(Path(build).expanduser())
  return build


def _manifest_parts(build: Any) -> dict[str, Any]:
  if build is None:
    return {}
  try:
    return dict(build.parts() or {})
  except Exception:
    manifest = getattr(build, "manifest", None) or {}
    return dict(manifest.get("parts") or {})


def _component(build: Any, name: str) -> Any:
  if build is None:
    return None
  return getattr(build, name, None)


def _n_blocks(build: Any, component: Any) -> int:
  n = getattr(build, "n_blocks", None) if build is not None else None
  if n:
    return int(n)
  if component is not None and hasattr(build, "block_groups"):
    groups, _ = build.block_groups()
    return len(groups)
  return 0


def _block_bytes(build: Any, component: Any, n_blocks: int) -> int:
  if build is not None and hasattr(build, "block_bytes"):
    sizes = build.block_bytes()
    if sizes:
      return int(max(sizes))
  if component is not None and n_blocks:
    return int(component.total_bytes() // n_blocks)
  return 0


# --------------------------------------------------------------------------------------
# memory declarations (shutter.core.parts)
# --------------------------------------------------------------------------------------


def part_sizes(build: Any = None) -> list[PartSize]:
  """The parts a request loads, from the build manifest (or the component sizes)."""
  build = _build_path(build)
  manifest = _manifest_parts(build)
  out: list[PartSize] = []
  roles = {
    "transformer": ("dit", "denoiser"),
    "text_encoder": ("text_encoder", "text_encoder"),
    "vae": ("vae", "decoder"),
    "vae_encoder": ("vae_encoder", "image_encoder"),
  }
  for key, (name, role) in roles.items():
    entry = manifest.get(key)
    if entry:
      out.append(PartSize(
        name=name,
        role=str(entry.get("role") or role),
        total=int(entry.get("total") or 0),
        n_blocks=int(entry.get("n_blocks") or 0),
        block=int(entry.get("block") or 0),
        embed=int(entry.get("embed") or 0),
      ))
  present = {p.name for p in out}
  for key, (name, role) in roles.items():
    if name in present:
      continue
    comp = _component(build, key)
    if comp is None:
      continue
    n = _n_blocks(build, comp) if key == "transformer" else 0
    block = _block_bytes(build, comp, n) if key == "transformer" else 0
    total = int(comp.total_bytes())
    out.append(PartSize(name=name, role=role, total=total, n_blocks=n, block=block,
                        embed=max(0, total - n * block) if key == "transformer" else 0))
  return out


def stage_needs(height: int, width: int) -> StageNeeds:
  """Working memory per stage.  Derived from the reference's 704x1280 measurement."""
  if height <= 0 or width <= 0:
    raise ValueError(f"invalid resolution {width}x{height}")
  pixels = float(height) * float(width)
  tokens = float(max(1, height // 16)) * float(max(1, width // 16))
  area = pixels / float(704 * 1280)
  # one denoiser step: 6620x4608 bf16 residual stream plus attention workspace
  denoise = 4.5 * GB * max(1.0, tokens / 6620.0)
  # decoder activations grow with the latent grid (its mid-block attention is chunked)
  decode = 1.5 * GB * max(1.0, area)
  image = 2.0 * GB * max(1.0, area)
  return StageNeeds(
    encode=int(0.75 * GB),
    image=int(image),
    denoise=int(denoise),
    decode=int(decode),
    carried=96 * MB,
  )


# --------------------------------------------------------------------------------------
# latents and decode helpers
# --------------------------------------------------------------------------------------


def unpack_latents(z: mx.array, grid_h: int, grid_w: int) -> mx.array:
  """Packed ``(B, gh*gw, 128)`` -> ``(B, 32, 2*gh, 2*gw)`` in the reference's patch order."""
  z = z.astype(mx.float32)
  if z.ndim != 3 or z.shape[1] != grid_h * grid_w or z.shape[2] != 128:
    raise ValueError(f"packed latents must be (B, {grid_h * grid_w}, 128); got {z.shape}")
  batch = z.shape[0]
  z = z.reshape(batch, grid_h, grid_w, 2, 2, 32)
  z = z.transpose(0, 5, 1, 3, 2, 4)          # B, C, gh, py, gw, px
  return z.reshape(batch, 32, grid_h * 2, grid_w * 2)


def _seed_noise(seed: int, shape: tuple[int, ...]) -> mx.array:
  mx.random.seed(int(seed))
  z = mx.random.normal(shape).astype(mx.float32)
  mx.eval(z)
  return z


def _as_uint8_image(output: Any) -> np.ndarray:
  array = np.asarray(output)
  if array.ndim == 4:
    array = array[0]
  if array.ndim != 3 or array.shape[2] != 3:
    raise ValueError(f"vae_decode returned {array.shape}, expected (H, W, 3)")
  if array.dtype != np.uint8:
    array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
  return array


def _resize_uint8(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
  """Bicubic resize back to the first reference's exact size (the reference's last step)."""
  if (image.shape[1], image.shape[0]) == tuple(size):
    return image
  return np.asarray(Image.fromarray(image).resize(tuple(size), Image.Resampling.BICUBIC))


def _call_decode(decode: Callable[..., Any], z: mx.array, grid_h: int, grid_w: int) -> Any:
  """Call a worker-D decoder, packed first and unpacked if its signature says so."""
  try:
    inspect.signature(decode).bind(z, grid_h, grid_w)
  except (TypeError, ValueError):
    return decode(unpack_latents(z, grid_h, grid_w))
  return decode(z, grid_h, grid_w)


# --------------------------------------------------------------------------------------
# the pipeline
# --------------------------------------------------------------------------------------


class Pipeline:
  """One Ideogram 4.6 MLX build, with resident, staged and streamed denoisers.

  ``build`` / ``component`` and the three tower callables are injectable so the sampler
  can be exercised without the 15 GB text tower or the VAE.  When a tower is not injected
  it is loaded from the build on first use and dropped after its stage.
  """

  def __init__(
    self,
    model_dir: Optional[Any] = None,
    *,
    build: Any = None,
    component: Any = None,
    config: Optional[dict[str, Any]] = None,
    rung: str = DEFAULT_RUNG,
    text_encoder: Any = None,
    text_encode: Optional[Callable[..., Any]] = None,
    vae: Any = None,
    vae_encode: Optional[Callable[[mx.array], mx.array]] = None,
    vae_decode: Optional[Callable[..., Any]] = None,
    bits: Optional[int] = None,
    group_size: Optional[int] = None,
    free_text: bool = True,
    adaptive_config: Any = None,
    adaptive_log: Optional[str] = None,
    adaptive_fixed: Optional[int] = None,
    adaptive_pending: int = 0,
    adaptive_protected: Optional[Callable[[], bool]] = None,
    report: Optional[Callable[[float, str], None]] = None,
    check_cancelled: Optional[Callable[[], None]] = None,
  ) -> None:
    if rung not in RUNGS:
      raise ValueError(f"unknown rung {rung!r}; choose from {sorted(RUNGS)}")
    self.model_dir = None if model_dir is None else Path(model_dir).expanduser()
    self._build_arg = build if build is not None else self.model_dir
    self._build_obj: Any = None
    self._component = component
    self._config = dict(config) if config else None
    self.rung = rung
    self.bits = bits
    self.group_size = group_size
    self.free_text = bool(free_text)
    self._text = text_encoder
    self._text_fn = text_encode
    self._owns_text = False
    self._vae = vae
    self._vae_encode = vae_encode
    self._vae_decode = vae_decode
    self._vae_encoder_obj: Any = None
    self._vae_decoder_obj: Any = None
    self._owns_vae = False
    self._resident: Optional[Transformer] = None
    self._active_runner: Any = None
    self.stream_stats: dict[str, Any] = {}
    self.adaptive_summary: dict[str, Any] = {}
    self.stage_seconds: dict[str, float] = {}
    self.last_peak_bytes: int = 0
    self.adaptive_config = adaptive_config
    self.adaptive_log = adaptive_log
    self.adaptive_fixed = adaptive_fixed
    self.adaptive_pending = int(adaptive_pending)
    self.adaptive_protected = adaptive_protected
    self.report = report or (lambda frac, stage: None)
    self.check = check_cancelled or (lambda: None)
    self._last_report = 0.0
    self._peak0 = int(mx.get_peak_memory())

  # -- build and weights ----------------------------------------------------------------

  @property
  def build(self) -> Any:
    if self._build_obj is None:
      self._build_obj = _build_path(self._build_arg)
    return self._build_obj

  @property
  def component(self) -> Any:
    if self._component is None:
      build = self.build
      self._component = _component(build, "transformer")
    if self._component is None:
      raise ValueError("no transformer component: pass component= or a build with transformer/")
    return self._component

  @property
  def config(self) -> dict[str, Any]:
    if self._config is None:
      cfg = dict(DEFAULT_CONFIG)
      folder = getattr(self.component, "folder", None)
      path = Path(folder) / "config.json" if folder is not None else None
      if path is not None and path.is_file():
        from .model import config_from_json

        cfg.update(config_from_json(json.loads(path.read_text())))
      self._config = cfg
    return self._config

  def _quantize_hook(self) -> Optional[Callable[[Any, list[str]], None]]:
    """``nn.quantize`` the modules whose stored names carry ``.scales``, in place."""
    comp = self.component
    names = comp.names()
    if not any(name.endswith(".scales") for name in names):
      return None
    build = self._build_obj
    bits = int(self.bits or getattr(build, "bits", 0) or 8)
    group = int(self.group_size or getattr(build, "group_size", 0) or 64)

    def hook(module: Any, local_names: Sequence[str]) -> None:
      from mlx import nn

      bases = {name[: -len(".scales")] for name in local_names if name.endswith(".scales")}
      if bases:
        nn.quantize(module, group_size=group, bits=bits,
                    class_predicate=lambda path, _m: path in bases)

    return hook

  def _load_resident(self) -> Transformer:
    if self._resident is None:
      hook = self._quantize_hook()
      self._resident = Transformer.from_component(
        self.component, config=self.config, quantize=hook)
    return self._resident

  def _load_shell(self) -> Transformer:
    hook = self._quantize_hook()
    return Transformer.from_component(
      self.component, config=self.config, build_layers=False, quantize=hook)

  def _block_shell(self, stored_names: Sequence[str]) -> Block:
    shell = Block(
      self.config["emb_dim"], self.config["intermediate_size"],
      self.config["num_heads"], self.config["adaln_dim"])
    hook = self._quantize_hook()
    if hook is not None:
      hook(shell, [block_local_name(name) for name in stored_names])
    return shell

  # -- block runners --------------------------------------------------------------------

  def _groups(self) -> list[list[str]]:
    build = self._build_obj
    if build is not None and hasattr(build, "block_groups"):
      groups, _ = build.block_groups()
      return [list(g) for g in groups]
    from shutter.core.stream import group_names_by_block

    pattern = getattr(build, "block_pattern", None) or r"^(?:layers)\.(\d+)\."
    groups, _ = group_names_by_block(self.component.names(), pattern=pattern)
    return [list(g) for g in groups]

  def _streamed_runner(self, window: int) -> Any:
    from shutter.core.stream import SlotStreamer, StreamedStack

    groups = self._groups()
    comp = self.component
    index = comp.tensor_index()
    index.set_nocache(True)
    streamer = SlotStreamer(index, groups, window=window, readahead=max(1, window - 1),
                            cyclic=True, nocache=True)
    shells = [self._block_shell(groups[0]) for _ in range(2 if window > 1 else 1)]
    stack = StreamedStack(shells, streamer, strip_prefix_fn=block_local_name)
    ctx: dict[str, Any] = {}

    def apply(shell: Block, h: mx.array, _i: int) -> mx.array:
      return shell(h, ctx["mask"], ctx["cos"], ctx["sin"], ctx["adaln"])

    class Runner:
      stats: dict[str, Any] = {}

      def __call__(self, h, cos, sin, mask, adaln):
        ctx.update(cos=cos, sin=sin, mask=mask, adaln=adaln)
        return stack.run(h, apply=apply)

      def close(self) -> None:
        self.stats = streamer.stats()
        streamer.close()
        index.close()

    self._active_runner = Runner()
    return self._active_runner

  def _adaptive_runner(self) -> Any:
    from mlx.utils import tree_flatten, tree_unflatten
    from shutter.core import adaptive as A

    groups = self._groups()
    comp = self.component
    index = comp.tensor_index()
    index.set_nocache(True)
    unit = max((index.nbytes(g) for g in groups), default=1)
    probe = A.default_fast_probe()
    cfg = self.adaptive_config or A.AdaptiveConfig()
    if not cfg.wired_limit_bytes:
      cfg.wired_limit_bytes = A.wired_limit_bytes(
        probe if isinstance(probe, A.FastMacProbe) else None)
    ctl = A.AdaptiveController(
      unit, unit, len(groups), config=cfg, probe=probe,
      pending_bytes=self.adaptive_pending, protected=self.adaptive_protected,
      log_path=self.adaptive_log)
    shell = self._block_shell(groups[0])
    empty = mx.zeros((0,), dtype=mx.float32)
    ctx: dict[str, Any] = {}

    def run_block(i: int, tensors: dict[str, Any], x: mx.array) -> mx.array:
      local = {block_local_name(name): value for name, value in tensors.items()}
      shell.update(tree_unflatten(list(local.items())), strict=True)
      out = shell(x, ctx["mask"], ctx["cos"], ctx["sin"], ctx["adaln"])
      mx.eval(out)
      shell.update(tree_unflatten([(name, empty) for name in local]), strict=False)
      return out

    stack = A.AdaptiveStack(index, groups, run_block, ctl, check=self.check,
                            fixed_units=self.adaptive_fixed)

    class Runner:
      stats: dict[str, Any] = {}

      def __init__(self) -> None:
        self.controller = ctl

      def __call__(self, h, cos, sin, mask, adaln):
        ctx.update(cos=cos, sin=sin, mask=mask, adaln=adaln)
        return stack(h)

      def close(self) -> None:
        if stack.closed:
          return
        info = stack.close()
        self.stats = info.pop("stream", {})
        pipe.adaptive_summary = info
        index.close()

    pipe = self
    self._active_runner = Runner()
    return self._active_runner

  def _dit(self, rung: str):
    """``(model, blocks, release)``; ``release()`` frees the rung's DiT memory."""
    spec = RUNGS[rung]
    if not spec["window"]:
      model = self._load_resident()
      keep = bool(spec["keep"])

      def release() -> None:
        if keep:
          return
        if self._resident is model:
          self._resident = None
        gc.collect()
        mx.clear_cache()

      return model, None, release

    model = self._load_shell()
    runner = self._adaptive_runner() if spec.get("adaptive") else self._streamed_runner(spec["window"])

    def release() -> None:
      runner.close()
      self.stream_stats = dict(getattr(runner, "stats", {}) or {})
      gc.collect()
      mx.clear_cache()

    return model, runner, release

  # -- text -----------------------------------------------------------------------------

  def _encode_text(self, prompt: str, has_references: bool) -> mx.array:
    if self._text_fn is not None:
      try:
        out = self._text_fn(prompt, has_references)
      except TypeError:
        out = self._text_fn(prompt)
    else:
      if self._text is None:
        from .text_encoder import Ideogram46TextEncoder  # worker C

        self._text = Ideogram46TextEncoder(
          self.build.text_encoder.folder, tokenizer_dir=self.build.tokenizer)
        self._owns_text = True
      out = self._text.encode(prompt, has_reference_images=has_references)
    if isinstance(out, tuple):
      out = out[-1]
    features = out
    while features.ndim > 2 and features.shape[0] == 1:
      features = features[0]
    if features.ndim != 2:
      raise ValueError(f"text encoder returned {tuple(features.shape)}, expected (T, F)")
    features = features.astype(mx.float32)
    mx.eval(features)
    if self._owns_text and self.free_text:
      self._text = None
      self._owns_text = False
      gc.collect()
      mx.clear_cache()
    return features

  # -- VAE -----------------------------------------------------------------------------

  def _vae_files(self) -> list[Path]:
    folder = self.build.vae.folder
    files = sorted(Path(folder).glob("*.safetensors"))
    preferred = [p for p in files if p.name == "diffusion_pytorch_model.safetensors"]
    return preferred or files

  def _load_vae_part(self, *, encoder: bool, decoder: bool) -> Any:
    from .vae import load_vae  # worker D

    files = self._vae_files()
    if not files:
      raise FileNotFoundError(f"no safetensors in {self.build.vae.folder}")
    # the build stores the VAE in fp32 (the reference's own decode runs it in bf16,
    # but the takeover keeps the stored precision; the decode cost is small)
    return load_vae(files[0], encoder=encoder, decoder=decoder, dtype=mx.float32)

  def _ensure_encoder(self) -> Any:
    if self._vae is not None and hasattr(self._vae, "encoder"):
      return self._vae
    if self._vae_encode is not None:
      return None
    if self._vae_encoder_obj is None:
      self._vae_encoder_obj = self._load_vae_part(encoder=True, decoder=False)
    return self._vae_encoder_obj

  def _ensure_decoder(self) -> Any:
    if self._vae is not None:
      return self._vae
    if self._vae_decode is not None:
      return None
    if self._vae_decoder_obj is None:
      self._vae_decoder_obj = self._load_vae_part(encoder=False, decoder=True)
    return self._vae_decoder_obj

  def _reference_encoder(self) -> Callable[[mx.array], mx.array]:
    """NCHW float32 pixels -> NCHW normalised latents, for ``preprocess_references``."""
    if self._vae_encode is not None:
      return self._vae_encode
    vae = self._ensure_encoder()

    def encode(pixels: mx.array) -> mx.array:
      # worker D speaks NHWC; its VAE object has the same contract as vae_encode(vae, ...)
      nhwc = pixels.transpose(0, 2, 3, 1)
      if hasattr(vae, "encode"):
        out = vae.encode(nhwc)
      else:
        from .vae import vae_encode  # worker D

        out = vae_encode(vae, nhwc)
      if out.ndim != 4 or out.shape[-1] != 32:
        raise ValueError(f"vae_encode returned {tuple(out.shape)}, expected (B, h, w, 32)")
      return out.transpose(0, 3, 1, 2)

    return encode

  def _decode(self, z: mx.array, grid_h: int, grid_w: int) -> np.ndarray:
    if self._vae_decode is not None:
      out = _call_decode(self._vae_decode, z, grid_h, grid_w)
    else:
      vae = self._ensure_decoder()
      if vae is not None and hasattr(vae, "decode"):
        out = vae.decode(z, grid_h, grid_w)
      else:
        from .vae import vae_decode  # worker D

        out = _call_decode(lambda *args: vae_decode(vae, *args), z, grid_h, grid_w)
    return _as_uint8_image(out)

  def _drop_encoder(self) -> None:
    if self._vae is not None:
      return
    self._vae_encoder_obj = None
    gc.collect()
    mx.clear_cache()

  def _drop_decoder(self) -> None:
    if self._vae is not None:
      return
    self._vae_decoder_obj = None
    gc.collect()
    mx.clear_cache()

  # -- public ---------------------------------------------------------------------------

  def part_sizes(self) -> list[PartSize]:
    return part_sizes(self.build)

  def stage_needs(self, height: int, width: int) -> StageNeeds:
    return stage_needs(height, width)

  def _progress(self, fraction: float, stage: str) -> None:
    self._last_report = max(self._last_report, float(fraction))
    self.report(self._last_report, stage)

  def run(
    self,
    prompt: str,
    *,
    height: Optional[int] = None,
    width: Optional[int] = None,
    references: Sequence[Any] = (),
    seed: int = 0,
    steps: int = DEFAULT_STEPS,
    mu: float = DEFAULT_MU,
    std: float = DEFAULT_STD,
    alpha: float = DEFAULT_ALPHA,
    latents0: Optional[mx.array] = None,
    count: int = 1,
    rung: Optional[str] = None,
    snapback: bool = False,
  ) -> list[np.ndarray]:
    """Generate ``count`` pictures for one prompt; each is HxWx3 uint8 RGB."""
    self.check()
    count = int(count)
    if count < 1 or count > MAX_COUNT:
      raise ValueError(f"count must be 1..{MAX_COUNT}, got {count}")
    steps = int(steps)
    if steps < 1:
      raise ValueError(f"steps must be at least 1, got {steps}")
    refs = list(references or ())
    if len(refs) > MAX_REFERENCES:
      raise ValueError(f"at most {MAX_REFERENCES} reference pictures, got {len(refs)}")
    if latents0 is not None and count != 1:
      raise ValueError("latents0 is a parity aid for one image; leave count at 1")
    rung = rung or self.rung
    if rung not in RUNGS:
      raise ValueError(f"unknown rung {rung!r}; choose from {sorted(RUNGS)}")

    width, height, resize_to = resolve_size(height, width, refs)
    self.stage_seconds = {}
    t0 = time.perf_counter()

    # 1. text, then drop the tower before anything else big is loaded
    features = self._encode_text(prompt, bool(refs))
    text_tokens = int(features.shape[0])
    if text_tokens > 2048:
      raise ValueError(f"prompt has {text_tokens} tokens, exceeds max_text_tokens=2048")
    self.stage_seconds["text"] = time.perf_counter() - t0
    self._progress(0.05, "text")
    self.check()

    # 2. reference pictures through the VAE encoder, then drop it
    t0 = time.perf_counter()
    ref_cond: Optional[ReferenceConditioning] = None
    if refs:
      ref_cond = preprocess_references(
        refs, start_position=text_tokens, vae_encode=self._reference_encoder())
      self._drop_encoder()
    self.stage_seconds["references"] = time.perf_counter() - t0
    self._progress(0.12, "references")
    self.check()

    # 3. the denoiser: shell + block runner for this rung
    t0 = time.perf_counter()
    model, blocks, release_dit = self._dit(rung)
    llm = project_llm(features, model)
    del features
    cond = pack_conditioning(llm, ref_cond, height, width)
    del llm
    if ref_cond is not None:
      del ref_cond
    cos, sin, mask = model.prepare(cond.position_ids, cond.segment_ids)
    mx.eval(cos, sin, mask)
    self.stage_seconds["load"] = time.perf_counter() - t0

    # 4. sample.  z stays float32 across the step loop.
    t0 = time.perf_counter()
    schedule = timesteps(height, width, steps, mu, std, alpha)
    latents: list[mx.array] = []
    num_image = cond.num_image_tokens
    channels = int(model.in_channels)
    for image_index in range(count):
      if latents0 is not None:
        z = mx.array(latents0, dtype=mx.float32)
        if z.ndim == 2:
          z = z[None]
        if tuple(z.shape) != (1, num_image, channels):
          raise ValueError(
            f"latents0 is {tuple(z.shape)}, expected (1, {num_image}, {channels})")
        mx.eval(z)
      else:
        z = _seed_noise(int(seed) + image_index, (1, num_image, channels))
      for i in range(steps - 1, -1, -1):
        self.check()
        z = denoise_step(model, z, float(schedule[i + 1]), float(schedule[i]), cond,
                         cos=cos, sin=sin, mask=mask, blocks=blocks)
        self._progress(0.12 + 0.80 * ((image_index * steps + (steps - i)) / (count * steps)),
                       "denoise")
      latents.append(z)
    mx.eval(*latents)
    self.stage_seconds["denoise"] = time.perf_counter() - t0
    self.last_peak_bytes = int(mx.get_peak_memory())

    # 5. sampling is done: staged/streamed rungs give the memory back before decode
    release_dit()
    self._active_runner = None
    del model, blocks, cond, cos, sin, mask
    gc.collect()
    mx.clear_cache()

    # 6. decode, then resize to the first reference's exact size when auto-sized
    if snapback:
      raise NotImplementedError(
        "snapback restores unchanged pixels from the first reference with OpenCV (cv2), "
        "which this build does not ship; run with snapback=False and resize instead")
    t0 = time.perf_counter()
    images: list[np.ndarray] = []
    grid_h, grid_w = height // 16, width // 16
    for image_index, z in enumerate(latents):
      self.check()
      image = self._decode(z, grid_h, grid_w)
      if resize_to is not None:
        image = _resize_uint8(image, resize_to)
      images.append(image)
      self._progress(0.92 + 0.08 * ((image_index + 1) / count), "decode")
    del latents
    self._drop_decoder()
    self.stage_seconds["decode"] = time.perf_counter() - t0
    self.last_peak_bytes = max(self.last_peak_bytes, int(mx.get_peak_memory()))
    self._progress(1.0, "done")
    return images

  def close(self) -> None:
    """Drop every tower this pipeline owns (an injected object is left alone)."""
    if self._active_runner is not None:
      try:
        self._active_runner.close()
      except Exception:
        pass
      self._active_runner = None
    if self._resident is not None:
      self._resident = None
    if self._owns_text:
      self._text = None
      self._owns_text = False
    self._vae_encoder_obj = None
    self._vae_decoder_obj = None
    if self._owns_vae:
      self._vae = None
      self._owns_vae = False
    gc.collect()
    mx.clear_cache()


def run(
  prompt: str,
  *,
  height: Optional[int] = None,
  width: Optional[int] = None,
  references: Sequence[Any] = (),
  seed: int = 0,
  steps: int = DEFAULT_STEPS,
  mu: float = DEFAULT_MU,
  std: float = DEFAULT_STD,
  alpha: float = DEFAULT_ALPHA,
  latents0: Optional[mx.array] = None,
  count: int = 1,
  rung: str = DEFAULT_RUNG,
  build: Any = None,
  model_dir: Optional[Any] = None,
  snapback: bool = False,
  **pipeline_kwargs: Any,
) -> list[np.ndarray]:
  """The module-level contract in ``docs/IDEOGRAM4MLX-API.md``.

  Extra keyword arguments go to :class:`Pipeline` (injected towers, adaptive config, ...).
  Every call builds and frees its own pipeline; construct :class:`Pipeline` directly to
  keep a resident denoiser warm between requests.
  """
  pipe = Pipeline(model_dir, build=build, rung=rung, **pipeline_kwargs)
  try:
    return pipe.run(
      prompt, height=height, width=width, references=references, seed=seed,
      steps=steps, mu=mu, std=std, alpha=alpha, latents0=latents0, count=count,
      snapback=snapback)
  finally:
    pipe.close()
