"""Kandinsky ImageSR 2.0 (photo upscaling) on Shuttrr.

Configure a model with the folder the catalog downloads (the official `kandinskylab/Kandinsky-ImageSR-2.0`,
about 10.5 GB; `shutter download kandinsky-imagesr-2.0` writes this entry itself):

    "models": {"kandinsky-imagesr-2.0": {"adapter": "kandinsky-sr", "dir": "~/.shutter/models/Kandinsky-ImageSR-2.0"}}

Request fields: `inputs.image` — the picture to upscale (a path on this Mac or an upload id from POST /v1/files).
The model is a single one-step pass over the picture, so `prompt`, `steps`, `guidance` and `negative_prompt` are
not used. Params:

  upscale_factor   2 or 4 (default 2): the output is that many times the picture's size
  one_step_t       the strength (a flow timestep): one of the values the released model is baked to. Leave it
                   out and the factor's calibrated value is used (0.15 at x2, 0.244 at x4).
  creativity       instead of one_step_t: the model's calibrated level 0..8 (0 keeps the picture most faithful,
                   8 invents the most detail). Mutually exclusive with one_step_t.
  tile_size        pixels per output tile (default 1024). The released weights are baked to 1024-pixel tiles,
                   so another value only runs on a model that is not baked; it is refused before the load.
  overlap          how much two neighbouring tiles share, a fraction from 0 up to 1 (default 0.25); larger
                   blends the seams more, smaller does more work per picture.
  tile_batch_size  how many tiles the model works on at once, 1 to 4 (default 1). The measured 9.70 GiB peak
                   is at 1: every extra tile in the batch adds its own share of activations, so raise it
                   only on a roomier Mac.

The model runs on PyTorch (MPS), not MLX, so it has no memory steps (docs/MODES.md): the whole model (~5.2 GB at
16-bit) sits in memory while it works over the picture in 1024-pixel output tiles, and it is freed when the job
ends. Measured on a 16 GB MacBook Pro M5 (torch 2.15, fp16 on mps): peak 9.70 GiB, model load 54 s, 84 s per
tile, x2 of a 2000x1337 photo 17 to 20 min. bf16 on mps measured 3.5x slower (292 s per tile, the non-fused
RMSNorm path), so fp16 is the default there; SHUTTER_KANDINSKY_DEVICE and SHUTTER_KANDINSKY_DTYPE override.

Output: one 8-bit RGB PNG, Shuttrr's normal job output.

Licence: MIT (the code is vendored in shutter/families/kandinsky_sr, see its NOTICE.md; the weights are
downloaded, never shipped). torch, diffusers and accelerate are not part of Shuttrr's install: until they are,
a request fails with the command that installs them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.types import GB, Job, JobRequest, MemoryEstimate

#: what the released weights are baked to, from the model's transformer/config.json (the vendored pipeline
#: re-checks the request against the loaded model, so this is the pre-load guard, not the last word)
BAKED_TIMESTEPS = (0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27,
                   0.278, 0.3, 0.312, 0.346, 0.38)
#: the factors the released model serves and their calibrated strengths (its model_index.json), with the
#: creativity 0..8 ladder — the tables of the vendored pipeline, kept here so a bad request is refused before
#: the 5.2 GB load and so the rules can be checked without torch
DEFAULT_TIMESTEPS = {2: 0.15, 4: 0.244}
CREATIVITY_TIMESTEPS = {2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
                       4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38)}
UPSCALE_FACTORS = (2, 4)
#: the fine knobs of the vendored pipeline (pipeline.py::__call__), checked here before the 5.2 GB load.
#: tile_size is a side of the output tile in pixels: it must split whole into the VAE's 8-pixel latents and
#: those latents into the transformer's 2x2 patches, so a multiple of 16 (which also covers the pipeline's
#: divisible-by-factor rule for x2 and x4). Below 256 px a tile sits far from the size the weights were
#: trained at and only adds per-tile overhead; the measured 9.70 GiB peak is at 1024 px, and a 2048 tile
#: quadruples that per-tile activation memory, so the honest window is 256..2048.
TILE_SIZE_MIN, TILE_SIZE_MAX = 256, 2048
#: tiles evaluated together; the measured 9.70 GiB is at 1 and each extra tile adds its own activations
TILE_BATCH_MIN, TILE_BATCH_MAX = 1, 4
#: measured 9.70 GiB process peak on a 16 GB M5, fp16 on mps (docs/KANDINSKY-SR.md): the Metal budget there is
#: about 10.7 GiB, so it fits with roughly 1 GiB to spare and other heavy apps should be closed
PEAK_BYTES = int(9.70 * GB)
#: the model and its tiles cannot run below this much total memory at all (the same 16 GB the catalog entry says)
MIN_TOTAL_BYTES = 16 * GB
#: what the PyTorch side imports (accelerate carries diffusers' per-module dtype casting); ~2 GB of packages,
#: refused at run time with the install sentence instead of shipped to every Mac
TORCH_PACKAGES = ("torch", "diffusers", "accelerate")


def resolve_timestep(upscale_factor: int, one_step_t: Optional[float] = None,
                     creativity: Optional[int] = None) -> float:
    """The strength this request runs at, checked against the released model's tables (the same rules the
    vendored pipeline applies once the model is loaded). Raises ValueError with a sentence for people."""
    try:
        factor = int(upscale_factor)
    except (TypeError, ValueError):
        raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor!r}") from None
    if factor != upscale_factor or factor not in UPSCALE_FACTORS:
        raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor}")
    if one_step_t is not None and creativity is not None:
        raise ValueError("one_step_t and creativity both set the strength: use one of them, not both")
    if creativity is not None:
        if type(creativity) is not int or not 0 <= creativity <= 8:
            raise ValueError(f"creativity must be a whole number from 0 to 8, got {creativity!r}")
        t = float(CREATIVITY_TIMESTEPS[factor][creativity])
    elif one_step_t is None:
        t = DEFAULT_TIMESTEPS[factor]
    else:
        t = float(one_step_t)
    if not 0.0 < t < 1.0:
        raise ValueError(f"one_step_t must be a strength between 0 and 1, got {t:g}")
    if not any(abs(t - b) <= 1e-6 for b in BAKED_TIMESTEPS):
        raise ValueError(f"{t:g} is not one of the strengths Kandinsky ImageSR 2.0 knows. Leave one_step_t out "
                         f"for the calibrated strength of x{factor}, use creativity (0 to 8), or pick one of: "
                         f"{', '.join(f'{b:g}' for b in BAKED_TIMESTEPS)}.")
    return t


def _as_int(name: str, value: Any) -> int:
    try:
        i = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number (got {value!r})") from None
    if isinstance(value, float) and i != value:
        raise ValueError(f"{name} must be a whole number (got {value!r})")
    return i


def _as_float(name: str, value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number (got {value!r})") from None


def resolve_tiles(tile_size: Optional[int] = None, overlap: Optional[float] = None,
                  tile_batch_size: Optional[int] = None, baked_tile: Optional[int] = None) -> dict[str, Any]:
    """The three fine knobs in the shape the vendored pipeline takes them, checked before the 5.2 GB load.
    Only the fields the request set come back, so an unset knob keeps the pipeline's own default (1024-pixel
    tiles, 0.25 overlap, one tile at a time). tile_batch_size is how many tiles the model scores together:
    the measured 9.70 GiB peak is at 1 and every extra tile adds its own share of activations, so 1..4 is
    offered as a speed/memory trade for roomier Macs. baked_tile is the tile size this folder's weights are
    baked to when the model says it has one (the released model bakes 1024) — then it is the only value that
    runs. Raises ValueError with a sentence for people."""
    out: dict[str, Any] = {}
    if tile_size is not None:
        ts = _as_int("tile_size", tile_size)
        if baked_tile is not None:
            if ts != baked_tile:
                raise ValueError(f"these Kandinsky weights are baked to {baked_tile}-pixel tiles, so tile_size "
                                 f"must be {baked_tile}, got {ts}. Leave tile_size out to use {baked_tile}.")
        else:
            if ts % 16:
                raise ValueError(f"tile_size must be a multiple of 16 pixels, got {ts}: the model works over a "
                                 "tile in 8-pixel latents of 2x2 patches.")
            if not TILE_SIZE_MIN <= ts <= TILE_SIZE_MAX:
                raise ValueError(f"tile_size must be between {TILE_SIZE_MIN} and {TILE_SIZE_MAX} pixels, got "
                                 f"{ts}. Leave it out for the model's own 1024.")
        out["tile_size"] = ts
    if overlap is not None:
        ov = _as_float("overlap", overlap)
        if not 0.0 <= ov < 1.0:
            raise ValueError("overlap is the share two neighbouring tiles blend over, a fraction from 0 up to "
                             f"1, got {ov:g}. Leave it out for the default 0.25.")
        out["overlap"] = ov
    if tile_batch_size is not None:
        tb = _as_int("tile_batch_size", tile_batch_size)
        if not TILE_BATCH_MIN <= tb <= TILE_BATCH_MAX:
            raise ValueError(f"tile_batch_size must be a whole number from {TILE_BATCH_MIN} to "
                             f"{TILE_BATCH_MAX}, got {tb}. The measured 9.70 GiB peak is at 1, so raise it "
                             "only on a Mac with room to spare.")
        out["tile_batch_size"] = tb
    return out


def _require_torch_stack():
    """Import torch, having checked that the packages the model needs are there. Without them: one calm
    sentence naming the command that installs them (Shuttrr does not ship the PyTorch ML stack)."""
    missing = [name for name in TORCH_PACKAGES if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError("Kandinsky ImageSR 2.0 runs on PyTorch, and " + " and ".join(missing) +
                         (" is" if len(missing) == 1 else " are") +
                         f" not installed in Shuttrr's Python. Install what it needs with: "
                         f"{sys.executable} -m pip install torch diffusers accelerate")
    import torch
    return torch


class KandinskySRAdapter(Adapter):
    family = "kandinsky-sr"
    kind = "image"
    task = "image-upscale"
    extension = "png"
    needs_model_dir = True

    def _opt(self, key: str, default: Any) -> Any:
        return self.options.get(key, default)

    # ---- build
    def problems(self) -> list[str]:
        out = []
        if not (self.model_dir / "model_index.json").exists():
            out.append("no model_index.json")
        if not (self.model_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json").exists():
            out.append("no transformer shards")
        if not (self.model_dir / "vae" / "diffusion_pytorch_model.safetensors").exists():
            out.append("no vae model file")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a Kandinsky ImageSR 2.0 model: " + ", ".join(p) + ".") if p \
            else (True, "")

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Kandinsky ImageSR 2.0", variant="kandinsky-imagesr-2.0", task=self.task,
                 licence="MIT License")
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest) -> tuple[int, float]:
        """(upscale_factor, strength); raises ValueError with a sentence for people on anything the model
        cannot do."""
        p = request.params or {}
        factor = _as_int("upscale_factor", p.get("upscale_factor") if p.get("upscale_factor") is not None else 2)
        os_t = p.get("one_step_t")
        cr = p.get("creativity")
        return factor, resolve_timestep(factor,
                                        None if os_t is None else _as_float("one_step_t", os_t),
                                        None if cr is None else _as_int("creativity", cr))

    def _baked_tile(self) -> Optional[int]:
        """The pixel tile this folder's weights are baked to (transformer/config.json says 128 latents for
        the released model, i.e. 1024 px), or None when the folder does not say. The pipeline checks it
        again once loaded; naming it here saves a 54-second load from failing."""
        try:
            cfg = json.loads((self.model_dir / "transformer" / "config.json").read_text())
        except (OSError, ValueError):
            return None
        latents = cfg.get("baked_latent_size") if isinstance(cfg, dict) else None
        try:
            return int(latents) * 8 if latents is not None else None
        except (TypeError, ValueError):
            return None

    def tile_settings(self, request: JobRequest) -> dict[str, Any]:
        """`params.tile_size` / `params.overlap` / `params.tile_batch_size` as the pipeline takes them,
        checked before the 5.2 GB load; only the fields the request set come back, so the pipeline's own
        defaults (1024-pixel tiles, 0.25 overlap, one tile at a time) stand for the rest."""
        p = request.params or {}
        return resolve_tiles(tile_size=p.get("tile_size"), overlap=p.get("overlap"),
                             tile_batch_size=p.get("tile_batch_size"),
                             baked_tile=self._baked_tile() if p.get("tile_size") is not None else None)

    def total_bytes(self, request: JobRequest) -> int:
        """This Mac's total memory in bytes; tests stand in another Mac with `params.total_bytes`."""
        p = request.params or {}
        if p.get("total_bytes") is not None:
            return int(p["total_bytes"])
        try:
            from shutter.core.memory import default_probe
            return int(default_probe().sample().total)
        except Exception:
            return 0

    # ---- memory: one honest estimate, no rung ladder (the whole model is always resident during a job)
    def estimate(self, request: JobRequest) -> MemoryEstimate:
        total = self.total_bytes(request)
        if 0 < total < MIN_TOTAL_BYTES:
            raise ValueError("Kandinsky ImageSR 2.0 needs a Mac with at least 16 GB of memory. This Mac has "
                             f"{total / GB:.0f} GB.")
        return MemoryEstimate(peak=PEAK_BYTES, steady=0, disk_scratch=int(0.1 * GB),
                              note=f"kandinsky-sr: measured {PEAK_BYTES / GB:.1f} GB (fp16, 16 GB M5); the model "
                                   "is in memory for the job and freed when it ends; close other big apps")

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        req = job.request
        src = req.inputs.get("image")
        if not src:
            raise ValueError("Kandinsky ImageSR 2.0 upscales a picture: give it one with inputs.image.")
        if not os.path.isfile(src):
            raise ValueError(f"image file not found: {src}")
        factor, t = self.settings_for(req)
        tiles = self.tile_settings(req)
        ok, why = self.can_load()
        if not ok:
            raise ValueError(why)
        torch = _require_torch_stack()
        from shutter.families.kandinsky_sr import KandinskyImageSRPipeline
        work = Path(ctx.work_dir)
        out_path = Path(req.output) if req.output else work / f"{job.id}.png"
        device = torch.device(self._opt("device", None) or os.environ.get("SHUTTER_KANDINSKY_DEVICE")
                              or ("mps" if torch.backends.mps.is_available() else "cpu"))
        # fp16 on mps measured 3.5x faster than bf16 (the bf16 RMSNorm path is not fused; measured 84 s per
        # 1024 px tile against 292 s on a 16 GB M5), so fp16 is the default there and float32 on cpu
        dtype_name = (self._opt("dtype", None) or os.environ.get("SHUTTER_KANDINSKY_DTYPE")
                      or ("float16" if device.type == "mps" else "float32"))
        dtype = getattr(torch, dtype_name, None)
        if dtype is None or not isinstance(dtype, torch.dtype):
            raise ValueError("SHUTTER_KANDINSKY_DTYPE must name a torch dtype "
                             f"(float16, bfloat16 or float32; got {dtype_name!r}).")
        t0 = time.time()
        ctx.report(0.0, "loading model")
        ctx.check_cancelled()
        pipe = None
        try:
            # measured 54 s from a local snapshot; an explicit folder (never the Hugging Face cache layout)
            pipe = KandinskyImageSRPipeline.from_pretrained(str(self.model_dir), dtype=dtype).to(device)
            ctx.report(0.1, "upscaling")
            with torch.inference_mode():
                image = pipe(src, upscale_factor=factor, one_step_t=t, **tiles).images[0]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            image.save(out_path)                                   # PNG: the job's extension is .png
            ctx.check_cancelled()
            ctx.report(1.0, "done")
        finally:
            # ModelPool eviction is MLX-only, and leaking this would leave ~9.7 GB resident after the job:
            # the pipeline is never kept warm, it is freed here whatever happened.
            del pipe
            try:
                if device.type == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
            except Exception:
                pass
        w, h = image.size
        return {"output": str(out_path), "kind": "image", "width": int(w), "height": int(h),
                "upscale_factor": factor, "one_step_t": t, **tiles, "device": str(device),
                "dtype": str(dtype).replace("torch.", ""), "seconds": round(time.time() - t0, 1),
                "variant": "kandinsky-imagesr-2.0"}
