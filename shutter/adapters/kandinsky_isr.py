"""Kandinsky ImageSR 2.0 (photo upscaling) on Shuttrr, on MLX.

Configure a model with the official Diffusers bundle as downloaded (kandinskylab/Kandinsky-ImageSR-2.0, 8.1 GB) or a
Shuttrr build written by `python -m shutter.families.kandinsky_isr.convert`:

    "models": {"kandinsky-imagesr-2.0": {"adapter": "kandinsky-isr", "dir": "~/.shutter/models/Kandinsky-ImageSR-2.0"}}

Request: `inputs.image` (a path on this Mac or an upload id from POST /v1/files). One flow step per 1024-pixel output
tile, so `prompt`, `steps`, `guidance` and `negative_prompt` are not used. Params:

  upscale_factor   1, 2 or 4 (default 2; the factors the folder's model_index.json lists). 1 = enhance in place
  creativity       0..8, the model's calibrated strength ladder (4 = the default strength); 0 keeps the picture most
                   faithful, 8 invents the most detail
  one_step_t       instead of creativity: a raw strength, one of the values the model is baked to
  overlap          share two neighbouring tiles blend over, 0 up to 1 (default 0.25)
  tile_batch       tiles per model call, 1..8 (default 1). Bigger batches can be faster on big GPUs and use more
                   memory; a different batch size can change the last bits of the picture (matmul tiling)
  encoder_precision  exact (default: the VAE encoder in float32, closest to a float32 run) or fast (bf16, ~0.5 s
                   less per tile, the reference pipeline's own bf16 noise level)
  bits             8 = quantize the transformer's linears to 8 bits as they load (about half the memory, a slightly
                   different picture; labelled lossy). Default: as stored (bf16 in the official bundle)
  mode, efficiency, rung    memory steps (docs/MODES.md)

Memory steps give the same picture bit for bit (shutter/families/kandinsky_isr/pipeline.py): resident keeps the
7.9 GB transformer warm between requests, staged loads it per request, stream_wide / stream_tight read its 50 blocks
from the SSD (8 / 2 in memory) once per picture, because the tiles go through each block together.

Output: one 8-bit RGB PNG.

Licence: MIT (the model, kandinskylab), FLUX.1-schnell VAE Apache-2.0. Weights are downloaded, never shipped.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.core import modes as M
from shutter.core import parts as P
from shutter.types import GB, Job, JobRequest, MemoryEstimate

SMALL_MAC_BYTES = 24 * GB
FAST_MARGIN_BYTES = int(1.5 * GB)
TILE_BATCH_MAX = 8
#: the official bundle's part sizes (bytes on disk, bf16), used when the folder is not here
DEFAULT_PARTS = {"dit": 7_929_931_224, "dit_block": 157_302_784, "dit_blocks": 50, "vae": 167_666_902}
DEFAULT_FACTORS = (1, 2, 4)
DEFAULT_T = {"1": 0.05, "2": 0.15, "4": 0.244}


def _truthy(v) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in ("1", "true", "yes", "on")


def stage_needs(n_tiles: int, out_px: int, tile_batch: int = 1, group: int = 32) -> P.StageNeeds:
    """Working memory per stage (bytes), for 1024-pixel tiles. Calibrated on the Mac Studio M5 Max (REPORT.md)."""
    tb = max(1, tile_batch)
    held = min(n_tiles, group)
    canvas = int(out_px * 16)                                  # float32 accumulator (3) + window sum (1)
    encode = int(1.6 * GB * tb)                                # 1024^2 x 128 ch layers, fp32 GroupNorm copies
    denoise = int(held * 4096 * 2560 * 2 + tb * 0.45 * GB)     # hidden states of the group + one block's work
    decode = int(1.2 * GB)                                     # strip decode of one tile
    return P.StageNeeds(encode=encode, denoise=denoise, decode=decode, carried=canvas + held * 2 * 1024 * 1024)


class KandinskyISRAdapter(Adapter):
    family = "kandinsky-isr"
    kind = "image"
    task = "image-upscale"
    extension = "png"
    needs_model_dir = True

    def __init__(self, model_id: str, model_dir: Path, options: Optional[dict[str, Any]] = None):
        super().__init__(model_id, model_dir, options)
        self._facts: Optional[dict[str, Any]] = None

    def _opt(self, key, default):
        return self.options.get(key, default)

    # ---- build
    def problems(self) -> list[str]:
        d = self.model_dir
        if (d / "kandinsky_isr.json").exists():
            return []
        out = []
        if not (d / "model_index.json").exists():
            out.append("no model_index.json")
        if not list((d / "transformer").glob("*.safetensors")):
            out.append("no transformer weights")
        if not list((d / "vae").glob("*.safetensors")):
            out.append("no vae weights")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a Kandinsky ImageSR 2.0 download: " + ", ".join(p) + ".") if p else (True, "")

    def facts(self) -> dict[str, Any]:
        if self._facts is None:
            try:
                from shutter.families.kandinsky_isr.weights import Folder, block_of
                f = Folder(self.model_dir)
                try:
                    self._facts = {
                        "parts": {"dit": f.dit_bytes(), "dit_block": f.block_bytes(), "dit_blocks": f.n_blocks(),
                                  "vae": f.vae_bytes()},
                        "factors": tuple(int(v) for v in f.index.get("upscale_factors") or DEFAULT_FACTORS),
                        "defaults": {str(k): float(v) for k, v in (f.index.get("one_step_t_by_factor") or {}).items()},
                        "baked": f.baked_timesteps, "bits": f.bits, "overlap": float(f.index.get("overlap", 0.25))}
                finally:
                    f.close()
            except Exception:
                self._facts = {"parts": dict(DEFAULT_PARTS), "factors": DEFAULT_FACTORS, "defaults": dict(DEFAULT_T),
                               "baked": [], "bits": 16, "overlap": 0.25}
        return self._facts

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Kandinsky ImageSR 2.0", variant="kandinsky-imagesr-2.0", task=self.task)
        return d

    # ---- request -> settings
    def image_size(self, request: JobRequest) -> tuple[int, int]:
        p = request.params or {}
        if p.get("input_size"):                       # tests and estimates without a file
            h, w = (int(v) for v in str(p["input_size"]).lower().split("x"))
            return h, w
        src = (request.inputs or {}).get("image")
        if src:
            try:
                from PIL import Image, ImageOps
                with Image.open(src) as im:
                    im = ImageOps.exif_transpose(im)
                    return im.height, im.width
            except Exception:
                pass
        return 1024, 1024

    def settings_for(self, request: JobRequest):
        from shutter.families.kandinsky_isr.pipeline import Settings, resolve_timestep
        p = request.params or {}
        fx = self.facts()
        factor = p.get("upscale_factor", p.get("scale", self._opt("default_factor", 2)))
        try:
            factor = int(factor)
        except (TypeError, ValueError):
            raise ValueError(f"upscale_factor must be one of {list(fx['factors'])}, got {factor!r}") from None
        if factor not in fx["factors"]:
            raise ValueError(f"upscale_factor must be one of {list(fx['factors'])}, got {factor}")
        cr = p.get("creativity")
        if cr is not None:
            try:
                cr = int(cr)
            except (TypeError, ValueError):
                raise ValueError(f"creativity must be a whole number from 0 to 8, got {cr!r}") from None
        t = resolve_timestep(factor, p.get("one_step_t"), cr, fx["defaults"] or DEFAULT_T, fx["baked"])
        ov = float(p.get("overlap", fx["overlap"]))
        if not 0.0 <= ov < 1.0:
            raise ValueError(f"overlap is a fraction from 0 up to 1, got {ov:g}")
        tb = int(p.get("tile_batch", p.get("tile_batch_size", 1)) or 1)
        if not 1 <= tb <= TILE_BATCH_MAX:
            raise ValueError(f"tile_batch must be a whole number from 1 to {TILE_BATCH_MAX}, got {tb}")
        bits = p.get("bits", self._opt("bits", None))
        if bits not in (None, 16, 8, "16", "8"):
            raise ValueError(f"bits must be 8 or 16, got {bits!r}")
        ep = str(p.get("encoder_precision", self._opt("encoder_precision", "exact"))).lower()
        if ep not in ("exact", "fast"):
            raise ValueError("encoder_precision must be exact or fast")
        s = Settings(upscale_factor=factor, timestep=t, overlap=ov, tile_batch=tb)
        s.encoder_dtype = "float32" if ep == "exact" else "bfloat16"   # type: ignore[attr-defined]
        s.bits = int(bits) if bits is not None else None            # type: ignore[attr-defined]
        return s

    def n_tiles(self, h: int, w: int, s) -> int:
        from shutter.families.kandinsky_isr.pipeline import tile_grid
        return len(tile_grid(h, w, s.upscale_factor, 1024, s.overlap)["cells"])

    # ---- memory
    def part_sizes(self, bits: Optional[int]) -> list[P.PartSize]:
        ps = dict(self.facts()["parts"])
        if bits == 8 and self.facts()["bits"] != 8:
            q = 0.53                                     # 8-bit weights + bf16 scales/biases per group of 64
            rest = ps["dit"] - ps["dit_blocks"] * ps["dit_block"]
            ps["dit_block"] = int(ps["dit_block"] * q)
            ps["dit"] = rest + ps["dit_blocks"] * ps["dit_block"]
        return [P.PartSize("dit", "denoiser", ps["dit"], n_blocks=ps["dit_blocks"], block=ps["dit_block"]),
                P.PartSize("vae", "decoder", ps["vae"])]

    def rung_estimates(self, request: JobRequest, s=None) -> dict[str, MemoryEstimate]:
        s = s or self.settings_for(request)
        h, w = self.image_size(request)
        n = self.n_tiles(h, w, s)
        out_px = h * w * s.upscale_factor ** 2
        needs = stage_needs(n, out_px, s.tile_batch)
        parts = self.part_sizes(getattr(s, "bits", None))
        size = f"{h * s.upscale_factor}x{w * s.upscale_factor}"
        out = {}
        for rid in M.RUNG_IDS:
            e = P.estimate(parts, needs, rid)
            peak = int(e["peak"])
            note = f"kandinsky-isr {rid}: {n} tile(s), worst stage {e['worst']} ~{peak / GB:.1f} GB"
            m = self._checked(size, rid)
            if m:
                peak = max(peak, int(m["peak_bytes"]))
                note = f"kandinsky-isr {rid}: measured {m['peak_bytes'] / GB:.1f} GB at {size}"
            out[rid] = MemoryEstimate(peak=peak, steady=int(e["steady"]), disk_scratch=int(0.1 * GB), note=note)
        prev = None
        for rid in M.RUNG_IDS:
            if prev is not None and out[rid].peak > out[prev].peak:
                out[rid].peak = out[prev].peak
            prev = rid
        return out

    def _checked(self, size: str, rid: str) -> Optional[dict[str, Any]]:
        try:
            from shutter.core.catalog import CATALOG
            for c in (CATALOG.get(self.model_id) or {}).get("checked_on") or []:
                g = (c.get("peaks_gb") or {}).get(rid)
                if c.get("size") == size and g is not None:
                    return {"peak_bytes": int(float(g) * GB)}
        except Exception:
            pass
        return None

    def mode_defaults(self, ctx: Optional[RunContext] = None) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for src in (self.options, (ctx.settings if ctx is not None else None) or {}):
            if src.get("default_mode"):
                d["mode"] = src["default_mode"]
            if src.get("default_efficiency") is not None:
                d["efficiency"] = src["default_efficiency"]
        return d

    def _sample(self, ctx: Optional[RunContext]) -> dict[str, Any]:
        try:
            if ctx is not None:
                smp = ctx.memory_sample()
                if isinstance(smp, dict):
                    return smp
            from shutter.core.memory import default_probe
            return default_probe().sample().to_dict()
        except Exception:
            return {}

    def budget_for(self, request: JobRequest, ctx: Optional[RunContext] = None) -> Optional[int]:
        p = request.params or {}
        if p.get("budget_bytes") is not None:
            return int(p["budget_bytes"])
        smp = self._sample(ctx)
        if not smp.get("available"):
            return None
        head = int(((ctx.settings if ctx else None) or {}).get("headroom_bytes") or 0)
        return int(smp["available"]) - head

    def total_bytes(self, request: JobRequest, ctx: Optional[RunContext] = None) -> int:
        p = request.params or {}
        if p.get("total_bytes") is not None:
            return int(p["total_bytes"])
        return int(self._sample(ctx).get("total") or 0)

    def _own_pool_bytes(self, ctx: RunContext) -> int:
        prefix = f"kisr/{self.model_id}/"
        try:
            return int(sum(e["size_bytes"] for e in ctx.models.stats()["entries"] if str(e["key"]).startswith(prefix)))
        except Exception:
            return 0

    def choose_rung(self, request: JobRequest, ctx: Optional[RunContext] = None, s=None) -> dict[str, Any]:
        """Same policy as Z-Image: Fast mode on a Mac under 24 GB takes the lowest step (the transformer alone is
        7.9 GB at bf16); elsewhere the fastest step whose peak plus a 1.5 GB margin fits; Low memory follows the
        slider; a pinned `rung` is used as is."""
        choice = M.resolve_mode(request.params, self.mode_defaults(ctx))
        ests = self.rung_estimates(request, s)
        budget = self.budget_for(request, ctx)
        if budget is not None and ctx is not None and (request.params or {}).get("budget_bytes") is None:
            budget += self._own_pool_bytes(ctx)
        lowest = M.RUNG_IDS[-1]
        small = 0 < self.total_bytes(request, ctx) < SMALL_MAC_BYTES
        why = ""
        if choice.explicit_rung or not choice.step_down:
            rid = choice.rung
        elif choice.mode == "fast" and small:
            rid, why = lowest, "small Mac"
        elif choice.mode == "fast":
            rid = M.fit_to_budget(ests, None if budget is None else budget - FAST_MARGIN_BYTES, choice.rung)
        else:
            rid = M.fit_to_budget(ests, budget, choice.rung)
        return {"choice": choice, "rung": rid, "estimates": ests, "budget": budget,
                "stepped_down_from": choice.rung if rid != choice.rung else None, "why": why,
                "fits": budget is None or ests[rid].peak <= budget}

    def pool_keys(self, request: JobRequest) -> list[str]:
        return [f"kisr/{self.model_id}/dit"]

    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        pick = self.choose_rung(request, None, s)
        est = pick["estimates"][pick["rung"]]
        est.note += f"; mode {pick['choice'].mode}, step {pick['rung']}"
        return est

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx
        from PIL import Image
        from shutter.families.kandinsky_isr.pipeline import ISRPipeline, Meter, load_rgb, to_uint8
        from shutter.types import MemoryRefused
        req = job.request
        t0 = time.time()
        src = (req.inputs or {}).get("image")
        if not src:
            raise ValueError("Kandinsky ImageSR needs a picture: put its path (or an upload id) in inputs.image")
        if not Path(src).exists():
            raise ValueError(f"the picture {src} is not on this Mac")
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        small = 0 < self.total_bytes(req, ctx) < SMALL_MAC_BYTES
        lim = self._opt("cache_limit_gb", 0.25 if small else 1.0)
        if lim is not None and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(float(lim) * GB))
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        if pick["why"] == "small Mac":
            s.notes.append(f"{rid}: Macs under {SMALL_MAC_BYTES // GB} GB use the lowest memory step in Fast mode")
        elif pick["stepped_down_from"]:
            s.notes.append(f"stepped down from {pick['stepped_down_from']} to {rid} to fit memory")
        _step_used(ctx, rid)
        ctx.report(0.0, "reading the picture")
        img = load_rgb(src)
        meter = Meter()
        keep = _truthy(self._opt("keep_warm", True))
        pipe = ISRPipeline(self.model_dir, self.model_id, pool=ctx.models if keep else None, report=ctx.report,
                           check_cancelled=ctx.check_cancelled, meter=meter, bits=getattr(s, "bits", None),
                           encoder_dtype=getattr(s, "encoder_dtype", None))
        try:
            out = pipe.upscale(img, s, rid)
        finally:
            pipe.close()
        ctx.report(0.97, "saving")
        Image.fromarray(to_uint8(out), mode="RGB").save(out_path, format="PNG", compress_level=1)
        summ = meter.summary()
        ctx.report(1.0, "done")
        h, w = out.shape[:2]
        result = {"output": str(out_path), "kind": "image", "width": w, "height": h,
                  "input_width": img.shape[1], "input_height": img.shape[0], "upscale_factor": s.upscale_factor,
                  "one_step_t": s.timestep, "tiles": self.n_tiles(img.shape[0], img.shape[1], s),
                  "seconds": round(time.time() - t0, 1), "peak_memory_bytes": summ["peak_bytes"],
                  "peak_bytes": summ["peak_bytes"], "mode": pick["choice"].mode, "rung": rid, "identical": True,
                  "estimate_peak_bytes": pick["estimates"][rid].peak, "budget_bytes": pick["budget"],
                  "stages": meter.records, **summ, "variant": "kandinsky-imagesr-2.0", "notes": s.notes,
                  "bits": getattr(s, "bits", None) or 16}
        if pipe.stream_stats:
            result["stream"] = pipe.stream_stats
        return result

    # ---- POST /v1/models/<id>/load
    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        from shutter.families.kandinsky_isr.pipeline import RUNGS, ISRPipeline
        from shutter.types import MemoryRefused
        req = job.request
        s = self.settings_for(req)
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB: waiting for memory")
        _step_used(ctx, rid)
        if RUNGS[rid]["window"] or rid == "staged":
            ctx.report(1.0, "loaded")
            return {"rung": rid, "residency": "streamed",
                    "note": "This Mac runs the upscaler streamed from the SSD; nothing is kept between requests."}
        ctx.report(0.1, "loading model")
        pipe = ISRPipeline(self.model_dir, self.model_id, pool=ctx.models, check_cancelled=ctx.check_cancelled,
                           bits=getattr(s, "bits", None))
        try:
            pipe.dit("resident")
        finally:
            pipe.close()
        ctx.report(1.0, "loaded")
        return {"rung": rid, "residency": "resident", "note": "The upscaler is in memory."}


def _step_used(ctx: RunContext, rung: str) -> None:
    from shutter.families.kandinsky_isr.pipeline import RUNGS
    fn = getattr(ctx, "on_step", None)
    if callable(fn):
        try:
            fn({"rung": rung, "residency": "streamed" if RUNGS[rung]["window"] else "resident"})
        except Exception:
            pass
