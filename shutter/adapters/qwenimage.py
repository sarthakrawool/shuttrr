"""Qwen-Image-Edit-2511 (picture editing with 1-3 reference pictures) on Shuttrr.

Configure a model with a Shuttrr Qwen-Image build (shutter/families/qwenimage/convert.py):

    "models": {"qwen-image-edit-2511": {"adapter": "qwen-image-edit",
                                        "dir": "~/.shutter/models/Qwen-Image-Edit-2511-Shuttrr-q6"}}

Request: prompt (the edit), reference pictures as inputs "image", "image_2", "image_3" (or params "images"),
negative_prompt (used with guidance > 1), width / height (default: 1 MP at the last picture's aspect), seed.
Params:

  speed         "fast" (default): the Lightning 8-step LoRA, 8 steps, guidance 1 (one pass per step), Lightning's
                shift-3 schedule. "full": no Lightning, 40 steps, true CFG 4.0 with negative " ", the official schedule
  steps, guidance   override the speed preset
  count         pictures in this request (1..4), seeds seed, seed + 1, ...; one prompt reading and one loaded model
  loras         [{"path", "strength"}]: more LoRAs at run time (diffusers / PEFT / ComfyUI / kohya names)
  te            prompt reader: "bf16" (as released; default from 24 GB), "q8" (default under 24 GB), "q4"
  precision     "bf16" (default) or "mflux" (float32 activations as mflux 0.24 runs them; 2.1x slower)
  vae           "lowmem" (default: one-frame convolutions, attention in chunks; half the memory) or "exact" (mflux's
                arithmetic: with precision mflux the picture is bit-identical to mflux 0.24)
  mode, efficiency, rung    memory steps (docs/MODES.md); "adaptive" streams and pins blocks while memory is free
  preserve_face "off" (default) | "full" | "detail" (true = "full"): put the first reference picture's face back
                on the edited picture after it is made (shutter/families/qwenimage/face.py; Apple Vision landmarks,
                aligned, feathered). "full" = the original face and skin, colours matched to the edit (recommended for
                people); "detail" = only its fine texture. face_strength 0..1 (default 1). Skipped with a note when no
                face aligns.
  preset        "portrait": for edits of a real person: the skin LoRA (tlennon-ie/qwen-edit-skin v1.1, Apache-2.0) at
                PORTRAIT_SKIN_STRENGTH with its trigger phrase added to the prompt, plus preserve_face "full". "none"
                (default; model option default_preset). Each part can be overridden: skin_lora (path, or false to leave
                it out), skin_strength, preserve_face. Without the skin LoRA file the preset runs preserve_face only
                and says so in the notes. The skin LoRA is never added outside the portrait preset.

Memory steps (every one gives the same picture, bit for bit; shutter/families/qwenimage/pipeline.py): resident /
split keep the transformer warm, staged frees it before the decode, stream_wide / stream_tight read the 60 blocks
from the SSD with 8 / 2 slots, adaptive = stream_tight + pins. Fast mode runs as adaptive (option adaptive_default).
A request writes `<shutter home>/leases/qwen-image-edit.json` while it runs (other tools may read it; it never
blocks anything).

Output: an 8-bit RGB PNG per picture.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import RunContext
from shutter.adapters.zimage import ZImageAdapter, _truthy
from shutter.core import modes as M
from shutter.core import parts as P
from shutter.types import GB, Job, JobRequest, MemoryEstimate

MAX_COUNT = 4
#: portrait preset: skin LoRA 0.6 + preserve_face full won batch 5 on the Studio (C20; 1.0 and 1.25 left the old
#: sweater pattern on the cuff, i.e. the edit did not fully land; REPORT.md section 9)
PORTRAIT_SKIN_STRENGTH = 0.6
SKIN_LORA_NAME = "qwen-edit-skin_1.1_000002750.safetensors"  # as published (catalog pin QWEN_EDIT_SKIN)
SKIN_TRIGGER = "make the subjects skin details more prominent and natural"
PRESETS = ("none", "portrait")
FACE_OFF = (False, None, "", "false", "off", "none", 0)
LIGHTNING_NAME = "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
SPEEDS = {
    "fast": {"steps": 8, "guidance": 1.0, "schedule": "lightning", "lightning": True},
    "full": {"steps": 40, "guidance": 4.0, "schedule": "official", "lightning": False},
}
#: q6 build part sizes (bytes), used when the folder is not here
DEFAULT_PARTS = {"dit": 16_600_000_000, "dit_block": 271_000_000, "dit_blocks": 60, "dit_rest": 220_000_000,
                 "te_embed": 1_090_000_000, "te_layer": 466_000_000, "te_layers": 28, "vision": 1_340_000_000,
                 "vae": 254_000_000}


def reference_paths(request: JobRequest) -> list[str]:
    import re
    p = request.params or {}
    ins = request.inputs or {}
    paths = [ins[k] for k in sorted((k for k in ins if k == "image" or re.fullmatch(r"image_\d+", k)),
                                    key=lambda k: 1 if k == "image" else int(k.split("_")[1]))]
    paths += [str(x) for x in (p.get("images") or [])]
    if not paths:
        raise ValueError("Qwen-Image-Edit needs a reference picture (inputs.image)")
    if len(paths) > 3:
        raise ValueError("Qwen-Image-Edit takes at most 3 reference pictures")
    for x in paths:
        if not Path(x).is_file():
            raise ValueError(f"reference picture not found: {x}")
    return paths


def _ref_sizes(paths) -> list[tuple[int, int]]:
    out = []
    for x in paths:
        try:
            from PIL import Image
            with Image.open(x) as im:
                out.append(im.size)
        except Exception:
            out.append((1024, 1024))
    return out


def stage_needs(w: int, h: int, refs: list[tuple[int, int]], cfg: bool, f32: bool) -> P.StageNeeds:
    """Working memory per stage (bytes): activation formulas, calibrated on the 64 GB M5 Max Studio (REPORT.md)."""
    from shutter.families.qwenimage.processor import VAE_IMAGE_SIZE, calculate_dimensions
    act = 4 if f32 else 2
    tgt = (h // 16) * (w // 16)
    cond = 0
    for rw, rh in refs:
        cw, ch = calculate_dimensions(VAE_IMAGE_SIZE, rw / rh)
        cond += (ch // 16) * (cw // 16)
    txt = 64 + 200 * len(refs) + 80
    seq = tgt + cond + txt
    # one block: FF hidden (4 x 3072) for the image + text streams, q/k/v/out, and the attention in tiles
    denoise = int(seq * 3072 * act * 14 * (2 if cfg else 1)) + int(256e6)
    ref_px = max([calculate_dimensions(VAE_IMAGE_SIZE, rw / rh)[0] *
                  calculate_dimensions(VAE_IMAGE_SIZE, rw / rh)[1] for rw, rh in refs] or [w * h])
    # low-memory VAE (default), measured on the Studio at 768x1376 (1.06 MP): decode 5.3 GB, encode 4.3 GB peak,
    # activations float32 in both precisions (the latent mean / std are float32)
    decode = int(w * h * 4800)
    image = int(ref_px * 3900)
    encode = int((txt + 600) * 3584 * act * 16) + int(1.4e9)                  # layer activations + embed lookup
    return P.StageNeeds(encode=encode, image=image, denoise=denoise, decode=decode,
                        carried=int((txt * 3584 * 2 * (2 if cfg else 1)) + (tgt + cond) * 64 * 8))


class QwenImageEditAdapter(ZImageAdapter):
    family = "qwen-image-edit"
    kind = "image"
    task = "image-edit"
    extension = "png"

    # ---- build
    def problems(self) -> list[str]:
        out = []
        for sub in ("transformer", "text_encoder", "vision", "vae", "tokenizer"):
            if not (self.model_dir / sub).is_dir():
                out.append(f"no {sub}/ folder")
        if not (self.model_dir / "qwenimage.json").exists():
            out.append("no qwenimage.json")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a Shuttrr Qwen-Image build: " + ", ".join(p) + ".") if p else (True, "")

    def parts(self) -> dict[str, int]:
        if self._parts is None:
            try:
                from shutter.families.qwenimage.pipeline import QwenEditPipeline
                self._parts = QwenEditPipeline(self.model_dir, self.model_id).part_sizes()
            except Exception:
                self._parts = dict(DEFAULT_PARTS)
        return self._parts

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Qwen-Image-Edit-2511", variant="qwen-image-edit-2511", task=self.task)
        return d

    def lightning_path(self) -> Optional[str]:
        for c in (self._opt("lightning_lora", None), self.model_dir / "lora" / LIGHTNING_NAME):
            if c and Path(str(c)).expanduser().exists():
                return str(Path(str(c)).expanduser())
        return None

    # ---- request -> settings
    def settings_for(self, request: JobRequest):
        from shutter.families.qwenimage.pipeline import Settings
        p = request.params or {}
        speed = str(p.get("speed") or self._opt("default_speed", "fast"))
        if speed not in SPEEDS:
            raise ValueError(f"speed must be one of {', '.join(SPEEDS)}")
        sp = SPEEDS[speed]
        count = int(p.get("count", 1) or 1)
        if not 1 <= count <= MAX_COUNT:
            raise ValueError(f"count must be between 1 and {MAX_COUNT}")
        loras = list(p.get("loras") or [])
        notes: list[str] = []
        prompt = request.prompt or ""
        if self.preset(p) == "portrait" and p.get("skin_lora", True) not in FACE_OFF:
            sk = self.skin_path(p)
            if sk:
                loras.append({"path": sk, "strength": float(p.get("skin_strength", PORTRAIT_SKIN_STRENGTH))})
                if SKIN_TRIGGER not in prompt:
                    prompt = (prompt.rstrip() + " " + SKIN_TRIGGER).strip()
            else:
                notes.append("portrait preset: the skin LoRA is not installed (lora/" + SKIN_LORA_NAME
                             + "): ran with preserve_face only")
        if sp["lightning"]:
            lp = self.lightning_path()
            if lp:
                loras = [{"path": lp, "strength": float(p.get("lightning_strength", 1.0))}] + loras
            else:
                notes.append("the Lightning LoRA is not in this build (lora/): ran 8 steps without it")
        self.face_mode(p)  # check it early
        g = request.guidance if request.guidance is not None else p.get("guidance", sp["guidance"])
        neg = request.negative_prompt if request.negative_prompt else " "
        s = Settings(prompt=prompt, images=reference_paths(request), negative_prompt=neg,
                     width=int(request.width or p.get("width") or 0) or None,
                     height=int(request.height or p.get("height") or 0) or None,
                     steps=int(request.steps or p.get("steps") or sp["steps"]), guidance=float(g),
                     seed=int(request.seed), count=count, schedule=str(p.get("schedule") or sp["schedule"]),
                     loras=loras, notes=notes)
        return s

    def preset(self, p: dict) -> str:
        v = str(p.get("preset") or self._opt("default_preset", "none") or "none").lower()
        if v not in PRESETS:
            raise ValueError(f"preset must be one of {', '.join(PRESETS)}")
        return v

    def skin_path(self, p: dict) -> Optional[str]:
        """The skin LoRA: params skin_lora (a path), model option skin_lora, lora/<name> in the build, or the shared
        LoRA folder <shutter home>/models/qwen-edit-loras/skin_v1.1.safetensors."""
        home = Path(os.environ.get("SHUTTER_HOME") or "~/.shutter").expanduser()
        given = p.get("skin_lora")
        cands = [given if isinstance(given, str) else None, self._opt("skin_lora", None),
                 self.model_dir / "lora" / SKIN_LORA_NAME, home / "models" / "qwen-edit-loras" / "skin_v1.1.safetensors",
                 Path("~/.shutter/models/qwen-edit-loras/skin_v1.1.safetensors").expanduser()]
        for c in cands:
            if c and Path(str(c)).expanduser().exists():
                return str(Path(str(c)).expanduser())
        return None

    def face_mode(self, p: dict) -> Optional[str]:
        """preserve_face as given, else the preset's ("full" for portrait), else off. None = off."""
        from shutter.families.qwenimage.face import MODES
        pf = p["preserve_face"] if "preserve_face" in p else ("full" if self.preset(p) == "portrait" else False)
        if pf in FACE_OFF:
            return None
        mode = "full" if pf in (True, "true", "on", 1) else str(pf).lower()
        if mode not in MODES:
            raise ValueError(f"preserve_face must be off, {' or '.join(MODES)}")
        return mode

    def _size(self, s) -> tuple[int, int]:
        from shutter.families.qwenimage.processor import output_size
        sizes = _ref_sizes(s.images)
        return output_size(sizes[-1], s.width, s.height)

    # ---- memory
    def part_sizes(self) -> list[P.PartSize]:
        ps = self.parts()
        return [P.PartSize("dit", "denoiser", ps["dit"], n_blocks=ps["dit_blocks"], block=ps["dit_block"]),
                P.PartSize("text_encoder", "text_encoder", ps["te_embed"] + ps["te_layers"] * ps["te_layer"],
                           n_blocks=ps["te_layers"], block=ps["te_layer"], embed=ps["te_embed"]),
                P.PartSize("vision", "image_encoder", ps["vision"]),
                P.PartSize("vae", "decoder", ps["vae"])]

    def rung_estimates(self, request: JobRequest, s=None) -> dict[str, MemoryEstimate]:
        s = s or self.settings_for(request)
        w, h = self._size(s)
        prec = str((request.params or {}).get("precision") or self._opt("precision", "bf16"))
        needs = stage_needs(w, h, _ref_sizes(s.images), s.cfg, prec == "mflux")
        ps = self.part_sizes()
        data = M.load_measured(self._opt("measured_path", None))
        size = M.size_key(h, w)
        from shutter.families.qwenimage.lora import lora_bytes
        lb = lora_bytes(s.loras)
        out = {}
        for rid in M.RUNG_IDS:
            e = P.estimate(ps, needs, rid)
            peak = int(e["peak"])
            note = f"qwen-image-edit {rid}: worst stage {e['worst']} ~{peak / GB:.1f} GB"
            m = M.measured_for(self.model_id, size, rid, data) or self._checked(size, rid)
            if m:
                peak = int(m["peak_bytes"])
                note = f"qwen-image-edit {rid}: measured {peak / GB:.1f} GB at {size}"
            if lb:
                peak += lb
                note += f" + LoRAs {lb / GB:.2f} GB"
            out[rid] = MemoryEstimate(peak=peak, steady=int(e["steady"]), disk_scratch=int(0.1 * GB), note=note)
        prev = None
        for rid in M.RUNG_IDS:
            if prev is not None and out[rid].peak > out[prev].peak:
                out[rid].peak = out[prev].peak
                out[rid].note += f" (capped at {prev})"
            prev = rid
        t = out["stream_tight"]
        out["adaptive"] = MemoryEstimate(peak=t.peak, steady=t.steady, disk_scratch=t.disk_scratch,
                                         note=f"qwen-image-edit adaptive: starts at ~{t.peak / GB:.1f} GB "
                                              "(stream_tight) and pins blocks while memory is free")
        return out

    def tier_defaults(self, request: JobRequest, ctx: Optional[RunContext] = None) -> tuple[str, str]:
        """(precision, prompt reader) by this Mac's memory, measured on the Studio (REPORT.md): bf16 activations
        everywhere (2.1x faster than float32 for the same picture quality); the 8-bit prompt reader under 24 GB
        (reads 1.6x faster, half the layer size; pictures match bf16 closely), the released bf16 reader above."""
        total = int(self.total_bytes(request, ctx) or 0)
        return "bf16", ("q8" if 0 < total < 24 * GB and (self.model_dir / "text_encoder_q8").is_dir() else "bf16")

    def adaptive_default(self) -> bool:
        v = self._opt("adaptive_default", None)
        return True if v is None else _truthy(v)

    def choose_rung(self, request: JobRequest, ctx: Optional[RunContext] = None, s=None) -> dict[str, Any]:
        pick = super().choose_rung(request, ctx, s)
        choice = pick["choice"]
        want = choice.mode == "adaptive" or (choice.mode == "fast" and not choice.explicit_rung
                                             and self.adaptive_default())
        if choice.explicit_rung and choice.rung == "adaptive":
            want = True
        if want:
            est = pick["estimates"]["adaptive"]
            pick.update(rung="adaptive", stepped_down_from=None, why="",
                        fits=pick["budget"] is None or est.peak <= pick["budget"])
        return pick

    def _own_pool_bytes(self, ctx: RunContext) -> int:
        prefix = f"qwenimage/{self.model_id}/"
        try:
            return int(sum(e["size_bytes"] for e in ctx.models.stats()["entries"] if str(e["key"]).startswith(prefix)))
        except Exception:
            return 0

    def pool_keys(self, request: JobRequest) -> list[str]:
        return [f"qwenimage/{self.model_id}/dit"]

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        from shutter.adapters.fasth3 import _Lease
        lease = _Lease("qwen-image-edit", job.id)
        try:
            return self._run(job, ctx, lease)
        finally:
            lease.release()

    def _run(self, job: Job, ctx: RunContext, lease) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.adapters.dummy import png_bytes
        from shutter.adapters.fasth3 import _protected_running
        from shutter.families.qwenimage.pipeline import QwenEditPipeline
        from shutter.families.zimage.pipeline import Meter
        req = job.request
        p = req.params or {}
        t0 = time.time()
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.png"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        small = 0 < self.total_bytes(req, ctx) < 24 * GB
        lim = self._opt("cache_limit_gb", 0.25 if small else 0.5)
        if lim is not None and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(float(lim) * GB))
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        if pick["stepped_down_from"]:
            s.notes.append(f"stepped down from {pick['stepped_down_from']} to {rid} to fit memory")
        _step_used(ctx, rid)
        meter = Meter()
        keep = _truthy(self._opt("keep_warm", True))
        pipe = QwenEditPipeline(self.model_dir, self.model_id, pool=ctx.models if keep else None, report=ctx.report,
                                check_cancelled=ctx.check_cancelled, meter=meter)
        prec, te_default = self.tier_defaults(req, ctx)
        pipe.set_precision(str(p.get("precision") or self._opt("precision", prec)))
        pipe.vae_mode = str(p.get("vae") or self._opt("vae", "lowmem"))
        te = str(p.get("te") or self._opt("te", te_default))
        if te != "bf16":
            pipe.use_te(te)
        if _truthy(self._opt("text_cache", True)) and not _truthy(p.get("no_text_cache", False)):
            pipe.text_cache_dir = Path(os.environ.get("SHUTTER_HOME") or "~/.shutter").expanduser() / "cache" / \
                "qwenimage-text"
        est = int(pick["estimates"][rid].peak)
        base = int(pick["estimates"]["stream_tight"].peak)
        if rid == "adaptive":
            from shutter.core import adaptive as A
            opts = dict(self._opt("adaptive", None) or {})
            opts.update(p.get("adaptive") or {})
            pipe.adaptive_config = A.AdaptiveConfig.from_options(opts)
            pipe.adaptive_log = str(work / "adaptive.jsonl")
            if p.get("adaptive_pin") is not None:
                pipe.adaptive_fixed = int(p["adaptive_pin"])
            w, h = self._size(s)
            pipe.adaptive_pending = int(stage_needs(w, h, _ref_sizes(s.images), s.cfg, pipe.precision == "mflux").denoise)
            pipe.adaptive_protected = _protected_running
            ps = self.parts()
            want = base + int(ps["dit_blocks"]) * int(ps["dit_block"])
            total = int(self.total_bytes(req, ctx) or 0)
            if total:
                want = min(want, int(total * 0.85))
            pipe.adaptive_base = base
            lease.set(rung=rid, need_gb=round(want / GB, 1), min_gb=round(base / GB, 1))
        else:
            lease.set(rung=rid, need_gb=round(est / GB, 1), min_gb=round(base / GB, 1))
        seeds = s.seeds
        outputs: list[str] = []

        pf_mode = self.face_mode(p)
        face_s = 0.0

        def save(i: int, seed: int, img) -> None:
            nonlocal face_s
            if pf_mode is not None and s.images:
                import numpy as np

                from shutter.families.qwenimage import face as F
                from shutter.families.qwenimage.processor import load_rgb
                t = time.time()
                img, note = F.preserve(np.asarray(load_rgb(s.images[0])), img, pf_mode,
                                       float(p.get("face_strength", 1.0)))
                face_s += time.time() - t
                if note not in s.notes:
                    s.notes.append(note)
            path = self.image_path(out_path, seeds, i)
            path.write_bytes(png_bytes(img))
            outputs.append(str(path))

        if s.images and s.width and s.height:
            rw, rh = _ref_sizes(s.images)[-1]
            ra, oa = rw / rh, s.width / s.height
            if max(ra, oa) / min(ra, oa) > 1.15:
                s.notes.append(f"output {s.width}x{s.height} has a different shape from the picture ({rw}x{rh}): "
                               "the model recomposes it; leave width/height empty to keep the picture's shape")
        pipe.generate(s, rid, on_image=save)
        summ = meter.summary()
        ctx.report(1.0, "done")
        den = [r for r in meter.records if r["stage"].startswith("denoise")]
        result = {"output": outputs[0], "outputs": outputs, "kind": "image", "width": s.width, "height": s.height,
                  "steps": s.steps, "guidance": s.guidance, "seeds": seeds, "count": len(seeds),
                  "references": len(s.images), "speed": str(p.get("speed") or self._opt("default_speed", "fast")),
                  "precision": pipe.precision, "te": pipe.te_variant,
                  "seconds": round(time.time() - t0, 1), "peak_memory_bytes": summ["peak_bytes"],
                  "peak_bytes": summ["peak_bytes"], "mode": pick["choice"].mode,
                  "efficiency": pick["choice"].efficiency, "rung": rid, "identical": True,
                  "estimate_peak_bytes": est, "budget_bytes": pick["budget"], "stages": meter.records, **summ,
                  "s_per_step": round(sum(r["seconds"] for r in den) / max(1, len(den)), 3),
                  "size_key": M.size_key(s.height, s.width), "variant": "qwen-image-edit-2511",
                  "prompt_cache_hit": pipe.cache_hit, "notes": s.notes}
        result["preset"] = self.preset(p)
        if pf_mode is not None:
            result["preserve_face"] = {"mode": pf_mode, "seconds": round(face_s, 2)}
        if pipe.stream_stats:
            result["stream"] = pipe.stream_stats
        if pipe.adaptive_summary:
            result["adaptive"] = pipe.adaptive_summary
        if pipe.lora_info:
            result["loras"] = pipe.lora_info
        return result

    # ---- POST /v1/models/<id>/load
    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        """Load what the default request would keep: on the streamed / adaptive steps the small always-loaded part of
        the transformer; on resident / split / staged the whole transformer (only if it fits right now)."""
        from shutter.families.qwenimage.pipeline import RUNGS, QwenEditPipeline
        req = job.request
        ctx.report(0.0, "preparing")
        pipe = QwenEditPipeline(self.model_dir, self.model_id, pool=ctx.models, check_cancelled=ctx.check_cancelled)
        try:
            s = self.settings_for(req)
            pick = self.choose_rung(req, ctx, s)
            rid = pick["rung"]
            res = pick["estimates"].get("resident")
            whole = not RUNGS[rid]["window"] and (pick["budget"] is None or (res is not None and res.peak <= pick["budget"]))
        except ValueError:          # a load has no reference picture: keep the small part
            rid, whole = "stream_tight", False
        _step_used(ctx, rid)
        if not whole:
            pipe.load_shell()
            ctx.report(1.0, "loaded")
            return {"rung": rid, "residency": "streamed",
                    "note": "The small always-loaded part of the edit model is in memory; the 60 blocks stream from "
                            "the SSD during a request."}
        pipe.dit("resident")
        ctx.report(1.0, "loaded")
        return {"rung": rid, "residency": "resident", "note": "The edit model is in memory."}


def _step_used(ctx: RunContext, rung: str) -> None:
    from shutter.families.qwenimage.pipeline import RUNGS
    fn = getattr(ctx, "on_step", None)
    if callable(fn):
        try:
            fn({"rung": rung, "residency": "streamed" if RUNGS[rung]["window"] else "resident"})
        except Exception:
            pass
