"""LTX-2.5 (Lightricks): text, or a first frame, to video with sound, on MLX.

Configure a model with the folder holding the 8-bit MLX conversion (`mlx-community/ltx-2.5-mlx-q8`'s files plus
that repository's `transformer-distilled.safetensors`):

    "models": {"ltx-2.5-8bit": {"adapter": "ltx25", "dir": "~/.shutter/models/LTX-2.5-MLX-8bit"}}

Request fields: prompt, width / height (multiples of 64), frames (8n+1; default 97 = 4.0 s), seed, steps (stage 1
forwards, default 8) and inputs["image"] (or "first_frame") for image-to-video. Params:

  stage1_steps, stage2_steps   the two distilled stages (8 half-res steps, then 3 refine steps at full size)
  size / width / height        the generation size; floored to the 64 px two-stage grid
  vae_decoder                  "conv" (default, streaming VAE decoder) or "diffusion" (the DiffVAE quality tier:
                               one 1-step pass over the whole clip, heavier and slower)
  mode, efficiency, rung       memory steps (docs/MODES.md)
  keep_warm                    true (default) lets resident / split keep the transformer for the next request

Memory steps: resident and split hold the whole 48-block 8-bit transformer (~19 GB) in memory and keep it warm
between requests; staged frees it before the decode; stream_wide and stream_tight read the block stack from the SSD
one block at a time (the vendored block streamer binds a single block), stream_wide keeping a 1.5 GB MLX buffer cache
against stream_tight's none. The Gemma-4 text encoder (~14 GB) and its connector (~6 GB) are loaded together for the
prompt and freed before the transformer loads, on every step.

The model is distilled, so there is no guidance pass: negative_prompt and guidance are not used.

Output: an H.264 .mp4 with AAC 48 kHz stereo sound and the uncompressed .wav beside it (`audio`).

Licence: LTX-2.x Community License Agreement (Lightricks Ltd.). Show "LTX-2.5" on the UI.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import RunContext
from shutter.adapters.zimage import ZImageAdapter, _truthy
from shutter.core import modes as M
from shutter.core import parts as P
from shutter.types import GB, Job, JobRequest, MemoryEstimate

#: vae decoder + audio VAE + the vocoder (upcast to float32, so twice its file)
DEFAULT_PARTS = {
    "dit": 20_594_219_520, "dit_block": 411_234_688, "dit_blocks": 48, "dit_shell": 854_954_496,
    "text_encoder": 19_940_666_056, "decoders": 1_437_486_765, "upsampler": 995_745_061,
}
ALLOWED_STAGE1 = range(1, 9)          # DISTILLED_SIGMAS has 9 values
ALLOWED_STAGE2 = range(0, 4)          # STAGE_2_SIGMAS has 4


def _step_report(ctx: RunContext, rung: str) -> None:
    """Tell the engine which memory step this request runs on (Models shows it while the model is in use)."""
    from shutter.families.ltx25.pipeline import RUNGS
    fn = getattr(ctx, "on_step", None)
    if callable(fn):
        try:
            fn({"rung": rung, "residency": "streamed" if RUNGS[rung]["streaming"] else "resident"})
        except Exception:
            pass


class Ltx25Adapter(ZImageAdapter):
    family = "ltx25"
    kind = "video"
    task = "t2av"
    has_audio = True                  # the mp4 carries a 48 kHz stereo track (registry list: "audio")
    extension = "mp4"

    # ---- build
    def problems(self) -> list[str]:
        from shutter.families.ltx25 import missing_parts
        return missing_parts(self.model_dir)

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not an LTX-2.5 build: " + ", ".join(p) + ".") if p else (True, "")

    def parts(self) -> dict[str, int]:
        if self._parts is None:
            try:
                from shutter.families.ltx25.pipeline import Ltx25Pipeline
                self._parts = Ltx25Pipeline(self.model_dir, self.model_id).part_sizes()
            except Exception:
                self._parts = dict(DEFAULT_PARTS)
        return self._parts

    def variant(self) -> str:
        return "ltx-2.5-q8"

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="LTX-2.5", variant=self.variant(), task="t2av", references=0,
                 licence="LTX-2.x Community License Agreement", kind="video", audio=True)
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest):
        from shutter.families.ltx25 import FPS
        from shutter.families.ltx25.pipeline import MAX_FRAMES, MIN_FRAMES, Settings, align
        p = request.params or {}
        ins = request.inputs or {}
        dh, dw = self._opt("default_size", None) or (448, 704)
        w = int(request.width or p.get("width") or dw)
        h = int(request.height or p.get("height") or dh)
        fps = float(request.fps or p.get("fps") or FPS)
        if not 8.0 <= fps <= 60.0:
            raise ValueError("fps must be between 8 and 60")
        frames = int(request.frames or p.get("frames") or self._opt("default_frames", 97))
        if frames > MAX_FRAMES:
            raise ValueError(f"LTX-2.5 clips are at most {MAX_FRAMES} frames ({MAX_FRAMES / fps:.1f} s at {fps:g} fps)")
        if frames < MIN_FRAMES:
            raise ValueError(f"frames must be at least {MIN_FRAMES}")
        s1 = int(p.get("stage1_steps") or request.steps or self._opt("default_steps", 8))
        s2 = int(p.get("stage2_steps") if p.get("stage2_steps") is not None else 3)
        if s1 not in ALLOWED_STAGE1:
            raise ValueError("steps (stage 1) must be between 1 and 8: the distilled schedules have 8 + 3 values")
        if s2 not in ALLOWED_STAGE2:
            raise ValueError("stage2_steps must be between 0 and 3")
        image = ins.get("image") or ins.get("first_frame") or p.get("first_frame")
        if image:
            image = str(Path(image).expanduser())
            if not Path(image).is_file():
                raise ValueError(f"picture not found: {image}")
        dec = str(p.get("vae_decoder") or self._opt("vae_decoder", "conv")).lower()
        if dec not in ("conv", "diffusion", "diffvae"):
            raise ValueError("vae_decoder must be 'conv' or 'diffusion'")
        s = Settings(prompt=request.prompt or "", width=w, height=h, frames=frames, fps=fps,
                     seed=int(request.seed), stage1_steps=s1, stage2_steps=s2,
                     negative_prompt=request.negative_prompt or "", image=image, vae_decoder=dec)
        if abs(fps - FPS) > 1e-6:
            s.notes.append(f"{fps:g} fps requested: the checkpoint is trained at {FPS:g} fps, so motion and "
                           "sound may be a little fast or slow")
        if (request.negative_prompt or "").strip():
            s.notes.append("negative prompt not used: LTX-2.5 is distilled and runs without guidance")
        gs = request.guidance if request.guidance is not None else p.get("guidance")
        if gs and float(gs) > 1.0:
            s.notes.append("guidance setting not used: LTX-2.5 is distilled")
        if dec != "conv":
            s.notes.append("DiffVAE decoder selected: the quality tier (one 1-step pass over the whole clip); it is "
                           "slower than the default streaming decoder and has not been measured in Shuttrr yet")
        return align(s)

    # ---- memory
    def part_sizes(self) -> list[P.PartSize]:
        ps = self.parts()
        return [P.PartSize("dit", "denoiser", ps["dit_shell"] + ps["dit_blocks"] * ps["dit_block"],
                           n_blocks=ps["dit_blocks"], block=ps["dit_block"]),
                P.PartSize("text_encoder", "text_encoder", ps["text_encoder"], embed=ps["text_encoder"]),
                P.PartSize("decoders", "decoder", ps["decoders"] + ps.get("upsampler", 0))]

    def rung_estimates(self, request: JobRequest, s=None) -> dict[str, MemoryEstimate]:
        from shutter.families.ltx25.pipeline import RUNGS, stage_needs
        s = s or self.settings_for(request)
        needs = stage_needs(s.width, s.height, s.frames, bool(s.image), s.fps, s.vae_decoder)
        ps = self.part_sizes()
        data = M.load_measured(self._opt("measured_path", None))
        size = M.size_key(s.height, s.width)
        dit_total = next((p.total for p in ps if p.role == "denoiser"), 0)
        out = {}
        for rid in M.RUNG_IDS:
            # the vendored block streamer binds one block at a time on both streamed steps; only the MLX buffer
            # cache kept beside it differs (RUNGS), so the estimate says one block, not the ladder's 8 / 2
            window = 1 if RUNGS[rid]["streaming"] else None
            e = P.estimate(ps, needs, rid, window)
            stages = dict(e["stages"])
            if rid in ("resident", "split") and dit_total:
                # the distilled pipeline encodes the prompt and frees Gemma before the transformer loads, so the
                # text encoder and the warm DiT never share memory; parts.stage_peaks adds the warm denoiser to
                # the encode stage because it cannot know a family's order of stages
                stages["encode"] = max(0, stages["encode"] - dit_total)
            worst = max(stages, key=stages.get)
            peak = int(stages[worst])
            note = f"ltx25 {rid}: worst stage {worst} ~{peak / GB:.1f} GB"
            m = M.measured_for(self.model_id, size, rid, data) or self._checked(size, rid)
            if m:
                peak = int(m["peak_bytes"])
                note = f"ltx25 {rid}: measured {peak / GB:.1f} GB at {size}"
            out[rid] = MemoryEstimate(peak=peak, steady=int(e["steady"]), disk_scratch=int(1.0 * GB), note=note)
        # split keeps the whole transformer exactly like resident (one denoiser, no pieces to split), so it has the
        # same peak; saying otherwise would admit a run that then needs resident's memory
        if "split" in out and "resident" in out:
            r = out["resident"]
            out["split"] = MemoryEstimate(peak=r.peak, steady=r.steady, disk_scratch=r.disk_scratch,
                                          note=f"ltx25 split: same as resident, ~{r.peak / GB:.1f} GB (one denoiser, "
                                               "nothing to split)")
        prev = None
        for rid in M.RUNG_IDS:            # a lower memory step never needs more than the one above it
            if prev is not None and out[rid].peak > out[prev].peak:
                out[rid].peak = out[prev].peak
                out[rid].note += f" (capped at {prev})"
            prev = rid
        # adaptive has no stepping of its own here; a pinned adaptive rung runs like stream_tight
        t = out["stream_tight"]
        out["adaptive"] = MemoryEstimate(peak=t.peak, steady=t.steady, disk_scratch=t.disk_scratch,
                                         note=f"ltx25 adaptive: runs as stream_tight, ~{t.peak / GB:.1f} GB "
                                              "(LTX-2.5 has no in-run adaptive stepping)")
        return out

    def _own_pool_bytes(self, ctx: RunContext) -> int:
        """The transformer this adapter keeps warm (resident / split), which the budget must not count as free."""
        prefix = f"ltx25/{self.model_id}/"
        try:
            return int(sum(e["size_bytes"] for e in ctx.models.stats()["entries"] if str(e["key"]).startswith(prefix)))
        except Exception:
            return 0

    def pool_keys(self, request: JobRequest) -> list[str]:
        """The transformer this adapter keeps warm between requests (resident / split)."""
        return [f"ltx25/{self.model_id}/dit"]

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        from shutter.families.ltx25.pipeline import Ltx25Pipeline
        from shutter.families.zimage.pipeline import Meter
        req = job.request
        t0 = time.time()
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.mp4"
        if out_path.suffix.lower() != ".mp4":
            out_path = out_path.with_suffix(".mp4")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        if pick["stepped_down_from"]:
            s.notes.append(f"stepped down from {pick['stepped_down_from']} to {rid} to fit memory")
        _step_report(ctx, rid)
        meter = Meter()
        keep = _truthy(self._opt("keep_warm", True))
        pipe = Ltx25Pipeline(self.model_dir, self.model_id, report=ctx.report,
                             check_cancelled=ctx.check_cancelled, meter=meter, pool=ctx.models,
                             pool_key=self.pool_keys(req)[0], keep_warm=keep)
        if keep and rid in ("resident", "split"):
            s.notes.append("the transformer stays loaded for the next request")
        res = pipe.generate(s, rid, out_path)
        summ = meter.summary()
        ctx.report(1.0, "done")
        return {"output": res["output"], "outputs": [res["output"]], "audio": res["audio"], "kind": "video",
                "width": res["width"], "height": res["height"], "frames": res["frames"], "fps": res["fps"],
                "steps": res["forwards"], "guidance": 0.0, "seed": s.seed,
                "seconds": round(time.time() - t0, 1), "peak_memory_bytes": summ["peak_bytes"],
                "peak_bytes": summ["peak_bytes"], "mode": pick["choice"].mode,
                "efficiency": pick["choice"].efficiency, "rung": rid, "identical": True, "precision": "8-bit",
                "vae_decoder": s.vae_decoder,
                "estimate_peak_bytes": pick["estimates"][rid].peak, "budget_bytes": pick["budget"],
                "stages": meter.records, **summ, "size_key": f"{s.height}x{s.width}x{s.frames}",
                "variant": self.variant(), "notes": s.notes, "rows": res["rows"],
                "denoise_s": res["denoise_s"], "stage_steps": [s.stage1_steps, s.stage2_steps],
                "image": s.image}

    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        from shutter.families.ltx25.pipeline import Ltx25Pipeline
        req = job.request
        s = self.settings_for(req)
        ctx.report(0.0, "preparing")
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        _step_report(ctx, rid)
        pipe = Ltx25Pipeline(self.model_dir, self.model_id, report=ctx.report,
                             check_cancelled=ctx.check_cancelled, pool=ctx.models,
                             pool_key=self.pool_keys(req)[0], keep_warm=_truthy(self._opt("keep_warm", True)))
        residency = pipe.preload(rid)
        ctx.report(1.0, "loaded")
        if residency == "resident":
            return {"rung": rid, "residency": "resident",
                    "note": "LTX-2.5's transformer is in memory and the next request reuses it."}
        return {"rung": rid, "residency": "streamed",
                "note": "The transformer's blocks are read from the SSD during a request; nothing is held between "
                        "requests on this memory step."}
