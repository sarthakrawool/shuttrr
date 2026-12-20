"""FastH3 (FastVideo's 8-step distilled MiniMax H3): text, or a first / last frame, to video with sound.

Configure a model with the folder `python -m shutter.families.fasth3.convert` built:

    "models": {"fasth3": {"adapter": "fasth3", "dir": "~/.shutter/models/FastH3-8-Step-V2-MLX-8bit"}}

Request (the Imagination Studio contract, shutter-ref/sync/imagination-studio/CONNECT.md §4):

  prompt        MiniMax H3's own grammar (`(S1) says: <d>...</d>` lines are spoken)
  width/height  the generation size, multiples of 32 (default 864x480); with x2 the clip comes out twice as large
  frames        17n+5 (22, 39, ... 124 = 5.2 s, ... 365); default 124
  seed
  steps         forwards (default 8, the trained count; 4 or 20 respread the rungs)
  inputs        "image" = first frame, "last_image" = last frame
  params        x2 (2x detail decoder), output_width / output_height (with x2), crop "WxH" (centre crop after the
                decode), mode / efficiency / rung (memory steps), dense (no routed attention, test switch),
                face_fix off | on | strong (re-draws a small face at 512/768 px and pastes it back; default on
                where the Mac has room, see facerefine.py), face_canvas 512 | 768

Memory steps: resident / split keep the 8-bit transformer (~36 GB) warm, staged frees it before the decode;
stream_wide / stream_tight read the original bf16 50-block stack from the SSD with 4 / 2 blocks (1.37 GB each) in
memory when the build has `transformer-bf16/` (faster per step than 8-bit and the released precision), else the
8-bit stack with 8 / 2 blocks. The two precisions give near-identical clips, not bit-identical ones.
The prompt encoder always runs one layer at a time.

Output: an H.264 .mp4 with AAC stereo sound (32 kHz model audio) and the uncompressed .wav beside it (`audio`).

Licence: MiniMax H3 Community License Agreement (FastH3 is a FastVideo derivative). Show "MiniMax H3" on the UI.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import RunContext
from shutter.adapters.h3image import H3ImageAdapter
from shutter.adapters.zimage import SMALL_MAC_BYTES, _step_used, _truthy
from shutter.core import modes as M
from shutter.core import parts as P
from shutter.types import GB, Job, JobRequest, MemoryEstimate

DEFAULT_PARTS = {"te_layer": 372_000_000, "te_layers": 50, "dit": 37_500_000_000, "dit_block": 735_000_000,
                 "dit_blocks": 50, "dit_shell": 780_000_000, "stream_block": 1_370_000_000,
                 "stream_shell": 1_400_000_000, "vae": int(4.2 * GB), "x2": 4_900_000_000}
ALLOWED_STEPS = range(1, 41)


def stage_needs(width: int, height: int, frames: int, keyframes: int = 0, x2: bool = False,
                layerwise: bool = False, ref_rows: int = 0, ref_text_rows: int = 0) -> P.StageNeeds:
    """Working memory per stage (bytes): from the packed sequence length (measured constants, see REPORT.md).
    `ref_rows` / `ref_text_rows`: rows FastH3 Omni's references add to the transformer / the prompt encoder."""
    from shutter.families.fasth3.pipeline import sequence_rows
    rows = sequence_rows(width, height, frames, 300 + ref_text_rows, keyframes, ref_rows)
    denoise = int(1.2 * GB + rows * 240_000)
    encode = int(1.0 * GB + (3.2 * GB if keyframes else 0) + ((4.5 * GB + ref_text_rows * 60_000) if ref_rows else 0))
    up = 2 if x2 else 1
    pixels = frames * height * width * up * up * 3
    if layerwise:   # one ViT block at a time + every tile's tokens: measured 2.84 GB in all at 864x480x124
        decode = int(1.0 * GB + pixels * 10)
    else:
        decode = int(3.5 * GB + pixels * 4 * 2.5 + (0.9 * GB if x2 else 0))   # measured: 15.6-16.2 GB at 864x480x124 (stream_wide)
    return P.StageNeeds(encode=encode, denoise=denoise, decode=decode, carried=int(rows * 5376 * 2 * 3))


PROTECTED_NAMES = ("omlx-server", "omlx", "tensorfold-native", "Splash")


def reuse_bytes(s, ref_rows: int, ref_text_rows: int) -> int:
    """What the reference K/V hold during the denoise (refkv)."""
    if not getattr(s, "reuse_refs", False):
        return 0
    from shutter.families.fasth3.refkv import cache_bytes
    return cache_bytes(ref_rows + 300 + ref_text_rows, s.reuse_refs_storage)


def _protected_running() -> bool:
    """Whether a protected service (oMLX, a TensorFold server, Splash) has a process: Adaptive then keeps more free."""
    import subprocess
    try:
        out = subprocess.run(["ps", "-axo", "comm="], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return False
    names = [l.strip().rsplit("/", 1)[-1] for l in out.splitlines()]
    return any(n.startswith(p) for n in names for p in PROTECTED_NAMES)


PROFILE16_BYTES = 24 * GB     # Macs under this get the 16 GB profile
LAYERWISE_BYTES = 40 * GB     # Macs under this decode one tile at a time, the ViT read block by block (pipeline)
LAYERWISE_PART = int(0.35 * GB)   # what stays of the decoder then: one block (0.23 GB) + embedder and head


def _layerwise_default() -> bool:
    """The pipeline's default: batch-1 decode (Macs under 40 GB) reads the decoder block by block."""
    try:
        from shutter.core.catalog import total_memory   # follows SHUTTER_TEST_TOTAL_GB like the catalog
        ram = total_memory()
    except Exception:
        return False
    return 0 < ram < LAYERWISE_BYTES


def _small_mac() -> bool:
    """A Mac under 24 GB (the 16 GB profile). Follows SHUTTER_TEST_TOTAL_GB like the catalog."""
    try:
        from shutter.core.catalog import total_memory
        t = total_memory()
    except Exception:
        return False
    return 0 < t < PROFILE16_BYTES


class FastH3Adapter(H3ImageAdapter):
    family = "fasth3"
    kind = "video"
    extension = "mp4"

    def problems(self) -> list[str]:
        out = []
        for sub in ("transformer", "text_encoder", "tokenizer", "video_vae", "audio_vae"):
            if not (self.model_dir / sub).is_dir():
                out.append(f"no {sub}/ folder")
        for f in ("fasth3.json", "fastvideo_inference.json", "transformer/model.safetensors.index.json"):
            if not (self.model_dir / f).exists():
                out.append(f"no {f}")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a FastH3 build: " + ", ".join(p) + ".") if p else (True, "")

    def parts(self) -> dict[str, int]:
        if self._parts is None:
            try:
                from shutter.families.fasth3.pipeline import FastH3Pipeline
                self._parts = FastH3Pipeline(self.model_dir, self.model_id).part_sizes()
            except Exception:
                self._parts = dict(DEFAULT_PARTS)
        return self._parts

    def is_omni(self) -> bool:
        """A FastH3 Omni build (Ref2VA contract): takes ordered picture / video / sound references."""
        if getattr(self, "_omni", None) is None:
            try:
                import json
                c = json.loads((self.model_dir / "fastvideo_inference.json").read_text())
                self._omni = c.get("model_type") == "ref2va"
            except Exception:
                self._omni = False
        return self._omni

    def variant(self) -> str:
        try:
            import json
            return json.loads((self.model_dir / "fasth3.json").read_text()).get("variant") or "fasth3-8-step-v2"
        except Exception:
            return "fasth3-8-step-v2"

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        if self.is_omni():
            from shutter.families.fasth3.ref2va import LIMITS, MAX_REFERENCES
            label = "MiniMax H3 Singularity V2" if self.variant() == "singularity-v2-ref2va" \
                else "FastH3 Omni (MiniMax H3)"
            d.update(label=label, variant=self.variant(), task="ref2va",
                     references={**LIMITS, "total": MAX_REFERENCES, "needs": "image or video"},
                     licence="MiniMax H3 Community License Agreement", kind="video")
            return d
        d.update(label="FastH3 (MiniMax H3)", variant="fasth3-8-step-v2", task="t2av", references=0,
                 licence="MiniMax H3 Community License Agreement", kind="video")
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest):
        from shutter.families.fasth3.pipeline import MAX_FRAMES, Settings, align
        p = request.params or {}
        ins = request.inputs or {}
        # default (no size asked): generate at 640x352 and let the 2x detail decoder draw 1280x704 when the build has
        # it (measured: 3.4x faster per step than 864x480 with a larger, sharp output); option `default_size` /
        # `default_x2` change it
        sized = bool(request.width or p.get("width") or request.height or p.get("height")
                     or p.get("output_width") or p.get("output_height"))
        has_x2 = (self.model_dir / "x2").is_dir() and any((self.model_dir / "x2").glob("*.safetensors"))
        small = _small_mac()
        # 16 GB profile (Macs under 24 GB): 640x352 without the 2x decoder unless asked (its decode alone needs more
        # than such a Mac can give); bigger Macs: 640x352 + x2 = 1280x704
        lowres = not sized and "x2" not in p and has_x2 and _truthy(self._opt("default_x2", not small))
        dw, dh = (self._opt("default_size", None) or ((352, 640) if (lowres or small) else (480, 864)))[::-1]
        w = int(request.width or p.get("width") or dw)
        h = int(request.height or p.get("height") or dh)
        frames = int(request.frames or p.get("frames") or self._opt("default_frames", 124))
        if frames % 17 != 5 or frames < 22:
            raise ValueError(f"frames must be 17n+5 (22, 39, 56, 73, 90, 107, 124, 141, ...), got {frames}")
        if frames > MAX_FRAMES:
            raise ValueError(f"FastH3 clips are at most {MAX_FRAMES - (MAX_FRAMES - 5) % 17} frames (15 s)")
        default_steps = 4 if self.variant() == "singularity-v2-ref2va" else 8
        steps = int(request.steps or p.get("steps") or default_steps)
        if steps not in ALLOWED_STEPS:
            raise ValueError("steps must be between 1 and 40")
        first = ins.get("image") or ins.get("first_frame") or p.get("first_frame")
        last = ins.get("last_image") or ins.get("last_frame") or p.get("last_frame")
        for x in (first, last):
            if x and not Path(x).expanduser().is_file():
                raise ValueError(f"picture not found: {x}")
        from shutter.families.fasth3 import ref2va as R2
        refs = R2.collect(ins, p)
        ref_notes: list[str] = []
        if self.is_omni():
            if first or last:
                raise ValueError("FastH3 Omni takes references instead of a first or last frame: use one or the other")
            ref_notes = R2.validate(refs, probe=_truthy(p.get("probe_references", True)))
        elif refs or any(k.startswith("ref_") for k in ins) or p.get("references"):
            raise ValueError("this FastH3 model does not take reference pictures, videos or sounds: use FastH3 Omni")
        crop = None
        if p.get("crop"):
            try:
                cw, ch = (int(v) for v in str(p["crop"]).lower().split("x"))
                crop = (cw, ch)
            except ValueError:
                raise ValueError(f"crop must look like 2560x1440, got {p['crop']!r}")
        x2 = _truthy(p.get("x2", lowres))
        if x2 and p.get("output_width") and p.get("output_height") and not (request.width or p.get("width")):
            w, h = int(p["output_width"]) // 2, int(p["output_height"]) // 2
        loras = []
        for item in p.get("loras") or []:
            if isinstance(item, dict):
                rp = item.get("runner_path")
                path = rp if rp and Path(rp).expanduser().exists() else item.get("path")
                loras.append((str(Path(path).expanduser()), float(item.get("strength", 1.0))))
            elif isinstance(item, (list, tuple)):
                loras.append((str(Path(item[0]).expanduser()), float(item[1] if len(item) > 1 else 1.0)))
            elif item:
                loras.append((str(Path(str(item)).expanduser()), 1.0))
        if self.variant() == "singularity-v2-ref2va" and steps == 4 and p.get("loras") is None:
            turbo = self.model_dir / "loras" / "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors"
            if not turbo.is_file():
                raise ValueError(f"Four-step Singularity V2 needs the LightX2V Ref2VA adapter at {turbo}. "
                                 "See docs/SINGULARITY-V2.md or set loras=[] for an unadapted baseline.")
            loras.append((str(turbo), 1.0))
        s = Settings(prompt=request.prompt or "", width=w, height=h, frames=frames, seed=int(request.seed),
                     steps=steps, first_frame=str(Path(first).expanduser()) if first else None,
                     last_frame=str(Path(last).expanduser()) if last else None, x2=x2, crop=crop, loras=loras,
                     dense=_truthy(p.get("dense", False)), vsa_impl=str(p.get("vsa_impl") or self._opt("vsa_impl", None) or "flash"))
        if refs:
            s.references = refs
            s.reference_max_pixels = R2.max_pixels_of(p.get("reference_max_pixels",
                                                            self._opt("reference_max_pixels", None)), w, h)
            s.notes.extend(ref_notes)
            s.reuse_refs = _truthy(p.get("reuse_refs", self._opt("reuse_refs", False)))
            s.reuse_refs_every = max(0, int(p.get("reuse_refs_every") or 0))
            s.reuse_refs_storage = str(p.get("reuse_refs_storage") or "int8").lower()
            if s.reuse_refs_storage not in ("int8", "bf16"):
                raise ValueError("reuse_refs_storage must be int8 or bf16")
        # face fix (facerefine.py): on by default where a Mac this size has room for it, param / option face_fix
        # off | on | strong (1 or 2 refine steps); face_canvas 512 / 768 forces the crop size (default: by free memory)
        from shutter.families.fasth3 import facerefine as FR
        ffv = p.get("face_fix", self._opt("face_fix", None))
        if ffv is None:
            try:
                from shutter.core.catalog import total_memory
                s.face_fix = 1 if FR.offered(total_memory()) else 0
            except Exception:
                s.face_fix = 0
        else:
            s.face_fix = FR.strength_of(ffv)
        fc = p.get("face_canvas")
        if fc:
            if int(fc) not in FR.CANVASES:
                raise ValueError("face_canvas must be 512 or 768")
            s.face_canvas = int(fc)
        gs = request.guidance if request.guidance is not None else p.get("guidance")
        if gs and float(gs) > 1.0:
            s.notes.append("FastH3 runs without guidance: guidance setting not used")
        if (request.negative_prompt or "").strip():
            s.notes.append("negative prompt not used: FastH3 runs without guidance")
        return align(s)

    # ---- memory
    def part_sizes(self) -> list[P.PartSize]:
        ps = self.parts()
        block = ps["dit_block"]
        return [P.PartSize("dit", "denoiser", ps["dit_shell"] + ps["dit_blocks"] * block,
                           n_blocks=ps["dit_blocks"], block=block),
                P.PartSize("text_encoder", "text_encoder", ps["te_layers"] * ps["te_layer"],
                           n_blocks=ps["te_layers"], block=ps["te_layer"], embed=0),
                P.PartSize("vae", "decoder", ps["vae"])]

    def rung_estimates(self, request: JobRequest, s=None) -> dict[str, MemoryEstimate]:
        s = s or self.settings_for(request)
        p = request.params or {}
        lw = p.get("layerwise_decode", self._opt("layerwise_decode", None))
        layerwise = _layerwise_default() if lw is None else _truthy(lw)
        rr = rt = 0
        if s.references:
            from shutter.families.fasth3.ref2va import estimate_rows
            rr, rt = estimate_rows(s.references, s.frames, s.reference_max_pixels)
        needs = stage_needs(s.width, s.height, s.frames, len(s.keyframes), s.x2, layerwise, rr, rt)
        needs.denoise += reuse_bytes(s, rr, rt)
        ps = self.part_sizes()
        if layerwise:
            ps[2] = P.PartSize("vae", "decoder", LAYERWISE_PART)
        elif s.x2:
            ps[2] = P.PartSize("vae", "decoder", self.parts()["vae"] + int(self.parts().get("x2") or 0))
        data = M.load_measured(self._opt("measured_path", None))
        size = f"{s.height}x{s.width}x{s.frames}"
        out = {}
        from shutter.families.fasth3.pipeline import BF16_WINDOWS
        parts = self.parts()
        bf16 = bool(parts.get("stream_block")) and parts.get("stream_block") != parts.get("dit_block")
        for rid in M.RUNG_IDS:
            window = None
            use = ps
            if rid in BF16_WINDOWS and bf16:      # streaming reads the bf16 stack (see pipeline.stream_c)
                window = BF16_WINDOWS[rid]
                blk = parts["stream_block"]
                use = [P.PartSize("dit", "denoiser", parts["stream_shell"] + parts["dit_blocks"] * blk,
                                  n_blocks=parts["dit_blocks"], block=blk)] + ps[1:]
            e = P.estimate(use, needs, rid, window)
            peak = int(e["peak"])
            note = f"fasth3 {rid}: worst stage {e['worst']} ~{peak / GB:.1f} GB"
            m = M.measured_for(self.model_id, size, rid, data) or self._checked(size, rid)
            if m:
                peak = int(m["peak_bytes"])
                note = f"fasth3 {rid}: measured {peak / GB:.1f} GB at {size}"
            out[rid] = MemoryEstimate(peak=peak, steady=int(e["steady"]), disk_scratch=int(0.5 * GB), note=note)
        prev = None
        for rid in M.RUNG_IDS:
            if prev is not None and out[rid].peak > out[prev].peak:
                out[rid].peak = out[prev].peak
                out[rid].note += f" (capped at {prev})"
            prev = rid
        # adaptive starts like stream_tight and only grows into memory that is free while it runs
        t = out["stream_tight"]
        out["adaptive"] = MemoryEstimate(peak=t.peak, steady=t.steady, disk_scratch=t.disk_scratch,
                                         note=f"fasth3 adaptive: starts at ~{t.peak / GB:.1f} GB (stream_tight) and "
                                              "pins blocks while memory is free")
        return out

    def adaptive_default(self) -> bool:
        """Fast mode runs as Adaptive on FastH3 (the recommended setting since 0.3.9: streaming plus pins while memory
        is free; the fully resident 8-bit path is not offered until it is measured). Option `adaptive_default` false
        turns it off."""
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
            budget = pick["budget"]
            pick.update(rung="adaptive", stepped_down_from=None,
                        fits=budget is None or est.peak <= budget)
        return pick

    def _own_pool_bytes(self, ctx: RunContext) -> int:
        prefix = f"fasth3/{self.model_id}/"
        try:
            return int(sum(e["size_bytes"] for e in ctx.models.stats()["entries"] if str(e["key"]).startswith(prefix)))
        except Exception:
            return 0

    def pool_keys(self, request: JobRequest) -> list[str]:
        return [f"fasth3/{self.model_id}/dit"]

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.families.fasth3.pipeline import FastH3Pipeline
        from shutter.families.zimage.pipeline import Meter
        req = job.request
        t0 = time.time()
        return self._run(job, ctx, req, t0)

    def _run(self, job: Job, ctx: RunContext, req, t0: float) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.families.fasth3.pipeline import FastH3Pipeline
        from shutter.families.zimage.pipeline import Meter
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.mp4"
        if out_path.suffix.lower() != ".mp4":
            out_path = out_path.with_suffix(".mp4")
        lim = self._opt("cache_limit_gb", 2.0)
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
        pipe = FastH3Pipeline(self.model_dir, self.model_id, pool=ctx.models if keep else None, report=ctx.report,
                              check_cancelled=ctx.check_cancelled, meter=meter)
        p = req.params or {}
        prec = str(p.get("stream_precision") or self._opt("stream_precision", None) or "auto")
        if _truthy(p.get("w8a8", False)):
            prec = "w8a8"             # experimental: int8 weights x int8 rows on the tensor units (transformer-w8/)
        if prec == "auto":            # 4-bit streaming on Macs under 32 GB when the build has it (pipeline.has_q4)
            total = int(self.total_bytes(req, ctx) or 0)
            prec = "4-bit" if pipe.has_q4 and 0 < total < 32 * GB else ""
            if not prec and self.model_id.endswith("-8bit") and pipe._stack_precision(self.model_dir / "transformer") == "8-bit":
                prec = "8-bit"
        if prec:
            pipe.use_stream_precision(prec)
            if (rid.startswith("stream") or rid == "adaptive") and pipe.stream_precision != prec:
                raise ValueError(f"Requested {prec} streaming but only {pipe.stream_precision} is available")
        if _truthy(self._opt("text_cache", True)) and not _truthy(p.get("no_text_cache", False)):
            import os
            pipe.text_cache_dir = Path(os.environ.get("SHUTTER_HOME") or "~/.shutter").expanduser() / "cache" / "fasth3-text"
        if rid == "adaptive":
            from shutter.core import adaptive as A
            from shutter.core.memory import ProcessRssService
            opts = dict(self._opt("adaptive", None) or {})
            opts.update(p.get("adaptive") or {})
            pipe.adaptive_config = A.AdaptiveConfig.from_options(opts)
            pipe.adaptive_log = str(work / "adaptive.jsonl")
            if p.get("adaptive_pin") is not None:
                pipe.adaptive_fixed = int(p["adaptive_pin"])
            rr = rt = 0
            if s.references:
                from shutter.families.fasth3.ref2va import estimate_rows
                rr, rt = estimate_rows(s.references, s.frames, s.reference_max_pixels)
            needs = stage_needs(s.width, s.height, s.frames, len(s.keyframes), s.x2, ref_rows=rr, ref_text_rows=rt)
            pipe.adaptive_pending = int(needs.denoise) + reuse_bytes(s, rr, rt)
            pipe.adaptive_protected = _protected_running
        # Video decoder precision: float32 by default everywhere. bfloat16 (param/option decoder_precision "bf16")
        # halves the weights (9.0 -> 4.5 GB, 56.9 dB vs float32) but the measured decode peak went UP (13.55 vs
        # 10.84 GB at 864x480, 2026-11-30), so it is not used by the 16 GB profile until that is fixed.
        dp = str(p.get("decoder_precision") or self._opt("decoder_precision", None) or "fp32")
        pipe.decoder_bf16 = dp.lower() in ("bf16", "bfloat16", "16")
        # the decoder's ViT blocks read one at a time (same frames as the batch-1 decode; default on Macs under 40 GB)
        lw = p.get("layerwise_decode", self._opt("layerwise_decode", None))
        if lw is not None:
            pipe.layerwise_decode = _truthy(lw)
        sw = p.get("stream_window") or self._opt("stream_window", None)
        if sw:
            pipe.stream_window = max(1, min(16, int(sw)))
        if s.loras:
            from shutter.families.fasth3 import lora as FL
            pipe.lora_hook = FL.hook(s.loras, pipe.cfg)
            s.notes.extend(pipe.lora_hook.notes)
        if s.face_fix and _truthy(p.get("face_fix_before", False)):     # also keep the clip as it was before
            pipe.face_fix_before = str(out_path.with_name(out_path.stem + "_before.mp4"))
        res = pipe.generate(s, rid, out_path)
        summ = meter.summary()
        ctx.report(1.0, "done")
        steps = res.get("step_s") or []
        result = {"output": res["output"], "outputs": [res["output"]], "audio": res["audio"], "kind": "video",
                  "width": res["width"], "height": res["height"], "frames": res["frames"], "fps": 24,
                  "steps": res["forwards"], "guidance": 0.0, "seed": s.seed,
                  "seconds": round(time.time() - t0, 1), "peak_memory_bytes": summ["peak_bytes"],
                  "peak_bytes": summ["peak_bytes"], "mode": pick["choice"].mode,
                  "efficiency": pick["choice"].efficiency, "rung": rid, "identical": not s.reuse_refs, "precision": pipe.stream_precision if rid.startswith("stream") or rid == "adaptive" else pipe._stack_precision(self.model_dir / "transformer"),
                  "estimate_peak_bytes": pick["estimates"][rid].peak, "budget_bytes": pick["budget"],
                  "stages": meter.records, **summ, "size_key": f"{s.height}x{s.width}x{s.frames}",
                  "variant": self.variant(), "notes": s.notes, "x2": s.x2,
                  "keyframes": s.keyframes, "rows": res["rows"], "sparsity": res["sparsity"],
                  "encode_s": res.get("encode_s"), "load_s": res.get("load_s"), "decode_s": res.get("decode_s"),
                  "step_s": steps, "per_step_s": round(sorted(steps)[len(steps) // 2], 2) if steps else None}
        if res.get("face_fix"):
            result["face_fix"] = res["face_fix"]
            if pipe.face_fix_before and Path(pipe.face_fix_before).exists():
                result["face_fix"]["before"] = pipe.face_fix_before
        if pipe.stream_stats:
            result["stream"] = pipe.stream_stats
        if s.references:
            result["references"] = res.get("references")
            result["reference_rows"] = res.get("reference_rows")
            result["reference_max_pixels"] = s.reference_max_pixels
            result["reference_cache_hits"] = res.get("reference_cache_hits")
            result["reuse_refs"] = s.reuse_refs
            result["reference_kv_bytes"] = res.get("reference_kv_bytes")
            result["attention"] = res.get("attention")
        if rid == "adaptive":
            result["adaptive"] = pipe.adaptive_summary
            result["step_pinned"] = res.get("step_pinned")
            result["adaptive_log"] = pipe.adaptive_log
        if pick["stepped_down_from"]:
            result["stepped_down_from"] = pick["stepped_down_from"]
        return result

    def warm(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        from shutter.families.fasth3.pipeline import RUNGS, FastH3Pipeline
        req = job.request
        s = self.settings_for(req)
        ctx.report(0.0, "preparing")
        pick = self.choose_rung(req, ctx, s)
        rid = pick["rung"]
        if not pick["fits"]:
            from shutter.types import MemoryRefused
            raise MemoryRefused(f"{rid} needs ~{pick['estimates'][rid].peak / GB:.1f} GB, budget "
                                f"{pick['budget'] / GB:.1f} GB (what macOS can give right now): waiting for memory")
        _step_used(ctx, rid)
        ctx.report(0.1, "loading model")
        pipe = FastH3Pipeline(self.model_dir, self.model_id, pool=ctx.models, check_cancelled=ctx.check_cancelled)
        if RUNGS[rid]["window"] or rid == "staged":
            pipe.load_shell()
            ctx.report(1.0, "loaded")
            return {"rung": rid, "residency": "streamed",
                    "note": "The small always-loaded part of FastH3 is in memory; its 50 blocks stream from the SSD "
                            "during a request."}
        pipe.dit("resident")
        ctx.report(1.0, "loaded")
        return {"rung": rid, "residency": "resident", "note": "FastH3 is in memory."}
