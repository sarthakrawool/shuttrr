"""Kandinsky 6.0 Video Super-Resolution 2.0 (clip upscaling) on Shuttrr, on MLX.

Configure a model with the official Diffusers bundle as downloaded
(kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers, 17.5 GB):

    "models": {"kandinsky-vsr-2.0": {"adapter": "kandinsky-vsr", "dir": "~/.shutter/models/Kandinsky-6.0-VSR-2.0"}}

Request: `inputs.video` (a clip on this Mac or an upload id). Params:

  upscale_factor   2, 2.25 or 4 (default 2). 2.25 = a 1.125x bilinear pre-upscale, then the x2 model
  attention        dense (default: every token pair, as diffusers runs it on CPU/MPS; 17 s per tile forward on an
                   M5 Max) or nabla (the sparse attention of the released CUDA kernel, computed exactly by a
                   block-sparse flash kernel, shutter/kernels/nabla_flash.py; about dense speed at real NABLA density)
  overlap          minimum tile overlap, 0 up to 1 (default 0.2)
  tiles_batch      tiles per model call, 1..4 (default 1)
  encode_chunk / decode_chunk   latent frames per K-VAE chunk (defaults 4 / 1); the clip is the same for any value
  seed             the noise the low-resolution latents are mixed with (default the request seed)
  decode           canvas (default: the denoised tiles are blended in latent space and the frame is decoded
                   once, ~2x less decoder work) or tiles (diffusers' order: each overlapping tile decoded and the
                   pixels blended; slower, the reference)
  piece_area       canvas decode: largest decoder piece in latent pixels (default: the memory of one tile)
  memory           auto (default), full, lean or tight: how much memory the clip may use. auto picks the fastest
                   plan whose peak fits what this Mac has free right now (real free memory, nothing else); lean
                   decodes in smaller pieces; tight also keeps the upscaler model in 8-bit (lossy, near identical)
  precision        bf16 (default) / 8bit / 4bit: the upscaler model's weights (memory only, not faster); the memory
                   plan sets 8bit for tight unless this is given

The clip is cut to 1 + 4k frames (the K-VAE's stride) and the size padded to a multiple of 16 (cropped back after).
Up to 361 frames (15 s at 24 fps); the model was trained on 5 s clips. The source's audio is copied over.

Memory: the four models run one after another (shutter/families/kandinsky_vsr/run.py), so the peak is the largest
of them plus its working memory, never their sum; there is no warm model to keep (each stage frees its model). The
memory plan only changes how big the decoder's pieces are (same clip) and, for tight, the upscaler model's precision.
A clip that cannot fit this Mac even with the tight plan is refused with a sentence saying so (never swapped).

Output: an H.264 mp4 (crf 14, yuv420p).

Licence: MIT (kandinskylab). Weights are downloaded, never shipped.
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.types import GB, Job, JobRequest, MemoryEstimate

SCALES = (2, 2.25, 4)
MAX_FRAMES = 361
TILE_PX = 512 * 768
#: memory plans, fastest first: decoder piece sizes (latent pixels: high part, low part), upscaler model precision,
#: encode chunk, the decode's MLX peak (GB, measured) and its time relative to the default pieces (measured)
PLANS: dict[str, dict[str, Any]] = {
    # measured on the 64 GB M5 Max (2026-12-01, MLX capped at 17 / 9 / 7 GB): decode peak 5.3-5.4 GB with the default
    # pieces, 3.6-3.7 GB with the small ones (decode 1.6x slower); the 8-bit model costs no time
    "full": {"piece": None, "low_piece": None, "bits": 0, "encode_chunk": 4, "decode": 5.4, "decode_t": 1.0},
    "lean": {"piece": None, "low_piece": None, "bits": 8, "encode_chunk": 1, "decode": 5.4, "decode_t": 1.0},
    "tight": {"piece": 1024, "low_piece": 2048, "bits": 8, "encode_chunk": 1, "decode": 3.7, "decode_t": 1.6},
}
PLAN_ORDER = ("full", "lean", "tight")
#: the shared fit rules (catalog.classify_fit) read peaks per memory step: full = resident, lean = staged, tight = the
#: lowest step (no SSD streaming happens; the names only rank the plans)
PLAN_RUNG = {"full": "resident", "lean": "staged", "tight": "stream_tight"}
PLAN_LABELS = {"full": "Fastest", "lean": "Less memory", "tight": "Least memory"}
#: what each plan changes, in plain words (the app and the docs)
PLAN_NOTES = {"full": "the upscaler model at full precision",
              "lean": "the upscaler model in 8-bit (near identical, same speed)",
              "tight": "the upscaler model in 8-bit and the decode in small pieces (about 1.6x slower decode)"}
BITS = {"bf16": 0, "16bit": 0, "8bit": 8, "4bit": 4}
#: stage peak models (GB) in latent frames tl = 1 + (frames - 1) / 4, one 512x768 tile, from the measured runs
ENC = (3.43, 0.025)            # encode, per input area of 512x768 (encode chunk 4)
ENC_CHUNK1 = 0.62              # encode chunk 1 (121 frames: 4.2 -> 2.6 GB)
UPS = (1.81, 0.060)            # latent upscaler x2 (per-tap convs)
DEN = (3.38, 0.0954)           # denoise, bf16 upscaler model
DEN_SAVE = {8: 1.2, 4: 1.72}   # less with 8 / 4-bit weights (121 frames: 6.34 -> 5.1 GB at 8-bit)
DECODE_TILES = 8.3             # decode=tiles (the reference order)
MARGIN = int(1.0 * GB)
EVERYDAY_APPS = int(4 * GB)
#: time model on the reference Mac (M5 Max, 40 GPU cores): denoise seconds per 9 tiles = a*tl + b*tl^2, canvas
#: decode seconds per frame per output megapixel, relative cost of the reference tiles decode and of exact NABLA
REF_CORES = 40
DEN_T = (1.84, 0.1594)
DEC_T = 1.27
DEC_TILES_T = 1.74
NABLA_T = 1.07
#: model sizes (bf16, as loaded) of the released bundle
SIZES = {"vae_encoder": 0.55 * GB, "vae_decoder": 2.93 * GB, "upscaler2": 1.53 * GB, "upscaler4": 2.9 * GB,
         "transformer": 3.2 * GB}
BASE = int(1.2 * GB)


def parse_scale(v: Any) -> float:
    try:
        f = float(str(v).lower().replace("x", ""))
    except (TypeError, ValueError):
        raise ValueError(f"upscale_factor must be 2, 2.25 or 4 (got {v!r})") from None
    if f not in SCALES:
        raise ValueError(f"upscale_factor must be 2, 2.25 or 4 (got {v!r})")
    return 2.25 if f == 2.25 else float(int(f))


def fit_frames_count(n: int) -> int:
    return 1 + 4 * ((n - 1) // 4) if n >= 1 else 0


def n_tiles(h: int, w: int, scale: float) -> int:
    from shutter.families.kandinsky_vsr.pipeline import DEFAULT_TILE_SIZES
    try:
        from shutter.families.kandinsky_vsr.pipeline import plan_tiles
        return len(plan_tiles(h, w, scale, DEFAULT_TILE_SIZES, 16, 0.2)["grid"])
    except Exception:
        return max(1, round(h * w / (256 * 384) * 1.6))


def _baseline(total: int) -> int:
    try:
        from shutter.core.catalog import macos_baseline
        return int(macos_baseline(total))
    except Exception:
        return 3 * GB


class KandinskyVSRAdapter(Adapter):
    family = "kandinsky-vsr"
    kind = "video"
    task = "video-upscale"
    extension = "mp4"
    needs_model_dir = True

    def _opt(self, key, default):
        return self.options.get(key, default)

    def problems(self) -> list[str]:
        out = []
        for sub in ("transformer", "vae", "latent_upscaler", "scheduler"):
            if not (self.model_dir / sub).is_dir():
                out.append(f"no {sub}/ folder")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a Kandinsky VSR 2.0 download: " + ", ".join(p) + ".") if p else (True, "")

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="Kandinsky VSR 2.0", variant="kandinsky-6.0-vsr-2.0", task=self.task)
        return d

    # ---- request
    def clip_facts(self, request: JobRequest) -> dict[str, Any]:
        p = request.params or {}
        if p.get("input_size"):
            h, w = (int(v) for v in str(p["input_size"]).lower().split("x"))
            return {"height": h, "width": w, "frames": int(p.get("input_frames", 121)), "fps": 24.0}
        src = (request.inputs or {}).get("video")
        if src:
            try:
                from shutter.post.upscale import probe_video
                return probe_video(src)
            except Exception:
                pass
        return {"height": 512, "width": 768, "frames": 121, "fps": 24.0}

    def settings_for(self, request: JobRequest) -> dict[str, Any]:
        p = request.params or {}
        scale = parse_scale(p.get("upscale_factor", self._opt("default_factor", 2)))
        att = str(p.get("attention", self._opt("attention", "dense"))).lower()
        if att not in ("nabla", "dense"):
            raise ValueError("attention must be nabla or dense")
        ov = float(p.get("overlap", 0.2))
        if not 0.0 <= ov < 1.0:
            raise ValueError("overlap is a fraction from 0 up to 1")
        tb = int(p.get("tiles_batch", 1))
        if not 1 <= tb <= 4:
            raise ValueError("tiles_batch must be a whole number from 1 to 4")
        ec, dc = int(p.get("encode_chunk", 4)), int(p.get("decode_chunk", self._opt("decode_chunk", 1)))
        if not (1 <= ec <= 16 and 1 <= dc <= 16):
            raise ValueError("encode_chunk and decode_chunk must be from 1 to 16 latent frames")
        dm = str(p.get("decode", self._opt("decode", "canvas"))).lower()
        if dm not in ("canvas", "tiles"):
            raise ValueError("decode must be canvas or tiles")
        pa = p.get("piece_area", self._opt("piece_area", None))
        pa = int(pa) if pa else None
        if pa is not None and not 256 <= pa <= 1 << 20:
            raise ValueError("piece_area must be from 256 to 1048576 latent pixels")
        mem = str(p.get("memory", self._opt("memory", "auto"))).lower()
        if mem not in ("auto",) + PLAN_ORDER:
            raise ValueError("memory must be auto, full, lean or tight")
        prec = p.get("precision", self._opt("precision", None))
        bits = None
        if prec is not None:
            prec = str(prec).lower().replace("-", "")
            if prec not in BITS:
                raise ValueError("precision must be bf16, 8bit or 4bit")
            bits = BITS[prec]
        return {"scale": scale, "attention": "nabla_flash" if att == "nabla" else "dense", "overlap": ov,
                "tiles_batch": tb, "encode_chunk": ec, "decode_chunk": dc, "decode": dm, "piece_area": pa,
                "memory": mem, "bits": bits, "bits_given": prec is not None,
                "seed": int(p.get("seed", request.seed or 0))}

    # ---- memory
    def stage_peaks(self, request: JobRequest, plan: str, s: Optional[dict[str, Any]] = None) -> dict[str, int]:
        """MLX peak (bytes) of each stage for this clip on a memory plan, from the measured stage peaks (64 GB M5 Max,
        512x768 -> 1024x1536: 25 and 121 frames; MacBook Pro M5 16 GB for the lean / tight decode)."""
        s = s or self.settings_for(request)
        c = self.clip_facts(request)
        F = min(MAX_FRAMES, fit_frames_count(int(c.get("frames") or 121)))
        tl = 1 + (F - 1) // 4
        area = max(1.0, (c["height"] * c["width"]) / TILE_PX)
        P = PLANS[plan]
        bits = s.get("bits") if s.get("bits_given") else P["bits"]
        enc = (ENC[0] + ENC[1] * tl) * area * (ENC_CHUNK1 if P["encode_chunk"] == 1 else 1.0)
        up = UPS[0] + UPS[1] * tl
        if s["scale"] == 4:
            up = up * 1.6 + SIZES["upscaler4"] - SIZES["upscaler2"]
        den = DEN[0] + DEN[1] * tl * s["tiles_batch"] - DEN_SAVE.get(int(bits or 0), 0.0)
        dec = DECODE_TILES if s["decode"] == "tiles" else P["decode"]
        return {"encode": int(enc * GB), "upscale": int(up * GB), "denoise": int(den * GB), "decode": int(dec * GB)}

    def plan_peak(self, request: JobRequest, plan: str, s: Optional[dict[str, Any]] = None) -> int:
        """Whole-process peak for the clip on a plan: the largest stage + the engine's own memory + the clip itself
        (input frames as uint8 and float32 in numpy)."""
        s = s or self.settings_for(request)
        c = self.clip_facts(request)
        F = min(MAX_FRAMES, fit_frames_count(int(c.get("frames") or 121)))
        clip = F * c["height"] * c["width"] * 3 * (1 + 4) * (1.27 if s["scale"] == 2.25 else 1.0)
        return int(BASE + clip + max(self.stage_peaks(request, plan, s).values()))

    def _sample(self) -> dict[str, Any]:
        try:
            from shutter.core.memory import default_probe
            return default_probe().sample().to_dict()
        except Exception:
            return {}

    def choose_plan(self, request: JobRequest, s: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Which memory plan this clip runs on. auto: the fastest plan whose peak (plus a 1 GB margin) fits what
        macOS can give right now (free + reclaimable, from the real memory numbers); when none does, tight, and the
        engine waits for memory with its own message. A plan given by hand is used as is. Refuses (ValueError, a
        sentence for people) when even tight is more than this Mac can ever give."""
        s = s or self.settings_for(request)
        p = request.params or {}
        smp = self._sample()
        total = int(p.get("total_bytes") or smp.get("total") or 0)
        if os.environ.get("SHUTTER_TEST_TOTAL_GB"):
            total = int(float(os.environ["SHUTTER_TEST_TOTAL_GB"]) * GB)
        budget = p.get("budget_bytes")
        if budget is None and smp.get("available") and not os.environ.get("SHUTTER_TEST_TOTAL_GB"):
            budget = int(smp["available"])
        if budget is None and total:
            budget = max(0, total - _baseline(total) - EVERYDAY_APPS)
        peaks = {name: self.plan_peak(request, name, s) for name in PLAN_ORDER}
        want = s["memory"]
        why = ""
        if want != "auto":
            plan = want
        else:
            plan = next((n for n in PLAN_ORDER if budget is None or peaks[n] + MARGIN <= budget), PLAN_ORDER[-1])
            if budget is not None and peaks[plan] + MARGIN > budget:
                why = "not enough free memory right now"
        usable = max(0, total - _baseline(total)) if total else 0
        if usable and peaks[plan] > usable:
            if want == "auto" or peaks[PLAN_ORDER[-1]] > usable:
                c = self.clip_facts(request)
                fit = self.max_frames_for(request, usable, s)
                more = (f" A clip of up to {fit} frames ({fit / float(c.get('fps') or 24):.0f} s) fits."
                        if fit >= 5 else " Try a smaller clip or x2.")
                raise ValueError(f"This clip needs about {peaks[PLAN_ORDER[-1]] / GB:.1f} GB at its peak even with the "
                                 f"lowest memory plan, more than this Mac's {total / GB:.0f} GB can give.{more}")
            plan, why = PLAN_ORDER[-1], f"{want} needs more memory than this Mac has"
        return {"plan": plan, "peaks": peaks, "budget": budget, "total": total, "why": why}

    def max_frames_for(self, request: JobRequest, usable: int, s: Optional[dict[str, Any]] = None) -> int:
        """The longest clip (1 + 4k frames) this request's size fits in `usable` bytes with the tight plan."""
        s = s or self.settings_for(request)
        p = dict(request.params or {})
        c = self.clip_facts(request)
        best = 0
        for F in range(5, MAX_FRAMES + 1, 4):
            p.update(input_size=f"{c['height']}x{c['width']}", input_frames=F)
            r = JobRequest(model=request.model, params=p, inputs={})
            if self.plan_peak(r, PLAN_ORDER[-1], s) > usable:
                break
            best = F
        return best

    def seconds_for(self, request: JobRequest, plan: str, s: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Expected seconds on this Mac, scaled from the measured M5 Max runs by tile count, frames, output pixels and
        this Mac's GPU cores and chip generation (an estimate unless it is that exact run)."""
        s = s or self.settings_for(request)
        c = self.clip_facts(request)
        F = min(MAX_FRAMES, fit_frames_count(int(c.get("frames") or 121)))
        tl = 1 + (F - 1) // 4
        h, w = c["height"], c["width"]
        if s["scale"] == 2.25:
            h, w = round(h * 1.125 / 16) * 16, round(w * 1.125 / 16) * 16
        n = n_tiles(h, w, s["scale"])
        sc = 2 if s["scale"] == 2.25 else s["scale"]
        out_mp = h * w * sc * sc / 1e6
        den = (DEN_T[0] * tl + DEN_T[1] * tl * tl) * n / 9 * (NABLA_T if s["attention"] == "nabla_flash" else 1.0)
        dec = DEC_T * F * out_mp * (DEC_TILES_T if s["decode"] == "tiles" else PLANS[plan]["decode_t"])
        other = 0.1 * F * max(1.0, (h * w) / TILE_PX)
        secs = den + dec + other
        from shutter.core.chip import chip_info, gen_speed
        me = chip_info()
        cores = me.get("gpu_cores") or 0
        if cores:
            secs *= REF_CORES / cores
        g = gen_speed(str(me.get("name") or ""))
        if g:
            secs *= 1.0 / g
        return {"seconds": round(secs), "frames": F, "out": (h * sc, w * sc), "tiles": n}

    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        pick = self.choose_plan(request, s)
        plan = pick["plan"]
        c = self.clip_facts(request)
        F = min(MAX_FRAMES, fit_frames_count(int(c.get("frames") or 121)))
        st = self.stage_peaks(request, plan, s)
        worst = max(st.values())
        return MemoryEstimate(peak=int(pick["peaks"][plan]), steady=0,
                              disk_scratch=int(F * c["height"] * c["width"] * s["scale"] ** 2 * 12),
                              note=f"kandinsky-vsr {plan}: {F} frames, worst stage ~{worst / GB:.1f} GB "
                                   + ", ".join(f"{k} {v / GB:.1f}" for k, v in st.items())
                                   + (f" ({pick['why']})" if pick["why"] else ""))

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx
        import numpy as np
        from shutter.families.kandinsky_vsr.run import Stages, fit_frames, upscale_clip
        from shutter.post.upscale import FFMPEG, _decode_frames, _encode_cmd, probe_video
        req = job.request
        t0 = time.time()
        src = (req.inputs or {}).get("video")
        if not src or not Path(src).exists():
            raise ValueError("Kandinsky VSR needs a clip: put its path (or an upload id) in inputs.video")
        s = self.settings_for(req)
        pick = self.choose_plan(req, s)
        plan = PLANS[pick["plan"]]
        bits = s["bits"] if s["bits_given"] else plan["bits"]
        try:
            ctx.on_step({"rung": pick["plan"], "residency": "staged"})
        except Exception:
            pass
        info = probe_video(src)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out_path = Path(req.output) if req.output else work / f"{job.id}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ctx.report(0.0, "reading the clip")
        frames = []
        for fr in _decode_frames(src, (info["width"], info["height"])):
            frames.append(fr.copy())
            if len(frames) >= MAX_FRAMES:
                break
        notes = []
        n = fit_frames(len(frames))
        if n < 1:
            raise ValueError("the clip has no frames")
        if n < len(frames):
            notes.append(f"used the first {n} of {len(frames)} frames (the model needs 1 + 4k frames"
                         f"{', at most 361' if len(frames) >= MAX_FRAMES else ''})")
        clip = np.stack(frames[:n])
        del frames
        small = int((ctx.memory_sample() or {}).get("total") or 0) < 24 * GB
        mx.set_cache_limit(int((0.25 if small else 1.0) * GB))
        st = Stages()
        F, (oh, ow), frames_out = upscale_clip(
            self.model_dir, clip, s["scale"], seed=s["seed"], min_overlap=s["overlap"], tiles_batch=s["tiles_batch"],
            attention=s["attention"], encode_chunk=min(s["encode_chunk"], plan["encode_chunk"]),
            decode_chunk=s["decode_chunk"], report=ctx.report, check=ctx.check_cancelled, stages=st, canvas_dir=work,
            decode_mode=s["decode"], piece_area=s["piece_area"] or plan["piece"], low_piece_area=plan["low_piece"],
            dit_bits=int(bits or 0))
        ctx.report(0.98, "writing the clip")
        cmd = _encode_cmd(out_path, (ow, oh), info.get("fps") or 24.0, 14,
                          src if info.get("has_audio") else None, raw_input=True)
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for fr in frames_out:
                p.stdin.write(fr.tobytes())
        finally:
            p.stdin.close()
            p.wait()
        if p.returncode:
            raise RuntimeError(f"ffmpeg failed writing the clip ({p.returncode})")
        del frames_out
        for name in ("kvsr_canvas.npy", "kvsr_lowfeat.npy", "kvsr_out_u8.npy"):
            try:
                (work / name).unlink()
            except OSError:
                pass
        ctx.report(1.0, "done")
        return {"output": str(out_path), "kind": "video", "width": ow, "height": oh, "frames": F,
                "fps": info.get("fps"), "upscale_factor": s["scale"], "attention": s["attention"],
                "seconds": round(time.time() - t0, 1), "peak_bytes": st.peak(), "peak_memory_bytes": st.peak(),
                "stages": st.records, "identical": not bits, "decode": s["decode"], "memory_plan": pick["plan"],
                "precision": {0: "bf16", 8: "8bit", 4: "4bit"}[int(bits or 0)], "notes": notes,
                "variant": "kandinsky-6.0-vsr-2.0"}
