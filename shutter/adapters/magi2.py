"""MAGI-2 preview (Sand AI): text to a 10 second video with sound, on Shuttrr (Beta).

Configure the folder that `shutter/families/magi2` conversion built:

    "models": {"magi2-preview": {"adapter": "magi2", "dir": "~/.shutter/models/MAGI-2-preview-Shuttrr"}}

The folder holds transformer/ (40 layer files, experts in NVFP4, ~67 GB), text_encoder/ (Qwen3.5-27B text part, 62
layers bf16, ~52 GB), vae/ (Wan2.2) and audio_vae/ (Stable Audio Open decoder).

Request fields: prompt, negative_prompt (default: Sand AI's), width / height (multiples of 16), steps, seed.
Clips are always 10 seconds (the only length the model supports): 125 frames at 12.5 fps plus a 44.1 kHz stereo track.
Params:

  video_guidance   CFG for the picture (default 5.0)
  audio_guidance   CFG for the sound (default 7.0)
  shift            flow shift (default 7.0)
  residency        "stream" (default: one layer in memory, the rest read from the SSD) | "resident" (all 40 layers,
                   ~67 GB) | an integer number of layers to keep resident
  chunk            tokens per chunk for the token-wise work (default 8192; lower = less memory, slightly slower)

Memory: streamed, a request needs two 1.8 GB layer slots plus the activations of one layer (a few GB at 448x256,
~16 GB at 896x512). Speed is set by the MoE and attention work, ~2 forward passes per step.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.types import GB, Job, JobRequest, MemoryEstimate

DEFAULT_SIZE = (448, 256)  # height, width (portrait, the model's own 896x512 shape at half size)
DEFAULT_STEPS = 40
LAYER_SLOT = 1_920_000_000
TEXT_SLOT = 900_000_000


def tokens_for(h: int, w: int) -> int:
    return 32 * (h // 16) * (w // 16) + 250 + 400


def seconds_per_step(h: int, w: int) -> float:
    """Two forward passes per step, fitted on an M5 Max (attention ~ tokens^2, the rest ~ tokens); scaled for other
    chips later from measurements."""
    t = tokens_for(h, w)
    attn = 40 * 1.0 * (t / 57900) ** 2
    rest = 40 * 1.3 * (t / 57900)
    io = 67 / 12.0
    return round(2 * (attn + rest) + io * 0, 1)


def activation_bytes(tokens: int, chunk: int = 8192) -> int:
    """One layer's working memory for two sequences (cond + uncond), fitted to measurements on the Mac Studio:
    residual streams (2 x tokens x 12288 bf16), q/k/v + attention out of one sequence, MoE chunk intermediates."""
    streams = 2 * tokens * 12288 * 2 * 2      # old + new streams of both sequences
    qkv = tokens * 3072 * 2 * 5
    c = min(tokens, chunk)
    moe = c * 72 * 1280 * 2 * 3 + c * 72 * 256 * 2 * 3
    return int(streams + qkv + moe + 1.5 * GB)


class Magi2Adapter(Adapter):
    family = "magi2"
    kind = "video"

    def _opt(self, key: str, default=None):
        return self.options.get(key, default)

    def problems(self) -> list[str]:
        out = []
        for sub in ("transformer", "text_encoder", "vae", "audio_vae"):
            if not (self.model_dir / sub).is_dir():
                out.append(f"no {sub}/ folder")
        if not (self.model_dir / "shuttrr.json").exists():
            out.append("no shuttrr.json")
        return out

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a MAGI-2 build: " + ", ".join(p) + ".") if p else (True, "")

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="MAGI-2 preview (Beta)", variant="magi2-preview", task="t2v", audio=True, seconds=10,
                 fps=12.5, licence="Apache-2.0 (Sand AI)")
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest):
        from shutter.families.magi2.pipeline import Settings
        p = request.params or {}
        dh, dw = self._opt("default_size", None) or DEFAULT_SIZE
        h = int(request.height or p.get("height") or dh)
        w = int(request.width or p.get("width") or dw)
        if h % 16 or w % 16 or min(h, w) < 128 or max(h, w) > 1088:
            raise ValueError("width and height must be multiples of 16 between 128 and 1088")
        steps = int(request.steps or p.get("steps") or self._opt("default_steps", DEFAULT_STEPS))
        if not 1 <= steps <= 200:
            raise ValueError("steps must be between 1 and 200")
        s = Settings(prompt=request.prompt or "", width=w, height=h, steps=steps, seed=int(request.seed or 0),
                     negative_prompt=(request.negative_prompt or None))
        s.video_guidance = float(p.get("video_guidance", request.guidance or 5.0))
        s.audio_guidance = float(p.get("audio_guidance", 7.0))
        s.shift = float(p.get("shift", 7.0))
        s.chunk = int(p.get("chunk", self._opt("chunk", 8192)))
        res = p.get("residency", self._opt("residency", "stream"))
        s.resident_layers = 40 if res == "resident" else (int(res) if str(res).isdigit() else 0)
        if request.duration_s and abs(float(request.duration_s) - 10.0) > 0.01:
            s.notes.append("MAGI-2 preview always makes 10 second clips")
        return s

    # ---- memory
    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        tokens = tokens_for(s.height, s.width)
        layers = 40 * LAYER_SLOT if s.resident_layers >= 40 else (s.resident_layers + 2) * LAYER_SLOT
        denoise = layers + activation_bytes(tokens, s.chunk) + 300_000_000
        text = 2 * TEXT_SLOT + 1 * GB
        decode = int(3.5 * GB + (s.height * s.width / (896 * 512)) * 4 * GB)
        peak = max(denoise, text, decode)
        return MemoryEstimate(peak=int(peak), steady=int(peak), disk_scratch=int(0.5 * GB),
                              note=f"magi2: {tokens} tokens, layers in memory {layers / GB:.1f} GB")

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.families.magi2.pipeline import Magi2Pipeline
        req = job.request
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out = Path(req.output) if req.output else work / f"{job.id}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        s.output = str(out)
        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(float(self._opt("cache_limit_gb", 2.0)) * GB))
        logs: list[str] = []
        pipe = Magi2Pipeline(self.model_dir, report=ctx.report, check=ctx.check_cancelled, log=logs.append)
        t0 = time.time()
        res = pipe.run(s)
        ctx.report(1.0, "done")
        peak = max(res["peaks_gb"].values()) if res["peaks_gb"] else 0
        return {"output": res["output"], "kind": "video", "width": s.width, "height": s.height, "frames": res["frames"],
                "fps": s.fps, "seconds": round(time.time() - t0, 1), "steps": s.steps, "audio": True,
                "timings": res["timings"], "stage_peaks_gb": res["peaks_gb"], "peak_memory_bytes": int(peak * GB),
                "peak_bytes": int(peak * GB), "variant": "magi2-preview", "log": logs[-5:],
                "notes": s.notes}
