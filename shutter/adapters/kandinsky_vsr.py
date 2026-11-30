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

The clip is cut to 1 + 4k frames (the K-VAE's stride) and the size padded to a multiple of 16 (cropped back after).
Up to 361 frames (15 s at 24 fps); the model was trained on 5 s clips. The source's audio is copied over.

Memory: the four models run one after another (shutter/families/kandinsky_vsr/run.py), so the peak is the largest
of them plus its working memory, never their sum. Every memory step gives the same clip; there is no warm model to
keep (each stage frees its model).

Output: an H.264 mp4 (crf 14, yuv420p).

Licence: MIT (kandinskylab). Weights are downloaded, never shipped.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.types import GB, Job, JobRequest, MemoryEstimate

SCALES = (2, 2.25, 4)
MAX_FRAMES = 361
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
        return {"scale": scale, "attention": "nabla_flash" if att == "nabla" else "dense", "overlap": ov,
                "tiles_batch": tb, "encode_chunk": ec, "decode_chunk": dc, "decode": dm, "piece_area": pa,
                "seed": int(p.get("seed", request.seed or 0))}

    # ---- memory
    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        c = self.clip_facts(request)
        F = min(MAX_FRAMES, 1 + 4 * ((int(c.get("frames") or 121) - 1) // 4))
        tl = 1 + (F - 1) // 4
        tile_px = 512 * 768
        tokens = tl * tile_px // 256
        # stage peaks measured on the M5 Max (MLX peak, REPORT.md): 25 frames encode 3.6 / upscale 4.8 / denoise 4.3 /
        # decode 8.2 GB; 121 frames 4.2 / 8.9 / 6.3 / 8.3 GB (one 768x512 tile at a time, decode chunk 1)
        area = (c["height"] * c["width"]) / tile_px
        denoise = SIZES["transformer"] + 0.1 * GB * tl * s["tiles_batch"]
        up = SIZES["upscaler4"] if s["scale"] == 4 else SIZES["upscaler2"]
        upscale = up + (2.0 + 0.18 * tl) * GB * (1.6 if s["scale"] == 4 else 1.0)
        decode = SIZES["vae_decoder"] + 5.3 * GB * s["decode_chunk"] ** 0.6
        encode = SIZES["vae_encoder"] + (3.0 + 0.03 * tl) * GB * max(1.0, area)
        worst = max(denoise, upscale, decode, encode)
        peak = int(BASE + worst)
        return MemoryEstimate(peak=peak, steady=0, disk_scratch=int(F * c["height"] * c["width"] * s["scale"] ** 2 * 12),
                              note=f"kandinsky-vsr: {F} frames, worst stage ~{worst / GB:.1f} GB "
                                   f"(encode {encode / GB:.1f}, upscale {upscale / GB:.1f}, denoise "
                                   f"{denoise / GB:.1f}, decode {decode / GB:.1f})")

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
            attention=s["attention"], encode_chunk=s["encode_chunk"], decode_chunk=s["decode_chunk"],
            report=ctx.report, check=ctx.check_cancelled, stages=st, canvas_dir=work, decode_mode=s["decode"],
            piece_area=s["piece_area"])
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
                "stages": st.records, "identical": True, "decode": s["decode"], "notes": notes, "variant": "kandinsky-6.0-vsr-2.0"}
