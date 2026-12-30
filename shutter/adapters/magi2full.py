"""Full MAGI-2 (Sand AI 482B MoE, 40 layers, 256 experts top-8) on MLX with SSD expert streaming.

Configure the folder holding AbusedCookies/MAGI-2-MLX-mxfp4 at its root (``manifest.json``,
``adapters.safetensors``, ``layer_XX_dense.safetensors``, ``layer_XX_experts.safetensors``,
``audio_latent_stats.safetensors``) with the companions under ``companions/`` (``text_encoder/``
Qwen3.5-27B 4-bit, ``turbo_vae/``, ``vae/Wan2.2_VAE.pth``, ``ear_vae/``, ``upstream/`` SandAI-org
MAGI-2 reference code, ``loras/``):

    "models": {"magi2-mxfp4": {"adapter": "magi2full", "dir": "~/.shutter/models/MAGI-2-MLX-mxfp4"}}

Request fields: prompt, width / height (multiples of 16, 128..1472), duration_s or frames (defaults to
5 s, which the 4-frame latent grid turns into 65 frames at 12.5 fps), fps (12.5 or 25), steps (default
16), seed, inputs["image"] (or "first_frame") for image-to-video, and inputs `ref_image_N` /
`ref_video_N` / `ref_audio_N` (or params `references`) for reference conditioning.

Params (all optional):

  resolution, aspect_ratio   engine SIZES keys ("360p"/"540p"/"720p" x "16:9"/"9:16"/"4:3"/"3:4"/"1:1"/"21:9");
                             ignored when width and height are given. Default 360p 16:9 = 640x352.
  resident_layers            MoE layers pinned in RAM (0..36). Default by machine memory: 0 on 64 GB,
                             4 on 96-191 GB, 8 above; "stream" = 0, "resident" = 36.
  dense_bits                 4, 8 (default) or 16: in-memory quantization of the dense linears before
                             the DiT loads; 8 shrinks the resident dense weights from ~37 GB to ~20 GB.
  moe_token_chunk, mhc_token_chunk   token chunks bounding activations (default 4096/4096 on 64 GB,
                             8192/8192 on 96-191 GB, 16384/8192 above).
  decoder                    "turbo" (default, TurboVAED) or "wan" (Wan2.2 VAE decoder).
  use_nocache_io             false (default) / allow_os_cache: true: read expert shards through the OS page
                             cache (measured 4.1-4.5 GB/s on 64 GB vs 1.5-2.0 GB/s with F_NOCACHE, bit-identical
                             frames); pass use_nocache_io: true (or allow_os_cache: false) for F_NOCACHE direct reads.
  lora, lora_strength        LoRA safetensors path (or "auto" = first file in companions/loras/; bare
                             names are looked up there), merged into the dense weights before
                             quantization. Strength default 1.0. DMD2 6-step LoRAs set steps=6.
  seconds                    clip length in seconds (alias for duration_s).

No CFG: negative_prompt and guidance are not used (noted in the result). The pipeline keeps the
engine's memory phasing: Qwen3.5-27B text encoder load -> encode -> free; DiT dense + streamed experts
-> free; TurboVAED/Wan video decode + EAR-VAE audio decode -> MP4 (H.264 + 44.1 kHz stereo AAC).
Configurations whose estimated peak exceeds what this Mac can give (with 4 GB left for apps) are
rejected with advice before loading anything.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.families.magi2full import (
    ASPECT_RATIOS,
    CHUNK_MAX,
    CHUNK_MIN,
    DEFAULT_FPS,
    DEFAULT_HEIGHT,
    DEFAULT_SECONDS,
    DEFAULT_SEED,
    DEFAULT_STEPS,
    DEFAULT_WIDTH,
    EXPERT_LAYERS,
    FPS_CHOICES,
    GB,
    MAX_SIDE,
    MAX_SECONDS,
    MAX_STEPS,
    MIN_MEMORY_GB,
    MIN_SECONDS,
    MIN_SIDE,
    RESOLUTIONS,
    SIZE_MULTIPLE,
    SIZES,
    chunk_defaults,
    default_dense_bits,
    default_resident_layers,
    estimate_breakdown,
    lora_info,
    missing_parts,
    output_frames,
    resolve_paths,
    safe_budget_bytes,
)
from shutter.types import Job, JobRequest, MemoryEstimate


def _truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def machine_memory() -> int:
    """This Mac's total memory in bytes (0 when it cannot be read). A function so tests can stand in another Mac."""
    try:
        from shutter.core.catalog import total_memory
        return int(total_memory())
    except Exception:
        return 0


def resolve_lora_path(model_dir: str | Path, value: str) -> str:
    """Resolve a LoRA path or bare name (companions/loras/) and fail with a clear message when missing."""
    d = Path(model_dir).expanduser()
    raw = str(value).strip()
    if raw.lower() in ("auto", "dmd2"):
        loras = Path(resolve_paths(d)["loras_dir"] or (d / "companions" / "loras"))
        files = sorted(loras.glob("*.safetensors")) if loras.is_dir() else []
        if not files:
            raise ValueError(f"LoRA file not found: no *.safetensors in {loras}")
        return str(files[0].resolve())
    p = Path(raw).expanduser()
    if p.is_absolute():
        cands = [p]
    else:
        loras = Path(resolve_paths(d)["loras_dir"] or (d / "companions" / "loras"))
        cands = [loras / raw, d / raw, d / "companions" / raw]
    for c in cands:
        if c.is_file():
            return str(c.resolve())
    raise ValueError(f"LoRA file not found: {value} (looked in {', '.join(str(c) for c in cands)})")


class Magi2FullAdapter(Adapter):
    family = "magi2full"
    kind = "video"
    task = "t2av"
    has_audio = True       # every clip carries a 44.1 kHz stereo track (registry list: "audio")
    extension = "mp4"

    def _opt(self, key: str, default=None):
        return self.options.get(key, default)

    def variant(self) -> str:
        return "magi2-mxfp4"

    def problems(self) -> list[str]:
        return missing_parts(self.model_dir)

    def can_load(self) -> tuple[bool, str]:
        p = self.problems()
        return (False, "This folder is not a full MAGI-2 build: " + ", ".join(p) + ".") if p else (True, "")

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(label="MAGI-2 (full)", variant=self.variant(), task="t2av", fps=DEFAULT_FPS,
                 seconds=DEFAULT_SECONDS, audio=True, kind="video",
                 licence="MAGI Model Community License v1.0")
        return d

    # ---- request -> settings
    def settings_for(self, request: JobRequest):
        from shutter.families.magi2full.pipeline import Settings

        p = request.params or {}
        ins = request.inputs or {}
        total = machine_memory()
        notes: list[str] = []

        # size: explicit width/height win; else resolution/aspect_ratio keys; else default_size option / 360p 16:9
        w_req = request.width if request.width is not None else p.get("width")
        h_req = request.height if request.height is not None else p.get("height")
        if (w_req is None) != (h_req is None):
            raise ValueError("give width and height together")
        res = p.get("resolution")
        asp = p.get("aspect_ratio")
        if w_req is not None and h_req is not None:
            w, h = int(w_req), int(h_req)
            if res is not None or asp is not None:
                notes.append(f"resolution/aspect_ratio not used: explicit size {w}x{h} given")
        elif res is not None or asp is not None or not self._opt("default_size"):
            r = str(res or "360p")
            a = str(asp or "16:9")
            if r not in SIZES:
                raise ValueError(f"resolution must be one of {', '.join(RESOLUTIONS)} (got {r!r})")
            if a not in ASPECT_RATIOS:
                raise ValueError(f"aspect_ratio must be one of {', '.join(ASPECT_RATIOS)} (got {a!r})")
            w, h = SIZES[r][a]
        else:
            dh, dw = self._opt("default_size")
            w, h = int(dw), int(dh)
        if w % SIZE_MULTIPLE or h % SIZE_MULTIPLE or min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE:
            raise ValueError(f"width and height must be multiples of {SIZE_MULTIPLE} between {MIN_SIDE} and "
                             f"{MAX_SIDE} (got {w}x{h})")

        # fps / length
        fps_raw = request.fps if request.fps is not None else p.get("fps", self._opt("default_fps", DEFAULT_FPS))
        fps = float(fps_raw)
        if not any(abs(fps - c) < 1e-6 for c in FPS_CHOICES):
            raise ValueError(f"fps must be 12.5 or 25 (got {fps:g})")
        fps = 12.5 if abs(fps - 12.5) < 1e-6 else 25.0

        if p.get("seconds") is not None:
            seconds = float(p["seconds"])
        elif request.duration_s is not None:
            seconds = float(request.duration_s)
        elif request.frames is not None or p.get("frames") is not None:
            frames_req = int(request.frames if request.frames is not None else p["frames"])
            if frames_req <= 0:
                raise ValueError("frames must be positive")
            seconds = frames_req / fps
        elif self._opt("default_frames"):
            seconds = float(self._opt("default_frames")) / fps
        elif self._opt("default_seconds") is not None:
            seconds = float(self._opt("default_seconds"))
        else:
            seconds = DEFAULT_SECONDS
        if not math.isfinite(seconds) or not MIN_SECONDS <= seconds <= MAX_SECONDS:
            raise ValueError(f"seconds must be between {MIN_SECONDS:g} and {MAX_SECONDS:g} (got {seconds:g})")
        frames_out = output_frames(seconds, fps)
        if request.frames is not None and int(request.frames) != frames_out:
            notes.append(f"frames snapped from {int(request.frames)} to {frames_out} "
                         f"(MAGI-2's 4-frame latent grid at {fps:g} fps)")

        # steps / seed
        if request.steps is not None:
            steps = int(request.steps)
        elif p.get("steps") is not None:
            steps = int(p["steps"])
        else:
            steps = int(self._opt("default_steps", DEFAULT_STEPS))
        if not 1 <= steps <= MAX_STEPS:
            raise ValueError(f"steps must be between 1 and {MAX_STEPS} (got {steps})")
        seed = int(request.seed if request.seed is not None else p.get("seed", self._opt("default_seed", DEFAULT_SEED)))

        # residency / precision / chunks
        raw_res = p.get("resident_layers", p.get("residency"))
        if raw_res is None:
            raw_res = self._opt("default_resident_layers")
        if raw_res is None:
            resident = default_resident_layers(total)
        elif isinstance(raw_res, str):
            sr = raw_res.strip().lower()
            if sr in ("resident", "all"):
                resident = EXPERT_LAYERS
            elif sr in ("stream", "streaming", "none"):
                resident = 0
            elif sr.isdigit():
                resident = int(sr)
            else:
                raise ValueError("resident_layers must be 0..36 ('stream'/'resident' also accepted)")
        else:
            resident = int(raw_res)
        if not 0 <= resident <= EXPERT_LAYERS:
            raise ValueError(f"resident_layers must be between 0 and {EXPERT_LAYERS} (got {resident})")

        bits = int(p.get("dense_bits", self._opt("default_dense_bits", default_dense_bits())))
        if bits not in (4, 8, 16):
            raise ValueError(f"dense_bits must be 4, 8 or 16 (got {bits})")

        moe_def, mhc_def = chunk_defaults(total)
        moe_chunk = int(p.get("moe_token_chunk", self._opt("default_moe_token_chunk", moe_def)))
        mhc_chunk = int(p.get("mhc_token_chunk", self._opt("default_mhc_token_chunk", mhc_def)))
        for name, val in (("moe_token_chunk", moe_chunk), ("mhc_token_chunk", mhc_chunk)):
            if not CHUNK_MIN <= val <= CHUNK_MAX:
                raise ValueError(f"{name} must be between {CHUNK_MIN} and {CHUNK_MAX} (got {val})")

        decoder = str(p.get("decoder", p.get("video_decoder", self._opt("default_decoder", "turbo")))).lower()
        if decoder not in ("turbo", "wan"):
            raise ValueError(f"decoder must be 'turbo' or 'wan' (got {decoder!r})")

        if "use_nocache_io" in p:
            use_nocache = _truthy(p["use_nocache_io"])
        elif "allow_os_cache" in p:
            use_nocache = not _truthy(p["allow_os_cache"])
        elif "use_nocache_io" in self.options:
            use_nocache = _truthy(self.options["use_nocache_io"])
        elif "allow_os_cache" in self.options:
            use_nocache = not _truthy(self.options["allow_os_cache"])
        else:
            # Measured on the 64 GB Mac Studio: OS page cache reads 4.1-4.5 GB/s vs 1.5-2.0 GB/s with F_NOCACHE
            # and produces bit-identical frames (framemd5), with lower swap peak on the 5 s dense-8 path.
            use_nocache = False

        # LoRA
        lora_raw = p.get("lora", p.get("lora_path", self._opt("default_lora")))
        strength = float(p.get("lora_strength", self._opt("default_lora_strength", 1.0)))
        lora_path: Optional[str] = None
        if lora_raw in (None, "", False):
            if p.get("lora_strength") is not None:
                raise ValueError("lora_strength needs lora (a LoRA path, or 'auto' for companions/loras/)")
        else:
            lora_path = resolve_lora_path(self.model_dir, str(lora_raw))
            if not math.isfinite(strength) or not -5.0 <= strength <= 5.0:
                raise ValueError("lora_strength must be between -5 and 5")
            try:
                info = lora_info(lora_path)
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"LoRA file is not readable safetensors: {lora_path} ({e})") from None
            if not info["pairs"]:
                raise ValueError(f"LoRA file has no .lora_A/.lora_B pairs: {lora_path}")
            notes.append(f"LoRA {Path(lora_path).name} (strength {strength:g}, {info['pairs']} pairs"
                         + (", per-modality tensors" if info["grouped_tensors"] else "") + ")")

        # first frame (i2v)
        image = ins.get("image") or ins.get("first_frame") or p.get("first_frame")
        if image:
            ip = Path(str(image)).expanduser()
            if not ip.is_file():
                raise ValueError(f"first-frame picture not found: {image}")
            image = str(ip.resolve())

        # reference groups (upstream format dicts or Shuttrr {kind, path} items / ref_* inputs)
        refs: list[dict[str, Any]] = []
        listed = p.get("references", p.get("reference_groups"))
        if listed:
            if not isinstance(listed, list):
                raise ValueError("references must be a list of {kind, path} or upstream reference groups")
            for i, item in enumerate(listed):
                if not isinstance(item, dict):
                    raise ValueError(f"reference {i + 1} must be an object with kind and path")
                if any(str(k).endswith("_path") for k in item):
                    group = dict(item)
                    paths = [(k, v) for k, v in item.items() if str(k).endswith("_path") and v]
                else:
                    kind = str(item.get("kind") or item.get("type") or "").lower()
                    kind = {"picture": "image"}.get(kind, kind)
                    if kind not in ("image", "video", "audio"):
                        raise ValueError(f"reference {i + 1}: kind must be image, video or audio (got {kind!r})")
                    if not item.get("path"):
                        raise ValueError(f"reference {i + 1}: path is required")
                    group = {f"{kind}_path": str(item["path"])}
                    paths = [(f"{kind}_path", str(item["path"]))]
                if not paths:
                    raise ValueError(f"reference {i + 1} has no media path")
                for k, v in paths:
                    vp = Path(str(v)).expanduser()
                    if not vp.is_file():
                        raise ValueError(f"reference file not found: {v}")
                    group[k] = str(vp.resolve())
                refs.append(group)
        else:
            for key, value in ins.items():
                k = str(key)
                if k in ("ref_image", "ref_picture") or k.startswith(("ref_image_", "ref_picture_")):
                    kind = "image"
                elif k == "ref_video" or k.startswith("ref_video_"):
                    kind = "video"
                elif k == "ref_audio" or k.startswith("ref_audio_"):
                    kind = "audio"
                else:
                    continue
                if value:
                    vp = Path(str(value)).expanduser()
                    if not vp.is_file():
                        raise ValueError(f"reference file not found: {value}")
                    refs.append({f"{kind}_path": str(vp.resolve())})

        neg = request.negative_prompt or p.get("negative_prompt") or ""
        if str(neg).strip():
            notes.append("negative prompt not used: full MAGI-2 runs without guidance (no CFG)")
        guidance = request.guidance if request.guidance is not None else p.get("guidance")
        if guidance is not None and float(guidance) > 1.0:
            notes.append("guidance setting not used: full MAGI-2 runs without guidance (no CFG)")

        s = Settings(
            prompt=request.prompt or "",
            width=w, height=h, seconds=seconds, fps=fps, steps=steps, seed=seed,
            image=image, reference_groups=refs, resident_layers=resident, dense_bits=bits,
            moe_token_chunk=moe_chunk, mhc_token_chunk=mhc_chunk, decoder=decoder,
            use_nocache_io=use_nocache, lora_path=lora_path, lora_strength=strength,
            negative_prompt=str(neg) or None, notes=notes,
        )
        self._validate_fit(s, total)
        return s

    def _breakdown(self, s, resident_layers: Optional[int] = None) -> dict[str, int]:
        return estimate_breakdown(
            s.width, s.height, s.seconds, s.fps, steps=s.steps,
            resident_layers=s.resident_layers if resident_layers is None else resident_layers,
            dense_bits=s.dense_bits, moe_token_chunk=s.moe_token_chunk, mhc_token_chunk=s.mhc_token_chunk,
            has_media=bool(s.image or s.reference_groups),
        )

    def _validate_fit(self, s, total: int) -> None:
        """Reject configurations that cannot fit this Mac's memory, with concrete advice (ValueError)."""
        if not total:
            return
        if total < MIN_MEMORY_GB * GB:
            raise ValueError(f"MAGI-2 (full) needs a Mac with {MIN_MEMORY_GB} GB or more of unified memory; "
                             f"this Mac reports {total / GB:.0f} GB.")
        br = self._breakdown(s)
        peak = br["peak_bytes"]
        budget = safe_budget_bytes(total)
        if peak <= budget:
            return
        advice: list[str] = []
        if s.resident_layers > 0:
            best = None
            for r in range(s.resident_layers - 1, -1, -1):
                if self._breakdown(s, r)["peak_bytes"] <= budget:
                    best = r
                    break
            if best is not None:
                advice.append(f"lower resident_layers from {s.resident_layers} to {best}")
            else:
                advice.append(f"lower resident_layers from {s.resident_layers} to 0")
        if s.dense_bits == 16:
            advice.append("use dense_bits=8 (dense weights in RAM shrink from ~37 GB to ~20 GB)")
        elif s.dense_bits == 8:
            # is 4-bit dense enough to fit this request?
            trial = estimate_breakdown(
                s.width, s.height, s.seconds, s.fps, steps=s.steps, resident_layers=s.resident_layers,
                dense_bits=4, moe_token_chunk=s.moe_token_chunk, mhc_token_chunk=s.mhc_token_chunk,
                has_media=bool(s.image or s.reference_groups))
            if trial["peak_bytes"] <= budget:
                advice.append("try dense_bits=4 (resident dense weights ~11 GB instead of ~20 GB)")
        if s.moe_token_chunk > 4096 or s.mhc_token_chunk > 4096:
            advice.append("use smaller chunks (moe_token_chunk/mhc_token_chunk 4096)")
        advice.append("or use a smaller size or shorter clip")
        raise ValueError(
            f"this MAGI-2 request needs about {peak / GB:.1f} GB (estimated: "
            f"{br['denoise_bytes'] / GB:.1f} GB denoise peak at {br['tokens']} tokens, {br['frames']} frames), "
            f"more than the ~{budget / GB:.1f} GB safe on this {total / GB:.0f} GB Mac: " + "; ".join(advice) + "."
        )

    # ---- memory
    def estimate(self, request: JobRequest) -> MemoryEstimate:
        s = self.settings_for(request)
        br = self._breakdown(s)
        peak = int(br["peak_bytes"])
        streamed = EXPERT_LAYERS - int(s.resident_layers)
        note = (f"magi2full: {br['tokens']} tokens, {br['frames']} frames, {streamed} streamed MoE layers "
                f"({s.resident_layers} pinned), dense {s.dense_bits}-bit ~{br['dense_bytes'] / GB:.1f} GB, "
                f"stream slots {br['stream_bytes'] / GB:.1f} GB, chunks {s.moe_token_chunk}/{s.mhc_token_chunk}, "
                f"peak ~{peak / GB:.1f} GB (estimated)")
        return MemoryEstimate(peak=peak, steady=peak, disk_scratch=int(1.0 * GB), note=note)

    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        import mlx.core as mx

        from shutter.families.magi2full.pipeline import Magi2FullPipeline

        req = job.request
        problems = self.problems()
        if problems:
            raise FileNotFoundError("full MAGI-2 is not complete: " + ", ".join(problems))
        s = self.settings_for(req)
        work = Path(ctx.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        out = Path(req.output) if req.output else work / f"{job.id}.mp4"
        if out.suffix.lower() != ".mp4":
            out = out.with_suffix(".mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        cache_gb = float(self._opt("cache_limit_gb", 2.0) or 0.0)
        if cache_gb > 0 and hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(int(cache_gb * GB))
        try:
            ctx.on_step({"rung": "resident" if s.resident_layers >= EXPERT_LAYERS else "streamed",
                         "residency": "resident" if s.resident_layers >= EXPERT_LAYERS else "streamed"})
        except Exception:  # noqa: BLE001
            pass
        ctx.report(0.0, "preparing")
        logs: list[str] = []
        pipe = Magi2FullPipeline(self.model_dir, report=ctx.report, check_cancelled=ctx.check_cancelled,
                                 memory_sample=ctx.memory_sample, logs=logs)
        t0 = time.time()
        res = pipe.generate(s, out)
        ctx.report(1.0, "done")
        est = self.estimate(req)
        mlx_peak = int(res.get("mlx_peak_bytes") or 0)
        return {
            "output": res["output"], "outputs": [res["output"]], "kind": "video", "audio": True,
            "width": s.width, "height": s.height, "frames": res["frames"], "fps": s.fps,
            "seconds": round(time.time() - t0, 1), "steps": s.steps, "seed": s.seed,
            "tokens": res["tokens"], "grid": res["grid"], "audio_latents": res["audio_latents"],
            "timings": res["timings"], "step_seconds": res["step_seconds"],
            "load_s": res["load_s"], "denoise_s": res["denoise_s"], "stream": res["stream"],
            "peak_memory_bytes": mlx_peak, "mlx_peak_bytes": mlx_peak, "peak_bytes": int(est.peak),
            "estimate_peak_bytes": int(est.peak),
            "process_used_delta_bytes": res["process_used_delta_bytes"],
            "resident_layers": s.resident_layers, "dense_bits": s.dense_bits, "decoder": s.decoder,
            "moe_token_chunk": s.moe_token_chunk, "mhc_token_chunk": s.mhc_token_chunk,
            "use_nocache_io": s.use_nocache_io,
            "lora": s.lora_path, "lora_strength": s.lora_strength if s.lora_path else None,
            "image": s.image, "variant": self.variant(), "log": logs[-20:], "notes": s.notes,
        }
