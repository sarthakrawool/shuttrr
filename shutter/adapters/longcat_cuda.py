"""LongCat-Video-Avatar 1.6 single-person CUDA adapter (image + audio + prompt -> 25 fps video).

This adapter runs the official Meituan LongCat-Video Python/CUDA pipeline in an isolated child process
(the sibling ``longcat_cuda_runner.py``) against a locally provisioned PyTorch checkpoint:

  - upstream code: meituan-longcat/LongCat-Video @ commit 58eb336edc5c8c63389838727e40b8c18434e54e
    (``options.upstream_dir`` or ``options.code_dir``);
  - Avatar 1.6 checkpoint: meituan-longcat/LongCat-Video-Avatar-1.6 @ acfc628244201fc53fb6fe8a8903c5bac9bdf68f
    (the model directory passed to the registry);
  - base LongCat-Video components (tokenizer, text_encoder, VAE): meituan-longcat/LongCat-Video @
    03b55529b1d1d4045f5fbe14d65c8c6e8116b278 in ``options.base_dir`` (default ``<model_dir>/../LongCat-Video``).

Only the Python standard library is imported at module import time and MLX is never imported. Nothing is
downloaded or loaded by ``estimate`` / ``plan``; ``run`` does static file preflight, writes one JSON job
description into a unique workspace and starts the runner with an argv list (``shell=False``, no shell
interpolation), directly or behind an optional argv prefix such as ``["wsl.exe", "-d", "Ubuntu", "--"]``.

Only a single-GPU topology is supported: the adapter pins ``RANK=0``, ``LOCAL_RANK=0``, ``WORLD_SIZE=1``,
one ``CUDA_VISIBLE_DEVICES`` device id and a fresh loopback ``MASTER_PORT``. ``stage_1="at2v"``, MLX
checkpoints and MLX/reels request options are rejected explicitly.

The runner speaks JSON lines on stdout (progress / result / error). On cancel only this job's own child
process is asked to stop (SIGTERM, then SIGKILL after ``CANCEL_GRACE_S``), no other process is ever
signalled, and the exact partial output ``<output stem>.partial.mp4`` is removed.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from shutter.adapters.base import Adapter, RunContext
from shutter.types import GB, Cancelled, Job, JobRequest, MemoryEstimate, Shot

__all__ = [
    "LongCatAvatarCudaAdapter", "RenderConfig", "resolve_render", "estimate_memory",
    "segment_count_for_duration", "duration_to_segments", "continuation_steps",
    "partial_output_path", "probe_duration", "probe_image_size", "preflight_checkpoint",
    "UPSTREAM_REPO", "UPSTREAM_REVISION", "CHECKPOINT_REPO", "CHECKPOINT_REVISION",
    "BASE_REPO", "BASE_REVISION", "DEFAULT_NEGATIVE_PROMPT",
]

# Pinned upstream source and Hugging Face revisions (see docs/AVATAR-WSL-SMOKE.md).
UPSTREAM_REPO = "meituan-longcat/LongCat-Video"
UPSTREAM_REVISION = "58eb336edc5c8c63389838727e40b8c18434e54e"
CHECKPOINT_REPO = "meituan-longcat/LongCat-Video-Avatar-1.6"
CHECKPOINT_REVISION = "acfc628244201fc53fb6fe8a8903c5bac9bdf68f"
BASE_REPO = "meituan-longcat/LongCat-Video"
BASE_REVISION = "03b55529b1d1d4045f5fbe14d65c8c6e8116b278"

FPS = 25
SEG_FRAMES = 93
COND_FRAMES = 13
STRIDE = SEG_FRAMES - COND_FRAMES        # 80 new frames per continuation segment
MAX_SEGMENTS = 16
SEED_SEGMENT_STRIDE = 7919
CLASS_720_PIXELS = 600_000
RESOLUTIONS = ("480p", "720p")
# Output dims follow the upstream image-aspect bucket; these are the canonical bucket sizes
# (ASPECT_RATIO_627 for 480p, ASPECT_RATIO_960 for 720p) used only for disk estimates.
BUCKET_HW = {"480p": (480, 832), "720p": (768, 1280)}
CANCEL_GRACE_S = 5.0                     # module global so tests can shorten it
POLL_S = 0.1
MAX_STDERR_TAIL = 4000

DEFAULT_NEGATIVE_PROMPT = (
    "Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused "
    "fingers, still picture, messy background, three legs, many people in the background, walking backwards"
)

# Params the engine injects on every submit; accepted and ignored by this adapter.
ENGINE_PARAMS = frozenset({"mode", "efficiency", "lease_s", "_action"})
# Adapter params (canonical names; request core fields may be mirrored into params by Adapter.prepare).
ADAPTER_PARAMS = frozenset({
    "negative_prompt", "frames", "fps", "steps", "guidance", "size", "duration_s",
    "model_type", "stage_1", "resolution", "use_distill", "mix_steps", "mix_alpha",
    "lora_path", "lora_multiplier", "use_int8", "use_fp8", "compile_dit", "compile_vae",
    "ref_img_index", "mask_frame_range", "audio_stride", "save_fps",
    "text_guidance_scale", "audio_guidance_scale", "num_segments", "seed",
})
# Options that belong to the MLX adapter / reels add-on; surface them as unsupported explicitly.
MLX_REELS_PARAMS = frozenset({
    "framing", "crop_box", "room_lock", "person_box", "upscale_to", "zoom_cancel", "vae_tile",
    "low_memory", "lora_swap", "vae_bf16", "first_kv", "edit_size", "personbox", "cache_dir",
    "weights_dir", "sdpa_heads", "block_split", "ffn_chunks", "seg_frames", "keep_warm",
    "memory_limit_gb", "cache_limit_gb", "rung", "stream_window",
})

ALLOWED_OPTIONS = frozenset({
    "upstream_dir", "code_dir", "base_dir", "python", "launcher", "runner",
    "cuda_visible_devices", "gpu", "env",
})

# Essential upstream files the runner imports from --upstream_dir.
UPSTREAM_REQUIRED = (
    "longcat_video/pipeline_longcat_video_avatar.py",
    "longcat_video/modules/avatar/longcat_video_dit_avatar.py",
    "longcat_video/modules/quantization.py",
    "longcat_video/modules/autoencoder_kl_wan.py",
    "longcat_video/modules/scheduling_flow_match_euler_discrete.py",
    "longcat_video/context_parallel/context_parallel_util.py",
    "longcat_video/audio_process/__init__.py",
    "longcat_video/audio_process/torch_utils.py",
    "longcat_video/audio_process/vocal_separator.py",
)

# Memory estimate inputs (GiB, conservative; labelled estimated, never measured on this host).
DIT_BF16_GB = 31.7
DIT_INT8_GB = 15.9
TEXT_ENCODER_GB = 22.7
WHISPER_GB = 3.1
VAE_GB = 0.51
LORA_STEADY_GB = 5.0          # loraA + loraB resident in mixed-distill mode
MERGE_TRANSIENT_GB = 2.6      # static merge extra during load
OVERHEAD_GB = 3.0             # Python, CUDA context, ffmpeg/onnxruntime buffers
ACTIVATIONS_GB = {"480p": 4.0, "720p": 10.0}
CFG_ACTIVATION_FACTOR = 1.8   # non-distilled CFG doubles the batch each denoise step


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off"):
            return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def _as_int(value: Any, name: str, *, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        n = value
    elif isinstance(value, float) and value.is_integer():
        n = int(value)
    elif isinstance(value, str) and re.fullmatch(r"\s*[+-]?\d+\s*", value):
        n = int(value)
    else:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if lo is not None and n < lo:
        raise ValueError(f"{name} must be >= {lo}, got {n}")
    if hi is not None and n > hi:
        raise ValueError(f"{name} must be <= {hi}, got {n}")
    return n


def _as_float(value: Any, name: str, *, lo: Optional[float] = None, hi: Optional[float] = None) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if isinstance(value, (int, float, str)):
        try:
            f = float(value)
        except ValueError as e:
            raise ValueError(f"{name} must be a number, got {value!r}") from e
    else:
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if lo is not None and f < lo:
        raise ValueError(f"{name} must be >= {lo}, got {f}")
    if hi is not None and f > hi:
        raise ValueError(f"{name} must be <= {hi}, got {f}")
    return f


def _parse_size(value: Any) -> tuple[int, int]:
    """Parse a Shutter size string 'HxW' (height first, matching Adapter.prepare)."""
    if not isinstance(value, str):
        raise ValueError(f"params.size must be a string 'HxW', got {value!r}")
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", value)
    if not m:
        raise ValueError(f"params.size must look like 'HxW' e.g. '480x832' (height x width), got {value!r}")
    h, w = int(m.group(1)), int(m.group(2))
    if h <= 0 or w <= 0:
        raise ValueError(f"params.size dimensions must be positive, got {value!r}")
    return h, w


def segment_count_for_duration(duration_s: float) -> int:
    """Segments needed to cover `duration_s` seconds: 13 + 80*n frames at 25 fps."""
    return max(1, math.ceil((float(duration_s) * FPS - COND_FRAMES) / STRIDE - 1e-9))


def duration_to_segments(duration_s: float) -> int:
    n = segment_count_for_duration(duration_s)
    if n > MAX_SEGMENTS:
        raise ValueError(
            f"duration_s={duration_s} needs {n} segments; the maximum is {MAX_SEGMENTS} segments "
            f"({total_frames_for(n) / FPS:.2f} s)")
    return n


def total_frames_for(segments: int) -> int:
    return COND_FRAMES + STRIDE * segments


def continuation_steps(steps: int, use_distill: bool) -> int:
    """Denoise iterations upstream runs for a continuation (generate_avc) segment."""
    if use_distill:
        return 8
    # enhance_hf (non-distill): timesteps with sigma*1000 > 500 plus 10 uniform tail steps.
    above = int(math.floor((max(1, steps) - 1) * 0.5 / 0.999 + 1e-9)) + 1
    above = max(1, min(max(1, steps), above))
    return above + 10


def partial_output_path(output: Any) -> Path:
    """The exact temp file save_video_ffmpeg writes before an atomic rename to `output`."""
    out = Path(output)
    return out.with_name(out.stem + ".partial.mp4")


def probe_duration(path: Any, runner: Callable = subprocess.run) -> float:
    """Length of an audio file in seconds (soundfile/librosa when available, else ffprobe)."""
    if runner is subprocess.run:
        try:
            import soundfile as sf
            info = sf.info(str(path))
            if info.samplerate:
                return float(info.frames) / float(info.samplerate)
        except Exception:
            pass
        try:
            import librosa
            return float(librosa.get_duration(path=str(path)))
        except Exception:
            if not shutil.which("ffprobe"):
                raise
    r = runner([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def probe_image_size(path: Any, runner: Callable = subprocess.run) -> tuple[int, int]:
    """(width, height) of an image (Pillow first, else ffprobe)."""
    if runner is subprocess.run:
        try:
            from PIL import Image
            with Image.open(str(path)) as im:
                w, h = im.size
            return int(w), int(h)
        except Exception:
            if not shutil.which("ffprobe"):
                raise
    r = runner([shutil.which("ffprobe") or "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
               capture_output=True, text=True, check=True)
    w, h = r.stdout.strip().split("\n")[0].split("x")[:2]
    return int(w), int(h)


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


@dataclass
class RenderConfig:
    """Resolved render settings (validation complete, no files loaded)."""

    model_type: str
    stage_1: str
    resolution: str
    steps: int
    text_guidance_scale: float
    audio_guidance_scale: float
    guidance: float
    use_distill: bool
    mix_steps: int
    mix_alpha: float
    lora_path: str
    lora_multiplier: float
    use_int8: bool
    use_fp8: bool
    compile_dit: bool
    compile_vae: bool
    ref_img_index: int
    mask_frame_range: int
    audio_stride: int
    save_fps: int
    fps: int
    negative_prompt: str
    prompt: str
    seed: int
    segments: int
    total_frames: int
    generate_duration: float
    audio_process_duration: float
    duration_s: float
    image: Optional[str]
    audio: Optional[str]
    timing_source: str
    warnings: list[str] = field(default_factory=list)

    def render_fields(self) -> dict[str, Any]:
        """Fields sent to the runner (lora_path resolved separately)."""
        return {
            "model_type": self.model_type,
            "avatar_type": "avatar-v1.5",
            "use_loudness_norm": False,
            "stage_1": self.stage_1,
            "resolution": self.resolution,
            "num_frames": SEG_FRAMES,
            "num_cond_frames": COND_FRAMES,
            "num_segments": self.segments,
            "num_inference_steps": self.steps,
            "text_guidance_scale": self.text_guidance_scale,
            "audio_guidance_scale": self.audio_guidance_scale,
            "use_distill": self.use_distill,
            "fps": self.fps,
            "save_fps": self.save_fps,
            "audio_stride": self.audio_stride,
            "mix_steps": self.mix_steps,
            "mix_alpha": self.mix_alpha,
            "lora_multiplier": self.lora_multiplier,
            "use_int8": self.use_int8,
            "use_fp8": self.use_fp8,
            "compile_dit": self.compile_dit,
            "compile_vae": self.compile_vae,
            "ref_img_index": self.ref_img_index,
            "mask_frame_range": self.mask_frame_range,
            "seed": self.seed,
            "generate_duration": self.generate_duration,
            "audio_process_duration": self.audio_process_duration,
            "total_frames": self.total_frames,
        }


def _check_params(params: Any) -> dict[str, Any]:
    if params is None:
        return {}
    if not isinstance(params, dict):
        raise ValueError(f"params must be a mapping, got {type(params).__name__}")
    unknown = []
    for key in params:
        if key in ENGINE_PARAMS or key in ADAPTER_PARAMS:
            continue
        if key in MLX_REELS_PARAMS:
            raise ValueError(
                f"unsupported option {key!r} for longcat-avatar-cuda: MLX/reels options are not supported "
                "by the CUDA backend")
        unknown.append(key)
    if unknown:
        raise ValueError(
            "unsupported option(s) for longcat-avatar-cuda: " + ", ".join(sorted(map(str, unknown)))
            + " (allowed params: " + ", ".join(sorted(ADAPTER_PARAMS)) + ")")
    return params


def resolve_render(request: JobRequest, *, duration_probe: Optional[Callable[[Any], float]] = None,
                   probe_errors: str = "ignore") -> RenderConfig:
    """Validate request params/fields and resolve every render setting (no file loading, no imports)."""
    params = _check_params(getattr(request, "params", None))
    warnings: list[str] = []

    prompt = getattr(request, "prompt", "") or ""
    if not isinstance(prompt, str):
        raise ValueError(f"prompt must be a string, got {type(prompt).__name__}")
    prompt = prompt.strip()

    # ---- model / stage / inputs selection
    model_type = params.get("model_type", "avatar-v1.6")
    if model_type != "avatar-v1.6":
        raise ValueError(
            f"unsupported model_type {model_type!r} for longcat-avatar-cuda: only 'avatar-v1.6' "
            "(the official PyTorch LongCat-Video-Avatar-1.6 checkpoint) is supported")
    stage_1 = params.get("stage_1", "ai2v")
    if stage_1 == "at2v":
        raise ValueError("stage_1='at2v' is not supported by longcat-avatar-cuda (only stage_1='ai2v')")
    if stage_1 != "ai2v":
        raise ValueError(f"unsupported stage_1 {stage_1!r} for longcat-avatar-cuda (only 'ai2v')")

    # ---- neg prompt
    neg = params.get("negative_prompt")
    if neg in (None, ""):
        neg = getattr(request, "negative_prompt", "") or ""
    if not isinstance(neg, str):
        raise ValueError(f"negative_prompt must be a string, got {type(neg).__name__}")
    if neg.strip() == "":
        neg = DEFAULT_NEGATIVE_PROMPT

    # ---- fps / audio stride fixed by upstream avatar-v1.5 (v1.6 mapped internally)
    fps_raw = params.get("fps") if params.get("fps") is not None else getattr(request, "fps", None)
    if fps_raw is not None:
        fps_val = _as_float(fps_raw, "fps")
        if abs(fps_val - FPS) > 1e-9:
            raise ValueError(f"fps={fps_val:g} is not supported: longcat-avatar-cuda renders at 25 fps")
    if params.get("save_fps") is not None:
        sf = _as_int(params["save_fps"], "save_fps")
        if sf != FPS:
            raise ValueError(f"save_fps={sf} is not supported: longcat-avatar-cuda saves at 25 fps")
    if params.get("audio_stride") is not None:
        stride = _as_int(params["audio_stride"], "audio_stride")
        if stride != 1:
            raise ValueError(f"audio_stride={stride} is not supported: the avatar-v1.6 path requires audio_stride=1")

    # ---- distillation / steps / guidance
    use_distill = _as_bool(params.get("use_distill", True), "use_distill")
    steps_raw = params.get("steps") if params.get("steps") is not None else getattr(request, "steps", None)
    if use_distill:
        steps = 8 if steps_raw is None else _as_int(steps_raw, "steps")
        if steps != 8:
            raise ValueError(f"use_distill=True requires steps=8 (got steps={steps})")
    else:
        steps = 50 if steps_raw is None else _as_int(steps_raw, "steps", lo=1, hi=1000)

    mix_raw = params.get("mix_steps")
    if use_distill:
        mix_steps = 4 if mix_raw is None else _as_int(mix_raw, "mix_steps", lo=0, hi=8)
    else:
        if mix_raw is not None:
            ms = _as_int(mix_raw, "mix_steps")
            if ms != 0:
                raise ValueError("mix_steps > 0 requires use_distill=True")
        mix_steps = 0
    mix_alpha = _as_float(params.get("mix_alpha", 1.0), "mix_alpha", lo=0.0, hi=1.0)

    guidance_raw = params.get("guidance") if params.get("guidance") is not None else getattr(request, "guidance", None)
    g_default = 1.0 if use_distill else 4.0
    guidance = g_default if guidance_raw is None else _as_float(guidance_raw, "guidance", lo=1.0)
    text_raw = params.get("text_guidance_scale")
    audio_raw = params.get("audio_guidance_scale")
    tg = guidance if text_raw is None else _as_float(text_raw, "text_guidance_scale", lo=1.0)
    ag = guidance if audio_raw is None else _as_float(audio_raw, "audio_guidance_scale", lo=1.0)
    if use_distill and (abs(tg - 1.0) > 1e-9 or abs(ag - 1.0) > 1e-9):
        raise ValueError(
            f"use_distill=True fixes text_guidance_scale=audio_guidance_scale=1.0 "
            f"(got text={tg:g}, audio={ag:g}); pass use_distill=false for CFG guidance")

    # ---- LoRA / precision / compile switches
    lora_path = params.get("lora_path", "loraB/lora.safetensors")
    if not isinstance(lora_path, str) or not lora_path.strip():
        raise ValueError(f"lora_path must be a non-empty string, got {lora_path!r}")
    lora_multiplier = _as_float(params.get("lora_multiplier", 0.8), "lora_multiplier", lo=0.0)
    use_int8 = _as_bool(params.get("use_int8", False), "use_int8")
    use_fp8 = _as_bool(params.get("use_fp8", False), "use_fp8")
    if use_fp8 and use_int8:
        raise ValueError("use_fp8 cannot be combined with use_int8")
    compile_dit = _as_bool(params.get("compile_dit", False), "compile_dit")
    compile_vae = _as_bool(params.get("compile_vae", False), "compile_vae")
    ref_img_index = _as_int(params.get("ref_img_index", 10), "ref_img_index", lo=0)
    mask_frame_range = _as_int(params.get("mask_frame_range", 0), "mask_frame_range", lo=0)

    # ---- seed
    seed_raw = params.get("seed") if params.get("seed") is not None else getattr(request, "seed", 42)
    seed = _as_int(seed_raw, "seed", lo=0, hi=2**63 - 1)

    # ---- resolution bucket (explicit params.resolution wins; otherwise inferred from requested size)
    width = getattr(request, "width", None)
    height = getattr(request, "height", None)
    if width is not None:
        width = _as_int(width, "width", lo=1)
    if height is not None:
        height = _as_int(height, "height", lo=1)
    size_hw = _parse_size(params["size"]) if params.get("size") is not None else None
    requested_hw = size_hw or ((height, width) if width and height else None)
    res_raw = params.get("resolution")
    if res_raw is not None:
        if not isinstance(res_raw, str) or res_raw not in RESOLUTIONS:
            raise ValueError(f"resolution must be one of {RESOLUTIONS}, got {res_raw!r}")
        resolution = res_raw
        if requested_hw is not None:
            warnings.append(
                f"requested size {requested_hw[0]}x{requested_hw[1]} does not override resolution="
                f"'{resolution}'; output dimensions follow the input image aspect bucket at runtime")
    else:
        if requested_hw is not None:
            rh, rw = requested_hw
            resolution = "720p" if rh * rw >= CLASS_720_PIXELS else "480p"
            warnings.append(
                f"requested size {rh}x{rw} ({rh * rw} px) selects the {resolution} resolution bucket; "
                "output dimensions follow the input image aspect bucket at runtime")
        else:
            resolution = "480p"

    # ---- timing lattice: 93 frames for segment 1, +80 frames per continuation segment
    frames_raw = params.get("frames") if params.get("frames") is not None else getattr(request, "frames", None)
    nseg_raw = params.get("num_segments")
    dur_raw = params.get("duration_s") if params.get("duration_s") is not None else getattr(request, "duration_s", None)

    candidates: list[tuple[str, int]] = []
    if frames_raw is not None:
        frames = _as_int(frames_raw, "frames")
        if frames < SEG_FRAMES or (frames - COND_FRAMES) % STRIDE != 0:
            raise ValueError(
                f"frames={frames} is not on the LongCat-Avatar segment lattice 13 + 80*n "
                "(93, 173, 253, ...; 93 frames = 1 segment, each extra segment adds 80 frames)")
        n_from_frames = (frames - COND_FRAMES) // STRIDE
        if n_from_frames > MAX_SEGMENTS:
            raise ValueError(f"frames={frames} needs {n_from_frames} segments; maximum is {MAX_SEGMENTS}")
        candidates.append(("frames", n_from_frames))
    if nseg_raw is not None:
        nseg = _as_int(nseg_raw, "num_segments", lo=1, hi=MAX_SEGMENTS)
        candidates.append(("num_segments", nseg))
    if dur_raw is not None:
        dur_req = _as_float(dur_raw, "duration_s", lo=1e-6)
        candidates.append(("duration_s", duration_to_segments(dur_req)))

    segments: Optional[int] = None
    timing_source = "default"
    if candidates:
        values = sorted({v for _, v in candidates})
        if len(values) > 1:
            detail = ", ".join(f"{k} implies {v} segment(s)" for k, v in candidates)
            raise ValueError(f"conflicting timing options: {detail}; specify only one of frames/num_segments/duration_s")
        segments = values[0]
        timing_source = "+".join(k for k, _ in candidates)
    audio_path = getattr(request, "audio", None)
    if segments is None:
        if isinstance(audio_path, str) and audio_path and duration_probe is not None and os.path.isfile(audio_path):
            try:
                probed = float(duration_probe(audio_path))
            except Exception as e:
                if probe_errors == "raise":
                    raise ValueError(f"could not probe audio duration for {audio_path}: {e}") from e
                probed = None
            if probed is not None:
                if not math.isfinite(probed) or probed <= 0:
                    if probe_errors == "raise":
                        raise ValueError(f"probed audio duration is invalid ({probed!r}) for {audio_path}")
                else:
                    segments = duration_to_segments(probed)
                    timing_source = f"audio_duration ({probed:.3f}s)"
        if segments is None:
            segments = 1

    total_frames = total_frames_for(segments)
    generate_duration = total_frames / FPS
    audio_process_duration = generate_duration + 1.0

    return RenderConfig(
        model_type="avatar-v1.6",
        stage_1="ai2v",
        resolution=resolution,
        steps=steps,
        text_guidance_scale=tg,
        audio_guidance_scale=ag,
        guidance=guidance,
        use_distill=use_distill,
        mix_steps=mix_steps,
        mix_alpha=mix_alpha,
        lora_path=lora_path,
        lora_multiplier=lora_multiplier,
        use_int8=use_int8,
        use_fp8=use_fp8,
        compile_dit=compile_dit,
        compile_vae=compile_vae,
        ref_img_index=ref_img_index,
        mask_frame_range=mask_frame_range,
        audio_stride=1,
        save_fps=25,
        fps=25,
        negative_prompt=neg,
        prompt=prompt,
        seed=seed,
        segments=segments,
        total_frames=total_frames,
        generate_duration=generate_duration,
        audio_process_duration=audio_process_duration,
        duration_s=generate_duration,
        image=getattr(request, "image", None),
        audio=audio_path,
        timing_source=timing_source,
        warnings=warnings,
    )


def estimate_memory(cfg: RenderConfig) -> MemoryEstimate:
    """Conservative GPU-memory estimate (GiB; estimated from checkpoint sizes, NOT measured)."""
    dit_gb = DIT_INT8_GB if cfg.use_int8 else DIT_BF16_GB
    lora_steady = LORA_STEADY_GB if (cfg.use_distill and cfg.mix_steps > 0) else 0.0
    transient = MERGE_TRANSIENT_GB if (cfg.use_distill and cfg.mix_steps == 0) else 0.0
    act_gb = ACTIVATIONS_GB[cfg.resolution] * (1.0 if cfg.use_distill else CFG_ACTIVATION_FACTOR)
    steady_gb = dit_gb + TEXT_ENCODER_GB + WHISPER_GB + VAE_GB + OVERHEAD_GB + lora_steady
    peak_gb = steady_gb + act_gb + transient
    h, w = BUCKET_HW[cfg.resolution]
    disk_scratch = int(0.5 * GB + 2 * cfg.total_frames * h * w * 3)

    mode = "distilled 8-step" if cfg.use_distill else "non-distilled CFG"
    if cfg.use_distill:
        lora_mode = f"mixed LoRA {cfg.mix_steps} steps" if cfg.mix_steps > 0 else "static LoRA merge"
    else:
        lora_mode = "no LoRA"
    notes = [
        "estimated (not measured)",
        f"{cfg.resolution}, {cfg.segments} segment(s) / {cfg.total_frames} frames, {mode}, "
        f"{'int8' if cfg.use_int8 else 'bf16'} DiT, {lora_mode}",
        f"steady {steady_gb:.1f} GB, peak {peak_gb:.1f} GB GPU ({h}x{w} bucket assumption)",
    ]
    if cfg.use_fp8:
        notes.append("FP8 FFN requires NVIDIA Transformer Engine + a supported Hopper/Ada GPU; memory shown is bf16/int8 DiT")
    if cfg.resolution == "720p" and not cfg.use_int8:
        notes.append("720p bf16 DiT + base text encoder + Whisper is large and may exceed 24-48 GB GPUs")
    if cfg.use_distill and cfg.mix_steps > 0:
        notes.append("mixed mode keeps loraA+loraB resident (~5.0 GB); use mix_steps=0 to statically merge")
    notes.extend(cfg.warnings)
    return MemoryEstimate(
        peak=int(round(peak_gb * GB)),
        steady=int(round(steady_gb * GB)),
        disk_scratch=disk_scratch,
        note="; ".join(notes),
    )


def _reject_mlx_layout(directory: Path, label: str) -> None:
    base_like = any((directory / n).is_dir() for n in ("base_model", "base_model_int8")) \
        or (directory / "text_encoder").is_dir()
    if (directory / "code").is_dir() or (directory / "components").is_dir() \
            or ((directory / "dit").is_dir() and not base_like):
        raise ValueError(
            f"{label} {directory} looks like an MLX/quantized Shutter layout (found code/, components/ or dit/); "
            f"longcat-avatar-cuda requires the official PyTorch checkpoint layout ({CHECKPOINT_REPO} @ "
            f"{CHECKPOINT_REVISION} plus base {BASE_REPO} @ {BASE_REVISION}); MLX weights are not supported")


def _index_shards(directory: Path, index_path: Path, label: str) -> list[Path]:
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception as e:
        raise ValueError(f"{label}: cannot read weight index {index_path}: {e}") from e
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"{label}: weight index {index_path} has no weight_map")
    root = directory.resolve()
    shards: list[Path] = []
    missing: list[str] = []
    for name in sorted({str(v) for v in weight_map.values()}):
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"{label}: unsafe shard path {name!r} in {index_path.name}")
        p = (directory / rel).resolve()
        try:
            p.relative_to(root)
        except ValueError:
            raise ValueError(f"{label}: shard path {name!r} escapes {directory}") from None
        if not p.is_file():
            missing.append(name)
        shards.append(p)
    if missing:
        raise ValueError(f"{label}: missing weight shard(s) referenced by {index_path.name}: {', '.join(missing[:6])}")
    return shards


def _require_weights(directory: Path, label: str, *, indexes: tuple[str, ...], singles: tuple[str, ...]) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"{label}: directory not found: {directory}")
    for name in indexes:
        idx = directory / name
        if idx.is_file():
            return _index_shards(directory, idx, label)
    for name in singles:
        p = directory / name
        if p.is_file():
            return [p]
    safetensors = sorted(p for p in directory.glob("*.safetensors") if p.is_file())
    if len(safetensors) == 1:
        return safetensors
    if len(safetensors) > 1:
        raise ValueError(
            f"{label}: found {len(safetensors)} .safetensors files in {directory} but no weight index "
            f"({', '.join(indexes)})")
    bins = sorted(p for p in directory.glob("*.bin") if p.is_file())
    if len(bins) == 1:
        return bins
    raise ValueError(
        f"{label}: missing model weights in {directory} (looked for {', '.join(indexes + singles)} "
        "or a single .safetensors/.bin)")


def preflight_checkpoint(checkpoint_dir: Path, cfg: RenderConfig) -> dict[str, Any]:
    """Static checkpoint layout check (official PyTorch Avatar 1.6 + LoRA/whisper/separator)."""
    ckpt = Path(checkpoint_dir).expanduser()
    if not ckpt.is_dir():
        raise ValueError(
            f"checkpoint_dir not found or not a directory: {ckpt} "
            f"(pass the locally provisioned official {CHECKPOINT_REPO} checkpoint as the model dir)")
    _reject_mlx_layout(ckpt, "checkpoint")
    if not (ckpt / "base_model").is_dir() and not (ckpt / "base_model_int8").is_dir():
        raise ValueError(
            f"{ckpt} is not an official LongCat-Video-Avatar-1.6 checkpoint: missing base_model/ and "
            f"base_model_int8/ (expected {CHECKPOINT_REPO} @ {CHECKPOINT_REVISION})")
    if not (ckpt / "config.json").is_file():
        raise ValueError(f"checkpoint {ckpt}: missing config.json")
    if not (ckpt / "scheduler" / "scheduler_config.json").is_file():
        raise ValueError(f"checkpoint {ckpt}: missing scheduler/scheduler_config.json")
    dit_sub = "base_model_int8" if cfg.use_int8 else "base_model"
    dit_dir = ckpt / dit_sub
    if not (dit_dir / "config.json").is_file():
        raise ValueError(f"checkpoint {ckpt}: missing {dit_sub}/config.json")
    if cfg.use_int8:
        _require_weights(
            dit_dir, f"checkpoint {ckpt} {dit_sub} (INT8 DiT)",
            indexes=("quantized_model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json",
                     "model.safetensors.index.json"),
            singles=("quantized_model.safetensors", "diffusion_pytorch_model.safetensors", "model.safetensors"))
    else:
        _require_weights(
            dit_dir, f"checkpoint {ckpt} {dit_sub} (bf16 DiT)",
            indexes=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
            singles=("diffusion_pytorch_model.safetensors", "model.safetensors"))
    resolved_lora: Optional[Path] = None
    if cfg.use_distill:
        if cfg.mix_steps > 0:
            for name in ("loraA", "loraB"):
                p = ckpt / name / "lora.safetensors"
                if not p.is_file():
                    raise ValueError(f"checkpoint {ckpt}: mixed LoRA mode requires {name}/lora.safetensors (missing {p})")
            lp = Path(cfg.lora_path).expanduser()
            resolved_lora = lp if lp.is_absolute() else (ckpt / lp)
        else:
            lp = Path(cfg.lora_path).expanduser()
            resolved_lora = lp if lp.is_absolute() else (ckpt / lp)
            if not resolved_lora.is_file():
                raise ValueError(
                    f"distillation LoRA not found: {resolved_lora} "
                    f"(lora_path={cfg.lora_path!r}; relative paths resolve under {ckpt})")
    whisper = ckpt / "whisper-large-v3"
    if not (whisper / "config.json").is_file():
        raise ValueError(f"checkpoint {ckpt}: missing whisper-large-v3/config.json")
    _require_weights(
        whisper, f"checkpoint {ckpt} whisper-large-v3",
        indexes=("model.safetensors.index.json", "pytorch_model.bin.index.json"),
        singles=("model.safetensors", "pytorch_model.bin"))
    separator = ckpt / "vocal_separator" / "Kim_Vocal_2.onnx"
    if not separator.is_file():
        raise ValueError(f"checkpoint {ckpt}: missing vocal separator model vocal_separator/Kim_Vocal_2.onnx")
    return {"checkpoint_dir": ckpt, "dit_subdir": dit_sub, "lora_path": resolved_lora}


def preflight_base_dir(base_dir: Path) -> Path:
    base = Path(base_dir).expanduser()
    if not base.is_dir():
        raise ValueError(
            f"base_dir not found or not a directory: {base} (expected base {BASE_REPO} @ {BASE_REVISION} "
            "with tokenizer/, text_encoder/ and vae/; set option 'base_dir' if it lives elsewhere)")
    _reject_mlx_layout(base, "base_dir")
    tok = base / "tokenizer"
    if not tok.is_dir() or not ((tok / "spiece.model").is_file() or (tok / "tokenizer.json").is_file()):
        raise ValueError(f"base_dir {base}: missing tokenizer/spiece.model or tokenizer/tokenizer.json")
    te = base / "text_encoder"
    if not (te / "config.json").is_file():
        raise ValueError(f"base_dir {base}: missing text_encoder/config.json")
    _require_weights(
        te, f"base_dir {base} text_encoder",
        indexes=("model.safetensors.index.json", "pytorch_model.bin.index.json"),
        singles=("model.safetensors", "pytorch_model.bin"))
    vae = base / "vae"
    if not (vae / "config.json").is_file():
        raise ValueError(f"base_dir {base}: missing vae/config.json")
    _require_weights(
        vae, f"base_dir {base} vae",
        indexes=("diffusion_pytorch_model.safetensors.index.json",),
        singles=("diffusion_pytorch_model.safetensors", "model.safetensors"))
    return base


def preflight_upstream_dir(upstream_dir: Path) -> Path:
    up = Path(upstream_dir).expanduser()
    if not up.is_dir():
        raise ValueError(
            f"upstream_dir not found or not a directory: {up} "
            f"(expected {UPSTREAM_REPO} checkout pinned at {UPSTREAM_REVISION})")
    missing = [rel for rel in UPSTREAM_REQUIRED if not (up / rel).is_file()]
    if missing:
        raise ValueError(
            f"upstream_dir {up} is not a LongCat-Video checkout pinned at {UPSTREAM_REVISION}: "
            f"missing {', '.join(missing[:4])}" + ("..." if len(missing) > 4 else ""))
    return up


# ------------------------------------------------------------------------------------------ the adapter


class LongCatAvatarCudaAdapter(Adapter):
    """Single-person LongCat-Video-Avatar 1.6 CUDA backend (isolated runner subprocess).

    Registry options:
      upstream_dir (or code_dir): pinned meituan-longcat/LongCat-Video checkout (required for run);
      base_dir: base LongCat-Video dir with tokenizer/text_encoder/vae (default <model_dir>/../LongCat-Video);
      python: interpreter inside the runner environment (default SHUTTER_CUDA_RUNTIME_PYTHON or sys.executable);
      launcher: optional argv prefix list, e.g. ["wsl.exe", "-d", "Ubuntu", "--"];
      runner: runner script path (default sibling longcat_cuda_runner.py);
      cuda_visible_devices (or gpu): single CUDA device id (default "0"; comma lists rejected);
      env: extra environment variables (scalar values) for the runner process.
    """

    family = "longcat-avatar-cuda"
    kind = "video"
    task = "avatar"

    def __init__(self, model_id: str, model_dir: Path, options: Optional[dict[str, Any]] = None,
                 *, duration_probe: Optional[Callable[[Any], float]] = None):
        if options is not None and not isinstance(options, dict):
            raise ValueError(f"options for longcat-avatar-cuda must be a mapping, got {type(options).__name__}")
        opts = dict(options or {})
        unknown = sorted(set(opts) - ALLOWED_OPTIONS)
        if unknown:
            raise ValueError(
                "unsupported option(s) for longcat-avatar-cuda: " + ", ".join(unknown)
                + " (allowed options: " + ", ".join(sorted(ALLOWED_OPTIONS)) + ")")
        super().__init__(model_id, Path(model_dir), opts)
        self.model_dir = Path(model_dir).expanduser()

        up_raw = opts.get("upstream_dir")
        code_raw = opts.get("code_dir")
        if up_raw not in (None, "") and code_raw not in (None, ""):
            if Path(str(up_raw)).expanduser().resolve(strict=False) != Path(str(code_raw)).expanduser().resolve(strict=False):
                raise ValueError("options 'upstream_dir' and 'code_dir' must not disagree")
        upstream = up_raw if up_raw not in (None, "") else code_raw
        self.upstream_dir: Optional[Path] = Path(str(upstream)).expanduser() if upstream not in (None, "") else None

        base_raw = opts.get("base_dir")
        self.base_dir = Path(str(base_raw)).expanduser() if base_raw not in (None, "") else (self.model_dir.parent / "LongCat-Video")

        py_raw = opts.get("python")
        if py_raw is None:
            py_raw = os.environ.get("SHUTTER_CUDA_RUNTIME_PYTHON") or sys.executable
        if not isinstance(py_raw, str) or not py_raw.strip():
            raise ValueError(f"option 'python' must be a non-empty string, got {py_raw!r}")
        self.python = py_raw

        launcher = opts.get("launcher")
        if launcher is None:
            self.launcher: tuple[str, ...] = ()
        elif isinstance(launcher, (str, bytes)):
            raise ValueError(
                "option 'launcher' must be a list/tuple of argv strings such as "
                "['wsl.exe', '-d', 'Ubuntu', '--'], not a shell string")
        elif isinstance(launcher, (list, tuple)):
            parts: list[str] = []
            for part in launcher:
                if not isinstance(part, str) or not part or "\x00" in part:
                    raise ValueError(f"option 'launcher' entries must be non-empty strings, got {part!r}")
                parts.append(part)
            self.launcher = tuple(parts)
        else:
            raise ValueError("option 'launcher' must be a list/tuple of argv strings")

        runner_raw = opts.get("runner")
        self.runner = (Path(str(runner_raw)).expanduser() if runner_raw not in (None, "")
                       else Path(__file__).resolve().parent / "longcat_cuda_runner.py")

        gpu_raw = opts.get("gpu")
        cvd_raw = opts.get("cuda_visible_devices")
        if gpu_raw is not None and cvd_raw is not None and str(gpu_raw) != str(cvd_raw):
            raise ValueError("options 'gpu' and 'cuda_visible_devices' must not disagree")
        dev = cvd_raw if cvd_raw is not None else (gpu_raw if gpu_raw is not None else "0")
        if isinstance(dev, bool):
            raise ValueError(f"CUDA device id must be a single non-negative integer, got {dev!r}")
        if isinstance(dev, int):
            if dev < 0:
                raise ValueError(f"CUDA device id must be >= 0, got {dev}")
            dev_s = str(dev)
        elif isinstance(dev, str):
            dev_s = dev.strip()
            if "," in dev_s:
                raise ValueError(f"multi-GPU CUDA_VISIBLE_DEVICES={dev!r} is not supported (single GPU only)")
            if not re.fullmatch(r"\d+", dev_s):
                raise ValueError(
                    f"CUDA device id must be a single non-negative integer, got {dev!r} "
                    "(multi-GPU and negative devices are not supported)")
        else:
            raise ValueError(f"CUDA device id must be a single non-negative integer, got {dev!r}")
        self.cuda_visible_devices = dev_s

        env_raw = opts.get("env")
        env: dict[str, str] = {}
        if env_raw is not None:
            if not isinstance(env_raw, dict):
                raise ValueError(f"option 'env' must be a mapping of names to scalar values, got {type(env_raw).__name__}")
            for k, v in env_raw.items():
                if not isinstance(k, str) or not k or "\x00" in k or "=" in k:
                    raise ValueError(f"invalid env variable name {k!r}")
                if isinstance(v, bool):
                    env[k] = "1" if v else "0"
                elif isinstance(v, (str, int, float)):
                    env[k] = str(v)
                else:
                    raise ValueError(f"env value for {k!r} must be a string/number/boolean, got {type(v).__name__}")
        self.env = env

        if duration_probe is not None and not callable(duration_probe):
            raise ValueError("duration_probe must be callable")
        self.duration_probe = duration_probe or probe_duration

    # ---- pure settings / memory / planning
    def resolve(self, request: JobRequest, *, probe_errors: str = "ignore") -> RenderConfig:
        return resolve_render(request, duration_probe=self.duration_probe, probe_errors=probe_errors)

    def estimate(self, request: JobRequest) -> MemoryEstimate:
        cfg = self.resolve(request, probe_errors="ignore")
        return estimate_memory(cfg)

    def plan(self, request: JobRequest) -> list[Shot]:
        cfg = self.resolve(request, probe_errors="ignore")
        shots: list[Shot] = []
        for i in range(cfg.segments):
            first_frame = 0 if i == 0 else COND_FRAMES + STRIDE * i
            new_frames = SEG_FRAMES if i == 0 else STRIDE
            shots.append(Shot(
                index=i,
                start_s=first_frame / FPS,
                duration_s=new_frames / FPS,
                seed=cfg.seed + SEED_SEGMENT_STRIDE * i,
                prompt=cfg.prompt,
                chain=0,
                params={
                    "base_seed": cfg.seed,
                    "segment": i,
                    "num_segments": cfg.segments,
                    "new_frames": new_frames,
                    "cond_frames": COND_FRAMES,
                    "first_frame": first_frame,
                    "segment_frames": total_frames_for(i + 1),
                    "total_frames": cfg.total_frames,
                    "resolution": cfg.resolution,
                },
            ))
        return shots

    # ---- static preflight
    def preflight(self, request: JobRequest, cfg: Optional[RenderConfig] = None) -> dict[str, Any]:
        if cfg is None:
            cfg = self.resolve(request, probe_errors="ignore")
        if not cfg.prompt:
            raise ValueError("prompt is required for longcat-avatar-cuda (describe the person/scene/action)")

        inputs = dict(getattr(request, "inputs", None) or {})
        extra = sorted(set(inputs) - {"image", "audio"})
        if extra:
            raise ValueError(f"unsupported input role(s) for longcat-avatar-cuda: {', '.join(extra)} (expected image and audio)")
        paths: dict[str, str] = {}
        for role, what in (("image", "portrait image"), ("audio", "speech audio")):
            raw = inputs.get(role)
            if raw in (None, ""):
                raise ValueError(f"missing required input {role!r} ({what})")
            if not isinstance(raw, (str, os.PathLike)):
                raise ValueError(f"input {role!r} must be a file path string, got {raw!r}")
            p = Path(raw).expanduser()
            if not p.is_file():
                raise ValueError(f"{role} input not found: {p} ({what})")
            paths[role] = str(p.resolve())

        if self.upstream_dir is None:
            raise ValueError(
                "longcat-avatar-cuda requires option 'upstream_dir' (or 'code_dir') pointing to the pinned "
                f"{UPSTREAM_REPO} checkout at {UPSTREAM_REVISION}")
        upstream = preflight_upstream_dir(self.upstream_dir)
        ckpt_info = preflight_checkpoint(self.model_dir, cfg)
        base = preflight_base_dir(self.base_dir)
        if not self.runner.is_file():
            raise ValueError(f"longcat_cuda runner script not found: {self.runner}")

        if self.launcher:
            exe = self.launcher[0]
            p = Path(exe).expanduser()
            if p.is_absolute() or "/" in exe or "\\" in exe:
                if not p.is_file():
                    raise ValueError(f"launcher executable not found: {exe}")
            elif shutil.which(exe) is None:
                raise ValueError(f"launcher executable not found on PATH: {exe}")
        else:
            py = self.python
            p = Path(py).expanduser()
            if p.is_absolute() or "/" in py or "\\" in py:
                if not p.is_file():
                    raise ValueError(f"python executable not found: {py}")
            elif shutil.which(py) is None:
                raise ValueError(f"python executable not found on PATH: {py}")

        return {
            "image": paths["image"],
            "audio": paths["audio"],
            "checkpoint_dir": ckpt_info["checkpoint_dir"],
            "dit_subdir": ckpt_info["dit_subdir"],
            "lora_path": ckpt_info["lora_path"],
            "base_dir": base,
            "upstream_dir": upstream,
            "runner": self.runner,
            "python": self.python,
            "launcher": self.launcher,
        }


    # ---- run
    def run(self, job: Job, ctx: RunContext) -> dict[str, Any]:
        request = job.request
        ctx.check_cancelled()
        cfg = self.resolve(request, probe_errors="raise")
        pre = self.preflight(request, cfg)
        ctx.check_cancelled()

        ws = Path(ctx.work_dir) / f"run-{uuid.uuid4().hex[:10]}"
        ws.mkdir(parents=True, exist_ok=True)
        ws = ws.resolve()

        output = self._output_path(request, ctx, ws, job)
        stale = partial_output_path(output)
        _unlink_quiet(stale)

        upstream = Path(pre["upstream_dir"]).resolve()
        checkpoint = Path(pre["checkpoint_dir"]).resolve()
        base_dir = Path(pre["base_dir"]).resolve()
        runner = Path(pre["runner"])
        runner_arg = str(runner) if self.launcher else str(runner.resolve())
        python_arg = self.python
        if not self.launcher:
            pp = Path(python_arg).expanduser()
            if ("/" in python_arg or "\\" in python_arg) and not pp.is_absolute():
                python_arg = str(pp.resolve())
        lora = pre.get("lora_path")
        if lora is None:
            lp = Path(cfg.lora_path).expanduser()
            lora = lp if lp.is_absolute() else (checkpoint / lp)
        lora = Path(lora).resolve()

        render_doc = cfg.render_fields()
        render_doc["lora_path"] = str(lora)
        job_doc = {
            "schema": 1,
            "job_id": str(job.id),
            "workspace": str(ws),
            "checkpoint_dir": str(checkpoint),
            "base_dir": str(base_dir),
            "upstream_dir": str(upstream),
            "upstream_revision": UPSTREAM_REVISION,
            "inputs": {"image": pre["image"], "audio": pre["audio"]},
            "prompt": cfg.prompt,
            "negative_prompt": cfg.negative_prompt,
            "output": str(output),
            "render": render_doc,
            "metadata": {
                "adapter": self.family,
                "adapter_version": 1,
                "upstream_repo": UPSTREAM_REPO,
                "upstream_revision": UPSTREAM_REVISION,
                "checkpoint_repo": CHECKPOINT_REPO,
                "checkpoint_revision": CHECKPOINT_REVISION,
                "base_repo": BASE_REPO,
                "base_revision": BASE_REVISION,
                "timing_source": cfg.timing_source,
                "workspace": str(ws),
            },
        }
        job_path = ws / "job.json"
        try:
            ctx.check_cancelled()
            tmp_job = ws / "job.json.tmp"
            tmp_job.write_text(json.dumps(job_doc, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_job, job_path)
            ctx.check_cancelled()
        except Cancelled:
            _unlink_quiet(stale)
            raise
        except BaseException:
            _unlink_quiet(stale)
            raise

        env = os.environ.copy()
        env.update(self.env)
        master_port = _free_port()
        pythonpath = str(upstream)
        if env.get("PYTHONPATH"):
            pythonpath = pythonpath + os.pathsep + env["PYTHONPATH"]
        env.update({
            "CUDA_VISIBLE_DEVICES": self.cuda_visible_devices,
            "RANK": "0",
            "LOCAL_RANK": "0",
            "WORLD_SIZE": "1",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(master_port),
            "PYTHONUNBUFFERED": "1",
            "PYTHONPATH": pythonpath,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        })
        argv = [*self.launcher, python_arg, runner_arg, "--job", str(job_path)]
        t0 = time.perf_counter()
        try:
            proc = subprocess.Popen(
                argv, shell=False, cwd=str(ws), env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", bufsize=1, start_new_session=True)
        except OSError as e:
            _unlink_quiet(stale)
            raise ValueError(f"could not launch longcat-avatar-cuda runner: {e}") from e

        lines_q: queue.Queue = queue.Queue()

        def _pump(stream: Any, name: str) -> None:
            try:
                for line in iter(stream.readline, ""):
                    lines_q.put((name, line))
            except Exception as exc:  # pragma: no cover - stream failure
                lines_q.put((name + ":error", str(exc)))
            finally:
                lines_q.put((name, None))

        threads = [
            threading.Thread(target=_pump, args=(proc.stdout, "stdout"), daemon=True),
            threading.Thread(target=_pump, args=(proc.stderr, "stderr"), daemon=True),
        ]
        for t in threads:
            t.start()

        stderr_lines: deque[str] = deque(maxlen=400)
        stdout_noise: deque[str] = deque(maxlen=80)
        eof = {"stdout": False, "stderr": False}
        result_payload: Optional[dict[str, Any]] = None
        error_event: Optional[dict[str, Any]] = None
        last_progress = 0.0

        try:
            while True:
                ctx.check_cancelled()
                if eof["stdout"] and eof["stderr"] and proc.poll() is not None:
                    break
                try:
                    name, line = lines_q.get(timeout=POLL_S)
                except queue.Empty:
                    continue
                if name in ("stdout", "stderr"):
                    if line is None:
                        eof[name] = True
                        continue
                    text = line.rstrip("\r\n")
                    if name == "stderr":
                        if text:
                            stderr_lines.append(text)
                        continue
                    if not text:
                        continue
                    try:
                        ev = json.loads(text)
                    except Exception:
                        stdout_noise.append(text)
                        continue
                    if not isinstance(ev, dict):
                        stdout_noise.append(text)
                        continue
                    typ = ev.get("type")
                    if typ == "progress":
                        try:
                            p = float(ev.get("progress", last_progress))
                        except (TypeError, ValueError):
                            p = last_progress
                        if not math.isfinite(p):
                            p = last_progress
                        p = max(last_progress, min(1.0, p))
                        last_progress = p
                        ctx.report(p, str(ev.get("stage") or ""))
                    elif typ == "result":
                        r = ev.get("result")
                        result_payload = r if isinstance(r, dict) else {k: v for k, v in ev.items() if k != "type"}
                    elif typ == "error":
                        error_event = ev
                    else:
                        stdout_noise.append(text)
                else:
                    # reader failure line
                    stderr_lines.append(f"{name}: {line}")
            try:
                rc = proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._terminate_own_child(proc)
                rc = proc.returncode
        except Cancelled:
            self._terminate_own_child(proc)
            _unlink_quiet(stale)
            raise
        except BaseException:
            self._terminate_own_child(proc)
            _unlink_quiet(stale)
            raise
        finally:
            for t in threads:
                t.join(timeout=1.0)
            for stream in (proc.stdout, proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except Exception:
                    pass

        stderr_tail = "\n".join(stderr_lines)
        noise_text = "\n".join(stdout_noise)
        if noise_text:
            stderr_tail = ((stderr_tail + "\n") if stderr_tail else "") + \
                "--- non-protocol stdout ---\n" + noise_text
        if len(stderr_tail) > MAX_STDERR_TAIL:
            stderr_tail = stderr_tail[-MAX_STDERR_TAIL:]

        if error_event is not None or rc != 0 or result_payload is None:
            _unlink_quiet(stale)
            kind = str(error_event.get("kind") or "") if error_event else ""
            err_msg = str(error_event.get("error") or "") if error_event else ""
            tb_text = str(error_event.get("traceback") or "") if error_event else ""
            combined = "\n".join([err_msg, tb_text, stderr_tail, noise_text])

            if kind == "cancelled":
                raise Cancelled(err_msg or "longcat-avatar-cuda runner cancelled")
            if kind == "oom" or _looks_like_oom(combined):
                msg = err_msg or (stderr_tail.strip()[-1500:] if stderr_tail.strip() else "CUDA out of memory")
                low = msg.lower()
                if "cuda out of memory" not in low:
                    msg = "CUDA out of memory: " + msg
                raise RuntimeError(msg)
            if kind == "config":
                detail = err_msg or (stderr_tail.strip()[-1500:] if stderr_tail.strip() else f"exit code {rc}")
                raise ValueError(f"longcat-avatar-cuda runner rejected the job config (exit {rc}): {detail}")
            if rc == 0 and error_event is None and result_payload is None:
                extra = f"\n--- runner stderr ---\n{stderr_tail[-1500:]}" if stderr_tail.strip() else ""
                raise RuntimeError("longcat-avatar-cuda runner exited without a result" + extra)
            detail = err_msg or (stderr_tail.strip()[-2000:] if stderr_tail.strip() else f"exit code {rc}")
            msg = f"longcat-avatar-cuda runner failed (exit {rc}): {detail}"
            if tb_text and tb_text not in detail:
                msg += "\n" + tb_text[-1500:]
            if stderr_tail.strip() and detail != stderr_tail.strip()[-2000:]:
                msg += f"\n--- runner stderr ---\n{stderr_tail[-1500:]}"
            raise RuntimeError(msg)

        res = result_payload
        reported_output = res.get("output")
        try:
            same_output = bool(reported_output) and \
                Path(str(reported_output)).expanduser().resolve(strict=False) == output.resolve()
        except Exception:
            same_output = False
        if not same_output:
            _unlink_quiet(stale)
            raise RuntimeError(
                f"longcat-avatar-cuda runner reported unexpected output path {reported_output!r}; expected {output}")
        if not output.is_file() or output.stat().st_size <= 0:
            _unlink_quiet(stale)
            raise RuntimeError(f"longcat-avatar-cuda runner finished but output is missing or empty: {output}")

        elapsed = time.perf_counter() - t0
        try:
            seconds = float(res.get("seconds", elapsed))
        except (TypeError, ValueError):
            seconds = elapsed
        try:
            peak_bytes = max(0, int(res.get("peak_bytes") or 0))
        except (TypeError, ValueError):
            peak_bytes = 0
        frames = _safe_int(res.get("frames"), cfg.total_frames)
        width = _safe_int(res.get("width"), None)
        height = _safe_int(res.get("height"), None)
        fps = _safe_int(res.get("fps"), FPS)
        segments = _safe_int(res.get("segments"), cfg.segments)
        seed = _safe_int(res.get("seed"), cfg.seed)
        resolution = res.get("resolution") if res.get("resolution") in RESOLUTIONS else cfg.resolution
        extra_warnings = res.get("warnings")
        warnings = list(cfg.warnings)
        if isinstance(extra_warnings, list):
            warnings.extend(str(w) for w in extra_warnings)

        settings = dict(render_doc)
        settings["timing_source"] = cfg.timing_source
        settings["negative_prompt"] = cfg.negative_prompt
        runner_info = {
            "path": runner_arg,
            "argv": [str(a) for a in argv],
            "python": python_arg,
            "launcher": list(self.launcher) if self.launcher else None,
            "returncode": rc,
            "upstream_dir": str(upstream),
            "upstream_revision": UPSTREAM_REVISION,
        }
        memory_note = (
            "peak_bytes reported by runner via torch.cuda.max_memory_allocated()/max_memory_reserved()"
            if peak_bytes > 0 else "runner did not report CUDA peak memory")
        return {
            "output": str(output),
            "kind": self.kind,
            "seconds": round(seconds, 3),
            "peak_bytes": peak_bytes,
            "frames": frames,
            "width": width,
            "height": height,
            "fps": fps,
            "segments": segments,
            "seed": seed,
            "resolution": resolution,
            "workspace": str(ws),
            "runner": runner_info,
            "settings": settings,
            "stderr_tail": stderr_tail,
            "warnings": warnings,
            "memory_note": memory_note,
        }

    # ---- helpers
    def _output_path(self, request: JobRequest, ctx: RunContext, ws: Path, job: Job) -> Path:
        raw = getattr(request, "output", None)
        if raw in (None, ""):
            raw = (getattr(ctx, "settings", None) or {}).get("output")
        if raw in (None, ""):
            output = ws / f"{job.id}.mp4"
        else:
            output = Path(str(raw)).expanduser()
            if not output.is_absolute():
                output = output.resolve()
        if output.exists() and output.is_dir():
            raise ValueError(f"output path is a directory: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        return output

    @staticmethod
    def _terminate_own_child(proc: subprocess.Popen) -> None:
        """Stop only the child process this run started: SIGTERM, then SIGKILL after the grace period."""
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.terminate()
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=CANCEL_GRACE_S)
            return
        except subprocess.TimeoutExpired:
            pass
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.kill()
            except (ProcessLookupError, OSError):
                pass
            try:
                proc.wait(timeout=5.0)
            except Exception:
                pass


def _safe_int(value: Any, default: Optional[int]) -> Optional[int]:
    if value is None:
        return default
    try:
        if isinstance(value, bool):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def _unlink_quiet(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError:
        pass


_OOM_MARKERS = (
    "out of memory", "outofmemoryerror", "cudaerroroutofmemory", "cudaerrormemoryallocation",
    "cuda error: out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
    "insufficient memory", "failed to allocate", "memory allocation failed",
)


def _looks_like_oom(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _OOM_MARKERS)
