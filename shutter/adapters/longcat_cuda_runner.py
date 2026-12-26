"""Isolated CUDA runner for the LongCat-Video-Avatar 1.6 adapter (``longcat-avatar-cuda``).

This script is started by ``shutter.adapters.longcat_cuda.LongCatAvatarCudaAdapter.run`` as one child
process per job (optionally behind an argv prefix such as ``wsl.exe -d Ubuntu --``). It talks to the
adapter over newline-delimited JSON on the *original* stdout file descriptor:

    {"type": "progress", "progress": 0.42, "stage": "segment 1/2 denoise 4/8"}
    {"type": "result", "result": {"output": "...", "frames": 173, ...}}
    {"type": "error", "kind": "oom|config|cancelled|runtime", "error": "...", "traceback": "..."}

At startup fd 1 is duplicated for the protocol, fd 2 is duplicated onto fd 1 and ``sys.stdout`` is
pointed at stderr, so every library/print/tqdm line from the upstream code goes to stderr and cannot
corrupt the protocol.

Only the Python standard library is imported at module import time; torch, diffusers, transformers,
audio-separator and the pinned upstream ``longcat_video`` package are imported inside
``run_generation``. This module never downloads weights (the adapter's environment sets
HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1) and only supports a single visible CUDA GPU with a
single-process (rank 0, world size 1, context parallel 1) topology.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import re
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Optional

UPSTREAM_REVISION = "58eb336edc5c8c63389838727e40b8c18434e54e"
FPS = 25
SEG_FRAMES = 93
COND_FRAMES = 13
MAX_SEGMENTS = 16
MAX_STDERR_TRACEBACK = 24000

DEFAULT_NEGATIVE_PROMPT = (
    "Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused "
    "fingers, still picture, messy background, three legs, many people in the background, walking backwards"
)

TOP_LEVEL_KEYS = frozenset({
    "schema", "job_id", "workspace", "checkpoint_dir", "base_dir", "upstream_dir", "upstream_revision",
    "inputs", "prompt", "negative_prompt", "output", "render", "metadata",
})
RENDER_KEYS = frozenset({
    "model_type", "avatar_type", "use_loudness_norm", "stage_1", "resolution", "num_frames",
    "num_cond_frames", "num_segments", "num_inference_steps", "text_guidance_scale",
    "audio_guidance_scale", "use_distill", "fps", "save_fps", "audio_stride", "mix_steps", "mix_alpha",
    "lora_path", "lora_multiplier", "use_int8", "use_fp8", "compile_dit", "compile_vae",
    "ref_img_index", "mask_frame_range", "seed", "generate_duration", "audio_process_duration",
    "total_frames",
})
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


class _Cancelled(BaseException):
    """Raised from the SIGTERM/SIGINT handler so cleanup (partial file, ffmpeg) runs."""


# ------------------------------------------------------------------------------------------ protocol


class Protocol:
    """Writes JSON lines to the saved original stdout fd; everything else goes to stderr."""

    def __init__(self, fd: int):
        self.fd = fd

    def send(self, obj: dict[str, Any]) -> None:
        data = (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            view = memoryview(data)
            while view:
                n = os.write(self.fd, view)
                if n <= 0:
                    break
                view = view[n:]
        except (BrokenPipeError, OSError):
            # The adapter went away; nothing useful left to say.
            pass

    def progress(self, progress: float, stage: str = "") -> None:
        try:
            p = float(progress)
        except (TypeError, ValueError):
            p = 0.0
        if not math.isfinite(p):
            p = 0.0
        self.send({"type": "progress", "progress": max(0.0, min(1.0, p)), "stage": str(stage)})

    def result(self, result: dict[str, Any]) -> None:
        self.send({"type": "result", "result": result})

    def error(self, kind: str, message: str, traceback: Optional[str] = None) -> None:
        event: dict[str, Any] = {"type": "error", "kind": kind, "error": message}
        if traceback:
            event["traceback"] = traceback[-MAX_STDERR_TRACEBACK:]
        self.send(event)


def _open_protocol() -> Protocol:
    """Save the original stdout fd for JSON lines and redirect all other stdout output to stderr."""
    try:
        sys.stdout.flush()
    except Exception:
        pass
    proto_fd = os.dup(1)
    try:
        os.set_inheritable(proto_fd, False)
    except (AttributeError, OSError):
        pass
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    sys.stdout = sys.stderr
    return Protocol(proto_fd)


# ------------------------------------------------------------------------------------------ config


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _opt_str(obj: dict[str, Any], key: str) -> str:
    v = obj.get(key)
    if not isinstance(v, str) or not v.strip():
        raise ValueError(f"job config field {key!r} must be a non-empty string, got {v!r}")
    return v


def _req_int(obj: dict[str, Any], key: str, *, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    v = obj.get(key)
    if not _is_int(v):
        raise ValueError(f"render.{key} must be an integer, got {v!r}")
    if lo is not None and v < lo:
        raise ValueError(f"render.{key} must be >= {lo}, got {v}")
    if hi is not None and v > hi:
        raise ValueError(f"render.{key} must be <= {hi}, got {v}")
    return int(v)


def _req_float(obj: dict[str, Any], key: str, *, lo: Optional[float] = None,
               hi: Optional[float] = None) -> float:
    v = obj.get(key)
    if not _is_num(v):
        raise ValueError(f"render.{key} must be a number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"render.{key} must be finite, got {v!r}")
    if lo is not None and f < lo - 1e-12:
        raise ValueError(f"render.{key} must be >= {lo}, got {f}")
    if hi is not None and f > hi + 1e-12:
        raise ValueError(f"render.{key} must be <= {hi}, got {f}")
    return f


def _req_bool(obj: dict[str, Any], key: str) -> bool:
    v = obj.get(key)
    if not isinstance(v, bool):
        raise ValueError(f"render.{key} must be a boolean, got {v!r}")
    return v


def total_frames_for(segments: int) -> int:
    return COND_FRAMES + (SEG_FRAMES - COND_FRAMES) * segments


def continuation_steps(steps: int, use_distill: bool) -> int:
    """Denoise iterations upstream runs for a continuation (generate_avc) segment."""
    if use_distill:
        return 8
    above = int(math.floor((max(1, steps) - 1) * 0.5 / 0.999 + 1e-9)) + 1
    above = max(1, min(max(1, steps), above))
    return above + 10


def validate_job_config(cfg: Any) -> dict[str, Any]:
    """Pure validation of one job JSON document. Returns a normalized deep copy; no filesystem access."""
    if not isinstance(cfg, dict):
        raise ValueError(f"job config must be a JSON object, got {type(cfg).__name__}")
    extra = sorted(set(cfg) - TOP_LEVEL_KEYS)
    if extra:
        raise ValueError(f"unknown job config field(s): {', '.join(extra)}")
    schema = cfg.get("schema")
    if not _is_int(schema) or schema != 1:
        raise ValueError(f"job config schema must be 1, got {schema!r}")

    out = copy.deepcopy(cfg)
    for key in ("job_id", "workspace", "checkpoint_dir", "base_dir", "upstream_dir", "output"):
        _opt_str(out, key)
    revision = out.get("upstream_revision")
    if revision is not None and revision != "" and revision != UPSTREAM_REVISION:
        raise ValueError(
            f"job config upstream_revision={revision!r} does not match the pinned LongCat-Video revision "
            f"{UPSTREAM_REVISION}")

    prompt = out.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("job config field 'prompt' must be a non-empty string")
    neg = out.get("negative_prompt")
    if neg is None or (isinstance(neg, str) and not neg.strip()):
        out["negative_prompt"] = DEFAULT_NEGATIVE_PROMPT
    elif not isinstance(neg, str):
        raise ValueError(f"job config field 'negative_prompt' must be a string, got {neg!r}")

    inputs = out.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("job config field 'inputs' must be an object with image and audio")
    bad_inputs = sorted(set(inputs) - {"image", "audio"})
    if bad_inputs:
        raise ValueError(f"unsupported job input(s): {', '.join(bad_inputs)} (expected image and audio)")
    for role in ("image", "audio"):
        _opt_str(inputs, role)

    render = out.get("render")
    if not isinstance(render, dict):
        raise ValueError("job config field 'render' must be an object")
    extra_r = sorted(set(render) - RENDER_KEYS)
    if extra_r:
        raise ValueError(f"unknown render config field(s): {', '.join(extra_r)}")
    missing_r = sorted(RENDER_KEYS - set(render))
    if missing_r:
        raise ValueError(f"missing render config field(s): {', '.join(missing_r)}")

    model_type = render.get("model_type")
    if model_type != "avatar-v1.6":
        raise ValueError(f"unsupported render.model_type {model_type!r} (only 'avatar-v1.6')")
    avatar_type = render.get("avatar_type")
    if avatar_type != "avatar-v1.5":
        raise ValueError(
            f"unsupported render.avatar_type {avatar_type!r}: avatar-v1.6 is mapped internally to "
            "the upstream 'avatar-v1.5' pipeline (capsule=lora, no loudness norm)")
    if render.get("use_loudness_norm") is not False:
        raise ValueError("render.use_loudness_norm must be false for avatar-v1.6")
    stage_1 = render.get("stage_1")
    if stage_1 == "at2v":
        raise ValueError("render.stage_1='at2v' is not supported by longcat-avatar-cuda (only 'ai2v')")
    if stage_1 != "ai2v":
        raise ValueError(f"unsupported render.stage_1 {stage_1!r} (only 'ai2v')")
    resolution = render.get("resolution")
    if resolution not in ("480p", "720p"):
        raise ValueError(f"render.resolution must be '480p' or '720p', got {resolution!r}")

    if _req_int(render, "num_frames", lo=1) != SEG_FRAMES:
        raise ValueError(f"render.num_frames must be {SEG_FRAMES}, got {render.get('num_frames')!r}")
    if _req_int(render, "num_cond_frames", lo=0) != COND_FRAMES:
        raise ValueError(f"render.num_cond_frames must be {COND_FRAMES}, got {render.get('num_cond_frames')!r}")
    num_segments = _req_int(render, "num_segments", lo=1, hi=MAX_SEGMENTS)
    total_frames = _req_int(render, "total_frames", lo=1)
    if total_frames != total_frames_for(num_segments):
        raise ValueError(
            f"render.total_frames={total_frames} does not match {num_segments} segment(s) "
            f"(expected {total_frames_for(num_segments)} = 13 + 80*n)")
    gen_dur = _req_float(render, "generate_duration")
    if abs(gen_dur - total_frames / FPS) > 1e-6:
        raise ValueError(
            f"render.generate_duration={gen_dur} does not match {total_frames} frames at {FPS} fps "
            f"({total_frames / FPS})")
    aud_dur = _req_float(render, "audio_process_duration")
    if abs(aud_dur - (gen_dur + 1.0)) > 1e-6:
        raise ValueError(
            f"render.audio_process_duration={aud_dur} must be generate_duration + 1.0 ({gen_dur + 1.0})")

    if _req_int(render, "fps", lo=1) != FPS:
        raise ValueError(f"render.fps must be {FPS}")
    if _req_int(render, "save_fps", lo=1) != FPS:
        raise ValueError(f"render.save_fps must be {FPS}")
    if _req_int(render, "audio_stride", lo=1) != 1:
        raise ValueError("render.audio_stride must be 1 for the avatar-v1.6 path")
    _req_int(render, "ref_img_index", lo=0)
    _req_int(render, "mask_frame_range", lo=0)

    use_distill = _req_bool(render, "use_distill")
    steps = _req_int(render, "num_inference_steps", lo=1, hi=1000)
    tg = _req_float(render, "text_guidance_scale", lo=1.0)
    ag = _req_float(render, "audio_guidance_scale", lo=1.0)
    if use_distill:
        if steps != 8:
            raise ValueError(f"distilled mode requires num_inference_steps=8, got {steps}")
        if abs(tg - 1.0) > 1e-9 or abs(ag - 1.0) > 1e-9:
            raise ValueError(
                f"distilled mode fixes text_guidance_scale=audio_guidance_scale=1.0, got {tg}, {ag}")
    mix_steps = _req_int(render, "mix_steps", lo=0, hi=8)
    mix_alpha = _req_float(render, "mix_alpha", lo=0.0, hi=1.0)
    if mix_steps > 0 and not use_distill:
        raise ValueError("render.mix_steps > 0 requires render.use_distill=true")
    lora_path = render.get("lora_path")
    if not isinstance(lora_path, str):
        raise ValueError(f"render.lora_path must be a string, got {lora_path!r}")
    if not lora_path.strip():
        raise ValueError("render.lora_path must be a non-empty string")
    lora_mult = _req_float(render, "lora_multiplier", lo=0.0)

    use_int8 = _req_bool(render, "use_int8")
    use_fp8 = _req_bool(render, "use_fp8")
    if use_int8 and use_fp8:
        raise ValueError("render.use_fp8 cannot be combined with render.use_int8")
    if use_fp8 and model_type != "avatar-v1.6":
        raise ValueError("render.use_fp8 is calibrated only for model_type 'avatar-v1.6'")
    _req_bool(render, "compile_dit")
    _req_bool(render, "compile_vae")
    seed = _req_int(render, "seed", lo=0, hi=2**63 - 1)
    del lora_mult, seed, mix_alpha, tg, ag  # validated; used by run_generation from cfg

    meta = out.get("metadata")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("job config field 'metadata' must be an object when present")
    return out


# ------------------------------------------------------------------------------------------ filesystem preflight


def _check_weights_dir(directory: Path, label: str, *, indexes: tuple[str, ...], singles: tuple[str, ...]) -> None:
    if not directory.is_dir():
        raise ValueError(f"{label}: directory not found: {directory}")
    for name in indexes:
        idx = directory / name
        if idx.is_file():
            try:
                data = json.loads(idx.read_text(encoding="utf-8"))
            except Exception as e:
                raise ValueError(f"{label}: cannot read weight index {idx}: {e}") from e
            weight_map = data.get("weight_map") if isinstance(data, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"{label}: weight index {idx} has no weight_map")
            root = directory.resolve()
            missing: list[str] = []
            for name_in_map in sorted({str(v) for v in weight_map.values()}):
                rel = Path(name_in_map)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"{label}: unsafe shard path {name_in_map!r} in {idx.name}")
                p = (directory / rel).resolve()
                try:
                    p.relative_to(root)
                except ValueError:
                    raise ValueError(f"{label}: shard path {name_in_map!r} escapes {directory}") from None
                if not p.is_file():
                    missing.append(name_in_map)
            if missing:
                raise ValueError(
                    f"{label}: missing weight shard(s) referenced by {idx.name}: {', '.join(missing[:6])}")
            return
    for name in singles:
        if (directory / name).is_file():
            return
    safetensors = sorted(p for p in directory.glob("*.safetensors") if p.is_file())
    if len(safetensors) == 1:
        return
    if len(safetensors) > 1:
        raise ValueError(
            f"{label}: found {len(safetensors)} .safetensors files in {directory} but no weight index "
            f"({', '.join(indexes)})")
    bins = sorted(p for p in directory.glob("*.bin") if p.is_file())
    if len(bins) == 1:
        return
    raise ValueError(
        f"{label}: missing model weights in {directory} (looked for {', '.join(indexes + singles)} "
        "or a single .safetensors/.bin)")


def _reject_mlx_layout(directory: Path, label: str) -> None:
    base_like = any((directory / n).is_dir() for n in ("base_model", "base_model_int8")) \
        or (directory / "text_encoder").is_dir()
    if (directory / "code").is_dir() or (directory / "components").is_dir() \
            or ((directory / "dit").is_dir() and not base_like):
        raise ValueError(
            f"{label} {directory} looks like an MLX/quantized Shutter layout; longcat-avatar-cuda requires "
            "the official PyTorch LongCat-Video-Avatar-1.6 checkpoint layout (MLX weights are not supported)")


def preflight_job_config(cfg: Any) -> dict[str, Any]:
    """Validate the job config and check every path/file the runner will load. Returns normalized cfg."""
    out = validate_job_config(cfg)

    workspace = Path(out["workspace"]).expanduser()
    workspace.mkdir(parents=True, exist_ok=True)
    if not workspace.is_dir():
        raise ValueError(f"workspace is not a directory: {workspace}")
    out["workspace"] = str(workspace.resolve())

    for role in ("image", "audio"):
        p = Path(out["inputs"][role]).expanduser()
        if not p.is_file():
            raise ValueError(f"{role} input not found: {p}")
        out["inputs"][role] = str(p.resolve())

    output = Path(out["output"]).expanduser()
    if output.exists() and output.is_dir():
        raise ValueError(f"output path is a directory: {output}")
    output = output.resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    out["output"] = str(output)

    upstream = Path(out["upstream_dir"]).expanduser()
    missing_up = [rel for rel in UPSTREAM_REQUIRED if not (upstream / rel).is_file()]
    if missing_up:
        raise ValueError(
            f"upstream_dir {upstream} is not a LongCat-Video checkout pinned at {UPSTREAM_REVISION}: "
            f"missing {', '.join(missing_up[:4])}" + ("..." if len(missing_up) > 4 else ""))
    out["upstream_dir"] = str(upstream.resolve())

    render = out["render"]
    ckpt = Path(out["checkpoint_dir"]).expanduser()
    if not ckpt.is_dir():
        raise ValueError(f"checkpoint_dir not found: {ckpt}")
    _reject_mlx_layout(ckpt, "checkpoint")
    for rel in ("config.json", "scheduler/scheduler_config.json", "whisper-large-v3/config.json",
                "vocal_separator/Kim_Vocal_2.onnx"):
        if not (ckpt / rel).is_file():
            raise ValueError(f"checkpoint {ckpt}: missing {rel}")
    dit_sub = "base_model_int8" if render["use_int8"] else "base_model"
    dit_dir = ckpt / dit_sub
    if not (dit_dir / "config.json").is_file():
        raise ValueError(f"checkpoint {ckpt}: missing {dit_sub}/config.json")
    if render["use_int8"]:
        _check_weights_dir(
            dit_dir, f"checkpoint {ckpt} {dit_sub} (INT8 DiT)",
            indexes=("quantized_model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json",
                     "model.safetensors.index.json"),
            singles=("quantized_model.safetensors", "diffusion_pytorch_model.safetensors", "model.safetensors"))
    else:
        _check_weights_dir(
            dit_dir, f"checkpoint {ckpt} {dit_sub} (bf16 DiT)",
            indexes=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
            singles=("diffusion_pytorch_model.safetensors", "model.safetensors"))
    _check_weights_dir(
        ckpt / "whisper-large-v3", f"checkpoint {ckpt} whisper-large-v3",
        indexes=("model.safetensors.index.json", "pytorch_model.bin.index.json"),
        singles=("model.safetensors", "pytorch_model.bin"))

    if render["use_distill"]:
        if render["mix_steps"] > 0:
            for name in ("loraA", "loraB"):
                if not (ckpt / name / "lora.safetensors").is_file():
                    raise ValueError(f"checkpoint {ckpt}: mixed LoRA mode requires {name}/lora.safetensors")
        else:
            lp = Path(render["lora_path"]).expanduser()
            resolved_lora = lp if lp.is_absolute() else (ckpt / lp)
            if not resolved_lora.is_file():
                raise FileNotFoundError(f"distillation LoRA not found: {resolved_lora}")
            render["lora_path"] = str(resolved_lora.resolve())
    out["checkpoint_dir"] = str(ckpt.resolve())

    base = Path(out["base_dir"]).expanduser()
    if not base.is_dir():
        raise ValueError(f"base_dir not found: {base}")
    _reject_mlx_layout(base, "base_dir")
    tok = base / "tokenizer"
    if not (tok / "spiece.model").is_file() and not (tok / "tokenizer.json").is_file():
        raise ValueError(f"base_dir {base}: missing tokenizer/spiece.model or tokenizer/tokenizer.json")
    if not (base / "text_encoder" / "config.json").is_file():
        raise ValueError(f"base_dir {base}: missing text_encoder/config.json")
    _check_weights_dir(
        base / "text_encoder", f"base_dir {base} text_encoder",
        indexes=("model.safetensors.index.json", "pytorch_model.bin.index.json"),
        singles=("model.safetensors", "pytorch_model.bin"))
    if not (base / "vae" / "config.json").is_file():
        raise ValueError(f"base_dir {base}: missing vae/config.json")
    _check_weights_dir(
        base / "vae", f"base_dir {base} vae",
        indexes=("diffusion_pytorch_model.safetensors.index.json",),
        singles=("diffusion_pytorch_model.safetensors", "model.safetensors"))
    out["base_dir"] = str(base.resolve())
    return out


# ------------------------------------------------------------------------------------------ error classification


_OOM_MARKERS = (
    "out of memory", "outofmemoryerror", "cudaerroroutofmemory", "cudaerrormemoryallocation",
    "cuda error: out of memory", "cublas_status_alloc_failed", "cudnn_status_alloc_failed",
    "insufficient memory", "failed to allocate", "memory allocation failed",
)


def is_oom_error(err: Any) -> bool:
    """True when an exception (or its class name/message) denotes a CUDA/host OOM condition."""
    if err is None:
        return False
    parts: list[str] = []
    if isinstance(err, BaseException):
        parts.append(type(err).__name__)
        parts.append(str(err))
        cause = getattr(err, "__cause__", None)
        if cause is not None:
            parts.append(type(cause).__name__)
            parts.append(str(cause))
        for attr in ("args",):
            for item in getattr(err, attr, ()) or ():
                parts.append(str(item))
    else:
        parts.append(str(err))
    low = " ".join(parts).lower()
    if any(m in low for m in _OOM_MARKERS):
        return True
    # torch.cuda.OutOfMemoryError formats as "CUDA out of memory. Tried to allocate ..."
    return "out of memory" in low


def _oom_message(text: str) -> str:
    msg = (text or "CUDA out of memory").strip() or "CUDA out of memory"
    low = msg.lower()
    if "out of memory" not in low or "cuda" not in low:
        msg = "CUDA out of memory: " + msg
    return msg


def classify_error(err: BaseException) -> tuple[str, str]:
    """Return (kind, message) for an exception raised while running a job."""
    if isinstance(err, _Cancelled):
        return "cancelled", str(err) or "cancelled by signal"
    if is_oom_error(err):
        base = str(err).strip() or type(err).__name__
        return "oom", _oom_message(base)
    name = type(err).__name__
    msg = str(err).strip()
    if not msg:
        msg = name
    if isinstance(err, (ValueError, FileNotFoundError, json.JSONDecodeError)):
        return "config", msg
    return "runtime", f"{name}: {msg}"


# ------------------------------------------------------------------------------------------ generation


def _torch_gc(torch: Any) -> None:
    try:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    except Exception:
        pass


def run_generation(cfg: dict[str, Any], protocol: Protocol) -> dict[str, Any]:
    """Load the official checkpoint and run the exact upstream avatar-v1.6 ai2v flow.

    All heavy imports live here so the module itself stays stdlib-only and testable without torch.
    Returns the result dict (also emitted by execute()).
    """
    render = cfg["render"]
    workspace = Path(cfg["workspace"])
    checkpoint_dir = Path(cfg["checkpoint_dir"])
    base_dir = Path(cfg["base_dir"])
    upstream_dir = Path(cfg["upstream_dir"])
    input_image = cfg["inputs"]["image"]
    input_audio = cfg["inputs"]["audio"]
    output = Path(cfg["output"])
    prompt = cfg["prompt"]
    negative_prompt = cfg["negative_prompt"]

    # The adapter pins these too; enforce here so the runner is safe on its own.
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    if str(upstream_dir) not in sys.path:
        sys.path.insert(0, str(upstream_dir))

    import numpy as np
    import PIL.Image
    import torch
    import torch.distributed as dist
    from diffusers.utils import load_image
    from transformers import AutoTokenizer, UMT5EncoderModel

    from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor
    from longcat_video.audio_process.torch_utils import save_video_ffmpeg
    from longcat_video.audio_process.vocal_separator import separate_vocals
    from longcat_video.context_parallel import context_parallel_util
    from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
    from longcat_video.modules.avatar.longcat_video_dit_avatar import LongCatVideoAvatarTransformer3DModel
    from longcat_video.modules.quantization import enable_fp8_ffn, load_quantized_dit
    from longcat_video.modules.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
    from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
    from audio_separator.separator import Separator

    protocol.progress(0.01, "checking CUDA")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available: longcat-avatar-cuda requires an NVIDIA GPU with a CUDA-enabled torch build")
    device_count = int(torch.cuda.device_count())
    if device_count != 1:
        raise RuntimeError(
            "longcat-avatar-cuda supports a single visible CUDA GPU only (rank 0, world_size 1); "
            f"torch.cuda.device_count()={device_count}; set options cuda_visible_devices to one device id")
    torch.cuda.set_device(0)

    model_type = "avatar-v1.5"  # avatar-v1.6 is the v1.5 pipeline with capsule=lora and no loudness norm
    use_distill = bool(render["use_distill"])
    use_int8 = bool(render["use_int8"])
    use_fp8 = bool(render["use_fp8"])
    compile_dit = bool(render["compile_dit"])
    compile_vae = bool(render["compile_vae"])
    mix_steps = int(render["mix_steps"])
    mix_alpha = float(render["mix_alpha"])
    resolution = str(render["resolution"])
    num_segments = int(render["num_segments"])
    total_frames = int(render["total_frames"])
    num_frames = SEG_FRAMES
    num_cond_frames = COND_FRAMES
    steps = int(render["num_inference_steps"])
    text_guidance_scale = float(render["text_guidance_scale"])
    audio_guidance_scale = float(render["audio_guidance_scale"])
    save_fps = FPS
    audio_stride = 1
    seed = int(render["seed"])
    generate_duration = float(render["generate_duration"])
    audio_process_duration = float(render["audio_process_duration"])
    ref_img_index = int(render["ref_img_index"])
    mask_frame_range = int(render["mask_frame_range"])
    lora_multiplier = float(render["lora_multiplier"])

    local_rank = 0
    started = time.perf_counter()
    pg_ready = False
    output_written = False
    partial_path = output.with_name(output.stem + ".partial.mp4")

    try:
        dist.init_process_group(
            backend="nccl", timeout=datetime.timedelta(seconds=3600 * 24), rank=0, world_size=1)
        pg_ready = True
        context_parallel_util.init_context_parallel(
            context_parallel_size=1, global_rank=0, world_size=1)
        cp_split_hw = context_parallel_util.get_optimal_split(context_parallel_util.get_cp_size())

        protocol.progress(0.03, "loading base components")
        tokenizer = AutoTokenizer.from_pretrained(
            str(base_dir), subfolder="tokenizer", torch_dtype=torch.bfloat16)
        text_encoder = UMT5EncoderModel.from_pretrained(
            str(base_dir), subfolder="text_encoder", torch_dtype=torch.bfloat16)
        vae = AutoencoderKLWan.from_pretrained(
            str(base_dir), subfolder="vae", torch_dtype=torch.bfloat16)
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(checkpoint_dir), subfolder="scheduler", torch_dtype=torch.bfloat16)

        protocol.progress(0.06, "loading DiT")
        if use_int8:
            dit = load_quantized_dit(str(checkpoint_dir), subfolder="base_model_int8", cp_split_hw=cp_split_hw)
        else:
            dit = LongCatVideoAvatarTransformer3DModel.from_pretrained(
                str(checkpoint_dir), subfolder="base_model", cp_split_hw=cp_split_hw, torch_dtype=torch.bfloat16)
        dit = dit.to(local_rank)
        if use_distill:
            if mix_steps > 0:
                dmd_lora_path = str(checkpoint_dir / "loraA" / "lora.safetensors")
                opsd_lora_path = str(checkpoint_dir / "loraB" / "lora.safetensors")
                missing = [p for p in (dmd_lora_path, opsd_lora_path) if not os.path.isfile(p)]
                if missing:
                    raise FileNotFoundError(f"Mixing LoRA not found: {missing}")
                dit.load_lora(dmd_lora_path, "dmd", multiplier=1.0, lora_network_dim=128, lora_network_alpha=64)
                dit.load_lora(opsd_lora_path, "opsd", multiplier=1.0, lora_network_dim=128, lora_network_alpha=64)
                dit.enable_lora_mix("dmd", "opsd", mix_alpha, mix_steps)
            else:
                distill_lora_path = render["lora_path"]
                if not os.path.isabs(distill_lora_path):
                    distill_lora_path = os.path.join(str(checkpoint_dir), distill_lora_path)
                if not os.path.isfile(distill_lora_path):
                    raise FileNotFoundError(f"Distillation LoRA not found: {distill_lora_path}")
                dit.merge_lora(
                    distill_lora_path, lora_key="dmd", multiplier=lora_multiplier,
                    lora_network_dim=128, lora_network_alpha=64)

        if use_fp8:
            enable_fp8_ffn(dit)

        if compile_dit:
            torch._dynamo.config.cache_size_limit = 128
            torch._dynamo.config.accumulated_cache_size_limit = 1024
            for block_idx, block in enumerate(dit.blocks):
                dit.blocks[block_idx] = torch.compile(
                    block,
                    fullgraph=False,
                    dynamic=False,
                    options={
                        "triton.cudagraphs": False,
                        "epilogue_fusion": False,
                        "emulate_precision_casts": True,
                    },
                )

        protocol.progress(0.10, "loading audio models")
        audio_model_checkpoint_path = str(checkpoint_dir / "whisper-large-v3")
        audio_encoder = get_audio_encoder(audio_model_checkpoint_path, model_type).to(local_rank)
        audio_feature_extractor = get_audio_feature_extractor(audio_model_checkpoint_path, model_type)

        vocal_separator_path = str(checkpoint_dir / "vocal_separator" / "Kim_Vocal_2.onnx")
        audio_output_dir_temp = workspace / "audio_temp_file"
        audio_output_dir_temp.mkdir(parents=True, exist_ok=True)
        vocal_separator = Separator(
            output_dir=audio_output_dir_temp / "vocals",
            output_single_stem="vocals",
            model_file_dir=os.path.dirname(vocal_separator_path),
        )
        if vocal_separator.onnx_execution_provider == ["CUDAExecutionProvider"]:
            vocal_separator.onnx_execution_provider = [
                (
                    "CUDAExecutionProvider",
                    {"device_id": local_rank, "cudnn_conv_algo_search": "HEURISTIC"},
                )
            ]
        vocal_separator.load_model(os.path.basename(vocal_separator_path))

        pipe = LongCatVideoAvatarPipeline(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            vae=vae,
            scheduler=scheduler,
            dit=dit,
            audio_encoder=audio_encoder,
            audio_feature_extractor=audio_feature_extractor,
            model_type=model_type,
        )
        pipe.to(local_rank)

        if compile_vae:
            torch.backends.cudnn.benchmark = True
            pipe.vae.enable_encoder_fused_padding()
            pipe.vae.enable_encoder_cache_views()
            pipe.vae.enable_decoder_fused_padding()
            pipe.vae.enable_decoder_cache_views()
            pipe.vae.encoder = torch.compile(
                pipe.vae.encoder, fullgraph=False, dynamic=False,
                options={"triton.cudagraphs": False})
            pipe.vae.decoder = torch.compile(
                pipe.vae.decoder, fullgraph=False, dynamic=False,
                options={"triton.cudagraphs": False})

        protocol.progress(0.14, "preparing audio")
        generator = torch.Generator(device=local_rank)
        generator.manual_seed(seed)

        speech_array, sr = separate_vocals(
            vocal_separator, input_audio, duration=audio_process_duration)
        if speech_array is None or len(speech_array) == 0:
            raise ValueError("No vocal detected in the input audio")
        source_duration = len(speech_array) / sr
        added_sample_nums = math.ceil((audio_process_duration - source_duration) * sr)
        if added_sample_nums > 0:
            speech_array = np.append(speech_array, [0.0] * added_sample_nums)
        full_audio_emb = pipe.get_audio_embedding(
            speech_array, fps=save_fps * audio_stride, device=local_rank, sample_rate=sr,
            model_type=model_type, use_loudness_norm=False)
        if torch.isnan(full_audio_emb).any():
            raise ValueError("broken audio embedding with nan values")

        indices = torch.arange(2 * 2 + 1) - 2
        audio_start_idx = 0
        audio_end_idx = audio_start_idx + audio_stride * num_frames
        center_indices = torch.arange(audio_start_idx, audio_end_idx, audio_stride).unsqueeze(1) + indices.unsqueeze(0)
        center_indices = torch.clamp(center_indices, min=0, max=full_audio_emb.shape[0] - 1)
        audio_emb = full_audio_emb[center_indices][None, ...].to(local_rank)

        # ---- progress tracking across segments: denoise spans 0.06 -> 0.90
        first_expected = 8 if use_distill else steps
        cont_expected = continuation_steps(steps, use_distill)
        expected_per_segment = [first_expected] + [cont_expected] * (num_segments - 1)
        total_expected = max(1, sum(expected_per_segment))
        pstate = {"seg": 0, "k": 0, "done": 0}
        orig_step = pipe.scheduler.step

        def _tracked_step(*args: Any, **kwargs: Any) -> Any:
            out = orig_step(*args, **kwargs)
            seg = pstate["seg"]
            if 0 <= seg < num_segments:
                pstate["k"] += 1
                exp = expected_per_segment[seg]
                k = min(pstate["k"], exp)
                frac = (pstate["done"] + k) / total_expected
                protocol.progress(
                    min(0.90, 0.06 + 0.84 * frac),
                    f"segment {seg + 1}/{num_segments} denoise {k}/{exp}")
            return out

        pipe.scheduler.step = _tracked_step

        def _segment_start(seg: int) -> None:
            pstate["seg"] = seg
            pstate["k"] = 0
            pstate["done"] = sum(expected_per_segment[:seg])
            frac = pstate["done"] / total_expected
            protocol.progress(min(0.90, 0.06 + 0.84 * frac), f"segment {seg + 1}/{num_segments} start")

        def _segment_decoded(seg: int) -> None:
            done = sum(expected_per_segment[: seg + 1])
            frac = done / total_expected
            protocol.progress(min(0.92, 0.06 + 0.84 * frac), f"segment {seg + 1}/{num_segments} decoded")

        _segment_start(0)
        image = load_image(input_image)
        output_tuple = pipe.generate_ai2v(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            resolution=resolution,
            num_frames=num_frames,
            num_inference_steps=steps,
            text_guidance_scale=text_guidance_scale,
            audio_guidance_scale=audio_guidance_scale,
            output_type="both",
            generator=generator,
            audio_emb=audio_emb,
            use_distill=use_distill,
        )
        output_frames, latent = output_tuple
        output_frames = output_frames[0]
        video_array = (output_frames * 255).astype(np.uint8)
        video = [PIL.Image.fromarray(img) for img in video_array]
        del output_frames
        _segment_decoded(0)
        _torch_gc(torch)

        width, height = video[0].size
        current_video = video
        ref_latent = latent[:, :, :1].clone()
        total = len(video_array) + max(0, num_segments - 1) * (num_frames - num_cond_frames)
        if total != total_frames:
            raise RuntimeError(f"internal frame count mismatch: {total} != {total_frames}")
        all_generated_frames = np.empty((total_frames, height, width, 3), dtype=np.uint8)
        generated_frame_count = len(video_array)
        all_generated_frames[:generated_frame_count] = video_array

        for segment_idx in range(1, num_segments):
            _segment_start(segment_idx)
            audio_start_idx = audio_start_idx + audio_stride * (num_frames - num_cond_frames)
            audio_end_idx = audio_start_idx + audio_stride * num_frames
            center_indices = (torch.arange(audio_start_idx, audio_end_idx, audio_stride).unsqueeze(1)
                              + indices.unsqueeze(0))
            center_indices = torch.clamp(center_indices, min=0, max=full_audio_emb.shape[0] - 1)
            audio_emb = full_audio_emb[center_indices][None, ...].to(local_rank)

            output_tuple = pipe.generate_avc(
                video=current_video,
                video_latent=latent,
                prompt=prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_frames=num_frames,
                num_cond_frames=num_cond_frames,
                num_inference_steps=steps,
                text_guidance_scale=text_guidance_scale,
                audio_guidance_scale=audio_guidance_scale,
                generator=generator,
                output_type="both",
                use_kv_cache=(mix_steps == 0),
                offload_kv_cache=False,
                enhance_hf=(not use_distill),
                audio_emb=audio_emb,
                ref_latent=ref_latent,
                ref_img_index=ref_img_index,
                mask_frame_range=mask_frame_range,
                use_distill=use_distill,
            )
            output_frames, latent = output_tuple
            output_frames = output_frames[0]
            new_video_array = (output_frames * 255).astype(np.uint8)
            new_video = [PIL.Image.fromarray(img) for img in new_video_array]
            del output_frames

            appended_frames = new_video_array[num_cond_frames:]
            next_frame_count = generated_frame_count + len(appended_frames)
            all_generated_frames[generated_frame_count:next_frame_count] = appended_frames
            generated_frame_count = next_frame_count
            current_video = new_video
            _segment_decoded(segment_idx)
            _torch_gc(torch)

        protocol.progress(0.94, "encoding video")
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            partial_path.unlink()
        except FileNotFoundError:
            pass
        frames_tensor = torch.from_numpy(all_generated_frames[:generated_frame_count])
        partial_base = str(output.with_name(output.stem + ".partial"))
        save_video_ffmpeg(frames_tensor, partial_base, input_audio, fps=save_fps, quality=10)
        del frames_tensor
        if not partial_path.is_file() or partial_path.stat().st_size <= 0:
            raise RuntimeError(f"ffmpeg did not produce a video file at {partial_path}")
        os.replace(partial_path, output)
        output_written = True
        protocol.progress(1.0, "saved")

        peak_bytes = 0
        try:
            peak_bytes = max(
                int(torch.cuda.max_memory_allocated()),
                int(torch.cuda.max_memory_reserved()),
            )
        except Exception:
            peak_bytes = 0
        seconds = time.perf_counter() - started
        result = {
            "output": str(output),
            "frames": int(generated_frame_count),
            "width": int(width),
            "height": int(height),
            "fps": int(save_fps),
            "segments": int(num_segments),
            "seed": int(seed),
            "resolution": resolution,
            "peak_bytes": int(max(0, peak_bytes)),
            "seconds": round(float(seconds), 3),
        }
        return result
    except BaseException:
        if not output_written:
            try:
                partial_path.unlink()
            except Exception:
                pass
        raise
    finally:
        if pg_ready:
            try:
                if dist.is_initialized():
                    dist.destroy_process_group()
            except Exception:
                pass
        _torch_gc(torch)


# ------------------------------------------------------------------------------------------ entrypoint


def _install_signal_handlers() -> dict[int, Any]:
    prev: dict[int, Any] = {}

    def _handler(signum: int, frame: Any) -> None:
        raise _Cancelled(f"cancelled by signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev[sig] = signal.getsignal(sig)
            signal.signal(sig, _handler)
        except (ValueError, OSError):
            pass
    return prev


def _restore_signal_handlers(prev: dict[int, Any]) -> None:
    for sig, handler in prev.items():
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError, TypeError):
            pass


def execute(job_path: str, protocol: Protocol) -> int:
    """Run one job file end to end; returns the process exit code (0 ok, 2 config error, 1 other)."""
    try:
        raw = Path(job_path).expanduser().read_text(encoding="utf-8")
        cfg_data = json.loads(raw)
    except Exception as exc:
        protocol.error("config", f"cannot read job config {job_path}: {exc}", traceback.format_exc())
        return 2

    try:
        cfg = preflight_job_config(cfg_data)
    except Exception as exc:
        kind, msg = classify_error(exc)
        if kind != "config":
            kind = "config"
        protocol.error(kind, msg, traceback.format_exc())
        return 2

    prev = _install_signal_handlers()
    try:
        result = run_generation(cfg, protocol)
    except BaseException as exc:
        kind, msg = classify_error(exc)
        tb = traceback.format_exc()
        protocol.error(kind, msg, traceback=tb)
        if kind == "cancelled":
            return 143
        if kind == "config":
            return 2
        return 1
    else:
        if not isinstance(result, dict) or "output" not in result:
            protocol.error("runtime", f"runner produced an invalid result: {result!r}")
            return 1
        protocol.result(result)
        return 0
    finally:
        _restore_signal_handlers(prev)


def main(argv: Optional[list[str]] = None) -> int:
    protocol = _open_protocol()
    parser = argparse.ArgumentParser(
        prog="longcat_cuda_runner.py",
        description="Isolated LongCat-Video-Avatar 1.6 CUDA runner (single GPU; JSON-lines protocol on stdout).",
    )
    parser.add_argument("--job", required=True, help="path to the job JSON written by the adapter")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 0
        if code != 0:
            protocol.error("config", "invalid runner arguments (expected --job PATH)")
            return 2
        return 0
    return execute(args.job, protocol)


if __name__ == "__main__":
    sys.exit(main())
