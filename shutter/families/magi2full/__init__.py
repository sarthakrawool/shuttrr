"""Full MAGI-2 (Sand AI 482B MoE, 40 layers, 256 experts top-8) on MLX with SSD expert streaming.

Family metadata, 64 GB-safe defaults, path resolution and the memory estimate shared by the adapter,
the catalog and the request-options endpoint. Stdlib only: the MLX / torch engine is imported lazily
inside the pipeline so tests and catalog queries work without the 284 GB weights.

The weights live in ``~/.shutter/models/MAGI-2-MLX-mxfp4`` (AbusedCookies/MAGI-2-MLX-mxfp4):
the transformer shards at the folder root (``manifest.json``, ``adapters.safetensors``,
``layer_XX_dense.safetensors``, ``layer_XX_experts.safetensors``) and the companions under
``companions/`` (``text_encoder/`` Qwen3.5-27B 4-bit, ``turbo_vae/``, ``vae/Wan2.2_VAE.pth``,
``ear_vae/``, ``upstream/`` SandAI-org/MAGI-2 reference code, ``loras/``).
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Optional

GB = 1024**3

#: catalog folder and config folder name
MODEL_FOLDER = "MAGI-2-MLX-mxfp4"
#: request defaults (engine defaults: 16 steps, no CFG, 12.5 fps; 360p 16:9)
DEFAULT_WIDTH, DEFAULT_HEIGHT = 640, 352
DEFAULT_FPS = 12.5
DEFAULT_STEPS = 16
DEFAULT_SECONDS = 5.0
DEFAULT_SEED = 42
#: the engine supports 12.5 and 25 fps, and these resolutions / aspect ratios
FPS_CHOICES = (12.5, 25.0)
RESOLUTIONS = ("360p", "540p", "720p")
ASPECT_RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "360p": {
        "16:9": (640, 352),
        "9:16": (352, 640),
        "4:3": (576, 432),
        "3:4": (432, 576),
        "1:1": (480, 480),
        "21:9": (768, 320),
    },
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
MIN_SIDE, MAX_SIDE = 128, 1472
SIZE_MULTIPLE = 16
MIN_SECONDS, MAX_SECONDS = 0.25, 15.0
MAX_STEPS = 100
#: VAE stride (temporal, height, width)
VAE_STRIDE = (4, 16, 16)
CHUNK_MIN = 256
CHUNK_MAX = 65536
#: minimum machine memory the model can run in; the engine smoke fit in 64 GB with resident_layers 0
MIN_MEMORY_GB = 64

# ---- memory model (bytes; from the model manifest and the engine README) -------------------------
#: manifest.json total_dense_bytes (adapters + 40 dense layers, before in-memory quantization)
DENSE_BYTES = 37_373_275_522
#: one MoE expert layer (246_423_769_852 / 36)
EXPERT_LAYER_BYTES = 6_845_104_718
EXPERT_LAYERS = 36
#: dense weights resident in RAM after model.quantize_dense_in_memory: ~37 GB -> ~19-20 GB (8-bit),
#: ~11 GB (4-bit); engine GroupedLinear docstring: "halve dense weight RAM (~37 GB -> ~19 GB)"
DENSE_RESIDENT_BYTES = {16: 37_400_000_000, 8: 20_600_000_000, 4: 11_300_000_000}
#: the streamer's single reusable F_NOCACHE staging buffer (one expert shard) + 1-2 bundles in flight
TEXT_ENCODER_STAGE_BYTES = 18_500_000_000   # Qwen3.5-27B 4-bit (~16 GB) + prompt activations
MEDIA_ENCODE_STAGE_BYTES = 5_500_000_000    # Wan2.2 VAE fp32 first frame / references (i2v / r2v only)
DECODE_BASE_BYTES = 3_500_000_000           # TurboVAED / Wan VAE + EAR-VAE decode + frames
#: leave this much of what macOS can give for browser/apps when judging a configuration safe
SAFE_MARGIN_BYTES = 4 * GB
MACOS_BASELINE_BYTES = 3 * GB
#: catalog/defaults: above these machine sizes the adapter pins more MoE layers and uses larger chunks
_RESIDENT_AUTO = ((96 * GB, 0), (192 * GB, 4))
_RESIDENT_AUTO_BIG = 8


# ---- geometry: the engine's latent length rules (engine/pipeline.py latent_lengths) --------------

def snap_frames(frames: float) -> float:
    return round(frames) if abs(frames - round(frames)) <= 1e-6 else float(frames)


def tail_frames(fps: float) -> int:
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int = VAE_STRIDE[0]) -> tuple[int, int]:
    """(video latent frames, audio latent frames) for a clip, identical to the engine's rule."""
    if seconds <= 0 or seconds != seconds or seconds == float("inf"):
        raise ValueError("duration must be positive and finite")
    tail = tail_frames(fps)
    video = max(1, math.ceil((snap_frames(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    audio = max(1, math.ceil(clip * 44100 / 1024))
    return video, audio


def output_frames(seconds: float, fps: float, stride: int = VAE_STRIDE[0]) -> int:
    """Pixel frames the decoder returns (1 + stride per latent frame, plus the 25 fps tail frame)."""
    video, _audio = latent_lengths(seconds, fps, stride)
    return 1 + stride * (video - 1) + tail_frames(fps)


def sequence_tokens(width: int, height: int, seconds: float, fps: float, *,
                    text_tokens: int = 256) -> int:
    """Transformer sequence length: video + audio + text tokens."""
    video, audio = latent_lengths(seconds, fps)
    v = video * (height // VAE_STRIDE[1]) * (width // VAE_STRIDE[2])
    return int(v + audio + max(0, int(text_tokens)))


# ---- 64 GB-safe defaults ---------------------------------------------------------------------------

def default_resident_layers(total_bytes: int) -> int:
    """MoE layers pinned in RAM: 0 on a 64 GB Mac (the engine's 64 GB advice), 4 on 128 GB, 8 above."""
    if not total_bytes:
        return 0
    for limit, count in _RESIDENT_AUTO:
        if total_bytes < limit:
            return count
    return _RESIDENT_AUTO_BIG


def default_dense_bits() -> int:
    """8-bit dense linears: the engine's default, shrinking the resident 37 GB of dense weights to ~20 GB."""
    return 8


def chunk_defaults(total_bytes: int) -> tuple[int, int]:
    """(moe_token_chunk, mhc_token_chunk): 64 GB-safe sizes on 64 GB Macs, wider where there is more RAM."""
    if not total_bytes or total_bytes < 96 * GB:
        return 4096, 4096
    if total_bytes < 192 * GB:
        return 8192, 8192
    return 16384, 8192


def dense_bytes(dense_bits: int) -> int:
    return int(DENSE_RESIDENT_BYTES.get(int(dense_bits), DENSE_BYTES))


def stream_slots_bytes(resident_layers: int) -> int:
    """Streaming working memory: 2 expert bundles in flight + the reuse staging buffer, when layers stream."""
    streamed = max(0, EXPERT_LAYERS - int(resident_layers))
    if streamed <= 0:
        return 0
    bundles = 2 if streamed >= 2 else 1
    return int((bundles + 1) * EXPERT_LAYER_BYTES)


def estimate_breakdown(width: int, height: int, seconds: float, fps: float, *,
                       steps: int = DEFAULT_STEPS,
                       resident_layers: int = 0,
                       dense_bits: int = 8,
                       moe_token_chunk: int = 4096,
                       mhc_token_chunk: int = 4096,
                       has_media: bool = False) -> dict[str, int]:
    """Stage-by-stage memory estimate (bytes) for one request.

    denoise = resident dense + pinned MoE layers + streaming slots + token/chunk activations;
    load    = full BF16 dense weights before in-memory quantization + pinned layers;
    text    = Qwen3.5-27B 4-bit; decode = VAEs + decoded frames; media = first-frame/reference encode.
    """
    tokens = sequence_tokens(width, height, seconds, fps)
    frames = output_frames(seconds, fps)
    pixels = frames * int(width) * int(height)
    dense = dense_bytes(dense_bits)
    pinned = int(EXPERT_LAYER_BYTES) * max(0, min(EXPERT_LAYERS, int(resident_layers)))
    slots = stream_slots_bytes(resident_layers)
    activation = int(tokens * 196_000 + int(mhc_token_chunk) * 700_000
                     + int(moe_token_chunk) * 260_000 + 1.5 * GB)
    denoise = int(dense + pinned + slots + activation)
    load = int(DENSE_BYTES + pinned + 200_000_000)
    text = int(TEXT_ENCODER_STAGE_BYTES)
    media = int(MEDIA_ENCODE_STAGE_BYTES + pixels * 2) if has_media else 0
    decode = int(DECODE_BASE_BYTES + pixels * 4)
    peak = max(denoise, load, text, media, decode)
    return {
        "tokens": int(tokens), "frames": int(frames),
        "dense_bytes": int(dense), "pinned_bytes": pinned, "stream_bytes": int(slots),
        "activation_bytes": int(activation), "denoise_bytes": denoise, "load_bytes": load,
        "text_bytes": text, "media_bytes": media, "decode_bytes": decode,
        "peak_bytes": int(peak),
    }


def peak_bytes(width: int, height: int, seconds: float, fps: float, *, steps: int = DEFAULT_STEPS,
               resident_layers: int = 0, dense_bits: int = 8, moe_token_chunk: int = 4096,
               mhc_token_chunk: int = 4096, has_media: bool = False) -> int:
    return estimate_breakdown(width, height, seconds, fps, steps=steps, resident_layers=resident_layers,
                              dense_bits=dense_bits, moe_token_chunk=moe_token_chunk,
                              mhc_token_chunk=mhc_token_chunk, has_media=has_media)["peak_bytes"]


def safe_budget_bytes(total_bytes: int) -> int:
    """What a request may estimate up to on a Mac with `total_bytes`: total - macOS - apps margin."""
    return max(0, int(total_bytes) - MACOS_BASELINE_BYTES - SAFE_MARGIN_BYTES)


# ---- engine speed model (for catalog time estimates; phase 2 replaces it with measurements) ------
#: engine smoke (128 GB M5 Max, 8 resident, 28 streamed): 191.66 GB read at 3.11 GB/s
SSD_GB_PER_SEC = 3.11
#: text encode + DiT load + decode fixed overhead (seconds, rough; measured in phase 2)
FIXED_OVERHEAD_S = 60.0


def streamed_layers(resident_layers: int) -> int:
    return max(0, EXPERT_LAYERS - max(0, min(EXPERT_LAYERS, int(resident_layers))))


def seconds_per_step(resident_layers: int = 0) -> float:
    """Rough floor per denoise step: every streamed MoE layer is read from the SSD once per forward."""
    return round(streamed_layers(resident_layers) * EXPERT_LAYER_BYTES / (SSD_GB_PER_SEC * 1e9), 1)


def estimated_seconds(steps: int, resident_layers: int = 0) -> float:
    return round(FIXED_OVERHEAD_S + max(1, int(steps)) * seconds_per_step(resident_layers), 1)


# ---- paths -----------------------------------------------------------------------------------------

def _companions_root(d: Path) -> Path:
    comp = d / "companions"
    return comp if comp.is_dir() else d


def upstream_dir(model_dir: str | Path) -> Optional[Path]:
    """The SandAI-org/MAGI-2 reference code folder (holds the `inference` package), or None."""
    d = Path(model_dir).expanduser()
    comp = _companions_root(d)
    for cand in (comp / "upstream", d / "upstream", d, comp):
        if (cand / "inference").is_dir():
            return cand.resolve()
    return None


def resolve_paths(model_dir: str | Path) -> dict[str, Optional[str]]:
    """Absolute engine paths for a Shuttrr MAGI-2 full folder, or the CLI's base_mxfp4 layout."""
    d = Path(model_dir).expanduser().resolve()
    base = d
    if not (d / "manifest.json").is_file() and (d / "base_mxfp4" / "manifest.json").is_file():
        base = d / "base_mxfp4"
    comp = _companions_root(d)
    stats = base / "audio_latent_stats.safetensors"
    if not stats.is_file() and (d / "audio_latent_stats.safetensors").is_file():
        stats = d / "audio_latent_stats.safetensors"
    up = upstream_dir(d)
    return {
        "root": str(d),
        "base_dir": str(base),
        "text_encoder_dir": str(comp / "text_encoder"),
        "turbo_vae_dir": str(comp / "turbo_vae"),
        "wan_vae_path": str(comp / "vae" / "Wan2.2_VAE.pth"),
        "ear_vae_dir": str(comp / "ear_vae"),
        "audio_latent_stats_path": str(stats),
        "upstream_dir": str(up) if up else None,
        "loras_dir": str(comp / "loras"),
    }


def install_import_paths(paths: dict[str, Optional[str]]) -> str:
    """Put the upstream MAGI-2 code (`inference` package) on sys.path; return its folder."""
    up = paths.get("upstream_dir")
    if not up:
        raise FileNotFoundError(
            "MAGI-2 upstream reference code not found (expected companions/upstream/inference); "
            "clone SandAI-org/MAGI-2 into companions/upstream")
    if up not in sys.path:
        sys.path.insert(0, up)
    return up


def missing_parts(model_dir: str | Path) -> list[str]:
    """Plain descriptions of what a folder lacks to be a complete full MAGI-2 build."""
    d = Path(model_dir).expanduser()
    out: list[str] = []
    if not d.is_dir():
        return [f"folder not found: {d}"]
    paths = resolve_paths(d)
    base = Path(paths["base_dir"] or d)
    manifest = base / "manifest.json"
    if not manifest.is_file():
        out.append("no manifest.json")
    else:
        try:
            man = json.loads(manifest.read_text(encoding="utf-8"))
            shards = list(man.get("dense_shards") or []) + [p for p in (man.get("expert_shards") or {}).values()]
            missing = [str(p) for p in shards if not (base / str(p)).is_file()]
            if missing:
                shown = ", ".join(missing[:3]) + (f", ... ({len(missing)} in all)" if len(missing) > 3 else "")
                out.append(f"{len(missing)} weight shards not downloaded yet ({shown})")
        except Exception as e:  # noqa: BLE001
            out.append(f"unreadable manifest.json ({e})")
    if not (base / "adapters.safetensors").is_file():
        out.append("no adapters.safetensors")
    if not (base / "audio_latent_stats.safetensors").is_file() and not (
            d / "audio_latent_stats.safetensors").is_file():
        out.append("no audio_latent_stats.safetensors")
    comp = _companions_root(d)
    te = comp / "text_encoder"
    if not te.is_dir():
        out.append("no companions/text_encoder/ folder")
    elif not (te / "config.json").is_file():
        out.append("no companions/text_encoder/config.json")
    elif not list(te.glob("*.safetensors")) and not (te / "model.safetensors.index.json").is_file():
        out.append("no text encoder weights in companions/text_encoder/")
    tv = comp / "turbo_vae"
    if not tv.is_dir():
        out.append("no companions/turbo_vae/ folder")
    elif not (tv / "model.safetensors").is_file():
        out.append("no companions/turbo_vae/model.safetensors")
    ear = comp / "ear_vae"
    if not ear.is_dir():
        out.append("no companions/ear_vae/ folder")
    elif not (ear / "pretrained_weight" / "ear_vae_44k.pyt").is_file():
        out.append("no companions/ear_vae/pretrained_weight/ear_vae_44k.pyt")
    if not (comp / "vae" / "Wan2.2_VAE.pth").is_file():
        out.append("no companions/vae/Wan2.2_VAE.pth")
    if upstream_dir(d) is None:
        out.append("no upstream MAGI-2 code (companions/upstream/inference)")
    return out


def is_checkpoint(model_dir: str | Path) -> bool:
    return not missing_parts(model_dir)


# ---- LoRA inspection (header only, no torch / mlx needed) -----------------------------------------

def lora_info(path: str | Path) -> dict[str, Any]:
    """Read a safetensors LoRA's header: tensor counts, rank/alpha metadata, grouped (3-D) modality tensors."""
    p = Path(path).expanduser()
    with open(p, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"not a safetensors LoRA file: {p}")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > 512 * 1024 * 1024:
            raise ValueError(f"bad safetensors header in {p}")
        header = json.loads(f.read(n).decode("utf-8"))
    meta = header.pop("__metadata__", None) or {}
    keys = sorted(header)
    a_keys = [k for k in keys if k.endswith(".lora_A") or k.endswith(".lora_A.weight")]
    b_keys = [k for k in keys if k.endswith(".lora_B") or k.endswith(".lora_B.weight")]
    alpha_keys = [k for k in keys if k.endswith(".alpha")]
    grouped = [k for k in a_keys + b_keys if len(header[k].get("shape") or []) == 3]
    try:
        rank = int(float(meta.get("lora_rank") or 0)) or None
    except (TypeError, ValueError):
        rank = None
    try:
        alpha = float(meta.get("lora_alpha") or 0) or None
    except (TypeError, ValueError):
        alpha = None
    return {
        "path": str(p), "tensors": len(keys), "lora_a": len(a_keys), "lora_b": len(b_keys),
        "alpha_tensors": len(alpha_keys), "pairs": min(len(a_keys), len(b_keys)),
        "grouped_tensors": len(grouped), "rank": rank, "alpha": alpha, "metadata": dict(meta),
    }
