"""Models Shuttrr can fetch by itself, the download that fetches them, and the checks behind `shutter doctor`.

A download is one `shutter download <id>` process. It writes its progress to `<home>/downloads/<id>.json` once a
second, so the engine, the app and the dashboard only ever read a small file. An interrupted download picks up
where it stopped (Hugging Face keeps the partial files). When it finishes, the model is written into config.json
with settings that suit this Mac's memory.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from shutter.core import host
from shutter.core.config import Config
from shutter.core.pinned_files import FASTH3_BF16, FASTH3_Q4, DRAMA3_Q8, H3IMAGE_Q8, KANDINSKY_ISR, KANDINSKY_VSR, MAGI2_PREVIEW, WAN5B_Q8, WAN13_BF16_TE, WAN13_Q8_TE, ZIMAGE_Q8, QWEN_EDIT_Q6_SRC, QWEN_EDIT_LIGHTNING, QWEN_EDIT_SKIN, FASTH3_OMNI, QWEN_IMG21_Q4
from shutter.families.h3image import smoothvae as SV

GB = 1024**3

__all__ = ["CATALOG", "catalog_rows", "download", "cancel", "read_state", "preset_for", "doctor", "DownloadError",
           "register_build"]

RUNNING = ("downloading", "converting")

#: a Wan build's text encoder: text_encoder/ (bf16) or text_encoder_q8/ (8-bit); either one makes the build complete
WAN_TE = ("text_encoder_q8", "text_encoder")

# Folders that hold the model itself. `code/` is the MLX port the adapter imports.
CATALOG: dict[str, dict[str, Any]] = {
    "longcat-avatar-1.6-8bit": {
        "name": "LongCat Video Avatar 1.6",
        "summary": "Talking video of a person from a photo and a voice.",
        "kind": "video",
        "adapter": "longcat-avatar",
        "repo": "SarthakRawool/LongCat-Video-Avatar-1.6-MLX-8bit-LowMem",
        "folder": "LongCat-Video-Avatar-1.6-MLX-8bit-LowMem",
        "size_gb": 37.5,
        "min_memory_gb": 24,
        # Hard minimum: below 24 GB the lowest step (12.3 GB measured) leaves almost nothing for macOS and apps,
        # so the catalog says "Doesn't fit" whatever the estimate (classify_fit).
        "min_total_gb": 24,
        "needs": ["mlx>=0.31", "safetensors>=0.4", "huggingface_hub>=0.34", "transformers>=4.48", "sentencepiece",
                  "librosa", "Pillow", "imageio", "imageio-ffmpeg", "ftfy", "pyloudnorm"],
        "check_files": ["dit", "text_encoder", "vae", "code/longcat_video_avatar/generation.py"],
    },
}


# Wan 2.1 T2V 1.3B: a published Shuttrr build (8-bit DiT, Wan's own umT5 + tokenizer + VAE), downloaded as is.
# On a Mac with under 24 GB it is the recommended first model ("starter"); `sample` is the request "Try a sample"
# sends (sized to finish in about a minute on a 16 GB M5: measured 54 s, 6.4 GB peak).
WAN13_SHAPE = dict(dim=1536, in_dim=16, out_dim=16, ffn_dim=8960, num_layers=30)
WAN13_CHECKED = [
    {"date": "2026-11-26", "mac": "MacBook Pro M5 (Mac17,2)", "memory_gb": 16, "mlx": "0.32.5",
     "size": "320x512", "frames": 33, "steps": 20, "identical": True,
     "peaks_gb": {"resident": 6.23, "split": 6.23, "staged": 4.61, "stream_wide": 4.67, "stream_tight": 4.67},
     "seconds": {"resident": 166, "split": 153, "staged": 163, "stream_wide": 169, "stream_tight": 160}},
    {"date": "2026-11-26", "mac": "MacBook Pro M5 (Mac17,2)", "memory_gb": 16, "mlx": "0.32.5",
     "size": "480x832", "frames": 33, "steps": 30, "vae_tile": True,
     "peaks_gb": {"staged": 6.93}, "seconds": {"staged": 676},
     "stopped": ["stream_wide", "stream_tight"]},
]
CATALOG["wan2.1-t2v-1.3b-8bit"] = {
    "name": "Wan 2.1 Text to Video 1.3B",
    "summary": "Short video clips from a text prompt.",
    "kind": "video",
    "adapter": "wan", "family": "wan", "variant": "wan2.1-t2v-1.3b",
    "repo": "SarthakRawool/Wan2.1-T2V-1.3B-MLX-8bit-LowMem",
    "folder": "Wan2.1-T2V-1.3B-MLX-8bit-LowMem",
    "size_gb": 12.3,          # GiB, the published repo (set from the pinned file list below)
    "min_memory_gb": 16,
    "shape": WAN13_SHAPE,
    "starter": True,
    "checked_on": WAN13_CHECKED,
    "sample": {"prompt": "A red fox running through fresh snow in a pine forest, morning light, cinematic",
               "width": 512, "height": 320, "frames": 17, "steps": 12, "seed": 42},
    "needs": ["mlx>=0.31", "safetensors>=0.4", "huggingface_hub>=0.34", "transformers>=4.48",
              "sentencepiece", "Pillow", "imageio", "imageio-ffmpeg", "ftfy"],
    "check_files": ["shuttrr.json", "dit", WAN_TE, "tokenizer", "vae"],
    # exactly this revision is fetched and checked; a copy of an earlier one (bf16 text encoder) still counts
    "revision": WAN13_Q8_TE["revision"], "files": WAN13_Q8_TE["files"],
    "legacy": [WAN13_BF16_TE],
}
if WAN13_Q8_TE["files"]:
    CATALOG["wan2.1-t2v-1.3b-8bit"]["size_gb"] = round(sum(f["size"] for f in WAN13_Q8_TE["files"]) / GB, 1)


# Other Wan models. No 8-bit builds of these are published yet, so a download fetches the official repo (bf16 / fp32) into
# <models>/sources/<repo> and then runs the converter into <models>/<id>-shuttrr-8bit. Source sizes are approximate
# (they include the umT5 text encoder and the VAE in their original precision). The built size and the smallest
# Mac are worked out from the model's shape (shutter.families.wan.spec) and the family's memory check, not typed in.
# Wan 2.2 TI2V 5B, the Shuttrr 8-bit build converted from the official repo. Peaks are each request's largest stage
# (denoise or decode), prompt encoded once. Mac Studio runs used an MLX memory limit and 4 steps (the peak does not
# depend on the step count); they say what a bigger Mac needs and are not used for a 16 GB Mac.
_M5 = {"mac": "MacBook Pro M5 (Mac17,2)", "chip": "Apple M5", "gpu_cores": 10, "memory_gb": 16, "mlx": "0.32.5"}
_STUDIO = {"mac": "Mac Studio M5 Max (Mac17,14)", "chip": "Apple M5 Max", "gpu_cores": 40, "memory_gb": 128}
WAN5B_CHECKED = [
    {"date": "2026-11-26", **_M5, "size": "320x512", "frames": 25, "steps": 20, "identical": True,
     "peaks_gb": {"staged": 6.34, "stream_wide": 4.34, "stream_tight": 4.34},
     "seconds": {"staged": 72, "stream_wide": 75, "stream_tight": 74},
     "note": "picture too soft at this size; resident keeps the DiT through the decode and swaps a 16 GB Mac"},
    {"date": "2026-11-26", **_M5, "size": "480x832", "frames": 49, "steps": 30, "identical": True,
     "peaks_gb": {"staged": 6.92, "stream_tight": 6.30}, "seconds": {"staged": 445, "stream_tight": 456},
     "note": "8-bit text encoder (text_encoder_q8); with the bf16 encoder: same peaks, 455 / 473 s, clip PSNR 29.1 dB "
             "/ SSIM 0.966 between the two"},
    {"date": "2026-11-26", **_M5, "size": "480x832", "frames": 121, "steps": 30,
     "peaks_gb": {"stream_tight": 6.33}, "seconds": {"stream_tight": 1354}},
    {"date": "2026-11-26", **_M5, "size": "832x480", "frames": 25, "steps": 30, "image": True,
     "peaks_gb": {"stream_tight": 6.85}, "seconds": {"stream_tight": 259}},
    # base chips with 24 GB or more: 704x1280 x 49 frames, 30 steps, tiled decode (about 21 min on a base M5)
    {"date": "2026-11-26", **_M5, "size": "704x1280", "frames": 49, "steps": 30, "vae_tile": True,
     "peaks_gb": {"stream_tight": 5.86}, "seconds": {"stream_tight": 1259},
     "note": "8-bit text encoder; swap went down during the run (other apps open)"},
    {"date": "2026-11-26", **_M5, "size": "704x1280", "frames": 49, "steps": 20, "vae_tile": True,
     "peaks_gb": {"stream_tight": 5.86}, "seconds": {"stream_tight": 987}},
    # the 16 GB default since the quality check (480x832 looked soft): 704x1280 x 25 frames, 30 steps, tiled decode
    {"date": "2026-11-26", **_M5, "size": "704x1280", "frames": 25, "steps": 30, "vae_tile": True,
     "peaks_gb": {"stream_tight": 5.44}, "seconds": {"stream_tight": 613},
     "note": "denoise 16.4 s/step at 2.5 GB, tiled decode 119 s; other apps open"},
    {"date": "2026-11-26", **_STUDIO, "mlx": "0.32.3",
     "size": "704x1280", "frames": 49, "steps": 50, "peaks_gb": {"resident": 16.32}, "seconds": {"resident": 548},
     "note": "quality check; 30 steps: 341 s, same peak, as sharp to the eye"},
    {"date": "2026-11-26", **_STUDIO, "mlx": "0.32.4",
     "size": "704x1280", "frames": 121, "steps": 4, "decode_s": 125, "identical": True, "memory_limit_gb": {"stream_tight": 16,
                                                                                          "staged": 16, "resident": 32},
     "peaks_gb": {"resident": 16.37, "staged": 11.74, "stream_tight": 11.34},
     "seconds_per_step": {"resident": 27.6, "staged": 27.7, "stream_tight": 28.1}},
]

_WAN_SOURCES: dict[str, dict[str, Any]] = {
    # superseded by the published build above; kept so `shutter download wan2.1-t2v-1.3b` and builds already
    # made from the official repo keep working, but not listed (hidden) unless it is installed or downloading
    "wan2.1-t2v-1.3b": {
        "name": "Wan 2.1 Text to Video 1.3B (converted here)",
        "summary": "The same model, downloaded from the official repo and converted on this Mac.",
        "source_repo": "Wan-AI/Wan2.1-T2V-1.3B", "source_size_gb": 17,
        "shape": WAN13_SHAPE, "checked_on": WAN13_CHECKED, "hidden": True,
    },
    "wan2.2-ti2v-5b": {
        "name": "Wan 2.2 Text and Image to Video 5B",
        "summary": "Video from a text prompt, or from a photo and a prompt.",
        "source_repo": "Wan-AI/Wan2.2-TI2V-5B", "source_size_gb": 34,
        "shape": dict(dim=3072, in_dim=48, out_dim=48, ffn_dim=14336, num_layers=30),
        "checked_on": WAN5B_CHECKED,
        # 16 GB M5: the model's own size, 704x1280, with the tiled decode: 25 frames (1 s at 24 fps), 30 steps
        # peaks at 5.8 GB and takes ~10 min. Below 704x1280 the picture goes soft (measured: 480x832 has about a
        # quarter of the fine detail at any step count), so a smaller size is not offered as the default.
        "small_mac_defaults": (704, 1280, 25, 30),
        "small_mac_options": {"vae_tile": True},
        "small_mac_note": ("This Mac has under {gb} GB of memory, so Wan 2.2 5B makes {h}x{w} clips of {f} frames "
                           "({steps} steps, tiled decode, about 10 minutes on a 16 GB M5) by default. 49 frames "
                           "(2 s) take about 20 minutes; smaller sizes are faster but look soft."),
        # A base M-series chip (M5, not Pro / Max / Ultra) with 24 GB or more holds the reference recipe but would
        # take over an hour per clip, so it gets a 2 s clip (about 21 min measured on a base M5, 5.9 GB peak).
        "base_chip_defaults": (704, 1280, 49, 30),
        "base_chip_options": {"vae_tile": True},
        "base_chip_note": ("This Mac has a base {chip} chip, so Wan 2.2 5B makes {h}x{w} clips of {f} frames ({steps} "
                           "steps, tiled decode) by default instead of the 5 s reference recipe, which would take over "
                           "an hour here."),
    },
    "wan2.2-t2v-a14b": {
        "name": "Wan 2.2 Text to Video A14B",
        "summary": "Best-quality video from a text prompt. Very large and slow.",
        "source_repo": "Wan-AI/Wan2.2-T2V-A14B", "source_size_gb": 126, "min_total_gb": 64,
        "shape": dict(dim=5120, in_dim=16, out_dim=16, ffn_dim=13824, num_layers=40, dual=True),
    },
    "wan2.2-i2v-a14b": {
        "name": "Wan 2.2 Image to Video A14B",
        "summary": "Brings a photo to life, guided by a prompt. Very large.",
        "source_repo": "Wan-AI/Wan2.2-I2V-A14B", "source_size_gb": 126, "min_total_gb": 64,
        "shape": dict(dim=5120, in_dim=36, out_dim=16, ffn_dim=13824, num_layers=40, dual=True),
    },
}

TEXT_ENCODER_GB = 11      # umT5-XXL in bf16, as the converter writes it


def wan_checkpoint(model_id: str):
    """A Checkpoint for a catalog Wan model, built from its shape alone (for memory checks before a download)."""
    from shutter.families.base import Checkpoint
    from shutter.families.wan.spec import WanShape

    src = _WAN_SOURCES[model_id]
    cfg = WanShape(**src["shape"]).to_config(model_id)
    return Checkpoint(path="", family="wan", variant=model_id, task=cfg["model_type"], config=cfg)


def _wan_numbers(model_id: str) -> tuple[float, int]:
    """(built size in GB, smallest Mac in GB that passes the family memory check at the lowest step)."""
    from shutter.families import family
    from shutter.families.wan.spec import WanShape, part_sizes

    ck = wan_checkpoint(model_id)
    shape = WanShape(**_WAN_SOURCES[model_id]["shape"])
    dit = shape.dit_bytes(8) * (2 if shape.dual else 1)
    vae = sum(p.total for p in part_sizes(ck.config, image_encoder=ck.task in ("i2v", "ti2v"))
              if p.role in ("decoder", "image_encoder"))
    built = (dit + TEXT_ENCODER_GB * GB + vae) / GB
    wan = family("wan")
    min_gb = next(g for g in range(1, 1025) if not wan.check_memory(ck, g * GB))
    return round(built, 1), min_gb


def _wan_entries() -> dict[str, dict[str, Any]]:
    out = {}
    for mid, src in _WAN_SOURCES.items():
        built, min_gb = _wan_numbers(mid)
        out[mid] = {
            "name": src["name"], "summary": src["summary"], "kind": "video", "adapter": "wan",
            "family": "wan", "variant": mid, "shape": dict(src["shape"]),
            "repo": src["source_repo"], "source_repo": src["source_repo"],
            "folder": f"{mid}-shuttrr-8bit",
            "source_folder": f"sources/{src['source_repo'].split('/')[-1]}",
            "needs_conversion": True,
            "size_gb": src["source_size_gb"], "size_approximate": True,
            "built_size_gb": built,
            "min_memory_gb": min_gb,
            "checked_on": list(src.get("checked_on", [])),   # Macs it was measured on; empty until it is
            **({"small_mac_defaults": tuple(src["small_mac_defaults"])} if src.get("small_mac_defaults") else {}),
            **({"small_mac_note": src["small_mac_note"]} if src.get("small_mac_note") else {}),
            **({"small_mac_options": dict(src["small_mac_options"])} if src.get("small_mac_options") else {}),
            **{k: (tuple(src[k]) if k == "base_chip_defaults" else src[k])
               for k in ("base_chip_defaults", "base_chip_options", "base_chip_note") if src.get(k)},
            "hidden": bool(src.get("hidden")),
            # never promise a big unmeasured model fits a small Mac: the A14B ones need 64 GB until measured
            **({"min_total_gb": src["min_total_gb"]} if src.get("min_total_gb") else {}),
            "needs": ["mlx>=0.31", "safetensors>=0.4", "huggingface_hub>=0.34", "transformers>=4.48",
                      "sentencepiece", "Pillow", "imageio", "imageio-ffmpeg", "ftfy"],
            "check_files": ["shuttrr.json", WAN_TE, "tokenizer", "vae"],
        }
    return out


CATALOG.update(_wan_entries())

# Wan 2.2 TI2V 5B is published as a Shuttrr build too (8-bit DiT, 8-bit umT5, Wan 2.2 VAE): a download fetches that
# pinned revision as is, with no conversion. Its shape, measurements and small-Mac defaults stay as above.
_w5 = CATALOG["wan2.2-ti2v-5b"]
for _k in ("needs_conversion", "source_folder", "size_approximate", "built_size_gb"):
    _w5.pop(_k, None)
_w5.update({
    "repo": "SarthakRawool/Wan2.2-TI2V-5B-MLX-8bit-LowMem",
    "folder": "Wan2.2-TI2V-5B-MLX-8bit-LowMem",
    "check_files": ["shuttrr.json", "dit", WAN_TE, "tokenizer", "vae"],
    "revision": WAN5B_Q8["revision"], "files": WAN5B_Q8["files"],
    "size_gb": round(sum(f["size"] for f in WAN5B_Q8["files"]) / GB, 1),
})


class DownloadError(RuntimeError):
    pass


def models_home(cfg: Config) -> Path:
    return Path(cfg.extra.get("models_dir") or os.path.join(cfg.home, "models")).expanduser()


def state_path(cfg: Config, model_id: str) -> Path:
    return Path(cfg.home) / "downloads" / f"{model_id}.json"


def total_memory() -> int:
    t = os.environ.get("SHUTTER_TEST_TOTAL_GB")      # testing: how the catalog looks on a Mac with this much memory
    if t:
        return int(float(t) * GB)
    try:
        from shutter.core.memory import default_probe
        return int(default_probe().sample().total)
    except Exception:
        return 0


def preset_for(model_id: str, total_bytes: int) -> dict[str, Any]:
    """Settings for this model on a Mac with `total_bytes` of memory: {"options", "settings", "notes"}.
    Only small Macs get anything: Fast mode already steps down to fit on the others."""
    entry = CATALOG[model_id]
    out: dict[str, Any] = {"options": {}, "settings": {}, "notes": []}
    if entry["adapter"] == "longcat-avatar" and 0 < total_bytes < 24 * GB:
        out["options"] = {"vae_bf16": True}
        out["settings"] = {"default_mode": "low_memory", "default_efficiency": 1.0}
        out["notes"] = [
            "This Mac has under 24 GB of memory, so Shuttrr uses Lowest memory and the half-size final decode.",
            "The half-size decode is not bit-identical to the full one (a 46.6 dB match).",
        ]
    elif entry.get("kind") == "image" and not entry.get("no_rungs") and 0 < total_bytes < SMALL_MAC_BYTES:
        out["notes"] = [f"This Mac has under {SMALL_MAC_BYTES // GB} GB of memory, so in Fast mode pictures use the "
                        "lowest memory step (the model is read from the SSD as it runs; the same picture, a little "
                        "slower), which leaves room for your other apps."]
    elif entry["adapter"] == "wan" and _base_chip_big_mac(entry, total_bytes):
        h, w, f, steps = entry["base_chip_defaults"]
        out["options"] = {"default_size": [h, w], "default_frames": f, "default_steps": steps,
                          **entry.get("base_chip_options", {})}
        out["notes"] = [entry.get("base_chip_note", "").format(chip=chip_info().get("name") or "M-series", h=h, w=w,
                                                                f=f, steps=steps)]
    elif entry["adapter"] == "wan" and 0 < total_bytes < SMALL_MAC_BYTES:
        h, w, f, steps = small_mac_defaults(model_id)
        out["options"] = {"default_size": [h, w], "default_frames": f, "default_steps": steps,
                          **entry.get("small_mac_options", {})}
        if entry.get("small_mac_note"):
            out["notes"] = [entry["small_mac_note"].format(gb=SMALL_MAC_BYTES // GB, h=h, w=w, f=f, steps=steps)]
        else:
            out["notes"] = [
                f"This Mac has under {SMALL_MAC_BYTES // GB} GB of memory, so Wan makes {h}x{w} clips of {f} frames "
                "by default. Short 480x832 clips work with the tiled decode (vae_tile); 81-frame 480x832 clips need "
                f"a Mac with {SMALL_MAC_BYTES // GB} GB or more.",
            ]
    return out


def small_mac_defaults(model_id: str) -> tuple[int, int, int, int]:
    """(height, width, frames, steps) a Wan model makes by default on a Mac under SMALL_MAC_BYTES: the model's own
    measured choice when it has one (`small_mac_defaults`), else the family's."""
    return tuple(CATALOG[model_id].get("small_mac_defaults") or WAN_SMALL_MAC_DEFAULTS)


SMALL_MAC_BYTES = 24 * GB


def chip_info() -> dict[str, Any]:
    """This Mac's chip ({"name", "tier", "gpu_cores"}); a function here so tests can stand in another Mac."""
    from shutter.core.chip import chip_info as _ci
    return _ci()


def _base_chip_big_mac(entry: dict[str, Any], total_bytes: int) -> bool:
    """A Mac with at least SMALL_MAC_BYTES and a base M-series chip, for a model with base-chip defaults."""
    return bool(entry.get("base_chip_defaults") and total_bytes >= SMALL_MAC_BYTES
                and chip_info().get("tier") == "base")
WAN_SMALL_MAC_DEFAULTS = (320, 512, 33, 20)     # height, width, frames, steps: measured on a 16 GB M5 (docs/WAN.md)


def _wan_estimates(shape: dict[str, Any], variant: str, h: int, w: int, f: int,
                   tiled: bool = False) -> dict[str, int]:
    """Engine memory estimate (bytes) per memory step for a Wan model of this shape, before it is downloaded."""
    from shutter.core import modes as M
    from shutter.core import parts as P
    from shutter.families.wan.spec import WanShape, part_sizes, stage_needs

    ws = WanShape(**shape)
    cfg = ws.to_config(variant)
    ps = part_sizes(cfg, image_encoder=cfg["model_type"] in ("i2v", "ti2v"))
    needs = stage_needs(cfg, h, w, f, tiled_decode=tiled)
    return {r: int(P.estimate(ps, needs, r)["peak"]) for r in M.RUNG_IDS}


def _image_estimates(model_id: str, h: int, w: int) -> dict[str, int]:
    """Engine memory estimate (bytes) per memory step for an image model, before it is downloaded."""
    if CATALOG[model_id].get("adapter") == "kandinsky-isr":
        from shutter.adapters.kandinsky_isr import KandinskyISRAdapter
        from shutter.core import modes as M
        from shutter.types import JobRequest
        f = 2 if h >= 1024 and w >= 1024 else 1
        req = JobRequest(model=model_id, params={"input_size": f"{h // f}x{w // f}", "upscale_factor": f})
        ests = KandinskyISRAdapter(model_id, Path("/nonexistent"), {}).rung_estimates(req)
        return {r: int(ests[r].peak) for r in M.RUNG_IDS}
    if CATALOG[model_id].get("adapter") == "ideogram4mlx":
        from shutter.adapters.ideogram4mlx import Ideogram4MLXAdapter
        from shutter.core import modes as M
        from shutter.types import JobRequest
        a = Ideogram4MLXAdapter(model_id, Path("/nonexistent"), {})
        ests = a.rung_estimates(JobRequest(model=model_id, prompt="x", width=w, height=h))
        return {r: int(ests[r].peak) for r in M.RUNG_IDS}
    from shutter.adapters.h3image import H3ImageAdapter
    from shutter.adapters.zimage import ZImageAdapter
    from shutter.types import JobRequest
    cls = H3ImageAdapter if CATALOG[model_id].get("adapter") == "h3-image" else ZImageAdapter
    a = cls(model_id, Path("/nonexistent"), {})
    a._parts = None
    ests = a.rung_estimates(JobRequest(model=model_id, prompt="x", width=w, height=h))
    return {r: int(v.peak) for r, v in ests.items()}


def _estimates_any(model_id: str, total_bytes: int, h: int, w: int, f: int, tiled: bool) -> dict[str, int]:
    e = CATALOG[model_id]
    if e.get("kind") == "image":
        return _image_estimates(model_id, h, w)
    if e["adapter"] == "wan":
        return _wan_estimates(e["shape"], e.get("variant", model_id), h, w, f, tiled=tiled)
    if e["adapter"] == "longcat-avatar":
        return _longcat_estimates(total_bytes)
    if e["adapter"] == "kandinsky-vsr":
        from shutter.adapters.kandinsky_vsr import KandinskyVSRAdapter, PLAN_RUNG
        from shutter.types import JobRequest
        a = KandinskyVSRAdapter(model_id, Path("/nonexistent"), {})
        req = JobRequest(model=model_id, params={"input_size": f"{h // 2}x{w // 2}", "input_frames": f})
        return {PLAN_RUNG[p]: int(a.plan_peak(req, p)) for p in PLAN_RUNG}
    if e["adapter"] == "magi2":
        return _magi2_estimates(total_bytes, h, w)
    if e["adapter"] == "magi2full":
        from shutter.families.magi2full import (
            chunk_defaults, default_dense_bits, default_resident_layers, estimate_breakdown)
        fps = float(e.get("fps") or 12.5)
        resident = default_resident_layers(total_bytes)
        moe_chunk, mhc_chunk = chunk_defaults(total_bytes)
        return {"streamed": estimate_breakdown(
            w, h, max(1, f) / fps, fps, steps=int(e.get("default_steps") or 16),
            resident_layers=resident, dense_bits=default_dense_bits(),
            moe_token_chunk=moe_chunk, mhc_token_chunk=mhc_chunk)["peak_bytes"]}
    if e["adapter"] == "ltx25":
        from shutter.adapters.ltx25 import Ltx25Adapter
        from shutter.types import JobRequest
        a = Ltx25Adapter(model_id, Path("/nonexistent"), {})
        req = JobRequest(model=model_id, prompt="x", width=w, height=h, frames=f)
        return {rid: int(m.peak) for rid, m in a.rung_estimates(req, a.settings_for(req)).items()}
    return {}


def _magi2_estimates(total_bytes: int, h: int, w: int) -> dict[str, int]:
    """MAGI-2 always streams its layers from the SSD (two layer slots), with the chunk this Mac's memory picks."""
    from shutter.adapters.magi2 import chunk_for, peak_bytes
    return {"stream_tight": peak_bytes(h, w, chunk_for(total_bytes))}


def _longcat_estimates(total_bytes: int) -> dict[str, int]:
    from shutter.adapters import longcat as L
    from shutter.core import modes as M
    from shutter.types import JobRequest

    small = 0 < total_bytes < L.SMALL_MAC_BYTES
    plan = L.resolve_render(JobRequest(model="longcat", params={"size": L.SMALL_MAC_LOAD_SIZE} if small else {}))
    if 0 < total_bytes < SMALL_MAC_BYTES:
        plan.vae_bf16 = True      # preset_for turns the half-size decode on for these Macs
    return {r: int(L.estimate_rung(plan, r).peak) for r in M.RUNG_IDS}


def default_request(model_id: str, total_bytes: int) -> tuple[int, int, int]:
    """(height, width, frames) a Wan model makes by default on a Mac with `total_bytes` of memory."""
    e = CATALOG[model_id]
    if 0 < total_bytes < SMALL_MAC_BYTES:
        h, w, f, _ = small_mac_defaults(model_id)
        return h, w, f
    if _base_chip_big_mac(e, total_bytes):
        h, w, f, _ = e["base_chip_defaults"]
        return h, w, f
    if e.get("shape", {}).get("in_dim") == 48:     # TI2V 5B: 704x1280
        return 704, 1280, 121
    return 480, 832, 81


# One fit classifier for the app, the dashboard and the CLI (docs/API.md, "fit"). No percentage reserve: a model fits
# when its lowest step's peak fits in this Mac's memory minus what macOS itself keeps (its wired memory, measured on
# this Mac). It never promises a fit because an untested SSD-streaming estimate squeezes it in.
MACOS_BASELINE = 3 * GB          # what macOS keeps for itself when it cannot be measured (wired memory)
MACOS_BASELINE_MIN = int(2.5 * GB)
MACOS_BASELINE_MAX = 6 * GB
EVERYDAY_APPS = 4 * GB           # "Recommended" also leaves this much for a browser and a chat app
MAC_SIZES_GB = (8, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
FIT_LABELS = {"recommended": "Recommended", "barely": "Fits but barely", "no_fit": "Doesn't fit", "unknown": ""}
TIGHT = "Tight on this Mac. Close other apps first."
UNTESTED = "Not tested on a Mac this size yet."

# LongCat, measured on an M5 Max (README "Measured results"): MLX peak per memory step, 93 frames, 8 steps.
CATALOG["longcat-avatar-1.6-8bit"]["checked_on"] = [
    {"date": "2026-11-20", "mac": "MacBook Pro M5 Max", "memory_gb": 128, "size": "480x832", "frames": 93,
     "steps": 8, "identical": True, "peaks_gb": {"resident": 31.5, "staged": 12.3, "stream_tight": 12.9}},
    {"date": "2026-11-20", "mac": "MacBook Pro M5 Max", "memory_gb": 128, "size": "704x1312", "frames": 93,
     "steps": 8, "identical": True, "peaks_gb": {"resident": 34.5, "stream_tight": 13.8}},
]


# Fish Audio Drama 3 (text to speech; shutter/adapters/drama3.py, runtime vendored in shutter/families/drama3).
# Builds are Fish Audio Materials under the Fish Audio Community License v1.0: a download needs the person to accept
# it first (`licence`, checked by the download endpoint). `unpublished`: the Hugging Face repo does not exist yet, so
# the entry is not listed (SHUTTER_SHOW_UNPUBLISHED=1 lists it, for tests). Peaks and speed measured on a Mac Studio
# M5 Max 128 GB with the low-memory switches (21 takes each, research/fish-memory): frames are codec frames,
# 21.5 per second of audio.
DRAMA3_LICENCE = {
    "name": "Fish Audio Community License v1.0",
    "url": "https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE",
    "points": [
        "Free for personal use, research, and commercial use while your annual revenue is under USD 500,000 "
        "(above that, Fish Audio needs a separate licence).",
        "Do not imitate the voice of a real, identifiable person without their consent, and do not use it to "
        "impersonate, deceive or harass anyone.",
        "Do not use the audio it makes to train other speech or voice models.",
        "Do not offer it to other people as a voice or text-to-speech service.",
        "Built with Fish Audio. Copyright © 39 AI, INC.",
    ],
}
_DRAMA3_STUDIO = {"date": "2026-11-26", "mac": "Mac Studio M5 Max (Mac17,14)", "memory_gb": 128, "mlx": "0.32.3",
                  "size": "audio", "frames": 0}
_DRAMA3_NEEDS = ["mlx>=0.31", "tokenizers>=0.20", "soundfile"]
# The 5-bit build ships later: the current one was calibrated on private voice takes, and a public one is to be
# recalibrated on public speech and measured first.
CATALOG["fish-drama3-8bit"] = {
    "name": "Fish Audio Drama 3 (Beta)",
    "summary": "Speech from text, in its own voice or one you give it (a short clip of someone who agreed). "
               "Built with Fish Audio.",
    "beta": True,
    "kind": "audio", "adapter": "fish-drama3", "family": "fish-drama3",
    "repo": "SarthakRawool/Fish-Audio-Drama-3-MLX-8bit", "folder": "Fish-Audio-Drama-3-MLX-8bit",
    "revision": DRAMA3_Q8["revision"], "files": DRAMA3_Q8["files"],
    # 64 GB+: everything in memory. 48 GB: the SSD streaming steps (same files, same audio, about 3x slower)
    "size_gb": round(sum(f["size"] for f in DRAMA3_Q8["files"]) / GB, 1), "min_memory_gb": 48, "min_total_gb": 48,
    # listed, but downloadable only once Hugging Face shows every pinned file (remote_ready)
    "check_remote": True, "licence": DRAMA3_LICENCE, "needs": _DRAMA3_NEEDS,
    "check_files": ["config.json", "codec.safetensors", "tower.safetensors", "tokenizer.json"],
    # resident: fish_eval peak. Streaming steps: the stream test's MLX peaks (expert cache 24 GB: 34.6, 18 GB: 28.2;
    # everything in memory there: 42.7) plus the same 4.8 GB the full run used above that, so all four compare alike.
    # Measured on the Mac Studio with the cache capped, not on a 48 GB Mac.
    "checked_on": [dict(_DRAMA3_STUDIO, peaks_gb={"resident": 47.5, "stream_wide": 39.4, "stream_tight": 33.0},
                        fps={"resident": 60.2, "stream_wide": 20.8, "stream_tight": 19.5})],
    "stream_note": "Fits, about 3x slower",
}

# Z-Image Turbo (text to image; shutter/adapters/zimage.py, model code vendored from mflux in shutter/families/zimage).
# The mflux-community 8-bit build is downloaded as is (no conversion), pinned and checked file by file. Measured with
# the Shuttrr app running and the requests sent to its engine: peaks are the engine's memory footprint plus the app's
# (top MEM, sampled every second), so Python, the SSD read buffers and the app are all counted. On the 16 GB M5 the
# full-memory steps were not run: with the other apps open, loading the whole 6.5 GB DiT made swap grow (stream_wide at
# 1024 also grew swap by 1 GB at 4.1 GB), so only stream_tight is recorded.
_ZIMAGE_M5 = {"date": "2026-11-27", "mac": "MacBook Pro M5 (Mac17,2)", "memory_gb": 16, "mlx": "0.32.5",
              "chip": "Apple M5", "gpu_cores": 10, "frames": 1, "steps": 9, "identical": True, "with_app": True}
ZIMAGE_CHECKED = [
    dict(_ZIMAGE_M5, size="1024x1024", peaks_gb={"stream_tight": 3.12}, seconds={"stream_tight": 61},
         mlx_peaks_gb={"stream_tight": 1.78}),
    dict(_ZIMAGE_M5, size="768x768", peaks_gb={"stream_tight": 2.70}, seconds={"stream_tight": 34},
         mlx_peaks_gb={"stream_tight": 1.56}),
]
CATALOG["z-image-turbo-8bit"] = {
    "name": "Z-Image Turbo",
    "summary": "Pictures from a text prompt, in 9 steps. Photos, illustrations and 3D animated looks.",
    "kind": "image", "adapter": "z-image", "family": "z-image", "variant": "z-image-turbo",
    "repo": "mflux-community/z-image-turbo-mflux-q8", "folder": "Z-Image-Turbo-mflux-q8",
    "revision": ZIMAGE_Q8["revision"], "files": ZIMAGE_Q8["files"],
    "size_gb": round(sum(f["size"] for f in ZIMAGE_Q8["files"]) / GB, 1), "min_memory_gb": 16,
    "needs": ["mlx>=0.31", "tokenizers>=0.20", "huggingface_hub>=0.34"],
    "check_files": ["transformer", "text_encoder", "vae", "tokenizer/tokenizer.json"],
    "checked_on": ZIMAGE_CHECKED,
    "image_default_size": (1024, 1024), "image_default_steps": 9,
    "sample": {"prompt": "3D animated film still: a small robot cooking pancakes in a sunny kitchen, big expressive "
                         "eyes, soft lighting", "width": 768, "height": 768, "steps": 9, "seed": 42},
}
# MiniMax-H3-Image (text to image; shutter/adapters/h3image.py, shutter/families/h3image). Shuttrr's own MLX build
# (converted from the ComfyUI / leejet GGUFs: DiT exact from Q8_0, text encoder exact from Q4_K), gated on Hugging Face
# behind the licence click-through. The licence excludes the EU, the UK, South Korea and the USA, and a commercial UI
# must show "MiniMax-H3-Image": the name carries it and the download asks for the licence first. Measured with the
# Shuttrr app running and the request sent to its engine (engine + app footprint, top MEM).
H3IMAGE_LICENCE = {
    "name": "MiniMax-H3-Image Community License Agreement",
    "url": "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE",
    "points": [
        "Not licensed for use in the European Union, the United Kingdom, South Korea or the United States of "
        "America. Do not download it there.",
        "Commercial use is allowed below USD 1 million annual revenue; above that, or to offer it to others as a "
        "hosted service, MiniMax needs to give you a separate licence.",
        "Products that use it must show \"MiniMax-H3-Image\".",
        "Do not use the pictures it makes to train or improve other AI models. Disclose AI-generated pictures when "
        "you publish them.",
        "MiniMax-H3-Image is licensed under the MiniMax-H3-Image Community License Agreement, Copyright © 2026 "
        "MiniMax. All Rights Reserved.",
        "The default picture decoder, the Smooth VAE, is a fine-tune of MiniMax-H3-Image's VAE decoder by Ostris "
        "(huggingface.co/ostris/ostris_h3_image_vae), under the same licence. Shuttrr fetches it from Ostris's "
        "page. You can switch back to MiniMax's original decoder in the model's Defaults.",
    ],
}
# MiniMax-H3-Image's picture decoder (VAE): Ostris's decoder fine-tune (shutter/families/h3image/smoothvae.py) is the
# default for new installs; MiniMax's own decoder (vae/ in Shuttrr's repo) can be picked instead in the model's
# Defaults (option "vae"), and is fetched then if it is not there. Both stay on disk once fetched.
H3IMAGE_VAE = {
    "default": "smooth",
    "option": "vae",
    "choices": {
        "smooth": {"label": "Smooth (recommended)", "name": "Smooth VAE", "folder": SV.FOLDER,
                   "detail": "Ostris's fine-tune of the decoder: calmer fine detail, cleaner small text and faces.",
                   "credit": "Decoder fine-tune by Ostris (huggingface.co/ostris/ostris_h3_image_vae), "
                             "MiniMax-H3-Image licence.",
                   "download_bytes": SV.DOWNLOAD_BYTES},
        "original": {"label": "Original", "name": "original VAE", "folder": "vae",
                     "detail": "The decoder MiniMax released with the model.",
                     "credit": "",
                     "download_bytes": sum(f["size"] for f in H3IMAGE_Q8["files"] if f["path"].startswith("vae/"))},
    },
}
_H3IMAGE_M5 = {"date": "2026-11-27", "mac": "MacBook Pro M5 (Mac17,2)", "memory_gb": 16, "mlx": "0.32.5",
               "chip": "Apple M5", "gpu_cores": 10, "frames": 1, "steps": 6, "identical": True, "with_app": True}
H3IMAGE_CHECKED = [
    dict(_H3IMAGE_M5, size="640x512", peaks_gb={"stream_tight": 3.06}, seconds={"stream_tight": 30},
         mlx_peaks_gb={"stream_tight": 2.22}),
    dict(_H3IMAGE_M5, size="1024x1024", peaks_gb={"stream_tight": 3.22}, seconds={"stream_tight": 43},
         mlx_peaks_gb={"stream_tight": 2.66}),
    dict(_H3IMAGE_M5, size="2048x2048", peaks_gb={"stream_tight": 4.76}, seconds={"stream_tight": 165},
         mlx_peaks_gb={"stream_tight": 3.73}),
]
CATALOG["minimax-h3-image-8bit"] = {
    "name": "MiniMax-H3-Image",
    "summary": "Pictures from a text prompt in 6 steps, or edits of up to 3 of your own pictures (<Picture 1>): "
               "photos, illustrations, 3D animated looks and legible text. Licensed by MiniMax, not for use in the EU, "
               "the UK, South Korea or the USA.",
    "kind": "image", "adapter": "h3-image", "family": "h3-image", "variant": "minimax-h3-image",
    "repo": "SarthakRawool/MiniMax-H3-Image-MLX-8bit-LowMem", "folder": "MiniMax-H3-Image-MLX-8bit-LowMem",
    "revision": H3IMAGE_Q8["revision"], "files": H3IMAGE_Q8["files"],
    # a new install fetches the Smooth VAE instead of vae/ (same size)
    "size_gb": round((sum(f["size"] for f in H3IMAGE_Q8["files"] if not f["path"].startswith("vae/"))
                      + SV.DOWNLOAD_BYTES) / GB, 1), "min_memory_gb": 16,
    "licence": H3IMAGE_LICENCE,
    "needs": ["mlx>=0.31", "tokenizers>=0.20", "huggingface_hub>=0.34"],
    # either picture decoder counts (vae/ = MiniMax's, vae_smooth/ = Ostris's fine-tune, the default since 0.3.8)
    "check_files": ["h3image.json", "transformer", "text_encoder", ("vae", "vae_smooth"), "tokenizer/tokenizer.json"],
    "vae_choices": H3IMAGE_VAE,
    # added in 0.3.5 (HF revision 2640fe93): an install from 0.3.3 / 0.3.4 lacks them and is offered just these
    "update_parts": {"folders": ["vision", "vae_encoder"], "label": "picture reader for reference pictures"},
    "checked_on": H3IMAGE_CHECKED,
    # (height, width): 2048x2048 = 4 MP is the default for text to image. Measured on a 16 GB M5 at stream_tight
    # (165 s, 4.76 GB peak; see H3IMAGE_CHECKED), so it fits without giving up the 512x640 quick option.
    "image_default_size": (2048, 2048), "image_default_steps": 6,
    "sample": {"prompt": "A friendly cartoon robot holding a big white sign that reads HELLO, clean 3D animation "
                         "style, soft studio lighting", "width": 512, "height": 640, "seed": 42},
}
# FastH3 8-Step V2 (shutter/adapters/fasth3.py): FastVideo's 8-step student of MiniMax H3, text / first frame to video
# with sound. Two packages of the same model (one card in Download a Model, the right one preselected for this Mac):
# 4-bit (attention + FFN 4-bit; recommended under 64 GB) and the released bf16 (streamed from the SSD; 64 GB and up).
# Both are planned Shuttrr repos (the upload needs the user's yes): until then they 404. FASTH3_PUBLISHED is the one
# switch: False = listed as "Coming soon" (not downloadable, the Hub is not even asked); True = downloadable once the
# Hub shows every pinned file (check_remote). 8-bit / fully resident stays out until the full-memory test passes.
FASTH3_PUBLISHED = True     # 4-bit repo live and verified 2026-11-30 (bf16 repo: not uploaded)
FASTH3_LICENCE = {
    "name": "MiniMax H3 Community License Agreement",
    "url": "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE",
    "points": [
        "Not licensed for use in the European Union, the United Kingdom, South Korea or the United States of "
        "America. Do not download it there.",
        "Commercial products that use it must show \"MiniMax H3\"; above USD 20 million yearly revenue MiniMax needs "
        "to authorise it in writing.",
        "Do not use the clips it makes to train or improve other AI models.",
        "FastH3 is FastVideo's distilled derivative of MiniMax H3; this build is a modified MiniMax H3 Work by Shuttrr "
        "(see NOTICE). Not endorsed by MiniMax or FastVideo.",
        "MiniMax H3 is licensed under the MiniMax H3 Community License Agreement, Copyright © 2026 MiniMax. All Rights "
        "Reserved.",
    ],
}
_FASTH3_STUDIO = {"date": "2026-11-30", "mac": "Mac Studio M5 Max (Mac17,14)", "memory_gb": 64, "mlx": "0.32",
                  "chip": "Apple M5 Max", "gpu_cores": 40, "frames": 124, "steps": 8, "identical": True}
_FASTH3_COMMON = {
    "kind": "video", "adapter": "fasth3", "family": "fasth3", "variant": "fasth3-8-step-v2", "group": "fasth3",
    "beta": True, "check_remote": True, "coming_soon": not FASTH3_PUBLISHED, "licence": FASTH3_LICENCE,
    "needs": ["mlx>=0.31", "tokenizers>=0.20", "huggingface_hub>=0.34"],
    "check_files": ["fasth3.json", "transformer/model.safetensors.index.json", "text_encoder", "video_vae",
                    "audio_vae", "tokenizer"],
    "default_request": (352, 640, 124),
    "summary": "Video with sound from a text prompt or a first frame, in 8 steps: 1280x704 clips (640x352 drawn 2x "
               "by its detail decoder). Licensed by MiniMax, not for use in the EU, the UK, South Korea or the USA.",
}
CATALOG["fasth3-8step-4bit"] = {
    **_FASTH3_COMMON, "name": "FastH3 (MiniMax H3) (Beta)", "variant_label": "4-bit, low memory",
    "repo": "SarthakRawool/FastH3-8-Step-V2-MLX-4bit-LowMem", "folder": "FastH3-8-Step-V2-MLX-4bit-LowMem",
    "revision": FASTH3_Q4["revision"], "files": FASTH3_Q4["files"],
    "size_gb": round(sum(f["size"] for f in FASTH3_Q4["files"]) / GB, 1), "min_memory_gb": 16, "min_total_gb": 16,
    # the variant for Macs under 64 GB (and the fallback anywhere the bf16 one does not fit comfortably)
    "recommend": {"max_ram_gb": 64},
    # Macs under 24 GB get the 16 GB profile (adapters/fasth3.py _small_mac): 640x352 without the 2x decoder,
    # stream_tight window 2, the video decoder clip by clip. `vae_tile` marks that decode here so
    # the fit and the time come from the 16 GB measurement below.
    "small_mac_options": {"vae_tile": True},
    # 0.4.1: Macs under 40 GB decode with the layer-by-layer video decoder (vae_video.frames_layerwise: one of the 36
    # ViT blocks in memory at a time, frames identical to the batch-1 decode), so the decode is no longer the peak:
    # 640x352 decode 10.54 -> 1.35 GB, 640x352 + x2 14.4 -> under the 4.2 GB generation peak (Studio, 2026-12-01).
    # Macs of 40 GB and more keep the batch-4 decode (16.1 GB at 352x640 + x2), well inside their memory.
    "checked_on": [dict(_FASTH3_STUDIO, size="352x640", peaks_gb={"stream_tight": 4.22}, seconds={"stream_tight": 97},
                        gen_peak_gb=4.22, date="2026-12-01",
                        note="4-bit stream_tight + x2, layer-by-layer decode (24-32 GB Macs); batch-4 decode on "
                             "40 GB+ Macs peaks 16.1 GB"),
                   dict(_FASTH3_STUDIO, size="480x864", peaks_gb={"stream_tight": 13.6}, seconds={"stream_tight": 218},
                        gen_peak_gb=6.2, note="4-bit stream_tight, 22.6 s/step"),
                   # the 16 GB profile under a 16 GB-like cap (MLX limit 10.5 GB): 640x352, no x2; generation peak
                   # 4.2 GB, layer-by-layer decode 1.35 GB (was 10.54 GB with the whole float32 decoder), swap flat
                   dict(_FASTH3_STUDIO, size="352x640", vae_tile=True, peaks_gb={"stream_tight": 4.22},
                        seconds={"stream_tight": 100}, gen_peak_gb=4.2, date="2026-12-01",
                        note="16 GB profile: 640x352, no x2, 4-bit stream_tight window 2, 10.35 s/step, "
                             "layer-by-layer decode 1.35 GB")],
}
CATALOG["fasth3-8step-bf16"] = {
    **_FASTH3_COMMON, "coming_soon": True,          # its repo is not uploaded (separate approval)
    "name": "FastH3 (MiniMax H3) (Beta)", "variant_label": "bf16, streamed (released precision)",
    "repo": "SarthakRawool/FastH3-8-Step-V2-MLX-bf16-LowMem", "folder": "FastH3-8-Step-V2-MLX-bf16-LowMem",
    "revision": FASTH3_BF16["revision"], "files": FASTH3_BF16["files"],
    "size_gb": round(sum(f["size"] for f in FASTH3_BF16["files"]) / GB, 1), "min_memory_gb": 48, "min_total_gb": 48,
    "recommend": {"min_ram_gb": 64},
    "checked_on": [dict(_FASTH3_STUDIO, size="352x640", peaks_gb={"stream_wide": 16.1}, seconds={"stream_wide": 123},
                        gen_peak_gb=9.3, note="bf16 stream_wide + x2 -> 1280x704, 11.7 s/step"),
                   dict(_FASTH3_STUDIO, size="480x864", peaks_gb={"stream_wide": 13.6}, seconds={"stream_wide": 249},
                        gen_peak_gb=11.4, note="bf16 streamed, TensorFold attention, 25.2 s/step")],
}
# MAGI-2 preview (Sand AI; text to a 10 s video with sound; shutter/adapters/magi2.py, shutter/families/magi2).
# The Shuttrr build is published and pinned; a build made on this Mac by shutter/families/magi2/convert.py can still be
# used through config models {"magi2-preview": {"adapter": "magi2", "dir": ...}}. Apache-2.0 (Sand AI) with a
# Stability-licensed audio decoder: no click-through needed, but the licence points explain both.
MAGI2_LICENCE = {
    "name": "Apache License 2.0 (Sand AI; audio decoder: Stability AI Community License)",
    "url": "https://huggingface.co/sand-ai/MAGI-2-preview",
    "click_through": False,
    "points": [
        "MAGI-2 preview is made by Sand AI and released under the Apache License 2.0.",
        "Free for personal and commercial use; keep the licence and Sand AI's notices with copies of the model.",
        "The audio_vae/ decoder is Stable Audio Open 1.0 under the Stability AI Community License: research, personal "
        "and non-commercial use are free; commercial use requires under USD 1M annual revenue. See the model repo's "
        "NOTICE and https://stability.ai/license.",
        "Shuttrr's build repacks Sand AI's weights for Apple silicon; it is not made or endorsed by Sand AI.",
    ],
}
# Public download: repo, folder, pinned revision and 116 files are set from the uploaded build. `check_remote` makes
# the engine verify every pinned file before it says the model is available. Manifest sha256s cover the LFS weights;
# small files stay None because Hugging Face reports no sha256 for non-LFS siblings (verified after upload for
# merges.txt and vocab.json).
CATALOG["magi2-preview"] = {
    "name": "MAGI-2 preview (Beta)",
    "summary": "10 second videos with sound from a text prompt: picture and audio made together. By Sand AI.",
    "beta": True,
    "kind": "video", "adapter": "magi2", "family": "magi2", "variant": "magi2-preview",
    "repo": "SarthakRawool/MAGI-2-preview-MLX-LowMem", "source": "sand-ai/MAGI-2-preview",
    "folder": "MAGI-2-preview-MLX-LowMem",
    # transformer 66.9 GiB (NVFP4 experts) + text encoder 46.3 GiB + Wan2.2 VAE + Stable Audio decoder
    "size_gb": round(sum(f["size"] for f in MAGI2_PREVIEW["files"]) / GB, 1),
    "min_memory_gb": 16,
    "revision": MAGI2_PREVIEW["revision"], "files": MAGI2_PREVIEW["files"], "check_remote": True,
    "licence": MAGI2_LICENCE,
    "needs": ["mlx>=0.31", "tokenizers>=0.20", "huggingface_hub>=0.34"],
    "check_files": ["shuttrr.json", "transformer", "text_encoder", "vae", "audio_vae"],
    "default_size": (448, 256), "default_steps": 50, "frames": 125, "fps": 12.5, "audio": True,
}

# Full MAGI-2 (Sand AI 482B MoE: 40 layers, 256 experts top-8, 44.1 kHz stereo sound; adapter
# shutter/adapters/magi2full.py, family shutter/families/magi2full). Built around the pure-MLX
# AbusedCookies/MAGI-2-MLX-mxfp4 engine: mxfp4 experts (246.4 GB) are streamed from the internal SSD with
# F_NOCACHE direct reads and the dense layers stay in RAM, so it runs in 64 GB of unified memory (default
# resident_layers 0, dense_bits 8). The folder is assembled on this Mac (weights at the root, companions under
# companions/); nothing is published or uploaded by Shuttrr (local_only, coming_soon): no download flow, no public
# redistribution. Licence: MAGI Model Community License Agreement v1.0 — non-commercial use free, commercial or
# hosted use needs a written licence from Sand AI, no training/distilling other models; click-through
# (no `click_through: False` key). Shuttrr's NOTICE and the model's LICENSE/NOTICE ship in
# shutter/families/magi2full/engine/.
MAGI2_FULL_LICENCE = {
    "name": "MAGI Model Community License Agreement v1.0",
    "url": "https://huggingface.co/sand-ai/MAGI-2",
    "points": [
        "MAGI-2 is made by Sand AI (SANDAI PTE. LIMITED) and released under the MAGI Model Community License "
        "Agreement v1.0; the mxfp4 MLX engine and quantization are an unofficial derivative by AbusedCookies, "
        "not made or endorsed by Sand AI.",
        "Free for non-commercial use (personal learning, personal non-commercial creative work, non-profit teaching "
        "and academic research, non-profit open-source research).",
        "Commercial use, including hosted or API services, needs a separate written commercial licence from Sand AI "
        "(opensource@sand.ai); there is no revenue threshold.",
        "Do not use the weights, code or outputs to train, improve or distill another AI model.",
        "Keep the LICENSE and NOTICE files with copies of the model; Shuttrr does not redistribute this build.",
        "Includes Qwen3.5-27B and Wan2.2 VAE (Apache 2.0) and the EAR-VAE audio decoder; their notices are in the "
        "model's NOTICE file.",
    ],
}
MAGI2_FULL_DEFAULTS = {"width": 640, "height": 352, "frames": 65, "fps": 12.5, "steps": 16}
# Measured end-to-end on the 64 GB Mac Studio (2026-12-31, MLX 0.32.5) through the Shuttrr pipeline:
# peaks_gb is the whole-Mac peak (used memory under memory_pressure; it hit critical and swap churned to
# ~20 GiB during 5 s runs), mlx_peaks_gb is the process MLX peak. seconds are wall time for the full clip
# (text encode + DiT load + denoise + TurboVAED/EAR-VAE decode + MP4 mux). dense_bits=8, resident_layers=0,
# chunks 4096/4096; 6-step runs use the DMD2 v4 LoRA (v3 is within noise, same speed/quality).
MAGI2_FULL_CHECKED: list[dict[str, Any]] = [
    {"date": "2026-12-31", "mac": "Mac Studio (64 GB)", "memory_gb": 64, "mlx": "0.32.5",
     "size": "640x352", "frames": 65, "steps": 6,
     "lora": "magi2_dmd2_v4_4-6step_WIP_g0120.safetensors",
     "peaks_gb": {"streamed": 58.0}, "mlx_peaks_gb": {"streamed": 40.8},
     "seconds": {"streamed": 1592},
     "seconds_per_step": {"streamed": 258.9}, "decode_s": 7.8,
     "note": "5 s 640x352 dense8 resident 0 chunks 4096, F_NOCACHE: 6 steps 273/259/263/251/257/255 s "
             "(1592 s wall, 26.5 min), MLX peak 40.8 GiB, system peak 58.0 GiB, swap peak 20.9 GiB, pressure "
             "critical, SSD 2.65 GB/s; 1-step same config 251.5 s with direct per-tensor reads; allow_os_cache "
             "216.8 s with bit-identical frames (framemd5 de7b0298740f28a7), swap peak 10.95 GiB -> projected "
             "6-step 5 s ~22 min. 1-step at 2.5 s 640x352 dense8 is 135 s (oscache) / 188 s (nocache)."},
    {"date": "2026-12-31", "mac": "Mac Studio (64 GB)", "memory_gb": 64, "mlx": "0.32.5",
     "size": "640x352", "frames": 33, "steps": 4,
     "lora": "magi2_dmd2_v4_4-6step_WIP_g0120.safetensors",
     "peaks_gb": {"streamed": 54.5}, "mlx_peaks_gb": {"streamed": 36.0},
     "seconds": {"streamed": 278},
     "seconds_per_step": {"streamed": 62.1}, "decode_s": 4.8,
     "note": "fast path: 2.5 s 640x352, dense_bits=4, chunks 1024, allow_os_cache, 4 steps DMD2 v4 LoRA: "
             "59/74/62/59 s (278 s wall, 4.6 min), swap peak 4.6 GiB, MLX 36.0 GiB; visually coherent (minor "
             "leash artifact on v4, clean on v3), dense8 same settings 742 s (12.4 min) and clean"},
]
CATALOG["magi2-mxfp4"] = {
    "name": "MAGI-2 (full) (Beta)",
    "variant_label": "mxfp4, SSD streaming",
    "summary": "Full 482B MAGI-2 MoE (40 layers, 256 experts): video with 44.1 kHz stereo sound from a prompt or a "
               "first frame. Experts stream from the SSD so it runs in 64 GB of unified memory. By Sand AI; "
               "non-commercial licence, commercial use needs Sand AI's written licence.",
    "beta": True,
    "kind": "video", "adapter": "magi2full", "family": "magi2full", "variant": "magi2-mxfp4",
    "task": "t2av",
    "repo": "AbusedCookies/MAGI-2-MLX-mxfp4", "source": "sand-ai/MAGI-2",
    "folder": "MAGI-2-MLX-mxfp4",
    "local_only": True, "coming_soon": True,
    # transformers 283.8 GB + companions (~16 GB Qwen3.5-27B 4-bit + VAEs + upstream code ~20 GB)
    "size_gb": 305.0, "size_approximate": True,
    "min_memory_gb": 64, "min_total_gb": 64,
    "licence": MAGI2_FULL_LICENCE,
    "licence_note": "MAGI Model Community License Agreement v1.0: non-commercial use is free; commercial and hosted "
                    "use need a written licence from Sand AI; no training or distilling other models with it.",
    "needs": ["mlx>=0.32.5", "mlx-vlm>=0.8", "torch>=2.6", "transformers>=5", "safetensors", "numpy", "scipy",
              "Pillow", "ffmpeg"],
    "check_files": ["manifest.json", "adapters.safetensors", "layer_00_dense.safetensors",
                    "layer_02_experts.safetensors", "layer_37_experts.safetensors",
                    "audio_latent_stats.safetensors", "companions/text_encoder/config.json",
                    "companions/turbo_vae/model.safetensors",
                    "companions/ear_vae/pretrained_weight/ear_vae_44k.pyt",
                    "companions/vae/Wan2.2_VAE.pth",
                    ("companions/upstream/inference", "upstream/inference")],
    # (height, width, frames): 640x352 (360p 16:9) at 12.5 fps -> 65 frames (5.2 s) with sound
    "default_size": (352, 640), "default_request": (352, 640, 65),
    "default_steps": 16, "frames": 65, "fps": 12.5, "audio": True,
    "checked_on": MAGI2_FULL_CHECKED,
    "sample": {"prompt": "A golden retriever running on a sunlit beach, ocean waves crashing, handheld, natural "
                         "light", "width": 640, "height": 352, "seed": 42},
}
LOCAL_ONLY_NOTE = "Coming soon: no download yet. A build made on this Mac can be added in config.json."

# FastH3 Omni 8-Step V1 (shutter/adapters/fasth3.py): FastVideo's reference-conditioned ref2va distill of MiniMax
# H3. The adapter reads fastvideo_inference.json and recognises model_type ref2va. The HF card labels the licence
# "minimax-h3-community", the short form of the same agreement. LICENSE and this entry use the full name returned
# by the upstream HF API as license_name. The package is public; no local_only or coming_soon flag applies.
CATALOG["fasth3-omni-8step-4bit"] = {
    "name": "FastH3 Omni (MiniMax H3) (Beta)", "variant_label": "4-bit, low memory",
    "kind": "video", "adapter": "fasth3", "family": "fasth3", "variant": "fasth3-omni-8-step-v1",
    "group": "fasth3", "beta": True, "check_remote": True, "licence": FASTH3_LICENCE,
    "repo": "SarthakRawool/FastH3-Omni-8-Step-V1-MLX-4bit-LowMem",
    "folder": "FastH3-Omni-8-Step-V1-MLX-4bit-LowMem",
    "revision": FASTH3_OMNI["revision"], "files": FASTH3_OMNI["files"],
    "size_gb": round(sum(f["size"] for f in FASTH3_OMNI["files"]) / GB, 1),
    "min_memory_gb": 24, "min_total_gb": 24,
    "needs": ["mlx>=0.31", "tokenizers>=0.20", "huggingface_hub>=0.34"],
    "check_files": ["fasth3.json", "fastvideo_inference.json", "transformer/model.safetensors.index.json",
                    "text_encoder", "vision", "video_vae", "audio_vae", "tokenizer", "x2"],
    "default_request": (352, 640, 124),
    "summary": "Video with sound from a text prompt plus ordered picture, video and sound references, in 8 steps. "
               "Licensed by MiniMax, not for use in the EU, the UK, South Korea or the USA.",
    "checked_on": [
        dict(_FASTH3_STUDIO, date="2026-12-03", size="352x640",
             peaks_gb={"stream_tight": 16.5}, seconds={"stream_tight": 228}, gen_peak_gb=16.5,
             note="adaptive, dense attention, 25.4 s/step, swap flat; picture checked"),
        dict(_FASTH3_STUDIO, date="2026-12-03", size="352x640",
             peaks_gb={"stream_tight": 16.5}, seconds={"stream_tight": 272}, gen_peak_gb=16.5,
             note="shipped default: NAX sparse kernel, 30.8 s/step, swap flat; picture checked"),
        dict(_FASTH3_STUDIO, date="2026-12-03", size="352x640",
             peaks_gb={"stream_tight": 22.1}, seconds={"stream_tight": 185}, gen_peak_gb=22.1,
             note="opt-in reference K/V reuse, 18.3 s/step, swap flat; approximate picture"),
    ],
}

# LTX-2.5 (Lightricks; shutter/adapters/ltx25.py, shutter/families/ltx25): text, or a first frame, to video with
# sound on MLX. Joint video + audio transformer (48 blocks, int8) distilled into a two-stage sampler: 8 steps at half
# resolution, a spatial 2x upscale, then 3 refine steps at full size. The build is the mlx-community q8 tree
# (int8 Gemma-4 text encoder, connector, VAEs, vocoders, upscaler) with its q8 distilled transformer, which have to
# be repacked into one Shuttrr folder: no download yet (local_only), a build made on this Mac is added in config.json.
# Measured on this Mac (the port's device runs through Ltx25Pipeline, engine Meter, 704x448x97 = 11 forwards), so the
# fit here is a measurement, not an estimate: stream_tight 40.0 s / 22.3 GiB peak, resident 37.3 s cold, 35.2 s warm,
# 41.5 GiB. The denoise stage alone is 20.3 GiB at every size on a streamed step (the Gemma-4 text encoder and its
# connector, 18.6 GiB together, load whole for the prompt) and 39.5 GiB on resident, where the kept-warm transformer
# waits in memory while the next prompt encodes. The decode then grows with pixels x frames (5.97 s / 22.3 GiB at
# 704x448x97, 43.5 GiB at 193 frames). Still unmeasured, so still estimated (adapters/ltx25.py rung_estimates): the
# DiffVAE decoder tier, image-to-video, frame rates other than 24, sizes above 960x544 and clips over 193 frames.
LTX25_LICENCE = {
    "name": "LTX-2.x Community License Agreement",
    "url": "https://huggingface.co/mlx-community/ltx-2.5-mlx-q8/blob/main/LICENSE.md",
    "click_through": False,
    "points": [
        "Free to use, including commercially, under the LTX-2.x Community License; the LTX Acceptable Use Policy "
        "applies to the model and to everything it makes.",
        "Entities with at least USD 10 million yearly revenue must obtain a paid commercial licence from Lightricks "
        "for any use other than a non-commercial purpose.",
        "Do not use the outputs to train or improve another model for commercial use, or in a product that directly "
        "competes with Lightricks' own offerings, without a separate licence.",
        "Shuttrr's build repacks the 8-bit MLX conversion of Lightricks' weights for Apple silicon; it is not made or "
        "endorsed by Lightricks. LTX-2.5 is licensed under the LTX-2.x Community License Agreement, Copyright © 2026 "
        "Lightricks Ltd. All Rights Reserved.",
    ],
}
# Measured peaks are whole-process peaks per memory step ("resident" = the transformer kept in memory, "stream_tight" =
# the block stack read from the SSD). Every rung is bit-identical: one denoiser, and the streamed steps read the very
# same blocks from the SSD, so the adapter reports "identical": True in the job result whatever the step.
_LTX25_STUDIO = {"date": "2026-12-13", "mac": "Mac Studio M5 Max (Mac17,14)", "memory_gb": 64, "mlx": "0.32.5",
                 "chip": "Apple M5 Max", "gpu_cores": 40, "steps": 11, "identical": True}
LTX25_CHECKED: list[dict[str, Any]] = [
    # the shipped default: 4.0 s at 704x448, 11 forwards
    dict(_LTX25_STUDIO, size="448x704", frames=97, peaks_gb={"stream_tight": 22.3, "resident": 41.5},
         seconds={"stream_tight": 40.0, "resident": 37.3}, gen_peak_gb=20.3,
         note="stream_tight 40.0 s (33.3 s denoise, video decode 5.97 s, audio decode 0.55 s) / 22.3 GB; "
              "resident 37.3 s cold and 35.2 s warm / 41.5 GB; denoise stage 20.3 GB streamed, 39.5 GB resident"),
    # calibration clips: the text encoder's 20.3 GB floor is the peak at these sizes, the decode peak is what grows
    dict(_LTX25_STUDIO, size="448x704", frames=9, peaks_gb={"stream_tight": 20.3}, seconds={"stream_tight": 15.9},
         gen_peak_gb=20.3, note="video decode 6.4 GB; the 20.3 GB denoise stage is the peak"),
    dict(_LTX25_STUDIO, size="448x704", frames=25, peaks_gb={"stream_tight": 20.3}, seconds={"stream_tight": 17.5},
         gen_peak_gb=20.3, note="video decode 7.6 GB; the 20.3 GB denoise stage is the peak"),
    dict(_LTX25_STUDIO, size="224x352", frames=97, peaks_gb={"stream_tight": 20.3}, seconds={"stream_tight": 16.5},
         gen_peak_gb=20.3, note="video decode 8.3 GB; the 20.3 GB denoise stage is the peak"),
    dict(_LTX25_STUDIO, size="448x704", frames=193, peaks_gb={"stream_tight": 43.5}, seconds={"stream_tight": 62.9},
         gen_peak_gb=20.3, note="10 s clip: the 43.5 GB video decode is the peak; resident estimates 63.5 GB"),
]
CATALOG["ltx-2.5-8bit"] = {
    "name": "LTX-2.5", "variant_label": "8-bit, MLX",
    "kind": "video", "adapter": "ltx25", "family": "ltx25", "variant": "ltx-2.5-q8",
    "repo": "mlx-community/ltx-2.5-mlx-q8", "source": "lightricks/LTX-2.5",
    "folder": "LTX-2.5-MLX-8bit",
    "local_only": True, "coming_soon": True, "licence": LTX25_LICENCE,
    # the q8 tree plus the q8 distilled transformer as downloaded (~51.6 GB of source files); the repacked folder on
    # this Mac is 42 GB on disk (44 safetensors, complete: missing_parts() empty, can_load() True)
    "size_gb": 51.6, "size_approximate": True,
    # the Gemma-4 text encoder and its connector run whole at every step (measured 20.3 GB on a streamed step, 39.5 GB
    # on resident, where the kept-warm transformer is already in memory), so 32 GB of total memory is the floor
    "min_memory_gb": 32, "min_total_gb": 32,
    "needs": ["mlx>=0.31", "safetensors", "numpy", "Pillow", "tqdm"],
    "check_files": ["config.json", "embedded_config.json", "transformer-distilled.safetensors",
                    "connector.safetensors", "vae_decoder.safetensors", "vae_encoder.safetensors",
                    "audio_vae.safetensors", "vocoder.safetensors", "spatial_upscaler_x2_v1_1.safetensors",
                    "gemma4-12b-ltx-v1"],
    "default_request": (448, 704, 97), "frames": 97, "fps": 24.0, "audio": True,
    "checked_on": LTX25_CHECKED,
    "summary": "4 second videos with sound from a text prompt or a first frame, in 11 distilled steps: 704x448 "
               "clips with a 48 kHz stereo track. Free under Lightricks' community licence; companies over "
               "USD 10M a year need a paid licence.",
    "sample": {"prompt": "A woman in a beige sweater talks to the camera in a sunlit kitchen, handheld, "
                         "shallow depth of field, natural light", "width": 704, "height": 448, "seed": 42},
}

# Singularity V2 Ref2VA is an installed local conversion of MiniMax H3. Its pruned checkpoint has no
# VSA gate-compression weights, so the verified final contract uses dense attention. Keep it listed
# but non-downloadable until a distributable package and its files are approved.
CATALOG["singularity-v2-ref2va"] = {
    "name": "MiniMax H3 Singularity V2 Ref2VA",
    "summary": "Installed, usable local converted build: dense four-step Ref2VA video with joint audio. "
               "No public download package is available.",
    "kind": "video", "adapter": "singularity-v2-ref2va", "family": "fasth3",
    "variant": "singularity-v2-ref2va", "group": "singularity-v2-ref2va",
    "beta": True, "local_only": True, "coming_soon": True,
    "repo": "SarthakRawool/MiniMax-H3-Singularity-V2-Ref2VA-MLX-8bit",
    "source": "Local converted build", "folder": "MiniMax-H3-Singularity-V2-Ref2VA-MLX-8bit",
    "files": [], "size_gb": 55.0, "min_memory_gb": 32, "min_total_gb": 32,
    "default_request": (320, 320, 22), "default_steps": 4,
    "checked_on": [
        {
            "date": "2026-12-13", "mac": "Mac Studio M5 Max (Mac17,14)", "chip": "Apple M5 Max",
            "memory_gb": 64, "size": "320x320", "frames": 22, "steps": 4,
            "peaks_gb": {"resident": 23_846_458_814 / GB},
            "seconds": {"resident": 24.3}, "gen_peak_gb": 23_846_458_814 / GB,
            "note": "Live verified job 9f85cf86f973; dense attention, joint audio, seed 1941",
        },
    ],
    "licence": FASTH3_LICENCE,
    "needs": ["mlx>=0.31", "tokenizers>=0.20"],
    "check_files": ["fasth3.json", "fastvideo_inference.json", "transformer/model.safetensors.index.json",
                    "text_encoder", "vision", "video_vae", "audio_vae", "tokenizer"],
}

AUDIO_FRAMES_PER_S = 44100 / 2048

# Kandinsky ImageSR 2.0 (photo upscaling) and Kandinsky 6.0 VSR 2.0 (clip upscaling), both on MLX
# (shutter/adapters/kandinsky_isr.py, kandinsky_vsr.py; MIT). The official Diffusers bundles are downloaded as they
# are and read directly (no conversion), pinned and checked file by file. Both are listed in Download a Model.
# Numbers come from the Mac Studio M5 Max runs in shutter-ref/sync/kandinsky-sr/REPORT.md once measured.
KANDINSKY_SR_CHECKED: list[dict[str, Any]] = []
CATALOG["kandinsky-imagesr-2.0"] = {
    "name": "Kandinsky ImageSR 2.0",
    "summary": "Makes a photo bigger and sharper: the same size, twice or four times, in one pass. Give it a picture.",
    "kind": "image", "adapter": "kandinsky-isr", "family": "kandinsky-isr", "variant": "kandinsky-imagesr-2.0",
    "task": "image-upscale",
    "repo": "kandinskylab/Kandinsky-ImageSR-2.0", "folder": "Kandinsky-ImageSR-2.0",
    "revision": KANDINSKY_ISR["revision"], "files": KANDINSKY_ISR["files"], "download_skip": ["assets"],
    "size_gb": round(sum(f["size"] for f in KANDINSKY_ISR["files"]) / GB, 1), "min_memory_gb": 8, "min_total_gb": 8,
    "needs": ["huggingface_hub>=0.34", "Pillow"],
    "check_files": ["model_index.json", "transformer/diffusion_pytorch_model.safetensors",
                    "vae/diffusion_pytorch_model.safetensors"],
    "checked_on": KANDINSKY_SR_CHECKED,
    "image_default_size": (2048, 2048), "image_default_steps": 1,
}
# Measured: 64 GB M5 Max Mac Studio (engine-less staged runner and engine requests), 16 GB MacBook Pro M5 (real run).
# peaks_gb are whole-process peaks per memory plan ("resident" = full, "staged" = lean, "stream_tight" = tight, so the
# shared fit rules read them); seconds per plan.
_KVSR_STUDIO = {"date": "2026-12-01", "mac": "Mac Studio M5 Max", "memory_gb": 64, "mlx": "0.32.5",
                "chip": "Apple M5 Max", "gpu_cores": 40, "steps": 2, "identical": True}
KANDINSKY_VSR_CHECKED: list[dict[str, Any]] = [
    dict(_KVSR_STUDIO, size="1024x1536", frames=121, peaks_gb={"resident": 8.2, "staged": 7.3, "stream_tight": 7.0},
         seconds={"resident": 490, "stream_tight": 663},
         note="512x768 5 s clip x2 with MLX capped at 17 / 9 / 7 GB (24-32 / 16 GB profiles, emulated): MLX peaks "
              "6.3 (full) / 5.1 (tight) GB, swap flat"),
]
CATALOG["kandinsky-vsr-2.0"] = {
    "name": "Kandinsky VSR 2.0",
    "summary": "Makes a clip bigger and sharper: twice (or four times) its size, sound kept. Give it a clip.",
    "kind": "video", "adapter": "kandinsky-vsr", "family": "kandinsky-vsr", "variant": "kandinsky-6.0-vsr-2.0",
    "task": "video-upscale",
    "repo": "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers", "folder": "Kandinsky-6.0-VSR-2.0",
    "revision": KANDINSKY_VSR["revision"], "files": KANDINSKY_VSR["files"], "download_skip": ["assets"],
    "size_gb": round(sum(f["size"] for f in KANDINSKY_VSR["files"]) / GB, 1), "min_memory_gb": 16, "min_total_gb": 16,
    "needs": ["huggingface_hub>=0.34"],
    "check_files": ["model_index.json", "transformer/diffusion_pytorch_model.safetensors",
                    "vae/diffusion_pytorch_model.safetensors", "latent_upscaler/diffusion_pytorch_model.safetensors"],
    "checked_on": KANDINSKY_VSR_CHECKED,
    "no_rungs": True,
    # only measured on a 64 GB Mac (16 GB emulated with a memory cap): never "Recommended" below 24 GB
    "small_mac_fit": "Runs in a lower memory plan when other apps use memory. Checked with a 16 GB memory cap on a "
                     "bigger Mac, not yet on a real 16 GB Mac.",
}

# Qwen-Image-Edit-2511 (picture editing; shutter/adapters/qwenimage.py, shutter/families/qwenimage). The build is made
# on this Mac from the mflux-community q6 weights by `python -m shutter.families.qwenimage.convert` (no Shuttrr repo
# yet), plus the lightx2v Lightning 8-step LoRA and the skin LoRA in lora/. Apache 2.0 (model and LoRAs).
# Measured on a 64 GB M5 Max Mac Studio, engine requests, bf16, Lightning 8 steps, 1024x1024 (the stream_tight peak is
# the low-memory VAE; resident keeps the q6 transformer warm). Not yet measured on a 16 or 24 GB Mac.
_QWEN_EDIT_STUDIO = {"date": "2026-11-30", "mac": "Mac Studio M5 Max", "memory_gb": 64, "mlx": "0.32.5",
                     "chip": "Apple M5 Max", "frames": 1, "steps": 8, "identical": True}
QWEN_EDIT_CHECKED: list[dict[str, Any]] = [
    dict(_QWEN_EDIT_STUDIO, size="1024x1024", peaks_gb={"resident": 22.6, "stream_tight": 6.0},
         seconds={"resident": 45, "stream_tight": 66}),
]
CATALOG["qwen-image-edit-2511"] = {
    "name": "Qwen-Image-Edit-2511",
    "summary": "Edits a picture from a sentence: change clothes, backgrounds, text or style while keeping the person. "
               "Give it 1-3 pictures.",
    "kind": "image", "adapter": "qwen-image-edit", "family": "qwen-image-edit", "variant": "qwen-image-edit-2511",
    "task": "image-edit",
    "repo": QWEN_EDIT_Q6_SRC["repo"], "folder": "Qwen-Image-Edit-2511-Shuttrr-q6",
    "converter": "qwenimage", "source_folder": "sources/qwen-image-edit-2511-mflux-q6",
    "source_revision": QWEN_EDIT_Q6_SRC["revision"], "source_files": QWEN_EDIT_Q6_SRC["files"],
    "lora_repo": QWEN_EDIT_LIGHTNING["repo"], "lora_revision": QWEN_EDIT_LIGHTNING["revision"],
    "lora_files": QWEN_EDIT_LIGHTNING["files"],
    # optional extra LoRAs in lora/: the skin LoRA for the "portrait" preset (adapter falls back without it)
    "extra_loras": [QWEN_EDIT_SKIN],
    "size_gb": round((sum(f["size"] for f in QWEN_EDIT_Q6_SRC["files"])
                      + sum(f["size"] for f in QWEN_EDIT_LIGHTNING["files"])
                      + sum(f["size"] for f in QWEN_EDIT_SKIN["files"])) / GB, 1),
    "built_size_gb": 38.0, "min_memory_gb": 16, "min_total_gb": 16,
    "needs": ["mlx>=0.31", "tokenizers>=0.20", "Pillow"],
    "check_files": ["qwenimage.json", "transformer", "text_encoder", "vision", "vae", "tokenizer/tokenizer.json"],
    "checked_on": QWEN_EDIT_CHECKED,
    "image_default_size": (1024, 1024), "image_default_steps": 8,
    "licence_note": "Apache 2.0 (Qwen-Image-Edit-2511 by Alibaba Qwen; Lightning LoRA by lightx2v / ModelTC; skin LoRA "
                    "by tlennon-ie)",
}

# Qwen-Image-2.1 (text to image and reference editing; shutter/adapters/qwenimage21.py), run through stock mflux 0.24.
# The mflux-community Q4 conversion is downloaded as is (no conversion): MLX affine 4-bit across the Qwen3-VL text
# encoder, the DiT and the VAE, 10.6 GB. Reference editing takes image_1 as the edit target plus ordered references.
# Licence: Qwen Research License, non-commercial research/evaluation only (commercial use needs a separate Qwen
# licence). Measured through the local mflux 0.24 CLI on this Mac (see docs/QWENIMAGE21.md).
QWEN21_LICENCE = {
    "name": "Qwen Research License Agreement",
    "url": "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE",
    "points": [
        "Research and evaluation only: the licence grants non-commercial use of the Qwen weights, code and the "
        "pictures they make. Any commercial use (for example Shuttrr output sold through RestoreBunny) needs a "
        "separate licence from Qwen (model-business@notice.qwencloud.com).",
        "You may share the weights and derivatives only if you pass on this licence, mark changed files, and keep "
        "Qwen's attribution notice.",
        "Do not use \"Qwen\" as the name of a product; descriptive use (\"built on Qwen-Image\") is fine.",
        "If you use it or its outputs to train or improve another AI model you distribute, say \"Built with Qwen\" "
        "or \"Improved using Qwen\" in that model's documentation.",
    ],
}
_QWEN21_STUDIO = {"date": "2026-12-09", "mac": "Mac Studio M5 Max (Mac17,14)", "memory_gb": 64, "mlx": "0.32.5",
                  "chip": "Apple M5 Max", "gpu_cores": 40, "frames": 1, "steps": 40, "identical": True}
# Text to image: 57 s at 40 steps (1.44 s/step), 6.1 GB MLX peak, through the Shuttrr engine with mflux --low-ram.
# A one-reference edit of the same picture took 78 s (1.96 s/step) and 10.1 GB; docs/QWENIMAGE21.md has both runs.
# Only the MLX peak was recorded, so peaks_gb (the whole process) is left out and the catalogue fit stays an estimate.
QWEN21_CHECKED: list[dict[str, Any]] = [
    dict(_QWEN21_STUDIO, size="1024x1024", seconds={"low_ram": 57}, mlx_peaks_gb={"low_ram": 6.1}),
]
CATALOG["qwen-image-2.1-q4"] = {
    "name": "Qwen-Image-2.1",
    "summary": "Pictures from a prompt, and edits of a picture you give it (up to 10 references, the first is the "
               "edit target). Strong at keeping a person or style from a reference.",
    "kind": "image", "adapter": "qwen-image-21", "family": "qwen-image-21", "variant": "qwen-image-2.1-q4",
    "task": "image-edit",
    "repo": QWEN_IMG21_Q4["repo"], "folder": "Qwen-Image-2.1-mflux-q4",
    "revision": QWEN_IMG21_Q4["revision"], "files": QWEN_IMG21_Q4["files"],
    "size_gb": round(sum(f["size"] for f in QWEN_IMG21_Q4["files"]) / GB, 1), "min_memory_gb": 16, "min_total_gb": 16,
    "needs": ["Pillow"],
    "check_files": ["model_index.json", "transformer", "text_encoder", "vae", "processor/tokenizer.json"],
    "checked_on": QWEN21_CHECKED,
    "image_default_size": (1024, 1024), "image_default_steps": 40,
    "licence": QWEN21_LICENCE,
    "licence_note": "Qwen Research License: non-commercial research/evaluation only. Commercial use needs a separate "
                    "licence from Qwen.",
    "sample": {"prompt": "A puffin standing on a sea cliff at golden hour, soft coastal light", "width": 1024,
               "height": 1024, "steps": 40, "seed": 42},
}

# Ideogram 4.6 dev (text to image and reference/identity edits; shutter/adapters/ideogram4mlx.py, family in
# shutter/families/ideogram4mlx). The 8-bit MLX build is made on this Mac and stays local (local_only): no download
# flow yet; register its folder in config.json. Licence: Ideogram Non-Commercial Model Agreement (last updated
# December 9, 2026) — click-through, like Qwen-Image-2.1. See THIRD_PARTY_NOTICES.md and the family NOTICE.md.
IDEOGRAM_LICENCE = {
    "name": "Ideogram Non-Commercial Model Agreement",
    "url": "https://huggingface.co/SarthakRawool/Ideogram-4.6-MLX-8bit/blob/main/LICENSE",
    "points": [
        "Non-commercial use is allowed (personal, research, testing/evaluation and non-production use by charities). "
        "Commercial use is allowed only while your combined annual revenue with all affiliates is under "
        "US$1,000,000; if you use it for an employer or client, their revenue counts too. Ideogram can ask for a "
        "written officer certification of revenue and ends the commercial grant 60 days after the month you exceed "
        "the cap unless you sign a separate agreement with Ideogram.",
        "No commercial API, hosting or model service: offering the model or a derivative through an API, SDK, "
        "endpoint, hosting/marketplace or white-label/resale needs a separate written agreement from Ideogram. "
        "Selling the pictures you make is allowed if customers do not receive the model or programmatic access to it.",
        "If you share the model or derivatives, pass on these or stricter terms, include a copy of this agreement "
        "and Ideogram's attribution, mark changed files and make no endorsement claim; each recipient's commercial "
        "eligibility is based on their own revenue.",
        "Comply with applicable laws, trade-compliance rules and the Ideogram Acceptable Use Policy "
        "(https://ideogram.ai/legal/usage-policy): no military or surveillance use, no biometric processing, no "
        "violation of third-party or publicity rights, no unlawful content, no privacy or data-protection "
        "violations, and no high-risk automated decisions (finance, legal, employment, healthcare, housing, "
        "insurance, social welfare and similar).",
        "The agreement has no list of excluded territories; it requires compliance with applicable laws including "
        "trade compliance. Read the full agreement before use; it also covers what you may do with generated "
        "pictures.",
    ],
}
_IDEOGRAM_STUDIO = {"date": "2026-12-15", "mac": "Mac Studio M5 Max (Mac17,14)", "memory_gb": 64, "mlx": "0.32.5",
                    "chip": "Apple M5 Max", "gpu_cores": 40, "frames": 1, "steps": 12, "identical": True}
# 704x1280 (width x height) with two reference pictures, seed 1234, 12 steps, resident step: 55.34 s and an 18.418 GiB
# MLX peak (mx.get_peak_memory(), docs/IDEOGRAM4MLX.md §9.2). Only the MLX peak was recorded, so peaks_gb (whole
# process) is left out and the catalogue fit stays an estimate; only resident is enabled in this build (no_rungs).
IDEOGRAM_CHECKED: list[dict[str, Any]] = [
    dict(_IDEOGRAM_STUDIO, size="1280x704", seconds={"resident": 55.34}, mlx_peaks_gb={"resident": 18.418},
         note="704x1280 with 2 reference pictures; resident memory step; MLX peak 18.418 GiB (mx.get_peak_memory())"),
]
CATALOG["ideogram-4.6-8bit"] = {
    "name": "Ideogram 4.6",
    "summary": "Pictures from a prompt, and reference edits with up to 8 pictures: keep a person, product or style "
               "from the pictures you give it. 12 steps, 8-bit MLX.",
    "kind": "image", "adapter": "ideogram4mlx", "family": "ideogram4mlx", "variant": "ideogram-4.6-dev",
    "task": "t2i",
    "repo": "SarthakRawool/Ideogram-4.6-MLX-8bit", "folder": "Ideogram-4.6-MLX-8bit",
    "local_only": True, "coming_soon": True,
    # 25,168,068,868 B: 23.44 GiB (~25.2 GB decimal) for the four loaded parts
    "size_gb": 23.44, "min_memory_gb": 24, "min_total_gb": 24,
    "needs": ["mlx>=0.31", "Pillow"],
    "check_files": ["ideogram4mlx.json", "transformer", "text_encoder", "vae", "tokenizer/tokenizer.json"],
    "checked_on": IDEOGRAM_CHECKED,
    "no_rungs": True,
    # (height, width): 2048x1536 = the 1536x2048 portrait default (width x height) in request_options
    "image_default_size": (2048, 1536), "image_default_steps": 12,
    "licence": IDEOGRAM_LICENCE,
    "licence_note": "Ideogram Non-Commercial Model Agreement: non-commercial use is allowed; commercial use only "
                    "while you and your affiliates earn under US$1,000,000 a year; no commercial API or hosting "
                    "without a separate written agreement from Ideogram.",
    "sample": {"prompt": "A coastal lighthouse at dusk, soft sea mist, warm window light", "width": 1536,
               "height": 2048, "steps": 12, "seed": 42},
}


def is_audio(model_id: str) -> bool:
    return CATALOG.get(model_id, {}).get("kind") == "audio"


def licence_accepted(cfg: Config, model_id: str) -> bool:
    """Whether the person accepted this model's licence (always True for models without one). Kept in config.json
    as accepted_licences {model id: {"licence", "at"}}."""
    lic = CATALOG.get(model_id, {}).get("licence")
    if not lic or lic.get("click_through") is False:
        return True
    rec = (getattr(cfg, "accepted_licences", None) or {}).get(model_id) or {}
    return rec.get("licence") == lic["name"]


def accept_licence(cfg: Config, model_id: str) -> None:
    lic = CATALOG[model_id].get("licence")
    if not lic:
        return
    fresh = Config.load(cfg.path)
    acc = dict(getattr(fresh, "accepted_licences", None) or {})
    acc[model_id] = {"licence": lic["name"], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    fresh.accepted_licences = acc
    fresh.save()
    cfg.accepted_licences = acc


REMOTE_CHECK_S = 3 * 3600      # re-check a repo that was not complete yet every 3 hours (and at engine start)
_remote_cache: dict[str, tuple[float, bool]] = {}


def remote_ready(model_id: str, files_of: Optional[Callable[[str], list[dict[str, Any]]]] = None,
                 now: Optional[float] = None) -> bool:
    """Whether the model's Hugging Face repo has every pinned file with the pinned size (and LFS sha256 where pinned).
    For entries with `check_remote` (a build whose upload may still be running). Cached: a complete repo stays ready;
    an incomplete one is asked again after REMOTE_CHECK_S. Offline: the last answer (False when there is none)."""
    e = CATALOG[model_id]
    if e.get("coming_soon") or e.get("local_only"):
        return False                     # listed, not downloadable: the repo is not published yet
    if not e.get("check_remote"):
        return True
    now = time.time() if now is None else now
    hit = _remote_cache.get(model_id)
    if hit and (hit[1] or now - hit[0] < REMOTE_CHECK_S):
        return hit[1]
    try:
        have = {f["path"]: f for f in (files_of or _hf_files)(e["repo"])}
        # the Hub gives sha256 only for LFS files; small files (configs, LICENSE) are compared by size here and by
        # sha256 after the download (verify_files)
        ok = all(f["path"] in have and have[f["path"]].get("size") == f["size"]
                 and (not f.get("sha256") or not have[f["path"]].get("sha256")
                      or have[f["path"]].get("sha256") == f["sha256"])
                 for f in e.get("files") or [])
    except Exception:
        ok = hit[1] if hit else False
    _remote_cache[model_id] = (now, ok)
    return ok


def show_unpublished() -> bool:
    return os.environ.get("SHUTTER_SHOW_UNPUBLISHED", "") not in ("", "0", "false")


def default_request_any(model_id: str, total_bytes: int) -> tuple[int, int, int]:
    """(height, width, frames) the model makes by default on this Mac, for any catalog adapter."""
    e = CATALOG[model_id]
    if e.get("kind") == "audio":
        return 0, 0, 0
    if e.get("kind") == "image":
        h, w = (preset_for(model_id, total_bytes)["options"].get("default_size")
                or e.get("image_default_size") or (1024, 1024))
        return int(h), int(w), 1
    if e["adapter"] == "longcat-avatar":
        from shutter.adapters import longcat as L
        h, w = (480, 832) if 0 < total_bytes < L.SMALL_MAC_BYTES else (704, 1312)
        return h, w, 93
    if e["adapter"] == "kandinsky-vsr":
        return 1024, 1536, 121          # the output of a 512x768, 5 s clip at 2x
    if e.get("default_request"):
        h, w, f = e["default_request"]
        return int(h), int(w), int(f)
    if e["adapter"] == "magi2":
        h, w = e.get("default_size") or (448, 256)
        return int(h), int(w), int(e.get("frames", 125))
    return default_request(model_id, total_bytes)


def _measured_entry(e: dict[str, Any], h: int, w: int, f: int, tiled: bool = False) -> dict[str, Any]:
    """The model's `checked_on` entry for this exact request size and decode (tiled or not), or {}. Audio models
    have one size ("audio"): their first entry."""
    if e.get("kind") == "audio":
        return next(iter(e.get("checked_on") or []), {})
    for c in e.get("checked_on") or []:
        if c.get("size") == f"{h}x{w}" and int(c.get("frames", 0)) == f and bool(c.get("vae_tile")) == bool(tiled):
            return c
    return {}


def _default_tiled(e: dict[str, Any], total_bytes: int) -> bool:
    """Whether a Mac with `total_bytes` decodes with the tiled VAE by default (a small Mac, when the model's preset
    turns it on there)."""
    if _base_chip_big_mac(e, total_bytes):
        return bool((e.get("base_chip_options") or {}).get("vae_tile"))
    return bool(0 < total_bytes < SMALL_MAC_BYTES and (e.get("small_mac_options") or {}).get("vae_tile"))


def _measured_peaks(e: dict[str, Any], h: int, w: int, f: int, tiled: bool = False) -> dict[str, int]:
    """Measured peak (bytes) per memory step for this exact request size, from the model's `checked_on`; {} if none."""
    c = _measured_entry(e, h, w, f, tiled)
    return {r: int(float(g) * GB) for r, g in (c.get("peaks_gb") or {}).items()}


def _fast_peak(c: dict[str, Any], peaks: dict[str, int]) -> int:
    """Peak of the step a request runs at full speed: resident when it was measured; otherwise (a model whose
    resident step does not fit the Mac it was measured on) the quickest measured step, by its measured time."""
    if peaks.get("resident"):
        return peaks["resident"]
    secs = {r: float(t) for r, t in (c.get("seconds") or {}).items() if r in peaks}
    if secs:
        return peaks[min(secs, key=secs.get)]
    return 0


def macos_baseline(total_bytes: int) -> int:
    """What macOS itself keeps on this Mac: its wired memory now (clamped to 2.5..6 GB), or 3 GB when the Mac being
    asked about is not this one (or the number cannot be read)."""
    try:
        from shutter.core.memory import default_probe
        s = default_probe().sample()
        if int(s.total) == int(total_bytes) and s.wired:
            return int(min(MACOS_BASELINE_MAX, max(MACOS_BASELINE_MIN, int(s.wired))))
    except Exception:
        pass
    return MACOS_BASELINE


def _mac_size_for(peak: int, floor_gb: int) -> int:
    need = (peak + MACOS_BASELINE) / GB
    return next((g for g in MAC_SIZES_GB if g >= need and g >= floor_gb), max(floor_gb, int(-(-need // 1))))


def classify_fit(model_id: str, total_bytes: int, baseline: Optional[int] = None) -> dict[str, Any]:
    """How a catalog model fits a Mac with `total_bytes` of memory (its total, not what is free right now), at the
    size it would make by default there. usable = total - what macOS keeps (`macos_baseline`, its wired memory):
      recommended  measured at this size, and its full speed peak (resident, or the quickest measured step when
                   resident was not measured) fits in usable with 4 GB to spare for everyday apps; for Wan also
                   measured on a Mac this size or smaller and at most half of the Mac's memory
      barely       its lowest step's peak fits in usable (or it is only an estimate)
      no_fit       its lowest step's peak is more than usable, or the Mac is under the model's smallest Mac
                   (`min_total_gb`, an explicit minimum total memory, wins over any estimate)
    Uses the measured peaks when there are any for this size (and only those), otherwise the engine's estimates.
    Returns {"level", "label", "reason", "detail", "peak_bytes", "measured", "at", "usable_bytes"}."""
    e = CATALOG[model_id]
    if not total_bytes:
        return {"level": "unknown", "label": "", "reason": "This Mac's memory could not be read.",
                "detail": "This Mac's memory could not be read.", "peak_bytes": 0, "measured": False, "at": "",
                "usable_bytes": 0}
    mac_gb = total_bytes / GB
    base = macos_baseline(total_bytes) if baseline is None else int(baseline)
    usable = max(0, int(total_bytes) - base)
    try:
        h, w, f = default_request_any(model_id, total_bytes)
        at = f"{h}x{w} image" if e.get("kind") == "image" else f"{h}x{w}, {f} frames"
    except Exception:
        h = w = f = 0
        at = ""
    # the decode this Mac uses by default (small Macs may get the tiled one from the model's preset)
    tiled = _default_tiled(e, total_bytes)
    audio = e.get("kind") == "audio"
    if audio:
        at = "speech"
    entry = _measured_entry(e, h, w, f, tiled) if (h or audio) else {}
    peaks = _measured_peaks(e, h, w, f, tiled) if (h or audio) else {}
    measured = bool(peaks)
    if not peaks:
        try:
            peaks = _estimates_any(model_id, total_bytes, h, w, f, tiled)
        except Exception:
            peaks = {}
    if peaks and not measured:
        # an estimate never earns the SSD-streaming steps: those numbers are the least trustworthy, so judge an
        # untested model by its lowest step that keeps the whole model in memory
        peaks = {r: v for r, v in peaks.items() if not r.startswith("stream")} or peaks
    low = min(peaks.values()) if peaks else 0
    fast = _fast_peak(entry, peaks) if measured else peaks.get("resident", 0)
    measured_gb = float(entry.get("memory_gb") or 0)
    floor_gb = int(e.get("min_memory_gb") or 0)

    def out(level: str, reason: str, peak: int) -> dict[str, Any]:
        return {"level": level, "label": FIT_LABELS[level], "reason": reason, "detail": reason,
                "peak_bytes": int(peak), "measured": measured, "at": at, "usable_bytes": usable}

    min_total = int(e.get("min_total_gb") or 0)
    if min_total and total_bytes < min_total * GB:
        return out("no_fit", f"Needs a Mac with {min_total} GB or more. This Mac has {mac_gb:.0f} GB.", low)
    if total_bytes < floor_gb * GB or not peaks or low > usable:
        need = _mac_size_for(low, floor_gb)
        if need <= mac_gb:
            need = next((g for g in MAC_SIZES_GB if g > mac_gb), int(mac_gb) * 2)
        return out("no_fit", f"Needs about {need} GB. This Mac has {mac_gb:.0f} GB.", low)
    # Wan: Recommended only from a measurement on a Mac this size or smaller, with the full speed peak at most half
    # of this Mac's memory (the rule the Wan builds were measured against). Every model: room for everyday apps.
    strict = e["adapter"] == "wan"
    # Audio (Drama 3, measured on one big Mac): Recommended only on a Mac the size it was measured on (or bigger) and
    # when the full speed peak is at most 60% of its memory; other sizes say they are not tested yet.
    audio_ok = not audio or (fast <= total_bytes * 0.6 and (not measured_gb or measured_gb <= mac_gb + 0.5))
    if e.get("small_mac_fit") and total_bytes < SMALL_MAC_BYTES and low <= usable:
        return out("barely", e["small_mac_fit"], low)
    if (measured and fast and fast + EVERYDAY_APPS <= usable and audio_ok
            and (not strict or (fast <= total_bytes // 2 and (not measured_gb or measured_gb <= mac_gb + 0.5)))):
        return out("recommended", "Runs at full speed on this Mac." if fast == peaks.get("resident") else
                   "Runs well on this Mac in a lower memory step.", fast)
    roomy = low + EVERYDAY_APPS <= usable
    if strict and measured and measured_gb > mac_gb + 0.5 and fast and fast + EVERYDAY_APPS <= usable:
        return out("barely", f"Measured only on a {measured_gb:.0f} GB Mac; it should run here, but this size of "
                   "Mac is not tested yet.", fast)
    if not measured:
        return out("barely", UNTESTED if roomy else f"{UNTESTED} {TIGHT}", low)
    if audio and fast + EVERYDAY_APPS > usable:
        # the whole model does not fit with room for apps, but an SSD streaming step does (same audio, slower)
        streams = {r: v for r, v in peaks.items() if r.startswith("stream") and v + EVERYDAY_APPS <= usable}
        if streams:
            r = max(streams, key=streams.get)
            fps_all = entry.get("fps") or {}
            slower = (f"about {float(fps_all['resident']) / float(fps_all[r]):.0f}x slower"
                      if fps_all.get(r) and fps_all.get("resident") else "slower")
            res = out("barely", f"Fits by reading part of the model from the SSD as it speaks: the same audio, "
                      f"{slower} (Beta, measured on a Mac Studio, not yet on a Mac this size).", streams[r])
            res["label"] = e.get("stream_note") or res["label"]
            res["streams"] = True
            return res
    if audio:
        where = f" It used {fast / GB:.1f} GB on a {measured_gb:.0f} GB Mac Studio." if measured_gb else ""
        if measured_gb and measured_gb > mac_gb + 0.5:
            return out("barely", f"Not yet tested on this Mac size.{where}", fast or low)
        return out("barely", "Fits, but leaves little memory for other apps while it speaks. Close big apps first.",
                   fast or low)
    if roomy:
        return out("barely", "Runs only in a lower memory step here. It may be slow.", low)
    return out("barely", TIGHT, low)


def memory_line(model_id: str, total_bytes: int) -> str:
    """One line on the memory the model uses on this Mac (not its download size): measured peaks at its default
    request when there are any, else the engine's estimate, marked as such."""
    e = CATALOG[model_id]
    try:
        h, w, f = default_request_any(model_id, total_bytes)
    except Exception:
        return ""
    tiled = _default_tiled(e, total_bytes)
    peaks = _measured_peaks(e, h, w, f, tiled)
    where = ""
    if peaks:
        c = _measured_entry(e, h, w, f, tiled)
        mac = str(c.get("mac") or "").split(" (")[0]
        gb = f" {c['memory_gb']} GB" if c.get("memory_gb") else ""
        where = f" (measured on a{gb} {mac})" if mac else " (measured)"
    else:
        try:
            peaks = _estimates_any(model_id, total_bytes, h, w, f, tiled)
        except Exception:
            peaks = {}
        peaks = {r: v for r, v in peaks.items() if not r.startswith("stream")} or peaks
        where = " (an estimate; not measured yet)"
    if not peaks:
        return ""
    fast, low = peaks.get("resident"), min(peaks.values())
    if fast and fast > low * 1.05:
        return f"Uses about {fast / GB:.1f} GB of memory at full speed, {low / GB:.1f} GB at its lowest step{where}."
    return f"Uses about {low / GB:.1f} GB of memory{where}."


def makes_line(model_id: str, total_bytes: int) -> str:
    """One short line on what the model makes by default on this Mac, with the expected time when there is one,
    e.g. "Makes 1 s 704x1280 clips, about 10 min each on this Mac"."""
    try:
        h, w, f = default_request_any(model_id, total_bytes)
    except Exception:
        return ""
    e = CATALOG[model_id]
    if e.get("kind") == "audio":
        c = _measured_entry(e, 0, 0, 0)
        fps_all = c.get("fps") or {}
        fps = max(fps_all.values(), default=0)
        fit = classify_fit(model_id, total_bytes) if fps else {}
        if fit.get("streams"):
            # this Mac runs it in an SSD streaming step: quote that step's measured speed
            step = next((r for r, v in (c.get("peaks_gb") or {}).items()
                         if int(float(v) * GB) == fit["peak_bytes"]), None)
            fps = float(fps_all.get(step) or min(fps_all.values()))
        if fps:
            rate = fps / AUDIO_FRAMES_PER_S
            speed = (f"about {rate:.1f}x faster than real time" if rate >= 1.15 else "at about real time speed")
            return (f"Makes speech {speed} "
                    f"(measured on a {c.get('memory_gb')} GB {str(c.get('mac', '')).split(' (')[0]})")
        return "Makes speech from text"
    if e.get("kind") == "image":
        t = expected_time(model_id, total_bytes)
        if t.get("seconds"):
            est = "" if t["measured"] else " (estimate)"
            return f"Makes {w}x{h} images, about {_seconds(t['seconds'])} each on this Mac{est}"
        return f"Makes {w}x{h} images on this Mac"
    if e["adapter"] == "longcat-avatar":
        return f"Makes {'480p' if h < 700 else '720p'} talking videos on this Mac"
    if e["adapter"] == "kandinsky-vsr":
        t = expected_time(model_id, total_bytes)
        est = "" if t.get("measured") else " (estimate)"
        return (f"Makes a 5 s {w // 2}x{h // 2} clip twice as big in about {_minutes(t['seconds'])} on this Mac{est}"
                if t.get("seconds") else "Makes clips twice or four times as big")
    if e["adapter"] == "magi2":
        from shutter.adapters.magi2 import seconds_per_step
        sec = seconds_per_step(h, w) * int(e.get("default_steps", 50))
        return f"Makes 10 s {w}x{h} clips with sound, about {_minutes(sec)} each on this Mac (estimate)"
    if e["adapter"] == "magi2full":
        fps = float(e.get("fps") or 12.5)
        t = expected_time(model_id, total_bytes)
        if t.get("seconds"):
            est = "" if t["measured"] else " (estimate)"
            return f"Makes {f / fps:.1f} s {w}x{h} clips with sound, about {_minutes(t['seconds'])} each on this Mac{est}"
        return f"Makes {f / fps:.1f} s {w}x{h} clips with sound on this Mac"
    if e["adapter"] == "wan" and e.get("shape"):
        fps = _wan_fps(e)
        t = expected_time(model_id, total_bytes)
        clip = f"{(f - 1) / fps:.0f} s {h}x{w} clips" if fps else f"{h}x{w} clips"
        if t.get("seconds"):
            est = "" if t["measured"] else " (estimate)"
            return f"Makes {clip}, about {_minutes(t['seconds'])} each on this Mac{est}"
        return f"Makes {clip} on this Mac"
    if e["adapter"] == "ltx25":
        fps = float(e.get("fps") or 24.0)
        return f"Makes {f / fps:.1f} s {w}x{h} clips with sound on this Mac"
    if e["adapter"] == "fasth3":
        # Macs under 24 GB: 640x352 without the 2x decoder (adapters/fasth3.py _small_mac); bigger Macs: 1280x704
        small = 0 < total_bytes < 24 * GB
        ow, oh = (w, h) if small else (2 * w, 2 * h)
        clip = f"{f / 24:.0f} s {ow}x{oh} clips"
        t = expected_time(model_id, total_bytes)
        if t.get("seconds"):
            est = "" if t["measured"] else " (estimate)"
            return f"Makes {clip} with sound, about {_minutes(t['seconds'])} each on this Mac{est}"
        return f"Makes {clip} with sound on this Mac"
    return f"Makes {h}x{w} clips on this Mac"


def _wan_fps(e: dict[str, Any]) -> float:
    from shutter.families.wan.spec import VARIANTS
    return float(VARIANTS.get(e.get("variant", ""), {}).get("fps", 16))


def _seconds(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else _minutes(seconds)


def _minutes(seconds: float) -> str:
    m = seconds / 60
    if m < 1.5:
        return "1 min"
    if m < 90:
        return f"{m:.0f} min"
    return f"{m / 60:.1f} h"


def default_steps(model_id: str, total_bytes: int) -> int:
    """Steps a catalog Wan model runs by default on this Mac (preset, else the variant's own)."""
    opt = preset_for(model_id, total_bytes)["options"].get("default_steps")
    if opt:
        return int(opt)
    if CATALOG[model_id].get("default_steps"):
        return int(CATALOG[model_id]["default_steps"])
    if CATALOG[model_id].get("kind") == "image":
        return int(CATALOG[model_id].get("image_default_steps", 9))
    from shutter.families.wan.spec import VARIANTS
    return int(VARIANTS.get(CATALOG[model_id].get("variant", ""), {}).get("steps", 50))


def _tokens(h: int, w: int, f: int, stride: tuple[int, int, int]) -> int:
    return ((f - 1) // stride[0] + 1) * (h // stride[1] // 2) * (w // stride[2] // 2)


def expected_time(model_id: str, total_bytes: int, h: Optional[int] = None, w: Optional[int] = None,
                  f: Optional[int] = None, steps: Optional[int] = None,
                  tiled: Optional[bool] = None) -> dict[str, Any]:
    """Expected seconds for a Wan request on this Mac (its default unless given), from the model's measured runs:
    the closest measured run (same size and frames and decode first), scaled by the token count, the steps and
    this Mac's GPU cores. `measured` is True only for a run measured at exactly this request on this chip.
    Returns {"seconds", "label", "measured", "basis"}; seconds None when nothing can be said."""
    e = CATALOG[model_id]
    none = {"seconds": None, "label": "", "measured": False, "basis": ""}
    image = e.get("kind") == "image"
    if e.get("adapter") == "fasth3":
        return _fasth3_time(e, total_bytes, h, w, f, tiled)
    if e.get("adapter") == "kandinsky-vsr":
        return _vsr_time(model_id, total_bytes, h, w, f)
    if e.get("adapter") == "magi2full":
        from shutter.families.magi2full import SSD_GB_PER_SEC, default_resident_layers, estimated_seconds
        h, w, f = default_request_any(model_id, total_bytes)
        steps = int(steps or default_steps(model_id, total_bytes))
        resident = default_resident_layers(total_bytes)
        seconds = estimated_seconds(steps, resident)
        gb = f"{total_bytes / GB:.0f} GB " if total_bytes else ""
        return {"seconds": seconds, "label": f"About {_minutes(seconds)} on this Mac (estimate)",
                "measured": False,
                "basis": f"streaming floor from the engine's SSD rate ({SSD_GB_PER_SEC} GB/s) on a {gb}Mac; "
                         f"{resident} resident MoE layers, {steps} steps; not measured yet"}
    if not image and (e.get("adapter") != "wan" or not e.get("shape")):
        return none
    if h is None:
        h, w, f = default_request_any(model_id, total_bytes)
    if image:
        f = 1
    steps = int(steps or default_steps(model_id, total_bytes))
    tiled = _default_tiled(e, total_bytes) if tiled is None else bool(tiled)
    # image: 1 "frame", 16x16 pixel tokens; seconds scale with tokens (attention grows a little faster: kept simple)
    stride = (1, 8, 8) if image else ((4, 16, 16) if e["shape"].get("out_dim") == 48 else (4, 8, 8))
    me = chip_info()
    cores = me.get("gpu_cores") or 0
    runs = []
    for c in e.get("checked_on") or []:
        if c.get("image"):
            continue
        ch, cw = (int(x) for x in str(c.get("size", "0x0")).split("x"))
        secs = c.get("seconds") or {}
        if secs:
            per_step, fixed = float(min(secs.values())) / int(c["steps"]), 0.0
        elif c.get("seconds_per_step"):        # decode measured apart: it does not grow with the steps
            per_step, fixed = float(min(c["seconds_per_step"].values())), float(c.get("decode_s", 0))
        else:
            continue
        total_s = (per_step, fixed)
        exact = (ch, cw, int(c["frames"]), bool(c.get("vae_tile"))) == (h, w, f, tiled)
        same_chip = bool(me.get("name")) and c.get("chip") == me.get("name") and (not cores or
                                                                                  c.get("gpu_cores") == cores)
        rank = (0 if exact else 1, 0 if same_chip else 1,
                abs(_tokens(ch, cw, int(c["frames"]), stride) - _tokens(h, w, f, stride)))
        runs.append((rank, c, total_s, ch, cw))
    if not runs:
        return none
    runs.sort(key=lambda r: r[0])
    rank, c, total_s, ch, cw = runs[0]
    per_step, fixed = total_s
    scale = _tokens(h, w, f, stride) / max(1, _tokens(ch, cw, int(c["frames"]), stride))
    if cores and c.get("gpu_cores"):
        scale *= float(c["gpu_cores"]) / cores
    # a GPU core of another generation is not as fast (M5 cores have Neural Accelerators): chip.GEN_SPEED, estimate
    from shutter.core.chip import gen_speed
    run_chip = str(c.get("chip") or "")
    if not run_chip:                     # older entries name the Mac only ("MacBook Pro M5 (Mac17,2)")
        mm = re.search(r"\bM(\d+)\b", str(c.get("mac") or ""))
        run_chip = f"Apple M{mm.group(1)}" if mm else ""
    g_run, g_me = gen_speed(run_chip), gen_speed(str(me.get("name") or ""))
    if g_run and g_me:
        scale *= g_run / g_me
    seconds = (per_step * steps + fixed) * scale
    measured = rank[0] == 0 and rank[1] == 0 and steps == int(c["steps"])
    gb = f"{c['memory_gb']} GB " if c.get("memory_gb") else ""
    mac = str(c.get("mac") or "").split(" (")[0]
    basis = (f"measured on a {gb}{mac}" if measured else f"scaled from a run on a {gb}{mac}") if mac else ""
    label = (f"About {_seconds(seconds) if image else _minutes(seconds)} on this Mac"
             + ("" if measured else " (estimate)"))
    return {"seconds": round(seconds), "label": label, "measured": measured, "basis": basis}


def _vsr_time(model_id: str, total_bytes: int, h: Optional[int], w: Optional[int], f: Optional[int]) -> dict[str, Any]:
    """Kandinsky VSR: seconds for a clip of output h x w (2x) and f frames on this Mac, from the adapter's time model
    (measured on a 64 GB M5 Max, scaled by tiles, frames, pixels, GPU cores and chip generation)."""
    none = {"seconds": None, "label": "", "measured": False, "basis": ""}
    try:
        from shutter.adapters.kandinsky_vsr import KandinskyVSRAdapter
        from shutter.types import JobRequest
        if h is None:
            h, w, f = default_request_any(model_id, total_bytes)
        a = KandinskyVSRAdapter(model_id, Path("/nonexistent"), {})
        req = JobRequest(model=model_id, params={"input_size": f"{h // 2}x{w // 2}", "input_frames": f,
                                                 "total_bytes": total_bytes})
        try:
            plan = a.choose_plan(req)["plan"]
        except ValueError:
            plan = "tight"
        t = a.seconds_for(req, plan)
    except (ImportError, OSError):   # no MLX/optional runtime on this host (WSL2/Linux): no estimate, not a crash
        return none
    me = chip_info()
    measured = me.get("name") == "Apple M5 Max" and (me.get("gpu_cores") or 0) == 40 and (h, w, f) == (1024, 1536, 121)
    return {"seconds": t["seconds"], "label": f"About {_minutes(t['seconds'])} on this Mac"
            + ("" if measured else " (estimate)"), "measured": measured,
            "basis": "measured on a 64 GB Mac Studio M5 Max" if measured else "scaled from runs on a 64 GB Mac Studio"}


def _fasth3_time(e: dict[str, Any], total_bytes: int, h: Optional[int], w: Optional[int], f: Optional[int],
                 tiled: Optional[bool]) -> dict[str, Any]:
    """FastH3 (always 8 forwards): the closest measured run of this package (same size, frames and decode first),
    scaled by token count and by this Mac's GPU cores and generation. Streaming is partly an SSD read, so a smaller
    chip is not slower in full proportion: the core scaling is an upper bound, labelled as an estimate."""
    from shutter.core.chip import gen_speed
    none = {"seconds": None, "label": "", "measured": False, "basis": ""}
    if h is None:
        h, w, f = e.get("default_request") or (352, 640, 124)
    tiled = _default_tiled(e, total_bytes) if tiled is None else bool(tiled)
    me = chip_info()
    cores = me.get("gpu_cores") or 0
    runs = []
    for c in e.get("checked_on") or []:
        secs = c.get("seconds") or {}
        if not secs:
            continue
        ch, cw = (int(x) for x in str(c.get("size", "0x0")).split("x"))
        exact = (ch, cw, int(c.get("frames", 0)), bool(c.get("vae_tile"))) == (h, w, f, tiled)
        same_chip = bool(me.get("name")) and c.get("chip") == me.get("name") and (not cores or c.get("gpu_cores") == cores)
        runs.append(((0 if exact else 1, 0 if same_chip else 1, abs(ch * cw * int(c.get("frames", 0)) - h * w * f)),
                     c, float(min(secs.values())), ch * cw * int(c.get("frames", 0))))
    if not runs:
        return none
    runs.sort(key=lambda r: r[0])
    rank, c, seconds, toks = runs[0]
    seconds *= (h * w * f) / max(1, toks)
    if cores and c.get("gpu_cores"):
        seconds *= float(c["gpu_cores"]) / cores
    g_run, g_me = gen_speed(str(c.get("chip") or "")), gen_speed(str(me.get("name") or ""))
    if g_run and g_me:
        seconds *= g_run / g_me
    measured = rank[0] == 0 and rank[1] == 0
    gb = f"{c['memory_gb']} GB " if c.get("memory_gb") else ""
    mac = str(c.get("mac") or "").split(" (")[0]
    basis = (f"measured on a {gb}{mac}" if measured else f"scaled from a run on a {gb}{mac}") if mac else ""
    return {"seconds": round(seconds), "label": f"About {_minutes(seconds)} on this Mac" + ("" if measured else " (estimate)"),
            "measured": measured, "basis": basis}


def request_peak(model_id: str, total_bytes: int, h: int, w: int, f: int,
                 tiled: bool) -> tuple[int, dict[str, Any]]:
    """(peak bytes at the lowest memory step, a fit verdict) for one request on this Mac: measured when this exact
    request was measured, else the engine's estimate (whole-model steps only, as classify_fit)."""
    e = CATALOG[model_id]
    if e.get("kind") == "image":
        f = 1
    peaks = _measured_peaks(e, h, w, f, tiled)
    measured = bool(peaks)
    if not peaks:
        try:
            peaks = _estimates_any(model_id, total_bytes, h, w, f, tiled)
        except Exception:
            peaks = {}
    if not peaks:
        return 0, {"level": "unknown", "reason": ""}
    low = min(peaks.values())
    if not total_bytes:
        return low, {"level": "unknown", "reason": ""}
    usable = max(0, total_bytes - macos_baseline(total_bytes))
    tag = "measured" if measured else "an estimate"
    if low > usable:
        return low, {"level": "no_fit", "reason": f"Needs about {low / GB:.1f} GB ({tag}); this Mac can give "
                     f"about {usable / GB:.0f} GB."}
    if low + EVERYDAY_APPS > usable:
        return low, {"level": "barely", "reason": f"About {low / GB:.1f} GB ({tag}): tight on this Mac."}
    return low, {"level": "recommended", "reason": f"About {low / GB:.1f} GB ({tag})."}


def fit_for(model_id: str, total_bytes: int, headroom: int = 0) -> dict[str, Any]:
    """Kept for callers of the old name; `headroom` no longer changes the answer (see classify_fit)."""
    return classify_fit(model_id, total_bytes)


def disk_for(entry: dict[str, Any], free: int, done_bytes: int = 0, installed: bool = False) -> dict[str, Any]:
    """Disk space a download needs (what is left to fetch, plus the converted build when there is one, plus room
    to spare) against `free`. `label` is empty when it fits."""
    if installed:
        return {"ok": True, "need_bytes": 0, "label": ""}
    size = int(entry["size_gb"] * GB)
    need = max(0, size - int(done_bytes or 0)) + DISK_HEADROOM
    if entry.get("needs_conversion"):
        need += int(entry.get("built_size_gb", 0) * GB)
    ok = free <= 0 or free >= need
    return {"ok": ok, "need_bytes": need,
            "label": "" if ok else f"Not enough free disk ({need / GB:.0f} GB needed, {free / GB:.0f} GB free)"}


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def read_state(cfg: Config, model_id: str) -> Optional[dict[str, Any]]:
    p = state_path(cfg, model_id)
    try:
        s = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if s.get("state") in RUNNING and not _pid_alive(s.get("pid")):
        s["state"] = "stopped"   # the process died (sleep, reboot, quit): Resume carries on
    return s


def _write_state(cfg: Config, model_id: str, **fields: Any) -> None:
    p = state_path(cfg, model_id)
    fields.update(id=model_id, updated=time.time())
    host.atomic_write_text(p, json.dumps(fields))


def already_downloaded(folder: Path, entry: dict[str, Any], files: Optional[list[dict[str, Any]]]) -> bool:
    """True when the model's main files are there and every file in Hugging Face's list has its exact size (no
    partial file left from a stopped download). Without a file list (offline) this is never True: a download then
    goes through Hugging Face's own resume, which skips finished files. A complete copy of one of the entry's
    `legacy` revisions also counts (it keeps working, so it is not fetched again)."""
    if not is_complete(folder, entry):
        return False
    if any(folder.glob(".cache/huggingface/download/**/*.incomplete")):
        return False
    if files and _sizes_match(folder, files):
        return True
    return legacy_revision(folder, entry) is not None


def update_for(folder: Path, entry: dict[str, Any], options: Optional[dict[str, Any]] = None
               ) -> Optional[dict[str, Any]]:
    """For an installed model whose pinned file list has files the folder lacks: {"bytes", "label"}; else None.
    Only folders `entry["update_parts"]` names count (other differences are left to the full check), plus the picture
    decoder the model's options pick (an install from before 0.3.8 is offered the Smooth VAE; until it is fetched,
    requests keep using the original)."""
    parts = entry.get("update_parts")
    files = entry.get("files")
    nbytes, labels, count = 0, [], 0
    if parts and files:
        missing = [f for f in files
                   if str(f["path"]).split("/")[0] in parts["folders"] and not (folder / f["path"]).is_file()]
        if missing:
            nbytes += int(sum(int(f.get("size") or 0) for f in missing))
            labels.append(parts["label"])
            count += len(missing)
    choice = vae_choice(entry, options)
    if choice and not vae_installed(folder, entry, choice):
        c = entry["vae_choices"]["choices"][choice]
        nbytes += int(c["download_bytes"])
        labels.append(c["name"])
        count += 1
    if not count:
        return None
    return {"bytes": nbytes, "label": " and the ".join(labels), "files": count,
            **({"vae": choice} if choice and labels[-1] == entry["vae_choices"]["choices"][choice]["name"] else {})}


def legacy_revision(folder: Path, entry: dict[str, Any]) -> Optional[str]:
    """The earlier revision `folder` is a complete copy of (every file of its pinned list, same sizes), else None."""
    for old in entry.get("legacy") or []:
        if old.get("files") and _sizes_match(folder, old["files"]):
            return old.get("revision") or "earlier"
    return None


def _sizes_match(folder: Path, files: list[dict[str, Any]]) -> bool:
    for f in files:
        p = folder / str(f.get("path") or f.get("rfilename") or "")
        size = f.get("size")
        if not p.is_file() or (size is not None and p.stat().st_size != int(size)):
            return False
    return True


def is_complete(folder: Path, entry: dict[str, Any]) -> bool:
    """The model's main files are there. A check_files item that is a tuple is satisfied by any one of its paths."""
    def there(f: Any) -> bool:
        return any((folder / x).exists() for x in f) if isinstance(f, (tuple, list)) else (folder / f).exists()
    return folder.is_dir() and all(there(f) for f in entry["check_files"])


# ---- picture decoder choice (MiniMax-H3-Image: Smooth VAE or the original; entry["vae_choices"])
def vae_choice(entry: dict[str, Any], options: Optional[dict[str, Any]] = None) -> Optional[str]:
    """The VAE the model's options pick ("smooth" / "original"), else the entry's default; None for other models."""
    vc = entry.get("vae_choices")
    if not vc:
        return None
    want = str((options or {}).get(vc["option"]) or "").strip().lower()
    return want if want in vc["choices"] else vc["default"]


def vae_installed(folder: Path, entry: dict[str, Any], choice: str) -> bool:
    """That VAE's folder is complete: the Smooth VAE once converted (written whole, then renamed); the original
    when every pinned vae/ file has its size."""
    c = entry["vae_choices"]["choices"][choice]
    if c["folder"] == SV.FOLDER:
        return SV.is_complete(folder)
    files = [f for f in entry.get("files") or [] if str(f["path"]).split("/")[0] == c["folder"]]
    return _sizes_match(folder, files) if files else (folder / c["folder"] / "model.safetensors.index.json").is_file()


def vae_rows(folder: Optional[Path], entry: dict[str, Any], options: Optional[dict[str, Any]] = None
             ) -> Optional[dict[str, Any]]:
    """What the app shows for the decoder setting: the choice in force, and each choice with whether it is here."""
    vc = entry.get("vae_choices")
    if not vc:
        return None
    sel = vae_choice(entry, options)
    return {"selected": sel, "default": vc["default"], "option": vc["option"],
            "choices": [{"id": k, "label": c["label"], "name": c["name"], "detail": c["detail"], "credit": c["credit"],
                         "download_bytes": int(c["download_bytes"]),
                         "installed": bool(folder is not None and vae_installed(Path(folder), entry, k))}
                        for k, c in vc["choices"].items()]}


def files_for_vae(entry: dict[str, Any], files: Optional[list[dict[str, Any]]], choice: Optional[str]
                  ) -> Optional[list[dict[str, Any]]]:
    """The pinned files a download with this VAE choice fetches: the other choices' folders are left out."""
    if not files or not choice or not entry.get("vae_choices"):
        return files
    skip = {c["folder"] for k, c in entry["vae_choices"]["choices"].items() if k != choice}
    return [f for f in files if str(f.get("path") or "").split("/")[0] not in skip]


def files_present(folder: Path, entry: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
    """The pinned files a copy in `folder` is checked against: with a VAE choice, the files of whichever decoder it
    has (the Smooth VAE alone is a complete copy)."""
    files = entry.get("files")
    if not files or not entry.get("vae_choices"):
        return files
    for k in entry["vae_choices"]["choices"]:
        if vae_installed(folder, entry, k):
            return files_for_vae(entry, files, k)
    return files


# ---- model files already on this Mac (a complete copy registered nowhere, or kept by another Shuttrr home)
def complete_copy(folder: Path, entry: dict[str, Any]) -> bool:
    """`folder` holds a full copy of the model: main files there, no half-downloaded file left, and (when the entry
    has a pinned file list) every pinned file with its exact size, or a complete earlier revision."""
    if not is_complete(folder, entry):
        return False
    if any(folder.glob(".cache/huggingface/download/**/*.incomplete")):
        return False
    files = files_present(folder, entry)
    if files:
        # the model's own files must all match; text docs (README, NOTICE, LICENSE) may be from another revision
        weights = [f for f in files if not _is_doc(str(f.get("path") or ""))]
        return _sizes_match(folder, weights) or legacy_revision(folder, entry) is not None
    return True


def _is_doc(path: str) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    return name.endswith(".md") or name.startswith(("notice", "license", "licence")) or name == ".gitattributes"


def _other_homes(cfg: Config) -> list[Path]:
    """Other Shuttrr homes on this Mac (~/.shutter*, test and branch installs) plus SHUTTER_MODEL_SEARCH folders."""
    here = Path(cfg.home).expanduser().resolve()
    homes: list[Path] = []
    for h in sorted(Path.home().glob(".shutter*")):
        try:
            if h.is_dir() and h.resolve() != here:
                homes.append(h)
        except OSError:
            continue
    for extra in (os.environ.get("SHUTTER_MODEL_SEARCH") or "").split(os.pathsep):
        if extra.strip():
            homes.append(Path(extra.strip()).expanduser())
    return homes


def find_on_disk(cfg: Config, model_id: str) -> Optional[Path]:
    """A complete copy of `model_id` already on this Mac: first this home's models folder, then other Shuttrr
    homes (their models folder, or the folder their config.json registers). None when there is none."""
    e = CATALOG[model_id]
    own = models_home(cfg) / e["folder"]
    if complete_copy(own, e):
        return own
    for home in _other_homes(cfg):
        cands = [home / "models" / e["folder"], home / e["folder"]]
        try:
            spec = (json.loads((home / "config.json").read_text()).get("models") or {}).get(model_id) or {}
            if spec.get("dir"):
                cands.insert(0, Path(os.path.expanduser(spec["dir"])))
        except (OSError, ValueError, AttributeError):
            pass
        for c in cands:
            try:
                if c.resolve() != own.resolve() and complete_copy(c, e):
                    return c
            except OSError:
                continue
    return None


def _link_tree(src: Path, dest: Path) -> None:
    """Hard-link every file of `src` into `dest` (same disk: no extra space, and either copy can be deleted later
    without breaking the other). Raises OSError (EXDEV) when they are on different disks."""
    for root, _dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        if rel.split(os.sep)[0] == ".cache":
            continue
        (dest / rel).mkdir(parents=True, exist_ok=True)
        for name in files:
            d = dest / rel / name
            if not d.exists():
                os.link(os.path.join(root, name), d)


def use_local(model_id: str, cfg: Optional[Config] = None) -> dict[str, Any]:
    """Register a copy already on this Mac instead of downloading it. A copy kept by another Shuttrr home is
    hard-linked into this home's models folder (falls back to using it where it is when the disks differ)."""
    cfg = cfg or Config.load()
    e = CATALOG[model_id]
    src = find_on_disk(cfg, model_id)
    if src is None:
        raise DownloadError(f"no complete copy of {e['name']} on this Mac")
    dest = models_home(cfg) / e["folder"]
    linked = False
    if src.resolve() != dest.resolve():
        try:
            _link_tree(src, dest)
            linked = True
            if not complete_copy(dest, e):
                raise OSError("linked copy incomplete")
        except OSError:
            dest = src
    preset = register(cfg, model_id, dest)
    total = folder_bytes(dest)
    done = dict(state="done", pid=os.getpid(), dir=str(dest), total_bytes=total, done_bytes=total, started=time.time(),
                notes=preset["notes"], verified="sizes" if e.get("files") else "files", already=True, local=True,
                verified_detail=("Found on this Mac: " + str(src) + (" (linked, no extra disk space)" if linked else ""))
                if src != dest or linked else "Found on this Mac")
    _write_state(cfg, model_id, **done)
    return done


def folder_bytes(folder: Path) -> int:
    """Bytes on disk under `folder`, partial downloads included; Hugging Face's own bookkeeping is left out of
    nothing on purpose: `.cache/huggingface/download/*.incomplete` is where a file grows before it is moved."""
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            total += st.st_size
    return total


def catalog_rows(cfg: Optional[Config] = None) -> list[dict[str, Any]]:
    """One row per downloadable model: what it is, whether it is installed, and any download in progress."""
    cfg = cfg or Config.load()
    total = total_memory()
    rows = []
    for mid, e in CATALOG.items():
        spec = cfg.models.get(mid) or {}
        folder = Path(os.path.expanduser(spec["dir"])) if spec.get("dir") else models_home(cfg) / e["folder"]
        installed = bool(spec) and is_complete(folder, e)
        local = None if installed else find_on_disk(cfg, mid)
        st = read_state(cfg, mid)
        if e.get("hidden") and not installed and not (st and st.get("state") in RUNNING):
            continue
        if e.get("unpublished") and not installed and not show_unpublished():
            continue
        if installed and st and st.get("state") in RUNNING + ("stopped", "failed", "cancelled"):
            st = None if st.get("state") not in RUNNING else st
        try:
            free = shutil.disk_usage(folder if folder.exists() else _existing_parent(folder)).free
        except OSError:
            free = 0
        preset = preset_for(mid, total)
        checked = e.get("checked_on")
        if installed and e.get("adapter") == "wan":
            try:
                checked = json.loads((folder / "shuttrr.json").read_text()).get("checked_on", checked)
            except (OSError, ValueError):
                pass
        fit = fit_for(mid, total, cfg.headroom_for(total) if total else 0)
        disk = disk_for(e, free, (st or {}).get("done_bytes", 0) if (st or {}).get("state") != "converting" else 0,
                        installed or local is not None)
        update = update_for(folder, e, spec.get("options")) if installed else None
        rows.append({
            "id": mid, "name": e["name"], "summary": e["summary"], "kind": e["kind"],
            "source": e.get("source") or e["repo"], "audio": bool(e.get("audio")),
            "fit": fit, "disk": disk, "makes": makes_line(mid, total), "memory": memory_line(mid, total),
            "recommended": fit["level"] == "recommended",
            "sample": e.get("sample"),
            "size_bytes": int(e["size_gb"] * GB), "min_memory_bytes": int(e["min_memory_gb"] * GB),
            "fits_this_mac": total == 0 or fit["level"] != "no_fit",
            "dir": str(folder), "installed": installed, "free_bytes": free,
            "notes": preset["notes"], "download": st,
            "needs_conversion": bool(e.get("needs_conversion")),
            "built_size_bytes": int(e.get("built_size_gb", e["size_gb"]) * GB),
            "size_approximate": bool(e.get("size_approximate")),
            "checked_on": checked,
            "licence": e.get("licence"),
            "licence_accepted": licence_accepted(cfg, mid),
            "available": installed or local is not None or remote_ready(mid),
            # a complete copy already on this Mac (unregistered, or kept by another Shuttrr home): the app offers
            # "Use Files on This Mac" and nothing is downloaded
            "on_disk": None if local is None else {"dir": str(local), "elsewhere": local.parent != models_home(cfg)},
            "availability_note": "" if installed or local is not None or remote_ready(mid) else
                                 ("Coming soon: the model files are not published yet." if e.get("coming_soon") else
                                  "Coming soon: the model files are still uploading. Check back later."),
            "coming_soon": bool(e.get("coming_soon")) and not installed and local is None,
            "beta": bool(e.get("beta")),
            # installed, but files a newer Shuttrr needs are missing (e.g. H3-Image's picture reader): Download fetches
            # only those
            "update": update,
            # MiniMax-H3-Image's picture decoder: the choice in force and which choices are on disk
            "vae": vae_rows(folder if installed else None, e, spec.get("options")),
        })
    resolve_variants(rows, total)
    # Recommended, then Fits but barely, then Doesn't fit (stable within each group)
    order = {"recommended": 0, "barely": 1, "unknown": 1, "no_fit": 2}
    rows.sort(key=lambda r: order.get(r["fit"]["level"], 1))
    return rows


def _rule_matches(rule: dict[str, Any], total_bytes: int, chip: dict[str, Any]) -> bool:
    """A variant's `recommend` rule for this Mac: min_ram_gb <= memory < max_ram_gb, chip tier in `chips`."""
    gb = total_bytes / GB if total_bytes else 0
    if rule.get("min_ram_gb") is not None and gb < float(rule["min_ram_gb"]):
        return False
    if rule.get("max_ram_gb") is not None and gb >= float(rule["max_ram_gb"]):
        return False
    if rule.get("chips") and (chip.get("tier") or "") not in rule["chips"]:
        return False
    return True


def resolve_variants(rows: list[dict[str, Any]], total_bytes: int, chip: Optional[dict[str, Any]] = None) -> None:
    """Models with several packages (catalog `group`) get one card in Download a Model: every variant is listed, the
    one for this Mac is marked (`variant_pick`) and preselected, with a one-line why. Pick: the first variant whose
    `recommend` rule matches this Mac and that fits (Recommended, else Fits but barely); else the smallest one that
    fits; else the smallest. An installed variant does not change the pick (the card shows it as installed)."""
    try:
        chip = chip if chip is not None else chip_info()
    except Exception:
        chip = {}
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        e = CATALOG.get(r["id"], {})
        r["group"] = e.get("group") or r["id"]
        r["variant_label"] = e.get("variant_label", "")
        r["variant_pick"] = False
        r["variant_reason"] = ""
        groups.setdefault(r["group"], []).append(r)
    rank = {"recommended": 0, "barely": 1, "unknown": 1, "no_fit": 2}
    gb = round(total_bytes / GB) if total_bytes else 0
    for members in groups.values():
        if len(members) < 2:
            continue
        fits = [r for r in members if r["fit"]["level"] != "no_fit"]
        ruled = [r for r in fits if _rule_matches(CATALOG[r["id"]].get("recommend") or {}, total_bytes, chip)]
        if not fits:                      # nothing fits this Mac: no badge, each package says why
            for r in members:
                r["variant_reason"] = r["fit"]["reason"]
            continue
        pool = sorted(ruled or fits, key=lambda r: (rank.get(r["fit"]["level"], 1), r["size_bytes"]))
        pick = pool[0]
        pick["variant_pick"] = True
        e = CATALOG[pick["id"]]
        gen = next((c.get("gen_peak_gb") for c in e.get("checked_on") or [] if c.get("gen_peak_gb")), None)
        mac = f"your {gb} GB Mac" if gb else "this Mac"
        pick["variant_reason"] = (f"Best for {mac}: {pick['size_bytes'] / GB:.1f} GB download"
                                  + (f", about {gen:.0f} GB while generating" if gen else "") + ".")
        for r in members:
            if r is pick:
                continue
            if r["fit"]["level"] == "no_fit":
                r["variant_reason"] = r["fit"]["reason"]
            else:
                rule = CATALOG[r["id"]].get("recommend") or {}
                if rule.get("min_ram_gb") and gb and gb < rule["min_ram_gb"]:
                    r["variant_reason"] = f"Meant for Macs with {rule['min_ram_gb']:.0f} GB or more."
                else:
                    r["variant_reason"] = f"Also runs here: {r['size_bytes'] / GB:.1f} GB download."


def _existing_parent(p: Path) -> Path:
    p = Path(p)
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def register(cfg: Config, model_id: str, folder: Path, total_bytes: Optional[int] = None) -> dict[str, Any]:
    """Write the model into config.json with this Mac's preset. Existing options the user set are kept."""
    e = CATALOG[model_id]
    preset = preset_for(model_id, total_memory() if total_bytes is None else total_bytes)
    cfg = Config.load(cfg.path)   # re-read: the engine may have saved settings while we downloaded
    spec = dict(cfg.models.get(model_id) or {})
    # this Mac's starting values, then whatever the person saved themselves (options.user_keys); other old
    # options a previous version wrote give way to the new preset
    old = dict(spec.get("options") or {})
    user = set(old.get("user_keys") or [])
    options = {k: v for k, v in old.items() if k not in preset["options"] or k in user}
    options.update({k: v for k, v in preset["options"].items() if k not in user})
    spec.update(adapter=e["adapter"], dir=str(folder), options=options)
    cfg.models[model_id] = spec
    for k, v in preset["settings"].items():
        setattr(cfg, k, v)
    cfg.save()
    return preset


def register_build(cfg: Config, model_id: str, folder: Path, adapter: str = "wan") -> dict[str, Any]:
    """Write a model the user built (`shutter convert --add`) into config.json. Options already set are kept."""
    cfg = Config.load(cfg.path)
    spec = dict(cfg.models.get(model_id) or {})
    spec.update(adapter=adapter, dir=str(Path(folder).expanduser().resolve()))
    cfg.models[model_id] = spec
    cfg.save()
    return spec


def _hf_download(repo: str, folder: Path, revision: Optional[str] = None, skip: Iterable[str] = (),
                 only: Optional[list[str]] = None) -> None:
    from huggingface_hub import snapshot_download
    # sample clips on the model page are not part of the model; `skip`: folders this download leaves out (the
    # picture decoder that was not chosen); `only`: just these files (the rest of the model is already here)
    snapshot_download(repo_id=repo, local_dir=str(folder), revision=revision or None,
                      ignore_patterns=["samples/*"] + [f"{d}/*" for d in skip], allow_patterns=only or None)


def _hf_total(repo: str) -> int:
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    return sum(int(s.size or 0) for s in info.siblings)


def _hf_files(repo: str) -> list[dict[str, Any]]:
    """Hugging Face's file list for `repo`: [{"path", "size", "sha256"}]; sha256 is None for small non-LFS files."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    out = []
    for s in info.siblings:
        lfs = getattr(s, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None and not isinstance(lfs, dict) else (lfs or {}).get("sha256")
        out.append({"path": s.rfilename, "size": int(s.size or 0) if s.size is not None else None, "sha256": sha})
    return out


DISK_HEADROOM = 5 * GB   # free space a download leaves on top of the files it still has to fetch


def _sha256(path: Path, on_bytes: Optional[Callable[[int], None]] = None) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            if on_bytes:
                on_bytes(len(chunk))
    return h.hexdigest()


def verify_files(folder: Path, files: Optional[list[dict[str, Any]]], *, hash_files: bool = True,
                 on_bytes: Optional[Callable[[int], None]] = None) -> tuple[list[str], str]:
    """Check a finished download against Hugging Face's file list. Returns (bad paths, how it was checked):
    "sha256" when every LFS file's checksum matched, "sizes" when only sizes could be checked, "files" when no
    list was available (offline), in which case only the model's own check_files were looked at."""
    if not files:
        return [], "files"
    bad: list[str] = []
    hashed = False
    for f in files:
        p = folder / f["path"]
        try:
            size = p.stat().st_size
        except OSError:
            bad.append(f["path"])
            continue
        if f.get("size") is not None and size != int(f["size"]):
            bad.append(f["path"])
            continue
        if hash_files and f.get("sha256"):
            hashed = True
            if _sha256(p, on_bytes) != f["sha256"]:
                bad.append(f["path"])
    return bad, ("sha256" if hashed else "sizes")


def download(model_id: str, cfg: Optional[Config] = None, *, folder: Optional[str] = None,
             on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
             fetch: Optional[Callable[[str, Path], None]] = None,
             total_of: Optional[Callable[[str], int]] = None, poll_s: float = 1.0,
             files_of: Optional[Callable[[str], list[dict[str, Any]]]] = None,
             smooth_fetch: Optional[Callable[..., Any]] = None) -> dict[str, Any]:
    """Fetch `model_id` into the models folder, check it against Hugging Face's file list, then register it.
    Blocks until it is done. `fetch`, `total_of`, `files_of` and `smooth_fetch` exist for tests (with `total_of`
    alone no file list is fetched). Raises DownloadError with a plain sentence when it cannot start or fails.

    MiniMax-H3-Image: only the picture decoder the model's options pick is fetched (the Smooth VAE by default, read
    from Ostris's page and converted; or vae/ from Shuttrr's repo). Run on an installed model, it fetches just the
    chosen decoder when that is the only thing missing."""
    if model_id not in CATALOG:
        raise DownloadError(f"unknown model '{model_id}'. Available: {', '.join(CATALOG)}")
    cfg = cfg or Config.load()
    e = CATALOG[model_id]
    if e.get("local_only"):
        raise DownloadError(f"{e['name']} has no download yet. {LOCAL_ONLY_NOTE}")
    dest = Path(os.path.expanduser(folder)) if folder else models_home(cfg) / e["folder"]
    prior = read_state(cfg, model_id)
    if prior and prior.get("state") in RUNNING and int(prior.get("pid", 0)) != os.getpid():
        raise DownloadError(f"{e['name']} is already {prior['state']}")
    if e.get("converter") == "qwenimage":
        return _download_and_convert_qwen(model_id, cfg, e, dest, on_progress=on_progress, fetch=fetch,
                                          poll_s=poll_s)
    if e.get("needs_conversion"):
        return _download_and_convert(model_id, cfg, e, dest, on_progress=on_progress, fetch=fetch,
                                     total_of=total_of, poll_s=poll_s)
    dest.mkdir(parents=True, exist_ok=True)
    # the saved choice, read fresh (the engine may have just saved it)
    choice = vae_choice(e, ((Config.load(cfg.path).models or {}).get(model_id) or {}).get("options")
                        if e.get("vae_choices") else None)
    skip_dirs = [c["folder"] for k, c in e["vae_choices"]["choices"].items() if k != choice] if choice else []
    need_smooth = choice == "smooth" and not SV.is_complete(dest)
    files: Optional[list[dict[str, Any]]] = None
    if files_of is not None:
        try:
            files = list(files_of(e["repo"]))
        except Exception:
            files = None
    elif e.get("files"):
        files = list(e["files"])   # the pinned revision's list: no request needed, checksums known ahead
    elif total_of is None:
        try:
            files = list(_hf_files(e["repo"]))
        except Exception:
            files = None   # offline or Hugging Face unreachable: sizes are checked against nothing, said below
    files = files_for_vae(e, files, choice)
    try:
        if total_of is not None:
            total = int(total_of(e["repo"]))
        else:
            total = sum(int(f.get("size") or 0) for f in files or [])
            total += SV.DOWNLOAD_BYTES if need_smooth else 0
        total = total or int(e["size_gb"] * GB)
    except Exception:
        total = int(e["size_gb"] * GB)
    # only the Smooth VAE is missing (an install from before 0.3.8, or switching back to it): progress counts its
    # own bytes, and Shuttrr's repo is not asked for anything
    # (text docs such as README / NOTICE may be from another revision, as for a complete copy)
    weights = [f for f in files or [] if not _is_doc(str(f.get("path") or ""))]
    smooth_only = need_smooth and bool(weights) and is_complete(dest, e) and _sizes_match(dest, weights)
    if smooth_only:
        total = SV.DOWNLOAD_BYTES
    # only the original decoder is missing (switching to it on an install that has the Smooth VAE): fetch just vae/
    # from Shuttrr's repo and check just those files (the rest was checked when it came)
    vae_only: list[dict[str, Any]] = []
    if choice == "original" and files and is_complete(dest, e):
        vdir = e["vae_choices"]["choices"]["original"]["folder"]
        missing = [f for f in files if not _is_doc(str(f.get("path") or "")) and not _sizes_match(dest, [f])]
        if missing and all(str(f["path"]).split("/")[0] == vdir for f in missing):
            vae_only = missing
            total = sum(int(f.get("size") or 0) for f in missing)
    have = 0 if smooth_only else folder_bytes(dest)
    base = dict(pid=os.getpid(), dir=str(dest), total_bytes=total, started=time.time())
    if choice:
        base["vae"] = choice
    # with a decoder choice, a copy whose weights all match is there (docs may be from another revision): switching
    # between two decoders already on disk fetches and re-checks nothing
    weights_there = bool(choice) and bool(weights) and is_complete(dest, e) and _sizes_match(dest, weights)
    if (already_downloaded(dest, e, files) or weights_there) and not need_smooth:
        # Every file is there with Hugging Face's size: nothing to fetch. Register it (if it was not) and stop.
        preset = register(cfg, model_id, dest)
        old = None if files and _sizes_match(dest, files) else legacy_revision(dest, e)
        detail = "Already downloaded: every file is there with the size Hugging Face lists"
        if old:
            detail += " (an earlier version of this model, which keeps working)"
            base["total_bytes"] = total = folder_bytes(dest)
        done = dict(state="done", done_bytes=total, notes=preset["notes"], verified="sizes", already=True,
                    verified_detail=detail, legacy_revision=old, **base)
        _write_state(cfg, model_id, **done)
        if on_progress:
            on_progress(done)
        return done
    free = shutil.disk_usage(dest).free
    need = max(0, total - have) + DISK_HEADROOM
    if free < need:
        msg = (f"not enough free disk space: {e['name']} needs {need / GB:.0f} GB free "
               f"(what is left to download plus {DISK_HEADROOM // GB} GB to spare), "
               f"this disk has {free / GB:.0f} GB free")
        _write_state(cfg, model_id, state="failed", done_bytes=have, error=msg, **base)
        raise DownloadError(msg)

    stop = threading.Event()
    cancelled = threading.Event()
    smooth_done = [0]

    def tick() -> dict[str, Any]:
        got = (smooth_done[0] if smooth_only else
               folder_bytes(dest / e["vae_choices"]["choices"]["original"]["folder"]) if vae_only else folder_bytes(dest))
        s = dict(state="downloading", done_bytes=min(total, got), **base)
        _write_state(cfg, model_id, **s)
        if on_progress:
            on_progress(s)
        return s

    def watch() -> None:
        while not stop.wait(poll_s):
            tick()

    def on_term(signum, frame):  # noqa: ARG001
        cancelled.set()
        raise KeyboardInterrupt

    old = None
    if threading.current_thread() is threading.main_thread():
        old = signal.signal(signal.SIGTERM, on_term)
    tick()
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        if smooth_only:
            pass
        elif vae_only and fetch is None:
            _hf_download(e["repo"], dest, e.get("revision"), only=[str(f["path"]) for f in vae_only])
        elif fetch is not None:
            fetch(e["repo"], dest)
        else:
            # `download_skip`: folders of the repo that are not part of the model (e.g. promo assets)
            skip_all = list(skip_dirs or []) + [d for d in e.get("download_skip") or [] if d not in (skip_dirs or [])]
            if skip_all:
                _hf_download(e["repo"], dest, e.get("revision"), skip_all)
            else:
                _hf_download(e["repo"], dest, e.get("revision"))
        if need_smooth:
            def smooth_progress(done_b: int, _total: int) -> None:
                smooth_done[0] = done_b
            (smooth_fetch or SV.fetch)(dest, on_progress=smooth_progress)
    except KeyboardInterrupt:
        stop.set()
        _write_state(cfg, model_id, state="cancelled", done_bytes=folder_bytes(dest), **base)
        raise DownloadError("download stopped. Start it again to carry on from where it stopped") from None
    except Exception as ex:
        stop.set()
        msg = _plain_error(ex)
        _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(dest), error=msg, **base)
        raise DownloadError(msg) from ex
    finally:
        stop.set()
        t.join(timeout=5)
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    if not is_complete(dest, e):
        msg = "the download finished but files are missing. Start it again to fetch the rest"
        _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(dest), error=msg, **base)
        raise DownloadError(msg)
    # Check every file against Hugging Face's list. Files that do not match are deleted so a restart fetches them.
    checked = [0]

    def hashed(n: int) -> None:
        checked[0] += n
        _write_state(cfg, model_id, state="downloading", phase="verifying", done_bytes=total,
                     verified_bytes=checked[0], **base)

    _write_state(cfg, model_id, state="downloading", phase="verifying", done_bytes=total, verified_bytes=0, **base)
    # the rest of the model was checked when it was downloaded; the Smooth VAE checked its own pinned checksums
    bad, how = ([], "smooth") if smooth_only else verify_files(dest, vae_only or files, on_bytes=hashed)
    if bad:
        for rel in bad:
            try:
                (dest / rel).unlink()
            except OSError:
                pass
        msg = (f"{len(bad)} downloaded file{'s' if len(bad) != 1 else ''} did not match Hugging Face's list "
               f"(first: {bad[0]}). They were removed. Start the download again to fetch them")
        _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(dest), error=msg, **base)
        raise DownloadError(msg)
    _remove_stale(dest, e, files)
    preset = register(cfg, model_id, dest)
    verified = {"sha256": "every file's size and checksum match Hugging Face's list",
                "sizes": "every file's size matches Hugging Face's list (no checksums were published)",
                "files": "Hugging Face could not be reached to check the files, so only the model's main "
                         "files were checked to be there",
                "smooth": "the Smooth VAE's downloaded parts match their pinned checksums"}[how]
    if need_smooth and how != "smooth":
        verified += "; the Smooth VAE's downloaded parts match their pinned checksums"
    done = dict(state="done", done_bytes=total, notes=preset["notes"], verified=how, verified_detail=verified,
                **base)
    _write_state(cfg, model_id, **done)
    if on_progress:
        on_progress(done)
    return done


def _remove_stale(dest: Path, e: dict[str, Any], files: Optional[list[dict[str, Any]]]) -> None:
    """After a checked download of the pinned revision: delete files that only an earlier revision had (a stopped
    download of the old version resumed as the new one would otherwise keep, e.g., the 11 GB bf16 text encoder)."""
    if not files or not e.get("legacy"):
        return
    keep = {f["path"] for f in files}
    for old in e["legacy"]:
        for f in old.get("files") or []:
            if f["path"] not in keep:
                try:
                    (dest / f["path"]).unlink()
                except OSError:
                    pass


def _wan_preflight(model_id: str, cfg: Config, e: dict[str, Any], src_dir: Path, dest: Path,
                   total_bytes: int) -> dict[str, Path]:
    """Checks before a big Wan download, so it never runs only to fail at the end. Returns the parts to borrow
    from installed models ({part: folder}). Raises DownloadError with the reason."""
    from shutter.families import family
    from shutter.families.wan import sources

    ck = wan_checkpoint(model_id)
    if total_bytes:
        reasons = family("wan").check_memory(ck, total_bytes)
        if reasons:
            raise DownloadError(f"{e['name']} cannot run on this Mac, so Shuttrr will not download it. "
                                + " ".join(reasons) + f" It needs a Mac with at least {e['min_memory_gb']} GB.")
    # The official repos ship the text encoder and VAE as PyTorch .pth files.
    ck.parts = {}
    ck.missing = list(sources.PARTS)
    have_torch = sources.torch_available()
    borrow = sources.find_parts(ck, sources.candidate_dirs(_model_roots(cfg), exclude=[dest, src_dir]),
                                names=["text_encoder", "tokenizer", "vae"], have_torch=False)
    if not have_torch:
        lacking = [n for n in ("text_encoder", "vae") if n not in borrow]
        if lacking:
            what = " and ".join("the text encoder" if n == "text_encoder" else "the VAE" for n in lacking)
            vae_note = (" Nothing else has the Wan 2.2 VAE that this model needs, so PyTorch is required."
                        if "vae" in lacking and sources.want_vae(ck) == "wan2.2" else
                        " An installed LongCat model or Wan build can supply them instead.")
            raise DownloadError(
                f"{e['name']} comes with {what} as PyTorch (.pth) files, and PyTorch is not installed in "
                f"Shuttrr's Python, so the download could not be converted.{vae_note} Install PyTorch with: "
                f"{sys.executable} -m pip install torch")
    return borrow


def _model_roots(cfg: Config) -> list[Path]:
    roots = [models_home(cfg)]
    for spec in cfg.models.values():
        if spec.get("dir") and str(spec.get("adapter", "")).startswith(("wan", "longcat")):
            roots.append(Path(os.path.expanduser(str(spec["dir"]))))
    return roots


def _download_and_convert(model_id: str, cfg: Config, e: dict[str, Any], dest: Path, *,
                          on_progress: Optional[Callable[[dict[str, Any]], None]],
                          fetch: Optional[Callable[[str, Path], None]],
                          total_of: Optional[Callable[[str], int]], poll_s: float) -> dict[str, Any]:
    """A model with no published Shuttrr build: fetch the source repo, then convert it into `dest`. The convert step
    writes its progress into the same state file with state "converting"."""
    from shutter.families.wan import sources
    from shutter.families.wan.convert import ConvertError, convert

    src_dir = models_home(cfg) / e["source_folder"]
    base0 = dict(pid=os.getpid(), dir=str(dest), source_dir=str(src_dir), started=time.time())
    try:
        borrow = _wan_preflight(model_id, cfg, e, src_dir, dest, total_memory())
    except DownloadError as ex:
        _write_state(cfg, model_id, state="failed", done_bytes=0, total_bytes=int(e["size_gb"] * GB),
                     error=str(ex), **base0)
        raise
    already_built = is_complete(dest, e)
    if not already_built:
        src_dir.mkdir(parents=True, exist_ok=True)
        try:
            total = int((total_of or _hf_total)(e["repo"])) or int(e["size_gb"] * GB)
        except Exception:
            total = int(e["size_gb"] * GB)
        have = folder_bytes(src_dir)
        free = shutil.disk_usage(_existing_parent(dest)).free
        need = max(0, total - have) + int(e["built_size_gb"] * GB) + 3 * GB
        base = dict(base0, total_bytes=total)
        if free < need:
            msg = (f"not enough free disk space: {e['name']} needs {need / GB:.0f} GB more (the original download "
                   f"plus the converted build), this disk has {free / GB:.0f} GB free")
            _write_state(cfg, model_id, state="failed", done_bytes=have, error=msg, **base)
            raise DownloadError(msg)
        _run_with_progress(cfg, model_id, base, "downloading", src_dir, total,
                           lambda: (fetch or _hf_download)(e["repo"], src_dir), on_progress, poll_s)

        # convert
        built_total = int(e["built_size_gb"] * GB)
        cbase = dict(base0, total_bytes=built_total)
        stage = ["Checking the download"]

        def report(line: str) -> None:
            stage[0] = line.strip()

        def run_convert() -> None:
            from shutter.families import inspect as inspect_ckpt
            ck = inspect_ckpt(src_dir)
            if ck is None:
                raise ConvertError("the download is not a Wan model Shuttrr recognises")
            # parts the download lacks, or has only as .pth without PyTorch: from the models found before
            extra = {k: borrow[k] for k in sources.needed(ck) if k in borrow}
            # an interrupted conversion left files with the same names: convert writes over them
            convert(src_dir, dest, bits=8, text_encoder=extra.get("text_encoder"), vae=extra.get("vae"),
                    tokenizer=extra.get("tokenizer"), report=report)

        _run_with_progress(cfg, model_id, cbase, "converting", dest, built_total, run_convert, on_progress,
                           poll_s, stage=stage)
    if not is_complete(dest, e):
        msg = "the conversion finished but the build is incomplete. Start it again to redo the conversion"
        _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(dest), error=msg,
                     total_bytes=int(e["built_size_gb"] * GB), **base0)
        raise DownloadError(msg)
    register(cfg, model_id, dest)
    notes = [f"Converted to Shuttrr's 8-bit build in {dest}."]
    if src_dir.exists():
        notes.append(f"The original download is in {src_dir} ({folder_bytes(src_dir) / GB:.0f} GB). Shuttrr does "
                     "not need it any more; delete it to free the space.")
    done = dict(state="done", done_bytes=folder_bytes(dest), total_bytes=folder_bytes(dest), notes=notes, **base0)
    _write_state(cfg, model_id, **done)
    if on_progress:
        on_progress(done)
    return done


def _download_and_convert_qwen(model_id: str, cfg: Config, e: dict[str, Any], dest: Path, *,
                               on_progress: Optional[Callable[[dict[str, Any]], None]],
                               fetch: Optional[Callable[..., None]], poll_s: float) -> dict[str, Any]:
    """Qwen-Image-Edit-2511: fetch the pinned mflux-community q6 build and the Lightning LoRA, check every file's
    sha256, convert on this Mac (renames the stored 6-bit transformer; adds the 8 / 4-bit prompt readers), put the LoRA
    in lora/. `fetch(repo, folder, revision, only)` stands in for Hugging Face in tests."""
    from shutter.families.qwenimage.convert import convert as qconvert
    src_dir = models_home(cfg) / e["source_folder"]
    lora_dir = src_dir / "_lora"
    base0 = dict(pid=os.getpid(), dir=str(dest), source_dir=str(src_dir), started=time.time())
    if not is_complete(dest, e) or not (dest / "lora" / e["lora_files"][0]["path"]).exists():
        files = list(e["source_files"])
        total = sum(int(f["size"]) for f in files) + sum(int(f["size"]) for f in e["lora_files"])
        have = folder_bytes(src_dir) if src_dir.exists() else 0
        free = shutil.disk_usage(_existing_parent(dest)).free
        need = max(0, total - have) + int(e["built_size_gb"] * GB) + 3 * GB
        base = dict(base0, total_bytes=total)
        if free < need:
            msg = (f"not enough free disk space: {e['name']} needs {need / GB:.0f} GB more (the download plus the "
                   f"converted build), this disk has {free / GB:.0f} GB free")
            _write_state(cfg, model_id, state="failed", done_bytes=have, error=msg, **base)
            raise DownloadError(msg)
        src_dir.mkdir(parents=True, exist_ok=True)
        get = fetch or (lambda repo, folder, revision, only: _hf_download(repo, folder, revision=revision, only=only))

        def fetch_all() -> None:
            get(e["repo"], src_dir, e["source_revision"], [f["path"] for f in files])
            get(e["lora_repo"], lora_dir, e["lora_revision"], [f["path"] for f in e["lora_files"]])
        _run_with_progress(cfg, model_id, base, "downloading", src_dir, total, fetch_all, on_progress, poll_s)
        bad, how = verify_files(src_dir, files)
        bad += [f"lora/{b}" for b in verify_files(lora_dir, e["lora_files"])[0]]
        if bad:
            msg = f"the download does not match the pinned files: {', '.join(bad[:4])}. Start it again"
            _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(src_dir), error=msg, **base)
            raise DownloadError(msg)
        built_total = int(e["built_size_gb"] * GB)
        stage = ["Converting"]

        def run_convert() -> None:
            qconvert(src_dir, dest, None, (8,), src_dir / "tokenizer" / "tokenizer.json",
                     log=lambda line: stage.__setitem__(0, str(line).strip()))
            (dest / "lora").mkdir(exist_ok=True)
            for f in e["lora_files"]:
                shutil.copyfile(lora_dir / f["path"], dest / "lora" / f["path"])
        _run_with_progress(cfg, model_id, dict(base0, total_bytes=built_total), "converting", dest, built_total,
                           run_convert, on_progress, poll_s, stage=stage)
    extra = _qwen_extra_loras(cfg, model_id, e, dest, lora_dir, base0, get=fetch, on_progress=on_progress,
                              poll_s=poll_s) if is_complete(dest, e) else []
    if not is_complete(dest, e):
        msg = "the conversion finished but the build is incomplete. Start it again to redo the conversion"
        _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(dest), error=msg,
                     total_bytes=int(e["built_size_gb"] * GB), **base0)
        raise DownloadError(msg)
    register(cfg, model_id, dest)
    notes = [f"Converted to Shuttrr's streaming build in {dest} (6-bit transformer as published, prompt reader in "
             "bf16 and 8-bit, Lightning 8-step LoRA)."] + extra
    if src_dir.exists():
        notes.append(f"The original download is in {src_dir} ({folder_bytes(src_dir) / GB:.0f} GB). Shuttrr does "
                     "not need it any more; delete it to free the space.")
    done = dict(state="done", done_bytes=folder_bytes(dest), total_bytes=folder_bytes(dest), notes=notes,
                verified="sha256", **base0)
    _write_state(cfg, model_id, **done)
    if on_progress:
        on_progress(done)
    return done


def _qwen_extra_loras(cfg: Config, model_id: str, e: dict[str, Any], dest: Path, lora_dir: Path,
                      base0: dict[str, Any], *, get: Optional[Callable[..., None]],
                      on_progress: Optional[Callable[[dict[str, Any]], None]], poll_s: float) -> list[str]:
    """Put each pinned extra LoRA (the portrait preset's skin LoRA) in <build>/lora/: skipped when the file is already
    there with the right size and sha256; else fetched, checked and copied. A failure here never fails the model (the
    adapter runs the preset without it): it becomes a note."""
    notes: list[str] = []
    for pin in e.get("extra_loras") or []:
        files = pin["files"]
        if not verify_files(dest / "lora", files)[0]:
            continue
        try:
            fetch_one = get or (lambda repo, folder, revision, only: _hf_download(repo, folder, revision=revision,
                                                                                    only=only))
            lora_dir.mkdir(parents=True, exist_ok=True)
            total = sum(int(f["size"]) for f in files)
            _run_with_progress(cfg, model_id, dict(base0, total_bytes=total), "downloading", lora_dir, total,
                               lambda: fetch_one(pin["repo"], lora_dir, pin["revision"], [f["path"] for f in files]),
                               on_progress, poll_s)
            bad = verify_files(lora_dir, files)[0]
            if bad:
                raise DownloadError(f"{', '.join(bad)} does not match the pinned sha256")
            (dest / "lora").mkdir(exist_ok=True)
            for f in files:
                shutil.copyfile(lora_dir / f["path"], dest / "lora" / f["path"])
            notes.append(f"Added {pin['repo']} to lora/ (for the portrait preset).")
        except Exception as ex:  # noqa: BLE001 - optional part
            notes.append(f"Could not add {pin['repo']} ({ex}); the portrait preset runs with preserve_face only.")
    return notes


def _run_with_progress(cfg: Config, model_id: str, base: dict[str, Any], state: str, watch_dir: Path, total: int,
                       work: Callable[[], None], on_progress: Optional[Callable[[dict[str, Any]], None]],
                       poll_s: float, stage: Optional[list[str]] = None) -> None:
    """Run `work` while writing {state, done_bytes} once every `poll_s`; failures become DownloadError and a
    'failed' / 'cancelled' state."""
    from shutter.families.wan.convert import ConvertError

    stop = threading.Event()

    def tick() -> None:
        s = dict(state=state, done_bytes=min(total, folder_bytes(watch_dir)) if watch_dir.exists() else 0, **base)
        if stage:
            s["stage"] = stage[0]
        _write_state(cfg, model_id, **s)
        if on_progress:
            on_progress(s)

    def watch() -> None:
        while not stop.wait(poll_s):
            tick()

    def on_term(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt

    old = None
    if threading.current_thread() is threading.main_thread():
        old = signal.signal(signal.SIGTERM, on_term)
    tick()
    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        work()
    except KeyboardInterrupt:
        stop.set()
        _write_state(cfg, model_id, state="cancelled", done_bytes=folder_bytes(watch_dir), **base)
        raise DownloadError(f"{'download' if state == 'downloading' else 'conversion'} stopped. Start it again "
                            "to carry on from where it stopped") from None
    except ConvertError as ex:
        stop.set()
        msg = "the conversion failed: " + str(ex).strip()
        _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(watch_dir), error=msg[:600], **base)
        raise DownloadError(msg) from ex
    except Exception as ex:
        stop.set()
        msg = _plain_error(ex)
        if state == "converting":
            msg = "the conversion failed: " + msg
        _write_state(cfg, model_id, state="failed", done_bytes=folder_bytes(watch_dir), error=msg, **base)
        raise DownloadError(msg) from ex
    finally:
        stop.set()
        t.join(timeout=5)
        if old is not None:
            signal.signal(signal.SIGTERM, old)


def _plain_error(ex: BaseException) -> str:
    if isinstance(ex, SV.SmoothVAEError):
        return str(ex)
    text = f"{type(ex).__name__}: {ex}".strip()
    low = text.lower()
    if isinstance(ex, ImportError):
        return "the Hugging Face downloader is not installed. Run the installer again (it adds huggingface_hub)"
    if "connection" in low or "timed out" in low or "name resolution" in low or "offline" in low:
        return "the connection dropped. Start the download again to carry on from where it stopped"
    if "no space" in low:
        return "the disk is full. Free some space, then start the download again"
    return text.splitlines()[0][:300]


def cancel(model_id: str, cfg: Optional[Config] = None) -> bool:
    """Stop a running download (its partial files stay, so it can resume). True if one was running."""
    cfg = cfg or Config.load()
    s = read_state(cfg, model_id)
    if not s or s.get("state") not in RUNNING:
        return False
    try:
        os.kill(int(s["pid"]), signal.SIGTERM)
    except (OSError, ValueError, KeyError):
        return False
    return True


# ---------------------------------------------------------------- doctor


def doctor(cfg: Optional[Config] = None) -> list[dict[str, Any]]:
    """Checks for a first run. Each row: {"check", "ok" (True / False / None = warning), "detail"}."""
    import importlib.util

    from shutter.core.config import add_private_bin

    add_private_bin()
    cfg = cfg or Config.load()
    rows: list[dict[str, Any]] = []

    def add(check: str, ok: Optional[bool], detail: str) -> None:
        rows.append({"check": check, "ok": ok, "detail": detail})

    is_darwin = sys.platform == "darwin"
    if is_darwin:
        mac = platform.machine() == "arm64"
        add("Apple silicon Mac", mac, f"{platform.system()} {platform.machine()}"
            + ("" if mac else ". Shuttrr runs models with MLX, which needs an Apple silicon Mac"))
    else:
        pname = host.platform_name()
        add(f"{pname} host", sys.platform.startswith("linux"),
            f"{platform.system()} {platform.machine()} ({platform.release()})")
    add("Python 3.11 or newer", sys.version_info >= (3, 11), platform.python_version())
    if is_darwin:
        try:
            ci = chip_info()
            bits = [ci.get("name") or "unknown chip"]
            if ci.get("gpu_cores"):
                bits.append(f"{ci['gpu_cores']} GPU cores")
            if ci.get("nax") is not None:
                bits.append("Neural Accelerators" + ("" if ci["nax"] else ": no"))
            if ci.get("metal_ceiling_bytes"):
                bits.append(f"Metal working-set ceiling {ci['metal_ceiling_bytes'] / GB:.1f} GB")
            add("Chip", True, ", ".join(bits))
        except Exception:
            pass
        total = total_memory()
        if total:
            add("Memory", True if total >= 16 * GB else None,
                f"{total / GB:.0f} GB" + ("" if total >= 16 * GB else ". The smallest model needs 16 GB"))
        else:
            add("Memory", None, "could not be read")
        packages = (("mlx", "runs the models"), ("huggingface_hub", "downloads models"),
                    ("transformers", "reads prompts for LongCat"))
    else:
        total = total_memory()
        if total:
            add("Host RAM", True if total >= 16 * GB else None,
                f"{total / GB:.0f} GB system RAM"
                + ("" if total >= 16 * GB else " (the smallest model needs 16 GB host RAM)")
                + " - not GPU VRAM")
        else:
            add("Host RAM", None, "could not be read (system RAM, not GPU VRAM)")
        cuda = host.cuda_info()
        if cuda.get("available"):
            devices = cuda.get("devices") or []
            count = f", {len(devices)} GPU" + ("s" if len(devices) != 1 else "") if len(devices) > 1 else ""
            add("CUDA GPU", True, f"{cuda.get('name') or 'NVIDIA GPU'}, driver {cuda.get('driver') or 'unknown'}"
                                  f"{count}")
            vt = int(cuda.get("vram_total_bytes") or 0)
            vf = int(cuda.get("vram_free_bytes") or 0)
            add("CUDA VRAM", vt > 0, f"{vt / GB:.1f} GB total, {vf / GB:.1f} GB free from nvidia-smi "
                                     "(device memory, separate from host RAM)")
        else:
            reason = cuda.get("reason") or "nvidia-smi not found"
            add("CUDA GPU", False, f"{reason}. LongCat Video Avatar needs an NVIDIA CUDA GPU "
                                   "(on WSL2 with the Windows NVIDIA driver installed)")
            add("CUDA VRAM", False, "no CUDA GPU detected; host RAM is not GPU VRAM")
        packages = (("huggingface_hub", "downloads models"), ("transformers", "reads prompts for LongCat"))
        for label, path in (("SHUTTER_HOME", cfg.home),
                            ("Models folder", str(models_home(cfg))),
                            ("GPU lock", cfg.gpu_lock_path),
                            ("Output folder", cfg.output_dir)):
            if path and host.is_windows_mount(path):
                add(f"{label} on Windows mount", None,
                    f"{path} is on a Windows-mounted drive (/mnt/...). On WSL2 keep Shuttrr's data on the "
                    "Linux filesystem (for example ~/.shutter): flock and atomic rename are unreliable on drvfs")
        try:
            lock_ok, lock_detail = host.check_lock_support(cfg.gpu_lock_path)
        except Exception as e:  # a probe must never break doctor
            lock_ok, lock_detail = False, f"could not probe flock at {cfg.gpu_lock_path}: {e}"
        add("File lock (flock)", lock_ok, lock_detail)
        try:
            atom_ok, atom_detail = host.check_atomic_replace(cfg.path)
        except Exception as e:
            atom_ok, atom_detail = False, f"could not probe atomic replace at {cfg.path}: {e}"
        add("Atomic file replace", atom_ok, atom_detail)
    for mod, why in packages:
        found = importlib.util.find_spec(mod) is not None
        add(f"Python package {mod}", found, why if found else f"missing ({why}). Run the installer again")
    ff = shutil.which("ffmpeg")
    add("ffmpeg", bool(ff), ff if ff else "missing. Run the installer again (it adds its own copy)")
    try:
        free = shutil.disk_usage(_existing_parent(models_home(cfg))).free
        add("Free disk space", True if free >= 45 * GB else None, f"{free / GB:.0f} GB free"
            + ("" if free >= 45 * GB else ". LongCat is a 38 GB download"))
    except OSError:
        pass
    any_model = False
    for row in catalog_rows(cfg):
        any_model = any_model or row["installed"]
        st = (row["download"] or {}).get("state")
        if row["installed"]:
            add(row["name"], True, f"installed in {row['dir']}")
        elif st in RUNNING:
            d = row["download"]
            add(row["name"], None, f"{st}, {d.get('done_bytes', 0) / GB:.1f} of "
                                   f"{d.get('total_bytes', 0) / GB:.1f} GB")
        elif row["needs_conversion"]:
            continue       # optional models that are converted on download: not worth a line until asked for
        else:
            add(row["name"], None, f"not downloaded yet. Run: shutter download {row['id']}")
        for n in row["notes"] if row["installed"] else []:
            add("Note", None, n)
    for mid, spec in cfg.models.items():
        if mid in CATALOG:
            continue
        d = Path(os.path.expanduser(str(spec.get("dir", ""))))
        add(f"Model {mid}", d.is_dir(), str(d) if d.is_dir() else f"folder not found: {d}")
        any_model = any_model or d.is_dir()
    if not any_model:
        add("A model to run", None, "none yet. Shuttrr still starts, with only the built-in test model")
    return rows
