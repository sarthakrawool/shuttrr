"""This Mac's chip: its name, its tier (base M-series, Pro, Max or Ultra) and its GPU core count.

Some catalog defaults depend on the chip as well as the memory: a base M-series chip with lots of memory can hold a
big job but runs it slowly, so it gets a shorter default clip than a Pro / Max / Ultra (catalog.default_request).
The GPU core count, and the chip generation (gen_speed), scale measured times to this Mac (catalog.expected_time).
"""

from __future__ import annotations

import functools
import re
import subprocess
import sys
from typing import Any, Optional

TIERS = ("base", "pro", "max", "ultra")


def tier_of(name: str) -> str:
    """"Apple M5" -> "base", "Apple M4 Pro" -> "pro", "Apple M3 Max" -> "max", "Apple M2 Ultra" -> "ultra".
    Anything that is not an Apple M-series name -> "" (unknown)."""
    m = re.match(r"^\s*Apple\s+M\d+(?:\s+(Pro|Max|Ultra))?\s*$", name or "", re.IGNORECASE)
    if not m:
        return ""
    return (m.group(1) or "base").lower()


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _gpu_cores() -> Optional[int]:
    if sys.platform != "darwin":
        return None
    m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', _run(["ioreg", "-rd1", "-c", "IOAccelerator"]))
    if m:
        return int(m.group(1))
    m = re.search(r"Total Number of Cores:\s*(\d+)", _run(["system_profiler", "SPDisplaysDataType"]))
    return int(m.group(1)) if m else None


def generation_of(name: str) -> Optional[int]:
    """"Apple M4 Pro" -> 4; None for anything that is not an Apple M-series name."""
    m = re.match(r"^\s*Apple\s+M(\d+)\b", name or "", re.IGNORECASE)
    return int(m.group(1)) if m else None


#: Relative DiT (matmul-bound) speed of ONE GPU core per chip generation, M5 = 1.0. An ESTIMATE used only to
#: scale a time measured on one chip to another (the label then says "(estimate)"); Pro / Max / Ultra share their
#: generation's per-core figure (their core count is scaled separately). Sources:
#:   M4: Apple ML research, "Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU" (Nov 2025):
#:       FLUX-dev-4bit 1024x1024 in MLX "more than 3.8x faster on a M5 than it is on a M4" (both 10-core GPUs per
#:       Apple's M5 newsroom footnote; the same page says "over 4x the peak GPU compute for AI compared to M4")
#:       -> 1 / 3.8 = 0.26.
#:   M1: Apple M5 newsroom (Oct 2025): "over 6x peak GPU compute for AI performance compared to M1", M5 10-core vs
#:       M1 8-core -> per core 6 x 8 / 10 = 4.8 -> 0.21.
#:   M2: Apple M2 newsroom (Jun 2022): "a 35 percent more powerful GPU" than M1 with 10 cores vs 8 -> per core
#:       1.35 x 8 / 10 = 1.08 x M1 -> 0.22.
#:   M3: no Apple figure; its GPU architecture is the one M4 builds on (M4 newsroom). Kept at the M2 figure (0.22),
#:       the conservative side (a longer estimate) between M2 and M4.
#:   Newer than M5 (no data): 1.0, i.e. treated like M5.
GEN_SPEED: dict[int, float] = {1: 0.21, 2: 0.22, 3: 0.22, 4: 0.26, 5: 1.0}


def gen_speed(name: str) -> Optional[float]:
    """Per-core speed factor for a chip name (GEN_SPEED), None when the generation is unknown."""
    g = generation_of(name)
    if g is None:
        return None
    return GEN_SPEED.get(g, 1.0 if g > max(GEN_SPEED) else None)


def _metal_signals() -> dict[str, Any]:
    """MLX's view of the GPU: Neural Accelerators ("nax", M5 and later) and the Metal working-set ceiling
    (max_recommended_working_set_size: what macOS lets the GPU keep before it starts paging). None when unknown."""
    out: dict[str, Any] = {"nax": None, "metal_ceiling_bytes": None}
    if sys.platform != "darwin":
        return out
    try:
        import mlx.core as mx
    except Exception:
        return out
    try:
        f = getattr(mx.metal, "is_nax_available", None)
        out["nax"] = bool(f()) if f is not None else None
    except Exception:
        pass
    try:
        info_fn = getattr(mx, "device_info", None) or getattr(mx.metal, "device_info", None)
        v = (info_fn() or {}).get("max_recommended_working_set_size") if info_fn else None
        out["metal_ceiling_bytes"] = int(v) if v else None
    except Exception:
        pass
    return out


@functools.lru_cache(maxsize=1)
def chip_info() -> dict[str, Any]:
    """{"name": "Apple M5", "tier": "base", "gpu_cores": 10, "generation": 5, "nax": True,
    "metal_ceiling_bytes": 12713115648}; unknowns are "" / None. On Linux / WSL2 there is
    no Apple chip: every field is unknown."""
    if sys.platform != "darwin":
        return {"name": "", "tier": "", "gpu_cores": None, "generation": None, "nax": None,
                "metal_ceiling_bytes": None}
    name = _run(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
    return {"name": name, "tier": tier_of(name), "gpu_cores": _gpu_cores(), "generation": generation_of(name),
            **_metal_signals()}
