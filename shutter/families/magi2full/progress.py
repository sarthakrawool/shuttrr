"""Engine log lines and their parser for full MAGI-2 (no MLX import)."""

from __future__ import annotations

import re
from typing import Any, Optional

PREFIX = "[magi2-mlx]"
_STEP_RE = re.compile(
    r"\[magi2-mlx\]\s+step\s+(?P<step>\d+)\s*/\s*(?P<steps>\d+)\s+done\s+in\s+(?P<seconds>[0-9.]+)s"
    r"(?:\s*\|\s*ssd=(?P<ssd>[0-9.]+)\s*GB/s,\s*wait=(?P<wait>[0-9.]+)s)?"
)
_LOADED_RE = re.compile(
    r"\[magi2-mlx\]\s+loaded\s+dense\s+weights(?P<dense>.*?);\s*pinned\s+(?P<pinned>\d+)/(?P<total>\d+)\s+MoE\s+layers"
    r"(?:\s*\((?P<resident_gb>[0-9.]+)\s*GB\))?;\s*streaming\s+(?P<streamed>\d+)\s+layers"
)


def format_step_line(step: int, steps: int, seconds: float, *, ssd_gbps: Optional[float] = None,
                     wait_s: Optional[float] = None) -> str:
    """The engine's per-step line, as it appears in the Shuttrr engine log and the job result `log`."""
    base = f"{PREFIX} step {int(step)}/{int(steps)} done in {float(seconds):.1f}s"
    if ssd_gbps is None:
        return base
    wait = 0.0 if wait_s is None else float(wait_s)
    return f"{base} | ssd={float(ssd_gbps):.2f} GB/s, wait={wait:.1f}s"


def parse_step_line(line: str) -> Optional[dict[str, Any]]:
    """Parse a `[magi2-mlx] step i/N done in Xs | ssd=... GB/s, wait=...s` line; None for other lines."""
    if not isinstance(line, str):
        return None
    m = _STEP_RE.search(line)
    if not m:
        return None
    out: dict[str, Any] = {
        "step": int(m.group("step")),
        "steps": int(m.group("steps")),
        "seconds": float(m.group("seconds")),
    }
    if m.group("ssd") is not None:
        out["ssd_gbps"] = float(m.group("ssd"))
        out["wait_s"] = float(m.group("wait"))
    return out


def parse_loaded_line(line: str) -> Optional[dict[str, Any]]:
    """Parse the engine's `loaded dense weights ...; pinned i/N MoE layers (...); streaming K layers` line."""
    if not isinstance(line, str):
        return None
    m = _LOADED_RE.search(line)
    if not m:
        return None
    dense = m.group("dense") or ""
    ssd = re.search(r"saved\s+([0-9.]+)\s+GB", dense)
    return {
        "dense_note": dense.strip(" ;"),
        "dense_saved_gb": float(ssd.group(1)) if ssd else 0.0,
        "pinned_layers": int(m.group("pinned")),
        "total_layers": int(m.group("total")),
        "resident_layers": int(m.group("pinned")),
        "streamed_layers": int(m.group("streamed")),
        "resident_gb": float(m.group("resident_gb") or 0.0),
    }
