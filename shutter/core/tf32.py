"""TF32 on Apple GPUs with neural accelerators (M5, MLX `nax` kernels).

MLX 0.32 runs float32 matmul and float32 SDPA as TF32 by default there (MLX_ENABLE_TF32=1): faster, ~1e-3 relative
error. The value is read when a graph is evaluated, so it has to be the process-wide setting (an mx.compile'd
function runs outside any scope we could open). Shuttrr leaves MLX's default on, except around the jobs and
checks that want real fp32 (`fp32_exact()`), and restores it afterwards so one job never changes the next one's
numbers. A user-set MLX_ENABLE_TF32 environment variable always wins.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator, Optional

KEY = "MLX_ENABLE_TF32"


def _cfg():
    try:
        import mlx.core as mx
    except Exception:
        return None
    cfg = getattr(mx, "config", None)
    return cfg if cfg is not None and hasattr(cfg, "update") and hasattr(cfg, "get") else None


def current() -> Optional[int]:
    cfg = _cfg()
    return None if cfg is None else int(cfg.get(KEY, 1))


def set_fp32_exact() -> Optional[int]:
    """TF32 off (unless the user set MLX_ENABLE_TF32). Returns the previous value (None: nothing changed)."""
    cfg = _cfg()
    if cfg is None or KEY in os.environ:
        return None
    prev = int(cfg.get(KEY, 1))
    cfg.update(KEY, 0)
    return prev


def restore(prev: Optional[int]) -> None:
    cfg = _cfg()
    if cfg is not None and prev is not None and KEY not in os.environ:
        cfg.update(KEY, int(prev))


@contextmanager
def fp32_exact() -> Iterator[None]:
    """Real fp32 for the duration (process-wide), then back to what it was."""
    prev = set_fp32_exact()
    try:
        yield
    finally:
        restore(prev)
