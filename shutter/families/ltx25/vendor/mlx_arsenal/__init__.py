"""Subset of mlx-arsenal (MIT, Copyright dgrauet) used by the LTX-2.5 port.

Only the diffusion primitives the port imports are kept: the timestep embedding,
the Euler sampler step, the dynamic-shift sigma schedule and the TeaCache
controller. See ``NOTICE.md`` in ``shutter/families/ltx25``.
"""

from __future__ import annotations

from . import diffusion

__all__ = ["diffusion"]
