"""Opt-in TeaCache for the Wan DiT. NOT bit-identical; off unless a request asks:

    params.speed = {"step_cache": {"threshold": 0.08}}        (or `true` for the defaults)

Same naming as LongCat's `params.speed.step_cache` (shutter.adapters.longcat_speed), same rule
(shutter.core.step_cache.TeaCache): per step, rel_l1 of an indicator against the previous step, rescaled by a
polynomial and accumulated; while the sum stays under the threshold the whole block stack is skipped and the cached
residual (stack output - stack input, kept in fp32) is added instead. threshold 0 never skips: the output is the
uncached output exactly. The first step(s) (`warmup`) and the last step are always computed; `max_consecutive`
caps skips in a row.

Wan runs the conditional and unconditional passes as ONE batched DiT call per step (batch 2), so one cache slot
covers both. TeaCache4Wan2.1 keeps two caches (cond/uncond) but both see the same timestep, so their indicators,
and therefore their decisions, are identical: one slot is the same rule.

Indicator and rescale (TeaCache4Wan2.1, github.com/ali-vilab/TeaCache, TeaCache4Wan2.1/teacache_generate.py):
without "retention steps" the indicator is `e` (the time-embedding MLP output) and Wan 2.1 T2V 1.3B uses the
polynomial below, first step computed, last step computed. The README notes retention steps (indicator `e0`,
5 warm-up steps) help every model except T2V-1.3B, so the 1.3B default is the plain variant. Recommended thresholds
there for 1.3B (50 steps): 0.05 (~1.5x) and 0.08 (~2x). Those coefficients were fitted on the 50-step reference
schedule; other variants (no published fit copied here) use the identity rescale, so their threshold is a raw
rel_l1 budget.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from shutter.core.step_cache import TeaCache

__all__ = ["WanStepCacheCfg", "parse_speed", "make_cache", "COEFFICIENTS", "NOT_IDENTICAL"]

NOT_IDENTICAL = "NOT bit-identical to the reference path (opt-in)"

#: published TeaCache4Wan2.1 polynomials (numpy.poly1d order, highest power first), indicator `e`, no retention
#: steps; copied from ali-vilab/TeaCache TeaCache4Wan2.1/teacache_generate.py
COEFFICIENTS: dict[str, list[float]] = {
    "wan2.1-t2v-1.3b": [2.39676752e+03, -1.31110545e+03, 2.01331979e+02, -8.29855975e+00, 1.37887774e-01],
    "wan2.1-t2v-14b": [-5784.54975374, 5449.50911966, -1811.16591783, 256.27178429, -13.02252404],
}


@dataclass
class WanStepCacheCfg:
    threshold: float = 0.08
    warmup: int = 1
    keep_last: bool = True
    max_consecutive: Optional[int] = None
    coefficients: Optional[list] = None      # None: the published fit for this variant, else identity
    indicator: str = "e"                     # "e" (time embedding) or "e0" (time projection, 6 x dim)


_KEYS = set(WanStepCacheCfg.__dataclass_fields__)


def parse_speed(spec) -> Optional[WanStepCacheCfg]:
    """`params.speed` -> config, or None when nothing is on (the default: reference path untouched)."""
    if spec in (None, False, {}, ""):
        return None
    if not isinstance(spec, dict):
        raise ValueError('params.speed must be an object, e.g. {"step_cache": {"threshold": 0.08}}')
    spec = dict(spec)
    spec.pop("strict", None)
    bad = set(spec) - {"step_cache"}
    if bad:
        raise ValueError(f"params.speed: unknown option(s) {sorted(bad)} for Wan; known: step_cache")
    v = spec.get("step_cache")
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict):
        raise ValueError("speed.step_cache must be true/false or an object")
    v = dict(v)
    if v.pop("enabled", True) is False:
        return None
    bad = set(v) - _KEYS
    if bad:
        raise ValueError(f"speed.step_cache: unknown option(s) {sorted(bad)}; known: {sorted(_KEYS)}")
    c = WanStepCacheCfg(**v)
    c.threshold = float(c.threshold)
    if c.threshold < 0:
        raise ValueError("speed.step_cache.threshold must be >= 0")
    c.warmup = int(c.warmup)
    if c.warmup < 0:
        raise ValueError("speed.step_cache.warmup must be >= 0")
    if c.max_consecutive is not None:
        c.max_consecutive = int(c.max_consecutive)
        if c.max_consecutive < 1:
            raise ValueError("speed.step_cache.max_consecutive must be >= 1")
    if c.indicator not in ("e", "e0"):
        raise ValueError('speed.step_cache.indicator must be "e" or "e0"')
    if c.coefficients is not None:
        c.coefficients = [float(x) for x in c.coefficients]
    return c


def make_cache(cfg: WanStepCacheCfg, variant: Optional[str], num_steps: int) -> TeaCache:
    coeffs = cfg.coefficients
    if coeffs is None and cfg.indicator == "e":
        coeffs = COEFFICIENTS.get(str(variant or ""))
    tc = TeaCache(threshold=cfg.threshold, coefficients=coeffs, warmup=cfg.warmup, keep_last=cfg.keep_last,
                  max_consecutive=cfg.max_consecutive, num_steps=num_steps)
    tc.indicator = cfg.indicator            # read by WanModel.__call__
    return tc


def report(cfg: WanStepCacheCfg, cache: Optional[TeaCache], variant: Optional[str]) -> dict[str, Any]:
    rep: dict[str, Any] = {"identical": False, "label": NOT_IDENTICAL, "requested": {"step_cache": asdict(cfg)}}
    s: dict[str, Any] = {"applied": cache is not None}
    if cache is not None:
        s.update(cache.stats())
        s["indicator"] = cfg.indicator
        s["rescale"] = ("published TeaCache4Wan2.1 fit for " + str(variant)) if (
            cfg.coefficients is None and cache.coefficients) else (
            "custom coefficients" if cfg.coefficients else "identity (no published fit for this variant)")
    rep["step_cache"] = s
    return rep
