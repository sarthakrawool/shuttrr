"""Replay memory traces through the adaptive controller (offline tuning and tests).

A trace is a list of :class:`~shutter.core.adaptive.Reading` (JSONL, one per line) recorded on a Mac *without* the
adaptive extra: ``scripts/record_memory_trace.py``, ``adaptive_trace()``, or the ``reading`` field of an
``adaptive.jsonl`` decision log. The simulator plays a FastH3-like request against it:

* every block, one controller tick with the trace's reading at that time, minus the memory the request's pins and
  extra slots hold (taken from free pages first, then the inactive list, then swap: what macOS would do);
* a wanted pin is realised when its block next passes (as in AdaptiveStack); dropping is immediate;
* block time follows ``step_s(pinned)`` (measured knee, see REPORT.md); the trace advances with simulated time and
  loops when it is shorter than the run.

The result says how much swap the request would have caused, how often it changed its mind, the step times and the
lowest headroom: the numbers the tests and the tuning use.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, List, Optional

from shutter.core.adaptive import (PRESSURE_CRITICAL, PRESSURE_NORMAL, PRESSURE_WARN, AdaptiveConfig,
                                   AdaptiveController, Reading)
from shutter.types import GB

MB = 1024 ** 2


def load_trace(path: str) -> List[Reading]:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d = d.get("reading", d)
            out.append(Reading.from_dict(d))
    return out


def synthetic(seconds: float, *, total: int = 64 * GB, free: float = 20 * GB, inactive: float = 4 * GB,
              wired: float = 30 * GB, events: Iterable[tuple] = (), dt: float = 0.5, noise: float = 0.0,
              seed: int = 0) -> List[Reading]:
    """A trace: steady memory with events ``(t0, t1, delta_free_bytes)`` (negative = another app takes memory,
    linear ramp over t0..t1, then held) and optional uniform noise on free (bytes)."""
    import random
    rnd = random.Random(seed)
    evs = list(events)
    out = []
    n = int(seconds / dt) + 1
    for k in range(n):
        t = k * dt
        f = free
        for t0, t1, d in evs:
            if t >= t1:
                f += d
            elif t > t0:
                f += d * (t - t0) / max(1e-9, t1 - t0)
        if noise:
            f += rnd.uniform(-noise, noise)
        w = wired + max(0.0, free - f) * 0.0
        out.append(Reading(ts=t, total=total, free=int(max(0, f)), inactive=int(inactive), wired=int(w)))
    return out


@dataclass
class SimResult:
    steps_s: List[float]
    pinned_per_step: List[int]
    swap_grown_mb: float
    min_room_gb: float
    decisions: int
    grows: int
    shrinks: int
    ticks: int
    max_pinned: int
    log: List[dict] = field(default_factory=list)

    @property
    def total_s(self) -> float:
        return sum(self.steps_s)


def knee_model(stream_step_s: float = 42.0, pinned_step_s: Optional[float] = None, n_blocks: int = 50):
    """step time vs pinned blocks: linear between all streamed and all pinned (pinned_step_s defaults to 3% faster,
    replaced by measured numbers once the knee is measured)."""
    pin = pinned_step_s if pinned_step_s is not None else stream_step_s * 0.97

    def f(k: int) -> float:
        return stream_step_s + (pin - stream_step_s) * min(n_blocks, k) / n_blocks
    return f


def simulate(trace: List[Reading], *, config: Optional[AdaptiveConfig] = None, unit_bytes: int = int(1.37 * GB),
             n_blocks: int = 50, steps: int = 8, step_s: Optional[Callable[[int], float]] = None,
             working_bytes: int = 5 * GB, protected: bool = False, start_at: float = 0.0) -> SimResult:
    if not trace:
        raise ValueError("empty trace")
    step_s = step_s or knee_model(n_blocks=n_blocks)
    t0 = trace[0].ts
    span = max(1e-6, trace[-1].ts - t0 + (trace[1].ts - trace[0].ts if len(trace) > 1 else 1.0))
    clock = {"t": 0.0}
    cfg = config or AdaptiveConfig()
    swap = {"extra": 0, "pinned": 0}
    i_trace = {"i": 0}

    def at(t: float) -> Reading:
        tt = (t + start_at) % span + t0
        i = i_trace["i"]
        if trace[i].ts > tt:
            i = 0
        while i + 1 < len(trace) and trace[i + 1].ts <= tt:
            i += 1
        i_trace["i"] = i
        return trace[i]

    def reading(t: float, held_extra: int, min_window: int, window: int, slot: int) -> Reading:
        base = at(t)
        extra = held_extra + max(0, window - min_window) * slot
        free = base.free - extra
        inactive = base.inactive
        if free < 0:
            inactive += free
            free = 0
        grown = 0
        if inactive < 0:
            grown = -inactive
            inactive = 0
        # swap only grows (macOS gives it back slowly): it keeps the worst deficit seen so far
        swap["extra"] = max(swap["extra"], grown)
        left = free + inactive
        pressure = PRESSURE_CRITICAL if left < 0.5 * GB else PRESSURE_WARN if left < 1.5 * GB else base.pressure
        return replace(base, ts=t, free=int(free), inactive=int(inactive), swap_used=base.swap_used + swap["extra"],
                       wired=base.wired + extra, pressure=pressure)

    ctl = AdaptiveController(unit_bytes, unit_bytes, n_blocks, config=cfg, pending_bytes=working_bytes,
                             protected=lambda: protected, clock=lambda: clock["t"])
    pins: set[int] = set()
    plan = ctl.start(reading(0.0, 0, cfg.min_window, cfg.min_window, unit_bytes))
    steps_s, per_step = [], []
    for k in range(steps):
        ts0 = clock["t"]
        for b in range(n_blocks):
            r = reading(clock["t"], len(pins) * unit_bytes, cfg.min_window, ctl.window, unit_bytes)
            plan = ctl.tick(r, held_units=len(pins))
            while len(pins) > plan.units:
                pins.discard(max(pins))
            if b not in pins and len(pins) < plan.units:
                pins.add(b)
            clock["t"] += step_s(len(pins)) / n_blocks
        ctl.settle()
        steps_s.append(clock["t"] - ts0)
        per_step.append(len(pins))
    c = ctl.counts
    return SimResult(steps_s=steps_s, pinned_per_step=per_step, swap_grown_mb=swap["extra"] / MB,
                     min_room_gb=(ctl.min_headroom or 0) / GB, decisions=len(ctl.decisions), grows=c["grow"],
                     shrinks=c["shrink"], ticks=c["ticks"], max_pinned=ctl.units_max_seen,
                     log=[{k: v for k, v in d.items() if k != "reading"} for d in ctl.decisions])


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Replay a memory trace through the adaptive controller")
    ap.add_argument("trace")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--stream-step", type=float, default=42.0)
    ap.add_argument("--pinned-step", type=float, default=None)
    ap.add_argument("--protected", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="config key=value (e.g. margin_gb=3)")
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args(argv)
    opts = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        opts[k] = float(v)
    res = simulate(load_trace(a.trace), config=AdaptiveConfig.from_options(opts), steps=a.steps,
                   step_s=knee_model(a.stream_step, a.pinned_step), protected=a.protected)
    print(json.dumps({k: v for k, v in res.__dict__.items() if k != "log" or a.log}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
