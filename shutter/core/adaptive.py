"""Adaptive memory: decide, while a request runs, how much of a streamed transformer stays in memory.

A streamed request (memory steps ``stream_wide`` / ``stream_tight``) reads every block from the SSD on every step
through a small window of reusable slots. When the Mac has memory to spare, keeping some blocks *pinned* (copied out
of the slot and kept between steps) saves the reads, the copy into the slot and the reader thread's memory traffic;
when other apps need the memory back, pinned blocks are dropped again. Adaptive does this continuously:

* :class:`FastMacProbe` reads macOS memory with ``host_statistics64`` and ``sysctlbyname`` through ctypes
  (~10 microseconds, no subprocess), so it can run before every block.
* :class:`AdaptiveController` is the policy (pure logic, fed with readings: unit tests and the trace simulator drive
  it with recorded or synthetic memory). It grows the pinned set only when the headroom stays above a high-water
  mark for ``grow_hold_s`` and no swap growth or pressure was seen, and shrinks at once (no hold) when headroom drops
  below zero, swap grows by ``swap_step_bytes`` or macOS reports pressure. Each shrink after a grow starts a cooldown
  that doubles while it keeps happening (no thrash).
* :class:`AdaptiveStreamer` is a :class:`~shutter.core.stream.SlotStreamer` whose reader skips pinned blocks and
  whose window (slots, prefetch depth) can change between blocks.
* :class:`AdaptiveStack` runs a block stack with all of it: before each block one controller tick, then the block
  from its pin or its slot; a block chosen for pinning is copied out of its slot (one memcpy, no SSD read) and its
  slot is given back before the block computes.

Pinned and streamed blocks hold the very same bytes and run the same ops, so an adaptive run gives the same output
as the streamed step it replaces, bit for bit, whatever the controller decides.

Limits the controller respects (all in :class:`AdaptiveConfig`):

* ``margin_bytes`` (3 GB): what stays free for everything else (Switchboard plans with the same 3 GB headroom).
* ``protect_burst_bytes`` (2 GB) more while a protected service (oMLX / Inkling / a TensorFold server) is running: its
  memory is never counted as ours to take, and it may grow (a request's KV cache) without meeting a full Mac.
* Only ``free + speculative + purgeable + inactive_share * inactive`` counts as reclaimable. Active file pages (a
  model another app maps from the SSD, e.g. Splash) are never counted.
* ``wired_limit_bytes``: GPU memory is wired; the whole Mac's wired memory stays ``wired_margin_bytes`` under
  ``iogpu.wired_limit_mb`` (or Metal's recommended working set when it is not set).
* Swap: Shuttrr's watchdog relieves at +256 MB and stops at +768 MB of swap the request can have caused; the
  controller sheds blocks at +``swap_step_bytes`` (48 MB) and stops growing for the cooldown.

Every decision is logged (``AdaptiveController.decisions``, and to a JSONL file when given) with the readings that
caused it, so runs can be tuned and replayed (``shutter.core.adaptive_sim``).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from shutter.types import GB

__all__ = ["Reading", "FastMacProbe", "SampleProbe", "default_fast_probe", "wired_limit_bytes", "AdaptiveConfig",
           "Plan", "AdaptiveController", "AdaptiveStreamer", "AdaptiveStack", "PRESSURE_NORMAL", "PRESSURE_WARN",
           "PRESSURE_CRITICAL"]

MB = 1024 ** 2
PRESSURE_NORMAL, PRESSURE_WARN, PRESSURE_CRITICAL = "normal", "warn", "critical"
_PRESSURE = {1: PRESSURE_NORMAL, 2: PRESSURE_WARN, 4: PRESSURE_CRITICAL}


# --------------------------------------------------------------------------------------------- readings and probes


@dataclass
class Reading:
    """One memory reading, bytes. Fields a platform does not report are 0."""

    ts: float
    total: int
    free: int
    inactive: int = 0
    speculative: int = 0
    purgeable: int = 0
    active: int = 0
    wired: int = 0
    compressed: int = 0
    file_backed: int = 0
    swap_used: int = 0
    pressure: str = PRESSURE_NORMAL

    def reclaimable(self, inactive_share: float = 0.5, protect_files: bool = False) -> int:
        """What can be handed to a new allocation without compressing or swapping anyone: free, speculative and
        purgeable pages plus a share of the inactive list (vm_stat does not split it into clean file pages and
        anonymous pages that would have to be compressed). Active file pages are never counted.

        ``protect_files``: count only the part of the inactive list that cannot be file pages
        (``inactive - file_backed``, a lower bound): a model another app maps from the SSD (oMLX / Splash keep
        Inkling's weights as file pages) sits in the inactive list between requests, and taking it would make that
        app read its weights again."""
        inactive = max(0, self.inactive - self.file_backed) if protect_files else self.inactive
        return int(self.free + self.speculative + self.purgeable + inactive_share * inactive)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Reading":
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: d[k] for k in keys if k in d})


class _VMStats64(ctypes.Structure):
    _fields_ = [("free_count", ctypes.c_uint32), ("active_count", ctypes.c_uint32),
                ("inactive_count", ctypes.c_uint32), ("wire_count", ctypes.c_uint32),
                ("zero_fill_count", ctypes.c_uint64), ("reactivations", ctypes.c_uint64),
                ("pageins", ctypes.c_uint64), ("pageouts", ctypes.c_uint64), ("faults", ctypes.c_uint64),
                ("cow_faults", ctypes.c_uint64), ("lookups", ctypes.c_uint64), ("hits", ctypes.c_uint64),
                ("purges", ctypes.c_uint64), ("purgeable_count", ctypes.c_uint32),
                ("speculative_count", ctypes.c_uint32), ("decompressions", ctypes.c_uint64),
                ("compressions", ctypes.c_uint64), ("swapins", ctypes.c_uint64), ("swapouts", ctypes.c_uint64),
                ("compressor_page_count", ctypes.c_uint32), ("throttled_count", ctypes.c_uint32),
                ("external_page_count", ctypes.c_uint32), ("internal_page_count", ctypes.c_uint32),
                ("total_uncompressed_pages_in_compressor", ctypes.c_uint64)]


class _XswUsage(ctypes.Structure):
    _fields_ = [("total", ctypes.c_uint64), ("avail", ctypes.c_uint64), ("used", ctypes.c_uint64),
                ("pagesize", ctypes.c_uint32), ("encrypted", ctypes.c_int32)]


class FastMacProbe:
    """macOS memory in ~10 microseconds: ``host_statistics64(HOST_VM_INFO64)`` + ``sysctlbyname`` via ctypes.

    Same page counters as ``vm_stat`` (which calls the same function), without starting a process."""

    HOST_VM_INFO64 = 4

    def __init__(self):
        if sys.platform != "darwin":
            raise OSError("FastMacProbe needs macOS")
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        self._lib = lib
        lib.mach_host_self.restype = ctypes.c_uint32
        lib.host_statistics64.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_uint32)]
        lib.host_statistics64.restype = ctypes.c_int
        lib.sysctlbyname.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                     ctypes.c_void_p, ctypes.c_size_t]
        lib.sysctlbyname.restype = ctypes.c_int
        self._host = lib.mach_host_self()          # one port reference for the probe's lifetime
        self._count = ctypes.sizeof(_VMStats64) // 4
        self._vm = _VMStats64()
        self._swap = _XswUsage()
        self.page = self.sysctl_int("hw.pagesize") or 16384
        self.total = self.sysctl_int("hw.memsize", 8)
        self.sample()                               # fail now, not inside a request

    def sysctl_int(self, name: str, size: int = 4) -> int:
        buf = (ctypes.c_uint64 if size == 8 else ctypes.c_uint32)()
        n = ctypes.c_size_t(ctypes.sizeof(buf))
        if self._lib.sysctlbyname(name.encode(), ctypes.byref(buf), ctypes.byref(n), None, 0) != 0:
            return 0
        return int(buf.value)

    def sample(self) -> Reading:
        count = ctypes.c_uint32(self._count)
        kr = self._lib.host_statistics64(self._host, self.HOST_VM_INFO64, ctypes.byref(self._vm), ctypes.byref(count))
        if kr != 0:
            raise OSError(f"host_statistics64 failed ({kr})")
        n = ctypes.c_size_t(ctypes.sizeof(self._swap))
        swap = 0
        if self._lib.sysctlbyname(b"vm.swapusage", ctypes.byref(self._swap), ctypes.byref(n), None, 0) == 0:
            swap = int(self._swap.used)
        v, p = self._vm, self.page
        return Reading(ts=time.time(), total=self.total, free=v.free_count * p, inactive=v.inactive_count * p,
                       speculative=v.speculative_count * p, purgeable=v.purgeable_count * p,
                       active=v.active_count * p, wired=v.wire_count * p, compressed=v.compressor_page_count * p,
                       file_backed=v.external_page_count * p, swap_used=swap,
                       pressure=_PRESSURE.get(self.sysctl_int("kern.memorystatus_vm_pressure_level"), PRESSURE_NORMAL))


class SampleProbe:
    """Readings from any ``shutter.core.memory`` probe (MemorySample), for Linux, tests and fallbacks."""

    def __init__(self, probe):
        self.probe = probe

    def sample(self) -> Reading:
        s = self.probe.sample()
        free = s.free if s.free is not None else s.available
        return Reading(ts=s.ts, total=s.total, free=int(free), inactive=int(s.inactive or 0),
                       speculative=int(s.speculative or 0), purgeable=int(s.purgeable or 0),
                       wired=int(s.wired or 0), compressed=int(s.compressed or 0), swap_used=int(s.swap_used),
                       pressure=s.pressure)


def default_fast_probe():
    """FastMacProbe on macOS, else the platform's subprocess probe wrapped as readings."""
    if sys.platform == "darwin":
        try:
            return FastMacProbe()
        except Exception:
            pass
    from shutter.core.memory import default_probe
    return SampleProbe(default_probe())


def wired_limit_bytes(probe: Optional[FastMacProbe] = None) -> int:
    """The GPU (wired) memory cap: ``iogpu.wired_limit_mb`` when set, else Metal's recommended working set, else 0."""
    try:
        mb = (probe or FastMacProbe()).sysctl_int("iogpu.wired_limit_mb") if sys.platform == "darwin" else 0
    except Exception:
        mb = 0
    if mb:
        return int(mb) * MB
    try:
        import mlx.core as mx
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        return int(info.get("max_recommended_working_set_size") or 0)
    except Exception:
        return 0


# --------------------------------------------------------------------------------------------- policy


@dataclass
class AdaptiveConfig:
    margin_bytes: int = 3 * GB             # left for everything else (Switchboard's headroom)
    protect_burst_bytes: int = 2 * GB      # more while a protected service runs (its next request's KV cache)
    inactive_share: float = 0.5            # part of the inactive list counted as reclaimable
    protect_file_pages: bool = True        # with a protected service running, inactive file pages are not ours
    wired_limit_bytes: int = 0             # 0 = not enforced
    wired_margin_bytes: int = 2 * GB
    grow_hold_s: float = 3.0               # headroom must stay above the high-water mark this long to grow
    grow_hysteresis_bytes: int = int(1.5 * GB)   # high-water mark = one unit + this
    max_grow_units: int = 2                # units added per decision
    swap_step_bytes: int = 48 * MB         # swap growth (since the last reference) that sheds blocks
    compress_hold_bytes: int = 2 * GB      # compressor growth since start that stops growth (we squeeze others)
    compress_shed_bytes: int = 4 * GB      # ... that sheds blocks (macOS compresses other apps for us: not ours)
    cooldown_s: float = 15.0               # no growth after a shrink; doubles while shrinks keep following grows
    cooldown_max_s: float = 120.0
    min_window: int = 2
    max_window: int = 6
    stall_frac: float = 0.03               # stream wait / block time above which the window (prefetch) grows
    max_units: Optional[int] = None        # pinned blocks at most (None = every block)
    min_units: int = 0
    log_every_s: float = 10.0              # a "sample" entry this often, for trace replay

    @classmethod
    def from_options(cls, opts: Optional[dict[str, Any]]) -> "AdaptiveConfig":
        """``{"margin_gb": 3, "protect_burst_gb": 2, "inactive_share": 0.5, ...}`` (``*_gb`` / ``*_mb`` keys are
        converted to bytes); unknown keys are ignored."""
        c = cls()
        for k, v in (opts or {}).items():
            if v is None:
                continue
            if k.endswith("_gb") and hasattr(c, k[:-3] + "_bytes"):
                setattr(c, k[:-3] + "_bytes", int(float(v) * GB))
            elif k.endswith("_mb") and hasattr(c, k[:-3] + "_bytes"):
                setattr(c, k[:-3] + "_bytes", int(float(v) * MB))
            elif hasattr(c, k) and k not in ("from_options",):
                cur = getattr(c, k)
                setattr(c, k, type(cur)(v) if cur is not None and not isinstance(cur, bool) else v)
        return c


@dataclass
class Plan:
    units: int            # pinned blocks wanted
    window: int           # streaming slots wanted (prefetch depth = window - 1)
    action: str = ""      # "" | "grow" | "shrink" | "window+" | "window-" | "start"
    why: str = ""


class AdaptiveController:
    """The policy. Feed it readings with ``tick``; it answers with a :class:`Plan` (units = pinned blocks).

    ``unit_bytes``: memory one pinned block holds. ``slot_bytes``: one streaming slot. ``n_units``: blocks in the
    stack. ``pending_bytes``: working memory the request will still allocate (activations before the first block
    ran); it is subtracted from the headroom until ``settle()`` is called. ``protected``: callable -> bool, whether a
    protected service is running (adds ``protect_burst_bytes`` to the margin).
    """

    def __init__(self, unit_bytes: int, slot_bytes: int, n_units: int, *, config: Optional[AdaptiveConfig] = None,
                 probe=None, pending_bytes: int = 0, protected: Optional[Callable[[], bool]] = None,
                 log_path: Optional[str] = None, on_decision: Optional[Callable[[dict], None]] = None,
                 clock: Callable[[], float] = time.monotonic, grant=None, base_bytes: int = 0):
        self.cfg = config or AdaptiveConfig()
        self.unit = max(1, int(unit_bytes))
        self.slot = max(1, int(slot_bytes))
        self.n_units = int(n_units)
        self.max_units = min(self.n_units, self.cfg.max_units if self.cfg.max_units is not None else self.n_units)
        self.probe = probe
        self.pending = int(pending_bytes)
        self.protected = protected or (lambda: False)
        self.clock = clock
        self.units = 0
        self.window = self.cfg.min_window
        self.decisions: List[dict[str, Any]] = []
        self.counts = {"grow": 0, "shrink": 0, "window+": 0, "window-": 0, "ticks": 0}
        self.units_max_seen = 0
        self.units_min_seen: Optional[int] = None
        self._log_path = log_path
        self._on_decision = on_decision
        self._t0 = clock()
        self._ok_since: Optional[float] = None
        self._cooldown_until = -math.inf
        self._cooldown = self.cfg.cooldown_s
        self._last_grow_t: Optional[float] = None
        self._swap_ref: Optional[int] = None
        self._swap_base: Optional[int] = None
        self._comp_ref: Optional[int] = None
        self._last_log = -math.inf
        self._protected_cache = (-math.inf, False)
        self.last: Optional[Reading] = None
        self.min_headroom: Optional[int] = None
        # a memory broker (Switchboard's sbgrant Grant: resize(want_gb) -> granted_gb) caps what pins may hold:
        # base_bytes = the request without pins (its smallest step), the grant covers base + pins + extra slots
        self.grant = grant
        self.base = int(base_bytes)
        self.granted_gb: Optional[float] = None

    def _granted_units(self, units: int) -> int:
        """Ask the broker for `units` pins; returns how many it grants (all of them without a broker)."""
        if self.grant is None:
            return units
        want = self.base + units * self.unit + max(0, self.window - self.cfg.min_window) * self.slot
        try:
            got = float(self.grant.resize(round(want / GB, 2)))
        except Exception:
            return units                            # broker unreachable: fail open
        self.granted_gb = got
        room = int(got * GB) - self.base - max(0, self.window - self.cfg.min_window) * self.slot
        return max(self.cfg.min_units, min(units, room // self.unit))

    def _return_units(self) -> None:
        if self.grant is not None:
            try:
                want = self.base + self.units * self.unit + max(0, self.window - self.cfg.min_window) * self.slot
                self.granted_gb = float(self.grant.resize(round(want / GB, 2)))
            except Exception:
                pass

    # -- numbers
    def _is_protected(self, now: float) -> bool:
        t, v = self._protected_cache
        if now - t > 5.0:
            try:
                v = bool(self.protected())
            except Exception:
                v = False
            self._protected_cache = (now, v)
        return v

    def headroom(self, r: Reading, now: Optional[float] = None) -> int:
        """Bytes the request may still take now (negative = it should give some back)."""
        now = self.clock() if now is None else now
        prot = self._is_protected(now)
        margin = self.cfg.margin_bytes + (self.cfg.protect_burst_bytes if prot else 0)
        return r.reclaimable(self.cfg.inactive_share, prot and self.cfg.protect_file_pages) - margin - self.pending

    def wired_room(self, r: Reading) -> Optional[int]:
        if not self.cfg.wired_limit_bytes or not r.wired:
            return None
        return self.cfg.wired_limit_bytes - self.cfg.wired_margin_bytes - r.wired - self.pending

    def room(self, r: Optional[Reading] = None) -> int:
        """min(headroom, wired room): what may still be allocated now."""
        r = r or self.read()
        h = self.headroom(r)
        w = self.wired_room(r)
        return h if w is None else min(h, w)

    def read(self) -> Reading:
        r = self.probe.sample()
        self.last = r
        return r

    def settle(self) -> None:
        """The request's working memory is allocated now (counted in the readings): stop reserving it."""
        self.pending = 0

    # -- the decision
    def start(self, reading: Optional[Reading] = None) -> Plan:
        """The first plan, before any block ran: as many units as fit now with the high-water mark kept free, no
        hold (there is nothing to measure stability against yet)."""
        r = reading or self.read()
        now = self.clock()
        self._swap_ref = self._swap_base = r.swap_used
        self._comp_ref = r.compressed
        room = self.room(r)
        n = 0
        if r.pressure == PRESSURE_NORMAL and room > 0:
            n = int((room - self.cfg.grow_hysteresis_bytes - (self.window - self.cfg.min_window) * self.slot)
                    // self.unit)
        n = max(self.cfg.min_units, min(self.max_units, n))
        self.units = self._granted_units(n) if n else n
        self._note_units()
        self._ok_since = None
        p = Plan(self.units, self.window, "start", f"room {room / GB:.1f} GB at start")
        self._log(now, r, p, room)
        return p

    def tick(self, reading: Optional[Reading] = None, stall_frac: float = 0.0, held_units: Optional[int] = None) -> Plan:
        """One decision (call between blocks). ``held_units``: pinned blocks actually held now (the stack pins a
        wanted unit only when that block next passes, so it can lag the plan); defaults to the plan's own count."""
        r = reading or self.read()
        now = self.clock()
        self.counts["ticks"] += 1
        if self._swap_ref is None:
            self._swap_ref = self._swap_base = r.swap_used
        if self._comp_ref is None or r.compressed < self._comp_ref:
            self._comp_ref = r.compressed           # compressor shrank: new floor
        comp_grew = r.compressed - self._comp_ref
        if r.swap_used < self._swap_ref:
            self._swap_ref = r.swap_used          # macOS gave some back: that is the new floor
        h = self.headroom(r, now)
        w = self.wired_room(r)
        room = h if w is None else min(h, w)
        self.min_headroom = room if self.min_headroom is None else min(self.min_headroom, room)
        held = self.units if held_units is None else int(held_units)
        plan: Optional[Plan] = None

        # ---- shrink (at once, no hold)
        swap_grew = r.swap_used - self._swap_ref
        if r.pressure == PRESSURE_CRITICAL and (self.units > self.cfg.min_units or self.window > self.cfg.min_window):
            plan = self._shrink(now, self.units - self.cfg.min_units, self.window - self.cfg.min_window,
                                "macOS reports critical memory pressure")
        elif swap_grew > self.cfg.swap_step_bytes and (self.units > self.cfg.min_units or
                                                         self.window > self.cfg.min_window):
            need = max(1, math.ceil((swap_grew + max(0, -room)) / self.unit))
            plan = self._shrink(now, need, 0 if need < self.units else self.window - self.cfg.min_window,
                                f"swap grew {swap_grew / MB:.0f} MB")
            self._swap_ref = r.swap_used
        elif comp_grew > self.cfg.compress_shed_bytes and self.units > self.cfg.min_units:
            need = max(1, math.ceil((comp_grew - self.cfg.compress_hold_bytes) / self.unit))
            plan = self._shrink(now, need, 0, f"macOS compressed {comp_grew / GB:.1f} GB of other memory")
            self._comp_ref = r.compressed - self.cfg.compress_hold_bytes    # count only further growth next
        elif r.pressure == PRESSURE_WARN and self.units > self.cfg.min_units:
            plan = self._shrink(now, 1, 0, "macOS reports memory pressure (warn)")
        elif room < 0 and (self.units > self.cfg.min_units or self.window > self.cfg.min_window):
            need = math.ceil(-room / self.unit)
            extra_w = 0
            if need > self.units - self.cfg.min_units:
                extra_w = math.ceil((-room - (self.units - self.cfg.min_units) * self.unit) / self.slot)
            plan = self._shrink(now, need, extra_w, f"headroom {room / GB:.2f} GB"
                                + (" (wired limit)" if w is not None and w < h else ""))

        # ---- grow (after a hold, outside the cooldown, never with swap growth or pressure)
        if plan is None:
            high = self.unit + self.cfg.grow_hysteresis_bytes
            calm = (r.pressure == PRESSURE_NORMAL and swap_grew <= self.cfg.swap_step_bytes // 2
                    and comp_grew <= self.cfg.compress_hold_bytes)
            if calm and room >= high and now >= self._cooldown_until:
                if self._ok_since is None:
                    self._ok_since = now
                if now - self._ok_since >= self.cfg.grow_hold_s:
                    if stall_frac > self.cfg.stall_frac and self.window < self.cfg.max_window \
                            and room >= self.slot + self.cfg.grow_hysteresis_bytes:
                        self.window += 1
                        self.counts["window+"] += 1
                        plan = Plan(self.units, self.window, "window+", f"stream waited {stall_frac:.0%} of the time")
                    elif self.units < self.max_units and held >= self.units:
                        n = int((room - self.cfg.grow_hysteresis_bytes) // self.unit)
                        n = max(1, min(self.cfg.max_grow_units, n, self.max_units - self.units))
                        got = self._granted_units(self.units + n)
                        if got > self.units:
                            self.units = got
                            self.counts["grow"] += 1
                            self._last_grow_t = now
                            plan = Plan(self.units, self.window, "grow", f"room {room / GB:.1f} GB for "
                                        f"{self.cfg.grow_hold_s:.0f} s"
                                        + (f", granted {self.granted_gb:.1f} GB" if self.grant is not None else ""))
                        else:                       # the broker said no: wait like after a shrink
                            self._cooldown_until = now + self.cfg.cooldown_s
                    self._ok_since = None if plan is not None else self._ok_since
            else:
                self._ok_since = None
            if plan is None and stall_frac == 0.0 and self.window > self.cfg.min_window and self.units >= self.max_units:
                self.window -= 1                    # everything pinned: slots are not needed
                self.counts["window-"] += 1
                plan = Plan(self.units, self.window, "window-", "every block pinned")
        self._note_units()
        if plan is not None:
            self._log(now, r, plan, room)
        elif now - self._last_log >= self.cfg.log_every_s:
            self._log(now, r, Plan(self.units, self.window, "sample"), room)
        return plan or Plan(self.units, self.window)

    def _shrink(self, now: float, units: int, windows: int, why: str) -> Plan:
        units = max(0, min(units, self.units - self.cfg.min_units))
        windows = max(0, min(windows, self.window - self.cfg.min_window))
        self.units -= units
        self.window -= windows
        self.counts["shrink"] += 1
        self._ok_since = None
        if self._last_grow_t is not None and now - self._last_grow_t < 2 * self._cooldown + self.cfg.grow_hold_s:
            self._cooldown = min(self.cfg.cooldown_max_s, self._cooldown * 2)     # it keeps bouncing: back off
        else:
            self._cooldown = self.cfg.cooldown_s
        self._cooldown_until = now + self._cooldown
        self._return_units()
        return Plan(self.units, self.window, "shrink", f"{why}: -{units} pinned" + (f", -{windows} slots" if windows
                                                                                   else ""))

    def _note_units(self) -> None:
        self.units_max_seen = max(self.units_max_seen, self.units)
        self.units_min_seen = self.units if self.units_min_seen is None else min(self.units_min_seen, self.units)

    def _log(self, now: float, r: Reading, p: Plan, room: int) -> None:
        self._last_log = now
        e = {"t": round(now - self._t0, 2), "action": p.action, "units": p.units, "window": p.window,
             "why": p.why, "room_gb": round(room / GB, 2),
             "reclaim_gb": round(r.reclaimable(self.cfg.inactive_share) / GB, 2), "free_gb": round(r.free / GB, 2),
             "inactive_gb": round(r.inactive / GB, 2), "wired_gb": round(r.wired / GB, 2),
             "compressed_gb": round(r.compressed / GB, 2),
             "swap_mb": round(r.swap_used / MB), "swap_delta_mb": round((r.swap_used - (self._swap_base or 0)) / MB),
             "pressure": r.pressure, "pending_gb": round(self.pending / GB, 2), "reading": r.to_dict()}
        if p.action != "sample":
            self.decisions.append(e)
        if self._on_decision is not None:
            try:
                self._on_decision(e)
            except Exception:
                pass
        if self._log_path:
            try:
                with open(self._log_path, "a") as f:
                    f.write(json.dumps(e) + "\n")
            except OSError:
                pass

    def summary(self) -> dict[str, Any]:
        return {"units_final": self.units, "units_max": self.units_max_seen, "units_min": self.units_min_seen,
                "window_final": self.window, "unit_gb": round(self.unit / GB, 3), **self.counts,
                "min_room_gb": None if self.min_headroom is None else round(self.min_headroom / GB, 2),
                "swap_delta_mb": None if self.last is None or self._swap_base is None
                else round((self.last.swap_used - self._swap_base) / MB),
                "decisions": [{k: v for k, v in d.items() if k != "reading"} for d in self.decisions[-200:]]}


# --------------------------------------------------------------------------------------------- streaming with pins


def _slot_streamer_cls():
    from shutter.core.stream import SlotStreamer
    return SlotStreamer


class AdaptiveStreamer(_slot_streamer_cls()):
    """SlotStreamer with pinned blocks the reader skips and a window that changes between blocks.

    ``set_window(n)`` runs on the caller's thread (it allocates MLX buffers when growing). Shrinking retires slots as
    they come free; ``reap()`` (caller's thread) drops them and returns the memory to macOS."""

    def __init__(self, index, groups, window: int = 2, **kw):
        self.pinned: set[int] = set()
        self._retire = 0
        self._retired: List[int] = []
        super().__init__(index, groups, window=window, readahead=max(1, window - 1), **kw)

    def _desired(self) -> List[int]:
        n = len(self.groups)
        out: List[int] = []
        if len(self.pinned) >= n:
            return out
        j = self._cursor
        for _ in range(n):
            if len(out) >= self.readahead:
                break
            j += 1
            if j >= n:
                if not self.cyclic:
                    break
                j %= n
            if j in self.pinned or j in out:
                continue
            out.append(j)
        return out

    def pin(self, i: int) -> None:
        with self._cond:
            self.pinned.add(i)
            if i in self._cache:
                del self._cache[i]          # a prefetched copy is no longer wanted (gives its slot back)
            self._cond.notify_all()

    def unpin(self, i: int) -> None:
        with self._cond:
            self.pinned.discard(i)
            self._cond.notify_all()

    def _free_slot(self, slot: int) -> None:
        with self._slot_lock:
            if slot in self._free or slot in self._retired:
                return
            if self._retire > 0:
                self._retire -= 1
                self._retired.append(slot)
            else:
                self._free.append(slot)

    def set_window(self, n: int) -> None:
        import mlx.core as mx
        import numpy as np
        n = max(1, int(n))
        with self._cond:
            cur = self.window
            if n == cur:
                return
            if n > cur:
                with self._slot_lock:
                    take = min(self._retire, n - cur)      # cancel pending retirements first
                    self._retire -= take
                    while self._retired and take < n - cur:
                        self._free.append(self._retired.pop())
                        take += 1
                    for _ in range(n - cur - take):
                        slab = mx.zeros((self._slot_bytes,), dtype=mx.uint8)
                        mx.eval(slab)
                        self._bufs.append(slab)
                        self._host.append(np.array(slab, copy=False))
                        self._free.append(len(self._bufs) - 1)
            else:
                with self._slot_lock:
                    drop = cur - n
                    while drop and self._free:             # free slots go at once
                        self._retired.append(self._free.pop())
                        drop -= 1
                    self._retire += drop                   # the rest as they come free
            self.window = n
            self.readahead = max(1, n - 1)
            self._cond.notify_all()

    def reap(self) -> int:
        """Drop retired slots (caller's thread); returns the bytes given back."""
        with self._slot_lock:
            gone, self._retired = self._retired, []
        for s in gone:
            self._bufs[s] = None
            self._host[s] = None
        if gone:
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
        return len(gone) * self._slot_bytes

    def slots_held(self) -> int:
        return sum(1 for b in self._bufs if b is not None) - len(self._retired)


class AdaptiveStack:
    """Run a block stack with adaptive memory.

    ``run_block(i, tensors, x) -> x`` must evaluate its result (``mx.eval``) before returning: streamed tensors are
    views into a slot that is refilled afterwards. Pinned blocks are kept in ascending order from block 0 and dropped
    from the highest index down.
    """

    def __init__(self, index, groups: Sequence[Sequence[str]], run_block: Callable[[int, Dict[str, Any], Any], Any],
                 controller: AdaptiveController, *, nocache: bool = True,
                 check: Optional[Callable[[], None]] = None, fixed_units: Optional[int] = None):
        self.groups = [list(g) for g in groups]
        self.ctl = controller
        self.run_block = run_block
        self.check = check or (lambda: None)
        self.fixed_units = fixed_units
        self.streamer = AdaptiveStreamer(index, self.groups, window=controller.window, cyclic=True, nocache=nocache)
        self.pins: Dict[int, Dict[str, Any]] = {}
        self.block_times: List[float] = []
        self.step_log: List[dict[str, Any]] = []
        self._wait0 = 0.0
        self._t_block0 = 0.0
        self._started = False
        self.unit_bytes = controller.unit
        self.closed = False

    # -- plan application
    def _apply(self, plan: Plan) -> None:
        target = plan.units if self.fixed_units is None else self.fixed_units
        dropped = False
        while len(self.pins) > target:
            i = max(self.pins)
            del self.pins[i]
            self.streamer.unpin(i)
            dropped = True
        if dropped:
            import mlx.core as mx
            mx.clear_cache()
        if plan.window != self.streamer.window:
            self.streamer.set_window(plan.window)
        self.streamer.reap()

    def wants_pin(self, i: int) -> bool:
        target = self.ctl.units if self.fixed_units is None else self.fixed_units
        return len(self.pins) < target and i not in self.pins

    @staticmethod
    def _ensure_limit(extra: int) -> None:
        """Raise MLX's memory limit when a pin would cross it: the engine set it to what was free at admission,
        and the controller is what decides, live, that more is free now."""
        try:
            import mlx.core as mx
            need = int(mx.get_active_memory() + mx.get_cache_memory() + extra + GB)
            cur = mx.set_memory_limit(need)
            if cur > need:
                mx.set_memory_limit(cur)
        except Exception:
            pass

    def stall_frac(self) -> float:
        st = self.streamer.stats()
        wait = st["wait_seconds"] - self._wait0
        spent = time.perf_counter() - self._t_block0 if self._started else 0.0
        return 0.0 if spent <= 0 else max(0.0, min(1.0, wait / spent))

    def begin_step(self) -> None:
        st = self.streamer.stats()
        self._wait0 = st["wait_seconds"]
        self._t_block0 = time.perf_counter()
        self._started = True

    def __call__(self, x):
        import mlx.core as mx
        if not self._started and self.ctl.counts["ticks"] == 0 and not self.ctl.decisions:
            self._apply(self.ctl.start())
        self.begin_step()
        n = len(self.groups)
        for i in range(n):
            self.check()
            plan = self.ctl.tick(stall_frac=self.stall_frac(), held_units=len(self.pins))
            if plan.action:
                self._apply(plan)
            tb = time.perf_counter()
            if i in self.pins:
                x = self.run_block(i, self.pins[i], x)
            elif self.wants_pin(i):
                self._ensure_limit(self.unit_bytes)
                with self.streamer.block(i) as tensors:
                    own = {k: mx.array(v) for k, v in tensors.items()}     # one copy out of the slot
                    mx.eval(own)
                    tensors = None
                self.pins[i] = own
                self.streamer.pin(i)
                x = self.run_block(i, own, x)
            else:
                with self.streamer.block(i) as tensors:
                    x = self.run_block(i, tensors, x)
                    tensors = None
            self.block_times.append(time.perf_counter() - tb)
        self.ctl.settle()
        self.step_log.append({"pinned": len(self.pins), "window": self.streamer.window,
                              "stall_frac": round(self.stall_frac(), 4)})
        return x

    def held_bytes(self) -> int:
        return len(self.pins) * self.unit_bytes + self.streamer.slots_held() * self.streamer.slot_bytes

    def close(self) -> dict[str, Any]:
        if self.closed:
            return {}
        self.closed = True
        st = self.streamer.stats()
        self.pins.clear()
        self.streamer.close()
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:
            pass
        return {"stream": st, "steps": self.step_log, **self.ctl.summary()}


@contextmanager
def adaptive_trace(path: str, hz: float = 2.0, probe=None) -> Iterator[List[Reading]]:
    """Record readings on a thread while the body runs (JSONL to ``path``): the simulator's input."""
    probe = probe or default_fast_probe()
    out: List[Reading] = []
    stop = threading.Event()

    def loop():
        with open(path, "a") as f:
            while not stop.wait(1.0 / hz):
                try:
                    r = probe.sample()
                except Exception:
                    continue
                out.append(r)
                f.write(json.dumps(r.to_dict()) + "\n")
                f.flush()

    t = threading.Thread(target=loop, name="shutter-memtrace", daemon=True)
    t.start()
    try:
        yield out
    finally:
        stop.set()
        t.join(2.0)
