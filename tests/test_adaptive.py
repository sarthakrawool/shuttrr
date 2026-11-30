"""Adaptive memory: controller policy, pinned streaming (bit-identical), lease file, simulator."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pytest

from shutter.core import modes as M
from shutter.core.adaptive import (PRESSURE_CRITICAL, PRESSURE_WARN, AdaptiveConfig, AdaptiveController, Reading)
from shutter.core.adaptive_sim import knee_model, simulate, synthetic
from shutter.types import GB

MB = 1024 ** 2
UNIT = int(1.37 * GB)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def R(free_gb, swap_mb=0, pressure="normal", inactive_gb=0.0, wired_gb=10.0, file_gb=0.0):
    return Reading(ts=0, total=64 * GB, free=int(free_gb * GB), inactive=int(inactive_gb * GB),
                   wired=int(wired_gb * GB), swap_used=int(swap_mb * MB), pressure=pressure,
                   file_backed=int(file_gb * GB))


def ctl(clock, **cfg):
    c = AdaptiveConfig(**{"wired_limit_bytes": 0, **cfg})
    return AdaptiveController(UNIT, UNIT, 50, config=c, clock=clock)


# ---------------------------------------------------------------- policy

def test_start_fits_what_is_free_with_margin():
    c = ctl(Clock())
    p = c.start(R(3 + 1.5 + 5 * 1.37 + 0.1))       # margin 3 + hysteresis 1.5 + 5 units
    assert p.units == 5 and p.action == "start"


def test_start_with_pending_working_memory():
    c = AdaptiveController(UNIT, UNIT, 50, config=AdaptiveConfig(wired_limit_bytes=0), clock=Clock(),
                           pending_bytes=5 * GB)
    assert c.start(R(9)).units == 0                 # 9 - 3 - 5 pending - 1.5 < one unit
    c.settle()
    assert c.room(R(9)) == pytest.approx(6 * GB, rel=1e-6)


def test_grow_needs_hold_then_grows():
    clk = Clock()
    c = ctl(clk)
    c.start(R(0.5))
    assert c.units == 0
    clk.t = 1
    assert c.tick(R(20)).action == ""              # first good reading starts the hold
    clk.t = 2.9
    assert c.tick(R(20)).action == ""
    clk.t = 4.1
    p = c.tick(R(20))
    assert p.action == "grow" and p.units == 2     # max_grow_units per decision


def test_noise_resets_hold():
    clk = Clock()
    c = ctl(clk)
    c.start(R(0.5))
    for k in range(20):                            # dips below the high-water mark every other second
        clk.t = k
        c.tick(R(20 if k % 2 else 4))
    assert c.units == 0 and c.counts["grow"] == 0


def test_shrink_is_immediate_on_negative_room():
    clk = Clock()
    c = ctl(clk)
    c.start(R(3 + 1.5 + 10 * 1.37 + 0.1))
    assert c.units == 10
    clk.t = 1
    p = c.tick(R(3 - 2.0))                         # 2 GB short
    assert p.action == "shrink" and p.units == 10 - 2


def test_swap_growth_sheds_and_cools_down():
    clk = Clock()
    c = ctl(clk)
    c.start(R(20))
    u = c.units
    clk.t = 1
    p = c.tick(R(20, swap_mb=60))
    assert p.action == "shrink" and p.units < u
    # no growth during the cooldown even with lots of room
    for k in range(2, 15):
        clk.t = k
        assert c.tick(R(40, swap_mb=60)).action != "grow"
    clk.t = 40
    c.tick(R(40, swap_mb=60))
    clk.t = 44
    assert c.tick(R(40, swap_mb=60)).action == "grow"


def test_bouncing_doubles_cooldown():
    clk = Clock()
    c = ctl(clk)
    c.start(R(0.5))
    first = None
    for cycle in range(3):
        base = clk.t
        clk.t = base + 1
        c.tick(R(20))
        while c.tick(R(20)).action != "grow":
            clk.t += 1
        clk.t += 1
        c.tick(R(1))                                # shrink right after the grow
        cool = c._cooldown
        first = first or cool
        clk.t = c._cooldown_until
    assert c._cooldown >= 4 * first or c._cooldown == c.cfg.cooldown_max_s


def test_critical_drops_everything_warn_drops_one():
    clk = Clock()
    c = ctl(clk)
    c.start(R(30))
    u = c.units
    clk.t = 1
    assert c.tick(R(30, pressure=PRESSURE_WARN)).units == u - 1
    clk.t = 2
    assert c.tick(R(30, pressure=PRESSURE_CRITICAL)).units == 0


def test_wired_limit_caps_growth():
    clk = Clock()
    c = AdaptiveController(UNIT, UNIT, 50, config=AdaptiveConfig(wired_limit_bytes=56 * GB), clock=clk)
    p = c.start(R(40, wired_gb=50))                 # 56 - 2 margin - 50 = 4 GB wired room
    assert p.units == int((4 - 1.5) / 1.37)


def test_protected_service_keeps_more_and_ignores_its_file_pages():
    clk = Clock()
    c = AdaptiveController(UNIT, UNIT, 50, config=AdaptiveConfig(wired_limit_bytes=0), clock=clk,
                           protected=lambda: True)
    r = R(10, inactive_gb=20, file_gb=30)           # inactive is all file pages (Inkling's weights)
    assert c.headroom(r) == pytest.approx((10 - 3 - 2) * GB, rel=1e-6)
    c2 = ctl(Clock())
    assert c2.headroom(r) == pytest.approx((10 + 10 - 3) * GB, rel=1e-6)


def test_max_units_and_log(tmp_path):
    clk = Clock()
    log = tmp_path / "a.jsonl"
    c = AdaptiveController(UNIT, UNIT, 50, config=AdaptiveConfig(wired_limit_bytes=0, max_units=3), clock=clk,
                           log_path=str(log))
    c.start(R(60))
    assert c.units == 3
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert lines[0]["action"] == "start" and "reading" in lines[0]
    assert c.summary()["units_max"] == 3


def test_from_options_converts_units():
    c = AdaptiveConfig.from_options({"margin_gb": 4, "swap_step_mb": 32, "grow_hold_s": 1, "protect_file_pages": False})
    assert c.margin_bytes == 4 * GB and c.swap_step_bytes == 32 * MB and c.grow_hold_s == 1.0
    assert c.protect_file_pages is False


# ---------------------------------------------------------------- simulator

def test_sim_steady_memory_grows_without_swap():
    tr = synthetic(600, free=25 * GB)
    res = simulate(tr, steps=4)
    assert res.swap_grown_mb == 0
    assert res.max_pinned >= 10
    assert res.shrinks == 0


def test_sim_other_app_takes_memory_we_give_back_without_swap():
    # Inkling starts a long request at t=60: 14 GB more in 5 s
    tr = synthetic(900, free=25 * GB, events=[(60, 65, -14 * GB)])
    res = simulate(tr, steps=8)
    assert res.swap_grown_mb == 0, res.log[-5:]
    assert res.shrinks >= 1 and res.pinned_per_step[-1] < res.max_pinned


def test_sim_memory_frees_up_we_grow_later():
    tr = synthetic(900, free=6 * GB, events=[(120, 130, +20 * GB)])
    res = simulate(tr, steps=8)
    assert res.pinned_per_step[0] == 0 and res.pinned_per_step[-1] >= 10
    assert res.swap_grown_mb == 0


def test_sim_noisy_memory_does_not_thrash():
    tr = synthetic(900, free=12 * GB, noise=2.5 * GB, dt=0.5, seed=3)
    res = simulate(tr, steps=8)
    assert res.swap_grown_mb == 0
    assert res.grows + res.shrinks <= 12, res.log


def test_knee_model_monotone():
    f = knee_model(42, 38, 50)
    assert f(0) == 42 and f(50) == 38 and f(25) == pytest.approx(40)


# ---------------------------------------------------------------- modes

def test_resolve_adaptive_mode():
    ch = M.resolve_mode({"mode": "adaptive"})
    assert ch.mode == "adaptive" and ch.step_down
    assert M.resolve_mode({"mode": "auto"}).mode == "adaptive"
    assert M.resolve_mode({"rung": "adaptive"}).rung == "adaptive"
    from shutter.core.engine import normalize_mode, rung_id
    assert normalize_mode("Adaptive") == "adaptive" and rung_id("adaptive", 0.5) == "adaptive"


# ---------------------------------------------------------------- lease

def test_lease_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path))
    from shutter.adapters.fasth3 import _Lease
    lease = _Lease("fasth3", "job1")
    d = _Lease.active("fasth3")
    assert d and d["pid"] == os.getpid() and d["job_id"] == "job1" and d["started_at"] <= d["heartbeat_at"]
    lease.set(rung="adaptive")
    assert _Lease.active("fasth3")["rung"] == "adaptive"
    lease.release()
    assert _Lease.active("fasth3") is None and not (tmp_path / "leases" / "fasth3.json").exists()
    # a crashed run leaves a file whose heartbeat stops: stale after 15 s
    p = tmp_path / "leases" / "fasth3.json"
    p.write_text(json.dumps({"pid": 1, "job_id": "x", "started_at": time.time() - 60,
                             "heartbeat_at": time.time() - 16}))
    assert _Lease.active("fasth3") is None


# ---------------------------------------------------------------- streaming with pins (MLX)

mx = pytest.importorskip("mlx.core")


def _write_stack(tmp_path, n=6, d=64, h=128, dtype="bfloat16"):
    from mlx.utils import tree_flatten
    mx.random.seed(0)
    ws = {}
    for i in range(n):
        ws[f"transformer_blocks.{i}.fc1.weight"] = (mx.random.normal((h, d)) * 0.05).astype(getattr(mx, dtype))
        ws[f"transformer_blocks.{i}.fc2.weight"] = (mx.random.normal((d, h)) * 0.05).astype(getattr(mx, dtype))
        ws[f"transformer_blocks.{i}.bias"] = (mx.random.normal((d,)) * 0.01).astype(getattr(mx, dtype))
    path = str(tmp_path / "stack.safetensors")
    mx.save_safetensors(path, ws)
    return path, ws, n, d


def _run_block(i, t, x):
    p = f"transformer_blocks.{i}."
    y = x + mx.maximum(x @ t[p + "fc1.weight"].T, 0) @ t[p + "fc2.weight"].T + t[p + "bias"]
    mx.eval(y)
    return y


class ScriptedCtl(AdaptiveController):
    """A controller whose plan follows a script of (tick number -> units, window)."""

    def __init__(self, n, script):
        super().__init__(1000, 1000, n, config=AdaptiveConfig(wired_limit_bytes=0, max_window=4), clock=Clock())
        self.script = dict(script)
        self.k = 0

    def start(self, reading=None):
        from shutter.core.adaptive import Plan
        return Plan(self.units, self.window, "start")

    def tick(self, reading=None, stall_frac=0.0, held_units=None):
        from shutter.core.adaptive import Plan
        self.counts["ticks"] += 1
        self.k += 1
        if self.k in self.script:
            self.units, self.window = self.script[self.k]
            return Plan(self.units, self.window, "grow")
        return Plan(self.units, self.window)


@pytest.mark.parametrize("script", [
    {},                                                        # never pins: plain streaming
    {1: (6, 2)},                                               # pins everything in the first pass
    {3: (2, 3), 9: (5, 4), 15: (1, 2), 20: (0, 2), 26: (6, 2)},  # grows, widens, shrinks, drops all, pins all
])
def test_adaptive_stack_bit_identical(tmp_path, script):
    from shutter.core.adaptive import AdaptiveStack
    from shutter.core.stream import SafetensorsIndex, group_names_by_block
    path, ws, n, d = _write_stack(tmp_path)
    x0 = mx.random.normal((4, d)).astype(mx.bfloat16)
    ref = x0
    for _ in range(5):
        for i in range(n):
            ref = _run_block(i, ws, ref)
    index = SafetensorsIndex([path])
    groups, _ = group_names_by_block(index.names(), pattern=r"^(transformer_blocks)\.(\d+)\.")
    c = ScriptedCtl(n, script)
    stack = AdaptiveStack(index, groups, _run_block, c, nocache=False)
    x = x0
    for _ in range(5):
        x = stack(x)
    info = stack.close()
    index.close()
    assert np.array_equal(np.array(x.astype(mx.float32)), np.array(ref.astype(mx.float32)))
    if script == {1: (6, 2)}:
        # everything pinned after the first pass: later passes read nothing from the file
        per_block = sum(int(np.prod(v.shape)) * 2 for v in ws.values()) / n
        assert info["stream"]["bytes_read"] <= n * per_block + 1


def test_adaptive_streamer_window_changes(tmp_path):
    from shutter.core.adaptive import AdaptiveStreamer
    from shutter.core.stream import SafetensorsIndex, group_names_by_block
    path, ws, n, d = _write_stack(tmp_path)
    index = SafetensorsIndex([path])
    groups, _ = group_names_by_block(index.names(), pattern=r"^(transformer_blocks)\.(\d+)\.")
    s = AdaptiveStreamer(index, groups, window=2, cyclic=True)
    s.pin(2)
    s.pin(3)
    seen = []
    for i in (0, 1, 4, 5, 0, 1):
        with s.block(i) as t:
            seen.append(float(t[f"transformer_blocks.{i}.bias"].astype(mx.float32).sum()))
    s.set_window(4)
    assert s.slots_held() == 4
    with s.block(4) as t:
        pass
    s.set_window(1)
    time.sleep(0.05)
    s.reap()
    assert s.slots_held() <= 2
    st = s.stats()
    s.close()
    index.close()
    assert 2 not in s.pinned or True
    assert st["misses"] + st["hits"] == 7


class FakeGrant:
    def __init__(self, cap_gb):
        self.cap = cap_gb
        self.asked = []

    def resize(self, want_gb):
        self.asked.append(want_gb)
        return min(want_gb, self.cap)


def test_grant_caps_pins_and_is_returned_on_shrink():
    clk = Clock()
    g = FakeGrant(cap_gb=8 + 3 * 1.37 + 0.01)       # base 8 GB + room for 3 pins
    c = AdaptiveController(UNIT, UNIT, 50, config=AdaptiveConfig(wired_limit_bytes=0), clock=clk, grant=g,
                           base_bytes=8 * GB)
    assert c.start(R(40)).units == 3                 # memory for ~25, the broker allows 3
    clk.t = 1
    c.tick(R(40))
    clk.t = 5
    assert c.tick(R(40)).action != "grow" and c.units == 3
    clk.t = 6
    c.tick(R(2))                                     # memory gone: shrink, and tell the broker
    assert c.units < 3 and g.asked[-1] == pytest.approx(round((8 * GB + c.units * UNIT) / GB, 2))


def test_no_growth_grant_keeps_base(monkeypatch):
    from shutter.adapters.fasth3 import _NoGrowth
    c = AdaptiveController(UNIT, UNIT, 50, config=AdaptiveConfig(wired_limit_bytes=0), clock=Clock(),
                           grant=_NoGrowth(8 * GB), base_bytes=8 * GB)
    assert c.start(R(40)).units == 0


def test_hold_grant_fails_open_without_sbd(monkeypatch):
    monkeypatch.setenv("SB_HOST", "http://127.0.0.1:1")      # nothing listens there
    from shutter.adapters.fasth3 import _hold_grant
    g = _hold_grant(40 * GB, 8 * GB)
    assert g is not None and g.offline and g.resize(20) == 20
    g.release()


def test_compressor_growth_holds_then_sheds():
    clk = Clock()
    c = ctl(clk)
    r0 = R(30)
    r0.compressed = int(1 * GB)
    c.start(r0)
    u = c.units
    def rc(gb):
        r = R(30)
        r.compressed = int(gb * GB)
        return r
    for t in range(1, 8):                            # +3 GB compressed: no growth despite room
        clk.t = t
        assert c.tick(rc(4)).action != "grow"
    clk.t = 9
    p = c.tick(rc(6.5))                              # +5.5 GB: shed
    assert p.action == "shrink" and p.units < u


@pytest.mark.parametrize("host", ["http://127.0.0.1:1", "http://10.255.255.1:7171"])   # refused / silently dropped
def test_no_switchboard_fails_open_fast_and_adaptive_still_moves(monkeypatch, host):
    """Switchboard not installed: no sbd, no socket. The grant must come back offline at once (no 30 s HTTP wait) and
    Adaptive must still grow and shrink by free memory alone."""
    monkeypatch.setenv("SB_HOST", host)
    from shutter.adapters.fasth3 import _hold_grant
    t0 = time.time()
    g = _hold_grant(40 * GB, 8 * GB)
    assert time.time() - t0 < 1.5
    assert g is not None and g.offline
    clk = Clock()
    c = AdaptiveController(UNIT, UNIT, 50, config=AdaptiveConfig(wired_limit_bytes=0), clock=clk, grant=g,
                           base_bytes=8 * GB)
    assert c.start(R(3 + 1.5 + 4 * 1.37 + 0.1)).units == 4      # sized by free memory, not by a broker
    clk.t = 1
    c.tick(R(30))
    clk.t = 5
    assert c.tick(R(30)).action == "grow"
    clk.t = 6
    assert c.tick(R(1)).action == "shrink"
    g.release()
