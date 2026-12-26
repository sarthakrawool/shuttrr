"""Portable host behaviour: WSL2/Linux detection, Windows mounts, CUDA probing, atomic writes,
lock capability probes, and platform-aware wording and startup checks."""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import textwrap

import pytest

from shutter.core import catalog as cat
from shutter.core import chip, host, memory as mem
from shutter.core import telemetry as telemetry
from shutter.core.config import Config
from shutter.core.memory import FakeProbe, GpuLock, LinuxProbe, MemoryGuard, Watchdog
from shutter.core.modes import save_measured
from shutter.types import GB, MemoryRefused


# ------------------------------------------------------------------ platform names and wording

def test_platform_names_and_prefixes(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert host.platform_name() == "macOS"
    assert host.machine_possessive() == "this Mac's"
    assert host.protect_prefix() == "Stopped to protect your Mac: "

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: False)
    assert host.platform_name() == "Linux"
    assert host.machine_possessive() == "this machine's"
    assert host.protect_prefix() == "Stopped to protect your Linux machine: "

    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: True)
    assert host.platform_name() == "WSL2"
    assert host.protect_prefix() == "Stopped to protect your WSL2 machine: "


def test_is_wsl_env_and_kernel_release(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "linux")
    assert host.is_wsl({"WSL_DISTRO_NAME": "Ubuntu"}, release_path=str(tmp_path / "missing")) is True
    assert host.is_wsl({"WSL_INTEROP": "/run/WSL/1_interop"}, release_path=str(tmp_path / "missing")) is True
    rel = tmp_path / "osrelease"
    rel.write_text("5.15.153.1-microsoft-standard-WSL2\n")
    assert host.is_wsl({}, release_path=str(rel)) is True
    assert host.is_wsl({}, release_path=str(tmp_path / "missing")) is False
    monkeypatch.setattr(sys, "platform", "darwin")
    assert host.is_wsl({"WSL_DISTRO_NAME": "Ubuntu"}) is False


def test_memory_wording_follows_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: True)
    g = MemoryGuard(FakeProbe(available=20.25 * GB))
    d = g.check(25 * GB, "the LongCat DiT")
    assert not d.ok
    assert "but WSL2 can give only" in d.reason and "macOS" not in d.reason
    d = MemoryGuard(FakeProbe(available=100 * GB, pressure="critical")).check(1 * GB, "the VAE")
    assert d.reason.startswith("WSL2 reports critical memory pressure")
    d = MemoryGuard(FakeProbe(total=64 * GB, available=63 * GB), max_fraction=0.5).check(40 * GB, "x")
    assert "this machine's 64.0 GB" in d.reason
    assert mem.stop_message() == "Stopped to protect your WSL2 machine: " + mem.STOP_BODY
    assert mem.stop_message().startswith(mem.protect_prefix())
    # darwin strings stay exactly as before
    monkeypatch.setattr(sys, "platform", "darwin")
    d = MemoryGuard(FakeProbe(available=20.25 * GB)).check(25 * GB, "the LongCat DiT")
    assert "but macOS can give only" in d.reason
    assert mem.stop_message() == mem.PROTECT_PREFIX + mem.STOP_BODY


def test_watchdog_wording_follows_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: False)
    s = mem.MemorySample(total=32 * GB, available=10 * GB, swap_used=0, pressure="critical")
    w = Watchdog()
    assert w.trouble(s) == "Linux reports critical memory pressure"
    g = MemoryGuard(FakeProbe(total=32 * GB, available=10 * GB, pressure="critical"))
    assert g.watch_step() == ("stop", "Linux reports critical memory pressure")


def test_adaptive_wording_follows_platform(monkeypatch):
    from shutter.core.adaptive import AdaptiveConfig, AdaptiveController, Reading

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: True)
    unit = int(1.37 * GB)
    c = AdaptiveController(unit, unit, 50, config=AdaptiveConfig(wired_limit_bytes=0), clock=lambda: 0.0)
    reading = Reading(ts=0, total=64 * GB, free=30 * GB, inactive=0, wired=10 * GB,
                      swap_used=0, pressure="normal", file_backed=0)
    assert c.start(reading).action == "start"
    warn = Reading(ts=1, total=64 * GB, free=30 * GB, inactive=0, wired=10 * GB,
                   swap_used=0, pressure="warn", file_backed=0)
    p = c.tick(warn)
    assert p.action == "shrink" and p.why.startswith("WSL2 reports memory pressure (warn)")


# ------------------------------------------------------------------ mounts and Windows paths

def test_parse_mounts_decodes_octal_and_find_longest():
    text = textwrap.dedent("""\
        C:\\134 /mnt/c 9p rw,noatime 0 0
        drvfs /mnt/d drvfs rw 0 0
        tmpfs /mnt/wsl tmpfs rw 0 0
        /dev/sdb1 /home/me/My\\040Work ext4 rw 0 0
        /dev/sdc1 /home/me/My\\040Work/nested ext4 rw 0 0
    """)
    mounts = host.parse_mounts(text)
    assert mounts[0].source == "C:\\"
    assert mounts[3].target == "/home/me/My Work"
    assert host.find_mount("/home/me/My Work/file", mounts).target == "/home/me/My Work"
    assert host.find_mount("/home/me/My Work/nested/x", mounts).target == "/home/me/My Work/nested"


def test_windows_mount_classification():
    mounts = host.parse_mounts(textwrap.dedent("""\
        none /mnt/c 9p rw 0 0
        drvfs /mnt/d drvfs rw 0 0
        tmpfs /mnt/wsl tmpfs rw 0 0
        none /mnt/wsl/foo 9p rw 0 0
        /dev/sdb1 /home/me ext4 rw 0 0
    """))
    assert host.is_windows_mount("/mnt/c/Users/me", mounts) is True
    assert host.is_windows_mount("/mnt/d/Models", mounts) is True
    assert host.is_windows_mount("/mnt/wsl/foo/bar", mounts) is False
    assert host.is_windows_mount("/home/me/.shutter", mounts) is False
    # source is a Windows drive even without the /mnt/<letter> target
    assert host.is_windows_mount("/data/x", host.parse_mounts("C:\\134 /data drvfs rw 0 0")) is True
    # fallback on path shape when there is no mount table
    assert host.is_windows_mount("/mnt/c/foo", mounts=[]) is True
    assert host.is_windows_mount("/mnt/wsl/foo", mounts=[]) is False
    assert host.is_windows_mount("/home/me/.shutter", mounts=[]) is False


# ------------------------------------------------------------------ CUDA probe (VRAM vs host RAM)

NVIDIA_OUT = "0, NVIDIA GeForce RTX 4070 Ti SUPER, 16376, 15000, 550.54\n1, NVIDIA GeForce RTX 4090, 24564, 20000, 550.54\n"


def test_parse_nvidia_smi():
    gpus = host.parse_nvidia_smi(NVIDIA_OUT + "not a gpu line\n")
    assert len(gpus) == 2
    assert gpus[0]["name"] == "NVIDIA GeForce RTX 4070 Ti SUPER"
    assert gpus[0]["vram_total_bytes"] == 16376 * 1024**2
    assert gpus[0]["vram_free_bytes"] == 15000 * 1024**2
    assert gpus[0]["driver"] == "550.54"
    assert gpus[1]["index"] == 1


def test_cuda_info_prefers_explicit_tool_and_reports_unavailable():
    seen = []

    def runner(cmd):
        seen.append(list(cmd))
        return NVIDIA_OUT

    info = host.cuda_info(runner=runner, executable="/custom/nvidia-smi")
    assert info["available"] is True
    assert info["name"] == "NVIDIA GeForce RTX 4070 Ti SUPER"
    assert info["vram_total_bytes"] == 16376 * 1024**2
    assert len(info["devices"]) == 2
    assert seen[0][0] == "/custom/nvidia-smi"

    info = host.cuda_info(runner=lambda cmd: (_ for _ in ()).throw(OSError("missing")),
                          executable="/nope/nvidia-smi")
    assert info["available"] is False and "missing" in info["reason"] and info["devices"] == []

    info = host.cuda_info(runner=lambda cmd: "driver error prose\n", executable="/x/nvidia-smi")
    assert info["available"] is False and "unrecognized" in info["reason"]


def test_cuda_info_uses_wsl_fallback_path():
    seen = []

    def runner(cmd):
        seen.append(cmd[0])
        if cmd[0] == host._WSL_NVIDIA_SMI:
            return NVIDIA_OUT
        raise OSError("missing")

    info = host.cuda_info(runner=runner, which=lambda name: "/usr/bin/nvidia-smi")
    assert info["available"] is True
    assert host._WSL_NVIDIA_SMI in seen


def test_doctor_on_wsl_separates_host_ram_and_cuda_vram(tmp_path, monkeypatch):
    cfg = Config(home=str(tmp_path / "home"))
    cfg.ensure_dirs()
    cfg.save()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: True)
    monkeypatch.setattr(cat, "total_memory", lambda: 32 * GB)
    monkeypatch.setattr(host, "cuda_info", lambda: {
        "available": True, "name": "NVIDIA GeForce RTX 4070", "driver": "550.54",
        "vram_total_bytes": 12 * GB, "vram_free_bytes": 11 * GB,
        "devices": [{"index": 0, "name": "NVIDIA GeForce RTX 4070"}],
    })
    rows = cat.doctor(cfg)
    by = {r["check"]: r for r in rows}
    assert "WSL2 host" in by and "Apple silicon Mac" not in by
    assert "Host RAM" in by and "CUDA VRAM" in by and "CUDA GPU" in by
    assert "Python package mlx" not in by
    assert "Python package transformers" in by
    # host RAM and CUDA VRAM are distinct rows and worded as such
    assert "system RAM" in by["Host RAM"]["detail"] and "not GPU VRAM" in by["Host RAM"]["detail"]
    assert by["Host RAM"]["detail"] != by["CUDA VRAM"]["detail"]
    assert "11.0 GB free" in by["CUDA VRAM"]["detail"] and "host RAM" not in by["CUDA VRAM"]["detail"].lower()
    assert by["CUDA GPU"]["ok"] is True and by["CUDA VRAM"]["ok"] is True
    assert all(set(r) == {"check", "ok", "detail"} for r in rows)


def test_doctor_without_cuda_says_host_ram_is_not_vram(tmp_path, monkeypatch):
    cfg = Config(home=str(tmp_path / "home"))
    cfg.ensure_dirs()
    cfg.save()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: False)
    monkeypatch.setattr(cat, "total_memory", lambda: 16 * GB)
    monkeypatch.setattr(host, "cuda_info", lambda: {
        "available": False, "reason": "nvidia-smi was not found", "devices": []})
    rows = {r["check"]: r for r in cat.doctor(cfg)}
    assert rows["CUDA GPU"]["ok"] is False
    assert "nvidia-smi was not found" in rows["CUDA GPU"]["detail"]
    assert rows["CUDA VRAM"]["ok"] is False and "not GPU VRAM" in rows["CUDA VRAM"]["detail"]


def test_doctor_warns_for_windows_mounted_shutter_home(tmp_path, monkeypatch):
    home = tmp_path / "fake-home"
    cfg = Config(home=str(home))
    cfg.ensure_dirs()
    cfg.save()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: True)
    monkeypatch.setattr(cat, "total_memory", lambda: 32 * GB)
    monkeypatch.setattr(host, "cuda_info", lambda: {"available": False, "reason": "none", "devices": []})
    monkeypatch.setattr(host, "is_windows_mount", lambda p: str(p).startswith(str(tmp_path)))
    monkeypatch.setattr(host, "check_lock_support", lambda p: (True, f"flock works"))
    monkeypatch.setattr(host, "check_atomic_replace", lambda p: (True, f"atomic replace works"))
    rows = cat.doctor(cfg)
    warnings = [r for r in rows if r["check"].endswith("on Windows mount")]
    assert warnings and all(r["ok"] is None and "Linux filesystem" in r["detail"] for r in warnings)
    by = {r["check"]: r for r in rows}
    assert by["File lock (flock)"]["ok"] is True
    assert by["Atomic file replace"]["ok"] is True


# ------------------------------------------------------------------ Linux probe, PSI, Darwin-only gates

def test_parse_pressure_psi():
    assert mem.parse_pressure_psi("") == "normal"
    assert mem.parse_pressure_psi("garbage\n") == "normal"
    assert mem.parse_pressure_psi("some avg10=1.00 avg60=2.00 avg300=3.00 total=100\n"
                                  "full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n") == "normal"
    assert mem.parse_pressure_psi("some avg10=25.00 avg60=1.00\nfull avg10=2.00\n") == "warn"
    assert mem.parse_pressure_psi("some avg10=1.00\nfull avg10=12.50\n") == "warn"
    assert mem.parse_pressure_psi("some avg10=55.00\nfull avg10=0.00\n") == "critical"
    assert mem.parse_pressure_psi("some avg10=1.00\nfull avg10=30.00\n") == "critical"


def test_linux_probe_psi_default_and_fixture_paths(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n"
                       "SwapTotal: 1048576 kB\nSwapFree: 524288 kB\n")
    pressure = tmp_path / "pressure"
    pressure.write_text("some avg10=30.00 avg60=0\nfull avg10=0.00\n")

    # fixture path without explicit pressure_path: never reads the host's /proc/pressure/memory
    opened = []
    real_open = open

    def tracking_open(p, *a, **k):
        opened.append(str(p))
        return real_open(p, *a, **k)

    monkeypatch.setattr("builtins.open", tracking_open)
    s = LinuxProbe(str(meminfo)).sample()
    assert s.pressure == "normal"
    assert str(meminfo) in opened and "/proc/pressure/memory" not in opened
    # explicit pressure path is honoured
    s = LinuxProbe(str(meminfo), pressure_path=str(pressure)).sample()
    assert s.pressure == "warn"
    assert s.swap_used == 512 * 1024 * 1024
    # missing pressure file is tolerated
    s = LinuxProbe(str(meminfo), pressure_path=str(tmp_path / "missing")).sample()
    assert s.pressure == "normal"
    # default path implies the default PSI path
    assert LinuxProbe().path == "/proc/meminfo"
    assert LinuxProbe().pressure_path == "/proc/pressure/memory"


def test_non_darwin_chip_helpers_never_shell_out_or_import_mlx(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")

    def boom(*a, **k):
        raise AssertionError("Darwin-only helper called on Linux")

    monkeypatch.setattr(chip, "_run", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    chip.chip_info.cache_clear()
    try:
        assert chip.chip_info() == {"name": "", "tier": "", "gpu_cores": None, "generation": None,
                                    "nax": None, "metal_ceiling_bytes": None}
        assert chip._metal_signals() == {"nax": None, "metal_ceiling_bytes": None}
        assert chip._gpu_cores() is None
    finally:
        chip.chip_info.cache_clear()
    from shutter.core.adaptive import wired_limit_bytes
    assert wired_limit_bytes() == 0


def test_telemetry_mac_class_linux_uses_memory_probe_not_sysctl(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(chip, "chip_info",
                        lambda: {"name": "", "tier": "", "gpu_cores": None, "generation": None,
                                 "nax": None, "metal_ceiling_bytes": None})

    def boom(*a, **k):
        raise AssertionError("sysctl must not run on Linux")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(mem, "default_probe", lambda: FakeProbe(total=32 * GB, available=16 * GB))
    out = telemetry.mac_class()
    assert out["memory_gb"] == 32
    assert out["chip"] == "other"
    assert set(out) == {"macos", "chip", "memory_gb"}


# ------------------------------------------------------------------ atomic writes and capability probes

def test_atomic_write_retries_transient_replace_errors(tmp_path, monkeypatch):
    target = tmp_path / "config.json"
    target.write_text("old")
    os.chmod(target, 0o640)
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError(errno.EACCES, "busy")
        return real_replace(src, dst)

    monkeypatch.setattr(host.os, "replace", flaky)
    host.atomic_write_text(target, '{"ok": true}')
    assert target.read_text() == '{"ok": true}'
    assert calls["n"] == 3
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    leftovers = [p for p in tmp_path.iterdir() if p.name != "config.json"]
    assert leftovers == []


def test_atomic_write_failure_cleans_temp_and_raises_without_fallback(tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    target.write_text("old")

    def fail(src, dst):
        raise OSError(errno.EBUSY, "still busy")

    monkeypatch.setattr(host.os, "replace", fail)
    slept = []
    with pytest.raises(OSError):
        host.atomic_write_text(target, "new", retries=3, sleep=slept.append)
    assert target.read_text() == "old"          # never a non-atomic fallback
    assert len(slept) == 2
    leftovers = [p for p in tmp_path.iterdir() if p.name != "state.json"]
    assert leftovers == []


def test_core_state_writers_use_atomic_helper(tmp_path, monkeypatch):
    calls = []
    real = host.atomic_write_text

    def spy(path, text, *a, **k):
        calls.append(str(path))
        return real(path, text, *a, **k)

    monkeypatch.setattr(host, "atomic_write_text", spy)
    cfg = Config.load(str(tmp_path / "home" / "config.json"))
    cfg.save()
    assert str(tmp_path / "home" / "config.json") in calls
    save_measured({"m": {}}, tmp_path / "measured.json")
    assert str(tmp_path / "measured.json") in calls
    assert json.loads((tmp_path / "measured.json").read_text()) == {"m": {}}
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_check_lock_support_and_atomic_replace_probe(tmp_path):
    ok, detail = host.check_lock_support(tmp_path / "gpu.lock")
    assert ok is True and "flock works" in detail
    assert not (tmp_path / "gpu.lock").exists()
    ok, detail = host.check_atomic_replace(tmp_path / "config.json")
    assert ok is True and "atomic replace works" in detail
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".shutter-")] == []


def test_check_lock_support_reports_unsupported_filesystem(tmp_path, monkeypatch):
    monkeypatch.setattr(mem.fcntl, "flock",
                        lambda fd, op: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "unsupported")))
    ok, detail = host.check_lock_support(tmp_path / "gpu.lock")
    assert ok is False and "does not support fcntl.flock" in detail and "WSL2" in detail


# ------------------------------------------------------------------ GpuLock unsupported errors

def test_gpulock_unsupported_flock_raises_actionable_error(tmp_path, monkeypatch):
    lock_path = tmp_path / "gpu.lock"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(host, "is_wsl", lambda *a, **k: True)
    monkeypatch.setattr(mem.fcntl, "flock",
                        lambda fd, op: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "operation not supported")))
    lock = GpuLock(str(lock_path))
    with pytest.raises(mem.LockUnsupportedError) as ei:
        lock.try_acquire(0)
    msg = str(ei.value)
    assert str(lock_path) in msg and "fcntl.flock" in msg and "WSL2" in msg
    assert lock._fd is None
    # holder() surfaces the same failure instead of pretending the lock is busy
    with pytest.raises(mem.LockUnsupportedError):
        lock.holder()


def test_catalog_expected_time_survives_missing_optional_runtime(monkeypatch):
    # On WSL2/Linux there is no MLX: a catalog estimate must degrade to "no estimate", not crash doctor/catalog
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "shutter.adapters.kandinsky_vsr", None)
    monkeypatch.setattr(cat, "chip_info", lambda: {"name": "", "tier": "", "gpu_cores": None})
    t = cat.expected_time("kandinsky-vsr-2.0", 64 * GB)
    assert t == {"seconds": None, "label": "", "measured": False, "basis": ""}


def test_cli_uninstall_message_is_platform_aware(tmp_path, monkeypatch, capsys):
    from shutter import cli

    monkeypatch.setattr(cli, "stop_engine", lambda port, timeout=10.0: [])
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home-darwin"))
    monkeypatch.setattr(sys, "platform", "darwin")
    assert cli.main(["uninstall", "--yes"]) == 0
    assert "drag Shuttrr.app to the Trash." in capsys.readouterr().out
    monkeypatch.setenv("SHUTTER_HOME", str(tmp_path / "home-linux"))
    monkeypatch.setattr(sys, "platform", "linux")
    assert cli.main(["uninstall", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "uninstall the Shuttrr app or launcher for this system." in out
    assert "Trash" not in out


def test_gpulock_busy_errno_is_just_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(mem.fcntl, "flock",
                        lambda fd, op: (_ for _ in ()).throw(OSError(errno.EAGAIN, "locked")))
    lock = GpuLock(str(tmp_path / "gpu.lock"))
    assert lock.try_acquire(0) is False
    assert lock.holder() == {"pid": None, "label": None, "time": None, "raw": ""}
