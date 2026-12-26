"""Tests for the no-generation Avatar Windows 11 + WSL2 Ubuntu + NVIDIA CUDA smoke script.

Everything here is mock/fixture/static: no engine, no GPU, no model weights, no network, no jobs.
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import io
import json
import os
import subprocess
import textwrap
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "avatar_wsl_smoke.py"
DOC = ROOT / "docs" / "AVATAR-WSL-SMOKE.md"


def _load_smoke():
    spec = importlib.util.spec_from_file_location("avatar_wsl_smoke", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


smoke = _load_smoke()


@pytest.fixture
def fx():
    return copy.deepcopy(smoke.REFERENCE_FIXTURE)


def _proc(argv, rc, out=b"", err=b""):
    return subprocess.CompletedProcess(argv, rc, out, err)


def _run_main(capsys, argv):
    rc = smoke.main(argv)
    out, err = capsys.readouterr()
    return rc, out, err


def _json_run(capsys, argv):
    rc, out, err = _run_main(capsys, argv)
    return rc, json.loads(out), err


def _checks(report):
    return {c["id"]: c for c in report["checks"]}


def _write_fixture(tmp_path, obs, name="fixture.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obs), encoding="utf-8")
    return p


class FakeResp:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------- static mode


def test_static_reference_passes_text(capsys):
    rc, out, err = _run_main(capsys, ["--mode", "static"])
    assert rc == 0 and err == ""
    for cid in ("env.wsl2", "env.cuda", "env.ffmpeg", "cli.help", "http.health", "http.models",
                "model.longcat-avatar-cuda"):
        assert f"PASS  {cid}" in out.replace("PASS   ", "PASS  ")
    assert "SKIP" not in out and "FAIL" not in out
    assert "summary: PASS" in out and "exit=0" in out
    assert "mode=static" in out


def test_static_reference_passes_json(capsys):
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json"])
    assert rc == 0
    assert report["mode"] == "static" and report["target"] is True
    assert report["profile"] == "win11-wsl2-ubuntu-cuda-reference"
    assert report["summary"] == {"status": "PASS", "passed": 7, "skipped": 0, "failed": 0, "exit_code": 0}
    checks = _checks(report)
    assert all(c["status"] == "PASS" for c in checks.values())
    assert "RTX 4090" in checks["env.cuda"]["detail"]
    assert "never loads" in checks["model.longcat-avatar-cuda"]["detail"]
    assert report["observations"]["schema"] == 1


def test_static_and_local_never_probe_system(monkeypatch, capsys):
    def boom(*args, **kwargs):
        raise AssertionError("static/local mode must not run probes or HTTP")

    monkeypatch.setattr(smoke, "_run", boom)
    monkeypatch.setattr(smoke, "_http_get_json", boom)
    monkeypatch.setattr(smoke, "gather_live", boom)
    for mode in ("static", "local"):
        rc, out, _ = _run_main(capsys, ["--mode", mode])
        assert rc == 0 and "summary: PASS" in out


def test_auto_uses_static_when_fixture_given(tmp_path, capsys):
    obs = copy.deepcopy(smoke.REFERENCE_FIXTURE)
    obs["profile"] = "recorded-win11"
    p = _write_fixture(tmp_path, obs)
    rc, report, _ = _json_run(capsys, ["--fixture", str(p), "--json"])
    assert rc == 0 and report["mode"] == "static" and report["profile"] == "recorded-win11"


def test_explicit_static_with_fixture_file(tmp_path, capsys):
    obs = copy.deepcopy(smoke.REFERENCE_FIXTURE)
    obs["profile"] = "captured-on-ci"
    p = _write_fixture(tmp_path, obs)
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--fixture", str(p), "--json"])
    assert rc == 0 and report["profile"] == "captured-on-ci"


def test_static_mac_profile_skips_windows_checks(fx, tmp_path, capsys):
    fx["profile"] = "mac-local"
    fx["platform"] = {"kind": "other", "system": "Darwin", "distro": None}
    fx["wsl2"] = {"state": "not_target", "detail": "not Windows or WSL2"}
    fx["cuda"] = {"state": "not_target", "detail": "not Windows or WSL2"}
    # A Mac engine configured only with MLX models has no longcat-avatar-cuda row: optional -> SKIP.
    fx["http"]["models"]["rows"] = [{"id": "dummy", "state": "not_loaded", "error": None}]
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json", "--fixture", str(_write(tmp_path, fx))])
    assert rc == 0
    checks = _checks(report)
    assert report["target"] is False
    assert checks["env.wsl2"]["status"] == "SKIP"
    assert checks["env.cuda"]["status"] == "SKIP"
    assert "MLX" in checks["env.cuda"]["detail"]
    assert checks["env.ffmpeg"]["status"] == "PASS"
    assert checks["cli.help"]["status"] == "PASS"
    assert checks["http.health"]["status"] == "PASS"
    assert checks["model.longcat-avatar-cuda"]["status"] == "SKIP"
    assert report["summary"] == {"status": "PASS", "passed": 4, "skipped": 3, "failed": 0, "exit_code": 0}


def _write(tmp_path, obs):
    return _write_fixture(tmp_path, obs, "profile.json")


def test_optional_model_absent_skips_then_require_model_fails(fx, tmp_path, capsys):
    fx["http"]["models"]["rows"] = [{"id": "dummy", "state": "not_loaded", "error": None}]
    p = _write(tmp_path, fx)
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json", "--fixture", str(p)])
    assert rc == 0
    model = _checks(report)["model.longcat-avatar-cuda"]
    assert model["status"] == "SKIP" and "--require-model" in model["detail"]

    rc, out, _ = _run_main(capsys, ["--mode", "static", "--fixture", str(p), "--require-model"])
    assert rc == 14
    assert "FAIL  model.longcat-avatar-cuda" in out.replace("FAIL   ", "FAIL  ")
    assert "hint:" in out and "config.json" in out and "--model-id" in out
    assert "summary: FAIL" in out and "exit=14" in out


def test_custom_model_id_is_supported(fx, tmp_path, capsys):
    fx["http"]["models"]["rows"].append({"id": "my-cuda-avatar", "state": "not_loaded", "error": None})
    fx["http"]["models"]["rows"] = [r for r in fx["http"]["models"]["rows"] if r["id"] != "longcat-avatar-cuda"]
    p = _write(tmp_path, fx)
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json", "--fixture", str(p),
                                       "--model-id", "my-cuda-avatar", "--require-model"])
    assert rc == 0
    checks = _checks(report)
    assert checks["model.my-cuda-avatar"]["status"] == "PASS"
    assert "model.longcat-avatar-cuda" not in checks


def test_listed_model_with_adapter_error_fails_14(fx, tmp_path, capsys):
    row = next(r for r in fx["http"]["models"]["rows"] if r["id"] == "longcat-avatar-cuda")
    row["error"] = "No module named 'torch'"
    p = _write(tmp_path, fx)
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json", "--fixture", str(p)])
    assert rc == 14
    model = _checks(report)["model.longcat-avatar-cuda"]
    assert model["status"] == "FAIL"
    assert "No module named 'torch'" in model["detail"]
    assert "CUDA adapter" in model["hint"]
    assert report["summary"]["failed"] == 1 and report["summary"]["exit_code"] == 14


def _case_wsl_absent(fx):
    fx["platform"] = {"kind": "windows", "system": "Windows", "distro": None}
    fx["wsl2"] = {"state": "absent", "version": None, "name": None,
                  "detail": "wsl.exe -l -v listed no installed WSL distributions"}
    return fx


def _case_wsl1(fx):
    fx["platform"] = {"kind": "wsl1", "system": "Linux", "distro": "Ubuntu", "release": "4.4.0-19041-Microsoft"}
    fx["wsl2"] = {"state": "wsl1", "version": 1, "detail": "WSL kernel does not identify as WSL2"}
    fx["cuda"] = {"state": "unavailable", "detail": "WSL1 detected; NVIDIA CUDA requires a WSL2 distribution"}
    return fx


def _case_cuda_missing(fx):
    fx["cuda"] = {"state": "unavailable", "gpu": None, "driver": None, "dxg": True,
                  "detail": "nvidia-smi exited 9: NVIDIA-SMI has failed because it couldn't communicate"}
    return fx


def _case_cuda_no_dxg(fx):
    fx["cuda"] = {"state": "available", "gpu": "NVIDIA GeForce RTX 4090", "driver": "566.14", "dxg": False,
                  "detail": "RTX 4090 visible"}
    return fx


def _case_ffmpeg_missing(fx):
    fx["ffmpeg"] = {"state": "missing", "detail": "ffmpeg not found in PATH"}
    return fx


def _case_cli_missing(fx):
    fx["cli"] = {"state": "missing", "help_ok": False, "detail": "shutter --help not found or failed (not found)"}
    return fx


def _case_health_down(fx):
    fx["http"]["health"] = {"ok": False, "status": None, "error": "cannot reach http://127.0.0.1:8484/v1/health (refused)"}
    return fx


def _case_models_down(fx):
    fx["http"]["models"] = {"ok": False, "status": 503, "rows": [],
                            "error": "HTTP 503: engine still starting"}
    return fx


@pytest.mark.parametrize("mutate, code, check_id, needle, hint_needle", [
    pytest.param(_case_wsl_absent, 10, "env.wsl2", "no installed WSL distributions", "wsl --install", id="wsl-missing"),
    pytest.param(_case_wsl1, 10, "env.wsl2", "does not identify as WSL2", "wsl --set-version", id="wsl1"),
    pytest.param(_case_cuda_missing, 11, "env.cuda", "NVIDIA-SMI has failed", "/dev/dxg", id="cuda-missing"),
    pytest.param(_case_cuda_no_dxg, 11, "env.cuda", "/dev/dxg is missing", "wsl --update", id="cuda-no-dxg"),
    pytest.param(_case_ffmpeg_missing, 12, "env.ffmpeg", "ffmpeg not found", "apt-get install -y ffmpeg", id="ffmpeg"),
    pytest.param(_case_cli_missing, 13, "cli.help", "shutter --help", "--shutter-bin", id="cli"),
    pytest.param(_case_health_down, 13, "http.health", "cannot reach", "--url / SHUTTER_URL", id="health"),
    pytest.param(_case_models_down, 13, "http.models", "HTTP 503", "/v1/models", id="models"),
])
def test_static_failure_categories_and_exit_codes(fx, tmp_path, capsys, mutate, code, check_id, needle, hint_needle):
    obs = mutate(fx)
    p = _write(tmp_path, obs)
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json", "--fixture", str(p)])
    assert rc == code
    assert report["summary"]["status"] == "FAIL" and report["summary"]["exit_code"] == code
    check = _checks(report)[check_id]
    assert check["status"] == "FAIL"
    assert needle in check["detail"]
    assert hint_needle in check["hint"]

    rc_txt, out, _ = _run_main(capsys, ["--mode", "static", "--fixture", str(p)])
    assert rc_txt == code
    assert f"FAIL  {check_id}" in out.replace("FAIL   ", "FAIL  ")
    assert "hint:" in out and f"exit={code}" in out


def test_failure_priority_follows_check_order(fx, tmp_path, capsys):
    obs = _case_wsl_absent(fx)
    obs = _case_cuda_missing(obs)
    obs = _case_ffmpeg_missing(obs)
    obs = _case_cli_missing(obs)
    obs = _case_health_down(obs)
    obs = _case_models_down(obs)
    p = _write(tmp_path, obs)
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json", "--fixture", str(p)])
    assert rc == 10
    assert report["summary"]["failed"] == 6
    failed_ids = [c["id"] for c in report["checks"] if c["status"] == "FAIL"]
    assert failed_ids == ["env.wsl2", "env.cuda", "env.ffmpeg", "cli.help", "http.health", "http.models"]
    assert report["summary"]["exit_code"] == 10
    assert _checks(report)["model.longcat-avatar-cuda"]["status"] == "SKIP"


def test_static_never_loads_model_even_if_listed_loaded_or_not(fx, tmp_path, capsys):
    # The model check only inspects the listing; state is reported, never acted on.
    fx["http"]["models"]["rows"][-1]["state"] = "not_loaded"
    p = _write(tmp_path, fx)
    rc, report, _ = _json_run(capsys, ["--mode", "static", "--json", "--fixture", str(p)])
    assert rc == 0
    assert "state=not_loaded" in _checks(report)["model.longcat-avatar-cuda"]["detail"]


@pytest.mark.parametrize("payload", [
    "not json at all",
    json.dumps({"schema": 2}),
    json.dumps({"schema": 1}),
    json.dumps({"schema": 1, "platform": {"kind": "amiga"}, "wsl2": {}, "cuda": {}, "ffmpeg": {}, "cli": {}, "http": {}}),
    json.dumps([]),
])
def test_invalid_fixtures_exit_2(tmp_path, capsys, payload):
    p = tmp_path / "bad.json"
    p.write_text(payload, encoding="utf-8")
    rc, out, err = _run_main(capsys, ["--mode", "static", "--fixture", str(p)])
    assert rc == 2 and out == ""
    assert "avatar_wsl_smoke:" in err


def test_missing_fixture_exit_2(tmp_path, capsys):
    rc, out, err = _run_main(capsys, ["--mode", "static", "--fixture", str(tmp_path / "absent.json")])
    assert rc == 2 and "cannot read fixture" in err


def test_bad_cli_arguments_exit_2(capsys):
    for argv in (["--mode", "live", "--fixture", "x.json"], ["--mode", "bogus"], ["--timeout", "0"],
                 ["--mode", "static", "--model-id", ""]):
        with pytest.raises(SystemExit) as exc:
            smoke.main(argv)
        assert exc.value.code == 2


def test_help_lists_modes_and_exit_codes(capsys):
    with pytest.raises(SystemExit) as exc:
        smoke.main(["--help"])
    out = capsys.readouterr().out
    assert exc.value.code == 0
    for token in ("--mode", "static", "local", "10 WSL2", "11 CUDA", "12 ffmpeg", "13 CLI/HTTP", "14 required",
                  "manual one-beat acceptance test", "AVATAR-WSL-SMOKE.md"):
        assert token in out


# --------------------------------------------------------------------------- probe unit tests (mocked)


def test_detect_platform_wsl2_wsl1_other_windows(monkeypatch):
    monkeypatch.setattr(smoke.platform, "system", lambda: "Linux")
    monkeypatch.setattr(smoke.platform, "release", lambda: "6.6.87.2-microsoft-standard-WSL2")
    monkeypatch.setattr(smoke.platform, "version", lambda: "#1 SMP PREEMPT_DYNAMIC")
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-24.04")
    p = smoke.detect_platform()
    assert p["kind"] == "wsl2" and p["distro"] == "Ubuntu-24.04" and p["name"] == "Ubuntu-24.04"

    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    monkeypatch.delenv("WSL_INTEROP", raising=False)
    monkeypatch.setattr(smoke.platform, "release", lambda: "4.4.0-19041-Microsoft")
    monkeypatch.setattr(smoke.platform, "version", lambda: "#1 SMP")
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu")
    assert smoke.detect_platform()["kind"] == "wsl1"

    monkeypatch.delenv("WSL_DISTRO_NAME", raising=False)
    monkeypatch.setattr(smoke.platform, "release", lambda: "6.12.0-generic")
    monkeypatch.setattr(smoke.platform, "version", lambda: "#1 SMP")
    monkeypatch.setattr(smoke, "_linux_distro", lambda: "Ubuntu 24.04")
    p = smoke.detect_platform()
    assert p["kind"] == "other" and p["distro"] == "Ubuntu 24.04"

    monkeypatch.setattr(smoke.platform, "system", lambda: "Windows")
    monkeypatch.setattr(smoke.platform, "release", lambda: "10")
    assert smoke.detect_platform()["kind"] == "windows"


def test_parse_wsl_list_handles_utf16_and_stars():
    text = ("  NAME            STATE           VERSION\r\n"
            "* Ubuntu-24.04    Running         2\r\n"
            "  docker-desktop  Stopped         2\r\n"
            "  Ubuntu-20.04    Stopped         1\r\n")
    utf16 = b"\xff\xfe" + text.encode("utf-16-le")
    entries = smoke.parse_wsl_list(utf16)
    assert entries == [
        {"name": "Ubuntu-24.04", "version": 2},
        {"name": "docker-desktop", "version": 2},
        {"name": "Ubuntu-20.04", "version": 1},
    ]
    assert smoke.parse_wsl_list("no distributions\r\n") == []


def test_windows_wsl_probe_prefers_requested_then_ubuntu(monkeypatch):
    listing = ("  NAME            STATE           VERSION\r\n"
               "  Debian          Stopped         2\r\n"
               "  Ubuntu-22.04    Running         2\r\n"
               "  Ubuntu-18.04    Stopped         1\r\n")
    calls = []

    def fake_run(argv, timeout):
        calls.append(list(argv))
        return _proc(argv, 0, b"\xff\xfe" + listing.encode("utf-16-le"))

    monkeypatch.setattr(smoke, "_run", fake_run)
    opts = argparse.Namespace(timeout=4.0, wsl_distro=None)
    out = smoke._probe_wsl_from_windows(opts)
    assert out["state"] == "present" and out["version"] == 2 and out["name"] == "Ubuntu-22.04"
    assert calls == [["wsl.exe", "-l", "-v"]]

    out = smoke._probe_wsl_from_windows(argparse.Namespace(timeout=4.0, wsl_distro="debian"))
    assert out["name"] == "Debian"
    out = smoke._probe_wsl_from_windows(argparse.Namespace(timeout=4.0, wsl_distro="Ubuntu-18.04"))
    assert out["state"] == "absent" and "Ubuntu-18.04" in out["detail"]

    monkeypatch.setattr(smoke, "_run", lambda argv, timeout: _proc(argv, 0, b"No installed distributions\r\n"))
    out = smoke._probe_wsl_from_windows(opts)
    assert out["state"] == "absent"

    def missing(argv, timeout):
        raise FileNotFoundError("wsl.exe")

    monkeypatch.setattr(smoke, "_run", missing)
    out = smoke._probe_wsl_from_windows(opts)
    assert out["state"] == "absent" and "wsl.exe -l -v failed" in out["detail"]


def test_live_wsl2_runs_only_whitelisted_read_only_probes(monkeypatch, capsys):
    monkeypatch.setattr(smoke.platform, "system", lambda: "Linux")
    monkeypatch.setattr(smoke.platform, "release", lambda: "6.6.87.2-microsoft-standard-WSL2")
    monkeypatch.setattr(smoke.platform, "version", lambda: "#1 SMP PREEMPT_DYNAMIC")
    monkeypatch.setenv("WSL_DISTRO_NAME", "Ubuntu-24.04")
    monkeypatch.setenv("SHUTTER_URL", "")
    monkeypatch.delenv("SHUTTER_API_KEY", raising=False)
    monkeypatch.setattr(smoke, "_exists", lambda p: p == "/dev/dxg")
    which = {"nvidia-smi": "/usr/bin/nvidia-smi", "ffmpeg": "/usr/bin/ffmpeg",
             "shutter": "/home/u/.shutter/venv/bin/shutter"}
    monkeypatch.setattr(smoke.shutil, "which", lambda name: which.get(name))

    ran = []

    def fake_run(argv, timeout):
        ran.append(list(argv))
        exe = os.path.basename(argv[0])
        if exe == "nvidia-smi":
            assert argv[1:] == ["--query-gpu=name,driver_version", "--format=csv,noheader"]
            return _proc(argv, 0, b"NVIDIA GeForce RTX 4090, 566.14\n")
        if exe == "ffmpeg":
            assert argv[1:] == ["-version"]
            return _proc(argv, 0, b"ffmpeg version 6.1.1 Copyright (c) 2000-2024\nconfiguration: --enable-libx264\n")
        if exe == "shutter":
            assert argv[1:] == ["--help"]
            return _proc(argv, 0, b"usage: shutter [-h] {serve,submit,models,system}\n")
        raise AssertionError(f"unexpected probe command: {argv}")

    monkeypatch.setattr(smoke, "_run", fake_run)
    http_calls = []

    def fake_http(url, timeout, api_key=None):
        http_calls.append((url, api_key))
        if url.endswith("/v1/health"):
            return {"ok": True, "status": 200, "json": {"ok": True, "version": "0.4.3", "engine_running": True,
                                                        "paused": False, "current": None, "queued": 0}}
        if url.endswith("/v1/models"):
            return {"ok": True, "status": 200, "json": {"models": [
                {"id": "dummy", "state": "not_loaded"},
                {"id": "longcat-avatar-cuda", "state": "not_loaded", "family": "longcat-avatar-cuda", "error": None},
            ]}}
        raise AssertionError(f"unexpected HTTP request: {url}")

    monkeypatch.setattr(smoke, "_http_get_json", fake_http)
    rc, report, err = _json_run(capsys, ["--mode", "live", "--json"])
    assert rc == 0 and err == ""
    assert report["mode"] == "live"
    obs = report["observations"]
    assert obs["wsl2"]["state"] == "present" and obs["wsl2"]["version"] == 2
    assert obs["cuda"]["state"] == "available" and obs["cuda"]["gpu"] == "NVIDIA GeForce RTX 4090"
    assert obs["cuda"]["dxg"] is True
    assert obs["ffmpeg"]["version"] == "6.1.1" and obs["ffmpeg"]["libx264"] is True
    assert obs["cli"]["path"] == "/home/u/.shutter/venv/bin/shutter"
    assert obs["http"]["models"]["rows"][1]["id"] == "longcat-avatar-cuda"
    assert all(c["status"] == "PASS" for c in report["checks"])
    assert http_calls == [("http://127.0.0.1:8484/v1/health", None),
                          ("http://127.0.0.1:8484/v1/models", None)]
    assert ran == [
        ["/usr/bin/nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        ["/usr/bin/ffmpeg", "-version"],
        ["/home/u/.shutter/venv/bin/shutter", "--help"],
    ]
    flat = " ".join(" ".join(a) for a in ran).lower()
    for forbidden in ("submit", "/v1/jobs", "load", "cancel", "kill", "download", "--image", "--audio"):
        assert forbidden not in flat


def test_live_windows_host_delegates_wsl_and_cuda_probes(monkeypatch, capsys):
    monkeypatch.setattr(smoke.platform, "system", lambda: "Windows")
    monkeypatch.setattr(smoke.platform, "release", lambda: "10")
    monkeypatch.setenv("SHUTTER_URL", "")
    monkeypatch.delenv("SHUTTER_API_KEY", raising=False)
    monkeypatch.delenv("SHUTTER_BIN", raising=False)
    monkeypatch.setattr(smoke, "_exists", lambda p: False)      # no local ~/.shutter CLI candidates
    ffmpeg = r"C:\tools\ffmpeg\bin\ffmpeg.exe"
    monkeypatch.setattr(smoke.shutil, "which", lambda name: ffmpeg if name == "ffmpeg" else None)

    listing = ("  NAME            STATE           VERSION\r\n"
               "* Ubuntu-24.04    Running         2\r\n"
               "  Ubuntu-18.04    Stopped         1\r\n")
    wsl = ["wsl.exe", "-d", "Ubuntu-24.04", "--"]
    ran = []

    def fake_run(argv, timeout):
        ran.append(list(argv))
        if argv == ["wsl.exe", "-l", "-v"]:
            return _proc(argv, 0, b"\xff\xfe" + listing.encode("utf-16-le"))
        if argv[:4] == wsl:
            rest = argv[4:]
            if rest[:2] == ["nvidia-smi", "--query-gpu=name,driver_version"] or \
                    rest[:2] == ["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,driver_version"]:
                return _proc(argv, 0, b"NVIDIA GeForce RTX 4090, 566.14\r\n")
            if rest == ["test", "-e", "/dev/dxg"]:
                return _proc(argv, 0, b"")
            if rest == ["shutter", "--help"]:
                return _proc(argv, 0, b"usage: shutter [-h] ...\r\n")
        if argv == [ffmpeg, "-version"]:
            return _proc(argv, 0, b"ffmpeg version 7.1 Copyright\r\nconfiguration: --enable-libx264\r\n")
        raise AssertionError(f"unexpected probe command: {argv}")

    monkeypatch.setattr(smoke, "_run", fake_run)
    http_calls = []

    def fake_http(url, timeout, api_key=None):
        http_calls.append(url)
        if url.endswith("/v1/health"):
            return {"ok": True, "status": 200, "json": {"ok": True, "version": "0.4.3"}}
        if url.endswith("/v1/models"):
            return {"ok": True, "status": 200, "json": {"models": [
                {"id": "longcat-avatar-cuda", "state": "not_loaded", "family": "longcat-avatar-cuda", "error": None}]}}
        raise AssertionError(url)

    monkeypatch.setattr(smoke, "_http_get_json", fake_http)
    rc, report, err = _json_run(capsys, ["--mode", "live", "--json"])
    assert rc == 0 and err == ""
    obs = report["observations"]
    assert obs["platform"]["kind"] == "windows"
    assert obs["wsl2"]["state"] == "present" and obs["wsl2"]["name"] == "Ubuntu-24.04"
    assert obs["cuda"]["state"] == "available" and obs["cuda"]["gpu"] == "NVIDIA GeForce RTX 4090"
    assert obs["cuda"]["dxg"] is True
    assert obs["cli"]["path"] == "wsl:Ubuntu-24.04:shutter"
    assert obs["ffmpeg"]["version"] == "7.1"
    assert report["summary"]["status"] == "PASS"
    assert http_calls == ["http://127.0.0.1:8484/v1/health", "http://127.0.0.1:8484/v1/models"]
    assert ran[0] == ["wsl.exe", "-l", "-v"]
    assert all(a[:4] == wsl or a == [ffmpeg, "-version"] for a in ran[1:])
    joined = " ".join(" ".join(a) for a in ran).lower()
    for forbidden in ("submit", "/v1/jobs", "load", "cancel", "kill", "download", "--image", "--audio"):
        assert forbidden not in joined


def test_windows_host_without_wsl_exits_10_with_actionable_hint(monkeypatch, capsys):
    monkeypatch.setattr(smoke.platform, "system", lambda: "Windows")
    monkeypatch.setattr(smoke.platform, "release", lambda: "10")
    monkeypatch.setenv("SHUTTER_URL", "")
    monkeypatch.delenv("SHUTTER_API_KEY", raising=False)
    monkeypatch.setattr(smoke, "_exists", lambda p: False)
    shutter = r"C:\Shuttrr\shutter.exe"
    ffmpeg = r"C:\tools\ffmpeg.exe"
    monkeypatch.setattr(smoke.shutil, "which", lambda name: {"shutter.exe": shutter, "ffmpeg": ffmpeg}.get(name))

    def fake_run(argv, timeout):
        if argv[0] == "wsl.exe":
            raise FileNotFoundError("wsl.exe not on PATH")
        if argv == [shutter, "--help"]:
            return _proc(argv, 0, b"usage: shutter ...")
        if argv == [ffmpeg, "-version"]:
            return _proc(argv, 0, b"ffmpeg version 7.1\n")
        raise AssertionError(argv)

    monkeypatch.setattr(smoke, "_run", fake_run)
    monkeypatch.setattr(smoke, "_http_get_json", lambda url, timeout, api_key=None: {
        "ok": True, "status": 200,
        "json": {"ok": True, "version": "0.4.3"} if url.endswith("/v1/health") else {"models": [
            {"id": "longcat-avatar-cuda", "state": "not_loaded"}]},
    } if url.endswith("/v1/health") or url.endswith("/v1/models") else (_ for _ in ()).throw(AssertionError(url)))
    rc, out, _ = _run_main(capsys, ["--mode", "live"])
    assert rc == 10
    assert "FAIL  env.wsl2" in out.replace("FAIL   ", "FAIL  ")
    assert "wsl.exe -l -v failed" in out
    assert "wsl --install" in out and "hint:" in out
    assert "summary: FAIL" in out and "exit=10" in out


def test_cli_probe_help_failure_is_missing(monkeypatch):
    monkeypatch.setattr(smoke, "_run", lambda argv, timeout: _proc(argv, 2, b"", b"error: unrecognized arguments"))
    monkeypatch.setattr(smoke, "_exists", lambda p: False)
    monkeypatch.setattr(smoke.shutil, "which", lambda name: None)
    opts = argparse.Namespace(timeout=2.0, shutter_bin="/opt/shutter")
    out = smoke.probe_cli({"kind": "other", "system": "Darwin"}, {"state": "not_target"}, opts)
    assert out["state"] == "missing" and out["help_ok"] is False
    assert "exit 2" in out["detail"] and "unrecognized arguments" in out["detail"]
    rep = smoke.evaluate({"platform": {"kind": "other"},
                          "wsl2": {}, "cuda": {}, "ffmpeg": {"state": "available", "version": "1"},
                          "cli": out,
                          "http": {"url": "http://x", "health": {"ok": True},
                                   "models": {"ok": True, "rows": [{"id": "longcat-avatar-cuda"}]}}})
    assert rep["summary"]["exit_code"] == 13


def test_probe_http_parses_health_and_models(monkeypatch):
    responses = {
        "/v1/health": {"ok": True, "status": 200, "json": {"ok": True, "version": "0.4.3",
                                                            "engine_running": True, "paused": False,
                                                            "current": None, "queued": 2}},
        "/v1/models": {"ok": True, "status": 200, "json": {"models": [
            {"id": "longcat-avatar-cuda", "state": "not_loaded", "family": "longcat-avatar-cuda",
             "error": None, "dir": "/secret", "loaded_gb": 0.0},
            {"bad": True}, "nope",
        ]}},
    }
    calls = []

    def fake_http(url, timeout, api_key=None):
        calls.append((url, timeout, api_key))
        return responses[url.rsplit("http://127.0.0.1:8484", 1)[1]]

    monkeypatch.setattr(smoke, "_http_get_json", fake_http)
    monkeypatch.setenv("SHUTTER_URL", "http://127.0.0.1:8484/")
    monkeypatch.setenv("SHUTTER_API_KEY", "secret-key")
    out = smoke.probe_http(argparse.Namespace(url=None, timeout=2.0, api_key=None))
    assert out["url"] == "http://127.0.0.1:8484"
    assert out["health"] == {"ok": True, "status": 200, "version": "0.4.3", "engine_running": True,
                             "paused": False, "current": None, "queued": 2}
    assert out["models"]["ok"] is True
    assert out["models"]["rows"] == [{"id": "longcat-avatar-cuda", "state": "not_loaded",
                                      "family": "longcat-avatar-cuda", "error": None}]
    assert calls == [("http://127.0.0.1:8484/v1/health", 2.0, "secret-key"),
                     ("http://127.0.0.1:8484/v1/models", 2.0, "secret-key")]


def test_probe_http_flags_bad_bodies(monkeypatch):
    monkeypatch.setattr(smoke, "_http_get_json", lambda url, timeout, api_key=None: (
        {"ok": True, "status": 200, "json": {"ok": False}} if url.endswith("/v1/health")
        else {"ok": True, "status": 200, "json": {"models": "not-a-list"}}))
    out = smoke.probe_http(argparse.Namespace(url="http://127.0.0.1:8484", timeout=1.0, api_key=None))
    assert out["health"]["ok"] is False and "/v1/health" in out["health"]["error"]
    assert out["models"]["ok"] is False and "/v1/models" in out["models"]["error"]


def test_http_get_json_uses_get_only_and_auth_header(monkeypatch):
    seen = []

    class Recorder:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        status = 200

        def read(self):
            return b'{"ok": true}'

    def fake_urlopen(req, timeout):
        seen.append((req, timeout))
        return Recorder()

    monkeypatch.setattr(smoke.urllib.request, "urlopen", fake_urlopen)
    res = smoke._http_get_json("http://127.0.0.1:8484/v1/health", 3.5, "sekret")
    assert res == {"ok": True, "status": 200, "json": {"ok": True}}
    req, timeout = seen[0]
    assert req.get_method() == "GET" and timeout == 3.5
    assert req.full_url == "http://127.0.0.1:8484/v1/health"
    assert req.get_header("Authorization") == "Bearer sekret"
    assert req.get_header("Accept") == "application/json"
    assert req.data is None


def test_http_get_json_error_paths(monkeypatch):
    def http_503(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 503, "unavailable", {}, io.BytesIO(b'{"error": "starting"}'))

    monkeypatch.setattr(smoke.urllib.request, "urlopen", http_503)
    res = smoke._http_get_json("http://x/v1/health", 1.0)
    assert res["ok"] is False and res["status"] == 503 and "starting" in res["error"]

    def refused(req, timeout):
        raise urllib.error.URLError(ConnectionRefusedError("connection refused"))

    monkeypatch.setattr(smoke.urllib.request, "urlopen", refused)
    res = smoke._http_get_json("http://x/v1/models", 1.0)
    assert res["ok"] is False and res["status"] is None and "cannot reach http://x/v1/models" in res["error"]

    monkeypatch.setattr(smoke.urllib.request, "urlopen", lambda req, timeout: FakeResp(b"<html>not json</html>"))
    res = smoke._http_get_json("http://x/v1/models", 1.0)
    assert res["ok"] is False and res["status"] == 200 and "did not return JSON" in res["error"]

    monkeypatch.setattr(smoke.urllib.request, "urlopen", lambda req, timeout: FakeResp(b'{"ok": true}', status=500))
    assert smoke._http_get_json("http://x/v1/health", 1.0)["ok"] is False

    def timeout(req, timeout):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(smoke.urllib.request, "urlopen", timeout)
    res = smoke._http_get_json("http://x/v1/health", 1.0)
    assert res["ok"] is False and "timed out" in res["error"]


def test_ffmpeg_probe_missing_and_found(monkeypatch):
    monkeypatch.setattr(smoke.shutil, "which", lambda name: None)
    out = smoke.probe_ffmpeg(argparse.Namespace(timeout=1.0))
    assert out["state"] == "missing"

    monkeypatch.setattr(smoke.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(smoke, "_run", lambda argv, timeout: _proc(
        argv, 0, b"ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2024\nconfiguration: --enable-libx264\n"))
    out = smoke.probe_ffmpeg(argparse.Namespace(timeout=1.0))
    assert out == {"state": "available", "version": "6.1.1-3ubuntu5", "path": "/usr/bin/ffmpeg",
                   "libx264": True, "detail": "ffmpeg 6.1.1-3ubuntu5 (/usr/bin/ffmpeg)"}


def test_run_seam_never_uses_a_shell(monkeypatch):
    calls = []

    def fake_subprocess_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(smoke.subprocess, "run", fake_subprocess_run)
    smoke._run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], 2.5)
    assert len(calls) == 1
    argv, kwargs = calls[0]
    assert argv == ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    assert kwargs.get("shell") in (None, False)
    assert kwargs.get("timeout") == 2.5 and kwargs.get("check") is False


# --------------------------------------------------------------------------- static source audits


def _docstring_nodes(tree):
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def test_script_has_no_executable_inference_or_cancel_path():
    source = SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source)
    docs = _docstring_nodes(tree)

    # No dangerous method calls anywhere.
    banned_attrs = {"post", "put", "patch", "delete", "kill", "terminate", "unload", "submit", "cancel",
                    "remove", "unlink", "rmdir", "rmtree"}
    called_attrs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            called_attrs.append(node.func.attr)
    assert not (banned_attrs & set(called_attrs))

    # Exactly one subprocess call: the read-only _run seam. Exactly one HTTP Request, always GET.
    procs = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "subprocess" and n.func.attr == "run"]
    assert len(procs) == 1
    assert not procs[0].keywords or all(
        not (kw.arg == "shell" and not (isinstance(kw.value, ast.Constant) and kw.value.value is False))
        for kw in procs[0].keywords)
    requests = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "Request"]
    assert len(requests) == 1
    method = next(kw.value for kw in requests[0].keywords if kw.arg == "method")
    assert isinstance(method, ast.Constant) and method.value == "GET"
    assert not any(isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in ("POST", "PUT", "PATCH", "DELETE")
                   for n in ast.walk(tree))

    # No executable string constants (docstrings excluded) reference job submission, loading, cancelling or
    # model fetching; notes in hints/docstrings are inert text.
    constants = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                 and id(n) not in docs]
    joined = "\n".join(constants).lower()
    for forbidden in ("/v1/jobs", "/v1/load", "/v1/unload", "/v1/cancel", "sigterm", "sigkill",
                      "huggingface", "--image", "--audio", "submit_request", "cancel_request",
                      "load_model", "unload_model", "download_model", "rmtree"):
        assert forbidden not in joined, forbidden


def test_doc_documents_manual_one_beat_acceptance():
    assert DOC.is_file(), "docs/AVATAR-WSL-SMOKE.md must document the manual acceptance test"
    text = DOC.read_text(encoding="utf-8").lower()
    for phrase in ("separate owner authorization", "one-beat", "avatar_wsl_smoke.py", "static",
                   "exit code", "manual", "does not submit"):
        assert phrase in text, phrase
