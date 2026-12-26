#!/usr/bin/env python3
"""No-generation smoke test for the Shuttrr Avatar deployment on Windows 11 + WSL2 Ubuntu + NVIDIA CUDA.

Target model: LongCat-Video-Avatar 1.6, single-person image plus audio (``longcat-avatar-cuda``).

Read-only by design: this script only runs GET requests against the local engine and safe probe
commands (``shutter --help``, ``nvidia-smi --query-gpu=...``, ``ffmpeg -version`` and
``wsl.exe -l -v``). It contains no model download, no model load, no inference submission and no
cancel/exit path for any engine or render process. A configured model is only looked up in
``GET /v1/models``; it is never loaded.

Modes
-----
live    Probe this machine (default). On Windows 11 or inside WSL2 Ubuntu this checks CLI/HTTP
        readiness, WSL2, CUDA (``nvidia-smi`` plus ``/dev/dxg``), ffmpeg and optionally the
        configured model. On macOS / native Linux the Windows-only checks are reported SKIP.
static  Evaluate a passive JSON observation fixture; runs no process and opens no connection.
        This is the CI / Mac path (``local`` is accepted as an alias). Without ``--fixture`` the
        built-in Windows 11 + WSL2 + CUDA reference profile is used.

Checks and exit codes
---------------------
0   PASS: every mandatory check passed (SKIP is allowed for optional items / non-target hosts)
2   usage or fixture error (bad arguments, unreadable/invalid fixture JSON)
10  WSL2 unavailable or WSL1 detected
11  NVIDIA CUDA unavailable in WSL2 (nvidia-smi failed or /dev/dxg missing)
12  ffmpeg unavailable
13  CLI or HTTP readiness failure (``shutter --help``, ``GET /v1/health``, ``GET /v1/models``)
14  required ``longcat-avatar-cuda`` model missing, or listed with an adapter error

When several checks fail, the first failing category in the order above decides the exit code;
all failures and hints are still printed.

The manual one-beat acceptance test is documented in docs/AVATAR-WSL-SMOKE.md and requires
separate owner authorization. It is intentionally not implemented in this script.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

SCHEMA = 1
DEFAULT_MODEL_ID = "longcat-avatar-cuda"
DEFAULT_URL = "http://127.0.0.1:8484"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_WSL = 10
EXIT_CUDA = 11
EXIT_FFMPEG = 12
EXIT_ENGINE = 13
EXIT_MODEL = 14

PASS = "PASS"
SKIP = "SKIP"
FAIL = "FAIL"

#: Built-in reference fixture: a healthy Windows 11 + WSL2 Ubuntu + NVIDIA CUDA deployment.
REFERENCE_FIXTURE: dict[str, Any] = {
    "schema": SCHEMA,
    "profile": "win11-wsl2-ubuntu-cuda-reference",
    "platform": {"kind": "wsl2", "system": "Linux", "distro": "Ubuntu 24.04", "release": "6.6.87.2-microsoft-standard-WSL2"},
    "wsl2": {"state": "present", "version": 2, "distro": "Ubuntu 24.04", "name": "Ubuntu-24.04",
             "detail": "WSL2 (Ubuntu 24.04)"},
    "cuda": {"state": "available", "gpu": "NVIDIA GeForce RTX 4090", "driver": "566.14", "dxg": True,
             "detail": "NVIDIA GeForce RTX 4090, driver 566.14, /dev/dxg present"},
    "ffmpeg": {"state": "available", "version": "6.1.1", "path": "/usr/bin/ffmpeg", "libx264": True},
    "cli": {"state": "available", "path": "/home/user/.shutter/venv/bin/shutter", "help_ok": True, "exit_code": 0},
    "http": {
        "url": DEFAULT_URL,
        "health": {"ok": True, "status": 200, "version": "0.4.3", "engine_running": True, "paused": False,
                   "current": None, "queued": 0},
        "models": {"ok": True, "status": 200, "rows": [
            {"id": "dummy", "state": "not_loaded", "error": None},
            {"id": DEFAULT_MODEL_ID, "state": "not_loaded", "error": None},
        ]},
    },
}


class FixtureError(ValueError):
    """The static observation fixture is missing, unreadable or malformed."""


# --------------------------------------------------------------------------- safe command seam


def _run(argv: list[str], timeout: float) -> subprocess.CompletedProcess:
    """The one subprocess seam. Never a shell, never interactive; read-only probes only."""
    return subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)


def _decode(data: Any) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    raw = bytes(data)
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw:
        try:
            return raw.decode("utf-16").lstrip("\ufeff")
        except UnicodeDecodeError:
            return raw.decode("utf-16-le", "replace").lstrip("\ufeff")
    return raw.decode("utf-8", "replace")


def _try_run(argv: list[str], timeout: float) -> tuple[Optional[int], str, str, Optional[str]]:
    """Run a probe and return (returncode, stdout, stderr, error). error is None when the process ran."""
    try:
        proc = _run(argv, timeout)
    except subprocess.TimeoutExpired:
        return None, "", "", f"timed out after {timeout:g}s: {' '.join(argv[:3])}"
    except FileNotFoundError as exc:
        return None, "", "", f"not found: {exc}"
    except OSError as exc:
        return None, "", "", str(exc)
    return int(proc.returncode), _decode(proc.stdout), _decode(proc.stderr), None


def _first_line(text: str, limit: int = 160) -> str:
    for line in (text or "").splitlines():
        line = " ".join(line.split())
        if line:
            return line[:limit]
    return ""


def _exists(path: str) -> bool:
    return os.path.exists(path)


# --------------------------------------------------------------------------- HTTP (GET only)


def _http_get_json(url: str, timeout: float, api_key: Optional[str] = None) -> dict[str, Any]:
    """Perform a JSON GET. There is deliberately no other HTTP method anywhere in this script."""
    req = urllib.request.Request(url, method="GET")
    req.add_header("Accept", "application/json")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = _first_line(_decode(exc.read()), 100)
        except Exception:
            pass
        return {"ok": False, "status": exc.code, "error": f"HTTP {exc.code}" + (f": {body}" if body else "")}
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        return {"ok": False, "status": None, "error": f"cannot reach {url} ({reason})"}
    try:
        data = json.loads(raw) if raw else None
    except ValueError:
        return {"ok": False, "status": status, "error": f"GET {url} did not return JSON (HTTP {status})"}
    if not 200 <= status < 300:
        return {"ok": False, "status": status, "error": f"GET {url} returned HTTP {status}"}
    return {"ok": True, "status": status, "json": data}


def probe_http(opts: argparse.Namespace) -> dict[str, Any]:
    base = (getattr(opts, "url", None) or os.environ.get("SHUTTER_URL") or DEFAULT_URL).rstrip("/")
    api_key = getattr(opts, "api_key", None) or os.environ.get("SHUTTER_API_KEY")
    timeout = float(getattr(opts, "timeout", 8.0))

    hres = _http_get_json(base + "/v1/health", timeout=timeout, api_key=api_key)
    if hres.get("ok") and isinstance(hres.get("json"), dict) and hres["json"].get("ok") is True:
        body = hres["json"]
        health = {"ok": True, "status": hres.get("status"), "version": body.get("version"),
                  "engine_running": body.get("engine_running"), "paused": body.get("paused"),
                  "current": body.get("current"), "queued": body.get("queued")}
    else:
        health = {"ok": False, "status": hres.get("status"),
                  "error": hres.get("error") or f"GET {base}/v1/health did not report ok:true"}

    mres = _http_get_json(base + "/v1/models", timeout=timeout, api_key=api_key)
    body = mres.get("json") if mres.get("ok") else None
    if isinstance(body, dict) and isinstance(body.get("models"), list):
        rows = []
        for row in body["models"]:
            if isinstance(row, dict) and row.get("id"):
                rows.append({"id": str(row["id"]), "state": row.get("state"), "family": row.get("family"),
                             "error": row.get("error")})
        models = {"ok": True, "status": mres.get("status"), "rows": rows}
    else:
        models = {"ok": False, "status": mres.get("status"), "rows": [],
                  "error": mres.get("error") or f"GET {base}/v1/models did not return a models list"}
    return {"url": base, "health": health, "models": models}


# --------------------------------------------------------------------------- platform / WSL2


def _linux_distro() -> str:
    try:
        text = Path("/etc/os-release").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return platform.platform()
    fields: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, _, value = line.partition("=")
            fields[key.strip()] = value.strip().strip('"')
    return fields.get("PRETTY_NAME") or " ".join(x for x in (fields.get("NAME"), fields.get("VERSION_ID")) if x) \
        or platform.platform()


def detect_platform() -> dict[str, Any]:
    system = platform.system()
    release = platform.release()
    if system == "Windows" or os.name == "nt":
        return {"kind": "windows", "system": "Windows", "release": release, "distro": None}
    if system == "Linux":
        env_wsl = bool(os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"))
        kernel = f"{release} {platform.version()}".lower()
        in_wsl = env_wsl or "microsoft" in kernel
        if in_wsl:
            wsl2 = bool(re.search(r"microsoft-standard|wsl2", kernel))
            distro = os.environ.get("WSL_DISTRO_NAME") or _linux_distro()
            return {"kind": "wsl2" if wsl2 else "wsl1", "system": "Linux", "release": release,
                    "distro": distro, "name": os.environ.get("WSL_DISTRO_NAME")}
        return {"kind": "other", "system": "Linux", "release": release, "distro": _linux_distro()}
    return {"kind": "other", "system": system, "release": release, "distro": None}


def parse_wsl_list(text: str) -> list[dict[str, Any]]:
    """Parse ``wsl.exe -l -v`` rows: NAME STATE VERSION (localized STATE is tolerated)."""
    entries = []
    for raw in _decode(text).replace("\x00", "").splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(r"^\*?\s*(\S+)\s+(\S+)\s+([12])\s*$", line)
        if match:
            entries.append({"name": match.group(1), "version": int(match.group(3))})
    return entries


def _probe_wsl_from_windows(opts: argparse.Namespace) -> dict[str, Any]:
    rc, out, err, error = _try_run(["wsl.exe", "-l", "-v"], float(getattr(opts, "timeout", 8.0)))
    if error is not None:
        return {"state": "absent", "version": None, "name": None,
                "detail": f"wsl.exe -l -v failed ({error})"}
    if rc != 0:
        detail = _first_line(err) or _first_line(out) or f"exit {rc}"
        return {"state": "absent", "version": None, "name": None,
                "detail": f"wsl.exe -l -v exited {rc}: {detail}"}
    entries = parse_wsl_list(out)
    v2 = [e for e in entries if e["version"] == 2]
    wanted = getattr(opts, "wsl_distro", None)
    chosen = None
    if wanted:
        for entry in v2:
            if entry["name"].lower() == wanted.lower():
                chosen = entry
                break
        if chosen is None:
            names = ", ".join(f"{e['name']} (v{e['version']})" for e in entries) or "none"
            return {"state": "absent", "version": None, "name": wanted,
                    "detail": f"WSL2 distro {wanted!r} not found (found: {names})"}
    else:
        ubuntu = [e for e in v2 if e["name"].lower().startswith("ubuntu")]
        chosen = ubuntu[0] if ubuntu else (v2[0] if v2 else None)
    if chosen is not None:
        return {"state": "present", "version": 2, "name": chosen["name"], "distro": chosen["name"],
                "detail": f"WSL2 distro {chosen['name']} available"}
    if entries:
        detail = "only WSL1 distros found (" + ", ".join(e["name"] for e in entries) + ")"
        return {"state": "wsl1", "version": 1, "name": entries[0]["name"], "detail": detail}
    return {"state": "absent", "version": None, "name": None,
            "detail": "wsl.exe -l -v listed no installed WSL distributions"}


def probe_wsl2(plat: dict[str, Any], opts: argparse.Namespace) -> dict[str, Any]:
    kind = plat.get("kind")
    if kind == "wsl2":
        distro = plat.get("distro") or "Ubuntu"
        return {"state": "present", "version": 2, "name": plat.get("name") or distro, "distro": distro,
                "detail": f"WSL2 ({distro}); kernel {plat.get('release', '?')}"}
    if kind == "wsl1":
        return {"state": "wsl1", "version": 1, "name": plat.get("name"), "distro": plat.get("distro"),
                "detail": f"WSL kernel does not identify as WSL2 ({plat.get('release', '?')})"}
    if kind == "windows":
        return _probe_wsl_from_windows(opts)
    return {"state": "not_target", "version": None, "name": None,
            "detail": f"not Windows or WSL2 (platform={plat.get('system', '?')})"}


# --------------------------------------------------------------------------- CUDA


def _parse_smi(text: str, rc: Optional[int], err: str, dxg: Optional[bool],
               timeout_error: Optional[str] = None) -> dict[str, Any]:
    if timeout_error is not None:
        return {"state": "unavailable", "gpu": None, "driver": None, "dxg": dxg,
                "detail": f"nvidia-smi probe failed: {timeout_error}"}
    if rc != 0:
        detail = _first_line(err) or _first_line(text) or f"exit {rc}"
        return {"state": "unavailable", "gpu": None, "driver": None, "dxg": dxg,
                "detail": f"nvidia-smi exited {rc}: {detail}"}
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return {"state": "unavailable", "gpu": None, "driver": None, "dxg": dxg,
                "detail": "nvidia-smi returned no GPU rows"}
    parts = [part.strip() for part in lines[0].split(",")]
    gpu = parts[0] or "NVIDIA GPU"
    driver = parts[1] if len(parts) > 1 and parts[1] else "unknown"
    if dxg is not True:
        where = "/dev/dxg is missing" if dxg is False else "/dev/dxg could not be confirmed"
        return {"state": "unavailable", "gpu": gpu, "driver": driver, "dxg": dxg,
                "detail": f"{gpu} answered via nvidia-smi (driver {driver}) but {where} in WSL2"}
    return {"state": "available", "gpu": gpu, "driver": driver, "dxg": True,
            "detail": f"{gpu}, driver {driver}, /dev/dxg present"}


def _probe_cuda_in_wsl2(opts: argparse.Namespace) -> dict[str, Any]:
    timeout = float(getattr(opts, "timeout", 8.0))
    dxg = _exists("/dev/dxg")
    smi = shutil.which("nvidia-smi")
    if not smi:
        for cand in ("/usr/lib/wsl/lib/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"):
            if _exists(cand):
                smi = cand
                break
    if not smi:
        return {"state": "unavailable", "gpu": None, "driver": None, "dxg": dxg,
                "detail": "nvidia-smi not found in PATH or /usr/lib/wsl/lib"}
    rc, out, err, error = _try_run(
        [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"], timeout)
    if error is not None:
        return _parse_smi(out, None, err, dxg, timeout_error=error)
    return _parse_smi(out, rc, err, dxg)


def _probe_cuda_from_windows(opts: argparse.Namespace, wsl2: dict[str, Any]) -> dict[str, Any]:
    timeout = float(getattr(opts, "timeout", 8.0))
    name = wsl2.get("name")
    if wsl2.get("state") != "present" or not name:
        return {"state": "unavailable", "gpu": None, "driver": None, "dxg": None,
                "detail": "WSL2 distro unavailable; CUDA probe needs WSL2 Ubuntu"}
    base = ["wsl.exe", "-d", str(name), "--"]
    query = ["--query-gpu=name,driver_version", "--format=csv,noheader"]
    rc, out, err, error = _try_run(base + ["nvidia-smi"] + query, timeout)
    if error is not None or rc != 0 or not out.strip():
        rc2, out2, err2, error2 = _try_run(base + ["/usr/lib/wsl/lib/nvidia-smi"] + query, timeout)
        if error2 is None and rc2 == 0 and out2.strip():
            rc, out, err, error = rc2, out2, err2, None
        elif error is None and error2 is not None:
            return _parse_smi(out, None, err, None, timeout_error=error2)
    drc, dout, derr, derror = _try_run(base + ["test", "-e", "/dev/dxg"], timeout)
    dxg = True if derror is None and drc == 0 else (False if derror is None else None)
    if error is not None:
        return _parse_smi(out, None, err, dxg, timeout_error=error)
    return _parse_smi(out, rc, err, dxg)


def probe_cuda(plat: dict[str, Any], wsl2: dict[str, Any], opts: argparse.Namespace) -> dict[str, Any]:
    kind = plat.get("kind")
    if kind == "wsl2":
        return _probe_cuda_in_wsl2(opts)
    if kind == "windows":
        return _probe_cuda_from_windows(opts, wsl2)
    if kind == "wsl1":
        return {"state": "unavailable", "gpu": None, "driver": None, "dxg": None,
                "detail": "WSL1 detected; NVIDIA CUDA requires a WSL2 distribution"}
    return {"state": "not_target", "gpu": None, "driver": None, "dxg": None,
            "detail": f"not Windows or WSL2 (platform={plat.get('system', '?')})"}


# --------------------------------------------------------------------------- ffmpeg


def probe_ffmpeg(opts: argparse.Namespace) -> dict[str, Any]:
    exe = shutil.which("ffmpeg")
    if not exe:
        return {"state": "missing", "version": None, "path": None, "libx264": None,
                "detail": "ffmpeg not found in PATH"}
    rc, out, err, error = _try_run([exe, "-version"], float(getattr(opts, "timeout", 8.0)))
    if error is not None or rc != 0:
        detail = error or (_first_line(err) or _first_line(out) or f"exit {rc}")
        return {"state": "missing", "version": None, "path": exe, "libx264": None,
                "detail": f"ffmpeg -version failed: {detail}"}
    first = _first_line(out)
    match = re.search(r"ffmpeg version\s+(\S+)", first)
    version = match.group(1) if match else None
    libx264 = True if "--enable-libx264" in out else (False if "configuration:" in out else None)
    return {"state": "available", "version": version, "path": exe, "libx264": libx264,
            "detail": f"ffmpeg {version or '(version unknown)'} ({exe})"}


# --------------------------------------------------------------------------- CLI


def _ok_help(rc: Optional[int], out: str, error: Optional[str]) -> bool:
    return error is None and rc == 0 and "shutter" in out.lower()


def probe_cli(plat: dict[str, Any], wsl2: dict[str, Any], opts: argparse.Namespace) -> dict[str, Any]:
    timeout = float(getattr(opts, "timeout", 8.0))
    explicit = getattr(opts, "shutter_bin", None) or os.environ.get("SHUTTER_BIN")
    candidates: list[str] = []
    if explicit:
        candidates = [explicit]
    else:
        for name in ("shutter", "shutter.exe"):
            found = shutil.which(name)
            if found:
                candidates.append(found)
        home = Path.home()
        for rel in (".shutter/venv/bin/shutter", ".shutter/venv/Scripts/shutter.exe"):
            path = str(home / rel)
            if _exists(path):
                candidates.append(path)

    last = "shutter not found in PATH"
    for exe in candidates:
        rc, out, err, error = _try_run([exe, "--help"], timeout)
        if _ok_help(rc, out, error):
            return {"state": "available", "path": exe, "help_ok": True, "exit_code": rc,
                    "detail": _first_line(out) or "shutter --help ok"}
        last = error or f"exit {rc}: {_first_line(err) or _first_line(out) or 'no output'}"

    # From a Windows host, the engine CLI commonly lives inside the WSL2 Ubuntu distro.
    if plat.get("kind") == "windows" and wsl2.get("state") == "present" and wsl2.get("name"):
        name = str(wsl2["name"])
        fallbacks = [
            (["wsl.exe", "-d", name, "--", "shutter", "--help"], f"wsl:{name}:shutter"),
            (["wsl.exe", "-d", name, "--", "sh", "-c",
              'exec "$HOME/.shutter/venv/bin/shutter" --help'],
             f"wsl:{name}:~/.shutter/venv/bin/shutter"),
        ]
        for argv, label in fallbacks:
            rc, out, err, error = _try_run(argv, timeout)
            if _ok_help(rc, out, error):
                return {"state": "available", "path": label, "help_ok": True, "exit_code": rc,
                        "detail": _first_line(out) or "shutter --help ok"}
            last = error or f"exit {rc}: {_first_line(err) or _first_line(out) or 'no output'}"

    return {"state": "missing", "path": candidates[0] if candidates else None, "help_ok": False,
            "exit_code": None, "detail": f"shutter --help not found or failed ({last})"}


# --------------------------------------------------------------------------- live gathering


def gather_live(opts: argparse.Namespace) -> dict[str, Any]:
    plat = detect_platform()
    wsl2 = probe_wsl2(plat, opts)
    cuda = probe_cuda(plat, wsl2, opts)
    ffmpeg = probe_ffmpeg(opts)
    cli = probe_cli(plat, wsl2, opts)
    http_obs = probe_http(opts)
    clean_plat = {k: plat.get(k) for k in ("kind", "system", "release", "distro") if plat.get(k) is not None}
    return {"schema": SCHEMA, "profile": "live", "platform": clean_plat, "wsl2": wsl2, "cuda": cuda,
            "ffmpeg": ffmpeg, "cli": cli, "http": http_obs}


# --------------------------------------------------------------------------- static fixture


def _copy(obj: Any) -> Any:
    return copy.deepcopy(obj)


def validate_observations(obs: Any) -> None:
    if not isinstance(obs, dict):
        raise FixtureError("fixture must be a JSON object")
    if obs.get("schema") != SCHEMA:
        raise FixtureError(f"fixture schema must be {SCHEMA}, got {obs.get('schema')!r}")
    for key in ("platform", "wsl2", "cuda", "ffmpeg", "cli", "http"):
        if not isinstance(obs.get(key), dict):
            raise FixtureError(f"fixture is missing object {key!r}")
    kind = obs["platform"].get("kind")
    if kind not in ("windows", "wsl2", "wsl1", "other"):
        raise FixtureError(f"fixture platform.kind must be windows, wsl2, wsl1 or other; got {kind!r}")


def load_fixture(path: Optional[str]) -> dict[str, Any]:
    if path is None:
        obs = _copy(REFERENCE_FIXTURE)
    else:
        try:
            raw = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise FixtureError(f"cannot read fixture {path!r}: {exc}") from None
        try:
            obs = json.loads(raw)
        except ValueError as exc:
            raise FixtureError(f"fixture {path!r} is not valid JSON: {exc}") from None
    validate_observations(obs)
    return obs


# --------------------------------------------------------------------------- evaluation


def evaluate(obs: dict[str, Any], model_id: str = DEFAULT_MODEL_ID, require_model: bool = False) -> dict[str, Any]:
    """Turn observations into PASS/SKIP/FAIL checks. Pure function: no probes, no I/O."""
    plat = obs.get("platform") or {}
    kind = plat.get("kind") or "other"
    target = kind in ("windows", "wsl2", "wsl1")
    checks: list[dict[str, Any]] = []

    def add(cid: str, status: str, detail: str, hint: Optional[str] = None) -> None:
        row: dict[str, Any] = {"id": cid, "status": status, "detail": detail}
        if hint:
            row["hint"] = hint
        checks.append(row)

    # WSL2 ---------------------------------------------------------------------------------
    wsl = obs.get("wsl2") or {}
    if not target:
        add("env.wsl2", SKIP, "not Windows or WSL2; WSL2 probe not applicable on this host")
    elif wsl.get("state") == "present" and int(wsl.get("version") or 0) == 2:
        label = wsl.get("distro") or wsl.get("name") or plat.get("distro") or "Ubuntu"
        prefix = "available from Windows: " if kind == "windows" else "ready: "
        add("env.wsl2", PASS, f"WSL2 {prefix}{label}")
    elif wsl.get("state") == "wsl1" or kind == "wsl1":
        add("env.wsl2", FAIL, wsl.get("detail") or "WSL1 detected; NVIDIA CUDA needs WSL2",
            "Convert the distro to WSL2 in an elevated Windows PowerShell: "
            "`wsl --set-version Ubuntu 2` then `wsl --set-default-version 2`; reboot if asked and confirm "
            "`wsl -l -v` shows VERSION 2.")
    else:
        add("env.wsl2", FAIL, wsl.get("detail") or "no WSL2 Ubuntu distribution found",
            "On Windows 11 enable WSL2 and Ubuntu in an elevated PowerShell: `wsl --install -d Ubuntu-24.04` "
            "(or `wsl --install`), reboot, then `wsl -l -v` must show Ubuntu with VERSION 2.")

    # CUDA ---------------------------------------------------------------------------------
    cuda = obs.get("cuda") or {}
    if not target:
        add("env.cuda", SKIP, "not Windows or WSL2; NVIDIA CUDA probe not applicable (macOS MLX path unaffected)")
    elif cuda.get("state") == "available" and cuda.get("dxg") is not False:
        add("env.cuda", PASS, cuda.get("detail") or "CUDA available in WSL2")
    elif cuda.get("state") == "available":
        add("env.cuda", FAIL,
            f"{cuda.get('gpu') or 'GPU'} answered via nvidia-smi, but /dev/dxg is missing in WSL2",
            "Run `wsl --update`, reboot Windows, and use a WSL-capable Windows NVIDIA driver. "
            "Do not install a Linux display driver inside WSL. Confirm `ls -l /dev/dxg` inside Ubuntu.")
    else:
        add("env.cuda", FAIL, cuda.get("detail") or "NVIDIA CUDA not available in WSL2",
            "Inside WSL2 Ubuntu confirm `nvidia-smi` works and `ls -l /dev/dxg` exists. Install/update the "
            "Windows NVIDIA driver with WSL support, run `wsl --update`, and never install a Linux display "
            "driver inside WSL.")

    # ffmpeg -------------------------------------------------------------------------------
    ffm = obs.get("ffmpeg") or {}
    if ffm.get("state") == "available":
        detail = f"ffmpeg {ffm.get('version') or '(version unknown)'} ({ffm.get('path') or 'ffmpeg'})"
        if ffm.get("libx264") is not None:
            detail += f", libx264={'yes' if ffm.get('libx264') else 'no'}"
        add("env.ffmpeg", PASS, detail)
    else:
        hint = "In WSL2 Ubuntu run `sudo apt-get update && sudo apt-get install -y ffmpeg`, then verify "
        if not target:
            hint = "Install ffmpeg for this host (macOS: `brew install ffmpeg`) and verify "
        add("env.ffmpeg", FAIL, ffm.get("detail") or "ffmpeg not found",
            hint + "`ffmpeg -version`. If ffmpeg only exists in another environment, run the smoke test there.")

    # CLI ----------------------------------------------------------------------------------
    cli = obs.get("cli") or {}
    if cli.get("state") == "available" and cli.get("help_ok", True) is True:
        add("cli.help", PASS, f"shutter --help ok ({cli.get('path') or 'shutter'})")
    else:
        add("cli.help", FAIL, cli.get("detail") or "shutter --help did not succeed",
            "Install/start the Shuttrr engine for Windows 11 + WSL2 Ubuntu, then run inside WSL2 Ubuntu or "
            "pass `--shutter-bin <path>` (or set SHUTTER_BIN). `shutter --help` must exit 0.")

    # HTTP readiness -----------------------------------------------------------------------
    http_obs = obs.get("http") or {}
    url = http_obs.get("url") or DEFAULT_URL
    health = http_obs.get("health") or {}
    if health.get("ok") is True:
        detail = f"GET {url}/v1/health returned ok:true"
        if health.get("version"):
            detail += f" (version {health['version']})"
        add("http.health", PASS, detail)
    else:
        add("http.health", FAIL, health.get("error") or "GET /v1/health did not return ok:true",
            f"Start the Shuttrr engine in WSL2 Ubuntu (or via the Windows launcher) so {url}/v1/health "
            "answers ok:true. Check --url / SHUTTER_URL and whether another process owns the port.")

    models = http_obs.get("models") or {}
    if models.get("ok") is True and isinstance(models.get("rows"), list):
        add("http.models", PASS, f"GET {url}/v1/models returned {len(models['rows'])} model(s)")
    else:
        add("http.models", FAIL, models.get("error") or "GET /v1/models did not return a model list",
            f"The engine is not serving models yet; wait for it to finish starting and check "
            f"{url}/v1/models. Do not load a model or start a job while the engine is still starting.")

    # Optional configured model (never loaded) ---------------------------------------------
    mid_check = f"model.{model_id}"
    if not (models.get("ok") is True and isinstance(models.get("rows"), list)):
        add(mid_check, SKIP, "GET /v1/models unavailable; configured model not checked")
    else:
        row = next((r for r in models["rows"] if isinstance(r, dict) and r.get("id") == model_id), None)
        if row is None:
            if require_model:
                add(mid_check, FAIL, f"{model_id} is not listed in GET /v1/models",
                    f"Configure {model_id} in the engine's config.json (and restart the engine), or pass "
                    "`--model-id <configured-id>`. The smoke test never downloads or loads a model.")
            else:
                add(mid_check, SKIP, f"{model_id} is not configured (optional); pass --require-model to enforce")
        elif row.get("error"):
            add(mid_check, FAIL, f"{model_id} is listed but has an adapter error: {row['error']}",
                f"Check that the CUDA adapter for {model_id} is installed and importable in the WSL2 "
                "engine environment, then restart the engine. The smoke test does not load the model.")
        else:
            add(mid_check, PASS,
                f"{model_id} is listed (state={row.get('state') or 'unknown'}); smoke never loads it")

    failed = [c for c in checks if c["status"] == FAIL]
    passed = sum(1 for c in checks if c["status"] == PASS)
    skipped = sum(1 for c in checks if c["status"] == SKIP)
    exit_code = _exit_code_for(failed[0]["id"]) if failed else EXIT_OK
    return {"schema": SCHEMA, "profile": obs.get("profile"), "target": target, "checks": checks,
            "summary": {"status": FAIL if failed else PASS, "passed": passed, "skipped": skipped,
                        "failed": len(failed), "exit_code": exit_code}}


def _exit_code_for(check_id: str) -> int:
    if check_id == "env.wsl2":
        return EXIT_WSL
    if check_id == "env.cuda":
        return EXIT_CUDA
    if check_id == "env.ffmpeg":
        return EXIT_FFMPEG
    if check_id.startswith("model."):
        return EXIT_MODEL
    return EXIT_ENGINE


# --------------------------------------------------------------------------- rendering


def render_text(report: dict[str, Any]) -> str:
    checks = report.get("checks") or []
    width = max([len(c["id"]) for c in checks] + [8])
    lines = [f"avatar-wsl smoke  mode={report.get('mode', '?')}  profile={report.get('profile') or '-'}"]
    for check in checks:
        status = check["status"]
        lines.append(f"{status:<4}  {check['id']:<{width}}  {check['detail']}")
        hint = check.get("hint")
        if hint:
            wrapped = textwrap.wrap(f"hint: {hint}", width=96) or ["hint:"]
            for idx, text in enumerate(wrapped):
                prefix = "      " + " " * width + "  " if idx == 0 else " " * (6 + width + 2 + 6)
                lines.append(prefix + text)
    summary = report["summary"]
    lines.append(f"summary: {summary['status']}  passed={summary['passed']} skipped={summary['skipped']} "
                 f"failed={summary['failed']}  mode={report.get('mode', '?')}  exit={summary['exit_code']}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    epilog = (
        "Exit codes: 0 PASS, 2 usage/fixture error, 10 WSL2 missing/WSL1, 11 CUDA missing, "
        "12 ffmpeg missing, 13 CLI/HTTP not ready, 14 required model missing or adapter error.\n"
        "Safety: GET-only HTTP, read-only probes; no downloads, loads, inference or cancel/kill.\n"
        "The manual one-beat acceptance test is documented in docs/AVATAR-WSL-SMOKE.md and requires\n"
        "separate owner authorization; this script does not submit it."
    )
    parser = argparse.ArgumentParser(
        prog="avatar_wsl_smoke.py",
        description="No-generation smoke test for Shuttrr Avatar on Windows 11 + WSL2 Ubuntu + NVIDIA CUDA.",
        epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("auto", "live", "static", "local"), default="auto",
                        help="live probes this machine; static/local evaluates a fixture offline (CI/Mac); "
                             "auto picks static when --fixture is given, else live (default: auto)")
    parser.add_argument("--fixture", metavar="PATH",
                        help="observation JSON for --mode static (default: built-in Windows reference)")
    parser.add_argument("--url", default=None,
                        help=f"engine base URL (default: SHUTTER_URL or {DEFAULT_URL})")
    parser.add_argument("--api-key", default=None,
                        help="engine API key for non-loopback URLs (default: SHUTTER_API_KEY)")
    parser.add_argument("--shutter-bin", default=None,
                        help="path to the shutter CLI (default: SHUTTER_BIN, PATH, ~/.shutter/venv)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help=f"configured CUDA avatar model id to look for (default: {DEFAULT_MODEL_ID})")
    parser.add_argument("--require-model", action="store_true",
                        help="make an absent model id a failure (exit 14) instead of SKIP")
    parser.add_argument("--wsl-distro", default=None,
                        help="WSL distro name to probe from a Windows host (default: any Ubuntu WSL2 distro)")
    parser.add_argument("--timeout", type=float, default=8.0,
                        help="seconds per probe command or HTTP request (default: 8)")
    parser.add_argument("--json", action="store_true", help="print one JSON report instead of text")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
        sys.stderr.reconfigure(errors="replace")
    except Exception:
        pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (args.timeout > 0):
        parser.error("--timeout must be a positive number")
    if not (args.model_id or "").strip():
        parser.error("--model-id must not be empty")
    mode = "static" if args.mode == "local" else args.mode
    if mode == "auto":
        mode = "static" if args.fixture else "live"
    if mode == "live" and args.fixture:
        parser.error("--fixture is only valid with --mode static (or --mode auto without --mode live)")

    if mode == "static":
        try:
            obs = load_fixture(args.fixture)
        except FixtureError as exc:
            print(f"avatar_wsl_smoke: {exc}", file=sys.stderr)
            return EXIT_USAGE
    else:
        obs = gather_live(args)

    report = evaluate(obs, model_id=args.model_id.strip(), require_model=args.require_model)
    report["mode"] = mode
    report["observations"] = obs
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render_text(report))
    return int(report["summary"]["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
