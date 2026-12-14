"""Same-user registry of the Shuttrr servers running on this Mac (0.4.5).

Every `shutter serve` writes its own entry -- host, port, SHUTTER_HOME, pid, version,
started_at, last_seen -- into one JSON file that belongs to the *user*, not to a
SHUTTER_HOME. So a server with an isolated home (agents do this: a second home on another
port so their renders never mix with the studio's) is still discoverable, and any local
server can show the progress of jobs that run on the others (shutter/server/peers.py).

An entry is stale, and dropped, when its process is gone (pid check) or when nobody has
refreshed its last_seen within STALE_AFTER_S. The file is small and written with
os.replace, so concurrent servers on the same account cannot corrupt it.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

__all__ = ["registry_path", "public_host", "register", "unregister", "entries", "live_servers",
           "STALE_AFTER_S"]

#: an entry older than this without a refresh counts as stale (its jobs stop being shown)
STALE_AFTER_S = 60.0


def registry_path() -> Path:
    """One file per user, independent of SHUTTER_HOME (an isolated home is the point)."""
    home = Path(os.path.expanduser("~"))
    if sys.platform == "darwin":
        d = home / "Library" / "Application Support" / "Shuttrr"
    else:
        d = home / ".shuttrr"
    return d / "servers.json"


def public_host(host: str) -> str:
    """The address another local server can actually connect to (a wildcard bind is not one)."""
    return "127.0.0.1" if host in ("", "0.0.0.0", "::", "localhost", "[::]") else host


def _key(host: str, port: int) -> str:
    return f"{public_host(host)}:{int(port)}"


def _pid_alive(pid: Any) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True          # another user's process: it exists
    except OSError:
        return False
    return True


def _read(path: Path) -> dict[str, dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def _prune(data: dict[str, Any], now: float) -> dict[str, Any]:
    """Drop entries whose server is gone (dead pid, or nothing refreshed it in a while)."""
    out = {}
    for key, e in data.items():
        if not isinstance(e, dict):
            continue
        if _pid_alive(e.get("pid")) and now - float(e.get("last_seen") or 0) <= STALE_AFTER_S:
            out[key] = e
    return out


def register(config: Any, host: str, port: int, *, version: Optional[str] = None,
             path: Optional[Path] = None, now: Optional[float] = None) -> str:
    """Add or refresh this server's entry. Returns the key to give unregister."""
    path = Path(path) if path is not None else registry_path()
    now = time.time() if now is None else now
    host = public_host(host)
    key = _key(host, port)
    data = _prune(_read(path), now)
    prev = data.get(key) or {}
    same_process = prev.get("pid") == os.getpid() and _pid_alive(prev.get("pid"))
    data[key] = {
        "host": host, "port": int(port), "home": str(getattr(config, "home", "") or ""),
        "pid": os.getpid(), "version": version or prev.get("version"),
        "started_at": prev.get("started_at") if same_process else now, "last_seen": now,
    }
    _write(path, data)
    return key


def unregister(key: str, *, path: Optional[Path] = None, now: Optional[float] = None) -> bool:
    """Remove this server's entry (only its own: the key must be ours)."""
    path = Path(path) if path is not None else registry_path()
    now = time.time() if now is None else now
    data = _prune(_read(path), now)
    entry = data.get(key)
    if entry is not None and entry.get("pid") != os.getpid():
        return False        # a new server took the same host:port: its entry is not ours to delete
    if key not in data:
        return False
    del data[key]
    _write(path, data)
    return True


def entries(path: Optional[Path] = None, *, now: Optional[float] = None) -> dict[str, dict[str, Any]]:
    """Every entry as stored (stale ones included)."""
    path = Path(path) if path is not None else registry_path()
    return _read(path)


def live_servers(own_host: Optional[str] = None, own_port: Optional[int] = None, *,
                 path: Optional[Path] = None, now: Optional[float] = None) -> list[dict[str, Any]]:
    """The other Shuttrr servers on this Mac that are alive, oldest first. `own_host`/`own_port`
    (this server's own bind) are left out so a server never fetches its own jobs as a peer."""
    path = Path(path) if path is not None else registry_path()
    now = time.time() if now is None else now
    own_key = _key(own_host, own_port) if own_port is not None else None
    data = _prune(_read(path), now)
    out = [dict(e, key=k) for k, e in data.items() if k != own_key and _pid_alive(e.get("pid"))]
    out.sort(key=lambda e: (float(e.get("started_at") or 0), e.get("key") or ""))
    return out
