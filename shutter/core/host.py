"""Portable host helpers: platform names, WSL mount checks, CUDA probing, atomic writes and
filesystem capability probes.

Everything here is stdlib only and safe to import on macOS, Linux and WSL2. The macOS
specific code paths stay in their own modules; this module only answers host questions the
rest of the core needs before it can say "this Mac" or "this machine".
"""

from __future__ import annotations

import errno
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, NamedTuple, Optional, Sequence, Union

__all__ = [
    "is_wsl", "platform_name", "machine_possessive", "protect_prefix",
    "Mount", "parse_mounts", "read_mounts", "find_mount", "is_windows_mount",
    "parse_nvidia_smi", "cuda_info",
    "atomic_write_bytes", "atomic_write_text",
    "LockUnsupportedError", "is_lock_unsupported", "lock_unsupported_message",
    "check_lock_support", "check_atomic_replace",
]

try:  # fcntl is POSIX only (macOS and Linux/WSL2).
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


# --------------------------------------------------------------------------------------
# Platform name
# --------------------------------------------------------------------------------------


def is_wsl(environ: Optional[Mapping[str, str]] = None,
           release_path: str = "/proc/sys/kernel/osrelease") -> bool:
    """True when running under WSL (WSL1 or WSL2).

    Environment variables are checked first (they are set for login shells and daemons),
    then the kernel release string carries "microsoft" / "WSL".
    """
    if sys.platform != "linux":
        return False
    env = os.environ if environ is None else environ
    if env.get("WSL_DISTRO_NAME") or env.get("WSL_INTEROP"):
        return True
    try:
        with open(release_path, "r", encoding="utf-8", errors="replace") as f:
            release = f.read().lower()
    except OSError:
        release = ""
    return "microsoft" in release or "wsl" in release


def platform_name() -> str:
    """Human platform name used in messages: "macOS", "WSL2" or "Linux"."""
    if sys.platform == "darwin":
        return "macOS"
    if is_wsl():
        return "WSL2"
    if sys.platform.startswith("linux"):
        return "Linux"
    return platform.system() or "Linux"


def machine_possessive() -> str:
    """Possessive used in user-facing memory messages."""
    return "this Mac's" if sys.platform == "darwin" else "this machine's"


def protect_prefix() -> str:
    """Prefix of messages for a run stopped by the memory watchdog."""
    if sys.platform == "darwin":
        return "Stopped to protect your Mac: "
    return f"Stopped to protect your {platform_name()} machine: "


# --------------------------------------------------------------------------------------
# Mounts and Windows-mounted WSL paths
# --------------------------------------------------------------------------------------


class Mount(NamedTuple):
    source: str
    target: str
    fstype: str
    options: str = ""


_OCTAL_ESCAPE_RE = re.compile(r"\\([0-7]{3})")
_WINDOWS_MOUNT_PATH_RE = re.compile(r"^/mnt/[A-Za-z](?:/|$)")


def _decode_mount_field(value: str) -> str:
    """Decode /proc/mounts octal escapes such as \\040 (space) and \\011 (tab)."""
    return _OCTAL_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 8)), value)


def parse_mounts(text: str) -> list[Mount]:
    """Parse /proc/mounts text into mount entries, decoding octal escapes."""
    out: list[Mount] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        source, target, fstype = (_decode_mount_field(p) for p in parts[:3])
        options = _decode_mount_field(parts[3]) if len(parts) > 3 else ""
        out.append(Mount(source, target, fstype, options))
    return out


def read_mounts(path: str = "/proc/mounts",
                reader: Optional[Callable[[str], str]] = None) -> list[Mount]:
    """Read the mount table (an injectable reader makes this testable away from Linux)."""
    try:
        if reader is not None:
            text = reader(path)
        else:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
    except OSError:
        return []
    return parse_mounts(text)


def _normalize_path(path: Union[str, os.PathLike[str]]) -> str:
    return os.path.normpath(os.path.abspath(os.path.expanduser(os.fspath(path))))


def find_mount(path: Union[str, os.PathLike[str]],
               mounts: Optional[Sequence[Mount]] = None) -> Optional[Mount]:
    """The mount entry covering `path`: the longest matching target prefix."""
    entries = list(read_mounts() if mounts is None else mounts)
    p = _normalize_path(path)
    best: Optional[Mount] = None
    best_len = -1
    for entry in entries:
        source, target, fstype = entry[0], _decode_mount_field(entry[1]), entry[2]
        options = _decode_mount_field(entry[3]) if len(entry) > 3 else ""
        t = os.path.normpath(target)
        if not t.startswith("/"):
            continue
        matches = (p == t) or (t == "/") or p.startswith(t.rstrip("/") + "/")
        if matches and len(t) > best_len:
            best = Mount(source, t, fstype, options)
            best_len = len(t)
    return best


def _is_windows_target(target: str) -> bool:
    if target == "/mnt/wsl" or target.startswith("/mnt/wsl/"):
        return False
    return bool(_WINDOWS_MOUNT_PATH_RE.match(target))


def is_windows_mount(path: Union[str, os.PathLike[str]],
                     mounts: Optional[Sequence[Mount]] = None) -> bool:
    """True when `path` lives on a Windows-mounted drive inside WSL.

    WSL exposes Windows drives under /mnt/<single letter> (usually with fstype drvfs or
    9p); /mnt/wsl is WSL's own filesystem and never counts. Locking and atomic replaces on
    drvfs are unreliable, so Shuttrr warns when its data would live there.
    """
    entry = find_mount(path, mounts)
    if entry is not None:
        target = os.path.normpath(entry.target)
        if target == "/mnt/wsl" or target.startswith("/mnt/wsl/"):
            return False
        if _is_windows_target(target):
            return True
        if (entry.fstype or "").lower() in ("drvfs", "drmfs"):
            return True
        if re.match(r"^[A-Za-z]:[\\/]", entry.source or ""):
            return True
        return False
    # No mount table (e.g. diagnostics on a non-Linux host): fall back to the path shape.
    return _is_windows_target(_normalize_path(path))


# --------------------------------------------------------------------------------------
# CUDA probing (separate from host RAM)
# --------------------------------------------------------------------------------------

NVIDIA_SMI_QUERY = "index,name,memory.total,memory.free,driver_version"
_WSL_NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
_NVIDIA_SMI_FALLBACKS = (_WSL_NVIDIA_SMI, "/usr/bin/nvidia-smi")


def parse_nvidia_smi(text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version
    --format=csv,noheader,nounits` output into GPU records with VRAM in bytes.

    Lines that do not have five fields are skipped (driver errors sometimes print prose on
    stdout instead of failing).
    """
    out: list[dict[str, Any]] = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        nums = []
        for raw in (parts[2], parts[3]):
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)", raw)
            if not m:
                nums = []
                break
            nums.append(float(m.group(1)))
        if len(nums) != 2:
            continue
        out.append({
            "index": index,
            "name": parts[1],
            "vram_total_bytes": int(nums[0] * 1024**2),
            "vram_free_bytes": int(nums[1] * 1024**2),
            "driver": parts[4],
        })
    return out


def _nvidia_smi_candidates(which: Optional[Callable[[str], Optional[str]]] = None,
                           runner_injected: bool = False) -> list[str]:
    candidates: list[str] = []
    env = os.environ.get("SHUTTER_NVIDIA_SMI")
    if env:
        candidates.append(os.path.expanduser(env))
    finder = which or shutil.which
    try:
        found = finder("nvidia-smi")
    except Exception:
        found = None
    if found and found not in candidates:
        candidates.append(found)
    for p in _NVIDIA_SMI_FALLBACKS:
        if p in candidates:
            continue
        if runner_injected or (os.path.isfile(p) and os.access(p, os.X_OK)):
            candidates.append(p)
    return candidates


def cuda_info(runner: Optional[Callable[[Sequence[str]], str]] = None,
              executable: Optional[str] = None,
              which: Optional[Callable[[str], Optional[str]]] = None) -> dict[str, Any]:
    """Probe the CUDA GPU with nvidia-smi, falling back to WSL's /usr/lib/wsl/lib path.

    The returned VRAM figures are device memory reported by nvidia-smi, never host RAM.
    On failure returns {"available": False, "reason": ..., "devices": []}.
    """
    if executable:
        candidates = [os.path.expanduser(executable)]
    else:
        candidates = _nvidia_smi_candidates(which=which, runner_injected=runner is not None)

    def default_runner(cmd: Sequence[str]) -> str:
        return subprocess.run(list(cmd), capture_output=True, text=True, timeout=5,
                              check=True).stdout

    run = runner or default_runner
    last_error: Optional[str] = None
    queried = False
    for tool in candidates:
        queried = True
        cmd = [tool, f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"]
        try:
            text = run(cmd)
        except (OSError, subprocess.SubprocessError) as e:
            last_error = str(e)
            continue
        devices = parse_nvidia_smi(text)
        if devices:
            first = devices[0]
            return {
                "available": True,
                "tool": tool,
                "name": first["name"],
                "driver": first["driver"],
                "vram_total_bytes": first["vram_total_bytes"],
                "vram_free_bytes": first["vram_free_bytes"],
                "devices": devices,
            }
        if (text or "").strip():
            last_error = "unrecognized nvidia-smi output"
    if not queried:
        reason = ("nvidia-smi was not found; install an NVIDIA driver with CUDA support "
                  f"(on WSL2 it is at {_WSL_NVIDIA_SMI})")
    elif last_error:
        reason = f"nvidia-smi could not be used: {last_error}"
    else:
        reason = "nvidia-smi reported no CUDA GPU"
    return {"available": False, "reason": reason, "devices": []}


# --------------------------------------------------------------------------------------
# Atomic writes
# --------------------------------------------------------------------------------------

_TRANSIENT_REPLACE_ERRNOS = frozenset(
    getattr(errno, name) for name in ("EACCES", "EPERM", "EBUSY") if hasattr(errno, name)
)


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: Union[str, os.PathLike[str]], data: bytes, *,
                       retries: int = 5, retry_delay_s: float = 0.05,
                       sleep: Optional[Callable[[float], None]] = None) -> None:
    """Write bytes atomically: unique temp file in the same directory, fsync, replace.

    os.replace is retried a bounded number of times for transient EACCES/EPERM/EBUSY
    (Windows-mounted WSL filesystems and scanners). There is never a non-atomic fallback;
    on failure the temp file is removed and the error is raised.
    """
    path = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(parent, exist_ok=True)
    existing_mode: Optional[int] = None
    try:
        existing_mode = stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        existing_mode = None

    fd: Optional[int] = None
    tmp: Optional[str] = None
    sleeper = sleep or time.sleep
    try:
        fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=parent)
        f = os.fdopen(fd, "wb")
        fd = None
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if existing_mode is not None:
            try:
                os.chmod(tmp, existing_mode)
            except OSError:
                pass
        attempts = max(1, int(retries))
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
            except OSError as e:
                if e.errno not in _TRANSIENT_REPLACE_ERRNOS or attempt + 1 >= attempts:
                    raise
                sleeper(retry_delay_s)
            else:
                tmp = None
                break
        _fsync_dir(parent)
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def atomic_write_text(path: Union[str, os.PathLike[str]], text: str, encoding: str = "utf-8",
                      **kwargs: Any) -> None:
    """`atomic_write_bytes` for text (UTF-8 by default)."""
    atomic_write_bytes(path, text.encode(encoding), **kwargs)


# --------------------------------------------------------------------------------------
# Lock and atomic-replace capability probes
# --------------------------------------------------------------------------------------

_LOCK_UNSUPPORTED_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ("ENOTSUP", "EOPNOTSUPP", "EINVAL", "ENOSYS", "ENOLCK")
    if hasattr(errno, name)
)


class LockUnsupportedError(OSError):
    """The filesystem does not support fcntl.flock (common on WSL Windows mounts)."""


def is_lock_unsupported(err: Union[BaseException, int]) -> bool:
    """True for flock errors meaning the filesystem does not implement locking."""
    if isinstance(err, OSError):
        code = err.errno
    elif isinstance(err, int):
        code = err
    else:
        code = getattr(err, "errno", None)
    return code in _LOCK_UNSUPPORTED_ERRNOS


def lock_unsupported_message(path: Union[str, os.PathLike[str]]) -> str:
    return (
        f"Cannot lock {os.fspath(path)}: this filesystem does not support fcntl.flock file locking. "
        "On WSL2, keep SHUTTER_HOME, the GPU lock path and output folders on the Linux filesystem "
        "(for example ~/.shutter), not on a Windows-mounted drive such as /mnt/c (drvfs)."
    )


def check_lock_support(path: Union[str, os.PathLike[str]]) -> tuple[bool, str]:
    """Probe flock in the directory that would hold `path` without touching `path` itself."""
    if fcntl is None:  # pragma: no cover
        return False, "fcntl.flock is not available on this platform"
    raw = os.fspath(path)
    target = os.path.expanduser(raw)
    parent = os.path.dirname(os.path.abspath(target)) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as e:
        return False, f"cannot create {parent} for the lock at {raw}: {e}"
    probe = os.path.join(parent, f".shutter-lockcheck-{os.getpid()}-{time.time_ns()}")
    try:
        fd = os.open(probe, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as e:
        return False, f"cannot create a lock probe next to {raw}: {e}"
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except LockUnsupportedError as e:
            return False, str(e)
        except OSError as e:
            if is_lock_unsupported(e):
                return False, lock_unsupported_message(raw)
            return False, f"flock failed at {raw}: {e}"
        return True, f"flock works at {parent}"
    finally:
        try:
            os.close(fd)
        finally:
            try:
                os.unlink(probe)
            except OSError:
                pass


def check_atomic_replace(path: Union[str, os.PathLike[str]]) -> tuple[bool, str]:
    """Probe temp-file + os.replace in the directory that would hold `path`."""
    raw = os.fspath(path)
    target = os.path.expanduser(raw)
    parent = os.path.dirname(os.path.abspath(target)) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as e:
        return False, f"cannot create {parent} for atomic writes: {e}"
    token = f"{os.getpid()}-{time.time_ns()}"
    src = os.path.join(parent, f".shutter-atomic-src-{token}.tmp")
    dst = os.path.join(parent, f".shutter-atomic-dst-{token}.tmp")
    try:
        try:
            with open(src, "xb") as f:
                f.write(b"ok")
                f.flush()
                os.fsync(f.fileno())
            os.replace(src, dst)
        except OSError as e:
            return False, (
                f"atomic replace failed next to {raw}: {e}. On WSL2 keep files on the Linux "
                "filesystem, not on a Windows-mounted drive such as /mnt/c (drvfs)"
            )
        return True, f"atomic replace works at {parent}"
    finally:
        for p in (src, dst):
            try:
                os.unlink(p)
            except OSError:
                pass
