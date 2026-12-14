"""Parent-side bridge to the Ideogram worker process.

Shuttrr's own venv has no torch, and the Ideogram stack wants ~35 GB of weights
plus a PyTorch MPS allocator. Running it in a child process of a separate venv:

* keeps the engine importable on a Mac without torch,
* lets the OS reclaim every allocation when the request ends,
* turns a decoder OOM into a failed child instead of a dead daemon,
* makes `HF_HUB_OFFLINE=1` and the MPS scheduler patch apply only to this model.

The worker speaks one JSON object per stdout line (see worker.py). stderr is
kept only for the failure message; it never reaches the engine log untouched.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

from shutter.core.memory import MemorySample, default_probe
from shutter.types import GB, MemoryRefused

WORKER = Path(__file__).with_name("worker.py")
DEFAULT_TIMEOUT_S = 2 * 60 * 60
#: extra room for tokenizer files, imports and the Python process itself
PREFLIGHT_OVERHEAD = int(1.0 * GB)


class BridgeError(RuntimeError):
    """The worker could not run or returned no result."""


class WorkerOutOfMemory(BridgeError):
    """The child reported an MPS allocation failure (or died in a way that looks like one)."""

    def __init__(self, message: str, detail: str = "", hint: str = ""):
        super().__init__(message)
        self.detail = detail
        self.hint = hint


def _truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def find_python(options: Optional[dict[str, Any]] = None) -> str:
    """The interpreter of the venv that has torch, from options/env or the known path."""
    options = options or {}
    explicit = str(options.get("python") or os.environ.get("SHUTTER_IDEOGRAM_PYTHON") or "").strip()
    if explicit:
        # An explicitly configured path is a promise: fail on it instead of quietly
        # running a different venv that may have a different torch.
        path = Path(explicit).expanduser()
        if not (path.is_file() and os.access(path, os.X_OK)):
            raise BridgeError(
                f"The configured Ideogram Python is not executable: {explicit}. "
                "Point the model's `python` option (or SHUTTER_IDEOGRAM_PYTHON) at the "
                "venv that has torch, e.g. ~/Models/ideogram4-venv/bin/python."
            )
        return str(path)
    candidates = [
        str(Path.home() / "Models" / "ideogram4-venv" / "bin" / "python"),
        str(Path.home() / ".shutter" / "venvs" / "ideogram4" / "bin" / "python"),
        str(Path.home() / ".shutter" / "venv-ideogram4" / "bin" / "python"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    raise BridgeError(
        "No Ideogram Python environment found. Set the model's `python` option (or "
        "SHUTTER_IDEOGRAM_PYTHON) to a venv with torch, for example "
        "~/.shutter/venvs/ideogram4/bin/python. Expected torch 2.15+ with MPS."
    )


def weights_bytes(model_dir: Path) -> int:
    """Size of the three towers on disk; DEFAULT_WEIGHTS_BYTES when none are mounted."""
    from shutter.families.ideogram.protocol import DEFAULT_WEIGHTS_BYTES, DEFAULT_PARTS

    total = 0
    seen = False
    for sub in ("transformer", "text_encoder", "vae"):
        for path in sorted((Path(model_dir) / sub).glob("*.safetensors")):
            try:
                total += path.stat().st_size
                seen = True
            except OSError:
                pass
    if not seen:
        return DEFAULT_WEIGHTS_BYTES
    tokenizer = Path(model_dir) / "tokenizer"
    if tokenizer.is_dir():
        total += sum(p.stat().st_size for p in tokenizer.glob("*") if p.is_file())
    else:
        total += DEFAULT_PARTS["tokenizer"]
    return int(total)


def missing_files(model_dir: Path) -> list[str]:
    model_dir = Path(model_dir)
    missing = []
    for sub in ("transformer", "text_encoder", "vae", "tokenizer"):
        if not (model_dir / sub).is_dir():
            missing.append(f"{sub}/")
    if not any((model_dir / "transformer").glob("*.safetensors")):
        missing.append("transformer/*.safetensors")
    if not any((model_dir / "text_encoder").glob("*.safetensors")):
        missing.append("text_encoder/*.safetensors")
    if not any((model_dir / "vae").glob("*.safetensors")):
        missing.append("vae/*.safetensors")
    if not (model_dir / "tokenizer" / "tokenizer.json").is_file():
        missing.append("tokenizer/tokenizer.json")
    return missing


def preflight(required_bytes: int, *, sample: Optional[MemorySample] = None,
              allow_low_memory: bool = False, what: str = "Ideogram 4.6") -> dict[str, Any]:
    """Refuse to start when vm_stat says the Mac cannot hold this request.

    `memory_pressure` alone is not enough: it can read "normal" while only a few
    GB are actually available, because macOS will happily compress and swap.
    The decision here uses Shuttrr's vm_stat-derived `available` (free + inactive
    + purgeable + speculative + reclaimable file pages) and refuses outright on
    critical pressure. The swap figure is reported for diagnosis; historical swap
    use on its own is not a reason to refuse, because macOS does not give it back
    promptly after another render finishes.
    """
    sample = sample or default_probe().sample()
    available = int(sample.available)
    required = int(required_bytes) + PREFLIGHT_OVERHEAD
    short = max(0, required - available)
    problems: list[str] = []
    if short > 0:
        problems.append(
            f"only {available / GB:.1f} GB is available but this {what} request needs about "
            f"{required / GB:.1f} GB (short by {short / GB:.1f} GB)"
        )
    if sample.pressure == "critical":
        problems.append("macOS reports critical memory pressure")
    note = (f"available {available / GB:.1f} GB, request {required / GB:.1f} GB, "
            f"swap {sample.swap_used / GB:.1f} GB, pressure {sample.pressure}")
    info = {"ok": not problems or allow_low_memory, "available_bytes": available,
            "required_bytes": required, "short_by_bytes": short,
            "swap_used_bytes": int(sample.swap_used), "pressure": sample.pressure,
            "note": note, "overridden": bool(problems and allow_low_memory)}
    if problems and not allow_low_memory:
        raise MemoryRefused(
            f"{what} needs about {required / GB:.1f} GB free; {problems[0]}. "
            "Wait for the other render to finish, close other apps, or lower the "
            "output size. Shuttrr checked vm_stat available memory, not just macOS's "
            "pressure indicator.",
            retry=True,
        )
    return info


def _env(attention_chunk: Optional[int] = None, extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = os.environ.copy()
    # Local weights only: a typo in the model folder must fail, not start a 35 GB download.
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    if attention_chunk is not None:
        env["SHUTTER_IDEOGRAM_ATTENTION_CHUNK"] = str(int(attention_chunk))
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def _kill(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _stderr_tail(stderr: str, limit: int = 4000) -> str:
    text = (stderr or "").strip()
    if len(text) > limit:
        text = "..." + text[-limit:]
    return text


def run_worker(request: dict[str, Any], *, python: Optional[str] = None,
               options: Optional[dict[str, Any]] = None,
               on_progress: Optional[Callable[[str, int, int], None]] = None,
               check_cancelled: Optional[Callable[[], None]] = None,
               timeout_s: Optional[float] = None) -> dict[str, Any]:
    """Run one worker request and return its final `result` object.

    `request` is the JSON body worker.py expects (prompt, sizes, output paths,
    weights dir, sampler settings). Raises WorkerOutOfMemory with a size/flag
    hint when the child reports an MPS allocation failure.
    """
    options = options or {}
    python = python or find_python(options)
    timeout_s = float(timeout_s or options.get("timeout_s") or
                      os.environ.get("SHUTTER_IDEOGRAM_TIMEOUT_S") or DEFAULT_TIMEOUT_S)
    env = _env(int(request.get("attention_chunk", 0) or 0) if request.get("attention_chunk") is not None
               else None)

    cmd = [python, str(WORKER)]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, env=env, start_new_session=True,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        proc.stdin.write(json.dumps(request))
        proc.stdin.close()
    except (BrokenPipeError, OSError):
        pass

    lines: "queue.Queue[Optional[str]]" = queue.Queue()
    err: deque[str] = deque(maxlen=200)

    def read_stdout() -> None:
        try:
            for line in proc.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    def read_stderr() -> None:
        for line in proc.stderr:
            err.append(line.rstrip("\n"))

    out_t = threading.Thread(target=read_stdout, name="ideogram-worker-out", daemon=True)
    err_t = threading.Thread(target=read_stderr, name="ideogram-worker-err", daemon=True)
    out_t.start()
    err_t.start()

    started = time.monotonic()
    result: Optional[dict[str, Any]] = None
    oom: Optional[dict[str, Any]] = None
    failure: Optional[str] = None
    try:
        while True:
            if check_cancelled is not None:
                check_cancelled()
            if timeout_s and time.monotonic() - started > timeout_s:
                _kill(proc)
                raise BridgeError(f"Ideogram worker exceeded {timeout_s:.0f} s and was stopped")
            try:
                line = lines.get(timeout=0.25)
            except queue.Empty:
                if proc.poll() is not None and not out_t.is_alive() and lines.empty():
                    break
                continue
            if line is None:
                break
            text = line.strip()
            if not text:
                continue
            try:
                event = json.loads(text)
            except json.JSONDecodeError:
                # A native library (or a traceback) on stdout: keep it for the error message.
                err.append(text)
                continue
            kind = event.get("event")
            if kind == "stage" and on_progress is not None:
                on_progress(str(event.get("stage") or ""), int(event.get("done") or 0),
                            int(event.get("total") or 0))
            elif kind == "result":
                result = event
            elif kind == "error":
                if event.get("kind") == "mps_oom":
                    oom = event
                else:
                    failure = str(event.get("message") or event.get("error") or "worker failed")
    finally:
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        if proc.poll() is None and not oom and result is None:
            # The caller raised (cancel) or the read loop ended without a result.
            _kill(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _kill(proc)
        out_t.join(2)
        err_t.join(2)
        for pipe in (proc.stdout, proc.stderr):
            try:
                pipe.close()
            except OSError:
                pass

    stderr = _stderr_tail("\n".join(err))
    if oom is not None:
        raise WorkerOutOfMemory(
            str(oom.get("message") or "MPS ran out of memory while decoding"),
            detail=stderr or str(oom.get("detail") or ""),
            hint=str(oom.get("hint") or
                     "Lower the output size, lower attention_chunk (fewer attention queries "
                     "per block), or close the other render and try again."),
        )
    if failure:
        raise BridgeError(f"Ideogram worker failed: {failure}"
                          + (f"\n{stderr}" if stderr else ""))
    if result is None:
        code = proc.returncode
        combined = f"exit {code}" + (f": {stderr}" if stderr else "")
        low = (stderr or "").lower()
        if "mps backend out of memory" in low or "out of memory" in low:
            raise WorkerOutOfMemory(
                "MPS ran out of memory while loading or decoding Ideogram 4.6",
                detail=stderr,
                hint="Lower the output size, lower attention_chunk (fewer attention queries "
                     "per block), or wait for other GPU work to finish.",
            )
        raise BridgeError(f"Ideogram worker returned no result ({combined}).")
    if result.get("event"):
        result = {k: v for k, v in result.items() if k != "event"}
    result.setdefault("worker_seconds", round(time.monotonic() - started, 1))
    result.setdefault("stderr_tail", stderr)
    return result


def probe(python: Optional[str] = None, options: Optional[dict[str, Any]] = None,
          timeout_s: float = 180.0) -> dict[str, Any]:
    """Import torch in the child, report MPS availability and the device budget."""
    return run_worker({"action": "probe"}, python=python, options=options, timeout_s=timeout_s)


def python_line(python: str) -> str:
    """`/path/python -c 'import torch; print(torch.__version__)'` output, for diagnostics."""
    try:
        out = subprocess.run([python, "-c", "import torch, sys; print(torch.__version__); "
                                               "print(sys.version.split()[0])"],
                             capture_output=True, text=True, timeout=120, env=_env())
        return (out.stdout or out.stderr or "").strip()
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def clear_worker_bytecode() -> None:
    """Remove __pycache__ this bridge created under the vendored tree (tests only)."""
    for path in Path(__file__).with_name("vendor").rglob("__pycache__"):
        try:
            for child in path.iterdir():
                child.unlink()
            path.rmdir()
        except OSError:
            pass


if __name__ == "__main__":  # pragma: no cover - manual diagnostic
    try:
        py = find_python()
    except BridgeError as e:
        print(e, file=sys.stderr)
        raise SystemExit(2)
    print(f"python: {py}")
    print(python_line(py))
    with tempfile.TemporaryDirectory() as td:
        print(json.dumps(probe(py), indent=2))
