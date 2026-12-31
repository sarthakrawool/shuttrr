"""The engine: one process, one GPU worker thread.

The worker takes the next queued job (highest priority, then oldest), asks its adapter for
a memory estimate, and only starts it when the MemoryGuard admits it, no other render is
running, and it holds both the flock `GpuLock` and the shared `mkdir` lock dirs. Otherwise
the job waits in `waiting_memory` with a human reason and is re-checked every
`memory_poll_s`; a newer higher-priority job may overtake it.

While a job runs, MLX is capped at what was free when the job was admitted, and a watchdog
thread reads memory every second: at the first sign of trouble (critical pressure, or swap
growing by 1 GB) it frees caches and idle models; if that does not help it stops the job
"to protect the Mac" at the next step and releases every model. If the job does not reach a
step within `EMERGENCY_S` (10 s) while the Mac is still in trouble, the engine records the job as
stopped and exits with code 75 (the app restarts it): the OS frees the memory at once.
Exceptions never kill the worker.
"""

from __future__ import annotations

import os
import re
import shutil
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from shutter.adapters.base import RunContext
from shutter.core import force_stop as _force_stop
from shutter.core.cache import ContentCache
from shutter.core.config import Config
from shutter.core.dirlock import DirLocks
from shutter.core.memory import (
    ACTION_RELIEVE, ACTION_STOP, PRESSURE_CRITICAL, PROTECT_PREFIX, STOP_BODY, STOP_MESSAGE, GpuLock, MemoryGuard, OmlxService, ProcessRssService,
    admission_budget, default_probe, metal_clamp, parse_ps, protect_prefix, stop_message,
)
from shutter.core import host
from shutter.core import memory as _memory
from shutter.core.pool import ModelPool
from shutter.core.joblog import JobLog
from shutter.core.queue import EventBus, JobStore
from shutter.core.registry import AdapterUnavailable, Registry, UnknownModel
from shutter.core import files as _files
from shutter.core.eta import EtaTracker, decode_estimate_from_history
from shutter.core.stats import ClientTracker, StepRate, parse_step, throughput_from_jobs, THROUGHPUT_WINDOW_S
from shutter.types import (
    GB, TERMINAL_STATES, Cancelled, Event, Job, JobRequest, JobState, MemoryEstimate, MemoryRefused,
)

__all__ = ["Engine", "SubmitError", "UnloadRefused", "LoadRefused", "version", "is_load", "model_name"]

EMERGENCY_S = 10.0          # stop asked, no step boundary reached, Mac still in trouble: exit the engine
EMERGENCY_EXIT_CODE = 75    # the app restarts an engine that exits with this code


def _mlx() -> Any:
    try:
        import mlx.core as mx  # noqa: PLC0415
        return mx
    except Exception:
        return None


def _mlx_active() -> int:
    mx = _mlx()
    if mx is None:
        return 0
    for fn in ("get_active_memory", "metal.get_active_memory"):
        try:
            obj = mx
            for part in fn.split("."):
                obj = getattr(obj, part)
            return int(obj())
        except Exception:
            continue
    return 0
def _mlx_held() -> Optional[int]:
    """Memory MLX holds in this process (active + cache), or None without MLX."""
    mx = _mlx()
    if mx is None:
        return None
    total = 0
    for fn in ("get_active_memory", "get_cache_memory"):
        f = getattr(mx, fn, None)
        if not callable(f):
            return None
        try:
            total += int(f())
        except Exception:
            return None
    return total


RENDER_BUSY_MESSAGE = "another render is running"
MAX_MIDRUN_REFUSALS = 3


def version() -> str:
    try:
        from shutter import __version__
        return __version__
    except Exception:  # pragma: no cover
        return "0.0.0"


class SubmitError(ValueError):
    """Bad job request (unknown model, missing input file, ...)."""


class UnloadRefused(RuntimeError):
    """POST /v1/models/<id>/unload while a request for that model is running."""


class LoadRefused(RuntimeError):
    """POST /v1/models/<id>/load when the memory guard says no right now. `info` carries the numbers the app shows:
    kind ("memory" or "busy"), model_name, peak_gb, headroom_gb, available_gb, short_by_gb, rung, lowest."""

    def __init__(self, reason: str, info: dict[str, Any]):
        super().__init__(reason)
        self.info = info


LOAD_ACTION = "load"


def is_load(request: JobRequest) -> bool:
    """A load request: POST /v1/models/<id>/load queues one of these (params._action = "load"). It goes through the
    same queue, GPU lock and memory guard as any request, but runs adapter.warm() instead of adapter.run()."""
    return (getattr(request, "params", None) or {}).get("_action") == LOAD_ACTION


def load_estimate(adapter: Any, request: JobRequest) -> MemoryEstimate:
    """The guard checks a load against the model's request peak in the current mode (loading a model that then
    cannot run a request would only take memory from other apps); `steady` is what the load keeps in memory."""
    est = adapter.estimate(request)
    return MemoryEstimate(peak=int(est.peak), steady=int(est.steady or est.peak), note=f"load: {est.note}".strip())


def model_name(model_id: str, family: str = "") -> str:
    """A name for people: the catalog's name, "Test model" for the built-in one, else the id."""
    if family == "dummy" or model_id == "dummy":
        return "Test model"
    try:
        from shutter.core.catalog import CATALOG
        if model_id in CATALOG:
            return str(CATALOG[model_id]["name"])
    except Exception:
        pass
    return model_id


def _rung_of(adapter: Any, request: JobRequest) -> Optional[str]:
    for name in ("choose_rung", "choose"):
        fn = getattr(adapter, name, None)
        if callable(fn):
            try:
                return str(fn(request)["rung"])
            except Exception:
                return None
    return None


class _Shutdown(Cancelled):
    pass


def _is_oom(e: BaseException) -> bool:
    """An allocation failure from MLX/Metal (it raises when the memory limit is hit and nothing can be freed)."""
    t = f"{type(e).__name__}: {e}".lower()
    return isinstance(e, MemoryError) or any(k in t for k in (
        "out of memory", "insufficient memory", "memory limit", "failed to allocate", "kiogpucommandbuffercallbackerroroutofmemory"))


NO_LOAD_HINT = "Loads when a request needs it."


class LoadUnsupported(SubmitError):
    """POST /v1/models/<id>/load for a model whose adapter cannot load ahead of a request."""


class OutputUnwritable(SubmitError):
    """The request's output file cannot be written: its folder cannot be made (a path at the filesystem root, a
    read-only volume, a typo like "/vo/out.wav"). `plain` because the sentence is for people: fix the path."""

    plain = True


#: programs a model runs as a subprocess (subprocess sets FileNotFoundError.filename to the command)
TOOLS = ("ffmpeg", "ffprobe")


def _missing_tool(e: BaseException) -> str:
    """The program's name when `e` says a program could not be started (not a model file)."""
    if not isinstance(e, FileNotFoundError):
        return ""
    fn = str(getattr(e, "filename", "") or "")
    base = fn.rsplit("/", 1)[-1]
    if base in TOOLS:
        return base
    if fn and "/" not in fn and "." not in fn:     # a bare command name, e.g. "sox"
        return fn
    return ""


def plain_error(e: BaseException, name: str = "", loading: bool = False) -> str:
    """A sentence for people for an exception from a model (the app never shows Python's text). The exception
    itself goes to the engine log and the job's result (`error_detail`), which Copy Diagnostics collects."""
    tool = _missing_tool(e)
    if tool:
        how = (" Install it with Homebrew (brew install ffmpeg), then try again; an engine started from a shell or "
               "launchd also needs /opt/homebrew/bin on its PATH." if tool in ("ffmpeg", "ffprobe") else
               " Install it, or make sure it is on the engine's PATH, then try again.")
        return f"{tool} not found: Shuttrr needs it to read or write audio and video.{how}"
    if isinstance(e, (FileNotFoundError, NotADirectoryError)):
        return (f"Some of {name or 'this model'}'s files are missing. Download it again from Setup, or check the "
                f"folder in config.json.")
    if isinstance(e, ImportError):
        return "A part of the engine is missing. Restart Shuttrr; if it keeps happening, reinstall it."
    if isinstance(e, PermissionError):
        return f"Shuttrr may not read {name or 'this model'}'s files. Check the folder's permissions."
    if getattr(e, "plain", False) and str(e).strip():
        return str(e).strip()           # an error class written for people (e.g. h3image BrokenOutput)
    if type(e) in (ValueError, SubmitError) and str(e).strip():
        return str(e).strip()           # raised on purpose with a sentence for people (bad input, wrong model)
    if loading:
        return "Something inside the engine failed while loading it. Copy Diagnostics has the details."
    return "The request stopped because of an internal error. Copy Diagnostics has the details."


def _prepare(adapter: Any, request: JobRequest) -> JobRequest:
    """adapter.prepare(request) (core fields mirrored into params, see adapters.base), or the
    request itself for an adapter without prepare."""
    fn = getattr(adapter, "prepare", None)
    return fn(request) if callable(fn) else request


# ---------------------------------------------------------------- modes (docs/MODES.md)

try:  # the model side owns the ladder; fall back to the table in docs/MODES.md
    from shutter.core.modes import LADDER as _LADDER
except Exception:  # pragma: no cover - only while modes.py is missing or broken
    _LADDER = [
        {"at": 0.00, "id": "resident", "label": "Full speed", "detail": "Same as Fast: the whole model stays in memory."},
        {"at": 0.25, "id": "split", "label": "Slightly lower memory", "detail": "Each model block runs in 3 smaller pieces: about 2 GB less memory, about 2% slower."},
        {"at": 0.50, "id": "staged", "label": "Lower memory", "detail": "Also works through the frames in 4 chunks, and frees the main model before the final decode."},
        {"at": 0.75, "id": "stream_wide", "label": "Very low memory", "detail": "Reads the model from the SSD as it goes, keeping 8 blocks in memory at a time."},
        {"at": 1.00, "id": "stream_tight", "label": "Lowest memory", "detail": "Reads the model from the SSD as it goes, keeping only 2 blocks in memory: lowest memory, slowest."},
    ]

MODES = ("fast", "adaptive", "low_memory")
DEFAULT_MODE = "fast"
DEFAULT_EFFICIENCY = 0.5


def normalize_mode(v: Any) -> Optional[str]:
    """"fast" / "low_memory" (also "low-memory", "low memory"); None for anything else."""
    if not isinstance(v, str):
        return None
    k = v.strip().lower().replace("-", "_").replace(" ", "_")
    return {"fast": "fast", "low_memory": "low_memory", "lowmemory": "low_memory", "low": "low_memory",
            "adaptive": "adaptive", "auto": "adaptive"}.get(k)


def clamp_efficiency(v: Any) -> float:
    """0..1, rounded to 4 decimals; a non-number raises ValueError (bool is not a number)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("efficiency must be a number from 0 to 1")
    f = float(v)
    if f != f or f in (float("inf"), float("-inf")):
        return DEFAULT_EFFICIENCY if f != f else (1.0 if f > 0 else 0.0)
    return round(min(1.0, max(0.0, f)), 4)


def rung_id(mode: str, efficiency: float) -> str:
    if mode == "adaptive":
        return "adaptive"
    if mode != "low_memory":
        return _LADDER[0]["id"]
    best = _LADDER[0]
    for r in _LADDER:
        if r["at"] <= efficiency + 1e-9:
            best = r
    return best["id"]


def read_measured(home: str) -> Optional[tuple[str, str, dict[str, Any]]]:
    """measured.json's (model, size, rungs) with the most measured rungs (ties: by name).
    Missing file, bad JSON or a wrong shape give None. Same rule as the daemon."""
    import json as _json
    try:
        with open(os.path.join(home, "measured.json"), encoding="utf-8") as f:
            data = _json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    ids = [r["id"] for r in _LADDER]
    best = None
    for model in sorted(data):
        sizes = data[model]
        if not isinstance(sizes, dict):
            continue
        for size in sorted(sizes):
            rungs = sizes[size]
            if not isinstance(rungs, dict):
                continue
            n = sum(1 for i in ids if isinstance(rungs.get(i), dict))
            if n and (best is None or n > best[0]):
                best = (n, model, size, rungs)
    return (best[1], best[2], best[3]) if best else None


def ladder_json(home: str) -> tuple[list[dict[str, Any]], Optional[dict[str, str]]]:
    measured = read_measured(home)
    rows = []
    for r in _LADDER:
        row = {"at": r["at"], "id": r["id"], "label": r["label"], "detail": r["detail"],
               "identical": r.get("identical", True)}
        e = measured[2].get(r["id"]) if measured else None
        if isinstance(e, dict):
            for k in ("peak_bytes", "seconds"):
                x = e.get(k)
                if isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0 and x == x:
                    row[k] = int(x) if k == "peak_bytes" else float(x)
            if isinstance(e.get("identical"), bool):
                row["identical"] = e["identical"]
        rows.append(row)
    return rows, ({"model": measured[0], "size": measured[1]} if measured else None)


def persist_settings(path: str, mode: str, efficiency: float) -> None:
    """Write default_mode / default_efficiency into config.json atomically, keeping every
    other key as it is in the file (not the whole Config, so the file stays small)."""
    import json as _json
    data: dict[str, Any] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        if text.strip():
            data = _json.loads(text)  # ValueError: left alone, reported
            if not isinstance(data, dict):
                raise ValueError(f"{path} is not a JSON object; not changing it")
    data["default_mode"] = mode
    data["default_efficiency"] = efficiency
    host.atomic_write_text(path, _json.dumps(data, indent=2) + "\n")


LEASE_MIN_S, LEASE_MAX_S = 5.0, 3600.0
FINISHED_STATES = (JobState.DONE, JobState.FAILED, JobState.CANCELLED)


def lease_seconds(value: Any) -> float:
    """params.lease_s checked: a number of seconds between 5 and 3600."""
    if isinstance(value, bool):
        raise ValueError("lease_s must be a number of seconds")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError("lease_s must be a number of seconds") from None
    if not LEASE_MIN_S <= v <= LEASE_MAX_S:
        raise ValueError(f"lease_s must be between {LEASE_MIN_S:g} and {LEASE_MAX_S:g} seconds")
    return v


def lease_of(job: Optional[Job]) -> float:
    if job is None:
        return 0.0
    try:
        return float((job.request.params or {}).get("lease_s") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def lease_message(lease: float) -> str:
    return (f"cancelled: the app that sent this request stopped checking on it for {lease:g} s "
            "(its lease ran out), so Shuttrr stopped it")


class Engine:
    def __init__(
        self,
        config: Optional[Config] = None,
        probe: Any = None,
        protected: Optional[Iterable[Any]] = None,
        *,
        registry: Optional[Registry] = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Optional[Callable[[float], None]] = None,
        ps: Optional[Callable[[], str]] = None,
        sample_interval_s: float = 5.0,
        watch_interval_s: float = 3.0,
        watchdog_interval_s: float = 1.0,
        emergency_s: float = EMERGENCY_S,
        idle_check_s: float = 30.0,
        progress_persist_s: float = 1.0,
    ):
        self.config = config or Config.load()
        self.config.ensure_dirs()
        self.probe = probe or default_probe()
        if protected is None:
            protected = []
            if self.config.omlx_url:
                protected.append(OmlxService(self.config.omlx_url, api_key=self.config.omlx_api_key))
            if self.config.protected_process_pattern:
                protected.append(ProcessRssService(self.config.protected_process_pattern,
                                                   self.config.protected_process_min_bytes))
        self.clock = clock
        self._sleep = sleep
        self._ps = ps or _memory._ps
        self.sample_interval_s = sample_interval_s
        self.watch_interval_s = watch_interval_s
        self.watchdog_interval_s = watchdog_interval_s
        self.emergency_s = emergency_s
        self.idle_check_s = idle_check_s
        self.progress_persist_s = progress_persist_s

        self.store = JobStore(self.config.db_path)
        self.bus = EventBus()
        self.joblog = JobLog()   # per-request timeline for agents (GET /v1/jobs/{id}/log)
        self.headroom_auto = self.config.headroom_auto
        try:
            total = int(self.probe.sample().total)
        except Exception:
            total = 0
        headroom = self.config.headroom_for(total)
        self.guard = MemoryGuard(self.probe, protected=list(protected),
                                 headroom_bytes=headroom,
                                 swap_growth_bytes=self.config.swap_growth_bytes,
                                 model_swap_growth_bytes=self.config.model_swap_growth_bytes,
                                 max_fraction=self.config.max_fraction,
                                 protected_refuse=bool(getattr(self.config, 'protected_refuse', False)),
                                 protected_margin_bytes=self.config.protected_margin_bytes)
        self.pool = ModelPool(self.guard, on_event=self.bus.publish, clock=clock)
        self.cache = ContentCache(self.config.cache_dir, self.config.cache_max_bytes)
        self.registry = registry or Registry(self.config)
        self.gpu_lock = GpuLock(self.config.gpu_lock_path, label=f"shutter (pid {os.getpid()})")
        self.dir_locks = DirLocks(self.config.gpu_lock_dirs or [], owner="shutter")
        self._busy_re = (re.compile(self.config.busy_process_pattern)
                         if self.config.busy_process_pattern else None)

        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._paused = False
        self._thread: Optional[threading.Thread] = None
        self._running: Optional[Job] = None
        self._step_info: dict[str, dict[str, Any]] = {}   # job id -> {"rung", "residency"} (adapter's on_step)
        self._cancel = threading.Event()
        self._abort_reason: Optional[str] = None
        self._wait_reasons: dict[str, str] = {}
        self._load_errors: dict[str, str] = {}
        self._load_error_details: dict[str, str] = {}
        self._midrun_refusals: dict[str, int] = {}
        self._pending_follow: dict[str, list[dict[str, Any]]] = {}   # upscale steps to queue after a job finishes
        self._last_idle_check = clock()
        self._settings_lock = threading.Lock()
        mode = normalize_mode(self.config.default_mode) or DEFAULT_MODE
        try:
            eff = clamp_efficiency(self.config.default_efficiency)
        except ValueError:
            eff = DEFAULT_EFFICIENCY
        self._settings = {"mode": mode, "efficiency": eff}
        self.worker_errors: list[str] = []
        self.clients = ClientTracker()
        from shutter.core.telemetry import Telemetry
        self.telemetry = Telemetry(self.config, engine_version=version())
        self.telemetry.app_version_fn = version   # the app updates its engine to its own version
        self._steprate = StepRate(clock=clock)
        # client leases (params.lease_s): a request whose client stops renewing (GET /v1/jobs/<id> or
        # POST /v1/jobs/<id>/heartbeat) within lease_s seconds is cancelled, so a killed client never leaves a
        # render running. job id -> deadline on self.clock; rebuilt from the stored params after a restart.
        self._leases: dict[str, float] = {}
        self._lease_expired: dict[str, float] = {}
        self._lease_thread: Optional[threading.Thread] = None
        self.lease_check_s = 1.0
        self.force_stop_grace_s = _force_stop.GRACE_S

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stopping.clear()
        self._thread = threading.Thread(target=self._worker, name="shutter-gpu-worker", daemon=True)
        self._thread.start()
        if not (self._lease_thread and self._lease_thread.is_alive()):
            self._lease_thread = threading.Thread(target=self._lease_reaper, name="shutter-lease-reaper", daemon=True)
            self._lease_thread.start()
        try:
            self.telemetry.engine_started()
            self.telemetry.start()
        except Exception:
            pass

    def stop(self, timeout: float = 10.0) -> None:
        self._stopping.set()
        if self._running is not None:
            self._cancel.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self._thread = None
        try:
            self.telemetry.stop()
            self.telemetry.engine_stopped()     # a clean stop: the next start does not report a crash
        except Exception:
            pass

    def close(self) -> None:
        self.stop()
        self.pool.release_all()
        self.store.close()

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # ------------------------------------------------------------------ public API

    def submit(self, request: JobRequest, client: Optional[str] = None) -> Job:
        if isinstance(request, dict):
            client = client or request.get("client")
            request = JobRequest.from_dict(request)
        if not request.model:
            raise SubmitError("model is required")
        if request.model not in self.registry:
            raise SubmitError(str(UnknownModel(request.model, self.registry.model_ids())))
        if self.registry.files_missing(request.model):
            raise SubmitError(f"{model_name(request.model)}'s files are no longer on this Mac (the folder was deleted "
                              "or its drive is not connected). Download it again from Download a Model.")
        if not isinstance(request.inputs, dict):
            raise SubmitError("inputs must be an object: {\"image\": path, \"audio\": path, ...}")
        resolved = {}
        for name, p in request.inputs.items():
            if p is None or p == "":
                continue
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
                raise SubmitError(f"input names are short words such as image, audio, video (got {name!r})")
            if not isinstance(p, str):
                raise SubmitError(f"inputs.{name} must be a file path or an upload id")
            p = _files.resolve_input(self.config.work_dir, p)
            if not os.path.isfile(p):
                raise SubmitError(f"{name} file not found: {p}")
            resolved[name] = p
        request.inputs = resolved
        for k in ("width", "height", "frames", "steps"):
            v = getattr(request, k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v <= 0):
                raise SubmitError(f"{k} must be a positive integer")
        for k in ("fps", "guidance"):
            v = getattr(request, k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
                raise SubmitError(f"{k} must be a number >= 0")
        if request.output:
            request.output = os.path.abspath(os.path.expanduser(request.output))
        if request.duration_s is not None and request.duration_s < 0:
            raise SubmitError("duration_s must be >= 0")
        try:
            request.priority = int(request.priority or 0)
            request.seed = int(request.seed)
        except (TypeError, ValueError) as e:
            raise SubmitError(f"priority and seed must be integers ({e})")
        if not isinstance(request.params, dict):
            raise SubmitError("params must be an object")
        cur = dict(self._settings)
        params = dict(request.params)
        if params.get("mode") is None:
            params["mode"] = cur["mode"]
        elif normalize_mode(params["mode"]) is None:
            raise SubmitError("mode must be one of: fast, adaptive, low_memory")
        else:
            params["mode"] = normalize_mode(params["mode"])
        if params.get("efficiency") is None:
            params["efficiency"] = cur["efficiency"]
        else:
            try:
                params["efficiency"] = clamp_efficiency(params["efficiency"])
            except ValueError as e:
                raise SubmitError(str(e))
        if params.get("lease_s") is not None:
            try:
                params["lease_s"] = lease_seconds(params["lease_s"])
            except ValueError as e:
                raise SubmitError(str(e))
        request.params = params
        job = Job(request=request, client=client or None)
        self.store.add(job)
        if params.get("lease_s"):
            with self._lock:
                self._leases[job.id] = self.clock() + params["lease_s"]
        self.clients.submitted(job.client)
        extra = {"client": job.client} if job.client else {}
        self._publish("job.queued", job, priority=request.priority, model=request.model, **extra)
        self._wake.set()
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            if self._running is not None and self._running.id == job_id:
                # a history delete may have removed the finished row just before the worker
                # let go of `_running`: never report a deleted request as still present
                if self.store.get(job_id) is None:
                    return None
                return self._live_copy(self._running)
            return self.store.get(job_id)

    def list(self, states: Optional[Iterable[JobState]] = None, limit: int = 200) -> list[Job]:
        jobs = self.store.list(states=states, limit=limit)
        with self._lock:
            if self._running is not None:
                jobs = [self._live_copy(self._running) if j.id == self._running.id else j for j in jobs]
        for j in jobs:
            if j.state in (JobState.QUEUED, JobState.WAITING_MEMORY):
                j.expected_s = self._expected_seconds(j)
        return jobs

    def _live_copy(self, job: Job) -> Job:
        """The running job with its time left worked out now (it counts down between steps)."""
        c = self._copy(job)
        tr = getattr(self, "_eta", None)
        if tr is not None and not c.cancel_requested:
            est = tr.estimate(self.clock())
            c.eta_s, c.eta_decode_known = est["eta_s"], est["decode_known"]
        return c

    def _expected_seconds(self, job: Job) -> Optional[float]:
        """How long a queued request should take once it starts, from the catalog's measured runs (the 0.2.10
        estimate for the request's own size, frames, steps and decode). None when nothing is measured for it."""
        r = job.request
        key = (r.model, r.width, r.height, r.frames, r.steps, bool((r.params or {}).get("vae_tile")))
        cache = self.__dict__.setdefault("_expected_cache", {})
        if key in cache:
            return cache[key]
        val: Optional[float] = None
        try:
            from shutter.core import request_options as ro
            body = {k: v for k, v in (("width", r.width), ("height", r.height), ("frames", r.frames),
                                      ("steps", r.steps)) if v}
            if "vae_tile" in (r.params or {}):
                body["vae_tile"] = bool(r.params["vae_tile"])
            val = ro.estimate(self.config, r.model, body).get("seconds")
            val = round(float(val), 1) if val else None
        except Exception:
            val = None
        cache[key] = val
        return val

    def _decode_estimate(self, job: Job) -> Optional[float]:
        """Seconds the decode should take: earlier finished runs of the same request on this Mac first, then the
        catalog's measured run for exactly this request. None when neither exists."""
        try:
            hist = decode_estimate_from_history(self.store.list([JobState.DONE], limit=200), job.request.model,
                                                job.request)
            if hist:
                return hist
            from shutter.core import catalog as cat
            e = cat.CATALOG.get(job.request.model)
            if e and job.request.width and job.request.height and job.request.frames:
                c = cat._measured_entry(e, job.request.height, job.request.width, job.request.frames,
                                        bool((job.request.params or {}).get("vae_tile")))
                d = c.get("decode_s")
                return float(d) if d else None
        except Exception:
            return None
        return None

    def renew_lease(self, job_id: str) -> bool:
        """Push a leased request's deadline out by its lease_s again. False when the job has no live lease."""
        with self._lock:
            if job_id not in self._leases:
                return False
            job = self._running if (self._running is not None and self._running.id == job_id) else self.store.get(job_id)
            lease = lease_of(job)
            if job is None or not lease or job.state in FINISHED_STATES:
                self._leases.pop(job_id, None)
                return False
            self._leases[job_id] = self.clock() + lease
            return True

    def leases(self) -> dict[str, float]:
        """Seconds left on each live lease (for /v1/system and tests)."""
        now = self.clock()
        with self._lock:
            return {k: round(v - now, 2) for k, v in self._leases.items()}

    def _adopt_stored_leases(self) -> None:
        """After a restart: unfinished leased requests in the job store get a fresh full lease."""
        try:
            pending = self.store.list(states=[JobState.QUEUED, JobState.WAITING_MEMORY, JobState.RUNNING], limit=500)
        except Exception:
            return
        with self._lock:
            for job in pending:
                lease = lease_of(job)
                if lease and job.id not in self._leases and job.id not in self._lease_expired:
                    self._leases[job.id] = self.clock() + lease

    def _lease_reaper(self) -> None:
        self._adopt_stored_leases()
        while not self._stopping.is_set():
            try:
                self.check_leases()
            except Exception:
                self.worker_errors.append(traceback.format_exc())
            self._stopping.wait(self.lease_check_s)

    def check_leases(self) -> list[str]:
        """Cancel every request whose lease ran out; returns their ids."""
        now = self.clock()
        with self._lock:
            due = [k for k, v in self._leases.items() if v <= now]
            for k in due:
                self._leases.pop(k, None)
        cancelled = []
        for job_id in due:
            job = self.get(job_id)
            if job is None or job.state in FINISHED_STATES:
                continue
            self._lease_expired[job_id] = lease_of(job) or 0.0
            self.cancel(job_id)
            cancelled.append(job_id)
        return cancelled

    def cancel(self, job_id: str) -> Optional[Job]:
        """Cancel a job. Queued/waiting: cancelled at once. Running: the adapter stops at
        its next check_cancelled(). Returns the job (None when unknown)."""
        with self._lock:
            if self._running is not None and self._running.id == job_id:
                self._cancel.set()
                self._running.message = "cancelling"
                self._running.cancel_requested = True
                self._running.eta_s = None
                self.store.update(self._running)    # a restart must not run it again
                self._publish("job.cancelling", self._running)
                return self._copy(self._running)
            job = self.store.get(job_id)
            if job is None:
                return None
            if job.state in (JobState.QUEUED, JobState.WAITING_MEMORY):
                job.state = JobState.CANCELLED
                job.cancel_requested = True
                job.finished_at = time.time()
                job.message = (lease_message(self._lease_expired.pop(job.id)) if job.id in self._lease_expired
                               else "cancelled before it started")
                with self._lock:
                    self._leases.pop(job.id, None)
                self.store.update(job)
                self._wait_reasons.pop(job.id, None)
                self._publish("job.cancelled", job)
        self._wake.set()
        return job

    # ------------------------------------------------------------------ agent control (docs/AGENTS.md)

    def wait(self, job_id: str, timeout: float) -> Optional[Job]:
        """Block until the request is done, failed or cancelled, or `timeout` seconds pass; returns it as it is then
        (None when unknown). Listens on the event bus, with a slow poll as a safety net."""
        job = self.get(job_id)
        if job is None or job.state in FINISHED_STATES or timeout <= 0:
            return job
        deadline = time.monotonic() + timeout
        sub = self.bus.subscribe(maxlen=200)
        try:
            job = self.get(job_id)
            while job is not None and job.state not in FINISHED_STATES:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                ev = sub.get(min(left, 1.0))
                if ev is None or ev.job_id == job_id:
                    job = self.get(job_id)
        finally:
            sub.close()
        return job

    def queue_order(self) -> list[Job]:
        """Queued and waiting requests in the order they will run (highest priority first, then oldest)."""
        jobs = self.store.list([JobState.QUEUED, JobState.WAITING_MEMORY], limit=1000)
        jobs.sort(key=lambda j: (-int(j.request.priority or 0), j.created_at))
        for j in jobs:
            j.expected_s = self._expected_seconds(j)
        return jobs

    def set_priority(self, job_id: str, priority: int) -> Optional[Job]:
        """Change a queued request's priority (higher runs first). Raises SubmitError once it has started."""
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise SubmitError("priority must be an integer")
        with self._lock:
            if self._running is not None and self._running.id == job_id:
                raise SubmitError("this request is already running; priority only changes the order of the queue")
            job = self.store.get(job_id)
            if job is None:
                return None
            if job.state not in (JobState.QUEUED, JobState.WAITING_MEMORY):
                raise SubmitError(f"this request is {job.state.value}; only a queued request can change priority")
            job.request.priority = priority
            self.store.update(job)
        self._publish("job.priority", job, priority=priority)
        self._wake.set()
        return job

    def retry(self, job_id: str, changes: Optional[dict[str, Any]] = None,
              client: Optional[str] = None) -> Optional[Job]:
        """Queue a new request with the same settings as an earlier one (any finished or queued one), with
        `changes` applied on top (e.g. a new seed or prompt; `params` entries merge). None when unknown."""
        old = self.get(job_id)
        if old is None:
            return None
        if is_load(old.request):
            raise SubmitError("a model load cannot be retried; POST /v1/models/<id>/load again")
        d = old.request.to_dict()
        d["params"] = {k: v for k, v in (d.get("params") or {}).items() if not str(k).startswith("_")}
        out = d.get("output")
        if out and not (changes or {}).get("output") and (
                old.result.get("output") == out or os.path.splitext(os.path.basename(out))[0] == old.id):
            d["output"] = None          # the old request's own (default) output path: the retry gets a fresh one
        for k, v in (changes or {}).items():
            if k == "params" and isinstance(v, dict):
                d["params"] = {**d["params"], **v}
            elif k == "inputs" and isinstance(v, dict):
                d["inputs"] = {**(d.get("inputs") or {}), **v}
            else:
                d[k] = v
        job = self.submit(JobRequest.from_dict(d), client=client or old.client)
        self._publish("job.retry_of", job, retry_of=job_id)
        return job

    def cancel_many(self, model: Optional[str] = None, client: Optional[str] = None,
                    running: bool = False) -> list[str]:
        """Cancel every queued/waiting request (optionally only one model's or one client's), and the running one
        too when `running`. Returns the ids cancelled (or asked to stop)."""
        def match(j: Job) -> bool:
            return (model is None or j.request.model == model) and (client is None or j.client == client)
        ids = [j.id for j in self.store.list([JobState.QUEUED, JobState.WAITING_MEMORY], limit=5000) if match(j)]
        if running:
            with self._lock:
                r = self._running
                if r is not None and match(r) and not r.cancel_requested:
                    ids.append(r.id)
        out = []
        for jid in ids:
            if self.cancel(jid) is not None:
                out.append(jid)
        return out

    def force_stop_all(self) -> dict[str, Any]:
        """End every request now, stuck ones included; none of them runs again (shutter/core/force_stop.py)."""
        return _force_stop.force_stop_all(self, self.force_stop_grace_s)

    @staticmethod
    def _job_output_paths(job: Job) -> list[str]:
        """The generated output file paths recorded on a finished job, in order (output, outputs,
        legacy keys; request.output only when the job finished)."""
        result = job.result if isinstance(job.result, dict) else {}
        raw: list[str] = []

        def add(v: Any) -> None:
            if isinstance(v, str) and v.strip():
                raw.append(v)

        add(result.get("output"))
        outs = result.get("outputs")
        if isinstance(outs, (list, tuple, set)):
            for v in outs:
                add(v)
        for key in ("output_path", "path"):
            add(result.get(key))
        if not raw and job.state == JobState.DONE and job.request.output:
            add(job.request.output)
        seen: set[str] = set()
        out: list[str] = []
        for p in raw:
            key = os.path.realpath(os.path.expanduser(p))
            if key not in seen:
                seen.add(key)
                out.append(p)
        return out

    def _delete_job_output_files(self, jobs: list[Job]) -> tuple[list[str], list[str], list[str]]:
        """Delete only the generated output files recorded on `jobs` that resolve inside the
        configured Shuttrr output directory. Never deletes paths outside that base (including
        symlinks that resolve outside it), inputs, model/work/cache/config files, or directories.
        Missing files inside the base are reported separately and never raise. Returns
        (deleted, missing, skipped)."""
        deleted: list[str] = []
        missing: list[str] = []
        skipped: list[str] = []
        seen: set[str] = set()
        output_base = Path(self.config.output_dir or os.path.join(self.config.home, "outputs")).expanduser().resolve()
        models_root = Path(str(
            self.config.extra.get("models_dir") or os.path.join(self.config.home, "models"))).expanduser().resolve()
        protected_roots = [
            models_root,
            Path(self.config.work_dir).expanduser().resolve(),
            Path(self.config.cache_dir).expanduser().resolve(),
        ]
        protected_files = {
            Path(self.config.db_path).expanduser().resolve(),
            Path(self.config.path).expanduser().resolve(),
        }

        def is_protected(real: Path) -> bool:
            if real in protected_files:
                return True
            return any(real == root or real.is_relative_to(root) for root in protected_roots)

        for job in jobs:
            inputs = {
                Path(v).expanduser().resolve()
                for v in (job.request.inputs or {}).values()
                if isinstance(v, str) and v.strip()
            }
            for raw in self._job_output_paths(job):
                path = Path(os.path.expanduser(raw))
                try:
                    target = path.resolve()
                except (OSError, RuntimeError):
                    skipped.append(str(path))
                    continue
                if target in seen:
                    continue
                seen.add(target)
                if target == output_base or not target.is_relative_to(output_base) or is_protected(target) \
                        or target in inputs:
                    skipped.append(str(path))
                    continue
                if not target.exists():
                    missing.append(str(path))
                    continue
                if not target.is_file():          # directories, sockets, ... are never removed
                    skipped.append(str(path))
                    continue
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    missing.append(str(path))
                except OSError:
                    skipped.append(str(path))
                else:
                    deleted.append(str(path))
        return deleted, missing, skipped

    def delete_history(self, ids: Optional[Iterable[str]] = None, all_finished: bool = False) -> dict[str, Any]:
        """Delete request-history entries (only rows in a terminal state: done, failed, cancelled)
        together with their generated output files on disk. `all_finished=True` clears every
        finished entry; otherwise only the given ids. Queued, waiting and running requests are
        never deleted. Only regular files recorded as the deleted jobs' outputs that resolve
        inside the configured output directory are removed; files outside that base, symlinks
        resolving outside it, model files, work/cache/config files, inputs and directories are
        never touched. Missing files inside the base are reported gracefully. Returns
        {"deleted": [ids], "skipped": [{"id", "reason"}], "deleted_files": [paths],
        "missing_files": [paths], "skipped_files": [paths]}."""
        wanted: list[str] = []
        if not all_finished:
            wanted = list(dict.fromkeys(str(i) for i in (ids or []) if str(i)))
            if not wanted:
                return {"deleted": [], "skipped": [], "deleted_files": [], "missing_files": [], "skipped_files": []}
        # Serialize the row deletion, log forget and lease cleanup with `_finish` and with
        # every other delete_history call. A request finishing at the same moment is either
        # removed whole (row + log + outputs) or left untouched; two concurrent deletes can
        # never both claim the same row. File removal happens after the lock is dropped.
        skipped: list[dict[str, str]] = []
        with self._lock:
            if all_finished:
                removed = self.store.delete_terminal_jobs()
            else:
                eligible: list[str] = []
                skipped_reasons: dict[str, str] = {}
                for jid in wanted:
                    job = self.store.get(jid)
                    if job is None:
                        skipped_reasons[jid] = "not_found"
                    elif job.state not in TERMINAL_STATES:
                        skipped_reasons[jid] = "not_finished"
                    else:
                        eligible.append(jid)
                removed = self.store.delete_terminal_jobs(eligible)
                removed_ids = {job.id for job in removed}
                # Another delete (or a concurrent finish/delete) may have removed an eligible
                # row after we read it: report it as not_found instead of claiming success.
                for jid in eligible:
                    if jid not in removed_ids:
                        skipped_reasons[jid] = "not_found"
                skipped = [{"id": jid, "reason": skipped_reasons[jid]}
                           for jid in wanted if jid in skipped_reasons]
            deleted = [job.id for job in removed]
            if deleted:
                self.joblog.forget(deleted)
                for jid in deleted:
                    self._leases.pop(jid, None)
                    self._lease_expired.pop(jid, None)
                    self._wait_reasons.pop(jid, None)
                    self._midrun_refusals.pop(jid, None)
        deleted_files, missing_files, skipped_files = self._delete_job_output_files(removed)
        return {"deleted": deleted, "skipped": skipped, "deleted_files": deleted_files,
                "missing_files": missing_files, "skipped_files": skipped_files}

    def restart_process(self) -> None:  # pragma: no cover - replaces the process
        _force_stop.restart_process(self)

    def pause(self) -> None:
        self._paused = True
        self.bus.publish(Event("queue.paused"))

    def resume(self) -> None:
        self._paused = False
        self.bus.publish(Event("queue.resumed"))
        self._wake.set()

    @property
    def paused(self) -> bool:
        return self._paused

    def release(self, key: Optional[str] = None) -> list[str]:
        """Unload one pool entry (or all when key is None). Entries in use by the running
        job are dropped once it lets go. Returns the keys that were unloaded now."""
        before = set(self.pool.keys())
        if key is None:
            self.pool.release_all()
        else:
            self.pool.release(key)
        return sorted(before - set(self.pool.keys()))

    # ------------------------------------------------------------------ load / unload

    def _model_keys(self, model_id: str) -> list[str]:
        return [e["key"] for e in self.pool.stats()["entries"] if self._model_of_key(e["key"]) == model_id]

    def _pending_load(self, model_id: str) -> Optional[Job]:
        for j in self.store.list([JobState.QUEUED, JobState.WAITING_MEMORY, JobState.RUNNING], limit=500):
            if j.request.model == model_id and is_load(j.request):
                return j
        with self._lock:
            r = self._running
            if r is not None and r.state not in FINISHED_STATES and r.request.model == model_id and is_load(r.request):
                return self._copy(r)
        return None

    def load_model(self, model_id: str, client: Optional[str] = None, wait: bool = False) -> Job:
        """POST /v1/models/<id>/load: queue a load (or return the one already pending). Without `wait` the memory
        guard is asked first and a "no" raises LoadRefused with the numbers; with `wait` the load queues and waits
        for memory like any request."""
        if model_id not in self.registry:
            raise SubmitError(str(UnknownModel(model_id, self.registry.model_ids())))
        pending = self._pending_load(model_id)
        if pending is not None:
            return pending
        ok, hint = self._can_load(model_id)
        if not ok:
            name = model_name(model_id, self.registry.spec(model_id).get("adapter", ""))
            raise LoadUnsupported(f"{name} loads when a request needs it; it cannot be loaded ahead of time."
                                  if hint == NO_LOAD_HINT else hint)
        req = JobRequest(model=model_id, params={"_action": LOAD_ACTION, **self._settings})
        if not wait:
            self.check_load(req)
        self._load_errors.pop(model_id, None)
        return self.submit(req, client=client or "load")

    def check_load(self, req: JobRequest) -> None:
        """Ask the guard now, without queueing anything; raise LoadRefused with structured numbers on a no."""
        try:
            adapter = self.registry.adapter_for(req.model)
            family = self.registry.spec(req.model).get("adapter", "")
        except (UnknownModel, AdapterUnavailable) as e:
            raise SubmitError(str(e))
        preq = _prepare(adapter, req)
        est = load_estimate(adapter, preq)
        keys, prefix = self._needed_keys(adapter, preq)
        warm = sum(e["size_bytes"] for e in self.pool.stats()["entries"] if self._is_needed(e["key"], keys, prefix))
        need = max(0, int(est.peak) - warm)
        name = model_name(req.model, family)
        d = self.guard.check(need, name)
        if d.ok:
            return
        rung = _rung_of(adapter, preq)
        avail = int(d.sample.available)
        head = int(self.guard.headroom_bytes)
        memory = "Not enough free memory" in d.reason or "more than the" in d.reason
        info = {"kind": "memory" if memory else "busy", "model": req.model, "model_name": name,
                "peak_gb": round(int(est.peak) / GB, 1), "need_gb": round(need / GB, 1),
                "headroom_gb": round(head / GB, 1), "available_gb": round(avail / GB, 1),
                "free_gb": round(admission_budget(d.sample, head) / GB, 1),
                "short_by_gb": round(max(0, need + head - avail) / GB, 1),
                "rung": rung, "lowest": rung == "stream_tight", "reason": d.reason}
        raise LoadRefused(d.reason, info)

    def unload_model(self, model_id: str) -> list[str]:
        """POST /v1/models/<id>/unload: cancel a pending load, drop the model's pool entries and their load mark.
        Raises UnloadRefused while a request for the model is running."""
        if model_id not in self.registry:
            raise SubmitError(str(UnknownModel(model_id, self.registry.model_ids())))
        for j in self.store.list([JobState.QUEUED, JobState.WAITING_MEMORY], limit=500):
            if j.request.model == model_id and is_load(j.request):
                self.cancel(j.id)   # the waiting load ends even when the unload itself is refused
        with self._lock:
            r = self._running
            if r is not None and r.request.model == model_id:
                what = "loading it" if is_load(r.request) else "running a request for it"
                raise UnloadRefused(f"Shuttrr is {what} right now. Unload it when that is done.")
        self._load_errors.pop(model_id, None)
        keys = self._model_keys(model_id)
        before = set(self.pool.keys())
        for k in keys:
            try:
                self.pool.hold(k, False)
            except KeyError:
                pass
            self.pool.release(k)
        return sorted(before - set(self.pool.keys()))

    def _can_load(self, model_id: str) -> tuple[bool, str]:
        """Whether Load works for this model, and a one-line hint for people when it does not."""
        try:
            adapter = self.registry.adapter_for(model_id)
        except (UnknownModel, AdapterUnavailable):
            return False, "This model's engine part could not start. Copy Diagnostics has the details."
        except Exception:
            return False, "This model could not be read. Copy Diagnostics has the details."
        if not callable(getattr(adapter, "warm", None)):
            return False, NO_LOAD_HINT
        fn = getattr(adapter, "can_load", None)
        if callable(fn):
            try:
                ok, hint = fn()
                return bool(ok), str(hint or "")
            except Exception:
                return False, "This model could not be read. Copy Diagnostics has the details."
        return True, ""

    def models(self) -> list[dict[str, Any]]:
        """GET /v1/models: the registry rows plus state (not_loaded, loading, waiting_for_memory, loaded), loaded_gb
        and, while a load waits, the guard's sentence (`waiting`)."""
        entries = self.pool.stats()["entries"]
        with self._lock:
            run = self._copy(self._running) if self._running is not None else None
            run_step = dict(self._step_info.get(run.id) or {}) if run is not None else {}
        # a model whose files were deleted is not listed (unless it is still loaded or running, so it can be unloaded
        # or followed); its config entry stays, so a re-download keeps the person's saved defaults
        rows = [r for r in self.registry.list()
                if not r.get("missing") or any(self._model_of_key(e["key"]) == r["id"] for e in entries)
                or (run is not None and run.request.model == r["id"])]
        for row in rows:
            mid = row["id"]
            mine = [e for e in entries if self._model_of_key(e["key"]) == mid]
            pending = self._pending_load(mid)
            row["loaded_bytes"] = int(sum(e["size_bytes"] for e in mine))
            row["loaded_gb"] = round(row["loaded_bytes"] / GB, 2) if mine else None
            row["held"] = any(e.get("held") for e in mine)
            row["waiting"] = None
            if pending is not None and pending.state == JobState.RUNNING:
                row["state"] = "loading"
            elif pending is not None and pending.state == JobState.WAITING_MEMORY:
                row["state"] = "waiting_for_memory"
                row["waiting"] = pending.message
            elif pending is not None:
                row["state"] = "loading"
            elif run is not None and run.request.model == mid and not is_load(run.request):
                row["state"] = "in_use"
            elif mine:
                row["state"] = "loaded"
            else:
                row["state"] = "not_loaded"
            # in_use: a request runs on this model now, with the memory step it uses (residency streamed = most of
            # the model is read from the SSD during the request); loaded_* still describe what stays afterwards
            row["in_use"] = ({"request": run.id, "rung": run_step.get("rung"),
                              "residency": run_step.get("residency")} if row["state"] == "in_use" else None)
            row["load_request"] = pending.id if pending is not None else None
            row["name"] = model_name(mid, row.get("family", ""))
            row["load_error"] = self._load_errors.get(mid) if row["state"] == "not_loaded" else None
            row["load_error_detail"] = (self._load_error_details.get(mid) or None) if row["load_error"] else None
            res = {e.get("residency") or "resident" for e in mine}
            row["loaded_residency"] = ("streamed" if res == {"streamed"} else "mixed" if len(res) > 1
                                       else "resident") if mine else None
            if row.get("installed"):
                row["can_load"], row["load_hint"] = self._can_load(mid)
            else:
                row["can_load"], row["load_hint"] = False, ""
        return rows

    # ------------------------------------------------------------------ settings

    def settings_brief(self) -> dict[str, Any]:
        cur = dict(self._settings)
        return {"mode": cur["mode"], "efficiency": cur["efficiency"],
                "rung": rung_id(cur["mode"], cur["efficiency"])}

    def settings(self) -> dict[str, Any]:
        """GET /v1/settings: defaults, the rung they pick, the ladder (+ measured numbers)."""
        out = self.settings_brief()
        ladder, used = ladder_json(self.config.home)
        if used is None:
            ladder, used = self._ladder_from_models(ladder)
        out["ladder"] = ladder
        out["measured_for"] = used
        out["modes"] = [{"id": "fast", "label": "Fast"},
                        {"id": "adaptive", "label": "Adaptive", "detail": "Uses more memory while the Mac has it "
                         "free and gives it back when other apps need it, as it runs (FastH3; other models run as "
                         "Fast)."},
                        {"id": "low_memory", "label": "Low memory"}]
        return out

    def _ladder_from_models(self, ladder: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], Optional[dict[str, str]]]:
        """Without measured.json: the measured peaks of an installed model's default request on this Mac (its
        build's / the catalog's checked runs), so the memory steps show real numbers instead of none."""
        for row in self.registry.list():
            if not row.get("installed"):
                continue
            try:
                fn = getattr(self.registry.adapter_for(row["id"]), "measured_ladder", None)
                m = fn() if callable(fn) else None
            except Exception:
                m = None
            if not m or not m.get("rungs"):
                continue
            out = []
            for r in ladder:
                r = dict(r)
                e = m["rungs"].get(r["id"]) or {}
                for k in ("peak_bytes", "seconds", "identical"):
                    if k in e:
                        r[k] = e[k]
                out.append(r)
            return out, {"model": row["id"], "size": m["size"]}
        return ladder, None

    def update_settings(self, mode: Any = None, efficiency: Any = None) -> dict[str, Any]:
        """POST /v1/settings. Raises SubmitError (400) on a bad value, OSError/ValueError
        when config.json cannot be written."""
        m = None
        if mode is not None:
            m = normalize_mode(mode)
            if m is None:
                raise SubmitError("mode must be one of: fast, adaptive, low_memory")
        e = None
        if efficiency is not None:
            try:
                e = clamp_efficiency(efficiency)
            except ValueError as err:
                raise SubmitError(str(err))
        with self._settings_lock:
            nxt = {"mode": m or self._settings["mode"],
                   "efficiency": self._settings["efficiency"] if e is None else e}
            persist_settings(self.config.path, nxt["mode"], nxt["efficiency"])
            self._settings = nxt
            self.config.default_mode, self.config.default_efficiency = nxt["mode"], nxt["efficiency"]
        self.bus.publish(Event("settings.changed", data=self.settings_brief()))
        return self.settings()

    def system(self) -> dict[str, Any]:
        snap = self.guard.snapshot()
        s = snap["sample"]
        pool = self.pool.stats()
        counts = self.store.counts()
        holder = None
        held = self.gpu_lock.held
        try:
            holder = self.gpu_lock.holder()
        except Exception:
            holder = None
        dir_holders = []
        try:
            dir_holders = self.dir_locks.holders()
        except Exception:
            pass
        running = self._running
        return {
            "version": version(),
            "settings": self.settings_brief(),
            "memory": {"total": s["total"], "available": s["available"],
                       "swap_used": s["swap_used"], "pressure": s["pressure"]},
            "guard": {
                "headroom_bytes": self.guard.headroom_bytes,
                "headroom_auto": self.headroom_auto,
                "swap_growth_bytes": self.guard.swap_growth_bytes,
                "model_swap_growth_bytes": dict(self.guard.model_swap_growth_bytes),
                "active_swap_growth_bytes": self.guard.active_swap_growth_bytes,
                "active_model": self.guard.active_model,
                "protected": [{"name": p["name"], "busy": p["busy"], "running": p.get("running")} for p in snap["protected"]],
            },
            "pool": {
                "total_bytes": pool["total_bytes"],
                "entries": [{"key": e["key"], "size_bytes": e["size_bytes"],
                             "idle_s": round(e["idle_s"], 1), "pinned": e["pinned"],
                             "in_use": e.get("in_use", False),
                             "residency": "streamed" if e.get("residency") == "streamed" else "resident"}
                            for e in pool["entries"]],
            },
            "queue": {
                "queued": counts.get("queued", 0),
                "running": counts.get("running", 0),
                "waiting_memory": counts.get("waiting_memory", 0),
                "done": counts.get("done", 0),
                "failed": counts.get("failed", 0),
                "cancelled": counts.get("cancelled", 0),
                "paused": self._paused,
                "current": running.id if running is not None else None,
            },
            "gpu_lock": {
                "held": bool(held or holder),
                "ours": held,
                "holder": holder,
                "path": self.gpu_lock.path,
                "dirs": [{"path": p, "ours": p in self.dir_locks._created}
                         for p in self.dir_locks.paths],
                "dir_holders": dir_holders,
            },
            "throughput": self.throughput(),
            "leases": self.leases(),
        }

    # ------------------------------------------------------------------ native API additions

    def throughput(self) -> dict[str, Any]:
        """Done requests in the last hour, their mean wall seconds, the running job's step rate."""
        now = time.time()
        try:
            jobs = self.store.finished_since(now - THROUGHPUT_WINDOW_S)
        except Exception:
            jobs = []
        running = self._running
        cur = None
        if running is not None:
            cur = {"id": running.id, "model": running.request.model, **self._steprate.snapshot()}
        return throughput_from_jobs(jobs, cur, now=now)

    def _model_of_key(self, key: str) -> Optional[str]:
        ids = self.registry.model_ids()
        parts = key.split("/")
        for mid in sorted(ids, key=len, reverse=True):
            if mid in parts or key.startswith(mid + "/"):
                return mid
        return None

    def memory(self, model: Optional[str] = None, request: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """GET /v1/memory: what the Mac has, what Shutter keeps back, what Shutter holds (each
        component resident or streamed) and, with `model`, whether that model's request fits now."""
        snap = self.guard.snapshot()
        s = snap["sample"]
        reserve = int(self.guard.headroom_bytes)
        free = max(0, int(s["available"]) - reserve)
        cap = None
        if self.guard.max_fraction is not None and s["total"]:
            cap = int(self.guard.max_fraction * s["total"])
            free = min(free, cap)
        pool = self.pool.stats()
        comps = [{"key": e["key"], "model": self._model_of_key(e["key"]), "size_bytes": int(e["size_bytes"]),
                  "residency": e.get("residency", "resident"), "in_use": bool(e.get("in_use", False)),
                  "pinned": bool(e["pinned"]), "idle_s": round(e["idle_s"], 1)} for e in pool["entries"]]
        out: dict[str, Any] = {
            "total": int(s["total"]), "available": int(s["available"]), "reserve": reserve,
            "reserve_auto": bool(self.headroom_auto), "free_for_models": free, "max_job_bytes": cap,
            "swap": int(s["swap_used"]), "pressure": s["pressure"],
            "held": int(pool["total_bytes"]),
            "resident_bytes": sum(c["size_bytes"] for c in comps if c["residency"] == "resident"),
            "streamed_bytes": sum(c["size_bytes"] for c in comps if c["residency"] == "streamed"),
            "components": comps,
            "protected": [{"name": p["name"], "busy": p["busy"], "running": p.get("running")} for p in snap["protected"]],
        }
        if model:
            out["model"] = self._model_fit(model, request or {}, free, comps)
        return out

    def _model_fit(self, model: str, extra: dict[str, Any], free: int, comps: list[dict[str, Any]]) -> dict[str, Any]:
        row: dict[str, Any] = {"id": model, "need_bytes": None, "warm_bytes": 0, "fits": None,
                               "short_by_bytes": None, "error": None}
        try:
            adapter = self.registry.adapter_for(model)
            req = JobRequest.from_dict({"model": model, **extra})
            params = dict(req.params)
            params.setdefault("mode", self._settings["mode"])
            params.setdefault("efficiency", self._settings["efficiency"])
            req.params = params
            est = adapter.estimate(_prepare(adapter, req))
        except Exception as e:
            row["error"] = str(e) if isinstance(e, (UnknownModel, AdapterUnavailable)) else f"{type(e).__name__}: {e}"
            return row
        keys, prefix = self._needed_keys(adapter, req)
        warm = sum(c["size_bytes"] for c in comps if self._is_needed(c["key"], keys, prefix))
        need = int(est.peak)
        short = max(0, need - warm - free)
        row.update({"need_bytes": need, "warm_bytes": int(warm), "fits": short == 0, "short_by_bytes": short})
        return row

    def save_upload(self, name: Optional[str], data: bytes, content_type: Optional[str] = None) -> dict[str, Any]:
        """POST /v1/files. Raises files.UploadError."""
        return _files.save_upload(self.config.work_dir, name, data, content_type,
                                  max_bytes=int(self.config.max_upload_mb * 1024 * 1024))

    def output_file(self, job_id: str) -> tuple[int, str]:
        """GET /v1/jobs/{id}/output: (200, path) or (status, error message)."""
        job = self.get(job_id)
        if job is None:
            return 404, f"no job {job_id}"
        if job.state != JobState.DONE:
            return 409, f"job {job_id} is {job.state.value}; it has no output yet"
        out = job.result.get("output") or job.request.output
        if not out or not isinstance(out, str):
            return 404, f"job {job_id} has no output file"
        if not os.path.isfile(out):
            return 404, f"the output file of job {job_id} is gone: {out}"
        return 200, out

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _copy(job: Job) -> Job:
        return Job.from_dict(job.to_dict())

    def _publish(self, kind: str, job: Optional[Job] = None, **data: Any) -> None:
        if job is not None:
            data.setdefault("state", job.state.value)
            if job.message and "message" not in data:
                data["message"] = job.message
        ev = Event(kind, job_id=job.id if job else None, data=data)
        if job is not None:
            self.joblog.record(ev)
        self.bus.publish(ev)

    def _wait(self, seconds: float) -> None:
        """Interruptible sleep: returns early on submit/cancel/resume/stop."""
        if self._sleep is not None:
            self._sleep(seconds)
            self._wake.clear()
            return
        self._wake.wait(max(0.0, seconds))
        self._wake.clear()

    def _render_busy(self) -> Optional[str]:
        if self._busy_re is None:
            return None
        try:
            procs = parse_ps(self._ps())
        except Exception:
            return None
        me = os.getpid()
        for pid, _rss, cmd in procs:
            if pid != me and self._busy_re.search(cmd):
                return RENDER_BUSY_MESSAGE
        return None

    def _needed_keys(self, adapter: Any, request: JobRequest) -> tuple[list[str], str]:
        keys: list[str] = []
        fn = getattr(adapter, "pool_keys", None)
        if callable(fn):
            try:
                keys = list(fn(request) or [])
            except Exception:
                keys = []
        return keys, f"{adapter.model_id}/"

    def _is_needed(self, key: str, keys: list[str], prefix: str) -> bool:
        """A pool entry belongs to this job's model when the adapter lists it in
        `pool_keys(request)`, or the model id is one of the key's '/'-separated parts
        (e.g. "dummy/dit", "longcat/<model id>/generator")."""
        return key in keys or key.startswith(prefix) or prefix[:-1] in key.split("/")

    def _free_unneeded(self, keys: list[str], prefix: str, *, preserve_held: bool = False) -> list[str]:
        freed = []
        for e in self.pool.stats()["entries"]:
            if preserve_held and e.get("held"):
                continue
            if e["pinned"] or e.get("in_use") or self._is_needed(e["key"], keys, prefix):
                continue
            self.pool.release(e["key"])
            freed.append(e["key"])
        return freed

    def _set_waiting(self, job: Job, reason: str) -> None:
        with self._lock:
            cur = self.store.get(job.id)
            if cur is None or cur.state not in (JobState.QUEUED, JobState.WAITING_MEMORY) or cur.cancel_requested:
                return
            changed = self._wait_reasons.get(job.id) != reason
            if cur.state != JobState.WAITING_MEMORY or cur.message != reason:
                cur.state = JobState.WAITING_MEMORY
                cur.message = reason
                self.store.update(cur)
            self._wait_reasons[job.id] = reason
        if changed:
            self._publish("job.waiting_memory", cur, reason=reason)

    def _chain_upscale(self, job: Job, adapter: Any) -> None:
        """Queue the optional Upscale step (params.upscale; shutter.core.upscale_chain) after a finished request.
        Called with self._lock held: only works out the follow-up requests; they are submitted after the lock."""
        try:
            from shutter.core import upscale_chain
            reqs = upscale_chain.follow_up(job, adapter, self.registry)
        except ValueError as e:
            job.result["upscale_error"] = str(e)
            return
        except Exception as e:      # pragma: no cover - never fail a finished request over its follow-up
            job.result["upscale_error"] = f"the upscale step could not be queued ({type(e).__name__})"
            return
        if reqs:
            self._pending_follow[job.id] = reqs

    def _finish(self, job: Job, state: JobState, message: str = "", kind: str = "") -> None:
        # Held across the stored update, wait-reason cleanup and publish/record so that a
        # concurrent delete_history cannot remove the row between the update and the event
        # (which would leave an orphaned log line after the joblog was forgotten).
        with self._lock:
            stored = self.store.get(job.id)
            if stored is None:
                return  # history was deleted while this request was ending: never resurrect it
            if is_load(job.request) and state == JobState.FAILED:
                self._load_errors[job.request.model] = message or "the model could not be loaded"
                self._load_error_details[job.request.model] = str((job.result or {}).get("error_detail") or "")
            job.state = state
            job.finished_at = time.time()
            job.message = message
            job.eta_s = None
            self._leases.pop(job.id, None)
            if state == JobState.CANCELLED and job.id in self._lease_expired:
                job.message = lease_message(self._lease_expired.pop(job.id))
            if state == JobState.DONE:
                job.progress = 1.0
            self.store.update(job)
            self._wait_reasons.pop(job.id, None)
            data: dict[str, Any] = {}
            if state == JobState.DONE:
                data["result"] = job.result
            self._telemetry_job(job, state, message)
            self._publish(kind or f"job.{state.value}", job, **data)

    def _telemetry_job(self, job: Job, state: JobState, message: str) -> None:
        """Count the request and report a failure (only while Help The Dev Improve is on; never raises)."""
        try:
            tel = self.telemetry
            if not tel.enabled or is_load(job.request) or state not in (JobState.DONE, JobState.FAILED):
                return
            tel.record_job(job.request.model, state == JobState.DONE)
            if state == JobState.FAILED:
                res = job.result or {}
                detail = str(res.get("error_detail") or "")
                etype = detail.split(":", 1)[0] if ":" in detail[:80] else ""
                tel.record_issue("request_failed", etype, message or detail, str(res.get("traceback") or ""),
                                 model_id=job.request.model)
        except Exception:
            pass

    def _idle_maintenance(self, force: bool = False) -> None:
        now = self.clock()
        if force or now - self._last_idle_check >= min(self.idle_check_s, max(1.0, self.config.idle_unload_s)):
            self._last_idle_check = now
            try:
                self.pool.evict_idle(self.config.idle_unload_s)
            except Exception as e:  # pragma: no cover
                self.worker_errors.append(f"evict_idle: {e!r}")
            self._relieve_idle_pressure()

    def _relieve_idle_pressure(self) -> list[str]:
        """With no request running, critical memory pressure unloads idle models (loaded on purpose or not): the
        Mac's other apps come first. Returns the keys unloaded."""
        if self._running is not None:
            return []
        try:
            if self.probe.sample().pressure != PRESSURE_CRITICAL:
                return []
        except Exception:
            return []
        freed = []
        for e in self.pool.stats()["entries"]:
            if e["pinned"] or e.get("in_use"):
                continue
            self.pool.release(e["key"])
            freed.append(e["key"])
        if freed:
            self.bus.publish(Event("memory.relieved", data={"unloaded": freed, "reason": "critical memory pressure"}))
        return freed

    # ------------------------------------------------------------------ worker

    def _worker(self) -> None:
        while not self._stopping.is_set():
            try:
                if self._paused:
                    self._idle_maintenance()
                    self._wait(min(1.0, self.idle_check_s))
                    continue
                job = self.store.next_queued()
                if job is None:
                    self._idle_maintenance()
                    self._wait(min(self.idle_check_s, max(0.05, self.config.idle_unload_s or 1.0)))
                    continue
                self._step(job)
            except Exception:  # the worker must never die
                self.worker_errors.append(traceback.format_exc())
                self._wait(0.5)

    def _step(self, job: Job) -> None:
        if job.cancel_requested or job.state == JobState.CANCELLED:
            return
        req = job.request
        try:
            adapter = self.registry.adapter_for(req.model)
            preq = _prepare(adapter, req)
            est = load_estimate(adapter, preq) if is_load(req) else adapter.estimate(preq)
        except (UnknownModel, AdapterUnavailable) as e:
            self._finish(job, JobState.FAILED, str(e))
            return
        except Exception as e:
            try:
                import sys as _sys
                print(f"shutter: estimate for {job.id} ({req.model}) failed: {type(e).__name__}: {e}\n"
                      f"{traceback.format_exc()[-4000:]}", file=_sys.stderr, flush=True)
            except Exception:
                pass
            job.result = {"error_detail": f"estimate failed: {type(e).__name__}: {e}"[:2000]}
            self._finish(job, JobState.FAILED, plain_error(e, model_name(req.model), is_load(req)))
            return

        # 1. another render running on this Mac?
        busy = self._render_busy()
        if busy:
            self._set_waiting(job, busy)
            self._wait(self.config.memory_poll_s)
            return

        # 2. memory guard (warm components this job reuses are already resident)
        keys, prefix = self._needed_keys(adapter, req)
        warm = sum(e["size_bytes"] for e in self.pool.stats()["entries"]
                   if self._is_needed(e["key"], keys, prefix))
        need = max(0, int(est.peak) - warm)
        # On borderline jobs reclaim idle weights before swap starts. Never relax the watchdog.
        if getattr(adapter, "family", "") in {"fasth3", "h3-image", "kromoss", "fish-drama3", "kandinsky-vsr"}:
            sample = self.probe.sample()
            idle = sum(int(e["size_bytes"]) for e in self.pool.stats()["entries"]
                       if not self._is_needed(e["key"], keys, prefix))
            if (need + 2 * GB > self.guard.budget(sample) or sample.pressure != "normal"
                    or (idle and idle + est.peak > sample.total // 2)):
                self._free_unneeded(keys, prefix, preserve_held=True)
                mx = _mlx()
                if mx is not None and hasattr(mx, "clear_cache"):
                    try:
                        mx.clear_cache()
                    except RuntimeError:
                        pass  # the admission guard still checks live memory below
        label = f"job {job.id} ({req.model})"
        d = self.guard.check(need, label)
        if not d.ok and self._free_unneeded(keys, prefix):
            d = self.guard.check(need, label)
        if not d.ok:
            self._set_waiting(job, d.reason)
            self._wait(self.config.memory_poll_s)
            return

        # 3. GPU locks: flock, then the shared mkdir dirs (all or nothing)
        if not self.gpu_lock.try_acquire(0):
            h = self.gpu_lock.holder() or {}
            who = h.get("label") or (h.get("raw") or "").strip() or "another process"
            self._set_waiting(job, f"GPU busy: {who}")
            self._wait(self.config.memory_poll_s)
            return
        reason = self.dir_locks.try_acquire()
        if reason is not None:
            self.gpu_lock.release()
            self._set_waiting(job, f"GPU busy: {reason}")
            self._wait(self.config.memory_poll_s)
            return

        failure: Optional[tuple[BaseException, str]] = None
        try:
            with self._lock:
                cur = self.store.get(job.id)
                if cur is None or cur.state not in (JobState.QUEUED, JobState.WAITING_MEMORY) or cur.cancel_requested:
                    return  # cancelled meanwhile
                job = cur
                job.state = JobState.RUNNING
                job.started_at = time.time()
                job.finished_at = None
                job.progress = 0.0
                job.stage = "starting"
                job.message = ""
                job.result = {}
                self._cancel.clear()
                self._abort_reason = None
                self._running = job
                self.store.update(job)
            try:
                self._run(job, adapter, est)
            except Exception as e:
                # The run raised before it could report anything (0.4.3: an output folder it cannot make).
                # Finish it after the locks are given back, so no request is ever left stored as `running`.
                failure = (e, traceback.format_exc()[-4000:])
        finally:
            with self._lock:
                self._running = None
                self._step_info.pop(job.id, None)
            self.dir_locks.release()
            self.gpu_lock.release()
            if self.config.idle_unload_s <= 0:
                self.pool.evict_idle(0)
            else:
                self._idle_maintenance(force=True)
        if failure is not None:
            self._fail_unfinished(job, *failure)

    def _fail_unfinished(self, job: Job, e: BaseException, tb: str = "") -> None:
        """End a request whose run raised outside its own error handling, so the stored row never stays
        `running` for ever. Before 0.4.4 a run that raised in its setup (e.g. an output folder that cannot be
        made, such as output "/vo/x.wav") was only recorded in `worker_errors`: the row kept the `running`
        state and the app showed "Working" until someone force-stopped it. A request that already ended is
        left exactly as it is."""
        detail = f"{type(e).__name__}: {e}"
        try:
            import sys as _sys
            print(f"shutter: job {job.id} ({job.request.model}) failed outside its run: {detail}\n{tb}",
                  file=_sys.stderr, flush=True)
        except Exception:
            pass
        with self._lock:
            stored = self.store.get(job.id)
            if stored is None or stored.state in FINISHED_STATES:
                return
            job.result = {"error_detail": detail[:2000], "traceback": tb}
            self._finish(job, JobState.FAILED, plain_error(e, model_name(job.request.model), is_load(job.request)))

    def _run(self, job: Job, adapter: Any, est: Any) -> None:
        req = job.request
        work_dir = Path(self.config.work_dir) / job.id
        work_dir.mkdir(parents=True, exist_ok=True)
        loading = is_load(req)
        if not req.output and not loading:
            ext = getattr(adapter, "extension", None) or ("png" if getattr(adapter, "kind", "video") == "image" else "mp4")
            req.output = os.path.join(self.config.output_dir, f"{job.id}.{ext}")
        if req.output:
            parent = Path(req.output).parent
            try:
                parent.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                why = str(e.strerror or e).strip().rstrip(".")
                raise OutputUnwritable(
                    f"Shuttrr cannot write the output file to {req.output}: the folder {parent} cannot be made "
                    f"({why}). Choose a path inside your home folder, or one the engine may write to.") from e

        base = self.guard.begin_run(req.model)
        peak = {"used": base.used, "swap": base.swap_used, "avail_min": base.available,
                "base_used": base.used, "own": 0}
        self._publish("job.started", job, estimate_peak=int(est.peak), model=req.model)

        stop_sampler = threading.Event()

        def take_sample(publish: bool) -> dict[str, Any]:
            s = self.probe.sample()
            peak["used"] = max(peak["used"], s.used)
            peak["swap"] = max(peak["swap"], s.swap_used)
            peak["avail_min"] = min(peak["avail_min"], s.available)
            if getattr(adapter, "family", "") != "dummy":
                v = _mlx_held()
                if v is not None:
                    peak["own"] = max(peak["own"], v)
            d = s.to_dict()
            if publish:
                self.bus.publish(Event("memory.sample", job_id=job.id, data={
                    "total": s.total, "available": s.available, "swap_used": s.swap_used,
                    "pressure": s.pressure, "used": s.used}))
            return d

        def sampler() -> None:
            while not stop_sampler.wait(self.sample_interval_s):
                try:
                    take_sample(True)
                except Exception:
                    pass

        sampler_t = threading.Thread(target=sampler, name="shutter-mem-sampler", daemon=True)
        sampler_t.start()

        t_start = self.clock()
        state = {"persist": t_start, "publish": 0.0, "watch": t_start, "stage": None}

        self._steprate.reset()
        eta = EtaTracker(self._decode_estimate(job), clock=self.clock)
        self._eta = eta

        def report(progress: float, stage: str = "") -> None:
            p = min(1.0, max(0.0, float(progress)))
            now = self.clock()
            st = parse_step(stage)
            if st is not None:
                self._steprate.update(*st)
            eta.update(stage or "", now)
            est = eta.estimate(now)
            with self._lock:
                job.progress = p
                job.stage = stage or job.stage
                if not job.cancel_requested:
                    job.eta_s = est["eta_s"]
                    job.eta_decode_known = est["decode_known"]
                if now - state["persist"] >= self.progress_persist_s or p >= 1.0:
                    state["persist"] = now
                    self.store.update(job)
            if stage != state["stage"] or now - state["publish"] >= 0.1 or p >= 1.0:
                state["publish"] = now
                state["stage"] = stage
                self._publish("job.progress", job, progress=p, stage=job.stage, eta_s=job.eta_s,
                              eta_decode_known=job.eta_decode_known)

        wd = {"relieve": False, "stop_at": None, "lock": threading.Lock(), "events": []}

        def relieve_now() -> None:
            """Step down without stopping: free MLX's cache and every idle model this job does not use."""
            mx = _mlx()
            try:
                if mx is not None:
                    mx.clear_cache()
            except Exception:
                pass
            try:  # only models this job does not use: dropping its own would make it load them again
                keys, prefix = self._needed_keys(adapter, req)
                self._free_unneeded(keys, prefix)
            except Exception:
                pass

        def own_now() -> Optional[int]:
            if getattr(adapter, "family", "") == "dummy":
                return None
            v = _mlx_held()
            if v is not None:
                peak["own"] = max(peak["own"], v)
            return v

        def watch_once() -> None:
            own = own_now()
            with wd["lock"]:
                action, why = self.guard.watch_step(own_bytes=own)
            if action == ACTION_RELIEVE and not wd["relieve"]:
                wd["relieve"] = True
                wd["events"].append({"t": round(self.clock() - t_start, 1), "action": "relieve", "why": why})
                self._publish("job.memory", job, action="relieve", reason=why)
            elif action == ACTION_STOP and not self._abort_reason:
                self._abort_reason = f"{STOP_BODY} ({why})"
                wd["stop_at"] = self.clock()
                wd["events"].append({"t": round(self.clock() - t_start, 1), "action": "stop", "why": why})
                self._publish("job.memory", job, action="stop", reason=why)
                self._cancel.set()

        def check_cancelled() -> None:
            if wd["relieve"]:
                wd["relieve"] = False
                relieve_now()
            if self._abort_reason:
                raise Cancelled(self._abort_reason)
            if self._cancel.is_set():
                if self._stopping.is_set():
                    raise _Shutdown("engine is shutting down")
                raise Cancelled("cancelled")
            now = self.clock()
            if now - state["watch"] >= self.watch_interval_s:
                state["watch"] = now
                watch_once()
                if self._abort_reason:
                    raise Cancelled(self._abort_reason)

        def emergency_exit() -> None:  # pragma: no cover - ends the process
            msg = protect_prefix() + (self._abort_reason or STOP_BODY) + " The engine restarted to free the memory."
            try:
                with self._lock:
                    job.state = JobState.FAILED
                    job.message = msg
                    job.finished_at = time.time()
                    job.result = {"watchdog": wd["events"]}
                    self.store.update(job)
            except Exception:
                pass
            try:
                self.dir_locks.release()
            except Exception:
                pass
            import sys as _sys
            print(f"shutter: {msg}", file=_sys.stderr, flush=True)
            os._exit(EMERGENCY_EXIT_CODE)

        stop_watch = threading.Event()

        def watchdog_thread() -> None:
            while not stop_watch.wait(self.watchdog_interval_s):
                try:
                    watch_once()
                    if wd["stop_at"] is not None and self.clock() - wd["stop_at"] >= self.emergency_s:
                        trouble = self.guard.watchdog.trouble(self.probe.sample())
                        if trouble and not stop_watch.is_set():
                            emergency_exit()
                except Exception:
                    pass

        watch_t = threading.Thread(target=watchdog_thread, name="shutter-watchdog", daemon=True)
        watch_t.start()

        # Hard cap: MLX may not grow past what was free when this job was admitted (plus what it already holds).
        mx = _mlx() if not getattr(adapter, "family", "") == "dummy" else None
        prev_limit = None
        cap_bytes = None
        metal_info = None
        if mx is not None and hasattr(mx, "set_memory_limit"):
            try:
                cap_bytes = _mlx_active() + admission_budget(base, self.guard.headroom_bytes)
                lim, metal_info = metal_clamp(int(max(cap_bytes, int(est.peak))))
                prev_limit = mx.set_memory_limit(lim)
            except Exception:
                prev_limit = None

        ctx = RunContext(
            models=self.pool, cache=self.cache, work_dir=work_dir, report=report,
            check_cancelled=check_cancelled, memory_sample=lambda: take_sample(False),
            settings={"job_id": job.id, "output": req.output, "home": self.config.home,
                      "headroom_bytes": self.guard.headroom_bytes,
                      "sleep": self._sleep},
            on_step=lambda info: self._step_info.update({job.id: dict(info)}),
        )
        t0 = time.perf_counter()
        outcome = None
        run_job = Job(request=_prepare(adapter, req), id=job.id, state=job.state, created_at=job.created_at,
                      started_at=job.started_at, node=job.node, client=job.client)
        try:
            if loading:
                warm = getattr(adapter, "warm", None)
                if not callable(warm):
                    raise LoadUnsupported(f"{model_name(req.model, getattr(adapter, 'family', ''))} loads when a "
                                          f"request needs it; it cannot be loaded ahead of time.")
                if job.cancel_requested or self._cancel.is_set():
                    raise Cancelled("cancelled before the model loaded")
                result = warm(run_job, ctx) or {}
                held = self._model_keys(req.model)
                for k in held:
                    self.pool.hold(k)
                result["loaded_keys"] = held
                result["loaded_bytes"] = int(sum(e["size_bytes"] for e in self.pool.stats()["entries"]
                                                 if e["key"] in held))
            else:
                if job.cancel_requested or self._cancel.is_set():
                    raise Cancelled("cancelled before the request started")
                result = adapter.run(run_job, ctx) or {}
                if metal_info is not None and isinstance(result, dict):
                    result.setdefault("metal_ceiling", metal_info)
            if self._abort_reason:  # adapter swallowed the Cancelled
                raise Cancelled(self._abort_reason)
            if (self._cancel.is_set() or job.cancel_requested) and not self._stopping.is_set():
                raise Cancelled("cancelled")
            note = ""
            if result.get("stepped_down_from") and result.get("rung"):
                try:
                    from shutter.core.modes import rung as _rung
                    note = (f"Ran in {_rung(str(result['rung']))['label']} (instead of "
                            f"{_rung(str(result['stepped_down_from']))['label']}) to fit the memory free right now.")
                except Exception:
                    note = f"Ran in a lower memory step ({result['rung']}) to fit the memory free right now."
            outcome = (JobState.DONE, note, dict(result))
        except _Shutdown:
            outcome = (JobState.QUEUED, "interrupted by shutdown; it will run again", {})
        except Cancelled:
            if self._abort_reason:
                outcome = (JobState.FAILED, protect_prefix() + self._abort_reason, {})
            else:
                outcome = (JobState.CANCELLED, "cancelled while running", {})
        except MemoryRefused as e:
            n = self._midrun_refusals.get(job.id, 0) + 1
            self._midrun_refusals[job.id] = n
            if n >= MAX_MIDRUN_REFUSALS:
                outcome = (JobState.FAILED, f"memory refused {n} times mid-run: {e.reason}", {})
            else:
                outcome = (JobState.WAITING_MEMORY, e.reason, {})
        except Exception as e:
            if self._abort_reason:  # e.g. an MLX allocation failed while the watchdog was stopping the job
                outcome = (JobState.FAILED, protect_prefix() + self._abort_reason, {})
            elif _is_oom(e):
                outcome = (JobState.FAILED, stop_message(), {"error_detail": f"{type(e).__name__}: {e}"[:2000]})
            else:
                detail = f"{type(e).__name__}: {e}"
                tb = traceback.format_exc()[-4000:]
                try:
                    import sys as _sys
                    print(f"shutter: {'load' if loading else 'job'} {job.id} ({req.model}) failed: {detail}\n{tb}",
                          file=_sys.stderr, flush=True)
                except Exception:
                    pass
                name = model_name(req.model, getattr(adapter, "family", ""))
                outcome = (JobState.FAILED, plain_error(e, name, loading),
                           {"error_detail": detail[:2000], "traceback": tb})
        finally:
            stop_sampler.set()
            stop_watch.set()
            if mx is not None and prev_limit is not None:
                try:
                    mx.set_memory_limit(int(prev_limit))
                except Exception:
                    pass
            try:
                take_sample(False)
            except Exception:
                pass
            self.guard.end_run()

        state_, message, result = outcome
        seconds = time.perf_counter() - t0
        result.setdefault("seconds", round(seconds, 3))
        adapter_peak = result.get("peak_bytes", result.get("peak_memory_bytes"))
        try:
            # the request's own peak: the adapter's figure, else (a failed or stopped run) the most MLX held
            # while it ran, else the Mac's growth; never the whole Mac's used memory (0.3.0 showed 12.8 GB)
            own_peak = peak["own"] if peak["own"] > 0 else max(0, peak["used"] - peak["base_used"])
            result["peak_bytes"] = int(adapter_peak) if adapter_peak is not None else int(own_peak)
        except (TypeError, ValueError):
            result["peak_bytes"] = int(max(0, peak["used"] - peak["base_used"]))
        if peak["own"] > 0:
            result["peak_memory_own_bytes"] = int(peak["own"])
        result["peak_memory"] = {"used_bytes": int(peak["used"]),
                                 "delta_bytes": int(peak["used"] - peak["base_used"]),
                                 "available_min": int(peak["avail_min"]),
                                 "swap_used_max": int(peak["swap"]),
                                 "swap_used_start": int(base.swap_used)}
        result["estimate_peak_bytes"] = int(est.peak)
        result["watchdog"] = {"events": wd["events"], "max_pressure": self.guard.watchdog.max_pressure,
                              "swap_growth_max_bytes": int(self.guard.watchdog.max_swap_growth),
                              "swap_growth_bytes": int(self.guard.watchdog.swap_soft_bytes),
                              "mlx_cap_bytes": int(cap_bytes) if cap_bytes else None}
        if state_ == JobState.DONE and not loading:
            result.setdefault("output", req.output)
        # Give the GPU back (and, after a protect-abort, every model) before the job's
        # final state is visible, so observers never see a finished job holding locks.
        self.dir_locks.release()
        self.gpu_lock.release()
        if state_ == JobState.FAILED and (message.startswith(protect_prefix()) or message.startswith(PROTECT_PREFIX)):
            self.pool.release_all()
        with self._lock:
            job.result = result
            if job.state == JobState.CANCELLED:             # force stopped: whatever the run ended with
                state_, message = JobState.CANCELLED, _force_stop.MESSAGE
            elif job.cancel_requested and state_ in (JobState.QUEUED, JobState.WAITING_MEMORY):
                state_, message = JobState.CANCELLED, "cancelled while running"     # never back to the queue
            if state_ in (JobState.QUEUED, JobState.WAITING_MEMORY):
                job.state = state_
                job.message = message
                job.started_at = None
                job.progress = 0.0
                job.stage = ""
                self.store.update(job)
                if state_ == JobState.WAITING_MEMORY:
                    self._wait_reasons[job.id] = message
                    self._publish("job.waiting_memory", job, reason=message)
                else:
                    self._publish("job.requeued", job)
            else:
                self._midrun_refusals.pop(job.id, None)
                if state_ == JobState.DONE and not loading:
                    self._chain_upscale(job, adapter)
                self._finish(job, state_, message)
        for follow in self._pending_follow.pop(job.id, []):
            with self._lock:
                if self.store.get(job.id) is None:
                    # history was deleted, including this request: do not queue an upscale
                    # for a request that no longer exists or recreate its stored row
                    break
            try:
                child = self.submit(follow, client=job.client)
                with self._lock:
                    if self.store.get(job.id) is not None:
                        job.result.setdefault("upscale_jobs", []).append(child.id)
                        job.result.setdefault("upscale_job", child.id)
                        self.store.update(job)
            except Exception as e:     # the first request is done either way; say why there is no upscale
                with self._lock:
                    if self.store.get(job.id) is not None:
                        job.result["upscale_error"] = str(e)
                        self.store.update(job)
        if state_ == JobState.DONE and not self.config.keep_work_dirs:
            wd = str(work_dir.resolve()) + os.sep
            paths = [req.output] + [v for v in result.values() if isinstance(v, str)]
            if not any(str(Path(p).resolve()).startswith(wd) for p in paths if p and os.sep in p):
                shutil.rmtree(work_dir, ignore_errors=True)
