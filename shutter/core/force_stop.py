"""Force stop: end every request at once and make sure none of them runs again.

Waiting requests are cancelled in the store. The running one is stored as cancelled right away, so neither a restart
nor a late progress report can bring it back, and is asked to stop. If it is still inside the model after `grace_s`
(one long GPU call cannot be interrupted) the engine replaces itself with a fresh copy of the same process. The pid
stays the same, so the app, launchd or a terminal that started the engine keeps it.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any

from shutter.types import JobState

MESSAGE = "force stopped"
GRACE_S = 3.0


def restart_process(engine: Any) -> None:  # pragma: no cover - replaces the process
    try:
        engine.dir_locks.release()      # folders on disk: they would outlive this process image
    except Exception:
        pass
    try:
        engine.telemetry.engine_stopped()       # asked for, not a crash
    except Exception:
        pass
    print("shutter: a force-stopped request did not let go; restarting the engine", file=sys.stderr, flush=True)
    argv = sys.argv
    try:
        os.execv(argv[0], argv)                  # the shim's shebang re-runs the same command, same pid
    except OSError:
        try:
            os.execv(sys.executable, [sys.executable, argv[0], *argv[1:]])
        except OSError:
            from shutter.core.engine import EMERGENCY_EXIT_CODE
            os._exit(EMERGENCY_EXIT_CODE)        # the app starts an engine that exits with this code again


def force_stop_all(engine: Any, grace_s: float = GRACE_S) -> dict[str, Any]:
    """Cancel every request. {"stopped": ids, "restarting": True when one was running and may force a restart}."""
    stopped = []
    with engine._lock:
        run = engine._running
        pending = [JobState.QUEUED, JobState.WAITING_MEMORY, JobState.RUNNING]
        for job in engine.store.list(pending, limit=1_000_000):
            if run is not None and job.id == run.id:
                job = run
            job.state = JobState.CANCELLED
            job.cancel_requested = True
            job.finished_at = time.time()
            job.message = MESSAGE
            job.eta_s = None
            engine.store.update(job)
            engine._leases.pop(job.id, None)
            engine._lease_expired.pop(job.id, None)
            engine._wait_reasons.pop(job.id, None)
            engine._midrun_refusals.pop(job.id, None)
            stopped.append(job.id)
            engine._publish("job.cancelled", job)
        if run is not None:
            engine._cancel.set()
    engine._wake.set()
    if run is not None:
        def still_there() -> None:
            with engine._lock:
                stuck = engine._running is run
            if stuck:
                engine.restart_process()
        t = threading.Timer(grace_s, still_there)
        t.daemon = True
        t.start()
    return {"stopped": stopped, "restarting": run is not None}
