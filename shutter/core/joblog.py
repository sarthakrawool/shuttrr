"""Per-request log for agents (GET /v1/jobs/{id}/log).

A short, in-memory timeline of what happened to each request: queued, waiting (and why), started, each new stage,
memory actions, cancel, the end and its error. Built from the engine's own events, so it costs nothing extra and
needs no worker changes. Kept for the most recent `max_jobs` requests, `max_lines` lines each; a restart forgets it
(the request itself, with its final message and result, stays in the job store).
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from typing import Any, Iterable, Optional

from shutter.types import Event

__all__ = ["JobLog"]

#: events that are not worth a log line (memory.sample arrives every few seconds while a request runs)
_SKIP = {"memory.sample"}
#: data keys copied into a line (the rest of an event's data stays on the event stream)
_KEEP = ("state", "stage", "progress", "message", "reason", "action", "model", "priority", "client",
         "estimate_peak", "eta_s")


class JobLog:
    def __init__(self, max_jobs: int = 500, max_lines: int = 400):
        self.max_jobs = max_jobs
        self.max_lines = max_lines
        self._lock = threading.Lock()
        self._logs: "OrderedDict[str, deque[dict[str, Any]]]" = OrderedDict()
        self._last_stage: dict[str, str] = {}

    def record(self, event: Event) -> None:
        jid = event.job_id
        if not jid or event.kind in _SKIP:
            return
        data = event.data or {}
        if event.kind == "job.progress":
            # one line per new stage, not one per progress tick
            stage = str(data.get("stage") or "")
            with self._lock:
                if self._last_stage.get(jid) == stage:
                    return
                self._last_stage[jid] = stage
        line: dict[str, Any] = {"ts": event.ts, "kind": event.kind}
        for k in _KEEP:
            if k in data and data[k] not in (None, ""):
                line[k] = data[k]
        res = data.get("result")
        if isinstance(res, dict) and res.get("output"):
            line["output"] = res["output"]
        with self._lock:
            q = self._logs.get(jid)
            if q is None:
                q = self._logs[jid] = deque(maxlen=self.max_lines)
                while len(self._logs) > self.max_jobs:
                    old, _ = self._logs.popitem(last=False)
                    self._last_stage.pop(old, None)
            else:
                self._logs.move_to_end(jid)
            q.append(line)

    def lines(self, job_id: str, since: Optional[float] = None) -> list[dict[str, Any]]:
        with self._lock:
            q = list(self._logs.get(job_id) or [])
        if since is not None:
            q = [ln for ln in q if ln["ts"] > since]
        return q

    def forget(self, job_ids: Iterable[str]) -> None:
        """Drop the in-memory logs of requests whose history rows were deleted."""
        with self._lock:
            for jid in job_ids:
                self._logs.pop(jid, None)
                self._last_stage.pop(jid, None)
