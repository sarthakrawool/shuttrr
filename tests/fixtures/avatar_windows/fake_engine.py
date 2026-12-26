"""In-process fake Shuttrr engine for browser acceptance tests.

Serves the production dashboard HTML and static assets straight from the repository, and
answers every /v1 route from in-memory fixtures (including job retry and per-job logs).
It never imports shutter.*, never loads a model, never touches a real Shuttrr home and
never submits a real job.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import queue
import threading
import time
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

GB = 1024**3


def _now() -> float:
    return time.time()


def _model_row(model_id: str, family: str, kind: str, name: str) -> dict:
    return {
        "id": model_id,
        "name": name,
        "family": family,
        "kind": kind,
        "group": model_id,
        "variant_label": "",
        "dir": f"/fake/models/{model_id}",
        "installed": True,
        "error": None,
        "state": "not_loaded",
        "loaded_bytes": 0,
        "loaded_gb": None,
        "loaded_residency": None,
        "held": False,
        "in_use": None,
        "load_request": None,
        "load_error": None,
        "load_error_detail": None,
        "waiting": None,
        "can_load": True,
        "load_hint": "",
    }


def fixture_models() -> list[dict]:
    """Models in deliberately non-Avatar-first API order.

    The Windows parity UI must prioritise the Avatar model; the Mac dashboard at the
    base commit shows the API order as-is, so both can be exercised from this fixture.
    """
    return [
        _model_row("z-image-turbo", "zimage", "image", "Z-Image Turbo"),
        _model_row("wan2.1-t2v-1.3b-8bit", "wan", "video", "Wan 2.1 T2V 1.3B (8-bit)"),
        _model_row("longcat-avatar-1.6-8bit", "longcat-avatar", "video", "LongCat Avatar 1.6 (8-bit)"),
    ]


def fixture_settings() -> dict:
    ladder = [
        {"id": "resident", "at": 0.0, "label": "Resident", "detail": "Keeps every block in memory", "identical": True},
        {"id": "split", "at": 0.25, "label": "Split", "detail": "Streams part of the weights", "identical": True},
        {"id": "staged", "at": 0.5, "label": "Staged", "detail": "Streams weights in stages", "identical": True},
        {"id": "stream_wide", "at": 0.75, "label": "Stream wide", "detail": "Narrower streaming window", "identical": True},
        {"id": "stream_tight", "at": 1.0, "label": "Stream tight", "detail": "Smallest memory window", "identical": True},
    ]
    return {
        "mode": "fast",
        "efficiency": 0.5,
        "rung": "resident",
        "ladder": ladder,
        "measured_for": None,
    }


def make_job(
    job_id: str,
    *,
    state: str = "queued",
    model: str = "longcat-avatar-1.6-8bit",
    prompt: str = "a person smiling at the camera",
    inputs: dict | None = None,
    seed: int = 42,
    priority: int = 0,
    client: str = "dashboard",
    params: dict | None = None,
    progress: float = 0.0,
    stage: str = "",
    message: str = "",
    result: dict | None = None,
) -> dict:
    created = _now()
    job = {
        "id": job_id,
        "state": state,
        "created_at": created,
        "started_at": None,
        "finished_at": None,
        "progress": progress,
        "stage": stage,
        "message": message,
        "eta_s": None,
        "eta_decode_known": True,
        "expected_s": None,
        "cancel_requested": False,
        "result": dict(result) if isinstance(result, dict) else result,
        "node": "local",
        "client": client,
        "request": {
            "model": model,
            "prompt": prompt,
            "negative_prompt": "",
            "width": None,
            "height": None,
            "frames": None,
            "duration_s": None,
            "fps": None,
            "steps": None,
            "guidance": None,
            "seed": seed,
            "inputs": dict(inputs or {}),
            "output": None,
            "priority": priority,
            "params": dict(params or {}),
        },
    }
    if state in ("running", "done", "failed", "cancelled"):
        job["started_at"] = created
    if state in ("done", "failed", "cancelled"):
        job["finished_at"] = created
    return job


class FakeEngine:
    """State + HTTP server for one browser acceptance test."""

    def __init__(self, dashboard: Path, static_dir: Path, *, png_bytes: bytes = b"", wav_bytes: bytes = b""):
        self.dashboard = Path(dashboard)
        self.static_dir = Path(static_dir)
        self.png_bytes = png_bytes
        self.wav_bytes = wav_bytes

        self.lock = threading.RLock()
        self.models: list[dict] = fixture_models()
        self.settings: dict = fixture_settings()
        self.jobs: dict[str, dict] = {}
        self.job_order: list[str] = []
        self.job_logs: dict[str, list[dict]] = {}
        self.uploads: dict[str, dict] = {}
        self.upload_order: list[str] = []
        self.requests: list[dict] = []
        self.submits: list[dict] = []
        self.job_seq = 0
        self.upload_seq = 0
        self.submit_error: tuple[int, dict] | None = None
        self.upload_error: tuple[int, dict] | None = None
        # Optional overrides for the per-model metadata routes the Windows dashboard may read.
        # When None both routes answer 404 so the missing-request-options / missing-estimate
        # fallback path is the default behaviour.
        self.options_response: tuple[int, dict] | None = None
        self.estimate_response: tuple[int, dict] | None = None
        self._paused = False
        self.output_bytes: bytes = png_bytes
        self.output_content_type = "image/png"
        self.output_filename = "result.png"
        self._subscribers: list[queue.Queue] = []
        self._closed = False

        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):  # keep test output quiet
                return

            def do_GET(self):
                fake._handle(self, "GET")

            def do_POST(self):
                fake._handle(self, "POST")

            def do_DELETE(self):
                fake._handle(self, "DELETE")

            def do_PATCH(self):
                fake._handle(self, "PATCH")

            def do_PUT(self):
                fake._handle(self, "PUT")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    # -- lifecycle ---------------------------------------------------------
    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self) -> None:
        with self.lock:
            self._closed = True
            for q in list(self._subscribers):
                q.put(None)
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- fixture controls --------------------------------------------------
    def add_job(self, job_id: str | None = None, **kwargs) -> dict:
        with self.lock:
            job_id = job_id or self._next_job_id()
            job = make_job(job_id, **kwargs)
            self.jobs[job_id] = job
            self.job_order.append(job_id)
            self.job_logs.setdefault(job_id, [])
            return job

    def transition(self, job_id: str, state: str, *, progress: float | None = None, stage: str | None = None,
                   message: str | None = None, result: dict | None = None, emit: bool = True) -> dict:
        """Move a fixture job to a new state and push the matching SSE event."""
        with self.lock:
            job = self.jobs[job_id]
            job["state"] = state
            if state == "running":
                if job.get("started_at") is None:
                    job["started_at"] = _now()
                if progress is not None:
                    job["progress"] = progress
                if stage is not None:
                    job["stage"] = stage
            if message is not None:
                job["message"] = message
            if result is not None:
                job["result"] = result
            if state in ("done", "failed", "cancelled"):
                job["finished_at"] = _now()
            if state == "done" and progress is None:
                job["progress"] = 1.0
            kind = {
                "running": "job.started",
                "done": "job.done",
                "failed": "job.failed",
                "cancelled": "job.cancelled",
                "queued": "job.queued",
            }.get(state, "job.updated")
            if emit:
                data = {"state": state, "progress": job.get("progress", 0.0), "stage": job.get("stage", ""),
                        "eta_s": job.get("eta_s"), "message": job.get("message", "")}
                self._emit_locked({"kind": kind, "job_id": job_id, "data": data})
            return job

    def progress(self, job_id: str, progress: float, stage: str = "", eta_s: float | None = None) -> None:
        with self.lock:
            job = self.jobs[job_id]
            job["state"] = "running"
            if job.get("started_at") is None:
                job["started_at"] = _now()
            job["progress"] = progress
            job["stage"] = stage
            if eta_s is not None:
                job["eta_s"] = eta_s
            self._emit_locked({"kind": "job.progress", "job_id": job_id,
                               "data": {"progress": progress, "stage": stage, "eta_s": job.get("eta_s")}})

    def emit(self, kind: str, job_id: str | None = None, data: dict | None = None) -> None:
        with self.lock:
            self._emit_locked({"kind": kind, "job_id": job_id, "data": data or {}})

    def last_submit(self) -> dict:
        with self.lock:
            assert self.submits, "no POST /v1/jobs was received"
            return self.submits[-1]

    def posted(self, path: str) -> list[dict]:
        with self.lock:
            return [r for r in self.requests if r["method"] == "POST" and r["path"] == path]

    def _next_job_id(self) -> str:
        self.job_seq += 1
        return f"job{self.job_seq:04d}"

    def _next_upload_id(self) -> str:
        self.upload_seq += 1
        return f"upload{self.upload_seq:04d}"

    def _emit_locked(self, event: dict) -> None:
        job_id = event.get("job_id")
        if job_id:
            data = event.get("data") or {}
            line = {"ts": _now(), "kind": event.get("kind", "")}
            for key in ("state", "progress", "stage", "eta_s", "message", "output"):
                if key in data and data[key] not in (None, ""):
                    line[key] = data[key]
            self.job_logs.setdefault(job_id, []).append(line)
        for q in list(self._subscribers):
            q.put(event)

    # -- request dispatch --------------------------------------------------
    def _handle(self, h: BaseHTTPRequestHandler, method: str) -> None:
        parsed = urlparse(h.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        length = int(h.headers.get("Content-Length") or 0)
        raw = h.rfile.read(length) if length else b""

        record = {"method": method, "path": path, "query": query, "headers": dict(h.headers), "raw": raw}
        with self.lock:
            self.requests.append(record)

        if method == "GET" and path == "/":
            self._send_file(h, self.dashboard, "text/html; charset=utf-8")
            return
        if method == "GET" and path.startswith("/static/"):
            rel = path[len("/static/"):]
            target = (self.static_dir / rel).resolve()
            try:
                target.relative_to(self.static_dir.resolve())
            except ValueError:
                self._send_json(h, 404, {"error": "not found"})
                return
            if not target.is_file():
                self._send_json(h, 404, {"error": "not found"})
                return
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if target.suffix == ".css":
                ctype = "text/css"
            elif target.suffix == ".woff2":
                ctype = "font/woff2"
            self._send_bytes(h, 200, target.read_bytes(), ctype)
            return

        if method == "GET" and path == "/v1/events":
            self._serve_events(h, query)
            return

        if path == "/v1/system" and method == "GET":
            self._send_json(h, 200, self._system())
            return
        if path == "/v1/models" and method == "GET":
            with self.lock:
                self._send_json(h, 200, {"models": [dict(m) for m in self.models]})
            return
        if path == "/v1/settings" and method == "GET":
            with self.lock:
                self._send_json(h, 200, dict(self.settings))
            return
        if path == "/v1/settings" and method == "POST":
            with self.lock:
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except ValueError:
                    body = {}
                if body.get("mode") in ("fast", "low_memory"):
                    self.settings["mode"] = body["mode"]
                if isinstance(body.get("efficiency"), (int, float)):
                    self.settings["efficiency"] = float(body["efficiency"])
                self._send_json(h, 200, dict(self.settings))
            return
        if path == "/v1/catalog" and method == "GET":
            self._send_json(h, 200, {"models": [], "restart_needed": False})
            return
        if path == "/v1/jobs" and method == "GET":
            self._send_json(h, 200, {"jobs": self._job_list(query)})
            return
        if path == "/v1/jobs" and method == "POST":
            self._submit(h, raw)
            return
        if path.startswith("/v1/jobs/"):
            self._job_route(h, method, path, query, raw)
            return
        if path == "/v1/files" and method == "POST":
            self._upload(h, raw, query)
            return
        if path.startswith("/v1/files/") and method == "GET":
            self._serve_upload(h, path[len("/v1/files/"):])
            return
        if path in ("/v1/queue/pause", "/v1/queue/resume") and method == "POST":
            paused = path.endswith("/pause")
            with self.lock:
                self._paused = paused
                self._emit_locked({"kind": "queue.paused" if paused else "queue.resumed", "data": {}})
            self._send_json(h, 200, {"paused": paused})
            return
        if path == "/v1/pool/release" and method == "POST":
            self._send_json(h, 200, {"released": []})
            return
        if path.startswith("/v1/models/") and path.endswith("/request-options") and method == "GET":
            mid = path[len("/v1/models/"): -len("/request-options")]
            with self.lock:
                response = self.options_response
            if response is None:
                response = (404, {"error": f"request options are not available for '{mid}'",
                                  "detail": f"request options are not available for '{mid}'"})
            self._send_json(h, response[0], response[1])
            return
        if path.startswith("/v1/models/") and path.endswith("/estimate") and method == "POST":
            mid = path[len("/v1/models/"): -len("/estimate")]
            with self.lock:
                response = self.estimate_response
            if response is None:
                response = (404, {"error": f"estimate is not available for '{mid}'",
                                  "detail": f"estimate is not available for '{mid}'"})
            self._send_json(h, response[0], response[1])
            return
        if path.startswith("/v1/models/") and method == "POST":
            mid = path[len("/v1/models/"):].split("/")[0]
            with self.lock:
                row = next((dict(m) for m in self.models if m["id"] == mid), None)
            if row is not None and path.endswith("/load"):
                with self.lock:
                    for m in self.models:
                        if m["id"] == mid:
                            m["state"] = "not_loaded"
                self._send_json(h, 202, {"model": row, "request": None})
                return
            self._send_json(h, 200, {"ok": True, "model": row})
            return
        if path == "/v1/memory" and method == "GET":
            self._send_json(h, 200, {
                "total": 64 * GB, "available": 40 * GB, "reserve": 0, "reserve_auto": True,
                "free_for_models": 40 * GB, "max_job_bytes": None, "swap": 0, "pressure": "normal",
                "held": 0, "resident_bytes": 0, "streamed_bytes": 0, "components": [], "protected": [],
            })
            return
        if path == "/v1/health" and method == "GET":
            self._send_json(h, 200, {"ok": True})
            return

        self._send_json(h, 404, {"error": "not found", "detail": f"fake engine has no route for {method} {path}"})

    def _system(self) -> dict:
        with self.lock:
            counts = {"queued": 0, "waiting_memory": 0, "running": 0, "done": 0, "failed": 0, "cancelled": 0}
            for j in self.jobs.values():
                if j["state"] in counts:
                    counts[j["state"]] += 1
            counts["paused"] = bool(self._paused)
            return {
                "version": "0.4.3-test",
                "memory": {
                    "total": 64 * GB, "available": 40 * GB, "swap_used": 0, "pressure": "normal",
                    "reserve": 0, "free_for_models": 40 * GB, "held": 0,
                    "components": [], "protected": [],
                },
                "guard": {
                    "headroom_bytes": 0, "headroom_auto": True,
                    "swap_growth_bytes": 256 * 1024 * 1024, "protected": [],
                },
                "pool": {"total_bytes": 0, "entries": []},
                "queue": counts,
                "gpu_lock": {"held": False, "holder": None, "ours": False, "path": "/fake/gpu.lock", "dirs": []},
                "settings": {"mode": self.settings["mode"], "efficiency": self.settings["efficiency"],
                             "rung": self.settings["rung"]},
            }

    def _job_list(self, query: dict) -> list[dict]:
        with self.lock:
            jobs = [self.jobs[i] for i in reversed(self.job_order)]
            state_filter = (query.get("state") or [None])[0]
            if state_filter:
                wanted = set(state_filter.split(","))
                jobs = [j for j in jobs if j["state"] in wanted]
            limit_raw = (query.get("limit") or [None])[0]
            if limit_raw:
                try:
                    jobs = jobs[: max(0, int(limit_raw))]
                except ValueError:
                    pass
            return [json.loads(json.dumps(j)) for j in jobs]

    def _submit(self, h: BaseHTTPRequestHandler, raw: bytes) -> None:
        with self.lock:
            error = self.submit_error
        if error:
            self._send_json(h, error[0], error[1])
            return
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            self._send_json(h, 400, {"error": "body must be JSON", "detail": "body must be JSON", "code": "bad_request"})
            return
        if not isinstance(body, dict) or not body.get("model"):
            self._send_json(h, 400, {"error": "model is required", "detail": "model is required", "code": "bad_request"})
            return
        with self.lock:
            self.submits.append(json.loads(json.dumps(body)))
            job_id = self._next_job_id()
            inputs = body.get("inputs") if isinstance(body.get("inputs"), dict) else {}
            job = make_job(
                job_id,
                state="queued",
                model=body["model"],
                prompt=body.get("prompt", ""),
                inputs=inputs,
                seed=body.get("seed", 42) if isinstance(body.get("seed"), int) else 42,
                priority=body.get("priority", 0) if isinstance(body.get("priority"), int) else 0,
                client=body.get("client", "dashboard"),
                params=body.get("params") if isinstance(body.get("params"), dict) else {},
            )
            if isinstance(body.get("negative_prompt"), str):
                job["request"]["negative_prompt"] = body["negative_prompt"]
            self.jobs[job_id] = job
            self.job_order.append(job_id)
            self.job_logs.setdefault(job_id, [])
            payload = json.loads(json.dumps(job))
            self._emit_locked({"kind": "job.queued", "job_id": job_id, "data": {"state": "queued"}})
        self._send_json(h, 201, payload)

    def _job_route(self, h: BaseHTTPRequestHandler, method: str, path: str, query: dict, raw: bytes) -> None:
        rest = path[len("/v1/jobs/"):]
        parts = rest.split("/")
        job_id = parts[0]
        tail = "/".join(parts[1:])
        with self.lock:
            job = self.jobs.get(job_id)
        if job is None:
            self._send_json(h, 404, {"error": f"unknown job {job_id}", "detail": f"unknown job {job_id}"})
            return
        if tail == "" and method == "GET":
            with self.lock:
                self._send_json(h, 200, json.loads(json.dumps(job)))
            return
        if tail == "" and method == "DELETE":
            with self.lock:
                if job["state"] in ("queued", "waiting_memory", "running"):
                    self.transition(job_id, "cancelled", message="cancelled by user")
                self._send_json(h, 200, json.loads(json.dumps(job)))
            return
        if tail == "output" and method == "GET":
            with self.lock:
                state = job["state"]
            if state != "done":
                self._send_json(h, 409, {"error": f"job {job_id} is {state}; it has no output yet"})
                return
            self._send_bytes(h, 200, self.output_bytes, self.output_content_type,
                             extra={"Content-Disposition": f'attachment; filename="{self.output_filename}"'})
            return
        if tail == "heartbeat" and method == "POST":
            self._send_json(h, 200, json.loads(json.dumps(job)))
            return
        if tail == "retry" and method == "POST":
            with self.lock:
                new_id = self._next_job_id()
                request = json.loads(json.dumps(job["request"]))
                request["output"] = None
                clone = make_job(
                    new_id,
                    state="queued",
                    model=request["model"],
                    prompt=request.get("prompt", ""),
                    inputs=request.get("inputs") if isinstance(request.get("inputs"), dict) else {},
                    seed=request.get("seed", 42),
                    priority=request.get("priority", 0),
                    client=job.get("client", "dashboard"),
                    params=request.get("params") if isinstance(request.get("params"), dict) else {},
                )
                clone["request"] = request
                self.jobs[new_id] = clone
                self.job_order.append(new_id)
                self.job_logs.setdefault(new_id, [])
                payload = json.loads(json.dumps(clone))
                self._emit_locked({"kind": "job.queued", "job_id": new_id, "data": {"state": "queued"}})
            self._send_json(h, 201, payload)
            return
        if tail == "log" and method == "GET":
            since_raw = (query.get("since") or ["0"])[0]
            try:
                since = float(since_raw)
            except (TypeError, ValueError):
                since = 0.0
            with self.lock:
                lines = [dict(line) for line in self.job_logs.get(job_id, []) if line["ts"] > since]
                state = job["state"]
                result = job.get("result") if isinstance(job.get("result"), dict) else {}
                error_detail = result.get("error_detail") or job.get("message") or None
            self._send_json(h, 200, {"state": state, "lines": lines, "error_detail": error_detail})
            return
        self._send_json(h, 404, {"error": "not found"})

    def _upload(self, h: BaseHTTPRequestHandler, raw: bytes, query: dict) -> None:
        with self.lock:
            error = self.upload_error
        if error:
            self._send_json(h, error[0], error[1])
            return
        ctype = h.headers.get("Content-Type", "")
        filename = None
        content = raw
        part_type = ctype
        if ctype.startswith("multipart/form-data"):
            try:
                header = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
                msg = BytesParser(policy=email_policy).parsebytes(header + raw)
                parts = [p for p in msg.iter_parts() if p.get_content_disposition() == "form-data"]
                file_part = None
                for p in parts:
                    if p.get_param("name", header="content-disposition") == "file" or p.get_filename():
                        file_part = p
                        break
                if file_part is None:
                    self._send_json(h, 400, {"error": "no file part", "detail": "no file part"})
                    return
                filename = file_part.get_filename() or "upload.bin"
                content = file_part.get_payload(decode=True) or b""
                part_type = file_part.get_content_type() or "application/octet-stream"
            except Exception as exc:  # malformed multipart is a client error
                self._send_json(h, 400, {"error": f"bad multipart: {exc}", "detail": str(exc)})
                return
        elif not raw:
            self._send_json(h, 400, {"error": "empty upload", "detail": "empty upload"})
            return
        else:
            filename = (query.get("name") or [None])[0] or h.headers.get("X-Filename") or "upload.bin"
            part_type = ctype or "application/octet-stream"
        if not content:
            self._send_json(h, 400, {"error": "empty upload", "detail": "empty upload"})
            return
        with self.lock:
            upload_id = self._next_upload_id()
            safe = Path(filename).name
            meta = {
                "id": upload_id,
                "path": f"/fake/work/uploads/{upload_id}/{safe}",
                "name": safe,
                "size": len(content),
                "content_type": part_type,
                "sha256": hashlib.sha256(content).hexdigest(),
                "created_at": _now(),
            }
            self.uploads[upload_id] = {"meta": meta, "content": content}
            self.upload_order.append(upload_id)
        self._send_json(h, 201, dict(meta))

    def _serve_upload(self, h: BaseHTTPRequestHandler, upload_id: str) -> None:
        with self.lock:
            item = self.uploads.get(upload_id)
        if not item:
            self._send_json(h, 404, {"error": "unknown upload"})
            return
        self._send_bytes(h, 200, item["content"], item["meta"]["content_type"])

    def _serve_events(self, h: BaseHTTPRequestHandler, query: dict) -> None:
        q: queue.Queue = queue.Queue()
        with self.lock:
            if self._closed:
                self._send_json(h, 503, {"error": "closing"})
                return
            self._subscribers.append(q)
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
            h.wfile.write(b": connected\n\n")
            h.wfile.flush()
            while True:
                try:
                    event = q.get(timeout=0.25)
                except queue.Empty:
                    if getattr(h, "_fake_closed", False):
                        break
                    continue
                if event is None:
                    break
                line = "data: " + json.dumps(event, separators=(",", ":")) + "\n\n"
                h.wfile.write(line.encode("utf-8"))
                h.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            with self.lock:
                if q in self._subscribers:
                    self._subscribers.remove(q)
            h.close_connection = True

    # -- response helpers --------------------------------------------------
    def _send_json(self, h: BaseHTTPRequestHandler, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send_bytes(h, status, body, "application/json")

    def _send_file(self, h: BaseHTTPRequestHandler, path: Path, ctype: str) -> None:
        try:
            body = path.read_bytes()
        except OSError:
            self._send_json(h, 500, {"error": "missing production asset"})
            return
        self._send_bytes(h, 200, body, ctype)

    def _send_bytes(self, h: BaseHTTPRequestHandler, status: int, body: bytes, ctype: str,
                    extra: dict | None = None) -> None:
        h.send_response(status)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            h.send_header(k, v)
        h.end_headers()
        try:
            h.wfile.write(body)
            h.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
