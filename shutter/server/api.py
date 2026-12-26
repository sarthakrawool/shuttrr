"""HTTP API (Starlette). Binds to 127.0.0.1 by default.

No auth on loopback. A non-loopback bind is refused unless `api_key` is configured; then
requests from non-loopback clients must send `Authorization: Bearer <api_key>` (or
`?key=<api_key>`, which the dashboard and EventSource use).
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import re
import os
import time
from pathlib import Path
from typing import Any, Optional

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from shutter.core.engine import Engine, LoadRefused, LoadUnsupported, SubmitError, UnloadRefused
from shutter.core.files import UploadError, content_type_for
from shutter.core.stats import client_label
from shutter.server import openai_images
from shutter.server import peers as peers_mod
from shutter.server.peers import PeerJobs
from shutter.types import LEGACY_INPUT_KEYS, JobRequest, JobState

__all__ = ["create_app", "check_bind", "is_loopback", "serve"]

DASHBOARD = Path(__file__).with_name("dashboard.html")
STATIC = Path(__file__).with_name("static")  # dashboard CSS + fonts (public, no auth)
HEARTBEAT_S = 15.0
RECENT_EVENTS = 50


def is_loopback(host: Optional[str]) -> bool:
    if not host:
        return False
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_bind(host: str, api_key: Optional[str]) -> None:
    """Refuse a non-loopback bind without an api key."""
    if not is_loopback(host) and not api_key:
        raise ValueError(
            f"refusing to listen on {host}: Shuttrr has no auth on loopback. Set \"api_key\" in "
            f"config.json to listen on other interfaces (clients then send Authorization: Bearer).")


#: the machine-readable `code` every native error carries (0.4.0), when the route gives no more specific one
ERROR_CODES = {400: "bad_request", 401: "unauthorized", 404: "not_found", 409: "conflict", 413: "too_large",
               500: "server_error", 504: "timeout"}
#: the longest a request may block in ?wait= (seconds)
MAX_WAIT_S = 600.0


def _err(status: int, msg: str, code: Optional[str] = None, **extra: Any) -> JSONResponse:
    return JSONResponse({"error": msg, "detail": msg, "code": code or ERROR_CODES.get(status, "error"), **extra},
                        status_code=status)


def _wait_seconds(request: Request) -> Optional[float]:
    """?wait=<seconds> (0..600). None when absent; raises ValueError on a bad value."""
    raw = request.query_params.get("wait")
    if raw in (None, ""):
        return None
    v = float(raw)
    if v != v or v < 0:
        raise ValueError("wait must be a number of seconds from 0 to 600")
    return min(v, MAX_WAIT_S)


_INT_FIELDS = ("seed", "priority")
_POS_INT_FIELDS = ("width", "height", "frames", "steps")
_NUM_FIELDS = ("duration_s", "fps", "guidance")
_STR_FIELDS = ("prompt", "negative_prompt", "output", "client") + LEGACY_INPUT_KEYS


def validate_submit(data: Any) -> Optional[str]:
    """Type checks of a POST /v1/jobs body (the engine checks values). None when fine. The daemon
    gives the same messages (daemon/src/engine.rs)."""
    if not isinstance(data, dict):
        return "body must be a JSON object with at least \"model\""
    if not data.get("model") or not isinstance(data.get("model"), str):
        return "\"model\" is required (a model id from GET /v1/models)"
    if "framing" in data and data["framing"] is not None and not isinstance(data["framing"], str):
        return "framing must be a string (it is passed to the model as params.framing)"
    if "params" in data and not isinstance(data["params"], dict):
        return "params must be an object"
    if "inputs" in data and data["inputs"] is not None:
        if not isinstance(data["inputs"], dict):
            return "inputs must be an object: {\"image\": path, \"audio\": path, ...}"
        for k, v in data["inputs"].items():
            if v is not None and not isinstance(v, str):
                return f"inputs.{k} must be a file path or an upload id"
    for k in _NUM_FIELDS:
        if data.get(k) is not None and (isinstance(data[k], bool) or not isinstance(data[k], (int, float))):
            return f"{k} must be a number"
    for k in _INT_FIELDS:
        if k in data and (isinstance(data[k], bool) or not isinstance(data[k], int)):
            return f"{k} must be an integer"
    for k in _POS_INT_FIELDS:
        if data.get(k) is not None and (isinstance(data[k], bool) or not isinstance(data[k], int)):
            return f"{k} must be an integer"
    for k in _STR_FIELDS:
        if data.get(k) is not None and not isinstance(data[k], str):
            return f"{k} must be a string"
    return None


def _job_json(job: Any) -> dict[str, Any]:
    # eta_s comes from the engine (measured step times + decode estimate, None until the first step is done;
    # core/eta.py). Before 0.2.11 it was elapsed x (1 - progress) / progress, which ran far too low.
    return job.to_dict()


class _IdempotencyKeys:
    """Idempotency-Key header on POST /v1/jobs: an agent that retries a submit (a timeout, a dropped connection)
    gets the request it already queued back instead of a second one. In memory, 24 hours, 5000 keys."""

    def __init__(self, ttl_s: float = 86400.0, max_keys: int = 5000):
        import collections
        import threading
        self.ttl_s, self.max_keys = ttl_s, max_keys
        self._keys: "collections.OrderedDict[str, tuple[str, float]]" = collections.OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[str]:
        now = time.time()
        with self._lock:
            v = self._keys.get(key)
            if v is None or now - v[1] > self.ttl_s:
                self._keys.pop(key, None)
                return None
            return v[0]

    def put(self, key: str, job_id: str) -> None:
        with self._lock:
            self._keys[key] = (job_id, time.time())
            self._keys.move_to_end(key)
            while len(self._keys) > self.max_keys:
                self._keys.popitem(last=False)


class _AuthMiddleware:
    """Pure ASGI (keeps SSE streaming and disconnect detection intact)."""

    def __init__(self, app: Any, api_key: Optional[str], seen: Any = None):
        self.app = app
        self.api_key = api_key
        self.seen = seen  # called with the X-Shutter-Client header of every API request

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if self.api_key and scope["type"] == "http" and not scope["path"].startswith("/static/"):
            request = Request(scope)
            client = request.client.host if request.client else None
            if not is_loopback(client):
                auth = request.headers.get("authorization", "")
                token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                token = token or request.query_params.get("key", "")
                if not hmac.compare_digest(token.encode(), self.api_key.encode()):
                    resp = _err(401, "missing or wrong API key (Authorization: Bearer ...)", "unauthorized")
                    await resp(scope, receive, send)
                    return
        if self.seen is not None and scope["type"] == "http":
            for k, v in scope.get("headers") or []:
                if k == b"x-shutter-client":
                    try:
                        self.seen(client_label(v.decode("utf-8", "replace")))
                    except Exception:
                        pass
                    break
        await self.app(scope, receive, send)


def create_app(engine: Engine, api_key: Optional[str] = None) -> Starlette:
    if api_key is None:
        api_key = getattr(engine.config, "api_key", None)
    idem = _IdempotencyKeys()
    peers = PeerJobs(engine)

    async def system(request: Request) -> Response:
        return JSONResponse(await asyncio.to_thread(engine.system))

    async def _await_job(job_id: str, wait: float) -> Any:
        """?wait=: like engine.wait, but holds a worker thread for at most a second at a time, so many agents
        long-polling at once never starve the other routes of threads."""
        job = await asyncio.to_thread(engine.get, job_id)
        if job is None or job.state.value in ("done", "failed", "cancelled") or wait <= 0:
            return job
        deadline = time.monotonic() + wait
        sub = engine.bus.subscribe(maxlen=200)
        try:
            job = await asyncio.to_thread(engine.get, job_id)
            while job is not None and job.state.value not in ("done", "failed", "cancelled"):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                ev = await asyncio.to_thread(sub.get, min(left, 1.0))
                if ev is None or ev.job_id == job_id:
                    job = await asyncio.to_thread(engine.get, job_id)
        finally:
            sub.close()
        return job

    def _models() -> list[dict[str, Any]]:
        """GET /v1/models rows plus, for agents, which package (quant) of a model each row is: `group` (the model
        a row is a package of, e.g. "fasth3") and `variant_label` (e.g. "4-bit"), from the catalog."""
        from shutter.core import catalog as cat
        rows = engine.models()
        for r in rows:
            e = cat.CATALOG.get(r["id"]) or {}
            r.setdefault("group", e.get("group") or r["id"])
            r.setdefault("variant_label", e.get("variant_label") or "")
        return rows

    async def models(request: Request) -> Response:
        rows = await asyncio.to_thread(_models)
        q = request.query_params
        if q.get("state"):
            want = {x.strip() for x in q["state"].split(",") if x.strip()}
            rows = [r for r in rows if r.get("state") in want]
        if q.get("kind"):
            rows = [r for r in rows if r.get("kind") == q["kind"]]
        return JSONResponse({"models": rows})

    async def get_model(request: Request) -> Response:
        mid = request.path_params["model_id"]
        rows = await asyncio.to_thread(_models)
        row = next((r for r in rows if r["id"] == mid), None)
        if row is None:
            return _err(404, f"unknown model '{mid}' (GET /v1/models lists them)")
        return JSONResponse(row)

    async def load_model(request: Request) -> Response:
        mid = request.path_params["model_id"]
        wait = False
        body = await request.body()
        if body.strip():
            try:
                data = json.loads(body)
            except ValueError:
                return _err(400, "body must be JSON")
            if isinstance(data, dict):
                wait = bool(data.get("wait", False))
        try:
            job = await asyncio.to_thread(engine.load_model, mid, _client_of(request), wait)
        except LoadUnsupported as e:
            return _err(409, str(e), "load_unsupported")
        except SubmitError as e:
            return _err(404, str(e))
        except LoadRefused as e:
            return JSONResponse({"error": str(e), "detail": str(e), "code": "load_refused", "refused": e.info},
                                status_code=409)
        rows = await asyncio.to_thread(engine.models)
        row = next((r for r in rows if r["id"] == mid), None)
        return JSONResponse({"model": row, "request": job.to_dict()}, status_code=202)

    async def unload_model(request: Request) -> Response:
        mid = request.path_params["model_id"]
        try:
            released = await asyncio.to_thread(engine.unload_model, mid)
        except SubmitError as e:
            return _err(404, str(e))
        except UnloadRefused as e:
            return _err(409, str(e), "unload_refused")
        rows = await asyncio.to_thread(engine.models)
        row = next((r for r in rows if r["id"] == mid), None)
        return JSONResponse({"model": row, "released": released})

    def _client_of(request: Request, body_value: Any = None) -> Optional[str]:
        return client_label(body_value, request.headers.get("x-shutter-client"),
                            request.headers.get("user-agent"))

    async def submit(request: Request) -> Response:
        try:
            body = await request.body()
            data = json.loads(body or b"null")
        except (ValueError, UnicodeDecodeError):
            return _err(400, "body must be JSON")
        bad = validate_submit(data)
        if bad:
            return _err(400, bad)
        try:
            wait = _wait_seconds(request)
        except ValueError:
            return _err(400, "wait must be a number of seconds from 0 to 600")
        client = _client_of(request, data.pop("client", None))
        key = (request.headers.get("idempotency-key") or "").strip()[:200]
        replay = idem.get(key) if key else None
        if replay is not None:
            job = await asyncio.to_thread(engine.get, replay)
            if job is not None:
                if wait:
                    job = await _await_job(job.id, wait) or job
                return JSONResponse(_job_json(job), status_code=200, headers={"Idempotent-Replay": "true"})
        try:
            req = JobRequest.from_dict(data)
            job = await asyncio.to_thread(engine.submit, req, client)
        except SubmitError as e:
            return _err(400, str(e))
        except (TypeError, ValueError) as e:
            return _err(400, f"bad job request: {e}")
        if key:
            idem.put(key, job.id)
        if wait:
            job = await _await_job(job.id, wait) or job
        return JSONResponse(_job_json(job), status_code=201)

    async def job_output(request: Request) -> Response:
        status, val = await asyncio.to_thread(engine.output_file, request.path_params["job_id"])
        if status != 200:
            return _err(status, val)
        return FileResponse(val, media_type=content_type_for(val), filename=os.path.basename(val))

    async def upload(request: Request) -> Response:
        ctype = request.headers.get("content-type", "")
        try:
            if ctype.lower().startswith("multipart/form-data"):
                form = await request.form()
                part = form.get("file")
                if part is None or isinstance(part, str):
                    part = next((v for _, v in form.multi_items() if not isinstance(v, str)), None)
                if part is None:
                    return _err(400, "multipart upload needs a file part (field name \"file\")")
                data = await part.read()
                name, ptype = part.filename, part.content_type
            else:
                data = await request.body()
                name = request.query_params.get("name") or request.headers.get("x-filename")
                ptype = ctype or None
        except Exception as e:  # malformed multipart, part too large
            return _err(400, f"bad upload: {e}")
        try:
            info = await asyncio.to_thread(engine.save_upload, name, data, ptype)
        except UploadError as e:
            return _err(413 if "limit" in str(e) else 400, str(e))
        return JSONResponse(info, status_code=201)

    async def memory(request: Request) -> Response:
        q = request.query_params
        extra: dict[str, Any] = {}
        for k in ("width", "height", "frames", "steps"):
            if q.get(k):
                try:
                    extra[k] = int(q[k])
                except ValueError:
                    return _err(400, f"{k} must be an integer")
        return JSONResponse(await asyncio.to_thread(engine.memory, q.get("model") or None, extra))

    async def clients(request: Request) -> Response:
        return JSONResponse(engine.clients.list())

    async def list_jobs(request: Request) -> Response:
        q = request.query_params
        try:
            limit = int(q.get("limit", "200"))
        except ValueError:
            return _err(400, "limit must be an integer")
        states = None
        if q.get("state"):
            try:
                states = [JobState(s.strip()) for s in q["state"].split(",") if s.strip()]
            except ValueError:
                return _err(400, "state must be one of: " + ", ".join(s.value for s in JobState))
        own = await asyncio.to_thread(engine.list, states, max(1, min(limit, 1000)))
        jobs_json = [_job_json(j) for j in own]
        # 0.4.5: also show the progress of jobs on other local Shuttrr servers (a second
        # SHUTTER_HOME on another port, docs/API.md "Local peers"). Own jobs win, peer jobs are
        # display-only, ?peers=0 turns the merge off. A fetch that carries the peers header
        # comes from another server and lists own jobs only, so peers cannot ask each other
        # for their peers' jobs in a loop.
        merge_on = q.get("peers", "1").lower() not in ("0", "false", "no") \
            and request.headers.get(peers_mod.PEER_HEADER.lower()) != "1"
        if merge_on:
            jobs_json = await asyncio.to_thread(
                peers.merge, jobs_json, states=None if states is None else [s.value for s in states],
                limit=1000)
        return JSONResponse({"jobs": jobs_json})

    async def get_job(request: Request) -> Response:
        jid = request.path_params["job_id"]
        engine.renew_lease(jid)   # a client that polls its request keeps its lease alive
        try:
            wait = _wait_seconds(request)
        except ValueError:
            return _err(400, "wait must be a number of seconds from 0 to 600")
        if wait:
            job = await _await_job(jid, wait)
            engine.renew_lease(jid)
        else:
            job = await asyncio.to_thread(engine.get, jid)
        if job is None:
            peer = await asyncio.to_thread(peers.get, jid)   # running on another local server
            if peer is not None:
                return JSONResponse(peer)
            return _err(404, f"no job {request.path_params['job_id']}")
        return JSONResponse(_job_json(job))

    async def heartbeat(request: Request) -> Response:
        jid = request.path_params["job_id"]
        renewed = engine.renew_lease(jid)
        job = await asyncio.to_thread(engine.get, jid)
        if job is None:
            return _err(404, f"no job {jid}")
        return JSONResponse({**_job_json(job), "lease_renewed": renewed})

    async def cancel_job(request: Request) -> Response:
        job = await asyncio.to_thread(engine.cancel, request.path_params["job_id"])
        if job is None:
            peer = await asyncio.to_thread(peers.cancel, request.path_params["job_id"])
            if peer is not None:
                return JSONResponse(peer)    # it runs on another local server: cancel it there
            return _err(404, f"no job {request.path_params['job_id']}")
        return JSONResponse(_job_json(job))

    async def delete_history(request: Request) -> Response:
        body = await request.body()
        try:
            data = json.loads(body) if body.strip() else None
        except (ValueError, UnicodeDecodeError):
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, 'body must be {"all": true} or {"ids": ["<request id>", ...]}')
        extra = set(data) - {"all", "ids"}
        if extra:
            return _err(400, f"unexpected field: {sorted(extra)[0]} (send either all or ids)")
        if ("all" in data) == ("ids" in data):
            return _err(400, 'send either {"all": true} or {"ids": ["<request id>", ...]}')
        if "all" in data:
            if data["all"] is not True:
                return _err(400, '"all" must be true')
            ids = None
            all_finished = True
        else:
            ids = data["ids"]
            if not isinstance(ids, list) or not ids or not all(isinstance(x, str) and x.strip() for x in ids):
                return _err(400, '"ids" must be a non-empty list of request ids')
            all_finished = False
        try:
            res = await asyncio.to_thread(engine.delete_history, ids, all_finished)
        except Exception as e:
            return _err(500, f"could not delete request history: {type(e).__name__}: {e}")
        return JSONResponse(res)

    async def pause(request: Request) -> Response:
        engine.pause()
        return JSONResponse({"paused": True})

    async def force_stop(request: Request) -> Response:
        return JSONResponse(await asyncio.to_thread(engine.force_stop_all))

    async def resume(request: Request) -> Response:
        engine.resume()
        return JSONResponse({"paused": False})

    async def get_settings(request: Request) -> Response:
        return JSONResponse(await asyncio.to_thread(engine.settings))

    async def post_settings(request: Request) -> Response:
        body = await request.body()
        try:
            data = json.loads(body) if body.strip() else {}
        except (ValueError, UnicodeDecodeError):
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, 'body must be a JSON object: {"mode"?, "efficiency"?}')
        mode, eff = data.get("mode"), data.get("efficiency")
        if mode is not None and not isinstance(mode, str):
            return _err(400, "mode must be one of: fast, adaptive, low_memory")
        if eff is not None and (isinstance(eff, bool) or not isinstance(eff, (int, float))):
            return _err(400, "efficiency must be a number from 0 to 1")
        try:
            return JSONResponse(await asyncio.to_thread(engine.update_settings, mode, eff))
        except SubmitError as e:
            return _err(400, str(e))
        except (OSError, ValueError) as e:
            return _err(500, f"could not save the settings: {e}")

    async def get_telemetry(request: Request) -> Response:
        return JSONResponse(await asyncio.to_thread(engine.telemetry.status))

    async def post_telemetry(request: Request) -> Response:
        """{"enabled": bool} turns Help The Dev Improve on or off (and marks it asked); {"asked": true} only marks
        the question as seen. {"send_now": true} sends what is collected now (tests and "Send Now")."""
        body = await request.body()
        try:
            data = json.loads(body) if body.strip() else {}
        except (ValueError, UnicodeDecodeError):
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, 'body must be a JSON object: {"enabled"?, "asked"?}')
        enabled = data.get("enabled")
        if enabled is not None and not isinstance(enabled, bool):
            return _err(400, "enabled must be true or false")
        try:
            out = await asyncio.to_thread(engine.telemetry.set, enabled, bool(data.get("asked")))
        except (OSError, ValueError) as e:
            return _err(500, f"could not save the setting: {e}")
        if data.get("send_now"):
            out = dict(out, send=await asyncio.to_thread(engine.telemetry.send_now, True))
            out.update(last_payload=engine.telemetry.status()["last_payload"],
                       last_sent_at=engine.telemetry.status()["last_sent_at"])
        return JSONResponse(out)

    async def post_app_crash(request: Request) -> Response:
        """The app reports its own crash (already scrubbed; scrubbed again here). Kept only while it is on."""
        body = await request.body()
        try:
            data = json.loads(body) if body.strip() else {}
        except (ValueError, UnicodeDecodeError):
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, "body must be a JSON object")
        frames = data.get("frames") if isinstance(data.get("frames"), list) else []
        queued = await asyncio.to_thread(
            engine.telemetry.record_issue, "app_crash", str(data.get("exception") or "")[:120],
            str(data.get("signal") or "")[:120], "\n".join(str(f)[:200] for f in frames[:16]),
            "", {"app_version": str(data.get("app_version") or "")[:20], "macos_reported": str(data.get("macos") or "")[:20],
                  "build_uuid": re.sub(r"[^0-9A-Fa-f-]", "", str(data.get("build_uuid") or ""))[:36]})
        return JSONResponse({"queued": bool(queued)})

    async def release(request: Request) -> Response:
        key = None
        body = await request.body()
        if body.strip():
            try:
                data = json.loads(body)
            except ValueError:
                return _err(400, "body must be JSON")
            if isinstance(data, dict):
                key = data.get("key")
            if key is not None and not isinstance(key, str):
                return _err(400, "key must be a string or null")
        released = await asyncio.to_thread(engine.release, key)
        return JSONResponse({"released": released})

    async def events(request: Request) -> Response:
        try:
            max_events = int(request.query_params.get("max_events", "0"))
            recent_n = int(request.query_params.get("recent", str(RECENT_EVENTS)))
        except ValueError:
            return _err(400, "max_events and recent must be integers")
        only_job = request.query_params.get("job") or None
        kinds = {k.strip() for k in (request.query_params.get("kinds") or "").split(",") if k.strip()}

        def wanted(ev: Any) -> bool:
            if only_job is not None and ev.job_id != only_job:
                return False
            if kinds and ev.kind not in kinds and not any(k.endswith(".*") and ev.kind.startswith(k[:-1])
                                                          for k in kinds):
                return False
            return True

        sub = engine.bus.subscribe(maxlen=500)
        recent = [e for e in engine.bus.recent(recent_n) if wanted(e)]
        seen = {id(e) for e in recent}

        async def stream():
            sent = 0
            last_beat = time.monotonic()
            try:
                yield ": shutter events\n\n"
                for ev in recent:
                    yield f"data: {json.dumps(ev.to_dict())}\n\n"
                    sent += 1
                    if max_events and sent >= max_events:
                        return
                while True:
                    if await request.is_disconnected():
                        return
                    ev = await asyncio.to_thread(sub.get, 1.0)
                    if ev is not None:
                        if id(ev) in seen:
                            seen.discard(id(ev))
                            continue
                        if not wanted(ev):
                            ev = None
                    if ev is not None:
                        yield f"data: {json.dumps(ev.to_dict())}\n\n"
                        sent += 1
                        if max_events and sent >= max_events:
                            return
                    if time.monotonic() - last_beat >= HEARTBEAT_S:
                        last_beat = time.monotonic()
                        yield ": heartbeat\n\n"
            except asyncio.CancelledError:
                return
            finally:
                sub.close()

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # -- model downloads (docs/INSTALL.md). The download is its own process; these only start, stop and read it.
    def _catalog() -> dict[str, Any]:
        from shutter.core import catalog as cat
        from shutter.core.config import Config

        rows = cat.catalog_rows(engine.config)
        known = getattr(engine.config, "models", {})
        if any((r["download"] or {}).get("state") == "done" and r["id"] not in known for r in rows):
            fresh = Config.load(engine.config.path)      # a download finished: pick the new model up
            engine.config.models = fresh.models
            engine.config.default_mode = fresh.default_mode
            engine.config.default_efficiency = fresh.default_efficiency
            rows = cat.catalog_rows(engine.config)
        return {"models": rows}

    async def get_catalog(request: Request) -> Response:
        return JSONResponse(await asyncio.to_thread(_catalog))

    def _installed_update(mid: str) -> bool:
        from shutter.core import catalog as cat
        from shutter.core.config import Config
        spec = (Config.load(engine.config.path).models or {}).get(mid) or {}
        if not spec.get("dir"):
            return False
        folder = Path(os.path.expanduser(spec["dir"]))
        e = cat.CATALOG[mid]
        return cat.is_complete(folder, e) and cat.update_for(folder, e, spec.get("options")) is not None

    async def start_download(request: Request) -> Response:
        import subprocess
        import sys

        from shutter.core import catalog as cat

        mid = request.path_params["model_id"]
        if mid not in cat.CATALOG:
            return _err(404, f"unknown model '{mid}'")
        total = cat.total_memory()
        fit = cat.classify_fit(mid, total) if total else {"level": "unknown"}
        if fit["level"] == "no_fit" and request.query_params.get("force") not in ("1", "true"):
            return _err(409, f"{cat.CATALOG[mid]['name']} does not fit this Mac. {fit['reason']}")
        local = await asyncio.to_thread(cat.find_on_disk, engine.config, mid)
        if local is not None and await asyncio.to_thread(_installed_update, mid):
            local = None       # installed, but missing a part this Shuttrr offers (e.g. the Smooth VAE): fetch it
        if local is None and not await asyncio.to_thread(cat.remote_ready, mid):
            return _err(409, f"{cat.CATALOG[mid]['name']} is not ready to download yet: its files are still uploading.")
        # a model under its own licence (Fish Audio Drama 3) downloads only after the person accepts it
        if cat.CATALOG[mid].get("licence") and not cat.licence_accepted(engine.config, mid):
            if request.query_params.get("accept_licence") not in ("1", "true"):
                lic = cat.CATALOG[mid]["licence"]
                return JSONResponse({"error": f"Accept the {lic['name']} first.",
                                     "detail": f"Accept the {lic['name']} first.", "code": "licence_required",
                                     "licence": lic}, status_code=409)
            await asyncio.to_thread(cat.accept_licence, engine.config, mid)
        if local is not None:
            # the files are already on this Mac: register them (linking from another Shuttrr home), no download
            try:
                await asyncio.to_thread(cat.use_local, mid, engine.config)
            except cat.DownloadError as e:
                return _err(409, str(e))
            return JSONResponse(await asyncio.to_thread(_catalog), status_code=202)
        await _spawn_download(mid)
        return JSONResponse(await asyncio.to_thread(_catalog), status_code=202)

    async def _spawn_download(mid: str) -> bool:
        """Start `shutter download <mid>` in its own process unless one is running. True when one was started."""
        import subprocess
        import sys

        from shutter.core import catalog as cat
        st = cat.read_state(engine.config, mid)
        if st and st.get("state") in cat.RUNNING:      # downloading, or converting a Wan download
            return False
        env = dict(os.environ, SHUTTER_HOME=str(engine.config.home))
        with open(os.path.join(engine.config.home, "download.log"), "ab") as log:
            subprocess.Popen([sys.executable, "-m", "shutter.cli", "download", mid, "--quiet"], env=env,
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        for _ in range(20):                          # let it write its first progress line
            await asyncio.sleep(0.1)
            st = cat.read_state(engine.config, mid)
            if st and st.get("pid") and st.get("state") in cat.RUNNING + ("failed", "done"):
                break
        return True

    async def stop_download(request: Request) -> Response:
        from shutter.core import catalog as cat

        mid = request.path_params["model_id"]
        if mid not in cat.CATALOG:
            return _err(404, f"unknown model '{mid}'")
        cat.cancel(mid, engine.config)
        await asyncio.sleep(0.3)
        return JSONResponse(await asyncio.to_thread(_catalog))

    # ---- request options, estimates and the person's own defaults (docs/REQUEST_OPTIONS.md)
    def _ro_call(fn, mid, *args):
        from shutter.core import request_options as ro
        try:
            return 200, fn(engine.config, mid, *args)
        except KeyError:
            return 404, f"unknown model '{mid}'"
        except ro.OptionsError as e:
            return 400, str(e)

    async def _json_body(request: Request) -> Any:
        body = await request.body()
        return json.loads(body) if body.strip() else {}

    async def get_request_options(request: Request) -> Response:
        from shutter.core import request_options as ro
        code, val = await asyncio.to_thread(_ro_call, ro.request_options, request.path_params["model_id"])
        return JSONResponse(val) if code == 200 else _err(code, val)

    async def post_estimate(request: Request) -> Response:
        from shutter.core import request_options as ro
        try:
            data = await _json_body(request)
        except ValueError:
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, "body must be a JSON object")
        code, val = await asyncio.to_thread(_ro_call, ro.estimate, request.path_params["model_id"], data)
        return JSONResponse(val) if code == 200 else _err(code, val)

    def _apply_options(mid: str) -> None:
        """Give the running adapter the saved options (the config file is the source)."""
        saved = type(engine.config).load(engine.config.path).models.get(mid)
        if saved is not None:
            engine.config.models[mid] = saved
        try:
            ad = engine.registry._adapters.get(mid)
            if ad is not None:
                ad.options.clear()
                ad.options.update((saved or {}).get("options") or {})
        except Exception:
            pass

    async def put_defaults(request: Request) -> Response:
        from shutter.core import request_options as ro
        mid = request.path_params["model_id"]
        try:
            data = await _json_body(request)
        except ValueError:
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, "body must be a JSON object")
        code, val = await asyncio.to_thread(_ro_call, ro.save_defaults, mid, data)
        if code != 200:
            return _err(code, val)
        await asyncio.to_thread(_apply_options, mid)
        code, val = await asyncio.to_thread(_ro_call, ro.request_options, mid)
        return JSONResponse(val) if code == 200 else _err(code, val)

    async def put_vae(request: Request) -> Response:
        """MiniMax-H3-Image's picture decoder: {"vae": "smooth" | "original"}. Saved at once; a decoder that is not
        on disk yet is downloaded (only that part). Returns the request options plus "download_started"."""
        from shutter.core import request_options as ro
        mid = request.path_params["model_id"]
        try:
            data = await _json_body(request)
        except ValueError:
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, "body must be a JSON object")
        code, val = await asyncio.to_thread(_ro_call, ro.set_vae, mid, data.get("vae"))
        if code != 200:
            return _err(code, val)
        await asyncio.to_thread(_apply_options, mid)
        started = False
        sel = next((c for c in val.get("choices") or [] if c["id"] == val.get("selected")), None)
        if sel is not None and not sel["installed"] and mid in getattr(engine.config, "models", {}):
            started = await _spawn_download(mid)
        code, opts = await asyncio.to_thread(_ro_call, ro.request_options, mid)
        if code != 200:
            return _err(code, opts)
        return JSONResponse({**opts, "download_started": started})

    async def delete_defaults(request: Request) -> Response:
        from shutter.core import request_options as ro
        mid = request.path_params["model_id"]
        code, val = await asyncio.to_thread(_ro_call, ro.reset_defaults, mid)
        if code != 200:
            return _err(code, val)
        await asyncio.to_thread(_apply_options, mid)
        code, val = await asyncio.to_thread(_ro_call, ro.request_options, mid)
        return JSONResponse(val) if code == 200 else _err(code, val)


    # ---- agent control (0.4.0, docs/AGENTS.md): health, OpenAPI, queue order, priority, retry, logs

    async def health(request: Request) -> Response:
        from shutter.core.engine import version
        counts = await asyncio.to_thread(engine.store.counts)
        running = engine._running
        return JSONResponse({"ok": True, "version": version(), "engine_running": engine.running,
                             "paused": engine.paused, "current": running.id if running is not None else None,
                             "queued": counts.get("queued", 0) + counts.get("waiting_memory", 0)})

    async def openapi_json(request: Request) -> Response:
        from shutter.core.engine import version
        from shutter.server.openapi import spec
        base = str(request.base_url).rstrip("/")
        return JSONResponse(spec(version(), base))

    async def get_queue(request: Request) -> Response:
        jobs = await asyncio.to_thread(engine.queue_order)
        running = await asyncio.to_thread(lambda: engine.get(engine._running.id) if engine._running else None)
        counts = await asyncio.to_thread(engine.store.counts)
        return JSONResponse({"paused": engine.paused, "running": _job_json(running) if running else None,
                             "queued": [_job_json(j) for j in jobs], "counts": counts})

    async def clear_queue(request: Request) -> Response:
        q = request.query_params
        running = q.get("running") in ("1", "true")
        ids = await asyncio.to_thread(engine.cancel_many, q.get("model") or None, q.get("client") or None, running)
        return JSONResponse({"cancelled": ids})

    async def patch_job(request: Request) -> Response:
        jid = request.path_params["job_id"]
        try:
            data = await _json_body(request)
        except ValueError:
            return _err(400, "body must be JSON")
        if not isinstance(data, dict) or set(data) - {"priority"} or "priority" not in data:
            return _err(400, 'body must be {"priority": <integer>} (only the priority of a queued request changes)')
        try:
            job = await asyncio.to_thread(engine.set_priority, jid, data["priority"])
        except SubmitError as e:
            code = 400 if "integer" in str(e) else 409
            return _err(code, str(e), None if code == 400 else "not_queued")
        if job is None:
            return _err(404, f"no job {jid}")
        return JSONResponse(_job_json(job))

    async def retry_job(request: Request) -> Response:
        jid = request.path_params["job_id"]
        try:
            data = await _json_body(request)
        except ValueError:
            return _err(400, "body must be JSON")
        if not isinstance(data, dict):
            return _err(400, "body must be a JSON object of fields to change, e.g. {\"seed\": 7}")
        if "model" in data:
            return _err(400, "a retry keeps the model; submit a new request (POST /v1/jobs) for another model")
        if data:
            bad = validate_submit({"model": "x", **data})
            if bad:
                return _err(400, bad)
        client = _client_of(request, data.pop("client", None))
        try:
            job = await asyncio.to_thread(engine.retry, jid, data, client)
        except SubmitError as e:
            return _err(400, str(e))
        except (TypeError, ValueError) as e:
            return _err(400, f"bad job request: {e}")
        if job is None:
            return _err(404, f"no job {jid}")
        return JSONResponse(_job_json(job), status_code=201)

    async def job_log(request: Request) -> Response:
        jid = request.path_params["job_id"]
        job = await asyncio.to_thread(engine.get, jid)
        if job is None:
            return _err(404, f"no job {jid}")
        since = request.query_params.get("since")
        try:
            since_f = float(since) if since else None
        except ValueError:
            return _err(400, "since must be a Unix time in seconds")
        lines = engine.joblog.lines(jid, since_f)
        res = job.result or {}
        return JSONResponse({"id": jid, "state": job.state.value, "message": job.message,
                             "error_detail": res.get("error_detail"), "lines": lines,
                             "complete": bool(lines) or job.state.value in ("queued", "waiting_memory")})

    async def dashboard(request: Request) -> Response:
        try:
            return HTMLResponse(DASHBOARD.read_text(encoding="utf-8"))
        except OSError:
            return HTMLResponse("<h1>Shuttrr</h1><p>dashboard.html is missing.</p>")

    routes = [
        Route("/", dashboard),
        Route("/v1/health", health, methods=["GET"]),
        Route("/v1/openapi.json", openapi_json, methods=["GET"]),
        Route("/v1/system", system),
        Route("/v1/models", models),
        Route("/v1/models/{model_id}", get_model, methods=["GET"]),
        Route("/v1/models/{model_id}/load", load_model, methods=["POST"]),
        Route("/v1/models/{model_id}/unload", unload_model, methods=["POST"]),
        Route("/v1/models/{model_id}/request-options", get_request_options, methods=["GET"]),
        Route("/v1/models/{model_id}/estimate", post_estimate, methods=["POST"]),
        Route("/v1/models/{model_id}/defaults", put_defaults, methods=["PUT"]),
        Route("/v1/models/{model_id}/defaults", delete_defaults, methods=["DELETE"]),
        Route("/v1/models/{model_id}/vae", put_vae, methods=["PUT"]),
        Route("/v1/catalog", get_catalog, methods=["GET"]),
        Route("/v1/catalog/{model_id}/download", start_download, methods=["POST"]),
        Route("/v1/catalog/{model_id}/download", stop_download, methods=["DELETE"]),
        Route("/v1/settings", get_settings, methods=["GET"]),
        Route("/v1/settings", post_settings, methods=["POST"]),
        Route("/v1/telemetry", get_telemetry, methods=["GET"]),
        Route("/v1/telemetry", post_telemetry, methods=["POST"]),
        Route("/v1/telemetry/app-crash", post_app_crash, methods=["POST"]),
        Route("/v1/jobs", list_jobs, methods=["GET"]),
        Route("/v1/jobs", submit, methods=["POST"]),
        Route("/v1/jobs/history", delete_history, methods=["DELETE"]),
        Route("/v1/jobs/{job_id}", get_job, methods=["GET"]),
        Route("/v1/jobs/{job_id}", cancel_job, methods=["DELETE"]),
        Route("/v1/jobs/{job_id}", patch_job, methods=["PATCH"]),
        Route("/v1/jobs/{job_id}/retry", retry_job, methods=["POST"]),
        Route("/v1/jobs/{job_id}/log", job_log, methods=["GET"]),
        Route("/v1/jobs/{job_id}/heartbeat", heartbeat, methods=["POST"]),
        Route("/v1/jobs/{job_id}/output", job_output, methods=["GET"]),
        Route("/v1/files", upload, methods=["POST"]),
        Route("/v1/memory", memory, methods=["GET"]),
        Route("/v1/clients", clients, methods=["GET"]),
        *openai_images.routes(engine),
        Route("/v1/queue", get_queue, methods=["GET"]),
        Route("/v1/queue", clear_queue, methods=["DELETE"]),
        Route("/v1/queue/pause", pause, methods=["POST"]),
        Route("/v1/queue/resume", resume, methods=["POST"]),
        Route("/v1/queue/force-stop", force_stop, methods=["POST"]),
        Route("/v1/pool/release", release, methods=["POST"]),
        Route("/v1/events", events),
        Mount("/static", app=StaticFiles(directory=STATIC, check_dir=False), name="static"),
    ]
    app = Starlette(routes=routes, middleware=[Middleware(_AuthMiddleware, api_key=api_key,
                                                                       seen=engine.clients.seen)])
    app.state.engine = engine
    app.state.peers = peers
    return app


def serve(engine: Engine, host: Optional[str] = None, port: Optional[int] = None,
          log_level: str = "info", _run: Any = None) -> None:
    """Run the API with uvicorn in this thread (starts and stops the engine).

    The server also enters the same-user local registry (core/local_registry), so other
    Shuttrr servers on this Mac can show the progress of the jobs that run here."""
    import uvicorn

    from shutter.core import local_registry
    from shutter.core.engine import version

    host = host or engine.config.host
    port = int(port or engine.config.port)
    check_bind(host, engine.config.api_key)   # on the requested host, before any normalization
    host = local_registry.public_host(host)
    check_bind(host, engine.config.api_key)
    app = create_app(engine)
    app.state.peers.set_self(host, port)
    token = local_registry.register(engine.config, host, port, version=version())
    engine.start()
    try:
        (_run or uvicorn.run)(app, host=host, port=port, log_level=log_level)
    finally:
        local_registry.unregister(token)
        engine.stop()
