"""`shutter mcp`: an MCP server (stdio) that gives agents Shuttrr as tools.

OpenCode, Claude Code, Claude Desktop and any other MCP client start it as a local command; it talks to the running
engine over its HTTP API (http://127.0.0.1:8484 by default, or SHUTTER_URL / --url), so the app's queue, memory
guard and settings apply to everything an agent asks for. Standard library only (no MCP SDK needed).

Protocol: JSON-RPC 2.0, one message per line on stdin/stdout (MCP stdio transport). Logs go to stderr.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

__all__ = ["McpServer", "TOOLS", "main"]

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
#: the longest a tool call blocks waiting for a request; MCP clients time a tool call out after about a minute,
#: so an agent waits in steps and calls wait_for_request again
MAX_TOOL_WAIT_S = 50.0

_STR = {"type": "string"}
_INT = {"type": "integer"}
_NUM = {"type": "number"}
_ID = {"type": "string", "description": "The request id (from submit_request or list_requests)."}
_MODEL = {"type": "string", "description": "A model id from list_models. Each quant (8-bit, 4-bit...) of a model "
                                           "is its own id; the `group` field ties them together."}
_WAIT = {"type": "number", "minimum": 0, "maximum": MAX_TOOL_WAIT_S,
         "description": f"Seconds to wait for the request to finish before answering (0..{MAX_TOOL_WAIT_S:.0f}). "
                        "If it is still running, call wait_for_request again."}


def _schema(props: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": list(required), "additionalProperties": False}


REQUEST_PROPS = {
    "model": _MODEL,
    "prompt": _STR, "negative_prompt": _STR,
    "width": _INT, "height": _INT, "frames": _INT, "duration_s": _NUM, "fps": _NUM, "steps": _INT,
    "guidance": _NUM, "seed": _INT,
    "inputs": {"type": "object", "additionalProperties": {"type": "string"},
               "description": "role -> absolute file path on this Mac: image, audio, video, mask, image_2..."},
    "output": {"type": "string", "description": "Where to write the result (default: Shuttrr's outputs folder)."},
    "priority": {"type": "integer", "description": "Higher runs first (default 0)."},
    "params": {"type": "object", "description": "Model-specific settings (see get_model_options), plus mode "
               "(fast | adaptive | low_memory) and efficiency 0..1 for this request only."},
}

# name -> (description, input schema, read_only)
TOOLS: dict[str, tuple[str, dict[str, Any], bool]] = {
    "shuttrr_status": (
        "Is Shuttrr running, which version, is the queue paused, what runs now, how much memory is free and "
        "what Shuttrr holds. Call this first.", _schema({}), True),
    "list_models": (
        "Installed models with their state (not_loaded, loading, waiting_for_memory, loaded, in_use), size in "
        "memory, kind (video, image, audio) and quant (`group` + `variant_label`).",
        _schema({"state": {"type": "string", "description": "Only these states, comma separated."},
                 "kind": {"type": "string", "description": "Only this kind: video, image, audio."}}), True),
    "get_model_options": (
        "What a model accepts on this Mac: sizes, frames, steps, limits, defaults and model-specific params. Read "
        "this before building a request.", _schema({"model": _MODEL}, ("model",)), True),
    "estimate_request": (
        "How long a request would take and how much memory it needs on this Mac, and whether it fits now.",
        _schema({"model": _MODEL, "width": _INT, "height": _INT, "frames": _INT, "steps": _INT,
                 "params": {"type": "object"}}, ("model",)), True),
    "load_model": (
        "Load a model into memory now so requests start fast. Refused with the numbers when it does not fit, "
        "unless wait=true (then it queues until memory is free).",
        _schema({"model": _MODEL, "wait": {"type": "boolean"}}, ("model",)), False),
    "unload_model": (
        "Free a model's memory now. Refused while a request for it runs.", _schema({"model": _MODEL}, ("model",)),
        False),
    "submit_request": (
        "Queue a generation (video, image, voice...). Returns the request with its id. Set wait_s to wait for it "
        "(up to 50 s); long renders keep going in Shuttrr, follow them with wait_for_request. A retried call with "
        "the same idempotency_key returns the same request instead of queueing a second one.",
        _schema({**REQUEST_PROPS, "wait_s": _WAIT,
                 "idempotency_key": {"type": "string", "description": "Any unique string for this intended "
                                                                      "request."}}, ("model",)), False),
    "wait_for_request": (
        "Wait (up to wait_s, default 50) for a request to finish, then return it: state, progress, stage, "
        "eta_s, message and result.output (the file path).", _schema({"id": _ID, "wait_s": _WAIT}, ("id",)), True),
    "list_requests": (
        "Requests newest first, optionally only some states (queued, waiting_memory, running, done, failed, "
        "cancelled).", _schema({"state": _STR, "limit": _INT}), True),
    "cancel_request": ("Cancel a request (a running one stops at its next check).", _schema({"id": _ID}, ("id",)),
                       False),
    "retry_request": (
        "Queue a new request with the same settings as an earlier one, with `changes` applied (e.g. "
        "{\"seed\": 7} or {\"prompt\": \"...\"}; seed, prompt, size and steps are top-level fields, not params; "
        "params and inputs merge).",
        _schema({"id": _ID, "changes": {"type": "object"}}, ("id",)), False),
    "set_request_priority": (
        "Move a queued request up or down: higher priority runs first.",
        _schema({"id": _ID, "priority": _INT}, ("id", "priority")), False),
    "get_request_log": (
        "What happened to a request, line by line: queued, waiting for memory and why, stages, memory steps, the "
        "end and the error detail. Use it when a request failed or seems stuck.",
        _schema({"id": _ID}, ("id",)), True),
    "queue": (
        "Show the queue in run order, or pause, resume or clear it. clear cancels queued requests (only one "
        "model's or client's if given); include_running also stops the running one.",
        _schema({"action": {"type": "string", "enum": ["show", "pause", "resume", "clear"]},
                 "model": _STR, "client": _STR, "include_running": {"type": "boolean"}}), False),
    "get_memory": (
        "This Mac's memory now and what Shuttrr holds; with model (and size) also whether that request fits.",
        _schema({"model": _STR, "width": _INT, "height": _INT, "frames": _INT, "steps": _INT}), True),
    "release_memory": (
        "Unload idle model parts Shuttrr keeps warm (all of them, or one key from shuttrr_status).",
        _schema({"key": _STR}), False),
    "get_settings": (
        "Default memory mode (fast, adaptive, low_memory) and efficiency, with the measured memory steps.",
        _schema({}), True),
    "set_settings": (
        "Change the default memory mode and/or efficiency for every later request. This is the person's setting: "
        "change it only when they asked; to change one request, set params.mode on that request instead.",
        _schema({"mode": {"type": "string", "enum": ["fast", "adaptive", "low_memory"]},
                 "efficiency": {"type": "number", "minimum": 0, "maximum": 1}}), False),
    "list_catalog": (
        "Models Shuttrr can download, whether each fits this Mac, the recommended quant, sizes and download "
        "progress.", _schema({}), True),
    "download_model": (
        "Start downloading a model (often tens of GB). Only with the person's yes: pass confirm=true after they "
        "agreed.", _schema({"model": _MODEL, "confirm": {"type": "boolean"}}, ("model", "confirm")), False),
}


class HttpError(Exception):
    def __init__(self, status: int, body: Any):
        self.status, self.body = status, body
        msg = body.get("error") if isinstance(body, dict) else body
        if isinstance(msg, dict):
            msg = msg.get("message")
        super().__init__(f"HTTP {status}: {msg}")


def _default_url() -> tuple[str, Optional[str]]:
    url = os.environ.get("SHUTTER_URL")
    key = os.environ.get("SHUTTER_API_KEY")
    cfg = None
    try:
        from shutter.core.config import Config
        cfg = Config.load()
    except Exception:
        pass
    if not url:
        host = cfg.host if cfg else "127.0.0.1"
        if host in ("0.0.0.0", "::", ""):
            host = "127.0.0.1"
        url = f"http://{host}:{cfg.port if cfg else 8484}"
    return url, key or (cfg.api_key if cfg else None)


class Api:
    """Tiny JSON client for the engine (urllib)."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, client_name: str = "mcp"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.client_name = client_name

    def call(self, method: str, path: str, body: Any = None, query: Optional[dict[str, Any]] = None,
             headers: Optional[dict[str, str]] = None, timeout: float = 30.0) -> Any:
        q = {k: v for k, v in (query or {}).items() if v is not None and v != ""}
        url = self.base_url + path + ("?" + urllib.parse.urlencode(q) if q else "")
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Accept", "application/json")
        req.add_header("X-Shutter-Client", self.client_name)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = raw.decode("utf-8", "replace")
            raise HttpError(e.code, parsed) from None
        except (urllib.error.URLError, OSError) as e:
            raise ConnectionError(
                f"Shuttrr is not running at {self.base_url} ({getattr(e, 'reason', e)}). Open the Shuttrr app, "
                "or run `shutter serve`.") from None
        return json.loads(raw) if raw else None


def _wait(args: dict[str, Any], default: float = 0.0) -> float:
    try:
        v = float(args.get("wait_s", default) or 0)
    except (TypeError, ValueError):
        v = default
    return max(0.0, min(v, MAX_TOOL_WAIT_S))


def _job_brief(job: dict[str, Any]) -> dict[str, Any]:
    """The fields an agent needs from a request (the full request echo is long)."""
    keep = ("id", "state", "progress", "stage", "message", "eta_s", "expected_s", "cancel_requested", "client",
            "created_at", "started_at", "finished_at")
    out = {k: job.get(k) for k in keep if k in job}
    res = job.get("result") or {}
    if res:
        out["result"] = {k: res[k] for k in ("output", "seconds", "peak_bytes", "error_detail", "upscale_error")
                         if k in res}
    req = job.get("request") or {}
    out["model"] = req.get("model")
    if job.get("state") in ("queued", "waiting_memory", "running"):
        out["hint"] = "Still going: call wait_for_request with this id to keep waiting."
    return out


def _tool_impls(api: Api) -> dict[str, Callable[[dict[str, Any]], Any]]:
    def status(a: dict[str, Any]) -> Any:
        health = api.call("GET", "/v1/health")
        mem = api.call("GET", "/v1/memory")
        settings = api.call("GET", "/v1/settings")
        gb = 1024 ** 3
        return {**health,
                "memory": {"total_gb": round(mem["total"] / gb, 1), "available_gb": round(mem["available"] / gb, 1),
                           "free_for_models_gb": round(mem["free_for_models"] / gb, 1),
                           "swap_gb": round(mem.get("swap", 0) / gb, 2), "pressure": mem.get("pressure"),
                           "shuttrr_holds_gb": round(mem.get("held", 0) / gb, 1),
                           "parts": [{"key": c["key"], "model": c.get("model"),
                                      "gb": round(c["size_bytes"] / gb, 2), "residency": c.get("residency"),
                                      "in_use": c.get("in_use")} for c in mem.get("components") or []]},
                "settings": {"mode": settings.get("mode"), "efficiency": settings.get("efficiency")}}

    def list_models(a: dict[str, Any]) -> Any:
        rows = api.call("GET", "/v1/models", query={"state": a.get("state"), "kind": a.get("kind")})["models"]
        keep = ("id", "name", "kind", "family", "group", "variant_label", "installed", "state", "loaded_gb",
                "can_load", "load_hint", "load_error", "waiting")
        return {"models": [{k: r.get(k) for k in keep if k in r} for r in rows]}

    def submit(a: dict[str, Any]) -> Any:
        body = {k: v for k, v in a.items() if k in REQUEST_PROPS and v is not None}
        headers = {"Idempotency-Key": str(a["idempotency_key"])} if a.get("idempotency_key") else None
        wait = _wait(a)
        job = api.call("POST", "/v1/jobs", body, query={"wait": wait or None}, headers=headers, timeout=wait + 30)
        return _job_brief(job)

    def wait_for(a: dict[str, Any]) -> Any:
        wait = _wait(a, MAX_TOOL_WAIT_S)
        return _job_brief(api.call("GET", f"/v1/jobs/{_q(a['id'])}", query={"wait": wait or None},
                                   timeout=wait + 30))

    def queue(a: dict[str, Any]) -> Any:
        action = a.get("action") or "show"
        if action == "pause":
            return api.call("POST", "/v1/queue/pause")
        if action == "resume":
            return api.call("POST", "/v1/queue/resume")
        if action == "clear":
            return api.call("DELETE", "/v1/queue", query={"model": a.get("model"), "client": a.get("client"),
                                                          "running": "1" if a.get("include_running") else None})
        if action != "show":
            raise ValueError(f"unknown queue action {action!r}: use show, pause, resume or clear")
        q = api.call("GET", "/v1/queue")
        return {"paused": q["paused"], "running": _job_brief(q["running"]) if q.get("running") else None,
                "queued": [_job_brief(j) for j in q["queued"]], "counts": q["counts"]}

    def download(a: dict[str, Any]) -> Any:
        if a.get("confirm") is not True:
            return {"started": False, "message": "Not started. Ask the person first (downloads are large), then "
                                                 "call again with confirm=true."}
        return api.call("POST", f"/v1/catalog/{_q(a['model'])}/download")

    def catalog(a: dict[str, Any]) -> Any:
        rows = api.call("GET", "/v1/catalog")["models"]
        keep = ("id", "name", "kind", "group", "variant_label", "variant_pick", "variant_reason", "size_bytes",
                "installed", "fit", "download", "makes")
        return {"models": [{k: r.get(k) for k in keep if k in r} for r in rows]}

    est_keys = ("width", "height", "frames", "steps", "params")
    return {
        "shuttrr_status": status,
        "list_models": list_models,
        "get_model_options": lambda a: api.call("GET", f"/v1/models/{_q(a['model'])}/request-options"),
        "estimate_request": lambda a: api.call("POST", f"/v1/models/{_q(a['model'])}/estimate",
                                               {k: a[k] for k in est_keys if a.get(k) is not None}),
        "load_model": lambda a: api.call("POST", f"/v1/models/{_q(a['model'])}/load", {"wait": bool(a.get("wait"))}),
        "unload_model": lambda a: api.call("POST", f"/v1/models/{_q(a['model'])}/unload"),
        "submit_request": submit,
        "wait_for_request": wait_for,
        "list_requests": lambda a: {"requests": [_job_brief(j) for j in api.call(
            "GET", "/v1/jobs", query={"state": a.get("state"), "limit": a.get("limit") or 20})["jobs"]]},
        "cancel_request": lambda a: _job_brief(api.call("DELETE", f"/v1/jobs/{_q(a['id'])}")),
        "retry_request": lambda a: _job_brief(api.call("POST", f"/v1/jobs/{_q(a['id'])}/retry",
                                                       a.get("changes") or {})),
        "set_request_priority": lambda a: _job_brief(api.call("PATCH", f"/v1/jobs/{_q(a['id'])}",
                                                              {"priority": a["priority"]})),
        "get_request_log": lambda a: api.call("GET", f"/v1/jobs/{_q(a['id'])}/log"),
        "queue": queue,
        "get_memory": lambda a: api.call("GET", "/v1/memory", query={k: a.get(k) for k in
                                                                     ("model", "width", "height", "frames", "steps")}),
        "release_memory": lambda a: api.call("POST", "/v1/pool/release", {"key": a.get("key")}),
        "get_settings": lambda a: api.call("GET", "/v1/settings"),
        "set_settings": lambda a: api.call("POST", "/v1/settings", {k: a[k] for k in ("mode", "efficiency")
                                                                    if a.get(k) is not None}),
        "list_catalog": catalog,
        "download_model": download,
    }


def _q(s: Any) -> str:
    return urllib.parse.quote(str(s), safe="")


class McpServer:
    def __init__(self, api: Api):
        self.api = api
        self.impls = _tool_impls(api)

    def tools_list(self) -> list[dict[str, Any]]:
        out = []
        for name, (desc, schema, ro) in TOOLS.items():
            out.append({"name": name, "description": desc, "inputSchema": schema,
                        "annotations": {"readOnlyHint": ro, "openWorldHint": False,
                                        "destructiveHint": name in ("cancel_request", "queue", "unload_model")}})
        return out

    def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        fn = self.impls.get(name)
        if fn is None:
            return _text(f"unknown tool {name!r}", error=True)
        missing = [k for k in TOOLS[name][1].get("required", []) if args.get(k) is None]
        if missing:
            return _text(f"{name} needs: {', '.join(missing)}", error=True)
        try:
            return _text(fn(args))
        except HttpError as e:
            body = e.body if isinstance(e.body, dict) else {"error": str(e.body)}
            return _text({"status": e.status, **body}, error=True)
        except ConnectionError as e:
            return _text(str(e), error=True)
        except ValueError as e:
            return _text(str(e), error=True)
        except Exception as e:  # never kill the server over one call
            return _text(f"{type(e).__name__}: {e}", error=True)

    def handle(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        mid = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        if method is None:          # a response to something we never send
            return None
        if mid is None:             # notifications (initialized, cancelled...) need no answer
            return None
        try:
            if method == "initialize":
                want = params.get("protocolVersion")
                ver = want if want in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
                info = params.get("clientInfo") or {}
                if info.get("name"):
                    self.api.client_name = f"{info['name']} (mcp)"[:120]
                from shutter import __version__
                result: Any = {"protocolVersion": ver, "capabilities": {"tools": {"listChanged": False}},
                               "serverInfo": {"name": "shuttrr", "title": "Shuttrr", "version": __version__},
                               "instructions": INSTRUCTIONS}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.tools_list()}
            elif method == "tools/call":
                args = params.get("arguments")
                if args is None:
                    args = {}
                if not isinstance(args, dict):
                    return {"jsonrpc": "2.0", "id": mid,
                            "error": {"code": -32602, "message": "tools/call arguments must be a JSON object"}}
                result = self.call_tool(str(params.get("name")), args)
            elif method in ("resources/list", "prompts/list"):
                result = {method.split("/")[0]: []}
            else:
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
        except Exception as e:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": str(e)}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def serve(self, inp: Any = None, out: Any = None) -> None:
        inp = inp or sys.stdin
        out = out or sys.stdout
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                reply: Any = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
            else:
                if isinstance(msg, list) and not msg:
                    reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "empty batch"}}
                elif isinstance(msg, list):
                    reply = [r for r in (self.handle(m) for m in msg if isinstance(m, dict)) if r] or None
                elif isinstance(msg, dict):
                    reply = self.handle(msg)
                else:
                    reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "bad request"}}
            if reply is not None:
                out.write(json.dumps(reply, separators=(",", ":")) + "\n")
                out.flush()


INSTRUCTIONS = (
    "Shuttrr runs large video, image and voice models on this Mac. Start with shuttrr_status and list_models, read "
    "get_model_options before building a request, then submit_request (with an idempotency_key) and "
    "wait_for_request until state is done; result.output is the file. Renders can take many minutes: keep calling "
    "wait_for_request rather than submitting again. If a request fails or waits for memory, get_request_log says "
    "why. Do not change settings, unload models or download models unless the person asked.")


def _text(payload: Any, error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=1, default=str)
    out: dict[str, Any] = {"content": [{"type": "text", "text": text}], "isError": error}
    if isinstance(payload, dict):
        out["structuredContent"] = payload
    return out


def main(url: Optional[str] = None, api_key: Optional[str] = None) -> int:
    d_url, d_key = _default_url()
    McpServer(Api(url or d_url, api_key or d_key)).serve()
    return 0
