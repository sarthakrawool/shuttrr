"""OpenAPI 3.1 description of the native API (GET /v1/openapi.json).

Written by hand so it reads well for agents: every route has a one-line summary and a plain description of what
it does and when to use it. tests/test_agent_api.py checks that every route the server serves is listed here, so
a new route without a description fails the tests.
"""

from __future__ import annotations

from typing import Any

__all__ = ["spec", "PATHS"]


def _ref(name: str) -> dict[str, Any]:
    return {"$ref": f"#/components/schemas/{name}"}


def _json(schema: dict[str, Any], desc: str = "OK") -> dict[str, Any]:
    return {"description": desc, "content": {"application/json": {"schema": schema}}}


def _body(schema: dict[str, Any], required: bool = True) -> dict[str, Any]:
    return {"required": required, "content": {"application/json": {"schema": schema}}}


def _p(name: str, where: str, desc: str, typ: str = "string", required: bool = False) -> dict[str, Any]:
    return {"name": name, "in": where, "required": required or where == "path", "description": desc,
            "schema": {"type": typ}}


MODEL_ID = _p("model_id", "path", "A model id from GET /v1/models.")
JOB_ID = _p("job_id", "path", "A request id (the `id` of a job).")
WAIT = _p("wait", "query", "Block up to this many seconds (max 600) until the request is done, failed or cancelled, "
                           "then answer with it as it is. Without it the answer comes at once.", "number")
ERR = {"default": _json(_ref("Error"), "Error: {error, detail, code}")}


def _op(summary: str, desc: str, responses: dict[str, Any], *, params: list[dict[str, Any]] | None = None,
        body: dict[str, Any] | None = None, tags: tuple[str, ...] = ()) -> dict[str, Any]:
    op: dict[str, Any] = {"summary": summary, "description": desc, "responses": {**responses, **ERR}}
    if params:
        op["parameters"] = params
    if body:
        op["requestBody"] = body
    if tags:
        op["tags"] = list(tags)
    op["operationId"] = summary.lower().replace(" ", "_").replace("'", "").replace(",", "")
    return op


OBJ = {"type": "object", "additionalProperties": True}

PATHS: dict[str, dict[str, Any]] = {
    "/v1/health": {"get": _op(
        "Health", "Cheap liveness check: version, whether the engine thread runs, paused, current request id and "
        "how many requests wait. Call it first to find out whether Shuttrr is up.",
        {"200": _json(_ref("Health"))}, tags=("system",))},
    "/v1/openapi.json": {"get": _op(
        "OpenAPI spec", "This document.", {"200": _json(OBJ)}, tags=("system",))},
    "/v1/system": {"get": _op(
        "System status", "Everything at once: version, default mode, memory, memory guard, loaded model parts "
        "(pool), queue counts, GPU lock holder, throughput and client leases.", {"200": _json(OBJ)},
        tags=("system",))},
    "/v1/memory": {"get": _op(
        "Memory", "This Mac's memory now (total, available, free for models, swap, pressure) and what Shuttrr "
        "holds. With ?model= (and optional width/height/frames/steps) also says whether that request fits now "
        "(`model.fits`, `model.short_by_bytes`).", {"200": _json(OBJ)},
        params=[_p("model", "query", "Model id to check."), _p("width", "query", "Width", "integer"),
                _p("height", "query", "Height", "integer"), _p("frames", "query", "Frames", "integer"),
                _p("steps", "query", "Steps", "integer")], tags=("system",))},
    "/v1/clients": {"get": _op(
        "Clients", "Apps and agents seen recently (from X-Shutter-Client / the job's client).",
        {"200": _json(OBJ)}, tags=("system",))},
    "/v1/models": {"get": _op(
        "List models", "Installed models with their state (not_loaded, loading, waiting_for_memory, loaded, "
        "in_use), loaded size, whether Load works, and which package (quant) of a model each row is (`group`, "
        "`variant_label`). Pick the quant by picking the model id.", {"200": _json(
            {"type": "object", "properties": {"models": {"type": "array", "items": _ref("Model")}}})},
        params=[_p("state", "query", "Only these states, comma separated (e.g. loaded,in_use)."),
                _p("kind", "query", "Only this kind: video, image, audio...")], tags=("models",))},
    "/v1/models/{model_id}": {"get": _op(
        "Get model", "One row of GET /v1/models.", {"200": _json(_ref("Model"))}, params=[MODEL_ID],
        tags=("models",))},
    "/v1/models/{model_id}/load": {"post": _op(
        "Load model", "Load the model into memory ahead of time so the next request starts fast. Without "
        "`wait` the memory guard answers now: 409 code=load_refused with the numbers (`refused`) when it does not "
        "fit. With {\"wait\": true} the load queues and waits for memory like a request. Returns 202 with the "
        "model row and the load request (follow it like any request).", {"202": _json(OBJ)},
        params=[MODEL_ID], body=_body({"type": "object", "properties": {"wait": {"type": "boolean"}}}, False),
        tags=("models",))},
    "/v1/models/{model_id}/unload": {"post": _op(
        "Unload model", "Free the model's memory now (cancels a pending load). 409 code=unload_refused while a "
        "request for it runs.", {"200": _json(OBJ)}, params=[MODEL_ID], tags=("models",))},
    "/v1/models/{model_id}/request-options": {"get": _op(
        "Request options", "The sizes, frame counts, steps and other options this model takes on this Mac, the "
        "limits, and the person's saved defaults. Read it before building a request.", {"200": _json(OBJ)},
        params=[MODEL_ID], tags=("models",))},
    "/v1/models/{model_id}/estimate": {"post": _op(
        "Estimate", "How long and how much memory a request would take on this Mac (measured runs when there "
        "are some), and any problems with the values.", {"200": _json(OBJ)}, params=[MODEL_ID],
        body=_body(OBJ), tags=("models",))},
    "/v1/models/{model_id}/defaults": {
        "put": _op("Save defaults", "Save the person's default values for this model (the app's settings).",
                   {"200": _json(OBJ)}, params=[MODEL_ID], body=_body(OBJ), tags=("models",)),
        "delete": _op("Reset defaults", "Go back to this Mac's preset defaults for this model.",
                      {"200": _json(OBJ)}, params=[MODEL_ID], tags=("models",))},
    "/v1/models/{model_id}/vae": {"put": _op(
        "Set picture decoder", "MiniMax-H3-Image only: {\"vae\": \"smooth\" | \"original\"}.",
        {"200": _json(OBJ)}, params=[MODEL_ID], body=_body(OBJ), tags=("models",))},
    "/v1/catalog": {"get": _op(
        "Catalog", "Models Shuttrr can download, whether each fits this Mac (`fit`), the package recommended "
        "for this Mac when a model has several quants (`variant_pick`), and download progress.",
        {"200": _json(OBJ)}, tags=("downloads",))},
    "/v1/catalog/{model_id}/download": {
        "post": _op("Start download", "Start or resume a download (often tens of GB: ask the person first). 409 "
                    "when it does not fit this Mac (?force=1 overrides) or needs a licence "
                    "(?accept_licence=1 after the person accepts).", {"202": _json(OBJ)},
                    params=[MODEL_ID, _p("force", "query", "1 to download a model that does not fit."),
                            _p("accept_licence", "query", "1 when the person accepted the model's licence.")],
                    tags=("downloads",)),
        "delete": _op("Stop download", "Stop a download; the partial files stay for a resume.",
                      {"200": _json(OBJ)}, params=[MODEL_ID], tags=("downloads",))},
    "/v1/settings": {
        "get": _op("Get settings", "Default memory mode (fast, adaptive, low_memory), efficiency 0..1, the "
                   "memory step it picks and the measured ladder.", {"200": _json(OBJ)}, tags=("settings",)),
        "post": _op("Change settings", "Change the defaults: {\"mode\"?, \"efficiency\"?}. Saved to config.json "
                    "and used by every later request that does not set its own.", {"200": _json(OBJ)},
                    body=_body({"type": "object", "properties": {
                        "mode": {"type": "string", "enum": ["fast", "adaptive", "low_memory"]},
                        "efficiency": {"type": "number", "minimum": 0, "maximum": 1}}}), tags=("settings",))},
    "/v1/telemetry": {
        "get": _op("Telemetry status", "Whether Help The Dev Improve is on (off unless the person turned it on).",
                   {"200": _json(OBJ)}, tags=("settings",)),
        "post": _op("Telemetry setting", "The person's own choice; agents should leave it alone.",
                    {"200": _json(OBJ)}, body=_body(OBJ), tags=("settings",))},
    "/v1/telemetry/app-crash": {"post": _op(
        "App crash report", "Used by the Shuttrr app only.", {"200": _json(OBJ)}, body=_body(OBJ),
        tags=("settings",))},
    "/v1/jobs": {
        "get": _op("List requests", "Requests newest first. This server's own first, then (0.4.5) the "
                   "requests of the other local Shuttrr servers on this Mac (an isolated SHUTTER_HOME on "
                   "another port), each marked with server / server_home. Peer rows are display-only: they "
                   "never enter this server's queue. ?peers=0 lists this server's own only.",
                   {"200": _json(
            {"type": "object", "properties": {"jobs": {"type": "array", "items": _ref("Job")}}})},
            params=[_p("state", "query", "Comma separated states: queued, waiting_memory, running, done, failed, "
                                         "cancelled."), _p("limit", "query", "Max rows (1..1000).", "integer"),
                    _p("peers", "query", "0 to list this server's own requests only (default: local peers "
                                         "included).", "integer")],
            tags=("requests",)),
        "post": _op("Submit request", "Queue a generation. Returns 201 with the request. Send an "
                    "Idempotency-Key header so a retried submit returns the same request (200, "
                    "Idempotent-Replay: true) instead of queueing a second one. ?wait=<s> blocks until it "
                    "finishes (or the time is up) and returns it then.", {"201": _json(_ref("Job")),
                                                                         "200": _json(_ref("Job"), "Replay")},
                    params=[WAIT, _p("Idempotency-Key", "header", "Any unique string per intended request.")],
                    body=_body(_ref("JobRequest")), tags=("requests",))},
    "/v1/jobs/history": {"delete": _op(
        "Delete request history",
        "Delete finished requests from the request history and their generated output files: {\"all\": true} "
        "clears every done, failed and cancelled request; {\"ids\": [\"<id>\", ...]} deletes only those finished "
        "requests. Running, waiting and queued requests are never deleted. Recorded output file(s) of deleted "
        "requests are removed from disk only when they resolve inside the configured output directory; paths "
        "outside it (and symlinks resolving outside), model/work/cache/config files and inputs are never touched. "
        "Missing files inside the base are reported as missing and do not fail the deletion. Concurrent deletes "
        "and a delete racing a request that finishes are serialized: a request is deleted whole (row, log and "
        "outputs) or left untouched. Returns the deleted ids, skipped ids (not_found for unknown or "
        "already-deleted ids, not_finished for live ones), and deleted/missing/skipped file paths.",
        {"200": _json({"type": "object", "properties": {
            "deleted": {"type": "array", "items": {"type": "string"}},
            "skipped": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"},
                "reason": {"type": "string", "enum": ["not_found", "not_finished"]}}}},
            "deleted_files": {"type": "array", "items": {"type": "string"}},
            "missing_files": {"type": "array", "items": {"type": "string"}},
            "skipped_files": {"type": "array", "items": {"type": "string"}}
        }})},
        body=_body({"type": "object", "properties": {
            "all": {"type": "boolean", "enum": [True],
                    "description": "true clears every finished request from the history."},
            "ids": {"type": "array", "items": {"type": "string"},
                    "description": "Only delete these finished request ids."}},
            "oneOf": [{"required": ["all"]}, {"required": ["ids"]}]}),
        tags=("requests",))},
    "/v1/jobs/{job_id}": {
        "get": _op("Get request", "One request: state, progress 0..1, stage, eta_s, message, result.output. "
                   "?wait=<s> long-polls until it ends. Polling also renews a client lease. 404 here falls "
                   "back to the other local servers (a request running on an isolated home is returned with "
                   "server / server_home set).",
                   {"200": _json(_ref("Job"))}, params=[JOB_ID, WAIT], tags=("requests",)),
        "delete": _op("Cancel request", "Cancel: a queued request stops at once, a running one at its next "
                      "check (cancel_requested is true until then). A request that runs on another local "
                      "server is cancelled there.", {"200": _json(_ref("Job"))},
                      params=[JOB_ID], tags=("requests",)),
        "patch": _op("Change priority", "{\"priority\": <int>} on a queued request; higher runs first. 409 "
                     "code=not_queued once it started.", {"200": _json(_ref("Job"))}, params=[JOB_ID],
                     body=_body({"type": "object", "required": ["priority"],
                                 "properties": {"priority": {"type": "integer"}}}), tags=("requests",))},
    "/v1/jobs/{job_id}/retry": {"post": _op(
        "Retry request", "Queue a new request with the same settings as this one, with any fields in the body "
        "changed (e.g. {\"seed\": 7} or {\"prompt\": \"...\"}; `params` and `inputs` merge). The model stays.",
        {"201": _json(_ref("Job"))}, params=[JOB_ID], body=_body(OBJ, False), tags=("requests",))},
    "/v1/jobs/{job_id}/log": {"get": _op(
        "Request log", "What happened to the request, line by line: queued, waiting for memory (and why), "
        "started, each new stage, memory steps, cancel, the end and its error detail. Kept in memory for the "
        "last 500 requests. ?since=<unix time> returns only newer lines.", {"200": _json(OBJ)},
        params=[JOB_ID, _p("since", "query", "Only lines after this Unix time.", "number")], tags=("requests",))},
    "/v1/jobs/{job_id}/heartbeat": {"post": _op(
        "Renew lease", "Keep a request submitted with params.lease_s alive.", {"200": _json(_ref("Job"))},
        params=[JOB_ID], tags=("requests",))},
    "/v1/jobs/{job_id}/output": {"get": _op(
        "Download output", "The finished file (video/mp4, image/png, audio/wav...). 409 until done.",
        {"200": {"description": "The file bytes"}}, params=[JOB_ID], tags=("requests",))},
    "/v1/files": {"post": _op(
        "Upload input", "Upload an input file (multipart field `file`, or a raw body with ?name=). Pass the "
        "returned `id` in a request's inputs. Not needed when the file is already on this Mac: pass its path.",
        {"201": _json(OBJ)}, tags=("requests",))},
    "/v1/queue": {
        "get": _op("Queue", "Paused or not, the running request, and the queued requests in the order they will "
                   "run.", {"200": _json(OBJ)}, tags=("queue",)),
        "delete": _op("Clear queue", "Cancel every queued request (only ?model= or ?client= ones if given). "
                      "?running=1 also stops the running one. Returns the ids.", {"200": _json(OBJ)},
                      params=[_p("model", "query", "Only this model's requests."),
                              _p("client", "query", "Only this client's requests."),
                              _p("running", "query", "1 to also cancel the running request.")],
                      tags=("queue",))},
    "/v1/queue/pause": {"post": _op(
        "Pause queue", "Finish the running request, start nothing new.", {"200": _json(OBJ)}, tags=("queue",))},
    "/v1/queue/resume": {"post": _op("Resume queue", "Start queued requests again.", {"200": _json(OBJ)},
                                     tags=("queue",))},
    "/v1/queue/force-stop": {"post": _op(
        "Force stop all", "Cancel every waiting and running request at once; none of them runs again, also after a "
        "restart. If the running one has not let go after 3 seconds the engine restarts itself. Returns the ids.",
        {"200": _json(OBJ)}, tags=("queue",))},
    "/v1/pool/release": {"post": _op(
        "Release memory", "Unload one loaded part ({\"key\": \"...\"} from /v1/system pool.entries) or all "
        "({\"key\": null}).", {"200": _json(OBJ)}, body=_body(OBJ, False), tags=("models",))},
    "/v1/events": {"get": _op(
        "Event stream", "Server-sent events: job.queued, job.started, job.progress, job.waiting_memory, "
        "job.done, job.failed, job.cancelled, model.*, queue.*, settings.changed, memory.*. ?job=<id> for one "
        "request only, ?kinds=job.done,job.failed (or job.*) for some kinds only. Replays the last ?recent= events "
        "first; ?max_events= ends the stream after that many.", {"200": {"description": "text/event-stream"}},
        params=[_p("job", "query", "Only this request's events."),
                _p("kinds", "query", "Comma separated kinds; `job.*` matches a prefix."),
                _p("recent", "query", "Replay this many recent events first (default 50).", "integer"),
                _p("max_events", "query", "Close after this many events.", "integer")], tags=("events",))},
    "/v1/images/generations": {"post": _op(
        "OpenAI image generation", "OpenAI Images API shim for image models (docs/API.md).",
        {"200": _json(OBJ)}, body=_body(OBJ), tags=("openai",))},
    "/v1/images/edits": {"post": _op(
        "OpenAI image edit", "OpenAI Images edits shim (multipart or JSON).", {"200": _json(OBJ)},
        tags=("openai",))},
}

SCHEMAS: dict[str, Any] = {
    "Error": {"type": "object", "properties": {
        "error": {"type": "string"}, "detail": {"type": "string"},
        "code": {"type": "string", "description": "bad_request, unauthorized, not_found, conflict, too_large, "
                 "server_error, load_refused, load_unsupported, unload_refused, not_queued, licence_required"}}},
    "Health": {"type": "object", "properties": {
        "ok": {"type": "boolean"}, "version": {"type": "string"}, "engine_running": {"type": "boolean"},
        "paused": {"type": "boolean"}, "current": {"type": ["string", "null"]}, "queued": {"type": "integer"}}},
    "Model": {"type": "object", "properties": {
        "id": {"type": "string"}, "name": {"type": "string"}, "family": {"type": "string"},
        "kind": {"type": "string"}, "installed": {"type": "boolean"},
        "state": {"type": "string", "enum": ["not_loaded", "loading", "waiting_for_memory", "loaded", "in_use"]},
        "loaded_bytes": {"type": "integer"}, "can_load": {"type": "boolean"}, "load_hint": {"type": "string"},
        "group": {"type": "string", "description": "The model this is a package of (same for every quant)."},
        "variant_label": {"type": "string", "description": "Which package, e.g. 4-bit. Empty when only one."}},
        "additionalProperties": True},
    "JobRequest": {"type": "object", "required": ["model"], "properties": {
        "model": {"type": "string", "description": "Model id from GET /v1/models (picks the quant too)."},
        "prompt": {"type": "string"}, "negative_prompt": {"type": "string"},
        "width": {"type": "integer"}, "height": {"type": "integer"}, "frames": {"type": "integer"},
        "duration_s": {"type": "number"}, "fps": {"type": "number"}, "steps": {"type": "integer"},
        "guidance": {"type": "number"}, "seed": {"type": "integer"},
        "inputs": {"type": "object", "additionalProperties": {"type": "string"},
                   "description": "role -> absolute path on this Mac or an upload id: image, audio, video, mask. "
                                  "Qwen-Image-Edit: image, image_2, image_3 (Picture 1-3; at most 3 with params.images)"},
        "output": {"type": ["string", "null"], "description": "Where to write the result (default outputs/)."},
        "priority": {"type": "integer", "description": "Higher runs first (default 0)."},
        "params": {"type": "object", "additionalProperties": True, "description":
                   "Model-specific settings plus mode (fast|adaptive|low_memory), efficiency 0..1 and lease_s. "
                   "Qwen-Image-Edit: images (list of picture paths, at most 3 pictures in all), preset "
                   "(none|portrait: skin LoRA + preserve_face full), preserve_face (off|full|detail, true = full), "
                   "skin_strength (0..1.5, default 0.6 with the portrait preset), skin_lora (false or a path), "
                   "face_strength 0..1, speed (fast|full)."},
        "client": {"type": "string", "description": "Your agent's name, shown in the app."}}},
    "Job": {"type": "object", "properties": {
        "id": {"type": "string"},
        "state": {"type": "string", "enum": ["queued", "waiting_memory", "running", "done", "failed",
                                             "cancelled"]},
        "progress": {"type": "number"}, "stage": {"type": "string"}, "message": {"type": "string"},
        "eta_s": {"type": ["number", "null"]}, "expected_s": {"type": ["number", "null"]},
        "created_at": {"type": "number"}, "started_at": {"type": ["number", "null"]},
        "finished_at": {"type": ["number", "null"]}, "cancel_requested": {"type": "boolean"},
        "client": {"type": ["string", "null"]},
        "server": {"type": ["string", "null"], "description":
                   "host:port of the local server that runs the request. Set only on rows merged in from "
                   "another local Shuttrr server (an isolated SHUTTER_HOME on another port); this server's "
                   "own requests have none."},
        "server_port": {"type": ["integer", "null"], "description": "That server's port."},
        "server_home": {"type": ["string", "null"], "description": "That server's SHUTTER_HOME."},
        "result": {"type": "object", "additionalProperties": True,
                   "description": "output (path of the file), seconds, peak_bytes, ..."},
        "request": _ref("JobRequest")}, "additionalProperties": True},
}


def spec(version: str, server_url: str = "http://127.0.0.1:8484") -> dict[str, Any]:
    return {
        "openapi": "3.1.0",
        "info": {"title": "Shuttrr engine API", "version": version, "description":
                 "Local API of the Shuttrr engine (shutter serve). Runs large video, image and voice models on "
                 "this Mac in less memory. No auth on loopback; a remote client sends Authorization: Bearer "
                 "<api_key>. Agents: send X-Shutter-Client: <your name> so the app shows who asked. Typical flow: "
                 "GET /v1/models -> GET /v1/models/{id}/request-options -> POST /v1/jobs?wait=60 "
                 "(Idempotency-Key) -> GET /v1/jobs/{id}?wait=60 until done -> result.output."},
        "servers": [{"url": server_url}],
        "paths": PATHS,
        "components": {"schemas": SCHEMAS},
    }
