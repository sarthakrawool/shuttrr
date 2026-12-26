# Using Shuttrr from AI agents

Agents such as OpenCode, Claude Code, Claude Desktop or your own scripts can drive Shuttrr in two ways. Both go
through the running engine, so the app's queue, memory guard and settings apply to everything an agent asks for,
and the app shows each agent's requests under its name.

- **MCP server:** `shutter mcp`. The agent gets Shuttrr as tools. It's the easiest option for chat agents.
- **HTTP API:** `http://127.0.0.1:8484`, described by `GET /v1/openapi.json` (OpenAPI 3.1). Use it for scripts and
  for agents that call HTTP directly.

The new routes and the MCP server are served by the Python engine (`shutter serve`, the engine the app runs). The
Rust daemon keeps the routes it had.

## MCP server

Shuttrr's engine must be running (open the Shuttrr app, or run `shutter serve`). The MCP server is a small
command the agent starts itself. It finds the engine from `~/.shutter/config.json`, or from `SHUTTER_URL` and
`SHUTTER_API_KEY`, or from `--url`.

**OpenCode** (`~/.config/opencode/opencode.json`):

```json
{
  "mcp": {
    "shuttrr": { "type": "local", "command": ["/Users/<you>/.shutter/venv/bin/shutter", "mcp"], "enabled": true }
  }
}
```

**Claude Code:**

```sh
claude mcp add shuttrr -- ~/.shutter/venv/bin/shutter mcp
```

**Claude Desktop** (`~/Library/Application Support/Claude/claude_desktop_config.json`):

```json
{ "mcpServers": { "shuttrr": { "command": "/Users/<you>/.shutter/venv/bin/shutter", "args": ["mcp"] } } }
```

To reach Shuttrr on another Mac, add `"--url", "http://<mac>:8484"` and set `SHUTTER_API_KEY` in the server's
environment. The other Mac needs an `api_key` in its config before it listens beyond loopback.

### Tools

| Tool | What it does |
|---|---|
| `shuttrr_status` | Up or not, version, paused, what runs now, free memory, what Shuttrr holds, default mode |
| `list_models` | Installed models with their state, size in memory, kind and quant (`group`, `variant_label`) |
| `get_model_options` | Sizes, frames, steps, limits, defaults and model-specific params on this Mac |
| `estimate_request` | Time and memory for a request, and whether it fits now |
| `load_model` / `unload_model` | Load ahead of time (refused with numbers if it doesn't fit, unless `wait`) / free it |
| `submit_request` | Queue a generation; `wait_s` up to 50 s; `idempotency_key` makes retries safe |
| `wait_for_request` | Wait up to 50 s and return state, progress, stage, `eta_s`, `result.output` |
| `list_requests` | Requests newest first, by state |
| `cancel_request` | Cancel one request |
| `retry_request` | Same request again with changes (new seed, prompt...) |
| `set_request_priority` | Move a queued request up or down |
| `get_request_log` | What happened to a request, step by step, with the error detail |
| `queue` | Show the queue in run order, or pause, resume or clear it |
| `get_memory` / `release_memory` | Memory now (and whether a request fits) / unload idle parts |
| `get_settings` / `set_settings` | Default memory mode and efficiency |
| `list_catalog` / `download_model` | What can be downloaded and fits this Mac / start a download (needs `confirm: true`) |

Renders often take longer than an MCP tool call may last. The agent submits once, then calls
`wait_for_request` until the state is `done`, `failed` or `cancelled`. The server's instructions tell agents to do
this, and to leave settings, unloads and downloads alone unless the person asked.

**Quant.** Each package of a model (8-bit, 4-bit, bf16) is its own model id. Rows that share a `group` are the same
model. `list_catalog` marks the package recommended for this Mac (`variant_pick`). An agent picks the quant by
picking the id.

**Memory profile.** For one request, set `params.mode` (`fast`, `adaptive`, `low_memory`) and `params.efficiency`
(0 to 1). `set_settings` changes the default for every later request; it's the person's setting.

## HTTP additions for agents (0.4.0)

All are additive. Existing routes and fields are unchanged.

| Route | What it does |
|---|---|
| `GET /v1/health` | `{ok, version, engine_running, paused, current, queued}`. A cheap liveness check |
| `GET /v1/openapi.json` | OpenAPI 3.1 for every native route. A test fails if a route is missing from it |
| `GET /v1/models/{id}` | One model row. `GET /v1/models` takes `?state=` and `?kind=` filters, and rows gain `group` and `variant_label` |
| `POST /v1/jobs?wait=S` | Submit and block up to S seconds (max 600). Returns the request as it is then |
| `Idempotency-Key` header on `POST /v1/jobs` | Repeating a key returns the first request (`200`, `Idempotent-Replay: true`) instead of queueing another. Keys are kept in memory for 24 h |
| `GET /v1/jobs/{id}?wait=S` | Long poll: answers when the request ends or after S seconds |
| `PATCH /v1/jobs/{id}` `{"priority": n}` | Reorder a queued request. Returns `409 not_queued` once it has started |
| `POST /v1/jobs/{id}/retry` | New request with the same settings, with the body's fields changed (`params` and `inputs` merge). The model can't change |
| `GET /v1/jobs/{id}/log[?since=t]` | Timeline: queued, waiting (and why), started, each stage, memory steps, cancel, end, `error_detail`. Kept in memory for the last 500 requests |
| `DELETE /v1/jobs/history` | Delete finished requests from the history and their generated output file(s) under the configured output directory: `{"all": true}` or `{"ids": [...]}`. Live requests stay (skipped `not_finished`); unknown/already-deleted ids are skipped `not_found`; files outside the output base are skipped; missing output files are reported gracefully. Bad bodies return 400 with a clear message, unexpected errors 500 `server_error`; concurrent deletes and a delete racing a finishing request are serialized (whole row + log + outputs, never half-deleted) |
| `GET /v1/queue` | Paused flag, running request, queued requests in run order, counts |
| `DELETE /v1/queue[?model=&client=&running=1]` | Cancel queued requests (optionally only some, optionally the running one too) |
| `GET /v1/events?job=<id>&kinds=job.done,job.*` | Server-sent events for one request and/or some kinds only |
| Error `code` | Every native error now has `code`: `bad_request`, `unauthorized`, `not_found`, `conflict`, `too_large`, `server_error`, `load_refused`, `load_unsupported`, `unload_refused`, `not_queued`, `licence_required` |

A typical script:

```sh
curl -s localhost:8484/v1/models/z-image-turbo-8bit/request-options
curl -s -X POST 'localhost:8484/v1/jobs?wait=120' -H 'Idempotency-Key: fox-1' -H 'X-Shutter-Client: my-script' \
     -d '{"model":"z-image-turbo-8bit","prompt":"a red fox in snow","width":1024,"height":1024}'
curl -s 'localhost:8484/v1/jobs/<id>?wait=600'      # repeat until state is done
curl -s -o fox.png localhost:8484/v1/jobs/<id>/output
```
