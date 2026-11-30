"""`shutter mcp`: the stdio MCP server agents use (docs/AGENTS.md)."""

import io
import json
import subprocess
import sys
import time

import pytest
from starlette.testclient import TestClient

from shutter.core.config import Config
from shutter.core.engine import Engine
from shutter.core.memory import FakeProbe
from shutter.mcp_server import TOOLS, Api, HttpError, McpServer
from shutter.server.api import create_app


@pytest.fixture
def engine(tmp_path):
    cfg = Config(home=str(tmp_path / "home"), memory_poll_s=0.01, busy_process_pattern=None)
    eng = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    eng.start()
    yield eng
    eng.stop(timeout=5)


class _TestApi(Api):
    """Api that sends its calls through a Starlette TestClient instead of the network."""

    def __init__(self, tc):
        super().__init__("http://test")
        self.tc = tc
        self.seen_headers = []

    def call(self, method, path, body=None, query=None, headers=None, timeout=30.0):
        q = {k: v for k, v in (query or {}).items() if v is not None and v != ""}
        h = {"X-Shutter-Client": self.client_name, **(headers or {})}
        self.seen_headers.append(h)
        r = self.tc.request(method, path, params=q, json=body, headers=h)
        data = r.json() if r.content else None
        if r.status_code >= 400:
            raise HttpError(r.status_code, data)
        return data


@pytest.fixture
def mcp(engine):
    return McpServer(_TestApi(TestClient(create_app(engine))))


def rpc(server, method, params=None, mid=1):
    return server.handle({"jsonrpc": "2.0", "id": mid, "method": method, "params": params or {}})


def call(server, name, **args):
    res = rpc(server, "tools/call", {"name": name, "arguments": args})["result"]
    return res, json.loads(res["content"][0]["text"])


def test_initialize_and_list(mcp):
    init = rpc(mcp, "initialize", {"protocolVersion": "2025-06-18", "clientInfo": {"name": "opencode"}})["result"]
    assert init["protocolVersion"] == "2025-06-18" and init["serverInfo"]["name"] == "shuttrr"
    assert "wait_for_request" in init["instructions"]
    assert mcp.api.client_name == "opencode (mcp)"
    assert rpc(mcp, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-06-18"
    tools = rpc(mcp, "tools/list")["result"]["tools"]
    assert {t["name"] for t in tools} == set(TOOLS)
    for t in tools:
        assert t["description"] and t["inputSchema"]["type"] == "object"
    assert mcp.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert rpc(mcp, "nope")["error"]["code"] == -32601
    assert rpc(mcp, "ping")["result"] == {}


def test_every_tool_has_an_implementation(mcp):
    assert set(mcp.impls) == set(TOOLS)


def test_submit_wait_and_follow(mcp):
    res, st = call(mcp, "shuttrr_status")
    assert not res["isError"] and st["ok"] and "free_for_models_gb" in st["memory"]
    res, models = call(mcp, "list_models")
    assert any(m["id"] == "dummy" and m["group"] == "dummy" for m in models["models"])
    res, job = call(mcp, "submit_request", model="dummy", prompt="fox", steps=2, params={"step_s": 0},
                    wait_s=10, idempotency_key="k1")
    assert not res["isError"] and job["state"] == "done" and job["result"]["output"]
    assert mcp.api.seen_headers[-1]["Idempotency-Key"] == "k1"
    res, again = call(mcp, "submit_request", model="dummy", prompt="fox", steps=2, params={"step_s": 0},
                      idempotency_key="k1")
    assert again["id"] == job["id"]
    res, got = call(mcp, "wait_for_request", id=job["id"], wait_s=1)
    assert got["state"] == "done" and "hint" not in got
    res, log = call(mcp, "get_request_log", id=job["id"])
    assert log["lines"][-1]["kind"] == "job.done"
    res, retry = call(mcp, "retry_request", id=job["id"], changes={"seed": 3})
    assert retry["id"] != job["id"]
    res, lst = call(mcp, "list_requests", state="done,queued,running", limit=5)
    assert lst["requests"]


def test_queue_tools(mcp, engine):
    call(mcp, "queue", action="pause")
    _, a = call(mcp, "submit_request", model="dummy", params={"step_s": 0})
    _, b = call(mcp, "submit_request", model="dummy", params={"step_s": 0})
    assert a["hint"]
    _, _ = call(mcp, "set_request_priority", id=b["id"], priority=4)
    _, q = call(mcp, "queue")
    assert q["paused"] is True and [j["id"] for j in q["queued"]] == [b["id"], a["id"]]
    _, c = call(mcp, "cancel_request", id=a["id"])
    assert c["state"] == "cancelled"
    _, cl = call(mcp, "queue", action="clear")
    assert cl["cancelled"] == [b["id"]]
    call(mcp, "queue", action="resume")
    assert engine.paused is False


def test_errors_come_back_as_tool_errors(mcp):
    res, body = call(mcp, "wait_for_request", id="nope", wait_s=0)
    assert res["isError"] and body["status"] == 404 and body["code"] == "not_found"
    res = rpc(mcp, "tools/call", {"name": "get_model_options", "arguments": {}})["result"]
    assert res["isError"] and "model" in res["content"][0]["text"]
    res = rpc(mcp, "tools/call", {"name": "nope", "arguments": {}})["result"]
    assert res["isError"]


def test_download_needs_confirm(mcp):
    _, out = call(mcp, "download_model", model="longcat-avatar", confirm=False)
    assert out["started"] is False


def test_settings_and_memory_tools(mcp):
    _, s = call(mcp, "get_settings")
    assert s["mode"] in ("fast", "adaptive", "low_memory")
    _, s2 = call(mcp, "set_settings", mode="low_memory")
    assert s2["mode"] == "low_memory"
    _, m = call(mcp, "get_memory", model="dummy")
    assert m["model"]["id"] == "dummy"
    _, r = call(mcp, "release_memory")
    assert "released" in r


def test_stdio_subprocess_when_engine_is_down():
    """The real command: answers initialize/tools/list without an engine, and a tool says Shuttrr is not running."""
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18",
                                                                       "clientInfo": {"name": "t"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "shuttrr_status", "arguments": {}}},
    ]
    inp = "".join(json.dumps(m) + "\n" for m in msgs) + "not json\n"
    p = subprocess.run([sys.executable, "-m", "shutter.cli", "--url", "http://127.0.0.1:9", "mcp"], input=inp,
                       capture_output=True, text=True, timeout=60)
    out = [json.loads(l) for l in p.stdout.splitlines() if l.strip()]
    assert [o.get("id") for o in out] == [1, 2, 3, None]
    assert out[1]["result"]["tools"]
    assert out[2]["result"]["isError"] and "not running" in out[2]["result"]["content"][0]["text"]
    assert out[3]["error"]["code"] == -32700


def test_tools_call_arguments_must_be_an_object(mcp):
    r = mcp.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                    "params": {"name": "shuttrr_status", "arguments": "not-an-object"}})
    assert r["error"]["code"] == -32602
    # missing arguments still means {}
    r = mcp.handle({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "get_settings"}})
    assert r["result"]["isError"] is False


def test_empty_batch_is_an_invalid_request(mcp):
    out = io.StringIO()
    mcp.serve(io.StringIO("[]\n"), out)
    reply = json.loads(out.getvalue())
    assert reply["error"]["code"] == -32600 and reply["id"] is None


def test_queue_unknown_action_is_an_error(mcp):
    r = rpc(mcp, "tools/call", {"name": "queue", "arguments": {"action": "explode"}})["result"]
    assert r["isError"] is True and "unknown queue action" in r["content"][0]["text"]
    r = rpc(mcp, "tools/call", {"name": "queue", "arguments": {}})["result"]
    assert r["isError"] is False
