"""Agent control routes (0.4.0, docs/AGENTS.md): health, OpenAPI, ?wait=, Idempotency-Key, queue view/clear,
priority, retry, per-request log, filtered events, error codes, model group/variant."""

import json
import threading
import time

import pytest
from starlette.routing import Route
from starlette.testclient import TestClient

from shutter.core.config import Config
from shutter.core.engine import Engine
from shutter.core.memory import FakeProbe
from shutter.server.api import create_app
from shutter.server.openapi import PATHS


def wait_until(pred, timeout=5.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.005)
    raise AssertionError("timeout")


@pytest.fixture
def engine(tmp_path):
    cfg = Config(home=str(tmp_path / "home"), memory_poll_s=0.01, busy_process_pattern=None)
    eng = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    eng.start()
    yield eng
    eng.stop(timeout=5)


@pytest.fixture
def client(engine):
    return TestClient(create_app(engine))


def submit(client, **kw):
    body = {"model": "dummy", "prompt": "x", "steps": 2, "params": {"step_s": 0}}
    body.update(kw)
    r = client.post("/v1/jobs", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_health(client):
    h = client.get("/v1/health").json()
    assert h["ok"] is True and h["engine_running"] is True and h["paused"] is False
    assert isinstance(h["version"], str) and h["queued"] == 0


def test_openapi_lists_every_route(client, engine):
    spec = client.get("/v1/openapi.json").json()
    assert spec["openapi"].startswith("3.1") and spec["info"]["version"]
    served = set()
    for r in create_app(engine).routes:
        if isinstance(r, Route) and r.path.startswith("/v1/"):
            for m in r.methods or ():
                if m not in ("HEAD",):
                    served.add((r.path, m.lower()))
    listed = {(p, m) for p, ops in spec["paths"].items() for m in ops}
    assert served - listed == set(), f"routes missing from the OpenAPI spec: {sorted(served - listed)}"
    assert listed - served == set(), f"spec lists routes the server lacks: {sorted(listed - served)}"
    ids = [op["operationId"] for ops in PATHS.values() for op in ops.values()]
    assert len(ids) == len(set(ids))
    for ops in PATHS.values():
        for op in ops.values():
            assert op["summary"] and op["description"]


def test_submit_wait_returns_finished_job(client):
    r = client.post("/v1/jobs?wait=10", json={"model": "dummy", "steps": 2, "params": {"step_s": 0}})
    assert r.status_code == 201
    assert r.json()["state"] == "done" and r.json()["result"]["output"]


def test_get_wait_long_polls_until_done(client):
    job = submit(client, params={"step_s": 0.05}, steps=4)
    t0 = time.monotonic()
    j = client.get(f"/v1/jobs/{job['id']}?wait=10").json()
    assert j["state"] == "done"
    assert time.monotonic() - t0 < 9


def test_get_wait_times_out_with_current_state(client, engine):
    engine.pause()
    job = submit(client)
    t0 = time.monotonic()
    j = client.get(f"/v1/jobs/{job['id']}?wait=0.3").json()
    assert j["state"] == "queued" and 0.25 <= time.monotonic() - t0 < 3


def test_wait_bad_value(client):
    job = submit(client)
    r = client.get(f"/v1/jobs/{job['id']}?wait=abc")
    assert r.status_code == 400 and r.json()["code"] == "bad_request"


def test_idempotency_key_returns_same_job(client, engine):
    engine.pause()
    h = {"Idempotency-Key": "agent-run-1"}
    body = {"model": "dummy", "steps": 2, "params": {"step_s": 0}}
    a = client.post("/v1/jobs", json=body, headers=h)
    b = client.post("/v1/jobs", json=body, headers=h)
    assert a.status_code == 201 and b.status_code == 200
    assert b.headers["idempotent-replay"] == "true" and a.json()["id"] == b.json()["id"]
    c = client.post("/v1/jobs", json=body, headers={"Idempotency-Key": "agent-run-2"})
    assert c.json()["id"] != a.json()["id"]
    assert len(client.get("/v1/jobs?state=queued").json()["jobs"]) == 2


def test_queue_order_priority_and_clear(client, engine):
    engine.pause()
    a = submit(client)
    b = submit(client)
    c = submit(client, priority=5)
    order = [j["id"] for j in client.get("/v1/queue").json()["queued"]]
    assert order == [c["id"], a["id"], b["id"]]
    r = client.patch(f"/v1/jobs/{b['id']}", json={"priority": 9})
    assert r.status_code == 200 and r.json()["request"]["priority"] == 9
    q = client.get("/v1/queue").json()
    assert [j["id"] for j in q["queued"]] == [b["id"], c["id"], a["id"]] and q["paused"] is True
    assert client.patch(f"/v1/jobs/{b['id']}", json={"priority": "high"}).status_code == 400
    assert client.patch(f"/v1/jobs/{b['id']}", json={"seed": 1}).status_code == 400
    assert client.patch("/v1/jobs/nope", json={"priority": 1}).json()["code"] == "not_found"
    out = client.delete("/v1/queue").json()
    assert set(out["cancelled"]) == {a["id"], b["id"], c["id"]}
    assert client.get("/v1/queue").json()["queued"] == []


def test_priority_refused_after_start(client):
    job = submit(client)
    client.get(f"/v1/jobs/{job['id']}?wait=10")
    r = client.patch(f"/v1/jobs/{job['id']}", json={"priority": 3})
    assert r.status_code == 409 and r.json()["code"] == "not_queued"


def test_clear_queue_by_model_and_client(client, engine):
    engine.pause()
    a = client.post("/v1/jobs", json={"model": "dummy", "client": "agent-a"}).json()
    b = client.post("/v1/jobs", json={"model": "dummy", "client": "agent-b"}).json()
    out = client.delete("/v1/queue?client=agent-a").json()
    assert out["cancelled"] == [a["id"]]
    assert client.get(f"/v1/jobs/{b['id']}").json()["state"] == "queued"
    assert client.delete("/v1/queue?model=other").json()["cancelled"] == []


def test_clear_queue_running(client, engine):
    job = submit(client, params={"step_s": 0.2}, steps=50)
    wait_until(lambda: client.get(f"/v1/jobs/{job['id']}").json()["state"] == "running")
    assert client.delete("/v1/queue").json()["cancelled"] == []
    assert client.delete("/v1/queue?running=1").json()["cancelled"] == [job["id"]]
    assert client.get(f"/v1/jobs/{job['id']}?wait=10").json()["state"] == "cancelled"


def test_retry_with_changes(client):
    first = submit(client, seed=1, params={"step_s": 0, "foo": 1})
    client.get(f"/v1/jobs/{first['id']}?wait=10")
    r = client.post(f"/v1/jobs/{first['id']}/retry", json={"seed": 7, "params": {"foo": 2}},
                    headers={"X-Shutter-Client": "agent-x"})
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["id"] != first["id"] and j["request"]["seed"] == 7 and j["request"]["params"]["foo"] == 2
    assert j["request"]["prompt"] == "x" and j["client"] == "agent-x"
    done = client.get(f"/v1/jobs/{j['id']}?wait=10").json()
    assert done["state"] == "done" and done["result"]["output"] != client.get(
        f"/v1/jobs/{first['id']}").json()["result"]["output"]
    assert client.post(f"/v1/jobs/{first['id']}/retry", json={"model": "x"}).status_code == 400
    assert client.post(f"/v1/jobs/{first['id']}/retry", json={"steps": "many"}).status_code == 400
    assert client.post("/v1/jobs/nope/retry").status_code == 404
    # an empty body retries as is
    assert client.post(f"/v1/jobs/{first['id']}/retry").status_code == 201


def test_job_log_success_and_failure(client):
    ok = submit(client, steps=3)
    client.get(f"/v1/jobs/{ok['id']}?wait=10")
    log = client.get(f"/v1/jobs/{ok['id']}/log").json()
    kinds = [ln["kind"] for ln in log["lines"]]
    assert kinds[0] == "job.queued" and "job.started" in kinds and kinds[-1] == "job.done"
    assert log["lines"][-1].get("output")
    stages = [ln["stage"] for ln in log["lines"] if ln["kind"] == "job.progress"]
    assert len(stages) == len(set(stages))         # one line per stage, not per tick

    bad = submit(client, params={"step_s": 0, "fail": "boom"})
    client.get(f"/v1/jobs/{bad['id']}?wait=10")
    log = client.get(f"/v1/jobs/{bad['id']}/log").json()
    assert log["state"] == "failed" and log["lines"][-1]["kind"] == "job.failed"
    since = log["lines"][0]["ts"]
    later = client.get(f"/v1/jobs/{bad['id']}/log?since={since}").json()["lines"]
    assert len(later) == len(log["lines"]) - 1
    assert client.get("/v1/jobs/nope/log").status_code == 404


def test_events_filter_by_job_and_kind(client, engine):
    a = submit(client)
    b = submit(client)
    client.get(f"/v1/jobs/{b['id']}?wait=10")
    with client.stream("GET", f"/v1/events?job={a['id']}&recent=200&max_events=3") as r:
        evs = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ")]
    assert evs and all(e["job_id"] == a["id"] for e in evs)
    with client.stream("GET", "/v1/events?kinds=job.done&recent=200&max_events=2") as r:
        evs = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ")]
    assert [e["kind"] for e in evs] == ["job.done", "job.done"]
    with client.stream("GET", f"/v1/events?kinds=job.*&job={b['id']}&recent=200&max_events=1") as r:
        evs = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ")]
    assert evs[0]["kind"].startswith("job.")


def test_error_codes(client):
    r = client.get("/v1/jobs/nope")
    assert r.status_code == 404 and r.json()["code"] == "not_found" and r.json()["error"]
    r = client.post("/v1/jobs", json={"prompt": "no model"})
    assert r.status_code == 400 and r.json()["code"] == "bad_request"


def test_models_group_variant_filter_and_single(client):
    rows = client.get("/v1/models").json()["models"]
    d = next(r for r in rows if r["id"] == "dummy")
    assert d["group"] == "dummy" and d["variant_label"] == ""
    assert client.get("/v1/models/dummy").json()["id"] == "dummy"
    assert client.get("/v1/models/nope").json()["code"] == "not_found"
    only = client.get("/v1/models?state=not_loaded").json()["models"]
    assert all(r["state"] == "not_loaded" for r in only)
    assert client.get("/v1/models?kind=no-such-kind").json()["models"] == []


def test_engine_wait_returns_at_once_for_finished_and_unknown(engine):
    assert engine.wait("nope", 5) is None
    job = engine.submit({"model": "dummy", "steps": 1, "params": {"step_s": 0}})
    done = engine.wait(job.id, 10)
    assert done.state.value == "done"
    t0 = time.monotonic()
    assert engine.wait(job.id, 10).state.value == "done" and time.monotonic() - t0 < 0.5


def test_wait_wakes_on_cancel(engine):
    engine.pause()
    job = engine.submit({"model": "dummy", "steps": 1})
    threading.Timer(0.2, lambda: engine.cancel(job.id)).start()
    t0 = time.monotonic()
    assert engine.wait(job.id, 10).state.value == "cancelled" and time.monotonic() - t0 < 3


def test_retry_of_failed_request_gets_its_own_output(client):
    bad = submit(client, params={"step_s": 0, "fail": "boom", "fail_at": 1}, steps=2)
    failed = client.get(f"/v1/jobs/{bad['id']}?wait=10").json()
    assert failed["state"] == "failed"
    r1 = client.post(f"/v1/jobs/{bad['id']}/retry", json={"params": {"fail": None}}).json()
    r2 = client.post(f"/v1/jobs/{bad['id']}/retry", json={"params": {"fail": None}}).json()
    o1 = client.get(f"/v1/jobs/{r1['id']}?wait=10").json()["result"]["output"]
    o2 = client.get(f"/v1/jobs/{r2['id']}?wait=10").json()["result"]["output"]
    assert o1 != o2 and bad["id"] not in o1 and bad["id"] not in o2
