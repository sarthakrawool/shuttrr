"""Local peers (0.4.5): every local render job shows its progress, including one that runs on
a second Shuttrr server with its own SHUTTER_HOME and port.

Covers the same-user registry (core/local_registry), the merge in GET /v1/jobs (own jobs
first, no duplicates, nothing stale), the proxying of GET/DELETE to the server that owns a
job, the dashboard wiring, and a real two-server run.
"""

import json
import os
import threading
import time
import urllib.request

import pytest
from starlette.testclient import TestClient

from shutter.core import local_registry
from shutter.core.config import Config
from shutter.core.engine import Engine
from shutter.core.memory import FakeProbe
from shutter.server.api import create_app, serve
from shutter.server.peers import PeerJobs


def wait_until(pred, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.05)
    raise AssertionError("timeout")


@pytest.fixture(autouse=True)
def user_registry(tmp_path, monkeypatch):
    """The tests never touch the real per-user registry file."""
    path = tmp_path / "user" / "servers.json"
    monkeypatch.setattr(local_registry, "registry_path", lambda: path)
    yield path


def make_engine(tmp_path, name):
    cfg = Config(home=str(tmp_path / name), memory_poll_s=0.01, busy_process_pattern=None)
    eng = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0, sample_interval_s=0.01)
    eng.start()
    return eng


@pytest.fixture
def client(tmp_path):
    eng = make_engine(tmp_path, "home")
    yield TestClient(create_app(eng))
    eng.stop(timeout=5)


# ---------------------------------------------------------------- registry


def test_register_and_unregister_round_trip(tmp_path):
    eng = make_engine(tmp_path, "home")
    try:
        token = local_registry.register(eng.config, "127.0.0.1", 19984, version="t")
        assert token == "127.0.0.1:19984"
        data = local_registry.entries()
        assert data["127.0.0.1:19984"]["home"] == eng.config.home
        assert data["127.0.0.1:19984"]["pid"] == os.getpid()
        # this server sees no *other* server (it is filtered out by its own address)
        assert local_registry.live_servers("127.0.0.1", 19984) == []
        assert [p["port"] for p in local_registry.live_servers("127.0.0.1", 8484)] == [19984]
        assert local_registry.unregister(token) is True
        assert local_registry.entries() == {}
        assert local_registry.unregister(token) is False
    finally:
        eng.stop(timeout=5)


def test_wildcard_bind_is_registered_as_loopback(tmp_path):
    eng = make_engine(tmp_path, "home")
    try:
        local_registry.register(eng.config, "0.0.0.0", 19984, version="t")
        assert "127.0.0.1:19984" in local_registry.entries()
        assert local_registry.live_servers("127.0.0.1", 8484)[0]["host"] == "127.0.0.1"
    finally:
        eng.stop(timeout=5)


def test_stale_entries_are_dropped(user_registry, tmp_path):
    eng = make_engine(tmp_path, "home")
    try:
        old = time.time() - 10 * local_registry.STALE_AFTER_S
        # dead pid
        local_registry.register(eng.config, "127.0.0.1", 19984, version="t")
        data = local_registry.entries()
        data["127.0.0.1:19984"]["pid"] = 2 ** 24        # no such process
        local_registry._write(user_registry, data)
        assert local_registry.live_servers("127.0.0.1", 8484) == []
        # a live pid, but nobody refreshed it for a long time
        local_registry.register(eng.config, "127.0.0.1", 19984, version="t")
        data = local_registry.entries()
        data["127.0.0.1:19984"]["last_seen"] = old
        local_registry._write(user_registry, data)
        assert local_registry.live_servers("127.0.0.1", 8484) == []
        # a refresh brings it back
        local_registry.register(eng.config, "127.0.0.1", 19984, version="t")
        assert [p["port"] for p in local_registry.live_servers("127.0.0.1", 8484)] == [19984]
    finally:
        eng.stop(timeout=5)


def test_two_servers_share_the_file_without_clobbering(tmp_path):
    a = make_engine(tmp_path, "homeA")
    b = make_engine(tmp_path, "homeB")
    try:
        local_registry.register(a.config, "127.0.0.1", 19984, version="t")
        local_registry.register(b.config, "127.0.0.1", 19990, version="t")
        homes = {e["home"] for e in local_registry.entries().values()}
        assert homes == {a.config.home, b.config.home}
        assert sorted(p["port"] for p in local_registry.live_servers("127.0.0.1", 1)) == [19984, 19990]
    finally:
        a.stop(timeout=5)
        b.stop(timeout=5)


def test_unregister_keeps_a_replacement_server(tmp_path):
    """A new server took over the same host:port: the old one must not delete its entry."""
    eng = make_engine(tmp_path, "home")
    try:
        token = local_registry.register(eng.config, "127.0.0.1", 19984, version="t")
        data = local_registry.entries()
        data["127.0.0.1:19984"]["pid"] = os.getpid() + 777   # pretend a different process took it
        local_registry._write(local_registry.registry_path(), data)
        assert local_registry.unregister(token) is False
        assert "127.0.0.1:19984" in local_registry.entries()
    finally:
        eng.stop(timeout=5)


def test_serve_registers_and_unregisters(tmp_path):
    eng = make_engine(tmp_path, "home")
    serve(eng, host="127.0.0.1", port=19984, _run=lambda *a, **kw: None)   # uvicorn run stubbed off
    assert local_registry.entries() == {}          # clean exit leaves nothing stale behind
    assert not eng.running


# ---------------------------------------------------------------- merged /v1/jobs


@pytest.fixture
def peers_client(tmp_path, monkeypatch):
    """A server with a fake peer: `_peers`/`_request` stand in for the HTTP layer, so the real
    fetch (annotation, cache) and merge path runs."""
    eng = make_engine(tmp_path, "home")
    app = create_app(eng)
    peers = app.state.peers
    rows = [{
        "id": "peerjob1", "state": "running", "progress": 0.46, "stage": "segment 2/2",
        "created_at": time.time() - 30, "started_at": time.time() - 29, "finished_at": None,
        "message": "", "result": {}, "node": "local", "client": "shutter-cli/0.4.3",
        "request": {"model": "longcat-avatar-1.6-8bit", "prompt": "walk", "seed": 1941},
    }, {
        "id": "peerjob2", "state": "done", "progress": 1.0, "created_at": time.time() - 60,
        "started_at": time.time() - 60, "finished_at": time.time() - 5, "message": "",
        "result": {"output": "/x/out.mp4"}, "node": "local", "client": None,
        "request": {"model": "dummy", "prompt": "", "seed": 1},
    }]
    monkeypatch.setattr(peers, "_peers",
                        lambda: [{"key": "127.0.0.1:19984", "host": "127.0.0.1", "port": 19984,
                                  "home": eng.config.home, "pid": os.getpid()}])
    monkeypatch.setattr(peers, "_request", lambda peer, method, path: {"jobs": rows})
    yield TestClient(app), peers, rows
    eng.stop(timeout=5)


def test_peer_jobs_show_in_the_merged_listing(peers_client):
    client, peers, rows = peers_client
    d = client.get("/v1/jobs").json()
    ids = {j["id"] for j in d["jobs"]}
    assert "peerjob1" in ids and "peerjob2" in ids
    peer = next(j for j in d["jobs"] if j["id"] == "peerjob1")
    assert peer["server"] == "127.0.0.1:19984"
    assert peer["server_port"] == 19984
    assert peer["server_home"].endswith("home")
    assert peer["request"]["model"] == "longcat-avatar-1.6-8bit"


def test_own_job_wins_a_duplicate_id(peers_client, monkeypatch):
    client, peers, rows = peers_client
    r = client.post("/v1/jobs", json={"model": "dummy", "prompt": "own", "steps": 2, "params": {"step_s": 0}})
    assert r.status_code == 201, r.text
    jid = r.json()["id"]
    rows.append({**rows[0], "id": jid, "state": "failed", "message": "peer copy"})
    d = client.get("/v1/jobs").json()
    mine = [j for j in d["jobs"] if j["id"] == jid]
    assert len(mine) == 1 and mine[0].get("server") is None and mine[0]["state"] != "failed"


def test_peers_param_turns_the_merge_off(peers_client):
    client, peers, rows = peers_client
    d = client.get("/v1/jobs?peers=0").json()
    assert {j["id"] for j in d["jobs"]} & {"peerjob1", "peerjob2"} == set()


def test_state_filter_applies_to_peer_rows_too(peers_client):
    client, peers, rows = peers_client
    d = client.get("/v1/jobs?state=running").json()
    ids = {j["id"] for j in d["jobs"]}
    assert "peerjob1" in ids and "peerjob2" not in ids


def test_a_peers_own_fetch_lists_its_jobs_only(peers_client):
    """The header a peer fetch carries breaks the ask-each-other loop: the receiver does not
    merge its own peers into that response."""
    client, peers, rows = peers_client
    d = client.get("/v1/jobs", headers={"X-Shutter-Peers": "1"}).json()
    assert {j["id"] for j in d["jobs"]} & {"peerjob1", "peerjob2"} == set()


def test_a_dead_peer_contributes_nothing(peers_client, monkeypatch):
    client, peers, rows = peers_client
    def boom():
        raise OSError("connection refused")
    monkeypatch.setattr(peers, "fetch_jobs", boom)
    r = client.get("/v1/jobs")
    assert r.status_code == 200
    assert {j["id"] for j in r.json()["jobs"]} & {"peerjob1", "peerjob2"} == set()


def test_peer_jobs_never_enter_the_queue_counts(peers_client):
    client, peers, rows = peers_client
    s = client.get("/v1/system").json()
    assert s["queue"]["running"] == 0 and s["queue"]["done"] == 0
    q = client.get("/v1/queue").json()
    assert q["running"] is None and q["queued"] == []


def test_fetch_jobs_annotates_real_peer_rows(tmp_path, monkeypatch):
    """With no canned rows: a stubbed transport (the layer that talks to the peer's HTTP API)."""
    eng = make_engine(tmp_path, "home")
    try:
        peers = PeerJobs(eng)
        called = {}
        def fake_request(peer, method, path):
            called["url"] = peers._url(peer, path)
            return {"jobs": [{"id": "237ccefc8e7a", "state": "running", "progress": 0.46,
                              "request": {"model": "longcat-avatar-1.6-8bit", "prompt": "walk"}}]}
        monkeypatch.setattr(peers, "_request", fake_request)
        local_registry.register(eng.config, "127.0.0.1", 19984, version="t")   # another server
        rows = peers.fetch_jobs()
        assert called["url"].startswith("http://127.0.0.1:19984/v1/jobs")
        assert rows[0]["server"] == "127.0.0.1:19984" and rows[0]["id"] == "237ccefc8e7a"
        assert peers.fetch_jobs() == rows          # inside the TTL the peers are not asked again
    finally:
        eng.stop(timeout=5)


def test_fetch_jobs_never_asks_about_itself(tmp_path):
    eng = make_engine(tmp_path, "home")
    try:
        peers = PeerJobs(eng)
        peers.set_self("127.0.0.1", 19984)
        local_registry.register(eng.config, "127.0.0.1", 19984, version="t")
        assert peers._peers() == []
    finally:
        eng.stop(timeout=5)


# ---------------------------------------------------------------- proxying


@pytest.fixture
def proxy_client(tmp_path, monkeypatch):
    eng = make_engine(tmp_path, "home")
    app = create_app(eng)
    peers = app.state.peers
    owner = {"base": "127.0.0.1:19984", "calls": []}
    def fake_proxy(job_id, method):
        owner["calls"].append((method, job_id))
        if job_id == "237ccefc8e7a":
            return {"id": job_id, "state": "cancelled", "progress": 0.46, "message": "cancelled",
                    "request": {"model": "longcat-avatar-1.6-8bit", "prompt": "walk"}, "server": owner["base"]}
        return None
    monkeypatch.setattr(peers, "_proxy", fake_proxy)
    monkeypatch.setattr(peers, "fetch_jobs", lambda: [])
    yield TestClient(app), owner
    eng.stop(timeout=5)


def test_cancel_falls_back_to_the_owning_peer(proxy_client):
    client, owner = proxy_client
    r = client.delete("/v1/jobs/237ccefc8e7a")
    assert r.status_code == 200 and r.json()["state"] == "cancelled"
    assert ("DELETE", "237ccefc8e7a") in owner["calls"]


def test_get_falls_back_to_the_owning_peer(proxy_client):
    client, owner = proxy_client
    r = client.get("/v1/jobs/237ccefc8e7a")
    assert r.status_code == 200 and r.json()["id"] == "237ccefc8e7a"
    assert ("GET", "237ccefc8e7a") in owner["calls"]


def test_unknown_id_is_still_a_404(proxy_client):
    client, owner = proxy_client
    assert client.get("/v1/jobs/nope").status_code == 404
    assert client.delete("/v1/jobs/nope").status_code == 404


# ---------------------------------------------------------------- the dashboard


def test_dashboard_shows_where_a_peer_request_runs():
    from shutter.server.api import DASHBOARD
    page = DASHBOARD.read_text(encoding="utf-8")
    assert 'j.server ? "on " + j.server : ""' in page        # origin tag on the row
    assert "if (j.server)" in page                          # origin in the detail pane
    assert "function peerLive()" in page                    # 3 s refresh keeps peer rows moving
    assert "if (peerLive()) startPolling(); else stopPolling();" in page


# ---------------------------------------------------------------- a real two-server run


class PeerServer:
    """A real HTTP Shuttrr server, the way serve() sets one up (registry + peers + engine)."""

    def __init__(self, home, port):
        import uvicorn
        cfg = Config(home=str(home), memory_poll_s=0.01, busy_process_pattern=None, port=port)
        self.engine = Engine(cfg, probe=FakeProbe(), protected=[], watch_interval_s=0,
                             sample_interval_s=0.01)
        self.app = create_app(self.engine)
        self.app.state.peers.set_self("127.0.0.1", port)
        self.token = local_registry.register(cfg, "127.0.0.1", port, version="test")
        self.engine.start()
        self.server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=port,
                                                    log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.port = port

    def __enter__(self):
        self.thread.start()
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/health", timeout=1)
                return self
            except Exception:
                time.sleep(0.05)
        raise AssertionError("peer server did not come up")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=5)
        local_registry.unregister(self.token)
        self.engine.stop(timeout=5)


def _free_port():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.loads(r.read())


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_two_real_servers_show_each_others_jobs(tmp_path):
    port_a, port_b = _free_port(), _free_port()
    with PeerServer(tmp_path / "homeA", port_a) as a, PeerServer(tmp_path / "homeB", port_b) as b:
        # submit on A and wait for it to finish there
        req = urllib.request.Request(
            f"http://127.0.0.1:{port_a}/v1/jobs?wait=10",
            data=json.dumps({"model": "dummy", "prompt": "x", "steps": 2, "params": {"step_s": 0}}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        job = json.loads(urllib.request.urlopen(req, timeout=15).read())
        assert job["state"] == "done"
        # B lists it, marked with A's address and home
        d = _get(f"http://127.0.0.1:{port_b}/v1/jobs")
        row = next(j for j in d["jobs"] if j["id"] == job["id"])
        assert row["server"] == f"127.0.0.1:{port_a}"
        assert row["server_home"].endswith("homeA")
        # B can read and cancel a running request on A through its own API
        req = urllib.request.Request(
            f"http://127.0.0.1:{port_a}/v1/jobs",
            data=json.dumps({"model": "dummy", "prompt": "slow", "steps": 500}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        slow = json.loads(urllib.request.urlopen(req, timeout=15).read())
        got = _get(f"http://127.0.0.1:{port_b}/v1/jobs/{slow['id']}")
        assert got["id"] == slow["id"] and got["server"] == f"127.0.0.1:{port_a}"
        cancelled = json.loads(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{port_b}/v1/jobs/{slow['id']}", method="DELETE"), timeout=10).read())
        assert cancelled["state"] in ("cancelled", "running")
        assert cancelled.get("cancel_requested") is True
        wait_until(lambda: _get(f"http://127.0.0.1:{port_b}/v1/jobs/{slow['id']}")["state"] == "cancelled")
        # with A gone its rows disappear from B: nothing stale lingers
        a.__exit__(None, None, None)
        wait_until(lambda: all(j["id"] != slow["id"] for j in _get(f"http://127.0.0.1:{port_b}/v1/jobs")["jobs"]))
