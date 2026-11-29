"""Client leases: a request with params.lease_s is cancelled when its client stops renewing it."""

import pytest

from shutter.core.engine import SubmitError, lease_message
from shutter.server.api import create_app
from shutter.types import JobState

from tests.test_engine import make_engine, req, wait_until


def test_lease_must_be_a_sensible_number(tmp_path):
    eng = make_engine(tmp_path, start=False)
    for bad in ("x", True, 1, 99999):
        with pytest.raises(SubmitError):
            eng.submit(req(lease_s=bad))


def test_running_request_is_cancelled_when_its_lease_runs_out(tmp_path):
    eng = make_engine(tmp_path)
    eng.lease_check_s = 0.05
    try:
        job = eng.submit(req(steps=200, step_s=0.05, lease_s=5))
        wait_until(lambda: eng.get(job.id).state == JobState.RUNNING)
        # pretend 6 s went by without a renewal
        with eng._lock:
            eng._leases[job.id] -= 6
        wait_until(lambda: eng.get(job.id).state == JobState.CANCELLED, timeout=10)
        assert eng.get(job.id).message == lease_message(5)
        assert job.id not in eng.leases()
    finally:
        eng.stop(timeout=5)


def test_renewing_keeps_it_running_and_finishing_drops_the_lease(tmp_path):
    eng = make_engine(tmp_path)
    eng.lease_check_s = 0.05
    try:
        job = eng.submit(req(steps=6, step_s=0.05, lease_s=5))
        wait_until(lambda: eng.get(job.id).state == JobState.RUNNING)
        assert eng.renew_lease(job.id) is True
        left = eng.leases()[job.id]
        assert 4.0 < left <= 5.0
        wait_until(lambda: eng.get(job.id).state == JobState.DONE, timeout=10)
        assert job.id not in eng.leases()
        assert eng.renew_lease(job.id) is False
    finally:
        eng.stop(timeout=5)


def test_queued_request_is_cancelled_with_the_lease_message(tmp_path):
    eng = make_engine(tmp_path, start=False)
    job = eng.submit(req(lease_s=5))
    with eng._lock:
        eng._leases[job.id] -= 10
    assert eng.check_leases() == [job.id]
    got = eng.get(job.id)
    assert got.state == JobState.CANCELLED and got.message == lease_message(5)


def test_no_lease_no_reaping(tmp_path):
    eng = make_engine(tmp_path, start=False)
    job = eng.submit(req())
    assert eng.leases() == {} and eng.check_leases() == []
    assert eng.get(job.id).state == JobState.QUEUED


def test_restart_gives_stored_leased_requests_a_fresh_lease(tmp_path):
    eng = make_engine(tmp_path, start=False)
    job = eng.submit(req(lease_s=30))
    eng.close()
    eng2 = make_engine(tmp_path, start=False)
    assert job.id not in eng2.leases()
    eng2._adopt_stored_leases()
    assert 29 < eng2.leases()[job.id] <= 30


def test_http_heartbeat_and_polling_renew(tmp_path):
    from starlette.testclient import TestClient
    eng = make_engine(tmp_path, start=False)
    client = TestClient(create_app(eng))
    r = client.post("/v1/jobs", json={"model": "dummy", "params": {"lease_s": 10, "step_s": 0}})
    assert r.status_code == 201
    jid = r.json()["id"]
    with eng._lock:
        eng._leases[jid] -= 8
    hb = client.post(f"/v1/jobs/{jid}/heartbeat")
    assert hb.status_code == 200 and hb.json()["lease_renewed"] is True
    assert eng.leases()[jid] > 9
    with eng._lock:
        eng._leases[jid] -= 8
    assert client.get(f"/v1/jobs/{jid}").status_code == 200
    assert eng.leases()[jid] > 9
    assert client.post("/v1/jobs/nope/heartbeat").status_code == 404
    assert client.post("/v1/jobs", json={"model": "dummy", "params": {"lease_s": 1}}).status_code == 400
