"""Deleting request history: JobStore.delete_terminal, Engine.delete_history and
DELETE /v1/jobs/history.

Only finished rows (done, failed, cancelled) are removed, either all of them
({"all": true}) or a chosen list ({"ids": [...]}). Live requests (queued,
waiting_memory, running) are never deleted. Each deleted request's recorded
generated output file(s) are deleted too when they resolve inside the configured
output directory; already-missing files are reported gracefully, while paths
outside the output base (including symlinks resolving outside), model, work,
cache and config files and request inputs are never touched.
"""

import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from shutter.core.config import Config
from shutter.core.engine import Engine
from shutter.core.memory import FakeProbe
from shutter.core.queue import JobStore
from shutter.server.api import create_app
from shutter.types import Job, JobRequest, JobState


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


def finished(client, **kw):
    job = submit(client, **kw)
    r = client.get(f"/v1/jobs/{job['id']}?wait=10")
    assert r.status_code == 200
    return r.json()


def queued_ids(client):
    return {j["id"] for j in client.get("/v1/jobs?state=queued").json()["jobs"]}


# -- store ---------------------------------------------------------------------------


def test_store_delete_terminal_selected_and_all():
    store = JobStore(":memory:")
    try:
        for jid, state in [
            ("done-1", JobState.DONE), ("done-2", JobState.DONE), ("failed-1", JobState.FAILED),
            ("cancelled-1", JobState.CANCELLED), ("queued-1", JobState.QUEUED),
            ("waiting-1", JobState.WAITING_MEMORY), ("running-1", JobState.RUNNING),
        ]:
            store.add(Job(request=JobRequest(model="dummy", prompt=jid), id=jid, state=state))

        assert store.delete_terminal([]) == []
        assert set(store.delete_terminal(["done-1", "running-1", "missing", "done-1"])) == {"done-1"}
        assert store.get("done-1") is None
        assert store.get("running-1") is not None
        assert store.delete_terminal(["done-1"]) == []

        removed = store.delete_terminal_jobs()
        assert {j.id for j in removed} == {"done-2", "failed-1", "cancelled-1"}
        assert {j.id for j in store.list(limit=100)} == {"queued-1", "waiting-1", "running-1"}
        assert store.delete_terminal() == []
    finally:
        store.close()


# -- clear all -----------------------------------------------------------------------


def test_clear_all_deletes_finished_and_their_outputs_keeps_live_and_model_files(client, engine, tmp_path):
    done = finished(client, prompt="delete this picture file")
    assert done["state"] == "done"
    output = Path(done["result"]["output"])
    assert output.is_file()

    failed = finished(client, params={"step_s": 0, "fail": "boom", "fail_at": 0})
    assert failed["state"] == "failed"

    keep_file = tmp_path / "home" / "models" / "keep.bin"
    keep_file.parent.mkdir(parents=True, exist_ok=True)
    keep_file.write_bytes(b"model weights stay")

    engine.pause()
    cancelled = submit(client, prompt="cancel this one")
    r = client.delete(f"/v1/jobs/{cancelled['id']}")
    assert r.status_code == 200
    wait_until(lambda: client.get(f"/v1/jobs/{cancelled['id']}").json()["state"] == "cancelled")
    live = submit(client, prompt="still queued")

    r = client.request("DELETE", "/v1/jobs/history", json={"all": True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["deleted"]) == {done["id"], failed["id"], cancelled["id"]}
    assert body["skipped"] == []
    assert body["deleted_files"] == [str(output)]
    assert body["missing_files"] == []
    assert body["skipped_files"] == []

    assert engine.get(done["id"]) is None
    assert engine.get(failed["id"]) is None
    assert engine.get(cancelled["id"]) is None
    assert engine.get(live["id"]) is not None and engine.get(live["id"]).state == JobState.QUEUED
    assert queued_ids(client) == {live["id"]}
    listed = {j["id"] for j in client.get("/v1/jobs?limit=200").json()["jobs"]}
    assert listed == {live["id"]}

    # The deleted request's generated output is gone; model files are untouched.
    assert not output.exists()
    assert keep_file.read_bytes() == b"model weights stay"

    # The deleted request's in-memory log is gone too.
    assert engine.joblog.lines(done["id"]) == []
    assert client.get(f"/v1/jobs/{done['id']}/log").status_code == 404

    # Nothing left to clear.
    assert client.request("DELETE", "/v1/jobs/history", json={"all": True}).json() == {
        "deleted": [], "skipped": [], "deleted_files": [], "missing_files": [], "skipped_files": []}

    # The live request was not cancelled by clearing history.
    assert client.get(f"/v1/jobs/{live['id']}").json()["state"] == "queued"


# -- selected only -------------------------------------------------------------------


def test_delete_selected_only_deletes_only_those_requests_and_outputs(client, engine):
    done1 = finished(client, prompt="delete me one")
    done2 = finished(client, prompt="delete me two")
    done3 = finished(client, prompt="keep me three")
    failed = finished(client, params={"step_s": 0, "fail": "boom", "fail_at": 0})
    out1 = Path(done1["result"]["output"])
    out2 = Path(done2["result"]["output"])
    out3 = Path(done3["result"]["output"])
    assert out1.is_file() and out2.is_file() and out3.is_file()

    engine.pause()
    live = submit(client, prompt="still waiting")

    r = client.request("DELETE", "/v1/jobs/history",
                       json={"ids": [done1["id"], done2["id"], live["id"], "missing-id", failed["id"]]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body["deleted"]) == {done1["id"], done2["id"], failed["id"]}
    assert body["skipped"] == [
        {"id": live["id"], "reason": "not_finished"},
        {"id": "missing-id", "reason": "not_found"},
    ]
    assert set(body["deleted_files"]) == {str(out1), str(out2)}
    assert body["missing_files"] == []

    assert engine.get(done1["id"]) is None and engine.get(done2["id"]) is None
    assert engine.get(failed["id"]) is None
    assert engine.get(done3["id"]) is not None and engine.get(done3["id"]).state == JobState.DONE
    assert engine.get(live["id"]) is not None and engine.get(live["id"]).state == JobState.QUEUED
    assert queued_ids(client) == {live["id"]}
    remaining = {j["id"] for j in client.get("/v1/jobs?limit=200").json()["jobs"]}
    assert remaining == {done3["id"], live["id"]}

    # Outputs of the deleted requests are gone; the unselected request's output and log stay.
    assert not out1.exists() and not out2.exists()
    assert out3.is_file()
    assert engine.joblog.lines(done1["id"]) == []
    assert client.get(f"/v1/jobs/{done3['id']}/log").status_code == 200
    assert engine.joblog.lines(done3["id"]) != []

    # A single selected request deletes only itself and its output.
    r = client.request("DELETE", "/v1/jobs/history", json={"ids": [done3["id"]]})
    assert r.json() == {"deleted": [done3["id"]], "skipped": [],
                        "deleted_files": [str(out3)], "missing_files": [], "skipped_files": []}
    assert not out3.exists()
    assert {j["id"] for j in client.get("/v1/jobs?limit=200").json()["jobs"]} == {live["id"]}


def test_missing_generated_file_is_skipped_gracefully(client):
    done = finished(client, prompt="file goes missing first")
    output = Path(done["result"]["output"])
    assert output.is_file()
    output.unlink()

    r = client.request("DELETE", "/v1/jobs/history", json={"ids": [done["id"]]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["deleted"] == [done["id"]]
    assert body["deleted_files"] == []
    assert body["missing_files"] == [str(output)]
    assert body["skipped_files"] == []
    assert not output.exists()


def test_output_inside_the_output_base_is_deleted(client, tmp_path):
    output_base = tmp_path / "home" / "outputs"
    nested = output_base / "nested" / "my-picture.png"
    done = finished(client, prompt="written inside the output folder", output=str(nested))
    assert done["state"] == "done" and nested.is_file()

    body = client.request("DELETE", "/v1/jobs/history", json={"ids": [done["id"]]}).json()
    assert body["deleted"] == [done["id"]]
    assert body["deleted_files"] == [str(nested)]
    assert not nested.exists()
    assert output_base.is_dir()


def test_output_outside_the_output_base_is_never_deleted(client, tmp_path):
    custom = tmp_path / "elsewhere" / "my-picture.png"
    done = finished(client, prompt="written somewhere custom", output=str(custom))
    assert done["state"] == "done" and custom.is_file()

    body = client.request("DELETE", "/v1/jobs/history", json={"ids": [done["id"]]}).json()
    assert body["deleted"] == [done["id"]]
    assert body["deleted_files"] == []
    assert body["missing_files"] == []
    assert body["skipped_files"] == [str(custom)]
    assert custom.read_bytes() == Path(done["result"]["output"]).read_bytes()


def test_symlink_in_output_base_pointing_outside_is_never_deleted(client, engine, tmp_path):
    output_base = tmp_path / "home" / "outputs"
    output_base.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside file")
    link = output_base / "link.png"
    link.symlink_to(outside)

    engine.store.add(Job(request=JobRequest(model="dummy", prompt="symlinked output"),
                         id="symlink-job", state=JobState.DONE,
                         result={"output": str(link)}))

    body = client.request("DELETE", "/v1/jobs/history", json={"ids": ["symlink-job"]}).json()
    assert body["deleted"] == ["symlink-job"]
    assert body["deleted_files"] == []
    assert body["skipped_files"] == [str(link)]
    assert outside.read_bytes() == b"outside file"
    assert link.is_symlink()


def test_every_recorded_output_file_is_deleted_and_directories_are_skipped(client, engine, tmp_path):
    output_base = tmp_path / "home" / "outputs"
    output_base.mkdir(parents=True, exist_ok=True)
    first = output_base / "one.png"
    second = output_base / "two.png"
    first.write_bytes(b"a")
    second.write_bytes(b"b")
    folder = output_base / "not-a-file"
    folder.mkdir()

    engine.store.add(Job(request=JobRequest(model="dummy", prompt="two pictures"),
                         id="multi", state=JobState.DONE,
                         result={"output": str(first), "outputs": [str(first), str(second), str(folder)]}))

    body = client.request("DELETE", "/v1/jobs/history", json={"ids": ["multi"]}).json()
    assert body["deleted"] == ["multi"]
    assert set(body["deleted_files"]) == {str(first), str(second)}
    assert body["skipped_files"] == [str(folder)]
    assert not first.exists() and not second.exists()
    assert folder.is_dir()


def test_output_paths_that_are_model_work_cache_or_input_files_are_never_deleted(client, engine, tmp_path):
    home = tmp_path / "home"
    model_file = home / "models" / "weights.safetensors"
    work_file = home / "work" / "temp.png"
    cache_file = home / "cache" / "cached.png"
    input_file = home / "outputs" / "input.png"
    for file in (model_file, work_file, cache_file, input_file):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(file.name.encode())

    # Synthetic finished rows whose recorded output points at protected files.
    engine.store.add(Job(request=JobRequest(model="dummy", prompt="bad model path"),
                         id="bad-model", state=JobState.DONE,
                         result={"output": str(model_file)}))
    engine.store.add(Job(request=JobRequest(model="dummy", prompt="bad work path"),
                         id="bad-work", state=JobState.DONE,
                         result={"output": str(work_file)}))
    engine.store.add(Job(request=JobRequest(model="dummy", prompt="bad cache path"),
                         id="bad-cache", state=JobState.DONE,
                         result={"output": str(cache_file)}))
    engine.store.add(Job(request=JobRequest(model="dummy", prompt="same as input", inputs={"image": str(input_file)}),
                         id="bad-input", state=JobState.DONE,
                         result={"output": str(input_file)}))

    ids = ["bad-model", "bad-work", "bad-cache", "bad-input"]
    body = client.request("DELETE", "/v1/jobs/history", json={"ids": ids}).json()
    assert set(body["deleted"]) == set(ids)
    assert body["deleted_files"] == []
    assert set(body["skipped_files"]) == {str(model_file), str(work_file), str(cache_file), str(input_file)}
    assert model_file.read_bytes() == b"weights.safetensors"
    assert work_file.read_bytes() == b"temp.png"
    assert cache_file.read_bytes() == b"cached.png"
    assert input_file.read_bytes() == b"input.png"


def test_delete_history_never_deletes_a_running_request(client, engine):
    done = finished(client)
    live = submit(client, params={"step_s": 0.05, "steps": 60}, prompt="running slowly")
    wait_until(lambda: client.get(f"/v1/jobs/{live['id']}").json()["state"] == "running")

    body = client.request("DELETE", "/v1/jobs/history", json={"ids": [done["id"], live["id"]]}).json()
    assert body["deleted"] == [done["id"]]
    assert body["skipped"] == [{"id": live["id"], "reason": "not_finished"}]
    assert client.get(f"/v1/jobs/{live['id']}").json()["state"] == "running"

    # Clear-all skips the running request too and leaves it in the list.
    body = client.request("DELETE", "/v1/jobs/history", json={"all": True}).json()
    assert body["deleted"] == []
    assert client.get(f"/v1/jobs/{live['id']}").status_code == 200


# -- request validation --------------------------------------------------------------


@pytest.mark.parametrize("body", [
    None,
    b"{",
    b"[]",
    {},
    {"all": False},
    {"all": 1},
    {"all": True, "ids": ["x"]},
    {"ids": []},
    {"ids": "abc"},
    {"ids": [""]},
    {"ids": ["   "]},
    {"ids": [1]},
    {"all": True, "unexpected": True},
])
def test_delete_history_rejects_bad_bodies(client, body):
    if body is None:
        r = client.request("DELETE", "/v1/jobs/history")
    elif isinstance(body, bytes):
        r = client.request("DELETE", "/v1/jobs/history", content=body,
                           headers={"content-type": "application/json"})
    else:
        r = client.request("DELETE", "/v1/jobs/history", json=body)
    assert r.status_code == 400, r.text
    assert r.json()["code"] == "bad_request"
    assert r.json()["error"]


def test_cancel_by_id_route_still_works(client, engine):
    engine.pause()
    job = submit(client)
    r = client.delete(f"/v1/jobs/{job['id']}")
    assert r.status_code == 200 and r.json()["state"] == "cancelled"
    assert client.delete("/v1/jobs/nope").status_code == 404
