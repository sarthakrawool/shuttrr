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

import threading
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from shutter.adapters.dummy import DummyImageAdapter
from shutter.core.config import Config
from shutter.core.engine import Engine
from shutter.core.memory import FakeProbe
from shutter.core.queue import JobStore
from shutter.core.registry import Registry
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


# -- clear error messages and error paths --------------------------------------------


def test_delete_history_bad_body_errors_are_clear(client):
    cases = [
        (None, "body must be"),
        (b"{", "body must be JSON"),
        (b"[]", "body must be"),
        ({}, "send either"),
        ({"all": False}, '"all" must be true'),
        ({"all": True, "ids": ["x"]}, "send either"),
        ({"ids": []}, '"ids" must be a non-empty list of request ids'),
        ({"ids": ["ok", 3]}, '"ids" must be a non-empty list of request ids'),
        ({"all": True, "oops": 1}, "unexpected field: oops"),
    ]
    for body, fragment in cases:
        if body is None:
            r = client.request("DELETE", "/v1/jobs/history")
        elif isinstance(body, bytes):
            r = client.request("DELETE", "/v1/jobs/history", content=body,
                               headers={"content-type": "application/json"})
        else:
            r = client.request("DELETE", "/v1/jobs/history", json=body)
        assert r.status_code == 400, (body, r.text)
        err = r.json()
        assert err["code"] == "bad_request"
        assert err["detail"] == err["error"]
        assert fragment in err["error"], (body, err["error"])
        assert len(err["error"]) > 10


def test_delete_history_engine_error_returns_clear_500(client, engine, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(engine, "delete_history", boom)
    r = client.request("DELETE", "/v1/jobs/history", json={"all": True})
    assert r.status_code == 500
    body = r.json()
    assert body["code"] == "server_error"
    assert "could not delete request history" in body["error"]
    assert "database is locked" in body["error"]
    assert body["detail"] == body["error"]


def test_selected_delete_deduplicates_ids_and_unknown_ids_report_not_found(client):
    done = finished(client, prompt="delete once")
    body = client.request("DELETE", "/v1/jobs/history",
                          json={"ids": [done["id"], done["id"], "ghost", "ghost"]}).json()
    assert body["deleted"] == [done["id"]]
    assert body["skipped"] == [{"id": "ghost", "reason": "not_found"}]
    again = client.request("DELETE", "/v1/jobs/history", json={"ids": [done["id"]]}).json()
    assert again["deleted"] == []
    assert again["skipped"] == [{"id": done["id"], "reason": "not_found"}]


# -- concurrency: delete vs finishing requests and duplicate deletes -----------------


def test_delete_history_waits_for_finishing_request_and_drops_its_log(client, engine, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    orig = engine._telemetry_job

    def blocking_telemetry(job, state, message):
        entered.set()
        assert release.wait(5)
        return orig(job, state, message)

    monkeypatch.setattr(engine, "_telemetry_job", blocking_telemetry)
    job = submit(client, prompt="finishing while history clears")

    # The request is inside _finish (row already updated to done, event not published yet).
    assert entered.wait(5)
    result: dict = {}

    def delete_all():
        result.update(engine.delete_history(all_finished=True))

    t = threading.Thread(target=delete_all)
    t.start()
    time.sleep(0.1)
    assert t.is_alive(), "the delete must wait for the finishing request's locked finalization"
    release.set()
    t.join(5)
    assert not t.is_alive()
    assert result["deleted"] == [job["id"]]
    assert engine.get(job["id"]) is None
    # No job.done log line may be recorded after the row and its log were forgotten.
    assert engine.joblog.lines(job["id"]) == []
    assert engine.worker_errors == []


def test_finish_and_fail_unfinished_never_resurrect_a_deleted_row(engine):
    job = Job(request=JobRequest(model="dummy", prompt="deleted first"), id="gone-job", state=JobState.DONE)
    engine.store.add(job)
    assert engine.delete_history(ids=["gone-job"])["deleted"] == ["gone-job"]

    engine._finish(job, JobState.FAILED, "late failure")
    engine._fail_unfinished(job, RuntimeError("late crash"))
    assert engine.store.get("gone-job") is None
    assert engine.get("gone-job") is None
    assert engine.joblog.lines("gone-job") == []


def test_upgrade_follow_up_after_concurrent_history_delete_leaves_no_worker_error(tmp_path, monkeypatch):
    class FakeUpscaler(DummyImageAdapter):
        family = "fake-upscaler"
        task = "image-upscale"

    cfg = Config(home=str(tmp_path / "up-home"), memory_poll_s=0.01, busy_process_pattern=None,
                 models={"img": {"adapter": "dummy-image"}, "up": {"adapter": "fake-upscaler"}})
    reg = Registry(cfg, families={"fake-upscaler": FakeUpscaler})
    eng = Engine(cfg, probe=FakeProbe(), protected=[], registry=reg,
                 watch_interval_s=0, sample_interval_s=0.01)
    eng.start()
    try:
        eng.pause()
        holder: list[str] = []
        deleted = threading.Event()
        orig_submit = eng.submit

        def submit_with_delete(request, client=None):
            model = request.get("model") if isinstance(request, dict) else request.model
            job = orig_submit(request, client=client)
            if model == "img":
                holder.append(job.id)
            elif model == "up" and holder and not deleted.is_set():
                deleted.set()
                # The parent finished; remove it (row, log and generated output) before
                # the post-finish loop records the upscale child id on it.
                res = eng.delete_history(ids=[holder[0]])
                assert res["deleted"] == [holder[0]]
            return job

        monkeypatch.setattr(eng, "submit", submit_with_delete)
        parent = eng.submit(JobRequest(model="img", width=64, height=64,
                                       params={"step_s": 0, "steps": 1, "upscale": "2x"}))
        assert holder == [parent.id]
        eng.resume()

        def child_finished():
            rows = eng.store.list(limit=100)
            return len(rows) == 1 and rows[0].state in (JobState.DONE, JobState.FAILED)

        wait_until(child_finished)
        assert deleted.is_set(), "the child submit must have raced the parent's history delete"
        assert eng.store.get(parent.id) is None
        assert eng.joblog.lines(parent.id) == []
        assert eng.worker_errors == []
        assert eng.store.list(limit=100)[0].request.model == "up"
    finally:
        eng.stop(timeout=5)
        eng.store.close()


def test_concurrent_selected_deletes_never_claim_the_same_row_twice(client, engine):
    ids = [finished(client, prompt=f"concurrent {i}")["id"] for i in range(8)]
    barrier = threading.Barrier(3)
    results: list[dict] = []

    def worker():
        barrier.wait()
        results.append(engine.delete_history(ids=ids))

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(results) == 3
    claimed = [jid for r in results for jid in r["deleted"]]
    assert sorted(claimed) == sorted(ids)
    skipped = [s for r in results for s in r["skipped"]]
    assert sorted(s["id"] for s in skipped) == sorted(ids * 2)
    assert all(s["reason"] == "not_found" for s in skipped)
    assert engine.store.list(limit=100) == []


def test_clear_all_racing_finishing_requests_leaves_no_crash_or_orphan_log(client, engine):
    engine.pause()
    jobs = [submit(client, prompt=f"race {i}", params={"step_s": 0.003, "steps": 2}) for i in range(10)]
    stop = threading.Event()
    errors: list[BaseException] = []

    def clearer():
        try:
            while not stop.is_set():
                engine.delete_history(all_finished=True)
                time.sleep(0.001)
        except BaseException as e:  # noqa: BLE001 - reported by the test
            errors.append(e)

    t = threading.Thread(target=clearer)
    t.start()
    engine.resume()
    try:
        def settled(job):
            row = engine.store.get(job["id"])
            return row is None or row.state in (JobState.DONE, JobState.FAILED, JobState.CANCELLED)

        wait_until(lambda: all(settled(j) for j in jobs), timeout=10)
    finally:
        stop.set()
        t.join(5)
    assert errors == []
    engine.delete_history(all_finished=True)
    assert engine.store.list(limit=200) == []
    assert engine.worker_errors == []
    for job in jobs:
        assert engine.joblog.lines(job["id"]) == []


# -- large histories -----------------------------------------------------------------


def test_large_history_clear_all_deletes_rows_and_files_promptly(client, engine, tmp_path):
    output_dir = tmp_path / "home" / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    total = 1200
    files = []
    for i in range(total):
        out = output_dir / f"bulk-{i}.json"
        out.write_bytes(b"{}")
        files.append(out)
        engine.store.add(Job(request=JobRequest(model="dummy", prompt=f"bulk {i}", output=str(out)),
                             id=f"bulk-{i}", state=JobState.DONE, result={"output": str(out)}))
    engine.pause()
    live = submit(client, prompt="keep across bulk clear")

    t0 = time.perf_counter()
    body = client.request("DELETE", "/v1/jobs/history", json={"all": True}).json()
    elapsed = time.perf_counter() - t0

    assert len(body["deleted"]) == total
    assert set(body["deleted_files"]) == {str(p) for p in files}
    assert body["missing_files"] == [] and body["skipped_files"] == []
    assert not any(p.exists() for p in files)
    assert engine.store.counts()[JobState.QUEUED.value] == 1
    assert engine.get(live["id"]) is not None
    assert elapsed < 10.0, f"clearing {total} history rows took {elapsed:.2f}s"


def test_large_selected_history_deletes_across_chunks(client, engine):
    total = 900
    for i in range(total):
        engine.store.add(Job(request=JobRequest(model="dummy", prompt=f"selected bulk {i}"),
                             id=f"sel-{i}", state=JobState.DONE, result={}))
    ids = [f"sel-{i}" for i in range(total)]
    t0 = time.perf_counter()
    body = client.request("DELETE", "/v1/jobs/history", json={"ids": ids}).json()
    elapsed = time.perf_counter() - t0

    assert set(body["deleted"]) == set(ids)
    assert body["skipped"] == []
    assert engine.store.list(limit=10) == []
    assert elapsed < 10.0, f"deleting {total} selected rows took {elapsed:.2f}s"
