"""Force stop all requests, and cancelled requests that must not come back."""

import time

import pytest

from shutter.core.engine import Engine, UnloadRefused
from shutter.core.memory import GB, FakeProbe, MemoryRefused
from shutter.core.queue import JobStore
from shutter.core.registry import Registry
from shutter.types import Job, JobRequest, JobState
from tests.test_engine import GatedAdapter, gated, make_config, req, wait_until  # noqa: F401


def make(tmp_path):
    cfg = make_config(tmp_path)
    eng = Engine(cfg, probe=FakeProbe(), protected=[], registry=Registry(cfg, families={"gated": GatedAdapter}))
    eng.restarts = []
    eng.restart_process = lambda: eng.restarts.append(1)
    eng.force_stop_grace_s = 0.1
    return cfg, eng


def test_force_stop_with_an_empty_queue_is_a_no_op(tmp_path):
    cfg, eng = make(tmp_path)
    eng.start()
    try:
        assert eng.force_stop_all() == {"stopped": [], "restarting": False}
        assert not eng.restarts
    finally:
        eng.close()


def test_cancel_waiting_for_memory_is_immediate_and_never_loads(tmp_path):
    cfg = make_config(tmp_path)
    probe = FakeProbe(available=3 * GB)
    eng = Engine(cfg, probe=probe, protected=[], registry=Registry(cfg, families={"gated": GatedAdapter}))
    eng.start()
    try:
        job = eng.submit(req("dummy", peak_gb=4))
        wait_until(lambda: eng.get(job.id).state == JobState.WAITING_MEMORY)
        out = eng.cancel(job.id)
        assert out.state == JobState.CANCELLED and out.cancel_requested
        assert eng.get(job.id).state == JobState.CANCELLED
        probe.set(available=40 * GB)
        time.sleep(0.2)
        assert eng.get(job.id).state == JobState.CANCELLED
        assert eng.pool.keys() == []
    finally:
        eng.close()


def test_unload_cancels_a_waiting_load_even_while_the_model_is_in_use(tmp_path, gated):
    cfg = make_config(tmp_path)
    probe = FakeProbe(available=3 * GB)
    eng = Engine(cfg, probe=probe, protected=[], registry=Registry(cfg, families={"gated": GatedAdapter}))
    eng.start()
    try:
        load = eng.submit(JobRequest(model="gated", params={"_action": "load", "component_gb": 40, "peak_gb": 40}))
        wait_until(lambda: eng.get(load.id).state == JobState.WAITING_MEMORY)
        eng.submit(JobRequest(model="gated", priority=1, params={"steps": 1, "step_s": 0}))
        assert gated.entered.wait(5)
        with pytest.raises(UnloadRefused):
            eng.unload_model("gated")
        assert eng.get(load.id).state == JobState.CANCELLED
        assert eng.get(load.id).cancel_requested
        gated.gate.set()
    finally:
        eng.close()


def test_force_stop_ends_waiting_and_running(tmp_path, gated):
    cfg, eng = make(tmp_path)
    eng.start()
    try:
        run, waiting = eng.submit(req("gated")), eng.submit(req("gated"))
        assert gated.entered.wait(5)
        out = eng.force_stop_all()
        assert set(out["stopped"]) == {run.id, waiting.id}
        assert JobStore(cfg.db_path).counts()["cancelled"] == 2
        wait_until(lambda: eng._running is None)
        time.sleep(0.2)
        assert not eng.restarts
        assert eng.get(run.id).state == JobState.CANCELLED and eng.get(run.id).message == "force stopped"
        gated.gate.set()
        later = eng.submit(req("gated"))
        wait_until(lambda: eng.get(later.id).state == JobState.DONE)
    finally:
        eng.close()


def test_stuck_run_restarts_the_engine_and_is_not_requeued(tmp_path, gated):
    cfg, eng = make(tmp_path)

    def stuck(job, step, ctx):
        while not gated.gate.wait(0.005):
            ctx.report(0.3, "still going")      # late reports must not bring it back
    gated.step_hook = stuck
    eng.start()
    try:
        run = eng.submit(req("gated"))
        assert gated.entered.wait(5)
        eng.cancel(run.id)
        eng.force_stop_all()
        wait_until(lambda: eng.restarts)
        assert JobStore(cfg.db_path).get(run.id).state == JobState.CANCELLED
        gated.gate.set()
        wait_until(lambda: eng._running is None)
        assert eng.get(run.id).state == JobState.CANCELLED
    finally:
        eng.close()


def test_cancel_wins_over_a_memory_refusal(tmp_path, gated):
    """Without this the request went back to waiting and the app showed Cancelling… for good."""
    cfg, eng = make(tmp_path)

    def refuse(job, step, ctx):
        while not gated.gate.wait(0.005):
            pass
        raise MemoryRefused("no room")
    gated.step_hook = refuse
    eng.start()
    try:
        run = eng.submit(req("gated"))
        assert gated.entered.wait(5)
        eng.cancel(run.id)
        gated.gate.set()
        wait_until(lambda: eng._running is None)
        assert eng.get(run.id).state == JobState.CANCELLED
    finally:
        eng.close()


def test_cancelled_run_is_not_requeued_on_open(tmp_path):
    p = str(tmp_path / "jobs.db")
    s = JobStore(p)
    s.add(Job(request=JobRequest(model="m"), id="a", state=JobState.RUNNING, cancel_requested=True))
    s.add(Job(request=JobRequest(model="m"), id="b", state=JobState.RUNNING))
    s.close()
    s = JobStore(p)
    assert s.get("a").state == JobState.CANCELLED and s.get("b").state == JobState.QUEUED
