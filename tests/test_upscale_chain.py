"""The optional Upscale step: params.upscale on an image request queues a request for the image upscaler with the
first request's output, and the two name each other."""

import time

import pytest

from shutter.adapters.dummy import DummyImageAdapter
from shutter.core import upscale_chain
from shutter.core.config import Config
from shutter.core.engine import Engine
from shutter.core.memory import FakeProbe
from shutter.core.registry import Registry
from shutter.types import JobRequest, JobState


class FakeUpscaler(DummyImageAdapter):
    family = "fake-upscaler"
    task = "image-upscale"
    seen = []

    def run(self, job, ctx):
        type(self).seen.append(dict(job.request.inputs))
        return super().run(job, ctx)


def wait_until(pred, timeout=8.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return
        time.sleep(0.01)
    raise AssertionError("not reached")


def engine(tmp_path, models):
    cfg = Config(home=str(tmp_path / "home"), memory_poll_s=0.01, busy_process_pattern=None, models=models)
    reg = Registry(cfg, families={"fake-upscaler": FakeUpscaler})
    e = Engine(cfg, probe=FakeProbe(), protected=[], registry=reg, watch_interval_s=0.0, sample_interval_s=0.01)
    e.start()
    return e


def test_parse_factor():
    assert upscale_chain.parse_factor("off") is None
    assert upscale_chain.parse_factor(None) is None
    assert upscale_chain.parse_factor("2x") == 2
    assert upscale_chain.parse_factor(4) == 4
    with pytest.raises(ValueError):
        upscale_chain.parse_factor("3x")


def test_image_request_chains_to_upscaler(tmp_path):
    FakeUpscaler.seen = []
    e = engine(tmp_path, {"img": {"adapter": "dummy-image"}, "up": {"adapter": "fake-upscaler"}})
    try:
        job = e.submit(JobRequest(model="img", params={"step_s": 0, "steps": 1, "upscale": "2x"}))
        wait_until(lambda: e.get(job.id).state == JobState.DONE and (e.get(job.id).result or {}).get("upscale_job"))
        child_id = e.get(job.id).result["upscale_job"]
        wait_until(lambda: e.get(child_id).state == JobState.DONE)
        child = e.get(child_id)
        assert child.request.model == "up"
        assert child.request.params["upscale_factor"] == 2
        assert child.request.params["upscale_of"] == job.id
        assert child.request.inputs["image"] == e.get(job.id).result["output"]
        assert not (child.result or {}).get("upscale_job")      # never chained twice
    finally:
        e.stop(timeout=5)


def test_upscale_without_upscaler_says_why(tmp_path):
    e = engine(tmp_path, {"img": {"adapter": "dummy-image"}})
    try:
        job = e.submit(JobRequest(model="img", params={"step_s": 0, "steps": 1, "upscale": "4x"}))
        wait_until(lambda: e.get(job.id).state == JobState.DONE)
        assert "upscaler" in e.get(job.id).result["upscale_error"]
    finally:
        e.stop(timeout=5)


def test_off_does_nothing(tmp_path):
    e = engine(tmp_path, {"img": {"adapter": "dummy-image"}, "up": {"adapter": "fake-upscaler"}})
    try:
        job = e.submit(JobRequest(model="img", params={"step_s": 0, "steps": 1, "upscale": "off"}))
        wait_until(lambda: e.get(job.id).state == JobState.DONE)
        time.sleep(0.1)
        assert "upscale_job" not in (e.get(job.id).result or {})
    finally:
        e.stop(timeout=5)
