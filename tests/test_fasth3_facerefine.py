"""FastH3 face fix (shutter/families/fasth3/facerefine.py): settings, the memory pick, face tracking and the clean
skips. The full pass needs the FastH3 build and runs on the Studio (shutter-ref/sync/fasth3/RESULTS-face-refine.md)."""

import numpy as np
import pytest

from shutter.core import request_options as ro
from shutter.core.config import Config
from shutter.families.fasth3 import facerefine as FR

GB = 1 << 30
M = "fasth3-8step-4bit"


def test_strength_values():
    assert FR.strength_of(None) == 1
    for v in ("off", False, 0, "false", "none"):
        assert FR.strength_of(v) == 0
    for v in ("on", True, 1, "recommended"):
        assert FR.strength_of(v) == 1
    for v in ("strong", "stronger", 2):
        assert FR.strength_of(v) == 2
    for bad in (3, "5", "max"):
        with pytest.raises(ValueError):
            FR.strength_of(bad)


def test_only_one_or_two_steps_exist():
    assert set(FR.STEP_RUNG) == {1, 2}
    assert FR.STEP_RUNG[1] > FR.STEP_RUNG[2]          # 1 step starts later in the schedule (less noise)


def test_canvas_follows_free_memory_and_mac_size():
    big = 128 * GB
    assert FR.pick_canvas(60 * GB, big) == 512                 # 512 is the default everywhere
    assert FR.pick_canvas(60 * GB, big, 768) == 768            # 768 only when asked and it fits
    assert FR.pick_canvas(FR.PASS_PEAK[768] + FR.HEADROOM - 1, big, 768) == 512
    assert FR.pick_canvas(FR.PASS_PEAK[512] + FR.HEADROOM - 1, big) is None
    # a small Mac (or a test simulating one): 768 does not fit in 65% of it, 512 does
    assert FR.pick_canvas(60 * GB, 12 * GB, 768) == 512
    assert FR.pick_canvas(60 * GB, 16 * GB) == 512


def test_offered_on_16gb_and_up_only():
    assert FR.offered(16 * GB) and FR.offered(64 * GB)
    assert not FR.offered(8 * GB) and not FR.offered(0)


def test_smooth_boxes_fill_gaps_and_keep_one_side():
    dets = [(100.0 + i, 80.0, 40.0, 50.0) if i % 3 else None for i in range(30)]
    boxes, fh, fw, found = FR.smooth_boxes(dets, 640, 352)
    assert found == 20 and fh == 50.0 and fw == 40.0
    assert len(boxes) == 30 and len({b[2] for b in boxes}) == 1
    assert boxes[0][2] == pytest.approx(125.0)
    for x0, y0, s in boxes:
        assert 0 <= x0 <= 640 - s and 0 <= y0 <= 352 - s
    assert FR.smooth_boxes([None] * 5, 640, 352)[0] is None


def test_side_never_exceeds_the_frame():
    boxes, *_ = FR.smooth_boxes([(320.0, 176.0, 300.0, 300.0)] * 4, 640, 352)
    assert boxes[0][2] == 352


def test_composite_with_the_same_face_keeps_the_frame():
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, (3, 120, 160, 3), dtype=np.uint8)
    boxes = [(40.0, 20.0, 80.0)] * 3
    crops = FR.crop_frames(frames, boxes, 80)
    out = FR.composite(frames, crops, boxes, 32.0, 30.0)
    assert out.shape == frames.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - frames.astype(int)).mean() < 3
    assert (out[:, :20] == frames[:, :20]).all()        # outside the crop: untouched


class FakePipe:
    def __init__(self):
        self.reports = []

    def report(self, p, s):
        self.reports.append(s)

    def check(self):
        pass


def frames_():
    return np.zeros((10, 352, 640, 3), np.uint8)


def test_skip_without_a_face():
    f = frames_()
    r = FR.run(FakePipe(), "x", f, None, "stream_tight", 7, canvas=512, detector=lambda fr: [None] * len(fr))
    assert not r.applied and r.frames is f and "no face" in r.note


def test_skip_when_the_face_is_already_large():
    f = np.zeros((10, 704, 1280, 3), np.uint8)
    r = FR.run(FakePipe(), "x", f, None, "stream_tight", 7, canvas=512,
               detector=lambda fr: [(640.0, 352.0, 300.0, 300.0)] * len(fr))
    assert not r.applied and "already large" in r.note


def test_skip_when_the_detector_fails():
    def broken(fr):
        raise RuntimeError("no face detector")
    r = FR.run(FakePipe(), "x", frames_(), None, "stream_tight", 7, canvas=512, detector=broken)
    assert not r.applied and "could not run" in r.note


def test_skip_without_memory():
    r = FR.run(FakePipe(), "x", frames_(), None, "stream_tight", 7, available=2 * GB, total=16 * GB,
               detector=lambda fr: [(320.0, 100.0, 40.0, 50.0)] * len(fr))
    assert not r.applied and "memory" in r.note


def test_skip_three_steps():
    r = FR.run(FakePipe(), "x", frames_(), None, "stream_tight", 7, steps=3, canvas=512)
    assert not r.applied


def test_bundled_helper_is_found(tmp_path, monkeypatch):
    from shutter.families.qwenimage import face
    root = tmp_path / "engine"
    (root / "shutter" / "families" / "qwenimage").mkdir(parents=True)
    (root / "bin").mkdir()
    exe = root / "bin" / "shuttrr-facedetect"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.setattr(face, "HERE", root / "shutter" / "families" / "qwenimage")
    assert face.bundled_helper() == exe
    assert face.helper_path() == exe


@pytest.mark.parametrize("gb,want", [(16, "on"), (24, "on"), (64, "on"), (128, "on")])
def test_request_options_offer_face_fix(gb, want):
    o = ro.request_options(Config.load(), M, gb * GB)
    assert o["face_fix"] is True and o["face_fix_default"] == want
    assert [c["id"] for c in o["face_fix_choices"]] == ["off", "on", "strong"]


def test_request_options_hide_face_fix_on_a_tiny_mac():
    o = ro.request_options(Config.load(), M, 8 * GB)
    assert o["face_fix"] is False and o["face_fix_default"] == "off" and o["face_fix_choices"] == []


def test_adapter_face_fix_param(tmp_path, monkeypatch):
    from shutter.adapters.fasth3 import FastH3Adapter
    from shutter.core import catalog as cat
    from shutter.types import JobRequest
    monkeypatch.setenv("SHUTTER_TEST_TOTAL_GB", "16")
    a = FastH3Adapter("f", tmp_path, {})
    assert a.settings_for(JobRequest(model="f", prompt="x")).face_fix == 1
    assert a.settings_for(JobRequest(model="f", prompt="x", params={"face_fix": "strong"})).face_fix == 2
    assert a.settings_for(JobRequest(model="f", prompt="x", params={"face_fix": "off"})).face_fix == 0
    assert a.settings_for(JobRequest(model="f", prompt="x", params={"face_canvas": 768})).face_canvas == 768
    with pytest.raises(ValueError):
        a.settings_for(JobRequest(model="f", prompt="x", params={"face_fix": 3}))
    with pytest.raises(ValueError):
        a.settings_for(JobRequest(model="f", prompt="x", params={"face_canvas": 640}))
    monkeypatch.setenv("SHUTTER_TEST_TOTAL_GB", "8")
    assert cat.total_memory() == 8 * GB
    assert a.settings_for(JobRequest(model="f", prompt="x")).face_fix == 0
