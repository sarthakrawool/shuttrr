"""Kandinsky VSR adapter: request rules and the staged memory estimate (no weights needed)."""

import pytest

from shutter.adapters.kandinsky_vsr import KandinskyVSRAdapter, parse_scale
from shutter.families.kandinsky_vsr.run import fit_frames
from shutter.types import GB, JobRequest


def test_scales_and_frames():
    assert parse_scale("2x") == 2 and parse_scale(4) == 4 and parse_scale("2.25") == 2.25
    with pytest.raises(ValueError):
        parse_scale(3)
    assert fit_frames(121) == 121 and fit_frames(124) == 121 and fit_frames(4) == 1


def test_settings_rules(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    s = a.settings_for(JobRequest(model="v", params={"upscale_factor": 4, "attention": "dense"}))
    assert s["scale"] == 4 and s["attention"] == "dense"
    assert a.settings_for(JobRequest(model="v"))["attention"] == "dense"
    assert a.settings_for(JobRequest(model="v", params={"attention": "nabla"}))["attention"] == "nabla_union"
    for bad in ({"attention": "flash"}, {"tiles_batch": 9}, {"overlap": 1.5}, {"decode_chunk": 0}):
        with pytest.raises(ValueError):
            a.settings_for(JobRequest(model="v", params=bad))


def test_estimate_is_one_stage_not_the_sum(tmp_path):
    a = KandinskyVSRAdapter("v", tmp_path, {})
    e = a.estimate(JobRequest(model="v", params={"input_size": "512x768", "input_frames": 121}))
    assert 4 * GB < e.peak < 12 * GB          # largest stage, never all four models together (~10.6 GB)
    assert "decode" in e.note
